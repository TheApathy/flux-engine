// SPDX-License-Identifier: AGPL-3.0-only

//! Unit and real loopback HTTP integration tests for native multi-model serving.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::Router;
use axum::body::Body;
use axum::http::{Method, StatusCode};
use axum::response::{IntoResponse, Json};
use axum::routing::{get, post};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use tokio::net::{TcpListener, TcpStream};

use super::admission::{
    DEFAULT_MULTI_MODEL_FLOOR_MIB, HARD_MIN_FLOOR_MIB, HostMemSnapshot, ShedCandidate,
    UMA_ADMISSION_HEADROOM_MIB, admit_co_resident_load, effective_floor_mib,
    estimate_slot_footprint_mib, parse_meminfo_mib, select_shed_victim,
};
use super::config::{
    CO_MODEL_FORWARDED_SERVE_ARG_IDS, HttpLoadSlotRequest, ModelSlotSpec, MultiModelConfig,
    OUTER_ALLOWED_SERVE_ARG_IDS, collect_explicit_serve_arg_ids, parse_co_model_spec,
    validate_explicit_serve_args,
};
use super::router::build_router;
use super::supervisor::{MultiModelSupervisor, ResolveError};
use crate::auth::AuthConfig;

fn minimal_slot(name: &str, path: &str, default: bool) -> ModelSlotSpec {
    ModelSlotSpec {
        name: name.to_string(),
        path: path.to_string(),
        binary: None,
        kernel_target: None,
        default,
        qwen4_qsa: false,
        max_seq_len: Some(16_384),
        max_prefill_tokens: Some(4_096),
        max_batch_size: Some(1),
        max_num_seqs: Some(4),
        kv_pool_tokens: Some(16_384),
        kv_cache_dtype: Some("bf16".to_string()),
        gpu_memory_utilization: Some(0.90),
        ssm_cache_slots: Some(0),
        dflash: false,
        draft_model: None,
        dflash_gamma: None,
        dflash_quantization: None,
        speculative_cuda_headroom_mb: None,
        mtp_vocab: None,
        disable_thinking: false,
        tool_call_parser: None,
        gpu_ordinal: Some(0),
        estimated_footprint_mib: Some(10_000),
        extra_args: Vec::new(),
        env: BTreeMap::new(),
    }
}

#[test]
fn toml_manifest_parses_normalizes_and_builds_worker_argv() {
    let raw = r#"
oom_guard_mb = 12288
startup_warmup = true
max_models = 4

[[models]]
name = "qwen4-35b-uncensored"
path = "/models/Qwen4-35B-A3B-UNCENSORED-NVFP4"
kernel_target = "qwen4-35b-a3b"
default = true
qwen4_qsa = true
max_seq_len = 16384
max_prefill_tokens = 8192
max_batch_size = 1
kv_pool_tokens = 16384
kv_cache_dtype = "bf16"
ssm_cache_slots = 0
dflash = true
draft_model = "/models/Qwen4-35B-A3B-DSpark16"
dflash_gamma = 15
dflash_quantization = "nvfp4"
speculative_cuda_headroom_mb = 1024
mtp_vocab = 0
estimated_footprint_mib = 53000

[models.env]
ATLAS_QWEN4_PREFILL_MOE_W4A4 = "1"

[[models]]
path = "/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4"
kernel_target = "muse-glimmer-1.5-30b"
max_seq_len = 8192
kv_pool_tokens = 8192
kv_cache_dtype = "fp8"
dflash = true
draft_model = "/models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
"#;

    let cfg = MultiModelConfig::from_toml_str(raw).expect("valid dual-model manifest");
    assert_eq!(cfg.oom_guard_mb, 12_288);
    assert_eq!(cfg.models.len(), 2);
    assert_eq!(cfg.models[0].name, "qwen4-35b-uncensored");
    assert!(cfg.models[0].default);
    assert_eq!(cfg.models[1].name, "Muse-Glimmer-1.5-30B-Uncensored-NVFP4");
    assert!(!cfg.models[1].default);

    let argv = cfg.models[0].build_worker_argv(19_001, 0, 12_288, None);
    assert_eq!(argv[0], "serve");
    assert!(argv.windows(2).any(|w| w == ["--port", "19001"]));
    assert!(argv.windows(2).any(|w| w == ["--oom-guard-mb", "12288"]));
    assert!(
        argv.windows(2)
            .any(|w| w == ["--kernel-target", "qwen4-35b-a3b"])
    );
    assert!(argv.iter().any(|a| a == "--qwen4-qsa"));
    assert!(argv.iter().any(|a| a == "--dflash"));
    assert!(argv.windows(2).any(|w| w == ["--dflash-gamma", "15"]));
}

#[test]
fn committed_dual_uncensored_recipe_manifest_validates_cleanly() {
    let manifest_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../recipes/multi-model-dual-uncensored-spark.toml");
    let cfg = MultiModelConfig::from_toml_file(&manifest_path)
        .expect("committed dual uncensored multi-model recipe must validate");
    assert_eq!(cfg.oom_guard_mb, 12_288);
    assert!(cfg.startup_warmup);
    assert!(cfg.drop_shard_page_cache);
    assert_eq!(cfg.models.len(), 2);
    assert_eq!(cfg.models[0].name, "qwen4-35b-uncensored");
    assert!(cfg.models[0].default);
    assert!(cfg.models[0].qwen4_qsa);
    assert!(cfg.models[0].dflash);
    assert_eq!(cfg.models[0].dflash_gamma, Some(15));
    assert_eq!(cfg.models[1].name, "muse-glimmer-30b-uncensored");
    assert!(!cfg.models[1].default);
    assert!(cfg.models[1].dflash);
    assert_eq!(cfg.models[1].kv_cache_dtype.as_deref(), Some("bf16"));
    assert_eq!(cfg.models[0].estimated_footprint_mib, Some(51_500));
    assert_eq!(cfg.models[1].estimated_footprint_mib, Some(42_000));
    // Guard against leaking private developer paths in committed recipe.
    for slot in &cfg.models {
        assert!(
            !slot.path.contains("/home/"),
            "private path leaked: {}",
            slot.path
        );
        if let Some(ref d) = slot.draft_model {
            assert!(!d.contains("/home/"), "private draft path leaked: {d}");
        }
    }
}

#[test]
fn toml_manifest_rejects_duplicates_low_floor_multiple_defaults_and_reserved_flags() {
    let dup = r#"
[[models]]
name = "same"
path = "/a"
[[models]]
name = "same"
path = "/b"
"#;
    assert!(
        MultiModelConfig::from_toml_str(dup)
            .unwrap_err()
            .to_string()
            .contains("duplicate model name")
    );

    let low_floor = r#"
oom_guard_mb = 1024
[[models]]
name = "a"
path = "/a"
"#;
    assert!(
        MultiModelConfig::from_toml_str(low_floor)
            .unwrap_err()
            .to_string()
            .contains("hard minimum safety floor")
    );

    let two_defaults = r#"
[[models]]
name = "a"
path = "/a"
default = true
[[models]]
name = "b"
path = "/b"
default = true
"#;
    assert!(
        MultiModelConfig::from_toml_str(two_defaults)
            .unwrap_err()
            .to_string()
            .contains("at most 1 allowed")
    );

    let reserved = r#"
[[models]]
name = "a"
path = "/a"
extra_args = ["--port=9999"]
"#;
    assert!(
        MultiModelConfig::from_toml_str(reserved)
            .unwrap_err()
            .to_string()
            .contains("reserved control-plane flag")
    );

    // A8: Reserved floor/auth/LD_PRELOAD env vars must be refused fail-closed.
    for bad_key in [
        "ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE",
        "FLUX_MEM_FLOOR_MIB",
        "FLUX_API_KEY",
        "LD_PRELOAD",
    ] {
        let bad_env =
            format!("[[models]]\nname = \"a\"\npath = \"/a\"\n[models.env]\n{bad_key} = \"1\"\n");
        assert!(
            MultiModelConfig::from_toml_str(&bad_env)
                .unwrap_err()
                .to_string()
                .contains("reserved by the multi-model supervisor"),
            "expected reserved env rejection for {bad_key}"
        );
    }

    // A2: Unknown remote checkpoint without explicit estimated_footprint_mib must return None.
    assert_eq!(
        estimate_slot_footprint_mib(None, "org/remote-60gb-model", None),
        None
    );
    assert_eq!(
        estimate_slot_footprint_mib(Some(0), "org/remote-60gb-model", None),
        None
    );
    assert_eq!(
        estimate_slot_footprint_mib(Some(45_000), "org/remote-60gb-model", None),
        Some(45_000)
    );

    // A5: HttpLoadSlotRequest must reject binary, env, extra_args via deny_unknown_fields.
    for forbidden in [
        r#"{"name":"x","path":"/models/a","binary":"/bin/sh"}"#,
        r#"{"name":"x","path":"/models/a","env":{"LD_PRELOAD":"/tmp/x.so"}}"#,
        r#"{"name":"x","path":"/models/a","extra_args":["--port=9999"]}"#,
    ] {
        assert!(
            serde_json::from_str::<HttpLoadSlotRequest>(forbidden).is_err(),
            "HttpLoadSlotRequest must reject {forbidden}"
        );
    }

    // A7: Multi-token auth refuses any slot enabling ATLAS_QWEN4_SEQSTATE_CACHE=1.
    let token_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(token_file.path(), "inference:tok-a\ninference:tok-b\n").unwrap();
    let multi_auth = Arc::new(AuthConfig::from_file(token_file.path()).unwrap());
    let mut cfg = MultiModelConfig::default();
    let mut slot = minimal_slot("qwen4", "/models/qwen4", true);
    slot.env
        .insert("ATLAS_QWEN4_SEQSTATE_CACHE".to_string(), "1".to_string());
    cfg.models.push(slot);
    let err = MultiModelSupervisor::new(cfg, 0, None, Some(multi_auth))
        .err()
        .expect("multi-token seqstate cache must fail closed");
    assert!(
        err.to_string().contains("ATLAS_QWEN4_SEQSTATE_CACHE=1"),
        "{err:#}"
    );
}

#[test]
fn parse_co_model_spec_handles_named_and_unnamed_specs() {
    assert_eq!(
        parse_co_model_spec("glimmer=/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4").unwrap(),
        (
            "glimmer".to_string(),
            "/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4".to_string()
        )
    );
    assert_eq!(
        parse_co_model_spec("/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4/").unwrap(),
        (
            "Muse-Glimmer-1.5-30B-Uncensored-NVFP4".to_string(),
            "/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4/".to_string()
        )
    );
    assert!(parse_co_model_spec("").is_err());
    assert!(parse_co_model_spec("=/models/x").is_err());
    assert!(parse_co_model_spec("name=").is_err());
}

#[test]
fn uma_admission_enforces_clamped_floor_headroom_and_overflow_safety() {
    assert_eq!(effective_floor_mib(0), HARD_MIN_FLOOR_MIB);
    assert_eq!(effective_floor_mib(2_048), HARD_MIN_FLOOR_MIB);
    assert_eq!(
        effective_floor_mib(DEFAULT_MULTI_MODEL_FLOOR_MIB),
        DEFAULT_MULTI_MODEL_FLOOR_MIB
    );

    // Exact boundary passes and preserves floor + headroom.
    let need = 35_000;
    let exact_avail = need + DEFAULT_MULTI_MODEL_FLOOR_MIB + UMA_ADMISSION_HEADROOM_MIB;
    let ok = admit_co_resident_load(exact_avail, need, DEFAULT_MULTI_MODEL_FLOOR_MIB)
        .expect("exact boundary admitted");
    assert_eq!(
        ok.projected_post_load_avail_mib,
        DEFAULT_MULTI_MODEL_FLOOR_MIB + UMA_ADMISSION_HEADROOM_MIB
    );

    // 1 MiB below boundary fails closed with shortfall = 1.
    let err = admit_co_resident_load(exact_avail - 1, need, DEFAULT_MULTI_MODEL_FLOOR_MIB)
        .expect_err("1 MiB below boundary refused");
    assert_eq!(err.shortfall_mib, 1);

    // Overflowing projected need fails closed instead of wrapping.
    let ovf = admit_co_resident_load(120_000, u64::MAX - 10, DEFAULT_MULTI_MODEL_FLOOR_MIB)
        .expect_err("u64 overflow refused");
    assert_eq!(ovf.required_avail_mib, u64::MAX);
}

#[test]
fn lifo_shedding_protects_primary_and_only_triggers_below_floor() {
    let candidates = vec![
        ShedCandidate {
            load_order: 0,
            is_primary: true,
        },
        ShedCandidate {
            load_order: 1,
            is_primary: false,
        },
        ShedCandidate {
            load_order: 2,
            is_primary: false,
        },
    ];

    // At or above floor -> never sheds.
    assert_eq!(select_shed_victim(&candidates, 12_288, 12_288), None);
    assert_eq!(select_shed_victim(&candidates, 20_000, 12_288), None);

    // Below floor -> sheds highest load_order non-primary (index 2).
    assert_eq!(select_shed_victim(&candidates, 11_500, 12_288), Some(2));

    // Only primary remaining -> never sheds sole primary.
    assert_eq!(select_shed_victim(&candidates[..1], 8_000, 12_288), None);
}

#[test]
fn parse_meminfo_extracts_mib_counters() {
    let sample = "\
MemTotal:       125484232 kB
MemFree:        48234496 kB
MemAvailable:   57881395 kB
Cached:          6291456 kB
SwapTotal:      16777216 kB
SwapFree:        8000000 kB
";
    let snap = parse_meminfo_mib(sample).expect("valid meminfo");
    assert_eq!(snap.mem_total_mib, 125_484_232 / 1024);
    assert_eq!(snap.mem_available_mib, 57_881_395 / 1024);
    assert_eq!(snap.mem_free_mib, 48_234_496 / 1024);
    assert_eq!(snap.swap_free_mib, 8_000_000 / 1024);
}

/// Spawn a lightweight mock loopback model worker that echoes its tag on
/// `/v1/chat/completions` (supporting both JSON and multi-frame SSE streaming!)
/// and optionally verifies an internal worker bearer token (A6).
async fn spawn_mock_worker(
    tag: &'static str,
    required_bearer: Option<&'static str>,
) -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock worker");
    let port = listener.local_addr().unwrap().port();
    let app = Router::new()
        .route(
            "/health",
            get(move || async move { Json(serde_json::json!({"status": "ready", "worker": tag})) }),
        )
        .route(
            "/v1/chat/completions",
            post(
                move |headers: axum::http::HeaderMap, body: bytes::Bytes| async move {
                    if let Some(expected) = required_bearer {
                        let presented = headers
                            .get("authorization")
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("");
                        if presented != format!("Bearer {expected}") {
                            return (
                                StatusCode::UNAUTHORIZED,
                                Json(serde_json::json!({"error": "bad worker secret"})),
                            )
                                .into_response();
                        }
                    }
                    let parsed: serde_json::Value =
                        serde_json::from_slice(&body).unwrap_or_else(|_| serde_json::json!({}));
                    let stream = parsed
                        .get("stream")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    if stream {
                        let frames = vec![
                            Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(format!(
                                "data: {{\"worker\":\"{tag}\",\"delta\":\"hello \"}}\n\n"
                            ))),
                            Ok(bytes::Bytes::from(format!(
                                "data: {{\"worker\":\"{tag}\",\"delta\":\"world\"}}\n\n"
                            ))),
                            Ok(bytes::Bytes::from("data: [DONE]\n\n")),
                        ];
                        let body = Body::from_stream(futures::stream::iter(frames));
                        let mut resp = axum::http::Response::new(body);
                        resp.headers_mut().insert(
                            axum::http::header::CONTENT_TYPE,
                            axum::http::HeaderValue::from_static("text/event-stream"),
                        );
                        resp
                    } else {
                        Json(serde_json::json!({
                            "worker": tag,
                            "echo_model": parsed.get("model"),
                        }))
                        .into_response()
                    }
                },
            ),
        )
        .route(
            "/api/show",
            post(move || async move { Json(serde_json::json!({"worker": tag})) }),
        );
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, handle)
}

async fn send_http(
    port: u16,
    method: Method,
    path: &str,
    headers: &[(&str, &str)],
    body: impl Into<Bytes>,
) -> (StatusCode, axum::http::HeaderMap, Bytes) {
    let addr = format!("127.0.0.1:{port}");
    let stream = TcpStream::connect(&addr)
        .await
        .expect("connect test router");
    let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
        .await
        .expect("http1 handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let payload: Bytes = body.into();
    let mut builder = hyper::Request::builder()
        .method(method)
        .uri(path)
        .header(hyper::header::HOST, &addr);
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    if !payload.is_empty() {
        builder = builder.header(hyper::header::CONTENT_LENGTH, payload.len());
    }
    let req = builder.body(Full::new(payload)).expect("build request");
    let resp = sender.send_request(req).await.expect("send request");
    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let resp_bytes = resp
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    (status, resp_headers, resp_bytes)
}

async fn spawn_router(app: Router) -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind router listener");
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });
    (port, handle)
}

#[tokio::test]
async fn multi_model_router_routes_streams_unloads_and_enforces_admission_and_auth() {
    let (port_a, handle_a) = spawn_mock_worker("worker-alpha", Some("internal-secret-alpha")).await;
    let (port_b, handle_b) = spawn_mock_worker("worker-beta", Some("internal-secret-beta")).await;

    let models_root = tempfile::tempdir().unwrap();
    let allowed_model_dir = models_root.path().join("huge-model");
    std::fs::create_dir_all(&allowed_model_dir).unwrap();
    let outside_dir = tempfile::tempdir().unwrap();

    let avail_mib = Arc::new(AtomicU64::new(40_000));
    let probe_avail = Arc::clone(&avail_mib);
    let sup = Arc::new(
        MultiModelSupervisor::new_for_test(
            MultiModelConfig::default(),
            None,
            Arc::new(move || {
                Some(HostMemSnapshot {
                    mem_total_mib: 122_543,
                    mem_free_mib: probe_avail.load(Ordering::Relaxed),
                    mem_available_mib: probe_avail.load(Ordering::Relaxed),
                    cached_mib: 4_000,
                    swap_total_mib: 16_384,
                    swap_free_mib: 16_384,
                })
            }),
        )
        .with_model_roots_for_test(vec![models_root.path().to_path_buf()]),
    );
    sup.register_test_slot(
        minimal_slot("qwen4-uncensored", "/models/qwen4", true),
        port_a,
        Some("internal-secret-alpha".to_string()),
    )
    .unwrap();
    sup.register_test_slot(
        minimal_slot("glimmer-uncensored", "/models/glimmer", false),
        port_b,
        Some("internal-secret-beta".to_string()),
    )
    .unwrap();

    // Verify resolve_worker semantics.
    assert_eq!(
        sup.resolve_worker(Some("qwen4-uncensored")),
        Ok((
            "qwen4-uncensored".to_string(),
            port_a,
            Some("internal-secret-alpha".to_string()),
        ))
    );
    assert_eq!(
        sup.resolve_worker(Some("glimmer-uncensored")),
        Ok((
            "glimmer-uncensored".to_string(),
            port_b,
            Some("internal-secret-beta".to_string()),
        ))
    );
    assert_eq!(
        sup.resolve_worker(None),
        Ok((
            "qwen4-uncensored".to_string(),
            port_a,
            Some("internal-secret-alpha".to_string()),
        ))
    );
    assert!(matches!(
        sup.resolve_worker(Some("missing")),
        Err(ResolveError::NotFound { .. })
    ));

    // A6: Direct unauthenticated request to worker loopback port must be rejected 401!
    let (direct_st, _, _) = send_http(
        port_a,
        Method::POST,
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        r#"{"model":"qwen4-uncensored","messages":[]}"#,
    )
    .await;
    assert_eq!(direct_st, StatusCode::UNAUTHORIZED);

    let (router_port, router_handle) = spawn_router(build_router(Arc::clone(&sup))).await;
    sup.set_bound("127.0.0.1".to_string(), router_port);

    // 1. GET /v1/models & GET /v1/models/catalog list both resident models.
    let (st, _, raw) = send_http(router_port, Method::GET, "/v1/models", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::OK);
    let list_json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let ids: Vec<&str> = list_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["glimmer-uncensored", "qwen4-uncensored"]);

    let (st, _, raw) = send_http(
        router_port,
        Method::GET,
        "/v1/models/catalog",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let cat_json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(cat_json["mode"], "multi-model");
    assert_eq!(cat_json["resident_models"].as_array().unwrap().len(), 2);

    // 2. POST /v1/chat/completions routes explicitly to worker-beta.
    let (st, _, raw) = send_http(
        router_port,
        Method::POST,
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        r#"{"model":"glimmer-uncensored","messages":[]}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let body_b: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(body_b["worker"], "worker-beta");

    // 3. POST /v1/chat/completions with stream=true streams SSE untouched from worker-alpha.
    let (st, hdrs, raw) = send_http(
        router_port,
        Method::POST,
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        r#"{"model":"qwen4-uncensored","stream":true,"messages":[]}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get("content-type").unwrap(), "text/event-stream");
    let sse_text = String::from_utf8(raw.to_vec()).unwrap();
    assert!(sse_text.contains("worker-alpha"), "{sse_text}");
    assert!(sse_text.contains("[DONE]"), "{sse_text}");

    // 4. Unknown model returns 404 listing loaded models.
    let (st, _, raw) = send_http(
        router_port,
        Method::POST,
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        r#"{"model":"ghost-model","messages":[]}"#,
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let err_json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(err_json["error"]["code"], "model_not_found");

    // 5. Keyless POST /v1/models/load without local admin token fails closed with 403.
    avail_mib.store(15_000, Ordering::Relaxed);
    let big_http_payload = serde_json::json!({
        "name": "too-big-model",
        "path": allowed_model_dir.display().to_string(),
        "estimated_footprint_mib": 30_000,
    });
    let (st, _, _) = send_http(
        router_port,
        Method::POST,
        "/v1/models/load",
        &[("content-type", "application/json")],
        serde_json::to_vec(&big_http_payload).unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert_eq!(sup.list_slots().len(), 2);

    // A9: Unhealthy default slot turns parent /health to 503 degraded!
    let (st, _, _) = send_http(router_port, Method::GET, "/health", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::OK);
    sup.set_slot_healthy_for_test("qwen4-uncensored", false);
    let (st, _, raw) = send_http(router_port, Method::GET, "/health", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    let degraded_json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(degraded_json["status"], "degraded");
    sup.set_slot_healthy_for_test("qwen4-uncensored", true);

    // 6. Auth-protected router enforces:
    //    - 401 on unauthenticated /v1/models (while /health remains 200)
    //    - 200 for inference-scoped token on /v1/models, 403 on /v1/models/load
    //    - 400 rejecting forbidden fields (binary/env/extra_args) on /v1/models/load (A5)
    //    - 403 rejecting paths outside configured model roots on /v1/models/load (A5)
    //    - 507 UMA admission refusal on admin /v1/models/load (siblings untouched!)
    //    - 200 selective unload of glimmer-uncensored while qwen4-uncensored stays live!
    let token_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        token_file.path(),
        "inference:secret-inf-token\nadmin:secret-admin-token\n",
    )
    .unwrap();
    let auth_cfg = Arc::new(AuthConfig::from_file(token_file.path()).unwrap());
    let auth_avail = Arc::clone(&avail_mib);
    let auth_sup = Arc::new(
        MultiModelSupervisor::new_for_test(
            MultiModelConfig::default(),
            Some(auth_cfg),
            Arc::new(move || {
                Some(HostMemSnapshot {
                    mem_total_mib: 122_543,
                    mem_free_mib: auth_avail.load(Ordering::Relaxed),
                    mem_available_mib: auth_avail.load(Ordering::Relaxed),
                    cached_mib: 4_000,
                    swap_total_mib: 16_384,
                    swap_free_mib: 16_384,
                })
            }),
        )
        .with_model_roots_for_test(vec![models_root.path().to_path_buf()]),
    );
    auth_sup
        .register_test_slot(
            minimal_slot("qwen4-uncensored", "/models/qwen4", true),
            port_a,
            Some("internal-secret-alpha".to_string()),
        )
        .unwrap();
    auth_sup
        .register_test_slot(
            minimal_slot("glimmer-uncensored", "/models/glimmer", false),
            port_b,
            Some("internal-secret-beta".to_string()),
        )
        .unwrap();
    let (auth_port, auth_handle) = spawn_router(build_router(Arc::clone(&auth_sup))).await;
    auth_sup.set_bound("127.0.0.1".to_string(), auth_port);

    let (st, _, _) = send_http(auth_port, Method::GET, "/v1/models", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let (st, _, _) = send_http(auth_port, Method::GET, "/health", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::OK);

    // Inference scope: allowed on /v1/models, forbidden on /v1/models/load.
    let (st, _, _) = send_http(
        auth_port,
        Method::GET,
        "/v1/models",
        &[("authorization", "Bearer secret-inf-token")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _, _) = send_http(
        auth_port,
        Method::POST,
        "/v1/models/load",
        &[
            ("authorization", "Bearer secret-inf-token"),
            ("content-type", "application/json"),
        ],
        serde_json::to_vec(&big_http_payload).unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // A5: Admin scope still cannot inject `binary` or `env` over HTTP (400 Bad Request).
    let (st, _, _) = send_http(
        auth_port,
        Method::POST,
        "/v1/models/load",
        &[
            ("authorization", "Bearer secret-admin-token"),
            ("content-type", "application/json"),
        ],
        serde_json::to_vec(&serde_json::json!({
            "name": "evil",
            "path": allowed_model_dir.display().to_string(),
            "binary": "/bin/sh",
        }))
        .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // A5: Admin scope cannot load paths outside configured model roots (403 Forbidden).
    let (st, _, _) = send_http(
        auth_port,
        Method::POST,
        "/v1/models/load",
        &[
            ("authorization", "Bearer secret-admin-token"),
            ("content-type", "application/json"),
        ],
        serde_json::to_vec(&serde_json::json!({
            "name": "outside-root",
            "path": outside_dir.path().display().to_string(),
            "estimated_footprint_mib": 1000,
        }))
        .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // Admin scope: POST /v1/models/load refuses with 507 when MemAvailable < need + floor + headroom.
    let (st, _, _) = send_http(
        auth_port,
        Method::POST,
        "/v1/models/load",
        &[
            ("authorization", "Bearer secret-admin-token"),
            ("content-type", "application/json"),
        ],
        serde_json::to_vec(&big_http_payload).unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::INSUFFICIENT_STORAGE);
    assert_eq!(auth_sup.list_slots().len(), 2);

    // Admin scope: selective unload removes ONLY glimmer-uncensored while qwen4-uncensored keeps serving!
    let (st, _, _) = send_http(
        auth_port,
        Method::POST,
        "/v1/models/unload",
        &[
            ("authorization", "Bearer secret-admin-token"),
            ("content-type", "application/json"),
        ],
        r#"{"model":"glimmer-uncensored"}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(auth_sup.list_slots().len(), 1);
    assert!(auth_sup.get_slot("qwen4-uncensored").is_some());
    assert!(auth_sup.get_slot("glimmer-uncensored").is_none());

    // A6: Client sends inference token -> proxy swaps it for worker-alpha's internal secret!
    let (st, _, raw) = send_http(
        auth_port,
        Method::POST,
        "/v1/chat/completions",
        &[
            ("authorization", "Bearer secret-inf-token"),
            ("content-type", "application/json"),
        ],
        r#"{"model":"qwen4-uncensored","messages":[]}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let body_a: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(body_a["worker"], "worker-alpha");

    router_handle.abort();
    auth_handle.abort();
    handle_a.abort();
    handle_b.abort();
}

#[test]
fn c6_footprint_rejects_half_downloaded_index_and_unknown_drafter() {
    let dir = tempfile::tempdir().unwrap();
    let shard1 = dir.path().join("model-00001-of-00002.safetensors");
    std::fs::write(&shard1, vec![0u8; 2 * 1024 * 1024]).unwrap();
    let index = serde_json::json!({
        "metadata": { "total_size": 100u64 * 1024 * 1024 },
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors"
        }
    });
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();

    // Missing shard2 -> half-downloaded directory MUST return None (fail closed).
    assert_eq!(
        estimate_slot_footprint_mib(None, dir.path().to_str().unwrap(), None),
        None
    );

    // Once shard2 exists, uses max(disk, metadata.total_size=100 MiB) * 1.25 = 125 MiB.
    let shard2 = dir.path().join("model-00002-of-00002.safetensors");
    std::fs::write(&shard2, vec![0u8; 2 * 1024 * 1024]).unwrap();
    assert_eq!(
        estimate_slot_footprint_mib(None, dir.path().to_str().unwrap(), None),
        Some(125)
    );

    // Complete base model + missing/unknown drafter MUST fail closed (None).
    assert_eq!(
        estimate_slot_footprint_mib(
            None,
            dir.path().to_str().unwrap(),
            Some("org/nonexistent-drafter")
        ),
        None
    );
}

#[test]
fn c4_co_model_and_models_config_enforce_exhaustive_serve_arg_allowlist() {
    use crate::cli::{EntryCli, EntryCommand, ServeArgs};
    use clap::{CommandFactory, FromArgMatches};

    let parse_serve = |argv: &[&str]| -> (ServeArgs, Vec<String>) {
        let mut full = vec!["flux-cli", "serve"];
        full.extend_from_slice(argv);
        let matches = EntryCli::command()
            .try_get_matches_from(full)
            .expect("parse EntryCli serve argv");
        let explicit = matches
            .subcommand_matches("serve")
            .map(collect_explicit_serve_arg_ids)
            .unwrap_or_default();
        let entry = EntryCli::from_arg_matches(&matches).expect("extract EntryCli");
        let EntryCommand::Serve(args) = entry.command else {
            panic!("expected Serve subcommand");
        };
        (args, explicit)
    };

    // 1. Every ID in both allowlists must exist on `ServeArgs::command()` (no stale typos).
    let cmd = ServeArgs::command();
    let all_serve_ids: Vec<String> = cmd
        .get_arguments()
        .map(|a| a.get_id().as_str().to_string())
        .filter(|id| id != "help" && id != "version")
        .collect();
    assert!(
        all_serve_ids.len() >= 100,
        "expected full ServeArgs catalog, got {}",
        all_serve_ids.len()
    );
    for id in OUTER_ALLOWED_SERVE_ARG_IDS
        .iter()
        .chain(CO_MODEL_FORWARDED_SERVE_ARG_IDS.iter())
    {
        assert!(
            all_serve_ids.iter().any(|known| known == id),
            "allowlist references unknown ServeArgs ID {id:?}"
        );
    }

    // 2. Exhaustive walk across EVERY ServeArgs ID:
    //    - manifest mode allows ONLY OUTER_ALLOWED_SERVE_ARG_IDS
    //    - --co-model mode allows ONLY (OUTER \ {models_config}) U CO_MODEL_FORWARDED
    for id in &all_serve_ids {
        let single = vec![id.clone()];
        let manifest_res = validate_explicit_serve_args(true, &single);
        if OUTER_ALLOWED_SERVE_ARG_IDS.contains(&id.as_str()) {
            assert!(
                manifest_res.is_ok(),
                "--models-config should allow outer arg {id:?}: {manifest_res:?}"
            );
        } else {
            assert!(
                manifest_res.is_err(),
                "--models-config must refuse unforwarded arg {id:?}"
            );
        }

        let co_res = validate_explicit_serve_args(false, &single);
        let allowed_co = (OUTER_ALLOWED_SERVE_ARG_IDS.contains(&id.as_str())
            && id != "models_config")
            || CO_MODEL_FORWARDED_SERVE_ARG_IDS.contains(&id.as_str());
        if allowed_co {
            assert!(
                co_res.is_ok(),
                "--co-model should allow forwarded/outer arg {id:?}: {co_res:?}"
            );
        } else {
            assert!(
                co_res.is_err(),
                "--co-model must refuse unforwarded arg {id:?}"
            );
        }
    }

    // 3. End-to-end CLI parsing checks for --co-model and --models-config.
    let (missing_kv, explicit) =
        parse_serve(&["/models/primary", "--co-model", "sec=/models/secondary"]);
    let err = MultiModelConfig::from_serve_args(&missing_kv, &explicit).unwrap_err();
    assert!(err.to_string().contains("--kv-pool-tokens"), "{err:#}");

    for (flag, extra) in [
        ("--enable-prefix-caching", &["--enable-prefix-caching"][..]),
        ("--default-max-tokens", &["--default-max-tokens", "512"][..]),
        (
            "--max-thinking-budget",
            &["--max-thinking-budget", "1024"][..],
        ),
        ("--scheduling-policy", &["--scheduling-policy", "fcfs"][..]),
        ("--request-timeout", &["--request-timeout", "300"][..]),
        ("--rank", &["--rank", "1"][..]),
        ("--profile", &["--profile"][..]),
    ] {
        let mut argv = vec![
            "/models/primary",
            "--kv-pool-tokens",
            "8192",
            "--co-model",
            "sec=/models/secondary",
        ];
        argv.extend_from_slice(extra);
        let (args, explicit) = parse_serve(&argv);
        let Err(err) = MultiModelConfig::from_serve_args(&args, &explicit) else {
            panic!("--co-model must reject {flag}");
        };
        assert!(err.to_string().contains(flag), "{err:#}");
    }

    let (ok_args, explicit) = parse_serve(&[
        "/models/primary",
        "--kv-pool-tokens",
        "8192",
        "--bind",
        "127.0.0.1",
        "--port",
        "8888",
        "--oom-guard-mb",
        "12288",
        "--co-model",
        "sec=/models/secondary",
    ]);
    let cfg =
        MultiModelConfig::from_serve_args(&ok_args, &explicit).expect("valid --co-model args");
    assert_eq!(cfg.models.len(), 2);

    // 4. --models-config refuses per-model CLI flags like --max-seq-len, while allowing outer flags.
    let manifest_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        manifest_file.path(),
        "[[models]]\nname = \"a\"\npath = \"/models/a\"\n",
    )
    .unwrap();
    let manifest_path = manifest_file.path().to_str().unwrap();

    let (bad_manifest_args, explicit) =
        parse_serve(&["--models-config", manifest_path, "--max-seq-len", "4096"]);
    let err = MultiModelConfig::from_serve_args(&bad_manifest_args, &explicit)
        .expect_err("--models-config must reject per-model --max-seq-len");
    assert!(err.to_string().contains("--max-seq-len"), "{err:#}");

    let (ok_manifest_args, explicit) = parse_serve(&[
        "--models-config",
        manifest_path,
        "--bind",
        "127.0.0.1",
        "--port",
        "8888",
        "--oom-guard-mb",
        "14000",
        "--no-tui",
    ]);
    let cfg = MultiModelConfig::from_serve_args(&ok_manifest_args, &explicit)
        .expect("valid --models-config args");
    assert_eq!(cfg.oom_guard_mb, 14_000);
    assert_eq!(cfg.models.len(), 1);
}

#[cfg(unix)]
#[tokio::test]
async fn c1_dropped_load_future_kills_and_reaps_spawning_worker_pid() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let pid_file = tmp.path().join("fake_worker.pid");
    let script = tmp.path().join("fake_sleep_worker.sh");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\necho $$ > {}\nexec sleep 60\n",
            pid_file.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

    let sup = Arc::new(
        MultiModelSupervisor::new_for_test(
            MultiModelConfig::default(),
            None,
            Arc::new(|| {
                Some(HostMemSnapshot {
                    mem_total_mib: 122_543,
                    mem_free_mib: 90_000,
                    mem_available_mib: 90_000,
                    cached_mib: 4_000,
                    swap_total_mib: 16_384,
                    swap_free_mib: 16_384,
                })
            }),
        )
        .with_spawner_for_test(),
    );

    let mut slot = minimal_slot("fake-sleeper", "/models/fake", true);
    slot.binary = Some(script);
    slot.estimated_footprint_mib = Some(1_024);

    // Start load_slot and drop its future as soon as the child writes its PID!
    let load_handle = tokio::spawn({
        let sup = Arc::clone(&sup);
        async move { sup.load_slot(slot).await }
    });

    let mut spawned_pid: Option<i32> = None;
    for _ in 0..40 {
        if let Ok(text) = std::fs::read_to_string(&pid_file)
            && let Ok(pid) = text.trim().parse::<i32>()
        {
            spawned_pid = Some(pid);
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    let pid = spawned_pid.expect("fake sleeping worker should have written its PID");

    // Simulate client disconnect / Axum dropping the in-flight load future.
    load_handle.abort();
    let _ = load_handle.await;

    // Wait briefly and verify the child process is dead and reaped (kill(pid, 0) == ESRCH).
    let mut alive = true;
    for _ in 0..30 {
        // SAFETY: `kill(pid, 0)` only checks process existence without sending a signal.
        let rc = unsafe { libc::kill(pid, 0) };
        if rc != 0 {
            alive = false;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(
        !alive,
        "C1 failure: fake worker pid {pid} survived after load_slot future was dropped!"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn a1_floor_breach_during_warmup_kills_worker_and_fails_load() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let script = tmp.path().join("slow_warmup_worker.py");
    let pid_file = tmp.path().join("warmup_worker.pid");
    // Minimal Python mock worker: answers 200 on /health & /v1/models (matching expected name),
    // then stalls on /v1/chat/completions warmup so the mocked MemAvailable drop fires mid-warmup!
    std::fs::write(
        &script,
        format!(
            r#"#!/usr/bin/env python3
import http.server, json, os, sys, time
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
name = args[args.index("--model-name") + 1]
with open({pid_file:?}, "w") as f:
    f.write(str(os.getpid()))
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200); self.end_headers(); self.wfile.write(b'{{"status":"ready"}}')
        elif self.path == "/v1/models":
            body = json.dumps({{"data": [{{"id": name}}]}}).encode()
            self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        # Stall warmup to simulate slow lazy weight-cache allocation
        time.sleep(30)
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{}}')
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"#,
            pid_file = pid_file.display().to_string(),
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

    // MemAvailable starts high (admitted), then drops below 12,288 MiB once warmup starts!
    let avail = Arc::new(AtomicU64::new(90_000));
    let avail_probe = Arc::clone(&avail);
    let cfg = MultiModelConfig {
        startup_warmup: true,
        drop_shard_page_cache: false,
        ..Default::default()
    };

    let sup = Arc::new(
        MultiModelSupervisor::new_for_test(
            cfg,
            None,
            Arc::new(move || {
                let v = avail_probe.load(Ordering::Relaxed);
                Some(HostMemSnapshot {
                    mem_total_mib: 122_543,
                    mem_free_mib: v,
                    mem_available_mib: v,
                    cached_mib: 1_000,
                    swap_total_mib: 16_384,
                    swap_free_mib: 16_384,
                })
            }),
        )
        .with_spawner_for_test(),
    );

    let mut slot = minimal_slot("warmup-breach-model", "/models/fake", true);
    slot.binary = Some(script);
    slot.estimated_footprint_mib = Some(1_024);

    // Wait for worker PID file, then drop MemAvailable below floor during warmup.
    let drop_task = tokio::spawn({
        let avail = Arc::clone(&avail);
        let pid_file = pid_file.clone();
        async move {
            for _ in 0..80 {
                if pid_file.is_file() {
                    tokio::time::sleep(std::time::Duration::from_millis(900)).await;
                    avail.store(8_000, Ordering::Relaxed);
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        }
    });

    let res = sup.load_slot(slot).await;
    let _ = drop_task.await;
    let err = res.expect_err("A1 failure: floor breach during warmup must abort load");
    assert!(
        err.to_string().contains("UMA floor breach"),
        "expected UMA floor breach error, got: {err}"
    );
    assert!(
        sup.list_slots().is_empty(),
        "breaching slot must not be published"
    );

    // Verify worker PID was killed immediately!
    if let Ok(text) = std::fs::read_to_string(&pid_file)
        && let Ok(pid) = text.trim().parse::<i32>()
    {
        let mut alive = true;
        for _ in 0..20 {
            // SAFETY: `kill(pid, 0)` only tests process existence.
            if unsafe { libc::kill(pid, 0) } != 0 {
                alive = false;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert!(
            !alive,
            "A1 failure: warmup-breaching worker pid {pid} survived!"
        );
    }
}
