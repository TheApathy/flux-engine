// SPDX-License-Identifier: AGPL-3.0-only

//! Live HTTP model control endpoints:
//! - `GET  /v1/models/catalog` — unified local + HF cache catalog, drafter pairing, and live host status
//! - `POST /v1/models/unload` (and alias `POST /v1/models/offload`) — fail-closed offload to 0 GiB idle
//! - `POST /v1/models/switch` — fail-closed validated live model switch across a clean `exec` boundary

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::{ConnectInfo, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use serde::{Deserialize, Serialize};

use crate::api::compact::openai_error_response;
use crate::auth::{AuthOutcome, TokenScope, extract_presented_token};
use crate::main_modules::model_catalog::{self, CatalogEntry, DrafterEntry, DrafterSelection};
use crate::main_modules::model_host::ModelHost;
use crate::main_modules::model_swap::{self, SwitchSpec};
use crate::runtime_settings::handlers::WriteGate;

/// Delay before `exec` runs on the background thread so the `202 Accepted` HTTP
/// response flushes cleanly to the caller over TCP before the socket closes.
const REEXEC_FLUSH_DELAY: Duration = Duration::from_millis(150);

/// Optional query parameters for `GET /v1/models/catalog`.
#[derive(Debug, Default, Deserialize)]
pub struct CatalogQuery {
    #[serde(default)]
    pub models_dir: Option<String>,
}

/// JSON payload returned by `GET /v1/models/catalog`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogResponse {
    /// `"serving"` when a model is resident on the host, or `"idle"` (0 GiB GPU).
    pub status: String,
    pub active_model: Option<String>,
    pub active_path: Option<String>,
    pub active_drafter: Option<String>,
    pub mem_available_mib: Option<u64>,
    pub mem_total_mib: Option<u64>,
    pub models: Vec<CatalogEntry>,
    pub drafters: Vec<DrafterEntry>,
}

/// JSON request body for `POST /v1/models/switch`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwitchRequest {
    /// 1-based catalog index, model name, unambiguous substring, or direct directory path.
    pub model: String,
    #[serde(default)]
    pub models_dir: Option<String>,
    /// `"auto"` (default: attach paired drafter if any), `"none"`, or an explicit drafter path.
    #[serde(default)]
    pub draft_model: Option<String>,
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub max_batch_size: Option<usize>,
    #[serde(default)]
    pub kv_cache_dtype: Option<String>,
}

/// RAII guard that releases `ModelHost::transition_in_flight` on any non-`exec` exit
/// (preflight failure, already-loaded no-op, thread spawn failure, swap error, or unwind).
struct TransitionGuard {
    host: Arc<ModelHost>,
}

impl TransitionGuard {
    fn try_acquire(host: &Arc<ModelHost>) -> Option<Self> {
        host.try_begin_transition().then(|| Self {
            host: Arc::clone(host),
        })
    }
}

impl Drop for TransitionGuard {
    fn drop(&mut self) {
        self.host.finish_transition();
    }
}

fn mark_active_entries(
    models: &mut [CatalogEntry],
    active_model: Option<&str>,
    active_path: Option<&str>,
    active_canon: Option<&Path>,
) {
    let mut matched_by_path = false;
    for entry in models.iter_mut() {
        let entry_canon = std::fs::canonicalize(&entry.path).unwrap_or_else(|_| entry.path.clone());
        let path_matches = active_canon.is_some_and(|ac| ac == entry_canon.as_path())
            || active_path == Some(entry.serve_spec.as_str());
        if path_matches {
            entry.active = true;
            matched_by_path = true;
        }
    }
    if !matched_by_path {
        for entry in models.iter_mut() {
            let name_matches =
                active_model.is_some_and(|am| am == entry.name || am == entry.serve_spec);
            if name_matches {
                entry.active = true;
            }
        }
    }
}

fn canonical_model_spec_path(raw: &str, cache_dir: Option<&Path>) -> PathBuf {
    let resolved = crate::model_resolver::resolve_model_dir(raw, cache_dir)
        .unwrap_or_else(|_| PathBuf::from(raw));
    std::fs::canonicalize(&resolved).unwrap_or(resolved)
}

fn live_canonical_model_path(args: &crate::cli::ServeArgs) -> Option<PathBuf> {
    let raw_spec = args
        .model_from_path
        .as_deref()
        .and_then(|p| p.to_str())
        .or(args.model.as_deref())?;
    Some(canonical_model_spec_path(
        raw_spec,
        args.cache_dir.as_deref(),
    ))
}

fn canonical_drafter_path(args: &crate::cli::ServeArgs) -> Option<PathBuf> {
    if !args.dflash {
        return None;
    }
    let raw = args.draft_model.as_deref()?;
    Some(canonical_model_spec_path(raw, args.cache_dir.as_deref()))
}

#[allow(clippy::result_large_err)]
fn authorize_admin_control(
    host: &ModelHost,
    peer: SocketAddr,
    headers: &HeaderMap,
    route: &str,
) -> Result<(), Response> {
    authorize_admin_control_with_token(
        host,
        peer,
        headers,
        route,
        crate::runtime_settings::local_admin::current(),
    )
}

#[allow(clippy::result_large_err)]
fn authorize_admin_control_with_token(
    host: &ModelHost,
    peer: SocketAddr,
    headers: &HeaderMap,
    route: &str,
    admin_token: Option<&str>,
) -> Result<(), Response> {
    if let Some(auth_cfg) = host.auth() {
        let Some(presented) = extract_presented_token(headers) else {
            return Err(openai_error_response(
                StatusCode::UNAUTHORIZED,
                "Missing Authorization: Bearer or x-api-key header".to_string(),
            ));
        };
        return match auth_cfg.authorize(presented.as_bytes(), TokenScope::Admin) {
            AuthOutcome::Allowed => Ok(()),
            AuthOutcome::InvalidToken => Err(openai_error_response(
                StatusCode::UNAUTHORIZED,
                "Invalid bearer token or API key".to_string(),
            )),
            AuthOutcome::Forbidden { required } => Err(openai_error_response(
                StatusCode::FORBIDDEN,
                format!(
                    "API key lacks required '{}' scope for {route}",
                    required.as_str()
                ),
            )),
        };
    }
    let gate = WriteGate {
        api_key_configured: false,
        peer,
        headers,
        bound: host.bound().map(|(addr, _)| addr),
        admin_token,
    };
    gate.authorize_route(route)
}

fn is_path_within_roots(candidate: &Path, roots: &[PathBuf]) -> bool {
    let Ok(canon_candidate) = std::fs::canonicalize(candidate) else {
        return false;
    };
    roots.iter().any(|root| {
        std::fs::canonicalize(root)
            .ok()
            .is_some_and(|canon_root| canon_candidate.starts_with(&canon_root))
    })
}

fn configured_model_roots(host: &ModelHost) -> Vec<PathBuf> {
    let mut roots = model_catalog::resolve_model_roots(None);
    if let Some(cache_dir) = host.effective_process_args().and_then(|a| a.cache_dir) {
        roots.push(cache_dir);
    }
    roots
}

fn resolve_effective_kv_dtype<'a>(cli: Option<&'a str>, env: Option<&'a str>) -> &'a str {
    cli.map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| env.map(str::trim).filter(|s| !s.is_empty()))
        .unwrap_or("fp8")
}

/// Compare the currently serving configuration against the prospective switch on the
/// canonical model path and effective launch parameters (drafter, `max_seq_len`,
/// `max_batch_size`, `kv_cache_dtype`), ignoring boot-mutated auto-profile fields that
/// would otherwise trigger a redundant re-exec.
fn is_already_loaded_with_env(
    live_args: &crate::cli::ServeArgs,
    next_args: &crate::cli::ServeArgs,
    target_path: &Path,
    req: &SwitchRequest,
    live_env_kv_dtype: Option<&str>,
    next_env_kv_dtype: Option<&str>,
) -> bool {
    let Some(live_canon) = live_canonical_model_path(live_args) else {
        return false;
    };
    let target_canon =
        std::fs::canonicalize(target_path).unwrap_or_else(|_| target_path.to_path_buf());
    if live_canon != target_canon {
        return false;
    }
    if live_args.dflash != next_args.dflash {
        return false;
    }
    if live_args.dflash && canonical_drafter_path(live_args) != canonical_drafter_path(next_args) {
        return false;
    }
    if live_args.max_seq_len != next_args.max_seq_len {
        return false;
    }
    if live_args.max_batch_size != next_args.max_batch_size {
        return false;
    }
    let live_effective_kv =
        resolve_effective_kv_dtype(live_args.kv_cache_dtype.as_deref(), live_env_kv_dtype);
    let next_cli_kv = req
        .kv_cache_dtype
        .as_deref()
        .or(next_args.kv_cache_dtype.as_deref());
    let expected_next_kv = resolve_effective_kv_dtype(next_cli_kv, next_env_kv_dtype);
    live_effective_kv.eq_ignore_ascii_case(expected_next_kv)
}

/// Build a [`CatalogResponse`] snapshot synchronously (intended for `spawn_blocking`).
pub(crate) fn build_catalog_response(
    host: &ModelHost,
    models_dir: Option<&Path>,
) -> CatalogResponse {
    let process_args = host.effective_process_args();
    let cache_dir = process_args.as_ref().and_then(|a| a.cache_dir.as_deref());
    let mut snapshot = model_catalog::scan_catalog(models_dir, cache_dir);

    let current = host.current();
    let live_args = host.args();
    let status = if current.is_some() {
        "serving".to_string()
    } else {
        "idle".to_string()
    };
    let active_model = current.as_ref().map(|s| s.model_name.clone());
    let active_path = if current.is_some() {
        live_args.as_ref().and_then(|a| {
            let raw_spec = a
                .model_from_path
                .as_deref()
                .and_then(|p| p.to_str())
                .or(a.model.as_deref())?;
            crate::model_resolver::resolve_model_dir(raw_spec, a.cache_dir.as_deref())
                .ok()
                .map(|p| p.to_string_lossy().into_owned())
                .or_else(|| Some(raw_spec.to_string()))
        })
    } else {
        None
    };
    let active_drafter = if let Some(ref state) = current {
        if live_args.as_ref().is_some_and(|a| a.dflash) {
            live_args.as_ref().and_then(|a| a.draft_model.clone())
        } else if state.dsv41
            && active_path
                .as_deref()
                .is_some_and(|p| Path::new(p).join("fq15-k384/mtp").is_dir())
        {
            Some("DSpark MTP-QTIP-APEX (built-in)".to_string())
        } else {
            None
        }
    } else {
        None
    };

    let active_canon = active_path
        .as_deref()
        .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| PathBuf::from(p)));

    if current.is_some() {
        mark_active_entries(
            &mut snapshot.models,
            active_model.as_deref(),
            active_path.as_deref(),
            active_canon.as_deref(),
        );
    }

    let (mem_available_mib, mem_total_mib) = model_catalog::read_host_meminfo_mib();

    CatalogResponse {
        status,
        active_model,
        active_path,
        active_drafter,
        mem_available_mib,
        mem_total_mib,
        models: snapshot.models,
        drafters: snapshot.drafters,
    }
}

/// `GET /v1/models/catalog` — list locally discovered models, paired drafters, and live status.
pub async fn catalog_models(
    State(host): State<Arc<ModelHost>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(query): Query<CatalogQuery>,
) -> Response {
    let models_dir = query
        .models_dir
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    if let Some(ref requested_dir) = models_dir {
        let roots = configured_model_roots(&host);
        if !is_path_within_roots(requested_dir, &roots)
            && let Err(resp) = authorize_admin_control(
                &host,
                peer,
                &headers,
                "GET /v1/models/catalog (custom models_dir)",
            )
        {
            return resp;
        }
    }
    let host_bg = Arc::clone(&host);
    match tokio::task::spawn_blocking(move || {
        build_catalog_response(&host_bg, models_dir.as_deref())
    })
    .await
    {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("catalog scan task failed: {err}"),
        ),
    }
}

/// `POST /v1/models/unload` (alias `POST /v1/models/offload`) — offload the loaded model to
/// 0 GiB idle mode while keeping the HTTP listener alive on the same port.
pub async fn unload_model(
    State(host): State<Arc<ModelHost>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = authorize_admin_control(&host, peer, &headers, "POST /v1/models/unload") {
        return resp;
    }
    if host.current().is_none() {
        return (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "idle",
                "message": "already offloaded (0 GiB GPU)",
            })),
        )
            .into_response();
    }
    if crate::tui::shutdown::requested() {
        return openai_error_response(
            StatusCode::CONFLICT,
            "shutdown is in progress — cannot offload model".to_string(),
        );
    }
    if let Err(err) = crate::recipe_contract::resolved::refuse_swap() {
        return openai_error_response(StatusCode::CONFLICT, format!("{err:#}"));
    }
    if !crate::main_modules::swap_env::reexec_enabled() {
        return openai_error_response(
            StatusCode::CONFLICT,
            "offload to idle requires re-exec (ATLAS_SWAP_REEXEC=0 is set); the running model is untouched"
                .to_string(),
        );
    }
    let Some(transition_guard) = TransitionGuard::try_acquire(&host) else {
        return openai_error_response(
            StatusCode::CONFLICT,
            "another model switch or offload is already in progress".to_string(),
        );
    };

    let previous_model = host.live_model();
    let host_bg = Arc::clone(&host);
    if let Err(err) = std::thread::Builder::new()
        .name("atlas-offload".to_string())
        .spawn(move || {
            let _guard = transition_guard;
            std::thread::sleep(REEXEC_FLUSH_DELAY);
            if let Err(offload_err) = model_swap::offload_to_idle(&host_bg) {
                tracing::error!("offload to idle failed: {offload_err:#}");
            }
        })
    {
        return openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to start offload worker: {err}"),
        );
    }

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "status": "offloading",
            "previous_model": previous_model,
        })),
    )
        .into_response()
}

struct PreparedSwitch {
    next_args: crate::cli::ServeArgs,
    next_argv: Vec<String>,
    profile: Option<crate::main_modules::model_profile::ModelProfile>,
    previous_model: Option<String>,
    target_model: String,
    target_path: String,
    drafter: Option<String>,
    already_loaded: bool,
}

fn prepare_switch_request(
    host: &ModelHost,
    req: &SwitchRequest,
) -> Result<PreparedSwitch, (StatusCode, String)> {
    if crate::tui::shutdown::requested() {
        return Err((
            StatusCode::CONFLICT,
            "shutdown is in progress — cannot switch model".to_string(),
        ));
    }
    if let Err(err) = crate::recipe_contract::resolved::refuse_swap() {
        return Err((StatusCode::CONFLICT, format!("{err:#}")));
    }
    if !crate::main_modules::swap_env::reexec_enabled() {
        return Err((
            StatusCode::CONFLICT,
            "model switch requires re-exec (ATLAS_SWAP_REEXEC=0 is set); the running model is untouched"
                .to_string(),
        ));
    }

    let models_dir = req
        .models_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let cache_dir = host.effective_process_args().and_then(|a| a.cache_dir);
    let snapshot = model_catalog::scan_catalog(models_dir.as_deref(), cache_dir.as_deref());

    let entry = match model_catalog::resolve_model_query(&snapshot.models, &req.model) {
        Ok(found) => found.clone(),
        Err(query_err) => {
            let direct = Path::new(req.model.trim());
            if direct.is_dir() {
                model_catalog::inspect_direct_model_dir(direct, &snapshot.drafters).ok_or_else(
                    || {
                        (
                            StatusCode::BAD_REQUEST,
                            format!(
                                "directory '{}' does not contain a servable primary model config.json",
                                direct.display()
                            ),
                        )
                    },
                )?
            } else {
                return Err((StatusCode::BAD_REQUEST, format!("{query_err:#}")));
            }
        }
    };

    if !entry.has_weights {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "model '{}' has no weight files on disk ({})",
                entry.name,
                entry.path.display()
            ),
        ));
    }

    let drafter_sel = DrafterSelection::parse_request_field(req.draft_model.as_deref());
    let (drafter_path, drafter_label) = match drafter_sel {
        DrafterSelection::Auto => (entry.drafter_path.clone(), entry.drafter_label.clone()),
        DrafterSelection::None => (None, None),
        DrafterSelection::Explicit(path) => {
            let label = path.display().to_string();
            (Some(path), Some(label))
        }
    };

    let spec = SwitchSpec {
        model: entry.serve_spec.clone(),
        model_type: Some(entry.model_type.clone()),
        drafter_path,
        max_seq_len: req.max_seq_len,
        max_batch_size: req.max_batch_size,
        kv_cache_dtype: req.kv_cache_dtype.clone(),
    };

    let (next_args, next_argv) = model_swap::build_switch_argv(host, &spec)
        .map_err(|err| (StatusCode::BAD_REQUEST, format!("{err:#}")))?;

    let (_model_type, profile) = model_swap::preflight_switch(&next_args)
        .map_err(|err| (StatusCode::BAD_REQUEST, format!("{err:#}")))?;

    let previous_model = host.live_model();
    let live_env_kv_dtype = std::env::var("ATLAS_KV_DTYPE").ok();
    let next_env_kv_dtype =
        crate::main_modules::swap_env::operator_environment_value("ATLAS_KV_DTYPE")
            .and_then(|v| v.into_string().ok())
            .or_else(|| {
                profile
                    .as_ref()
                    .and_then(|p| p.env.get("ATLAS_KV_DTYPE").cloned())
            });
    let already_loaded = host.current().is_some()
        && host.args().as_ref().is_some_and(|live_args| {
            is_already_loaded_with_env(
                live_args,
                &next_args,
                &entry.path,
                req,
                live_env_kv_dtype.as_deref(),
                next_env_kv_dtype.as_deref(),
            )
        });

    Ok(PreparedSwitch {
        next_args,
        next_argv,
        profile,
        previous_model,
        target_model: entry.name,
        target_path: entry.path.to_string_lossy().into_owned(),
        drafter: drafter_label,
        already_loaded,
    })
}

/// `POST /v1/models/switch` — validate a target model synchronously and trigger a live
/// process-boundary switch while preserving the listener port and process flags.
pub async fn switch_model(
    State(host): State<Arc<ModelHost>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    req: Result<Json<SwitchRequest>, JsonRejection>,
) -> Response {
    if let Err(resp) = authorize_admin_control(&host, peer, &headers, "POST /v1/models/switch") {
        return resp;
    }
    let Json(req) = match req {
        Ok(r) => r,
        Err(err) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("Invalid request JSON: {err}"),
            );
        }
    };

    let Some(transition_guard) = TransitionGuard::try_acquire(&host) else {
        return openai_error_response(
            StatusCode::CONFLICT,
            "another model switch or offload is already in progress".to_string(),
        );
    };

    let host_preflight = Arc::clone(&host);
    let prepared =
        match tokio::task::spawn_blocking(move || prepare_switch_request(&host_preflight, &req))
            .await
        {
            Ok(Ok(p)) => p,
            Ok(Err((status, msg))) => return openai_error_response(status, msg),
            Err(err) => {
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("switch preflight task failed: {err}"),
                );
            }
        };

    if prepared.already_loaded {
        return (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "already_loaded",
                "model": prepared.previous_model.unwrap_or(prepared.target_model),
            })),
        )
            .into_response();
    }

    let previous_model = prepared.previous_model;
    let target_model = prepared.target_model;
    let target_path = prepared.target_path;
    let drafter = prepared.drafter;
    let next_args = prepared.next_args;
    let next_argv = prepared.next_argv;
    let profile = prepared.profile;

    let host_bg = Arc::clone(&host);
    if let Err(err) = std::thread::Builder::new()
        .name("atlas-switch".to_string())
        .spawn(move || {
            let _guard = transition_guard;
            std::thread::sleep(REEXEC_FLUSH_DELAY);
            if let Err(swap_err) =
                model_swap::swap_with_profile(&host_bg, next_args, Some(next_argv), profile)
            {
                tracing::error!("model switch failed: {swap_err:#}");
            }
        })
    {
        return openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to start model switch worker: {err}"),
        );
    }

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "status": "switching",
            "previous_model": previous_model,
            "target_model": target_model,
            "target_path": target_path,
            "drafter": drafter,
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderValue, header};

    fn loopback_peer() -> SocketAddr {
        "127.0.0.1:41234".parse().expect("loopback peer")
    }

    fn remote_peer() -> SocketAddr {
        "203.0.113.10:41234".parse().expect("remote peer")
    }

    fn host_with_scoped_auth() -> Arc<ModelHost> {
        let dir = tempfile::tempdir().expect("auth tempdir");
        let path = dir.path().join("tokens.txt");
        std::fs::write(&path, "read:read-tok\ninference:inf-tok\nadmin:adm-tok\n")
            .expect("write tokens");
        let cfg = crate::auth::AuthConfig::from_file(&path).expect("parse tokens");
        let host = Arc::new(ModelHost::empty());
        host.set_auth(Some(Arc::new(cfg)));
        host
    }

    fn bearer_headers(token: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {token}")).expect("header value"),
        );
        headers
    }

    async fn body_json(resp: Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("read body");
        serde_json::from_slice(&bytes).expect("valid JSON response")
    }

    #[tokio::test]
    async fn catalog_reports_idle_host_and_scanned_models() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model_dir = tmp.path().join("Fixture-Model-NVFP4");
        std::fs::create_dir_all(&model_dir).expect("mkdir");
        std::fs::write(
            model_dir.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"],"model_type":"unsupported_test_arch","hidden_size":1024,"num_hidden_layers":8}"#,
        )
        .expect("write config");
        std::fs::write(model_dir.join("model.safetensors"), b"stub-weights").expect("write shard");

        let host = host_with_scoped_auth();
        let resp = catalog_models(
            State(host),
            ConnectInfo(loopback_peer()),
            bearer_headers("adm-tok"),
            Query(CatalogQuery {
                models_dir: Some(tmp.path().to_string_lossy().into_owned()),
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["status"], "idle");
        assert!(json["active_model"].is_null());
        let models = json["models"].as_array().expect("models array");
        assert!(
            models
                .iter()
                .any(|m| m["name"] == "Fixture-Model-NVFP4" && m["has_weights"] == true),
            "catalog must list Fixture-Model-NVFP4: {models:?}"
        );
    }

    #[tokio::test]
    async fn unload_is_idempotent_when_host_is_already_idle() {
        let host = host_with_scoped_auth();
        let resp = unload_model(
            State(host),
            ConnectInfo(loopback_peer()),
            bearer_headers("adm-tok"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["status"], "idle");
        assert!(
            json["message"]
                .as_str()
                .is_some_and(|m| m.contains("already offloaded")),
            "{json}"
        );
    }

    #[tokio::test]
    async fn switch_fails_closed_with_400_on_unknown_and_unsupported_models() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let unsupported = tmp.path().join("Unsupported-Arch-NVFP4");
        std::fs::create_dir_all(&unsupported).expect("mkdir");
        std::fs::write(
            unsupported.join("config.json"),
            r#"{"architectures":["UnknownForCausalLM"],"model_type":"definitely_unsupported_arch_xyz","hidden_size":512,"num_hidden_layers":4}"#,
        )
        .expect("write config");
        std::fs::write(unsupported.join("model.safetensors"), b"weights").expect("write shard");

        let host = host_with_scoped_auth();
        let adm = bearer_headers("adm-tok");

        // 1. Unknown model name -> 400 Bad Request
        let resp = switch_model(
            State(Arc::clone(&host)),
            ConnectInfo(loopback_peer()),
            adm.clone(),
            Ok(Json(SwitchRequest {
                model: "no-such-checkpoint-anywhere-xyz".to_string(),
                models_dir: Some(tmp.path().to_string_lossy().into_owned()),
                draft_model: None,
                max_seq_len: None,
                max_batch_size: None,
                kv_cache_dtype: None,
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // 2. Model with no compiled kernels -> 400 Bad Request (fail-closed preflight)
        let resp = switch_model(
            State(Arc::clone(&host)),
            ConnectInfo(loopback_peer()),
            adm.clone(),
            Ok(Json(SwitchRequest {
                model: "Unsupported-Arch-NVFP4".to_string(),
                models_dir: Some(tmp.path().to_string_lossy().into_owned()),
                draft_model: None,
                max_seq_len: None,
                max_batch_size: None,
                kv_cache_dtype: None,
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let json = body_json(resp).await;
        assert!(
            json["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("no compiled kernels")),
            "{json}"
        );

        // 3. Explicit nonexistent draft_model -> 400 Bad Request
        let resp = switch_model(
            State(host),
            ConnectInfo(loopback_peer()),
            adm,
            Ok(Json(SwitchRequest {
                model: "Unsupported-Arch-NVFP4".to_string(),
                models_dir: Some(tmp.path().to_string_lossy().into_owned()),
                draft_model: Some("/nonexistent/path/to/drafter-xyz".to_string()),
                max_seq_len: None,
                max_batch_size: None,
                kv_cache_dtype: None,
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn switch_returns_409_conflict_while_transition_is_in_flight() {
        let host = host_with_scoped_auth();
        assert!(host.try_begin_transition());
        assert!(
            !host.try_begin_transition(),
            "second acquisition must fail while transition is in flight"
        );

        let resp = switch_model(
            State(Arc::clone(&host)),
            ConnectInfo(loopback_peer()),
            bearer_headers("adm-tok"),
            Ok(Json(SwitchRequest {
                model: "anything".to_string(),
                models_dir: None,
                draft_model: None,
                max_seq_len: None,
                max_batch_size: None,
                kv_cache_dtype: None,
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        host.finish_transition();
        assert!(host.try_begin_transition());
        host.finish_transition();
    }

    #[tokio::test]
    async fn write_gate_rejects_unauthenticated_keyless_and_non_admin_model_control() {
        let keyless_host = Arc::new(ModelHost::empty());
        let mut local_headers = HeaderMap::new();
        local_headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8899"));

        // Keyless without X-Flux-Admin-Token -> 403 Forbidden on unload and switch.
        let resp = unload_model(
            State(Arc::clone(&keyless_host)),
            ConnectInfo(loopback_peer()),
            local_headers.clone(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        let resp = switch_model(
            State(Arc::clone(&keyless_host)),
            ConnectInfo(loopback_peer()),
            local_headers.clone(),
            Ok(Json(SwitchRequest {
                model: "anything".to_string(),
                models_dir: None,
                draft_model: None,
                max_seq_len: None,
                max_batch_size: None,
                kv_cache_dtype: None,
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Keyless WriteGate accepts exact admin token on loopback with local Host,
        // rejects remote peer, proxied headers, foreign origin, and wrong token.
        let mut valid_keyless = local_headers.clone();
        valid_keyless.insert(
            crate::runtime_settings::local_admin::HEADER,
            HeaderValue::from_static("secret-local-token"),
        );
        assert!(
            authorize_admin_control_with_token(
                &keyless_host,
                loopback_peer(),
                &valid_keyless,
                "POST /v1/models/switch",
                Some("secret-local-token"),
            )
            .is_ok()
        );
        assert_eq!(
            authorize_admin_control_with_token(
                &keyless_host,
                remote_peer(),
                &valid_keyless,
                "POST /v1/models/switch",
                Some("secret-local-token"),
            )
            .unwrap_err()
            .status(),
            StatusCode::FORBIDDEN
        );
        let mut proxied = valid_keyless.clone();
        proxied.insert("x-forwarded-for", HeaderValue::from_static("1.2.3.4"));
        assert_eq!(
            authorize_admin_control_with_token(
                &keyless_host,
                loopback_peer(),
                &proxied,
                "POST /v1/models/switch",
                Some("secret-local-token"),
            )
            .unwrap_err()
            .status(),
            StatusCode::FORBIDDEN
        );
        let mut wrong_tok = local_headers.clone();
        wrong_tok.insert(
            crate::runtime_settings::local_admin::HEADER,
            HeaderValue::from_static("wrong-token"),
        );
        assert_eq!(
            authorize_admin_control_with_token(
                &keyless_host,
                loopback_peer(),
                &wrong_tok,
                "POST /v1/models/switch",
                Some("secret-local-token"),
            )
            .unwrap_err()
            .status(),
            StatusCode::FORBIDDEN
        );

        // Auth-enabled host rejects read: and inference: tokens on unload & switch.
        let auth_host = host_with_scoped_auth();
        for tok in ["read-tok", "inf-tok"] {
            let resp = unload_model(
                State(Arc::clone(&auth_host)),
                ConnectInfo(loopback_peer()),
                bearer_headers(tok),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::FORBIDDEN, "unload for {tok}");
        }
    }

    #[tokio::test]
    async fn catalog_models_dir_override_blocks_read_scope_and_keyless_arbitrary_scans() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let sub = tmp.path().join("subdir");
        std::fs::create_dir_all(&sub).expect("mkdir sub");

        // Canonical root containment check allows subdirectories and rejects escapes.
        assert!(is_path_within_roots(&sub, &[tmp.path().to_path_buf()]));
        assert!(!is_path_within_roots(
            Path::new("/etc"),
            &[tmp.path().to_path_buf()]
        ));

        // Read-scoped API key cannot override models_dir to scan `/etc` (403).
        let auth_host = host_with_scoped_auth();
        let resp = catalog_models(
            State(Arc::clone(&auth_host)),
            ConnectInfo(loopback_peer()),
            bearer_headers("read-tok"),
            Query(CatalogQuery {
                models_dir: Some("/etc".to_string()),
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Read-scoped API key CAN call GET /v1/models/catalog without models_dir override.
        let resp = catalog_models(
            State(auth_host),
            ConnectInfo(loopback_peer()),
            bearer_headers("read-tok"),
            Query(CatalogQuery { models_dir: None }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Keyless caller without admin token cannot override models_dir to `/etc` (403).
        let keyless_host = Arc::new(ModelHost::empty());
        let mut local_headers = HeaderMap::new();
        local_headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8899"));
        let resp = catalog_models(
            State(keyless_host),
            ConnectInfo(loopback_peer()),
            local_headers,
            Query(CatalogQuery {
                models_dir: Some("/etc".to_string()),
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[test]
    fn is_already_loaded_handles_boot_auto_profile_mutations_and_override_diffs() {
        use clap::Parser as _;

        let tmp = tempfile::tempdir().expect("tempdir");
        let model_dir = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4");
        let draft_dir = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4-assistant");
        std::fs::create_dir_all(&model_dir).expect("mkdir model");
        std::fs::create_dir_all(&draft_dir).expect("mkdir draft");
        std::fs::write(model_dir.join("config.json"), "{}").expect("model cfg");
        std::fs::write(draft_dir.join("config.json"), "{}").expect("draft cfg");

        let mut live = crate::cli::ServeArgs::parse_from([
            "flux-cli",
            "--model-from-path",
            model_dir.to_str().expect("utf8"),
            "--dflash",
            "--draft-model",
            draft_dir.to_str().expect("utf8"),
            "--kv-cache-dtype",
            "bf16",
            "--no-tui",
        ]);
        // Simulate boot-time auto_profile mutations on live_args.
        live.dflash_gamma = Some(15);
        live.dflash_window_size = 2048;
        live.dflash_quantization = "nvfp4".to_string();

        let next = crate::cli::ServeArgs::parse_from([
            "flux-cli",
            model_dir.to_str().expect("utf8"),
            "--dflash",
            "--draft-model",
            draft_dir.to_str().expect("utf8"),
            "--kv-cache-dtype",
            "bf16",
        ]);
        let base_req = SwitchRequest {
            model: "Muse-Glimmer-1.5-30B-NVFP4".to_string(),
            models_dir: None,
            draft_model: None,
            max_seq_len: None,
            max_batch_size: None,
            kv_cache_dtype: None,
        };
        assert!(is_already_loaded_with_env(
            &live, &next, &model_dir, &base_req, None, None
        ));

        // Disabling drafter is a real switch.
        let mut next_no_draft = next.clone();
        next_no_draft.dflash = false;
        next_no_draft.draft_model = None;
        assert!(!is_already_loaded_with_env(
            &live,
            &next_no_draft,
            &model_dir,
            &base_req,
            None,
            None
        ));

        // Overriding max_seq_len is a real switch.
        let mut next_seq = next.clone();
        next_seq.max_seq_len = 65536;
        assert!(!is_already_loaded_with_env(
            &live, &next_seq, &model_dir, &base_req, None, None
        ));

        // Operator-owned ATLAS_KV_DTYPE=bf16 matches omitted req.kv_cache_dtype symmetrically
        // whether or not live_args.kv_cache_dtype was populated at boot.
        let mut next_default_kv = next.clone();
        next_default_kv.kv_cache_dtype = None;
        assert!(is_already_loaded_with_env(
            &live,
            &next_default_kv,
            &model_dir,
            &base_req,
            Some("bf16"),
            Some("bf16")
        ));

        let mut live_env_only_kv = live.clone();
        live_env_only_kv.kv_cache_dtype = None;
        assert!(
            is_already_loaded_with_env(
                &live_env_only_kv,
                &next_default_kv,
                &model_dir,
                &base_req,
                Some("bf16"),
                Some("bf16")
            ),
            "symmetric env ATLAS_KV_DTYPE=bf16 with omitted CLI must treat same model as already loaded"
        );

        let explicit_fp8_req = SwitchRequest {
            kv_cache_dtype: Some("fp8".to_string()),
            ..base_req.clone()
        };
        let mut next_explicit_fp8 = next.clone();
        next_explicit_fp8.kv_cache_dtype = Some("fp8".to_string());
        assert!(!is_already_loaded_with_env(
            &live,
            &next_explicit_fp8,
            &model_dir,
            &explicit_fp8_req,
            Some("bf16"),
            Some("bf16")
        ));
        assert!(
            !is_already_loaded_with_env(
                &live_env_only_kv,
                &next_explicit_fp8,
                &model_dir,
                &explicit_fp8_req,
                Some("bf16"),
                Some("bf16")
            ),
            "explicit fp8 request must NOT match live model running bf16 via ATLAS_KV_DTYPE"
        );

        // Profile-owned ATLAS_KV_DTYPE=bf16 that will not persist on re-exec (next_env=None)
        // must NOT falsely claim already_loaded when next defaults to fp8.
        assert!(!is_already_loaded_with_env(
            &live_env_only_kv,
            &next_default_kv,
            &model_dir,
            &base_req,
            Some("bf16"),
            None
        ));
    }

    #[test]
    fn mark_active_entries_prefers_canonical_path_over_duplicate_name() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir_a = tmp.path().join("root_a/Same-Model");
        let dir_b = tmp.path().join("root_b/Same-Model");
        std::fs::create_dir_all(&dir_a).expect("mkdir a");
        std::fs::create_dir_all(&dir_b).expect("mkdir b");

        let make_entry = |path: &Path| CatalogEntry {
            name: "Same-Model".to_string(),
            path: path.to_path_buf(),
            serve_spec: path.to_string_lossy().into_owned(),
            source: "local".to_string(),
            model_type: "muse_glimmer".to_string(),
            architectures: vec![],
            quant: "nvfp4".to_string(),
            size_bytes: 1024,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 6656,
            experts: 0,
            context: 32768,
            drafter_path: None,
            drafter_label: None,
            uncensored: false,
            active: false,
        };

        let mut entries = vec![make_entry(&dir_a), make_entry(&dir_b)];
        let canon_b = std::fs::canonicalize(&dir_b).expect("canon b");
        mark_active_entries(
            &mut entries,
            Some("Same-Model"),
            Some(dir_b.to_str().expect("utf8")),
            Some(&canon_b),
        );
        assert!(!entries[0].active, "non-matching path must stay inactive");
        assert!(entries[1].active, "matching canonical path must be active");

        // Fallback to name_matches only when no entry matched by canonical path.
        for e in &mut entries {
            e.active = false;
        }
        mark_active_entries(&mut entries, Some("Same-Model"), None, None);
        assert!(entries[0].active && entries[1].active);
    }
}
