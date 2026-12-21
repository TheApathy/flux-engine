// SPDX-License-Identifier: AGPL-3.0-only

//! Live HTTP model control endpoints:
//! - `GET  /v1/models/catalog` — unified local + HF cache catalog, drafter pairing, and live host status
//! - `POST /v1/models/unload` (and alias `POST /v1/models/offload`) — fail-closed offload to 0 GiB idle
//! - `POST /v1/models/switch` — fail-closed validated live model switch across a clean `exec` boundary

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use serde::{Deserialize, Serialize};

use crate::api::compact::openai_error_response;
use crate::main_modules::model_catalog::{self, CatalogEntry, DrafterEntry, DrafterSelection};
use crate::main_modules::model_host::ModelHost;
use crate::main_modules::model_swap::{self, SwitchSpec};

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
        for entry in &mut snapshot.models {
            let entry_canon =
                std::fs::canonicalize(&entry.path).unwrap_or_else(|_| entry.path.clone());
            let path_matches = active_canon.as_ref().is_some_and(|ac| ac == &entry_canon)
                || active_path.as_deref() == Some(entry.serve_spec.as_str());
            let name_matches = active_model
                .as_deref()
                .is_some_and(|am| am == entry.name || am == entry.serve_spec);
            if path_matches || name_matches {
                entry.active = true;
            }
        }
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
    Query(query): Query<CatalogQuery>,
) -> Response {
    let models_dir = query
        .models_dir
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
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
pub async fn unload_model(State(host): State<Arc<ModelHost>>) -> Response {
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

    let previous_model = host.live_model();
    let host_bg = Arc::clone(&host);
    if let Err(err) = std::thread::Builder::new()
        .name("atlas-offload".to_string())
        .spawn(move || {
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
    let already_loaded = host.current().is_some() && host.args().as_ref() == Some(&next_args);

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
    req: Result<Json<SwitchRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match req {
        Ok(r) => r,
        Err(err) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("Invalid request JSON: {err}"),
            );
        }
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

        let host = Arc::new(ModelHost::empty());
        let resp = catalog_models(
            State(host),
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
        let host = Arc::new(ModelHost::empty());
        let resp = unload_model(State(host)).await;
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

        let host = Arc::new(ModelHost::empty());

        // 1. Unknown model name -> 400 Bad Request
        let resp = switch_model(
            State(Arc::clone(&host)),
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
}
