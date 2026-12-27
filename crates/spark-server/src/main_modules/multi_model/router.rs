// SPDX-License-Identifier: AGPL-3.0-only

//! Single-port production HTTP control plane and model-routed streaming proxy
//! for native multi-model serving.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::Router;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::middleware::Next;
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use serde::{Deserialize, Serialize};

use super::config::HttpLoadSlotRequest;
use super::proxy::forward_to_worker;
use super::supervisor::{LoadSlotError, MultiModelSupervisor, ResolveError};
use crate::api::compact::openai_error_response;
use crate::auth::{AuthOutcome, TokenScope, extract_presented_token};
use crate::main_modules::serve_router::build_cors_layer;
use crate::runtime_settings::handlers::WriteGate;

/// Lightweight extractor peeking ONLY `"model"` or `"name"` (Ollama `/api/show`)
/// without re-serializing or mutating the forwarded request bytes.
#[derive(Debug, Deserialize)]
struct ModelRoutePeek {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

/// Optional JSON request body for `POST /v1/models/unload` / `/v1/models/offload`.
#[derive(Debug, Default, Deserialize)]
struct UnloadRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    all: bool,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    mode: &'static str,
    default_model: Option<String>,
    models: Vec<super::supervisor::SlotStatus>,
    mem_available_mib: Option<u64>,
    mem_total_mib: Option<u64>,
    mem_floor_mib: u64,
}

/// Build the complete Axum router backed by `supervisor` (exposed for
/// integration tests as well as production serving).
pub(crate) fn build_router(supervisor: Arc<MultiModelSupervisor>) -> Router {
    let cors = build_cors_layer();
    let catch_panic = tower_http::catch_panic::CatchPanicLayer::new();
    let body_limit = std::env::var("FLUX_MAX_BODY_BYTES")
        .or_else(|_| std::env::var("ATLAS_MAX_BODY_BYTES"))
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(128 * 1024 * 1024);

    Router::new()
        // OpenAI & Ollama model discovery
        .route("/v1/models", get(list_models))
        .route("/v1/models/catalog", get(catalog_models))
        .route("/v1/models/load", post(load_model))
        .route("/v1/models/unload", post(unload_model))
        .route("/v1/models/offload", post(unload_model))
        .route("/v1/models/{*model_id}", get(get_model))
        .route("/api/tags", get(ollama_tags))
        // Model-routed streaming inference & tokenization endpoints
        .route("/v1/chat/completions", post(proxy_by_model))
        .route("/v1/completions", post(proxy_by_model))
        .route("/v1/responses", post(proxy_by_model))
        .route("/v1/messages", post(proxy_by_model))
        .route("/v1/messages/count_tokens", post(proxy_by_model))
        .route("/v1/apply-template", post(proxy_by_model))
        .route("/tokenize", post(proxy_by_model))
        .route("/detokenize", post(proxy_by_model))
        .route("/api/chat", post(proxy_by_model))
        .route("/api/show", post(proxy_by_model))
        // Host telemetry, health, and version
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/health/live", get(health_live))
        .route("/v1/memory", get(memory_telemetry))
        .route("/version", get(version))
        .layer(axum::extract::DefaultBodyLimit::max(body_limit))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&supervisor),
            multi_model_auth_middleware,
        ))
        .layer(cors)
        .layer(catch_panic)
        .with_state(supervisor)
}

/// Bind `bind:port`, serve the multi-model router with `TCP_NODELAY`, and shut
/// down gracefully on `SIGINT` / `SIGTERM`.
pub(crate) async fn bind_and_serve(
    supervisor: Arc<MultiModelSupervisor>,
    bind: &str,
    port: u16,
) -> Result<()> {
    supervisor.set_bound(bind.to_string(), port);
    let app = build_router(Arc::clone(&supervisor));
    let addr = format!("{bind}:{port}");

    if bind == "0.0.0.0" {
        tracing::warn!(
            "Flux multi-model control plane listening on {addr} — reachable across the network. \
             Pass --bind 127.0.0.1 or enable --require-auth behind TLS."
        );
    } else {
        tracing::info!("Flux multi-model control plane listening on {addr} (loopback)");
    }

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    let loaded_names: Vec<String> = supervisor
        .list_slots()
        .into_iter()
        .map(|s| s.name)
        .collect();
    tracing::info!(
        addr = %addr,
        models = ?loaded_names,
        default_model = ?supervisor.default_model_name(),
        mem_floor_mib = supervisor.floor_mib(),
        "MULTI_MODEL_CONTROL_PLANE_READY"
    );

    let shutdown_signal = async {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        #[cfg(unix)]
        let terminate = async {
            if let Ok(mut sig) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                let _ = sig.recv().await;
            }
        };
        #[cfg(not(unix))]
        let terminate = std::future::pending::<()>();
        tokio::select! {
            () = ctrl_c => {},
            () = terminate => {},
        }
        tracing::info!("Shutdown signal received — draining multi-model control plane");
    };

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal)
    .await?;

    Ok(())
}

/// Process-level bearer/API-key enforcement matching single-model `require_auth_middleware`.
async fn multi_model_auth_middleware(
    State(supervisor): State<Arc<MultiModelSupervisor>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(auth_cfg) = supervisor.auth() else {
        return next.run(req).await;
    };
    let path = req.uri().path();
    let is_public_probe = matches!(path, "/health" | "/ready" | "/health/live" | "/version");
    if is_public_probe {
        return next.run(req).await;
    }

    let required_scope = if matches!(
        path,
        "/v1/models/load" | "/v1/models/unload" | "/v1/models/offload"
    ) {
        TokenScope::Admin
    } else {
        TokenScope::Inference
    };

    let Some(presented) = extract_presented_token(req.headers()) else {
        return openai_error_response(
            StatusCode::UNAUTHORIZED,
            "Missing Authorization: Bearer or x-api-key header".to_string(),
        );
    };
    match auth_cfg.authorize(presented.as_bytes(), required_scope) {
        AuthOutcome::Allowed => next.run(req).await,
        AuthOutcome::InvalidToken => openai_error_response(
            StatusCode::UNAUTHORIZED,
            "Invalid bearer token or API key".to_string(),
        ),
        AuthOutcome::Forbidden { required } => openai_error_response(
            StatusCode::FORBIDDEN,
            format!(
                "API key lacks required '{}' scope for {path}",
                required.as_str()
            ),
        ),
    }
}

fn authorize_admin_request(
    supervisor: &MultiModelSupervisor,
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
    route: &str,
) -> Result<(), Box<Response>> {
    // When API keys are configured, `multi_model_auth_middleware` already verified `TokenScope::Admin`.
    if supervisor.auth().is_some() {
        return Ok(());
    }
    let peer_addr = peer.unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], 0)));
    let gate = WriteGate {
        api_key_configured: false,
        peer: peer_addr,
        headers,
        bound: supervisor.bound().map(|(addr, _)| addr),
        admin_token: crate::runtime_settings::local_admin::current(),
    };
    gate.authorize_route(route).map_err(Box::new)
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn list_models(
    State(supervisor): State<Arc<MultiModelSupervisor>>,
) -> Json<serde_json::Value> {
    let created = unix_now_secs();
    let data: Vec<serde_json::Value> = supervisor
        .list_slots()
        .into_iter()
        .map(|slot| {
            serde_json::json!({
                "id": slot.name,
                "object": "model",
                "created": created,
                "owned_by": "flux-engine",
                "root": slot.path,
                "max_model_len": slot.max_seq_len,
                "default": slot.default,
                "dflash": slot.dflash,
                "kv_cache_dtype": slot.kv_cache_dtype,
                "status": slot.status,
            })
        })
        .collect();
    Json(serde_json::json!({
        "object": "list",
        "data": data,
    }))
}

async fn catalog_models(
    State(supervisor): State<Arc<MultiModelSupervisor>>,
) -> Json<serde_json::Value> {
    let slots = supervisor.list_slots();
    let mem = supervisor.host_memory();
    let default_name = supervisor.default_model_name();
    let default_slot = default_name
        .as_deref()
        .and_then(|d| slots.iter().find(|s| s.name == d))
        .or_else(|| slots.first());
    Json(serde_json::json!({
        "status": if slots.is_empty() { "idle" } else { "serving" },
        "mode": "multi-model",
        "active_model": default_slot.map(|s| s.name.clone()),
        "active_path": default_slot.map(|s| s.path.clone()),
        "active_drafter": default_slot.and_then(|s| s.draft_model.clone()),
        "mem_available_mib": mem.map(|m| m.mem_available_mib),
        "mem_total_mib": mem.map(|m| m.mem_total_mib),
        "resident_models": slots,
        "models": [],
        "drafters": [],
    }))
}

async fn get_model(
    State(supervisor): State<Arc<MultiModelSupervisor>>,
    Path(model_id): Path<String>,
) -> Response {
    let id = model_id.trim_start_matches('/');
    let Some(slot) = supervisor.get_slot(id) else {
        let available: Vec<String> = supervisor
            .list_slots()
            .into_iter()
            .map(|s| s.name)
            .collect();
        return openai_error_response(
            StatusCode::NOT_FOUND,
            format!("model {id:?} is not loaded (available: {available:?})"),
        );
    };
    Json(serde_json::json!({
        "id": slot.name,
        "object": "model",
        "created": unix_now_secs(),
        "owned_by": "flux-engine",
        "root": slot.path,
        "max_model_len": slot.max_seq_len,
        "default": slot.default,
        "dflash": slot.dflash,
        "kv_cache_dtype": slot.kv_cache_dtype,
        "status": slot.status,
    }))
    .into_response()
}

async fn ollama_tags(
    State(supervisor): State<Arc<MultiModelSupervisor>>,
) -> Json<serde_json::Value> {
    let models: Vec<serde_json::Value> = supervisor
        .list_slots()
        .into_iter()
        .map(|slot| {
            serde_json::json!({
                "name": slot.name,
                "model": slot.name,
                "details": {
                    "format": "safetensors",
                    "family": "flux-engine",
                    "max_model_len": slot.max_seq_len,
                }
            })
        })
        .collect();
    Json(serde_json::json!({ "models": models }))
}

async fn health(State(supervisor): State<Arc<MultiModelSupervisor>>) -> Response {
    let slots = supervisor.list_slots();
    let mem = supervisor.host_memory();
    let shutting_down = supervisor.is_shutting_down();
    let default_name = supervisor.default_model_name();
    // A9: Fail /health (503 degraded) if the default slot is unhealthy or all loaded slots are unhealthy.
    let default_unhealthy = default_name
        .as_deref()
        .and_then(|d| slots.iter().find(|s| s.name == d))
        .is_some_and(|s| !s.healthy);
    let all_unhealthy = !slots.is_empty() && slots.iter().all(|s| !s.healthy);
    let degraded = default_unhealthy || all_unhealthy;

    let status_code = if shutting_down || degraded {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    let status_str = if shutting_down {
        "shutting_down"
    } else if degraded {
        "degraded"
    } else if slots.is_empty() {
        "idle"
    } else {
        "ready"
    };
    (
        status_code,
        Json(HealthResponse {
            status: status_str,
            mode: "multi-model",
            default_model: default_name,
            models: slots,
            mem_available_mib: mem.map(|m| m.mem_available_mib),
            mem_total_mib: mem.map(|m| m.mem_total_mib),
            mem_floor_mib: supervisor.floor_mib(),
        }),
    )
        .into_response()
}

async fn ready(State(supervisor): State<Arc<MultiModelSupervisor>>) -> Response {
    let slots = supervisor.list_slots();
    if supervisor.is_shutting_down() || slots.is_empty() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": if supervisor.is_shutting_down() { "shutting_down" } else { "not_ready" },
                "mode": "multi-model",
                "loaded_models": slots.len(),
            })),
        )
            .into_response();
    }
    health(State(supervisor)).await
}

async fn health_live() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok", "mode": "multi-model" }))
}

async fn version() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "engine": "flux-engine",
        "version": env!("CARGO_PKG_VERSION"),
        "mode": "multi-model",
    }))
}

async fn memory_telemetry(
    State(supervisor): State<Arc<MultiModelSupervisor>>,
) -> Json<serde_json::Value> {
    let mem = supervisor.host_memory();
    Json(serde_json::json!({
        "mode": "multi-model",
        "mem_floor_mib": supervisor.floor_mib(),
        "host_memory": mem,
        "models": supervisor.list_slots(),
    }))
}

/// Core model-routed proxy handler: peeks `"model"` (or Ollama `"name"`) from
/// the raw JSON bytes, resolves the resident worker, and streams the response.
async fn proxy_by_model(
    State(supervisor): State<Arc<MultiModelSupervisor>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if supervisor.is_shutting_down() {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server is shutting down".to_string(),
        );
    }

    let requested_model: Option<String> = if body.is_empty() {
        None
    } else {
        match serde_json::from_slice::<ModelRoutePeek>(&body) {
            Ok(peek) => peek.model.or(peek.name),
            Err(err) => {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("invalid JSON request body: {err}"),
                );
            }
        }
    };

    let (_resolved_name, worker_port, worker_token) =
        match supervisor.resolve_worker(requested_model.as_deref()) {
            Ok(target) => target,
            Err(ResolveError::NoModelsLoaded) => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(serde_json::json!({
                        "error": {
                            "message": crate::error_hints::message_with_hint(
                                "no model is loaded",
                                "model_not_loaded",
                            ),
                            "type": "model_not_loaded",
                            "hint": crate::error_hints::hint_for("model_not_loaded"),
                        }
                    })),
                )
                    .into_response();
            }
            Err(ResolveError::NotFound {
                requested,
                available,
            }) => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({
                        "error": {
                            "message": format!(
                                "model '{requested}' is not loaded; available resident models: {}",
                                available.join(", ")
                            ),
                            "type": "model_not_found",
                            "code": "model_not_found",
                            "available_models": available,
                        }
                    })),
                )
                    .into_response();
            }
        };

    forward_to_worker(
        worker_port,
        worker_token.as_deref(),
        method,
        &uri,
        &headers,
        body,
    )
    .await
}

/// Admin-gated `POST /v1/models/load`: co-load a new model slot without
/// disturbing existing resident models.
///
/// Security (A5): Deserializes strictly via [`HttpLoadSlotRequest`]
/// (`deny_unknown_fields`, no `binary`/`env`/`extra_args`) and enforces
/// canonical model-root containment on both `path` and `draft_model`.
async fn load_model(
    State(supervisor): State<Arc<MultiModelSupervisor>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = authorize_admin_request(&supervisor, Some(peer), &headers, "/v1/models/load")
    {
        return *resp;
    }

    let req: HttpLoadSlotRequest = match serde_json::from_slice(&body) {
        Ok(s) => s,
        Err(err) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("invalid model load specification JSON: {err}"),
            );
        }
    };

    if let Err(msg) = supervisor.validate_http_model_path(&req.path, "path") {
        return openai_error_response(StatusCode::FORBIDDEN, msg);
    }
    if let Some(ref draft) = req.draft_model
        && let Err(msg) = supervisor.validate_http_model_path(draft, "draft_model")
    {
        return openai_error_response(StatusCode::FORBIDDEN, msg);
    }

    let spec = req.into_slot_spec();
    match supervisor.load_slot(spec).await {
        Ok(outcome) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "loaded",
                "slot": outcome.slot,
                "admission": outcome.admission,
                "load_secs": outcome.load_secs,
                "warmed_up": outcome.warmed_up,
                "mem_before_mib": outcome.mem_before_mib,
                "mem_after_mib": outcome.mem_after_mib,
                "measured_drop_mib": outcome.measured_drop_mib,
                "models": supervisor.list_slots(),
            })),
        )
            .into_response(),
        Err(LoadSlotError::DuplicateName(name)) => openai_error_response(
            StatusCode::CONFLICT,
            format!("model '{name}' is already loaded"),
        ),
        Err(LoadSlotError::MaxModelsReached { current, max }) => openai_error_response(
            StatusCode::CONFLICT,
            format!("resident model limit reached ({current}/{max})"),
        ),
        Err(LoadSlotError::Validation(msg)) => openai_error_response(StatusCode::BAD_REQUEST, msg),
        Err(LoadSlotError::ShuttingDown) => openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server is shutting down".to_string(),
        ),
        Err(LoadSlotError::AdmissionRefused(err)) => (
            StatusCode::INSUFFICIENT_STORAGE,
            Json(serde_json::json!({
                "error": {
                    "message": err.to_string(),
                    "type": "uma_admission_refused",
                    "code": "insufficient_memory",
                    "admission": err,
                }
            })),
        )
            .into_response(),
        Err(LoadSlotError::Runtime(err)) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to load model worker (sibling models untouched): {err:#}"),
        ),
    }
}

/// Admin-gated `POST /v1/models/unload` (and `/v1/models/offload`):
/// - With `{"model": "<name>"}`: unloads ONLY that model while siblings stay live.
/// - With empty body or `{"all": true}`: unloads all models to 0 GiB idle.
async fn unload_model(
    State(supervisor): State<Arc<MultiModelSupervisor>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) =
        authorize_admin_request(&supervisor, Some(peer), &headers, "/v1/models/unload")
    {
        return *resp;
    }

    let req: UnloadRequest = if body.is_empty() {
        UnloadRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(parsed) => parsed,
            Err(err) => {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("invalid unload request JSON: {err}"),
                );
            }
        }
    };

    if let Some(target) = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !req.all
    {
        return match supervisor.unload_slot(target).await {
            Ok(true) => (
                StatusCode::OK,
                Json(serde_json::json!({
                    "status": "unloaded",
                    "unloaded": [target],
                    "remaining_models": supervisor.list_slots(),
                    "mem_available_mib": supervisor.host_memory().map(|m| m.mem_available_mib),
                })),
            )
                .into_response(),
            Ok(false) => openai_error_response(
                StatusCode::NOT_FOUND,
                format!("model '{target}' is not currently loaded"),
            ),
            Err(err) => openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to unload model '{target}': {err:#}"),
            ),
        };
    }

    let unloaded = supervisor.unload_all().await;
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "status": "idle",
            "unloaded": unloaded,
            "remaining_models": supervisor.list_slots(),
            "mem_available_mib": supervisor.host_memory().map(|m| m.mem_available_mib),
        })),
    )
        .into_response()
}
