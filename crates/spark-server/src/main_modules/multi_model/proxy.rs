// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-buffering HTTP/1.1 loopback reverse proxy and worker probe helpers.
//!
//! Uses `hyper 1` directly over loopback `TcpStream` (`TCP_NODELAY` enabled) so
//! SSE `text/event-stream` tokens stream frame-by-frame to clients with
//! sub-millisecond overhead and zero intermediate response buffering.

use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use tokio::net::TcpStream;

use crate::api::compact::openai_error_response;

/// RFC 9110 hop-by-hop headers stripped when forwarding requests and responses.
const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
];

fn is_hop_by_hop(name: &HeaderName) -> bool {
    let lower = name.as_str();
    HOP_BY_HOP_HEADERS
        .iter()
        .any(|h| h.eq_ignore_ascii_case(lower))
}

fn copy_forwarded_headers(src: &HeaderMap, dst: &mut HeaderMap, strip_auth: bool) {
    // Also honor any header names listed in the `Connection` header per RFC 9110 §7.6.1.
    let connection_tokens: Vec<String> = src
        .get_all("connection")
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .map(|tok| tok.trim().to_ascii_lowercase())
        .filter(|tok| !tok.is_empty())
        .collect();

    for (name, value) in src {
        if is_hop_by_hop(name)
            || (strip_auth
                && (name.as_str().eq_ignore_ascii_case("authorization")
                    || name.as_str().eq_ignore_ascii_case("x-api-key")
                    || name.as_str().eq_ignore_ascii_case("x-flux-admin-token")))
            || connection_tokens
                .iter()
                .any(|t| t.eq_ignore_ascii_case(name.as_str()))
        {
            continue;
        }
        dst.append(name.clone(), value.clone());
    }
}

/// Forward an HTTP request with a pre-read body to a loopback worker on
/// `127.0.0.1:<worker_port>` and stream the worker's response directly back.
///
/// Strips client auth headers and injects the worker's per-boot internal
/// bearer secret so local users cannot bypass the control plane.
pub(crate) async fn forward_to_worker(
    worker_port: u16,
    worker_token: Option<&str>,
    method: Method,
    uri: &Uri,
    headers: &HeaderMap,
    body: Bytes,
) -> Response {
    let addr = format!("127.0.0.1:{worker_port}");
    let stream = match TcpStream::connect(&addr).await {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(
                worker_port,
                error = %err,
                "multi-model proxy failed to connect to worker"
            );
            return openai_error_response(
                StatusCode::BAD_GATEWAY,
                format!("resident model worker on port {worker_port} is unreachable: {err}"),
            );
        }
    };
    let _ = stream.set_nodelay(true);

    let io = TokioIo::new(stream);
    let (mut sender, conn) = match http1::handshake(io).await {
        Ok(pair) => pair,
        Err(err) => {
            tracing::warn!(
                worker_port,
                error = %err,
                "multi-model proxy HTTP/1.1 handshake failed"
            );
            return openai_error_response(
                StatusCode::BAD_GATEWAY,
                format!("worker HTTP handshake failed on port {worker_port}: {err}"),
            );
        }
    };

    tokio::spawn(async move {
        if let Err(err) = conn.await {
            tracing::debug!(worker_port, error = %err, "worker proxy connection closed");
        }
    });

    let path_and_query = uri.path_and_query().map(|pq| pq.as_str()).unwrap_or("/");
    let mut req_builder = hyper::Request::builder().method(method).uri(path_and_query);
    if let Some(req_headers) = req_builder.headers_mut() {
        copy_forwarded_headers(headers, req_headers, true);
        if let Ok(host_val) = HeaderValue::from_str(&addr) {
            req_headers.insert(hyper::header::HOST, host_val);
        }
        if let Some(tok) = worker_token
            && let Ok(auth_val) = HeaderValue::from_str(&format!("Bearer {tok}"))
        {
            req_headers.insert(hyper::header::AUTHORIZATION, auth_val);
        }
        // Explicitly set content-length for exact-body POST/PUT forwarding.
        if !body.is_empty()
            && let Ok(cl) = HeaderValue::from_str(&body.len().to_string())
        {
            req_headers.insert(hyper::header::CONTENT_LENGTH, cl);
        }
    }

    let upstream_req = match req_builder.body(Full::new(body)) {
        Ok(r) => r,
        Err(err) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to construct upstream request: {err}"),
            );
        }
    };

    let upstream_resp = match sender.send_request(upstream_req).await {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(
                worker_port,
                error = %err,
                "multi-model proxy upstream send failed"
            );
            return openai_error_response(
                StatusCode::BAD_GATEWAY,
                format!("worker request failed on port {worker_port}: {err}"),
            );
        }
    };

    let status = upstream_resp.status();
    let mut resp_builder = Response::builder().status(status);
    if let Some(out_headers) = resp_builder.headers_mut() {
        copy_forwarded_headers(upstream_resp.headers(), out_headers, false);
    }

    // Stream the `hyper::body::Incoming` directly into `axum::body::Body`
    // without buffering, preserving real-time SSE token delivery.
    let body_stream = Body::new(upstream_resp.into_body());
    match resp_builder.body(body_stream) {
        Ok(resp) => resp,
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to build proxy response: {err}"),
        )
            .into_response(),
    }
}

/// Probe `GET http://127.0.0.1:<port>/health` with a short timeout.
pub(crate) async fn probe_worker_health(port: u16, timeout: Duration) -> bool {
    let fut = async {
        let addr = format!("127.0.0.1:{port}");
        let stream = TcpStream::connect(&addr).await.ok()?;
        let _ = stream.set_nodelay(true);
        let (mut sender, conn) = http1::handshake(TokioIo::new(stream)).await.ok()?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = hyper::Request::builder()
            .method(Method::GET)
            .uri("/health")
            .header(hyper::header::HOST, &addr)
            .body(Full::new(Bytes::new()))
            .ok()?;
        let resp = sender.send_request(req).await.ok()?;
        let ok = resp.status() == StatusCode::OK;
        let _ = resp.into_body().collect().await;
        Some(ok)
    };
    tokio::time::timeout(timeout, fut)
        .await
        .ok()
        .flatten()
        .unwrap_or(false)
}

/// Confirm the worker listening on `127.0.0.1:<port>` actually serves
/// `expected_model` (authenticated with `worker_token`), guarding against a
/// racing process binding the ephemeral port after release.
pub(crate) async fn probe_worker_model_identity(
    port: u16,
    worker_token: Option<&str>,
    expected_model: &str,
    timeout: Duration,
) -> bool {
    let fut = async {
        let addr = format!("127.0.0.1:{port}");
        let stream = TcpStream::connect(&addr).await.ok()?;
        let _ = stream.set_nodelay(true);
        let (mut sender, conn) = http1::handshake(TokioIo::new(stream)).await.ok()?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut builder = hyper::Request::builder()
            .method(Method::GET)
            .uri("/v1/models")
            .header(hyper::header::HOST, &addr);
        if let Some(tok) = worker_token {
            builder = builder.header(hyper::header::AUTHORIZATION, format!("Bearer {tok}"));
        }
        let req = builder.body(Full::new(Bytes::new())).ok()?;
        let resp = sender.send_request(req).await.ok()?;
        if resp.status() != StatusCode::OK {
            return Some(false);
        }
        let body = resp.into_body().collect().await.ok()?.to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).ok()?;
        let matches = json
            .get("data")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|arr| {
                arr.iter().any(|m| {
                    m.get("id").and_then(serde_json::Value::as_str) == Some(expected_model)
                })
            });
        Some(matches)
    };
    tokio::time::timeout(timeout, fut)
        .await
        .ok()
        .flatten()
        .unwrap_or(false)
}

/// Send a tiny 4-token warmup chat completion to `127.0.0.1:<port>` so any
/// lazy weight caches (e.g. Qwen4 FP8 weight cache) and CUDA graphs materialize
/// BEFORE admitting the next co-resident model.
///
/// Returns `Ok(())` only on HTTP 2xx; any transport, auth, or timeout failure
/// returns `Err(...)` so the caller fails closed instead of publishing a broken slot.
pub(crate) async fn run_worker_warmup(
    port: u16,
    worker_token: Option<&str>,
    model_name: &str,
    timeout: Duration,
) -> anyhow::Result<()> {
    let fut = async {
        let addr = format!("127.0.0.1:{port}");
        let stream = TcpStream::connect(&addr)
            .await
            .map_err(|e| anyhow::anyhow!("warmup connect to {addr}: {e}"))?;
        let _ = stream.set_nodelay(true);
        let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
            .await
            .map_err(|e| anyhow::anyhow!("warmup HTTP handshake to {addr}: {e}"))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let payload = serde_json::json!({
            "model": model_name,
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": false,
        });
        let bytes = Bytes::from(serde_json::to_vec(&payload)?);
        let mut builder = hyper::Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(hyper::header::HOST, &addr)
            .header(hyper::header::CONTENT_TYPE, "application/json")
            .header(hyper::header::CONTENT_LENGTH, bytes.len());
        if let Some(tok) = worker_token {
            builder = builder.header(hyper::header::AUTHORIZATION, format!("Bearer {tok}"));
        }
        let req = builder.body(Full::new(bytes))?;
        let resp = sender
            .send_request(req)
            .await
            .map_err(|e| anyhow::anyhow!("warmup request to {addr}: {e}"))?;
        let status = resp.status();
        let body = resp
            .into_body()
            .collect()
            .await
            .map(|c| c.to_bytes())
            .unwrap_or_default();
        if !status.is_success() {
            let snippet = String::from_utf8_lossy(&body);
            anyhow::bail!("warmup returned HTTP {status}: {snippet}");
        }
        Ok(())
    };
    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| anyhow::anyhow!("warmup timed out after {}s", timeout.as_secs()))?
}
