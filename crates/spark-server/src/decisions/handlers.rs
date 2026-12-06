// SPDX-License-Identifier: AGPL-3.0-only

//! Axum HTTP handlers and single-pass zero-decode scheduler execution for
//! `POST /v1/decisions`, `POST /v1/systemone`, `POST /decisions`, and `POST /systemone`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use serde_json::Value;

use super::scoring::{build_rubric_messages, recommended_top_logprobs, score_question_step};
use super::types::{
    DecisionAnswer, DecisionResponse, DecisionUsage, DecisionValidationError, NamedQuestion,
    ValidatedDecisionRequest,
};
use crate::AppState;
use crate::api::inference_impl::try_admit_scheduler;
use crate::api::inference_types::{InferenceRequest, TokenLogprobs};
use crate::main_modules::middleware::evaluate_auth;
use crate::main_modules::model_host::{CurrentModel, ModelHost};

/// Default per-question scheduler deadline when `AppState.request_timeout == 0`.
const DEFAULT_DECISION_TIMEOUT_SECS: u64 = 60;

/// Build an OpenAI-shaped HTTP error response with `Retry-After` headers on 429/503.
#[must_use]
pub fn openai_status_error_response(
    status: StatusCode,
    message: impl Into<String>,
    param: Option<&str>,
    code: Option<&str>,
) -> Response {
    let error_type = match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_exceeded",
        _ => "server_error",
    };
    let body = serde_json::json!({
        "error": {
            "message": message.into(),
            "type": error_type,
            "param": param,
            "code": code,
        }
    });
    let mut resp = (status, Json(body)).into_response();
    let retry_after = match status {
        StatusCode::TOO_MANY_REQUESTS => Some("1"),
        StatusCode::SERVICE_UNAVAILABLE => Some("5"),
        _ => None,
    };
    if let Some(secs) = retry_after {
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static(secs));
    }
    resp
}

fn model_not_loaded_response() -> Response {
    (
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
        .into_response()
}

/// Detect whether a raw JSON payload targets the legacy Flare (`questions` array
/// without `state`) or flat `choices` (`choices` array without `state` or `questions`)
/// wire contracts served on `/v1/decisions`.
fn is_legacy_flare_or_flat_payload(bytes: &[u8]) -> bool {
    let Ok(Value::Object(obj)) = serde_json::from_slice::<Value>(bytes) else {
        return false;
    };
    if obj.contains_key("state") {
        return false;
    }
    if obj.get("questions").is_some_and(Value::is_array)
        && (obj.contains_key("input")
            || obj.contains_key("messages")
            || obj.contains_key("prompt")
            || obj.contains_key("token_logprobs"))
    {
        return true;
    }
    !obj.contains_key("questions") && obj.get("choices").is_some_and(Value::is_array)
}

fn check_host_auth(host: &ModelHost, headers: &HeaderMap) -> Result<(), Response> {
    let Some(auth_cfg) = host.auth() else {
        return Ok(());
    };
    evaluate_auth(&auth_cfg, &Method::POST, "/v1/decisions", headers)
        .map_err(|(status, body)| (status, Json(body)).into_response())
}

/// `POST /v1/decisions` and `POST /decisions` handler.
///
/// Serves the TypeSafe System One calibrated decision rubric API, while
/// delegating legacy Flare array / flat `choices` payloads (when `state` is
/// absent) to the compatibility handler.
pub async fn decisions_handler(
    State(host): State<Arc<ModelHost>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = check_host_auth(&host, &headers) {
        return resp;
    }
    if is_legacy_flare_or_flat_payload(&body) {
        let Some(state) = host.current() else {
            return model_not_loaded_response();
        };
        return crate::api::decisions_endpoint(CurrentModel(state), body).await;
    }
    let validated = match ValidatedDecisionRequest::from_json_bytes(&body) {
        Ok(req) => req,
        Err(err) => return err.into_openai_response(),
    };
    let Some(state) = host.current() else {
        return model_not_loaded_response();
    };
    execute_validated_decisions(&state, validated).await
}

/// `POST /v1/systemone` and `POST /systemone` strict TypeSafe System One handler.
pub async fn systemone_handler(
    State(host): State<Arc<ModelHost>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = check_host_auth(&host, &headers) {
        return resp;
    }
    let validated = match ValidatedDecisionRequest::from_json_bytes(&body) {
        Ok(req) => req,
        Err(err) => return err.into_openai_response(),
    };
    let Some(state) = host.current() else {
        return model_not_loaded_response();
    };
    execute_validated_decisions(&state, validated).await
}

/// Validate raw JSON bytes and execute a System One decision request against `state`.
pub async fn execute_systemone_with_state(state: &Arc<AppState>, body: &[u8]) -> Response {
    let validated = match ValidatedDecisionRequest::from_json_bytes(body) {
        Ok(req) => req,
        Err(err) => return err.into_openai_response(),
    };
    execute_validated_decisions(state, validated).await
}

/// Execute a validated System One decision request via single-pass zero-decode
/// logprobs (`max_tokens = 1`, `temperature = 0.0`, `enable_thinking = false`),
/// reporting `output_tokens = 0`.
pub async fn execute_validated_decisions(
    state: &Arc<AppState>,
    req: ValidatedDecisionRequest,
) -> Response {
    let mut answers: BTreeMap<String, DecisionAnswer> = BTreeMap::new();
    let mut sum_prompt_tokens: usize = 0;

    for named_q in &req.questions {
        let (step, prompt_len) = match run_single_pass_question(state, &req.state, named_q).await {
            Ok(pair) => pair,
            Err(resp) => return resp,
        };
        sum_prompt_tokens = sum_prompt_tokens.saturating_add(prompt_len);
        let answer = match score_question_step(&state.tokenizer, &named_q.question, &step) {
            Ok(ans) => ans,
            Err(msg) => {
                let param = format!("questions.{}", named_q.name);
                return openai_status_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    msg,
                    Some(&param),
                    None,
                );
            }
        };
        answers.insert(named_q.name.clone(), answer);
    }

    let response = DecisionResponse {
        object: "decisions".to_string(),
        model: state.model_name.clone(),
        answers: answers.clone(),
        decisions: answers,
        usage: DecisionUsage {
            input_tokens: sum_prompt_tokens,
            output_tokens: 0,
        },
    };
    (StatusCode::OK, Json(response)).into_response()
}

fn render_rubric_prompt_tokens(
    state: &AppState,
    messages: &[Value],
    question_name: &str,
) -> Result<Vec<u32>, DecisionValidationError> {
    let param = format!("questions.{question_name}");
    if state.dsv41 {
        let wire = serde_json::json!({
            "messages": messages,
            "enable_thinking": false,
        });
        let rendered = crate::dsv41::request::render_request(&wire)
            .map_err(|e| DecisionValidationError::new(e.message, Some(&param)))?;
        let escaped = state
            .tokenizer
            .escape_for_render(std::slice::from_ref(&wire));
        let prompt = if escaped.count() == 0 {
            rendered.prompt
        } else {
            crate::dsv41::request::render_request(&escaped.messages[0])
                .map_err(|e| DecisionValidationError::new(e.message, Some(&param)))?
                .prompt
        };
        state
            .tokenizer
            .encode_rendered(&prompt, &escaped)
            .map_err(|e| {
                DecisionValidationError::new(format!("tokenization failed: {e}"), Some(&param))
            })
    } else {
        state
            .tokenizer
            .apply_chat_template_openai_with_options(
                messages,
                None,
                false,
                state.behavior.disable_tool_steering,
                Some("none"),
                Some(false),
            )
            .map_err(|e| {
                DecisionValidationError::new(
                    format!("chat template rendering failed: {e}"),
                    Some(&param),
                )
            })
    }
}

async fn run_single_pass_question(
    state: &Arc<AppState>,
    state_text: &str,
    named_q: &NamedQuestion,
) -> Result<(TokenLogprobs, usize), Response> {
    let messages = build_rubric_messages(state_text, named_q);
    let prompt_tokens = render_rubric_prompt_tokens(state, &messages, &named_q.name)
        .map_err(DecisionValidationError::into_openai_response)?;

    let prompt_len = prompt_tokens.len();
    if prompt_len >= state.max_seq_len {
        return Err(DecisionValidationError::with_code(
            format!(
                "rubric prompt length {prompt_len} exceeds model max_seq_len {}",
                state.max_seq_len
            ),
            Some("state"),
            "context_length_exceeded",
        )
        .into_openai_response());
    }

    let session_hash = crate::session_manager::compute_session_hash(&prompt_tokens);
    let timeout_secs = if state.request_timeout > 0 {
        u64::from(state.request_timeout)
    } else {
        DEFAULT_DECISION_TIMEOUT_SECS
    };
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let top_logprobs = recommended_top_logprobs(&named_q.question);
    let (response_tx, response_rx) = tokio::sync::oneshot::channel();

    let infer_req = InferenceRequest::Blocking {
        prompt_tokens,
        session_hash,
        image_pixels: Vec::new(),
        max_tokens: 1,
        min_tokens: 0,
        ignore_eos: true,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        top_n_sigma: 0.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        dry_multiplier: 0.0,
        dry_base: 1.75,
        dry_allowed_length: 2,
        lz_penalty: 0.0,
        logit_bias: Vec::new(),
        stop_tokens: Vec::new(),
        enable_thinking: false,
        thinking_budget: Some(0),
        require_tool_call: false,
        suppress_tool_call: true,
        disable_mtp: true,
        grammar_spec: None,
        seed: Some(0),
        top_logprobs: Some(top_logprobs),
        timeout_at: Some(deadline),
        decode_timeout_at: Some(deadline),
        intervention_ledger: None,
        think_nudge: None,
        response_tx,
    };

    try_admit_scheduler(&state.request_tx, infer_req)
        .map_err(|(status, msg)| openai_status_error_response(status, msg, None, None))?;

    let infer_resp = response_rx
        .await
        .map_err(|_| {
            openai_status_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "scheduler dropped single-pass decision response",
                None,
                None,
            )
        })?
        .map_err(|err| {
            openai_status_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("decision inference failed: {err}"),
                None,
                None,
            )
        })?;

    let first_lp = infer_resp.logprobs.into_iter().next().ok_or_else(|| {
        openai_status_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "scheduler returned no first-token logprobs for single-pass decision",
            None,
            None,
        )
    })?;

    Ok((first_lp, prompt_len))
}
