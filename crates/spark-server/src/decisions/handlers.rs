// SPDX-License-Identifier: AGPL-3.0-only

//! Axum HTTP handlers and single-pass zero-decode scheduler execution for
//! `POST /v1/decisions`, `POST /v1/systemone`, `POST /decisions`, and `POST /systemone`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use futures::StreamExt as _;
use serde_json::Value;

use super::scoring::{
    build_rubric_message_pair, build_rubric_prompt, recommended_top_logprobs, score_question_step,
    write_rubric_question_suffix,
};
use super::types::{
    DecisionAnswer, DecisionResponse, DecisionUsage, DecisionValidationError,
    MAX_DECISION_QUESTIONS, NamedQuestion, ValidatedDecisionRequest,
};
use crate::AppState;
use crate::api::inference_impl::try_admit_scheduler;
use crate::api::inference_types::{InferenceRequest, TokenLogprobs};
use crate::main_modules::middleware::evaluate_auth;
use crate::main_modules::model_host::ModelHost;

/// Default per-question scheduler deadline when `AppState.request_timeout == 0`.
const DEFAULT_DECISION_TIMEOUT_SECS: u64 = 60;

/// Short ASCII state placeholder used to render per-question suffixes without
/// re-rendering or re-tokenizing multi-kilobyte `<state>` documents `N` times.
const SHARED_PREFIX_CANARY_STATE: &str = "AlphaStateCanary9941";

/// Alternate canary state starting with a distinct character (`'Z'`) so its
/// longest common token prefix with [`SHARED_PREFIX_CANARY_STATE`] ends before
/// the `<state>` payload bytes.
const SHARED_PREFIX_ALT_CANARY_STATE: &str = "ZetaProbeCanary882799";

/// Distinct non-whitespace sentinel suffix locating the exact token boundary
/// immediately after `"</state>\n\n"`.
const SHARED_PREFIX_SPLIT_SENTINEL: &str = "__FLUX_RUBRIC_SPLIT_SENTINEL_7319__";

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
    req_ctx: Option<axum::extract::Extension<crate::rate_limiter::RequestContext>>,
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
        return crate::api::decisions::decisions_endpoint_with_ctx(state, req_ctx, body).await;
    }
    let validated = match ValidatedDecisionRequest::from_json_bytes(&body) {
        Ok(req) => req,
        Err(err) => return err.into_openai_response(),
    };
    let Some(state) = host.current() else {
        return model_not_loaded_response();
    };
    execute_validated_decisions_with_ctx(&state, req_ctx, validated).await
}

/// `POST /v1/systemone` and `POST /systemone` strict TypeSafe System One handler.
pub async fn systemone_handler(
    State(host): State<Arc<ModelHost>>,
    req_ctx: Option<axum::extract::Extension<crate::rate_limiter::RequestContext>>,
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
    execute_validated_decisions_with_ctx(&state, req_ctx, validated).await
}

/// Validate raw JSON bytes and execute a System One decision request against `state`.
pub async fn execute_systemone_with_state(state: &Arc<AppState>, body: &[u8]) -> Response {
    let validated = match ValidatedDecisionRequest::from_json_bytes(body) {
        Ok(req) => req,
        Err(err) => return err.into_openai_response(),
    };
    execute_validated_decisions(state, validated).await
}

struct PreparedQuestion {
    named_q: NamedQuestion,
    prompt_tokens: Vec<u32>,
    session_hash: u64,
}

/// Resolve bounded scheduler fan-out width (`1..=MAX_DECISION_QUESTIONS`) from
/// resolved batch capacity and admission channel capacity.
pub(super) fn decision_concurrency(state: &AppState) -> usize {
    let channel_cap = state.request_tx.max_capacity().max(1);
    let configured_batch = state
        .serving
        .get("concurrency")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(state.max_batch_size);
    let effective = if configured_batch == 0 {
        channel_cap
    } else {
        configured_batch.min(channel_cap)
    };
    effective.clamp(1, MAX_DECISION_QUESTIONS)
}

/// Detect whether radix KV prefix caching is advertised on `state.serving`,
/// enabling a question-0 scout pass to populate shared `<state>` KV blocks
/// before fanning out questions `1..N` concurrently.
pub(super) fn prefix_cache_scout_enabled(state: &AppState) -> bool {
    state
        .serving
        .get("enable_prefix_caching")
        .or_else(|| state.serving.get("prefix_caching"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

async fn evaluate_prepared_question(
    state: Arc<AppState>,
    pq: PreparedQuestion,
) -> Result<(String, DecisionAnswer, usize), Response> {
    let (step, prompt_len) =
        submit_single_pass_tokens(&state, pq.prompt_tokens, pq.session_hash, &pq.named_q).await?;
    let answer =
        score_question_step(&state.tokenizer, &pq.named_q.question, &step).map_err(|msg| {
            let param = format!("questions.{}", pq.named_q.name);
            openai_status_error_response(StatusCode::INTERNAL_SERVER_ERROR, msg, Some(&param), None)
        })?;
    Ok((pq.named_q.name, answer, prompt_len))
}

/// Execute a validated System One decision request via single-pass zero-decode
/// logprobs (`max_tokens = 1`, `temperature = 0.0`, `enable_thinking = false`),
/// reporting `output_tokens = 0`.
pub async fn execute_validated_decisions(
    state: &Arc<AppState>,
    req: ValidatedDecisionRequest,
) -> Response {
    execute_validated_decisions_with_ctx(state, None, req).await
}

pub(crate) async fn execute_validated_decisions_with_ctx(
    state: &Arc<AppState>,
    req_ctx: Option<axum::extract::Extension<crate::rate_limiter::RequestContext>>,
    req: ValidatedDecisionRequest,
) -> Response {
    let ValidatedDecisionRequest {
        model: _,
        state: state_text,
        questions,
    } = req;

    let shared_prefix = if questions.len() > 1 {
        match SharedRubricPrefix::prepare(state, &state_text, &questions[0]) {
            Ok(plan) => Some(plan),
            Err(err) => return err.into_openai_response(),
        }
    } else {
        None
    };

    // Pre-tokenize and length-check all questions deterministically in request order
    // so validation errors fail fast before any scheduler slot is consumed and so
    // concurrent batch admission enqueues ready prompts back-to-back.
    let mut prepared: Vec<PreparedQuestion> = Vec::with_capacity(questions.len());
    for (idx, named_q) in questions.into_iter().enumerate() {
        let prompt_tokens = match render_question_prompt_tokens(
            state,
            &state_text,
            idx,
            &named_q,
            shared_prefix.as_ref(),
        ) {
            Ok(tokens) => tokens,
            Err(err) => return err.into_openai_response(),
        };
        let prompt_len = prompt_tokens.len();
        if prompt_len >= state.max_seq_len {
            return DecisionValidationError::with_code(
                format!(
                    "rubric prompt length {prompt_len} exceeds model max_seq_len {}",
                    state.max_seq_len
                ),
                Some("state"),
                "context_length_exceeded",
            )
            .into_openai_response();
        }
        let session_hash = shared_prefix
            .as_ref()
            .and_then(SharedRubricPrefix::cached_session_hash)
            .unwrap_or_else(|| crate::session_manager::compute_session_hash(&prompt_tokens));
        prepared.push(PreparedQuestion {
            named_q,
            prompt_tokens,
            session_hash,
        });
    }

    let mut answers: BTreeMap<String, DecisionAnswer> = BTreeMap::new();
    let mut sum_prompt_tokens: usize = 0;
    let concurrency = decision_concurrency(state);

    if concurrency <= 1 || prepared.len() <= 1 {
        for pq in prepared {
            let (name, answer, prompt_len) =
                match evaluate_prepared_question(Arc::clone(state), pq).await {
                    Ok(triple) => triple,
                    Err(resp) => return resp,
                };
            sum_prompt_tokens = sum_prompt_tokens.saturating_add(prompt_len);
            answers.insert(name, answer);
        }
    } else {
        let mut iter = prepared.into_iter();
        if prefix_cache_scout_enabled(state)
            && let Some(scout) = iter.next()
        {
            let (name, answer, prompt_len) =
                match evaluate_prepared_question(Arc::clone(state), scout).await {
                    Ok(triple) => triple,
                    Err(resp) => return resp,
                };
            sum_prompt_tokens = sum_prompt_tokens.saturating_add(prompt_len);
            answers.insert(name, answer);
        }

        let mut in_flight = futures::stream::iter(iter)
            .map(|pq| evaluate_prepared_question(Arc::clone(state), pq))
            .buffer_unordered(concurrency);
        while let Some(result) = in_flight.next().await {
            let (name, answer, prompt_len) = match result {
                Ok(triple) => triple,
                Err(resp) => return resp,
            };
            sum_prompt_tokens = sum_prompt_tokens.saturating_add(prompt_len);
            answers.insert(name, answer);
        }
    }

    if let Some(axum::extract::Extension(ref rctx)) = req_ctx {
        state
            .rate_limiter
            .settle_request(rctx, sum_prompt_tokens as u64);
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

/// Verified reusable tokenization of `system` + `<state>\n{state_text}\n</state>\n\n`
/// across a multi-question System One request.
pub(super) struct SharedRubricPrefix {
    q0_tokens: Vec<u32>,
    reusable: Option<VerifiedPrefixSlice>,
    session_hash_1024: Option<u64>,
}

struct VerifiedPrefixSlice {
    /// Exact prefix tokens of the full prompt right up to `"Question ("`.
    state_prefix_tokens: Vec<u32>,
    /// Expected canary prefix tokens `[..canary_prefix_len]` right up to `"Question ("`.
    canary_prefix_tokens: Vec<u32>,
}

impl SharedRubricPrefix {
    /// Tokenize `first_q` against `state_text` and verify whether the `<state>`
    /// prefix tokens can be spliced losslessly onto subsequent questions.
    pub(super) fn prepare(
        state: &AppState,
        state_text: &str,
        first_q: &NamedQuestion,
    ) -> Result<Self, DecisionValidationError> {
        let q0_msgs = build_rubric_message_pair(build_rubric_prompt(state_text, first_q));
        let q0_tokens = render_rubric_prompt_tokens(state, &q0_msgs, &first_q.name)?;

        let q0_canary_msgs =
            build_rubric_message_pair(build_rubric_prompt(SHARED_PREFIX_CANARY_STATE, first_q));
        let Ok(q0_canary_tokens) =
            render_rubric_prompt_tokens(state, &q0_canary_msgs, &first_q.name)
        else {
            return Ok(Self::fallback_only(q0_tokens));
        };

        let probe_msgs = build_rubric_message_pair(format!(
            "<state>\n{SHARED_PREFIX_CANARY_STATE}\n</state>\n\n{SHARED_PREFIX_SPLIT_SENTINEL}"
        ));
        let Ok(probe_tokens) = render_rubric_prompt_tokens(state, &probe_msgs, &first_q.name)
        else {
            return Ok(Self::fallback_only(q0_tokens));
        };

        let alt_probe_msgs = build_rubric_message_pair(format!(
            "<state>\n{SHARED_PREFIX_ALT_CANARY_STATE}\n</state>\n\n{SHARED_PREFIX_SPLIT_SENTINEL}"
        ));
        let Ok(alt_probe_tokens) =
            render_rubric_prompt_tokens(state, &alt_probe_msgs, &first_q.name)
        else {
            return Ok(Self::fallback_only(q0_tokens));
        };

        let head_len = common_prefix_len(&probe_tokens, &alt_probe_tokens);
        let canary_prefix_len = common_prefix_len(&q0_canary_tokens, &probe_tokens);
        if head_len == 0
            || canary_prefix_len <= head_len
            || canary_prefix_len >= q0_canary_tokens.len()
        {
            return Ok(Self::fallback_only(q0_tokens));
        }

        let q0_suffix_len = q0_canary_tokens.len() - canary_prefix_len;
        if q0_tokens.len() <= q0_suffix_len + head_len {
            return Ok(Self::fallback_only(q0_tokens));
        }
        let full_prefix_len = q0_tokens.len() - q0_suffix_len;

        // Verify:
        // 1. Template header tokens before `<state>` are identical (`[..head_len]`).
        // 2. The boundary token immediately preceding `"Question ("` (`full_prefix_len - 1`)
        //    is identical to the canary's boundary token (`canary_prefix_len - 1`),
        //    proving no BPE merge crossed `"\n</state>\n\n"`.
        // 3. Every suffix + assistant-generation token (`[full_prefix_len..]`) matches.
        // Allow `head_len - 1` (`">\n"` right before `state_text`) to absorb any leading
        // newline/whitespace in `state_text` while still verifying the system + user header.
        let strict_head = head_len.saturating_sub(1);
        let header_matches = q0_tokens[..strict_head] == q0_canary_tokens[..strict_head];
        let boundary_matches =
            q0_tokens[full_prefix_len - 1] == q0_canary_tokens[canary_prefix_len - 1];
        let suffix_matches = q0_tokens[full_prefix_len..] == q0_canary_tokens[canary_prefix_len..];

        if !(header_matches && boundary_matches && suffix_matches) {
            return Ok(Self::fallback_only(q0_tokens));
        }

        let state_prefix_tokens = q0_tokens[..full_prefix_len].to_vec();
        let session_hash_1024 = (state_prefix_tokens.len() >= 1024)
            .then(|| crate::session_manager::compute_session_hash(&state_prefix_tokens));

        Ok(Self {
            q0_tokens,
            reusable: Some(VerifiedPrefixSlice {
                state_prefix_tokens,
                canary_prefix_tokens: q0_canary_tokens[..canary_prefix_len].to_vec(),
            }),
            session_hash_1024,
        })
    }

    fn fallback_only(q0_tokens: Vec<u32>) -> Self {
        Self {
            q0_tokens,
            reusable: None,
            session_hash_1024: None,
        }
    }

    #[cfg(test)]
    pub(super) fn is_reusable(&self) -> bool {
        self.reusable.is_some()
    }

    fn cached_session_hash(&self) -> Option<u64> {
        self.session_hash_1024
    }

    pub(super) fn tokens_for_question(
        &self,
        state: &AppState,
        state_text: &str,
        idx: usize,
        named_q: &NamedQuestion,
    ) -> Result<Vec<u32>, DecisionValidationError> {
        if idx == 0 {
            return Ok(self.q0_tokens.clone());
        }
        if let Some(ref verified) = self.reusable {
            let mut canary_user = String::with_capacity(SHARED_PREFIX_CANARY_STATE.len() + 256);
            let _ = writeln!(
                canary_user,
                "<state>\n{SHARED_PREFIX_CANARY_STATE}\n</state>\n"
            );
            write_rubric_question_suffix(&mut canary_user, named_q);
            let canary_msgs = build_rubric_message_pair(canary_user);
            if let Ok(qi_canary) = render_rubric_prompt_tokens(state, &canary_msgs, &named_q.name) {
                let c_len = verified.canary_prefix_tokens.len();
                if qi_canary.len() > c_len
                    && qi_canary[..c_len] == verified.canary_prefix_tokens[..]
                {
                    let suffix = &qi_canary[c_len..];
                    let mut out =
                        Vec::with_capacity(verified.state_prefix_tokens.len() + suffix.len());
                    out.extend_from_slice(&verified.state_prefix_tokens);
                    out.extend_from_slice(suffix);
                    return Ok(out);
                }
            }
        }
        let full_msgs = build_rubric_message_pair(build_rubric_prompt(state_text, named_q));
        render_rubric_prompt_tokens(state, &full_msgs, &named_q.name)
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

pub(super) fn render_question_prompt_tokens(
    state: &AppState,
    state_text: &str,
    idx: usize,
    named_q: &NamedQuestion,
    shared_prefix: Option<&SharedRubricPrefix>,
) -> Result<Vec<u32>, DecisionValidationError> {
    if let Some(shared) = shared_prefix {
        shared.tokens_for_question(state, state_text, idx, named_q)
    } else {
        let msgs = build_rubric_message_pair(build_rubric_prompt(state_text, named_q));
        render_rubric_prompt_tokens(state, &msgs, &named_q.name)
    }
}

pub(super) fn render_rubric_prompt_tokens(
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

async fn submit_single_pass_tokens(
    state: &Arc<AppState>,
    prompt_tokens: Vec<u32>,
    session_hash: u64,
    named_q: &NamedQuestion,
) -> Result<(TokenLogprobs, usize), Response> {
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
        cache_salt: 0,
        collect_prompt_logprobs: false,
        prompt_top_logprobs: 0,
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
