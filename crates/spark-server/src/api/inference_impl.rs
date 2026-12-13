// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code)]

use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Json, Response, Sse};
use futures::StreamExt;
use std::sync::Arc;
use tokio_stream::wrappers::ReceiverStream;

use crate::AppState;
use crate::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, CompletionChunk,
    CompletionRequest, CompletionResponse, ModelInfo, ModelListResponse, Usage,
};
use crate::tool_parser;

// Sibling-cluster items hoisted from the original `api.rs`. These uses
// give every sub-file access to helpers that the un-split file took for
// granted via single-module visibility.
use super::compact::{compact_messages, openai_error_response, openai_error_response_with_param};
use super::completions::not_supported;
use super::failures::{
    F23ProgressMetrics, F29EnvironmentFact, F37FailureClass, F39FailureCache,
    F39PermanentFailureMatch, F49DuplicateWrite, append_f7_reminder_to_last_user,
    build_f7_stall_reminder, bump_f12_tool_call_count, check_loop_watchdog,
    collect_f7_stall_buckets, f23_build_reminder, f23_normalize_and_hash, f23_refuse_threshold,
    f23_score_progress, f23_warn_threshold, f28_text_looks_like_error,
    f29_extract_binary_from_error_line, f29_extract_environment_facts,
    f29_inject_environment_facts, f31_inject_hard_refusal, f32_reposition_failed_tool_result,
    f37_classify_failure, f39_build_circuit_breaker_banner, f39_build_failure_cache,
    f39_class_label, f39_detect_recent_retries, f39_extract_binary_name,
    f44_check_permanent_failure, f49_build_banner, f49_detect_duplicate_writes,
    f49_extract_write_path_and_content, f50_append_original_error, f60_disable_mtp_for_request,
    flush_content_sanitizer, prepend_reminder_to_system, recent_message_is_tool_error,
    strip_xml_leaks_from_assistant_content,
};
use super::inference_types::{
    GrammarSpec, InferenceRequest, InferenceResponse, StreamEvent, TokenLogprobs,
};
use super::sanitizer::{
    F7_STALL_REFUSE_THRESHOLD, F7_STALL_WARN_THRESHOLD, F7StallBuckets, ToolKind, classify_tool,
    extract_bash_final_action, primary_arg_for_tool, sanitize_content_chunk,
};

use super::chat::chat_completions_inner;
use super::strip::strip_thinking_tags;

// Re-export sibling helpers via crate::api::* for short paths.
use super::failures::*;
use super::inference_types::*;
use super::sanitizer::*;

/// Admit a fully materialized request without retaining it in an unbounded
/// population of HTTP tasks waiting for scheduler capacity.
///
/// The scheduler channel and its downstream pending queue are bounded. An
/// async `send().await` at this boundary defeated that bound: every caller
/// simply parked while continuing to own prompt tokens, image pixels and
/// grammar state. A full queue is overload (429); a closed queue is an
/// unavailable scheduler (503).
pub(crate) fn try_admit_scheduler<T>(
    tx: &tokio::sync::mpsc::Sender<T>,
    request: T,
) -> Result<(), (StatusCode, String)> {
    use tokio::sync::mpsc::error::TrySendError;

    // `--max-queue-depth`: an exact waiting bound ahead of the channel. A
    // request that fails to send never waited, so it gives its place back.
    let gate = &crate::scheduler::queue_gate::QUEUE_GATE;
    if let Err(limit) = gate.try_enter() {
        return Err((
            StatusCode::TOO_MANY_REQUESTS,
            format!("Request queue is full ({limit} waiting); retry later"),
        ));
    }
    let refused = |status: StatusCode, message: &str| {
        gate.leave(1);
        Err((status, message.to_string()))
    };
    match tx.try_send(request) {
        Ok(()) => Ok(()),
        Err(TrySendError::Full(_)) => refused(
            StatusCode::TOO_MANY_REQUESTS,
            "Scheduler admission queue is full; retry later",
        ),
        Err(TrySendError::Closed(_)) => {
            refused(StatusCode::SERVICE_UNAVAILABLE, "Scheduler is unavailable")
        }
    }
}

impl InferenceRequest {
    #[must_use]
    pub fn has_images(&self) -> bool {
        match self {
            InferenceRequest::Blocking { image_pixels, .. }
            | InferenceRequest::Streaming { image_pixels, .. } => !image_pixels.is_empty(),
        }
    }

    pub fn think_nudge(
        &self,
    ) -> Option<std::sync::Arc<crate::scheduler::think_nudge::ThinkNudgeConfig>> {
        match self {
            InferenceRequest::Blocking { think_nudge, .. }
            | InferenceRequest::Streaming { think_nudge, .. } => think_nudge.clone(),
        }
    }

    pub fn cache_salt(&self) -> u64 {
        match self {
            InferenceRequest::Blocking { cache_salt, .. }
            | InferenceRequest::Streaming { cache_salt, .. } => *cache_salt,
        }
    }

    pub fn collect_prompt_logprobs(&self) -> bool {
        match self {
            InferenceRequest::Blocking {
                collect_prompt_logprobs,
                ..
            } => *collect_prompt_logprobs,
            InferenceRequest::Streaming { .. } => false,
        }
    }

    pub fn prompt_top_logprobs(&self) -> u8 {
        match self {
            InferenceRequest::Blocking {
                prompt_top_logprobs,
                ..
            } => *prompt_top_logprobs,
            InferenceRequest::Streaming { .. } => 0,
        }
    }

    pub fn intervention_ledger(&self) -> Option<crate::openai::SharedInterventionLedger> {
        match self {
            InferenceRequest::Blocking {
                intervention_ledger,
                ..
            }
            | InferenceRequest::Streaming {
                intervention_ledger,
                ..
            } => intervention_ledger.clone(),
        }
    }

    /// Number of prompt tokens in this request.
    pub fn prompt_len(&self) -> usize {
        match self {
            InferenceRequest::Blocking { prompt_tokens, .. } => prompt_tokens.len(),
            InferenceRequest::Streaming { prompt_tokens, .. } => prompt_tokens.len(),
        }
    }

    /// Borrow the prompt tokens slice for this request.
    pub fn prompt_tokens(&self) -> &[u32] {
        match self {
            InferenceRequest::Blocking { prompt_tokens, .. } => prompt_tokens,
            InferenceRequest::Streaming { prompt_tokens, .. } => prompt_tokens,
        }
    }

    /// Maximum number of output tokens requested by this request.
    pub fn max_tokens(&self) -> usize {
        match self {
            InferenceRequest::Blocking { max_tokens, .. } => *max_tokens,
            InferenceRequest::Streaming { max_tokens, .. } => *max_tokens,
        }
    }

    /// Preprocessed image data, consumed by the scheduler before prefill.
    pub fn take_image_pixels(&mut self) -> Vec<(Vec<f32>, usize, usize)> {
        match self {
            InferenceRequest::Blocking { image_pixels, .. } => std::mem::take(image_pixels),
            InferenceRequest::Streaming { image_pixels, .. } => std::mem::take(image_pixels),
        }
    }

    /// Per-request stop tokens, consumed by the scheduler.
    pub fn take_stop_tokens(&mut self) -> Vec<u32> {
        match self {
            InferenceRequest::Blocking { stop_tokens, .. } => std::mem::take(stop_tokens),
            InferenceRequest::Streaming { stop_tokens, .. } => std::mem::take(stop_tokens),
        }
    }

    /// Top-k sampling parameter.
    pub fn top_k(&self) -> u32 {
        match self {
            InferenceRequest::Blocking { top_k, .. } => *top_k,
            InferenceRequest::Streaming { top_k, .. } => *top_k,
        }
    }

    /// Top-p sampling parameter.
    pub fn top_p(&self) -> f32 {
        match self {
            InferenceRequest::Blocking { top_p, .. } => *top_p,
            InferenceRequest::Streaming { top_p, .. } => *top_p,
        }
    }

    /// Top-n-sigma sampling parameter.
    pub fn top_n_sigma(&self) -> f32 {
        match self {
            InferenceRequest::Blocking { top_n_sigma, .. } => *top_n_sigma,
            InferenceRequest::Streaming { top_n_sigma, .. } => *top_n_sigma,
        }
    }

    /// Min-p sampling parameter.
    pub fn min_p(&self) -> f32 {
        match self {
            InferenceRequest::Blocking { min_p, .. } => *min_p,
            InferenceRequest::Streaming { min_p, .. } => *min_p,
        }
    }

    /// Repetition penalty parameter.
    pub fn repetition_penalty(&self) -> f32 {
        match self {
            InferenceRequest::Blocking {
                repetition_penalty, ..
            } => *repetition_penalty,
            InferenceRequest::Streaming {
                repetition_penalty, ..
            } => *repetition_penalty,
        }
    }

    /// Presence penalty (OpenAI-style additive).
    pub fn presence_penalty(&self) -> f32 {
        match self {
            InferenceRequest::Blocking {
                presence_penalty, ..
            } => *presence_penalty,
            InferenceRequest::Streaming {
                presence_penalty, ..
            } => *presence_penalty,
        }
    }

    /// Frequency penalty (OpenAI-style additive).
    pub fn frequency_penalty(&self) -> f32 {
        match self {
            InferenceRequest::Blocking {
                frequency_penalty, ..
            } => *frequency_penalty,
            InferenceRequest::Streaming {
                frequency_penalty, ..
            } => *frequency_penalty,
        }
    }

    /// DRY (Don't-Repeat-Yourself) penalty multiplier. 0.0 = disabled.
    pub fn dry_multiplier(&self) -> f32 {
        match self {
            InferenceRequest::Blocking { dry_multiplier, .. } => *dry_multiplier,
            InferenceRequest::Streaming { dry_multiplier, .. } => *dry_multiplier,
        }
    }

    /// LZ penalty (A.1, arXiv:2504.20131). 0.0 = disabled.
    pub fn lz_penalty(&self) -> f32 {
        match self {
            InferenceRequest::Blocking { lz_penalty, .. } => *lz_penalty,
            InferenceRequest::Streaming { lz_penalty, .. } => *lz_penalty,
        }
    }

    /// DRY penalty exponential base.
    pub fn dry_base(&self) -> f32 {
        match self {
            InferenceRequest::Blocking { dry_base, .. } => *dry_base,
            InferenceRequest::Streaming { dry_base, .. } => *dry_base,
        }
    }

    /// DRY minimum match length before penalty applies.
    pub fn dry_allowed_length(&self) -> u32 {
        match self {
            InferenceRequest::Blocking {
                dry_allowed_length, ..
            } => *dry_allowed_length,
            InferenceRequest::Streaming {
                dry_allowed_length, ..
            } => *dry_allowed_length,
        }
    }

    /// Per-token logit bias.
    pub fn logit_bias(&self) -> &[(u32, f32)] {
        match self {
            InferenceRequest::Blocking { logit_bias, .. } => logit_bias,
            InferenceRequest::Streaming { logit_bias, .. } => logit_bias,
        }
    }

    /// Session hash for SSM snapshot isolation.
    pub fn session_hash(&self) -> u64 {
        match self {
            InferenceRequest::Blocking { session_hash, .. } => *session_hash,
            InferenceRequest::Streaming { session_hash, .. } => *session_hash,
        }
    }

    /// Whether thinking mode is enabled for this request.
    pub fn enable_thinking(&self) -> bool {
        match self {
            InferenceRequest::Blocking {
                enable_thinking, ..
            } => *enable_thinking,
            InferenceRequest::Streaming {
                enable_thinking, ..
            } => *enable_thinking,
        }
    }

    /// Thinking token budget (None = unlimited).
    pub fn thinking_budget(&self) -> Option<u32> {
        match self {
            InferenceRequest::Blocking {
                thinking_budget, ..
            } => *thinking_budget,
            InferenceRequest::Streaming {
                thinking_budget, ..
            } => *thinking_budget,
        }
    }

    /// Whether a tool call is required for this request.
    pub fn require_tool_call(&self) -> bool {
        match self {
            InferenceRequest::Blocking {
                require_tool_call, ..
            } => *require_tool_call,
            InferenceRequest::Streaming {
                require_tool_call, ..
            } => *require_tool_call,
        }
    }

    /// Whether `<tool_call>` should be suppressed (loop detected).
    pub fn suppress_tool_call(&self) -> bool {
        match self {
            InferenceRequest::Blocking {
                suppress_tool_call, ..
            } => *suppress_tool_call,
            InferenceRequest::Streaming {
                suppress_tool_call, ..
            } => *suppress_tool_call,
        }
    }

    /// F60 (2026-04-27): whether MTP speculative decoding should be
    /// disabled for this request (set when tools are active and the
    /// env gate is on).
    pub fn disable_mtp(&self) -> bool {
        match self {
            InferenceRequest::Blocking { disable_mtp, .. } => *disable_mtp,
            InferenceRequest::Streaming { disable_mtp, .. } => *disable_mtp,
        }
    }

    /// Seed for deterministic sampling (None = non-deterministic).
    pub fn seed(&self) -> Option<u64> {
        match self {
            InferenceRequest::Blocking { seed, .. } => *seed,
            InferenceRequest::Streaming { seed, .. } => *seed,
        }
    }

    /// Take the grammar specification for constrained decoding.
    pub fn take_grammar_spec(&mut self) -> Option<GrammarSpec> {
        match self {
            InferenceRequest::Blocking { grammar_spec, .. } => grammar_spec.take(),
            InferenceRequest::Streaming { grammar_spec, .. } => grammar_spec.take(),
        }
    }

    /// Minimum tokens before allowing EOS/stop (0 = no minimum).
    pub fn min_tokens(&self) -> usize {
        match self {
            InferenceRequest::Blocking { min_tokens, .. } => *min_tokens,
            InferenceRequest::Streaming { min_tokens, .. } => *min_tokens,
        }
    }

    /// vLLM `ignore_eos`: model EOS ids do not end the turn.
    pub fn ignore_eos(&self) -> bool {
        match self {
            InferenceRequest::Blocking { ignore_eos, .. } => *ignore_eos,
            InferenceRequest::Streaming { ignore_eos, .. } => *ignore_eos,
        }
    }

    /// Number of top logprobs to return per token. None = disabled.
    pub fn top_logprobs(&self) -> Option<u8> {
        match self {
            InferenceRequest::Blocking { top_logprobs, .. } => *top_logprobs,
            InferenceRequest::Streaming { top_logprobs, .. } => *top_logprobs,
        }
    }

    /// Post-first-token deadline (request-lifecycle contract). None = keep
    /// [`Self::timeout_at`] for the whole request.
    pub fn decode_timeout_at(&self) -> Option<std::time::Instant> {
        match self {
            InferenceRequest::Blocking {
                decode_timeout_at, ..
            } => *decode_timeout_at,
            InferenceRequest::Streaming {
                decode_timeout_at, ..
            } => *decode_timeout_at,
        }
    }

    /// Request timeout deadline. None = no timeout.
    pub fn timeout_at(&self) -> Option<std::time::Instant> {
        match self {
            InferenceRequest::Blocking { timeout_at, .. } => *timeout_at,
            InferenceRequest::Streaming { timeout_at, .. } => *timeout_at,
        }
    }
}

/// Tokenize stop sequence strings into single-token stop IDs.
/// Multi-token stop sequences are logged but excluded (require string matching).
pub(crate) fn tokenize_stop_sequences(
    tokenizer: &crate::tokenizer::ChatTokenizer,
    stops: &[String],
) -> Vec<u32> {
    let mut tokens = Vec::new();
    for s in stops {
        match tokenizer.encode(s) {
            Ok(ids) if ids.len() == 1 => tokens.push(ids[0]),
            Ok(ids) if ids.len() > 1 => {
                tracing::info!(
                    "Multi-token stop '{}' ({} tokens) — use string matching",
                    s,
                    ids.len()
                );
            }
            Ok(_) => {} // Empty encoding
            Err(e) => tracing::warn!("Failed to tokenize stop '{}': {e}", s),
        }
    }
    tokens.sort_unstable();
    tokens.dedup();
    tokens
}

/// Truncate blocking output at the earliest matching stop sequence.
/// Per OpenAI spec, returned text must not contain the stop sequence or
/// content generated after it.
pub(crate) fn strip_stop_sequences(mut text: String, stops: &[String]) -> String {
    if let Some(first_stop) = stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop))
        .min()
    {
        text.truncate(first_stop);
    }
    text
}

/// Extract `<think>...</think>` reasoning from model output.
///
/// Returns `(reasoning_content, response_content)`.
/// - `enable_thinking=true`: reasoning extracted into first element, response in second.
/// - `enable_thinking=false`: reasoning discarded (None), only response returned.
pub(crate) fn extract_thinking(
    text: &str,
    enable_thinking: bool,
    parser: Option<&dyn crate::reasoning_parser::ReasoningParser>,
) -> (Option<String>, String) {
    if let Some(p) = parser {
        p.extract_thinking(text, enable_thinking)
    } else {
        (None, text.to_string())
    }
}

#[cfg(test)]
mod stop_sequence_tests {
    use super::{strip_stop_sequences, try_admit_scheduler};
    use axum::http::StatusCode;

    #[test]
    fn blocking_output_truncates_at_the_earliest_in_band_stop() {
        assert_eq!(
            strip_stop_sequences(
                "answer<STOP>must-not-leak<LATER>".to_string(),
                &["<LATER>".to_string(), "<STOP>".to_string()],
            ),
            "answer"
        );
    }

    #[test]
    fn overlapping_and_empty_stops_are_safe() {
        assert_eq!(
            strip_stop_sequences(
                "ok</answer>suffix".to_string(),
                &[
                    "".to_string(),
                    "</answer".to_string(),
                    "</answer>".to_string(),
                ],
            ),
            "ok"
        );
        assert_eq!(
            strip_stop_sequences("unchanged".to_string(), &["".to_string()]),
            "unchanged"
        );
        assert_eq!(
            strip_stop_sequences("a<X>b<X>c".to_string(), &["<X>".to_string()]),
            "a"
        );
    }

    #[test]
    fn full_scheduler_queue_rejects_immediately_with_overload_status() {
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        try_admit_scheduler(&tx, 1u8).unwrap();

        let (status, message) = try_admit_scheduler(&tx, 2u8).unwrap_err();

        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert!(message.contains("full"));
    }

    #[test]
    fn closed_scheduler_queue_reports_unavailable_not_overload() {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        drop(rx);

        let (status, message) = try_admit_scheduler(&tx, 1u8).unwrap_err();

        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(message.contains("unavailable"));
    }

    #[test]
    fn production_handlers_do_not_await_scheduler_capacity() {
        for source in [
            include_str!("chat_blocking.rs"),
            include_str!("chat_stream/mod.rs"),
            include_str!("completions.rs"),
        ] {
            assert!(!source.contains("request_tx.send(request).await"));
        }
    }
}
