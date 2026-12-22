// SPDX-License-Identifier: AGPL-3.0-only

//! Muse Glimmer 1.5 streaming SSE adapter over [`crate::muse_glimmer::MuseGlimmerStreamState`].
//!
//! Decodes tokens via `decode_with_special`, skips terminal EOS tokens
//! (`200001`, `200008`), streams `to=self` reasoning and `to=commentary`/`to=user`
//! content (through [`JsonFenceStripper`] when JSON output is requested), and
//! emits validated ATEM tool calls at completion while honoring `cancel_flag`
//! and `parallel_tool_calls`.

use crate::muse_glimmer::{Delta, MuseGlimmerStreamState};
use crate::openai::{ChatCompletionChunk, Usage};
use crate::tool_parser;

use super::super::chat::repair_json::JsonFenceStripper;
use super::ChunkVec;
use super::continuous_usage::terminal_chunks;
use super::ctx::StreamCtx;

fn enforce_parallel_tool_call_policy<T>(calls: &mut Vec<T>, allow_parallel: bool) -> bool {
    if !allow_parallel && calls.len() > 1 {
        calls.truncate(1);
        return true;
    }
    false
}

fn delta_events_with_stripper(
    model: &str,
    id: &str,
    delta: Delta,
    fence_stripper: Option<&mut JsonFenceStripper>,
    out: &mut ChunkVec,
) {
    match delta {
        Delta::Reasoning(text) => {
            if !text.is_empty() {
                out.push(ChatCompletionChunk::reasoning_chunk(model, id, text));
            }
        }
        Delta::Content(text) => {
            let text = if let Some(stripper) = fence_stripper {
                stripper.push(&text)
            } else {
                text
            };
            if !text.is_empty() {
                out.push(ChatCompletionChunk::content_chunk(model, id, text));
            }
        }
        Delta::ToolCall { index, call } => {
            out.push(ChatCompletionChunk::tool_call_start_chunk(
                model, id, &call, index,
            ));
            out.push(ChatCompletionChunk::tool_call_args_fragment(
                model,
                id,
                index,
                &call.function.arguments,
            ));
        }
        Delta::Finish(_) => {}
    }
}

pub(super) fn on_token(
    st: &mut MuseGlimmerStreamState,
    ctx: &StreamCtx,
    token: u32,
    mut fence_stripper: Option<&mut JsonFenceStripper>,
) -> ChunkVec {
    let mut out = ChunkVec::new();
    for d in st.on_token(&ctx.state.tokenizer, token) {
        delta_events_with_stripper(
            &ctx.model,
            &ctx.id,
            d,
            fence_stripper.as_deref_mut(),
            &mut out,
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn on_done(
    st: &mut MuseGlimmerStreamState,
    ctx: &StreamCtx,
    tools_active: bool,
    finish_reason: String,
    completion_token_ids: Vec<u32>,
    completion_tokens: usize,
    time_to_first_token_ms: f64,
    decode_time_ms: f64,
    reasoning_tokens: u32,
    cached_prompt_tokens: u32,
    think_nudges: u32,
    stop_cause: Option<&'static str>,
    mut fence_stripper: Option<&mut JsonFenceStripper>,
) -> ChunkVec {
    let mut out = ChunkVec::new();
    let base_reason = finish_reason.clone();
    let mut reason = finish_reason;
    let deltas = st.on_done(
        &ctx.state.tokenizer,
        &ctx.tool_defs_for_backfill,
        &base_reason,
    );

    let mut raw_calls = Vec::new();
    for d in deltas {
        match d {
            Delta::Finish(r) => reason = r,
            Delta::ToolCall { call, .. } => raw_calls.push(call),
            other => {
                delta_events_with_stripper(
                    &ctx.model,
                    &ctx.id,
                    other,
                    fence_stripper.as_deref_mut(),
                    &mut out,
                );
            }
        }
    }

    if let Some(stripper) = fence_stripper {
        let remainder = stripper.flush();
        if !remainder.is_empty() {
            out.push(ChatCompletionChunk::content_chunk(
                &ctx.model, &ctx.id, remainder,
            ));
        }
    }

    if tools_active && !raw_calls.is_empty() {
        let validation_tools = crate::muse_glimmer::filter_tools_for_choice(
            &ctx.tool_defs_for_backfill,
            ctx.tool_choice.as_ref(),
        );
        let (mut raw_calls, choice_errors) =
            crate::muse_glimmer::filter_calls_for_choice(raw_calls, ctx.tool_choice.as_ref());
        let backfilled = tool_parser::backfill_required_params(&mut raw_calls, &validation_tools);
        let normalized = ctx
            .cwd_for_normalize
            .as_deref()
            .map_or(0, |cwd| tool_parser::normalize_paths(&mut raw_calls, cwd));
        for _ in 0..backfilled {
            crate::openai::record_shared_intervention(
                ctx.intervention_ledger.as_ref(),
                "tool_output_repair",
                "backfill_required_params",
            );
        }
        for _ in 0..normalized {
            crate::openai::record_shared_intervention(
                ctx.intervention_ledger.as_ref(),
                "tool_output_repair",
                "normalize_paths",
            );
        }
        let original_names: Vec<(String, String)> = raw_calls
            .iter()
            .map(|c| (c.id.clone(), c.function.name.clone()))
            .collect();
        let mut validated = tool_parser::validate_tool_calls(raw_calls, &validation_tools);
        validated.errors.extend(choice_errors);
        for call in &validated.valid {
            if original_names
                .iter()
                .any(|(id, name)| id == &call.id && name != &call.function.name)
            {
                crate::openai::record_shared_intervention(
                    ctx.intervention_ledger.as_ref(),
                    "tool_output_repair",
                    "fuzzy_tool_name",
                );
            }
        }
        for err in &validated.errors {
            tracing::warn!("Tool call validation error: {err}");
            crate::openai::record_shared_intervention(
                ctx.intervention_ledger.as_ref(),
                "tool_output_policy",
                "reject_invalid_tool_call",
            );
        }
        if enforce_parallel_tool_call_policy(&mut validated.valid, ctx.allow_parallel_tool_calls) {
            crate::openai::record_shared_intervention(
                ctx.intervention_ledger.as_ref(),
                "tool_output_policy",
                "truncate_parallel_calls",
            );
            st.cancel_flag()
                .store(true, std::sync::atomic::Ordering::Release);
        }
        if !validated.valid.is_empty() {
            reason = "tool_calls".to_string();
            for (index, call) in validated.valid.into_iter().enumerate() {
                let p: String = call.function.arguments.chars().take(120).collect();
                let s = ["", "…"][usize::from(call.function.arguments.len() > p.len())];
                tracing::info!("Tool call: {}({p}{s})", call.function.name);
                crate::metrics::TOOL_CALLS_TOTAL.inc();
                delta_events_with_stripper(
                    &ctx.model,
                    &ctx.id,
                    Delta::ToolCall { index, call },
                    None,
                    &mut out,
                );
            }
        } else if reason == "tool_calls" {
            reason = if st.is_stopped() {
                "stop".to_string()
            } else {
                base_reason
            };
        }
    } else if reason == "tool_calls" {
        reason = if st.is_stopped() {
            "stop".to_string()
        } else {
            base_reason
        };
    }

    let tps = if decode_time_ms > 0.0 {
        completion_tokens.saturating_sub(1) as f64 / (decode_time_ms / 1000.0)
    } else {
        0.0
    };
    let usage = Usage {
        prompt_tokens: ctx.prompt_len,
        completion_tokens,
        total_tokens: ctx.prompt_len + completion_tokens,
        prompt_tokens_details: Some(crate::openai::PromptTokensDetails {
            cached_tokens: cached_prompt_tokens as usize,
            audio_tokens: 0,
        }),
        completion_tokens_details: Some(crate::openai::CompletionTokensDetails {
            reasoning_tokens: reasoning_tokens as usize,
            audio_tokens: 0,
            accepted_prediction_tokens: 0,
            rejected_prediction_tokens: 0,
            think_nudges,
        }),
        time_to_first_token_ms,
        response_tokens_per_second: tps,
    };

    let mut terminal = terminal_chunks(
        &ctx.model,
        &ctx.id,
        &reason,
        usage.clone(),
        ctx.req_stream_include_usage,
    );
    let flux_stop_reason = stop_cause
        .filter(|c| super::super::request_contract::is_timeout_cause(c))
        .or((reason == "stop").then_some(stop_cause).flatten());
    if let Some(chunk) = terminal
        .iter_mut()
        .find(|chunk| chunk.choices.iter().any(|c| c.finish_reason.is_some()))
    {
        if let Some(choice) = chunk.choices.first_mut() {
            if ctx.req_return_token_ids {
                choice.token_ids = completion_token_ids;
            }
            choice.flux_stop_reason = flux_stop_reason;
        }
        if let Some(ledger) =
            crate::openai::snapshot_shared_interventions(ctx.intervention_ledger.as_ref())
        {
            chunk.interventions = Some(ledger);
        }
        if let Some(evidence) = ctx.rendered_prompt_evidence.clone() {
            chunk.rendered_prompt_evidence = Some(evidence);
        }
        let mut warnings = ctx.contract_warnings.clone();
        if let Some(timeout_warning) =
            super::super::request_contract::timeout_warning(flux_stop_reason)
        {
            warnings.push(timeout_warning);
        }
        if !warnings.is_empty() {
            chunk.warnings = Some(warnings);
        }
    }
    out.extend(terminal);

    if !ctx
        .active_guard
        .swap(true, std::sync::atomic::Ordering::SeqCst)
    {
        crate::metrics::REQUESTS_ACTIVE.dec();
    }
    crate::metrics::PROMPT_TOKENS_TOTAL.inc_by(ctx.prompt_len as u64);
    crate::metrics::GENERATION_TOKENS_TOTAL.inc_by(completion_tokens as u64);
    crate::metrics::TTFT_SECONDS.observe(time_to_first_token_ms / 1000.0);
    if let Some(ref rctx) = ctx.req_ctx {
        let actual = (ctx.prompt_len + completion_tokens) as u64;
        let refund = rctx.reserved_tokens.saturating_sub(actual);
        if refund > 0 {
            ctx.state.rate_limiter.refund_tokens(&rctx.identity, refund);
        }
    }
    if let (Some(seq), Some(dump)) = (ctx.dump_seq, ctx.state.dump_writer.as_ref()) {
        let body = serde_json::json!({
            "id": ctx.id,
            "model": ctx.model,
            "object": "chat.completion.synthesized",
            "finish_reason": reason,
            "usage": usage,
        });
        dump.dump_response("/v1/chat/completions", seq, &body, true);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{delta_events_with_stripper, enforce_parallel_tool_call_policy};
    use crate::api::chat::repair_json::JsonFenceStripper;
    use crate::muse_glimmer::Delta;

    #[test]
    fn serial_tool_policy_truncates_extra_calls() {
        let mut calls = vec!["first", "second", "third"];
        assert!(enforce_parallel_tool_call_policy(&mut calls, false));
        assert_eq!(calls, vec!["first"]);

        let mut parallel = vec!["first", "second"];
        assert!(!enforce_parallel_tool_call_policy(&mut parallel, true));
        assert_eq!(parallel.len(), 2);
    }

    #[test]
    fn muse_glimmer_stream_strips_json_fences_and_preserves_reasoning_fields() {
        let mut stripper = JsonFenceStripper::new();
        let mut chunks = Vec::new();
        delta_events_with_stripper(
            "muse-glimmer-1.5-30b",
            "id",
            Delta::Reasoning("plan".into()),
            Some(&mut stripper),
            &mut chunks,
        );
        for piece in ["```json\n", "{\"a\":", "1}\n```"] {
            delta_events_with_stripper(
                "muse-glimmer-1.5-30b",
                "id",
                Delta::Content(piece.into()),
                Some(&mut stripper),
                &mut chunks,
            );
        }
        let rem = stripper.flush();
        if !rem.is_empty() {
            chunks.push(crate::openai::ChatCompletionChunk::content_chunk(
                "muse-glimmer-1.5-30b",
                "id",
                rem,
            ));
        }
        assert_eq!(
            chunks[0].choices[0].delta.reasoning_content.as_deref(),
            Some("plan")
        );
        assert_eq!(
            chunks[0].choices[0].delta.reasoning.as_deref(),
            Some("plan")
        );
        let content: String = chunks
            .into_iter()
            .skip(1)
            .filter_map(|c| c.choices.into_iter().next()?.delta.content)
            .collect();
        assert_eq!(content, "{\"a\":1}");
    }

    #[test]
    fn specific_tool_choice_filters_validation_tools_and_rejects_unselected_tool() {
        use crate::tool_parser::{
            FunctionCall, FunctionDefinition, ToolCall, ToolChoice, ToolChoiceFunction,
            ToolDefinition, validate_tool_calls,
        };

        let tools = vec![
            ToolDefinition {
                tool_type: "function".into(),
                function: FunctionDefinition {
                    name: "get_weather".into(),
                    description: None,
                    parameters: Some(serde_json::json!({
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    })),
                },
            },
            ToolDefinition {
                tool_type: "function".into(),
                function: FunctionDefinition {
                    name: "run_calculator".into(),
                    description: None,
                    parameters: Some(serde_json::json!({
                        "type": "object",
                        "properties": {"expr": {"type": "string"}},
                        "required": ["expr"]
                    })),
                },
            },
        ];
        let choice = ToolChoice::Specific {
            function: ToolChoiceFunction {
                name: "get_weather".into(),
            },
        };
        let narrowed = crate::muse_glimmer::filter_tools_for_choice(&tools, Some(&choice));
        assert_eq!(narrowed.len(), 1);
        assert_eq!(narrowed[0].function.name, "get_weather");

        let disallowed_call = ToolCall {
            id: "call_1".into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: "run_calculator".into(),
                arguments: r#"{"expr":"2+2"}"#.into(),
            },
        };
        let (allowed, rejected) =
            crate::muse_glimmer::filter_calls_for_choice(vec![disallowed_call], Some(&choice));
        assert!(allowed.is_empty());
        assert_eq!(rejected.len(), 1);
        let res = validate_tool_calls(allowed, &narrowed);
        assert!(res.valid.is_empty());

        let allowed_call = ToolCall {
            id: "call_2".into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: "get_weather".into(),
                arguments: r#"{"city":"Paris"}"#.into(),
            },
        };
        let (allowed, rejected) =
            crate::muse_glimmer::filter_calls_for_choice(vec![allowed_call], Some(&choice));
        assert_eq!(allowed.len(), 1);
        assert!(rejected.is_empty());
        let ok = validate_tool_calls(allowed, &narrowed);
        assert_eq!(ok.valid.len(), 1);
        assert!(ok.errors.is_empty());
    }

    #[test]
    fn muse_glimmer_stream_state_exposes_stop_status_for_rejected_tool_fallback() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let cancel = Arc::new(AtomicBool::new(false));
        let mut st = crate::muse_glimmer::MuseGlimmerStreamState::new_with_eos(
            false,
            false,
            vec!["STOP_NOW".to_string()],
            true,
            crate::muse_glimmer::END_OF_TEXT_ID,
            cancel,
        );
        let text = concat!(
            " to=user<|message|>```json\n{\"k\":1}\n```",
            "<atem:function_calls><atem:invoke name=\"disallowed\"></atem:invoke></atem:function_calls>",
            "STOP_NOW trailing",
        );
        let _ = st.feed_text(text);
        assert!(
            st.is_stopped(),
            "MuseGlimmerStreamState must report is_stopped() when a stop string fired"
        );
    }
}
