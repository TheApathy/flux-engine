// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code)]

use crate::main_modules::model_host::CurrentModel;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Json, Response, Sse};
use futures::StreamExt;
use std::sync::Arc;
use tokio_stream::wrappers::ReceiverStream;

use super::chat_stream::chat_completions_stream;
use super::responses_stream::responses_endpoint_stream;
use super::responses_translate::{
    build_responses_usage, emit, find_frame_end, translate_chat_response_to_responses,
};
use crate::AppState;
use crate::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, CompletionChunk,
    CompletionRequest, CompletionResponse, ModelInfo, ModelListResponse, Usage,
};
use crate::tool_parser;

// Sibling-cluster items hoisted from the original `api.rs`. These uses
// give every sub-file access to helpers that the un-split file took for
// granted via single-module visibility.
use super::chat::chat_completions_inner;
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
use super::inference_impl::{extract_thinking, strip_stop_sequences, tokenize_stop_sequences};
use super::inference_types::{
    GrammarSpec, InferenceRequest, InferenceResponse, StreamEvent, TokenLogprobs,
};
use super::sanitizer::{
    F7_STALL_REFUSE_THRESHOLD, F7_STALL_WARN_THRESHOLD, F7StallBuckets, ToolKind, classify_tool,
    extract_bash_final_action, primary_arg_for_tool, sanitize_content_chunk,
};
use super::strip::strip_thinking_tags;

// Re-export sibling helpers via crate::api::* for short paths.
use super::failures::*;
use super::inference_types::*;
use super::sanitizer::*;

pub(super) fn extract_assistant_incoming_message(
    chat: &serde_json::Value,
) -> Option<crate::openai::IncomingMessage> {
    let choice = chat
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())?;
    let msg = choice.get("message")?;
    let text = msg
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let reasoning_content = msg
        .get("reasoning_content")
        .and_then(serde_json::Value::as_str)
        .or_else(|| msg.get("reasoning").and_then(serde_json::Value::as_str))
        .map(str::to_string);
    let tool_calls = msg.get("tool_calls").and_then(|tc| {
        serde_json::from_value::<Vec<tool_parser::IncomingToolCall>>(tc.clone()).ok()
    });
    Some(crate::openai::IncomingMessage {
        role: "assistant".to_string(),
        content: crate::openai::ParsedContent {
            text,
            images: Vec::new(),
            image_text_offsets: Vec::new(),
        },
        reasoning_content,
        tool_calls,
        tool_call_id: None,
        name: None,
    })
}

/// GET /v1/chat/completions/{id} — OpenAI completion-storage retrieval.
///
/// When a prior `POST /v1/chat/completions` with `store: true` persisted a
/// completion, this endpoint returns the stored body verbatim. Otherwise
/// 404 with a clear error so Helicone/Langfuse-style clients fall back.
pub async fn get_stored_completion(
    CurrentModel(state): CurrentModel,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    match state
        .response_store
        .get(&id, crate::response_store::StoredKind::ChatCompletion)
    {
        Some(entry) => Json(entry.body).into_response(),
        None => openai_error_response(
            StatusCode::NOT_FOUND,
            format!(
                "Completion '{id}' not found. It may have expired, or was never stored (set `store: true` on the request to enable storage)."
            ),
        ),
    }
}

// ── Responses API CRUD ──────────────────────────────────────────────
//
// All Responses persisted by `responses_endpoint` (blocking or streaming
// unless `store: false`) are retrievable / deletable / inspectable via
// their `resp_<uuid>` id. The store is the same LRU+TTL backing
// `/v1/chat/completions/{id}`; kind-typed so these handlers only see
// `Response` entries.

/// GET /v1/responses/{id} — retrieve a stored Response body.
pub async fn get_stored_response(
    CurrentModel(state): CurrentModel,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    match state
        .response_store
        .get(&id, crate::response_store::StoredKind::Response)
    {
        Some(entry) => Json(entry.body).into_response(),
        None => openai_error_response_with_param(
            StatusCode::NOT_FOUND,
            format!("Response '{id}' not found. It may have expired or was not stored."),
            Some("id"),
            Some("response_not_found"),
        ),
    }
}

/// DELETE /v1/responses/{id} — forget a stored Response.
///
/// Returns `{id, object:"response.deleted", deleted:true}` on hit and
/// 404 on miss. Deletion removes the entry from the in-memory LRU and,
/// when the filesystem backend is active, unlinks the `<id>.json` file.
pub async fn delete_stored_response(
    CurrentModel(state): CurrentModel,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    let existed = state
        .response_store
        .delete(&id, crate::response_store::StoredKind::Response);
    if existed {
        Json(serde_json::json!({
            "id": id,
            "object": "response.deleted",
            "deleted": true,
        }))
        .into_response()
    } else {
        openai_error_response_with_param(
            StatusCode::NOT_FOUND,
            format!("Response '{id}' not found."),
            Some("id"),
            Some("response_not_found"),
        )
    }
}

/// GET /v1/responses/{id}/input_items — list the items that were fed
/// into the stored Response.
///
/// Supports `limit`, `order`, and `after` / `before` cursor pagination from
/// the OpenAI spec, slicing to `limit` and setting `has_more` when additional
/// items remain beyond the page.
pub async fn list_response_input_items(
    CurrentModel(state): CurrentModel,
    axum::extract::Path(id): axum::extract::Path<String>,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    let Some(entry) = state
        .response_store
        .get(&id, crate::response_store::StoredKind::Response)
    else {
        return openai_error_response_with_param(
            StatusCode::NOT_FOUND,
            format!("Response '{id}' not found."),
            Some("id"),
            Some("response_not_found"),
        );
    };

    // Drop the trailing assistant turn: `input_items` lists what the
    // caller sent in, not what the model produced. The store keeps the
    // full transcript so previous_response_id can resume; we exclude
    // the last assistant message on this endpoint.
    let mut msgs: Vec<crate::openai::IncomingMessage> = entry.messages;
    if msgs.last().is_some_and(|m| m.role == "assistant") {
        msgs.pop();
    }

    let items: Result<Vec<serde_json::Value>, String> = msgs
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let content = m.content.responses_json()?;
            Ok(serde_json::json!({
                "id": format!("item_{id}_{i}"),
                "type": "message",
                "role": m.role,
                "content": content,
            }))
        })
        .collect();
    let items = match items {
        Ok(items) => items,
        Err(e) => {
            tracing::error!("stored message content is invalid: {e:#}");
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Stored message content is invalid".to_string(),
            );
        }
    };

    let order = q.get("order").map(|s| s.as_str()).unwrap_or("asc");
    let limit: usize = q
        .get("limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(20)
        .min(100);
    let (items, has_more) = paginate_input_items(
        items,
        order,
        limit,
        q.get("after").map(String::as_str),
        q.get("before").map(String::as_str),
    );

    let first_id = items
        .first()
        .and_then(|v| v.get("id").and_then(|v| v.as_str()))
        .unwrap_or("")
        .to_string();
    let last_id = items
        .last()
        .and_then(|v| v.get("id").and_then(|v| v.as_str()))
        .unwrap_or("")
        .to_string();
    Json(serde_json::json!({
        "object": "list",
        "data": items,
        "first_id": first_id,
        "last_id": last_id,
        "has_more": has_more,
    }))
    .into_response()
}

fn paginate_input_items(
    mut items: Vec<serde_json::Value>,
    order: &str,
    limit: usize,
    after: Option<&str>,
    before: Option<&str>,
) -> (Vec<serde_json::Value>, bool) {
    if order == "desc" {
        items.reverse();
    }
    if let Some(after_id) = after
        && let Some(pos) = items
            .iter()
            .position(|v| v.get("id").and_then(|id| id.as_str()) == Some(after_id))
    {
        items.drain(..=pos);
    }
    if let Some(before_id) = before
        && let Some(pos) = items
            .iter()
            .position(|v| v.get("id").and_then(|id| id.as_str()) == Some(before_id))
    {
        items.truncate(pos);
    }
    let has_more = items.len() > limit;
    if has_more {
        items.truncate(limit);
    }
    (items, has_more)
}

#[cfg(test)]
mod input_item_pagination_tests {
    use super::paginate_input_items;

    fn sample_items() -> Vec<serde_json::Value> {
        (0..4)
            .map(|i| serde_json::json!({ "id": format!("item_{i}"), "text": i }))
            .collect()
    }

    #[test]
    fn cursor_pagination_honors_order_after_before_and_has_more() {
        let (page1, more1) = paginate_input_items(sample_items(), "asc", 2, None, None);
        assert!(more1);
        assert_eq!(page1.len(), 2);
        assert_eq!(page1[0]["id"], "item_0");
        assert_eq!(page1[1]["id"], "item_1");

        let (page2, more2) = paginate_input_items(sample_items(), "asc", 2, Some("item_1"), None);
        assert!(!more2);
        assert_eq!(page2.len(), 2);
        assert_eq!(page2[0]["id"], "item_2");
        assert_eq!(page2[1]["id"], "item_3");

        let (desc_mid, more3) =
            paginate_input_items(sample_items(), "desc", 5, Some("item_3"), Some("item_0"));
        assert!(!more3);
        assert_eq!(desc_mid.len(), 2);
        assert_eq!(desc_mid[0]["id"], "item_2");
        assert_eq!(desc_mid[1]["id"], "item_1");
    }

    #[test]
    fn extract_assistant_incoming_message_handles_dual_and_null_reasoning() {
        use super::extract_assistant_incoming_message;

        let both_eq = serde_json::json!({"choices":[{"message":{"role":"assistant","content":"ok","reasoning_content":"r1","reasoning":"r1"}}]});
        assert_eq!(
            extract_assistant_incoming_message(&both_eq)
                .unwrap()
                .reasoning_content
                .as_deref(),
            Some("r1")
        );

        let both_diff = serde_json::json!({"choices":[{"message":{"role":"assistant","content":"ok","reasoning_content":"primary","reasoning":"secondary"}}]});
        assert_eq!(
            extract_assistant_incoming_message(&both_diff)
                .unwrap()
                .reasoning_content
                .as_deref(),
            Some("primary")
        );

        let null_primary = serde_json::json!({"choices":[{"message":{"role":"assistant","content":"ok","reasoning_content":null,"reasoning":"fallback"}}]});
        assert_eq!(
            extract_assistant_incoming_message(&null_primary)
                .unwrap()
                .reasoning_content
                .as_deref(),
            Some("fallback")
        );

        let only_alias = serde_json::json!({"choices":[{"message":{"role":"assistant","content":"ok","reasoning":"only_r"}}]});
        assert_eq!(
            extract_assistant_incoming_message(&only_alias)
                .unwrap()
                .reasoning_content
                .as_deref(),
            Some("only_r")
        );
    }
}
