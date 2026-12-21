// SPDX-License-Identifier: AGPL-3.0-only
//
// Loop detection + spinning detection + task-pin re-anchor block,
// extracted from `chat::chat_completions_inner` (wave 4g).
//
// Inputs: the request (so we can scan history) and the in-progress
// `messages` vec (mutated to inject hints / anchors). Outputs are
// returned via `LoopDetectOut` so the orchestrator can wire them
// into the downstream sampling-bias logic.

use crate::openai::{ChatCompletionRequest, IncomingMessage};

use super::msg_entry::MsgEntry;

/// Default-on cross-turn tool-loop circuit breaker (`FLUX_TOOL_LOOP_GUARD` /
/// `ATLAS_TOOL_LOOP_GUARD`, default `true`). Breaks runaway consecutive
/// (`>= 4` turns) and alternating (`A-B-A-B-A`, `A-B-C-A-B-C-A`) exact tool-call
/// loops even when full `FLUX_AGENT_GUARDS` are disabled (issue #42).
/// Set `0`, `off`, or `false` to opt out.
pub(crate) fn tool_loop_guard_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let flux = std::env::var("FLUX_TOOL_LOOP_GUARD").ok();
        let atlas = std::env::var("ATLAS_TOOL_LOOP_GUARD").ok();
        tool_loop_guard_from_env_vars(flux.as_deref(), atlas.as_deref())
    })
}

fn tool_loop_guard_from_env_vars(flux: Option<&str>, atlas: Option<&str>) -> bool {
    let raw = [flux, atlas]
        .into_iter()
        .find_map(|opt| opt.filter(|v| !v.trim().is_empty()));
    tool_loop_guard_from_env(raw)
}

fn tool_loop_guard_from_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

#[derive(Debug, Clone, Copy)]
struct LoopGuardPolicy {
    agent_guards: bool,
    tool_loop_guard: bool,
}

fn is_tool_response_message(role: &str, content: &str) -> bool {
    role == "tool" || (role == "user" && content.trim_start().starts_with("<tool_response>"))
}

fn is_real_user_message(role: &str, content: &str) -> bool {
    role == "user" && !content.trim_start().starts_with("<tool_response>")
}

fn active_turn_start_entries(messages: &[MsgEntry]) -> usize {
    messages
        .iter()
        .rposition(|m| is_real_user_message(&m.role, &m.content))
        .map_or(0, |idx| idx + 1)
}

fn build_assistant_signatures(
    messages: &[IncomingMessage],
) -> Vec<crate::loop_detector::Signature> {
    messages
        .iter()
        .rev()
        .filter(|m| m.role == "assistant")
        .filter(|m| {
            let has_tools = m.tool_calls.as_deref().is_some_and(|c| !c.is_empty());
            has_tools || !m.content.text.trim().is_empty()
        })
        .take(10)
        .map(|m| {
            let calls: Vec<(&str, &str)> = m
                .tool_calls
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .map(|tc| (tc.function.name.as_str(), tc.function.arguments.as_str()))
                .collect();
            crate::loop_detector::Signature::build(&m.content.text, calls)
        })
        .collect()
}

fn recent_loop_tool_names(active_messages: &[IncomingMessage], period: usize) -> String {
    let mut names: Vec<&str> = Vec::new();
    let mut turns_seen = 0usize;
    let max_turns = period.max(1);
    for m in active_messages.iter().rev() {
        if m.role != "assistant" {
            continue;
        }
        let Some(calls) = m.tool_calls.as_deref().filter(|c| !c.is_empty()) else {
            continue;
        };
        for tc in calls {
            let name = tc.function.name.as_str();
            if !name.is_empty() && !names.contains(&name) {
                names.push(name);
            }
        }
        turns_seen += 1;
        if turns_seen >= max_turns {
            break;
        }
    }
    if names.is_empty() {
        "tool".to_string()
    } else {
        names.join(", ")
    }
}

/// Append a loop notice strictly within the active turn (after the last
/// non-`<tool_response>` user message), preferring the latest tool response
/// and never mutating an `assistant` prefill message.
fn append_to_last_tool_or_tail(messages: &mut [MsgEntry], note: &str) -> bool {
    let start = active_turn_start_entries(messages);
    let active = &mut messages[start..];
    if active.last().is_none_or(|m| m.role == "assistant") {
        return false;
    }
    let idx = active
        .iter()
        .rposition(|m| is_tool_response_message(&m.role, &m.content))
        .unwrap_or(active.len() - 1);
    active[idx].content.push_str(note);
    true
}

pub(super) struct LoopDetectOut {
    /// True when the verdict was Suppress OR spinning detection
    /// fired. Caller flips the `<tool_call>` token bias to avoid
    /// re-emitting tool calls for one turn.
    pub(super) suppress_tool_call: bool,
    /// Run-length of the most recent loop (or 0). Caller threads
    /// this into the exponential `<tool_call>` logit-bias decay.
    pub(super) tool_call_repeat_count: usize,
    /// Whether loop/spinning detection changed the rendered conversation.
    pub(super) loop_hint_injected: bool,
    /// Number of rendered messages receiving a verbatim task-pin reminder.
    pub(super) task_pin_anchor_count: u32,
}

pub(super) fn check_loops(
    req: &ChatCompletionRequest,
    messages: &mut [MsgEntry],
    consecutive_tool_errors: u32,
    tools_active: bool,
) -> LoopDetectOut {
    let policy = LoopGuardPolicy {
        agent_guards: super::super::chat_phases::agent_guards_enabled(),
        tool_loop_guard: tool_loop_guard_enabled(),
    };
    check_loops_with_policy(req, messages, consecutive_tool_errors, tools_active, policy)
}

fn check_loops_with_policy(
    req: &ChatCompletionRequest,
    messages: &mut [MsgEntry],
    consecutive_tool_errors: u32,
    tools_active: bool,
    policy: LoopGuardPolicy,
) -> LoopDetectOut {
    let mut suppress_tool_call = false;
    let mut tool_call_repeat_count: usize = 0;
    let mut loop_hint_injected = false;
    let mut task_pin_anchor_count = 0u32;

    if !tools_active {
        return LoopDetectOut {
            suppress_tool_call,
            tool_call_repeat_count,
            loop_hint_injected,
            task_pin_anchor_count,
        };
    }

    let active_req_start = req
        .messages
        .iter()
        .rposition(|m| is_real_user_message(&m.role, &m.content.text))
        .map_or(0, |idx| idx + 1);
    let active_req_messages = &req.messages[active_req_start..];
    let tail_is_tool_result = req
        .messages
        .last()
        .is_some_and(|m| is_tool_response_message(&m.role, &m.content.text));

    let agent_guards = policy.agent_guards;
    let signatures = if agent_guards {
        build_assistant_signatures(&req.messages)
    } else {
        build_assistant_signatures(active_req_messages)
    };
    let verdict = crate::loop_detector::detect(&signatures);

    // Spinning detection — independent signal: if the model has
    // produced ≥5 consecutive short, low-content responses,
    // something is structurally wrong even if no two are similar.
    let mut recent_short: usize = 0;
    for m in req.messages.iter().rev() {
        if m.role != "assistant" {
            continue;
        }
        let tool_args_len: usize = m.tool_calls.as_ref().map_or(0, |tcs| {
            tcs.iter().map(|tc| tc.function.arguments.len()).sum()
        });
        let is_substantial = m.content.text.len() >= 500 || tool_args_len >= 100;
        if is_substantial {
            break;
        }
        recent_short += 1;
        if recent_short >= 8 {
            break;
        }
    }
    let spinning = recent_short >= 5;

    match &verdict {
        crate::loop_detector::LoopState::Suppress {
            score,
            run_length,
            channel,
            period,
            exact_tools_match: _,
        } => {
            if agent_guards {
                tracing::warn!(
                    score = *score,
                    run_length = *run_length,
                    period = *period,
                    channel = channel.name(),
                    "Loop detector → SUPPRESS: hard-mask <tool_call> for one turn"
                );
                suppress_tool_call = true;
            }
            tool_call_repeat_count = *run_length;
            crate::metrics::LOOP_DETECTOR_VERDICTS
                .with_label_values(&["suppress", channel.name(), if spinning { "1" } else { "0" }])
                .inc();
        }
        crate::loop_detector::LoopState::Hint {
            score,
            run_length,
            channel,
            period,
        } => {
            if agent_guards {
                tracing::info!(
                    score = *score,
                    run_length = *run_length,
                    period = *period,
                    channel = channel.name(),
                    "Loop detector → HINT: inject progress notice (no hard-mask)"
                );
            } else {
                tracing::info!(
                    score = *score,
                    run_length = *run_length,
                    period = *period,
                    channel = channel.name(),
                    "Loop detector → HINT (observe-only; guards disabled)"
                );
            }
            tool_call_repeat_count = *run_length;
            crate::metrics::LOOP_DETECTOR_VERDICTS
                .with_label_values(&["hint", channel.name(), if spinning { "1" } else { "0" }])
                .inc();
        }
        crate::loop_detector::LoopState::None => {
            crate::metrics::LOOP_DETECTOR_VERDICTS
                .with_label_values(&["none", "n/a", if spinning { "1" } else { "0" }])
                .inc();
        }
    }
    if spinning && agent_guards {
        tracing::warn!(
            recent_short,
            "Spinning detection fired — suppressing <tool_call>"
        );
        suppress_tool_call = true;
    }

    // Default-on severe tool-loop circuit breaker (issue #42):
    // When full `FLUX_AGENT_GUARDS` is off, stay completely passive for normal
    // 1–3 turn retries and for all fuzzy `Tools`/`Combined` Jaccard matches
    // (legitimate paginated reads, multi-file edits, TDD cycles). Escalate in
    // two stages ONLY on active-turn exact canonical tool-call loops whose
    // request tail is a tool result (`period = 1` >= 4, `period = 2` >= 5,
    // `period = 3` >= 7):
    //   Stage 1 (`warn_at`): attach an actionable warning onto the last `tool`
    //     result so the model can pivot to a different tool/source or answer.
    //   Stage 2 (`>= warn_at + 1`): attach a stronger warning AND hard-mask
    //     `<tool_call>` for one turn to break the self-reinforcing attractor.
    if !agent_guards
        && policy.tool_loop_guard
        && tail_is_tool_result
        && let crate::loop_detector::LoopState::Suppress {
            score,
            run_length,
            channel: crate::loop_detector::SimilarityChannel::Tools,
            period,
            exact_tools_match: true,
        } = &verdict
    {
        let warn_at = if *period == 1 { 4 } else { 2 * *period + 1 };
        if *run_length >= warn_at {
            let tool_label = recent_loop_tool_names(active_req_messages, *period);
            let escalate_suppress = *run_length > warn_at;
            let note = if escalate_suppress {
                format!(
                    "\n\n[LOOP GUARD] Repeated tool-call loop detected ({tool_label}, \
                     {run_length} turns, period={period}). Do NOT call the same tool with \
                     the same arguments again. Tool calls are paused for this turn: explain \
                     the failure or answer the user directly based on what you already know."
                )
            } else {
                format!(
                    "\n\n[LOOP GUARD] You have already repeated this tool call ({tool_label}) \
                     across {run_length} recent turns without making progress. Do NOT repeat \
                     the same call or arguments again: switch to a different tool, source, or \
                     approach, or stop retrying and report the error to the user."
                )
            };
            if append_to_last_tool_or_tail(messages, &note) {
                loop_hint_injected = true;
            }
            if escalate_suppress {
                suppress_tool_call = true;
                tracing::warn!(
                    score = *score,
                    run_length = *run_length,
                    period = *period,
                    channel = crate::loop_detector::SimilarityChannel::Tools.name(),
                    tools = %tool_label,
                    "Tool-loop guard → SUPPRESS: attached escalating tool-result warning and hard-masked <tool_call>"
                );
            } else {
                tracing::warn!(
                    score = *score,
                    run_length = *run_length,
                    period = *period,
                    channel = crate::loop_detector::SimilarityChannel::Tools.name(),
                    tools = %tool_label,
                    "Tool-loop guard → WARN: attached actionable warning to last tool result"
                );
            }
        }
    }

    // Single hint, used for both Suppress and Hint verdicts when FLUX_AGENT_GUARDS=1.
    let loop_active = !matches!(verdict, crate::loop_detector::LoopState::None);
    let inject_hint = agent_guards && (loop_active || spinning);
    if inject_hint {
        let hint = "\n\n<IMPORTANT>\nYour recent turns have produced \
                    output very similar to earlier turns. Before \
                    continuing: (1) inspect the CURRENT state with \
                    read-only tools so you can see what is already \
                    done; (2) if the user's request is already \
                    satisfied, summarise and stop; (3) otherwise \
                    identify the SPECIFIC remaining gap and address \
                    only that — do not retry the same approach or \
                    regenerate work that already exists.\n</IMPORTANT>";
        if append_to_last_tool_or_tail(messages, hint) {
            loop_hint_injected = true;
        }
    }

    // Goal re-anchor (P1.3 + #4 per-turn spread), gated behind FLUX_AGENT_GUARDS=1.
    if agent_guards
        && crate::task_pin::should_inject(loop_active || spinning, consecutive_tool_errors)
        && let Some(goal) = crate::task_pin::extract_original_goal(&req.messages, |m| {
            (m.role.as_str(), m.content.text.as_str())
        })
    {
        let n_failures = consecutive_tool_errors as usize + tool_call_repeat_count;
        let reminder = crate::task_pin::build_reminder(goal, n_failures.max(1));
        // Find indices of the last two tool/user messages.
        let mut anchor_idxs: Vec<usize> = Vec::with_capacity(2);
        for (i, m) in messages.iter().enumerate().rev() {
            if m.role == "tool" || m.role == "user" {
                anchor_idxs.push(i);
                if anchor_idxs.len() >= 2 {
                    break;
                }
            }
        }
        let anchored_count = anchor_idxs.len();
        for idx in anchor_idxs {
            messages[idx].content.push_str(&reminder);
            task_pin_anchor_count = task_pin_anchor_count.saturating_add(1);
        }
        // Fallback: still anchor on the last message.
        if anchored_count == 0
            && let Some(last) = messages.last_mut()
        {
            last.content.push_str(&reminder);
            task_pin_anchor_count = 1;
        }
        tracing::info!(
            n_failures,
            anchored_count = anchored_count.max(1),
            "task_pin: injected verbatim-goal reminder"
        );
        crate::metrics::TASK_PIN_INJECTIONS.inc();
    }

    LoopDetectOut {
        suppress_tool_call,
        tool_call_repeat_count,
        loop_hint_injected,
        task_pin_anchor_count,
    }
}

#[cfg(test)]
#[path = "loop_detect_tests.rs"]
mod tests;
