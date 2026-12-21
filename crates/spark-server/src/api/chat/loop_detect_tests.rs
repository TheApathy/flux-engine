// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

fn mk_entry(role: &str, content: &str) -> MsgEntry {
    MsgEntry {
        role: role.to_string(),
        content: content.to_string(),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
        image_count: 0,
        image_text_offsets: Vec::new(),
    }
}

fn build_tool_history(pairs: &[(&str, &str, &str)]) -> (ChatCompletionRequest, Vec<MsgEntry>) {
    let mut raw_msgs = vec![serde_json::json!({
        "role": "user",
        "content": "Fetch the site and summarize it"
    })];
    let mut entries = vec![mk_entry("user", "Fetch the site and summarize it")];
    for (idx, (tool, args, result)) in pairs.iter().enumerate() {
        raw_msgs.push(serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": format!("call_{idx}"),
                "type": "function",
                "function": {"name": tool, "arguments": args}
            }]
        }));
        entries.push(mk_entry("assistant", ""));
        raw_msgs.push(serde_json::json!({
            "role": "tool",
            "tool_call_id": format!("call_{idx}"),
            "content": result
        }));
        entries.push(mk_entry("tool", result));
    }
    let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "qwen3.8-flash-next",
        "messages": raw_msgs
    }))
    .expect("valid test ChatCompletionRequest");
    (req, entries)
}

#[test]
fn tool_loop_guard_env_defaults_on_and_honors_opt_out() {
    assert!(tool_loop_guard_from_env(None));
    assert!(tool_loop_guard_from_env(Some("1")));
    assert!(tool_loop_guard_from_env(Some("true")));
    assert!(!tool_loop_guard_from_env(Some("0")));
    assert!(!tool_loop_guard_from_env(Some("off")));
    assert!(!tool_loop_guard_from_env(Some("FALSE")));
}

#[test]
fn stock_policy_stays_passive_on_three_retries_then_warns_at_4_and_suppresses_at_5() {
    let stock = LoopGuardPolicy {
        agent_guards: false,
        tool_loop_guard: true,
    };
    let call = (
        "webfetch",
        r#"{"url":"https://lite.es"}"#,
        "TLS handshake error",
    );

    let (req3, mut msgs3) = build_tool_history(&[call, call, call]);
    let out3 = check_loops_with_policy(&req3, &mut msgs3, 3, true, stock);
    assert!(!out3.loop_hint_injected);
    assert!(!out3.suppress_tool_call);
    assert_eq!(msgs3.last().expect("last").content, "TLS handshake error");

    let (req4, mut msgs4) = build_tool_history(&[call, call, call, call]);
    let out4 = check_loops_with_policy(&req4, &mut msgs4, 4, true, stock);
    assert!(
        out4.loop_hint_injected,
        "4th repeat must inject tool-result warning"
    );
    assert!(
        !out4.suppress_tool_call,
        "4th repeat allows pivoting to another tool"
    );
    let last4 = &msgs4.last().expect("last").content;
    assert!(last4.contains("[LOOP GUARD]"), "{last4}");
    assert!(last4.contains("webfetch"), "{last4}");

    let (req5, mut msgs5) = build_tool_history(&[call, call, call, call, call]);
    let out5 = check_loops_with_policy(&req5, &mut msgs5, 5, true, stock);
    assert!(out5.loop_hint_injected);
    assert!(
        out5.suppress_tool_call,
        "5th repeat must hard-mask <tool_call>"
    );
    assert!(
        msgs5
            .last()
            .expect("last")
            .content
            .contains("paused for this turn")
    );
}

#[test]
fn stock_policy_breaks_alternating_ab_tool_loop_and_attaches_to_tool_result() {
    let stock = LoopGuardPolicy {
        agent_guards: false,
        tool_loop_guard: true,
    };
    let a = ("Bash", r#"{"command":"git status --short"}"#, "clean");
    let b = ("Bash", r#"{"command":"cargo check --lib"}"#, "error[E0425]");

    // 4 turns (A-B-A-B) is only Hint; stock stays passive.
    let (req4, mut msgs4) = build_tool_history(&[a, b, a, b]);
    let out4 = check_loops_with_policy(&req4, &mut msgs4, 0, true, stock);
    assert!(!out4.loop_hint_injected);
    assert!(!out4.suppress_tool_call);

    // 5 turns (A-B-A-B-A): Stage 1 actionable warning on last tool result.
    let (req5, mut msgs5) = build_tool_history(&[a, b, a, b, a]);
    let out5 = check_loops_with_policy(&req5, &mut msgs5, 0, true, stock);
    assert!(out5.loop_hint_injected);
    assert!(!out5.suppress_tool_call);
    assert!(msgs5.last().expect("last").content.contains("Bash"));

    // 6 turns (A-B-A-B-A-B): Stage 2 warning + hard-mask `<tool_call>`.
    let (req6, mut msgs6) = build_tool_history(&[a, b, a, b, a, b]);
    let out6 = check_loops_with_policy(&req6, &mut msgs6, 0, true, stock);
    assert!(out6.loop_hint_injected);
    assert!(out6.suppress_tool_call);
}

#[test]
fn opt_out_disables_default_tool_loop_guard() {
    let disabled = LoopGuardPolicy {
        agent_guards: false,
        tool_loop_guard: false,
    };
    let call = (
        "webfetch",
        r#"{"url":"https://lite.es"}"#,
        "TLS handshake error",
    );
    let (req5, mut msgs5) = build_tool_history(&[call, call, call, call, call]);
    let out5 = check_loops_with_policy(&req5, &mut msgs5, 5, true, disabled);
    assert!(!out5.loop_hint_injected);
    assert!(!out5.suppress_tool_call);
}
