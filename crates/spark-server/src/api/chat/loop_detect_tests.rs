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

    // Empty / whitespace FLUX_TOOL_LOOP_GUARD must NOT shadow ATLAS_TOOL_LOOP_GUARD.
    assert!(!tool_loop_guard_from_env_vars(Some(""), Some("0")));
    assert!(!tool_loop_guard_from_env_vars(Some("   "), Some("off")));
    assert!(tool_loop_guard_from_env_vars(Some("1"), Some("0")));
    assert!(tool_loop_guard_from_env_vars(Some(""), Some("")));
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

#[test]
fn stock_policy_zero_false_positives_on_legitimate_coding_workflows() {
    let stock = LoopGuardPolicy {
        agent_guards: false,
        tool_loop_guard: true,
    };

    // 1. Paginated read_file (offset=1, 201, 401, 601, 801)
    let paginated_args: Vec<String> = [1, 201, 401, 601, 801]
        .into_iter()
        .map(|offset| {
            format!(
                r#"{{"path":"/workspace/atlas/flux-engine/crates/spark-server/src/api/chat/mod.rs","offset":{offset},"limit":200}}"#
            )
        })
        .collect();
    let paginated_pairs: Vec<(&str, &str, &str)> = paginated_args
        .iter()
        .map(|a| ("read_file", a.as_str(), "file chunk ok"))
        .collect();
    let (req_pag, mut msgs_pag) = build_tool_history(&paginated_pairs);
    let out_pag = check_loops_with_policy(&req_pag, &mut msgs_pag, 0, true, stock);
    assert!(
        !out_pag.loop_hint_injected && !out_pag.suppress_tool_call,
        "paginated read_file must not trigger stock guard"
    );
    assert_eq!(msgs_pag.last().expect("last").content, "file chunk ok");

    // 2. Five distinct files in the same directory
    let same_dir_args: Vec<String> = [
        "mod.rs",
        "template.rs",
        "thinking.rs",
        "loop_detect.rs",
        "msg_entry.rs",
    ]
    .into_iter()
    .map(|file| {
        format!(
            r#"{{"path":"/workspace/atlas/flux-engine/crates/spark-server/src/api/chat/{file}"}}"#
        )
    })
    .collect();
    let same_dir_pairs: Vec<(&str, &str, &str)> = same_dir_args
        .iter()
        .map(|a| ("read_file", a.as_str(), "file contents"))
        .collect();
    let (req_dir, mut msgs_dir) = build_tool_history(&same_dir_pairs);
    let out_dir = check_loops_with_policy(&req_dir, &mut msgs_dir, 0, true, stock);
    assert!(
        !out_dir.loop_hint_injected && !out_dir.suppress_tool_call,
        "5 distinct files in same dir must not trigger stock guard"
    );

    // 3. Five distinct Bash commands with shared prefix
    let bash_args: Vec<String> = [
        "thinking::tests",
        "template::tests",
        "sampling::tests",
        "msg_entry::tests",
        "loop_detect::tests",
    ]
    .into_iter()
    .map(|filter| {
        format!(
            r#"{{"command":"cargo test -p spark-server --lib api::chat::{filter} -- --nocapture"}}"#
        )
    })
    .collect();
    let bash_pairs: Vec<(&str, &str, &str)> = bash_args
        .iter()
        .map(|a| ("Bash", a.as_str(), "test result: ok"))
        .collect();
    let (req_bash, mut msgs_bash) = build_tool_history(&bash_pairs);
    let out_bash = check_loops_with_policy(&req_bash, &mut msgs_bash, 0, true, stock);
    assert!(
        !out_bash.loop_hint_injected && !out_bash.suppress_tool_call,
        "5 distinct Bash commands with shared prefix must not trigger stock guard"
    );

    // 4. TDD edit_file -> cargo test alternation (7 turns)
    let tdd_pairs = [
        (
            "edit_file",
            r#"{"path":"/workspace/atlas/flux-engine/crates/spark-server/src/api/chat/loop_detect.rs","old_string":"alpha_a","new_string":"alpha_b"}"#,
            "applied",
        ),
        (
            "Bash",
            r#"{"command":"cargo test -p spark-server --lib"}"#,
            "1 failed",
        ),
        (
            "edit_file",
            r#"{"path":"/workspace/atlas/flux-engine/crates/spark-server/src/api/chat/loop_detect.rs","old_string":"beta_a","new_string":"beta_b"}"#,
            "applied",
        ),
        (
            "Bash",
            r#"{"command":"cargo test -p spark-server --lib"}"#,
            "1 failed",
        ),
        (
            "edit_file",
            r#"{"path":"/workspace/atlas/flux-engine/crates/spark-server/src/api/chat/loop_detect.rs","old_string":"gamma_a","new_string":"gamma_b"}"#,
            "applied",
        ),
        (
            "Bash",
            r#"{"command":"cargo test -p spark-server --lib"}"#,
            "1 failed",
        ),
        (
            "edit_file",
            r#"{"path":"/workspace/atlas/flux-engine/crates/spark-server/src/api/chat/loop_detect.rs","old_string":"delta_a","new_string":"delta_b"}"#,
            "applied",
        ),
    ];
    let (req_tdd, mut msgs_tdd) = build_tool_history(&tdd_pairs);
    let out_tdd = check_loops_with_policy(&req_tdd, &mut msgs_tdd, 0, true, stock);
    assert!(
        !out_tdd.loop_hint_injected && !out_tdd.suppress_tool_call,
        "TDD edit_file/cargo-test alternation must not trigger stock guard"
    );

    // Fuzzy suppression remains available when opt-in FLUX_AGENT_GUARDS=1.
    let opt_in = LoopGuardPolicy {
        agent_guards: true,
        tool_loop_guard: true,
    };
    let (req_pag_opt, mut msgs_pag_opt) = build_tool_history(&paginated_pairs);
    let out_pag_opt = check_loops_with_policy(&req_pag_opt, &mut msgs_pag_opt, 0, true, opt_in);
    assert!(
        out_pag_opt.suppress_tool_call,
        "opt-in agent guards still enforce fuzzy Jaccard suppression"
    );
}

#[test]
fn stock_policy_recovers_after_short_reply_and_new_user_turn_without_lockout() {
    let stock = LoopGuardPolicy {
        agent_guards: false,
        tool_loop_guard: true,
    };
    let call = (
        "webfetch",
        r#"{"url":"https://lite.es"}"#,
        "TLS handshake error",
    );

    // Build 5-turn exact loop, then short < 8-token assistant reply, then a new user turn.
    let mut raw_msgs = vec![serde_json::json!({
        "role": "user",
        "content": "Fetch https://lite.es"
    })];
    let mut entries = vec![mk_entry("user", "Fetch https://lite.es")];
    for idx in 0..5 {
        raw_msgs.push(serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": format!("call_{idx}"),
                "type": "function",
                "function": {"name": call.0, "arguments": call.1}
            }]
        }));
        entries.push(mk_entry("assistant", ""));
        raw_msgs.push(serde_json::json!({
            "role": "tool",
            "tool_call_id": format!("call_{idx}"),
            "content": call.2
        }));
        entries.push(mk_entry("tool", call.2));
    }
    // Short < 8-token reply produced after Stage 2 suppression.
    raw_msgs.push(serde_json::json!({
        "role": "assistant",
        "content": "TLS handshake failed."
    }));
    entries.push(mk_entry("assistant", "TLS handshake failed."));

    // Case A: Same turn, follow-up `<tool_response>` after the short < 8-token reply.
    // The short prose reply must NOT be silently dropped, so the loop is broken immediately.
    {
        let mut raw_same = raw_msgs.clone();
        let mut ent_same: Vec<MsgEntry> = entries
            .iter()
            .map(|e| mk_entry(&e.role, &e.content))
            .collect();
        raw_same.push(serde_json::json!({
            "role": "user",
            "content": "<tool_response>extra context</tool_response>"
        }));
        ent_same.push(mk_entry(
            "user",
            "<tool_response>extra context</tool_response>",
        ));
        let req_same: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen3.8-flash-next",
            "messages": raw_same
        }))
        .expect("valid request");
        let out_same = check_loops_with_policy(&req_same, &mut ent_same, 0, true, stock);
        assert!(
            !out_same.loop_hint_injected && !out_same.suppress_tool_call,
            "short < 8-token prose reply must break the active tool loop"
        );
    }

    // Case B: New real user turn after the short < 8-token reply (zero cross-turn lockout).
    raw_msgs.push(serde_json::json!({
        "role": "user",
        "content": "Okay, try reading Cargo.toml instead"
    }));
    entries.push(mk_entry("user", "Okay, try reading Cargo.toml instead"));
    let req_new: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "qwen3.8-flash-next",
        "messages": raw_msgs
    }))
    .expect("valid request");
    let prev_tool_idx = entries
        .iter()
        .rposition(|m| m.role == "tool")
        .expect("prior tool message");
    let out_new = check_loops_with_policy(&req_new, &mut entries, 0, true, stock);
    assert!(
        !out_new.loop_hint_injected && !out_new.suppress_tool_call,
        "new user turn must not be locked out after prior loop"
    );
    assert_eq!(
        entries[prev_tool_idx].content, "TLS handshake error",
        "must never mutate a tool message prior to last_user_idx"
    );
    assert_eq!(
        entries.last().expect("last").content,
        "Okay, try reading Cargo.toml instead"
    );

    // Case C: First retry of the same tool on the new user turn stays passive.
    raw_msgs.push(serde_json::json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_new_0",
            "type": "function",
            "function": {"name": call.0, "arguments": call.1}
        }]
    }));
    entries.push(mk_entry("assistant", ""));
    raw_msgs.push(serde_json::json!({
        "role": "tool",
        "tool_call_id": "call_new_0",
        "content": "TLS handshake error"
    }));
    entries.push(mk_entry("tool", "TLS handshake error"));
    let req_retry: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "qwen3.8-flash-next",
        "messages": raw_msgs
    }))
    .expect("valid request");
    let out_retry = check_loops_with_policy(&req_retry, &mut entries, 1, true, stock);
    assert!(
        !out_retry.loop_hint_injected && !out_retry.suppress_tool_call,
        "new user turn gets a fresh active-turn retry budget"
    );
}

#[test]
fn stock_policy_never_mutates_assistant_prefill_message() {
    let stock = LoopGuardPolicy {
        agent_guards: false,
        tool_loop_guard: true,
    };
    let call = (
        "webfetch",
        r#"{"url":"https://lite.es"}"#,
        "TLS handshake error",
    );
    let (mut req, mut msgs) = build_tool_history(&[call, call, call, call, call]);
    req.messages.push(
        serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": "Based on the error,"
        }))
        .expect("valid assistant prefill"),
    );
    msgs.push(mk_entry("assistant", "Based on the error,"));

    let out = check_loops_with_policy(&req, &mut msgs, 5, true, stock);
    assert!(!out.loop_hint_injected);
    assert!(!out.suppress_tool_call);
    assert_eq!(msgs.last().expect("last").content, "Based on the error,");
    assert!(!append_to_last_tool_or_tail(&mut msgs, " [NOTE]"));
    assert_eq!(msgs.last().expect("last").content, "Based on the error,");
}

#[test]
fn stock_policy_breaks_period_3_tool_loop_warn_at_7_and_suppress_at_8() {
    let stock = LoopGuardPolicy {
        agent_guards: false,
        tool_loop_guard: true,
    };
    let a = ("read_file", r#"{"path":"src/a.rs"}"#, "contents a");
    let b = ("grep", r#"{"pattern":"foo","path":"src"}"#, "match b");
    let c = ("Bash", r#"{"command":"cargo check --lib"}"#, "error c");

    // 6 turns (A-B-C-A-B-C): Hint only; stock stays passive.
    let (req6, mut msgs6) = build_tool_history(&[a, b, c, a, b, c]);
    let out6 = check_loops_with_policy(&req6, &mut msgs6, 0, true, stock);
    assert!(!out6.loop_hint_injected);
    assert!(!out6.suppress_tool_call);

    // 7 turns (A-B-C-A-B-C-A): Stage 1 actionable warning on last tool result.
    let (req7, mut msgs7) = build_tool_history(&[a, b, c, a, b, c, a]);
    let out7 = check_loops_with_policy(&req7, &mut msgs7, 0, true, stock);
    assert!(
        out7.loop_hint_injected,
        "7th turn of period-3 loop must warn"
    );
    assert!(
        !out7.suppress_tool_call,
        "7th turn of period-3 loop allows pivoting before hard-mask"
    );
    let last7 = &msgs7.last().expect("last").content;
    assert!(last7.contains("[LOOP GUARD]"), "{last7}");
    assert!(last7.contains("read_file"), "{last7}");

    // 8 turns (A-B-C-A-B-C-A-B): Stage 2 warning + hard-mask `<tool_call>`.
    let (req8, mut msgs8) = build_tool_history(&[a, b, c, a, b, c, a, b]);
    let out8 = check_loops_with_policy(&req8, &mut msgs8, 0, true, stock);
    assert!(out8.loop_hint_injected);
    assert!(
        out8.suppress_tool_call,
        "8th turn of period-3 loop must hard-mask <tool_call>"
    );
    assert!(
        msgs8
            .last()
            .expect("last")
            .content
            .contains("paused for this turn")
    );
}

#[test]
fn stock_policy_matches_reordered_json_and_distinguishes_case_sensitive_paths() {
    let stock = LoopGuardPolicy {
        agent_guards: false,
        tool_loop_guard: true,
    };

    // JSON key-order + whitespace + trailing URL slash invariance triggers Stage 1 at 4 and Stage 2 at 5.
    let v1 = (
        "webfetch",
        r#"{"a":1,"url":"https://lite.es/"}"#,
        "TLS handshake error",
    );
    let v2 = (
        "webfetch",
        r#"{"url": "https://lite.es", "a": 1}"#,
        "TLS handshake error",
    );
    let (req4, mut msgs4) = build_tool_history(&[v1, v2, v1, v2]);
    let out4 = check_loops_with_policy(&req4, &mut msgs4, 4, true, stock);
    assert!(out4.loop_hint_injected);
    assert!(!out4.suppress_tool_call);

    let (req5, mut msgs5) = build_tool_history(&[v1, v2, v1, v2, v1]);
    let out5 = check_loops_with_policy(&req5, &mut msgs5, 5, true, stock);
    assert!(out5.loop_hint_injected);
    assert!(out5.suppress_tool_call);

    // Case-sensitive non-URL paths (`README.md` != `readme.md`) stay distinct at 4 turns.
    let upper = ("read_file", r#"{"path":"README.md"}"#, "ok");
    let lower = ("read_file", r#"{"path":"readme.md"}"#, "not found");
    let (req_case, mut msgs_case) = build_tool_history(&[upper, lower, upper, lower]);
    let out_case = check_loops_with_policy(&req_case, &mut msgs_case, 0, true, stock);
    assert!(
        !out_case.loop_hint_injected && !out_case.suppress_tool_call,
        "README.md vs readme.md must remain distinct under canonical JSON hashing"
    );
}

#[test]
fn stock_policy_handles_user_role_tool_response_envelopes() {
    let stock = LoopGuardPolicy {
        agent_guards: false,
        tool_loop_guard: true,
    };
    let mut raw_msgs = vec![serde_json::json!({
        "role": "user",
        "content": "Fetch https://lite.es"
    })];
    let mut entries = vec![mk_entry("user", "Fetch https://lite.es")];
    for idx in 0..4 {
        raw_msgs.push(serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": format!("call_{idx}"),
                "type": "function",
                "function": {"name": "webfetch", "arguments": r#"{"url":"https://lite.es"}"#}
            }]
        }));
        entries.push(mk_entry("assistant", ""));
        raw_msgs.push(serde_json::json!({
            "role": "user",
            "content": "<tool_response>\nTLS handshake error\n</tool_response>"
        }));
        entries.push(mk_entry(
            "user",
            "<tool_response>\nTLS handshake error\n</tool_response>",
        ));
    }
    let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "qwen3.8-flash-next",
        "messages": raw_msgs
    }))
    .expect("valid request");
    let out = check_loops_with_policy(&req, &mut entries, 4, true, stock);
    assert!(out.loop_hint_injected);
    assert!(!out.suppress_tool_call);
    assert!(
        entries
            .last()
            .expect("last")
            .content
            .contains("[LOOP GUARD]")
    );
    assert_eq!(entries[0].content, "Fetch https://lite.es");
}
