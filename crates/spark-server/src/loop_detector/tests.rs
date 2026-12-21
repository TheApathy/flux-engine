// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

fn sig_text_only(text: &str) -> Signature {
    Signature::build(text, std::iter::empty())
}

fn sig_with_tool(text: &str, name: &str, args: &str) -> Signature {
    Signature::build(text, std::iter::once((name, args)))
}

#[test]
fn empty_recent_returns_none() {
    assert_eq!(detect(&[]), LoopState::None);
    assert_eq!(
        detect(&[sig_text_only("hello world how are you doing today")]),
        LoopState::None
    );
}

#[test]
fn three_distinct_messages_no_loop() {
    let recent = vec![
        sig_text_only("the quick brown fox jumps over the lazy dog"),
        sig_text_only("once upon a time there was a small village"),
        sig_text_only("rust is a systems programming language designed for safety"),
    ];
    assert_eq!(detect(&recent), LoopState::None);
}

#[test]
fn three_identical_intros_fire_loop() {
    // Cross-turn prose loop — failure pattern from dump 2026-04-25
    // seq=35 msgs[11/15/17/19].
    let intro = "I will create a proper echo server for you. Let me write \
                     a clean implementation with axum and serde.";
    let recent = vec![
        sig_text_only(intro),
        sig_text_only(intro),
        sig_text_only(intro),
    ];
    let v = detect(&recent);
    assert!(
        matches!(v, LoopState::Suppress { .. } | LoopState::Hint { .. }),
        "got {v:?}"
    );
}

#[test]
fn identical_tool_args_fire_loop() {
    // Repeated identical `cargo init` tool invocation loop.
    let cmd = r#"{"command":"mkdir -p /tmp/axum-test-5 && cd /tmp/axum-test-5 && cargo init --name axum_echo_server"}"#;
    let recent = vec![
        sig_with_tool("", "Bash", cmd),
        sig_with_tool("", "Bash", cmd),
        sig_with_tool("", "Bash", cmd),
        sig_with_tool("", "Bash", cmd),
    ];
    let v = detect(&recent);
    assert!(matches!(v, LoopState::Suppress { .. }), "got {v:?}");
}

#[test]
fn different_tool_args_with_same_name_do_not_fire() {
    let recent = vec![
        sig_with_tool("", "Bash", r#"{"command":"ls /a"}"#),
        sig_with_tool("", "Bash", r#"{"command":"echo hi"}"#),
        sig_with_tool("", "Bash", r#"{"command":"pwd"}"#),
    ];
    // Token overlap is "Bash command" — high enough to fire on
    // small sets. Our threshold should resist this; if it
    // fails, raise SHINGLE_ORDER.
    let v = detect(&recent);
    assert_eq!(v, LoopState::None, "got {v:?}");
}

#[test]
fn slightly_varied_intros_still_fire() {
    // The model often paraphrases its intro slightly — must
    // catch this too.
    let a = "I'll create a proper echo server using axum and serde with full tests.";
    let b = "I'll create a proper echo server using axum and serde with passing tests.";
    let c = "I'll create a proper echo server using axum and serde, including tests.";
    let recent = vec![sig_text_only(a), sig_text_only(b), sig_text_only(c)];
    let v = detect(&recent);
    assert!(
        matches!(v, LoopState::Hint { .. } | LoopState::Suppress { .. }),
        "near-identical paraphrases must trigger detection: {v:?}"
    );
}

#[test]
fn moderate_similarity_3_turns_now_suppress() {
    // Regression for threshold recalibration.
    // Four turns where the assistant repeats the same core sentence with a
    // small trailing variation (Jaccard ~0.52–0.73 across pairs).
    //
    // With HIGH=0.65 and MODERATE=0.50, `Suppress` fires rather than `Hint`.
    let common = "Let me create the necessary files for the Axum server with an echo endpoint and passing tests in the project directory now";
    let recent = vec![
        sig_text_only(&format!("{common} immediately")),
        sig_text_only(&format!("{common} carefully")),
        sig_text_only(&format!("{common} step by step")),
        sig_text_only(&format!("{common} as planned")),
    ];
    let v = detect(&recent);
    assert!(
        matches!(v, LoopState::Suppress { .. }),
        "post-recalibration: 4 turns sharing the same long prose stem must Suppress: {v:?}"
    );
}

#[test]
fn moderate_band_with_065_max_suppress() {
    // After lowering HIGH_SIMILARITY to 0.65, a 3-turn run whose
    // max pair similarity lands inside the [0.65, 0.80) band must
    // escalate to Suppress (was Hint at the old 0.80 bar).
    // 13 distinct shared words (10 shared 4-shingles) + 2 distinct trailing
    // words per turn -> pairwise Jaccard = 10 / (10 + 4) = 0.7143.
    let s = "the quick brown fox jumps over every lazy hound near tall oak trees";
    let recent = vec![
        sig_text_only(&format!("{s} alpha one")),
        sig_text_only(&format!("{s} bravo two")),
        sig_text_only(&format!("{s} charlie three")),
    ];
    let v = detect(&recent);
    assert!(
        matches!(v, LoopState::Suppress { score, .. } if (0.65..0.80).contains(&score)),
        "3-turn run with Jaccard in [0.65, 0.80) must Suppress: {v:?}"
    );
}

#[test]
fn empty_signatures_are_skipped_not_counted() {
    // A 4-byte heartbeat in the middle should not break a real
    // 3-turn loop on either side of it.
    let intro =
        "I will create a proper echo server for you. Let me write a clean implementation now.";
    let recent = vec![
        sig_text_only(intro),
        sig_text_only(""), // empty — skipped by detector
        sig_text_only(intro),
        sig_text_only(intro),
    ];
    let v = detect(&recent);
    assert!(
        matches!(v, LoopState::Suppress { .. } | LoopState::Hint { .. }),
        "got {v:?}"
    );
}

#[test]
fn one_off_repeat_does_not_trigger_suppress() {
    // Two identical messages is normal (e.g., the model retries
    // a transient failure). Must NOT escalate to Suppress on two
    // turns alone.
    let intro =
        "I will create a proper echo server for you. Let me write a clean implementation now.";
    let recent = vec![sig_text_only(intro), sig_text_only(intro)];
    let v = detect(&recent);
    assert_eq!(v, LoopState::None, "two-turn repeat is not yet a loop");
}

#[test]
fn signature_below_min_tokens_is_empty() {
    // Even if some shingles could be formed at order < SHINGLE_ORDER,
    // we explicitly zero short channels so trivial echoes don't
    // produce noise.
    let s = Signature::build("yes", std::iter::empty());
    assert!(
        s.is_empty(),
        "1-token text below MIN_CHANNEL_TOKENS must yield empty signature"
    );
}

#[test]
fn short_identical_tool_calls_below_min_tokens_fire_suppress() {
    // Regression for issue #42: `webfetch({"url":"https://lite.es"})` has only
    // 5 alphanumeric tokens (< MIN_CHANNEL_TOKENS=8) and used to produce an
    // empty signature, letting 62 identical calls slip past the detector.
    let args = r#"{"url":"https://lite.es"}"#;
    let recent = vec![
        sig_with_tool("", "webfetch", args),
        sig_with_tool("", "webfetch", args),
        sig_with_tool("", "webfetch", args),
        sig_with_tool("", "webfetch", args),
    ];
    let v = detect(&recent);
    assert_eq!(
        v,
        LoopState::Suppress {
            score: 1.0,
            run_length: 4,
            channel: SimilarityChannel::Tools,
            period: 1,
            exact_tools_match: true,
        }
    );
}

#[test]
fn short_tool_calls_trailing_slash_variant_matches() {
    // Issue #42 replay: repetition_penalty shifted the URL to a trailing-slash
    // variant of the same failing call; canonical hashing catches it.
    let a = r#"{"url":"https://lite.es"}"#;
    let b = r#"{"url":"https://lite.es/"}"#;
    let recent = vec![
        sig_with_tool("", "webfetch", b),
        sig_with_tool("", "webfetch", a),
        sig_with_tool("", "webfetch", b),
        sig_with_tool("", "webfetch", a),
    ];
    let v = detect(&recent);
    assert!(
        matches!(
            v,
            LoopState::Suppress {
                run_length: 4,
                channel: SimilarityChannel::Tools,
                period: 1,
                exact_tools_match: true,
                ..
            }
        ),
        "trailing-slash URL variant must trigger exact Tools Suppress: {v:?}"
    );
}

#[test]
fn short_tool_calls_differing_only_in_punctuation_stay_distinct() {
    let recent = vec![
        sig_with_tool("", "calc", r#"{"n":-1}"#),
        sig_with_tool("", "calc", r#"{"n":1}"#),
        sig_with_tool("", "calc", r#"{"n":-2}"#),
        sig_with_tool("", "calc", r#"{"n":2}"#),
    ];
    assert_eq!(detect(&recent), LoopState::None);
}

#[test]
fn alternating_ab_tool_loop_hints_at_4_and_suppresses_at_5() {
    // Regression for issue #42 incident #2: alternating A-B-A-B shell commands.
    let a = sig_with_tool("", "Bash", r#"{"command":"git status --short"}"#);
    let b = sig_with_tool("", "Bash", r#"{"command":"cargo check --lib"}"#);

    let four = vec![b.clone(), a.clone(), b.clone(), a.clone()];
    assert_eq!(
        detect(&four),
        LoopState::Hint {
            score: 1.0,
            run_length: 4,
            channel: SimilarityChannel::Tools,
            period: 2,
        }
    );

    let five = vec![a.clone(), b.clone(), a.clone(), b.clone(), a.clone()];
    assert_eq!(
        detect(&five),
        LoopState::Suppress {
            score: 1.0,
            run_length: 5,
            channel: SimilarityChannel::Tools,
            period: 2,
            exact_tools_match: true,
        }
    );
}

#[test]
fn alternating_abc_tool_loop_hints_at_6_and_suppresses_at_7() {
    let a = sig_with_tool("", "read_file", r#"{"path":"src/a.rs"}"#);
    let b = sig_with_tool("", "read_file", r#"{"path":"src/b.rs"}"#);
    let c = sig_with_tool("", "read_file", r#"{"path":"src/c.rs"}"#);

    let six = vec![
        c.clone(),
        b.clone(),
        a.clone(),
        c.clone(),
        b.clone(),
        a.clone(),
    ];
    assert_eq!(
        detect(&six),
        LoopState::Hint {
            score: 1.0,
            run_length: 6,
            channel: SimilarityChannel::Tools,
            period: 3,
        }
    );

    let seven = vec![
        a.clone(),
        c.clone(),
        b.clone(),
        a.clone(),
        c.clone(),
        b.clone(),
        a.clone(),
    ];
    assert_eq!(
        detect(&seven),
        LoopState::Suppress {
            score: 1.0,
            run_length: 7,
            channel: SimilarityChannel::Tools,
            period: 3,
            exact_tools_match: true,
        }
    );

    let eight = vec![
        b.clone(),
        a.clone(),
        c.clone(),
        b.clone(),
        a.clone(),
        c.clone(),
        b.clone(),
        a.clone(),
    ];
    assert_eq!(
        detect(&eight),
        LoopState::Suppress {
            score: 1.0,
            run_length: 8,
            channel: SimilarityChannel::Tools,
            period: 3,
            exact_tools_match: true,
        }
    );
}

#[test]
fn partial_alternation_does_not_false_positive() {
    let a = sig_with_tool("", "Bash", r#"{"command":"ls src"}"#);
    let b = sig_with_tool("", "Bash", r#"{"command":"cat Cargo.toml"}"#);
    let c = sig_with_tool("", "Bash", r#"{"command":"git diff"}"#);
    assert_eq!(
        detect(&[a.clone(), b.clone(), a.clone(), c.clone()]),
        LoopState::None
    );
    assert_eq!(detect(&[b, a.clone(), c, a]), LoopState::None);
}

#[test]
fn similarity_channel_name_is_const() {
    const TEXT: &str = SimilarityChannel::Text.name();
    const TOOLS: &str = SimilarityChannel::Tools.name();
    const COMBINED: &str = SimilarityChannel::Combined.name();
    assert_eq!(TEXT, "text");
    assert_eq!(TOOLS, "tools");
    assert_eq!(COMBINED, "combined");
}

#[test]
fn json_canonical_key_order_whitespace_and_url_trailing_slash_invariance() {
    let variants = [
        r#"{"a":1,"url":"https://lite.es/"}"#,
        r#"{"url": "https://lite.es", "a": 1}"#,
        r#"{ "a" : 1 , "url" : "HTTPS://Lite.ES/" }"#,
        r#"{"url":"https://lite.es","a":1}"#,
    ];
    let recent: Vec<Signature> = variants
        .iter()
        .map(|args| sig_with_tool("", "webfetch", args))
        .collect();
    assert_eq!(
        detect(&recent),
        LoopState::Suppress {
            score: 1.0,
            run_length: 4,
            channel: SimilarityChannel::Tools,
            period: 1,
            exact_tools_match: true,
        }
    );

    // Trailing `/` right before `?` or `#` on `http://` / `https://` URLs.
    let query_variants = [
        r#"{"url":"https://lite.es/docs/?q=1#top","nested":{"y":2,"x":1}}"#,
        r#"{"nested":{"x":1,"y":2},"url":"https://lite.es/docs?q=1#top"}"#,
        r#"{"url":"https://lite.es/docs/?q=1#top","nested":{"x":1,"y":2}}"#,
        r#"{"nested":{"y":2,"x":1},"url":"https://lite.es/docs?q=1#top"}"#,
    ];
    let recent_q: Vec<Signature> = query_variants
        .iter()
        .map(|args| sig_with_tool("", "webfetch", args))
        .collect();
    assert_eq!(
        detect(&recent_q),
        LoopState::Suppress {
            score: 1.0,
            run_length: 4,
            channel: SimilarityChannel::Tools,
            period: 1,
            exact_tools_match: true,
        }
    );

    let frag_variants = [
        r#"{"url":"http://lite.es/#sec"}"#,
        r#"{"url":"http://lite.es#sec"}"#,
        r#"{"url":"http://lite.es/#sec"}"#,
        r#"{"url":"http://lite.es#sec"}"#,
    ];
    let recent_f: Vec<Signature> = frag_variants
        .iter()
        .map(|args| sig_with_tool("", "webfetch", args))
        .collect();
    assert_eq!(
        detect(&recent_f),
        LoopState::Suppress {
            score: 1.0,
            run_length: 4,
            channel: SimilarityChannel::Tools,
            period: 1,
            exact_tools_match: true,
        }
    );
}

#[test]
fn json_canonical_preserves_case_and_slashes_on_non_url_paths_and_keys() {
    let upper = sig_with_tool("", "read_file", r#"{"path":"README.md"}"#);
    let lower = sig_with_tool("", "read_file", r#"{"path":"readme.md"}"#);
    assert_ne!(upper.exact_tools, lower.exact_tools);
    assert_eq!(
        detect(&[upper.clone(), lower.clone(), upper.clone(), lower.clone()]),
        LoopState::Hint {
            score: 1.0,
            run_length: 4,
            channel: SimilarityChannel::Tools,
            period: 2,
        },
        "README.md and readme.md must NOT collapse to period-1 identical calls"
    );

    // Distinct key case stays distinct.
    let key_upper = sig_with_tool("", "read_file", r#"{"Path":"src/lib.rs"}"#);
    let key_lower = sig_with_tool("", "read_file", r#"{"path":"src/lib.rs"}"#);
    assert_ne!(key_upper.exact_tools, key_lower.exact_tools);

    // Non-URL trailing slash is NOT stripped.
    let slash = sig_with_tool("", "read_file", r#"{"path":"/tmp/dir/"}"#);
    let no_slash = sig_with_tool("", "read_file", r#"{"path":"/tmp/dir"}"#);
    assert_ne!(slash.exact_tools, no_slash.exact_tools);

    // URL path case is preserved while scheme/host are case-insensitive.
    let url_upper = sig_with_tool("", "webfetch", r#"{"url":"https://lite.es/README.md"}"#);
    let url_lower = sig_with_tool("", "webfetch", r#"{"url":"https://lite.es/readme.md"}"#);
    assert_ne!(url_upper.exact_tools, url_lower.exact_tools);
}

#[test]
fn short_prose_reply_breaks_tool_loop_while_blank_heartbeat_is_skipped() {
    let call = sig_with_tool("", "webfetch", r#"{"url":"https://lite.es"}"#);
    let short_reply = sig_text_only("Site failed with TLS error.");
    assert!(short_reply.is_empty());
    assert!(!short_reply.is_blank());

    // A short < 8-token prose reply at the head must break a 5-turn exact loop.
    let after_reply = vec![
        short_reply,
        call.clone(),
        call.clone(),
        call.clone(),
        call.clone(),
        call.clone(),
    ];
    assert_eq!(detect(&after_reply), LoopState::None);

    // A truly blank whitespace heartbeat is still skipped.
    let blank = sig_text_only("   \n\t ");
    assert!(blank.is_blank());
    let with_blank = vec![call.clone(), blank, call.clone(), call.clone(), call];
    assert_eq!(
        detect(&with_blank),
        LoopState::Suppress {
            score: 1.0,
            run_length: 4,
            channel: SimilarityChannel::Tools,
            period: 1,
            exact_tools_match: true,
        }
    );
}

#[test]
fn fuzzy_paginated_and_tdd_tool_calls_never_mark_exact_tools_match() {
    // Paginated read_file calls share a long path prefix (high Jaccard) but
    // differ in offset; must NEVER set `exact_tools_match: true`.
    let paginated: Vec<Signature> = [801, 601, 401, 201, 1]
        .into_iter()
        .map(|offset| {
            sig_with_tool(
                "",
                "read_file",
                &format!(
                    r#"{{"path":"/workspace/project/crates/spark-server/src/api/chat/mod.rs","offset":{offset},"limit":200}}"#
                ),
            )
        })
        .collect();
    let v_pag = detect(&paginated);
    assert!(
        matches!(
            v_pag,
            LoopState::Suppress {
                exact_tools_match: false,
                ..
            }
        ),
        "paginated read_file should be fuzzy Suppress with exact_tools_match=false, got {v_pag:?}"
    );

    // TDD alternation: identical cargo test + distinct edits to same long path.
    let test_call = sig_with_tool(
        "",
        "Bash",
        r#"{"command":"cargo test -p spark-server --lib"}"#,
    );
    let edit = |old: &str, new: &str| {
        sig_with_tool(
            "",
            "edit_file",
            &format!(
                r#"{{"path":"/workspace/project/crates/spark-server/src/api/chat/loop_detect.rs","old_string":"{old}","new_string":"{new}"}}"#
            ),
        )
    };
    let tdd = vec![
        test_call.clone(),
        edit("gamma_old", "gamma_new"),
        test_call.clone(),
        edit("beta_old", "beta_new"),
        test_call,
        edit("alpha_old", "alpha_new"),
    ];
    let v_tdd = detect(&tdd);
    assert!(
        matches!(
            v_tdd,
            LoopState::Suppress {
                exact_tools_match: false,
                ..
            }
        ),
        "TDD alternation should be fuzzy Suppress with exact_tools_match=false, got {v_tdd:?}"
    );
}

#[test]
fn long_exact_tool_loop_prefers_exact_tools_over_combined_and_fuzzy_prefix() {
    let long_cmd = r#"{"command":"mkdir -p /tmp/axum-test-5 && cd /tmp/axum-test-5 && cargo init --name axum_echo_server"}"#;
    let older_fuzzy = r#"{"command":"mkdir -p /tmp/axum-test-5 && cd /tmp/axum-test-5 && cargo init --name axum_other_server"}"#;
    let intro =
        "Let me initialize the Axum echo server crate in the temporary workspace directory now.";
    let recent = vec![
        sig_with_tool(intro, "Bash", long_cmd),
        sig_with_tool(intro, "Bash", long_cmd),
        sig_with_tool(intro, "Bash", long_cmd),
        sig_with_tool(intro, "Bash", long_cmd),
        sig_with_tool(intro, "Bash", older_fuzzy),
    ];
    assert_eq!(
        detect(&recent),
        LoopState::Suppress {
            score: 1.0,
            run_length: 4,
            channel: SimilarityChannel::Tools,
            period: 1,
            exact_tools_match: true,
        }
    );
}
