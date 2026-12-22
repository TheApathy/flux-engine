// SPDX-License-Identifier: AGPL-3.0-only

//! Unit tests for scheduler::helpers (loop/fence/F2 detectors).
//! Split out of helpers.rs to keep it ≤500 LoC (CI file-size-cap).
//! Logical child of `helpers` via `#[path]`; `use super::*` resolves
//! to helpers.rs items exactly as before the split.

use super::*;

#[test]
fn honor_eos_policy_refreshes_in_both_model_swap_orders() {
    let default_then_qwen = RefreshableBehaviorFlag::new(false);
    assert!(!default_then_qwen.load());
    default_then_qwen.store(true);
    assert!(
        default_then_qwen.load(),
        "default -> Qwen must enable policy"
    );

    let qwen_then_default = RefreshableBehaviorFlag::new(true);
    assert!(qwen_then_default.load());
    qwen_then_default.store(false);
    assert!(
        !qwen_then_default.load(),
        "Qwen -> default must not leak Qwen EOS semantics"
    );
}

#[test]
fn prefill_first_token_derives_complete_thinking_state() {
    const FIRST: u32 = 11;
    const THINK_END: u32 = 12;
    const EOS: u32 = 13;
    const FENCE: u32 = 14;

    let ordinary = initial_thinking_state(
        true,
        false,
        FIRST,
        Some(THINK_END),
        &[EOS],
        Some(1),
        99,
        Some(FENCE),
        5,
        false,
        false,
    );
    assert!(ordinary.inside_thinking);
    assert!(ordinary.first_is_visible(false));
    assert!(!ordinary.publishes_hidden_boundary());
    assert!(!ordinary.think_ended && !ordinary.think_just_ended);
    assert_eq!(ordinary.thinking_tokens, 1);
    assert!(ordinary.force_end_thinking);
    assert_eq!(ordinary.remaining, 5);

    let close = initial_thinking_state(
        true,
        false,
        THINK_END,
        Some(THINK_END),
        &[EOS],
        Some(2),
        99,
        Some(FENCE),
        5,
        false,
        false,
    );
    assert!(!close.inside_thinking && close.think_ended && close.think_just_ended);
    assert_eq!(close.thinking_tokens, 0);
    assert!(!close.force_end_thinking && close.closed_on_first);
    assert!(!close.first_consumed_silently);
    assert_eq!(close.remaining, 5);

    let silent_close = initial_thinking_state(
        true,
        false,
        THINK_END,
        Some(THINK_END),
        &[EOS],
        Some(0),
        99,
        Some(FENCE),
        1,
        false,
        false,
    );
    assert!(silent_close.closed_on_first && silent_close.first_consumed_silently);
    assert!(!silent_close.first_is_visible(false));
    assert!(silent_close.publishes_hidden_boundary());
    assert!(!silent_close.inside_thinking && silent_close.think_ended);
    assert_eq!(silent_close.remaining, 1);

    let suppressed_eos = initial_thinking_state(
        true,
        false,
        EOS,
        Some(THINK_END),
        &[EOS],
        Some(1),
        99,
        Some(FENCE),
        1,
        false,
        false,
    );
    assert!(suppressed_eos.first_consumed_silently);
    assert!(suppressed_eos.inside_thinking && !suppressed_eos.think_ended);
    assert!(!suppressed_eos.closed_on_first && !suppressed_eos.think_just_ended);
    assert!(!suppressed_eos.first_is_visible(false));
    assert!(!suppressed_eos.publishes_hidden_boundary());
    assert_eq!(suppressed_eos.thinking_tokens, 1);
    assert!(suppressed_eos.force_end_thinking);
    assert_eq!(suppressed_eos.remaining, 1);

    let honored_eos = initial_thinking_state(
        true,
        false,
        EOS,
        Some(THINK_END),
        &[EOS],
        Some(8),
        99,
        Some(FENCE),
        8,
        true,
        false,
    );
    assert!(honored_eos.first_consumed_silently);
    assert!(honored_eos.closed_on_first && honored_eos.think_just_ended);
    assert!(!honored_eos.first_is_visible(false));
    assert!(honored_eos.publishes_hidden_boundary());
    assert!(!honored_eos.inside_thinking && honored_eos.think_ended);
    assert_eq!(honored_eos.thinking_tokens, 1);
    assert!(!honored_eos.force_end_thinking);

    let guarded_eos = initial_thinking_state(
        true,
        false,
        EOS,
        Some(THINK_END),
        &[EOS],
        Some(8),
        99,
        Some(FENCE),
        8,
        true,
        true,
    );
    assert!(guarded_eos.first_consumed_silently);
    assert!(!guarded_eos.closed_on_first && !guarded_eos.think_just_ended);
    assert!(!guarded_eos.publishes_hidden_boundary());
    assert!(guarded_eos.inside_thinking && !guarded_eos.think_ended);

    let spontaneous = initial_thinking_state(
        false,
        true,
        FIRST,
        Some(THINK_END),
        &[EOS],
        None,
        0,
        Some(FENCE),
        5,
        false,
        false,
    );
    assert!(spontaneous.inside_thinking);
    assert_eq!(spontaneous.thinking_tokens, 0);
    assert!(spontaneous.force_end_thinking);
    assert_eq!(spontaneous.thinking_budget, Some(0));
    assert_eq!(spontaneous.remaining, 5);

    let fence = initial_thinking_state(
        true,
        false,
        FENCE,
        Some(THINK_END),
        &[EOS],
        None,
        99,
        Some(FENCE),
        5,
        false,
        false,
    );
    assert!(fence.in_code_fence);
    let content = initial_thinking_state(
        false,
        false,
        FIRST,
        Some(THINK_END),
        &[EOS],
        None,
        99,
        Some(FENCE),
        5,
        false,
        false,
    );
    assert!(!content.inside_thinking && content.think_ended);
    assert_eq!(content.remaining, 4);
}

#[test]
fn detects_period_8_triple_repeat() {
    let pat: Vec<u32> = (1..=8).collect();
    let mut tokens: Vec<u32> = (0..40).collect();
    tokens.extend(pat.iter()); // r1
    tokens.extend(pat.iter()); // r2
    tokens.extend(pat.iter()); // r3
    assert!(detect_thinking_token_loop(&tokens));
}

#[test]
fn rejects_two_repeats() {
    // Even with >= MIN_TOKENS tokens total, only two copies of a
    // period-5 block must not trigger (noise + double is not a
    // degenerate loop).
    let pat: Vec<u32> = (100..=104).collect();
    let mut tokens: Vec<u32> = (0u32..50).collect();
    tokens.extend(pat.iter()); // r1
    tokens.extend(pat.iter()); // r2 only
    assert!(!detect_thinking_token_loop(&tokens));
}

#[test]
fn rejects_numbered_list_reasoning() {
    // Legitimate thinking content: 80 distinct tokens, no repeat.
    let tokens: Vec<u32> = (0u32..80).collect();
    assert!(!detect_thinking_token_loop(&tokens));
}

#[test]
fn detects_short_period_fence_loop() {
    // Simulates `Running ``` bash cd X && cargo test ``` ` as a
    // 10-token repeat. Need at least THINK_LOOP_MIN_TOKENS=48
    // total tokens for the detector to even evaluate, so pad
    // with unique prefix tokens first.
    let pat: Vec<u32> = vec![7, 6, 5, 4, 3, 2, 1, 0, 9, 8];
    let mut tokens: Vec<u32> = (100u32..150).collect(); // prefix pad
    for _ in 0..4 {
        tokens.extend(pat.iter());
    }
    assert!(detect_thinking_token_loop(&tokens));
}

#[test]
fn detects_fence_body_with_varying_prefixes() {
    // The real attractor: fence body (tokens 100..110) is stable
    // but connective prefixes (Running vs Executing) differ
    // between iterations. A strict contiguous-period detector
    // misses this; the substring-repeat detector must catch it.
    let fence: Vec<u32> = vec![100, 101, 102, 103, 104, 105, 106, 107, 108, 109];
    let prefixes: [&[u32]; 4] = [
        &[200, 201],      // "Running:"
        &[202, 203],      // "Executing:"
        &[204, 205, 206], // "I need to run:"
        &[207],           // "Run:"
    ];
    let mut tokens: Vec<u32> = (0..30).collect();
    for pre in prefixes.iter() {
        tokens.extend(pre.iter());
        tokens.extend(fence.iter());
    }
    assert!(
        detect_thinking_token_loop(&tokens),
        "stable fence body across varying prefixes must be detected"
    );
}

#[test]
fn chatml_thinking_cycle_requires_four_role_openers_in_short_tail() {
    const IM_START: u32 = 248_045;
    let productive = vec![10, IM_START, 11, IM_START, 12, IM_START, 13];
    assert!(!detect_chatml_thinking_cycle(&productive, None, IM_START));
    assert!(detect_chatml_thinking_cycle(
        &productive,
        Some(IM_START),
        IM_START
    ));
}

#[test]
fn chatml_thinking_cycle_ignores_old_role_openers_outside_window() {
    const IM_START: u32 = 248_045;
    let mut tokens = vec![IM_START; 4];
    tokens.extend(0..CHATML_THINK_CYCLE_WINDOW as u32);
    assert!(!detect_chatml_thinking_cycle(&tokens, None, IM_START));
}

// ── Content-phase loop detector tests (Claude Code 2026-04-26 fix) ──

#[test]
fn content_loop_detects_sentence_triple_repeat() {
    // Simulates "I see I've been creating Cargo.toml files but the
    // user hasn't given me a task. Let me wait for their
    // instructions." as a 22-token sentence repeating 3× — exactly
    // the Claude Code 2026-04-26 degeneration. Must fire.
    let sentence: Vec<u32> = (1000..1022).collect();
    let mut tokens: Vec<u32> = (0..100).collect(); // prior content
    tokens.extend(sentence.iter()); // r1
    tokens.extend(sentence.iter()); // r2
    tokens.extend(sentence.iter()); // r3
    assert!(
        detect_content_token_loop(&tokens),
        "22-token sentence repeating 3× must trigger content-loop watchdog"
    );
}

#[test]
fn content_loop_rejects_short_responses() {
    // Below CONTENT_LOOP_MIN_TOKENS — must not fire even on a
    // visible repeat. The watchdog should give short responses
    // breathing room.
    let pat: Vec<u32> = (1..=10).collect();
    let mut tokens: Vec<u32> = (50..80).collect();
    tokens.extend(pat.iter());
    tokens.extend(pat.iter());
    tokens.extend(pat.iter());
    assert!(
        !detect_content_token_loop(&tokens),
        "responses under {} tokens must not trigger watchdog",
        CONTENT_LOOP_MIN_TOKENS
    );
}

#[test]
fn content_loop_rejects_legitimate_prose() {
    // 200 distinct tokens of prose — no repeat. Must not fire.
    let tokens: Vec<u32> = (0u32..200).collect();
    assert!(
        !detect_content_token_loop(&tokens),
        "legitimate prose with no repeat must not trigger watchdog"
    );
}

#[test]
fn content_loop_rejects_two_repeats() {
    // Two copies of a 30-token block with prior context — common
    // in legitimate "the user said X. The user said X again."
    // exposition. Should NOT fire (need 3+ repeats).
    let sentence: Vec<u32> = (500..530).collect();
    let mut tokens: Vec<u32> = (0..100).collect();
    tokens.extend(sentence.iter());
    tokens.extend(sentence.iter()); // r2 only
    assert!(
        !detect_content_token_loop(&tokens),
        "two repeats in content must not trigger (need 3)"
    );
}

// F2 confidence-run + code-fence tests moved to `confidence_tests.rs`
// alongside the helpers themselves (`confidence.rs`).

// ── Digit-normalized content-loop watchdog ───────────────────────
// Regression for the 2026-05-17 Qwen3.6-27B greedy degeneration:
// `- B(46) = N\n- B(47) = M\n …` — fixed line template, varying
// integer payload, runs to max_tokens. Convention: structural token
// ids 1..=11, numeric ids 100..=199; mask len 1100 (prefix noise
// ids 900..=990 are out of the numeric range → structural).

fn numeric_mask() -> Vec<bool> {
    let mut m = vec![false; 1100];
    for (i, slot) in m.iter_mut().enumerate() {
        *slot = (100..=199).contains(&i);
    }
    m
}

/// 12-token template `[1..=6, <num>, 7..=11]`; `num` varies each
/// repeat so the exact detector cannot match, but normalization
/// collapses every repeat to an identical period.
fn varying_template_stream(repeats: u32) -> Vec<u32> {
    let mut t: Vec<u32> = (900u32..990).collect(); // 90 structural-noise prefix
    for k in 0..repeats {
        t.extend([1, 2, 3, 4, 5, 6]);
        t.push(100 + k); // distinct numeric payload per repeat
        t.extend([7, 8, 9, 10, 11]);
    }
    t
}

#[test]
fn norm_fires_on_varying_numeric_template() {
    let t = varying_template_stream(5);
    let mask = numeric_mask();
    assert!(
        !detect_content_token_loop(&t),
        "exact detector must miss: integer tokens differ every repeat"
    );
    assert!(
        detect_content_token_loop_normalized(&t, &mask),
        "normalized detector must catch the fixed template (5 repeats >= 4)"
    );
}

#[test]
fn norm_rejects_3item_list_and_pure_columns() {
    let mask = numeric_mask();

    // (a) Only 3 repeats — below CONTENT_LOOP_NORM_MIN_REPEATS (4):
    // a legitimate 3-item numbered list must not hard-stop.
    let three = varying_template_stream(3);
    assert!(
        !detect_content_token_loop_normalized(&three, &mask),
        "3 repeats < NORM_MIN_REPEATS=4 must not fire"
    );

    // (b) Pure-number column (period has no structural token):
    // structural prefix keeps global has_struct true, so the
    // per-period needle requirement is what must reject it.
    let mut col: Vec<u32> = (900u32..990).collect();
    for k in 0..6 {
        col.extend([100 + k; 12]); // 12 numeric tokens, no structural
    }
    assert!(
        !detect_content_token_loop_normalized(&col, &mask),
        "pure-number period (no structural token) is the exact path's job"
    );

    // (c) Pure-prose period (no numeric token): early-out on
    // !has_sentinel — left to the exact detector.
    let mut prose: Vec<u32> = (900u32..960).collect();
    for _ in 0..6 {
        prose.extend([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }
    assert!(
        !detect_content_token_loop_normalized(&prose, &mask),
        "pure-prose period (no numeric) must defer to exact detector"
    );
}

#[test]
fn exact_prose_loop_still_caught_regression() {
    // Byte-identical period x4, no mask: the EXACT detector must
    // still fire — guards that detect_token_loop_with_period's
    // duplication did not perturb detect_token_loop.
    let mut t: Vec<u32> = (900u32..990).collect();
    for _ in 0..4 {
        t.extend([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }
    assert!(
        detect_content_token_loop(&t),
        "exact byte-identical content loop must still be caught"
    );
}

#[test]
fn observed_ten_token_cycle_is_caught_in_both_phases() {
    // Regression sequence for a ten-token pathological cycle that previously
    // repeated unchecked for tens of thousands of tokens. Speculative emission
    // must recognize it whether the request is still in the reasoning phase or
    // has entered the content phase.
    const CYCLE: [u32; 10] = [15, 20, 18, 92, 198, 59, 76367, 90, 19, 13];
    let mut tokens: Vec<u32> = (900u32..996).collect();
    for _ in 0..42 {
        tokens.extend(CYCLE);
    }

    assert!(detect_thinking_token_loop(&tokens));
    assert!(detect_content_token_loop(&tokens));
    assert!(detect_catastrophic_content_loop(&tokens));
}

#[test]
fn catastrophic_guard_requires_32_contiguous_cycles() {
    const CYCLE: [u32; 10] = [15, 20, 18, 92, 198, 59, 76367, 90, 19, 13];
    let mut tokens: Vec<u32> = (0u32..202).collect();
    for _ in 0..31 {
        tokens.extend(CYCLE);
    }
    assert_eq!(tokens.len(), 512);
    assert!(!detect_catastrophic_content_loop(&tokens));

    tokens.extend(CYCLE);
    assert!(detect_catastrophic_content_loop(&tokens));
}

#[test]
fn catastrophic_guard_rejects_scattered_repetition() {
    const CYCLE: [u32; 10] = [15, 20, 18, 92, 198, 59, 76367, 90, 19, 13];
    let mut tokens = Vec::new();
    for separator in 0..40u32 {
        tokens.extend(CYCLE);
        tokens.push(100_000 + separator);
    }
    tokens.resize(CATASTROPHIC_LOOP_MIN_TOKENS, 42);
    assert!(!detect_catastrophic_content_loop(&tokens));
}

#[test]
fn norm_fires_on_variable_length_digit_runs() {
    // The real shape: `- B(46) = 104509868777\n` — digit-level
    // tokenizer, so the index and value are RUNS of single-digit
    // tokens of DIFFERING length each line. Run-collapse must make
    // `- B(<run>) = <run>\n` identical regardless of digit count.
    let mask = numeric_mask();
    // structural template: [1,2,3] <idx-run> [4,5] <val-run> [6,7,8]
    // → collapsed period = 3 + 1 + 2 + 1 + 3 = 10 (>= PERIOD_MIN 8).
    let mut t: Vec<u32> = (900u32..990).collect();
    for k in 0..5u32 {
        t.extend([1, 2, 3]);
        // index run: 2..3 digit tokens, length varies with k
        t.extend(std::iter::repeat_n(100 + (k % 10), 2 + (k % 2) as usize));
        t.extend([4, 5]);
        // value run: 9..13 digit tokens, length varies with k
        t.extend(std::iter::repeat_n(101 + (k % 9), 9 + k as usize));
        t.extend([6, 7, 8]);
    }
    assert!(
        !detect_content_token_loop(&t),
        "exact detector misses: digit-run lengths differ every line"
    );
    assert!(
        detect_content_token_loop_normalized(&t, &mask),
        "run-collapse must catch the variable-length digit-run template"
    );
}

#[test]
fn norm_inert_with_empty_mask() {
    // mask=&[] → is_numeric always false → no sentinel → early-out.
    let t = varying_template_stream(5);
    assert!(
        !detect_content_token_loop_normalized(&t, &[]),
        "empty mask must make the normalized path inert (fail-open)"
    );
}

// ── Forced-token fast-path kill-switch parsing ──────────────────────────────

#[test]
fn forced_token_fastpath_default_enabled() {
    // Env unset → fast-path on (the default; output is bit-identical to
    // the sampled path so there is no reason to ship it off).
    assert!(parse_forced_token_fastpath(None));
}

#[test]
fn forced_token_fastpath_disabled_by_truthy() {
    // Explicit truthy values disable the fast-path (the kill-switch).
    assert!(!parse_forced_token_fastpath(Some("1")));
    assert!(!parse_forced_token_fastpath(Some("true")));
    assert!(!parse_forced_token_fastpath(Some("TRUE")));
    assert!(!parse_forced_token_fastpath(Some("  true  ")));
}

#[test]
fn forced_token_fastpath_enabled_by_falsy_or_junk() {
    // Anything that is not an explicit truthy value keeps it enabled —
    // `0`, `false`, empty, and junk all mean "do not disable".
    assert!(parse_forced_token_fastpath(Some("0")));
    assert!(parse_forced_token_fastpath(Some("false")));
    assert!(parse_forced_token_fastpath(Some("")));
    assert!(parse_forced_token_fastpath(Some("yes")));
}

#[test]
fn muse_glimmer_initial_thinking_state_tracks_channel_when_enabled_and_stays_off_when_disabled() {
    let _guard = crate::muse_glimmer::TestServingGuard::new(true);
    const FIRST: u32 = 11;
    const EOS: u32 = crate::muse_glimmer::EOT_ID;

    // Thinking enabled with `think_end_token = None` enters `inside_thinking = true`.
    let active = initial_thinking_state(
        true,
        false,
        FIRST,
        None,
        &[EOS],
        Some(3686),
        0,
        None,
        4096,
        false,
        false,
    );
    assert!(active.inside_thinking);
    assert!(!active.think_ended);
    assert_eq!(active.thinking_tokens, 1);
    assert_eq!(active.thinking_budget, Some(3686));
    assert_eq!(active.remaining, 4096);

    // Immediate `<|eom|>` at token 0 closes the thought channel right away.
    let immediate_close = initial_thinking_state(
        true,
        false,
        crate::muse_glimmer::EOM_ID,
        None,
        &[EOS],
        Some(3686),
        0,
        None,
        4096,
        false,
        false,
    );
    assert!(!immediate_close.inside_thinking);
    assert!(immediate_close.think_ended);
    assert!(immediate_close.closed_on_first);

    // `enable_thinking = false` (prefilled `to=user<|message|>`) keeps thinking off.
    let disabled = initial_thinking_state(
        false,
        false,
        FIRST,
        None,
        &[EOS],
        None,
        0,
        None,
        4096,
        false,
        false,
    );
    assert!(!disabled.inside_thinking);
    assert!(!disabled.think_ended);
    assert_eq!(disabled.remaining, 4095);
}

#[test]
fn muse_glimmer_prefill_first_token_grammar_and_eom_deferral() {
    use crate::muse_glimmer::{EOM_ID, EOT_ID, MESSAGE_ID, START_ID, TestServingGuard};
    use crate::scheduler::prefill_a_step::prefill_first_token_applies_grammar;
    use crate::scheduler::think_budget_nudge::{set_test_channel_close, set_test_tokens};
    use std::sync::Arc;

    // Non-Muse-Glimmer models without `</think>` still apply grammar on token 0.
    {
        let _off = TestServingGuard::new(false);
        assert!(prefill_first_token_applies_grammar(true, None));
        assert!(!prefill_first_token_applies_grammar(true, Some(99)));
    }

    // Muse Glimmer opens `to=self` when `enable_thinking=true` despite
    // `think_end_token == None`: token 0 MUST keep grammar dormant.
    let _on = TestServingGuard::new(true);
    assert!(!prefill_first_token_applies_grammar(true, None));
    assert!(prefill_first_token_applies_grammar(false, None));

    // When a content grammar is active and token 0 is `<|eom|>`, defer exiting
    // thinking until `<|start|>assistant to=user<|message|>` is forced.
    set_test_channel_close(None, Arc::from(vec![EOM_ID, START_ID, 52, MESSAGE_ID]));
    let deferred = initial_thinking_state_with_grammar(
        true,
        false,
        EOM_ID,
        None,
        &[EOT_ID],
        Some(128),
        0,
        None,
        256,
        false,
        false,
        true,
    );
    set_test_tokens(None);
    assert!(
        deferred.inside_thinking,
        "grammar-constrained first-token <|eom|> must keep grammar dormant until <|message|>"
    );
    assert!(!deferred.closed_on_first);
    assert!(!deferred.think_ended);
}

#[test]
fn non_prompt_opened_thinking_models_activate_grammar_on_direct_answer_and_enter_on_start_token() {
    use crate::scheduler::prefill_a_step::prefill_first_token_applies_grammar;

    const THINK_START: u32 = 42;
    const THINK_END: u32 = 43;
    const JSON_LBRACE: u32 = 123;
    const EOS: u32 = 2;

    let _mode = ScopedPromptThinkingModeGuard::new(false, Some(THINK_START));
    let _glimmer_off = crate::muse_glimmer::TestServingGuard::new(false);

    // Gemma 4 / Mistral (`prompt_opens_think = false`): token 0 applies grammar immediately.
    assert!(prefill_first_token_applies_grammar(true, Some(THINK_END)));
    assert!(prefill_first_token_applies_grammar(false, Some(THINK_END)));

    // Direct JSON first token (`{`) stays outside thinking (`inside_thinking = false`).
    let direct = initial_thinking_state_with_grammar_and_start(
        true,
        false,
        JSON_LBRACE,
        Some(THINK_END),
        Some(THINK_START),
        &[EOS],
        Some(256),
        64,
        None,
        512,
        false,
        false,
        true,
    );
    assert!(!direct.inside_thinking);
    assert!(!direct.think_ended);
    assert!(!direct.closed_on_first);
    assert!(direct.first_is_visible(false));
    assert_eq!(direct.thinking_tokens, 0);
    assert_eq!(direct.remaining, 511);

    // Opening delimiter (`<|channel>` / `[THINK]`) enters thinking while preserving
    // requested `thinking_budget` and visibility for downstream decoders.
    let opened = initial_thinking_state_with_grammar_and_start(
        true,
        false,
        THINK_START,
        Some(THINK_END),
        Some(THINK_START),
        &[EOS],
        Some(256),
        64,
        None,
        512,
        false,
        false,
        true,
    );
    assert!(opened.inside_thinking);
    assert!(!opened.think_ended);
    assert!(!opened.closed_on_first);
    assert!(opened.first_is_visible(false));
    assert_eq!(opened.thinking_budget, Some(256));
    assert_eq!(opened.thinking_tokens, 0);
    assert_eq!(opened.remaining, 512);
    assert!(!opened.force_end_thinking);

    // Zero requested budget + opener arms immediate force-exit.
    let zero_budget = initial_thinking_state_with_grammar_and_start(
        true,
        false,
        THINK_START,
        Some(THINK_END),
        Some(THINK_START),
        &[EOS],
        Some(0),
        64,
        None,
        512,
        false,
        false,
        false,
    );
    assert!(zero_budget.inside_thinking);
    assert!(zero_budget.force_end_thinking);
}
