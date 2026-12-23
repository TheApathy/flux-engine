// SPDX-License-Identifier: AGPL-3.0-only

//! Unit tests for `confidence.rs` (F2 confidence-run + code-fence
//! pure helpers). Split out of `helpers_tests.rs` when the F2 helpers
//! moved to `confidence.rs` to keep both files ≤500 LoC. Logical child
//! of `confidence` via `#[path]`; `use super::*` resolves to
//! `confidence.rs` items.

use super::*;

// ── Code-fence guard for the F2 confidence early-stop ──────────────
// Regression coverage for the 2026-05-17 thinkbrake bug: the model
// drafting a ```python block inside <think> produced 30+ consecutive
// ≥0.95 tokens, tripping F2 and force-injecting </think> mid-line.

const FENCE: u32 = 71093; // Qwen3.x atomic ``` token

#[test]
fn fence_toggles_on_fence_token() {
    assert!(
        toggle_code_fence(false, FENCE, Some(FENCE)),
        "``` opens fence"
    );
    assert!(
        !toggle_code_fence(true, FENCE, Some(FENCE)),
        "``` closes fence"
    );
}

#[test]
fn fence_unchanged_by_non_fence_token() {
    assert!(!toggle_code_fence(false, 42, Some(FENCE)));
    assert!(toggle_code_fence(true, 42, Some(FENCE)));
}

#[test]
fn fence_guard_disabled_when_no_fence_token() {
    // Tokenizer split ``` → guard inert, never enters a fence.
    assert!(!toggle_code_fence(false, FENCE, None));
}

#[test]
fn o200k_multi_variant_fence_tokens_open_and_close_symmetrically() {
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            super::super::helpers::set_test_code_fence_tokens(None);
        }
    }

    let _reset = ResetGuard;
    // Simulate o200k triple-backtick token variants: `1488` ("```\n"), `2223` ("```"), `6453` ("\n```\n").
    super::super::helpers::set_test_code_fence_tokens(Some(std::sync::Arc::from(vec![
        6453, 1488, 2223,
    ])));

    let mut in_fence = false;
    // Open with `2223` ("```"), close with `6453` ("\n```\n") — must NOT get stuck true.
    in_fence = toggle_code_fence(in_fence, 2223, Some(2223));
    assert!(in_fence, "2223 opens fence");
    in_fence = toggle_code_fence(in_fence, 42, Some(2223));
    assert!(in_fence, "ordinary token stays inside fence");
    in_fence = toggle_code_fence(in_fence, 6453, Some(2223));
    assert!(!in_fence, "6453 closes fence opened by 2223");

    // Open with `1488` ("```\n"), close with `2223` ("```").
    in_fence = toggle_code_fence(in_fence, 1488, Some(2223));
    assert!(in_fence, "1488 opens fence");
    in_fence = toggle_code_fence(in_fence, 2223, Some(2223));
    assert!(!in_fence, "2223 closes fence opened by 1488");

    // Passing `None` keeps the guard disabled even when vocab fence IDs are registered.
    assert!(!toggle_code_fence(false, 1488, None));
    assert!(!toggle_code_fence(false, 6453, None));
}

#[test]
fn f2_arms_after_30_confident_tokens() {
    // Pure accumulator: 30 consecutive confident tokens arm the brake.
    let mut run = 0;
    let mut fired = false;
    for _ in 0..CONFIDENCE_RUN_LIMIT {
        let (next, fire) = confidence_run_step(true, run);
        run = next;
        fired |= fire;
    }
    assert_eq!(run, CONFIDENCE_RUN_LIMIT);
    assert!(fired, "30 consecutive confident tokens must arm F2");
}

#[test]
fn f2_run_breaks_on_non_confident_token() {
    let (run, fire) = confidence_run_step(false, 25);
    assert_eq!(run, 0);
    assert!(!fire);
}

#[test]
fn f2_accumulates_inside_code_too() {
    // Detection runs everywhere — code is finite and must still be
    // brakeable. (Mid-statement safety is the *injection* gate's job,
    // see `defer_*` tests below — NOT suppression of detection.)
    let (run, fire) = confidence_run_step(true, 29);
    assert_eq!(run, 30);
    assert!(
        fire,
        "F2 arms even inside a fence; injection is what defers"
    );
}

// ── should_inject_think_end: the safe-boundary defer gate ─────────
// This is the core of the 2026-05-17 fix: the forced </think> may be
// armed mid-code-block, but it must not be *injected* there.

#[test]
fn defer_injection_while_in_code_fence() {
    assert!(
        !should_inject_think_end(true, true, false),
        "armed brake must NOT inject </think> mid-code-fence (would split a statement)"
    );
}

#[test]
fn inject_once_fence_closes() {
    assert!(
        should_inject_think_end(true, false, false),
        "armed brake fires cleanly once the ``` fence has closed"
    );
}

#[test]
fn hard_override_breaks_unbounded_in_fence_defer() {
    // The 2026-05-17 chess regression: model writes its whole
    // answer as a ```block inside <think>, fence never closes,
    // budget brake deferred forever. hard_override must force the
    // injection even mid-fence.
    assert!(
        should_inject_think_end(true, true, true),
        "armed + in-fence + budget massively overrun must HARD-inject </think>"
    );
    // Not armed → still nothing, even with override.
    assert!(!should_inject_think_end(false, true, true));
}

#[test]
fn no_injection_when_not_armed() {
    assert!(!should_inject_think_end(false, false, false));
    assert!(!should_inject_think_end(false, true, false));
}

#[test]
fn lcb_abc400_c_runway_override_prevents_in_fence_starvation_of_content() {
    // Regression: budget=3072 on max_output_tokens=4096 previously deferred
    // </think> inside an unclosed ``` fence until 3*3072 = 9216 > 4096, so
    // emit_step truncated at 4096 with finish_reason="length" and content="".
    let max_output = 4096usize;
    let budget = Some(3072u32);
    assert_eq!(min_answer_runway(max_output), 409);

    // Just after budget=3072 while inside a code fence, deferral is allowed
    // so a closing ``` can terminate the code block cleanly.
    assert!(!compute_think_defer_hard_override(
        3072, budget, 3072, max_output
    ));
    assert!(!should_inject_think_end(
        true,
        true,
        compute_think_defer_hard_override(3072, budget, 3072, max_output),
    ));

    // At 4096 - 409 = 3687 output tokens, the answer-runway floor kicks in and
    // forces </think> even inside an unclosed fence.
    assert!(!compute_think_defer_hard_override(
        3686, budget, 3686, max_output
    ));
    assert!(compute_think_defer_hard_override(
        3687, budget, 3687, max_output
    ));
    assert!(should_inject_think_end(
        true,
        true,
        compute_think_defer_hard_override(3687, budget, 3687, max_output),
    ));
}

#[test]
fn min_answer_runway_scales_cleanly_across_small_and_large_budgets() {
    assert_eq!(min_answer_runway(0), 0);
    assert_eq!(min_answer_runway(1), 1);
    assert_eq!(min_answer_runway(100), 50);
    assert_eq!(min_answer_runway(512), 256);
    assert_eq!(min_answer_runway(1024), 256);
    assert_eq!(min_answer_runway(2048), 256);
    assert_eq!(min_answer_runway(4096), 409);
    assert_eq!(min_answer_runway(32768), 3276);
    assert_eq!(min_answer_runway(65536), 4096);
    assert_eq!(min_answer_runway(131072), 4096);
}

#[test]
fn bug5_thinking_close_due_budget_ssot_explicit_budget_vs_runway() {
    // Explicit budget Some(460) with max_output_tokens=512 (runway cutoff=256):
    // must NOT fire at runway 256..=459, and MUST fire at 460.
    assert_eq!(thinking_close_due_budget(256, Some(460), 256, 512), None);
    assert_eq!(thinking_close_due_budget(459, Some(460), 459, 512), None);
    assert_eq!(
        thinking_close_due_budget(460, Some(460), 460, 512),
        Some(460)
    );

    // Explicit budget Some(14) with max_output_tokens=16 (runway cutoff=8).
    assert_eq!(thinking_close_due_budget(8, Some(14), 8, 16), None);
    assert_eq!(thinking_close_due_budget(13, Some(14), 13, 16), None);
    assert_eq!(thinking_close_due_budget(14, Some(14), 14, 16), Some(14));

    // Explicit budget Some(0) fires immediately even at 0 tokens.
    assert_eq!(thinking_close_due_budget(0, Some(0), 0, 512), Some(0));

    // Unbounded thinking (None) closes at runway cutoff (512 - 256 = 256).
    assert_eq!(thinking_close_due_budget(255, None, 255, 512), None);
    assert_eq!(thinking_close_due_budget(256, None, 256, 512), Some(256));

    // Zero max_output_tokens disables runway close when budget is None.
    assert_eq!(thinking_close_due_budget(999, None, 999, 0), None);
}
