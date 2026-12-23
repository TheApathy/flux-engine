// SPDX-License-Identifier: AGPL-3.0-only

//! F2 confidence-run + code-fence pure helpers, extracted from
//! `helpers.rs` to keep that file ≤500 LoC. These drive the F2
//! confidence early-stop and the safe-boundary `</think>` injection
//! gate; they are pure parity/accumulator functions, unit-tested
//! directly without any `ActiveSeq` / logits mocking.

use super::helpers::watchdog_params;

/// Whether `tok` toggles a markdown code fence (`"```"`).
///
/// `fence_tok == None` disables the guard (fail-open). When `Some(f)`, matches
/// `f` directly or any vocab code-fence token registered on model load via
/// [`super::helpers::set_code_fence_tokens`] (so multi-variant tokenizers like
/// `o200k` open and close fences symmetrically across IDs such as `1488`,
/// `2223`, and `6453`).
#[must_use]
pub fn is_code_fence_token(tok: u32, fence_tok: Option<u32>) -> bool {
    if fence_tok == Some(tok) {
        return true;
    }
    fence_tok.is_some() && super::helpers::is_registered_code_fence_token(tok)
}

/// Flip `in_fence` when the just-sampled token `tok` is a markdown ```
/// code-fence token. `fence_tok == None` (tokenizer has no fence tokens)
/// disables the guard: the fence state can never become `true`, so F2 keeps
/// its prior behaviour (fail-open, PCND — no implicit default, the absence is
/// explicit and inert).
///
/// Pure parity function — the single source of truth for fence
/// tracking, called from the decode token-accept path.
pub fn toggle_code_fence(in_fence: bool, tok: u32, fence_tok: Option<u32>) -> bool {
    if is_code_fence_token(tok, fence_tok) {
        !in_fence
    } else {
        in_fence
    }
}

/// `CONFIDENCE_RUN_LIMIT` (30) is the historical default; the live limit
/// is `watchdog_params().confidence_run_length` (MODEL.toml-tunable).
pub const CONFIDENCE_RUN_LIMIT: u32 = 30;

/// F2 only arms after this many thinking tokens — the model needs room to
/// plan (numbered lists / step-by-step reasoning have high per-token
/// confidence but are NOT signs the model is done thinking). Shared by the
/// plain decode path (`process_seq_logits`) and the think-spec accept
/// filter's fast-path window check (`think_spec_accept`), so the two can
/// never disagree about when the F2 window opens.
pub const CONFIDENCE_EARLY_STOP_MIN_THINKING: u32 = 400;

/// F2 confidence-run accumulator. Given whether the current token is
/// high-confidence (top-1 softmax ≥ 0.95) and the prior consecutive
/// run length, return `(new_run, should_arm_force_end)`.
///
/// Pure accumulator — runs the SAME inside and outside a ``` fence.
/// We deliberately keep *detecting* inside code: a model that drafts
/// an unbounded code block in its reasoning still needs braking. What
/// must NOT happen is the forced `</think>` landing mid-statement —
/// that boundary decision is [`should_inject_think_end`] below, which
/// defers the injection until the fence closes (a safe boundary).
pub fn confidence_run_step(confident: bool, prev_run: u32) -> (u32, bool) {
    if confident {
        let run = prev_run + 1;
        (run, run >= watchdog_params().confidence_run_length)
    } else {
        (0, false)
    }
}

/// In-fence deferral budget factor — see [`should_inject_think_end`].
/// 3× budget tolerates a legit in-think code block; beyond that a hard
/// cut beats dumping the whole answer.
pub const THINK_DEFER_BUDGET_FACTOR: u32 = 3;
/// Absolute in-fence deferral ceiling when no thinking budget is set
/// (F2/THINK_LOOP armed force_end with `thinking_budget=None`).
pub const THINK_DEFER_ABS_CEILING: u32 = 2048;

/// Guaranteed minimum visible-answer runway (in tokens) reserved when
/// bounding in-fence `</think>` deferral (`LCB/abc400_c` regression fix).
///
/// Reserves `max(256, min(max_output_tokens / 10, 4096))` for
/// `max_output_tokens >= 512`, and half of `max_output_tokens` (at least 1
/// when non-zero) for smaller budgets so short allowances retain code-fence
/// deferral headroom while large `64K–256K` budgets keep up to `max - 4096`
/// tokens for `<think>` (matching `thinking::MAX_PROPORTIONAL_ANSWER_RESERVE`).
#[must_use]
pub fn min_answer_runway(max_output_tokens: usize) -> usize {
    if max_output_tokens == 0 {
        return 0;
    }
    (max_output_tokens / 2)
        .min(256)
        .max((max_output_tokens / 10).min(4096))
        .max(1)
}

/// Whether `output_tokens_len` has entered the mandatory visible-answer runway
/// (`>= max_output_tokens - min_answer_runway(max_output_tokens)`).
#[must_use]
fn answer_runway_exhausted(output_tokens_len: usize, max_output_tokens: usize) -> bool {
    max_output_tokens > 0
        && output_tokens_len
            >= max_output_tokens.saturating_sub(min_answer_runway(max_output_tokens))
}

/// Single source of truth for whether thinking should arm `force_end_thinking`
/// (and which effective budget to pass to `think_budget_nudge::arm_budget_close`).
///
/// - When an explicit `thinking_budget` is `Some(budget)`, thinking closes ONLY
///   when `thinking_tokens >= budget` (never cut short by the default answer
///   runway).
/// - When `thinking_budget` is `None`, thinking closes once `output_tokens_len`
///   reaches the reserved visible-answer runway (`max_output_tokens -
///   min_answer_runway(max_output_tokens)`).
///
/// Shared by `emit_step`, `decode_logits_step`, `decode_logits_seq`,
/// `device_topk_spec`, `think_spec_accept`, `stochastic_verify_walk`, and
/// `spec_policy_accept` so plain decode and speculative verifiers cannot drift.
#[must_use]
pub fn thinking_close_due_budget(
    thinking_tokens: u32,
    thinking_budget: Option<u32>,
    output_tokens_len: usize,
    max_output_tokens: usize,
) -> Option<u32> {
    match thinking_budget {
        Some(budget) if thinking_tokens >= budget => Some(budget),
        Some(_) => None,
        None if answer_runway_exhausted(output_tokens_len, max_output_tokens) => {
            Some(thinking_tokens)
        }
        None => None,
    }
}

/// Compute `hard_override` for [`should_inject_think_end`]: returns `true`
/// either when thinking has overrun its budget by [`THINK_DEFER_BUDGET_FACTOR`]×
/// ([`THINK_DEFER_ABS_CEILING`] when `None`), OR when `output_tokens_len` has
/// entered the mandatory visible-answer runway (`>= max_output_tokens - min_runway`).
#[must_use]
pub fn compute_think_defer_hard_override(
    thinking_tokens: u32,
    thinking_budget: Option<u32>,
    output_tokens_len: usize,
    max_output_tokens: usize,
) -> bool {
    let budget_overrun = match thinking_budget {
        Some(b) => thinking_tokens >= b.saturating_mul(THINK_DEFER_BUDGET_FACTOR),
        None => thinking_tokens >= THINK_DEFER_ABS_CEILING,
    };
    budget_overrun || answer_runway_exhausted(output_tokens_len, max_output_tokens)
}

/// Boundary gate for the forced `</think>` injection. F2 / the
/// thinking-budget cap may *arm* `force_end_thinking` while the model
/// is mid-code-block; injecting `</think>` there would split a
/// statement (the 2026-05-17 thinkbrake bug) and corrupt the answer.
/// Defer the injection until the ``` fence closes — code blocks in
/// reasoning are finite, so the brake then fires cleanly at the block
/// boundary (right after the closing ```), never mid-statement.
/// Outside a fence it fires immediately, exactly as before. In-fence
/// deferral is BOUNDED by `hard_override`: if thinking overran its
/// budget by [`THINK_DEFER_BUDGET_FACTOR`]× (or [`THINK_DEFER_ABS_CEILING`]
/// when no budget is set) while still in a fence, inject anyway — without
/// this a model that writes its whole answer as an in-`<think>` code
/// block keeps `in_code_fence=true` forever and traps the deliverable in
/// reasoning_content (observed 2026-05-17: 3D-chess prompt → 3025
/// reasoning tokens vs 256 budget, 499-char content stub).
pub fn should_inject_think_end(
    force_end_thinking: bool,
    in_code_fence: bool,
    hard_override: bool,
) -> bool {
    force_end_thinking && (!in_code_fence || hard_override)
}

#[cfg(test)]
#[path = "confidence_tests.rs"]
mod confidence_tests;
