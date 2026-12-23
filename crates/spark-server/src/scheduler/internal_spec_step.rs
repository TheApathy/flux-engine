// SPDX-License-Identifier: AGPL-3.0-only

//! Fail-closed scheduler dispatch for a model-owned speculative decoder.

use super::*;

/// Remaining tokens inside `<think>` before `emit_token` / `process_seq_logits`
/// arms a budget- or runway-forced `</think>` close.
///
/// Returns `None` when not thinking or when neither a thinking budget nor a
/// total output cap is active.
fn thinking_draft_limit(a: &ActiveSeq) -> Option<usize> {
    if !a.inside_thinking {
        return None;
    }
    if let Some(budget) = a.thinking_budget {
        return Some(
            usize::try_from(budget.saturating_sub(a.thinking_tokens)).unwrap_or(usize::MAX),
        );
    }
    if a.max_output_tokens > 0 {
        let min_runway = super::confidence::min_answer_runway(a.max_output_tokens);
        let runway_start = a.max_output_tokens.saturating_sub(min_runway);
        return Some(runway_start.saturating_sub(a.output_tokens.len()));
    }
    None
}

/// Maximum number of drafts that may be accepted while reserving one slot for
/// the bonus token processed by `process_decode_logits` (and staying strictly
/// before any thinking-budget or answer-runway boundary).
fn max_spec_drafts(a: &ActiveSeq) -> usize {
    let output_room = a
        .max_output_tokens
        .saturating_sub(a.output_tokens.len())
        .min(a.remaining);
    let mut room = output_room;
    if let Some(think_room) = thinking_draft_limit(a) {
        room = room.min(think_room);
    }
    room.saturating_sub(1)
}

/// `ATLAS_DSV41_DSPARK_SAMPLED=0` disables exact-rejection sampled (`T > 0`) DSpark decoding.
pub(super) fn internal_spec_sampled_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_DSPARK_SAMPLED").as_deref() != Ok("0"))
}

fn common_spec_eligible(a: &ActiveSeq, model: &dyn Model, adaptive_sampling: bool) -> bool {
    common_spec_eligible_with_serving(a, model, adaptive_sampling, crate::dsv41::serving())
}

fn common_spec_eligible_with_serving(
    a: &ActiveSeq,
    model: &dyn Model,
    adaptive_sampling: bool,
    dsv41_serving: bool,
) -> bool {
    // Inside `<think>`, DeepSeek-V4.1 disables reflection suppression and stops on EOS identically
    // to content; allow speculation there only when every remaining thinking intervention is
    // inactive and at least two tokens remain before any budget/runway close boundary.
    let thinking_ok = !a.inside_thinking
        || (dsv41_serving
            && crate::scheduler::helpers::min_thinking_floor() == 0
            && !crate::scheduler::think_efficiency_config().is_active()
            && !super::think_spec_accept::f2_window_active(a)
            && !super::think_nudge::injection_pending(a)
            && a.budget_nudge.is_none()
            && thinking_draft_limit(a).is_none_or(|rem| rem >= 2));
    !adaptive_sampling
        && !a
            .grammar_state
            .as_ref()
            .is_some_and(crate::grammar::GrammarState::is_terminated)
        && a.top_logprobs.is_none()
        && thinking_ok
        && !a.think_just_ended
        && !a.force_end_thinking
        && !a.suppress_tool_call
        && !a.require_tool_call
        && !a.disable_mtp
        && a.remaining > 0
        && a.output_tokens.len() < a.max_output_tokens
        && !model.decode_logits_fp32()
        && !crate::dsv41::repetition::no_repeat_ngram_active()
        && crate::dsv41::repetition::cycle_token_if_enabled(&a.output_tokens).is_none()
}

/// Internal speculation is admitted only when ordinary serving reduces to the
/// same raw, first-wins BF16 argmax used by `spec_verify`.
pub(super) fn internal_spec_eligible(
    a: &ActiveSeq,
    model: &dyn Model,
    adaptive_sampling: bool,
) -> bool {
    fast_path_seq_eligible(a) && common_spec_eligible(a, model, adaptive_sampling)
}

/// Whether a sampled (`T > 0`) request may use exact Leviathan/Chen
/// target-p/draft-q rejection verification on internal DSpark.
pub(super) fn internal_spec_sampled_eligible(
    a: &ActiveSeq,
    model: &dyn Model,
    adaptive_sampling: bool,
) -> bool {
    internal_spec_sampled_eligible_with_serving(
        a,
        model,
        adaptive_sampling,
        crate::dsv41::serving(),
    )
}

fn internal_spec_sampled_eligible_with_serving(
    a: &ActiveSeq,
    model: &dyn Model,
    adaptive_sampling: bool,
    dsv41_serving: bool,
) -> bool {
    // Outside `<think>`, sampled DSpark omits post-think `</think>` / `<think>`
    // masks, which matches `decode_logits_seq.rs` only when DeepSeek-V4.1 is serving.
    let post_think_ok = !a.think_ended || a.inside_thinking || dsv41_serving;
    internal_spec_sampled_enabled()
        && a.temperature.is_finite()
        && a.temperature > 1e-6
        && post_think_ok
        && common_spec_eligible_with_serving(a, model, adaptive_sampling, dsv41_serving)
}

/// Whether a sequence may join a batched sampled (`C >= 2`) internal DSpark step.
///
/// Admits sampled (`T > 0`) requests and greedy (`T == 0`) requests in mixed
/// cohorts under the same post-think mask contract as [`internal_spec_sampled_eligible`].
pub(super) fn internal_spec_batch_sampled_seq_eligible(
    a: &ActiveSeq,
    model: &dyn Model,
    adaptive_sampling: bool,
) -> bool {
    let post_think_ok = !a.think_ended || a.inside_thinking || crate::dsv41::serving();
    internal_spec_sampled_enabled()
        && post_think_ok
        && (internal_spec_sampled_eligible(a, model, adaptive_sampling)
            || internal_spec_eligible(a, model, adaptive_sampling))
}

const CYCLE_TAIL_CAP: usize = crate::dsv41::repetition::CYCLE_WINDOW + 16;

/// Zero-allocation stack suffix window for mid-frame DeepSeek-V4.1 cycle checks.
///
/// [`crate::dsv41::repetition::cycle_token_if_enabled`] inspects at most the trailing
/// [`crate::dsv41::repetition::CYCLE_WINDOW`] (`192`) generated tokens.
struct CycleTailWindow {
    buf: [u32; CYCLE_TAIL_CAP],
    len: usize,
}

impl CycleTailWindow {
    fn from_history(history: &[u32]) -> Self {
        let take = history.len().min(crate::dsv41::repetition::CYCLE_WINDOW);
        let mut buf = [0u32; CYCLE_TAIL_CAP];
        let start = history.len() - take;
        buf[..take].copy_from_slice(&history[start..]);
        Self { buf, len: take }
    }

    fn push(&mut self, token: u32) {
        if self.len == CYCLE_TAIL_CAP {
            let keep = crate::dsv41::repetition::CYCLE_WINDOW;
            self.buf.copy_within(self.len - keep..self.len, 0);
            self.len = keep;
        }
        self.buf[self.len] = token;
        self.len += 1;
    }

    fn cycle_token(&self) -> Option<u32> {
        crate::dsv41::repetition::cycle_token_if_enabled(&self.buf[..self.len])
    }
}

/// Only DSpark uses this emission path. The ordinary greedy bonus already
/// advances fence parity in process_decode_logits.
fn emit_internal_token(a: &mut ActiveSeq, token: u32, fence: Option<u32>) {
    if a.inside_thinking {
        a.in_code_fence = super::confidence::toggle_code_fence(a.in_code_fence, token, fence);
    }
    emit_token(a, token, None);
}

/// Run the optional detector on a private snapshot. Neither rejection nor
/// failed commit may advance the real per-request detector.
struct NudgePreview {
    state: Option<Box<super::think_nudge::ThinkNudgeState>>,
    view: super::think_nudge::SeqView,
    fence: Option<u32>,
}

impl NudgePreview {
    fn new(a: &ActiveSeq, fence: Option<u32>) -> Self {
        Self {
            state: if a.inside_thinking {
                a.think_nudge.clone()
            } else {
                None
            },
            view: super::think_nudge::view(a),
            fence,
        }
    }

    fn would_force_next(&mut self, token: u32) -> bool {
        let Some(state) = self.state.as_mut() else {
            return false;
        };
        let view = &mut self.view;
        view.in_code_fence =
            super::confidence::toggle_code_fence(view.in_code_fence, token, self.fence);
        view.thinking_tokens = view.thinking_tokens.saturating_add(1);
        view.output_len = view.output_len.saturating_add(1);
        state.on_thinking_token(view, token);
        state.forced_token(view).is_some()
    }
}

/// Count greedy accepted drafts while honoring structural tokens, mid-frame
/// DeepSeek-V4.1 `cycle_break` completions, and active content XGrammar constraints.
///
/// Unconditionally rolls back any transient grammar advances before returning so
/// post-commit `emit_token` advances the matcher exactly once per committed token.
#[allow(clippy::too_many_arguments)]
fn greedy_accept_count(
    a: &mut ActiveSeq,
    drafts: &[u32],
    target_argmax: &[u32],
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    code_fence_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
) -> usize {
    // Reserve at least 1 token of output room for the bonus token processed by
    // `process_decode_logits` so the sequence completes cleanly with exact token
    // parity and remains eligible for prefix caching.
    let max_drafts = max_spec_drafts(a).min(drafts.len());
    let cycle_break = crate::dsv41::repetition::config().cycle_break;
    let mut tail = cycle_break.then(|| CycleTailWindow::from_history(&a.output_tokens));
    let grammar_active = !a.inside_thinking && a.grammar_state.is_some();
    let hist_before = if grammar_active {
        a.grammar_state
            .as_ref()
            .map_or(0, crate::grammar::GrammarState::num_history_steps)
    } else {
        0
    };
    let forced_fastpath = crate::scheduler::helpers::forced_token_fastpath_enabled();

    let mut nudge = NudgePreview::new(a, code_fence_token);
    let mut accepted = 0usize;
    for (&draft, &target) in drafts.iter().zip(target_argmax).take(max_drafts) {
        if is_structural_token(
            a,
            draft,
            think_end_token,
            think_start_token,
            tool_call_start_token,
            tool_call_end_token,
        ) {
            break;
        }

        if grammar_active {
            let Some(ref mut gs) = a.grammar_state else {
                break;
            };
            if gs.is_terminated() {
                break;
            }
            let (constrained, forced) = gs.fill_bitmask_and_forced();
            if forced_fastpath && let Some(forced_tok) = forced {
                // Plain decode emits the sole grammar-forced token unconditionally,
                // bypassing logits and `cycle_break`. Accept iff the draft matches.
                if draft != forced_tok {
                    break;
                }
            } else {
                if draft != target {
                    break;
                }
                if constrained && !gs.is_token_allowed(target) {
                    break;
                }
                if tail
                    .as_ref()
                    .is_some_and(|w| w.cycle_token() == Some(target))
                {
                    break;
                }
            }
            if !gs.accept_token(draft) || gs.is_terminated() {
                // Do not count a grammar-violating or grammar-terminating draft:
                // rollback restores `gs` and the bonus row handles the transition.
                break;
            }
        } else {
            if draft != target {
                break;
            }
            if tail
                .as_ref()
                .is_some_and(|w| w.cycle_token() == Some(target))
            {
                break;
            }
        }

        // Leave the triggering token for ordinary greedy bonus processing.
        if nudge.would_force_next(draft) {
            break;
        }
        if let Some(ref mut w) = tail {
            w.push(draft);
        }
        accepted += 1;
    }

    if grammar_active && let Some(ref mut gs) = a.grammar_state {
        let delta = gs.num_history_steps().saturating_sub(hist_before);
        if delta > 0 {
            gs.rollback(delta);
        }
    }
    accepted
}

fn is_structural_token(
    a: &ActiveSeq,
    token: u32,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
) -> bool {
    a.eos_tokens.contains(&token)
        || [
            think_end_token,
            think_start_token,
            tool_call_start_token,
            tool_call_end_token,
            im_start_hard_stop(),
        ]
        .contains(&Some(token))
}

#[cfg(test)]
fn widen_bf16_row_to_f32_le(bf16_row: &[u8], out_f32: &mut Vec<u8>) {
    out_f32.clear();
    out_f32.reserve(bf16_row.len() * 2);
    for pair in bf16_row.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        let val = f32::from_bits(u32::from(bits) << 16);
        out_f32.extend_from_slice(&val.to_le_bytes());
    }
}

fn widen_bf16_row_to_f32(bf16_row: &[u8], out_f32: &mut Vec<f32>) {
    out_f32.clear();
    out_f32.reserve(bf16_row.len() / 2);
    for pair in bf16_row.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        out_f32.push(f32::from_bits(u32::from(bits) << 16));
    }
}

fn f32_slice_as_le_bytes(vals: &[f32]) -> &[u8] {
    const _: () = assert!(cfg!(target_endian = "little"));
    // SAFETY: `vals` holds `vals.len()` initialized `f32` values (`size_of_val` bytes),
    // `u8` has alignment 1, and little-endianness is asserted at compile time above.
    unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) }
}

/// Apply DeepSeek-V4.1 `cycle_break` ban to `row_f32`, preserving the sole remaining
/// finite logit so a single-legal-token grammar/cycle collision (e.g. with
/// `ATLAS_DISABLE_FORCED_TOKEN=1`) never produces a degenerate all-`-inf` distribution.
fn apply_cycle_break_guarded(row_f32: &mut [f32], history: &[u32]) {
    let Some(ban) = crate::dsv41::repetition::cycle_token_if_enabled(history) else {
        return;
    };
    let idx = ban as usize;
    if idx >= row_f32.len() || !row_f32[idx].is_finite() {
        return;
    }
    let has_other_finite = row_f32
        .iter()
        .enumerate()
        .any(|(j, &v)| j != idx && v.is_finite());
    if has_other_finite {
        row_f32[idx] = f32::NEG_INFINITY;
    }
}

fn sampled_draft_uniforms(seed: Option<u64>, out_len: usize, count: usize) -> Vec<f32> {
    const DSV41_DRAFT_RNG_DOMAIN: u64 = 0xD5A4_D5A4_9E37_79B9;
    let base = seed.unwrap_or_else(|| {
        use std::hash::{BuildHasher as _, Hasher as _};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(0x9E37_79B9_7F4A_7C15);
        h.finish()
    });
    let draft_seed = spark_runtime::sampler::gumbel::splitmix64_mix(
        base ^ (out_len as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ DSV41_DRAFT_RNG_DOMAIN,
    );
    spark_runtime::sampler::sampling_uniforms_from_seed(draft_seed, count)
}

fn fail_step(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    stage: &str,
    error: anyhow::Error,
) {
    tracing::error!("internal DSpark {stage}: {error:#}");
    let mut a = active.remove(0);
    cache_on_finish.remove(0);
    send_error(
        model,
        &mut a,
        &format!("internal DSpark {stage}: {error:#}"),
    );
}

fn fail_batch_step(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    stage: &str,
    error: anyhow::Error,
) {
    tracing::error!("internal DSpark batch {stage}: {error:#}");
    let msg = format!("internal DSpark batch {stage}: {error:#}");
    for mut a in active.drain(..) {
        send_error(model, &mut a, &msg);
    }
    cache_on_finish.clear();
}

/// Execute one exact-greedy internal speculative step.
///
/// `Ok(None)` from `spec_verify` is the sole fallback edge: it means the
/// model made no mutation (normally because the verify frame would cross
/// max-seq), so one ordinary decode is safe.  Every error terminates and frees
/// the sequence; replaying after a possibly partial verify is forbidden.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_internal_spec(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    code_fence_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    reflection_suppress_ids: &[u32],
    adaptive_sampling: bool,
) {
    debug_assert_eq!(active.len(), 1);
    debug_assert_eq!(cache_on_finish.len(), 1);
    let t0 = std::time::Instant::now();
    let a = &mut active[0];

    if let Err(error) = model.ep_broadcast_cmd(a.last_token) {
        return fail_step(model, active, cache_on_finish, "broadcast", error);
    }
    let (drafts, target_argmax) = match model.spec_verify(a.last_token, &mut a.seq, None, None, 0) {
        Ok(Some(frame)) => frame,
        Ok(None) => {
            step_decode_only(
                model,
                active,
                cache_on_finish,
                think_end_token,
                think_start_token,
                code_fence_token,
                tool_call_start_token,
                tool_call_end_token,
                reflection_suppress_ids,
                adaptive_sampling,
            );
            return;
        }
        Err(error) => return fail_step(model, active, cache_on_finish, "verify", error),
    };

    if target_argmax.len() != drafts.len() + 1 {
        return fail_step(
            model,
            active,
            cache_on_finish,
            "verify contract",
            anyhow::anyhow!(
                "{} target rows for {} drafts (expected {})",
                target_argmax.len(),
                drafts.len(),
                drafts.len() + 1
            ),
        );
    }

    let a = &mut active[0];
    let accepted = greedy_accept_count(
        a,
        &drafts,
        &target_argmax,
        think_end_token,
        think_start_token,
        code_fence_token,
        tool_call_start_token,
        tool_call_end_token,
    );

    if let Err(error) = model.spec_commit(&mut a.seq, accepted, 0) {
        return fail_step(model, active, cache_on_finish, "commit", error);
    }
    for &token in &drafts[..accepted] {
        emit_internal_token(a, token, code_fence_token);
        if a.finished {
            // Cancellation/backpressure can arrive after the atomic model
            // commit.  Teardown is safe, but this over-planned frame must not
            // enter the prefix cache.
            cache_on_finish[0] = false;
            return;
        }
        a.last_token = token;
    }

    let logits = model
        .logits_buffer_ptr()
        .offset(accepted * model.vocab_size() * 2);
    process_decode_logits(
        model,
        active,
        logits,
        t0,
        think_end_token,
        think_start_token,
        code_fence_token,
        tool_call_start_token,
        tool_call_end_token,
        reflection_suppress_ids,
        adaptive_sampling,
        honor_eos_inside_thinking(),
    );
    if active.is_empty() {
        cache_on_finish.clear();
    }
}

/// Execute one batched exact-greedy internal speculative step across `C >= 2` sequences.
///
/// `Ok(None)` from `spec_verify_batch` is the sole fallback edge: no sequence was mutated, so
/// delegating to `step_decode_only` is lossless. Every error terminates and frees the batch.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_internal_spec_batch(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    code_fence_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    reflection_suppress_ids: &[u32],
    adaptive_sampling: bool,
) {
    let n = active.len();
    debug_assert!(n >= 2);
    debug_assert_eq!(n, cache_on_finish.len());
    let t0 = std::time::Instant::now();
    let tokens: Vec<u32> = active.iter().map(|a| a.last_token).collect();

    let frames = {
        let mut seq_refs: Vec<&mut spark_model::traits::SequenceState> =
            active.iter_mut().map(|a| &mut a.seq).collect();
        match model.spec_verify_batch(&tokens, &mut seq_refs, 0) {
            Ok(Some(frames)) => frames,
            Ok(None) => {
                step_decode_only(
                    model,
                    active,
                    cache_on_finish,
                    think_end_token,
                    think_start_token,
                    code_fence_token,
                    tool_call_start_token,
                    tool_call_end_token,
                    reflection_suppress_ids,
                    adaptive_sampling,
                );
                return;
            }
            Err(error) => return fail_batch_step(model, active, cache_on_finish, "verify", error),
        }
    };

    if frames.len() != n {
        return fail_batch_step(
            model,
            active,
            cache_on_finish,
            "verify contract",
            anyhow::anyhow!("{} frames for {} active sequences", frames.len(), n),
        );
    }

    for (i, (drafts, target_argmax)) in frames.iter().enumerate() {
        if target_argmax.len() != drafts.len() + 1 {
            return fail_batch_step(
                model,
                active,
                cache_on_finish,
                "verify contract",
                anyhow::anyhow!(
                    "seq {i}: {} target rows for {} drafts (expected {})",
                    target_argmax.len(),
                    drafts.len(),
                    drafts.len() + 1
                ),
            );
        }
    }

    let mut accepted = Vec::with_capacity(n);
    for (i, (drafts, target_argmax)) in frames.iter().enumerate() {
        let acc = greedy_accept_count(
            &mut active[i],
            drafts,
            target_argmax,
            think_end_token,
            think_start_token,
            code_fence_token,
            tool_call_start_token,
            tool_call_end_token,
        );
        accepted.push(acc);
    }

    let logits = {
        let mut seq_refs: Vec<&mut spark_model::traits::SequenceState> =
            active.iter_mut().map(|a| &mut a.seq).collect();
        match model.spec_commit_batch(&mut seq_refs, &accepted, 0) {
            Ok(ptr) => ptr,
            Err(error) => return fail_batch_step(model, active, cache_on_finish, "commit", error),
        }
    };

    for (i, a) in active.iter_mut().enumerate() {
        for &token in &frames[i].0[..accepted[i]] {
            emit_internal_token(a, token, code_fence_token);
            if a.finished {
                cache_on_finish[i] = false;
                break;
            }
            a.last_token = token;
        }
    }

    if active.iter().all(|a| a.finished) {
        return;
    }

    process_decode_logits(
        model,
        active,
        logits,
        t0,
        think_end_token,
        think_start_token,
        code_fence_token,
        tool_call_start_token,
        tool_call_end_token,
        reflection_suppress_ids,
        adaptive_sampling,
        honor_eos_inside_thinking(),
    );
    if active.is_empty() {
        cache_on_finish.clear();
    }
}

/// Verify one sequence's sampled speculative frame against its target BF16 rows,
/// enforcing active content XGrammar constraints, Coalescence forced tokens,
/// in-thinking `<tool_call>` masking, and mid-frame DeepSeek-V4.1 `cycle_break`.
///
/// Unconditionally rolls back any transient grammar advances before returning so
/// `emit_token` advances the matcher once per committed token even if a later row
/// or commit errors.
#[allow(clippy::too_many_arguments)]
fn verify_sampled_seq(
    a: &mut ActiveSeq,
    drafts: &[u32],
    check_n: usize,
    target_bf16: &[u8],
    vocab: usize,
    dense_q: Option<&[u8]>,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    code_fence_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    row_f32: &mut Vec<f32>,
    q_row: &mut Vec<f32>,
) -> std::result::Result<(usize, u32), (&'static str, anyhow::Error)> {
    let grammar_active = !a.inside_thinking && a.grammar_state.is_some();
    let grammar_hist_before = if grammar_active {
        a.grammar_state
            .as_ref()
            .map_or(0, crate::grammar::GrammarState::num_history_steps)
    } else {
        0
    };
    let result = verify_sampled_seq_inner(
        a,
        drafts,
        check_n,
        target_bf16,
        vocab,
        dense_q,
        grammar_active,
        think_end_token,
        think_start_token,
        code_fence_token,
        tool_call_start_token,
        tool_call_end_token,
        row_f32,
        q_row,
    );
    if grammar_active && let Some(ref mut gs) = a.grammar_state {
        let delta = gs.num_history_steps().saturating_sub(grammar_hist_before);
        if delta > 0 {
            gs.rollback(delta);
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn verify_sampled_seq_inner(
    a: &mut ActiveSeq,
    drafts: &[u32],
    check_n: usize,
    target_bf16: &[u8],
    vocab: usize,
    dense_q: Option<&[u8]>,
    grammar_active: bool,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    code_fence_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    row_f32: &mut Vec<f32>,
    q_row: &mut Vec<f32>,
) -> std::result::Result<(usize, u32), (&'static str, anyhow::Error)> {
    use super::stochastic_verify::{
        DraftDistribution, PositionDraft, PositionVerdict, position_uniforms, sample_bonus,
        target_probabilities, verify_position,
    };

    let base_out_len = a.output_tokens.len();
    let base_params = a.sampling_params(a.temperature);
    let forced_fastpath = crate::scheduler::helpers::forced_token_fastpath_enabled();
    let mut history = a.output_tokens.clone();

    let mut nudge = NudgePreview::new(a, code_fence_token);
    let mut accepted = check_n;
    let mut next_token: Option<u32> = None;

    for (i, &draft) in drafts.iter().enumerate().take(check_n) {
        let draft_is_structural = is_structural_token(
            a,
            draft,
            think_end_token,
            think_start_token,
            tool_call_start_token,
            tool_call_end_token,
        );
        let mut grammar_constrained = false;
        if grammar_active
            && let Some(ref mut gs) = a.grammar_state
            && !gs.is_terminated()
        {
            let (constrained, forced) = gs.fill_bitmask_and_forced();
            grammar_constrained = constrained;
            if forced_fastpath && let Some(forced_tok) = forced {
                // Coalescence fast-path: target `p` is a point mass on `forced_tok`,
                // bypassing widen/softmax/`q_row` and `cycle_break` just like plain decode.
                if draft == forced_tok {
                    if draft_is_structural || !gs.accept_token(draft) || gs.is_terminated() {
                        accepted = i;
                        next_token = Some(draft);
                        break;
                    }
                    history.push(draft);
                    continue;
                }
                accepted = i;
                next_token = Some(forced_tok);
                break;
            }
        }

        let bf16_row = &target_bf16[i * vocab * 2..(i + 1) * vocab * 2];
        widen_bf16_row_to_f32(bf16_row, row_f32);
        if grammar_constrained && let Some(ref gs) = a.grammar_state {
            gs.apply_bitmask_to_logits(row_f32);
        }
        // Mirror `decode_logits_seq.rs`: inside `<think>`, hard-mask `<tool_call>` start;
        // outside `<think>`, DeepSeek-V4.1 applies no think-token masks (guarded by
        // `internal_spec_sampled_eligible`).
        if a.inside_thinking
            && let Some(tc_start) = tool_call_start_token
            && let Some(slot) = row_f32.get_mut(tc_start as usize)
        {
            *slot = f32::NEG_INFINITY;
        }
        apply_cycle_break_guarded(row_f32, &history);

        let mut params = base_params.clone();
        params.seed = a.seed.map(|s| s.wrapping_add((base_out_len + i) as u64));
        let p = target_probabilities(f32_slice_as_le_bytes(row_f32), &params, &history)
            .map_err(|error| ("sampled target dist", error))?;

        let draft_dist = if let Some(q_bytes) = dense_q {
            q_row.clear();
            let q_slice = &q_bytes[i * vocab * 4..(i + 1) * vocab * 4];
            let mut q_sum = 0.0f64;
            for c in q_slice.chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !v.is_finite() || v < 0.0 {
                    return Err((
                        "sampled draft prob value",
                        anyhow::anyhow!("non-finite or negative draft probability {v} at row {i}"),
                    ));
                }
                q_sum += f64::from(v);
                q_row.push(v);
            }
            if (q_sum - 1.0).abs() > 2e-5 {
                return Err((
                    "sampled draft prob sum",
                    anyhow::anyhow!("draft prob row {i} sums to {q_sum}, expected 1.0 (+/- 2e-5)"),
                ));
            }
            DraftDistribution::Dense(q_row.as_slice())
        } else {
            DraftDistribution::PointMass
        };

        let uniforms = position_uniforms(params.seed);
        let verdict = verify_position(
            &p,
            &PositionDraft {
                token: draft,
                q: draft_dist,
            },
            uniforms,
        )
        .map_err(|error| ("sampled reject", error))?;

        match verdict {
            PositionVerdict::Reject { token, .. } => {
                accepted = i;
                next_token = Some(token);
                break;
            }
            PositionVerdict::Accept => {
                // The accepted draw is already distributed as required. Emit
                // it once as the final token and leave the forced row for next step.
                if draft_is_structural || nudge.would_force_next(draft) {
                    accepted = i;
                    next_token = Some(draft);
                    break;
                }
                if grammar_active
                    && let Some(ref mut gs) = a.grammar_state
                    && (!gs.accept_token(draft) || gs.is_terminated())
                {
                    accepted = i;
                    next_token = Some(draft);
                    break;
                }
                history.push(draft);
            }
        }
    }

    let next_token = match next_token {
        Some(tok) => tok,
        None => {
            let mut grammar_constrained = false;
            let mut forced_bonus = None;
            if grammar_active
                && let Some(ref mut gs) = a.grammar_state
                && !gs.is_terminated()
            {
                let (constrained, forced) = gs.fill_bitmask_and_forced();
                grammar_constrained = constrained;
                if forced_fastpath {
                    forced_bonus = forced;
                }
            }
            if let Some(forced_tok) = forced_bonus {
                forced_tok
            } else {
                let bonus_row = &target_bf16[check_n * vocab * 2..(check_n + 1) * vocab * 2];
                widen_bf16_row_to_f32(bonus_row, row_f32);
                if grammar_constrained && let Some(ref gs) = a.grammar_state {
                    gs.apply_bitmask_to_logits(row_f32);
                }
                if a.inside_thinking
                    && let Some(tc_start) = tool_call_start_token
                    && let Some(slot) = row_f32.get_mut(tc_start as usize)
                {
                    *slot = f32::NEG_INFINITY;
                }
                apply_cycle_break_guarded(row_f32, &history);
                let mut params = base_params;
                params.seed = a
                    .seed
                    .map(|s| s.wrapping_add((base_out_len + check_n) as u64));
                let p_bonus =
                    target_probabilities(f32_slice_as_le_bytes(row_f32), &params, &history)
                        .map_err(|error| ("sampled bonus dist", error))?;
                sample_bonus(&p_bonus, position_uniforms(params.seed))
                    .map_err(|error| ("sampled bonus", error))?
            }
        }
    };

    Ok((accepted, next_token))
}

/// Execute one single-sequence exact-rejection sampled (`T > 0`) internal speculative step.
///
/// Drafts are sampled from `q_i = softmax(markov_logits_i / T)` using domain-separated uniforms
/// independent of every verification uniform. Each position is accepted iff `u_accept * q(x) < p(x)`
/// against the target's exact post-policy distribution `p` (matching `process_decode_logits`),
/// rejecting to `norm(max(0, p - q))` or sampling the bonus row from `p`.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_internal_spec_sampled(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    code_fence_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    reflection_suppress_ids: &[u32],
    adaptive_sampling: bool,
) {
    debug_assert_eq!(active.len(), 1);
    debug_assert_eq!(cache_on_finish.len(), 1);
    let max_drafts = max_spec_drafts(&active[0]);
    let max_k = model.internal_spec_max_drafts();
    if max_drafts == 0 || max_k == 0 {
        step_decode_only(
            model,
            active,
            cache_on_finish,
            think_end_token,
            think_start_token,
            code_fence_token,
            tool_call_start_token,
            tool_call_end_token,
            reflection_suppress_ids,
            adaptive_sampling,
        );
        return;
    }

    let a = &mut active[0];
    if let Err(error) = model.ep_broadcast_cmd(a.last_token) {
        return fail_step(model, active, cache_on_finish, "broadcast", error);
    }
    let sp = spark_model::traits::SpecSampling {
        temperature: a.temperature,
        draft_uniforms: sampled_draft_uniforms(a.seed, a.output_tokens.len(), max_k),
    };
    let (drafts, target_argmax) =
        match model.spec_verify(a.last_token, &mut a.seq, Some(&sp), None, 0) {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                step_decode_only(
                    model,
                    active,
                    cache_on_finish,
                    think_end_token,
                    think_start_token,
                    code_fence_token,
                    tool_call_start_token,
                    tool_call_end_token,
                    reflection_suppress_ids,
                    adaptive_sampling,
                );
                return;
            }
            Err(error) => {
                return fail_step(model, active, cache_on_finish, "sampled verify", error);
            }
        };
    if target_argmax.len() != drafts.len() + 1 {
        return fail_step(
            model,
            active,
            cache_on_finish,
            "sampled verify contract",
            anyhow::anyhow!(
                "{} target rows for {} drafts (expected {})",
                target_argmax.len(),
                drafts.len(),
                drafts.len() + 1
            ),
        );
    }
    let Some(q_ptr) = model.spec_draft_probs() else {
        return fail_step(
            model,
            active,
            cache_on_finish,
            "sampled draft probs",
            anyhow::anyhow!("missing spec_draft_probs after sampled spec_verify"),
        );
    };

    let vocab = model.vocab_size();
    let k = drafts.len();
    let check_n = k.min(max_drafts);
    let mut q_bytes = vec![0u8; k * vocab * 4];
    if let Err(error) = model.copy_logits_to_host(q_ptr, &mut q_bytes) {
        return fail_step(model, active, cache_on_finish, "copy draft probs", error);
    }
    let mut target_bf16 = vec![0u8; (check_n + 1) * vocab * 2];
    if let Err(error) = model.copy_logits_to_host(model.logits_buffer_ptr(), &mut target_bf16) {
        return fail_step(
            model,
            active,
            cache_on_finish,
            "copy sampled verify logits",
            error,
        );
    }

    let mut row_f32 = Vec::with_capacity(vocab);
    let mut q_row = Vec::with_capacity(vocab);
    let (accepted, next_token) = match verify_sampled_seq(
        &mut active[0],
        &drafts,
        check_n,
        &target_bf16,
        vocab,
        Some(&q_bytes),
        think_end_token,
        think_start_token,
        code_fence_token,
        tool_call_start_token,
        tool_call_end_token,
        &mut row_f32,
        &mut q_row,
    ) {
        Ok(outcome) => outcome,
        Err((stage, error)) => return fail_step(model, active, cache_on_finish, stage, error),
    };

    let a = &mut active[0];
    if let Err(error) = model.spec_commit(&mut a.seq, accepted, 0) {
        return fail_step(model, active, cache_on_finish, "sampled commit", error);
    }
    for &token in &drafts[..accepted] {
        emit_internal_token(a, token, code_fence_token);
        if a.finished {
            cache_on_finish[0] = false;
            return;
        }
        a.last_token = token;
    }
    emit_internal_token(a, next_token, code_fence_token);
    if !a.finished {
        a.last_token = next_token;
    }
}

/// Execute one batched exact-rejection sampled (`C >= 2, T > 0`) internal speculative step.
///
/// Uses `model.spec_verify_batch`'s deterministic (greedy) drafter proposals under
/// [`super::stochastic_verify::DraftDistribution::PointMass`]: accepting draft `x` with
/// probability `p(x)` and rejecting to `p(y) / (1 - p(x))` for `y != x` yields an exact,
/// mathematically unbiased draw from the post-policy target distribution `p` for every
/// sequence in the cohort.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_internal_spec_batch_sampled(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    code_fence_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    reflection_suppress_ids: &[u32],
    adaptive_sampling: bool,
) {
    let n = active.len();
    debug_assert!(n >= 2);
    debug_assert_eq!(n, cache_on_finish.len());
    if active.iter().all(|a| max_spec_drafts(a) == 0) {
        step_decode_only(
            model,
            active,
            cache_on_finish,
            think_end_token,
            think_start_token,
            code_fence_token,
            tool_call_start_token,
            tool_call_end_token,
            reflection_suppress_ids,
            adaptive_sampling,
        );
        return;
    }

    let tokens: Vec<u32> = active.iter().map(|a| a.last_token).collect();
    let frames = {
        let mut seq_refs: Vec<&mut spark_model::traits::SequenceState> =
            active.iter_mut().map(|a| &mut a.seq).collect();
        match model.spec_verify_batch(&tokens, &mut seq_refs, 0) {
            Ok(Some(frames)) => frames,
            Ok(None) => {
                step_decode_only(
                    model,
                    active,
                    cache_on_finish,
                    think_end_token,
                    think_start_token,
                    code_fence_token,
                    tool_call_start_token,
                    tool_call_end_token,
                    reflection_suppress_ids,
                    adaptive_sampling,
                );
                return;
            }
            Err(error) => {
                return fail_batch_step(model, active, cache_on_finish, "sampled verify", error);
            }
        }
    };

    if frames.len() != n {
        return fail_batch_step(
            model,
            active,
            cache_on_finish,
            "sampled verify contract",
            anyhow::anyhow!("{} frames for {} active sequences", frames.len(), n),
        );
    }
    let block_len = frames[0].1.len();
    if block_len < 2 {
        return fail_batch_step(
            model,
            active,
            cache_on_finish,
            "sampled verify contract",
            anyhow::anyhow!("invalid batch verify block_len {block_len} (expected >= 2)"),
        );
    }
    for (i, (drafts, target_argmax)) in frames.iter().enumerate() {
        if target_argmax.len() != drafts.len() + 1 || target_argmax.len() != block_len {
            return fail_batch_step(
                model,
                active,
                cache_on_finish,
                "sampled verify contract",
                anyhow::anyhow!(
                    "seq {i}: {} target rows for {} drafts (expected block_len {block_len})",
                    target_argmax.len(),
                    drafts.len(),
                ),
            );
        }
    }

    let vocab = model.vocab_size();
    let row_bytes = vocab * 2;
    let seq_bytes = block_len * row_bytes;
    let mut all_target_bf16 = vec![0u8; n * seq_bytes];
    if let Err(error) = model.copy_logits_to_host(model.logits_buffer_ptr(), &mut all_target_bf16) {
        return fail_batch_step(
            model,
            active,
            cache_on_finish,
            "copy sampled batch logits",
            error,
        );
    }

    let mut row_f32 = Vec::with_capacity(vocab);
    let mut q_row = Vec::new();
    let mut accepted = Vec::with_capacity(n);
    let mut next_tokens = Vec::with_capacity(n);
    for (i, (drafts, _)) in frames.iter().enumerate() {
        let check_n = drafts.len().min(max_spec_drafts(&active[i]));
        let seq_bf16 = &all_target_bf16[i * seq_bytes..(i + 1) * seq_bytes];
        match verify_sampled_seq(
            &mut active[i],
            drafts,
            check_n,
            seq_bf16,
            vocab,
            None,
            think_end_token,
            think_start_token,
            code_fence_token,
            tool_call_start_token,
            tool_call_end_token,
            &mut row_f32,
            &mut q_row,
        ) {
            Ok((acc, next_tok)) => {
                accepted.push(acc);
                next_tokens.push(next_tok);
            }
            Err((stage, error)) => {
                return fail_batch_step(model, active, cache_on_finish, stage, error);
            }
        }
    }

    {
        let mut seq_refs: Vec<&mut spark_model::traits::SequenceState> =
            active.iter_mut().map(|a| &mut a.seq).collect();
        if let Err(error) = model.spec_commit_batch(&mut seq_refs, &accepted, 0) {
            return fail_batch_step(model, active, cache_on_finish, "sampled commit", error);
        }
    }

    for (i, a) in active.iter_mut().enumerate() {
        for &token in &frames[i].0[..accepted[i]] {
            emit_internal_token(a, token, code_fence_token);
            if a.finished {
                cache_on_finish[i] = false;
                break;
            }
            a.last_token = token;
        }
        if !a.finished {
            emit_internal_token(a, next_tokens[i], code_fence_token);
            if !a.finished {
                a.last_token = next_tokens[i];
            }
        }
    }
}

#[cfg(test)]
#[path = "internal_spec_step_tests.rs"]
mod tests;
