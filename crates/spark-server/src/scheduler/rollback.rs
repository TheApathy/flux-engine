// SPDX-License-Identifier: AGPL-3.0-only

//! Phase-C: mid-step rollback for decode-time watchdogs.
//!
//! Blocking degeneration watchdogs may rewind a proven-flat token/KV history
//! before stopping. Streaming watchdogs never call this module: they discard
//! only the current uncommitted sample and keep server/client history equal.
//!
//! ## KV-cache rewind: what is and is not feasible mid-decode
//!
//! Atlas uses a **paged** attention KV cache. A decode step writes K/V
//! into the slot at `seq.seq_len`, then advances `seq.seq_len`. So
//! "rewinding" attention is simply lowering `seq.seq_len`: the stale K/V
//! slots beyond the new length are overwritten by the next decode and
//! never read in the interim (attention only reads `[0, seq_len)`). The
//! paged `block_table` is left intact — its physical blocks are reused.
//! This is exactly the rewind the self-speculative path already performs
//! (`spec_step.rs`: `seq.seq_len -= 1; seq.tokens.pop()`), so we reuse
//! that mechanism rather than inventing a new one.
//!
//! ## SSM / Mamba recurrent state rewind
//!
//! The recurrent `h_state` / `conv_state` of an SSM layer is updated
//! in-place every token and CANNOT be undone by lowering a cursor. To
//! roll a **hybrid model** (attention + Mamba/SSM — Qwen3.6-A3B,
//! MiniMax, Nemotron-nano) back correctly, the SSM state must be
//! *restored from a snapshot* taken at the target boundary.
//!
//! Phase-C therefore keeps a per-sequence [`SsmDecodeRing`] of SSM
//! snapshots taken **at boundary tokens during normal decode** (see
//! `decode_logits_step.rs`). The snapshots reuse the model's
//! `SsmSnapshotPool` — the same GPU D2D mechanism Marconi prefix
//! caching and MTP verify use (SSOT). A rollback on a hybrid model
//! restores the SSM state via `Model::restore_decode_ssm_snapshot`
//! alongside the KV/buffer rewind (sequences with an active grammar or
//! thinking phase are declined by [`precommit_rollback_history_is_safe`]).
//!
//! **Correctness gate (no approximation):** for a hybrid model the
//! rollback target is restricted to a boundary that has a *live ring
//! snapshot*. If no eligible boundary exists the rollback is **declined**
//! ([`RollbackFallback::NoSsmSnapshot`]) and the caller falls back to the
//! legacy hard stop — an honest "cannot safely roll back", not a
//! fake/partial SSM rewind. Pure-attention models
//! ([`Model::has_ssm_layers`] is `false`) have no recurrent state and
//! roll back to any boundary exactly as before. The whole feature stays
//! gated behind the `[behavior].rollback_resteer` MODEL.toml flag.

use spark_model::traits::Model;

use super::ssm_decode_ring::SsmDecodeRing;
use super::*;

/// Outcome of a [`rollback_to_boundary`] attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollbackOutcome {
    /// The sequence was rewound to a boundary. The caller must choose an
    /// explicit post-rewind disposition; streaming callers hard-stop.
    RolledBack {
        /// Number of trailing tokens dropped from `output_tokens`.
        dropped: usize,
    },
    /// Rollback did not happen — the caller should fall back to the
    /// legacy hard stop (`finished = true`).
    Fallback(RollbackFallback),
}

/// Why a rollback was declined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollbackFallback {
    /// `[behavior].rollback_resteer = false`.
    Disabled,
    /// The per-sequence rollback cap was already reached.
    CapReached,
    /// No well-formed boundary was found in the generated tail.
    NoBoundary,
    /// Hybrid (SSM) model only: a well-formed boundary exists, but none
    /// of the candidate boundaries has a live SSM-state snapshot in the
    /// decode ring, so the recurrent Mamba/SSM state cannot be restored.
    /// Rolling back without the SSM rewind would leave the recurrent
    /// state conditioned on the discarded degenerate tail — corrupting
    /// every subsequent token — so the rollback is honestly declined and
    /// the caller hard-stops instead.
    NoSsmSnapshot,
    /// The generated history crosses a thinking/tool/grammar phase boundary,
    /// or its token-indexed sidecars are not exactly aligned. Rewinding that
    /// history would require restoring more state than this rollback owns.
    UnsafeObservableHistory,
    /// Hybrid (SSM) model whose decode-rollback ring is not configured at
    /// all (`decode_rollback_ring_slots() == 0`, the trait default), so
    /// there is no snapshot machinery to consult and never will be for
    /// this sequence.
    ///
    /// This is the same hazard as [`RollbackFallback::NoSsmSnapshot`] and
    /// is declined for the same reason, but it was previously MISSED:
    /// `hybrid` was `has_ssm_layers() && ring.is_enabled()`, so a model
    /// with recurrent state and a disabled ring evaluated `hybrid` to
    /// false and fell through to the pure-attention branch, rolling the
    /// token buffer back with `ssm_slot = None` and skipping the restore
    /// entirely — precisely the corruption `NoSsmSnapshot` exists to
    /// prevent. GLM-5.3 is exactly this shape: `has_ssm_layers()` is true
    /// (34 of 45 layers carry recurrent KDA state, and the DSA pools are
    /// not rewindable either) and it does not override
    /// `decode_rollback_ring_slots`.
    LayerStateNotRewindable,
}

/// Whether a rollback must be declined outright: the model carries
/// per-sequence state that lowering `seq_len` cannot rewind, and there is no
/// snapshot ring to restore that state from.
///
/// Kept as a pure predicate so the truth table can be pinned without building
/// an `ActiveSeq`. The case that motivates it is `(true, false)` — recurrent
/// state, no ring — which previously fell through to the pure-attention
/// branch and rolled back without restoring anything.
pub(crate) fn state_not_rewindable(has_ssm_layers: bool, ring_enabled: bool) -> bool {
    has_ssm_layers && !ring_enabled
}

/// Whether the sole pre-commit caller can rewind this generated history
/// without crossing a thinking/tool/grammar phase or misaligning logprobs.
pub(super) fn precommit_rollback_history_is_safe(a: &ActiveSeq) -> bool {
    let phase_is_flat = a.grammar_state.is_none()
        && !a.inside_thinking
        && !a.think_ended
        && a.thinking_tokens == 0
        && !a.tool_call_opened
        && !a.inside_tool_body
        && !a.require_tool_call
        && !a.suppress_tool_call
        && a.content_tokens as usize == a.output_tokens.len().saturating_add(1);
    let logprobs_are_aligned = a.logprobs_data.is_empty()
        || (a.logprobs_data.len() == a.output_tokens.len()
            && a.logprobs_data
                .iter()
                .zip(&a.output_tokens)
                .all(|(lp, &tok)| lp.token_id == tok));
    phase_is_flat && logprobs_are_aligned
}

/// Find the index (into `output_tokens`) of the last well-formed
/// boundary token, searching backwards but stopping `min_keep` tokens
/// before the end so the rollback always discards at least `min_keep`
/// degenerate tokens.
///
/// A "boundary" is any token whose `mask[id]` is set — built at startup
/// from the tokenizer to mark tokens decoding to a newline or
/// sentence-ending punctuation (see `helpers::set_boundary_token_mask`).
///
/// Returns the boundary token's index. Generation resumes *after* it
/// (the boundary token itself is kept). `None` when no boundary exists
/// in the searchable region.
pub fn find_last_boundary(output_tokens: &[u32], mask: &[bool], min_keep: usize) -> Option<usize> {
    let n = output_tokens.len();
    if n <= min_keep {
        return None;
    }
    // Scan backwards from `n - 1 - min_keep` (inclusive) to 0.
    let search_end = n - 1 - min_keep;
    for idx in (0..=search_end).rev() {
        let id = output_tokens[idx] as usize;
        if id < mask.len() && mask[id] {
            return Some(idx);
        }
    }
    None
}

/// SSM-snapshot-aware boundary search for hybrid models.
///
/// Like [`find_last_boundary`], but a boundary token at index `i` is
/// only eligible if the decode ring also holds an SSM snapshot taken at
/// the matching token position (`keep_len == i + 1`). This guarantees
/// the chosen boundary can have BOTH its KV cache *and* its recurrent
/// SSM state restored.
///
/// Returns the boundary token's index, or `None` when no boundary in
/// the searchable region has a live snapshot — the caller must then
/// decline the rollback ([`RollbackFallback::NoSsmSnapshot`]).
pub fn find_last_boundary_with_snapshot(
    output_tokens: &[u32],
    mask: &[bool],
    min_keep: usize,
    ring: &SsmDecodeRing,
) -> Option<usize> {
    let n = output_tokens.len();
    if n <= min_keep {
        return None;
    }
    let search_end = n - 1 - min_keep;
    for idx in (0..=search_end).rev() {
        let id = output_tokens[idx] as usize;
        let is_boundary = id < mask.len() && mask[id];
        // `keep_len` after a rollback to this boundary == idx + 1.
        if is_boundary && ring.slot_for_position(idx + 1).is_some() {
            return Some(idx);
        }
    }
    None
}

/// Roll an [`ActiveSeq`] back to the last well-formed boundary.
///
/// Steps:
/// 1. Verify [`precommit_rollback_history_is_safe`] (flat non-thinking,
///    non-grammar, non-tool history with aligned logprobs), honor the
///    `[behavior].rollback_resteer` flag, and check the per-sequence
///    [`atlas_kernels::ROLLBACK_RESTEER_CAP`].
/// 2. Find the last boundary token in `output_tokens`
///    ([`find_last_boundary`]); decline if none.
/// 3. Truncate `output_tokens` back to and including that boundary.
/// 4. Rewind `seq.tokens` and `seq.seq_len` by the same count — this is
///    the attention-KV rewind (paged slots beyond `seq_len` are
///    overwritten by the next decode; see the module doc).
/// 5. Restore `remaining` so the recovered budget is not lost, reset
///    `last_token` to the boundary token, and clear the watchdog
///    accumulators that drove the trigger.
/// 6. Bump `rollback_count`.
///
/// No synthetic context tokens are injected. The blocking caller terminates
/// after a successful rewind; streaming callers do not enter this function.
///
/// `min_keep` is the minimum number of trailing tokens the rollback
/// must discard — it must be large enough to escape the detected
/// attractor's last period.
///
/// ## Hybrid-model SSM rewind
///
/// When `model.has_ssm_layers()` and the sequence's decode ring is
/// enabled, boundary selection is restricted to a boundary with a live
/// SSM snapshot ([`find_last_boundary_with_snapshot`]); the rollback
/// then restores the recurrent state through
/// `Model::restore_decode_ssm_snapshot`. If no boundary has a snapshot,
/// the rollback is declined with [`RollbackFallback::NoSsmSnapshot`] —
/// the caller hard-stops. Pure-attention models keep the original
/// any-boundary behavior. A model-side restore failure is also surfaced
/// as a decline (the caller hard-stops cleanly rather than continuing on
/// corrupt SSM state).
pub fn rollback_to_boundary(
    a: &mut ActiveSeq,
    min_keep: usize,
    model: &dyn Model,
) -> RollbackOutcome {
    if !precommit_rollback_history_is_safe(a) {
        return RollbackOutcome::Fallback(RollbackFallback::UnsafeObservableHistory);
    }
    if !watchdog_params().rollback_resteer {
        return RollbackOutcome::Fallback(RollbackFallback::Disabled);
    }
    if a.rollback_count >= atlas_kernels::ROLLBACK_RESTEER_CAP {
        return RollbackOutcome::Fallback(RollbackFallback::CapReached);
    }
    let mask = match boundary_token_mask() {
        Some(m) => m,
        None => return RollbackOutcome::Fallback(RollbackFallback::NoBoundary),
    };

    // A hybrid model needs the SSM state rewound too — restrict boundary
    // selection to one with a live snapshot. `has_ssm_layers()` false
    // (pure attention) keeps the original any-boundary search.
    // Lowering `seq_len` is an exact rewind for a paged KV cache and WRONG
    // for any layer carrying non-rewindable per-sequence state. If the model
    // has such state and no ring to restore it from, decline: a rollback here
    // would truncate the tokens while leaving the recurrence conditioned on
    // the tail it just discarded.
    if state_not_rewindable(model.has_ssm_layers(), a.ssm_rollback_ring.is_enabled()) {
        return RollbackOutcome::Fallback(RollbackFallback::LayerStateNotRewindable);
    }
    let hybrid = model.has_ssm_layers();
    let (boundary_idx, ssm_slot) = if hybrid {
        match find_last_boundary_with_snapshot(
            &a.output_tokens,
            &mask,
            min_keep,
            &a.ssm_rollback_ring,
        ) {
            Some(i) => {
                // Snapshot slot is guaranteed present by the search.
                let slot = a.ssm_rollback_ring.slot_for_position(i + 1);
                (i, slot)
            }
            None => {
                // A plain boundary may still exist; distinguish "no
                // boundary at all" from "boundary without snapshot" so
                // the operator log is precise.
                let reason = if find_last_boundary(&a.output_tokens, &mask, min_keep).is_some() {
                    RollbackFallback::NoSsmSnapshot
                } else {
                    RollbackFallback::NoBoundary
                };
                return RollbackOutcome::Fallback(reason);
            }
        }
    } else {
        match find_last_boundary(&a.output_tokens, &mask, min_keep) {
            Some(i) => (i, None),
            None => return RollbackOutcome::Fallback(RollbackFallback::NoBoundary),
        }
    };

    // Tokens to drop = everything strictly after the boundary token.
    let keep_len = boundary_idx + 1;
    let dropped = a.output_tokens.len() - keep_len;
    debug_assert!(dropped >= min_keep);

    let target_prefix_hash = super::continuation::recompute_prefix_hash_from_prompt(
        a.prompt_prefix_hash,
        &a.output_tokens[..keep_len],
    );

    // Restore the SSM recurrent state BEFORE truncating the buffers, so
    // that on a model-side failure we decline without having mutated the
    // token buffers (the sequence stays in a consistent state for the
    // caller's hard-stop fallback).
    if let Err(fallback) = a.continuation_record_mut().restore_for_rollback(
        ssm_slot,
        keep_len,
        target_prefix_hash,
        model,
    ) {
        return RollbackOutcome::Fallback(fallback);
    }

    apply_rollback(a, keep_len, dropped);
    a.rollback_count = a.rollback_count.saturating_add(1);
    RollbackOutcome::RolledBack { dropped }
}

/// Record an SSM-state snapshot at a boundary token reached during
/// normal decode, so a later watchdog rollback can restore the
/// recurrent state to this point.
///
/// Called once per sampled content token (see `decode_logits_step.rs`),
/// right after the token is committed to `output_tokens`. The snapshot
/// is taken only when the model is hybrid AND the just-committed token
/// is a *boundary* token — exactly the tokens
/// [`find_last_boundary`] can later roll back to — so a long generation
/// triggers at most one D2D snapshot copy per sentence/newline, not one
/// per token. No-op for pure-attention models / disabled rings / when
/// the boundary mask is unavailable.
///
/// `token_position` is `output_tokens.len()` *after* the push, so it
/// equals the `keep_len` a rollback to this boundary would request
/// ([`SsmDecodeRing::slot_for_position`] matches on that value).
///
/// A model-side save failure is logged and the ring entry rolled back
/// so it never points at stale GPU state — the sequence simply has one
/// fewer eligible rollback boundary, which the correctness gate handles
/// by declining.
pub fn snapshot_boundary_if_ssm(a: &mut ActiveSeq, model: &dyn Model) {
    if !model.has_ssm_layers() || !a.ssm_rollback_ring.is_enabled() {
        return;
    }
    let Some(mask) = boundary_token_mask() else {
        return;
    };
    let Some(&last) = a.output_tokens.last() else {
        return;
    };
    let id = last as usize;
    if id >= mask.len() || !mask[id] {
        return;
    }
    let token_position = a.output_tokens.len();
    a.continuation_record_mut()
        .record_and_save_boundary_snapshot(token_position, model);
}

/// Token-buffer rewind applied to a generated-token buffer and the
/// paged-attention sequence buffers. Pure over plain `Vec`s / scalars so
/// it is unit-testable without an [`ActiveSeq`] (which carries channels,
/// `Instant`s and a `SequenceState`). This is the load-bearing KV-rewind
/// step — see the module doc on why lowering `seq_len` *is* the
/// attention rewind.
///
/// Returns the new `seq_len`.
pub fn rewind_buffers(
    output_tokens: &mut Vec<u32>,
    seq_tokens: &mut Vec<u32>,
    seq_len: usize,
    keep_len: usize,
) -> usize {
    let dropped = output_tokens.len().saturating_sub(keep_len);
    output_tokens.truncate(keep_len);
    let mut new_seq_len = seq_len;
    for _ in 0..dropped {
        if seq_tokens.pop().is_some() {
            new_seq_len = new_seq_len.saturating_sub(1);
        }
    }
    new_seq_len
}

/// Apply the truncation + KV/position rewind + watchdog-state reset to a
/// live [`ActiveSeq`]. Delegates the buffer rewind to [`rewind_buffers`].
pub(super) fn apply_rollback(a: &mut ActiveSeq, keep_len: usize, dropped: usize) {
    // 1+2. Truncate the generated-token buffer and rewind the
    //       attention-KV cursor (`seq.tokens` + `seq_len`).
    rewind_observable_buffers(a, keep_len);
    a.adaptive.on_rollback(a.output_tokens.len());
    a.defer_emit.invalidate_tool_call_positions();

    // 3. Restore the generation budget that the dropped tokens consumed
    //    (only content tokens decrement `remaining`, and
    //    `precommit_rollback_history_is_safe` restricts rollback to flat
    //    non-thinking content histories).
    a.remaining = a.remaining.saturating_add(dropped);
    a.content_tokens = a.content_tokens.saturating_sub(dropped as u32);

    // 4. Re-point the decode cursor at the boundary token.
    if let Some(&last) = a.output_tokens.last() {
        a.last_token = last;
    }

    // 5. `precommit_rollback_history_is_safe` declines any sequence with an
    //    active grammar or thinking phase before reaching `apply_rollback`.
    debug_assert!(
        a.grammar_state.is_none(),
        "apply_rollback requires precommit_rollback_history_is_safe (no active grammar)"
    );

    // 6. Reset the watchdog accumulators so the just-cleared window does
    //    not immediately re-trigger before fresh tokens arrive.
    a.prose_tokens_since_last_tool = 0;
    a.consecutive_confident = 0;
}

/// Rewind generated tokens, the sequence cursor, and blocking-response metadata
/// as one observable-history operation. Returns the number of removed tokens.
pub(super) fn rewind_observable_buffers(a: &mut ActiveSeq, keep_len: usize) -> usize {
    let dropped = a.output_tokens.len().saturating_sub(keep_len);
    a.seq.seq_len = rewind_buffers(
        &mut a.output_tokens,
        &mut a.seq.tokens,
        a.seq.seq_len,
        keep_len,
    );
    a.prefix_hash = super::continuation::recompute_prefix_hash_from_prompt(
        a.prompt_prefix_hash,
        &a.output_tokens,
    );
    a.logprobs_data.truncate(a.output_tokens.len());
    dropped
}

// ── Phase-C ROM (arXiv:2603.22016) scaffold — OPTIONAL hook ──────────
//
// The principled replacement for the F2 confidence early-stop heuristic
// is a trained Repetition-Onset-Model detection head. We do NOT ship a
// ROM model: it needs a per-model trained head that Atlas does not have,
// and a heuristic stand-in would not be the principled detector ROM
// describes. So the items below are an intentional forward-looking SEAM,
// not yet consumed by any call site — `#[allow(dead_code)]` is therefore
// deliberate. A future revision adds the artifact loader: it reads
// MODEL.toml `[behavior].rom_head`, builds a `RomHead`, and installs it
// via `set_rom_head`; F2 in `decode_logits_seq.rs` would then consult
// `rom_head()` and defer to the trained head when present. Until then
// `rom_head()` returns `None` and F2 stays the unchanged fallback.

/// Trained Repetition-Onset-Model detection head (arXiv:2603.22016).
/// See the module's ROM-scaffold comment block. Intentionally unused
/// until the artifact loader lands.
#[allow(dead_code)]
pub trait RomHead: Send + Sync {
    /// Score the probability `[0.0, 1.0]` that the sequence whose recent
    /// output is `recent_tokens` (most recent last) has entered a
    /// repetition-onset state. A trained head consumes hidden states; an
    /// artifact-backed implementation would receive them through an
    /// extended signature in a future revision — this minimal seam keeps
    /// the absent-head path zero-cost.
    fn repetition_onset_score(&self, recent_tokens: &[u32]) -> f32;
}

static ROM_HEAD: std::sync::OnceLock<std::sync::Arc<dyn RomHead>> = std::sync::OnceLock::new();

/// Install a trained ROM detection head. Idempotent. Called at startup
/// only when `[behavior].rom_head` names a loadable artifact. When never
/// called, [`rom_head`] returns `None` and F2 remains the fallback.
/// Intentionally unused until the artifact loader lands (see the
/// ROM-scaffold comment block above).
#[allow(dead_code)]
pub fn set_rom_head(head: std::sync::Arc<dyn RomHead>) {
    let _ = ROM_HEAD.set(head);
}

/// Read the installed ROM head, if any. `None` until [`set_rom_head`]
/// runs — callers MUST treat `None` as "use the F2 fallback".
/// Intentionally unused until the artifact loader lands.
#[allow(dead_code)]
pub fn rom_head() -> Option<std::sync::Arc<dyn RomHead>> {
    ROM_HEAD.get().cloned()
}

#[cfg(test)]
#[path = "rollback_tests.rs"]
mod rollback_tests;
