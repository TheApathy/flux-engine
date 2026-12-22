// SPDX-License-Identifier: AGPL-3.0-only

//! Quantized-draft -> BF16/NVFP4 self-verify scheduler step (`Theorem #25`).
//!
//! Coordinates `QuantSelfVerifyProposer` state transitions (`DraftFastQuant` <->
//! `VerifyExactDense` via `model.set_quant_view_mode`), pre-draft SSM/PLE checkpoint
//! & restore (`start_checkpoint_async` / `pre_verify_copy_async`), `decode_verify_graphed_kgamma`
//! (`M = draft_len + 1 <= 16`), exact Leviathan maximal coupling when `temperature > 0`
//! or request-policy acceptance, and `commit_verify_state_async` / abort rollback.

use anyhow::{Context, Result, ensure};
use spark_model::speculative_quant_verify::{
    DEFAULT_QUANT_VERIFY_UMA_HEADROOM_BYTES, DualViewResidency, QuantSelfVerifyConfig,
    QuantSelfVerifyProposer, leviathan_maximal_coupling_verify, sample_categorical, splitmix64_u01,
    validate_verify_qrow_bounds,
};

use super::*;

fn abort_quant_self_verify(
    model: &dyn Model,
    a: &mut ActiveSeq,
    pre_verify_len: usize,
    k_verify: usize,
) {
    a.seq.seq_len = pre_verify_len;
    a.seq.tokens.truncate(pre_verify_len);
    if let Err(rollback_error) =
        super::verify_dflash_step::rollback_failed_verify_frame(model, &mut a.seq, k_verify)
    {
        tracing::error!("quant-self-verify abort rollback failed: {rollback_error:#}");
    }
    a.finished = true;
}

/// Initializes a [`QuantSelfVerifyProposer`] fail-closed with `DEFAULT_QUANT_VERIFY_UMA_HEADROOM_BYTES`.
///
/// # Errors
/// Returns an error if `gamma` is invalid, QTIP is standalone prefill, or UMA headroom is below 16 GiB.
pub fn init_quant_self_verify_proposer(
    num_drafts: usize,
    available_uma_bytes: usize,
    residency: DualViewResidency,
) -> Result<QuantSelfVerifyProposer> {
    let cfg =
        QuantSelfVerifyConfig::try_new(true, num_drafts, DEFAULT_QUANT_VERIFY_UMA_HEADROOM_BYTES)
            .map_err(anyhow::Error::msg)?;
    QuantSelfVerifyProposer::try_new(cfg, residency, available_uma_bytes)
        .map_err(anyhow::Error::msg)
}

fn logits_row_to_probs(raw: &[u8], fp32: bool, temperature: f32) -> Result<Vec<f32>> {
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "invalid temperature"
    );
    let inv_t = 1.0_f32 / temperature;
    let mut vals: Vec<f32> = if fp32 {
        ensure!(raw.len().is_multiple_of(4), "FP32 logits row unaligned");
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * inv_t)
            .collect()
    } else {
        ensure!(raw.len().is_multiple_of(2), "BF16 logits row unaligned");
        raw.chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16) * inv_t)
            .collect()
    };
    let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    ensure!(max_v.is_finite(), "non-finite logits row");
    let mut sum = 0.0_f64;
    for v in &mut vals {
        let e = if v.is_finite() {
            (*v - max_v).exp()
        } else {
            0.0
        };
        *v = e;
        sum += f64::from(e);
    }
    ensure!(sum > 0.0 && sum.is_finite(), "degenerate softmax sum");
    let inv_sum = (1.0_f64 / sum) as f32;
    for v in &mut vals {
        *v *= inv_sum;
    }
    Ok(vals)
}

/// Applies `min_p`, `top_k`, and `top_p` truncation filters in-place to a
/// probability distribution and renormalizes the surviving mass to `1.0`.
///
/// Always retains at least the top-1 token (tie-broken by lowest token index).
///
/// # Errors
/// Returns an error if `probs` is empty, contains negative or non-finite values,
/// has zero total mass, or if `top_p` / `min_p` are out of valid bounds.
pub(crate) fn apply_truncation_filters(
    probs: &mut [f32],
    top_k: usize,
    top_p: f32,
    min_p: f32,
) -> Result<()> {
    ensure!(!probs.is_empty(), "empty probability row");
    ensure!(
        top_p.is_finite() && top_p > 0.0 && top_p <= 1.0,
        "invalid top_p: {top_p}"
    );
    ensure!(
        min_p.is_finite() && (0.0..1.0).contains(&min_p),
        "invalid min_p: {min_p}"
    );

    let mut max_idx = 0usize;
    let mut max_prob = -1.0_f32;
    for (idx, &p) in probs.iter().enumerate() {
        ensure!(
            p.is_finite() && p >= 0.0,
            "negative or non-finite probability"
        );
        if p > max_prob {
            max_prob = p;
            max_idx = idx;
        }
    }
    ensure!(max_prob > 0.0, "zero probability mass");

    if min_p > 0.0 {
        let threshold = min_p * max_prob;
        for (idx, p) in probs.iter_mut().enumerate() {
            if idx != max_idx && *p < threshold {
                *p = 0.0;
            }
        }
    }

    let apply_top_k = top_k > 0 && top_k < probs.len();
    let apply_top_p = top_p < 1.0;
    if apply_top_k || apply_top_p {
        let mut active: Vec<(usize, f32)> = probs
            .iter()
            .enumerate()
            .filter_map(|(idx, &p)| (p > 0.0).then_some((idx, p)))
            .collect();
        ensure!(!active.is_empty(), "degenerate filtered probability row");

        let desc_cmp =
            |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));

        if apply_top_k && top_k < active.len() {
            active.select_nth_unstable_by(top_k, desc_cmp);
            for &(idx, _) in &active[top_k..] {
                probs[idx] = 0.0;
            }
            active.truncate(top_k);
        }

        if apply_top_p {
            active.sort_unstable_by(desc_cmp);
            let active_sum: f64 = active.iter().map(|&(_, p)| f64::from(p)).sum();
            let target = f64::from(top_p) * active_sum;
            let mut cum = 0.0_f64;
            let mut keep = 0usize;
            for &(_, p) in &active {
                cum += f64::from(p);
                keep += 1;
                if cum >= target {
                    break;
                }
            }
            for &(idx, _) in &active[keep..] {
                probs[idx] = 0.0;
            }
        }
    }

    let sum: f64 = probs.iter().map(|&p| f64::from(p)).sum();
    ensure!(
        sum > 0.0 && sum.is_finite(),
        "degenerate filtered probability sum"
    );
    let inv_sum = 1.0_f64 / sum;
    for p in probs.iter_mut() {
        if *p > 0.0 {
            *p = (f64::from(*p) * inv_sum) as f32;
        }
    }
    Ok(())
}

fn is_pure_stochastic_coupling(a: &ActiveSeq, think: &ThinkSpecCtx<'_>) -> bool {
    a.temperature.is_finite()
        && a.temperature > 0.0
        && !a.inside_thinking
        && !think.adaptive_sampling
        && a.repetition_penalty == 1.0
        && a.presence_penalty == 0.0
        && a.frequency_penalty == 0.0
        && a.lz_penalty <= 0.0
        && a.dry_multiplier <= 0.0
        && a.logit_bias.is_empty()
        && a.top_logprobs.is_none()
        && a.top_p.is_finite()
        && a.top_p > 0.0
        && a.top_p <= 1.0
        && a.min_p.is_finite()
        && (0.0..1.0).contains(&a.min_p)
}

fn copy_draft_probs(
    model: &dyn Model,
    logits: spark_runtime::gpu::DevicePtr,
    vocab: usize,
    a: &ActiveSeq,
) -> Result<Vec<f32>> {
    let fp32 = model.logits_ptr_is_fp32(logits);
    let elem_bytes = if fp32 { 4 } else { 2 };
    let mut raw = vec![0u8; vocab * elem_bytes];
    model.copy_logits_to_host(logits, &mut raw)?;
    let mut probs = logits_row_to_probs(&raw, fp32, a.temperature)?;
    apply_truncation_filters(&mut probs, a.top_k as usize, a.top_p, a.min_p)?;
    Ok(probs)
}

fn verify_stochastic_coupling(
    model: &dyn Model,
    a: &ActiveSeq,
    draft_tokens: &[u32],
    q_rows: &[Vec<f32>],
    pre_verify_len: usize,
) -> Result<(usize, u32)> {
    let base = model.logits_buffer_ptr();
    let fp32 = model.logits_ptr_is_fp32(base);
    let elem_bytes = if fp32 { 4 } else { 2 };
    let vocab = model.vocab_size();
    let row_bytes = vocab
        .checked_mul(elem_bytes)
        .context("logits row overflow")?;
    let mut p_rows = Vec::with_capacity(draft_tokens.len() + 1);
    for r in 0..=draft_tokens.len() {
        let mut raw = vec![0u8; row_bytes];
        model.copy_logits_to_host(base.offset(r * row_bytes), &mut raw)?;
        let mut probs = logits_row_to_probs(&raw, fp32, a.temperature)?;
        apply_truncation_filters(&mut probs, a.top_k as usize, a.top_p, a.min_p)?;
        p_rows.push(probs);
    }
    let p_refs: Vec<&[f32]> = p_rows.iter().map(Vec::as_slice).collect();
    let q_refs: Vec<&[f32]> = q_rows.iter().map(Vec::as_slice).collect();
    let step_base = (pre_verify_len as u64).wrapping_mul(64);
    leviathan_maximal_coupling_verify(draft_tokens, &p_refs, &q_refs, a.session_hash, step_base)
        .map_err(anyhow::Error::msg)
}

/// Executes one quantized-draft + exact-verify speculative step for `active[0]`.
/// Runs one quantized-draft + BF16/dense exact self-verify step for `active[0]`.
///
/// Returns `true` when the step committed progress (or finished the sequence) and
/// `false` when drafting/bounds validation bailed out early so the caller must
/// fall back to `step_decode_only` instead of spinning.
pub fn step_quant_self_verify(
    model: &dyn Model,
    active: &mut [ActiveSeq],
    proposer: &mut QuantSelfVerifyProposer,
    sync_pending: &mut bool,
    think: &ThinkSpecCtx<'_>,
) -> bool {
    let a = &mut active[0];
    if *sync_pending {
        if let Err(e) = model.sync_secondary() {
            tracing::error!("quant-self-verify commit receipt sync: {e:#}");
            a.finished = true;
            return false;
        }
        *sync_pending = false;
    }

    // Fail fast before bootstrap/drafting if the sequence's slot cannot fit a
    // full verify frame inside `(q_cand_ids, q_probs)` (`64 * 16 = 1024` rows).
    if let Err(e) = proposer
        .verify_block_rows(proposer.gamma())
        .and_then(|rows| validate_verify_qrow_bounds(a.seq.slot_idx, rows))
    {
        tracing::warn!(
            slot_idx = a.seq.slot_idx,
            gamma = proposer.gamma(),
            "quant-self-verify qrow bounds ineligible; falling back to serial decode: {e}"
        );
        return false;
    }

    let phase_was_thinking = a.inside_thinking;
    if let Err(e) = model.ep_broadcast_cmd(a.last_token) {
        tracing::error!("EP broadcast quant-self-verify token: {e:#}");
        a.finished = true;
        return false;
    }
    proposer.switch_to_verify();
    model.set_quant_view_mode(proposer.view_mode());
    let logits = match model.decode(a.last_token, &mut a.seq, 0) {
        Ok(l) => l,
        Err(e) => {
            tracing::error!("quant-self-verify bootstrap decode error: {e:#}");
            a.finished = true;
            return false;
        }
    };
    let token_0 = if phase_was_thinking {
        if !think.enabled {
            tracing::error!("quant-self-verify cannot apply thinking policy to FP32 verify logits");
            a.finished = true;
            return false;
        }
        bootstrap_thinking_token(model, a, logits, think)
    } else {
        bootstrap_content_token(model, a, logits, think)
    };
    let Some(token_0) = token_0 else {
        return false;
    };
    if a.finished {
        return true;
    }
    a.last_token = token_0;
    if a.inside_thinking != phase_was_thinking {
        return true;
    }

    // Snapshot clean SSM/PLE state BEFORE drafting in DraftFastQuant view.
    if let Err(e) = model.start_checkpoint_async(&mut a.seq) {
        tracing::error!("quant-self-verify start checkpoint: {e:#}");
        a.finished = true;
        return false;
    }
    if let Err(e) = model.sync_secondary() {
        tracing::error!("quant-self-verify checkpoint receipt sync: {e:#}");
        a.finished = true;
        return false;
    }

    proposer.switch_to_draft();
    model.set_quant_view_mode(proposer.view_mode());
    let seq_len_before_draft = a.seq.seq_len;
    let tokens_before_draft = a.seq.tokens.len();
    let gamma = proposer.gamma();
    let stochastic = is_pure_stochastic_coupling(a, think);
    let vocab = model.vocab_size();
    let mut draft_tokens = Vec::with_capacity(gamma);
    let mut q_rows = Vec::with_capacity(if stochastic { gamma } else { 0 });
    let mut draft_token = token_0;
    for step in 0..gamma {
        let logits = match model.decode(draft_token, &mut a.seq, 0) {
            Ok(l) => l,
            Err(e) => {
                tracing::error!("quant-self-verify draft error: {e:#}");
                break;
            }
        };
        if stochastic {
            let Ok(q_probs) = copy_draft_probs(model, logits, vocab, a) else {
                break;
            };
            let u = splitmix64_u01(
                a.session_hash,
                (seq_len_before_draft as u64)
                    .wrapping_mul(32)
                    .wrapping_add(step as u64),
            );
            let Ok(sampled) = sample_categorical(&q_probs, u) else {
                break;
            };
            draft_token = sampled;
            q_rows.push(q_probs);
        } else {
            draft_token = match model.argmax_on_device(logits, 0) {
                Ok(t) => t,
                Err(e) => {
                    tracing::error!("quant-self-verify draft argmax error: {e:#}");
                    break;
                }
            };
        }
        draft_tokens.push(draft_token);
    }

    // Rewind draft-time KV lengths and restore pre-draft SSM/PLE checkpoint.
    a.seq.seq_len = seq_len_before_draft;
    a.seq.tokens.truncate(tokens_before_draft);
    if let Err(e) = model.pre_verify_copy_async(&mut a.seq) {
        tracing::error!("quant-self-verify pre-verify restore: {e:#}");
        proposer.switch_to_verify();
        model.set_quant_view_mode(proposer.view_mode());
        a.finished = true;
        return false;
    }

    if draft_tokens.is_empty() {
        proposer.switch_to_verify();
        model.set_quant_view_mode(proposer.view_mode());
        return false;
    }

    let block_rows = match proposer.verify_block_rows(draft_tokens.len()) {
        Ok(rows) => rows,
        Err(e) => {
            tracing::error!("quant-self-verify block row validation: {e:#}");
            proposer.switch_to_verify();
            model.set_quant_view_mode(proposer.view_mode());
            return false;
        }
    };
    if let Err(e) = validate_verify_qrow_bounds(a.seq.slot_idx, block_rows) {
        tracing::error!("quant-self-verify qrow bounds check failed: {e}");
        proposer.switch_to_verify();
        model.set_quant_view_mode(proposer.view_mode());
        return false;
    }

    proposer.switch_to_verify();
    model.set_quant_view_mode(proposer.view_mode());
    let seq_len_before_verify = a.seq.seq_len;

    let mut verify_tokens = Vec::with_capacity(block_rows);
    verify_tokens.push(token_0);
    verify_tokens.extend_from_slice(&draft_tokens);

    let verified = match model.decode_verify_graphed_kgamma(&verify_tokens, &mut a.seq, 0) {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("quant-self-verify verify error: {e:#}");
            abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
            return false;
        }
    };
    if verified.len() != verify_tokens.len() {
        tracing::error!(
            expected = verify_tokens.len(),
            actual = verified.len(),
            "quant-self-verify verify returned invalid row count"
        );
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return false;
    }

    let started_thinking = a.inside_thinking;
    let outcome = if stochastic && q_rows.len() == draft_tokens.len() {
        match verify_stochastic_coupling(model, a, &draft_tokens, &q_rows, seq_len_before_verify) {
            Ok((num_accepted, bonus)) => {
                for &tok in &draft_tokens[..num_accepted] {
                    if !emit_token_for_verify(a, tok, None) || a.finished {
                        break;
                    }
                }
                let committed_bonus = if !a.finished && emit_token_for_verify(a, bonus, None) {
                    Some(bonus)
                } else {
                    None
                };
                Some(SpecAcceptOutcome {
                    num_accepted,
                    bonus: committed_bonus,
                    consumed_rows: 1 + num_accepted,
                })
            }
            Err(e) => {
                tracing::error!("quant-self-verify leviathan coupling error: {e:#}");
                None
            }
        }
    } else if a.inside_thinking {
        run_dflash_thinking_accept(model, a, &draft_tokens, &verified, think)
    } else {
        run_dflash_content_accept(model, a, &draft_tokens, &verified, think)
    };
    let Some(outcome) = outcome else {
        tracing::error!("quant-self-verify policy oracle unavailable; finishing sequence");
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return false;
    };
    let num_accepted = outcome.num_accepted;
    if num_accepted > draft_tokens.len() {
        tracing::error!(
            num_accepted,
            drafts = draft_tokens.len(),
            "quant-self-verify invalid accept count"
        );
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return false;
    }

    let Some(tokens_added) = 1usize.checked_add(num_accepted) else {
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return false;
    };
    let Some(expected_seq_len) = seq_len_before_verify.checked_add(tokens_added) else {
        tracing::error!("quant-self-verify seq_len overflow");
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return false;
    };
    if a.seq.seq_len < expected_seq_len || a.seq.tokens.len() < expected_seq_len {
        tracing::error!(
            seq_len = a.seq.seq_len,
            token_len = a.seq.tokens.len(),
            expected_seq_len,
            "quant-self-verify verify state shorter than committed prefix"
        );
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return false;
    }
    a.seq.seq_len = expected_seq_len;
    a.seq.tokens.truncate(expected_seq_len);
    if let Err(e) = model.commit_verify_state_async(&mut a.seq, tokens_added, verify_tokens.len()) {
        tracing::error!("quant-self-verify commit_verify_state_async: {e:#}");
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return false;
    }
    *sync_pending = true;
    proposer.record_step(draft_tokens.len(), num_accepted);

    if started_thinking && super::think_spec_accept::outcome_ended_thinking(a, &outcome) {
        if let Err(e) = model.sync_secondary() {
            tracing::error!("quant-self-verify sync_secondary before SSM snapshot: {e:#}");
            abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
            return false;
        }
        *sync_pending = false;
        rollback::snapshot_boundary_if_ssm(a, model);
    }
    if !a.finished
        && let Some(bonus) = outcome.bonus
    {
        a.last_token = bonus;
    }
    true
}

/// Dispatches one quantized-draft self-verify scheduler frame (with serial fallback
/// and retirement receipt drain when the frame is ineligible or finishes).
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_quant_self_verify_frame(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    proposer: &mut QuantSelfVerifyProposer,
    sync_pending: &mut bool,
    think: &ThinkSpecCtx<'_>,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    code_fence_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    reflection_suppress_ids: &[u32],
    adaptive_sampling: bool,
) {
    let eligible = active.len() == 1
        && active[0].grammar_state.is_none()
        && (!active[0].inside_thinking || think.enabled)
        && !think_nudge::injection_pending(&active[0]);
    let committed = if eligible {
        step_quant_self_verify(model, active, proposer, sync_pending, think)
    } else {
        false
    };
    if !committed
        && !active.iter().any(|a| a.finished)
        && abandon_quant_self_verify_frame(model, active, sync_pending)
    {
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
    }
    if active.iter().any(|a| a.finished) {
        abandon_quant_self_verify_frame(model, active, sync_pending);
        for (a, cacheable) in active.iter().zip(cache_on_finish.iter_mut()) {
            if a.finished {
                *cacheable = false;
            }
        }
    }
}

/// Drain the accepted-state receipt before leaving quantized-self-verify mode or retiring.
pub fn abandon_quant_self_verify_frame(
    model: &dyn Model,
    active: &mut [ActiveSeq],
    sync_pending: &mut bool,
) -> bool {
    if !*sync_pending {
        return true;
    }
    *sync_pending = false;
    match model.sync_secondary() {
        Ok(()) => true,
        Err(e) => {
            tracing::error!("quant-self-verify abandon sync_secondary: {e:#}");
            for a in active.iter_mut() {
                a.finished = true;
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_self_verify_proposer_init_and_bounds() {
        let residency = DualViewResidency::DualPlaneNvfp4 { weight_bytes: 2048 };
        let enough_uma = 20 * 1024 * 1024 * 1024;
        assert!(init_quant_self_verify_proposer(16, enough_uma, residency).is_err());
        assert!(init_quant_self_verify_proposer(8, 1024 * 1024, residency).is_err());
        let mut proposer =
            init_quant_self_verify_proposer(8, enough_uma, residency).expect("valid proposer");
        assert_eq!(proposer.gamma(), 8);
        assert_eq!(proposer.verify_block_rows(8).unwrap(), 9);
        proposer.record_step(8, 6);
        assert!((proposer.mean_accepted() - 6.0).abs() < 1e-6);
        assert!(validate_verify_qrow_bounds(50, 16).is_ok());
        assert!(validate_verify_qrow_bounds(51, 16).is_ok());
        assert!(validate_verify_qrow_bounds(63, 16).is_ok());
        assert!(validate_verify_qrow_bounds(64, 1).is_err());

        // Out-of-bounds slot returns `false` immediately so dispatcher falls back to serial decode.
        let m = crate::scheduler::test_fixtures::model::recording();
        let mut active = vec![crate::scheduler::test_fixtures::active_seq(
            ResponseSink::Blocking(None),
            64,
        )];
        let mut sync_pending = false;
        let think = ThinkSpecCtx {
            enabled: false,
            code_fence_token: None,
            reflection_suppress_ids: &[],
            adaptive_sampling: false,
            honor_eos_inside_thinking: Some(false),
        };
        assert!(
            !step_quant_self_verify(&m, &mut active, &mut proposer, &mut sync_pending, &think),
            "out-of-bounds slot must return false so caller falls back to step_decode_only"
        );
        assert!(!active[0].finished);
    }

    #[test]
    fn apply_truncation_filters_preserves_sum_and_exact_top_k_top_p_min_p() {
        // 64-token geometric distribution so top_k=20, top_p=0.95, min_p=0.05 all engage cleanly.
        let mut raw: Vec<f32> = (0..64).map(|i| 0.78_f32.powi(i)).collect();
        let norm: f32 = raw.iter().sum();
        for p in &mut raw {
            *p /= norm;
        }

        // 1. min_p=0.05 alone keeps only tokens >= 0.05 * max_prob and renormalizes to 1.0.
        let mut p_min = raw.clone();
        apply_truncation_filters(&mut p_min, 0, 1.0, 0.05).expect("min_p filter");
        let sum_min: f64 = p_min.iter().map(|&x| f64::from(x)).sum();
        assert!((sum_min - 1.0).abs() < 1e-6, "sum={sum_min}");
        let min_thresh = 0.05 * raw[0];
        for (i, (&orig, &filt)) in raw.iter().zip(p_min.iter()).enumerate() {
            if orig < min_thresh {
                assert_eq!(filt, 0.0, "token {i} below min_p threshold must be zeroed");
            } else {
                assert!(filt > 0.0, "token {i} above min_p threshold must survive");
            }
        }

        // 2. top_k=20 alone keeps exactly 20 tokens and renormalizes to 1.0.
        let mut p_k = raw.clone();
        apply_truncation_filters(&mut p_k, 20, 1.0, 0.0).expect("top_k filter");
        let sum_k: f64 = p_k.iter().map(|&x| f64::from(x)).sum();
        assert!((sum_k - 1.0).abs() < 1e-6, "sum={sum_k}");
        let kept_k = p_k.iter().filter(|&&x| x > 0.0).count();
        assert_eq!(kept_k, 20);
        assert!(p_k[..20].iter().all(|&x| x > 0.0));
        assert!(p_k[20..].iter().all(|&x| x == 0.0));

        // 3. Combined Qwen-style top_k=20, top_p=0.95, min_p=0.05.
        let mut p_all = raw.clone();
        apply_truncation_filters(&mut p_all, 20, 0.95, 0.05).expect("combined filter");
        let sum_all: f64 = p_all.iter().map(|&x| f64::from(x)).sum();
        assert!((sum_all - 1.0).abs() < 1e-6, "sum={sum_all}");
        let kept_all = p_all.iter().filter(|&&x| x > 0.0).count();
        assert!((1..=20).contains(&kept_all), "kept={kept_all}");
        assert!(p_all[0] > 0.0, "top-1 must always survive");

        // 4. Extreme top_p and min_p always retain top-1 with probability 1.0.
        let mut p_extreme = vec![0.1, 0.45, 0.25, 0.2];
        apply_truncation_filters(&mut p_extreme, 1, 1e-6, 0.9999).expect("extreme filter");
        assert!((p_extreme[1] - 1.0).abs() < 1e-6);
        assert_eq!(p_extreme[0], 0.0);
        assert_eq!(p_extreme[2], 0.0);
        assert_eq!(p_extreme[3], 0.0);

        // 5. Invalid inputs fail closed.
        assert!(apply_truncation_filters(&mut [], 20, 0.95, 0.05).is_err());
        assert!(apply_truncation_filters(&mut [0.5, 0.5], 20, 0.0, 0.0).is_err());
        assert!(apply_truncation_filters(&mut [0.5, 0.5], 20, 1.1, 0.0).is_err());
        assert!(apply_truncation_filters(&mut [0.5, 0.5], 20, 0.95, -0.01).is_err());
        assert!(apply_truncation_filters(&mut [0.5, 0.5], 20, 0.95, 1.0).is_err());
        assert!(apply_truncation_filters(&mut [f32::NAN, 1.0], 20, 0.95, 0.0).is_err());
        assert!(apply_truncation_filters(&mut [-0.1, 1.1], 20, 0.95, 0.0).is_err());
    }

    #[test]
    fn is_pure_stochastic_coupling_admits_truncation_filters_and_rejects_stateful_penalties() {
        let mut seq = crate::scheduler::test_fixtures::active_seq(ResponseSink::Blocking(None), 0);
        let think = ThinkSpecCtx {
            enabled: false,
            code_fence_token: None,
            reflection_suppress_ids: &[],
            adaptive_sampling: false,
            honor_eos_inside_thinking: None,
        };

        // Qwen3.8 default thinking sampling params: temperature=1.0, top_p=0.95, top_k=20.
        seq.temperature = 1.0;
        seq.top_k = 20;
        seq.top_p = 0.95;
        seq.min_p = 0.0;
        assert!(is_pure_stochastic_coupling(&seq, &think));

        // Adding min_p in [0.0, 1.0) is also admitted.
        seq.min_p = 0.05;
        assert!(is_pure_stochastic_coupling(&seq, &think));

        // Out-of-range top_p / min_p or greedy temperature=0.0 are rejected.
        seq.top_p = 0.0;
        assert!(!is_pure_stochastic_coupling(&seq, &think));
        seq.top_p = 0.95;
        seq.min_p = 1.0;
        assert!(!is_pure_stochastic_coupling(&seq, &think));
        seq.min_p = 0.05;
        seq.temperature = 0.0;
        assert!(!is_pure_stochastic_coupling(&seq, &think));
        seq.temperature = 1.0;

        // Stateful penalties and logprobs remain conservatively rejected.
        seq.repetition_penalty = 1.1;
        assert!(!is_pure_stochastic_coupling(&seq, &think));
        seq.repetition_penalty = 1.0;

        seq.presence_penalty = 0.5;
        assert!(!is_pure_stochastic_coupling(&seq, &think));
        seq.presence_penalty = 0.0;

        seq.dry_multiplier = 0.8;
        assert!(!is_pure_stochastic_coupling(&seq, &think));
        seq.dry_multiplier = 0.0;

        seq.logit_bias.push((42, 1.0));
        assert!(!is_pure_stochastic_coupling(&seq, &think));
        seq.logit_bias.clear();

        seq.top_logprobs = Some(5);
        assert!(!is_pure_stochastic_coupling(&seq, &think));
    }

    #[test]
    fn filtered_leviathan_coupling_maintains_exact_zero_kl() {
        let vocab = 32usize;
        // Distinct draft (q) and target (p) distributions over 32 tokens.
        let mut p: Vec<f32> = (0..vocab)
            .map(|i| (-(i as f32) * 0.22 + ((i % 5) as f32) * 0.15).exp())
            .collect();
        let mut q: Vec<f32> = (0..vocab)
            .map(|i| (-(i as f32) * 0.19 + (((i + 2) % 5) as f32) * 0.25).exp())
            .collect();

        apply_truncation_filters(&mut p, 20, 0.95, 0.05).expect("filter p");
        apply_truncation_filters(&mut q, 20, 0.95, 0.05).expect("filter q");

        // 1. Exact analytical marginal of Leviathan maximal coupling equals p_filtered (KL == 0.0000).
        let overlap: f64 = p
            .iter()
            .zip(q.iter())
            .map(|(&pi, &qi)| f64::from(pi.min(qi)))
            .sum();
        let residual: Vec<f64> = p
            .iter()
            .zip(q.iter())
            .map(|(&pi, &qi)| f64::from((pi - qi).max(0.0)))
            .collect();
        let res_sum: f64 = residual.iter().sum();
        assert!(res_sum > 0.0, "p and q must diverge to exercise rejection");

        let mut kl = 0.0_f64;
        for i in 0..vocab {
            let pi = f64::from(p[i]);
            let qi = f64::from(q[i]);
            let accept = if qi > 0.0 { (pi / qi).min(1.0) } else { 0.0 };
            let marginal = qi * accept + (1.0 - overlap) * (residual[i] / res_sum);
            assert!(
                (marginal - pi).abs() < 1e-6,
                "token {i}: marginal={marginal} != p_filtered={pi}"
            );
            if pi > 0.0 {
                kl += pi * (pi / marginal).ln();
            }
        }
        assert!(kl.abs() < 1e-7, "analytical KL must be 0.0000, got {kl}");

        // 2. Monte Carlo verification through `leviathan_maximal_coupling_verify` never emits
        //    a truncated token and converges tightly to `p_filtered`.
        let trials = 20_000usize;
        let mut counts = vec![0usize; vocab];
        let p_rows = [p.as_slice(), p.as_slice()];
        let q_rows = [q.as_slice()];
        for seed in 0..trials as u64 {
            let u_draft = splitmix64_u01(seed.wrapping_add(1), 7);
            let draft = sample_categorical(&q, u_draft).expect("draft sample");
            let (accepted, bonus) =
                leviathan_maximal_coupling_verify(&[draft], &p_rows, &q_rows, seed, 100)
                    .expect("leviathan verify");
            let emitted = if accepted == 1 { draft } else { bonus } as usize;
            assert!(
                p[emitted] > 0.0,
                "filtered verify emitted truncated token {emitted}"
            );
            counts[emitted] += 1;
        }
        let mut empirical_kl = 0.0_f64;
        for i in 0..vocab {
            let pi = f64::from(p[i]);
            if pi > 0.0 {
                let emp = (counts[i] as f64 / trials as f64).max(1e-12);
                empirical_kl += pi * (pi / emp).ln();
            }
        }
        assert!(
            empirical_kl < 0.005,
            "empirical KL too high: {empirical_kl}"
        );
    }
}
