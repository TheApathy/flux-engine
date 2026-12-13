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

fn is_pure_stochastic_coupling(a: &ActiveSeq, think: &ThinkSpecCtx<'_>) -> bool {
    a.temperature > 0.0
        && !a.inside_thinking
        && !think.adaptive_sampling
        && a.repetition_penalty == 1.0
        && a.presence_penalty == 0.0
        && a.frequency_penalty == 0.0
        && a.lz_penalty <= 0.0
        && a.dry_multiplier <= 0.0
        && a.logit_bias.is_empty()
        && a.top_logprobs.is_none()
        && a.top_k == 0
        && (a.top_p >= 1.0 || a.top_p <= 0.0)
        && a.min_p <= 0.0
}

fn copy_draft_probs(
    model: &dyn Model,
    logits: spark_runtime::gpu::DevicePtr,
    vocab: usize,
    temperature: f32,
) -> Result<Vec<f32>> {
    let fp32 = model.logits_ptr_is_fp32(logits);
    let elem_bytes = if fp32 { 4 } else { 2 };
    let mut raw = vec![0u8; vocab * elem_bytes];
    model.copy_logits_to_host(logits, &mut raw)?;
    logits_row_to_probs(&raw, fp32, temperature)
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
        p_rows.push(logits_row_to_probs(&raw, fp32, a.temperature)?);
    }
    let p_refs: Vec<&[f32]> = p_rows.iter().map(Vec::as_slice).collect();
    let q_refs: Vec<&[f32]> = q_rows.iter().map(Vec::as_slice).collect();
    let step_base = (pre_verify_len as u64).wrapping_mul(64);
    leviathan_maximal_coupling_verify(draft_tokens, &p_refs, &q_refs, a.session_hash, step_base)
        .map_err(anyhow::Error::msg)
}

/// Executes one quantized-draft + exact-verify speculative step for `active[0]`.
pub fn step_quant_self_verify(
    model: &dyn Model,
    active: &mut [ActiveSeq],
    proposer: &mut QuantSelfVerifyProposer,
    sync_pending: &mut bool,
    think: &ThinkSpecCtx<'_>,
) {
    let a = &mut active[0];
    if *sync_pending {
        if let Err(e) = model.sync_secondary() {
            tracing::error!("quant-self-verify commit receipt sync: {e:#}");
            a.finished = true;
            return;
        }
        *sync_pending = false;
    }

    let phase_was_thinking = a.inside_thinking;
    if let Err(e) = model.ep_broadcast_cmd(a.last_token) {
        tracing::error!("EP broadcast quant-self-verify token: {e:#}");
        a.finished = true;
        return;
    }
    proposer.switch_to_verify();
    model.set_quant_view_mode(proposer.view_mode());
    let logits = match model.decode(a.last_token, &mut a.seq, 0) {
        Ok(l) => l,
        Err(e) => {
            tracing::error!("quant-self-verify bootstrap decode error: {e:#}");
            a.finished = true;
            return;
        }
    };
    let token_0 = if phase_was_thinking {
        if !think.enabled {
            tracing::error!("quant-self-verify cannot apply thinking policy to FP32 verify logits");
            a.finished = true;
            return;
        }
        bootstrap_thinking_token(model, a, logits, think)
    } else {
        bootstrap_content_token(model, a, logits, think)
    };
    let Some(token_0) = token_0 else {
        return;
    };
    if a.finished {
        return;
    }
    a.last_token = token_0;
    if a.inside_thinking != phase_was_thinking {
        return;
    }

    // Snapshot clean SSM/PLE state BEFORE drafting in DraftFastQuant view.
    if let Err(e) = model.start_checkpoint_async(&mut a.seq) {
        tracing::error!("quant-self-verify start checkpoint: {e:#}");
        a.finished = true;
        return;
    }
    if let Err(e) = model.sync_secondary() {
        tracing::error!("quant-self-verify checkpoint receipt sync: {e:#}");
        a.finished = true;
        return;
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
            let Ok(q_probs) = copy_draft_probs(model, logits, vocab, a.temperature) else {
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
        return;
    }

    if draft_tokens.is_empty() {
        proposer.switch_to_verify();
        model.set_quant_view_mode(proposer.view_mode());
        return;
    }

    let block_rows = match proposer.verify_block_rows(draft_tokens.len()) {
        Ok(rows) => rows,
        Err(e) => {
            tracing::error!("quant-self-verify block row validation: {e:#}");
            proposer.switch_to_verify();
            model.set_quant_view_mode(proposer.view_mode());
            return;
        }
    };
    if let Err(e) = validate_verify_qrow_bounds(a.seq.slot_idx, block_rows) {
        tracing::error!("quant-self-verify qrow bounds check failed: {e}");
        proposer.switch_to_verify();
        model.set_quant_view_mode(proposer.view_mode());
        return;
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
            return;
        }
    };
    if verified.len() != verify_tokens.len() {
        tracing::error!(
            expected = verify_tokens.len(),
            actual = verified.len(),
            "quant-self-verify verify returned invalid row count"
        );
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return;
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
        return;
    };
    let num_accepted = outcome.num_accepted;
    if num_accepted > draft_tokens.len() {
        tracing::error!(
            num_accepted,
            drafts = draft_tokens.len(),
            "quant-self-verify invalid accept count"
        );
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return;
    }

    let Some(tokens_added) = 1usize.checked_add(num_accepted) else {
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return;
    };
    let Some(expected_seq_len) = seq_len_before_verify.checked_add(tokens_added) else {
        tracing::error!("quant-self-verify seq_len overflow");
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return;
    };
    if a.seq.seq_len < expected_seq_len || a.seq.tokens.len() < expected_seq_len {
        tracing::error!(
            seq_len = a.seq.seq_len,
            token_len = a.seq.tokens.len(),
            expected_seq_len,
            "quant-self-verify verify state shorter than committed prefix"
        );
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return;
    }
    a.seq.seq_len = expected_seq_len;
    a.seq.tokens.truncate(expected_seq_len);
    if let Err(e) = model.commit_verify_state_async(&mut a.seq, tokens_added, verify_tokens.len()) {
        tracing::error!("quant-self-verify commit_verify_state_async: {e:#}");
        abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
        return;
    }
    *sync_pending = true;
    proposer.record_step(draft_tokens.len(), num_accepted);

    if started_thinking && super::think_spec_accept::outcome_ended_thinking(a, &outcome) {
        if let Err(e) = model.sync_secondary() {
            tracing::error!("quant-self-verify sync_secondary before SSM snapshot: {e:#}");
            abort_quant_self_verify(model, a, seq_len_before_verify, verify_tokens.len());
            return;
        }
        *sync_pending = false;
        rollback::snapshot_boundary_if_ssm(a, model);
    }
    if !a.finished
        && let Some(bonus) = outcome.bonus
    {
        a.last_token = bonus;
    }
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
    if eligible {
        step_quant_self_verify(model, active, proposer, sync_pending, think);
    } else if abandon_quant_self_verify_frame(model, active, sync_pending) {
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
        assert!(validate_verify_qrow_bounds(51, 5).is_err());
    }
}
