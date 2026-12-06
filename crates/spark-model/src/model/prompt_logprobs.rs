// SPDX-License-Identifier: AGPL-3.0-only

//! Chunked, sub-batched teacher-forced prompt log-probability computation.
//!
//! Computes exact full-vocabulary FP64 `log_softmax` for every prompt token
//! `prompt_tokens[1..L]` from the preceding token's final normalized hidden state
//! (`0..L-1`) in tiles of at most `32` rows (`~15.9 MiB` BF16 in the existing
//! `buffers.logits()` arena — zero additional GPU allocations and zero OOM risk
//! even at `32K`–`128K` context lengths).

use anyhow::{Result, ensure};

use super::types::TransformerModel;
use crate::traits::{PromptTokenLogprob, SequenceState};

/// Maximum number of top-`K` prompt logprob alternatives retained per position.
pub const MAX_PROMPT_TOP_LOGPROBS: usize = 20;

/// Maximum sub-batch tile height (`[32, vocab]` BF16 = `~15.9 MiB` at `vocab = 248,320`),
/// guaranteed to fit inside `Qwen4HyperConnection::prepare_batched` (`2..=32` exact tiers)
/// and `BufferArena::logits()`.
const MAX_PROMPT_LOGPROB_TILE_ROWS: usize = 32;

#[inline]
fn bf16_bytes_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    f32::from_bits(u32::from(bits) << 16)
}

/// Maintain up to `top_k` (`<= MAX_PROMPT_TOP_LOGPROBS`) `(token_id, logit)` pairs
/// sorted in descending `(logit, !token_id)` order on the stack.
#[inline]
fn push_top_k(
    top: &mut [(u32, f32); MAX_PROMPT_TOP_LOGPROBS],
    len: &mut usize,
    cap: usize,
    tok_id: u32,
    val: f32,
) {
    if cap == 0 || !val.is_finite() {
        return;
    }
    if *len == cap && val <= top[*len - 1].1 {
        return;
    }
    let insert_at = top[..*len].partition_point(|&(id, v)| v > val || (v == val && id < tok_id));
    if *len < cap {
        top.copy_within(insert_at..*len, insert_at + 1);
        top[insert_at] = (tok_id, val);
        *len += 1;
    } else if insert_at < cap {
        top.copy_within(insert_at..cap - 1, insert_at + 1);
        top[insert_at] = (tok_id, val);
    }
}

/// Exact FP64 `log_softmax` reduction over one BF16 `[vocab]` logit row.
#[must_use]
pub fn reduce_prompt_row_bf16(
    row_bytes: &[u8],
    vocab: usize,
    target_tok: u32,
    top_k: usize,
) -> PromptTokenLogprob {
    debug_assert_eq!(row_bytes.len(), vocab * 2);
    let k = top_k.min(MAX_PROMPT_TOP_LOGPROBS).min(vocab);
    let target_idx = (target_tok as usize).min(vocab.saturating_sub(1));
    let target_raw = if vocab > 0 {
        bf16_bytes_to_f32(row_bytes[target_idx * 2], row_bytes[target_idx * 2 + 1])
    } else {
        0.0
    };
    let target_val = if target_raw.is_finite() {
        target_raw
    } else {
        f32::NEG_INFINITY
    };

    // Pass 1 (L2-resident ~496 KiB): find global finite max, target 1-based rank,
    // and optional top-K candidates in a single sweep.
    let mut max_logit = f32::NEG_INFINITY;
    let mut strictly_greater = 0u32;
    let mut equal_lower_id = 0u32;
    let mut top_buf = [(0u32, f32::NEG_INFINITY); MAX_PROMPT_TOP_LOGPROBS];
    let mut top_len = 0usize;

    for (idx, chunk) in row_bytes.chunks_exact(2).enumerate() {
        let v = bf16_bytes_to_f32(chunk[0], chunk[1]);
        if !v.is_finite() {
            continue;
        }
        if v > max_logit {
            max_logit = v;
        }
        if v > target_val {
            strictly_greater += 1;
        } else if v == target_val && idx < target_idx {
            equal_lower_id += 1;
        }
        if k > 0 {
            push_top_k(&mut top_buf, &mut top_len, k, idx as u32, v);
        }
    }

    if !max_logit.is_finite() {
        return PromptTokenLogprob {
            token_id: target_tok,
            logprob: -100.0,
            rank: 1,
            top_logprobs: Box::new([]),
        };
    }

    // Pass 2 (L2-resident): exact FP64 partition function `Z = sum_v exp(logit_v - max_logit)`.
    let max_f64 = f64::from(max_logit);
    let mut sum_exp = 0.0f64;
    for chunk in row_bytes.chunks_exact(2) {
        let v = bf16_bytes_to_f32(chunk[0], chunk[1]);
        if v.is_finite() {
            sum_exp += (f64::from(v) - max_f64).exp();
        }
    }
    let log_z = max_f64 + sum_exp.max(f64::MIN_POSITIVE).ln();
    let logprob = if target_val.is_finite() {
        (f64::from(target_val) - log_z).min(0.0)
    } else {
        -100.0
    };
    let rank = strictly_greater
        .saturating_add(equal_lower_id)
        .saturating_add(1);

    let top_logprobs: Box<[(u32, f64)]> = top_buf[..top_len]
        .iter()
        .map(|&(id, val)| (id, (f64::from(val) - log_z).min(0.0)))
        .collect::<Vec<_>>()
        .into_boxed_slice();

    PromptTokenLogprob {
        token_id: target_tok,
        logprob,
        rank,
        top_logprobs,
    }
}

/// Exact FP64 `log_softmax` reduction over one FP32 `[vocab]` logit row.
#[must_use]
pub fn reduce_prompt_row_f32(
    row_bytes: &[u8],
    vocab: usize,
    target_tok: u32,
    top_k: usize,
) -> PromptTokenLogprob {
    debug_assert_eq!(row_bytes.len(), vocab * 4);
    let k = top_k.min(MAX_PROMPT_TOP_LOGPROBS).min(vocab);
    let target_idx = (target_tok as usize).min(vocab.saturating_sub(1));
    let target_raw = if vocab > 0 {
        let b = &row_bytes[target_idx * 4..target_idx * 4 + 4];
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    } else {
        0.0
    };
    let target_val = if target_raw.is_finite() {
        target_raw
    } else {
        f32::NEG_INFINITY
    };

    let mut max_logit = f32::NEG_INFINITY;
    let mut strictly_greater = 0u32;
    let mut equal_lower_id = 0u32;
    let mut top_buf = [(0u32, f32::NEG_INFINITY); MAX_PROMPT_TOP_LOGPROBS];
    let mut top_len = 0usize;

    for (idx, chunk) in row_bytes.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            continue;
        }
        if v > max_logit {
            max_logit = v;
        }
        if v > target_val {
            strictly_greater += 1;
        } else if v == target_val && idx < target_idx {
            equal_lower_id += 1;
        }
        if k > 0 {
            push_top_k(&mut top_buf, &mut top_len, k, idx as u32, v);
        }
    }

    if !max_logit.is_finite() {
        return PromptTokenLogprob {
            token_id: target_tok,
            logprob: -100.0,
            rank: 1,
            top_logprobs: Box::new([]),
        };
    }

    let max_f64 = f64::from(max_logit);
    let mut sum_exp = 0.0f64;
    for chunk in row_bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v.is_finite() {
            sum_exp += (f64::from(v) - max_f64).exp();
        }
    }
    let log_z = max_f64 + sum_exp.max(f64::MIN_POSITIVE).ln();
    let logprob = if target_val.is_finite() {
        (f64::from(target_val) - log_z).min(0.0)
    } else {
        -100.0
    };
    let rank = strictly_greater
        .saturating_add(equal_lower_id)
        .saturating_add(1);

    let top_logprobs: Box<[(u32, f64)]> = top_buf[..top_len]
        .iter()
        .map(|&(id, val)| (id, (f64::from(val) - log_z).min(0.0)))
        .collect::<Vec<_>>()
        .into_boxed_slice();

    PromptTokenLogprob {
        token_id: target_tok,
        logprob,
        rank,
        top_logprobs,
    }
}

fn reduce_tile_rows(
    host_buf: &[u8],
    vocab: usize,
    is_fp32: bool,
    targets: &[u32],
    top_k: usize,
    out: &mut Vec<Option<PromptTokenLogprob>>,
) {
    let elem_bytes = if is_fp32 { 4 } else { 2 };
    let row_stride = vocab * elem_bytes;
    let n_rows = targets.len();
    if n_rows == 0 {
        return;
    }
    let score_one = |row_idx: usize| -> PromptTokenLogprob {
        let slice = &host_buf[row_idx * row_stride..(row_idx + 1) * row_stride];
        if is_fp32 {
            reduce_prompt_row_f32(slice, vocab, targets[row_idx], top_k)
        } else {
            reduce_prompt_row_bf16(slice, vocab, targets[row_idx], top_k)
        }
    };

    if n_rows < 4 || vocab < 4096 {
        for r in 0..n_rows {
            out.push(Some(score_one(r)));
        }
        return;
    }

    let workers = n_rows.div_ceil(4).min(8);
    let rows_per_worker = n_rows.div_ceil(workers);
    let mut chunks: Vec<Vec<PromptTokenLogprob>> = Vec::with_capacity(workers);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * rows_per_worker;
            if start >= n_rows {
                break;
            }
            let end = (start + rows_per_worker).min(n_rows);
            handles.push(s.spawn(move || (start..end).map(score_one).collect::<Vec<_>>()));
        }
        for h in handles {
            if let Ok(part) = h.join() {
                chunks.push(part);
            }
        }
    });
    for part in chunks {
        out.extend(part.into_iter().map(Some));
    }
}

impl TransformerModel {
    /// Compute exact teacher-forced prompt logprobs for all positions in the
    /// current prefill chunk `[effective_seq_len_start .. effective_seq_len_start + proc_count)`
    /// that predict a subsequent prompt token (`abs_pos + 1 < tokens.len()`).
    ///
    /// Runs in bounded tiles of `<= 32` rows so `buffers.logits()` and
    /// `buffers.norm_output()` are reused in-place with zero extra GPU memory.
    /// Leaves `buffers.hidden_states()` intact for `finalize_last` on the final token.
    pub(in crate::model) fn collect_chunk_prompt_logprobs(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        effective_seq_len_start: usize,
        proc_count: usize,
        hidden_stream_offset_tokens: usize,
        stream: u64,
    ) -> Result<()> {
        if !seq.collect_prompt_logprobs || self.config.pp_rank != 0 {
            return Ok(());
        }
        if seq.prompt_logprobs.is_empty() && !tokens.is_empty() {
            seq.prompt_logprobs.reserve(tokens.len());
            seq.prompt_logprobs.push(None);
        }
        let max_pred_end = tokens.len().saturating_sub(1);
        let chunk_pred_end = effective_seq_len_start
            .saturating_add(proc_count)
            .min(max_pred_end);
        let score_rows = chunk_pred_end.saturating_sub(effective_seq_len_start);
        if score_rows == 0 {
            return Ok(());
        }
        ensure!(
            seq.prompt_logprobs.len() == effective_seq_len_start + 1,
            "prompt_logprobs cursor mismatch: have {} entries before chunk at {}",
            seq.prompt_logprobs.len(),
            effective_seq_len_start,
        );

        let vocab = self.config.vocab_size;
        ensure!(vocab > 0, "vocab_size must be positive for prompt_logprobs");
        let fp32_res_bytes = if self.config.use_fp32_residual() {
            4usize
        } else {
            2usize
        };
        let rw_bytes = self.config.residual_width() * fp32_res_bytes;
        let hidden_base = self.buffers.hidden_states();
        let residual_base = self.buffers.residual();
        let normed = self.buffers.norm_output();

        let is_fp32_logits = self.use_fp32_logits;
        let elem_bytes = if is_fp32_logits { 4usize } else { 2usize };
        let norm_cap_rows = self
            .buffers
            .sizes()
            .norm_output
            .checked_div(self.config.hidden_size.saturating_mul(2))
            .unwrap_or(1)
            .max(1);
        let logits_cap_rows = if is_fp32_logits {
            1
        } else {
            self.buffers
                .sizes()
                .logits
                .checked_div(vocab.saturating_mul(2))
                .unwrap_or(1)
                .max(1)
        };
        let can_batch = !is_fp32_logits
            && self.verify_lmhead_vocab() as usize == vocab
            && self.loop_runtime.is_none()
            && match &self.qwen4_final_mixer {
                Some(mixer) => mixer.preflight_qwen4_native_batched(2, false).is_ok(),
                None => true,
            };
        let cap_rows = if can_batch {
            logits_cap_rows
                .min(norm_cap_rows)
                .clamp(1, MAX_PROMPT_LOGPROB_TILE_ROWS)
        } else {
            1
        };

        let top_k = usize::from(seq.collect_prompt_top_logprobs).min(MAX_PROMPT_TOP_LOGPROBS);
        let mut host_buf = vec![0u8; cap_rows * vocab * elem_bytes];

        let mut row_off = 0usize;
        while row_off < score_rows {
            let tile_rows = (score_rows - row_off).min(cap_rows);
            let src_row = hidden_stream_offset_tokens + row_off;
            let tile_hidden = hidden_base.offset(src_row * rw_bytes);
            let tile_residual = residual_base.offset(src_row * rw_bytes);

            let logits_ptr = if tile_rows >= 2 {
                if let Some(mixer) = &self.qwen4_final_mixer {
                    let mixed = if crate::layers::qwen4_prefill_native::selected()? {
                        mixer.prepare_prefill_exact_packed(
                            tile_hidden,
                            tile_residual,
                            tile_rows,
                            &self.buffers,
                            self.gpu.as_ref(),
                            self.config.rms_norm_eps as f32,
                            stream,
                        )?
                    } else {
                        mixer.prepare_batched(
                            tile_hidden,
                            tile_residual,
                            tile_rows,
                            &self.buffers,
                            self.gpu.as_ref(),
                            self.config.rms_norm_eps as f32,
                            stream,
                        )?
                    };
                    self.final_norm_rows(mixed, normed, tile_rows as u32, stream)?;
                } else {
                    self.final_norm_rows(tile_hidden, normed, tile_rows as u32, stream)?;
                }
                self.lm_head_batched(normed, tile_rows as u32, stream)?
            } else {
                let final_input = if let Some(mixer) = &self.qwen4_final_mixer
                    && crate::layers::qwen4_prefill_native::selected()?
                {
                    Some(mixer.prepare_prefill_exact_packed(
                        tile_hidden,
                        tile_residual,
                        1,
                        &self.buffers,
                        self.gpu.as_ref(),
                        self.config.rms_norm_eps as f32,
                        stream,
                    )?)
                } else {
                    self.qwen4_final_hidden_nvfp4(tile_hidden, tile_residual, stream)?
                }
                .unwrap_or(tile_hidden);
                self.final_norm_rows(final_input, normed, 1, stream)?;
                let ptr = self.lm_head(normed, stream)?;
                if let Some(ref rt) = self.loop_runtime
                    && rt.cfg.extra_passes() > 0
                    && rt.cfg.loop_cd_weight > 0.0
                    && rt.cfg.loop_cd_mode == atlas_core::config::LoopCdMode::Logits
                {
                    let ref_base = match rt.cfg.loop_cd_ref {
                        atlas_core::config::LoopCdRef::First => rt.scratch.m0_4h_bf16,
                        atlas_core::config::LoopCdRef::Prev => rt.scratch.m_penult_4h_bf16,
                    };
                    let ref_row = ref_base.offset(row_off * rw_bytes);
                    self.apply_loop_cd_logits_single(Some(ref_row), tile_residual, stream)?;
                }
                ptr
            };

            let tile_bytes = tile_rows * vocab * elem_bytes;
            self.gpu.synchronize(stream)?;
            self.gpu.copy_d2h(logits_ptr, &mut host_buf[..tile_bytes])?;

            let target_start = effective_seq_len_start + row_off + 1;
            let targets = &tokens[target_start..target_start + tile_rows];
            reduce_tile_rows(
                &host_buf[..tile_bytes],
                vocab,
                is_fp32_logits,
                targets,
                top_k,
                &mut seq.prompt_logprobs,
            );

            row_off += tile_rows;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_bf16(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
        }
        out
    }

    fn encode_f32(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn reduce_prompt_row_bf16_matches_exact_fp64_log_softmax_and_topk() {
        let logits = [1.0f32, 3.0, 2.0, -1.0];
        let bytes = encode_bf16(&logits);
        let res = reduce_prompt_row_bf16(&bytes, logits.len(), 2, 2);

        let max_v = 3.0f64;
        let z: f64 = logits.iter().map(|&x| (f64::from(x) - max_v).exp()).sum();
        let expected_lp2 = (2.0f64 - (max_v + z.ln())).min(0.0);
        let expected_lp1 = (3.0f64 - (max_v + z.ln())).min(0.0);

        assert_eq!(res.token_id, 2);
        assert_eq!(res.rank, 2);
        assert!((res.logprob - expected_lp2).abs() < 1e-12);
        assert!(res.logprob <= 0.0);
        assert_eq!(res.top_logprobs.len(), 2);
        assert_eq!(res.top_logprobs[0].0, 1);
        assert!((res.top_logprobs[0].1 - expected_lp1).abs() < 1e-12);
        assert_eq!(res.top_logprobs[1].0, 2);
        assert!((res.top_logprobs[1].1 - expected_lp2).abs() < 1e-12);
    }

    #[test]
    fn reduce_prompt_row_f32_handles_large_shift_invariance_without_overflow() {
        let logits = [10_000.0f32, 10_000.0, 9_990.0];
        let bytes = encode_f32(&logits);
        let res = reduce_prompt_row_f32(&bytes, 3, 0, 1);
        assert!(res.logprob.is_finite());
        assert!(res.logprob <= 0.0);
        let expected = -(2.0f64 + (-10.0f64).exp()).ln();
        assert!((res.logprob - expected).abs() < 1e-12);
        assert_eq!(res.rank, 1);
    }

    #[test]
    fn reduce_tile_rows_parallel_preserves_exact_row_order() {
        let vocab = 4096usize;
        let rows = 10usize;
        let mut host = Vec::with_capacity(rows * vocab * 2);
        let mut targets = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = vec![0.0f32; vocab];
            let winner = (r * 37) % vocab;
            let target = (r * 113 + 5) % vocab;
            row[winner] = 6.0;
            row[target] = 2.5;
            host.extend_from_slice(&encode_bf16(&row));
            targets.push(target as u32);
        }
        let mut out = vec![None];
        reduce_tile_rows(&host, vocab, false, &targets, 2, &mut out);
        assert_eq!(out.len(), rows + 1);
        assert!(out[0].is_none());
        for r in 0..rows {
            let item = out[r + 1].as_ref().expect("scored prompt token");
            assert_eq!(item.token_id, targets[r]);
            assert!(item.logprob.is_finite() && item.logprob <= 0.0);
            assert_eq!(item.top_logprobs[0].0, ((r * 37) % vocab) as u32);
        }
    }
}
