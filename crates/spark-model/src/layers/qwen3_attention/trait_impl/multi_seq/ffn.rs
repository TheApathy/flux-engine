// SPDX-License-Identifier: AGPL-3.0-only

//! Phase 7: residual + post-norm + MoE/dense FFN.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::ctx::MultiSeqCtx;
use crate::layers::ops;
use crate::layers::qwen3_attention::Qwen3AttentionLayer;

/// Partition `num_seqs` dense FFN rows into batched `forward_kgamma` slices
/// `(start_row, row_count)`. Every slice has `row_count >= 2`; when `wide_ready`
/// is false, slices stay `<= TC_VERIFY_MAX_ROWS` (32) by splitting a 33-row tail
/// into `17 + 16`, mirroring `qwen3_ssm::trait_decode_multi_seq` so `C=48/64`
/// never collapses to per-token serial GEMV.
fn plan_attn_multi_seq_ffn_chunks(num_seqs: usize, wide_ready: bool) -> Vec<(usize, usize)> {
    if num_seqs < 2 {
        return Vec::new();
    }
    let max_chunk = crate::layers::TC_VERIFY_MAX_ROWS;
    if num_seqs <= max_chunk || wide_ready {
        return vec![(0, num_seqs)];
    }
    let mut chunks = Vec::with_capacity(num_seqs.div_ceil(max_chunk) + 1);
    let mut offset = 0;
    while offset < num_seqs {
        let rem = num_seqs - offset;
        let len = if rem <= max_chunk {
            rem
        } else if rem == max_chunk + 1 {
            max_chunk / 2 + 1
        } else {
            max_chunk
        };
        chunks.push((offset, len));
        offset += len;
    }
    chunks
}

impl Qwen3AttentionLayer {
    pub(super) fn ms_phase_ffn(&self, c: &MultiSeqCtx<'_>, o_out: DevicePtr) -> Result<()> {
        let MultiSeqCtx {
            fwd,
            n,
            stream,
            h,
            eps,
            bf16,
            hidden,
            residual,
            ..
        } = *c;
        let serial = crate::model::env_diag::DflashSerialControls::current();
        let det_batch =
            crate::layers::deterministic_batch::deterministic_batch_policy()?.is_enabled();
        let force_serial_ffn = n > 1 && serial.ffn;
        let force_serial_norms = n > 1 && serial.layer_norms;

        if self.ffn.is_none() {
            self.ms_post_attn_out_norm(c, o_out, n)?;
            ops::residual_add(
                fwd.gpu,
                self.residual_add_k,
                hidden,
                o_out,
                (n * h) as u32,
                stream,
            )?;
            return Ok(());
        }
        // MLA models (Mistral-Small-4) route the FFN through the
        // sequential per-token branch below, NOT the fused `forward_k2`
        // / `forward_k3` batched-MoE kernels. The batched-MoE K=2/K=3
        // path has a pre-existing crash for Mistral-Small-4's MoE config
        // (illegal address in `moe_expert_silu_down_shared_batch2`) — it
        // was never exercised because Mistral always ran at batch=1. The
        // sequential branch calls `FfnComponent::forward` (the proven
        // single-token MoE path used by `decode()`), processing each
        // sequence's normed input independently, so the batched MLA
        // attention path (issue #84) gets correct, isolated FFN output
        // without depending on the buggy batched-MoE kernels. Fixing the
        // batched-MoE kernel is tracked separately (out of #84 scope).
        // CROSS-SEQ BATCHED DFLASH VERIFY (#39): defer the FFN. Run the
        // post-attn residual RMS-norm over all `n` rows into `normed2_base`
        // (leaving the post-mixer residual in `hidden`), copy those rows into
        // the caller's external collection buffer at this seq's row offset, and
        // return WITHOUT the FFN — the model orchestrator batches the FFN GEMM
        // across every sequence's rows and adds the output back into `hidden`.
        if let Some(defer) = fwd.ffn_defer {
            let normed2_base = fwd.buffers.norm_output();
            self.ms_post_norm(c, o_out, normed2_base)?;
            let dst = defer.dst_base.offset(defer.row_offset * h * bf16);
            fwd.gpu
                .copy_d2d_async(normed2_base, dst, n * h * bf16, stream)?;
            return Ok(());
        }

        let force_seq_ffn = self.mla.is_some() || force_serial_ffn || det_batch;
        if n == 3 && !force_seq_ffn {
            let normed2 = fwd.buffers.norm_output();
            self.ms_post_norm(c, o_out, normed2)?;
            self.ffn.forward_k3(normed2, fwd, stream)?;
            let moe_out = fwd.buffers.moe_output();
            self.ms_post_ffn_out_norm(c, moe_out, 3)?;
            ops::residual_add(
                fwd.gpu,
                self.residual_add_k,
                hidden,
                moe_out,
                (3 * h) as u32,
                stream,
            )?;
        } else if n == 2 && !force_seq_ffn {
            let normed2 = fwd.buffers.norm_output();
            self.ms_post_norm(c, o_out, normed2)?;
            self.ffn.forward_k2(normed2, fwd, stream)?;
            let moe_out = fwd.buffers.moe_output();
            self.ms_post_ffn_out_norm(c, moe_out, 2)?;
            ops::residual_add(
                fwd.gpu,
                self.residual_add_k,
                hidden,
                moe_out,
                (2 * h) as u32,
                stream,
            )?;
        } else {
            // Sibling of the `qwen3_ssm/trait_decode_multi_seq.rs` stride guard:
            // the per-seq hidden/residual stride must match the actual
            // residual element size. When `use_fp32_residual()` is false
            // (BF16 hidden — GB10 default via HARDWARE.toml
            // ATLAS_HW_FP32_RESIDUAL=false), hardcoded `i * h * 4` would
            // over-stride into the wrong batch slot for i>=1.
            let residual_elem = if fwd.config.use_fp32_residual() {
                4usize
            } else {
                2usize
            };

            // Batched K=γ FFN path: replaces the n GEMV calls (each
            // re-reading ~134 MB of NVFP4 FFN weights) with 3 GEMMs at
            // M=n that load each weight once. Gated by
            // `ATLAS_FFN_KGAMMA_M16=1`; only available for dense FFN
            // (MoE has its own batched path via forward_k3 / shared
            // expert fused kernels). When the flag is off or the FFN
            // is MoE, falls through to the original per-token loop.
            //
            // Threshold n > 3 (re-verified 2026-05-21): the n == 2 / n
            // == 3 branches above own those cases via their fused
            // batch kernels. For n >= 4 the w4a16_gemm_t_m16 (M_TILE=16)
            // path is the fast option and was re-validated to produce
            // coherent output across the full adaptive-truncate range
            // {4..16}. A prior defensive gate `>= 16` was a workaround
            // for a transient drafter/adaptive interaction that has
            // since been resolved upstream; keeping it suppressed the
            // fast kernel on truncated-γ verifies, costing the prose
            // path 15-20 tok/s.
            let can_kgamma = matches!(
                &self.ffn,
                crate::layers::FfnComponent::Dense(d) if d.can_forward_kgamma()
            );
            let wide_ready = self.ffn.wide_kgamma_ready(n as u32);
            let ffn_chunks = if can_kgamma
                && !force_serial_ffn
                && !det_batch
                && n >= crate::layers::TC_VERIFY_MIN_ROWS
            {
                plan_attn_multi_seq_ffn_chunks(n, wide_ready)
            } else {
                Vec::new()
            };
            let try_kgamma = can_kgamma
                && !ffn_chunks.is_empty()
                && (wide_ready
                    || crate::layers::ffn_kgamma_m16_enabled()
                    || ffn_chunks
                        .iter()
                        .all(|&(_, count)| self.ffn.exact_kgamma_applicable(count as u32)));
            let mut post_norm_done = false;
            let used_kgamma = if try_kgamma {
                // 1) Batched residual + norm for all n tokens. The
                // single-token slice in the fallback loop reads
                // residual_i / o_out_i / hidden_i per token; the
                // batched variant processes a contiguous [n, h] slab
                // identical to the n=2 / n=3 branches above.
                let normed2_base = fwd.buffers.norm_output();
                crate::kprof!(fwd.gpu, stream, "attn_ffn_kgamma_norm", {
                    self.ms_post_norm(c, o_out, normed2_base)?;
                    anyhow::Result::<()>::Ok(())
                })?;
                post_norm_done = true;
                // 2) Batched FFN in wide or <=32-row chunks. Output lands in
                // `ctx.buffers.moe_output()[0..count*h]`.
                let mut all_serviced = true;
                for (chunk_idx, (start, count)) in ffn_chunks.into_iter().enumerate() {
                    let normed2_chunk = normed2_base.offset(start * h * bf16);
                    let serviced = crate::kprof!(
                        fwd.gpu,
                        stream,
                        "attn_ffn_kgamma_dense",
                        self.ffn
                            .forward_kgamma(normed2_chunk, count as u32, fwd, stream)
                    )?;
                    if !serviced {
                        anyhow::ensure!(
                            chunk_idx == 0,
                            "partial kgamma FFN execution after chunk {chunk_idx} of multi-seq batch (n={n})"
                        );
                        all_serviced = false;
                        break;
                    }
                    // 3) Optional post-FFN norm + batched residual add for this chunk.
                    let moe_out = fwd.buffers.moe_output();
                    self.ms_post_ffn_out_norm(c, moe_out, count)?;
                    let hidden_chunk = hidden.offset(start * h * residual_elem);
                    crate::kprof!(fwd.gpu, stream, "attn_ffn_kgamma_resid", {
                        ops::residual_add(
                            fwd.gpu,
                            self.residual_add_k,
                            hidden_chunk,
                            moe_out,
                            (count * h) as u32,
                            stream,
                        )?;
                        anyhow::Result::<()>::Ok(())
                    })?;
                }
                all_serviced
            } else {
                false
            };

            if !used_kgamma {
                crate::kprof!(fwd.gpu, stream, "attn_ffn_per_token_loop_n17", {
                    for i in 0..n {
                        let hidden_i = hidden.offset(i * h * residual_elem);
                        let o_out_i = o_out.offset(i * h * bf16); // BF16 attn output
                        let residual_i = residual.offset(i * h * residual_elem);
                        let normed2 = fwd.buffers.norm_output().offset(i * h * bf16);
                        if !post_norm_done {
                            self.ms_post_attn_out_norm(c, o_out_i, 1)?;
                            ops::residual_add_rms_norm(
                                fwd.gpu,
                                self.residual_add_rms_norm_k,
                                hidden_i,
                                o_out_i,
                                &self.post_attn_norm,
                                normed2,
                                residual_i,
                                1,
                                h as u32,
                                eps,
                                stream,
                            )?;
                        }
                        let moe_out = self.ffn.forward(normed2, fwd, stream)?;
                        self.ms_post_ffn_out_norm(c, moe_out, 1)?;
                        ops::residual_add(
                            fwd.gpu,
                            self.residual_add_k,
                            hidden_i,
                            moe_out,
                            h as u32,
                            stream,
                        )?;
                    }
                    anyhow::Result::<()>::Ok(())
                })?;
                if force_serial_ffn {
                    crate::model::control_engagement::engage(
                        crate::model::control_engagement::ControlPath::AttnFfn,
                    )?;
                }
                if force_serial_norms && !post_norm_done {
                    crate::model::control_engagement::engage(
                        crate::model::control_engagement::ControlPath::AttnPostNorm,
                    )?;
                }
            }
        }
        Ok(())
    }
}
