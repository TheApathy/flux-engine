// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-pass chunked prefill orchestration for `Looped-Qwen3.8-Flash-Next` (`ckpt_final` v3)
//! and `LoopCD` (`Issue #18`).

use anyhow::{Context, Result};
use atlas_core::config::{LoopCdMode, LoopCdRef};
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kv_cache::PagedKvCache;

use super::super::types::TransformerModel;
use crate::layer::ForwardContext;
use crate::loop_adapter::ops::{run_cross_pass_mixer, run_loop_cd_hidden, run_workspace_entry};
use crate::loop_adapter::{Qwen4LoopRuntime, ScopedLoopPass};
use crate::traits::SequenceState;

impl TransformerModel {
    /// Execute multi-pass chunked prefill over `proc_count` rows (`Prelude -> 0..T Core -> LoopCD-Hidden -> Coda`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::model) fn prefill_qwen4_looped_layers(
        &self,
        rt: &Qwen4LoopRuntime,
        tokens: &[u32],
        proc_tokens: &[u32],
        hidden: DevicePtr,
        residual: DevicePtr,
        proc_count: usize,
        seq_len_start: usize,
        layer_kv_write_start: usize,
        seq: &mut SequenceState,
        kv_cache: &mut PagedKvCache,
        ctx: &ForwardContext,
        mut ple_prefetch: Option<crate::layers::qwen4_ple::PlePrefillRead>,
        stream: u64,
    ) -> Result<Option<DevicePtr>> {
        let h = self.config.hidden_size;
        let hc = self.config.hc_count;
        let width = self.config.residual_width();
        let chunk_bytes = proc_count * width * 2;
        let ple_target = self.config.qwen4_ple_target_layer();

        for i in 0..rt.cfg.core_start {
            if Some(i) == ple_target
                && let Some(ple) = &self.qwen4_ple
            {
                crate::layers::qwen4_hyper::pending::flush(self.gpu.as_ref(), stream)?;
                let prior = &tokens[..seq_len_start.min(tokens.len())];
                let ple_batch_env = std::env::var("ATLAS_QWEN4_PLE_PREFILL_BATCH");
                if ple.prefill_batch_active(ple_batch_env.ok().as_deref()) {
                    ple.forward_prefill(
                        proc_tokens,
                        prior,
                        hidden,
                        seq.slot_idx,
                        seq_len_start == 0,
                        self.gpu.as_ref(),
                        stream,
                        ple_prefetch.take(),
                    )?;
                } else {
                    let mut step_prior = prior.to_vec();
                    let row_bytes = width * 2;
                    for (row, &tok) in proc_tokens.iter().enumerate() {
                        ple.forward_token(
                            tok,
                            &step_prior,
                            hidden.offset(row * row_bytes),
                            seq.slot_idx,
                            seq_len_start == 0 && row == 0,
                            self.gpu.as_ref(),
                            stream,
                        )?;
                        step_prior.push(tok);
                    }
                }
            }
            self.layers[i].prefill(
                hidden,
                residual,
                proc_count,
                seq.layer_states[i].as_mut(),
                kv_cache,
                seq_len_start,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                layer_kv_write_start,
                ctx,
                stream,
            )?;
            if self.dflash_capture_layers.contains(&i) {
                crate::layers::qwen4_hyper::pending::flush(self.gpu.as_ref(), stream)?;
            }
            self.try_dflash_prefill_capture_layer(seq, i, seq_len_start, proc_count, stream)?;
        }
        crate::layers::qwen4_hyper::pending::flush(self.gpu.as_ref(), stream)?;
        if rt.cfg.extra_passes() > 0 {
            self.gpu
                .copy_d2d_async(hidden, rt.scratch.anchor_4h_bf16, chunk_bytes, stream)?;
        }

        for i in rt.cfg.core_start..rt.cfg.core_end {
            self.layers[i].prefill(
                hidden,
                residual,
                proc_count,
                seq.layer_states[i].as_mut(),
                kv_cache,
                seq_len_start,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                layer_kv_write_start,
                ctx,
                stream,
            )?;
            if rt.cfg.loop_passes == 1 {
                if self.dflash_capture_layers.contains(&i) {
                    crate::layers::qwen4_hyper::pending::flush(self.gpu.as_ref(), stream)?;
                }
                self.try_dflash_prefill_capture_layer(seq, i, seq_len_start, proc_count, stream)?;
            }
        }
        crate::layers::qwen4_hyper::pending::flush(self.gpu.as_ref(), stream)?;
        if rt.cfg.extra_passes() > 0 {
            self.gpu
                .copy_d2d_async(hidden, rt.scratch.m0_4h_bf16, chunk_bytes, stream)?;
            self.gpu
                .copy_d2d_async(hidden, rt.scratch.m_prev_4h_bf16, chunk_bytes, stream)?;
            self.gpu
                .copy_d2d_async(hidden, rt.scratch.m_penult_4h_bf16, chunk_bytes, stream)?;
        }

        if rt.cfg.extra_passes() > 0 {
            let entry = rt
                .entry
                .as_ref()
                .context("missing HCWorkspaceEntry weights for loop_passes > 1")?;
            let core_len = rt.cfg.core_len();
            let mut extra_states = rt.slot_states[seq.slot_idx].lock();
            for pass in 1..rt.cfg.loop_passes {
                let _guard = ScopedLoopPass::enter(pass);
                let (gs_eff, gm_eff) = entry.effective_gates(&rt.cfg, pass);
                run_workspace_entry(
                    entry,
                    &rt.scratch,
                    rt.scratch.m_prev_4h_bf16,
                    rt.scratch.anchor_4h_bf16,
                    hidden,
                    proc_count,
                    h,
                    hc,
                    gs_eff,
                    gm_eff,
                    stream,
                )?;
                let is_final_pass = pass + 1 == rt.cfg.loop_passes;
                for core_i in 0..core_len {
                    let lid = rt.cfg.core_start + core_i;
                    crate::layers::qwen4_hyper::pending::flush(self.gpu.as_ref(), stream)?;
                    let mixer = &rt.core_mixers[core_i];
                    let (dk_eff, g_eff) = mixer.effective_gates(&rt.cfg, pass);
                    run_cross_pass_mixer(
                        mixer,
                        &rt.scratch,
                        rt.scratch.m_prev_4h_bf16,
                        hidden,
                        proc_count,
                        h,
                        hc,
                        dk_eff,
                        g_eff,
                        stream,
                    )?;
                    let st_idx = (pass - 1) * core_len + core_i;
                    let layer_ref: &dyn crate::layer::TransformerLayer =
                        if let Some(attn_clone) = rt.extra_core_attn.get(&(pass, lid)) {
                            attn_clone.as_ref()
                        } else {
                            self.layers[lid].as_ref()
                        };
                    layer_ref.prefill(
                        hidden,
                        residual,
                        proc_count,
                        extra_states[st_idx].as_mut(),
                        kv_cache,
                        seq_len_start,
                        &mut seq.block_table,
                        &mut seq.disk_block_ids,
                        &mut seq.disk_last_offloaded_per_layer,
                        layer_kv_write_start,
                        ctx,
                        stream,
                    )?;
                    if is_final_pass {
                        if self.dflash_capture_layers.contains(&lid) {
                            crate::layers::qwen4_hyper::pending::flush(self.gpu.as_ref(), stream)?;
                        }
                        self.try_dflash_prefill_capture_layer(
                            seq,
                            lid,
                            seq_len_start,
                            proc_count,
                            stream,
                        )?;
                    }
                }
                crate::layers::qwen4_hyper::pending::flush(self.gpu.as_ref(), stream)?;
                self.gpu.copy_d2d_async(
                    rt.scratch.m_prev_4h_bf16,
                    rt.scratch.m_penult_4h_bf16,
                    chunk_bytes,
                    stream,
                )?;
                self.gpu
                    .copy_d2d_async(hidden, rt.scratch.m_prev_4h_bf16, chunk_bytes, stream)?;
            }
        }

        let ref_ptr = match rt.cfg.loop_cd_ref {
            LoopCdRef::First => rt.scratch.m0_4h_bf16,
            LoopCdRef::Prev => rt.scratch.m_penult_4h_bf16,
        };
        if rt.cfg.extra_passes() > 0
            && rt.cfg.loop_cd_weight > 0.0
            && rt.cfg.loop_cd_mode == LoopCdMode::Hidden
        {
            run_loop_cd_hidden(
                hidden,
                ref_ptr,
                proc_count,
                width,
                rt.cfg.loop_cd_weight,
                rt.cfg.loop_cd_rms_match,
                stream,
            )?;
        }

        for i in rt.cfg.core_end..self.layers.len() {
            self.layers[i].prefill(
                hidden,
                residual,
                proc_count,
                seq.layer_states[i].as_mut(),
                kv_cache,
                seq_len_start,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                layer_kv_write_start,
                ctx,
                stream,
            )?;
            if self.dflash_capture_layers.contains(&i) {
                crate::layers::qwen4_hyper::pending::flush(self.gpu.as_ref(), stream)?;
            }
            self.try_dflash_prefill_capture_layer(seq, i, seq_len_start, proc_count, stream)?;
        }

        let want_logit_cd = rt.cfg.extra_passes() > 0
            && rt.cfg.loop_cd_weight > 0.0
            && rt.cfg.loop_cd_mode == LoopCdMode::Logits;
        Ok(want_logit_cd.then(|| ref_ptr.offset((proc_count - 1) * width * 2)))
    }
}
