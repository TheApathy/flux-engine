// SPDX-License-Identifier: AGPL-3.0-only

//! Eager multi-pass decode orchestration for `Looped-Qwen3.8-Flash-Next` (`ckpt_final` v3)
//! and `LoopCD` (`Issue #18`).

use anyhow::{Context, Result};
use atlas_core::config::{LayerType, LoopCdMode, LoopCdRef};
use parking_lot::Mutex;
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kv_cache::PagedKvCache;

use super::super::types::TransformerModel;
use crate::layer::{EmptyLayerState, ForwardContext, LayerState, SsmLayerState};
use crate::loop_adapter::ops::{
    run_cross_pass_mixer, run_dflash_bridge, run_loop_cd_hidden, run_loop_cd_logits,
    run_workspace_entry,
};
use crate::loop_adapter::{Qwen4LoopRuntime, ScopedLoopPass};
use crate::traits::SequenceState;

/// Dedicated single-row slot at the end of `LoopScratch::ref_logits_bf16` (`[33, vocab]`),
/// disjoint from verify rows `0..32`.
pub(super) const LOOP_CD_SINGLE_LOGITS_ROW: usize = 32;

impl TransformerModel {
    /// Build and install [`Qwen4LoopRuntime`] from `self.config.loop_config` if configured.
    pub(crate) fn build_and_install_loop_runtime(
        &mut self,
        max_batch_tokens: usize,
        max_batch_size: usize,
        has_mtp: bool,
    ) -> Result<()> {
        let gpu = self.gpu.clone();
        if let Some(rt) = crate::loop_adapter::loader::build_loop_runtime(
            &self.config,
            &mut self.layers,
            max_batch_tokens,
            gpu.as_ref(),
        )? {
            self.install_loop_runtime(rt, max_batch_size, has_mtp)?;
        }
        Ok(())
    }

    /// Install a constructed [`Qwen4LoopRuntime`] and bind per-slot extra-pass `SsmLayerState`s
    /// to dedicated `self.ssm_pool` indices `base_num_ssm_layers() .. num_ssm_layers()`.
    pub(crate) fn install_loop_runtime(
        &mut self,
        mut rt: Qwen4LoopRuntime,
        max_batch_size: usize,
        has_mtp: bool,
    ) -> Result<()> {
        let extra = rt.cfg.extra_passes();
        let core_len = rt.cfg.core_len();
        let base_ssm = self.config.base_num_ssm_layers();
        let core_ssm = (rt.cfg.core_start..rt.cfg.core_end)
            .filter(|&i| self.config.layer_type(i) == LayerType::LinearAttention)
            .count();
        let mut slot_states = Vec::with_capacity(max_batch_size.max(1));
        for slot in 0..max_batch_size.max(1) {
            let mut states: Vec<Box<dyn LayerState>> = Vec::with_capacity(extra * core_len);
            for pass in 1..rt.cfg.loop_passes {
                let mut local_ssm = 0usize;
                for core_i in 0..core_len {
                    let lid = rt.cfg.core_start + core_i;
                    if self.config.layer_type(lid) == LayerType::LinearAttention {
                        let ssm_idx = base_ssm + (pass - 1) * core_ssm + local_ssm;
                        let mut st = SsmLayerState {
                            h_state: self.ssm_pool.h_state(ssm_idx, slot),
                            conv_state: self.ssm_pool.conv_state(ssm_idx, slot),
                            h_state_checkpoint: None,
                            conv_state_checkpoint: None,
                            h_state_intermediates: Vec::new(),
                            conv_state_intermediates: Vec::new(),
                            wy17_kv_retain: None,
                            wy17_gate_retain: None,
                            h_is_f16: false,
                        };
                        if has_mtp {
                            st.h_state_checkpoint = self.ssm_pool.h_checkpoint_opt(ssm_idx, slot);
                            st.conv_state_checkpoint =
                                Some(self.ssm_pool.conv_checkpoint(ssm_idx, slot));
                            for t in 0..self.ssm_pool.num_intermediates {
                                st.h_state_intermediates
                                    .push(self.ssm_pool.h_intermediate(ssm_idx, slot, t));
                                st.conv_state_intermediates
                                    .push(self.ssm_pool.conv_intermediate(ssm_idx, slot, t));
                            }
                        }
                        states.push(Box::new(st));
                        local_ssm += 1;
                    } else {
                        states.push(Box::new(EmptyLayerState));
                    }
                }
            }
            slot_states.push(Mutex::new(states));
        }
        rt.slot_states = slot_states;
        self.loop_runtime = Some(rt);
        Ok(())
    }

    /// Apply `dflash_bridges.layer_{layer_idx}` in-place on `tap_bf16 [rows, hidden_size]` if configured.
    #[inline]
    pub(in crate::model) fn apply_dflash_bridge_if_any(
        &self,
        layer_idx: usize,
        tap_bf16: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        let Some(ref rt) = self.loop_runtime else {
            return Ok(());
        };
        if let Some(bridge) = rt.dflash_bridges.get(&layer_idx) {
            run_dflash_bridge(
                bridge,
                &rt.scratch,
                tap_bf16,
                rows,
                self.config.hidden_size,
                stream,
            )?;
        }
        Ok(())
    }

    /// Execute prelude -> `0..T` core passes (`HCWorkspaceEntry` + `HCCrossPassMixer`) ->
    /// `LoopCD-Hidden` -> coda for single-token decode (or verify token `dflash_tok_idx`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_qwen4_looped_layers(
        &self,
        rt: &Qwen4LoopRuntime,
        token: u32,
        hidden: DevicePtr,
        residual: DevicePtr,
        seq: &mut SequenceState,
        kv_cache: &mut PagedKvCache,
        ctx: &ForwardContext,
        dflash_tok_idx: usize,
        stream: u64,
    ) -> Result<Option<DevicePtr>> {
        let h = self.config.hidden_size;
        let hc = self.config.hc_count;
        let row_bytes = self.config.residual_width() * 2;
        let ple_target = self.config.qwen4_ple_target_layer();

        for i in 0..rt.cfg.core_start {
            if Some(i) == ple_target
                && let Some(ple) = &self.qwen4_ple
            {
                ple.forward_token(
                    token,
                    &seq.tokens,
                    hidden,
                    seq.slot_idx,
                    seq.seq_len == 0,
                    self.gpu.as_ref(),
                    stream,
                )?;
            }
            self.layers[i].decode(
                hidden,
                residual,
                seq.layer_states[i].as_mut(),
                kv_cache,
                seq.seq_len,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                ctx,
                stream,
            )?;
            self.try_dflash_capture(i, dflash_tok_idx, stream)?;
        }
        if rt.cfg.extra_passes() > 0 {
            self.gpu
                .copy_d2d_async(hidden, rt.scratch.anchor_4h_bf16, row_bytes, stream)?;
        }

        for i in rt.cfg.core_start..rt.cfg.core_end {
            self.layers[i].decode(
                hidden,
                residual,
                seq.layer_states[i].as_mut(),
                kv_cache,
                seq.seq_len,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                ctx,
                stream,
            )?;
            if rt.cfg.loop_passes == 1 {
                self.try_dflash_capture(i, dflash_tok_idx, stream)?;
            }
        }
        if rt.cfg.extra_passes() > 0 {
            self.gpu
                .copy_d2d_async(hidden, rt.scratch.m0_4h_bf16, row_bytes, stream)?;
            self.gpu
                .copy_d2d_async(hidden, rt.scratch.m_prev_4h_bf16, row_bytes, stream)?;
            self.gpu
                .copy_d2d_async(hidden, rt.scratch.m_penult_4h_bf16, row_bytes, stream)?;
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
                    1,
                    h,
                    hc,
                    gs_eff,
                    gm_eff,
                    stream,
                )?;
                let is_final_pass = pass + 1 == rt.cfg.loop_passes;
                for core_i in 0..core_len {
                    let lid = rt.cfg.core_start + core_i;
                    let mixer = &rt.core_mixers[core_i];
                    let (dk_eff, g_eff) = mixer.effective_gates(&rt.cfg, pass);
                    run_cross_pass_mixer(
                        mixer,
                        &rt.scratch,
                        rt.scratch.m_prev_4h_bf16,
                        hidden,
                        1,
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
                    layer_ref.decode(
                        hidden,
                        residual,
                        extra_states[st_idx].as_mut(),
                        kv_cache,
                        seq.seq_len,
                        &mut seq.block_table,
                        &mut seq.disk_block_ids,
                        &mut seq.disk_last_offloaded_per_layer,
                        ctx,
                        stream,
                    )?;
                    if is_final_pass {
                        self.try_dflash_capture(lid, dflash_tok_idx, stream)?;
                    }
                }
                self.gpu.copy_d2d_async(
                    rt.scratch.m_prev_4h_bf16,
                    rt.scratch.m_penult_4h_bf16,
                    row_bytes,
                    stream,
                )?;
                self.gpu
                    .copy_d2d_async(hidden, rt.scratch.m_prev_4h_bf16, row_bytes, stream)?;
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
                1,
                self.config.residual_width(),
                rt.cfg.loop_cd_weight,
                rt.cfg.loop_cd_rms_match,
                stream,
            )?;
        }

        for i in rt.cfg.core_end..self.layers.len() {
            self.layers[i].decode(
                hidden,
                residual,
                seq.layer_states[i].as_mut(),
                kv_cache,
                seq.seq_len,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                ctx,
                stream,
            )?;
            self.try_dflash_capture(i, dflash_tok_idx, stream)?;
        }

        let want_logit_cd = rt.cfg.extra_passes() > 0
            && rt.cfg.loop_cd_weight > 0.0
            && rt.cfg.loop_cd_mode == LoopCdMode::Logits;
        Ok(want_logit_cd.then_some(ref_ptr))
    }

    /// Apply optional `LoopCD` logit contrast against `ref_core_4h` (`[1, 4*H]`) on single-row logits.
    pub(in crate::model) fn apply_loop_cd_logits_single(
        &self,
        ref_core_4h: Option<DevicePtr>,
        residual_scratch: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let (Some(rt), Some(ref_4h)) = (&self.loop_runtime, ref_core_4h) else {
            return Ok(());
        };
        if rt.cfg.loop_cd_weight <= 0.0 || self.use_fp32_logits {
            return Ok(());
        }
        let vocab = self.config.vocab_size;
        let saved_t = rt
            .scratch
            .ref_logits_bf16
            .offset(LOOP_CD_SINGLE_LOGITS_ROW * vocab * 2);
        self.gpu
            .copy_d2d_async(self.buffers.logits(), saved_t, vocab * 2, stream)?;
        let normed = self.buffers.norm_output();
        let ref_in = self
            .qwen4_final_hidden(ref_4h, residual_scratch, stream)?
            .unwrap_or(ref_4h);
        self.final_norm_rows(ref_in, normed, 1, stream)?;
        self.lm_head(normed, stream)?;
        run_loop_cd_logits(
            saved_t,
            self.buffers.logits(),
            vocab,
            rt.cfg.loop_cd_weight,
            stream,
        )?;
        self.gpu
            .copy_d2d_async(saved_t, self.buffers.logits(), vocab * 2, stream)?;
        Ok(())
    }
}
