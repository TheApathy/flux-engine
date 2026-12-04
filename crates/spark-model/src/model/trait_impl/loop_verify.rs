// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-pass speculative verify (`decode_verify_looped`) and full `SsmStatePool`
//! extra-pass checkpoint/rollback/commit synchronization (`Issue #18`).

use anyhow::{Context, Result, bail};
use spark_runtime::gpu::{DevicePtr, HostToDeviceCopy};

use super::super::block_mgmt::ensure_blocks_through_decode;
use super::super::types::TransformerModel;
use super::loop_forward::LOOP_CD_SINGLE_LOGITS_ROW;
use crate::layer::{AttnMetadataDev, ForwardContext, SsmLayerState};
use crate::layers::ops;
use crate::loop_adapter::Qwen4LoopRuntime;
use crate::traits::SequenceState;

impl TransformerModel {
    /// Multi-pass speculative verify via sequential token steps with full `SsmStatePool` snapshots.
    pub(super) fn decode_verify_looped(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<Vec<u32>> {
        let rt = self.loop_runtime.as_ref().context("missing loop_runtime")?;
        let k = tokens.len();
        if k == 0 {
            return Ok(Vec::new());
        }
        let stream = if stream == 0 {
            self.gpu.default_stream()
        } else {
            stream
        };
        // Consume any staged in-graph Gumbel/Rejection verify descriptors so the
        // scheduler reads the packed BF16 `buffers.logits()[0..k*vocab]` directly.
        *self.staged_verify_gumbel_rows.lock() = None;
        *self.in_graph_gumbel_verify_tokens.lock() = None;
        *self.staged_verify_rejection_rows.lock() = None;
        *self.in_graph_rejection_verify_words.lock() = None;

        let h_bytes = self.ssm_pool.h_bytes;
        let conv_bytes = self.ssm_pool.conv_bytes;

        self.copy_all_loop_ssm_to_ckpt(rt, seq, h_bytes, conv_bytes, stream)?;

        let vocab = self.config.vocab_size;
        let packed_logits = rt.scratch.ref_logits_bf16;
        let mut results = Vec::with_capacity(k);
        for (t, &tok) in tokens.iter().enumerate() {
            let logits_ptr = self.decode_step_for_loop_verify(tok, seq, t, stream)?;
            if t < LOOP_CD_SINGLE_LOGITS_ROW {
                self.gpu.copy_d2d_async(
                    logits_ptr,
                    packed_logits.offset(t * vocab * 2),
                    vocab * 2,
                    stream,
                )?;
            }
            let out_ptr = self.buffers.scratch().offset(t * 4);
            ops::argmax_bf16(
                self.gpu.as_ref(),
                self.argmax_kernel,
                logits_ptr,
                out_ptr,
                vocab as u32,
                stream,
            )?;
            self.snapshot_loop_ssm_inter(rt, seq, t, h_bytes, conv_bytes, stream)?;
        }
        if k <= LOOP_CD_SINGLE_LOGITS_ROW {
            self.gpu
                .copy_d2d_async(packed_logits, self.buffers.logits(), k * vocab * 2, stream)?;
        }

        let mut host_ids = vec![0u8; k * 4];
        self.gpu
            .copy_d2h_on_stream(self.buffers.scratch(), &mut host_ids, stream)?;
        for c in host_ids.chunks_exact(4) {
            results.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }

        // Restore live `h_state`/`conv_state` to pre-verify checkpoint so `num_accepted == 0`
        // leaves canonical state untouched and `commit_verify_state_looped` commits `last_inter_slot`.
        self.restore_all_loop_ssm_from_ckpt(rt, seq, h_bytes, conv_bytes, stream)?;
        Ok(results)
    }

    fn decode_step_for_loop_verify(
        &self,
        token: u32,
        seq: &mut SequenceState,
        verify_tok_idx: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        let rt = self.loop_runtime.as_ref().context("missing loop_runtime")?;
        let rotary =
            crate::model::rotary_meta::SingleRotary::new(&seq.rotary_positions, seq.seq_len)?;
        let hidden = self.buffers.hidden_states();
        let residual = self.buffers.residual();
        if self.config.pp_rank == 0 {
            self.embed(token, hidden, stream)?;
        }

        let mut kv_cache = self.kv_cache.lock();
        let bs = kv_cache.block_size();
        let blocks_needed = (seq.seq_len / bs) + 1;
        ensure_blocks_through_decode(
            seq,
            blocks_needed - 1,
            &mut kv_cache,
            self.prefix_cache.as_ref(),
            self.gpu.as_ref(),
            stream,
        )?;

        let meta_base = self
            .buffers
            .scratch()
            .offset(crate::layer::STEP_META_SCRATCH_OFFSET);
        let max_blocks = seq.block_table.len() as u32;
        let pos_bytes = rotary.position.to_le_bytes();
        let block_idx = seq
            .physical_block_for(seq.seq_len / bs)
            .unwrap_or(self.dummy_kv_block);
        let global_slot = (block_idx as i64) * (bs as i64) + ((seq.seq_len % bs) as i64);
        let slot_bytes = global_slot.to_le_bytes();
        let actual_seq_len = (seq.seq_len + 1) as i32;
        let seq_len_bytes = actual_seq_len.to_le_bytes();
        let bt_i32: Vec<i32> = seq.block_table.iter().map(|&b| b as i32).collect();
        // SAFETY: `bt_i32` is a live initialized `Vec<i32>` whose byte length matches
        // `size_of_val(bt_i32.as_slice())`; `u8` has alignment 1 and `bt_bytes` is only
        // borrowed across `copy_h2d_group_fast`.
        let bt_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                bt_i32.as_ptr().cast::<u8>(),
                std::mem::size_of_val(bt_i32.as_slice()),
            )
        };
        let copies = [
            HostToDeviceCopy::new(&pos_bytes, meta_base),
            HostToDeviceCopy::new(&slot_bytes, meta_base.offset(8)),
            HostToDeviceCopy::new(&seq_len_bytes, meta_base.offset(16)),
            HostToDeviceCopy::new(bt_bytes, meta_base.offset(256)),
        ];
        self.copy_h2d_group_fast(&copies, stream)?;
        let (positions_h, positions_w) =
            rotary.upload_axes(self.gpu.as_ref(), meta_base, stream)?;
        let attn_metadata = AttnMetadataDev {
            qwen4_qsa_required: seq.qwen4_qsa_required,
            positions: meta_base,
            positions_h,
            positions_w,
            slot: meta_base.offset(8),
            seq_len: meta_base.offset(16),
            block_table: meta_base.offset(256),
            max_blocks_per_seq: max_blocks,
            num_seqs: 1,
        };
        let ctx = ForwardContext {
            buffers: &self.buffers,
            gpu: self.gpu.as_ref(),
            config: &self.config,
            attn_metadata: Some(attn_metadata),
            profile: self.profile,
            comm: self.comm_ref(),
            graph_capture: false,
            ddtree_parent_ids_dev: None,
            tree_aware_attn: None,
            ssm_multi_seq_ptr_table_override: None,
            self_spec_sparse_draft: None,
            ffn_defer: None,
        };

        let ref_4h = self.decode_qwen4_looped_layers(
            rt,
            token,
            hidden,
            residual,
            seq,
            &mut kv_cache,
            &ctx,
            verify_tok_idx,
            stream,
        )?;
        drop(kv_cache);

        let normed = self.buffers.norm_output();
        let final_in = self
            .qwen4_final_hidden(hidden, residual, stream)?
            .unwrap_or(hidden);
        self.final_norm_rows(final_in, normed, 1, stream)?;
        self.lm_head(normed, stream)?;
        self.apply_loop_cd_logits_single(ref_4h, residual, stream)?;
        seq.tokens.push(token);
        seq.seq_len += 1;
        Ok(self.decode_logits_ptr())
    }

    pub(in crate::model) fn commit_verify_state_looped(
        &self,
        seq: &mut SequenceState,
        num_accepted: usize,
        k: usize,
        last_inter_slot: usize,
    ) -> Result<()> {
        let rt = self.loop_runtime.as_ref().context("missing loop_runtime")?;
        self.check_qsa_journal_commit(seq)?;
        let stream = self.secondary_stream;
        if num_accepted == 0 {
            self.clear_live_state_clean(seq.slot_idx);
            if let Some(ple) = &self.qwen4_ple {
                ple.rollback_and_checkpoint(seq.slot_idx, 0, self.gpu.as_ref(), stream)?;
            }
            self.gpu.record_event(self.secondary_event, stream)?;
            self.dflash_flat_tree_route
                .store(false, std::sync::atomic::Ordering::Release);
            self.commit_qwen4_qsa_k5_only_dispatch(0, k)?;
            return Ok(());
        }
        if last_inter_slot >= self.ssm_pool.num_intermediates {
            bail!("commit_verify_state_looped: last_inter_slot={last_inter_slot} out of bounds");
        }
        let h_bytes = self.ssm_pool.h_bytes;
        let conv_bytes = self.ssm_pool.conv_bytes;
        for st in &mut seq.layer_states {
            if let Some(ssm) = st.as_any_mut().downcast_mut::<SsmLayerState>() {
                let h_inter = ssm.h_state_intermediates[last_inter_slot];
                let c_inter = ssm.conv_state_intermediates[last_inter_slot];
                self.gpu
                    .copy_d2d_async(h_inter, ssm.h_state, h_bytes, stream)?;
                self.gpu
                    .copy_d2d_async(c_inter, ssm.conv_state, conv_bytes, stream)?;
                if let Some(hc) = ssm.h_state_checkpoint {
                    self.gpu.copy_d2d_async(h_inter, hc, h_bytes, stream)?;
                }
                if let Some(cc) = ssm.conv_state_checkpoint {
                    self.gpu.copy_d2d_async(c_inter, cc, conv_bytes, stream)?;
                }
            }
        }
        let mut extra = rt.slot_states[seq.slot_idx].lock();
        for st in extra.iter_mut() {
            if let Some(ssm) = st.as_any_mut().downcast_mut::<SsmLayerState>() {
                let h_inter = ssm.h_state_intermediates[last_inter_slot];
                let c_inter = ssm.conv_state_intermediates[last_inter_slot];
                self.gpu
                    .copy_d2d_async(h_inter, ssm.h_state, h_bytes, stream)?;
                self.gpu
                    .copy_d2d_async(c_inter, ssm.conv_state, conv_bytes, stream)?;
                if let Some(hc) = ssm.h_state_checkpoint {
                    self.gpu.copy_d2d_async(h_inter, hc, h_bytes, stream)?;
                }
                if let Some(cc) = ssm.conv_state_checkpoint {
                    self.gpu.copy_d2d_async(c_inter, cc, conv_bytes, stream)?;
                }
            }
        }
        drop(extra);
        self.clear_h_ckpt_stale(seq.slot_idx);
        self.clear_conv_ckpt_stale(seq.slot_idx);
        self.mark_live_state_clean(seq.slot_idx);
        super::verify_qwen4_batched::reset_dedup_slot(seq.slot_idx);
        if let Some(ple) = &self.qwen4_ple {
            ple.rollback_and_checkpoint(seq.slot_idx, num_accepted, self.gpu.as_ref(), stream)?;
        }
        self.gpu.record_event(self.secondary_event, stream)?;
        self.dflash_flat_tree_route
            .store(false, std::sync::atomic::Ordering::Release);
        self.commit_qwen4_qsa_k5_only_dispatch(num_accepted, k)?;
        Ok(())
    }

    pub(in crate::model) fn checkpoint_extra_loop_ssm_states(
        &self,
        slot_idx: usize,
        stream: u64,
    ) -> Result<()> {
        let Some(ref rt) = self.loop_runtime else {
            return Ok(());
        };
        let h_bytes = self.ssm_pool.h_bytes;
        let conv_bytes = self.ssm_pool.conv_bytes;
        let mut extra = rt.slot_states[slot_idx].lock();
        for st in extra.iter_mut() {
            if let Some(ssm) = st.as_any_mut().downcast_mut::<SsmLayerState>() {
                if let Some(hc) = ssm.h_state_checkpoint {
                    self.gpu.copy_d2d_async(ssm.h_state, hc, h_bytes, stream)?;
                }
                if let Some(cc) = ssm.conv_state_checkpoint {
                    self.gpu
                        .copy_d2d_async(ssm.conv_state, cc, conv_bytes, stream)?;
                }
            }
        }
        Ok(())
    }

    pub(in crate::model) fn rollback_and_checkpoint_extra_loop_ssm_states(
        &self,
        slot_idx: usize,
        num_accepted: usize,
        stream: u64,
    ) -> Result<()> {
        let Some(ref rt) = self.loop_runtime else {
            return Ok(());
        };
        let h_bytes = self.ssm_pool.h_bytes;
        let conv_bytes = self.ssm_pool.conv_bytes;
        let mut extra = rt.slot_states[slot_idx].lock();
        for st in extra.iter_mut() {
            if let Some(ssm) = st.as_any_mut().downcast_mut::<SsmLayerState>() {
                if num_accepted == 0 {
                    if let Some(hc) = ssm.h_state_checkpoint {
                        self.gpu.copy_d2d_async(hc, ssm.h_state, h_bytes, stream)?;
                    }
                    if let Some(cc) = ssm.conv_state_checkpoint {
                        self.gpu
                            .copy_d2d_async(cc, ssm.conv_state, conv_bytes, stream)?;
                    }
                } else {
                    let inter_idx = num_accepted - 1;
                    self.gpu.copy_d2d_async(
                        ssm.h_state_intermediates[inter_idx],
                        ssm.h_state,
                        h_bytes,
                        stream,
                    )?;
                    self.gpu.copy_d2d_async(
                        ssm.conv_state_intermediates[inter_idx],
                        ssm.conv_state,
                        conv_bytes,
                        stream,
                    )?;
                }
                if let Some(hc) = ssm.h_state_checkpoint {
                    self.gpu.copy_d2d_async(ssm.h_state, hc, h_bytes, stream)?;
                }
                if let Some(cc) = ssm.conv_state_checkpoint {
                    self.gpu
                        .copy_d2d_async(ssm.conv_state, cc, conv_bytes, stream)?;
                }
            }
        }
        Ok(())
    }

    pub(in crate::model) fn restore_extra_loop_ssm_states(
        &self,
        slot_idx: usize,
        stream: u64,
    ) -> Result<()> {
        let Some(ref rt) = self.loop_runtime else {
            return Ok(());
        };
        let h_bytes = self.ssm_pool.h_bytes;
        let conv_bytes = self.ssm_pool.conv_bytes;
        let mut extra = rt.slot_states[slot_idx].lock();
        for st in extra.iter_mut() {
            if let Some(ssm) = st.as_any_mut().downcast_mut::<SsmLayerState>() {
                if let Some(hc) = ssm.h_state_checkpoint {
                    self.gpu.copy_d2d_async(hc, ssm.h_state, h_bytes, stream)?;
                }
                if let Some(cc) = ssm.conv_state_checkpoint {
                    self.gpu
                        .copy_d2d_async(cc, ssm.conv_state, conv_bytes, stream)?;
                }
            }
        }
        Ok(())
    }

    fn copy_all_loop_ssm_to_ckpt(
        &self,
        rt: &Qwen4LoopRuntime,
        seq: &mut SequenceState,
        h_bytes: usize,
        conv_bytes: usize,
        stream: u64,
    ) -> Result<()> {
        for st in &mut seq.layer_states {
            if let Some(ssm) = st.as_any_mut().downcast_mut::<SsmLayerState>() {
                if let Some(hc) = ssm.h_state_checkpoint {
                    self.gpu.copy_d2d_async(ssm.h_state, hc, h_bytes, stream)?;
                }
                if let Some(cc) = ssm.conv_state_checkpoint {
                    self.gpu
                        .copy_d2d_async(ssm.conv_state, cc, conv_bytes, stream)?;
                }
            }
        }
        let _ = rt;
        self.checkpoint_extra_loop_ssm_states(seq.slot_idx, stream)
    }

    fn restore_all_loop_ssm_from_ckpt(
        &self,
        rt: &Qwen4LoopRuntime,
        seq: &mut SequenceState,
        h_bytes: usize,
        conv_bytes: usize,
        stream: u64,
    ) -> Result<()> {
        for st in &mut seq.layer_states {
            if let Some(ssm) = st.as_any_mut().downcast_mut::<SsmLayerState>() {
                if let Some(hc) = ssm.h_state_checkpoint {
                    self.gpu.copy_d2d_async(hc, ssm.h_state, h_bytes, stream)?;
                }
                if let Some(cc) = ssm.conv_state_checkpoint {
                    self.gpu
                        .copy_d2d_async(cc, ssm.conv_state, conv_bytes, stream)?;
                }
            }
        }
        let _ = rt;
        self.restore_extra_loop_ssm_states(seq.slot_idx, stream)
    }

    fn snapshot_loop_ssm_inter(
        &self,
        rt: &Qwen4LoopRuntime,
        seq: &mut SequenceState,
        inter_slot: usize,
        h_bytes: usize,
        conv_bytes: usize,
        stream: u64,
    ) -> Result<()> {
        for st in &mut seq.layer_states {
            if let Some(ssm) = st.as_any_mut().downcast_mut::<SsmLayerState>()
                && inter_slot < ssm.h_state_intermediates.len()
            {
                self.gpu.copy_d2d_async(
                    ssm.h_state,
                    ssm.h_state_intermediates[inter_slot],
                    h_bytes,
                    stream,
                )?;
                self.gpu.copy_d2d_async(
                    ssm.conv_state,
                    ssm.conv_state_intermediates[inter_slot],
                    conv_bytes,
                    stream,
                )?;
            }
        }
        let mut extra = rt.slot_states[seq.slot_idx].lock();
        for st in extra.iter_mut() {
            if let Some(ssm) = st.as_any_mut().downcast_mut::<SsmLayerState>()
                && inter_slot < ssm.h_state_intermediates.len()
            {
                self.gpu.copy_d2d_async(
                    ssm.h_state,
                    ssm.h_state_intermediates[inter_slot],
                    h_bytes,
                    stream,
                )?;
                self.gpu.copy_d2d_async(
                    ssm.conv_state,
                    ssm.conv_state_intermediates[inter_slot],
                    conv_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}
