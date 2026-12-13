// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code)]

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, bail};
use atlas_core::config::{LayerType, ModelConfig};
use spark_runtime::buffers::BufferArena;
use spark_runtime::gpu::{DevicePtr, GpuBackend, GraphHandle, HostToDeviceCopy, KernelHandle};
use spark_runtime::kv_cache::PagedKvCache;

use super::block_mgmt::{
    apply_evicted_blocks, ensure_blocks_through_decode, ensure_blocks_through_prefill,
    extract_layer_refs, reuse_prefix_match_disk_ids,
};
use super::ssm_pool::SsmStatePool;
use super::ssm_snapshot::SsmSnapshotPool;
use super::types::{PinnedMetaStaging, TransformerModel};
use crate::layer::{
    AttnMetadataDev, ForwardContext, GdnPrefillBuffers, LayerState, SsmLayerState, TransformerLayer,
};
use crate::layers::ops;
use crate::speculative::DraftProposer;
use crate::traits::{ChunkedPrefillPageMetadata, Model, SequenceState};
use crate::weight_map::{DenseWeight, MtpWeights, QuantizedWeight};

impl TransformerModel {
    /// Upload batch metadata with fixed stride for CUDA graph compatibility.
    ///
    /// Uses `self.max_blocks_per_seq` as a constant block_table stride (captured
    /// in the graph). Pads to `padded_n` with dummy entries for unused slots.
    pub(super) fn upload_batch_metadata_fixed(
        &self,
        seqs: &[&mut SequenceState],
        padded_n: usize,
        kv_cache: &mut PagedKvCache,
        stream: u64,
    ) -> Result<AttnMetadataDev> {
        let layout = self.buffers.decode_meta();
        anyhow::ensure!(
            padded_n <= layout.rows(),
            "upload_batch_metadata_fixed: padded_n={padded_n} exceeds the {}-row decode metadata layout",
            layout.rows()
        );
        let n = seqs.len();
        let block_size = kv_cache.block_size();
        let max_blocks = self.max_blocks_per_seq;

        let rotary_rows: Vec<_> = seqs
            .iter()
            .map(|seq| (&seq.rotary_positions, seq.seq_len))
            .collect();
        let rotary = crate::model::rotary_meta::BatchRotary::new(&rotary_rows, padded_n)?;
        let positions = &rotary.positions;
        let mut slots = Vec::with_capacity(padded_n);
        let mut seq_lens_host = Vec::with_capacity(padded_n);
        // Default-fill with `dummy_kv_block` so any kernel out-of-bounds read
        // lands on the always-zeroed dummy block instead of physical block 0
        // (which is dummy_kv_block, also zero — but the explicit sentinel
        // mirrors vLLM's pad_slot_id pattern (PR #6214 / #32118) and makes
        // the intent obvious to future readers).
        let mut block_table_flat: Vec<i32> =
            vec![self.dummy_kv_block as i32; padded_n * max_blocks as usize];

        // Active sequences
        for (i, seq) in seqs.iter().enumerate() {
            let pos = seq.seq_len;

            let block_idx = pos / block_size;
            let block_offset = pos % block_size;
            let physical_block = seq
                .physical_block_for(block_idx)
                .unwrap_or(self.dummy_kv_block);
            let slot = (physical_block as i64) * (block_size as i64) + (block_offset as i64);
            slots.push(slot);

            seq_lens_host.push((seq.seq_len + 1) as i32);

            // CONCURRENT-DECODE INVARIANT: a real seq's block_table must cover
            // its (seq_len + 1) tokens. If shorter, paged attention OOB-reads
            // dummy_kv_block (now safe via sentinel above) but SSM state has
            // already been advanced — corruption follows. Catch in dev builds.
            debug_assert!(
                seq.block_table.len() > (seq.seq_len / block_size),
                "seq slot={} seq_len={} block_table.len={} (need >= {})",
                seq.slot_idx,
                seq.seq_len,
                seq.block_table.len(),
                (seq.seq_len / block_size) + 1,
            );

            for (j, &block) in seq.block_table.iter().take(max_blocks as usize).enumerate() {
                block_table_flat[i * max_blocks as usize + j] = block as i32;
            }
        }

        // Padding slots: write to dummy KV block, seq_len=1 (position 0)
        let dummy_slot = (self.dummy_kv_block as i64) * (block_size as i64);
        for i in n..padded_n {
            slots.push(dummy_slot);
            seq_lens_host.push(1);
            block_table_flat[i * max_blocks as usize] = self.dummy_kv_block as i32;
        }

        let meta_base = self
            .buffers
            .scratch()
            .offset(crate::layer::STEP_META_SCRATCH_OFFSET);
        let pos_bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
        let slot_bytes: Vec<u8> = slots.iter().flat_map(|s| s.to_le_bytes()).collect();
        let sl_bytes: Vec<u8> = seq_lens_host.iter().flat_map(|s| s.to_le_bytes()).collect();
        let bt_bytes: Vec<u8> = block_table_flat
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();

        let copies = [
            HostToDeviceCopy::new(&pos_bytes, meta_base.offset(layout.positions_off())),
            HostToDeviceCopy::new(&slot_bytes, meta_base.offset(layout.slots_off())),
            HostToDeviceCopy::new(&sl_bytes, meta_base.offset(layout.seq_lens_off())),
            HostToDeviceCopy::new(&bt_bytes, meta_base.offset(layout.block_table_off())),
        ];
        self.copy_h2d_group_fast(&copies, stream)?;

        let (positions_h, positions_w) =
            rotary.upload_axes(self.gpu.as_ref(), meta_base, stream)?;
        Ok(AttnMetadataDev {
            qwen4_qsa_required: seqs.iter().any(|seq| seq.qwen4_qsa_required),
            positions: meta_base,
            positions_h,
            positions_w,
            slot: meta_base.offset(layout.slots_off()),
            seq_len: meta_base.offset(layout.seq_lens_off()),
            block_table: meta_base.offset(layout.block_table_off()),
            max_blocks_per_seq: max_blocks,
            num_seqs: padded_n as u32,
        })
    }

    /// Upload batch metadata to a caller-specified device address.
    ///
    /// Same derived layout as `upload_batch_metadata_fixed`, but writes to
    /// `meta_base` instead of the hardcoded `scratch+32768`. Used by the
    /// fused `mixed_forward` to place decode metadata at a non-conflicting
    /// offset within the scratch buffer.
    pub(super) fn upload_batch_metadata_at(
        &self,
        seqs: &[&mut SequenceState],
        padded_n: usize,
        kv_cache: &mut PagedKvCache,
        meta_base: DevicePtr,
        stream: u64,
    ) -> Result<AttnMetadataDev> {
        let layout = self.buffers.decode_meta();
        anyhow::ensure!(
            padded_n <= layout.rows(),
            "upload_batch_metadata_at: padded_n={padded_n} exceeds the {}-row decode metadata layout",
            layout.rows()
        );
        let n = seqs.len();
        let block_size = kv_cache.block_size();
        let max_blocks = self.max_blocks_per_seq;

        let rotary_rows: Vec<_> = seqs
            .iter()
            .map(|seq| (&seq.rotary_positions, seq.seq_len))
            .collect();
        let rotary = crate::model::rotary_meta::BatchRotary::new(&rotary_rows, padded_n)?;
        let positions = &rotary.positions;
        let mut slots = Vec::with_capacity(padded_n);
        let mut seq_lens_host = Vec::with_capacity(padded_n);
        // Sentinel default: see upload_batch_metadata_fixed for rationale.
        let mut block_table_flat: Vec<i32> =
            vec![self.dummy_kv_block as i32; padded_n * max_blocks as usize];

        for seq in seqs.iter() {
            let pos = seq.seq_len;

            let block_idx = pos / block_size;
            let block_offset = pos % block_size;
            let physical_block = seq
                .physical_block_for(block_idx)
                .unwrap_or(self.dummy_kv_block);
            let slot = (physical_block as i64) * (block_size as i64) + (block_offset as i64);
            slots.push(slot);

            seq_lens_host.push((seq.seq_len + 1) as i32);
        }

        for (i, seq) in seqs.iter().enumerate() {
            for (j, &block) in seq.block_table.iter().take(max_blocks as usize).enumerate() {
                block_table_flat[i * max_blocks as usize + j] = block as i32;
            }
        }

        // Padding slots
        let dummy_slot = (self.dummy_kv_block as i64) * (block_size as i64);
        for i in n..padded_n {
            slots.push(dummy_slot);
            seq_lens_host.push(1);
            block_table_flat[i * max_blocks as usize] = self.dummy_kv_block as i32;
        }

        let pos_bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
        let slot_bytes: Vec<u8> = slots.iter().flat_map(|s| s.to_le_bytes()).collect();
        let sl_bytes: Vec<u8> = seq_lens_host.iter().flat_map(|s| s.to_le_bytes()).collect();
        let bt_bytes: Vec<u8> = block_table_flat
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();

        let copies = [
            HostToDeviceCopy::new(&pos_bytes, meta_base.offset(layout.positions_off())),
            HostToDeviceCopy::new(&slot_bytes, meta_base.offset(layout.slots_off())),
            HostToDeviceCopy::new(&sl_bytes, meta_base.offset(layout.seq_lens_off())),
            HostToDeviceCopy::new(&bt_bytes, meta_base.offset(layout.block_table_off())),
        ];
        self.copy_h2d_group_fast(&copies, stream)?;

        let (positions_h, positions_w) =
            rotary.upload_axes(self.gpu.as_ref(), meta_base, stream)?;
        Ok(AttnMetadataDev {
            qwen4_qsa_required: seqs.iter().any(|seq| seq.qwen4_qsa_required),
            positions: meta_base,
            positions_h,
            positions_w,
            slot: meta_base.offset(layout.slots_off()),
            seq_len: meta_base.offset(layout.seq_lens_off()),
            block_table: meta_base.offset(layout.block_table_off()),
            max_blocks_per_seq: max_blocks,
            num_seqs: padded_n as u32,
        })
    }

    /// Read back first `n` BF16 values from device and return as f32 + L2 norm.
    pub(super) fn readback_bf16(&self, ptr: DevicePtr, n: usize) -> Result<(Vec<f32>, f32)> {
        let bytes = n * 2;
        let mut buf = vec![0u8; bytes];
        self.gpu.copy_d2h(ptr, &mut buf)?;
        let vals: Vec<f32> = buf
            .chunks_exact(2)
            .map(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                f32::from_bits((bits as u32) << 16)
            })
            .collect();
        let norm = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
        Ok((vals, norm))
    }

    /// Read FP32 values from GPU memory (for FP32 residual stream diagnostics).
    pub(super) fn readback_f32(&self, ptr: DevicePtr, n: usize) -> Result<(Vec<f32>, f32)> {
        let bytes = n * 4;
        let mut buf = vec![0u8; bytes];
        self.gpu.copy_d2h(ptr, &mut buf)?;
        let vals: Vec<f32> = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let norm = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
        Ok((vals, norm))
    }

    /// Profile mode: run each layer with sync+timing, no CUDA graph.
    pub(super) fn decode_profiled(
        &self,
        token: u32,
        hidden: DevicePtr,
        residual: DevicePtr,
        seq: &mut SequenceState,
        kv_cache: &mut PagedKvCache,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<DevicePtr> {
        use std::time::Instant;

        let num_attn = self.config.num_attention_layers();
        let mut attn_us = 0u64;
        let mut ssm_us = 0u64;
        // Detailed per-operation profiling:
        // - First 2 decode tokens: always (for diagnostics)
        // - MLA models: always (per-op GPU sync prevents buffer aliasing corruption
        //   in the absorbed attention path — Q_absorbed, Q_rope, V_extracted share buffers)
        let is_mla = ctx.config.kv_lora_rank > 0;
        let detail = is_mla || seq.seq_len < seq.prompt_len + 2;
        let inner_ctx = if detail {
            ctx
        } else {
            // Suppress per-op profiling by creating a non-profile context
            &ForwardContext {
                buffers: ctx.buffers,
                gpu: ctx.gpu,
                config: ctx.config,
                attn_metadata: ctx.attn_metadata,
                profile: false,
                comm: ctx.comm,
                graph_capture: ctx.graph_capture,
                ddtree_parent_ids_dev: None,
                tree_aware_attn: None,
                ssm_multi_seq_ptr_table_override: None,
                self_spec_sparse_draft: None,
                ffn_defer: None,
            }
        };

        // Diagnostic: dump hidden state for first 2 decode tokens after prefill
        let diag = seq.seq_len < seq.prompt_len + 2;
        let hidden_is_fp32 = self.config.use_fp32_residual();
        let hidden_dtype_label = if hidden_is_fp32 { "FP32" } else { "BF16" };
        if diag {
            self.gpu.synchronize(stream)?;
            let (vals, norm) = if hidden_is_fp32 {
                self.readback_f32(hidden, 8)?
            } else {
                self.readback_bf16(hidden, 8)?
            };
            tracing::info!(
                "DIAG tok={} after_embed ({hidden_dtype_label}): norm={:.4} vals={:.4?}",
                seq.seq_len,
                norm,
                &vals[..vals.len().min(4)]
            );
        }

        for (i, layer) in self.layers.iter().enumerate() {
            if self.should_skip_layer(i) {
                continue;
            }
            let t0 = Instant::now();
            layer.decode(
                hidden,
                residual,
                seq.layer_states[i].as_mut(),
                kv_cache,
                seq.seq_len,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                inner_ctx,
                stream,
            )?;
            self.gpu.synchronize(stream)?;
            let elapsed = t0.elapsed().as_micros() as u64;
            if self.config.layer_type(i) == atlas_core::config::LayerType::FullAttention {
                attn_us += elapsed;
            } else {
                ssm_us += elapsed;
            }

            // Diagnostic: after each layer for first 2 decode tokens
            if diag {
                let (vals, norm) = if hidden_is_fp32 {
                    self.readback_f32(hidden, 8)?
                } else {
                    self.readback_bf16(hidden, 8)?
                };
                let lt = self.config.layer_type(i);
                tracing::info!(
                    "DIAG tok={} after_L{} ({:?}) [{hidden_dtype_label}]: norm={:.4} vals={:.4?}",
                    seq.seq_len,
                    i,
                    lt,
                    norm,
                    &vals[..vals.len().min(4)]
                );
            }
        }

        // Final norm + LM head
        let t0 = Instant::now();
        let normed = self.buffers.norm_output();
        self.final_norm_rows(hidden, normed, 1, stream)?;
        self.lm_head(normed, stream)?;
        self.gpu.synchronize(stream)?;
        let head_us = t0.elapsed().as_micros() as u64;

        // Diagnostic: dump top-5 logits
        if diag {
            let logits_ptr = self.decode_logits_ptr();
            let v = self.config.vocab_size;
            let logits: Vec<f32> = if self.use_fp32_logits {
                let mut logit_buf = vec![0u8; v * 4];
                self.gpu.copy_d2h(logits_ptr, &mut logit_buf)?;
                logit_buf
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            } else {
                let mut logit_buf = vec![0u8; v * 2];
                self.gpu.copy_d2h(logits_ptr, &mut logit_buf)?;
                logit_buf
                    .chunks_exact(2)
                    .map(|c| {
                        let bits = u16::from_le_bytes([c[0], c[1]]);
                        f32::from_bits((bits as u32) << 16)
                    })
                    .collect()
            };
            let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            tracing::info!(
                "DIAG tok={} top5_logits: {:?}",
                seq.seq_len,
                &indexed[..indexed.len().min(5)]
            );
        }

        let total_us = attn_us + ssm_us + head_us;
        tracing::info!(
            "PROFILE tok={}: total={:.1}ms attn={:.1}ms({}) ssm={:.1}ms({}) head={:.1}ms",
            seq.seq_len,
            total_us as f64 / 1000.0,
            attn_us as f64 / 1000.0,
            num_attn,
            ssm_us as f64 / 1000.0,
            self.layers.len() - num_attn,
            head_us as f64 / 1000.0,
        );

        seq.tokens.push(token);
        seq.seq_len += 1;
        Ok(self.decode_logits_ptr())
    }

    /// Eager decode skipping SSM layers. Used by self-speculative drafting.
    /// KV cache entries are appended (will be overwritten by verify).
    /// SSM state is NOT updated (SSM layers are skipped entirely).
    pub(super) fn decode_draft(
        &self,
        token: u32,
        seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<DevicePtr> {
        let rotary =
            crate::model::rotary_meta::SingleRotary::new(&seq.rotary_positions, seq.seq_len)?;
        let stream = self.gpu.default_stream();
        let hidden = self.buffers.hidden_states();
        let residual = self.buffers.residual();

        let mut kv_cache = self.kv_cache.lock();

        // 1. Embedding lookup
        self.embed(token, hidden, stream)?;

        // 2. Pre-allocate KV cache blocks + upload attention metadata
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

        let pos_val = rotary.position;
        let pos_bytes = pos_val.to_le_bytes();

        let block_idx = seq
            .physical_block_for(seq.seq_len / bs)
            .unwrap_or(self.dummy_kv_block);
        let global_slot = (block_idx as i64) * (bs as i64) + ((seq.seq_len % bs) as i64);
        let slot_bytes = global_slot.to_le_bytes();

        let actual_seq_len = (seq.seq_len + 1) as i32;
        let seq_len_bytes = actual_seq_len.to_le_bytes();

        let bt_bytes: Vec<u8> = seq
            .block_table
            .iter()
            .flat_map(|&b| (b as i32).to_le_bytes())
            .collect();
        let copies = [
            HostToDeviceCopy::new(&pos_bytes, meta_base),
            HostToDeviceCopy::new(&slot_bytes, meta_base.offset(8)),
            HostToDeviceCopy::new(&seq_len_bytes, meta_base.offset(16)),
            HostToDeviceCopy::new(&bt_bytes, meta_base.offset(256)),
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
            profile: false,
            comm: self.comm_ref(),
            graph_capture: false, // Eager mode — no CUDA graph
            ddtree_parent_ids_dev: None,
            tree_aware_attn: None,
            ssm_multi_seq_ptr_table_override: None,
            self_spec_sparse_draft: None,
            ffn_defer: None,
        };

        // Eager layer loop: skip SSM layers, run attention layers only
        for (i, layer) in self.layers.iter().enumerate() {
            if self.config.layer_type(i) == LayerType::LinearAttention {
                continue; // Skip SSM layers
            }
            layer.decode(
                hidden,
                residual,
                seq.layer_states[i].as_mut(),
                &mut kv_cache,
                seq.seq_len,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                &ctx,
                stream,
            )?;
        }

        // Final norm + LM head
        let normed = self.buffers.norm_output();
        self.final_norm_rows(hidden, normed, 1, stream)?;
        self.lm_head(normed, stream)?;

        seq.tokens.push(token);
        seq.seq_len += 1;

        Ok(self.decode_logits_ptr())
    }

    /// SPARSE self-speculative draft: identical layer-skip shape to
    /// `decode_draft` (SSM layers skipped, so rewind stays a trivial truncate —
    /// NO new SSM checkpoint/rollback), but the attention layers' dense FFN
    /// runs the column-sparse DRAFT path (`forward_draft_sparse`) instead of
    /// the exact dense GEMV. Selected by `step_self_spec` when
    /// `ATLAS_SELF_SPEC_SPARSE=1`.
    ///
    /// The only difference from `decode_draft` is `self_spec_sparse_draft:
    /// Some(thresh)` on the `ForwardContext` — that flag makes
    /// `FfnComponent::forward` route dense FFN layers through the sparse GEMV.
    /// The draft need NOT be bit-exact: the dense verify (`decode_verify`,
    /// untouched) is the lossless oracle.
    pub(super) fn decode_draft_sparse(
        &self,
        token: u32,
        thresh_frac: f32,
        seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<DevicePtr> {
        let rotary =
            crate::model::rotary_meta::SingleRotary::new(&seq.rotary_positions, seq.seq_len)?;
        let stream = self.gpu.default_stream();
        let hidden = self.buffers.hidden_states();
        let residual = self.buffers.residual();

        let mut kv_cache = self.kv_cache.lock();

        // 1. Embedding lookup
        self.embed(token, hidden, stream)?;

        // 2. Pre-allocate KV cache blocks + upload attention metadata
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

        let pos_val = rotary.position;
        let pos_bytes = pos_val.to_le_bytes();

        let block_idx = seq
            .physical_block_for(seq.seq_len / bs)
            .unwrap_or(self.dummy_kv_block);
        let global_slot = (block_idx as i64) * (bs as i64) + ((seq.seq_len % bs) as i64);
        let slot_bytes = global_slot.to_le_bytes();

        let actual_seq_len = (seq.seq_len + 1) as i32;
        let seq_len_bytes = actual_seq_len.to_le_bytes();

        let bt_bytes: Vec<u8> = seq
            .block_table
            .iter()
            .flat_map(|&b| (b as i32).to_le_bytes())
            .collect();
        let copies = [
            HostToDeviceCopy::new(&pos_bytes, meta_base),
            HostToDeviceCopy::new(&slot_bytes, meta_base.offset(8)),
            HostToDeviceCopy::new(&seq_len_bytes, meta_base.offset(16)),
            HostToDeviceCopy::new(&bt_bytes, meta_base.offset(256)),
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
            profile: false,
            comm: self.comm_ref(),
            graph_capture: false, // Eager mode — no CUDA graph (sparse GEMV reads back keep_len)
            ddtree_parent_ids_dev: None,
            tree_aware_attn: None,
            ssm_multi_seq_ptr_table_override: None,
            // The ONLY difference vs decode_draft: request the sparse FFN path.
            self_spec_sparse_draft: Some(thresh_frac),
            ffn_defer: None,
        };

        // Eager layer loop: skip SSM layers, run attention layers only
        for (i, layer) in self.layers.iter().enumerate() {
            if self.config.layer_type(i) == LayerType::LinearAttention {
                continue; // Skip SSM layers
            }
            layer.decode(
                hidden,
                residual,
                seq.layer_states[i].as_mut(),
                &mut kv_cache,
                seq.seq_len,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                &ctx,
                stream,
            )?;
        }

        // Final norm + LM head
        let normed = self.buffers.norm_output();
        self.final_norm_rows(hidden, normed, 1, stream)?;
        self.lm_head(normed, stream)?;

        seq.tokens.push(token);
        seq.seq_len += 1;

        Ok(self.decode_logits_ptr())
    }
}
