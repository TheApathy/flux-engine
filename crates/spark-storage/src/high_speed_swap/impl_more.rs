// SPDX-License-Identifier: AGPL-3.0-only
//
//! Additional `HighSpeedSwap` methods (offload + attention orchestration).

use super::HighSpeedSwap;
use crate::backend::{ReadRequest, StorageBackend};
use crate::config::HighSpeedSwapConfig;
use crate::cuda_min::{CudaCtx, HostToDeviceCopy, copy_d_to_h, copy_h_to_d_group};
use crate::group::{GroupKey, KvKind};
use crate::predictor::Predictor;
use crate::scratch_pool::{ResidentKey, ScratchPool};
use anyhow::Result;

impl HighSpeedSwap {
    /// Persist a freshly-written KV block to disk and update the predictor's
    /// per-block K_lr. K block layout is `[block_size, num_kv_heads, head_dim]`
    /// BF16 in both `*_dev` (used for projection) and `*_host` (used for the
    /// per-(kv_head) disk stripe).
    pub fn offload_block(
        &mut self,
        ctx: &CudaCtx,
        layer: u32,
        block: u32,
        k_block_dev: u64,
        k_block_host: &[half::bf16],
        v_block_host: &[half::bf16],
    ) -> Result<()> {
        self.offload_block_on_stream(
            ctx.stream(),
            layer,
            block,
            k_block_dev,
            k_block_host,
            v_block_host,
        )
    }

    /// Stream-only variant for production callers (spark-model decode path).
    /// `stream` must already be bound to the current thread's CUDA context.
    pub fn offload_block_on_stream(
        &mut self,
        stream: u64,
        layer: u32,
        block: u32,
        k_block_dev: u64,
        k_block_host: &[half::bf16],
        v_block_host: &[half::bf16],
    ) -> Result<()> {
        // True when the production HBM buffer at `k_block_dev` is BF16-laid-out;
        // the predictor's project_kv_block kernel reads it as BF16. Non-BF16
        // callers must use `offload_block_no_predict_on_stream`.
        self.offload_block_inner_on_stream(
            stream,
            layer,
            block,
            k_block_dev,
            k_block_host,
            v_block_host,
            true,
        )
    }

    /// FP8/quantized callers: identical to `offload_block_on_stream` but skips
    /// the predictor's per-block K projection (since `k_block_dev` is not
    /// BF16-laid-out — running the BF16 kernel on it would OOB-read into
    /// adjacent blocks). Eviction policy degrades to LRU-only for these
    /// blocks; correctness is preserved.
    pub fn offload_block_no_predict_on_stream(
        &mut self,
        stream: u64,
        layer: u32,
        block: u32,
        k_block_host: &[half::bf16],
        v_block_host: &[half::bf16],
    ) -> Result<()> {
        self.offload_block_inner_on_stream(
            stream,
            layer,
            block,
            0,
            k_block_host,
            v_block_host,
            false,
        )
    }

    fn projection_slot_index(&self, layer: u32, block: u32) -> Option<usize> {
        if layer < self.model.num_layers && block < self.model.max_blocks_per_layer {
            Some(layer as usize * self.model.max_blocks_per_layer as usize + block as usize)
        } else {
            None
        }
    }

    /// Predictor eviction score for `(layer, block)`, degrading to `0.0`
    /// (LRU-only) when the block has no populated projection entry.
    fn effective_block_score(&self, layer: u32, block: u32) -> f32 {
        match self.projection_slot_index(layer, block) {
            Some(idx) if self.has_projection[idx] => self.score_host_buf[block as usize],
            _ => 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn offload_block_inner_on_stream(
        &mut self,
        stream: u64,
        layer: u32,
        block: u32,
        k_block_dev: u64,
        k_block_host: &[half::bf16],
        v_block_host: &[half::bf16],
        do_predict: bool,
    ) -> Result<()> {
        anyhow::ensure!(
            layer < self.model.num_layers && block < self.model.max_blocks_per_layer,
            "offload_block out of range: layer {layer} (max {}), block {block} (max {})",
            self.model.num_layers,
            self.model.max_blocks_per_layer
        );
        if do_predict {
            self.predictor.project_kv_block_on_stream(
                stream,
                layer as usize,
                block as usize,
                k_block_dev,
            )?;
            if let Some(idx) = self.projection_slot_index(layer, block) {
                self.has_projection[idx] = true;
            }
        } else if let Some(idx) = self.projection_slot_index(layer, block) {
            self.has_projection[idx] = false;
        }
        let bs = self.model.block_size as usize;
        let nkv = self.model.num_kv_heads as usize;
        let hd = self.model.head_dim as usize;
        if k_block_host.len() != bs * nkv * hd || v_block_host.len() != bs * nkv * hd {
            anyhow::bail!(
                "offload_block: host buffers must be {} BF16 elements",
                bs * nkv * hd
            );
        }
        let group_stride = self.backend.layout().group_bytes() as usize;
        let raw_stripe = bs * hd * 2;
        anyhow::ensure!(
            raw_stripe <= group_stride,
            "offload_block: raw stripe size {raw_stripe} exceeds aligned group_stride {group_stride}"
        );
        // Drop the resident-cache copy BEFORE overwriting on-disk K/V stripes so
        // a mid-loop write error never leaves a stale slot resident in L1 HBM.
        self.pool.invalidate(ResidentKey { layer, block });
        for kh in 0..nkv {
            let mut k_stripe = Vec::with_capacity(group_stride);
            let mut v_stripe = Vec::with_capacity(group_stride);
            for tok in 0..bs {
                let base = (tok * nkv + kh) * hd;
                for x in &k_block_host[base..base + hd] {
                    k_stripe.extend_from_slice(&x.to_le_bytes());
                }
                for x in &v_block_host[base..base + hd] {
                    v_stripe.extend_from_slice(&x.to_le_bytes());
                }
            }
            // Zero-pad each stripe to the 4 KiB-aligned `group_stride` expected by
            // `StorageBackend::write_from_host` and `ScratchPool`.
            k_stripe.resize(group_stride, 0);
            v_stripe.resize(group_stride, 0);
            self.backend
                .write_from_host(GroupKey::new(layer, block, kh as u16, KvKind::K), &k_stripe)?;
            self.backend
                .write_from_host(GroupKey::new(layer, block, kh as u16, KvKind::V), &v_stripe)?;
        }
        Ok(())
    }

    /// Run streaming attention for one (layer, sequence). `q_dev` is the
    /// full [num_q_heads × head_dim] BF16 query for this step;
    /// `seq_block_ids` is the sequence's full block list; `output_dev`
    /// receives the [num_q_heads × head_dim] BF16 attention output.
    pub fn attend_layer(
        &mut self,
        ctx: &CudaCtx,
        layer: u32,
        seq_block_ids: &[u32],
        q_dev: u64,
        output_dev: u64,
    ) -> Result<()> {
        self.attend_layer_on_stream(ctx.stream(), layer, seq_block_ids, q_dev, output_dev)
    }

    /// Stream-only variant for production callers (spark-model decode path).
    /// `stream` must already be bound to the current thread's CUDA context.
    ///
    /// Backwards-compat: defaults `last_block_valid_slots` to `block_size`,
    /// i.e. no causal masking — appropriate for decode where the active
    /// block's stale slots are zero-init from `zero_block`. For prefill,
    /// callers MUST use `attend_layer_on_stream_with_q_pos` to pass the
    /// query's absolute position, otherwise future tokens within the
    /// active block leak into past queries.
    pub fn attend_layer_on_stream(
        &mut self,
        stream: u64,
        layer: u32,
        seq_block_ids: &[u32],
        q_dev: u64,
        output_dev: u64,
    ) -> Result<()> {
        let bs = self.model.block_size as i32;
        self.attend_layer_on_stream_with_q_pos(stream, layer, seq_block_ids, q_dev, output_dev, bs)
    }

    /// Causal-masking variant: `last_block_valid_slots` controls how many
    /// slots of the LAST block in `seq_block_ids` are consumed by the
    /// attention kernel. For prefill query at absolute position `q_pos`,
    /// pass `(q_pos % block_size) + 1` to mask out future positions in
    /// the active block.
    pub fn attend_layer_on_stream_with_q_pos(
        &mut self,
        stream: u64,
        layer: u32,
        seq_block_ids: &[u32],
        q_dev: u64,
        output_dev: u64,
        last_block_valid_slots: i32,
    ) -> Result<()> {
        anyhow::ensure!(
            layer < self.model.num_layers,
            "attend_layer: layer {layer} >= num_layers {}",
            self.model.num_layers
        );
        for &blk in seq_block_ids {
            anyhow::ensure!(
                blk < self.model.max_blocks_per_layer,
                "attend_layer: block {blk} >= max_blocks_per_layer {}",
                self.model.max_blocks_per_layer
            );
        }

        // Trigger predictor scoring whenever eviction may occur in the shared
        // multi-layer ScratchPool (either the single-layer sequence exceeds
        // resident_blocks, or the pool is full / lacks enough free slots for
        // this layer's missing blocks).
        let unique_missing_in_layer = {
            let mut seen = std::collections::HashSet::new();
            seq_block_ids
                .iter()
                .filter(|&&blk| {
                    seen.insert(blk)
                        && self
                            .pool
                            .lookup(ResidentKey { layer, block: blk })
                            .is_none()
                })
                .count()
        };
        let need_eviction = seq_block_ids.len() > self.cfg.resident_blocks as usize
            || self.pool.is_full()
            || unique_missing_in_layer > self.pool.free_count() as usize;
        if need_eviction {
            // 1. Project Q. 2. Score every block at this layer (only seq subset
            //    is consumed; the rest is wasted compute but score_blocks is µs).
            self.predictor
                .project_q_on_stream(stream, q_dev, self.q_proj.ptr())?;
            let m = &self.model;
            let layer_a_g = self.predictor.a_g_dev_ptr()
                + (layer as u64)
                    * (m.max_blocks_per_layer as u64)
                    * (m.num_kv_heads as u64)
                    * (m.block_size as u64)
                    * (self.cfg.rank as u64)
                    * 2;
            self.predictor.score_blocks_on_stream(
                stream,
                self.q_proj.ptr(),
                layer_a_g,
                self.block_scores_dev.ptr(),
                m.max_blocks_per_layer as usize,
            )?;
            copy_d_to_h(
                &mut self.score_host_buf,
                self.block_scores_dev.ptr(),
                stream,
            )?;
            // Refresh scores for all already-resident slots belonging to `layer`
            // so fresh scores are never compared against stale prior-step scores.
            for (slot, key) in self.pool.residents() {
                if key.layer == layer {
                    let score = self.effective_block_score(layer, key.block);
                    self.eviction.record_score(slot, score);
                }
            }
        }

        // 3. Tile loop.
        self.attn.begin_step_on_stream(stream, 1)?;
        let tile_cap = self.cfg.resident_blocks as usize;
        let mut tile_idx = 0;
        while tile_idx < seq_block_ids.len() {
            let tile_end = (tile_idx + tile_cap).min(seq_block_ids.len());
            let tile = &seq_block_ids[tile_idx..tile_end];

            // Pin slots already resident for tile blocks; mark them touched.
            let mut block_table = vec![0_i32; tile_cap];
            let mut pinned: Vec<u32> = Vec::new();
            // First pass: identify unique missing tile blocks.
            let mut missing: Vec<u32> = Vec::new();
            let mut missing_seen = std::collections::HashSet::new();
            for (i, &blk) in tile.iter().enumerate() {
                let key = ResidentKey { layer, block: blk };
                if let Some(slot) = self.pool.lookup(key) {
                    block_table[i] = slot as i32;
                    pinned.push(slot);
                    self.eviction.touch(slot);
                    if need_eviction {
                        let score = self.effective_block_score(layer, blk);
                        self.eviction.record_score(slot, score);
                    }
                } else if missing_seen.insert(blk) {
                    missing.push(blk);
                }
            }
            // Second pass: assign + read missing blocks. Track newly assigned
            // keys so any assign/read failure rolls them back instead of leaving
            // unpopulated VRAM slots marked resident.
            let mut reqs: Vec<ReadRequest> = Vec::new();
            let mut newly_assigned: Vec<ResidentKey> = Vec::with_capacity(missing.len());
            for &blk in &missing {
                let key = ResidentKey { layer, block: blk };
                let candidates = self.eviction.rank(&pinned);
                let slot = match self.pool.assign(key, &candidates) {
                    Ok(s) => s,
                    Err(err) => {
                        for k in newly_assigned {
                            self.pool.invalidate(k);
                        }
                        return Err(err);
                    }
                };
                newly_assigned.push(key);
                pinned.push(slot);
                self.eviction.touch(slot);
                if need_eviction {
                    // Score buf is only refreshed when eviction matters
                    // (see fast-path skip above). Unpredicted blocks degrade
                    // to `0.0` (LRU-only).
                    let score = self.effective_block_score(layer, blk);
                    self.eviction.record_score(slot, score);
                }
                // Populate EVERY occurrence of `blk` in `tile` (handles duplicate IDs).
                for (idx, &x) in tile.iter().enumerate() {
                    if x == blk {
                        block_table[idx] = slot as i32;
                    }
                }
                for kh in 0..self.model.num_kv_heads {
                    reqs.push(ReadRequest {
                        group: GroupKey::new(layer, blk, kh, KvKind::K),
                        dst_dev_ptr: self.pool.slot_k_ptr(slot, kh),
                    });
                    reqs.push(ReadRequest {
                        group: GroupKey::new(layer, blk, kh, KvKind::V),
                        dst_dev_ptr: self.pool.slot_v_ptr(slot, kh),
                    });
                }
            }
            if let Err(err) = self.backend.read(&reqs, stream) {
                for key in newly_assigned {
                    self.pool.invalidate(key);
                }
                return Err(err);
            }

            // 4. Tiled attention launch.
            let counts = [(tile.len()) as i32];
            copy_h_to_d_group(
                &[
                    HostToDeviceCopy::new(self.block_table_dev.ptr(), &block_table),
                    HostToDeviceCopy::new(self.counts_dev.ptr(), &counts),
                ],
                stream,
            )?;
            let group_stride = self.pool.dims().group_stride;
            let (s_blk, s_tok, s_kvh) = self.attn.scratch_pool_strides(group_stride);
            let v_off = (self.model.num_kv_heads as u64) * group_stride;
            // Causal mask: only apply on the FINAL tile of the seq's block
            // list. Earlier tiles are full blocks of historical K/V.
            let lbvs = if tile_end == seq_block_ids.len() {
                last_block_valid_slots
            } else {
                self.model.block_size as i32
            };
            self.attn.step_tile_on_stream(
                stream,
                q_dev,
                self.pool.pool_dev_ptr(),
                self.pool.pool_dev_ptr() + v_off,
                self.block_table_dev.ptr(),
                self.counts_dev.ptr(),
                1,
                s_blk,
                s_tok,
                s_kvh,
                lbvs,
            )?;
            tile_idx = tile_end;
        }
        self.attn.finalize_on_stream(stream, output_dev, 1)?;
        Ok(())
    }

    /// Test/diag accessors.
    pub fn pool(&self) -> &ScratchPool {
        &self.pool
    }
    pub fn predictor(&self) -> &Predictor {
        &self.predictor
    }
    pub fn config(&self) -> &HighSpeedSwapConfig {
        &self.cfg
    }
}
