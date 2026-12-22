// SPDX-License-Identifier: AGPL-3.0-only

//! Model-side export and import of persistent content-addressed prefix + hybrid
//! recurrent snapshots (`spark_storage::PrefixSnapshotPayload`, `ATLPFX01`).
//!
//! Captures and restores:
//! 1. Full paged KV blocks (`0 .. prefix_tokens / block_size`) across every
//!    attention layer at each layer's native [`KvCacheDtype`] / stride,
//! 2. Optional Qwen4 QSA side-cache selector pages (`raw_ring` + `compressed_keys`),
//! 3. Hybrid GDN/SSM recurrent `h_state` (canonical FP32) + `conv_state`,
//! 4. Optional Qwen4 PLE convolution history (`conv_state`, mirroring `conv_checkpoint`
//!    on restore).

use anyhow::{Context, Result, anyhow, bail, ensure};
use atlas_core::config::LayerType;
use ring::digest::{Context as DigestContext, SHA256};
use spark_runtime::kv_cache::KvCacheDtype;
use spark_runtime::prefix_cache::{PrefixProbeMode, is_interior_of_noncausal_span};
use spark_storage::{PrefixSnapshotPayload, SnapshotKvDtype};

use super::block_mgmt::apply_evicted_blocks;
use super::types::TransformerModel;
use crate::layer::SsmLayerState;
use crate::traits::{Model, SequenceState};

/// Exhaustive 1-to-1 mapping from runtime [`KvCacheDtype`] to persistent [`SnapshotKvDtype`].
#[must_use]
pub(crate) const fn map_kv_dtype(dtype: KvCacheDtype) -> SnapshotKvDtype {
    match dtype {
        KvCacheDtype::Bf16 => SnapshotKvDtype::Bf16,
        KvCacheDtype::Fp8 => SnapshotKvDtype::Fp8,
        KvCacheDtype::Nvfp4 => SnapshotKvDtype::Nvfp4,
        KvCacheDtype::Turbo2 => SnapshotKvDtype::Turbo2,
        KvCacheDtype::Turbo3 => SnapshotKvDtype::Turbo3,
        KvCacheDtype::Turbo4 => SnapshotKvDtype::Turbo4,
        KvCacheDtype::Turbo8 => SnapshotKvDtype::Turbo8,
        KvCacheDtype::Bf16KTurbo4V => SnapshotKvDtype::Bf16KTurbo4V,
        KvCacheDtype::Bf16KTurbo3V => SnapshotKvDtype::Bf16KTurbo3V,
        KvCacheDtype::Bf16KTurbo2V => SnapshotKvDtype::Bf16KTurbo2V,
        KvCacheDtype::Fp8KTurbo4V => SnapshotKvDtype::Fp8KTurbo4V,
        KvCacheDtype::Fp8KTurbo3V => SnapshotKvDtype::Fp8KTurbo3V,
        KvCacheDtype::Fp8KTurbo2V => SnapshotKvDtype::Fp8KTurbo2V,
        KvCacheDtype::Turbo3KTurbo8V => SnapshotKvDtype::Turbo3KTurbo8V,
        KvCacheDtype::Turbo4KTurbo3V => SnapshotKvDtype::Turbo4KTurbo3V,
        KvCacheDtype::Turbo4KTurbo8V => SnapshotKvDtype::Turbo4KTurbo8V,
    }
}

fn hex_sha256(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

impl TransformerModel {
    fn qsa_side_cache_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(idx, layer)| layer.has_qsa_side_cache().then_some(idx))
            .collect()
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn ple_live_layer_count_and_stride(&self) -> (usize, usize) {
        if let Some(ple) = &self.qwen4_ple {
            let stride = ple.state_stride();
            if stride > 0 {
                return (1, stride);
            }
        }
        if !self.ssm_snapshots.ple_conv_layers.is_empty() && self.ssm_snapshots.ple_conv_bytes > 0 {
            return (
                self.ssm_snapshots.ple_conv_layers.len(),
                self.ssm_snapshots.ple_conv_bytes,
            );
        }
        (0, 0)
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    fn ple_live_layer_count_and_stride(&self) -> (usize, usize) {
        if !self.ssm_snapshots.ple_conv_layers.is_empty() && self.ssm_snapshots.ple_conv_bytes > 0 {
            return (
                self.ssm_snapshots.ple_conv_layers.len(),
                self.ssm_snapshots.ple_conv_bytes,
            );
        }
        (0, 0)
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn check_ple_slot_in_bounds(&self, slot_idx: usize) -> Result<()> {
        if self.qwen4_ple.is_some() {
            ensure!(
                slot_idx < self.ssm_pool.max_slots.max(1),
                "PLE prefix snapshot slot {slot_idx} out of pool range"
            );
            return Ok(());
        }
        for binding in &self.ssm_snapshots.ple_conv_layers {
            ensure!(
                slot_idx < binding.max_slots,
                "PLE prefix snapshot slot {slot_idx} >= PLE max_slots {}",
                binding.max_slots
            );
        }
        Ok(())
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    fn check_ple_slot_in_bounds(&self, slot_idx: usize) -> Result<()> {
        for binding in &self.ssm_snapshots.ple_conv_layers {
            ensure!(
                slot_idx < binding.max_slots,
                "PLE prefix snapshot slot {slot_idx} >= PLE max_slots {}",
                binding.max_slots
            );
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn export_live_ple_conv(&self, slot_idx: usize) -> Result<Vec<u8>> {
        if let Some(ple) = &self.qwen4_ple {
            let stride = ple.state_stride();
            if stride > 0 {
                return ple.save_slot_host(slot_idx, self.gpu.as_ref());
            }
        }
        self.export_bound_ple_conv_layers(slot_idx)
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    fn export_live_ple_conv(&self, slot_idx: usize) -> Result<Vec<u8>> {
        self.export_bound_ple_conv_layers(slot_idx)
    }

    fn export_bound_ple_conv_layers(&self, slot_idx: usize) -> Result<Vec<u8>> {
        let stride = self.ssm_snapshots.ple_conv_bytes;
        if self.ssm_snapshots.ple_conv_layers.is_empty() || stride == 0 {
            return Ok(Vec::new());
        }
        let gpu = self.gpu.as_ref();
        let mut out = vec![0u8; self.ssm_snapshots.ple_conv_layers.len() * stride];
        for (idx, binding) in self.ssm_snapshots.ple_conv_layers.iter().enumerate() {
            ensure!(
                slot_idx < binding.max_slots,
                "PLE prefix snapshot export: slot {slot_idx} >= PLE max_slots {}",
                binding.max_slots
            );
            let dst = &mut out[idx * stride..(idx + 1) * stride];
            gpu.copy_d2h(binding.conv_state.offset(slot_idx * stride), dst)?;
        }
        Ok(out)
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn import_live_ple_conv(&self, slot_idx: usize, data: &[u8]) -> Result<()> {
        if let Some(ple) = &self.qwen4_ple {
            let stride = ple.state_stride();
            if stride > 0 {
                return ple.restore_slot_host(slot_idx, data, self.gpu.as_ref());
            }
        }
        self.import_bound_ple_conv_layers(slot_idx, data)
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    fn import_live_ple_conv(&self, slot_idx: usize, data: &[u8]) -> Result<()> {
        self.import_bound_ple_conv_layers(slot_idx, data)
    }

    fn import_bound_ple_conv_layers(&self, slot_idx: usize, data: &[u8]) -> Result<()> {
        let stride = self.ssm_snapshots.ple_conv_bytes;
        if self.ssm_snapshots.ple_conv_layers.is_empty() || stride == 0 {
            ensure!(
                data.is_empty(),
                "PLE prefix snapshot import received {} bytes for model without PLE state",
                data.len()
            );
            return Ok(());
        }
        let expected = self.ssm_snapshots.ple_conv_layers.len() * stride;
        ensure!(
            data.len() == expected,
            "PLE prefix snapshot import size mismatch: got {}, expected {expected}",
            data.len()
        );
        let gpu = self.gpu.as_ref();
        for (idx, binding) in self.ssm_snapshots.ple_conv_layers.iter().enumerate() {
            ensure!(
                slot_idx < binding.max_slots,
                "PLE prefix snapshot import: slot {slot_idx} >= PLE max_slots {}",
                binding.max_slots
            );
            let slice = &data[idx * stride..(idx + 1) * stride];
            gpu.copy_h2d(slice, binding.conv_state.offset(slot_idx * stride))?;
            if binding.conv_checkpoint.0 != 0 {
                gpu.copy_h2d(slice, binding.conv_checkpoint.offset(slot_idx * stride))?;
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn zero_live_ple_conv_best_effort(&self, slot_idx: usize) {
        let gpu = self.gpu.as_ref();
        let stream = gpu.default_stream();
        if let Some(ple) = &self.qwen4_ple
            && ple.state_stride() > 0
        {
            let _ = ple.zero_slot(slot_idx, gpu, stream);
            return;
        }
        self.zero_bound_ple_conv_layers_best_effort(slot_idx);
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    fn zero_live_ple_conv_best_effort(&self, slot_idx: usize) {
        self.zero_bound_ple_conv_layers_best_effort(slot_idx);
    }

    fn zero_bound_ple_conv_layers_best_effort(&self, slot_idx: usize) {
        let stride = self.ssm_snapshots.ple_conv_bytes;
        if self.ssm_snapshots.ple_conv_layers.is_empty() || stride == 0 {
            return;
        }
        let gpu = self.gpu.as_ref();
        for binding in &self.ssm_snapshots.ple_conv_layers {
            if slot_idx >= binding.max_slots {
                continue;
            }
            let _ = gpu.memset(binding.conv_state.offset(slot_idx * stride), 0, stride);
            if binding.conv_checkpoint.0 != 0 {
                let _ = gpu.memset(binding.conv_checkpoint.offset(slot_idx * stride), 0, stride);
            }
        }
    }

    /// Best-effort rollback of any GDN/SSM and PLE device buffers partially mutated
    /// during Phase 2 of [`Self::import_prefix_snapshot_expected_dispatch`].
    fn zero_sequence_recurrent_state_best_effort(
        &self,
        seq: &mut SequenceState,
        num_ple_layers: usize,
    ) {
        let gpu = self.gpu.as_ref();
        let h_bytes = self.ssm_pool.h_bytes;
        let conv_bytes = self.ssm_pool.conv_bytes;
        for (layer_idx, layer_state) in seq.layer_states.iter_mut().enumerate() {
            if self.config.layer_type(layer_idx) != LayerType::LinearAttention {
                continue;
            }
            if let Some(ssm) = layer_state.as_any_mut().downcast_mut::<SsmLayerState>() {
                if !ssm.h_state.is_null() && h_bytes > 0 {
                    let _ = gpu.memset(ssm.h_state, 0, h_bytes);
                }
                if !ssm.conv_state.is_null() && conv_bytes > 0 {
                    let _ = gpu.memset(ssm.conv_state, 0, conv_bytes);
                }
                ssm.h_is_f16 = false;
            }
        }
        if num_ple_layers > 0 {
            self.zero_live_ple_conv_best_effort(seq.slot_idx);
        }
        self.discard_ple_prefetch_for_slot(seq.slot_idx);
        let _ = gpu.synchronize(gpu.default_stream());
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn discard_ple_prefetch_for_slot(&self, slot_idx: usize) {
        let mut prefetch = self.qwen4_ple_prefetch.lock();
        prefetch.remove(&slot_idx);
        prefetch.remove(&usize::MAX);
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    fn discard_ple_prefetch_for_slot(&self, _slot_idx: usize) {}

    /// Build deterministic `(model_digest, primary_kv_dtype, kv_block_size)` metadata
    /// binding `PrefixSnapshotKey` to the exact model architecture, RoPE/YaRN schedule,
    /// per-layer KV dtypes/strides, SSM geometry, and PLE geometry.
    pub(in crate::model) fn prefix_snapshot_key_meta_dispatch(
        &self,
    ) -> Option<(String, SnapshotKvDtype, u32)> {
        let kv = self.kv_cache.lock();
        let block_size = kv.block_size();
        let block_size_u32 = u32::try_from(block_size).ok()?;
        if block_size == 0 {
            return None;
        }
        let primary_dtype = if kv.num_layers() > 0 {
            map_kv_dtype(kv.dtype_for_layer(0))
        } else {
            map_kv_dtype(kv.dtype())
        };

        let mut ctx = DigestContext::new(&SHA256);
        let mut put = |s: &str| {
            ctx.update(&(s.len() as u64).to_le_bytes());
            ctx.update(s.as_bytes());
        };

        put("atlas-nvme-prefix-model-v1");
        let c = &self.config;
        put(&format!(
            "arch={}:layers={}:hidden={}:heads={}:kv_heads={}:head_dim={}:vocab={}:eps={:e}",
            c.model_type,
            c.num_hidden_layers,
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.vocab_size,
            c.rms_norm_eps,
        ));
        put(&format!(
            "rope={:e}:{:e}:{}:{}:{:?}:{}:yarn={:e}:{:e}:{:e}:{}:{:e}:{:e}:qsa={}",
            c.rope_theta,
            c.partial_rotary_factor,
            c.rotary_dim,
            c.max_position_embeddings,
            c.mrope_section,
            c.mrope_interleaved,
            c.yarn_factor,
            c.yarn_beta_slow,
            c.yarn_beta_fast,
            c.yarn_original_max_position_embeddings,
            c.yarn_mscale,
            c.yarn_mscale_all_dim,
            c.qwen4_qsa,
        ));
        for idx in 0..self.layers.len() {
            put(&format!(
                "layer{idx}={:?}:qsa_side={}",
                c.layer_type(idx),
                self.layers[idx].has_qsa_side_cache()
            ));
        }
        put(&format!(
            "kv_bs={}:kv_layers={}",
            block_size,
            kv.num_layers()
        ));
        for layer_idx in 0..kv.num_layers() {
            put(&format!(
                "kv{layer_idx}={}:{}:{}",
                map_kv_dtype(kv.dtype_for_layer(layer_idx)).as_str(),
                kv.k_block_stride_bytes_for_layer(layer_idx),
                kv.v_block_stride_bytes_for_layer(layer_idx),
            ));
        }
        let (ple_layers, ple_stride) = self.ple_live_layer_count_and_stride();
        put(&format!(
            "ssm={}:{}:{}:ple={}:{}",
            self.ssm_pool.num_ssm_layers,
            self.ssm_pool.h_bytes,
            self.ssm_pool.conv_bytes,
            ple_layers,
            ple_stride,
        ));
        drop(kv);

        let digest = hex_sha256(ctx.finish().as_ref());
        Some((digest, primary_dtype, block_size_u32))
    }

    /// True when `seq` and `tokens` satisfy single-rank causal resident-KV invariants
    /// required by persistent NVMe prefix snapshots.
    pub(in crate::model) fn can_use_nvme_prefix_snapshot_dispatch(
        &self,
        seq: &SequenceState,
        tokens: &[u32],
    ) -> bool {
        if self.multi_rank_prefill_active() {
            return false;
        }
        if !seq.rotary_positions.is_identity() || self.tokens_have_vision_pad(tokens) {
            return false;
        }
        if seq.verify_frame.is_some()
            || !seq.disk_block_ids.is_empty()
            || seq.hss_window_start() > 0
        {
            return false;
        }
        let kv = self.kv_cache.lock();
        kv.block_size() > 0 && kv.config().cache_blocks_per_seq.is_none()
    }

    /// Side-effect-free L1 probe used before L2 NVMe manifest lookup.
    pub(in crate::model) fn probe_l1_prefix_tokens_dispatch(
        &self,
        seq: &SequenceState,
        tokens: &[u32],
    ) -> usize {
        if !self.prefix_cache.is_active() || self.tokens_have_vision_pad(tokens) {
            return 0;
        }
        let bs = self.kv_cache.lock().block_size();
        if bs == 0 {
            return 0;
        }
        let require_qsa = self.config.qwen4_qsa && seq.qwen4_qsa_required;
        let has_ssm = self.config.num_ssm_layers() > 0;
        let mode = match (has_ssm, require_qsa) {
            (false, false) => PrefixProbeMode::Attention,
            (false, true) => PrefixProbeMode::AttentionQsa,
            (true, false) => PrefixProbeMode::PairedHybrid,
            (true, true) => PrefixProbeMode::PairedHybridQsa,
        };
        let _salt = spark_runtime::prefix_cache::ScopedCacheSalt::enter(seq.cache_salt);
        self.prefix_cache
            .peek_matched_tokens(tokens, bs, seq.session_hash, mode)
    }

    /// Export a persistent prefix snapshot at `prefix_tokens`.
    ///
    /// Returns `Ok(None)` cleanly whenever `seq` is ineligible, `prefix_tokens` is
    /// not block-aligned, or exact recurrent state (`GDN` / `PLE`) at `prefix_tokens`
    /// is unavailable.
    pub(in crate::model) fn export_prefix_snapshot_dispatch(
        &self,
        seq: &SequenceState,
        prefix_tokens: usize,
    ) -> Result<Option<PrefixSnapshotPayload>> {
        if prefix_tokens == 0 || seq.seq_len < prefix_tokens || seq.tokens.len() < prefix_tokens {
            return Ok(None);
        }
        let prefix_slice = &seq.tokens[..prefix_tokens];
        if !self.can_use_nvme_prefix_snapshot_dispatch(seq, prefix_slice) {
            return Ok(None);
        }
        if is_interior_of_noncausal_span(prefix_tokens, &seq.rotary_positions.noncausal_spans()) {
            return Ok(None);
        }

        let (bs, num_kv_layers, kv_bytes_per_block) = {
            let kv = self.kv_cache.lock();
            let bs = kv.block_size();
            if bs == 0 || !prefix_tokens.is_multiple_of(bs) {
                return Ok(None);
            }
            let num_layers = kv.num_layers();
            let mut per_block = 0usize;
            for l in 0..num_layers {
                per_block = per_block
                    .checked_add(kv.k_block_stride_bytes_for_layer(l))
                    .and_then(|v| v.checked_add(kv.v_block_stride_bytes_for_layer(l)))
                    .ok_or_else(|| anyhow!("KV block byte stride overflow at layer {l}"))?;
            }
            (bs, num_layers, per_block)
        };
        let num_blocks = prefix_tokens / bs;
        if seq.block_table.len() < num_blocks {
            return Ok(None);
        }

        let num_ssm_layers = self.ssm_pool.num_ssm_layers;
        let (num_ple_layers, ple_stride) = self.ple_live_layer_count_and_stride();
        let needs_recurrent = num_ssm_layers > 0 || num_ple_layers > 0;
        let gpu = self.gpu.as_ref();
        let default_stream = gpu.default_stream();

        let (gdn_h_state, gdn_conv_state, ple_conv_state) = if prefix_tokens == seq.seq_len {
            self.sync_secondary()?;
            gpu.synchronize(default_stream)?;

            let mut h_all = Vec::with_capacity(
                num_ssm_layers
                    .checked_mul(self.ssm_pool.h_bytes)
                    .ok_or_else(|| anyhow!("GDN h_state byte size overflow"))?,
            );
            let mut conv_all = Vec::with_capacity(
                num_ssm_layers
                    .checked_mul(self.ssm_pool.conv_bytes)
                    .ok_or_else(|| anyhow!("GDN conv_state byte size overflow"))?,
            );
            let mut seen_ssm = 0usize;
            for (layer_idx, layer_state) in seq.layer_states.iter().enumerate() {
                if self.config.layer_type(layer_idx) != LayerType::LinearAttention {
                    continue;
                }
                let ssm = layer_state
                    .as_any()
                    .downcast_ref::<SsmLayerState>()
                    .ok_or_else(|| {
                        anyhow!("expected SsmLayerState at linear-attention layer {layer_idx}")
                    })?;
                ensure!(
                    !ssm.h_state.is_null() && !ssm.conv_state.is_null(),
                    "null GDN device pointer at layer {layer_idx}"
                );
                let mut h_buf = vec![0u8; self.ssm_pool.h_bytes];
                let mut c_buf = vec![0u8; self.ssm_pool.conv_bytes];
                if ssm.h_is_f16 {
                    let widened = self.widen_h_to_f32_scratch(gpu, ssm.h_state)?;
                    gpu.copy_d2h(widened, &mut h_buf)?;
                } else {
                    gpu.copy_d2h(ssm.h_state, &mut h_buf)?;
                }
                gpu.copy_d2h(ssm.conv_state, &mut c_buf)?;
                h_all.extend_from_slice(&h_buf);
                conv_all.extend_from_slice(&c_buf);
                seen_ssm += 1;
            }
            ensure!(
                seen_ssm == num_ssm_layers,
                "GDN layer count mismatch during snapshot export: sequence has {seen_ssm}, pool has {num_ssm_layers}"
            );
            let ple_buf = self.export_live_ple_conv(seq.slot_idx)?;
            (h_all, conv_all, ple_buf)
        } else if !needs_recurrent {
            self.sync_secondary()?;
            gpu.synchronize(default_stream)?;
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            // Historical prefix (`prefix_tokens < seq.seq_len`) on a hybrid/PLE model:
            // export ONLY if an exact Marconi snapshot at `prefix_tokens` is resident
            // in `SsmSnapshotPool` (including PLE snapshots when PLE is active).
            let Some(exact) = self.try_export_marconi_recurrent_at(
                seq,
                prefix_slice,
                bs,
                num_ple_layers,
                ple_stride,
            )?
            else {
                return Ok(None);
            };
            exact
        };

        // Copy KV pages in canonical `(block_idx, layer_idx)` order (`K` then `V`).
        let total_kv_bytes = num_blocks
            .checked_mul(kv_bytes_per_block)
            .ok_or_else(|| anyhow!("total KV snapshot bytes overflow"))?;
        let mut kv_pages = Vec::with_capacity(total_kv_bytes);
        let qsa_layer_indices = self.qsa_side_cache_layer_indices();
        let export_qsa =
            !qsa_layer_indices.is_empty() && (!self.config.qwen4_qsa || seq.qwen4_qsa_required);
        let qsa_selectors = {
            let kv = self.kv_cache.lock();
            for &block_idx in &seq.block_table[..num_blocks] {
                for layer_idx in 0..num_kv_layers {
                    let (k_data, v_data) = kv.read_block(layer_idx, block_idx, gpu)?;
                    kv_pages.extend_from_slice(&k_data);
                    kv_pages.extend_from_slice(&v_data);
                }
            }
            if export_qsa {
                let (raw_bytes, comp_bytes) =
                    crate::layers::Qwen4QsaIndexer::swap_block_byte_sizes(bs)?;
                let total_qsa_bytes = num_blocks
                    .checked_mul(qsa_layer_indices.len())
                    .and_then(|n| n.checked_mul(raw_bytes + comp_bytes))
                    .ok_or_else(|| anyhow!("total QSA snapshot bytes overflow"))?;
                let mut qsa_out = Vec::with_capacity(total_qsa_bytes);
                for &block_idx in &seq.block_table[..num_blocks] {
                    for &layer_idx in &qsa_layer_indices {
                        let (raw_buf, comp_buf) =
                            self.layers[layer_idx].read_qsa_swap_block(block_idx, &kv, gpu)?;
                        qsa_out.extend_from_slice(&raw_buf);
                        qsa_out.extend_from_slice(&comp_buf);
                    }
                }
                qsa_out
            } else {
                Vec::new()
            }
        };

        Ok(Some(PrefixSnapshotPayload {
            kv_pages,
            qsa_selectors,
            gdn_h_state,
            gdn_conv_state,
            ple_conv_state,
            num_kv_layers: u32::try_from(num_kv_layers)
                .context("num_kv_layers exceeds u32::MAX")?,
            num_ssm_layers: u32::try_from(num_ssm_layers)
                .context("num_ssm_layers exceeds u32::MAX")?,
            num_ple_layers: u32::try_from(num_ple_layers)
                .context("num_ple_layers exceeds u32::MAX")?,
        }))
    }

    /// Attempt to read GDN `h_state` + `conv_state` + PLE `conv_state` from an
    /// exact Marconi snapshot at `prefix_slice.len()` when `prefix_tokens < seq.seq_len`.
    fn try_export_marconi_recurrent_at(
        &self,
        seq: &SequenceState,
        prefix_slice: &[u32],
        bs: usize,
        num_ple_layers: usize,
        ple_stride: usize,
    ) -> Result<Option<(Vec<u8>, Vec<u8>, Vec<u8>)>> {
        if !self.prefix_cache.is_active() || !self.ssm_snapshots.is_enabled() {
            return Ok(None);
        }
        if num_ple_layers > 0 && self.ssm_snapshots.ple_conv_snapshots.len() != num_ple_layers {
            return Ok(None);
        }
        let _salt = spark_runtime::prefix_cache::ScopedCacheSalt::enter(seq.cache_salt);
        let prefix_tokens = prefix_slice.len();
        let require_qsa = self.config.qwen4_qsa && seq.qwen4_qsa_required;
        let probe = if require_qsa {
            self.prefix_cache
                .lookup_paired_qsa(prefix_slice, bs, seq.session_hash)
        } else {
            self.prefix_cache
                .lookup_paired(prefix_slice, bs, seq.session_hash)
        };
        let copy_res: Result<Option<(Vec<u8>, Vec<u8>, Vec<u8>)>> = (|| {
            let Some(snap_id) = probe.ssm_snapshot else {
                return Ok(None);
            };
            if probe.matched_tokens != prefix_tokens
                || probe.ssm_snapshot_tokens != prefix_tokens
                || snap_id >= self.ssm_snapshots.num_slots
                || !self
                    .ssm_snapshots
                    .session_matches(snap_id, seq.session_hash)
            {
                return Ok(None);
            }
            let gpu = self.gpu.as_ref();
            self.sync_secondary()?;
            gpu.synchronize(gpu.default_stream())?;

            let num_ssm = self.ssm_snapshots.num_ssm_layers;
            let h_bytes = self.ssm_snapshots.h_bytes;
            let conv_bytes = self.ssm_snapshots.conv_bytes;
            let mut h_all = vec![0u8; num_ssm * h_bytes];
            let mut conv_all = vec![0u8; num_ssm * conv_bytes];
            for i in 0..num_ssm {
                gpu.copy_d2h(
                    self.ssm_snapshots.h_snapshots[i].offset(snap_id * h_bytes),
                    &mut h_all[i * h_bytes..(i + 1) * h_bytes],
                )?;
                gpu.copy_d2h(
                    self.ssm_snapshots.conv_snapshots[i].offset(snap_id * conv_bytes),
                    &mut conv_all[i * conv_bytes..(i + 1) * conv_bytes],
                )?;
            }
            let mut ple_all = vec![0u8; num_ple_layers * ple_stride];
            for p in 0..num_ple_layers {
                gpu.copy_d2h(
                    self.ssm_snapshots.ple_conv_snapshots[p].offset(snap_id * ple_stride),
                    &mut ple_all[p * ple_stride..(p + 1) * ple_stride],
                )?;
            }
            Ok(Some((h_all, conv_all, ple_all)))
        })();
        if probe.matched_tokens > 0 {
            self.prefix_cache
                .release_matched(prefix_slice, bs, probe.matched_tokens);
        }
        copy_res
    }

    /// Import a persistent prefix snapshot into a freshly allocated `SequenceState`,
    /// optionally enforcing an exact `expected_tokens` count BEFORE allocating KV
    /// blocks or mutating GPU memory.
    ///
    /// # Errors
    /// Returns an error if `seq` is non-empty, `payload` geometry/token count mismatches
    /// (`expected_tokens`), KV block allocation fails, or any H2D upload fails (in which
    /// case allocated KV blocks are returned and any partially mutated SSM + PLE device
    /// state is zeroed before returning `Err`).
    pub fn import_prefix_snapshot_expected(
        &self,
        seq: &mut SequenceState,
        payload: &PrefixSnapshotPayload,
        expected_tokens: Option<usize>,
    ) -> Result<usize> {
        crate::model::verify_failure::check()?;
        self.ensure_verify_sequence_idle(seq)?;
        let res = self.import_prefix_snapshot_expected_dispatch(seq, payload, expected_tokens)?;
        for (i, layer) in self.layers.iter().enumerate() {
            if self.config.layer_type(i) == LayerType::LinearAttention {
                layer.gdn_keep_late_reset_slot(seq.slot_idx);
            }
        }
        Ok(res)
    }

    /// Import a persistent prefix snapshot into a freshly allocated `SequenceState`.
    ///
    /// Validates every section count and byte stride before mutating `seq` or
    /// device buffers; if block allocation or H2D upload fails mid-flight, all
    /// newly allocated KV blocks are returned to the free pool and partially
    /// uploaded recurrent state is re-zeroed before returning `Err`.
    pub(in crate::model) fn import_prefix_snapshot_dispatch(
        &self,
        seq: &mut SequenceState,
        payload: &PrefixSnapshotPayload,
    ) -> Result<usize> {
        self.import_prefix_snapshot_expected_dispatch(seq, payload, None)
    }

    /// Implementation backing [`Self::import_prefix_snapshot_dispatch`] and
    /// [`Self::import_prefix_snapshot_expected`].
    pub(in crate::model) fn import_prefix_snapshot_expected_dispatch(
        &self,
        seq: &mut SequenceState,
        payload: &PrefixSnapshotPayload,
        expected_tokens: Option<usize>,
    ) -> Result<usize> {
        ensure!(
            seq.block_table.is_empty() && seq.seq_len == 0 && seq.tokens.is_empty(),
            "import_prefix_snapshot requires a freshly allocated empty SequenceState \
             (got seq_len={}, tokens={}, blocks={})",
            seq.seq_len,
            seq.tokens.len(),
            seq.block_table.len()
        );
        ensure!(
            self.can_use_nvme_prefix_snapshot_dispatch(seq, &[]),
            "sequence or model configuration is ineligible for NVMe prefix snapshot import"
        );

        let (bs, num_kv_layers, kv_strides, kv_bytes_per_block, kv_cache_id) = {
            let kv = self.kv_cache.lock();
            let bs = kv.block_size();
            ensure!(bs > 0, "KV cache block_size must be positive");
            let num_layers = kv.num_layers();
            let mut strides = Vec::with_capacity(num_layers);
            let mut per_block = 0usize;
            for l in 0..num_layers {
                let k_s = kv.k_block_stride_bytes_for_layer(l);
                let v_s = kv.v_block_stride_bytes_for_layer(l);
                per_block = per_block
                    .checked_add(k_s)
                    .and_then(|v| v.checked_add(v_s))
                    .ok_or_else(|| anyhow!("KV block stride overflow at layer {l}"))?;
                strides.push((k_s, v_s));
            }
            (bs, num_layers, strides, per_block, kv.cache_id())
        };

        ensure!(
            payload.num_kv_layers as usize == num_kv_layers,
            "prefix snapshot num_kv_layers mismatch: payload has {}, model has {num_kv_layers}",
            payload.num_kv_layers
        );
        ensure!(
            num_kv_layers > 0 && kv_bytes_per_block > 0,
            "prefix snapshot import requires at least one paged KV layer"
        );
        ensure!(
            !payload.kv_pages.is_empty()
                && payload.kv_pages.len().is_multiple_of(kv_bytes_per_block),
            "prefix snapshot kv_pages length {} is empty or not a multiple of per-block byte stride {kv_bytes_per_block}",
            payload.kv_pages.len()
        );
        let num_blocks = payload.kv_pages.len() / kv_bytes_per_block;
        let restored_tokens = num_blocks
            .checked_mul(bs)
            .ok_or_else(|| anyhow!("restored token count overflow"))?;
        if let Some(expected) = expected_tokens {
            ensure!(
                restored_tokens == expected,
                "prefix snapshot token count mismatch: payload has {restored_tokens} tokens, expected {expected}"
            );
        }

        // Validate QSA side-cache requirements before touching GPU memory.
        let qsa_layer_indices = self.qsa_side_cache_layer_indices();
        let require_qsa = self.config.qwen4_qsa && seq.qwen4_qsa_required;
        if require_qsa {
            ensure!(
                !qsa_layer_indices.is_empty() && !payload.qsa_selectors.is_empty(),
                "QSA-required sequence refused prefix snapshot without QSA selector pages"
            );
        }
        let qsa_sizes = if !payload.qsa_selectors.is_empty() {
            ensure!(
                !qsa_layer_indices.is_empty(),
                "prefix snapshot carries QSA selector bytes ({}) for a model without QSA side caches",
                payload.qsa_selectors.len()
            );
            let (raw_bytes, comp_bytes) =
                crate::layers::Qwen4QsaIndexer::swap_block_byte_sizes(bs)?;
            let expected_qsa = num_blocks
                .checked_mul(qsa_layer_indices.len())
                .and_then(|n| n.checked_mul(raw_bytes + comp_bytes))
                .ok_or_else(|| anyhow!("expected QSA byte count overflow"))?;
            ensure!(
                payload.qsa_selectors.len() == expected_qsa,
                "prefix snapshot qsa_selectors length mismatch: got {}, expected {expected_qsa}",
                payload.qsa_selectors.len()
            );
            Some((raw_bytes, comp_bytes))
        } else {
            None
        };

        // Validate GDN recurrent geometry before touching GPU memory.
        let num_ssm_layers = self.ssm_pool.num_ssm_layers;
        ensure!(
            payload.num_ssm_layers as usize == num_ssm_layers,
            "prefix snapshot num_ssm_layers mismatch: payload has {}, model has {num_ssm_layers}",
            payload.num_ssm_layers
        );
        let expected_h_bytes = num_ssm_layers
            .checked_mul(self.ssm_pool.h_bytes)
            .ok_or_else(|| anyhow!("expected GDN h_state byte count overflow"))?;
        let expected_conv_bytes = num_ssm_layers
            .checked_mul(self.ssm_pool.conv_bytes)
            .ok_or_else(|| anyhow!("expected GDN conv_state byte count overflow"))?;
        ensure!(
            payload.gdn_h_state.len() == expected_h_bytes,
            "prefix snapshot gdn_h_state length mismatch: got {}, expected {expected_h_bytes}",
            payload.gdn_h_state.len()
        );
        ensure!(
            payload.gdn_conv_state.len() == expected_conv_bytes,
            "prefix snapshot gdn_conv_state length mismatch: got {}, expected {expected_conv_bytes}",
            payload.gdn_conv_state.len()
        );
        let mut ssm_layer_count = 0usize;
        for (layer_idx, layer_state) in seq.layer_states.iter().enumerate() {
            if self.config.layer_type(layer_idx) != LayerType::LinearAttention {
                continue;
            }
            let ssm = layer_state
                .as_any()
                .downcast_ref::<SsmLayerState>()
                .ok_or_else(|| anyhow!("expected SsmLayerState at layer {layer_idx}"))?;
            ensure!(
                !ssm.h_state.is_null() && !ssm.conv_state.is_null(),
                "sequence has null GDN pointers at layer {layer_idx}"
            );
            ssm_layer_count += 1;
        }
        ensure!(
            ssm_layer_count == num_ssm_layers,
            "sequence SsmLayerState count ({ssm_layer_count}) disagrees with pool ({num_ssm_layers})"
        );

        // Validate PLE geometry before touching GPU memory.
        let (num_ple_layers, ple_stride) = self.ple_live_layer_count_and_stride();
        ensure!(
            payload.num_ple_layers as usize == num_ple_layers,
            "prefix snapshot num_ple_layers mismatch: payload has {}, model has {num_ple_layers}",
            payload.num_ple_layers
        );
        let expected_ple_bytes = num_ple_layers
            .checked_mul(ple_stride)
            .ok_or_else(|| anyhow!("expected PLE byte count overflow"))?;
        ensure!(
            payload.ple_conv_state.len() == expected_ple_bytes,
            "prefix snapshot ple_conv_state length mismatch: got {}, expected {expected_ple_bytes}",
            payload.ple_conv_state.len()
        );
        if num_ple_layers > 0 {
            self.check_ple_slot_in_bounds(seq.slot_idx)?;
        }

        let gpu = self.gpu.as_ref();
        let default_stream = gpu.default_stream();
        self.sync_secondary()?;
        gpu.synchronize(default_stream)?;

        // Phase 1: Allocate `num_blocks` physical KV blocks (evicting idle L1 blocks
        // if necessary) and upload KV + QSA side-cache pages. Roll back all newly
        // allocated blocks on any error.
        let allocated_blocks = {
            let mut kv = self.kv_cache.lock();
            if kv.num_free_blocks() < num_blocks {
                super::block_mgmt::evict_prefix_cache_until_free(
                    self.prefix_cache.as_ref(),
                    &mut kv,
                    num_blocks,
                );
            }
            if kv.num_free_blocks() < num_blocks {
                bail!(
                    "KV cache exhausted importing NVMe prefix snapshot: need {num_blocks} blocks, have {} free",
                    kv.num_free_blocks()
                );
            }
            let mut blocks = Vec::with_capacity(num_blocks);
            let upload_res: Result<()> = (|| {
                let mut cursor = 0usize;
                for _ in 0..num_blocks {
                    let block_idx = kv.alloc_block()?;
                    blocks.push(block_idx);
                    for (layer_idx, &(k_stride, v_stride)) in kv_strides.iter().enumerate() {
                        let k_data = &payload.kv_pages[cursor..cursor + k_stride];
                        cursor += k_stride;
                        let v_data = &payload.kv_pages[cursor..cursor + v_stride];
                        cursor += v_stride;
                        kv.write_block(layer_idx, block_idx, k_data, v_data, gpu)?;
                    }
                }
                if let Some((raw_bytes, comp_bytes)) = qsa_sizes {
                    let mut qsa_cursor = 0usize;
                    for &block_idx in &blocks {
                        for &layer_idx in &qsa_layer_indices {
                            let raw_buf =
                                &payload.qsa_selectors[qsa_cursor..qsa_cursor + raw_bytes];
                            qsa_cursor += raw_bytes;
                            let comp_buf =
                                &payload.qsa_selectors[qsa_cursor..qsa_cursor + comp_bytes];
                            qsa_cursor += comp_bytes;
                            self.layers[layer_idx]
                                .write_qsa_swap_block(block_idx, raw_buf, comp_buf, &kv, gpu)?;
                        }
                    }
                }
                Ok(())
            })();
            if let Err(err) = upload_res {
                if !blocks.is_empty() {
                    kv.free_blocks(&blocks);
                }
                return Err(err);
            }
            blocks
        };

        // Phase 2: Upload GDN recurrent state (canonical FP32) + PLE state.
        let recurrent_res: Result<()> = (|| {
            let mut ssm_idx = 0usize;
            let h_bytes = self.ssm_pool.h_bytes;
            let conv_bytes = self.ssm_pool.conv_bytes;
            for (layer_idx, layer_state) in seq.layer_states.iter_mut().enumerate() {
                if self.config.layer_type(layer_idx) != LayerType::LinearAttention {
                    continue;
                }
                let ssm = layer_state
                    .as_any_mut()
                    .downcast_mut::<SsmLayerState>()
                    .ok_or_else(|| anyhow!("expected SsmLayerState at layer {layer_idx}"))?;
                let h_slice = &payload.gdn_h_state[ssm_idx * h_bytes..(ssm_idx + 1) * h_bytes];
                let c_slice =
                    &payload.gdn_conv_state[ssm_idx * conv_bytes..(ssm_idx + 1) * conv_bytes];
                gpu.copy_h2d(h_slice, ssm.h_state)?;
                gpu.copy_h2d(c_slice, ssm.conv_state)?;
                ssm.h_is_f16 = false;
                ssm_idx += 1;
            }
            if num_ple_layers > 0 {
                self.import_live_ple_conv(seq.slot_idx, &payload.ple_conv_state)?;
            }
            self.discard_ple_prefetch_for_slot(seq.slot_idx);
            self.invalidate_rotary_graphs(seq.slot_idx)?;
            crate::layers::qwen4_qsa::prefill_fp8::invalidate_shadow_ends(kv_cache_id)?;
            self.advance_dflash_marconi_skip(seq, restored_tokens)?;
            if let Some(ps) = seq.proposer_state_alt.as_mut()
                && let Some(dstate) = ps
                    .as_any_mut()
                    .downcast_mut::<crate::layers::DflashProposerState>()
            {
                dstate.advance_marconi_skip(restored_tokens)?;
            }
            gpu.synchronize(default_stream)?;
            Ok(())
        })();

        if let Err(err) = recurrent_res {
            self.zero_sequence_recurrent_state_best_effort(seq, num_ple_layers);
            self.kv_cache.lock().free_blocks(&allocated_blocks);
            return Err(err);
        }

        seq.block_table = allocated_blocks;
        seq.seq_len = restored_tokens;
        seq.cached_prefix_tokens = restored_tokens;
        seq.marconi_skip_to = 0;
        Ok(restored_tokens)
    }

    /// Promote a freshly imported NVMe prefix (`prefix_tokens`, backed by
    /// `seq.block_table`) into the L1 [`PrefixCache`] + Marconi [`SsmSnapshotPool`]
    /// when L1 prefix caching is active, maintaining exact KV + RadixTree refcounts.
    pub(in crate::model) fn promote_imported_prefix_to_l1_dispatch(
        &self,
        seq: &mut SequenceState,
        prefix_tokens: &[u32],
        payload: &PrefixSnapshotPayload,
    ) -> Result<()> {
        if !self.prefix_cache.is_active() || self.tokens_have_vision_pad(prefix_tokens) {
            return Ok(());
        }
        let _salt = spark_runtime::prefix_cache::ScopedCacheSalt::enter(seq.cache_salt);
        let bs = self.kv_cache.lock().block_size();
        if bs == 0 || prefix_tokens.is_empty() || !prefix_tokens.len().is_multiple_of(bs) {
            return Ok(());
        }
        let num_blocks = prefix_tokens.len() / bs;
        ensure!(
            seq.block_table.len() >= num_blocks,
            "promote_imported_prefix_to_l1: block_table length {} < expected {num_blocks}",
            seq.block_table.len()
        );

        let existing_blocks = self
            .prefix_cache
            .acquire_full_blocks_quiet(prefix_tokens, bs);
        let shared_len = existing_blocks.len().min(num_blocks);
        let qsa_layer_indices = self.qsa_side_cache_layer_indices();
        let has_qsa_payload = !payload.qsa_selectors.is_empty() && !qsa_layer_indices.is_empty();
        let qsa_sizes = if has_qsa_payload {
            Some(crate::layers::Qwen4QsaIndexer::swap_block_byte_sizes(bs)?)
        } else {
            None
        };

        {
            let gpu = self.gpu.as_ref();
            let mut kv = self.kv_cache.lock();
            for (blk_ord, &existing_phys) in existing_blocks.iter().take(shared_len).enumerate() {
                let imported_phys = seq.block_table[blk_ord];
                if existing_phys != imported_phys {
                    if let Some((raw_bytes, comp_bytes)) = qsa_sizes {
                        let per_layer = raw_bytes + comp_bytes;
                        let base = blk_ord * qsa_layer_indices.len() * per_layer;
                        for (j, &layer_idx) in qsa_layer_indices.iter().enumerate() {
                            let off = base + j * per_layer;
                            let raw_buf = &payload.qsa_selectors[off..off + raw_bytes];
                            let comp_buf = &payload.qsa_selectors[off + raw_bytes..off + per_layer];
                            self.layers[layer_idx].write_qsa_swap_block(
                                existing_phys,
                                raw_buf,
                                comp_buf,
                                &kv,
                                gpu,
                            )?;
                        }
                    }
                    kv.inc_ref(existing_phys);
                    kv.free_block(imported_phys);
                    seq.block_table[blk_ord] = existing_phys;
                } else {
                    kv.inc_ref(existing_phys);
                }
            }
            // Pre-bump newly inserted cache blocks (`shared_len .. num_blocks`) so
            // `RadixTree` holds its own physical KV reference independent of whether
            // `seq` later finishes via `cache_sequence` or aborts via `free_sequence`.
            for &new_phys in &seq.block_table[shared_len..num_blocks] {
                kv.inc_ref(new_phys);
            }
        }

        // Save a Marconi SSM + PLE snapshot for L1 reuse on subsequent requests
        // when the GPU snapshot pool is enabled.
        let mut snap_saved: Option<usize> = None;
        let needs_marconi = self.ssm_snapshots.is_enabled()
            && (self.ssm_pool.num_ssm_layers > 0
                || !self.ssm_snapshots.ple_conv_layers.is_empty()
                || self.ssm_snapshots.slot_history.is_some());
        if needs_marconi && seq.slot_idx < self.ssm_pool.max_slots {
            let gpu = self.gpu.as_ref();
            let stream = gpu.default_stream();
            let mut attempt = self.ssm_snapshots.save(
                seq.slot_idx,
                seq.session_hash,
                false,
                &self.ssm_pool,
                gpu,
                stream,
            )?;
            if attempt.is_none() {
                let mut kv = self.kv_cache.lock();
                if self
                    .ssm_snapshots
                    .reclaim_from_cache(self.prefix_cache.as_ref(), &mut kv)
                {
                    drop(kv);
                    attempt = self.ssm_snapshots.save(
                        seq.slot_idx,
                        seq.session_hash,
                        false,
                        &self.ssm_pool,
                        gpu,
                        stream,
                    )?;
                }
            }
            if attempt.is_some() {
                gpu.synchronize(stream)?;
            }
            snap_saved = attempt;
        }

        let matched_tokens = shared_len * bs;
        if let Some(snap_id) = snap_saved {
            let (displaced, _acquired) =
                self.prefix_cache.insert_with_snapshot_and_noncausal_spans(
                    prefix_tokens,
                    &seq.block_table[..num_blocks],
                    &[],
                    bs,
                    snap_id,
                    seq.session_hash,
                    matched_tokens,
                    &[],
                );
            if let Some(old) = displaced {
                self.ssm_snapshots.free(old);
            }
        } else {
            let _acquired = self.prefix_cache.insert_with_noncausal_spans(
                prefix_tokens,
                &seq.block_table[..num_blocks],
                &[],
                bs,
                matched_tokens,
                &[],
            );
        }
        // Physical KV refs for `shared_len..num_blocks` were already bumped above
        // under the KV lock; drain the radix tree's adoption queue so a later
        // unrelated insert does not double-bump them.
        let _ = self.prefix_cache.take_newly_adopted_physical_blocks();
        if has_qsa_payload {
            self.prefix_cache.mark_blocks_qsa_populated(
                prefix_tokens,
                &seq.block_table[..num_blocks],
                bs,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "prefix_snapshot_tests.rs"]
mod tests;

#[cfg(test)]
mod expected_and_rollback_tests {
    use std::sync::Arc;

    use atlas_core::config::{LayerType, ModelConfig};
    use spark_runtime::buffers::BufferArena;
    use spark_runtime::gpu::mock::MockGpuBackend;
    use spark_runtime::gpu::{DevicePtr, GpuBackend};
    use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};
    use spark_runtime::prefix_cache::NoPrefixCaching;

    use super::super::ssm_snapshot::PleConvLayerBinding;
    use super::super::types::TransformerModel;
    use crate::layer::{
        EmptyLayerState, ForwardContext, LayerState, SsmLayerState, TransformerLayer,
    };
    use crate::layers::MtpQuantization;
    use crate::traits::Model;
    use crate::weight_map::DenseWeight;

    struct DummyLayer;

    impl TransformerLayer for DummyLayer {
        fn decode(
            &self,
            _hidden: DevicePtr,
            _residual: DevicePtr,
            _state: &mut dyn LayerState,
            _kv_cache: &mut PagedKvCache,
            _seq_len: usize,
            _block_table: &mut Vec<u32>,
            _disk_block_ids: &mut Vec<u32>,
            _disk_last_offloaded_per_layer: &mut Vec<u32>,
            _ctx: &ForwardContext,
            _stream: u64,
        ) -> anyhow::Result<()> {
            Ok(())
        }

        fn alloc_state(&self, _gpu: &dyn GpuBackend) -> anyhow::Result<Box<dyn LayerState>> {
            Ok(Box::new(EmptyLayerState))
        }
    }

    struct RollbackFixture {
        model: TransformerModel,
        gpu: Arc<MockGpuBackend>,
        ple_live: DevicePtr,
        ple_checkpoint: DevicePtr,
        ple_stride: usize,
    }

    fn build_fixture() -> RollbackFixture {
        let gpu = Arc::new(MockGpuBackend::new());
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "qwen3_next".to_string();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 128;
        cfg.moe_intermediate_size = 64;
        cfg.vocab_size = 128;
        cfg.num_hidden_layers = 4;
        cfg.layer_types = vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ];
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 16;
        cfg.linear_num_value_heads = 2;
        cfg.linear_num_key_heads = 2;
        cfg.linear_key_head_dim = 16;
        cfg.linear_value_head_dim = 16;
        cfg.linear_conv_kernel_dim = 4;
        cfg.hc_count = 0;
        cfg.hc_mult = 0;

        let max_seq_len = 256;
        let max_batch_size = 4;
        let block_size = 16;
        let num_kv_blocks = 16;

        let embed = DenseWeight {
            weight: gpu.alloc(cfg.vocab_size * cfg.hidden_size * 2).unwrap(),
        };
        let final_norm = DenseWeight {
            weight: gpu.alloc(cfg.hidden_size * 2).unwrap(),
        };
        let lm_head = DenseWeight {
            weight: gpu.alloc(cfg.vocab_size * cfg.hidden_size * 2).unwrap(),
        };
        let buffers = BufferArena::new(
            &cfg,
            128,
            max_seq_len,
            block_size,
            max_batch_size,
            gpu.as_ref(),
        )
        .unwrap();
        let kv_cfg = KvCacheConfig {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 16,
            block_size,
            dtype: KvCacheDtype::Bf16,
            layer_dtypes: vec![KvCacheDtype::Bf16, KvCacheDtype::Bf16],
            layer_dims: Vec::new(),
            cache_blocks_per_seq: None,
            subspace_rank: 0,
        };
        let kv_cache = PagedKvCache::new(kv_cfg, num_kv_blocks, gpu.as_ref()).unwrap();
        let layers: Vec<Box<dyn TransformerLayer>> = (0..4)
            .map(|_| Box::new(DummyLayer) as Box<dyn TransformerLayer>)
            .collect();

        let mut model = TransformerModel::new(
            cfg,
            embed,
            final_norm,
            None,
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            None,
            lm_head,
            None,
            layers,
            buffers,
            kv_cache,
            vec![],
            None,
            None,
            Arc::clone(&gpu) as Arc<dyn GpuBackend>,
            max_seq_len,
            max_batch_size,
            MtpQuantization::Bf16,
            false,
            Box::new(NoPrefixCaching),
            0,
            None,
            false,
            0,
            None,
            0,
            0,
        )
        .unwrap();

        let ple_stride = 128usize;
        let ple_live = gpu.alloc(ple_stride * max_batch_size).unwrap();
        let ple_checkpoint = gpu.alloc(ple_stride * max_batch_size).unwrap();
        let decode_ring_slots = model.ssm_snapshots.decode_ring_slots;
        model
            .ssm_snapshots
            .attach_ple_conv_layers(
                vec![PleConvLayerBinding {
                    conv_state: ple_live,
                    conv_checkpoint: ple_checkpoint,
                    max_slots: max_batch_size,
                }],
                ple_stride,
                decode_ring_slots,
                max_batch_size,
                0,
                gpu.as_ref(),
            )
            .unwrap();

        RollbackFixture {
            model,
            gpu,
            ple_live,
            ple_checkpoint,
            ple_stride,
        }
    }

    fn export_nonzero_32_token_payload(
        fx: &RollbackFixture,
    ) -> spark_storage::PrefixSnapshotPayload {
        let mut src = fx.model.alloc_sequence().unwrap();
        let b0 = fx.model.kv_cache.lock().alloc_block().unwrap();
        let b1 = fx.model.kv_cache.lock().alloc_block().unwrap();
        src.block_table = vec![b0, b1];
        src.tokens = (0..32).collect();
        src.prompt_len = 32;
        src.seq_len = 32;

        // Seed non-zero GDN h_state, conv_state, and PLE state.
        let h_fill = vec![0x5Au8; fx.model.ssm_pool.h_bytes];
        let c_fill = vec![0xA5u8; fx.model.ssm_pool.conv_bytes];
        for (layer_idx, ls) in src.layer_states.iter().enumerate() {
            if fx.model.config.layer_type(layer_idx) != LayerType::LinearAttention {
                continue;
            }
            let ssm = ls.as_any().downcast_ref::<SsmLayerState>().unwrap();
            fx.gpu.copy_h2d(&h_fill, ssm.h_state).unwrap();
            fx.gpu.copy_h2d(&c_fill, ssm.conv_state).unwrap();
        }
        let ple_fill = vec![0x3Cu8; fx.ple_stride];
        fx.gpu
            .copy_h2d(&ple_fill, fx.ple_live.offset(src.slot_idx * fx.ple_stride))
            .unwrap();

        let payload = fx
            .model
            .export_prefix_snapshot(&src, 32)
            .unwrap()
            .expect("32-token snapshot exported");
        fx.model.free_sequence(&mut src).unwrap();
        payload
    }

    #[test]
    fn expected_tokens_mismatch_fails_before_allocating_kv_or_mutating_state() {
        let fx = build_fixture();
        let payload = export_nonzero_32_token_payload(&fx);

        let mut dst = fx.model.alloc_sequence().unwrap();
        let free_before = fx.model.num_free_blocks();
        let memsets_before = fx.gpu.memset_count();

        let err = fx
            .model
            .import_prefix_snapshot_expected(&mut dst, &payload, Some(48))
            .expect_err("expected_tokens=48 must reject 32-token payload");
        assert!(
            format!("{err:#}").contains("token count mismatch"),
            "unexpected error: {err:#}"
        );
        assert!(dst.block_table.is_empty());
        assert_eq!(dst.seq_len, 0);
        assert_eq!(fx.model.num_free_blocks(), free_before);
        assert_eq!(
            fx.gpu.memset_count(),
            memsets_before,
            "rejection before Phase 1 must not touch GPU memory"
        );

        // Exact expected_tokens=32 succeeds cleanly.
        let restored = fx
            .model
            .import_prefix_snapshot_expected(&mut dst, &payload, Some(32))
            .unwrap();
        assert_eq!(restored, 32);
        fx.model.free_sequence(&mut dst).unwrap();
    }

    #[test]
    fn phase2_ssm_h2d_error_rezeros_mutated_ssm_layers_and_frees_kv_blocks() {
        let fx = build_fixture();
        let payload = export_nonzero_32_token_payload(&fx);

        let mut dst = fx.model.alloc_sequence().unwrap();
        let free_before = fx.model.num_free_blocks();

        // Corrupt the 2nd LinearAttention layer (index 2)'s conv_state pointer to an
        // unmapped device address so Phase 2 mutates layer 0 (h_state + conv_state) and
        // layer 2's h_state, then fails mid-Phase-2 on layer 2's conv_state H2D copy.
        let orig_l2_conv = {
            let ssm2 = dst.layer_states[2]
                .as_any_mut()
                .downcast_mut::<SsmLayerState>()
                .unwrap();
            let orig = ssm2.conv_state;
            ssm2.conv_state = DevicePtr(0xDEAD_BEE0);
            orig
        };

        let err = fx
            .model
            .import_prefix_snapshot_expected(&mut dst, &payload, Some(32))
            .expect_err("Phase-2 SSM H2D failure must propagate error");
        assert!(!format!("{err:#}").is_empty());
        assert!(dst.block_table.is_empty());
        assert_eq!(dst.seq_len, 0);
        assert_eq!(
            fx.model.num_free_blocks(),
            free_before,
            "all Phase-1 KV blocks must be returned on Phase-2 failure"
        );

        // Layer 0 h_state + conv_state and layer 2 h_state were mutated before the error;
        // rollback must leave every one of them completely zeroed.
        let ssm0 = dst.layer_states[0]
            .as_any()
            .downcast_ref::<SsmLayerState>()
            .unwrap();
        let mut got_h0 = vec![0xFFu8; fx.model.ssm_pool.h_bytes];
        let mut got_c0 = vec![0xFFu8; fx.model.ssm_pool.conv_bytes];
        fx.gpu.copy_d2h(ssm0.h_state, &mut got_h0).unwrap();
        fx.gpu.copy_d2h(ssm0.conv_state, &mut got_c0).unwrap();
        assert!(
            got_h0.iter().all(|&b| b == 0),
            "layer 0 h_state must be re-zeroed after Phase-2 rollback"
        );
        assert!(
            got_c0.iter().all(|&b| b == 0),
            "layer 0 conv_state must be re-zeroed after Phase-2 rollback"
        );

        let ssm2 = dst.layer_states[2]
            .as_any()
            .downcast_ref::<SsmLayerState>()
            .unwrap();
        let mut got_h2 = vec![0xFFu8; fx.model.ssm_pool.h_bytes];
        fx.gpu.copy_d2h(ssm2.h_state, &mut got_h2).unwrap();
        assert!(
            got_h2.iter().all(|&b| b == 0),
            "layer 2 h_state must be re-zeroed after Phase-2 rollback"
        );

        // Restore pointer before freeing sequence cleanly.
        dst.layer_states[2]
            .as_any_mut()
            .downcast_mut::<SsmLayerState>()
            .unwrap()
            .conv_state = orig_l2_conv;
        fx.model.free_sequence(&mut dst).unwrap();
    }

    #[test]
    fn phase2_ple_h2d_error_rezeros_all_ssm_and_ple_buffers() {
        let mut fx = build_fixture();
        let payload = export_nonzero_32_token_payload(&fx);

        let mut dst = fx.model.alloc_sequence().unwrap();
        let free_before = fx.model.num_free_blocks();

        // Corrupt PLE conv_checkpoint pointer so Phase 2 finishes uploading ALL SSM layers
        // and PLE live conv_state, then fails on PLE conv_checkpoint H2D copy.
        fx.model.ssm_snapshots.ple_conv_layers[0].conv_checkpoint = DevicePtr(0xDEAD_BEE0);

        let _err = fx
            .model
            .import_prefix_snapshot_expected(&mut dst, &payload, Some(32))
            .expect_err("Phase-2 PLE H2D failure must propagate error");
        assert!(dst.block_table.is_empty());
        assert_eq!(dst.seq_len, 0);
        assert_eq!(fx.model.num_free_blocks(), free_before);

        for layer_idx in [0usize, 2usize] {
            let ssm = dst.layer_states[layer_idx]
                .as_any()
                .downcast_ref::<SsmLayerState>()
                .unwrap();
            let mut got_h = vec![0xFFu8; fx.model.ssm_pool.h_bytes];
            let mut got_c = vec![0xFFu8; fx.model.ssm_pool.conv_bytes];
            fx.gpu.copy_d2h(ssm.h_state, &mut got_h).unwrap();
            fx.gpu.copy_d2h(ssm.conv_state, &mut got_c).unwrap();
            assert!(
                got_h.iter().all(|&b| b == 0) && got_c.iter().all(|&b| b == 0),
                "SSM layer {layer_idx} must be re-zeroed after PLE failure"
            );
        }

        let mut got_ple_live = vec![0xFFu8; fx.ple_stride];
        fx.gpu
            .copy_d2h(
                fx.ple_live.offset(dst.slot_idx * fx.ple_stride),
                &mut got_ple_live,
            )
            .unwrap();
        assert!(
            got_ple_live.iter().all(|&b| b == 0),
            "PLE live conv_state must be re-zeroed after PLE checkpoint H2D failure"
        );

        fx.model.ssm_snapshots.ple_conv_layers[0].conv_checkpoint = fx.ple_checkpoint;
        fx.model.free_sequence(&mut dst).unwrap();
    }
}
