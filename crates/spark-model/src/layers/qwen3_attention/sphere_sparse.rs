// SPDX-License-Identifier: AGPL-3.0-only

//! Opt-in `SphereIndex` zero-copy sparse decode & `128`-token mean-query
//! block-sparse prefill runtime sidecar for [`super::Qwen3AttentionLayer`].
//!
//! Strictly gated behind fail-closed environment variables (all default OFF):
//! - `ATLAS_SPHERE_SPARSE_ATTN` (`"0"` / `"1"`)
//! - `ATLAS_SPHERE_SPARSE_PREFILL` (`"0"` / `"1"`)
//! - `ATLAS_SPHERE_RESIDENT_TOKENS` (`2048` hybrid `< 24` layers, `4096` `>= 24` layers)

use std::sync::{Once, OnceLock};

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::PagedKvCache;

use crate::device_allocations::DeviceAllocations;
use crate::layers::ops::{
    self, KvHeadAggregation, SPHERE_BLOCK_SIZE, SPHERE_DEFAULT_BETA, SPHERE_DEFAULT_LOCAL_BLOCKS,
    SPHERE_DEFAULT_SINK_BLOCKS, SPHERE_PREFILL_DENSE_INITIAL_LAYERS, SPHERE_PREFILL_TILE_TOKENS,
    SphereIndexKernels, SpherePagedKDtype, SphereScoreBlocksArgs, SphereSelectBlockTableArgs,
    SphereSeqLenSource, SphereSparseEnvConfig, SphereTableSharing, SphereUpdatePagedKArgs,
    SphereUpdateScope,
};

use super::Qwen3AttentionLayer;

/// Maximum concurrent / speculative decode rows staged in per-layer scratch (`64` rows).
const MAX_SPHERE_DECODE_ROWS: usize = 64;

/// Number of `128`-token prefill query tiles planned per GPU mini-batch (`16 * 128 = 2,048` tokens).
pub(in crate::layers::qwen3_attention) const SPHERE_PREFILL_TILE_BATCH: usize = 16;

/// Trailing logical blocks refreshed per sequence during decode (`tail` + `tail - 1`).
const DECODE_TAIL_REFRESH_BLOCKS: u32 = 2;

/// Lazily allocated per-layer `SphereIndex` pool and static scratch buffers.
pub(in crate::layers::qwen3_attention) struct SphereSidecarArena {
    pub cache_id: u64,
    pub num_phys_blocks: u32,
    pub cap_blocks: u32,
    pub prefill_table_stride: u32,
    pub sphere_pool: DevicePtr,
    pub decode_scores: DevicePtr,
    pub decode_sparse_block_table: DevicePtr,
    pub decode_sparse_seq_lens: DevicePtr,
    pub prefill_q_bar: DevicePtr,
    pub prefill_scores: DevicePtr,
    pub prefill_tile_block_tables: DevicePtr,
}

/// Planned device tile batch emitted by [`Qwen3AttentionLayer::prepare_sphere_sparse_prefill_batch`].
#[derive(Clone, Copy, Debug)]
pub(in crate::layers::qwen3_attention) struct SpherePrefillBatchPlan {
    pub k_prior: u32,
    pub chunk_rem: u32,
    pub prefill_table_stride: u32,
    pub tile_block_tables_base: DevicePtr,
}

/// Per-layer `SphereIndex` runtime state attached when `ATLAS_SPHERE_*` is enabled.
pub(super) struct SphereSparseRuntime {
    env_cfg: SphereSparseEnvConfig,
    default_rotary_dim: u32,
    kernels: SphereIndexKernels,
    arena: OnceLock<SphereSidecarArena>,
}

impl SphereSparseRuntime {
    /// Resolve `ATLAS_SPHERE_*` strictly from the environment and probe kernels when enabled.
    ///
    /// Returns `Ok(None)` when both `ATLAS_SPHERE_SPARSE_ATTN` and
    /// `ATLAS_SPHERE_SPARSE_PREFILL` are `"0"` (or unset), or on Qwen4 QSA models.
    pub(super) fn from_env_for_model(
        gpu: &dyn GpuBackend,
        config: &atlas_core::config::ModelConfig,
    ) -> Result<Option<Self>> {
        let num_full_attn = ops::effective_full_attention_layers(config);
        let env_cfg = SphereSparseEnvConfig::from_env(num_full_attn)
            .map_err(|err| anyhow::anyhow!("{err}"))?;
        if !env_cfg.any_enabled() || config.is_qwen4_exp() {
            return Ok(None);
        }
        Ok(Some(Self {
            env_cfg,
            default_rotary_dim: config.rotary_dim() as u32,
            kernels: SphereIndexKernels::probe(gpu),
            arena: OnceLock::new(),
        }))
    }

    #[inline]
    #[must_use]
    pub(in crate::layers::qwen3_attention) const fn env_cfg(&self) -> SphereSparseEnvConfig {
        self.env_cfg
    }

    fn ensure_arena<'a>(
        &'a self,
        gpu: &dyn GpuBackend,
        kv_cache: &PagedKvCache,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        graph_capture: bool,
    ) -> Result<Option<&'a SphereSidecarArena>> {
        if let Some(existing) = self.arena.get() {
            ensure!(
                existing.cache_id == kv_cache.cache_id()
                    && existing.num_phys_blocks as usize == kv_cache.num_blocks(),
                "SphereIndex sidecar bound to cache_id={} ({} blocks), got cache_id={} ({} blocks)",
                existing.cache_id,
                existing.num_phys_blocks,
                kv_cache.cache_id(),
                kv_cache.num_blocks()
            );
            return Ok(Some(existing));
        }
        if graph_capture {
            // Never invoke cuMemAlloc inside an active CUDA graph capture region.
            return Ok(None);
        }

        let num_phys_blocks_usize = kv_cache.num_blocks();
        ensure!(
            num_phys_blocks_usize > 0,
            "SphereIndex requires non-empty PagedKvCache"
        );
        let num_phys_blocks = u32::try_from(num_phys_blocks_usize)
            .context("SphereIndex physical block count exceeds u32")?;
        let summary_bytes = ops::sphere_summary_bytes(head_dim as usize)?;
        let cap_blocks = self.env_cfg.resident_cap_blocks();
        let prefill_table_stride = num_phys_blocks.max(cap_blocks.saturating_add(16));

        let pool_bytes = num_phys_blocks_usize
            .checked_mul(num_kv_heads as usize)
            .and_then(|n| n.checked_mul(summary_bytes))
            .context("SphereIndex pool byte count overflow")?;
        let decode_scores_bytes = MAX_SPHERE_DECODE_ROWS
            .checked_mul(num_phys_blocks_usize)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .context("SphereIndex decode_scores byte count overflow")?;
        let decode_table_bytes = MAX_SPHERE_DECODE_ROWS
            .checked_mul(cap_blocks as usize)
            .and_then(|n| n.checked_mul(std::mem::size_of::<i32>()))
            .context("SphereIndex decode_sparse_block_table byte count overflow")?;
        let decode_seq_lens_bytes = MAX_SPHERE_DECODE_ROWS * std::mem::size_of::<i32>();

        let mut tx = DeviceAllocations::new(gpu);
        let sphere_pool = tx.alloc(pool_bytes)?;
        gpu.memset(sphere_pool, 0, pool_bytes)?;
        let decode_scores = tx.alloc(decode_scores_bytes)?;
        let decode_sparse_block_table = tx.alloc(decode_table_bytes)?;
        let decode_sparse_seq_lens = tx.alloc(decode_seq_lens_bytes)?;

        let (prefill_q_bar, prefill_scores, prefill_tile_block_tables) =
            if self.env_cfg.sparse_prefill.is_enabled() {
                let q_bar_bytes = SPHERE_PREFILL_TILE_BATCH
                    .checked_mul(num_q_heads as usize)
                    .and_then(|n| n.checked_mul(head_dim as usize))
                    .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
                    .context("SphereIndex prefill_q_bar byte count overflow")?;
                let p_scores_bytes = SPHERE_PREFILL_TILE_BATCH
                    .checked_mul(num_phys_blocks_usize)
                    .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                    .context("SphereIndex prefill_scores byte count overflow")?;
                let p_tables_bytes = SPHERE_PREFILL_TILE_BATCH
                    .checked_mul(prefill_table_stride as usize)
                    .and_then(|n| n.checked_mul(std::mem::size_of::<i32>()))
                    .context("SphereIndex prefill_tile_block_tables byte count overflow")?;
                (
                    tx.alloc(q_bar_bytes)?,
                    tx.alloc(p_scores_bytes)?,
                    tx.alloc(p_tables_bytes)?,
                )
            } else {
                (DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL)
            };
        tx.commit();

        let _ = self.arena.set(SphereSidecarArena {
            cache_id: kv_cache.cache_id(),
            num_phys_blocks,
            cap_blocks,
            prefill_table_stride,
            sphere_pool,
            decode_scores,
            decode_sparse_block_table,
            decode_sparse_seq_lens,
            prefill_q_bar,
            prefill_scores,
            prefill_tile_block_tables,
        });
        Ok(self.arena.get())
    }
}

impl Qwen3AttentionLayer {
    #[inline]
    #[must_use]
    fn sphere_layer_k_dtype(
        &self,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        d_rope: u32,
        block_size: u32,
    ) -> Option<SpherePagedKDtype> {
        if self.mla.is_some()
            || self.qwen4_qsa.is_some()
            || self.sliding_window.unwrap_or(0) > 0
            || block_size != SPHERE_BLOCK_SIZE
            || num_kv_heads == 0
            || num_q_heads == 0
            || !num_q_heads.is_multiple_of(num_kv_heads)
            || ops::validate_sphere_head_dims(head_dim as usize, d_rope as usize).is_err()
            || self.active_bitfp4_kv(head_dim, block_size).is_some()
        {
            return None;
        }
        SpherePagedKDtype::from_kv_dtype(self.kv_dtype)
    }

    #[inline]
    #[must_use]
    fn effective_d_rope_from_rt(&self, rt: &SphereSparseRuntime, head_dim: u32) -> u32 {
        let raw = self
            .rotary_dim_override
            .unwrap_or(rt.default_rotary_dim)
            .min(head_dim);
        raw & !1u32
    }

    #[inline]
    #[must_use]
    fn layer_nvfp4_data_bytes(num_kv_heads: u32, head_dim: u32) -> u64 {
        (SPHERE_BLOCK_SIZE as u64) * (num_kv_heads as u64) * (head_dim as u64) / 2
    }

    /// Summarize all paged K blocks touched by a prefill chunk `[write_start .. write_start + write_count)`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::layers::qwen3_attention) fn update_sphere_index_prefill_chunk(
        &self,
        gpu: &dyn GpuBackend,
        kv_cache: &PagedKvCache,
        block_table_dev: DevicePtr,
        write_start: usize,
        write_count: usize,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        stream: u64,
        graph_capture: bool,
    ) -> Result<()> {
        let Some(rt) = self.sphere_sparse.as_ref() else {
            return Ok(());
        };
        if write_count == 0 || block_table_dev.is_null() {
            return Ok(());
        }
        let d_rope = self.effective_d_rope_from_rt(rt, head_dim);
        let bs = kv_cache.block_size() as u32;
        let Some(k_dtype) =
            self.sphere_layer_k_dtype(num_q_heads, num_kv_heads, head_dim, d_rope, bs)
        else {
            return Ok(());
        };
        if !rt.kernels.decode_ready() {
            bail!(
                "ATLAS_SPHERE_SPARSE_* enabled on eligible layer {}, but sphere_index_sparse_sm120 kernels are missing; rebuild kernel bundle",
                self.attn_layer_idx
            );
        }
        let Some(arena) = rt.ensure_arena(
            gpu,
            kv_cache,
            num_q_heads,
            num_kv_heads,
            head_dim,
            graph_capture,
        )?
        else {
            return Ok(());
        };

        let end_pos = write_start
            .checked_add(write_count)
            .context("SphereIndex prefill write end_pos overflow")?;
        let end_pos_u32 = u32::try_from(end_pos).context("SphereIndex end_pos exceeds u32")?;
        let start_blk = u32::try_from(write_start / (SPHERE_BLOCK_SIZE as usize))
            .context("SphereIndex start_blk exceeds u32")?;
        let end_blk = end_pos_u32.div_ceil(SPHERE_BLOCK_SIZE);
        let num_blks = end_blk.saturating_sub(start_blk);
        if num_blks == 0 {
            return Ok(());
        }

        let (fp8_k_scale, _) = self.effective_fp8_scales();
        ops::launch_sphere_index_update_paged_k(
            gpu,
            rt.kernels.update_paged_k,
            &SphereUpdatePagedKArgs {
                k_cache: kv_cache.k_pool_ptr(self.attn_layer_idx),
                sphere_pool: arena.sphere_pool,
                block_tables: block_table_dev,
                num_seqs: 1,
                max_blocks_per_seq: arena.num_phys_blocks,
                num_kv_heads,
                head_dim,
                d_rope,
                k_dtype,
                fp8_k_scale,
                k_block_stride_bytes: kv_cache.k_block_stride_bytes_for_layer(self.attn_layer_idx)
                    as u64,
                nvfp4_data_bytes: Self::layer_nvfp4_data_bytes(num_kv_heads, head_dim),
                num_phys_blocks: arena.num_phys_blocks,
                scope: SphereUpdateScope::HostBlockRange {
                    start_logical_block: start_blk,
                    num_logical_blocks: num_blks,
                    fixed_seq_len: end_pos_u32,
                },
            },
            stream,
        )
    }

    /// Refresh trailing `SphereIndex` blocks for KV-only decode replay rows (`attention_forward_kv_only`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::layers::qwen3_attention) fn update_sphere_index_decode_tail(
        &self,
        gpu: &dyn GpuBackend,
        kv_cache: &PagedKvCache,
        block_tables_dev: DevicePtr,
        seq_lens_dev: DevicePtr,
        max_blocks_per_seq: u32,
        num_seqs: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        stream: u64,
        graph_capture: bool,
    ) -> Result<()> {
        let Some(rt) = self.sphere_sparse.as_ref() else {
            return Ok(());
        };
        if num_seqs == 0 || block_tables_dev.is_null() || seq_lens_dev.is_null() {
            return Ok(());
        }
        let d_rope = self.effective_d_rope_from_rt(rt, head_dim);
        let bs = kv_cache.block_size() as u32;
        let Some(k_dtype) =
            self.sphere_layer_k_dtype(num_q_heads, num_kv_heads, head_dim, d_rope, bs)
        else {
            return Ok(());
        };
        if !rt.kernels.decode_ready() {
            bail!(
                "ATLAS_SPHERE_SPARSE_* enabled on eligible layer {}, but sphere_index_sparse_sm120 kernels are missing; rebuild kernel bundle",
                self.attn_layer_idx
            );
        }
        let Some(arena) = rt.ensure_arena(
            gpu,
            kv_cache,
            num_q_heads,
            num_kv_heads,
            head_dim,
            graph_capture,
        )?
        else {
            return Ok(());
        };

        let (fp8_k_scale, _) = self.effective_fp8_scales();
        ops::launch_sphere_index_update_paged_k(
            gpu,
            rt.kernels.update_paged_k,
            &SphereUpdatePagedKArgs {
                k_cache: kv_cache.k_pool_ptr(self.attn_layer_idx),
                sphere_pool: arena.sphere_pool,
                block_tables: block_tables_dev,
                num_seqs,
                max_blocks_per_seq,
                num_kv_heads,
                head_dim,
                d_rope,
                k_dtype,
                fp8_k_scale,
                k_block_stride_bytes: kv_cache.k_block_stride_bytes_for_layer(self.attn_layer_idx)
                    as u64,
                nvfp4_data_bytes: Self::layer_nvfp4_data_bytes(num_kv_heads, head_dim),
                num_phys_blocks: arena.num_phys_blocks,
                scope: SphereUpdateScope::DeviceTailBlocks {
                    seq_lens_dev,
                    tail_blocks: DECODE_TAIL_REFRESH_BLOCKS,
                },
            },
            stream,
        )
    }

    /// Update trailing `SphereIndex` blocks and, when `ATLAS_SPHERE_SPARSE_ATTN=1`, return
    /// `(sparse_block_table, sparse_seq_lens, cap_blocks, capped_max_seq_len_host)` ready to
    /// feed directly into Flux's unmodified `paged_decode_attn_*` kernels with zero KV copies.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::layers::qwen3_attention) fn maybe_prepare_sphere_sparse_decode(
        &self,
        gpu: &dyn GpuBackend,
        q: DevicePtr,
        kv_cache: &PagedKvCache,
        block_table: DevicePtr,
        seq_lens: DevicePtr,
        max_blocks_per_seq: u32,
        num_seqs: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        q_stride: u32,
        kv_indirection: DevicePtr,
        max_seq_len_host: u32,
        stream: u64,
    ) -> Result<Option<(DevicePtr, DevicePtr, u32, u32)>> {
        let Some(rt) = self.sphere_sparse.as_ref() else {
            return Ok(None);
        };
        if !kv_indirection.is_null()
            || num_seqs == 0
            || block_table.is_null()
            || seq_lens.is_null()
            || self.high_speed_swap_engaged(kv_cache)
        {
            return Ok(None);
        }
        let d_rope = self.effective_d_rope_from_rt(rt, head_dim);
        let Some(k_dtype) =
            self.sphere_layer_k_dtype(num_q_heads, num_kv_heads, head_dim, d_rope, block_size)
        else {
            return Ok(None);
        };
        if !rt.kernels.decode_ready() {
            bail!(
                "ATLAS_SPHERE_SPARSE_ATTN=1 selected eligible layer {}, but sphere_index_sparse_sm120 kernels are missing; rebuild kernel bundle",
                self.attn_layer_idx
            );
        }
        let Some(arena) = rt.arena.get() else {
            return Ok(None);
        };
        ensure!(
            arena.cache_id == kv_cache.cache_id()
                && arena.num_phys_blocks as usize == kv_cache.num_blocks(),
            "SphereIndex decode arena cache mismatch"
        );

        let tail_refresh = DECODE_TAIL_REFRESH_BLOCKS.max(num_seqs.min(SPHERE_BLOCK_SIZE));
        let (fp8_k_scale, _) = self.effective_fp8_scales();
        ops::launch_sphere_index_update_paged_k(
            gpu,
            rt.kernels.update_paged_k,
            &SphereUpdatePagedKArgs {
                k_cache: kv_cache.k_pool_ptr(self.attn_layer_idx),
                sphere_pool: arena.sphere_pool,
                block_tables: block_table,
                num_seqs,
                max_blocks_per_seq,
                num_kv_heads,
                head_dim,
                d_rope,
                k_dtype,
                fp8_k_scale,
                k_block_stride_bytes: kv_cache.k_block_stride_bytes_for_layer(self.attn_layer_idx)
                    as u64,
                nvfp4_data_bytes: Self::layer_nvfp4_data_bytes(num_kv_heads, head_dim),
                num_phys_blocks: arena.num_phys_blocks,
                scope: SphereUpdateScope::DeviceTailBlocks {
                    seq_lens_dev: seq_lens,
                    tail_blocks: tail_refresh,
                },
            },
            stream,
        )?;

        if !rt.env_cfg().sparse_attn.is_enabled() || (num_seqs as usize) > MAX_SPHERE_DECODE_ROWS {
            return Ok(None);
        }

        let max_blocks_bound = max_blocks_per_seq.min(arena.num_phys_blocks);
        if max_blocks_bound == 0 {
            return Ok(None);
        }

        ops::launch_sphere_index_score_blocks(
            gpu,
            rt.kernels.score_blocks,
            &SphereScoreBlocksArgs {
                q,
                sphere_pool: arena.sphere_pool,
                block_tables: Some(block_table),
                scores_out: arena.decode_scores,
                num_rows: num_seqs,
                max_blocks_per_seq,
                score_stride: arena.num_phys_blocks,
                num_phys_blocks: arena.num_phys_blocks,
                num_q_heads,
                num_kv_heads,
                head_dim,
                d_rope,
                q_stride,
                beta: SPHERE_DEFAULT_BETA,
                agg: KvHeadAggregation::Sum,
                table_sharing: SphereTableSharing::PerRow,
                seq_len_source: SphereSeqLenSource::Device {
                    seq_lens_dev: seq_lens,
                    max_blocks_upper_bound: max_blocks_bound,
                },
            },
            stream,
        )?;

        ops::launch_sphere_index_select_block_table(
            gpu,
            rt.kernels.select_block_table,
            &SphereSelectBlockTableArgs {
                scores: arena.decode_scores,
                dense_block_tables: Some(block_table),
                sparse_block_tables: arena.decode_sparse_block_table,
                sparse_seq_lens: Some(arena.decode_sparse_seq_lens),
                num_rows: num_seqs,
                dense_table_stride: max_blocks_per_seq,
                sparse_table_stride: arena.cap_blocks,
                score_stride: arena.num_phys_blocks,
                resident_cap_blocks: arena.cap_blocks,
                sink_blocks: SPHERE_DEFAULT_SINK_BLOCKS,
                local_blocks: SPHERE_DEFAULT_LOCAL_BLOCKS,
                table_sharing: SphereTableSharing::PerRow,
                seq_len_source: SphereSeqLenSource::Device {
                    seq_lens_dev: seq_lens,
                    max_blocks_upper_bound: max_blocks_bound,
                },
                suffix_start_block: 0,
                suffix_max_blocks: 0,
            },
            stream,
        )?;

        static DECODE_ENGAGED: Once = Once::new();
        DECODE_ENGAGED.call_once(|| {
            tracing::info!(
                resident_tokens = rt.env_cfg().resident_tokens,
                cap_blocks = arena.cap_blocks,
                head_dim,
                d_rope,
                "ENGAGED ATLAS_SPHERE_SPARSE_ATTN: zero-copy SphereIndex sparse paged decode"
            );
        });

        let capped_host = if max_seq_len_host > 0 {
            max_seq_len_host.min(rt.env_cfg().resident_tokens)
        } else {
            0
        };
        Ok(Some((
            arena.decode_sparse_block_table,
            arena.decode_sparse_seq_lens,
            arena.cap_blocks,
            capped_host,
        )))
    }

    /// Check whether Breakthrough #5 (`128`-token mean-query block-sparse prefill) is active
    /// for `(seq_len_start, n, nq, nkv, hd, bs)` on this layer.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::layers::qwen3_attention) fn sphere_sparse_prefill_eligible(
        &self,
        kv_cache: &PagedKvCache,
        seq_len_start: usize,
        num_seqs: u32,
        n: u32,
        nq: u32,
        nkv: u32,
        hd: u32,
        bs: u32,
    ) -> Result<bool> {
        let Some(rt) = self.sphere_sparse.as_ref() else {
            return Ok(false);
        };
        if !rt.env_cfg().sparse_prefill.is_enabled()
            || self.attn_layer_idx < SPHERE_PREFILL_DENSE_INITIAL_LAYERS
            || self.high_speed_swap_engaged(kv_cache)
            || num_seqs != 1
            || n == 0
            || seq_len_start < (rt.env_cfg().resident_tokens as usize)
        {
            return Ok(false);
        }
        let d_rope = self.effective_d_rope_from_rt(rt, hd);
        if self.sphere_layer_k_dtype(nq, nkv, hd, d_rope, bs).is_none() {
            return Ok(false);
        }
        if !rt.kernels.prefill_ready() {
            bail!(
                "ATLAS_SPHERE_SPARSE_PREFILL=1 selected eligible layer {}, but sphere_index_sparse_sm120 kernels are missing; rebuild kernel bundle",
                self.attn_layer_idx
            );
        }
        Ok(true)
    }

    /// Launch `sphere_index_mean_pool_q_tiles_sm120` + `sphere_index_score_blocks_sm120` +
    /// `sphere_index_select_block_table_sm120` for one mini-batch of `batch_tiles` (`<= 16`)
    /// `128`-token prefill query tiles.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::layers::qwen3_attention) fn prepare_sphere_sparse_prefill_batch(
        &self,
        gpu: &dyn GpuBackend,
        kv_cache: &PagedKvCache,
        batch_q_ptr: DevicePtr,
        batch_tok_len: u32,
        batch_tiles: u32,
        seq_len_start: usize,
        kv_len: u32,
        dense_block_table_dev: DevicePtr,
        max_blocks_per_seq: u32,
        nq: u32,
        nkv: u32,
        hd: u32,
        stream: u64,
        graph_capture: bool,
    ) -> Result<Option<SpherePrefillBatchPlan>> {
        let Some(rt) = self.sphere_sparse.as_ref() else {
            return Ok(None);
        };
        let Some(arena) = rt.ensure_arena(gpu, kv_cache, nq, nkv, hd, graph_capture)? else {
            return Ok(None);
        };
        let d_rope = self.effective_d_rope_from_rt(rt, hd);
        let chunk_start_u32 = u32::try_from(seq_len_start)
            .context("SphereIndex prefill seq_len_start exceeds u32")?;
        let prior_sealed_blocks = chunk_start_u32 / SPHERE_BLOCK_SIZE;
        let prior_sealed_seq_len = prior_sealed_blocks * SPHERE_BLOCK_SIZE;
        let k_prior = prior_sealed_blocks.min(arena.cap_blocks);
        let chunk_rem = chunk_start_u32 % SPHERE_BLOCK_SIZE;
        let q_row_elems = nq * hd;

        let total_end_blk = kv_len.div_ceil(SPHERE_BLOCK_SIZE);
        let suffix_max_blocks = total_end_blk.saturating_sub(prior_sealed_blocks);
        ensure!(
            k_prior.saturating_add(suffix_max_blocks) <= arena.prefill_table_stride,
            "SphereIndex prefill tile block table exceeds allocated stride"
        );

        ops::launch_sphere_index_mean_pool_q_tiles(
            gpu,
            rt.kernels.mean_pool_q_tiles,
            batch_q_ptr,
            arena.prefill_q_bar,
            batch_tok_len,
            nq,
            hd,
            q_row_elems,
            SPHERE_PREFILL_TILE_TOKENS,
            stream,
        )?;

        ops::launch_sphere_index_score_blocks(
            gpu,
            rt.kernels.score_blocks,
            &SphereScoreBlocksArgs {
                q: arena.prefill_q_bar,
                sphere_pool: arena.sphere_pool,
                block_tables: Some(dense_block_table_dev),
                scores_out: arena.prefill_scores,
                num_rows: batch_tiles,
                max_blocks_per_seq,
                score_stride: arena.num_phys_blocks,
                num_phys_blocks: arena.num_phys_blocks,
                num_q_heads: nq,
                num_kv_heads: nkv,
                head_dim: hd,
                d_rope,
                q_stride: q_row_elems,
                beta: SPHERE_DEFAULT_BETA,
                agg: KvHeadAggregation::Sum,
                table_sharing: SphereTableSharing::SharedRowZero,
                seq_len_source: SphereSeqLenSource::FixedHost {
                    seq_len: prior_sealed_seq_len,
                },
            },
            stream,
        )?;

        ops::launch_sphere_index_select_block_table(
            gpu,
            rt.kernels.select_block_table,
            &SphereSelectBlockTableArgs {
                scores: arena.prefill_scores,
                dense_block_tables: Some(dense_block_table_dev),
                sparse_block_tables: arena.prefill_tile_block_tables,
                sparse_seq_lens: None,
                num_rows: batch_tiles,
                dense_table_stride: max_blocks_per_seq,
                sparse_table_stride: arena.prefill_table_stride,
                score_stride: arena.num_phys_blocks,
                resident_cap_blocks: arena.cap_blocks,
                sink_blocks: SPHERE_DEFAULT_SINK_BLOCKS,
                local_blocks: SPHERE_DEFAULT_LOCAL_BLOCKS,
                table_sharing: SphereTableSharing::SharedRowZero,
                seq_len_source: SphereSeqLenSource::FixedHost {
                    seq_len: prior_sealed_seq_len,
                },
                suffix_start_block: prior_sealed_blocks,
                suffix_max_blocks,
            },
            stream,
        )?;

        static PREFILL_ENGAGED: Once = Once::new();
        PREFILL_ENGAGED.call_once(|| {
            tracing::info!(
                layer = self.attn_layer_idx,
                resident_tokens = rt.env_cfg().resident_tokens,
                cap_blocks = arena.cap_blocks,
                tile_tokens = SPHERE_PREFILL_TILE_TOKENS,
                "ENGAGED ATLAS_SPHERE_SPARSE_PREFILL: 128-token mean-query SphereIndex block-sparse prefill"
            );
        });

        Ok(Some(SpherePrefillBatchPlan {
            k_prior,
            chunk_rem,
            prefill_table_stride: arena.prefill_table_stride,
            tile_block_tables_base: arena.prefill_tile_block_tables,
        }))
    }
}
