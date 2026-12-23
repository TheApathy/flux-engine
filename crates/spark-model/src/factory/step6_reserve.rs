// SPDX-License-Identifier: AGPL-3.0-only

//! Single shared Step-6 (`model-state-pools`) memory footprint planner for
//! Qwen4 (`qwen4_exp`), shared by:
//! - `factory::build::estimate_step6_state_reserve_bytes` (Step-5 KV sizing guard),
//! - `spark-server`'s `preflight_reserve` / `startup_ledger` / `fit_estimate`.
//!
//! Uses the exact same `ssm_has_mtp`, `checked_ssm_pool_geometry`,
//! `compact_spec_mode_with`, `ssm_decode_ring_enabled_for_env`, and
//! `checked_gdn_prefill_buffer_geometry_with` functions as
//! `TransformerModel::new` (`impl_a1.rs`), `SsmStatePool::new_with_mode`, and
//! `SsmSnapshotPool::new` so preflight, ledger, KV-sizing, and actual Step-6
//! allocations cannot drift out of sync.

use anyhow::{Context, Result};
use atlas_core::config::ModelConfig;

use crate::layer::Qwen4CrossSeqStaging;
use crate::layers::qwen4_ple::{QWEN4_PLE_HEADS, QWEN4_PLE_RECORD_BYTES};
use crate::layers::qwen4_ple_fused;
use crate::layers::qwen4_verify_lanes;
use crate::model::qwen4_lm_head_1bit;
use crate::model::ssm_pool_geometry::{
    CompactSpecModeInput, SsmMtpActiveInput, SsmPoolGeometryInput,
    checked_gdn_prefill_buffer_geometry_with, checked_ssm_pool_geometry,
    checked_ssm_speculative_geometry_with_uncap, compact_spec_mode_with,
    ssm_decode_ring_enabled_for_env, ssm_has_mtp,
};

const MIB: usize = 1024 * 1024;

/// Fixed margin added to the Qwen4 Step-6 KV-sizing reserve on top of modelled
/// device + pinned allocations to cover:
/// - small unmodelled Step-6 buffers (~17 MiB: PLE conv snapshots, MTP last-K
///   hidden capture, decode scratch),
/// - CUDA 2 MiB allocation granularity rounding (~127–223 MiB across ~82–129
///   small allocations),
/// - GB10 UMA host/driver page-table overhead (~78–267 MiB).
///
/// Verified against all four measured GB10 receipts:
/// - Flash-Next Dec 10 compact `batch=8`: requested `2,879.3 MiB`,
///   `MemAvailable` delta `3,320.3 MiB` -> reserve `3,422 MiB`.
/// - Flash-Next Dec 23 non-compact `batch=4` (`b0`/`b2`): requested `6,165.6 MiB`,
///   `MemAvailable` delta `6,410.2` / `6,370 MiB` -> reserve `6,708 MiB`.
/// - 35B official (`same-weights-int8`, DFlash `ni=17`, GDN prefill `520 MiB`):
///   requested `3,191.8 MiB`, `MemAvailable` delta `3,315.7 MiB` -> reserve `~3,708 MiB`.
/// - 35B `shapeA` (DFlash `ni=17`, `RELEASE_BF16_QKVZ=1`, 1-bit `84 MiB`):
///   requested `2,756.0 MiB`, `MemAvailable` delta `2,853.3 MiB` -> reserve `~3,272 MiB`.
pub const STEP6_QWEN4_OVERHEAD_MARGIN_BYTES: usize = 512 * MIB;

/// Inputs describing a Qwen4 launch for Step-6 (`model-state-pools`) sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4Step6ReserveInput {
    pub max_batch_size: usize,
    pub max_batch_tokens: usize,
    pub max_seq_len: usize,
    pub ssm_cache_slots: usize,
    pub mtp_active: SsmMtpActiveInput,
    pub ngram_speculative: bool,
    pub num_drafts: usize,
    pub wy17_lazy_commit: bool,
}

/// Per-component breakdown of Step-6 (`phase=model-state-pools`) allocations on
/// Qwen4 (`qwen4_exp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4Step6PoolsBreakdown {
    /// Active `SsmStatePool` device bytes (`checked_ssm_pool_geometry`).
    pub ssm_pool_bytes: usize,
    /// `SsmSnapshotPool` Marconi + decode-ring device bytes.
    pub ssm_snapshot_bytes: usize,
    /// GDN chunked-prefill buffers allocated in `TransformerModel::new`
    /// (`checked_gdn_prefill_buffer_geometry_with`: `0` when
    /// `ATLAS_QWEN4_RELEASE_BF16_QKVZ=1`; `520 MiB` on 35B when unset).
    /// Note: `spark-server` preflight already accounts for GDN two-phase buffers
    /// in its separate `gdn-two-phase-reserve` row — do not double-count there.
    pub gdn_prefill_buffers_bytes: usize,
    /// Qwen4 PLE prefill scratch (`Qwen4PlePrefillScratch::allocate`, device).
    pub ple_prefill_scratch_bytes: usize,
    /// Conservative upper bound on Qwen4 PLE prefill double-buffered pinned host
    /// staging (exact `47.1 MiB` for offloaded NVMe PLE on Flash-Next; resident
    /// GPU PLE on 35B pins `~6.0 MiB`).
    pub ple_prefill_pinned_bytes: usize,
    /// Qwen4 batched-K5 `Qwen4CrossSeqStaging` device bytes (allocated in `TransformerModel::new`).
    pub batched_k5_staging_bytes: usize,
    /// Qwen4 tiered 3-bit/1-bit LM-head index + verify scratch (`ATLAS_QWEN4_LMHEAD_1BIT_REFINE=1`).
    pub lm_head_1bit_bytes: usize,
    /// Margin for small misc buffers, CUDA 2 MiB rounding, and UMA overhead.
    pub overhead_margin_bytes: usize,
    /// Whether compact lazy-H SSM allocation is active.
    pub compact_lazy_h: bool,
}

impl Qwen4Step6PoolsBreakdown {
    /// Modelled GPU device allocations inside `phase=model-state-pools`.
    #[must_use]
    pub const fn requested_device_bytes(&self) -> usize {
        self.ssm_pool_bytes
            .saturating_add(self.ssm_snapshot_bytes)
            .saturating_add(self.gdn_prefill_buffers_bytes)
            .saturating_add(self.ple_prefill_scratch_bytes)
            .saturating_add(self.batched_k5_staging_bytes)
            .saturating_add(self.lm_head_1bit_bytes)
    }

    /// Conservative Step-6 UMA reserve used by Step-5 KV pool sizing so the
    /// 16 GiB UMA safety floor holds through `TransformerModel::new` + PLE
    /// prefill + 1-bit LM-head construction.
    #[must_use]
    pub const fn total_step6_reserve_bytes(&self) -> usize {
        self.requested_device_bytes()
            .saturating_add(self.ple_prefill_pinned_bytes)
            .saturating_add(self.overhead_margin_bytes)
    }
}

/// Exact Qwen4 PLE prefill device scratch bytes allocated by
/// `TransformerModel::initialize_qwen4_ple_prefill(max_batch_tokens)`.
pub fn qwen4_ple_prefill_scratch_bytes_with<F>(
    config: &ModelConfig,
    max_batch_tokens: usize,
    get_env: F,
) -> Result<usize>
where
    F: Fn(&str) -> Option<String>,
{
    if !config.is_qwen4_exp() || max_batch_tokens == 0 || config.hidden_size == 0 {
        return Ok(0);
    }
    if get_env("ATLAS_QWEN4_PLE_PREFILL_BATCH").as_deref() == Some("0") {
        return Ok(0);
    }
    let ple_embed = if config.ple_embed_dim > 0 {
        config.ple_embed_dim
    } else {
        config.hidden_size
    };
    let fused_env = qwen4_ple_fused::parse_selector(get_env(qwen4_ple_fused::SELECTOR).as_deref())
        .unwrap_or(true);
    let fused =
        fused_env && qwen4_ple_fused::check_geometry(config.hidden_size, config.hc_count).is_ok();
    let extents = qwen4_ple_fused::scratch_extents(
        max_batch_tokens,
        QWEN4_PLE_HEADS,
        QWEN4_PLE_RECORD_BYTES,
        ple_embed,
        config.residual_width(),
        fused,
    )
    .map_err(anyhow::Error::msg)?;
    Ok(qwen4_ple_fused::total_bytes(&extents))
}

/// Process-env wrapper around [`qwen4_ple_prefill_scratch_bytes_with`].
pub fn qwen4_ple_prefill_scratch_bytes(
    config: &ModelConfig,
    max_batch_tokens: usize,
) -> Result<usize> {
    qwen4_ple_prefill_scratch_bytes_with(config, max_batch_tokens, |name| std::env::var(name).ok())
}

/// Conservative upper bound on double-buffered pinned host staging allocated by
/// `initialize_qwen4_ple_prefill`: `2 * max_batch_tokens * 16 * (90 record + 4 f32 scale)`.
///
/// Exact for offloaded NVMe PLE (`47.1 MiB` on Flash-Next at `16,424` tokens);
/// resident GPU PLE (e.g. `Qwen4-35B-A3B`) stages 12-byte selection records and
/// pins `~6.0 MiB`, so this upper bound is conservative without under-reserving.
#[must_use]
pub fn qwen4_ple_prefill_pinned_bytes_with<F>(
    config: &ModelConfig,
    max_batch_tokens: usize,
    get_env: F,
) -> usize
where
    F: Fn(&str) -> Option<String>,
{
    if !config.is_qwen4_exp() || max_batch_tokens == 0 || config.hidden_size == 0 {
        return 0;
    }
    if get_env("ATLAS_QWEN4_PLE_PREFILL_BATCH").as_deref() == Some("0") {
        return 0;
    }
    let bytes_per_head_row = QWEN4_PLE_RECORD_BYTES.saturating_add(std::mem::size_of::<f32>());
    max_batch_tokens
        .saturating_mul(QWEN4_PLE_HEADS)
        .saturating_mul(bytes_per_head_row)
        .saturating_mul(2)
}

/// Exact device bytes allocated by `initialize_qwen4_lm_head_1bit()` when
/// `ATLAS_QWEN4_LMHEAD_1BIT_REFINE` is enabled.
#[must_use]
pub fn qwen4_lm_head_1bit_bytes_with<F>(config: &ModelConfig, get_env: F) -> usize
where
    F: Fn(&str) -> Option<String>,
{
    if !config.is_qwen4_exp() {
        return 0;
    }
    let enabled = get_env(qwen4_lm_head_1bit::LMHEAD_1BIT_REFINE_ENV)
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"));
    if !enabled {
        return 0;
    }
    qwen4_lm_head_1bit::estimated_device_bytes(config.vocab_size, config.hidden_size)
}

/// Process-env wrapper around [`qwen4_lm_head_1bit_bytes_with`].
#[must_use]
pub fn qwen4_lm_head_1bit_bytes(config: &ModelConfig) -> usize {
    if !config.is_qwen4_exp() || !qwen4_lm_head_1bit::enabled() {
        return 0;
    }
    qwen4_lm_head_1bit::estimated_device_bytes(config.vocab_size, config.hidden_size)
}

/// Exact `Qwen4CrossSeqStaging` device bytes allocated inside `TransformerModel::new`
/// when batched-K5 verify lanes (`lanes > 1`) are enabled.
pub fn qwen4_batched_k5_staging_bytes_with<F>(
    config: &ModelConfig,
    max_batch_size: usize,
    speculative: bool,
    dflash: bool,
    self_speculative: bool,
    ngram_speculative: bool,
    get_env: F,
) -> Result<usize>
where
    F: Fn(&str) -> Option<String>,
{
    if !config.is_qwen4_exp() {
        return Ok(0);
    }
    let batched = get_env("ATLAS_QWEN4_BATCHED_K5").as_deref().map(str::trim) == Some("1");
    let batched_spec = (speculative || dflash) && !self_speculative && !ngram_speculative;
    let lanes = qwen4_verify_lanes::lanes_for(batched && batched_spec, max_batch_size)?;
    if lanes > 1 {
        Qwen4CrossSeqStaging::total_bytes_for(config)
    } else {
        Ok(0)
    }
}

/// Pure, env-injected single source of truth for Qwen4 Step-6 (`model-state-pools`)
/// allocations, sharing `ssm_has_mtp`, `checked_ssm_pool_geometry`,
/// `compact_spec_mode_with`, `ssm_decode_ring_enabled_for_env`, and
/// `checked_gdn_prefill_buffer_geometry_with` with `TransformerModel::new`,
/// `SsmStatePool::new_with_mode`, and `SsmSnapshotPool::new`.
pub fn qwen4_step6_pools_breakdown_with<F>(
    config: &ModelConfig,
    input: Qwen4Step6ReserveInput,
    get_env: F,
) -> Result<Qwen4Step6PoolsBreakdown>
where
    F: Fn(&str) -> Option<String>,
{
    if !config.is_qwen4_exp() {
        return Ok(Qwen4Step6PoolsBreakdown::default());
    }
    let num_ssm_layers = config.num_ssm_layers();
    let has_mtp = ssm_has_mtp(input.mtp_active) || input.ngram_speculative;
    let dflash_enabled = input.mtp_active.dflash_enabled;
    let dflash_min_drafts = if dflash_enabled {
        crate::layers::QWEN4_HYBRID_MAX_ROWS.saturating_sub(1)
    } else {
        0
    };
    let geometry_num_drafts = input.num_drafts.max(dflash_min_drafts);
    let requested_ddtree_capacity =
        get_env("ATLAS_DDTREE_MAX_NODES").and_then(|s| s.trim().parse::<usize>().ok());
    let uncap_tree = get_env("ATLAS_DDTREE_UNCAP").as_deref() == Some("1");
    let spec_geom = checked_ssm_speculative_geometry_with_uncap(
        has_mtp,
        dflash_enabled,
        geometry_num_drafts,
        requested_ddtree_capacity,
        uncap_tree,
    )?;
    let compact_mode = compact_spec_mode_with(
        CompactSpecModeInput {
            is_qwen4_exp: true,
            has_loop_config: config.loop_config.is_some(),
            native_mtp_active: input.mtp_active.has_qwen4_mtp_proposer,
            dflash_enabled,
            self_speculative: input.mtp_active.self_speculative,
            ngram_speculative: input.ngram_speculative,
            num_intermediates: spec_geom.num_intermediates,
        },
        &get_env,
    );
    let pool_geom = checked_ssm_pool_geometry(
        SsmPoolGeometryInput::from_config(
            config,
            input.max_batch_size,
            has_mtp,
            spec_geom.num_intermediates,
            input.wy17_lazy_commit,
        )?
        .with_compact_spec_mode_with(config, compact_mode, &get_env),
    )?;

    let explicit_ring =
        get_env("FLUX_SSM_DECODE_RING").or_else(|| get_env("ATLAS_SSM_DECODE_RING"));
    let decode_ring_enabled =
        ssm_decode_ring_enabled_for_env(explicit_ring.as_deref(), true, input.max_batch_size)?;
    let decode_ring_slots = if num_ssm_layers > 0 && decode_ring_enabled {
        (atlas_kernels::ROLLBACK_RESTEER_CAP as usize)
            .checked_add(1)
            .context("Step-6 decode ring slot count overflow")?
    } else {
        0
    };
    let snapshot_slots = input
        .ssm_cache_slots
        .checked_add(
            input
                .max_batch_size
                .checked_mul(decode_ring_slots)
                .context("Step-6 decode ring region overflow")?,
        )
        .context("Step-6 snapshot slot count overflow")?;
    let ssm_snapshot_bytes = if num_ssm_layers > 0 && snapshot_slots > 0 {
        let per_layer = pool_geom
            .h_bytes
            .checked_add(pool_geom.conv_bytes)
            .context("Step-6 SSM per-layer bytes overflow")?;
        snapshot_slots
            .checked_mul(num_ssm_layers)
            .and_then(|n| n.checked_mul(per_layer))
            .context("Step-6 SSM snapshot bytes overflow")?
    } else {
        0
    };

    let gdn_prefill_buffers_bytes = checked_gdn_prefill_buffer_geometry_with(
        config,
        input.max_batch_tokens,
        input.max_seq_len,
        &get_env,
    )?
    .total_bytes;
    let ple_prefill_scratch_bytes =
        qwen4_ple_prefill_scratch_bytes_with(config, input.max_batch_tokens, &get_env)?;
    let ple_prefill_pinned_bytes =
        qwen4_ple_prefill_pinned_bytes_with(config, input.max_batch_tokens, &get_env);
    let batched_k5_staging_bytes = qwen4_batched_k5_staging_bytes_with(
        config,
        input.max_batch_size,
        input.mtp_active.has_qwen4_mtp_proposer || input.mtp_active.use_native_mtp,
        dflash_enabled,
        input.mtp_active.self_speculative,
        input.ngram_speculative,
        &get_env,
    )?;
    let lm_head_1bit_bytes = qwen4_lm_head_1bit_bytes_with(config, &get_env);

    Ok(Qwen4Step6PoolsBreakdown {
        ssm_pool_bytes: pool_geom.total_bytes,
        ssm_snapshot_bytes,
        gdn_prefill_buffers_bytes,
        ple_prefill_scratch_bytes,
        ple_prefill_pinned_bytes,
        batched_k5_staging_bytes,
        lm_head_1bit_bytes,
        overhead_margin_bytes: STEP6_QWEN4_OVERHEAD_MARGIN_BYTES,
        compact_lazy_h: pool_geom.compact_lazy_h,
    })
}

/// Process-env wrapper around [`qwen4_step6_pools_breakdown_with`].
pub fn qwen4_step6_pools_breakdown(
    config: &ModelConfig,
    input: Qwen4Step6ReserveInput,
) -> Result<Qwen4Step6PoolsBreakdown> {
    qwen4_step6_pools_breakdown_with(config, input, |name| std::env::var(name).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_core::config::LayerType;
    use std::collections::HashMap;

    fn flash_next_config() -> ModelConfig {
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "qwen4_exp".to_string();
        cfg.hidden_size = 2_560;
        cfg.vocab_size = 248_077;
        cfg.num_attention_heads = 24;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 256;
        cfg.hc_count = 4;
        cfg.ple_embed_dim = 2_560;
        cfg.qwen4_qsa = true;
        cfg.linear_num_key_heads = 16;
        cfg.linear_key_head_dim = 128;
        cfg.linear_num_value_heads = 48;
        cfg.linear_value_head_dim = 128;
        cfg.linear_conv_kernel_dim = 4;
        assert_eq!(cfg.num_ssm_layers(), 36);
        cfg
    }

    fn qwen4_35b_config() -> ModelConfig {
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "qwen4_exp".to_string();
        cfg.num_hidden_layers = 40;
        cfg.layer_types = (0..40)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    LayerType::FullAttention
                } else {
                    LayerType::LinearAttention
                }
            })
            .collect();
        cfg.hidden_size = 2_048;
        cfg.vocab_size = 248_077;
        cfg.num_attention_heads = 16;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 256;
        cfg.hc_count = 4;
        cfg.ple_embed_dim = 2_048;
        cfg.qwen4_qsa = true;
        cfg.linear_num_key_heads = 16;
        cfg.linear_key_head_dim = 128;
        cfg.linear_num_value_heads = 32;
        cfg.linear_value_head_dim = 128;
        cfg.linear_conv_kernel_dim = 4;
        assert_eq!(cfg.num_ssm_layers(), 30);
        assert_eq!(cfg.num_attention_layers(), 10);
        cfg
    }

    fn env_map(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key: &str| map.get(key).cloned()
    }

    const FLASH_NEXT_COMPACT_ENV: &[(&str, &str)] = &[
        ("ATLAS_QWEN4_K5_HYBRID", "1"),
        ("ATLAS_QWEN4_K5_BATCH_SSM", "1"),
        ("ATLAS_QWEN4_K5_BATCH_GDN", "1"),
        ("ATLAS_QWEN4_HYBRID_ALL_K", "1"),
        ("ATLAS_QWEN4_BATCHED_K5", "1"),
        ("ATLAS_QWEN4_PLE_PREFILL_BATCH", "1"),
        ("ATLAS_QWEN4_PLE_PREFILL_FUSED", "1"),
        ("ATLAS_QWEN4_RELEASE_BF16_QKVZ", "1"),
    ];

    fn native_mtp_active() -> SsmMtpActiveInput {
        SsmMtpActiveInput {
            has_qwen4_mtp_proposer: true,
            ..Default::default()
        }
    }

    #[test]
    fn dec10_compact_batch8_reserve_covers_measured_requested_and_memavail_receipts() {
        // Measured Dec 10 `smb_q38fn_certified_v2` (compact_h=true, batch=8, ssm_slots=8,
        // max_batch_tokens=16424, RELEASE_BF16_QKVZ=1, 1-bit LM-head off):
        //   STARTUP_ALLOC_RECEIPT phase=model-state-pools
        //     requested_mib=2879.3  net_mib=2927.0  mem_available_delta_mib=3320.3
        let cfg = flash_next_config();
        let b = qwen4_step6_pools_breakdown_with(
            &cfg,
            Qwen4Step6ReserveInput {
                max_batch_size: 8,
                max_batch_tokens: 16_424,
                max_seq_len: 270_336,
                ssm_cache_slots: 8,
                mtp_active: native_mtp_active(),
                ngram_speculative: false,
                num_drafts: 4,
                wy17_lazy_commit: false,
            },
            env_map(FLASH_NEXT_COMPACT_ENV),
        )
        .unwrap();

        assert!(b.compact_lazy_h);
        assert_eq!(b.ssm_pool_bytes / MIB, 1361);
        assert_eq!(b.ssm_snapshot_bytes / MIB, 909);
        assert_eq!(b.gdn_prefill_buffers_bytes, 0);
        assert_eq!(b.ple_prefill_scratch_bytes, 529_772_544); // exact 505.23 MiB receipt
        assert_eq!(b.ple_prefill_pinned_bytes, 49_403_392); // exact 47.11 MiB receipt
        assert_eq!(b.batched_k5_staging_bytes / MIB, 86);
        assert_eq!(b.lm_head_1bit_bytes, 0);

        let measured_requested_bytes = 2_880 * MIB;
        let measured_memavail_delta_bytes = 3_321 * MIB;
        assert!(
            b.total_step6_reserve_bytes() >= measured_requested_bytes,
            "reserve {} MiB must cover requested receipt 2880 MiB",
            b.total_step6_reserve_bytes() / MIB
        );
        assert!(
            b.total_step6_reserve_bytes() >= measured_memavail_delta_bytes,
            "reserve {} MiB must cover actual MemAvailable fall 3321 MiB",
            b.total_step6_reserve_bytes() / MIB
        );
        assert!(
            b.total_step6_reserve_bytes() < 3_600 * MIB,
            "compact batch=8 reserve unexpectedly large: {} MiB",
            b.total_step6_reserve_bytes() / MIB
        );
    }

    #[test]
    fn dec23_noncompact_batch4_reserve_covers_measured_b0_b2_receipts() {
        // Measured Dec 23 `b0_qtip34_base` / `b2` (compact_h=false because K5_BATCH_SSM/GDN
        // were omitted, batch=4, ssm_slots=8, max_batch_tokens=16404, RELEASE_BF16_QKVZ=1,
        // 1-bit LM-head ON):
        //   STARTUP_ALLOC_RECEIPT phase=model-state-pools
        //     requested_mib=6165.6  net_mib=6222.9  mem_available_delta_mib=6410.2 (b2: 6370)
        let cfg = flash_next_config();
        let noncompact_env = [
            ("ATLAS_QWEN4_K5_HYBRID", "1"),
            ("ATLAS_QWEN4_HYBRID_ALL_K", "1"),
            ("ATLAS_QWEN4_BATCHED_K5", "1"),
            ("ATLAS_QWEN4_PLE_PREFILL_BATCH", "1"),
            ("ATLAS_QWEN4_PLE_PREFILL_FUSED", "1"),
            ("ATLAS_QWEN4_LMHEAD_1BIT_REFINE", "1"),
            ("ATLAS_QWEN4_RELEASE_BF16_QKVZ", "1"),
        ];
        let b = qwen4_step6_pools_breakdown_with(
            &cfg,
            Qwen4Step6ReserveInput {
                max_batch_size: 4,
                max_batch_tokens: 16_404,
                max_seq_len: 65_536,
                ssm_cache_slots: 8,
                mtp_active: native_mtp_active(),
                ngram_speculative: false,
                num_drafts: 4,
                wy17_lazy_commit: false,
            },
            env_map(&noncompact_env),
        )
        .unwrap();

        assert!(!b.compact_lazy_h);
        assert_eq!(b.ssm_pool_bytes / MIB, 4545);
        assert_eq!(b.ssm_snapshot_bytes / MIB, 909);
        assert_eq!(b.gdn_prefill_buffers_bytes, 0);
        assert_eq!(b.ple_prefill_scratch_bytes, 529_127_424); // exact 504.61 MiB receipt
        assert_eq!(b.ple_prefill_pinned_bytes, 49_343_232); // exact 47.06 MiB receipt
        assert_eq!(b.batched_k5_staging_bytes / MIB, 86);
        assert_eq!(b.lm_head_1bit_bytes / MIB, 104);

        let measured_requested_bytes = 6_166 * MIB;
        let measured_memavail_delta_bytes = 6_411 * MIB;
        assert!(
            b.total_step6_reserve_bytes() >= measured_requested_bytes,
            "reserve {} MiB must cover requested receipt 6166 MiB",
            b.total_step6_reserve_bytes() / MIB
        );
        assert!(
            b.total_step6_reserve_bytes() >= measured_memavail_delta_bytes,
            "reserve {} MiB must cover actual MemAvailable fall 6411 MiB",
            b.total_step6_reserve_bytes() / MIB
        );
    }

    #[test]
    fn qwen4_35b_official_and_shape_a_reserves_cover_real_receipts() {
        // Real Qwen4-35B-A3B receipts (30 SSM layers, DFlash ni=17, compact=true,
        // batch=8, ssm_cache_slots=16, max_batch_tokens=16512):
        //   1. Official same-weights-int8 (GDN prefill buffers ON = 520 MiB, 1-bit OFF):
        //      requested_mib=3191.8, mem_available_delta_mib=3315.7
        //   2. shapeA (RELEASE_BF16_QKVZ=1 -> GDN prefill 0, 1-bit ON = 84.22 MiB):
        //      requested_mib=2756.0, mem_available_delta_mib=2853.3
        let cfg = qwen4_35b_config();
        let dflash_input = Qwen4Step6ReserveInput {
            max_batch_size: 8,
            max_batch_tokens: 16_512,
            max_seq_len: 270_336,
            ssm_cache_slots: 16,
            mtp_active: SsmMtpActiveInput {
                dflash_enabled: true,
                ..Default::default()
            },
            ngram_speculative: false,
            num_drafts: 15,
            wy17_lazy_commit: false,
        };

        let official = qwen4_step6_pools_breakdown_with(
            &cfg,
            dflash_input,
            env_map(&[
                ("ATLAS_QWEN4_K5_HYBRID", "1"),
                ("ATLAS_QWEN4_K5_BATCH_SSM", "1"),
                ("ATLAS_QWEN4_K5_BATCH_GDN", "1"),
                ("ATLAS_QWEN4_HYBRID_ALL_K", "1"),
                ("ATLAS_QWEN4_BATCHED_K5", "1"),
                ("ATLAS_QWEN4_PLE_PREFILL_BATCH", "1"),
                ("ATLAS_QWEN4_PLE_PREFILL_FUSED", "1"),
            ]),
        )
        .unwrap();
        assert!(official.compact_lazy_h);
        assert_eq!(official.ssm_pool_bytes / MIB, 1129);
        assert_eq!(official.ssm_snapshot_bytes / MIB, 1020);
        assert_eq!(official.ple_prefill_scratch_bytes, 431_161_344); // exact 411.19 MiB receipt
        assert_eq!(official.gdn_prefill_buffers_bytes / MIB, 520); // exact 520 MiB receipt
        assert_eq!(official.lm_head_1bit_bytes, 0);
        assert!(
            official.total_step6_reserve_bytes() >= 3_192 * MIB,
            "official 35B reserve {} MiB < requested receipt 3192 MiB",
            official.total_step6_reserve_bytes() / MIB
        );
        assert!(
            official.total_step6_reserve_bytes() >= 3_316 * MIB,
            "official 35B reserve {} MiB < actual fall 3316 MiB",
            official.total_step6_reserve_bytes() / MIB
        );

        let shape_a = qwen4_step6_pools_breakdown_with(
            &cfg,
            dflash_input,
            env_map(&[
                ("ATLAS_QWEN4_K5_HYBRID", "1"),
                ("ATLAS_QWEN4_K5_BATCH_SSM", "1"),
                ("ATLAS_QWEN4_K5_BATCH_GDN", "1"),
                ("ATLAS_QWEN4_HYBRID_ALL_K", "1"),
                ("ATLAS_QWEN4_BATCHED_K5", "1"),
                ("ATLAS_QWEN4_PLE_PREFILL_BATCH", "1"),
                ("ATLAS_QWEN4_PLE_PREFILL_FUSED", "1"),
                ("ATLAS_QWEN4_RELEASE_BF16_QKVZ", "1"),
                ("ATLAS_QWEN4_LMHEAD_1BIT_REFINE", "1"),
            ]),
        )
        .unwrap();
        assert!(shape_a.compact_lazy_h);
        assert_eq!(shape_a.ssm_pool_bytes / MIB, 1129);
        assert_eq!(shape_a.ssm_snapshot_bytes / MIB, 1020);
        assert_eq!(shape_a.ple_prefill_scratch_bytes, 431_161_344);
        assert_eq!(shape_a.gdn_prefill_buffers_bytes, 0);
        assert_eq!(shape_a.lm_head_1bit_bytes / MIB, 84);
        assert!(
            shape_a.total_step6_reserve_bytes() >= 2_756 * MIB,
            "shapeA 35B reserve {} MiB < requested receipt 2756 MiB",
            shape_a.total_step6_reserve_bytes() / MIB
        );
        assert!(
            shape_a.total_step6_reserve_bytes() >= 2_854 * MIB,
            "shapeA 35B reserve {} MiB < actual fall 2854 MiB",
            shape_a.total_step6_reserve_bytes() / MIB
        );
        // Official minus shapeA equals +520 MiB GDN prefill minus 84 MiB 1-bit head (~436 MiB).
        let diff_mib = (official.requested_device_bytes() - shape_a.requested_device_bytes()) / MIB;
        assert_eq!(diff_mib, 435);
    }

    #[test]
    fn quant_self_verify_and_multi_rank_worker_activate_speculative_ssm_reserve() {
        let cfg = flash_next_config();
        let no_spec = qwen4_step6_pools_breakdown_with(
            &cfg,
            Qwen4Step6ReserveInput {
                max_batch_size: 4,
                max_batch_tokens: 16_384,
                max_seq_len: 65_536,
                ssm_cache_slots: 8,
                mtp_active: SsmMtpActiveInput::default(),
                ngram_speculative: false,
                num_drafts: 4,
                wy17_lazy_commit: false,
            },
            env_map(FLASH_NEXT_COMPACT_ENV),
        )
        .unwrap();

        let quant_sv = qwen4_step6_pools_breakdown_with(
            &cfg,
            Qwen4Step6ReserveInput {
                max_batch_size: 4,
                max_batch_tokens: 16_384,
                max_seq_len: 65_536,
                ssm_cache_slots: 8,
                mtp_active: SsmMtpActiveInput {
                    quant_self_verify: true,
                    ..Default::default()
                },
                ngram_speculative: false,
                num_drafts: 4,
                wy17_lazy_commit: false,
            },
            env_map(FLASH_NEXT_COMPACT_ENV),
        )
        .unwrap();
        assert!(
            quant_sv.ssm_pool_bytes > no_spec.ssm_pool_bytes + 3_500 * MIB,
            "quant_self_verify must reserve speculative SSM intermediates/checkpoints ({} vs {} MiB)",
            quant_sv.ssm_pool_bytes / MIB,
            no_spec.ssm_pool_bytes / MIB
        );

        let worker_mtp = qwen4_step6_pools_breakdown_with(
            &cfg,
            Qwen4Step6ReserveInput {
                max_batch_size: 4,
                max_batch_tokens: 16_384,
                max_seq_len: 65_536,
                ssm_cache_slots: 8,
                mtp_active: SsmMtpActiveInput {
                    use_native_mtp: true,
                    is_multi_rank_worker: true,
                    ..Default::default()
                },
                ngram_speculative: false,
                num_drafts: 4,
                wy17_lazy_commit: false,
            },
            env_map(FLASH_NEXT_COMPACT_ENV),
        )
        .unwrap();
        assert!(
            worker_mtp.ssm_pool_bytes > no_spec.ssm_pool_bytes + 3_500 * MIB,
            "multi-rank worker MTP must reserve speculative SSM pools ({} vs {} MiB)",
            worker_mtp.ssm_pool_bytes / MIB,
            no_spec.ssm_pool_bytes / MIB
        );
    }

    #[test]
    fn compact_batch4_and_noncompact_batch8_scale_with_actual_ssm_geometry() {
        let cfg = flash_next_config();
        let compact_b4 = qwen4_step6_pools_breakdown_with(
            &cfg,
            Qwen4Step6ReserveInput {
                max_batch_size: 4,
                max_batch_tokens: 16_404,
                max_seq_len: 65_536,
                ssm_cache_slots: 8,
                mtp_active: native_mtp_active(),
                ngram_speculative: false,
                num_drafts: 4,
                wy17_lazy_commit: false,
            },
            env_map(FLASH_NEXT_COMPACT_ENV),
        )
        .unwrap();
        assert!(compact_b4.compact_lazy_h);
        assert_eq!(compact_b4.ssm_pool_bytes / MIB, 737);
        assert!(compact_b4.total_step6_reserve_bytes() < 2_900 * MIB);

        let noncompact_b8 = qwen4_step6_pools_breakdown_with(
            &cfg,
            Qwen4Step6ReserveInput {
                max_batch_size: 8,
                max_batch_tokens: 16_424,
                max_seq_len: 270_336,
                ssm_cache_slots: 8,
                mtp_active: native_mtp_active(),
                ngram_speculative: false,
                num_drafts: 4,
                wy17_lazy_commit: false,
            },
            env_map(&[
                ("ATLAS_QWEN4_K5_HYBRID", "1"),
                ("ATLAS_QWEN4_HYBRID_ALL_K", "1"),
                ("ATLAS_QWEN4_BATCHED_K5", "1"),
                ("ATLAS_QWEN4_PLE_PREFILL_BATCH", "1"),
                ("ATLAS_QWEN4_PLE_PREFILL_FUSED", "1"),
                ("ATLAS_QWEN4_RELEASE_BF16_QKVZ", "1"),
            ]),
        )
        .unwrap();
        assert!(!noncompact_b8.compact_lazy_h);
        assert_eq!(noncompact_b8.ssm_pool_bytes / MIB, 8181);
        assert!(noncompact_b8.total_step6_reserve_bytes() > 10_000 * MIB);
    }

    #[test]
    fn non_qwen4_models_return_zero_from_qwen4_step6_breakdown() {
        let non_qwen4 = ModelConfig::qwen3_next_80b_nvfp4();
        let b = qwen4_step6_pools_breakdown_with(
            &non_qwen4,
            Qwen4Step6ReserveInput {
                max_batch_size: 8,
                max_batch_tokens: 16_384,
                max_seq_len: 270_336,
                ssm_cache_slots: 8,
                mtp_active: native_mtp_active(),
                ngram_speculative: false,
                num_drafts: 4,
                wy17_lazy_commit: false,
            },
            env_map(FLASH_NEXT_COMPACT_ENV),
        )
        .unwrap();
        assert_eq!(b, Qwen4Step6PoolsBreakdown::default());
    }
}
