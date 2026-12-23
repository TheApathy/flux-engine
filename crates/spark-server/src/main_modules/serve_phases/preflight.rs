// SPDX-License-Identifier: AGPL-3.0-only

//! GPU init + pre-load reserve preflight + post-load OOM check.

use anyhow::{Context, Result};

use atlas_core::config::ModelConfig;
use spark_model::model::ssm_pool_geometry::{
    CompactSpecModeInput, QWEN4_COMPACT_MAX_INTERMEDIATES, Qwen4CompactSsmStatus,
    SsmPoolGeometryInput, checked_ssm_pool_geometry, checked_ssm_speculative_geometry,
    compact_spec_mode, qwen4_compact_ssm_status_with,
};

use crate::cli;
use spark_runtime::startup_ledger::{self, MIB};

pub(crate) struct ReservePreflight {
    pub(crate) inference_reserve: usize,
    pub(crate) buffer_arena_bytes: usize,
    pub(crate) gdn_two_phase_bytes: usize,
    pub(crate) prefill_budget: usize,
    pub(crate) max_batch_tokens: usize,
    pub(crate) breakdown: ReserveBreakdown,
}

/// The per-pool bytes behind `inference_reserve`, kept for the startup
/// budget ledger so every reserve term is a named row with its requested
/// size, not one opaque sum.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReserveBreakdown {
    pub(crate) ssm_pool_bytes: usize,
    pub(crate) ssm_snapshot_bytes: usize,
    pub(crate) gdn_two_phase_bytes: usize,
    pub(crate) ple_history_bytes: usize,
    pub(crate) ple_prefill_scratch_bytes: usize,
    pub(crate) batched_k5_staging_bytes: usize,
    pub(crate) lm_head_1bit_bytes: usize,
    pub(crate) cuda_headroom_bytes: usize,
    pub(crate) qsa_side_cache_bytes: usize,
    pub(crate) qsa_fp8_shadow_bytes: usize,
    pub(crate) batched_k5_lane_bytes: usize,
    pub(crate) merged_gate_up_bytes: usize,
    pub(crate) dsv41_seq_state_bytes: usize,
}

impl ReserveBreakdown {
    /// Total modelled device bytes for the `model-state-pools` startup ledger row,
    /// pre-construction projection, and fit estimate.
    #[must_use]
    pub(crate) const fn model_state_pools_bytes(&self) -> usize {
        self.ssm_pool_bytes
            .saturating_add(self.ssm_snapshot_bytes)
            .saturating_add(self.ple_history_bytes)
            .saturating_add(self.ple_prefill_scratch_bytes)
            .saturating_add(self.batched_k5_staging_bytes)
            .saturating_add(self.lm_head_1bit_bytes)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Qwen4CompactSsmWarning {
    missing_flags: Vec<&'static str>,
    ssm_pool_mib: usize,
    compact_ssm_pool_mib: usize,
    extra_mib: usize,
}

impl Qwen4CompactSsmWarning {
    fn message(&self) -> String {
        let missing_list = self.missing_flags.join(", ");
        let set_hint = self
            .missing_flags
            .iter()
            .map(|flag| format!("{flag}=1"))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "QWEN4_COMPACT_SSM_DISABLED: compact lazy-H SSM pool is inactive because required env flag(s) are unset ({missing_list}); allocating +{} MiB extra device memory in model-state-pools ({} MiB vs {} MiB compact). Set {set_hint} to reclaim.",
            self.extra_mib, self.ssm_pool_mib, self.compact_ssm_pool_mib,
        )
    }
}

fn qwen4_compact_ssm_warning_with<F>(
    config: &ModelConfig,
    pool_input: SsmPoolGeometryInput,
    pool_total_bytes: usize,
    compact_lazy_h: bool,
    compact_spec_candidate: bool,
    get_env: F,
) -> Option<Qwen4CompactSsmWarning>
where
    F: Fn(&str) -> Option<String>,
{
    if compact_lazy_h || !compact_spec_candidate {
        return None;
    }
    let Qwen4CompactSsmStatus::MissingFlags(missing_flags) = qwen4_compact_ssm_status_with(
        config,
        pool_input.has_mtp,
        pool_input.num_intermediates,
        get_env,
    ) else {
        return None;
    };
    let compact_bytes = checked_ssm_pool_geometry(SsmPoolGeometryInput {
        compact_lazy_h: true,
        ..pool_input
    })
    .ok()?
    .total_bytes;
    let extra_bytes = pool_total_bytes.saturating_sub(compact_bytes);
    Some(Qwen4CompactSsmWarning {
        missing_flags,
        ssm_pool_mib: pool_total_bytes / MIB,
        compact_ssm_pool_mib: compact_bytes / MIB,
        extra_mib: extra_bytes / MIB,
    })
}

#[derive(Debug, Default, PartialEq, Eq)]
struct SsmPreflightCapacity {
    ssm_pool_bytes: usize,
    ssm_snapshot_bytes: usize,
}

fn checked_preflight_mul(left: usize, right: usize, label: &str) -> Result<usize> {
    left.checked_mul(right)
        .with_context(|| format!("SSM preflight capacity overflow: {label} ({left} * {right})"))
}

fn checked_preflight_add(left: usize, right: usize, label: &str) -> Result<usize> {
    left.checked_add(right)
        .with_context(|| format!("SSM preflight capacity overflow: {label} ({left} + {right})"))
}

fn checked_gdn_two_phase_bytes(config: &ModelConfig, rows: usize) -> Result<usize> {
    if config.num_ssm_layers() == 0 {
        return Ok(0);
    }
    let key_dim = checked_preflight_mul(
        config.linear_num_key_heads,
        config.linear_key_head_dim,
        "GDN key width",
    )?;
    let value_dim = checked_preflight_mul(
        config.linear_num_value_heads,
        config.linear_value_head_dim,
        "GDN value width",
    )?;
    let conv_dim = checked_preflight_add(
        checked_preflight_mul(key_dim, 2, "GDN QK width")?,
        value_dim,
        "GDN conv width",
    )?;
    if conv_dim == 0 {
        return Ok(0);
    }
    let conv = checked_preflight_mul(conv_dim, 2, "GDN conv row bytes")?;
    let gates = checked_preflight_mul(config.linear_num_value_heads, 8, "GDN gates row bytes")?;
    let value = checked_preflight_mul(value_dim, 2, "GDN value row bytes")?;
    let row_bytes = checked_preflight_add(
        checked_preflight_add(conv, gates, "GDN conv + gates")?,
        checked_preflight_mul(value, 2, "GDN two value buffers")?,
        "GDN total row bytes",
    )?;
    checked_preflight_mul(rows, row_bytes, "GDN two-phase total bytes")
}

fn checked_ssm_preflight_capacity(
    ssm_pool_bytes: usize,
    max_batch_size: usize,
    num_ssm_layers: usize,
    h_bytes: usize,
    conv_bytes: usize,
    ssm_cache_slots: usize,
    decode_ring_slots: usize,
) -> Result<SsmPreflightCapacity> {
    if num_ssm_layers == 0 {
        return Ok(SsmPreflightCapacity::default());
    }
    let snapshot_enabled = ssm_cache_slots > 0 || (max_batch_size > 0 && decode_ring_slots > 0);
    let ssm_snapshot_bytes = if snapshot_enabled {
        if h_bytes == 0 {
            anyhow::bail!("SSM preflight capacity: enabled snapshot h bytes must be positive");
        }
        if conv_bytes == 0 {
            anyhow::bail!("SSM preflight capacity: enabled snapshot conv bytes must be positive");
        }
        let bytes_per_layer = checked_preflight_add(h_bytes, conv_bytes, "SSM bytes per layer")?;
        let decode_region =
            checked_preflight_mul(max_batch_size, decode_ring_slots, "decode region slots")?;
        let snapshot_slots =
            checked_preflight_add(ssm_cache_slots, decode_region, "snapshot slots")?;
        let layer_bytes =
            checked_preflight_mul(num_ssm_layers, bytes_per_layer, "snapshot layer bytes")?;
        checked_preflight_mul(snapshot_slots, layer_bytes, "snapshot total bytes")?
    } else {
        0
    };

    Ok(SsmPreflightCapacity {
        ssm_pool_bytes,
        ssm_snapshot_bytes,
    })
}

fn checked_reserve_totals(
    ssm_pool_bytes: usize,
    ssm_snapshot_bytes: usize,
    gdn_two_phase_bytes: usize,
    ple_allocation_bytes: usize,
    cuda_headroom: usize,
    buffer_arena_bytes: usize,
) -> Result<(usize, usize)> {
    let ssm_total = checked_preflight_add(
        ssm_pool_bytes,
        ssm_snapshot_bytes,
        "reserve SSM pool + snapshot",
    )?;
    let with_gdn = checked_preflight_add(ssm_total, gdn_two_phase_bytes, "reserve + GDN")?;
    let with_ple = checked_preflight_add(with_gdn, ple_allocation_bytes, "reserve + PLE")?;
    let inference_reserve =
        checked_preflight_add(with_ple, cuda_headroom, "reserve + CUDA headroom")?;
    let total_reserve = checked_preflight_add(
        inference_reserve,
        buffer_arena_bytes,
        "reserve + buffer arena",
    )?;
    Ok((inference_reserve, total_reserve))
}

const DISCRETE_SMALL_VRAM_THRESHOLD_MB: usize = 48 * 1024;
const DISCRETE_RESERVE_MIN_MB: usize = 512;

/// Cap default-sized memory reserves (`oom_guard_mb` / `speculative_cuda_headroom_mb`)
/// on discrete GPUs with `<= 48 GiB` VRAM to `min(configured, max(512, total_vram_mb / 8))`
/// so 16–32 GiB cards are not starved of KV cache.
///
/// On UMA devices (GB10) and large discrete GPUs (`> 48 GiB`), returns `configured_mb`
/// unchanged. Explicit smaller operator overrides are never raised.
pub(crate) fn effective_discrete_reserve_mb(
    configured_mb: usize,
    total_vram_bytes: Option<usize>,
    is_discrete: bool,
) -> usize {
    if !is_discrete {
        return configured_mb;
    }
    let Some(total_bytes) = total_vram_bytes.filter(|&bytes| bytes > 0) else {
        return configured_mb;
    };
    let total_vram_mb = total_bytes / MIB;
    if total_vram_mb > DISCRETE_SMALL_VRAM_THRESHOLD_MB {
        return configured_mb;
    }
    let cap_mb = (total_vram_mb / 8).max(DISCRETE_RESERVE_MIN_MB);
    configured_mb.min(cap_mb)
}

fn speculative_cuda_headroom(
    speculative_drafts: Option<usize>,
    configured_headroom_mb: usize,
) -> usize {
    match speculative_drafts {
        Some(_) => configured_headroom_mb.saturating_mul(1024 * 1024),
        None => 512 * 1024 * 1024,
    }
}

fn qwen4_qsa_physical_blocks(args: &cli::ServeArgs) -> Result<usize> {
    anyhow::ensure!(
        args.block_size >= 4 && args.block_size.is_multiple_of(4),
        "Qwen4 QSA requires --block-size divisible by 4"
    );
    let kv_uncapped = matches!(
        std::env::var("FLUX_KV_POOL_UNCAPPED")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    );
    let physical_blocks = match args.kv_pool_tokens {
        // The side cache follows the physical pool, so a shared pool
        // (`--kv-pool-tokens`) reserves for the pool, not every slot.
        Some(tokens) => spark_model::factory::kv_pool::requested_pool_blocks_with_prefix_cache(
            tokens,
            args.max_seq_len,
            args.max_batch_size,
            args.block_size,
            args.enable_prefix_caching || kv_uncapped,
        ),
        None => {
            let blocks_per_seq = args.max_seq_len.div_ceil(args.block_size);
            let blocks_with_spare = blocks_per_seq
                .checked_add(1)
                .context("QSA blocks-per-sequence reserve overflow")?;
            args.max_batch_size
                .checked_mul(blocks_with_spare)
                .and_then(|n| n.checked_add(1))
                .context("QSA physical block reserve overflow")?
        }
    };
    anyhow::ensure!(
        u32::try_from(physical_blocks).is_ok(),
        "QSA physical block reserve {physical_blocks} exceeds the paged-KV block-id ABI"
    );
    Ok(physical_blocks)
}

fn qwen4_qsa_side_cache_reserve(args: &cli::ServeArgs, config: &ModelConfig) -> Result<usize> {
    if !config.is_qwen4_exp() || !config.qwen4_qsa {
        return Ok(0);
    }
    let physical_blocks = qwen4_qsa_physical_blocks(args)?;
    let bytes_per_layer =
        spark_model::layers::qwen4_qsa::checked_side_cache_bytes(physical_blocks, args.block_size)?;
    bytes_per_layer
        .checked_mul(config.num_attention_layers())
        .context("QSA side-cache layer reserve overflow")
}

/// Whether QSA E4M3 prefill shadows (`ATLAS_QWEN4_PREFILL_QSA_FP8`) are
/// eligible for preflight byte reservation.
///
/// E4M3 shadows materialize exclusively over all-BF16 KV caches; NVFP4 / FP8 KV
/// cannot host E4M3 shadows (`prefill_fp8::validate_target_shadow_geometry`)
/// and must never reserve shadow VRAM even if an outer environment inherited
/// `ATLAS_QWEN4_PREFILL_QSA_FP8=qkpv`.
#[must_use]
fn qwen4_qsa_fp8_shadow_eligible(config: &ModelConfig, kv_cache_dtype: &str) -> bool {
    config.is_qwen4_exp() && config.qwen4_qsa && kv_cache_dtype.trim().eq_ignore_ascii_case("bf16")
}

fn qwen4_qsa_fp8_shadow_reserve_for_mode(
    args: &cli::ServeArgs,
    config: &ModelConfig,
    fp8_mode: Option<spark_model::layers::qwen4_qsa::prefill_fp8::Mode>,
) -> Result<usize> {
    let Some(mode) = fp8_mode else {
        return Ok(0);
    };
    if !config.is_qwen4_exp() || !config.qwen4_qsa {
        return Ok(0);
    }
    let physical_blocks = qwen4_qsa_physical_blocks(args)?;
    spark_model::layers::qwen4_qsa::prefill_fp8::checked_shadow_reserve_bytes_for_mode(
        mode,
        args.block_size,
        physical_blocks,
        config.num_attention_layers(),
    )
}

#[cfg(test)]
fn qwen4_qsa_fp8_shadow_reserve(
    args: &cli::ServeArgs,
    config: &ModelConfig,
    fp8_selected: bool,
) -> Result<usize> {
    let Some(mode) =
        fp8_selected.then_some(spark_model::layers::qwen4_qsa::prefill_fp8::Mode::QkPv)
    else {
        return Ok(0);
    };
    if !config.is_qwen4_exp() || !config.qwen4_qsa {
        return Ok(0);
    }
    let physical_blocks = qwen4_qsa_physical_blocks(args)?;
    spark_model::layers::qwen4_qsa::prefill_fp8::checked_shadow_reserve_bytes_for_layout(
        mode,
        spark_model::layers::qwen4_qsa::prefill_fp8::V8Layout::PerLayer,
        args.block_size,
        physical_blocks,
        config.num_attention_layers(),
    )
}

fn qwen4_ple_allocation_reserve(args: &cli::ServeArgs, config: &ModelConfig) -> Result<usize> {
    if !config.is_qwen4_exp() {
        return Ok(0);
    }
    Ok(
        spark_model::layers::qwen4_ple::checked_ple_allocation_bytes(
            args.max_batch_size,
            config.residual_width(),
        )?
        .total,
    )
}

/// Extra device bytes for ATLAS_QWEN4_BATCHED_K5 verify lanes: returns
/// `(lazy_lane_bytes, eager_staging_bytes)` where `lazy_lane_bytes` covers QSA
/// undo journals and GDN lazy-commit retain buffers, and `eager_staging_bytes`
/// covers `Qwen4CrossSeqStaging` allocated inside `TransformerModel::new`
/// (`phase=model-state-pools`).
fn qwen4_batched_k5_lane_reserve(
    args: &cli::ServeArgs,
    config: &ModelConfig,
) -> Result<(usize, usize)> {
    if !config.is_qwen4_exp() {
        return Ok((0, 0));
    }
    let batched = spark_model::layers::qwen4_verify_lanes::batched_k5_selected()?;
    let batched_spec =
        (args.speculative || args.dflash) && !args.self_speculative && !args.ngram_speculative;
    let lanes = spark_model::layers::qwen4_verify_lanes::lanes_for(
        batched && batched_spec,
        args.max_batch_size,
    )?;
    let qsa_lane_bytes = if config.qwen4_qsa {
        spark_model::layers::qwen4_qsa::verify_journal_lane_bytes()?
    } else {
        0
    };
    let gdn_lane_bytes = if spark_model::layers::qwen3_ssm::gdn_seq_lazy_enabled() {
        Some(
            spark_model::layers::qwen3_ssm::gdn_lazy_retain_effective_lane_bytes(
                config.ssm_qkvz_size(),
                config.linear_num_value_heads,
            )?,
        )
    } else {
        None
    };
    let reserve = spark_model::layers::qwen4_verify_lanes::checked_lane_reserve(
        lanes,
        config.num_attention_layers(),
        qsa_lane_bytes,
        config.num_ssm_layers(),
        gdn_lane_bytes,
    )?;
    let lane_bytes = reserve.total()?;
    // The frame's row staging is allocated once at model construction
    // whenever lanes are configured (`phase=model-state-pools`).
    let staging_bytes = if lanes > 1 {
        spark_model::layer::Qwen4CrossSeqStaging::total_bytes_for(config)?
    } else {
        0
    };
    let total = checked_preflight_add(lane_bytes, staging_bytes, "batched-K5 staging")?;
    if total > 0 {
        tracing::info!(
            lanes,
            qsa_journal_mb = reserve.qsa_journal_bytes as f64 / (1024.0 * 1024.0),
            gdn_retain_mb = reserve.gdn_retain_bytes as f64 / (1024.0 * 1024.0),
            staging_mb = staging_bytes as f64 / (1024.0 * 1024.0),
            "Qwen4 batched-K5 verify lane reserve"
        );
    }
    Ok((lane_bytes, staging_bytes))
}

/// Pure checked estimate of per-sequence `DflashProposerState` device buffers
/// (`ctx_hidden_acc` ring + `ctx_fc_cache` + per-layer K/V caches) when serving
/// concurrent DFlash2 (`dflash && max_batch_size > 1`).
///
/// At a 4096-token resident window on Qwen4 (`hidden_size = 2560`, 8 taps),
/// each active sequence allocates ~200 MiB (`160 MiB` hidden ring + `20 MiB`
/// FC cache + per-layer KV caches); smaller windows scale proportionally.
fn dflash_batched_proposer_state_bytes(
    dflash: bool,
    max_batch_size: usize,
    dflash_window_size: usize,
    max_seq_len: usize,
) -> Result<usize> {
    if !dflash || max_batch_size <= 1 {
        return Ok(0);
    }
    const DEFAULT_WINDOW: usize = 4096;
    const BYTES_PER_SEQ_AT_4096: usize = 200 * MIB;
    let effective_window = if dflash_window_size == 0 {
        max_seq_len.min(DEFAULT_WINDOW)
    } else {
        dflash_window_size.min(DEFAULT_WINDOW)
    }
    .max(1);
    let per_seq_bytes = checked_preflight_mul(
        BYTES_PER_SEQ_AT_4096,
        effective_window,
        "DFlash per-seq proposer state window",
    )?
    .div_ceil(DEFAULT_WINDOW);
    checked_preflight_mul(
        max_batch_size,
        per_seq_bytes,
        "DFlash batched proposer state reserve",
    )
}

fn dflash_batched_proposer_state_reserve(args: &cli::ServeArgs) -> Result<usize> {
    dflash_batched_proposer_state_bytes(
        args.dflash,
        args.max_batch_size,
        args.dflash_window_size,
        args.max_seq_len,
    )
}

/// Whether the operator explicitly opted into lazy cuBLASLt NVFP4 merged
/// `[gate_proj; up_proj]` weight duplication (`ATLAS_CUBLASLT_NVFP4_MERGED_GATEUP=1`)
/// without disabling cuBLASLt NVFP4 (`ATLAS_CUBLASLT_NVFP4=0`).
#[must_use]
pub(crate) fn cublaslt_merged_gate_up_explicitly_enabled() -> bool {
    let merged_on = matches!(
        std::env::var("ATLAS_CUBLASLT_NVFP4_MERGED_GATEUP")
            .ok()
            .as_deref()
            .map(str::trim),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true")
    );
    let cublaslt_off = matches!(
        std::env::var("ATLAS_CUBLASLT_NVFP4")
            .ok()
            .as_deref()
            .map(str::trim),
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false")
    );
    merged_on && !cublaslt_off
}

#[must_use]
fn is_dense_nvfp4_ffn_model(config: &ModelConfig) -> bool {
    let is_muse_glimmer = config.model_type == "muse_glimmer" || config.muse_glimmer.is_some();
    if (!is_muse_glimmer && config.num_experts > 0)
        || matches!(config.model_type.as_str(), "deepseek_v41" | "glm5_next")
        || config.num_hidden_layers == 0
        || config.intermediate_size == 0
        || config.hidden_size == 0
    {
        return false;
    }
    match config.quantization_config.as_ref() {
        Some(qc) => {
            if qc.quant_method == "fp8" {
                return false;
            }
            (qc.quant_method == "modelopt"
                && (qc.quant_algo.eq_ignore_ascii_case("NVFP4")
                    || (qc.quant_algo.eq_ignore_ascii_case("MIXED_PRECISION")
                        && (qc.config_groups.is_empty()
                            || qc.config_groups.iter().any(|g| {
                                g.weight_format == atlas_core::config::ModelOptWeightFormat::Nvfp4
                            })))))
                || (qc.quant_method == "compressed-tensors"
                    && (qc.format.is_empty() || qc.format.to_ascii_lowercase().contains("nvfp4")))
        }
        None => is_muse_glimmer,
    }
}

fn checked_padded_128x4_nvfp4_scale_bytes(rows: usize, cols: usize) -> Result<usize> {
    let rows_padded = checked_preflight_mul(rows.div_ceil(128), 128, "NVFP4 scale padded rows")?;
    let k_blocks_padded = checked_preflight_mul(
        cols.div_ceil(16).div_ceil(4),
        4,
        "NVFP4 scale padded k-blocks",
    )?;
    checked_preflight_mul(rows_padded, k_blocks_padded, "NVFP4 128x4 scale bytes")
}

/// Checked reserve for the lazy cuBLASLt NVFP4 merged `[gate_proj; up_proj]` weight copy
/// plus `128x4` swizzled block-scale buffers (~18.75% over packed weights when aligned,
/// e.g. ~7.64 GiB on 52-layer Muse Glimmer 1.5) materialized on first prefill whenever
/// `ATLAS_CUBLASLT_NVFP4_MERGED_GATEUP=1` is explicitly enabled on a dense NVFP4 FFN model.
pub(crate) fn cublaslt_merged_gate_up_reserve_bytes(
    config: &ModelConfig,
    explicit_enabled: bool,
) -> Result<usize> {
    if !explicit_enabled || !is_dense_nvfp4_ffn_model(config) {
        return Ok(0);
    }
    let tp = config.tp_world_size.max(1);
    let local_inter = config.intermediate_size / tp;
    let h = config.hidden_size;
    let local_layers = if config.pp_world_size > 1 {
        let (start, end) = config.pp_layer_range();
        end.saturating_sub(start)
    } else {
        config.num_hidden_layers
    };
    if local_inter == 0 || h < 2 || local_layers == 0 {
        return Ok(0);
    }
    let gate_packed = checked_preflight_mul(local_inter, h / 2, "merged gate/up half packed")?;
    let packed_per_layer = checked_preflight_mul(gate_packed, 2, "merged gate/up packed")?;
    let merged_inter = checked_preflight_mul(local_inter, 2, "merged gate/up intermediate")?;
    let down_scales = checked_padded_128x4_nvfp4_scale_bytes(h, local_inter)?;
    let gate_up_scales = if local_inter.is_multiple_of(128) {
        checked_padded_128x4_nvfp4_scale_bytes(merged_inter, h)?
    } else {
        let split_scales = checked_preflight_mul(
            checked_padded_128x4_nvfp4_scale_bytes(local_inter, h)?,
            2,
            "split gate+up scales",
        )?;
        let merged_scales = checked_padded_128x4_nvfp4_scale_bytes(merged_inter, h)?;
        checked_preflight_add(split_scales, merged_scales, "split + merged gate/up scales")?
    };
    let scales_per_layer =
        checked_preflight_add(gate_up_scales, down_scales, "merged gate/up + down scales")?;
    let per_layer = checked_preflight_add(
        packed_per_layer,
        scales_per_layer,
        "merged gate/up per layer",
    )?;
    checked_preflight_mul(local_layers, per_layer, "merged gate/up total reserve")
}

/// Per-sequence device memory (`V41Seq` sliding-window rings + `CoreSlot` compressed KV
/// and tail index buffers) lazily allocated for each concurrent DeepSeek-V4.1 sequence.
///
/// At `max_seq_len = 32_768` and `max_chunk = 8_192`, each sequence allocates ~180.4 MiB
/// (`V41Seq`) + ~101.2 MiB (`CoreSlot`) = ~281.6 MiB (~285 MiB with allocator rounding).
pub(crate) fn dsv41_per_seq_state_bytes(max_seq_len: usize, max_chunk: usize) -> Result<usize> {
    use spark_model::layers::deepseek_v41_attn::index::{
        INDEX_HEAD_DIM, INDEX_TOPK, cand_row_bytes, score_width,
    };
    use spark_model::weight_loader::deepseek_v41::attn_block::{DEC_RING, HEAD_DIM, RING, WINDOW};
    use spark_model::weight_loader::deepseek_v41::forward::{ENCODER_LAST, N_LAYERS};

    const HC: usize = 4;
    const HIDDEN: usize = 5120;
    const T_VERIFY: usize = 6;

    let enc_ring = max_chunk.saturating_add(WINDOW).clamp(DEC_RING, RING);
    let enc_layers = ENCODER_LAST + 1;
    let dec_layers = N_LAYERS.saturating_sub(enc_layers);
    let total_ring_rows = checked_preflight_add(
        checked_preflight_mul(enc_layers, enc_ring, "DSV4.1 encoder ring rows")?,
        checked_preflight_mul(dec_layers, DEC_RING, "DSV4.1 decoder ring rows")?,
        "DSV4.1 total ring rows",
    )?;
    let rings_bytes = checked_preflight_mul(
        total_ring_rows,
        HEAD_DIM * 2,
        "DSV4.1 V41Seq window ring bytes",
    )?;
    let tail_h_and_pre = WINDOW * (HC * HIDDEN * 2 + HC * 4);
    let v41_seq_bytes = checked_preflight_add(rings_bytes, tail_h_and_pre, "DSV4.1 V41Seq bytes")?;

    // CoreSlot: 4 KV-source layers [2, 8, 14, 20] with compression ratios [2, 2, 2, 1].
    let r2_rows = checked_preflight_add(max_seq_len.div_ceil(2), 1, "DSV4.1 r=2 KV rows")?;
    let r1_rows = checked_preflight_add(max_seq_len, 1, "DSV4.1 r=1 KV rows")?;
    let total_kv_rows = checked_preflight_add(
        checked_preflight_mul(3, r2_rows, "DSV4.1 3x r=2 KV rows")?,
        r1_rows,
        "DSV4.1 total compressed KV rows",
    )?;
    let kv_bytes = checked_preflight_mul(
        total_kv_rows,
        (HEAD_DIM + INDEX_HEAD_DIM) * 2,
        "DSV4.1 CoreSlot compressed KV bytes",
    )?;
    let r2_pending_bytes = 3 * (4 + 2 * T_VERIFY) * HEAD_DIM * 4;
    let n_pad = score_width(max_seq_len);
    let tail_topk_bytes = 2 * WINDOW * INDEX_TOPK * 8;
    let tail_cand_bytes = checked_preflight_mul(
        2 * WINDOW,
        cand_row_bytes(n_pad),
        "DSV4.1 CoreSlot tail candidate mask bytes",
    )?;
    let core_slot_bytes = checked_preflight_add(
        checked_preflight_add(kv_bytes, r2_pending_bytes, "DSV4.1 CoreSlot KV + pending")?,
        checked_preflight_add(
            tail_topk_bytes,
            tail_cand_bytes,
            "DSV4.1 CoreSlot tail buffers",
        )?,
        "DSV4.1 CoreSlot total bytes",
    )?;
    checked_preflight_add(v41_seq_bytes, core_slot_bytes, "DSV4.1 per-seq state bytes")
}

/// Shared device scratch allocated once by `V41Forward` (`PassScratch` + `AttnScratch`),
/// `Dsv41SparseCore` shared score/indexer scratch, and `Dsv41Model` logits.
pub(crate) fn dsv41_shared_scratch_bytes(
    max_seq_len: usize,
    max_chunk: usize,
    vocab_size: usize,
) -> Result<usize> {
    use spark_model::layers::deepseek_v41_attn::core::score_scratch_bytes;
    use spark_model::layers::deepseek_v41_attn::index::{
        INDEX_HEAD_DIM, INDEX_HEADS, INDEX_TOPK, cand_row_bytes, score_rows_per_block, score_width,
    };

    const PASS_SCRATCH_BYTES_PER_ROW: usize = 184_016;
    const ATTN_SCRATCH_BYTES_PER_ROW: usize = 151_556;
    const Q_LORA: usize = 1280;
    const CANDIDATE_BLOCK_SIZE: usize = 8;
    const BATCH_VERIFY_MAX_T: usize = 80;

    let chunk = max_chunk.max(1);
    let tiled_t = chunk.next_multiple_of(16);
    let forward_scratch = checked_preflight_mul(
        tiled_t,
        PASS_SCRATCH_BYTES_PER_ROW + ATTN_SCRATCH_BYTES_PER_ROW,
        "DSV4.1 PassScratch + AttnScratch",
    )?;

    let n_pad = score_width(max_seq_len);
    let score_bytes = score_scratch_bytes(chunk, max_seq_len);
    let score_rows = score_rows_per_block(chunk, max_seq_len);
    let core_per_chunk_row = 5120 * 4
        + 512 * 4 * 2
        + 512 * 2
        + 4
        + INDEX_HEADS * INDEX_HEAD_DIM * 2
        + INDEX_HEADS * 6
        + INDEX_TOPK * 8
        + cand_row_bytes(n_pad);
    let core_chunk_bytes = checked_preflight_mul(
        chunk,
        core_per_chunk_row,
        "DSV4.1 sparse-core chunk scratch",
    )?;
    let blocks_bytes = checked_preflight_mul(
        score_rows,
        checked_preflight_mul(
            n_pad.div_ceil(CANDIDATE_BLOCK_SIZE),
            4,
            "DSV4.1 candidate block row",
        )?,
        "DSV4.1 candidate blocks scratch",
    )?;
    let deq_bytes = INDEX_HEADS * INDEX_HEAD_DIM * Q_LORA * 2;
    let core_scratch = checked_preflight_add(
        checked_preflight_add(core_chunk_bytes, score_bytes, "DSV4.1 core chunk + score")?,
        checked_preflight_add(blocks_bytes, deq_bytes, "DSV4.1 core blocks + deq")?,
        "DSV4.1 sparse-core shared scratch",
    )?;
    let logits_bytes = checked_preflight_mul(
        BATCH_VERIFY_MAX_T,
        checked_preflight_mul(vocab_size.max(1), 2, "DSV4.1 logits row bytes")?,
        "DSV4.1 logits buffer",
    )?;
    checked_preflight_add(
        checked_preflight_add(
            forward_scratch,
            core_scratch,
            "DSV4.1 forward + core scratch",
        )?,
        logits_bytes,
        "DSV4.1 total shared scratch",
    )
}

/// Dedicated preflight reserve for DeepSeek-V4.1 (`deepseek_v41`), which uses
/// standalone `V41Forward` + `Dsv41SparseCore` (`V41Seq + CoreSlot` per-sequence
/// state and chunked shared scratch) and never allocates generic paged BF16 KV
/// or Qwen3.5/Qwen4 SSM pools.
fn preflight_reserve_dsv41(
    args: &cli::ServeArgs,
    config: &ModelConfig,
    free_mem: usize,
) -> Result<ReservePreflight> {
    let max_batch = spark_model::model::dsv41::DSV41_MAX_BATCH_SIZE;
    anyhow::ensure!(
        args.max_seq_len > 0,
        "DeepSeek-V4.1 --max-seq-len must be positive"
    );
    anyhow::ensure!(
        (1..=max_batch).contains(&args.max_batch_size),
        "DeepSeek-V4.1 --max-batch-size {} is outside 1..={max_batch}",
        args.max_batch_size
    );
    let max_chunk = spark_model::factory::dsv41_chunk()?;
    let per_seq_bytes = dsv41_per_seq_state_bytes(args.max_seq_len, max_chunk)?;
    let dsv41_seq_state_bytes = checked_preflight_mul(
        args.max_batch_size,
        per_seq_bytes,
        "DeepSeek-V4.1 V41Seq + CoreSlot reserve",
    )?;
    let buffer_arena_bytes =
        dsv41_shared_scratch_bytes(args.max_seq_len, max_chunk, config.vocab_size)?;
    let cuda_headroom_bytes = 512 * MIB;
    let inference_reserve = checked_preflight_add(
        dsv41_seq_state_bytes,
        cuda_headroom_bytes,
        "DeepSeek-V4.1 seq state + CUDA headroom",
    )?;
    let total_reserve = checked_preflight_add(
        inference_reserve,
        buffer_arena_bytes,
        "DeepSeek-V4.1 total reserve",
    )?;
    if total_reserve > free_mem {
        anyhow::bail!(
            "Preflight failed (DeepSeek-V4.1): V41Seq/CoreSlot + shared scratch need {:.2} GB \
             (seq_state={} MB for batch={} × {} MB/seq, scratch={} MB at chunk={}, headroom={} MB) \
             for --max-seq-len={}, but only {:.2} GB is free before weights load.",
            total_reserve as f64 / (1024.0 * 1024.0 * 1024.0),
            dsv41_seq_state_bytes / MIB,
            args.max_batch_size,
            per_seq_bytes / MIB,
            buffer_arena_bytes / MIB,
            max_chunk,
            cuda_headroom_bytes / MIB,
            args.max_seq_len,
            free_mem as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }
    let resolved_prefill = super::resolve_prefill_budget(args, 0)?;
    tracing::info!(
        "Preflight reserve (DeepSeek-V4.1): seq_state={} MB (batch={} × {} MB/seq), \
         scratch={} MB (chunk={}), headroom={} MB (pre-load free: {:.1} GB)",
        dsv41_seq_state_bytes / MIB,
        args.max_batch_size,
        per_seq_bytes / MIB,
        buffer_arena_bytes / MIB,
        max_chunk,
        cuda_headroom_bytes / MIB,
        free_mem as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(ReservePreflight {
        inference_reserve,
        buffer_arena_bytes,
        gdn_two_phase_bytes: 0,
        prefill_budget: resolved_prefill.prefill_budget,
        max_batch_tokens: resolved_prefill.max_batch_tokens,
        breakdown: ReserveBreakdown {
            ssm_pool_bytes: 0,
            ssm_snapshot_bytes: 0,
            gdn_two_phase_bytes: 0,
            ple_history_bytes: 0,
            ple_prefill_scratch_bytes: 0,
            batched_k5_staging_bytes: 0,
            lm_head_1bit_bytes: 0,
            cuda_headroom_bytes,
            qsa_side_cache_bytes: 0,
            qsa_fp8_shadow_bytes: 0,
            batched_k5_lane_bytes: 0,
            merged_gate_up_bytes: 0,
            dsv41_seq_state_bytes,
        },
    })
}

/// Dedicated preflight reserve for GLM-5.3 (`glm5_next`), which owns its own
/// KDA/DSA arena (`Glm53ArenaPlan`) and `Glm53WalkScratch` and never allocates
/// the generic Qwen3.5 `SsmStatePool` or paged KV cache.
fn preflight_reserve_glm53(
    args: &cli::ServeArgs,
    is_fq4: bool,
    free_mem: usize,
) -> Result<ReservePreflight> {
    let max_ctx = spark_model::weight_loader::GLM53_MAX_CONTEXT_TOKENS as usize;
    anyhow::ensure!(
        args.max_seq_len > 0 && args.max_seq_len <= max_ctx,
        "GLM-5.3 --max-seq-len {} is outside 1..={max_ctx}",
        args.max_seq_len
    );
    let positions = u32::try_from(args.max_seq_len).context("GLM-5.3 max_seq_len exceeds u32")?;
    let batch = u32::try_from(args.max_batch_size.clamp(1, 8))
        .context("GLM-5.3 max_batch_size conversion")?;
    let arena_plan =
        spark_model::model::glm53::Glm53ArenaPlan::for_context_batch_env(batch, positions, true)?;
    let buffer_arena_bytes =
        usize::try_from(arena_plan.known_bytes).context("GLM-5.3 arena bytes overflow")?;
    let walk_scratch_bytes = usize::try_from(
        spark_model::model::glm53::Glm53Exl3Model::estimated_walk_scratch_bytes(positions, is_fq4)?,
    )
    .context("GLM-5.3 walk scratch bytes overflow")?;
    let cuda_headroom_bytes = 512 * MIB;
    let inference_reserve = checked_preflight_add(
        walk_scratch_bytes,
        cuda_headroom_bytes,
        "GLM-5.3 walk scratch + CUDA headroom",
    )?;
    let total_reserve = checked_preflight_add(
        inference_reserve,
        buffer_arena_bytes,
        "GLM-5.3 total reserve",
    )?;
    if total_reserve > free_mem {
        anyhow::bail!(
            "Preflight failed (GLM-5.3): arena + walk scratch need {:.2} GB \
             (arena={} MB, scratch+headroom={} MB, is_fq4={}) for --max-seq-len={} --max-batch-size={}, \
             but only {:.2} GB is free before weights load.",
            total_reserve as f64 / (1024.0 * 1024.0 * 1024.0),
            buffer_arena_bytes / MIB,
            inference_reserve / MIB,
            is_fq4,
            args.max_seq_len,
            batch,
            free_mem as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }
    let resolved_prefill = super::resolve_prefill_budget(args, 0)?;
    tracing::info!(
        "Preflight reserve (GLM-5.3): arena={} MB (batch={}, positions={}, is_fq4={}), \
         walk_scratch={} MB, headroom={} MB (pre-load free: {:.1} GB)",
        buffer_arena_bytes / MIB,
        batch,
        positions,
        is_fq4,
        walk_scratch_bytes / MIB,
        cuda_headroom_bytes / MIB,
        free_mem as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(ReservePreflight {
        inference_reserve,
        buffer_arena_bytes,
        gdn_two_phase_bytes: 0,
        prefill_budget: resolved_prefill.prefill_budget,
        max_batch_tokens: resolved_prefill.max_batch_tokens,
        breakdown: ReserveBreakdown {
            ssm_pool_bytes: 0,
            ssm_snapshot_bytes: 0,
            gdn_two_phase_bytes: 0,
            ple_history_bytes: 0,
            ple_prefill_scratch_bytes: 0,
            batched_k5_staging_bytes: 0,
            lm_head_1bit_bytes: 0,
            cuda_headroom_bytes: inference_reserve,
            qsa_side_cache_bytes: 0,
            qsa_fp8_shadow_bytes: 0,
            batched_k5_lane_bytes: 0,
            merged_gate_up_bytes: 0,
            dsv41_seq_state_bytes: 0,
        },
    })
}

pub(crate) fn preflight_reserve_with_dir(
    args: &cli::ServeArgs,
    config: &ModelConfig,
    model_dir: Option<&std::path::Path>,
    free_mem: usize,
) -> Result<ReservePreflight> {
    if config.model_type == "glm5_next" {
        let is_fq4 =
            model_dir.is_some_and(spark_model::weight_loader::glm53_fq4::is_glm53_fq4_checkpoint);
        return preflight_reserve_glm53(args, is_fq4, free_mem);
    }
    preflight_reserve(args, config, free_mem)
}

pub(crate) fn preflight_reserve(
    args: &cli::ServeArgs,
    config: &ModelConfig,
    free_mem: usize,
) -> Result<ReservePreflight> {
    if config.model_type == "glm5_next" {
        let model_dir = super::resolve_model_dir(args).ok();
        let is_fq4 = model_dir
            .as_deref()
            .is_some_and(spark_model::weight_loader::glm53_fq4::is_glm53_fq4_checkpoint);
        return preflight_reserve_glm53(args, is_fq4, free_mem);
    }
    if config.model_type == "deepseek_v41" {
        return preflight_reserve_dsv41(args, config, free_mem);
    }
    let num_ssm_layers = config.num_ssm_layers();
    let speculative_drafts = super::speculative_draft_count(args);
    let has_mtp = speculative_drafts.is_some();
    let num_drafts = speculative_drafts.unwrap_or(0);
    let requested_ddtree_capacity = std::env::var("ATLAS_DDTREE_MAX_NODES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok());
    let speculative_geometry = checked_ssm_speculative_geometry(
        has_mtp,
        args.dflash,
        num_drafts,
        requested_ddtree_capacity,
    )?;
    let qsa_side_cache_bytes = qwen4_qsa_side_cache_reserve(args, config)?;
    let qsa_fp8_mode = if qwen4_qsa_fp8_shadow_eligible(config, args.effective_kv_cache_dtype()) {
        spark_model::layers::qwen4_qsa::prefill_fp8::mode()?
    } else {
        None
    };
    let qsa_fp8_shadow_bytes = qwen4_qsa_fp8_shadow_reserve_for_mode(args, config, qsa_fp8_mode)?;
    let qsa_total_bytes = checked_preflight_add(
        qsa_side_cache_bytes,
        qsa_fp8_shadow_bytes,
        "QSA side cache + FP8 shadow",
    )?;
    let (batched_k5_lane_bytes, batched_k5_staging_bytes) =
        qwen4_batched_k5_lane_reserve(args, config)?;
    let qsa_total_bytes = checked_preflight_add(
        qsa_total_bytes,
        batched_k5_lane_bytes,
        "QSA reserves + batched-K5 verify lanes",
    )?;
    let dflash_proposer_state_bytes = dflash_batched_proposer_state_reserve(args)?;
    let ple_allocation_bytes = qwen4_ple_allocation_reserve(args, config)?;
    let (is_discrete, total_vram_bytes) = match atlas_core::device::active_device_props() {
        Some(props) => (!props.is_integrated, Some(props.total_mem_bytes)),
        None => (startup_ledger::is_discrete_device(), None),
    };
    let effective_speculative_headroom_mb = effective_discrete_reserve_mb(
        args.speculative_cuda_headroom_mb,
        total_vram_bytes,
        is_discrete,
    );
    if speculative_drafts.is_some()
        && effective_speculative_headroom_mb != args.speculative_cuda_headroom_mb
    {
        tracing::info!(
            "Speculative CUDA headroom capped on discrete GPU: {} MB (configured: {} MB)",
            effective_speculative_headroom_mb,
            args.speculative_cuda_headroom_mb,
        );
    }
    let base_cuda_headroom = checked_preflight_add(
        speculative_cuda_headroom(speculative_drafts, effective_speculative_headroom_mb),
        dflash_proposer_state_bytes,
        "CUDA headroom + DFlash batched proposer state",
    )?;
    let cuda_headroom = checked_preflight_add(
        base_cuda_headroom,
        qsa_total_bytes,
        "CUDA headroom + QSA reserves",
    )?;
    let decode_ring_slots = if num_ssm_layers > 0 {
        (atlas_kernels::ROLLBACK_RESTEER_CAP as usize)
            .checked_add(1)
            .context("SSM preflight decode ring slot count overflow")?
    } else {
        0
    };
    let decode_ring_slots =
        if spark_model::model::ssm_pool_geometry::ssm_decode_ring_enabled_for_model(
            config.is_qwen4_exp(),
            args.max_batch_size,
        )? {
            decode_ring_slots
        } else {
            0
        };
    let qwen4_compact_spec = compact_spec_mode(CompactSpecModeInput {
        is_qwen4_exp: config.is_qwen4_exp(),
        has_loop_config: config.loop_config.is_some(),
        native_mtp_active: args.speculative,
        dflash_enabled: args.dflash,
        self_speculative: args.self_speculative,
        ngram_speculative: args.ngram_speculative,
        num_intermediates: speculative_geometry.num_intermediates,
    });
    let qwen4_compact_spec_candidate = (args.speculative
        || (args.dflash
            && speculative_geometry.num_intermediates <= QWEN4_COMPACT_MAX_INTERMEDIATES))
        && !args.self_speculative
        && !args.ngram_speculative;
    let pool_base_input = SsmPoolGeometryInput::from_config(
        config,
        args.max_batch_size,
        has_mtp,
        speculative_geometry.num_intermediates,
        spark_model::layers::wy17_lazy_commit(),
    )?;
    let pool_geometry = checked_ssm_pool_geometry(
        pool_base_input.with_qwen4_native_mtp(config, qwen4_compact_spec),
    )?;
    if let Some(warning) = qwen4_compact_ssm_warning_with(
        config,
        pool_base_input,
        pool_geometry.total_bytes,
        pool_geometry.compact_lazy_h,
        qwen4_compact_spec_candidate,
        |name| std::env::var(name).ok(),
    ) {
        tracing::warn!(
            missing_flags = %warning.missing_flags.join(","),
            extra_mib = warning.extra_mib,
            ssm_pool_mib = warning.ssm_pool_mib,
            compact_ssm_pool_mib = warning.compact_ssm_pool_mib,
            "{}",
            warning.message(),
        );
    }
    let ssm_capacity = checked_ssm_preflight_capacity(
        pool_geometry.total_bytes,
        args.max_batch_size,
        num_ssm_layers,
        pool_geometry.h_bytes,
        pool_geometry.conv_bytes,
        args.ssm_cache_slots,
        decode_ring_slots,
    )?;
    let ssm_pool_bytes = ssm_capacity.ssm_pool_bytes;
    let ssm_snapshot_bytes = ssm_capacity.ssm_snapshot_bytes;
    let ssm_prefill_chunk: usize = if num_ssm_layers > 0 {
        args.max_seq_len.min(8192)
    } else {
        0
    };
    // Use the same HSS clamp, additive decode-row allowance, speculative
    // width, and ATLAS_MAX_BATCH_TOKENS override as the runtime allocation.
    // A smaller preflight estimate can pass startup and OOM during the actual
    // arena allocation, especially at C128.
    let resolved_prefill = super::resolve_prefill_budget(args, ssm_prefill_chunk)?;
    super::validate_qwen4_prefill_geometry(config, resolved_prefill.prefill_budget)?;
    if config.is_qwen4_exp() {
        let yarn_active = config.yarn_factor > 0.0
            || (config.max_position_embeddings > 0
                && args.max_seq_len > config.max_position_embeddings);
        spark_model::layers::qwen4_attn_prep::validate_attn16_yarn_prereqs(
            yarn_active,
            spark_model::layers::qwen4_attn_prep::YarnAttn16Prereqs::from_env()?,
        )?;
    }
    let prefill_budget = resolved_prefill.prefill_budget;
    let max_batch_tokens = resolved_prefill.max_batch_tokens;
    spark_runtime::buffers::set_qwen4_fi_gdn_compiled(spark_model::qwen4_fi_gdn_compiled());
    let buffer_arena_bytes = spark_runtime::buffers::BufferSizes::from_config(
        config,
        max_batch_tokens,
        args.max_seq_len,
        args.block_size,
        args.max_batch_size,
    )?
    .total_bytes()?;
    let gdn_two_phase_bytes: usize = checked_gdn_two_phase_bytes(config, max_batch_tokens)?;
    let ple_prefill_scratch_bytes =
        spark_model::factory::step6_reserve::qwen4_ple_prefill_scratch_bytes(
            config,
            max_batch_tokens,
        )?;
    let lm_head_1bit_bytes = spark_model::factory::step6_reserve::qwen4_lm_head_1bit_bytes(config);
    let qwen4_step6_aux_bytes = checked_preflight_add(
        checked_preflight_add(
            ple_prefill_scratch_bytes,
            batched_k5_staging_bytes,
            "Qwen4 PLE prefill scratch + batched-K5 staging",
        )?,
        lm_head_1bit_bytes,
        "Qwen4 Step-6 auxiliary pools",
    )?;
    let merged_gate_up_bytes = cublaslt_merged_gate_up_reserve_bytes(
        config,
        cublaslt_merged_gate_up_explicitly_enabled(),
    )?;
    let (base_inference_reserve, base_total_reserve) = checked_reserve_totals(
        ssm_pool_bytes,
        ssm_snapshot_bytes,
        gdn_two_phase_bytes,
        checked_preflight_add(
            ple_allocation_bytes,
            qwen4_step6_aux_bytes,
            "PLE history + Step-6 auxiliary pools",
        )?,
        cuda_headroom,
        buffer_arena_bytes,
    )?;
    let inference_reserve = checked_preflight_add(
        base_inference_reserve,
        merged_gate_up_bytes,
        "reserve + cuBLASLt NVFP4 merged gate/up",
    )?;
    let total_reserve = checked_preflight_add(
        base_total_reserve,
        merged_gate_up_bytes,
        "total reserve + cuBLASLt NVFP4 merged gate/up",
    )?;
    if total_reserve > free_mem {
        let need_gb = total_reserve as f64 / (1024.0 * 1024.0 * 1024.0);
        let free_gb = free_mem as f64 / (1024.0 * 1024.0 * 1024.0);
        let fixed = ssm_pool_bytes + ssm_snapshot_bytes + ple_allocation_bytes + cuda_headroom;
        let budget_for_seq_term = free_mem.saturating_sub(fixed) / 2;
        let per_tok_bytes = checked_gdn_two_phase_bytes(config, 1)?;
        let suggested = budget_for_seq_term
            .checked_div(per_tok_bytes)
            .map(|q| q.max(2048))
            .unwrap_or(0);
        let hint = if suggested > 0 && suggested < args.max_seq_len {
            format!(
                " Try --max-seq-len {} (or lower --max-batch-size / --num-drafts).",
                suggested
            )
        } else if args.max_batch_size > 1 {
            " Reduce --max-batch-size.".to_string()
        } else {
            " Use a smaller model or a GPU with more memory.".to_string()
        };
        anyhow::bail!(
            "Preflight failed: inference buffers alone need {:.2} GB but only {:.2} GB is free on the GPU \
             (before weights load). SSM pool + GDN chunked prefill scales with --max-seq-len={} × --max-batch-size={}; \
             PLE history scales with --max-batch-size.{}",
            need_gb,
            free_gb,
            args.max_seq_len,
            args.max_batch_size,
            hint,
        );
    }
    tracing::info!(
        "Preflight reserve: inference={} MB, buffer_arena={} MB (pre-load free: {:.1} GB)",
        inference_reserve / (1024 * 1024),
        buffer_arena_bytes / (1024 * 1024),
        free_mem as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    if qsa_side_cache_bytes > 0 {
        tracing::info!(
            "Qwen4 QSA side-cache reserve: {} MB for max_seq_len={} batch={}",
            qsa_side_cache_bytes / (1024 * 1024),
            args.max_seq_len,
            args.max_batch_size,
        );
    }
    if qsa_fp8_shadow_bytes > 0 {
        let v8_layout = spark_model::layers::qwen4_qsa::prefill_fp8::v8_layout()?;
        let total_planes = qsa_fp8_mode
            .map(|mode| {
                spark_model::layers::qwen4_qsa::prefill_fp8::checked_total_shadow_planes(
                    mode,
                    v8_layout,
                    config.num_attention_layers(),
                )
            })
            .transpose()?
            .unwrap_or(0);
        tracing::info!(
            "Qwen4 QSA FP8 shadow reserve: {} bytes ({} MB) for max_seq_len={} batch={} layers={} planes={total_planes} v8_layout={v8_layout:?}",
            qsa_fp8_shadow_bytes,
            qsa_fp8_shadow_bytes / (1024 * 1024),
            args.max_seq_len,
            args.max_batch_size,
            config.num_attention_layers(),
        );
    }
    if ple_allocation_bytes > 0 {
        tracing::info!(
            "Qwen4 PLE history reserve: {} bytes ({} MB) for batch={} (live + checkpoint + intermediate histories)",
            ple_allocation_bytes,
            ple_allocation_bytes / (1024 * 1024),
            args.max_batch_size,
        );
    }
    if dflash_proposer_state_bytes > 0 {
        tracing::info!(
            "DFlash batched proposer state reserve: {} bytes ({} MB) for batch={} window={}",
            dflash_proposer_state_bytes,
            dflash_proposer_state_bytes / MIB,
            args.max_batch_size,
            args.dflash_window_size,
        );
    }
    if merged_gate_up_bytes > 0 {
        tracing::info!(
            "cuBLASLt NVFP4 merged gate/up reserve: {} bytes ({} MB; ATLAS_CUBLASLT_NVFP4_MERGED_GATEUP=1)",
            merged_gate_up_bytes,
            merged_gate_up_bytes / MIB,
        );
    }
    // Q09: per-component breakdown so future MTP/spec-decode reserve
    // jumps are diagnosable from the log alone. Each line is dropped at
    // debug to avoid noise on hot startup paths; flip to info if you
    // need to trace a specific deployment's reserve.
    let spec_on = speculative_drafts.is_some();
    tracing::debug!(
        "Preflight reserve breakdown: \
         ssm_pool={} MB ({} dummy-inclusive slots × {} layers × {} state copies), \
         ssm_snapshot={} MB ({} slots), \
         gdn_two_phase={} MB ({} tokens), \
         ple_history={} MB ({} slots), \
         cuda_headroom={} MB ({}), \
         spec_on={}, num_drafts={}",
        ssm_pool_bytes / (1024 * 1024),
        pool_geometry.total_slots,
        config.num_ssm_layers(),
        pool_geometry.state_copies,
        ssm_snapshot_bytes / (1024 * 1024),
        args.ssm_cache_slots,
        gdn_two_phase_bytes / (1024 * 1024),
        max_batch_tokens,
        ple_allocation_bytes / (1024 * 1024),
        args.max_batch_size,
        cuda_headroom / (1024 * 1024),
        if spec_on { "spec/MTP on" } else { "no spec" },
        spec_on,
        speculative_drafts.map_or(-1, |drafts| drafts as i64),
    );
    Ok(ReservePreflight {
        inference_reserve,
        buffer_arena_bytes,
        gdn_two_phase_bytes,
        prefill_budget,
        max_batch_tokens,
        breakdown: ReserveBreakdown {
            ssm_pool_bytes,
            ssm_snapshot_bytes,
            gdn_two_phase_bytes,
            ple_history_bytes: ple_allocation_bytes,
            ple_prefill_scratch_bytes,
            batched_k5_staging_bytes,
            lm_head_1bit_bytes,
            // `cuda_headroom` already folds the QSA + batched-K5 reserves in;
            // report the speculative/CUDA headroom on its own so no term appears twice.
            cuda_headroom_bytes: cuda_headroom.saturating_sub(qsa_total_bytes),
            qsa_side_cache_bytes,
            qsa_fp8_shadow_bytes,
            batched_k5_lane_bytes,
            merged_gate_up_bytes,
            dsv41_seq_state_bytes: 0,
        },
    })
}

/// Initialize the GPU backend for the active feature.
///
/// Compile-time dispatch:
/// - `cuda` feature → `AtlasCudaBackend` loading PTX modules from `ptx_set`.
/// - `metal` feature → `MetalGpuBackend` loading metallib modules from
///   `atlas_kernels::metallib_modules()`. The `ptx_set` argument is
///   accepted (for ABI symmetry with the cuda variant) but ignored;
///   metal kernels live in a parallel registry.
#[cfg(feature = "cuda")]
pub(crate) fn init_gpu_backend(
    args: &cli::ServeArgs,
    ptx_set: &atlas_kernels::TargetPtxSet,
) -> Result<(std::sync::Arc<dyn spark_runtime::gpu::GpuBackend>, usize)> {
    // Allocation receipt for backend init (context, kernel modules); no ledger row.
    let _receipt = spark_runtime::startup_ledger::scope_guard("gpu-init");
    let gpu: std::sync::Arc<dyn spark_runtime::gpu::GpuBackend> = std::sync::Arc::new(
        spark_runtime::cuda_backend::AtlasCudaBackend::new(args.gpu_ordinal, &ptx_set.modules)
            .context("Failed to initialize CUDA backend")?,
    );
    let total_mem = gpu.total_memory()?;
    let free_mem = gpu.free_memory()?;
    tracing::info!(
        "GPU {}: {:.1} GB total, {:.1} GB free",
        args.gpu_ordinal,
        total_mem as f64 / (1024.0 * 1024.0 * 1024.0),
        free_mem as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok((gpu, free_mem))
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) fn init_gpu_backend(
    args: &cli::ServeArgs,
    _ptx_set: &atlas_kernels::TargetPtxSet,
) -> Result<(std::sync::Arc<dyn spark_runtime::gpu::GpuBackend>, usize)> {
    let modules = atlas_kernels::metallib_modules();
    let gpu: std::sync::Arc<dyn spark_runtime::gpu::GpuBackend> = std::sync::Arc::new(
        spark_runtime::metal_backend::MetalGpuBackend::new(args.gpu_ordinal, &modules)
            .context("Failed to initialize Metal backend")?,
    );
    let total_mem = gpu.total_memory()?;
    let free_mem = gpu.free_memory()?;
    tracing::info!(
        "Metal device {}: {:.1} GB total, {:.1} GB free",
        args.gpu_ordinal,
        total_mem as f64 / (1024.0 * 1024.0 * 1024.0),
        free_mem as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok((gpu, free_mem))
}

/// Bytes per KV block across every attention layer (K + V) at 2 bytes per
/// element (BF16 upper bound). MLA-absorbed caches store one latent head
/// (`build.rs` "MLA absorbed KV cache").
pub(crate) fn kv_block_bytes_all_layers(config: &ModelConfig, block_size: usize) -> Result<usize> {
    kv_block_bytes_all_layers_for_dtype(config, block_size, "bf16")
}

/// Bytes per KV block for one attention layer (K + V) at `dtype`.
fn kv_block_bytes_per_layer(
    config: &ModelConfig,
    block_size: usize,
    dtype: spark_runtime::kv_cache::KvCacheDtype,
) -> Result<usize> {
    use spark_runtime::kv_cache::KvCacheDtype;
    /// Elements per scale group in NVFP4 and TurboQuant KV layouts
    /// (matches `spark_runtime::kv_cache::NVFP4_GROUP_SIZE`).
    const KV_QUANT_GROUP_SIZE: usize = 16;

    let (heads, dim) = if config.kv_lora_rank > 0 {
        (1, config.kv_lora_rank + config.qk_rope_head_dim)
    } else {
        (config.num_key_value_heads, config.head_dim)
    };
    let elems_per_side = heads
        .checked_mul(dim)
        .and_then(|b| b.checked_mul(block_size))
        .context("KV block element count overflow")?;
    let side_bytes = |dt: KvCacheDtype| -> Result<usize> {
        match dt {
            KvCacheDtype::Bf16
            | KvCacheDtype::Bf16KTurbo4V
            | KvCacheDtype::Bf16KTurbo3V
            | KvCacheDtype::Bf16KTurbo2V => elems_per_side
                .checked_mul(2)
                .context("KV block byte overflow"),
            KvCacheDtype::Fp8
            | KvCacheDtype::Fp8KTurbo4V
            | KvCacheDtype::Fp8KTurbo3V
            | KvCacheDtype::Fp8KTurbo2V => Ok(elems_per_side),
            KvCacheDtype::Nvfp4
            | KvCacheDtype::Turbo4
            | KvCacheDtype::Turbo4KTurbo3V
            | KvCacheDtype::Turbo4KTurbo8V => (elems_per_side / 2)
                .checked_add(elems_per_side / KV_QUANT_GROUP_SIZE)
                .context("KV block byte overflow"),
            KvCacheDtype::Turbo3 | KvCacheDtype::Turbo3KTurbo8V => elems_per_side
                .checked_mul(3)
                .map(|n| n / 8)
                .and_then(|d| d.checked_add(elems_per_side / KV_QUANT_GROUP_SIZE))
                .context("KV block byte overflow"),
            KvCacheDtype::Turbo2 => (elems_per_side / 4)
                .checked_add(elems_per_side / KV_QUANT_GROUP_SIZE)
                .context("KV block byte overflow"),
            KvCacheDtype::Turbo8 => (elems_per_side / KV_QUANT_GROUP_SIZE)
                .checked_mul(2)
                .and_then(|s| elems_per_side.checked_add(s))
                .context("KV block byte overflow"),
        }
    };
    let (k_dt, v_dt) = dtype.kv_pair();
    side_bytes(k_dt)?
        .checked_add(side_bytes(v_dt)?)
        .context("KV block K+V byte overflow")
}

/// Bytes per KV block across every attention layer (K + V) for the requested
/// `--kv-cache-dtype` (`bf16`, `fp8`, `nvfp4`, `turbo*`, or asymmetric
/// `*_turbo*v`), matching [`spark_runtime::kv_cache::KvCacheConfig::block_bytes_kv_all_layers`].
/// Unrecognized dtype strings fall back conservatively to BF16 (`2 B/elem`).
pub(crate) fn kv_block_bytes_all_layers_for_dtype(
    config: &ModelConfig,
    block_size: usize,
    kv_cache_dtype: &str,
) -> Result<usize> {
    let dtype = kv_cache_dtype
        .trim()
        .to_ascii_lowercase()
        .parse::<spark_runtime::kv_cache::KvCacheDtype>()
        .unwrap_or(spark_runtime::kv_cache::KvCacheDtype::Bf16);
    kv_block_bytes_per_layer(config, block_size, dtype)?
        .checked_mul(config.num_attention_layers())
        .context("KV block byte overflow")
}

/// Bytes per KV block across every attention layer (K + V) honoring
/// `--kv-cache-dtype`, `--kv-high-precision-layers` / `--kv-high-precision-layer-set`,
/// and `ATLAS_KV_HIGH_PRECISION_DTYPE` (matching `serve_phases::resolve_kv_cache_config`
/// and `kv_dtypes`).
pub(crate) fn kv_block_bytes_all_layers_with_hp(
    config: &ModelConfig,
    block_size: usize,
    kv_cache_dtype: &str,
    kv_high_precision_layers: &str,
    kv_high_precision_layer_set: &str,
) -> Result<usize> {
    let hp_dtype = crate::main_modules::resolve_kv_high_precision_dtype_from_env()?;
    kv_block_bytes_all_layers_with_hp_dtype(
        config,
        block_size,
        kv_cache_dtype,
        kv_high_precision_layers,
        kv_high_precision_layer_set,
        hp_dtype,
    )
}

/// Pure helper computing bytes per KV block across all attention layers for an
/// explicit `hp_dtype` high-precision tier (`Bf16`, `Turbo8`, or `Fp8`).
pub(crate) fn kv_block_bytes_all_layers_with_hp_dtype(
    config: &ModelConfig,
    block_size: usize,
    kv_cache_dtype: &str,
    kv_high_precision_layers: &str,
    kv_high_precision_layer_set: &str,
    hp_dtype: spark_runtime::kv_cache::KvCacheDtype,
) -> Result<usize> {
    use spark_runtime::kv_cache::KvCacheDtype;

    let num_attn_layers = config.num_attention_layers();
    if num_attn_layers == 0 {
        return Ok(0);
    }
    let base_dtype = kv_cache_dtype
        .trim()
        .to_ascii_lowercase()
        .parse::<KvCacheDtype>()
        .unwrap_or(KvCacheDtype::Bf16);
    let hp_per_layer = kv_block_bytes_per_layer(config, block_size, hp_dtype)?;
    if base_dtype == hp_dtype {
        return hp_per_layer
            .checked_mul(num_attn_layers)
            .context("KV block byte overflow");
    }

    let hp_layer_set: std::collections::BTreeSet<usize> = kv_high_precision_layer_set
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<usize>().ok())
        .filter(|&idx| idx < num_attn_layers)
        .collect();
    let hp_layers = if !hp_layer_set.is_empty() {
        hp_layer_set.len()
    } else {
        let mut hp_each_end: usize = match kv_high_precision_layers
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "max" | "all" => num_attn_layers,
            "auto" => 2,
            s => s.parse().unwrap_or(0),
        };
        if hp_each_end == 0
            && matches!(
                base_dtype,
                KvCacheDtype::Turbo3
                    | KvCacheDtype::Turbo4
                    | KvCacheDtype::Turbo8
                    | KvCacheDtype::Turbo4KTurbo3V
                    | KvCacheDtype::Turbo4KTurbo8V
                    | KvCacheDtype::Turbo3KTurbo8V
                    | KvCacheDtype::Bf16KTurbo4V
                    | KvCacheDtype::Bf16KTurbo3V
                    | KvCacheDtype::Fp8KTurbo4V
                    | KvCacheDtype::Fp8KTurbo3V
                    | KvCacheDtype::Bf16KTurbo2V
                    | KvCacheDtype::Fp8KTurbo2V
            )
        {
            hp_each_end = ((num_attn_layers as f32 / 3.0).ceil() as usize).max(2);
        }
        hp_each_end.saturating_mul(2).min(num_attn_layers)
    };
    let quant_layers = num_attn_layers.saturating_sub(hp_layers);
    let quant_per_layer = kv_block_bytes_per_layer(config, block_size, base_dtype)?;
    let hp_total = hp_per_layer
        .checked_mul(hp_layers)
        .context("KV high-precision layer byte overflow")?;
    let quant_total = quant_per_layer
        .checked_mul(quant_layers)
        .context("KV quantized layer byte overflow")?;
    hp_total
        .checked_add(quant_total)
        .context("KV mixed-precision block byte overflow")
}

/// Bytes per KV block across every attention layer for the active CLI flags.
pub(crate) fn kv_block_bytes_all_layers_for_args(
    config: &ModelConfig,
    args: &cli::ServeArgs,
) -> Result<usize> {
    kv_block_bytes_all_layers_with_hp(
        config,
        args.block_size,
        args.effective_kv_cache_dtype(),
        &args.kv_high_precision_layers,
        &args.kv_high_precision_layer_set,
    )
}

/// The addressable cap the factory applies to the KV pool: `batch x
/// (blocks/seq + 1 spare) + 1 dummy` blocks (`build.rs` "KV cache capped to
/// addressable size"). An upper bound only: at batch 8 / 135168 it is ~25 GiB
/// and at C128 / 262144 ~800 GiB, far above what the factory allocates.
pub(crate) fn kv_cache_addressable_bytes(
    max_batch_size: usize,
    max_seq_len: usize,
    block_size: usize,
    block_bytes_all_layers: usize,
) -> Result<usize> {
    let blocks_per_seq = max_seq_len.div_ceil(block_size.max(1));
    max_batch_size
        .checked_mul(
            blocks_per_seq
                .checked_add(1)
                .context("KV blocks/seq overflow")?,
        )
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(block_bytes_all_layers))
        .context("KV pool byte overflow")
}

/// What the factory will actually allocate: `min(addressable, budget)` with
/// `budget = (free - inference_reserve) x gpu_memory_utilization`
/// (`build.rs` "Size KV cache from actual free memory"). Mirrors the factory
/// so a projection never refuses a multi-sequence recipe the factory serves
/// by capping the pool to its budget.
pub(crate) fn kv_cache_projected_bytes(
    addressable_bytes: usize,
    mem_available: usize,
    inference_reserve: usize,
    gpu_memory_utilization: f64,
) -> usize {
    let allocatable = mem_available.saturating_sub(inference_reserve);
    let budget = (allocatable as f64 * gpu_memory_utilization.clamp(0.0, 1.0)) as usize;
    addressable_bytes.min(budget)
}

/// Bytes the Qwen4 builder allocates AFTER the target layers and BEFORE the
/// arena/KV sizing: the conservative sum of both routed transposed-expert
/// slabs, including their two 256-byte front guards. Down is allocated only
/// after gate/up originals are freed; this estimate takes no reclaim credit.
/// Also includes the native-MTP layer net of its own
/// transpose (r8 `QWEN4_MTP_UNIFIED_T_ENGAGED net_alloc_mib=1033` + 0.26 GiB
/// MTP KV, rounded up to 1.2 GiB) and the NVFP4 LM head (vocab x hidden x
/// 9/16). Zero for every other family.
pub(crate) fn qwen4_construction_transient_bytes(
    config: &ModelConfig,
    native_mtp: bool,
) -> Result<usize> {
    if !config.is_qwen4_exp() {
        return Ok(0);
    }
    const ROUTED_TRANSPOSED_SLAB_BYTES: usize = 1_415_578_112;
    const NATIVE_MTP_LAYER_NET_BYTES: usize = 1_200 * MIB;
    let lm_head_nvfp4 = config
        .vocab_size
        .checked_mul(config.hidden_size)
        .and_then(|bytes| bytes.checked_mul(9))
        .map(|bytes| bytes / 16)
        .context("Qwen4 NVFP4 LM head byte estimate overflow")?;
    let mtp = if native_mtp {
        NATIVE_MTP_LAYER_NET_BYTES
    } else {
        0
    };
    let shard_divisor = config
        .ep_world_size
        .max(1)
        .saturating_mul(config.pp_world_size.max(1));
    let routed_slab = ROUTED_TRANSPOSED_SLAB_BYTES / shard_divisor;
    routed_slab
        .checked_add(mtp)
        .and_then(|bytes| bytes.checked_add(lm_head_nvfp4))
        .context("Qwen4 construction transient overflow")
}

/// Partial pre-construction projection against real `MemAvailable`. Eager QSA
/// shadows use their addressable upper-bound reserve; additional prefill
/// scratch and lazy request caches are not modeled. This is not a peak bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StartupProjection {
    pub(crate) mem_available_bytes: usize,
    pub(crate) target_construction_bytes: usize,
    pub(crate) qwen4_transient_bytes: usize,
    pub(crate) pools_bytes: usize,
    pub(crate) buffer_arena_bytes: usize,
    pub(crate) kv_projected_bytes: usize,
    pub(crate) qsa_fp8_shadow_bytes: usize,
    pub(crate) merged_gate_up_bytes: usize,
    pub(crate) floor_bytes: usize,
    pub(crate) is_discrete: bool,
}

impl StartupProjection {
    /// Sum of the modeled allocations, not the complete startup peak.
    pub(crate) fn need_bytes(&self) -> usize {
        self.target_construction_bytes
            .saturating_add(self.qwen4_transient_bytes)
            .saturating_add(self.pools_bytes)
            .saturating_add(self.buffer_arena_bytes)
            .saturating_add(self.kv_projected_bytes)
            .saturating_add(self.qsa_fp8_shadow_bytes)
            .saturating_add(self.merged_gate_up_bytes)
    }

    /// Remaining memory after modeled allocations. Reclaims from unified MoE
    /// transpose and the BF16 lm_head are omitted, as are additional scratch
    /// allocations, so this value is neither a lower nor an upper bound. The
    /// end-of-load ledger, not this projection, enforces the measured floor.
    pub(crate) fn projected_post_start_bytes(&self) -> usize {
        self.mem_available_bytes.saturating_sub(self.need_bytes())
    }

    pub(crate) fn summary(&self) -> String {
        let avail_label = if self.is_discrete {
            "GPU VRAM"
        } else {
            "MemAvailable"
        };
        let merged_clause = if self.merged_gate_up_bytes > 0 {
            format!(" + merged gate/up {}", self.merged_gate_up_bytes / MIB)
        } else {
            String::new()
        };
        format!(
            "target construction {} + qwen4 transient {} + pools {} + arena {} + KV (factory-capped) {} + eager QSA shadows (addressable upper bound) {}{merged_clause} = modeled need {} MiB; projected post-start {avail_label} {} MiB vs floor {} MiB (partial estimate, not a peak bound: excludes additional prefill scratch, lazy request caches, and transpose/lm_head reclaim)",
            self.target_construction_bytes / MIB,
            self.qwen4_transient_bytes / MIB,
            self.pools_bytes / MIB,
            self.buffer_arena_bytes / MIB,
            self.kv_projected_bytes / MIB,
            self.qsa_fp8_shadow_bytes / MIB,
            self.need_bytes() / MIB,
            self.projected_post_start_bytes() / MIB,
            self.floor_bytes / MIB,
        )
    }
}

/// Build the projection from the CLI, config, and pre-load preflight terms
/// against an explicit available-memory reading and floor (host `MemAvailable`
/// on UMA, GPU VRAM `available_free` on discrete GPUs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn startup_projection(
    args: &cli::ServeArgs,
    config: &ModelConfig,
    breakdown: &ReserveBreakdown,
    buffer_arena_bytes: usize,
    inference_reserve: usize,
    available_bytes: usize,
    floor_bytes: usize,
    is_discrete: bool,
) -> Result<StartupProjection> {
    let (target_construction_bytes, kv_projected) =
        if matches!(config.model_type.as_str(), "glm5_next" | "deepseek_v41") {
            (0, 0)
        } else {
            let block_bytes = kv_block_bytes_all_layers_for_args(config, args)?;
            let kv_uncapped = matches!(
                std::env::var("FLUX_KV_POOL_UNCAPPED")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("1" | "true" | "TRUE" | "yes" | "YES")
            );
            let addressable = match args.kv_pool_tokens {
                Some(tokens) => {
                    spark_model::factory::kv_pool::requested_pool_blocks_with_prefix_cache(
                        tokens,
                        args.max_seq_len,
                        args.max_batch_size,
                        args.block_size,
                        args.enable_prefix_caching || kv_uncapped,
                    )
                    .checked_mul(block_bytes)
                    .context("KV pool byte overflow")?
                }
                None => kv_cache_addressable_bytes(
                    args.max_batch_size,
                    args.max_seq_len,
                    args.block_size,
                    block_bytes,
                )?,
            };
            let projected = kv_cache_projected_bytes(
                addressable,
                available_bytes,
                inference_reserve,
                args.gpu_memory_utilization,
            );
            (
                super::weights::construction_overhead_bytes(config).total(),
                projected,
            )
        };
    Ok(StartupProjection {
        mem_available_bytes: available_bytes,
        target_construction_bytes,
        qwen4_transient_bytes: qwen4_construction_transient_bytes(
            config,
            super::speculative_draft_count(args).is_some(),
        )?,
        pools_bytes: breakdown
            .model_state_pools_bytes()
            .saturating_add(breakdown.dsv41_seq_state_bytes),
        buffer_arena_bytes,
        kv_projected_bytes: kv_projected,
        qsa_fp8_shadow_bytes: breakdown.qsa_fp8_shadow_bytes,
        merged_gate_up_bytes: breakdown.merged_gate_up_bytes,
        floor_bytes,
        is_discrete,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn post_load_memory_audit(
    args: &cli::ServeArgs,
    config: &ModelConfig,
    gpu: &dyn spark_runtime::gpu::GpuBackend,
    weight_bytes: usize,
    free_mem: usize,
    inference_reserve: usize,
    total_reserve: usize,
    gdn_two_phase_bytes: usize,
    max_batch_tokens_pre: usize,
    breakdown: &ReserveBreakdown,
) -> Result<()> {
    let estimated_free = free_mem.saturating_sub(weight_bytes);
    let actual_free = gpu.free_memory().unwrap_or(estimated_free);
    let available_free = if actual_free > 0 {
        actual_free
    } else {
        estimated_free
    };
    if available_free < total_reserve {
        let avail_gb = available_free as f64 / (1024.0 * 1024.0 * 1024.0);
        let need_gb = total_reserve as f64 / (1024.0 * 1024.0 * 1024.0);
        let hint = if args.max_batch_size > 1 {
            format!(
                " Reduce --max-batch-size (currently {}) or --max-seq-len (currently {}).",
                args.max_batch_size, args.max_seq_len
            )
        } else {
            format!(
                " Reduce --max-seq-len (currently {}) or use a smaller model.",
                args.max_seq_len
            )
        };
        anyhow::bail!(
            "Insufficient GPU memory for inference buffers. \
             After loading {:.2} GB of weights, only {:.2} GB remains \
             but {:.2} GB is needed for SSM state pool ({} slots × {} layers) + scratch buffers.{}",
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            avail_gb,
            need_gb,
            args.max_batch_size,
            config.num_ssm_layers(),
            hint,
        );
    }
    // Pre-construction projection: on UMA (GB10), project against host
    // `MemAvailable` and the UMA qualification floor; on discrete GPUs, project
    // KV cache and headroom against VRAM `available_free` and the discrete VRAM
    // floor so host RAM neither inflates nor falsely constrains discrete VRAM.
    let is_discrete = !gpu.is_unified_memory() || startup_ledger::is_discrete_device();
    let projection_inputs = if is_discrete {
        let total_vram = gpu
            .total_memory()
            .ok()
            .filter(|&b| b > 0)
            .or_else(|| atlas_core::device::active_device_props().map(|p| p.total_mem_bytes));
        let floor = super::startup_ledger::discrete_vram_floor_bytes(total_vram);
        Some((available_free, floor))
    } else {
        startup_ledger::mem_available_bytes()
            .map(|mem| Ok::<_, anyhow::Error>((mem, startup_ledger::memavailable_floor_bytes()?)))
            .transpose()?
    };
    if let Some((mem_available, floor_bytes)) = projection_inputs {
        let projection = startup_projection(
            args,
            config,
            breakdown,
            total_reserve.saturating_sub(inference_reserve),
            inference_reserve,
            mem_available,
            floor_bytes,
            is_discrete,
        )?;
        tracing::info!(
            target: "atlas_startup_budget",
            mem_available_mib = mem_available / MIB,
            need_mib = projection.need_bytes() / MIB,
            kv_projected_mib = projection.kv_projected_bytes / MIB,
            projected_post_start_mib = projection.projected_post_start_bytes() / MIB,
            floor_mib = projection.floor_bytes / MIB,
            "STARTUP_BUDGET_PROJECTION {}",
            projection.summary()
        );
        startup_ledger::record(
            "projection/pre-construction",
            projection.summary(),
            Some(projection.need_bytes()),
            None,
        );
    }
    if gdn_two_phase_bytes > 0 {
        tracing::info!(
            "GDN chunked prefill reserve: {} MB (chunk_size={}, max_seq_len={})",
            gdn_two_phase_bytes / (1024 * 1024),
            max_batch_tokens_pre,
            args.max_seq_len,
        );
    }
    tracing::info!(
        "Weights: {:.2} GB, estimated free: {:.1} GB, actual free: {:.1} GB (reserve: {} MB)",
        weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        estimated_free as f64 / (1024.0 * 1024.0 * 1024.0),
        actual_free as f64 / (1024.0 * 1024.0 * 1024.0),
        inference_reserve / (1024 * 1024),
    );
    Ok(())
}

/// Initialize the REST retrieval draft store against the tokenizer the
/// server actually loaded.
///
/// Call once, after the tokenizer is available: the store carries the
/// fingerprint of the `tokenizer.json` it was built from, and a mismatch
/// is FATAL. Token ids minted by a different tokenizer are not
/// lower-quality drafts, they are noise — every one of them would be
/// rejected at verify while still costing a verify slot.
///
/// A no-op returning `Ok(())` when `ATLAS_REST_STORE` is unset, which is
/// the default.
pub(crate) fn init_rest_store(model_dir: &std::path::Path) -> Result<()> {
    if std::env::var_os("ATLAS_REST_STORE").is_none() {
        return Ok(());
    }
    // The same file `ChatTokenizer::from_model_dir` loads, so the
    // fingerprint is taken over the bytes actually in use.
    let tokenizer_path = crate::tokenizer::ChatTokenizer::resolve_tokenizer_json_path(model_dir);
    let tokenizer_json = std::fs::read(&tokenizer_path).with_context(|| {
        format!(
            "ATLAS_REST_STORE is set but {} could not be read to validate the store",
            tokenizer_path.display()
        )
    })?;
    crate::rest_store::init(&tokenizer_json).context("REST draft store rejected at startup")?;
    Ok(())
}

/// Fail closed before weights load when `ATLAS_W4A4_DECODE_SK3=1` (or its
/// `FLUX_W4A4_DECODE_SK3=1` alias) is paired with a configuration that can
/// exceed the kernel's 16-row ceiling (`W4A4_DECODE_SK3_MAX_M`) or silently
/// disable SK3 at runtime.
pub(in crate::main_modules) fn validate_w4a4_decode_sk3_startup(
    args: &cli::ServeArgs,
) -> Result<()> {
    validate_w4a4_decode_sk3_startup_with_env(args, &|key| std::env::var(key).ok())
}

/// Pure env-injected variant of [`validate_w4a4_decode_sk3_startup`] shared by
/// startup preflight, `/switch` preflight, and deterministic unit tests.
pub(in crate::main_modules) fn validate_w4a4_decode_sk3_startup_with_env(
    args: &cli::ServeArgs,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<()> {
    let resolve_pair = |atlas_key: &str, flux_key: &str| -> Option<String> {
        env_lookup(atlas_key).or_else(|| env_lookup(flux_key))
    };

    let sk3_raw = resolve_pair("ATLAS_W4A4_DECODE_SK3", "FLUX_W4A4_DECODE_SK3");
    let sk3_enabled = match sk3_raw.as_deref().map(str::trim) {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(other) => {
            anyhow::bail!(
                "ATLAS_W4A4_DECODE_SK3 / FLUX_W4A4_DECODE_SK3 must be strictly 0 or 1, got {other:?}"
            );
        }
    };
    if !sk3_enabled {
        return Ok(());
    }

    if let Some(det_raw) = resolve_pair("ATLAS_DETERMINISTIC_BATCH", "FLUX_DETERMINISTIC_BATCH")
        && det_raw.trim() == "1"
    {
        anyhow::bail!(
            "ATLAS_W4A4_DECODE_SK3=1 cannot be combined with ATLAS_DETERMINISTIC_BATCH=1: \
             deterministic batching disables W4A4 SK3 and would silently fall back to W4A16. \
             Set ATLAS_W4A4_DECODE_SK3=0 or disable ATLAS_DETERMINISTIC_BATCH."
        );
    }

    let max_m = spark_model::layers::ops::W4A4_DECODE_SK3_MAX_M as usize;
    if args.max_batch_size > 1 {
        anyhow::bail!(
            "ATLAS_W4A4_DECODE_SK3=1 is unsupported with --max-batch-size {} (> 1): \
             above {max_m} rows the W4A4 SK3 kernel cannot run and the engine would change \
             precision (W4A4 -> W4A16) during an answer. Use --max-batch-size 1 or set \
             ATLAS_W4A4_DECODE_SK3=0.",
            args.max_batch_size,
        );
    }

    let mut verify_gamma = super::speculative_draft_count(args).unwrap_or(0);
    if args.dflash
        && let Some(cap_raw) = resolve_pair("ATLAS_DFLASH_DRAFT_CAP", "FLUX_DFLASH_DRAFT_CAP")
        && let Ok(cap) = cap_raw.trim().parse::<usize>()
    {
        verify_gamma = verify_gamma.max(cap);
    }
    let verify_rows = verify_gamma.saturating_add(1);
    if verify_rows > max_m {
        anyhow::bail!(
            "ATLAS_W4A4_DECODE_SK3=1 is unsupported with verify width {verify_rows} rows \
             (gamma={verify_gamma}, max={max_m}): above {max_m} rows the W4A4 SK3 kernel \
             cannot run and the engine would change precision (W4A4 -> W4A16) during an answer. \
             Lower --dflash-gamma / --num-drafts to <= {} or set ATLAS_W4A4_DECODE_SK3=0.",
            max_m.saturating_sub(1),
        );
    }

    Ok(())
}

/// Fail closed before GPU init and weight loading when a Qwen4 MoE launch sets
/// `ATLAS_QWEN4_QTIP_MOE_DIR` (or `FLUX_QWEN4_QTIP_MOE_DIR`) to a directory
/// that does not exist or is missing either canonical QTIP sidecar `.bin` file.
pub(in crate::main_modules) fn validate_qtip_sidecar_startup(config: &ModelConfig) -> Result<()> {
    validate_qtip_sidecar_startup_with_env(
        config,
        &|key| std::env::var(key).ok(),
        &spark_model::layers::moe::qtip_sidecar_files_present,
    )
}

/// Pure env- and filesystem-injected variant of [`validate_qtip_sidecar_startup`]
/// shared by startup preflight, `/switch` preflight, and deterministic unit tests.
pub(in crate::main_modules) fn validate_qtip_sidecar_startup_with_env(
    config: &ModelConfig,
    env_lookup: &dyn Fn(&str) -> Option<String>,
    sidecar_present: &dyn Fn(&std::path::Path) -> bool,
) -> Result<()> {
    if !config.is_qwen4_exp() || config.num_experts == 0 {
        return Ok(());
    }
    let atlas_key = spark_model::layers::moe::QTIP_MOE_DIR_ENV;
    let flux_key = "FLUX_QWEN4_QTIP_MOE_DIR";
    let configured = env_lookup(atlas_key)
        .filter(|v| !v.trim().is_empty())
        .map(|v| (atlas_key, v))
        .or_else(|| {
            env_lookup(flux_key)
                .filter(|v| !v.trim().is_empty())
                .map(|v| (flux_key, v))
        });
    let Some((key, raw_dir)) = configured else {
        return Ok(());
    };
    let dir = raw_dir.trim();
    let path = std::path::Path::new(dir);
    if !sidecar_present(path) {
        anyhow::bail!(
            "{key}={dir} is missing required QTIP MoE sidecar files ({} and/or {}) — \
             refusing startup before weight load. Mount or generate the QTIP sidecar \
             directory or unset {key}.",
            spark_model::layers::moe::QTIP_W13_FILENAME,
            spark_model::layers::moe::QTIP_W2_FILENAME,
        );
    }
    Ok(())
}

#[cfg(test)]
mod dflash_preflight_shape_tests {
    use super::{MIB, dflash_batched_proposer_state_bytes, speculative_cuda_headroom};

    #[test]
    fn dflash_block16_reserves_for_fifteen_drafts() {
        assert_eq!(
            speculative_cuda_headroom(Some(15), 4096),
            4 * 1024 * 1024 * 1024
        );
    }

    #[test]
    fn plain_decode_keeps_the_small_reserve() {
        assert_eq!(speculative_cuda_headroom(None, 4096), 512 * 1024 * 1024);
    }

    #[test]
    fn dflash_batched_proposer_state_scales_with_batch_and_window() {
        // C=1 or non-DFlash adds zero extra batched proposer headroom.
        assert_eq!(
            dflash_batched_proposer_state_bytes(true, 1, 4096, 262_144).unwrap(),
            0
        );
        assert_eq!(
            dflash_batched_proposer_state_bytes(false, 16, 4096, 262_144).unwrap(),
            0
        );
        // C=16 at 4096 window reserves 16 * 200 MiB = 3200 MiB.
        assert_eq!(
            dflash_batched_proposer_state_bytes(true, 16, 4096, 262_144).unwrap(),
            16 * 200 * MIB
        );
        // Half window (2048) scales proportionally to 100 MiB/seq.
        assert_eq!(
            dflash_batched_proposer_state_bytes(true, 16, 2048, 262_144).unwrap(),
            16 * 100 * MIB
        );
        // Window=0 (full attention) caps at the 4096-slot resident ring.
        assert_eq!(
            dflash_batched_proposer_state_bytes(true, 8, 0, 262_144).unwrap(),
            8 * 200 * MIB
        );
        // Overflow fails closed.
        assert!(dflash_batched_proposer_state_bytes(true, usize::MAX, 4096, 262_144).is_err());
    }
}

#[cfg(test)]
mod qsa_fp8_shared_v8_preflight_tests {
    use super::{
        ModelConfig, cli, qwen4_qsa_fp8_shadow_reserve, qwen4_qsa_fp8_shadow_reserve_for_mode,
    };
    use crate::cli::{Cli, Command};
    use clap::Parser;
    use spark_model::layers::qwen4_qsa::prefill_fp8::Mode;

    fn serve_args() -> cli::ServeArgs {
        let cli = Cli::try_parse_from(["spark", "serve", "nvidia/model"]).unwrap();
        match cli.command {
            Command::Serve(args) => args,
        }
    }

    fn qwen4_qsa_config() -> ModelConfig {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "qwen4_exp".to_string();
        config.qwen4_qsa = true;
        config
    }

    #[test]
    fn shared_v8_mode_reserves_thirteen_planes_and_reclaims_eleven_planes_at_262k() {
        let config = qwen4_qsa_config();
        let mut args = serve_args();
        args.block_size = 16;
        args.max_batch_size = 1;

        args.max_seq_len = 32_768;
        assert_eq!(
            qwen4_qsa_fp8_shadow_reserve_for_mode(&args, &config, Some(Mode::QkPv)).unwrap(),
            218_316_800
        );
        assert_eq!(
            qwen4_qsa_fp8_shadow_reserve_for_mode(&args, &config, Some(Mode::Qk)).unwrap(),
            201_523_200
        );

        args.max_seq_len = 135_168;
        assert_eq!(
            qwen4_qsa_fp8_shadow_reserve_for_mode(&args, &config, Some(Mode::QkPv)).unwrap(),
            899_891_200
        );

        args.max_seq_len = 262_144;
        let shared =
            qwen4_qsa_fp8_shadow_reserve_for_mode(&args, &config, Some(Mode::QkPv)).unwrap();
        let per_layer = qwen4_qsa_fp8_shadow_reserve(&args, &config, true).unwrap();
        assert_eq!(shared, 1_745_043_456);
        assert_eq!(per_layer, 3_221_618_688);
        assert_eq!(per_layer - shared, 1_476_575_232);
        assert_eq!(
            qwen4_qsa_fp8_shadow_reserve_for_mode(&args, &config, Some(Mode::Qk)).unwrap(),
            1_610_809_344
        );
        assert_eq!(
            qwen4_qsa_fp8_shadow_reserve_for_mode(&args, &config, None).unwrap(),
            0
        );
    }
}

#[cfg(test)]
#[path = "preflight_ssm_capacity_tests.rs"]
mod ssm_capacity_tests;

#[cfg(test)]
#[path = "preflight_arena_tests.rs"]
mod arena_tests;

#[cfg(test)]
#[path = "preflight_projection_tests.rs"]
mod projection_tests;

#[cfg(test)]
mod discrete_preflight_tests {
    use super::{
        MIB, ModelConfig, ReserveBreakdown, cli, effective_discrete_reserve_mb,
        qwen4_construction_transient_bytes, startup_projection,
    };
    use crate::cli::{Cli, Command};
    use clap::Parser;

    const GIB: usize = 1024 * MIB;

    fn serve_args() -> cli::ServeArgs {
        let cli = Cli::try_parse_from(["spark", "serve", "nvidia/model"]).unwrap();
        match cli.command {
            Command::Serve(args) => args,
        }
    }

    #[test]
    fn discrete_reserve_cap_scales_small_gpus_and_leaves_uma_and_large_gpus_intact() {
        // UMA GB10 is always untouched.
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(16 * GIB), false),
            4096
        );
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(128 * GIB), false),
            4096
        );

        // Discrete GPUs <= 48 GiB cap default 4096 MB to min(configured, max(512, total_mb / 8)).
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(2 * GIB), true),
            512
        );
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(4 * GIB), true),
            512
        );
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(8 * GIB), true),
            1024
        );
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(16 * GIB), true),
            2048
        );
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(24 * GIB), true),
            3072
        );
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(32 * GIB), true),
            4096
        );
        // Real 32 GB RTX 5090 reports ~32,607 MiB -> 4075 MiB.
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(32_607 * MIB), true),
            4075
        );

        // Explicit smaller operator settings are never raised.
        assert_eq!(
            effective_discrete_reserve_mb(256, Some(16 * GIB), true),
            256
        );
        assert_eq!(
            effective_discrete_reserve_mb(1024, Some(16 * GIB), true),
            1024
        );
        assert_eq!(effective_discrete_reserve_mb(0, Some(16 * GIB), true), 0);

        // Large discrete GPUs (> 48 GiB: 72 / 96 / 288 GiB) leave configured values intact.
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(72 * GIB), true),
            4096
        );
        assert_eq!(
            effective_discrete_reserve_mb(8192, Some(96 * GIB), true),
            8192
        );
        assert_eq!(
            effective_discrete_reserve_mb(4096, Some(288 * GIB), true),
            4096
        );
    }

    #[test]
    fn qwen4_routed_transposed_slab_scales_by_ep_times_pp() {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "qwen4_exp".to_string();
        let lm_head = config.vocab_size * config.hidden_size * 9 / 16;

        config.ep_world_size = 1;
        config.pp_world_size = 1;
        assert_eq!(
            qwen4_construction_transient_bytes(&config, false).unwrap(),
            1_415_578_112 + lm_head
        );

        config.ep_world_size = 2;
        config.pp_world_size = 1;
        assert_eq!(
            qwen4_construction_transient_bytes(&config, false).unwrap(),
            1_415_578_112 / 2 + lm_head
        );

        config.ep_world_size = 2;
        config.pp_world_size = 2;
        assert_eq!(
            qwen4_construction_transient_bytes(&config, false).unwrap(),
            1_415_578_112 / 4 + lm_head
        );
    }

    #[test]
    fn discrete_projection_sizes_kv_from_vram_free_and_discrete_floor() {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "qwen4_exp".to_string();
        let mut args = serve_args();
        args.max_batch_size = 8;
        args.max_seq_len = 135_168;
        args.block_size = 16;
        args.gpu_memory_utilization = 0.90;

        // Discrete 16 GB GPU with 6 GiB VRAM left after weights and 1 GiB inference reserve:
        // projected KV must be bounded by (6 - 1) * 0.90 = 4.5 GiB, not host RAM.
        let proj = startup_projection(
            &args,
            &config,
            &ReserveBreakdown::default(),
            GIB,
            GIB,
            6 * GIB,
            256 * MIB,
            true,
        )
        .unwrap();
        assert_eq!(proj.mem_available_bytes, 6 * GIB);
        assert_eq!(proj.floor_bytes, 256 * MIB);
        assert_eq!(proj.kv_projected_bytes, ((5 * GIB) as f64 * 0.90) as usize);
        assert!(proj.summary().contains("projected post-start GPU VRAM"));
    }

    #[test]
    fn kv_block_bytes_respect_actual_kv_cache_dtype_and_c64_gdn_retain_matches_runtime() {
        use super::{kv_block_bytes_all_layers, kv_block_bytes_all_layers_for_dtype};

        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "qwen4_exp".to_string();

        // Flash-Next: 12 attention layers x 2 KV heads x 256 head_dim x 16 tokens/block.
        // BF16 = 393,216 B, FP8 = 196,608 B (1/2), NVFP4 = 110,592 B (9/32 = 4096 data + 512 scales per side).
        let bf16 = kv_block_bytes_all_layers(&config, 16).unwrap();
        assert_eq!(bf16, 12 * 32_768);
        assert_eq!(
            kv_block_bytes_all_layers_for_dtype(&config, 16, "bf16").unwrap(),
            bf16
        );
        assert_eq!(
            kv_block_bytes_all_layers_for_dtype(&config, 16, "fp8").unwrap(),
            bf16 / 2
        );
        let nvfp4 = kv_block_bytes_all_layers_for_dtype(&config, 16, "nvfp4").unwrap();
        assert_eq!(nvfp4, 12 * 2 * (4_096 + 512));
        assert_eq!(nvfp4, 110_592);
        // At block_size=32, matches factory NVFP4 12-layer block size (221,184 B) byte-for-byte.
        assert_eq!(
            kv_block_bytes_all_layers_for_dtype(&config, 32, "nvfp4").unwrap(),
            221_184
        );
        // Asymmetric BF16-K / Turbo4-V: 16,384 (K) + 4,608 (V) = 20,992 B/layer.
        assert_eq!(
            kv_block_bytes_all_layers_for_dtype(&config, 16, "bf16k_turbo4v").unwrap(),
            12 * (16_384 + 4_608)
        );
        // Unknown dtype falls back conservatively to BF16.
        assert_eq!(
            kv_block_bytes_all_layers_for_dtype(&config, 16, "unknown").unwrap(),
            bf16
        );

        // `startup_projection` uses `args.kv_cache_dtype` instead of hardcoding BF16:
        // for batch=1 / 135,168 tokens with ample headroom, nvfp4 < fp8 < bf16 exactly.
        let mut args = serve_args();
        args.max_batch_size = 1;
        args.max_seq_len = 135_168;
        args.block_size = 16;
        args.gpu_memory_utilization = 0.90;
        let run_proj = |dt: &str| {
            let mut a = args.clone();
            a.kv_cache_dtype = Some(dt.to_string());
            startup_projection(
                &a,
                &config,
                &ReserveBreakdown::default(),
                GIB,
                GIB,
                32 * GIB,
                256 * MIB,
                false,
            )
            .unwrap()
            .kv_projected_bytes
        };
        let proj_bf16 = run_proj("bf16");
        let proj_fp8 = run_proj("fp8");
        let proj_nvfp4 = run_proj("nvfp4");
        assert_eq!(proj_fp8 * 2, proj_bf16);
        assert_eq!(proj_nvfp4 * 32, proj_bf16 * 9);

        // C=64 GDN lazy retain reserve matches exact runtime compact ring stride
        // for both Qwen3-Next (nv=32 -> 1,064,960 B/lane) and Flash-Next (nv=48 ->
        // 1,335,296 B/lane x 64 lanes x 36 SSM layers = 3,076,521,984 B = 2.865 GiB).
        let lane_q3n = spark_model::layers::qwen3_ssm::gdn_lazy_retain_lane_stride_bytes(
            config.ssm_qkvz_size(),
            config.linear_num_value_heads,
            true,
        )
        .unwrap();
        assert_eq!(lane_q3n, 64 * 16_640);

        let mut fn_config = config.clone();
        fn_config.linear_num_key_heads = 16;
        fn_config.linear_key_head_dim = 128;
        fn_config.linear_num_value_heads = 48;
        fn_config.linear_value_head_dim = 128;
        let lane_fn = spark_model::layers::qwen3_ssm::gdn_lazy_retain_lane_stride_bytes(
            fn_config.ssm_qkvz_size(),
            fn_config.linear_num_value_heads,
            true,
        )
        .unwrap();
        let reserve_c64 = spark_model::layers::qwen4_verify_lanes::checked_lane_reserve(
            64,
            fn_config.num_attention_layers(),
            0,
            fn_config.num_ssm_layers(),
            Some(lane_fn),
        )
        .unwrap();
        assert_eq!(lane_fn, 1_335_296);
        assert_eq!(reserve_c64.gdn_retain_bytes, 64 * 36 * 1_335_296);
    }

    #[test]
    fn mixed_nvfp4_kv_block_bytes_and_qsa_fp8_shadow_guard_match_1x_tp2_tp4() {
        use super::{
            kv_block_bytes_all_layers_for_args, kv_block_bytes_all_layers_with_hp,
            qwen4_qsa_fp8_shadow_eligible,
        };

        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "qwen4_exp".to_string();
        config.qwen4_qsa = true;
        assert_eq!(config.num_attention_layers(), 12);
        assert_eq!(config.num_key_value_heads, 2);

        // QSA FP8 E4M3 shadows are ONLY eligible on BF16 KV caches; NVFP4/FP8
        // never materialize shadows and never reserve 6.5 GiB.
        assert!(qwen4_qsa_fp8_shadow_eligible(&config, "bf16"));
        assert!(qwen4_qsa_fp8_shadow_eligible(&config, " BF16 "));
        assert!(!qwen4_qsa_fp8_shadow_eligible(&config, "nvfp4"));
        assert!(!qwen4_qsa_fp8_shadow_eligible(&config, "fp8"));

        // 1x Flash-Next (12 attn layers x 2 KV heads x 256 head_dim x 16 tok/block):
        //   BF16 layer = 32,768 B, NVFP4 layer = 9,216 B.
        //   hp=0    (0 BF16 + 12 NVFP4) = 110,592 B (6.75 KiB/tok)
        //   hp=1    (2 BF16 + 10 NVFP4) = 157,696 B (9.625 KiB/tok)
        //   hp=auto (4 BF16 +  8 NVFP4) = 204,800 B (12.50 KiB/tok)
        //   hp=max  (12 BF16)           = 393,216 B (24.00 KiB/tok)
        assert_eq!(
            kv_block_bytes_all_layers_with_hp(&config, 16, "nvfp4", "0", "").unwrap(),
            12 * 9_216
        );
        assert_eq!(
            kv_block_bytes_all_layers_with_hp(&config, 16, "nvfp4", "1", "").unwrap(),
            2 * 32_768 + 10 * 9_216
        );
        assert_eq!(
            kv_block_bytes_all_layers_with_hp(&config, 16, "nvfp4", "auto", "").unwrap(),
            4 * 32_768 + 8 * 9_216
        );
        assert_eq!(
            kv_block_bytes_all_layers_with_hp(&config, 16, "nvfp4", "max", "").unwrap(),
            12 * 32_768
        );
        // Explicit measured layer set overrides positional hp count and deduplicates.
        assert_eq!(
            kv_block_bytes_all_layers_with_hp(&config, 16, "nvfp4", "auto", "0,5,5,11,99").unwrap(),
            3 * 32_768 + 9 * 9_216
        );

        // TP=2 / TP=4 shards Flash-Next KV heads from 2 -> 1 per rank (halving block bytes).
        let mut tp2_config = config.clone();
        tp2_config.tp_world_size = 2;
        tp2_config.num_key_value_heads = 1;
        let mut args = serve_args();
        args.block_size = 16;
        args.kv_cache_dtype = Some("nvfp4".to_string());
        args.kv_high_precision_layers = "auto".to_string();
        let bytes_1x = kv_block_bytes_all_layers_for_args(&config, &args).unwrap();
        let bytes_tp2 = kv_block_bytes_all_layers_for_args(&tp2_config, &args).unwrap();
        assert_eq!(bytes_1x, 204_800);
        assert_eq!(bytes_tp2, 102_400);

        // TP=4 replicates 2 KV heads across 4 ranks (local_kv_heads = 1 -> same per-rank KV as TP=2).
        let mut tp4_config = tp2_config;
        tp4_config.tp_world_size = 4;
        tp4_config.tp_kv_replicate = 2;
        assert_eq!(
            kv_block_bytes_all_layers_for_args(&tp4_config, &args).unwrap(),
            102_400
        );
    }

    #[test]
    fn glm53_preflight_bypasses_generic_ssm_pool_for_long_context_and_batched_decode() {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "glm5_next".to_string();
        let mut args = serve_args();
        args.max_seq_len = 131_072;
        args.max_batch_size = 4;

        let res_128k_c4 = super::preflight_reserve(&args, &config, 118 * GIB).unwrap();
        assert_eq!(res_128k_c4.breakdown.ssm_pool_bytes, 0);
        assert_eq!(res_128k_c4.breakdown.ssm_snapshot_bytes, 0);
        assert_eq!(res_128k_c4.gdn_two_phase_bytes, 0);
        assert_eq!(res_128k_c4.breakdown.ple_history_bytes, 0);

        args.max_seq_len = 524_288;
        args.max_batch_size = 1;
        let res_512k_c1 = super::preflight_reserve(&args, &config, 118 * GIB).unwrap();
        assert_eq!(res_512k_c1.breakdown.ssm_pool_bytes, 0);
        assert!(res_512k_c1.buffer_arena_bytes < 8 * GIB);
    }

    #[test]
    fn glm53_preflight_passes_actual_is_fq4_from_checkpoint_dir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let fq4_dir = tmp.path().join("GLM-5.3-Flash-FQ4");
        std::fs::create_dir_all(fq4_dir.join("fq4-k288")).expect("mkdir fq4");
        std::fs::write(fq4_dir.join("fq4-k288/manifest.json"), "{}").expect("write manifest");
        std::fs::create_dir_all(fq4_dir.join("spine")).expect("mkdir spine");
        std::fs::write(fq4_dir.join("spine/spine-global.safetensors"), b"")
            .expect("write spine global");
        let exl3_dir = tmp.path().join("GLM-5.3-Flash-EXL3");
        std::fs::create_dir_all(&exl3_dir).expect("mkdir exl3");

        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "glm5_next".to_string();
        let mut args = serve_args();
        args.max_seq_len = 65_536;
        args.max_batch_size = 4;

        let fq4_res =
            super::preflight_reserve_with_dir(&args, &config, Some(&fq4_dir), 118 * GIB).unwrap();
        let exl3_res =
            super::preflight_reserve_with_dir(&args, &config, Some(&exl3_dir), 118 * GIB).unwrap();

        let expected_fq4_walk = usize::try_from(
            spark_model::model::glm53::Glm53Exl3Model::estimated_walk_scratch_bytes(65_536, true)
                .unwrap(),
        )
        .unwrap();
        let expected_exl3_walk = usize::try_from(
            spark_model::model::glm53::Glm53Exl3Model::estimated_walk_scratch_bytes(65_536, false)
                .unwrap(),
        )
        .unwrap();
        assert_ne!(expected_fq4_walk, expected_exl3_walk);
        assert_eq!(fq4_res.inference_reserve, expected_fq4_walk + 512 * MIB);
        assert_eq!(exl3_res.inference_reserve, expected_exl3_walk + 512 * MIB);
    }

    #[test]
    fn deepseek_v41_preflight_models_v41seq_coreslot_and_skips_generic_paged_kv() {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "deepseek_v41".to_string();
        config.num_hidden_layers = 40;
        config.hidden_size = 5120;
        config.vocab_size = 129_280;

        // Per-seq V41Seq + CoreSlot at 32K, chunk=8192 is ~281.6 MiB (~285 MiB with rounding).
        let per_seq_8k = super::dsv41_per_seq_state_bytes(32_768, 8_192).unwrap();
        assert!(
            (275 * MIB..=295 * MIB).contains(&per_seq_8k),
            "unexpected per-seq bytes: {} MiB",
            per_seq_8k / MIB
        );

        let mut args = serve_args();
        args.max_seq_len = 32_768;
        args.max_batch_size = 2;

        let res = super::preflight_reserve(&args, &config, 118 * GIB).unwrap();
        assert_eq!(res.breakdown.ssm_pool_bytes, 0);
        assert_eq!(res.breakdown.ssm_snapshot_bytes, 0);
        assert_eq!(res.gdn_two_phase_bytes, 0);
        assert!(res.breakdown.dsv41_seq_state_bytes > 0);
        assert_eq!(
            res.inference_reserve,
            res.breakdown.dsv41_seq_state_bytes + 512 * MIB
        );

        // Startup projection must NOT compute bogus ~20 GiB generic paged BF16 KV.
        let proj = startup_projection(
            &args,
            &config,
            &res.breakdown,
            res.buffer_arena_bytes,
            res.inference_reserve,
            30 * GIB,
            6_656 * MIB,
            false,
        )
        .unwrap();
        assert_eq!(proj.target_construction_bytes, 0);
        assert_eq!(proj.kv_projected_bytes, 0);
        assert_eq!(proj.pools_bytes, res.breakdown.dsv41_seq_state_bytes);
    }

    #[test]
    fn merged_gate_up_reserve_models_dense_nvfp4_spike_when_explicitly_enabled() {
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "muse_glimmer".to_string();
        cfg.num_experts = 0;
        cfg.num_hidden_layers = 52;
        cfg.hidden_size = 6_656;
        cfg.intermediate_size = 19_968;

        assert_eq!(
            super::cublaslt_merged_gate_up_reserve_bytes(&cfg, false).unwrap(),
            0
        );
        let enabled = super::cublaslt_merged_gate_up_reserve_bytes(&cfg, true).unwrap();
        assert_eq!(enabled, 8_207_007_744);
    }

    #[test]
    fn w4a4_decode_sk3_startup_refuses_batch_gt1_width_gt16_and_det_batch_for_both_env_names() {
        let env_of = |pairs: &[(&str, &str)]| -> std::collections::HashMap<String, String> {
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect()
        };

        // 1. SK3=0 with max_batch=8 -> allowed.
        let mut args = serve_args();
        args.max_batch_size = 8;
        let e_off = env_of(&[("ATLAS_W4A4_DECODE_SK3", "0")]);
        super::validate_w4a4_decode_sk3_startup_with_env(&args, &|k| e_off.get(k).cloned())
            .expect("SK3=0 with max_batch=8 must pass");

        // 2. SK3=1 with max_batch=1 and gamma<=15 -> allowed for both ATLAS_ and FLUX_.
        for key in ["ATLAS_W4A4_DECODE_SK3", "FLUX_W4A4_DECODE_SK3"] {
            let e_on = env_of(&[(key, "1")]);

            let mut c1 = serve_args();
            c1.max_batch_size = 1;
            c1.dflash = true;
            c1.dflash_gamma = Some(15);
            super::validate_w4a4_decode_sk3_startup_with_env(&c1, &|k| e_on.get(k).cloned())
                .unwrap_or_else(|err| panic!("{key}=1 with C=1, gamma=15 must pass: {err:#}"));

            // 3. SK3=1 with max_batch=8 -> refused with clear 16-row precision-change reason.
            let mut c8 = serve_args();
            c8.max_batch_size = 8;
            let err =
                super::validate_w4a4_decode_sk3_startup_with_env(&c8, &|k| e_on.get(k).cloned())
                    .expect_err(&format!("{key}=1 with max_batch=8 must fail"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains("16 rows") && msg.contains("change precision"),
                "unexpected error for {key}=1 max_batch=8: {msg}"
            );

            // 4. SK3=1 with max_batch=1 and gamma=16 (17 rows > 16) -> refused.
            let mut g16 = serve_args();
            g16.max_batch_size = 1;
            g16.dflash = true;
            g16.dflash_gamma = Some(16);
            let err =
                super::validate_w4a4_decode_sk3_startup_with_env(&g16, &|k| e_on.get(k).cloned())
                    .expect_err(&format!("{key}=1 with gamma=16 must fail"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains("16 rows") && msg.contains("change precision"),
                "unexpected error for {key}=1 gamma=16: {msg}"
            );

            // 5. Native speculative num_drafts=16 (17 rows > 16) -> refused; 15 -> allowed.
            let mut spec15 = serve_args();
            spec15.max_batch_size = 1;
            spec15.speculative = true;
            spec15.num_drafts = 15;
            super::validate_w4a4_decode_sk3_startup_with_env(&spec15, &|k| e_on.get(k).cloned())
                .unwrap_or_else(|err| panic!("{key}=1 with num_drafts=15 must pass: {err:#}"));
            let mut spec16 = spec15;
            spec16.num_drafts = 16;
            super::validate_w4a4_decode_sk3_startup_with_env(&spec16, &|k| e_on.get(k).cloned())
                .expect_err(&format!("{key}=1 with num_drafts=16 must fail"));
        }

        // 6. SK3=1 + DETERMINISTIC_BATCH=1 -> refused (no silent fallback) for both env names.
        for det_key in ["ATLAS_DETERMINISTIC_BATCH", "FLUX_DETERMINISTIC_BATCH"] {
            let e_det = env_of(&[("ATLAS_W4A4_DECODE_SK3", "1"), (det_key, "1")]);
            let mut c1 = serve_args();
            c1.max_batch_size = 1;
            let err =
                super::validate_w4a4_decode_sk3_startup_with_env(&c1, &|k| e_det.get(k).cloned())
                    .expect_err(&format!("SK3=1 + {det_key}=1 must fail"));
            assert!(
                format!("{err:#}").contains("ATLAS_DETERMINISTIC_BATCH=1"),
                "unexpected error: {err:#}"
            );
        }
    }

    #[test]
    fn qtip_sidecar_startup_refuses_missing_dir_or_files_before_weight_load() {
        let mut qwen4_moe = ModelConfig::qwen3_next_80b_nvfp4();
        qwen4_moe.model_type = "qwen4_exp".to_string();
        qwen4_moe.num_experts = 256;

        let tmp = tempfile::tempdir().expect("tempdir");
        let missing_dir = tmp.path().join("does-not-exist");
        let partial_dir = tmp.path().join("partial-sidecar");
        let complete_dir = tmp.path().join("complete-sidecar");
        std::fs::create_dir_all(&partial_dir).expect("mkdir partial");
        std::fs::write(
            partial_dir.join(spark_model::layers::moe::QTIP_W13_FILENAME),
            b"",
        )
        .expect("write partial w13");
        std::fs::create_dir_all(&complete_dir).expect("mkdir complete");
        std::fs::write(
            complete_dir.join(spark_model::layers::moe::QTIP_W13_FILENAME),
            b"",
        )
        .expect("write complete w13");
        std::fs::write(
            complete_dir.join(spark_model::layers::moe::QTIP_W2_FILENAME),
            b"",
        )
        .expect("write complete w2");

        let env_of = |pairs: &[(&str, String)]| -> std::collections::HashMap<String, String> {
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.clone()))
                .collect()
        };

        // 1. Unset / empty -> allowed.
        let empty = env_of(&[]);
        super::validate_qtip_sidecar_startup_with_env(
            &qwen4_moe,
            &|k| empty.get(k).cloned(),
            &spark_model::layers::moe::qtip_sidecar_files_present,
        )
        .expect("unset QTIP dir must pass");

        // 2. Both ATLAS_ and FLUX_ env names fail clearly on missing dir or partial dir,
        //    and pass when both canonical .bin files are present.
        for key in [
            spark_model::layers::moe::QTIP_MOE_DIR_ENV,
            "FLUX_QWEN4_QTIP_MOE_DIR",
        ] {
            let e_missing = env_of(&[(key, missing_dir.display().to_string())]);
            let err = super::validate_qtip_sidecar_startup_with_env(
                &qwen4_moe,
                &|k| e_missing.get(k).cloned(),
                &spark_model::layers::moe::qtip_sidecar_files_present,
            )
            .expect_err(&format!("{key} pointing to missing dir must fail"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains(key)
                    && msg.contains(spark_model::layers::moe::QTIP_W13_FILENAME)
                    && msg.contains(spark_model::layers::moe::QTIP_W2_FILENAME),
                "unexpected missing-dir error for {key}: {msg}"
            );

            let e_partial = env_of(&[(key, partial_dir.display().to_string())]);
            let err = super::validate_qtip_sidecar_startup_with_env(
                &qwen4_moe,
                &|k| e_partial.get(k).cloned(),
                &spark_model::layers::moe::qtip_sidecar_files_present,
            )
            .expect_err(&format!("{key} pointing to partial dir must fail"));
            assert!(
                format!("{err:#}").contains(spark_model::layers::moe::QTIP_W2_FILENAME),
                "unexpected partial-dir error for {key}: {err:#}"
            );

            let e_complete = env_of(&[(key, complete_dir.display().to_string())]);
            super::validate_qtip_sidecar_startup_with_env(
                &qwen4_moe,
                &|k| e_complete.get(k).cloned(),
                &spark_model::layers::moe::qtip_sidecar_files_present,
            )
            .unwrap_or_else(|e| panic!("{key} with complete sidecar must pass: {e:#}"));
        }

        // 3. Non-Qwen4-MoE model ignores QTIP MoE sidecar env.
        let mut dense = qwen4_moe;
        dense.num_experts = 0;
        let e_missing = env_of(&[(
            spark_model::layers::moe::QTIP_MOE_DIR_ENV,
            missing_dir.display().to_string(),
        )]);
        super::validate_qtip_sidecar_startup_with_env(
            &dense,
            &|k| e_missing.get(k).cloned(),
            &spark_model::layers::moe::qtip_sidecar_files_present,
        )
        .expect("dense non-MoE model must ignore QTIP MoE sidecar dir");
    }
}
