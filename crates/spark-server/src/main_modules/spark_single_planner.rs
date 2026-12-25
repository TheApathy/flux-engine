// SPDX-License-Identifier: AGPL-3.0-only

//! Single-Spark (`128 GiB` GB10 UMA) lossless & hybrid setup planner.
//!
//! Deterministically evaluates all five single-node DGX Spark deployment strategies
//! against unified-memory admission bounds (`weight_gib + kv_gib + floor_gib <= uma_gib`)
//! so operators and formal checks (Z3 theorem `K28`) share one source of truth:
//!
//! 1. [`SingleSparkStrategy::ProgressiveBf16InRam`] (`12.25 bpw` total: `4.50 bpw` Plane-0
//!    `NVFP4` + `7.75 bpw` Plane-1 `tANS` residual resident in UMA — NVFP4 decode speed with
//!    100% bit-exact BF16 anytime escalation, ideal for `27B–35B`).
//! 2. [`SingleSparkStrategy::LosslessTansBf16`] (`11.00 bpw` conservative admission bound,
//!    `10.95 bpw` empirical — full bit-exact BF16 in UMA, ideal for `36B–70B`).
//! 3. [`SingleSparkStrategy::LosslessTansFp8`] (`6.60 bpw` conservative admission bound —
//!    full bit-exact FP8 in UMA, ideal for `80B–130B` such as `Qwen3.8-Flash-Next`).
//! 4. [`SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts`] (`tANS-BF16` compressed
//!    dense spine freeing `31.25%` of raw BF16 spine RAM + QTIP/NVFP4 routed experts, ideal
//!    for `200B–320B` MoEs such as `DeepSeek-V4.1 284B` and `GLM-5.3 320B`).
//! 5. [`SingleSparkStrategy::ProgressiveNvmeSparseMoE`] (`4.50 bpw` Plane-0 resident in UMA
//!    + `7.75 bpw` Plane-1 streamed sparsely from NVMe SSD per escalated token).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Total unified memory capacity on a single NVIDIA DGX Spark (GB10), in GiB.
pub const SINGLE_SPARK_UMA_GIB: f64 = 128.0;

/// Default OS + CUDA runtime + scratch floor reserved on a single DGX Spark, in GiB.
pub const SINGLE_SPARK_DEFAULT_FLOOR_GIB: f64 = 10.0;

/// Conservative floor reserved for run-alone large models on a single DGX Spark, in GiB.
pub const SINGLE_SPARK_RUN_ALONE_FLOOR_GIB: f64 = 16.0;

/// Empirical lossless `tANS-BF16` rate (bpw) observed on real GB10 checkpoints
/// (`Qwen2.5-0.5B`: `10.946 bpw`, `holo-3.1-0.8b`: `10.992 bpw`).
pub const TANS_BF16_EMPIRICAL_BPW: f64 = 10.95;

/// Conservative admission upper bound for lossless `tANS-BF16`, in bits per weight.
pub const TANS_BF16_ADMISSION_BPW: f64 = 11.00;

/// ModelOpt `NVFP4` Plane-0 weight rate (`4.0` packed bits + `0.5` UE4M3 block-scale bits).
pub const PROGRESSIVE_PLANE0_BPW: f64 = 4.50;

/// Conservative admission upper bound for Progressive-BF16 Plane-1 (`tANS` residual), in bpw.
pub const PROGRESSIVE_PLANE1_ADMISSION_BPW: f64 = 7.75;

/// Conservative total admission bound for in-RAM Progressive-BF16 (`Plane 0 + Plane 1`), in bpw.
pub const PROGRESSIVE_TOTAL_ADMISSION_BPW: f64 = 12.25;

/// Conservative admission upper bound for lossless `tANS-FP8`, in bits per weight.
pub const TANS_FP8_ADMISSION_BPW: f64 = 6.60;

/// Uncompressed `BF16` storage rate (`16.0` bits per weight).
pub const RAW_BF16_BPW: f64 = 16.0;

/// Uncompressed `FP8` storage rate (`8.0` bits per weight).
pub const RAW_FP8_BPW: f64 = 8.0;

/// Reference quantized routed-expert rate for hybrid NVFP4/4-bit QTIP estimates (`4.50` bpw).
pub const HYBRID_QUANT_EXPERT_NVFP4_BPW: f64 = 4.50;

/// Reference ultra-compact QTIP-APEX / FQ4 routed-expert rate for `>=200B` MoEs (`2.00` bpw).
pub const HYBRID_QUANT_EXPERT_QTIP_APEX_BPW: f64 = 2.00;

/// Default sparse escalation rate (`10%`) for Progressive Anytime BF16 decode bandwidth.
pub const PROGRESSIVE_DEFAULT_ESCALATION_RATE: f64 = 0.10;

/// Bytes per gibibyte (`2^30`).
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Bytes per mebibyte (`2^20`).
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

/// Parameter threshold above which hybrid estimation selects ultra-compact QTIP-APEX (`2.0 bpw`).
const ULTRA_LARGE_MOE_PARAMS: u64 = 200_000_000_000;

/// Parameter threshold above which default checkpoint scans reserve [`SINGLE_SPARK_RUN_ALONE_FLOOR_GIB`].
const RUN_ALONE_SCAN_PARAMS: u64 = 100_000_000_000;

/// Default KV budget assumed by [`scan_checkpoint_for_spark_plan`], in GiB.
const DEFAULT_SCAN_TARGET_KV_GIB: f64 = 16.0;

/// Maximum safetensors JSON header length accepted by metadata-only header scanning (`64 MiB`).
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Dominant weight storage dtype detected in a source checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceWeightDtype {
    /// Unquantized `BF16` (or `FP16`/`FP32`) weights.
    Bf16,
    /// Unquantized `FP8` (`E4M3` / `E5M2`) weights.
    Fp8,
    /// ModelOpt / Blackwell `NVFP4` (`E2M1` + `UE4M3` block scales).
    Nvfp4,
    /// Hadamard `QTIP` / `QTIP-APEX` (`qtipa` / `qtip_*`) quantized weights.
    Qtip,
    /// Mixed-precision checkpoint combining quantized experts with BF16/FP8 dense spine.
    Mixed,
}

impl SourceWeightDtype {
    /// Stable lowercase identifier for CLI tables and JSON reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::Qtip => "qtip",
            Self::Mixed => "mixed",
        }
    }
}

impl fmt::Display for SourceWeightDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Model geometry and memory-budget input for [`plan_single_spark_setup`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleSparkModelSpec {
    /// Human-readable model or checkpoint directory name.
    pub model_name: String,
    /// Total parameter count across dense spine and routed experts.
    pub total_params: u64,
    /// Active parameters evaluated per decoded token (`== total_params` for dense models).
    pub active_params: u64,
    /// Non-routed dense spine parameters (attention + GDN/MLA + shared experts + routers + embed + `lm_head`).
    pub dense_spine_params: u64,
    /// Total routed MoE experts per MoE layer (`0` or `1` for dense models).
    pub num_routed_experts: u32,
    /// Active routed experts selected per token (`0` for dense models).
    pub active_routed_experts: u32,
    /// Dominant dtype of the checkpoint on disk.
    pub source_dtype: SourceWeightDtype,
    /// Measured or known resident weight footprint on disk/UMA, in GiB, if available.
    pub current_resident_gib: Option<f64>,
    /// Target KV cache memory budget required by the operator, in GiB.
    pub target_kv_gib: f64,
    /// Total unified memory capacity of the host (default `128.0` GiB on DGX Spark).
    pub uma_gib: f64,
    /// Reserved OS + CUDA runtime + scratch floor, in GiB.
    pub floor_gib: f64,
}

/// Deployment strategy evaluated for a single `128 GiB` DGX Spark.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SingleSparkStrategy {
    /// Both Plane 0 (`4.50 bpw`) and Plane 1 (`7.75 bpw`) reside in UMA (`12.25 bpw` total).
    ProgressiveBf16InRam,
    /// Full unquantized BF16 compressed losslessly via `tANS-BF16` (`11.00 bpw` bound).
    LosslessTansBf16,
    /// Full unquantized FP8 compressed losslessly via `tANS-FP8` (`6.60 bpw` bound).
    LosslessTansFp8,
    /// Dense spine compressed via `tANS-BF16` (`31.25%` spine savings) + quantized routed experts.
    HybridTansBf16SpinePlusQuantExperts,
    /// Plane 0 (`4.50 bpw`) resident in UMA + Plane 1 (`7.75 bpw`) streamed sparsely from NVMe.
    ProgressiveNvmeSparseMoE,
}

impl SingleSparkStrategy {
    /// Stable snake_case identifier matching serde representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProgressiveBf16InRam => "progressive_bf16_in_ram",
            Self::LosslessTansBf16 => "lossless_tans_bf16",
            Self::LosslessTansFp8 => "lossless_tans_fp8",
            Self::HybridTansBf16SpinePlusQuantExperts => {
                "hybrid_tans_bf16_spine_plus_quant_experts"
            }
            Self::ProgressiveNvmeSparseMoE => "progressive_nvme_sparse_moe",
        }
    }

    /// Concise display label for terminal tables.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ProgressiveBf16InRam => "Progressive-BF16 (In-RAM)",
            Self::LosslessTansBf16 => "Lossless tANS-BF16",
            Self::LosslessTansFp8 => "Lossless tANS-FP8",
            Self::HybridTansBf16SpinePlusQuantExperts => "Hybrid tANS-BF16 Spine + Quant Experts",
            Self::ProgressiveNvmeSparseMoE => "Progressive NVMe Sparse-MoE",
        }
    }
}

impl fmt::Display for SingleSparkStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Evaluation of one [`SingleSparkStrategy`] against a [`SingleSparkModelSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleSparkStrategyEval {
    /// Evaluated strategy variant.
    pub strategy: SingleSparkStrategy,
    /// `true` iff `strategy_fits_uma(resident_weight_gib, target_kv_gib, floor_gib, uma_gib)`.
    pub fits_uma: bool,
    /// Weight memory resident in UMA under this strategy, in GiB.
    pub resident_weight_gib: f64,
    /// Plane-1 residual footprint stored on NVMe SSD, in GiB (`0.0` for pure-RAM strategies).
    pub nvme_plane1_gib: f64,
    /// Remaining UMA headroom available for KV cache after weights and floor (`max(0.0, uma - floor - weight)`).
    pub remaining_kv_gib: f64,
    /// Effective bits-per-weight bandwidth per decoded token.
    pub effective_decode_bpw: f64,
    /// NVMe bytes read per escalated token for sparse Plane-1 reconstruction, in MiB (`0.0` in-RAM).
    pub sparse_escalation_read_mb: f64,
    /// Recommended runtime environment variables (`KEY`, `VALUE`) in deterministic order.
    pub recommended_env: Vec<(String, String)>,
    /// Matching built-in single-Spark recipe id (`family/stem`), when one ships with the binary.
    pub recommended_recipe: Option<String>,
    /// Short engineering rationale summarizing this option's trade-off.
    pub notes: String,
}

/// Complete single-Spark setup recommendation across all 5 lossless/hybrid strategies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleSparkPlan {
    /// Input model specification evaluated.
    pub spec: SingleSparkModelSpec,
    /// Reference uncompressed `BF16` footprint (`16.0 bpw`), in GiB.
    pub raw_bf16_gib: f64,
    /// UMA GiB saved by compressing `dense_spine_params` via `tANS-BF16` (`31.25%` of raw BF16 spine).
    pub tans_bf16_spine_savings_gib: f64,
    /// `true` iff at least one strategy satisfies [`strategy_fits_uma`].
    pub fits_any_in_ram: bool,
    /// Selected strategy (always has `fits_uma == true` whenever `fits_any_in_ram == true`).
    pub recommended: SingleSparkStrategy,
    /// Warning emitted when no single-Spark strategy fits in UMA or inputs are degenerate.
    pub warning: Option<String>,
    /// All 5 evaluated strategies in canonical order.
    pub options: Vec<SingleSparkStrategyEval>,
}

/// Convert a parameter count at an average bit-width (`bpw`) into gibibytes (`GiB`).
#[inline]
#[must_use]
pub fn params_at_bpw_gib(params: u64, bpw: f64) -> f64 {
    if params == 0 || !bpw.is_finite() || bpw <= 0.0 {
        return 0.0;
    }
    (params as f64) * (bpw / 8.0) / BYTES_PER_GIB
}

/// Convert a parameter count at an average bit-width (`bpw`) into mebibytes (`MiB`).
#[inline]
#[must_use]
pub fn params_at_bpw_mib(params: u64, bpw: f64) -> f64 {
    if params == 0 || !bpw.is_finite() || bpw <= 0.0 {
        return 0.0;
    }
    (params as f64) * (bpw / 8.0) / BYTES_PER_MIB
}

/// Single-Spark UMA admission invariant (formally verified by Z3 theorem `K28`).
///
/// Returns `true` iff all four quantities are finite, `weight_gib >= 0.0`,
/// `kv_gib >= 0.0`, `floor_gib >= 0.0`, `uma_gib > 0.0`, and
/// `weight_gib + kv_gib + floor_gib <= uma_gib`.
#[inline]
#[must_use]
pub fn strategy_fits_uma(weight_gib: f64, kv_gib: f64, floor_gib: f64, uma_gib: f64) -> bool {
    weight_gib.is_finite()
        && kv_gib.is_finite()
        && floor_gib.is_finite()
        && uma_gib.is_finite()
        && weight_gib >= 0.0
        && kv_gib >= 0.0
        && floor_gib >= 0.0
        && uma_gib > 0.0
        && (weight_gib + kv_gib + floor_gib) <= uma_gib
}

/// Compute UMA GiB saved by compressing a BF16 dense spine with lossless `tANS-BF16`.
///
/// Compresses `16.0 bpw` raw BF16 down to the conservative `11.0 bpw` admission bound,
/// saving exactly `(16.0 - 11.0) / 16.0 = 31.25%` of spine RAM. Strictly `> 0.0`
/// whenever `dense_spine_params > 0`.
#[inline]
#[must_use]
pub fn tans_bf16_spine_savings_gib(dense_spine_params: u64) -> f64 {
    if dense_spine_params == 0 {
        return 0.0;
    }
    let raw_bf16_gib = params_at_bpw_gib(dense_spine_params, RAW_BF16_BPW);
    let tans_bf16_gib = params_at_bpw_gib(dense_spine_params, TANS_BF16_ADMISSION_BPW);
    raw_bf16_gib - tans_bf16_gib
}

fn remaining_kv_gib(weight_gib: f64, floor_gib: f64, uma_gib: f64) -> f64 {
    if !weight_gib.is_finite() || !floor_gib.is_finite() || !uma_gib.is_finite() {
        return 0.0;
    }
    (uma_gib - floor_gib - weight_gib).max(0.0)
}

fn match_builtin_single_spark_recipe(
    model_name: &str,
    strategy: SingleSparkStrategy,
) -> Option<String> {
    let lower = model_name.to_ascii_lowercase();
    if lower.contains("qwen4-35b") || lower.contains("qwen4_35b") {
        return match strategy {
            SingleSparkStrategy::ProgressiveBf16InRam
            | SingleSparkStrategy::LosslessTansBf16
            | SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts => {
                Some("qwen4/qwen4-35b-a3b-tans-bf16-single-spark".to_string())
            }
            _ => None,
        };
    }
    if lower.contains("muse-glimmer") || lower.contains("muse_glimmer") || lower.contains("glimmer")
    {
        return match strategy {
            SingleSparkStrategy::ProgressiveBf16InRam | SingleSparkStrategy::LosslessTansBf16 => {
                Some("muse/muse-glimmer-1.5-30b-tans-bf16-single-spark".to_string())
            }
            _ => None,
        };
    }
    if lower.contains("qwen3.8-flash-next")
        || lower.contains("qwen3_8_flash_next")
        || lower.contains("flash-next")
    {
        return match strategy {
            SingleSparkStrategy::LosslessTansFp8
            | SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts
            | SingleSparkStrategy::ProgressiveNvmeSparseMoE => {
                Some("qwen3.8/qwen3.8-flash-next-tans-fp8-single-spark".to_string())
            }
            _ => None,
        };
    }
    if lower.contains("deepseek-v4.1")
        || lower.contains("deepseek_v41")
        || lower.contains("deepseek-v41")
    {
        return match strategy {
            SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts => {
                Some("deepseek/deepseek-v4.1-qtip-apex-tans-spine-single-spark".to_string())
            }
            SingleSparkStrategy::ProgressiveNvmeSparseMoE => {
                Some("deepseek/deepseek-v4.1-flash-1214-single-spark".to_string())
            }
            _ => None,
        };
    }
    None
}

fn env_pairs(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

/// Evaluate all five single-Spark lossless/hybrid strategies and choose an admission-certified recommendation.
///
/// The returned `plan.recommended` **always** satisfies `fits_uma == true` whenever
/// `plan.fits_any_in_ram == true`. If even quantized Plane 0 / hybrid weights exceed
/// `spec.uma_gib - spec.target_kv_gib - spec.floor_gib`, `plan.fits_any_in_ram` is
/// `false` and `plan.warning` explains the shortfall clearly.
#[must_use]
pub fn plan_single_spark_setup(spec: &SingleSparkModelSpec) -> SingleSparkPlan {
    let total = spec.total_params;
    let dense = spec.dense_spine_params.min(total);
    let routed = total.saturating_sub(dense);
    let is_moe = spec.num_routed_experts > 1 && routed > 0;
    let active_routed = if is_moe && spec.active_routed_experts > 0 {
        let clamped_k = spec.active_routed_experts.min(spec.num_routed_experts);
        ((u128::from(routed) * u128::from(clamped_k)) / u128::from(spec.num_routed_experts)) as u64
    } else if is_moe {
        spec.active_params.min(total).saturating_sub(dense)
    } else {
        0
    };
    let active = if spec.active_params > 0 {
        spec.active_params.min(total)
    } else if is_moe {
        dense.saturating_add(active_routed).min(total)
    } else {
        total
    };

    let raw_bf16_gib = params_at_bpw_gib(total, RAW_BF16_BPW);
    let spine_savings_gib = tans_bf16_spine_savings_gib(dense);
    let tans_spine_gib = params_at_bpw_gib(dense, TANS_BF16_ADMISSION_BPW);

    // 1. Progressive-BF16 In-RAM (Plane 0 NVFP4 4.50 bpw + Plane 1 tANS residual 7.75 bpw = 12.25 bpw).
    let prog_ram_weight_gib = params_at_bpw_gib(total, PROGRESSIVE_TOTAL_ADMISSION_BPW);
    let prog_ram_eval = SingleSparkStrategyEval {
        strategy: SingleSparkStrategy::ProgressiveBf16InRam,
        fits_uma: strategy_fits_uma(
            prog_ram_weight_gib,
            spec.target_kv_gib,
            spec.floor_gib,
            spec.uma_gib,
        ),
        resident_weight_gib: prog_ram_weight_gib,
        nvme_plane1_gib: 0.0,
        remaining_kv_gib: remaining_kv_gib(prog_ram_weight_gib, spec.floor_gib, spec.uma_gib),
        effective_decode_bpw: PROGRESSIVE_PLANE0_BPW
            + PROGRESSIVE_DEFAULT_ESCALATION_RATE * PROGRESSIVE_PLANE1_ADMISSION_BPW,
        sparse_escalation_read_mb: 0.0,
        recommended_env: env_pairs(&[
            ("ATLAS_PROGRESSIVE_EXACT", "1"),
            ("ATLAS_TANS_BF16_DENSE", "1"),
        ]),
        recommended_recipe: match_builtin_single_spark_recipe(
            &spec.model_name,
            SingleSparkStrategy::ProgressiveBf16InRam,
        ),
        notes: "Plane-0 NVFP4 speed + in-RAM Plane-1 bit-exact BF16 escalation (0 NVMe I/O)."
            .to_string(),
    };

    // 2. Lossless tANS-BF16 (11.00 bpw admission bound, 10.95 bpw empirical).
    let tans_bf16_weight_gib = params_at_bpw_gib(total, TANS_BF16_ADMISSION_BPW);
    let tans_bf16_eval = SingleSparkStrategyEval {
        strategy: SingleSparkStrategy::LosslessTansBf16,
        fits_uma: strategy_fits_uma(
            tans_bf16_weight_gib,
            spec.target_kv_gib,
            spec.floor_gib,
            spec.uma_gib,
        ),
        resident_weight_gib: tans_bf16_weight_gib,
        nvme_plane1_gib: 0.0,
        remaining_kv_gib: remaining_kv_gib(tans_bf16_weight_gib, spec.floor_gib, spec.uma_gib),
        effective_decode_bpw: TANS_BF16_EMPIRICAL_BPW,
        sparse_escalation_read_mb: 0.0,
        recommended_env: env_pairs(&[("ATLAS_TANS_BF16_DENSE", "1")]),
        recommended_recipe: match_builtin_single_spark_recipe(
            &spec.model_name,
            SingleSparkStrategy::LosslessTansBf16,
        ),
        notes: "Bit-exact lossless BF16 (31.25% smaller than raw BF16) with zero NVMe streaming."
            .to_string(),
    };

    // 3. Lossless tANS-FP8 (6.60 bpw admission bound).
    let tans_fp8_weight_gib = params_at_bpw_gib(total, TANS_FP8_ADMISSION_BPW);
    let tans_fp8_eval = SingleSparkStrategyEval {
        strategy: SingleSparkStrategy::LosslessTansFp8,
        fits_uma: strategy_fits_uma(
            tans_fp8_weight_gib,
            spec.target_kv_gib,
            spec.floor_gib,
            spec.uma_gib,
        ),
        resident_weight_gib: tans_fp8_weight_gib,
        nvme_plane1_gib: 0.0,
        remaining_kv_gib: remaining_kv_gib(tans_fp8_weight_gib, spec.floor_gib, spec.uma_gib),
        effective_decode_bpw: TANS_FP8_ADMISSION_BPW,
        sparse_escalation_read_mb: 0.0,
        recommended_env: env_pairs(&[
            ("ATLAS_TANS_BF16_DENSE", "1"),
            ("ATLAS_TANS_FP8_WEIGHTS", "1"),
        ]),
        recommended_recipe: match_builtin_single_spark_recipe(
            &spec.model_name,
            SingleSparkStrategy::LosslessTansFp8,
        ),
        notes: "Bit-exact lossless FP8 weights in UMA (17.5% smaller than raw FP8).".to_string(),
    };

    // 4. Hybrid tANS-BF16 Dense Spine + Quantized Routed Experts (QTIP/NVFP4).
    let (hybrid_weight_gib, hybrid_expert_bpw) = if is_moe {
        if let Some(cur_gib) = spec.current_resident_gib
            && cur_gib.is_finite()
            && cur_gib > 0.0
            && matches!(
                spec.source_dtype,
                SourceWeightDtype::Qtip | SourceWeightDtype::Nvfp4 | SourceWeightDtype::Mixed
            )
        {
            let compressed_gib = (cur_gib - spine_savings_gib).max(tans_spine_gib);
            let expert_gib = (compressed_gib - tans_spine_gib).max(0.0);
            let inferred_bpw = if routed > 0 {
                (expert_gib * BYTES_PER_GIB * 8.0) / (routed as f64)
            } else {
                HYBRID_QUANT_EXPERT_NVFP4_BPW
            };
            (compressed_gib, inferred_bpw)
        } else {
            let expert_bpw = if spec.source_dtype == SourceWeightDtype::Qtip
                || total >= ULTRA_LARGE_MOE_PARAMS
            {
                HYBRID_QUANT_EXPERT_QTIP_APEX_BPW
            } else {
                HYBRID_QUANT_EXPERT_NVFP4_BPW
            };
            let weight_gib = tans_spine_gib + params_at_bpw_gib(routed, expert_bpw);
            (weight_gib, expert_bpw)
        }
    } else {
        (tans_spine_gib, TANS_BF16_EMPIRICAL_BPW)
    };
    let hybrid_eff_bpw = if is_moe && active > 0 {
        let active_dense = dense.min(active);
        let active_exp = active.saturating_sub(active_dense);
        ((active_dense as f64) * TANS_BF16_EMPIRICAL_BPW + (active_exp as f64) * hybrid_expert_bpw)
            / (active as f64)
    } else {
        TANS_BF16_EMPIRICAL_BPW
    };
    let hybrid_eval = SingleSparkStrategyEval {
        strategy: SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts,
        fits_uma: strategy_fits_uma(
            hybrid_weight_gib,
            spec.target_kv_gib,
            spec.floor_gib,
            spec.uma_gib,
        ),
        resident_weight_gib: hybrid_weight_gib,
        nvme_plane1_gib: 0.0,
        remaining_kv_gib: remaining_kv_gib(hybrid_weight_gib, spec.floor_gib, spec.uma_gib),
        effective_decode_bpw: hybrid_eff_bpw,
        sparse_escalation_read_mb: 0.0,
        recommended_env: env_pairs(&[("ATLAS_TANS_BF16_DENSE", "1")]),
        recommended_recipe: match_builtin_single_spark_recipe(
            &spec.model_name,
            SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts,
        ),
        notes: format!(
            "Lossless tANS-BF16 dense spine frees {spine_savings_gib:.2} GiB UMA; routed experts at {hybrid_expert_bpw:.2} bpw."
        ),
    };

    // 5. Progressive NVMe Sparse-MoE (Plane 0 4.50 bpw resident in UMA, Plane 1 7.75 bpw on NVMe).
    let prog_nvme_weight_gib = params_at_bpw_gib(total, PROGRESSIVE_PLANE0_BPW);
    let prog_nvme_plane1_gib = params_at_bpw_gib(total, PROGRESSIVE_PLANE1_ADMISSION_BPW);
    let sparse_read_params = if is_moe && active > 0 { active } else { total };
    let sparse_escalation_read_mb =
        params_at_bpw_mib(sparse_read_params, PROGRESSIVE_PLANE1_ADMISSION_BPW);
    let prog_nvme_eval = SingleSparkStrategyEval {
        strategy: SingleSparkStrategy::ProgressiveNvmeSparseMoE,
        fits_uma: strategy_fits_uma(
            prog_nvme_weight_gib,
            spec.target_kv_gib,
            spec.floor_gib,
            spec.uma_gib,
        ),
        resident_weight_gib: prog_nvme_weight_gib,
        nvme_plane1_gib: prog_nvme_plane1_gib,
        remaining_kv_gib: remaining_kv_gib(prog_nvme_weight_gib, spec.floor_gib, spec.uma_gib),
        effective_decode_bpw: PROGRESSIVE_PLANE0_BPW
            + PROGRESSIVE_DEFAULT_ESCALATION_RATE * PROGRESSIVE_PLANE1_ADMISSION_BPW,
        sparse_escalation_read_mb,
        recommended_env: env_pairs(&[
            ("ATLAS_PROGRESSIVE_EXACT", "1"),
            ("ATLAS_PROGRESSIVE_CACHE_MIB", "4096"),
        ]),
        recommended_recipe: match_builtin_single_spark_recipe(
            &spec.model_name,
            SingleSparkStrategy::ProgressiveNvmeSparseMoE,
        ),
        notes: format!(
            "Plane-0 NVFP4 resident in UMA; sparse Plane-1 NVMe escalation reads {sparse_escalation_read_mb:.1} MiB/escalated tok."
        ),
    };

    let options = vec![
        prog_ram_eval,
        tans_bf16_eval,
        tans_fp8_eval,
        hybrid_eval,
        prog_nvme_eval,
    ];

    let preference: [SingleSparkStrategy; 5] = match spec.source_dtype {
        SourceWeightDtype::Fp8 => [
            SingleSparkStrategy::LosslessTansFp8,
            SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts,
            SingleSparkStrategy::ProgressiveNvmeSparseMoE,
            SingleSparkStrategy::LosslessTansBf16,
            SingleSparkStrategy::ProgressiveBf16InRam,
        ],
        SourceWeightDtype::Qtip | SourceWeightDtype::Nvfp4 | SourceWeightDtype::Mixed => [
            SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts,
            SingleSparkStrategy::ProgressiveNvmeSparseMoE,
            SingleSparkStrategy::LosslessTansFp8,
            SingleSparkStrategy::LosslessTansBf16,
            SingleSparkStrategy::ProgressiveBf16InRam,
        ],
        SourceWeightDtype::Bf16 => [
            SingleSparkStrategy::ProgressiveBf16InRam,
            SingleSparkStrategy::LosslessTansBf16,
            SingleSparkStrategy::LosslessTansFp8,
            SingleSparkStrategy::ProgressiveNvmeSparseMoE,
            SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts,
        ],
    };

    let chosen_fitting = preference.iter().copied().find(|&strat| {
        options
            .iter()
            .any(|opt| opt.strategy == strat && opt.fits_uma)
    });

    let (fits_any_in_ram, recommended, warning) = match chosen_fitting {
        Some(strat) => (true, strat, None),
        None => {
            let smallest = options
                .iter()
                .min_by(|a, b| {
                    a.resident_weight_gib
                        .total_cmp(&b.resident_weight_gib)
                        .then_with(|| a.strategy.as_str().cmp(b.strategy.as_str()))
                })
                .map_or(SingleSparkStrategy::ProgressiveNvmeSparseMoE, |o| {
                    o.strategy
                });
            let min_weight = options
                .iter()
                .find(|o| o.strategy == smallest)
                .map_or(0.0, |o| o.resident_weight_gib);
            let msg = format!(
                "No single-Spark strategy fits {:.1} GiB UMA with {:.1} GiB KV + {:.1} GiB floor \
                 (smallest resident weight footprint is {:.2} GiB via {}); reduce target KV or use multi-Spark TP/EP.",
                spec.uma_gib, spec.target_kv_gib, spec.floor_gib, min_weight, smallest
            );
            (false, smallest, Some(msg))
        }
    };

    SingleSparkPlan {
        spec: spec.clone(),
        raw_bf16_gib,
        tans_bf16_spine_savings_gib: spine_savings_gib,
        fits_any_in_ram,
        recommended,
        warning,
        options,
    }
}

/// Metadata-only scan of a checkpoint directory (`config.json` + safetensors JSON headers only)
/// producing a [`SingleSparkModelSpec`] without reading weight payload bytes.
///
/// # Errors
/// Returns an error if `model_dir` does not exist or is not a directory, if neither
/// `config.json`/`params.json` nor any safetensors header can be inspected, or if a
/// safetensors header exceeds the 64 MiB safety limit or is malformed.
pub fn scan_checkpoint_for_spark_plan(model_dir: &Path) -> Result<SingleSparkModelSpec> {
    if !model_dir.is_dir() {
        bail!(
            "checkpoint path {} does not exist or is not a directory",
            model_dir.display()
        );
    }

    let model_name = model_dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown-model")
        .to_string();

    let cfg_meta = read_config_metadata(model_dir);
    let has_qtip_apex = model_dir.join("fq15-k384/manifest.json").is_file();
    let has_fq4 = model_dir.join("fq4-k288/manifest.json").is_file();

    let shards = discover_safetensors_shards(model_dir)?;
    let mut header_stats = HeaderScanStats::default();
    for shard in &shards {
        scan_safetensors_header_only(shard, &mut header_stats)
            .with_context(|| format!("scanning safetensors header {}", shard.display()))?;
    }

    let mut dense_spine_params = header_stats.dense_spine_params;
    let mut routed_expert_params = header_stats.routed_expert_params;
    let mut total_params = dense_spine_params.saturating_add(routed_expert_params);

    if let Some(ref cfg) = cfg_meta {
        if (routed_expert_params == 0 || has_qtip_apex) && cfg.num_routed_experts > 1 {
            let est_routed = estimate_routed_expert_params(cfg);
            if est_routed > routed_expert_params {
                routed_expert_params = est_routed;
                total_params = dense_spine_params.saturating_add(routed_expert_params);
            }
        }
        if total_params == 0 {
            let (est_dense, est_routed) = estimate_params_from_config(cfg);
            dense_spine_params = est_dense;
            routed_expert_params = est_routed;
            total_params = dense_spine_params.saturating_add(routed_expert_params);
        }
    }

    if total_params == 0 {
        bail!(
            "unable to determine parameter count in {} (no readable safetensors headers or config dimensions)",
            model_dir.display()
        );
    }

    let num_routed_experts = cfg_meta.as_ref().map_or(0, |c| c.num_routed_experts);
    let active_routed_experts = if num_routed_experts > 1 {
        cfg_meta.as_ref().map_or(1, |c| {
            c.active_routed_experts.max(1).min(num_routed_experts)
        })
    } else {
        0
    };

    let active_params = if num_routed_experts > 1 && routed_expert_params > 0 {
        let active_routed = ((u128::from(routed_expert_params) * u128::from(active_routed_experts))
            / u128::from(num_routed_experts)) as u64;
        dense_spine_params
            .saturating_add(active_routed)
            .min(total_params)
    } else {
        total_params
    };

    let source_dtype = classify_source_dtype(
        &model_name,
        has_qtip_apex,
        has_fq4,
        cfg_meta.as_ref(),
        &header_stats,
    );

    let logical_bytes = super::model_catalog::logical_model_bytes(model_dir);
    let resident_bytes = logical_bytes.saturating_sub(header_stats.nvme_offload_bytes);
    let current_resident_gib = (resident_bytes > 0).then(|| resident_bytes as f64 / BYTES_PER_GIB);

    let floor_gib = if total_params >= RUN_ALONE_SCAN_PARAMS {
        SINGLE_SPARK_RUN_ALONE_FLOOR_GIB
    } else {
        SINGLE_SPARK_DEFAULT_FLOOR_GIB
    };

    Ok(SingleSparkModelSpec {
        model_name,
        total_params,
        active_params,
        dense_spine_params,
        num_routed_experts,
        active_routed_experts,
        source_dtype,
        current_resident_gib,
        target_kv_gib: DEFAULT_SCAN_TARGET_KV_GIB,
        uma_gib: SINGLE_SPARK_UMA_GIB,
        floor_gib,
    })
}

/// Format a [`SingleSparkPlan`] as a clean, deterministic terminal report table.
#[must_use]
pub fn format_single_spark_plan(plan: &SingleSparkPlan) -> String {
    let mut out = String::new();
    let spec = &plan.spec;
    let _ = writeln!(
        out,
        "Single-Spark (GB10 UMA) Setup Plan: {}",
        spec.model_name
    );
    let _ = writeln!(
        out,
        "  Params:        {} total | {} active | {} dense spine",
        format_params_compact(spec.total_params),
        format_params_compact(spec.active_params),
        format_params_compact(spec.dense_spine_params),
    );
    if spec.num_routed_experts > 1 {
        let _ = writeln!(
            out,
            "  MoE Routing:   {}/{} active routed experts per token",
            spec.active_routed_experts, spec.num_routed_experts
        );
    }
    let cur_str = spec
        .current_resident_gib
        .map_or_else(|| "n/a".to_string(), |g| format!("{g:.2} GiB"));
    let _ = writeln!(
        out,
        "  Source:        {} (on-disk/current: {cur_str}, raw BF16 ref: {:.2} GiB, tANS-BF16 spine savings: {:.2} GiB)",
        spec.source_dtype, plan.raw_bf16_gib, plan.tans_bf16_spine_savings_gib,
    );
    let _ = writeln!(
        out,
        "  Budget:        {:.1} GiB UMA | {:.1} GiB floor | {:.1} GiB target KV",
        spec.uma_gib, spec.floor_gib, spec.target_kv_gib,
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "  {:<2} {:<38} {:<5} {:>10} {:>10} {:>10} {:>8} {:>12}",
        "", "Strategy", "Fits", "Weight GiB", "NVMe P1", "Free KV", "Eff bpw", "Esc MiB/tok"
    );
    let _ = writeln!(out, "  {}", "-".repeat(102));
    for opt in &plan.options {
        let mark = if opt.strategy == plan.recommended {
            "*"
        } else {
            ""
        };
        let fits = if opt.fits_uma { "YES" } else { "NO" };
        let _ = writeln!(
            out,
            "  {:<2} {:<38} {:<5} {:>10.2} {:>10.2} {:>10.2} {:>8.2} {:>12.1}",
            mark,
            opt.strategy.label(),
            fits,
            opt.resident_weight_gib,
            opt.nvme_plane1_gib,
            opt.remaining_kv_gib,
            opt.effective_decode_bpw,
            opt.sparse_escalation_read_mb,
        );
    }
    let _ = writeln!(out);
    if let Some(ref warn) = plan.warning {
        let _ = writeln!(out, "  WARNING:       {warn}");
    }
    let _ = writeln!(
        out,
        "  Recommended:   {} (fits_any_in_ram={})",
        plan.recommended, plan.fits_any_in_ram
    );
    if let Some(chosen) = plan
        .options
        .iter()
        .find(|opt| opt.strategy == plan.recommended)
    {
        if let Some(ref recipe) = chosen.recommended_recipe {
            let _ = writeln!(out, "  Recipe:        {recipe}");
        }
        if !chosen.recommended_env.is_empty() {
            let env_str: Vec<String> = chosen
                .recommended_env
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            let _ = writeln!(out, "  Env:           {}", env_str.join(" "));
        }
        let _ = writeln!(out, "  Notes:         {}", chosen.notes);
    }
    out
}

fn format_params_compact(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.2}B", params as f64 / 1e9)
    } else if params >= 1_000_000 {
        format!("{:.1}M", params as f64 / 1e6)
    } else if params >= 1_000 {
        format!("{:.1}K", params as f64 / 1e3)
    } else {
        params.to_string()
    }
}

#[derive(Default)]
struct ConfigScanMeta {
    hidden_size: u64,
    num_hidden_layers: u64,
    intermediate_size: u64,
    moe_intermediate_size: u64,
    shared_expert_intermediate_size: u64,
    vocab_size: u64,
    num_routed_experts: u32,
    active_routed_experts: u32,
    first_k_dense_replace: u64,
    mlp_only_layers_count: u64,
    decoder_sparse_step: u64,
    quant_algo: Option<String>,
    quant_method: Option<String>,
}

fn read_config_metadata(model_dir: &Path) -> Option<ConfigScanMeta> {
    let config_path = model_dir.join("config.json");
    let raw = if config_path.is_file() {
        fs::read_to_string(&config_path).ok()?
    } else {
        fs::read_to_string(model_dir.join("params.json")).ok()?
    };
    let val: Value = serde_json::from_str(&raw).ok()?;
    let text_cfg = val.get("text_config").and_then(Value::as_object);
    let lookup_u64 = |keys: &[&str]| -> u64 {
        for &key in keys {
            if let Some(n) = val
                .get(key)
                .and_then(Value::as_u64)
                .or_else(|| text_cfg.and_then(|tc| tc.get(key)).and_then(Value::as_u64))
            {
                return n;
            }
        }
        0
    };

    let num_routed_experts = u32::try_from(lookup_u64(&[
        "num_experts",
        "n_routed_experts",
        "num_local_experts",
    ]))
    .unwrap_or(0);
    let active_routed_experts = u32::try_from(lookup_u64(&[
        "num_experts_per_tok",
        "num_selected_experts",
        "top_k",
    ]))
    .unwrap_or(0);
    let mlp_only_layers_count = val
        .get("mlp_only_layers")
        .and_then(Value::as_array)
        .or_else(|| {
            text_cfg
                .and_then(|tc| tc.get("mlp_only_layers"))
                .and_then(Value::as_array)
        })
        .map_or(0, |a| a.len() as u64);

    let q_cfg = val
        .get("quantization_config")
        .or_else(|| text_cfg.and_then(|tc| tc.get("quantization_config")));
    let quant_algo = q_cfg
        .and_then(|q| q.get("quant_algo"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let quant_method = q_cfg
        .and_then(|q| q.get("quant_method"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    Some(ConfigScanMeta {
        hidden_size: lookup_u64(&["hidden_size", "dim"]),
        num_hidden_layers: lookup_u64(&["num_hidden_layers", "n_layers"]),
        intermediate_size: lookup_u64(&["intermediate_size", "hidden_dim"]),
        moe_intermediate_size: lookup_u64(&["moe_intermediate_size"]),
        shared_expert_intermediate_size: lookup_u64(&[
            "shared_expert_intermediate_size",
            "moe_shared_expert_intermediate_size",
        ]),
        vocab_size: lookup_u64(&["vocab_size"]),
        num_routed_experts,
        active_routed_experts,
        first_k_dense_replace: lookup_u64(&["first_k_dense_replace"]),
        mlp_only_layers_count,
        decoder_sparse_step: lookup_u64(&["decoder_sparse_step"]).max(1),
        quant_algo,
        quant_method,
    })
}

fn estimate_routed_expert_params(cfg: &ConfigScanMeta) -> u64 {
    if cfg.num_routed_experts <= 1 || cfg.hidden_size == 0 || cfg.num_hidden_layers == 0 {
        return 0;
    }
    let moe_inter = if cfg.moe_intermediate_size > 0 {
        cfg.moe_intermediate_size
    } else {
        cfg.intermediate_size
    };
    if moe_inter == 0 {
        return 0;
    }
    let dense_only = cfg
        .first_k_dense_replace
        .max(cfg.mlp_only_layers_count)
        .min(cfg.num_hidden_layers);
    let moe_layers = cfg
        .num_hidden_layers
        .saturating_sub(dense_only)
        .div_ceil(cfg.decoder_sparse_step.max(1));
    // Standard SwiGLU expert has 3 projections (gate, up, down) of shape [H, moe_inter].
    moe_layers
        .saturating_mul(u64::from(cfg.num_routed_experts))
        .saturating_mul(3)
        .saturating_mul(cfg.hidden_size)
        .saturating_mul(moe_inter)
}

fn estimate_params_from_config(cfg: &ConfigScanMeta) -> (u64, u64) {
    let routed = estimate_routed_expert_params(cfg);
    if cfg.hidden_size == 0 || cfg.num_hidden_layers == 0 {
        return (0, routed);
    }
    let h = cfg.hidden_size;
    let l = cfg.num_hidden_layers;
    let embed_and_head = cfg.vocab_size.saturating_mul(h).saturating_mul(2);
    // Approximate attention/mixer projections (~4 * H^2 per layer).
    let attn = l.saturating_mul(4).saturating_mul(h).saturating_mul(h);
    let dense_ffn = if cfg.num_routed_experts <= 1 {
        l.saturating_mul(3)
            .saturating_mul(h)
            .saturating_mul(cfg.intermediate_size)
    } else {
        let dense_layers = cfg
            .first_k_dense_replace
            .max(cfg.mlp_only_layers_count)
            .min(l);
        let dense_mlp = dense_layers
            .saturating_mul(3)
            .saturating_mul(h)
            .saturating_mul(cfg.intermediate_size);
        let shared = l
            .saturating_mul(3)
            .saturating_mul(h)
            .saturating_mul(cfg.shared_expert_intermediate_size);
        dense_mlp.saturating_add(shared)
    };
    let dense_spine = embed_and_head
        .saturating_add(attn)
        .saturating_add(dense_ffn);
    (dense_spine, routed)
}

fn discover_safetensors_shards(model_dir: &Path) -> Result<Vec<PathBuf>> {
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = fs::read_to_string(&index_path)
            .with_context(|| format!("reading {}", index_path.display()))?;
        if let Ok(val) = serde_json::from_str::<Value>(&raw)
            && let Some(weight_map) = val.get("weight_map").and_then(Value::as_object)
        {
            let mut names = BTreeSet::new();
            for shard_val in weight_map.values() {
                if let Some(name) = shard_val.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    names.insert(name.to_string());
                }
            }
            let existing: Vec<PathBuf> = names
                .into_iter()
                .map(|name| model_dir.join(name))
                .filter(|p| fs::metadata(p).is_ok_and(|m| m.is_file()))
                .collect();
            if !existing.is_empty() {
                return Ok(existing);
            }
        }
    }

    let mut shards = Vec::new();
    let rd = fs::read_dir(model_dir)
        .with_context(|| format!("reading directory {}", model_dir.display()))?;
    for entry in rd.flatten() {
        let path = entry.path();
        let is_st = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
        if is_st && fs::metadata(&path).is_ok_and(|m| m.is_file()) {
            shards.push(path);
        }
    }
    shards.sort();
    Ok(shards)
}

#[derive(Default)]
struct HeaderScanStats {
    dense_spine_params: u64,
    routed_expert_params: u64,
    bf16_params: u64,
    fp8_params: u64,
    nvfp4_params: u64,
    qtip_params: u64,
    nvme_offload_bytes: u64,
}

/// Returns `true` for NVMe-streamed n-gram / per-layer embedding tables
/// (`engram.embed`, `ple_embedding`, `ngram_embedding`) that Flux Engine
/// streams from disk rather than holding resident in GPU UMA.
pub(crate) fn is_nvme_offloaded_embed_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains(".engram.")
        || lower.starts_with("engram.")
        || lower.contains("ple_embedding")
        || lower.contains("ngram_embedding")
}

fn is_auxiliary_metadata_tensor(name: &str) -> bool {
    name.ends_with("_scale")
        || name.ends_with("_scale_2")
        || name.ends_with("_scale_inv")
        || name.ends_with(".weight_scale")
        || name.ends_with(".weight_scale_2")
        || name.ends_with(".input_scale")
        || name.ends_with(".k_scale")
        || name.ends_with(".v_scale")
        || name.ends_with("_rs")
        || name.contains("hyb2048_lut")
        || name.contains("codebook")
}

fn is_routed_expert_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("shared_expert") || lower.contains("shared_experts") {
        return false;
    }
    lower.contains(".experts.")
        || lower.contains(".routed_experts.")
        || lower.contains(".switch_mlp.")
        || lower.contains("qtip_w13_q")
        || lower.contains("qtip_w2_q")
}

fn scan_safetensors_header_only(shard: &Path, stats: &mut HeaderScanStats) -> Result<()> {
    let mut file = File::open(shard)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .context("reading safetensors 8-byte header length")?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        bail!(
            "safetensors header length {header_len} out of bounds (1..={MAX_SAFETENSORS_HEADER_BYTES})"
        );
    }
    let header_len_usize =
        usize::try_from(header_len).context("safetensors header length exceeds usize")?;
    let mut header_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut header_bytes)
        .context("reading safetensors JSON header")?;

    let parsed: BTreeMap<String, Value> =
        serde_json::from_slice(&header_bytes).context("parsing safetensors JSON header")?;

    let scale_keys: BTreeSet<&str> = parsed
        .keys()
        .filter(|k| k.ends_with(".weight_scale") || k.ends_with(".weight_scale_2"))
        .map(String::as_str)
        .collect();

    for (name, entry) in &parsed {
        if name == "__metadata__" || is_auxiliary_metadata_tensor(name) {
            continue;
        }
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let Some(dtype) = obj.get("dtype").and_then(Value::as_str) else {
            continue;
        };
        let Some(shape) = obj.get("shape").and_then(Value::as_array) else {
            continue;
        };
        let mut elems = 1u64;
        for dim in shape {
            let Some(d) = dim.as_u64() else {
                elems = 0;
                break;
            };
            elems = elems.saturating_mul(d);
        }
        if elems == 0 {
            continue;
        }

        if is_nvme_offloaded_embed_tensor(name) {
            if let Some(offsets) = obj.get("data_offsets").and_then(Value::as_array)
                && offsets.len() == 2
                && let (Some(start), Some(end)) = (offsets[0].as_u64(), offsets[1].as_u64())
                && end >= start
            {
                stats.nvme_offload_bytes = stats.nvme_offload_bytes.saturating_add(end - start);
            }
            continue;
        }

        let has_nvfp4_scale = name.ends_with(".weight")
            && (scale_keys.contains(format!("{name}_scale").as_str())
                || scale_keys.contains(format!("{name}_scale_2").as_str()));
        let is_qtip_tensor = name.contains("qtip_");

        // Packed NVFP4 U8 tensors store 2 E2M1 weights per byte.
        let logical_params = if dtype == "U8" && has_nvfp4_scale {
            elems.saturating_mul(2)
        } else {
            elems
        };

        if is_routed_expert_tensor(name) {
            stats.routed_expert_params = stats.routed_expert_params.saturating_add(logical_params);
        } else {
            stats.dense_spine_params = stats.dense_spine_params.saturating_add(logical_params);
        }

        if is_qtip_tensor {
            stats.qtip_params = stats.qtip_params.saturating_add(logical_params);
        } else if dtype == "U8" && has_nvfp4_scale {
            stats.nvfp4_params = stats.nvfp4_params.saturating_add(logical_params);
        } else if dtype.starts_with("F8_") {
            stats.fp8_params = stats.fp8_params.saturating_add(logical_params);
        } else if matches!(dtype, "BF16" | "F16" | "F32") {
            stats.bf16_params = stats.bf16_params.saturating_add(logical_params);
        }
    }
    Ok(())
}

fn classify_source_dtype(
    model_name: &str,
    has_qtip_apex: bool,
    has_fq4: bool,
    cfg: Option<&ConfigScanMeta>,
    stats: &HeaderScanStats,
) -> SourceWeightDtype {
    if has_qtip_apex || stats.qtip_params > 0 {
        return SourceWeightDtype::Qtip;
    }
    if has_fq4 {
        return SourceWeightDtype::Mixed;
    }
    let total_typed = stats
        .bf16_params
        .saturating_add(stats.fp8_params)
        .saturating_add(stats.nvfp4_params);
    if total_typed > 0 {
        let nvfp4_frac = stats.nvfp4_params as f64 / total_typed as f64;
        let fp8_frac = stats.fp8_params as f64 / total_typed as f64;
        let bf16_frac = stats.bf16_params as f64 / total_typed as f64;
        if nvfp4_frac >= 0.70 {
            return SourceWeightDtype::Nvfp4;
        }
        if fp8_frac >= 0.70 {
            return SourceWeightDtype::Fp8;
        }
        if bf16_frac >= 0.85 {
            return SourceWeightDtype::Bf16;
        }
        return SourceWeightDtype::Mixed;
    }

    if let Some(algo) = cfg.and_then(|c| c.quant_algo.as_deref()) {
        let upper = algo.to_ascii_uppercase();
        if upper.contains("NVFP4") {
            return SourceWeightDtype::Nvfp4;
        }
        if upper.contains("FP8") {
            return SourceWeightDtype::Fp8;
        }
        if upper.contains("MIXED") {
            return SourceWeightDtype::Mixed;
        }
    }
    if let Some(method) = cfg.and_then(|c| c.quant_method.as_deref()) {
        let upper = method.to_ascii_uppercase();
        if upper.contains("FP8") {
            return SourceWeightDtype::Fp8;
        }
        if upper.contains("QTIP") {
            return SourceWeightDtype::Qtip;
        }
    }
    let upper = model_name.to_ascii_uppercase();
    if upper.contains("QTIP") {
        SourceWeightDtype::Qtip
    } else if upper.contains("NVFP4") {
        SourceWeightDtype::Nvfp4
    } else if upper.contains("FP8") {
        SourceWeightDtype::Fp8
    } else {
        SourceWeightDtype::Bf16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, json};

    fn base_spec(
        model_name: &str,
        total_params: u64,
        active_params: u64,
        dense_spine_params: u64,
        num_routed_experts: u32,
        active_routed_experts: u32,
        source_dtype: SourceWeightDtype,
    ) -> SingleSparkModelSpec {
        SingleSparkModelSpec {
            model_name: model_name.to_string(),
            total_params,
            active_params,
            dense_spine_params,
            num_routed_experts,
            active_routed_experts,
            source_dtype,
            current_resident_gib: None,
            target_kv_gib: 16.0,
            uma_gib: SINGLE_SPARK_UMA_GIB,
            floor_gib: SINGLE_SPARK_DEFAULT_FLOOR_GIB,
        }
    }

    fn assert_plan_k28_invariants(plan: &SingleSparkPlan) {
        assert_eq!(plan.options.len(), 5, "must evaluate all 5 strategies");
        for opt in &plan.options {
            let expected_fit = strategy_fits_uma(
                opt.resident_weight_gib,
                plan.spec.target_kv_gib,
                plan.spec.floor_gib,
                plan.spec.uma_gib,
            );
            assert_eq!(
                opt.fits_uma, expected_fit,
                "fits_uma mismatch for {:?} on {}",
                opt.strategy, plan.spec.model_name
            );
            assert!(opt.resident_weight_gib >= 0.0 && opt.resident_weight_gib.is_finite());
            assert!(opt.remaining_kv_gib >= 0.0 && opt.remaining_kv_gib.is_finite());
            if opt.fits_uma {
                assert!(
                    opt.resident_weight_gib + plan.spec.target_kv_gib + plan.spec.floor_gib
                        <= plan.spec.uma_gib
                );
            }
        }
        let chosen = plan
            .options
            .iter()
            .find(|o| o.strategy == plan.recommended)
            .expect("recommended strategy present in options");
        if plan.fits_any_in_ram {
            assert!(
                chosen.fits_uma,
                "recommended strategy {:?} must satisfy fits_uma for {}",
                plan.recommended, plan.spec.model_name
            );
            assert!(plan.warning.is_none());
        } else {
            assert!(
                plan.options.iter().all(|o| !o.fits_uma),
                "fits_any_in_ram=false requires all options to fail UMA fit"
            );
            assert!(plan.warning.is_some());
        }
    }

    #[test]
    fn admission_invariant_k28_bounds_and_non_finite_rejection() {
        assert!(strategy_fits_uma(90.0, 22.0, 16.0, 128.0));
        assert!(strategy_fits_uma(0.0, 0.0, 0.0, 128.0));
        assert!(!strategy_fits_uma(90.0001, 22.0, 16.0, 128.0));
        assert!(!strategy_fits_uma(-1.0, 10.0, 10.0, 128.0));
        assert!(!strategy_fits_uma(10.0, -1.0, 10.0, 128.0));
        assert!(!strategy_fits_uma(10.0, 10.0, -1.0, 128.0));
        assert!(!strategy_fits_uma(10.0, 10.0, 10.0, 0.0));
        assert!(!strategy_fits_uma(10.0, 10.0, 10.0, -128.0));
        assert!(!strategy_fits_uma(f64::NAN, 10.0, 10.0, 128.0));
        assert!(!strategy_fits_uma(f64::INFINITY, 10.0, 10.0, 128.0));
        assert!(!strategy_fits_uma(10.0, f64::NAN, 10.0, 128.0));
        assert!(!strategy_fits_uma(10.0, 10.0, f64::INFINITY, 128.0));
        assert!(!strategy_fits_uma(10.0, 10.0, 10.0, f64::INFINITY));
    }

    #[test]
    fn tans_bf16_spine_savings_is_strictly_positive_31_25_percent() {
        assert_eq!(tans_bf16_spine_savings_gib(0), 0.0);
        assert!(tans_bf16_spine_savings_gib(1) > 0.0);
        let p = 14_000_000_000u64;
        let raw = params_at_bpw_gib(p, RAW_BF16_BPW);
        let saved = tans_bf16_spine_savings_gib(p);
        assert!(saved > 0.0);
        let ratio = saved / raw;
        assert!(
            (ratio - 0.3125).abs() < 1e-12,
            "expected 31.25%, got {ratio}"
        );
        assert!(tans_bf16_spine_savings_gib(p * 2) > saved);
    }

    #[test]
    fn plans_all_seven_single_spark_model_archetypes_cleanly() {
        // 1. Qwen4-35B-A3B (BF16 MoE: 35B total, 3B active, ~2.5B dense spine, 128 experts, top-8)
        let qwen4 = base_spec(
            "Qwen4-35B-A3B-BF16",
            35_000_000_000,
            3_000_000_000,
            2_500_000_000,
            128,
            8,
            SourceWeightDtype::Bf16,
        );
        let qwen4_plan = plan_single_spark_setup(&qwen4);
        assert_plan_k28_invariants(&qwen4_plan);
        assert!(qwen4_plan.fits_any_in_ram);
        assert_eq!(
            qwen4_plan.recommended,
            SingleSparkStrategy::ProgressiveBf16InRam
        );
        let qwen4_chosen = qwen4_plan
            .options
            .iter()
            .find(|o| o.strategy == qwen4_plan.recommended)
            .unwrap();
        assert_eq!(
            qwen4_chosen.recommended_recipe.as_deref(),
            Some("qwen4/qwen4-35b-a3b-tans-bf16-single-spark")
        );

        // 2. Muse-Glimmer-1.5-30B (BF16 dense: 30B total)
        let muse = base_spec(
            "Muse-Glimmer-1.5-30B-BF16",
            30_000_000_000,
            30_000_000_000,
            30_000_000_000,
            0,
            0,
            SourceWeightDtype::Bf16,
        );
        let muse_plan = plan_single_spark_setup(&muse);
        assert_plan_k28_invariants(&muse_plan);
        assert!(muse_plan.fits_any_in_ram);
        assert_eq!(
            muse_plan.recommended,
            SingleSparkStrategy::ProgressiveBf16InRam
        );
        let muse_tans = muse_plan
            .options
            .iter()
            .find(|o| o.strategy == SingleSparkStrategy::LosslessTansBf16)
            .unwrap();
        assert!(muse_tans.fits_uma);
        assert_eq!(
            muse_tans.recommended_recipe.as_deref(),
            Some("muse/muse-glimmer-1.5-30b-tans-bf16-single-spark")
        );

        // 3. Qwen3.8-27B (BF16 dense: 27B total)
        let q27 = base_spec(
            "Qwen3.8-27B-BF16",
            27_000_000_000,
            27_000_000_000,
            27_000_000_000,
            0,
            0,
            SourceWeightDtype::Bf16,
        );
        let q27_plan = plan_single_spark_setup(&q27);
        assert_plan_k28_invariants(&q27_plan);
        assert!(q27_plan.fits_any_in_ram);
        assert_eq!(
            q27_plan.recommended,
            SingleSparkStrategy::ProgressiveBf16InRam
        );

        // 4. 70B Dense (BF16 dense with 16 GiB run-alone floor + 16 GiB target KV -> Progressive 99.83 GiB exceeds 96 GiB budget, tANS-BF16 89.64 GiB fits!)
        let mut dense70 = base_spec(
            "Llama-3.3-70B-Instruct-BF16",
            70_000_000_000,
            70_000_000_000,
            70_000_000_000,
            0,
            0,
            SourceWeightDtype::Bf16,
        );
        dense70.floor_gib = SINGLE_SPARK_RUN_ALONE_FLOOR_GIB;
        let dense70_plan = plan_single_spark_setup(&dense70);
        assert_plan_k28_invariants(&dense70_plan);
        assert!(dense70_plan.fits_any_in_ram);
        assert_eq!(
            dense70_plan.recommended,
            SingleSparkStrategy::LosslessTansBf16
        );

        // 5. Qwen3.8-Flash-Next 130B (FP8 MoE: 130B total, 6B active, 5B dense spine, 256 experts, top-8)
        let mut fn130 = base_spec(
            "Qwen3.8-Flash-Next-FP8",
            130_000_000_000,
            6_000_000_000,
            5_000_000_000,
            256,
            8,
            SourceWeightDtype::Fp8,
        );
        fn130.target_kv_gib = 12.0;
        let fn130_plan = plan_single_spark_setup(&fn130);
        assert_plan_k28_invariants(&fn130_plan);
        assert!(fn130_plan.fits_any_in_ram);
        assert_eq!(fn130_plan.recommended, SingleSparkStrategy::LosslessTansFp8);
        let fn130_chosen = fn130_plan
            .options
            .iter()
            .find(|o| o.strategy == fn130_plan.recommended)
            .unwrap();
        assert_eq!(
            fn130_chosen.recommended_recipe.as_deref(),
            Some("qwen3.8/qwen3.8-flash-next-tans-fp8-single-spark")
        );

        // 5b. Qwen3.8-Flash-Next 130B BF16 with 32 GiB target KV -> LosslessTansFp8 (99.9+32+10=141.9) fails, selects ProgressiveNvmeSparseMoE (68.1 GiB Plane-0 + sparse NVMe Plane-1)!
        let mut fn130_bf16_longkv = base_spec(
            "Qwen3.8-Flash-Next-BF16",
            130_000_000_000,
            6_000_000_000,
            5_000_000_000,
            256,
            8,
            SourceWeightDtype::Bf16,
        );
        fn130_bf16_longkv.target_kv_gib = 32.0;
        let fn130_nvme_plan = plan_single_spark_setup(&fn130_bf16_longkv);
        assert_plan_k28_invariants(&fn130_nvme_plan);
        assert!(fn130_nvme_plan.fits_any_in_ram);
        assert_eq!(
            fn130_nvme_plan.recommended,
            SingleSparkStrategy::ProgressiveNvmeSparseMoE
        );
        let nvme_opt = fn130_nvme_plan
            .options
            .iter()
            .find(|o| o.strategy == SingleSparkStrategy::ProgressiveNvmeSparseMoE)
            .unwrap();
        assert!(nvme_opt.nvme_plane1_gib > 100.0);
        assert!(nvme_opt.sparse_escalation_read_mb > 0.0);

        // 6. DeepSeek-V4.1 284B (QTIP-APEX-82G-V3: 284B total, 15B active, 14B dense spine, 384 experts, top-8)
        let mut dsv41 = base_spec(
            "DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3",
            284_000_000_000,
            15_000_000_000,
            14_000_000_000,
            384,
            8,
            SourceWeightDtype::Qtip,
        );
        dsv41.current_resident_gib = Some(88.0);
        dsv41.floor_gib = SINGLE_SPARK_RUN_ALONE_FLOOR_GIB;
        let dsv41_plan = plan_single_spark_setup(&dsv41);
        assert_plan_k28_invariants(&dsv41_plan);
        assert!(dsv41_plan.fits_any_in_ram);
        assert_eq!(
            dsv41_plan.recommended,
            SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts
        );
        assert!(dsv41_plan.tans_bf16_spine_savings_gib > 8.0);
        let dsv41_chosen = dsv41_plan
            .options
            .iter()
            .find(|o| o.strategy == dsv41_plan.recommended)
            .unwrap();
        assert!(dsv41_chosen.resident_weight_gib < 82.0);
        assert_eq!(
            dsv41_chosen.recommended_recipe.as_deref(),
            Some("deepseek/deepseek-v4.1-qtip-apex-tans-spine-single-spark")
        );

        // 7. GLM-5.3 320B (288 routed experts, 12B dense spine, run-alone floor 16 GiB)
        let mut glm53 = base_spec(
            "GLM-5.3-Flash-FQ4",
            320_000_000_000,
            16_000_000_000,
            12_000_000_000,
            288,
            8,
            SourceWeightDtype::Mixed,
        );
        glm53.current_resident_gib = Some(88.0);
        glm53.floor_gib = SINGLE_SPARK_RUN_ALONE_FLOOR_GIB;
        let glm53_plan = plan_single_spark_setup(&glm53);
        assert_plan_k28_invariants(&glm53_plan);
        assert!(glm53_plan.fits_any_in_ram);
        assert_eq!(
            glm53_plan.recommended,
            SingleSparkStrategy::HybridTansBf16SpinePlusQuantExperts
        );
        assert!(glm53_plan.tans_bf16_spine_savings_gib > 6.5);
    }

    #[test]
    fn oversized_dense_model_reports_fits_any_false_and_clean_warning() {
        let giant = base_spec(
            "Hypothetical-500B-Dense-BF16",
            500_000_000_000,
            500_000_000_000,
            500_000_000_000,
            0,
            0,
            SourceWeightDtype::Bf16,
        );
        let plan = plan_single_spark_setup(&giant);
        assert_plan_k28_invariants(&plan);
        assert!(!plan.fits_any_in_ram);
        let warn = plan.warning.as_deref().expect("warning expected");
        assert!(warn.contains("128.0 GiB UMA"), "{warn}");

        let rendered = format_single_spark_plan(&plan);
        assert!(rendered.contains("WARNING:"));
        assert!(rendered.contains("Hypothetical-500B-Dense-BF16"));
        let json_str = serde_json::to_string(&plan).expect("serializes to JSON");
        let parsed: SingleSparkPlan =
            serde_json::from_str(&json_str).expect("deserializes from JSON");
        assert_eq!(parsed.spec, plan.spec);
        assert_eq!(parsed.fits_any_in_ram, plan.fits_any_in_ram);
        assert_eq!(parsed.recommended, plan.recommended);
        assert_eq!(parsed.warning, plan.warning);
        assert_eq!(parsed.options.len(), plan.options.len());
        assert!((parsed.raw_bf16_gib - plan.raw_bf16_gib).abs() < 1e-12);
        assert!(
            (parsed.tans_bf16_spine_savings_gib - plan.tans_bf16_spine_savings_gib).abs() < 1e-12
        );
        for (a, b) in parsed.options.iter().zip(plan.options.iter()) {
            assert_eq!(a.strategy, b.strategy);
            assert_eq!(a.fits_uma, b.fits_uma);
            assert_eq!(a.recommended_env, b.recommended_env);
            assert_eq!(a.recommended_recipe, b.recommended_recipe);
            assert!((a.resident_weight_gib - b.resident_weight_gib).abs() < 1e-12);
            assert!((a.nvme_plane1_gib - b.nvme_plane1_gib).abs() < 1e-12);
            assert!((a.remaining_kv_gib - b.remaining_kv_gib).abs() < 1e-12);
        }
    }

    fn write_safetensors_header_only_stub(path: &Path, tensors: &[(&str, &str, &[usize])]) {
        let mut header = Map::new();
        let mut offset = 0usize;
        for &(name, dtype, shape) in tensors {
            let elem_bytes = match dtype {
                "BF16" | "F16" => 2,
                "F32" => 4,
                _ => 1,
            };
            let elems: usize = shape.iter().product();
            let byte_len = elems * elem_bytes;
            header.insert(
                name.to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + byte_len]
                }),
            );
            offset += byte_len;
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        // Intentionally omit payload bytes: metadata-only scanner must NOT read weight payloads!
        fs::write(path, out).unwrap();
    }

    #[test]
    fn metadata_only_checkpoint_scanner_reads_headers_without_payloads() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. BF16 MoE checkpoint with only safetensors header bytes written (zero payload bytes!)
        let moe_dir = tmp.path().join("Qwen4-35B-A3B-BF16");
        fs::create_dir_all(&moe_dir).unwrap();
        fs::write(
            moe_dir.join("config.json"),
            r#"{"model_type":"qwen4_exp","hidden_size":2048,"num_hidden_layers":40,"num_experts":128,"num_experts_per_tok":8,"moe_intermediate_size":768}"#,
        )
        .unwrap();
        write_safetensors_header_only_stub(
            &moe_dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", "BF16", &[151936, 2048]),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "BF16",
                    &[2048, 2048],
                ),
                (
                    "model.layers.0.mlp.shared_expert.gate_proj.weight",
                    "BF16",
                    &[2048, 2048],
                ),
                (
                    "model.layers.0.mlp.experts.0.gate_proj.weight",
                    "BF16",
                    &[768, 2048],
                ),
                (
                    "model.layers.0.mlp.experts.1.gate_proj.weight",
                    "BF16",
                    &[768, 2048],
                ),
            ],
        );

        let spec = scan_checkpoint_for_spark_plan(&moe_dir).expect("metadata scan succeeds");
        assert_eq!(spec.model_name, "Qwen4-35B-A3B-BF16");
        assert_eq!(spec.source_dtype, SourceWeightDtype::Bf16);
        assert_eq!(spec.num_routed_experts, 128);
        assert_eq!(spec.active_routed_experts, 8);
        let expected_dense = 151_936u64 * 2048 + 2048 * 2048 + 2048 * 2048;
        let expected_routed = 2u64 * 768 * 2048;
        assert_eq!(spec.dense_spine_params, expected_dense);
        assert_eq!(spec.total_params, expected_dense + expected_routed);
        assert!(spec.active_params > spec.dense_spine_params);
        assert!(spec.active_params < spec.total_params);

        let plan = plan_single_spark_setup(&spec);
        assert_plan_k28_invariants(&plan);
        let formatted = format_single_spark_plan(&plan);
        assert!(formatted.contains("Single-Spark (GB10 UMA) Setup Plan: Qwen4-35B-A3B-BF16"));
        assert!(formatted.contains("8/128 active routed experts"));
        assert!(formatted.contains("Progressive-BF16 (In-RAM)"));
        assert!(formatted.contains("Lossless tANS-BF16"));

        // 2. DeepSeek-V4.1 QTIP-APEX checkpoint with fq15-k384/manifest.json + dense spine header
        let ds_dir = tmp.path().join("DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3");
        fs::create_dir_all(ds_dir.join("fq15-k384")).unwrap();
        fs::write(
            ds_dir.join("config.json"),
            r#"{"model_type":"deepseek_v41","hidden_size":5120,"num_hidden_layers":40,"n_routed_experts":384,"num_experts_per_tok":8,"moe_intermediate_size":1536,"first_k_dense_replace":1}"#,
        )
        .unwrap();
        fs::write(
            ds_dir.join("fq15-k384/manifest.json"),
            r#"{"format":"dsv41-qtip-apex-k384","mean_effective_bpw":1.30}"#,
        )
        .unwrap();
        write_safetensors_header_only_stub(
            &ds_dir.join("model.safetensors"),
            &[("model.embed_tokens.weight", "BF16", &[129280, 5120])],
        );

        let ds_spec = scan_checkpoint_for_spark_plan(&ds_dir).expect("deepseek scan succeeds");
        assert_eq!(ds_spec.source_dtype, SourceWeightDtype::Qtip);
        assert_eq!(ds_spec.num_routed_experts, 384);
        assert_eq!(ds_spec.active_routed_experts, 8);
        assert!(ds_spec.total_params > 300_000_000_000);
        assert_eq!(ds_spec.floor_gib, SINGLE_SPARK_RUN_ALONE_FLOOR_GIB);
    }
}
