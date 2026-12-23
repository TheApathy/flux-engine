// SPDX-License-Identifier: AGPL-3.0-only

//! Live runtime Rust GPU operator for two-plane Voronoi Progressive BF16 LM-Head
//! certification and selective witness refinement (`kernels/gb10/common/voronoi_lmhead_refine.cu`).
//!
//! Combines fast Plane-0 (`NVFP4`, `4.5 bpw`) FP32 logit evaluation with mathematically sound
//! directed-rounding Cauchy-Schwarz witness collection (`z_v + b_v >= z_top - b_top`) and
//! `0 KB`-SMEM, zero-`tANS`, `O(1)` per-row random-access Voronoi Plane-1 exact BF16 decoding
//! over only `[top_token] ∪ W(h)`.
//!
//! Opt-in only via `ATLAS_LM_HEAD_VORONOI_EXACT=1` (default OFF). Any numerical anomaly
//! (bit 31 `WITNESS_FAIL_CLOSED_BIT = 0x8000_0000`), witness buffer overflow
//! (`raw_count > max_witnesses`), or corrupt Plane-1 stream fails closed to the exact BF16 path.

use std::borrow::Cow;
use std::ffi::OsStr;
use std::fmt;
use std::mem::size_of;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use atlas_quant::dfloat4::{NVFP4_GROUP_SIZE, e2m1_to_f32, ue4m3_to_f32};
use atlas_quant::proof_codecs::VoronoiProgressiveBf16Matrix;
use atlas_quant::tans_bf16::bf16_bits_to_f32;
use atlas_quant::weight_cert::{abs_diff_up, add_up, div_up, mul_down, mul_up, sqrt_up, sub_down};
use half::f16;
use parking_lot::Mutex;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::sampling::argmax_bf16;
use crate::weight_map::QuantizedWeight;

/// Auto-discovered `atlas-kernels` module name for `kernels/gb10/common/voronoi_lmhead_refine.cu`.
pub const VORONOI_LMHEAD_KERNEL_MODULE: &str = "voronoi_lmhead_refine";

/// CUDA kernel 1: sound outward-rounded witness set collector over `[V]` FP32 logits.
pub const LMHEAD_COLLECT_WITNESS_KERNEL: &str = "lmhead_collect_witness_set_fp32";

/// CUDA kernel 2: 0-KB-SMEM bit-exact selective-row Voronoi Progressive BF16 dequantizer.
pub const VORONOI_BF16_DEQUANT_ROWS_KERNEL: &str = "voronoi_bf16_dequant_rows";

/// CUDA kernel 3: 0-KB-SMEM fused selective-row Voronoi decode + exact BF16xBF16->FP32 GEMV.
pub const VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL: &str = "voronoi_bf16_decode_rows_gemv_fp32";

/// CUDA kernel 4: directed-rounding upward segmented BF16 hidden-vector L2 norms (`[S]` `f32`).
pub const LMHEAD_COMPUTE_HIDDEN_SEG_L2_KERNEL: &str = "lmhead_compute_hidden_seg_l2_upper_bf16";

/// CUDA kernel 5: directed-rounding segmented L2 SoA Cauchy-Schwarz argmax witness collector.
///
/// **Unwired / greedy-argmax-only contract:** Protects ONLY the top-1 argmax token (not
/// sampling, top-k, logprobs, or penalties, which would see mixed-precision non-top logits).
/// Soundness across differing Plane-0 vs exact FP32 summation orders requires callers to pass
/// `extra_logit_ulp_upper >= sound_fp32_dot_ulp_upper(...)` (never `0.0` unless summation order
/// is identical). Note also `--use_fast_math` subnormal FTZ near `|h| ~ 1e-37`.
pub const LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL: &str =
    "lmhead_collect_witness_set_segmented_soa_fp32";

/// Environment variable opting into segmented L2 SoA Cauchy-Schwarz greedy-argmax LM-head pruning.
///
/// Unset / `"0"` / `"off"` keeps the single-L2 witness collector unchanged (default OFF).
/// Currently unwired from live serving until real-weight witness counts and live GPU near-tie
/// tests pass. `"1"` / `"on"` selects [`LMHEAD_DEFAULT_SEGMENTS`] (`8`); an explicit integer
/// in `1..=16` selects that segment count. Any other token fails closed.
pub const LM_HEAD_SEGMENTED_L2_ENV: &str = "ATLAS_LM_HEAD_SEGMENTED_L2";

/// Maximum segment count `S` supported by `lmhead_collect_witness_set_segmented_soa_fp32`.
pub const LMHEAD_MAX_SEGMENTS: u32 = 16;

/// Default segment count `S` (`8` segments of `256` dims on `Qwen4-35B-A3B` `H = 2048`).
pub const LMHEAD_DEFAULT_SEGMENTS: u32 = 8;

/// Element alignment of `V_stride` in `[S, V_stride]` `__half` SoA tables (`4` halves = `8 B` `uint2`).
pub const LMHEAD_SOA_STRIDE_ALIGN: usize = 4;

/// Environment variable opting into Voronoi exact LM-head certification and refinement.
///
/// Unset or empty keeps the baseline LM-head path unchanged (default OFF).
pub const LM_HEAD_VORONOI_EXACT_ENV: &str = "ATLAS_LM_HEAD_VORONOI_EXACT";

/// Bit-31 sentinel set by `lmhead_collect_witness_set_fp32` on any `NaN`, `+Inf`, invalid bound,
/// invalid `top_token`, or FP64 overflow anomaly.
pub const WITNESS_FAIL_CLOSED_BIT: u32 = 0x8000_0000;

/// Default maximum witness rivals stored in fixed GPU scratch before failing closed.
pub const DEFAULT_MAX_WITNESSES: u32 = 256;

/// Upper bound on configurable `max_witnesses` to prevent `max_witnesses + 1` or byte overflows.
pub const MAX_ALLOWED_WITNESSES: u32 = 65_535;

/// Threads per CTA for `lmhead_collect_witness_set_fp32`.
pub const WITNESS_COLLECT_BLOCK_THREADS: u32 = 256;

/// Vectorized tokens scanned per CTA in `lmhead_collect_witness_set_fp32` (`256 * 4`).
pub const WITNESS_COLLECT_TOKENS_PER_CTA: u32 = 1024;

/// Row count threshold below which Voronoi row-decode kernels launch 1 warp (`32` threads) per CTA
/// for maximum SM fan-out; above this threshold they launch 4 warps (`128` threads) per CTA.
pub const VORONOI_SMALL_WITNESS_ROW_THRESHOLD: u32 = 64;

/// Warp width used by Voronoi row-decode kernels (`1` warp per selected row).
pub const VORONOI_WARP_THREADS: u32 = 32;

/// Warps per CTA for bulk Voronoi row decode (`num_rows > 64`).
pub const VORONOI_BULK_WARPS_PER_CTA: u32 = 4;

/// Threads per CTA for bulk Voronoi row decode (`4 * 32 = 128`).
pub const VORONOI_BULK_BLOCK_THREADS: u32 = VORONOI_BULK_WARPS_PER_CTA * VORONOI_WARP_THREADS;

/// Byte alignment padding applied to uploaded Plane-1 bitstreams.
const BITSTREAM_UPLOAD_ALIGN: usize = 16;

/// Maximum finite IEEE-754 binary16 magnitude (`65504.0`, bit pattern `0x7BFF`).
const F16_MAX_FINITE_F64: f64 = 65_504.0;

/// IEEE-754 binary16 `+Inf` bit pattern (`0x7C00`), forcing `lmhead_collect_witness_set_fp32`
/// to fail closed with [`WITNESS_FAIL_CLOSED_BIT`].
const F16_POS_INF_BITS: u16 = 0x7C00;

/// Exact IEEE-754 binary32 unit roundoff (`2^-24`).
const FP32_UNIT_ROUNDOFF: f64 = 1.0 / ((1_u64 << 24) as f64);

// ── Opt-In Fail-Closed Environment Policy ───────────────────────────────────

/// Error returned when parsing [`LM_HEAD_VORONOI_EXACT_ENV`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoronoiExactLmHeadConfigError {
    /// Environment value is not valid UTF-8.
    NonUtf8,
    /// Environment value is not a recognized boolean token.
    InvalidToken(String),
}

impl fmt::Display for VoronoiExactLmHeadConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUtf8 => {
                write!(f, "{LM_HEAD_VORONOI_EXACT_ENV} must contain valid UTF-8")
            }
            Self::InvalidToken(raw) => write!(
                f,
                "{LM_HEAD_VORONOI_EXACT_ENV} must be one of 0/1/false/true/off/on, got {raw:?}"
            ),
        }
    }
}

impl std::error::Error for VoronoiExactLmHeadConfigError {}

/// Opt-in runtime policy parsed from [`LM_HEAD_VORONOI_EXACT_ENV`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VoronoiExactLmHeadPolicy {
    /// Disabled (default): baseline LM-head path runs unchanged with zero overhead.
    #[default]
    Disabled,
    /// Opt-in enabled (still fails closed on witness overflow, anomalies, or graph capture).
    Enabled,
}

impl VoronoiExactLmHeadPolicy {
    /// Parse [`LM_HEAD_VORONOI_EXACT_ENV`] from the process environment.
    ///
    /// Returns [`Self::Disabled`] when unset or empty.
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or unrecognized non-empty tokens.
    pub fn from_env() -> std::result::Result<Self, VoronoiExactLmHeadConfigError> {
        let raw = std::env::var_os(LM_HEAD_VORONOI_EXACT_ENV);
        Self::parse_os(raw.as_deref())
    }

    /// Parse an optional OS string (used by [`Self::from_env`] and unit tests).
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or unrecognized non-empty tokens.
    pub fn parse_os(
        raw: Option<&OsStr>,
    ) -> std::result::Result<Self, VoronoiExactLmHeadConfigError> {
        let Some(os_val) = raw else {
            return Ok(Self::Disabled);
        };
        let utf8 = os_val
            .to_str()
            .ok_or(VoronoiExactLmHeadConfigError::NonUtf8)?;
        Self::parse_optional(Some(utf8))
    }

    /// Parse an optional UTF-8 string slice.
    ///
    /// # Errors
    /// Fails closed on unrecognized non-empty tokens.
    pub fn parse_optional(
        raw: Option<&str>,
    ) -> std::result::Result<Self, VoronoiExactLmHeadConfigError> {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Disabled);
        };
        match trimmed.to_ascii_lowercase().as_str() {
            "0" | "false" | "off" => Ok(Self::Disabled),
            "1" | "true" | "on" => Ok(Self::Enabled),
            _ => Err(VoronoiExactLmHeadConfigError::InvalidToken(
                trimmed.to_owned(),
            )),
        }
    }
}

/// Opt-in runtime policy for segmented L2 SoA Cauchy-Schwarz greedy-argmax LM-head pruning
/// parsed from [`LM_HEAD_SEGMENTED_L2_ENV`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SegmentedL2LmHeadPolicy {
    /// Disabled (default): keep single-L2 Cauchy-Schwarz witness collection.
    #[default]
    Disabled,
    /// Enabled with `num_segments` in `1..=LMHEAD_MAX_SEGMENTS` (`1..=16`).
    Enabled {
        /// Number of disjoint contiguous hidden-dimension segments `S`.
        num_segments: u32,
    },
}

impl SegmentedL2LmHeadPolicy {
    /// Parse [`LM_HEAD_SEGMENTED_L2_ENV`] from the process environment (default OFF).
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or unrecognized tokens.
    pub fn from_env() -> std::result::Result<Self, VoronoiExactLmHeadConfigError> {
        let raw = std::env::var_os(LM_HEAD_SEGMENTED_L2_ENV);
        Self::parse_os(raw.as_deref())
    }

    /// Parse an optional OS string strictly (fail-closed).
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or unrecognized tokens.
    pub fn parse_os(
        raw: Option<&OsStr>,
    ) -> std::result::Result<Self, VoronoiExactLmHeadConfigError> {
        let Some(os_val) = raw else {
            return Ok(Self::Disabled);
        };
        let utf8 = os_val
            .to_str()
            .ok_or(VoronoiExactLmHeadConfigError::NonUtf8)?;
        Self::parse_optional(Some(utf8))
    }

    /// Parse an optional UTF-8 string slice strictly (fail-closed).
    ///
    /// # Errors
    /// Fails closed on unrecognized tokens or segment counts outside `1..=16`.
    pub fn parse_optional(
        raw: Option<&str>,
    ) -> std::result::Result<Self, VoronoiExactLmHeadConfigError> {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Disabled);
        };
        match trimmed.to_ascii_lowercase().as_str() {
            "0" | "false" | "off" => return Ok(Self::Disabled),
            "1" | "true" | "on" => {
                return Ok(Self::Enabled {
                    num_segments: LMHEAD_DEFAULT_SEGMENTS,
                });
            }
            _ => {}
        }
        if trimmed.bytes().all(|b| b.is_ascii_digit())
            && let Ok(parsed) = trimmed.parse::<u32>()
            && (1..=LMHEAD_MAX_SEGMENTS).contains(&parsed)
        {
            return Ok(Self::Enabled {
                num_segments: parsed,
            });
        }
        Err(VoronoiExactLmHeadConfigError::InvalidToken(
            trimmed.to_owned(),
        ))
    }

    /// Returns `Some(S)` when enabled and `hidden` is divisible by `S * 16` (NVFP4 group boundary).
    #[inline]
    #[must_use]
    pub const fn active_segments_for_hidden(self, hidden: usize) -> Option<u32> {
        let Self::Enabled { num_segments } = self else {
            return None;
        };
        if num_segments == 0 || num_segments > LMHEAD_MAX_SEGMENTS {
            return None;
        }
        let seg_elems = (num_segments as usize).saturating_mul(NVFP4_GROUP_SIZE);
        if hidden == 0 || !hidden.is_multiple_of(seg_elems) {
            return None;
        }
        Some(num_segments)
    }
}

/// Align `vocab` up to [`LMHEAD_SOA_STRIDE_ALIGN`] (`4` `__half`s = `8 B` `uint2`) for coalesced
/// Structure-of-Arrays `[S, V_stride]` segment error tables.
///
/// # Errors
/// Fails closed if `vocab == 0`, `vocab >= WITNESS_FAIL_CLOSED_BIT`, or alignment overflows.
pub fn align_segmented_soa_stride(vocab: usize) -> Result<usize> {
    ensure!(vocab > 0, "segmented SoA stride: vocab must be > 0");
    ensure!(
        vocab < WITNESS_FAIL_CLOSED_BIT as usize,
        "segmented SoA stride: vocab={vocab} must be < WITNESS_FAIL_CLOSED_BIT"
    );
    let aligned = vocab
        .checked_add(LMHEAD_SOA_STRIDE_ALIGN - 1)
        .map(|v| v & !(LMHEAD_SOA_STRIDE_ALIGN - 1))
        .context("segmented SoA stride: alignment overflow")?;
    ensure!(
        u32::try_from(aligned).is_ok(),
        "segmented SoA stride: aligned={aligned} exceeds u32::MAX"
    );
    Ok(aligned)
}

/// Compute directed-rounding upward Structure-of-Arrays `[num_segments, v_stride]` segment error
/// L2 norms `out[s * v_stride + v] >= ||w_{v,s}^BF16 - w_{v,s}^P0||_2`.
///
/// By Cauchy-Schwarz across segments:
/// `sum_{s=0}^{S-1} ||e_{v,s}||_2 * ||h_s||_2 <= ||e_v||_2 * ||h||_2`
/// giving a strictly tighter sound upper bound whenever hidden activations exhibit channel outliers
/// (paired with `extra_logit_ulp_upper >= sound_fp32_dot_ulp_upper(...)` for greedy argmax).
///
/// # Errors
/// Fails closed if `num_segments` is outside `1..=16`, `hidden` is not divisible by
/// `num_segments * 16`, or `matrix`/`bf16_bits` dimensions mismatch.
pub fn compute_voronoi_segmented_err_l2_upper_soa(
    bf16_bits: &[u16],
    matrix: &VoronoiProgressiveBf16Matrix,
    num_segments: usize,
) -> Result<(usize, Vec<f32>)> {
    ensure!(
        (1..=LMHEAD_MAX_SEGMENTS as usize).contains(&num_segments),
        "segmented row err: num_segments={num_segments} must be in 1..={LMHEAD_MAX_SEGMENTS}"
    );
    let (vocab_u32, hidden_u32) = validate_voronoi_matrix_structure(matrix)?;
    let vocab = vocab_u32 as usize;
    let hidden = hidden_u32 as usize;
    let groups_per_row = hidden / NVFP4_GROUP_SIZE;
    ensure!(
        groups_per_row.is_multiple_of(num_segments),
        "segmented row err: hidden={hidden} ({groups_per_row} NVFP4 groups) must be divisible by num_segments={num_segments}"
    );
    let expected_elems = vocab
        .checked_mul(hidden)
        .context("segmented row err: vocab * hidden overflow")?;
    ensure!(
        bf16_bits.len() == expected_elems,
        "segmented row err: bf16_bits len {} != expected {}",
        bf16_bits.len(),
        expected_elems
    );

    let v_stride = align_segmented_soa_stride(vocab)?;
    let total_soa = num_segments
        .checked_mul(v_stride)
        .context("segmented row err: num_segments * v_stride overflow")?;
    let mut out = vec![0.0_f32; total_soa];
    let groups_per_seg = groups_per_row / num_segments;
    let packed_row_stride = hidden / 2;
    let scale2_f32 = matrix.scale2;
    let scale2_d = f64::from(scale2_f32);
    let scale2_ok = scale2_f32.is_finite() && scale2_f32 >= 0.0;

    for r in 0..vocab {
        let row_bits = &bf16_bits[r * hidden..(r + 1) * hidden];
        let row_packed = &matrix.w_packed[r * packed_row_stride..(r + 1) * packed_row_stride];
        let row_scales = &matrix.block_scales[r * groups_per_row..(r + 1) * groups_per_row];

        for s in 0..num_segments {
            let mut sum_sq_up = 0.0_f64;
            let mut overflow_or_nonfinite = !scale2_ok;
            let g_start = s * groups_per_seg;
            let g_end = g_start + groups_per_seg;

            'seg_loop: for g in g_start..g_end {
                if overflow_or_nonfinite {
                    break 'seg_loop;
                }
                let sb_f32 = ue4m3_to_f32(row_scales[g]);
                let sb_d = f64::from(sb_f32);
                let Ok(eff_lo) = mul_down(sb_d, scale2_d) else {
                    overflow_or_nonfinite = true;
                    break 'seg_loop;
                };
                let Ok(eff_hi) = mul_up(sb_d, scale2_d) else {
                    overflow_or_nonfinite = true;
                    break 'seg_loop;
                };
                let scale_f32 = sb_f32 * scale2_f32;
                if !scale_f32.is_finite() {
                    overflow_or_nonfinite = true;
                    break 'seg_loop;
                }

                let g_packed = &row_packed[g * 8..(g + 1) * 8];
                let g_bits = &row_bits[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];

                for (j, &packed_byte) in g_packed.iter().enumerate() {
                    let nibs = [packed_byte & 0x0F, (packed_byte >> 4) & 0x0F];
                    for (slot, &nib) in nibs.iter().enumerate() {
                        let w_exact = bf16_bits_to_f32(g_bits[2 * j + slot]);
                        if !w_exact.is_finite() {
                            overflow_or_nonfinite = true;
                            break 'seg_loop;
                        }
                        let q_f32 = e2m1_to_f32(nib);
                        let w_p0_f32 = q_f32 * scale_f32;
                        if !w_p0_f32.is_finite() {
                            overflow_or_nonfinite = true;
                            break 'seg_loop;
                        }
                        let q_d = f64::from(q_f32);
                        let (p_lo, p_hi) = if q_d >= 0.0 {
                            match (mul_down(q_d, eff_lo), mul_up(q_d, eff_hi)) {
                                (Ok(lo), Ok(hi)) => (lo, hi),
                                _ => {
                                    overflow_or_nonfinite = true;
                                    break 'seg_loop;
                                }
                            }
                        } else {
                            match (mul_down(q_d, eff_hi), mul_up(q_d, eff_lo)) {
                                (Ok(lo), Ok(hi)) => (lo, hi),
                                _ => {
                                    overflow_or_nonfinite = true;
                                    break 'seg_loop;
                                }
                            }
                        };
                        let w_exact_d = f64::from(w_exact);
                        let (Ok(d_f32), Ok(d_lo), Ok(d_hi)) = (
                            abs_diff_up(w_exact_d, f64::from(w_p0_f32)),
                            abs_diff_up(w_exact_d, p_lo),
                            abs_diff_up(w_exact_d, p_hi),
                        ) else {
                            overflow_or_nonfinite = true;
                            break 'seg_loop;
                        };
                        let d_up = d_f32.max(d_lo).max(d_hi);
                        let Ok(sq_up) = mul_up(d_up, d_up) else {
                            overflow_or_nonfinite = true;
                            break 'seg_loop;
                        };
                        let Ok(next_sum) = add_up(sum_sq_up, sq_up) else {
                            overflow_or_nonfinite = true;
                            break 'seg_loop;
                        };
                        sum_sq_up = next_sum;
                    }
                }
            }

            let bound = if overflow_or_nonfinite {
                f32::INFINITY
            } else {
                match sqrt_up(sum_sq_up) {
                    Ok(root_up) => f64_to_f32_ru(root_up),
                    Err(_) => f32::INFINITY,
                }
            };
            out[s * v_stride + r] = bound;
        }
    }

    Ok((v_stride, out))
}

/// Compute directed-rounding upward per-segment L2 norms `out[s] >= ||h_s||_2` on a BF16 vector.
///
/// # Errors
/// Fails closed if `num_segments` is outside `1..=16`, `bf16_bits.is_empty()`, or `bf16_bits.len()`
/// is not divisible by `num_segments`.
pub fn compute_bf16_vec_segmented_l2_norm_upper(
    bf16_bits: &[u16],
    num_segments: usize,
) -> Result<Vec<f32>> {
    ensure!(
        (1..=LMHEAD_MAX_SEGMENTS as usize).contains(&num_segments),
        "segmented hidden norm: num_segments={num_segments} must be in 1..={LMHEAD_MAX_SEGMENTS}"
    );
    ensure!(
        !bf16_bits.is_empty() && bf16_bits.len().is_multiple_of(num_segments),
        "segmented hidden norm: len={} must be non-zero and divisible by num_segments={num_segments}",
        bf16_bits.len()
    );
    let seg_len = bf16_bits.len() / num_segments;
    let mut out = Vec::with_capacity(num_segments);
    for s in 0..num_segments {
        out.push(compute_bf16_vec_l2_norm_upper(
            &bf16_bits[s * seg_len..(s + 1) * seg_len],
        ));
    }
    Ok(out)
}

/// Exact directed-rounding upward segmented Cauchy-Schwarz dot-product error bound:
/// `sum_up_{s=0}^{S-1} mul_up(seg_err_l2[s], h_seg_l2[s])`.
///
/// Returns `f32::INFINITY` (fail-closed) on any non-finite or negative norm or FP64 overflow.
///
/// # Errors
/// Fails closed if slices are empty, length-mismatched, or exceed [`LMHEAD_MAX_SEGMENTS`].
pub fn segmented_cauchy_schwarz_bound_upper(seg_err_l2: &[f32], h_seg_l2: &[f32]) -> Result<f32> {
    ensure!(
        !seg_err_l2.is_empty()
            && seg_err_l2.len() == h_seg_l2.len()
            && seg_err_l2.len() <= LMHEAD_MAX_SEGMENTS as usize,
        "segmented Cauchy-Schwarz: invalid segment slice lengths ({}, {})",
        seg_err_l2.len(),
        h_seg_l2.len()
    );
    let mut total_up = 0.0_f64;
    for (&e, &h) in seg_err_l2.iter().zip(h_seg_l2.iter()) {
        if !e.is_finite() || e < 0.0 || !h.is_finite() || h < 0.0 {
            return Ok(f32::INFINITY);
        }
        let Ok(prod_up) = mul_up(f64::from(e), f64::from(h)) else {
            return Ok(f32::INFINITY);
        };
        let Ok(next_up) = add_up(total_up, prod_up) else {
            return Ok(f32::INFINITY);
        };
        total_up = next_up;
    }
    Ok(f64_to_f32_ru(total_up))
}

// ── Pure Witness Counter Classification & Outcome Types ─────────────────────

/// Pure classification of the raw `u32` counter written by `lmhead_collect_witness_set_fp32`.
///
/// Kept pure and `const` so formal verification harnesses (Z3 / Kani) can couple directly to
/// the exact decision boundary between certified zero-witness, selective refinement, and
/// fail-closed fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WitnessCountState {
    /// Zero rivals can overtake `top_token` under sound outward-rounded bounds (`raw_count == 0`).
    CertifiedZeroWitnesses,
    /// `1 <= count <= max_witnesses` rivals require exact BF16 Plane-1 refinement.
    RefineWitnesses {
        /// Number of witness rivals collected (`1..=max_witnesses`).
        count: u32,
    },
    /// Buffer overflow (`raw_count > max_witnesses`) or bit-31 numerical/precondition anomaly.
    FailClosedOverflow {
        /// Raw `u32` counter read back from the device.
        raw_count: u32,
        /// `true` iff bit 31 ([`WITNESS_FAIL_CLOSED_BIT`]) was set.
        anomaly_flag: bool,
    },
}

/// Pure fail-closed classifier for the witness counter produced by
/// `lmhead_collect_witness_set_fp32`.
///
/// Decision rules (checked in strict priority order):
/// 1. `(raw_count & WITNESS_FAIL_CLOSED_BIT) != 0` => `FailClosedOverflow { raw_count, anomaly_flag: true }`
/// 2. `raw_count > max_witnesses` => `FailClosedOverflow { raw_count, anomaly_flag: false }`
/// 3. `raw_count == 0` => `CertifiedZeroWitnesses`
/// 4. Otherwise (`1 <= raw_count <= max_witnesses`) => `RefineWitnesses { count: raw_count }`
#[must_use]
pub const fn classify_witness_count(raw_count: u32, max_witnesses: u32) -> WitnessCountState {
    if (raw_count & WITNESS_FAIL_CLOSED_BIT) != 0 {
        return WitnessCountState::FailClosedOverflow {
            raw_count,
            anomaly_flag: true,
        };
    }
    if raw_count > max_witnesses {
        return WitnessCountState::FailClosedOverflow {
            raw_count,
            anomaly_flag: false,
        };
    }
    if raw_count == 0 {
        WitnessCountState::CertifiedZeroWitnesses
    } else {
        WitnessCountState::RefineWitnesses { count: raw_count }
    }
}

/// Result of [`VoronoiLmHeadRefiner::certify_and_refine_logits_fp32`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VoronoiWitnessOutcome {
    /// `raw_count == 0`: `top_token` is mathematically certified to be the exact BF16 argmax
    /// with zero Plane-1 rows decoded.
    CertifiedExactTop {
        /// Certified exact winning token ID.
        top_token: u32,
        /// Plane-0 logit value of `top_token`.
        top_logit: f32,
    },
    /// `1 <= raw_count <= max_witnesses`: `[top_token] ∪ W` was decoded via exact BF16 Plane-1
    /// GEMV and patched in-place into the FP32 logits buffer.
    RefinedExact {
        /// Total rows decoded and patched (`|W| + 1`, covering `[top_token] ∪ W`).
        refined_count: u32,
        /// Exact winning token ID after Plane-1 BF16 refinement (lowest-index tie-break).
        exact_top_token: u32,
        /// Exact FP32 logit of `exact_top_token`.
        exact_top_logit: f32,
    },
    /// Witness count exceeded `max_witnesses` or bit-31 / numerical anomaly occurred.
    /// The caller MUST fall back to an exact BF16 path.
    FailClosedOverflow {
        /// Raw `u32` counter observed (with bit 31 set on anomaly).
        raw_count: u32,
        /// `true` iff a numerical, precondition, or bitstream anomaly triggered fail-closed.
        anomaly_flag: bool,
    },
}

// ── Sound Directed-Rounding Bound Helpers ───────────────────────────────────

/// Convert a non-negative `f64` upward to `f32` (`result >= x`).
///
/// Negative or non-finite values map to `+Inf` (fail-closed) except exact `0.0` / `-0.0` -> `0.0`.
#[must_use]
pub fn f64_to_f32_ru(x: f64) -> f32 {
    if !x.is_finite() || !(0.0..=f64::from(f32::MAX)).contains(&x) {
        return f32::INFINITY;
    }
    if x == 0.0 {
        return 0.0;
    }
    let f = x as f32;
    if f64::from(f) < x { f.next_up() } else { f }
}

/// Convert a non-negative `f64` upward to IEEE-754 binary16 (`__half`) bit patterns.
///
/// Guarantees `f64::from(f16::from_bits(res).to_f32()) >= x` for every finite `0.0 <= x <= 65504.0`.
/// Any negative, non-finite, or `> 65504.0` value maps to `0x7C00` (`+Inf`), causing
/// `lmhead_collect_witness_set_fp32` to set [`WITNESS_FAIL_CLOSED_BIT`] and fail closed.
#[must_use]
pub fn f64_nonneg_to_f16_bits_ru(x: f64) -> u16 {
    if !x.is_finite() || !(0.0..=F16_MAX_FINITE_F64).contains(&x) {
        return F16_POS_INF_BITS;
    }
    if x == 0.0 {
        return 0x0000;
    }
    let mut bits = f16::from_f64(x).to_bits();
    if f64::from(f16::from_bits(bits).to_f32()) < x {
        bits = bits.saturating_add(1);
    }
    bits
}

/// Compute directed-rounding upward per-row L2 error bounds `row_err_l2[v] >= ||w_v^BF16 - w_v^NVFP4||_2`
/// between exact BF16 weights and a [`VoronoiProgressiveBf16Matrix`]'s Plane-0 NVFP4 weights.
///
/// The bound conservatively envelopes BOTH GPU FP32 Plane-0 dequantization (`w4a16_gemv_logits`:
/// `e2m1 * (ue4m3 * scale2)` in `f32`) AND exact real-arithmetic Plane-0 dequantization, using
/// binary64 outward-rounded interval arithmetic (`atlas_quant::weight_cert`) followed by upward
/// rounding to `f32`. Any row containing a non-finite weight receives `+Inf` (fail-closed).
///
/// # Errors
/// Returns an error if matrix dimensions or `bf16_bits` length do not match.
pub fn compute_voronoi_row_err_l2_upper(
    bf16_bits: &[u16],
    matrix: &VoronoiProgressiveBf16Matrix,
) -> Result<Vec<f32>> {
    validate_voronoi_matrix_structure(matrix)?;
    let total = matrix
        .rows
        .checked_mul(matrix.cols)
        .context("voronoi row error norm: rows * cols overflow")?;
    ensure!(
        bf16_bits.len() == total,
        "voronoi row error norm: bf16_bits len {} != expected {}",
        bf16_bits.len(),
        total
    );

    let rows = matrix.rows;
    let cols = matrix.cols;
    let half_k = cols / 2;
    let groups_per_row = cols / NVFP4_GROUP_SIZE;
    let s2_f32 = matrix.scale2;
    let s2_d = f64::from(s2_f32);

    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row_bits = &bf16_bits[r * cols..(r + 1) * cols];
        let row_packed = &matrix.w_packed[r * half_k..(r + 1) * half_k];
        let row_scales = &matrix.block_scales[r * groups_per_row..(r + 1) * groups_per_row];

        let mut sum_sq_up = 0.0_f64;
        let mut overflow_or_nonfinite = false;

        'row_loop: for (g, &sb) in row_scales.iter().enumerate() {
            let sb_f32 = ue4m3_to_f32(sb);
            let sb_d = f64::from(sb_f32);
            let scale_f32 = sb_f32 * s2_f32;
            let (Ok(eff_lo), Ok(eff_hi)) = (mul_down(sb_d, s2_d), mul_up(sb_d, s2_d)) else {
                overflow_or_nonfinite = true;
                break 'row_loop;
            };
            if !scale_f32.is_finite() {
                overflow_or_nonfinite = true;
                break 'row_loop;
            }

            let g_packed = &row_packed[g * 8..(g + 1) * 8];
            let g_bits = &row_bits[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];

            for (j, &packed_byte) in g_packed.iter().enumerate() {
                let nibs = [packed_byte & 0x0F, (packed_byte >> 4) & 0x0F];
                for (slot, &nib) in nibs.iter().enumerate() {
                    let w_exact = bf16_bits_to_f32(g_bits[2 * j + slot]);
                    if !w_exact.is_finite() {
                        overflow_or_nonfinite = true;
                        break 'row_loop;
                    }
                    let q_f32 = e2m1_to_f32(nib);
                    let w_p0_f32 = q_f32 * scale_f32;
                    if !w_p0_f32.is_finite() {
                        overflow_or_nonfinite = true;
                        break 'row_loop;
                    }

                    let q_d = f64::from(q_f32);
                    let (p_lo, p_hi) = if q_d >= 0.0 {
                        match (mul_down(q_d, eff_lo), mul_up(q_d, eff_hi)) {
                            (Ok(lo), Ok(hi)) => (lo, hi),
                            _ => {
                                overflow_or_nonfinite = true;
                                break 'row_loop;
                            }
                        }
                    } else {
                        match (mul_down(q_d, eff_hi), mul_up(q_d, eff_lo)) {
                            (Ok(lo), Ok(hi)) => (lo, hi),
                            _ => {
                                overflow_or_nonfinite = true;
                                break 'row_loop;
                            }
                        }
                    };

                    let w_exact_d = f64::from(w_exact);
                    let (Ok(d_f32), Ok(d_lo), Ok(d_hi)) = (
                        abs_diff_up(w_exact_d, f64::from(w_p0_f32)),
                        abs_diff_up(w_exact_d, p_lo),
                        abs_diff_up(w_exact_d, p_hi),
                    ) else {
                        overflow_or_nonfinite = true;
                        break 'row_loop;
                    };
                    let d_up = d_f32.max(d_lo).max(d_hi);
                    let Ok(sq_up) = mul_up(d_up, d_up) else {
                        overflow_or_nonfinite = true;
                        break 'row_loop;
                    };
                    let Ok(next_sum) = add_up(sum_sq_up, sq_up) else {
                        overflow_or_nonfinite = true;
                        break 'row_loop;
                    };
                    sum_sq_up = next_sum;
                }
            }
        }

        let bound = if overflow_or_nonfinite {
            f32::INFINITY
        } else {
            match sqrt_up(sum_sq_up) {
                Ok(root_up) => f64_to_f32_ru(root_up),
                Err(_) => f32::INFINITY,
            }
        };
        out.push(bound);
    }

    Ok(out)
}

/// Compute directed-rounding upward per-row L2 norms `row_norm_l2[v] >= ||w_v^BF16||_2`.
///
/// Any row containing a non-finite BF16 pattern receives `+Inf` (fail-closed).
///
/// # Errors
/// Returns an error if `vocab == 0`, `hidden == 0`, `vocab * hidden` overflows, or
/// `bf16_bits.len() != vocab * hidden`.
pub fn compute_bf16_row_norm_l2_upper(
    bf16_bits: &[u16],
    vocab: usize,
    hidden: usize,
) -> Result<Vec<f32>> {
    ensure!(vocab > 0 && hidden > 0, "vocab and hidden must be > 0");
    let total = vocab
        .checked_mul(hidden)
        .context("bf16 row norm: vocab * hidden overflow")?;
    ensure!(
        bf16_bits.len() == total,
        "bf16 row norm: bf16_bits len {} != expected {}",
        bf16_bits.len(),
        total
    );

    let mut out = Vec::with_capacity(vocab);
    for r in 0..vocab {
        out.push(compute_bf16_vec_l2_norm_upper(
            &bf16_bits[r * hidden..(r + 1) * hidden],
        ));
    }
    Ok(out)
}

/// Compute a sound directed-rounding upper bound `>= ||h||_2` on a BF16 vector.
///
/// Returns `+Inf` if any element is non-finite or the squared norm overflows `f64`.
#[must_use]
pub fn compute_bf16_vec_l2_norm_upper(bf16_bits: &[u16]) -> f32 {
    let mut sum_sq_up = 0.0_f64;
    for &bits in bf16_bits {
        let v = bf16_bits_to_f32(bits);
        if !v.is_finite() {
            return f32::INFINITY;
        }
        let vd = f64::from(v);
        let Ok(sq_up) = mul_up(vd, vd) else {
            return f32::INFINITY;
        };
        let Ok(next_sum) = add_up(sum_sq_up, sq_up) else {
            return f32::INFINITY;
        };
        sum_sq_up = next_sum;
    }
    match sqrt_up(sum_sq_up) {
        Ok(root_up) => f64_to_f32_ru(root_up),
        Err(_) => f32::INFINITY,
    }
}

/// Compute a sound directed-rounding upper bound `>= ||h||_2` directly from little-endian BF16 bytes.
///
/// # Errors
/// Returns an error if `raw_le_bytes.len()` is not an even byte count.
pub fn compute_bf16_bytes_l2_norm_upper(raw_le_bytes: &[u8]) -> Result<f32> {
    ensure!(
        raw_le_bytes.len().is_multiple_of(size_of::<u16>()),
        "BF16 byte slice length {} must be even",
        raw_le_bytes.len()
    );
    let mut sum_sq_up = 0.0_f64;
    for pair in raw_le_bytes.chunks_exact(size_of::<u16>()) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        let v = bf16_bits_to_f32(bits);
        if !v.is_finite() {
            return Ok(f32::INFINITY);
        }
        let vd = f64::from(v);
        let Ok(sq_up) = mul_up(vd, vd) else {
            return Ok(f32::INFINITY);
        };
        let Ok(next_sum) = add_up(sum_sq_up, sq_up) else {
            return Ok(f32::INFINITY);
        };
        sum_sq_up = next_sum;
    }
    Ok(match sqrt_up(sum_sq_up) {
        Ok(root_up) => f64_to_f32_ru(root_up),
        Err(_) => f32::INFINITY,
    })
}

/// Sound Higham FP32 dot-product rounding discrepancy upper bound between `fl(w_v · h)` and
/// `fl(w_hat_v · h)` across arbitrary summation orders (e.g., warp-tree vs sequential):
///
/// `extra_ulp >= gamma_K * (2 * max_row_norm_l2 + max_row_err_l2) * ||h||_2`,
/// where `gamma_K = K * u / (1 - K * u)` and `u = 2^-24`.
///
/// Returns `+Inf` (fail-closed) if any input is negative, non-finite, or `K * u >= 0.5`.
#[must_use]
pub fn sound_fp32_dot_ulp_upper(
    hidden: u32,
    max_row_norm_l2: f32,
    max_row_err_l2: f32,
    hidden_norm_l2_upper: f32,
) -> f32 {
    if !max_row_norm_l2.is_finite()
        || max_row_norm_l2 < 0.0
        || !max_row_err_l2.is_finite()
        || max_row_err_l2 < 0.0
        || !hidden_norm_l2_upper.is_finite()
        || hidden_norm_l2_upper < 0.0
    {
        return f32::INFINITY;
    }
    if hidden == 0
        || hidden_norm_l2_upper == 0.0
        || (max_row_norm_l2 == 0.0 && max_row_err_l2 == 0.0)
    {
        return 0.0;
    }

    let k_d = f64::from(hidden);
    let Ok(ku_up) = mul_up(k_d, FP32_UNIT_ROUNDOFF) else {
        return f32::INFINITY;
    };
    if ku_up >= 0.5 {
        return f32::INFINITY;
    }
    let Ok(denom_dn) = sub_down(1.0, ku_up) else {
        return f32::INFINITY;
    };
    if denom_dn <= 0.0 {
        return f32::INFINITY;
    }
    let Ok(gamma_up) = div_up(ku_up, denom_dn) else {
        return f32::INFINITY;
    };
    let Ok(two_norm_up) = mul_up(2.0, f64::from(max_row_norm_l2)) else {
        return f32::INFINITY;
    };
    let Ok(combined_norm_up) = add_up(two_norm_up, f64::from(max_row_err_l2)) else {
        return f32::INFINITY;
    };
    let Ok(prod1) = mul_up(gamma_up, combined_norm_up) else {
        return f32::INFINITY;
    };
    let Ok(ulp_up) = mul_up(prod1, f64::from(hidden_norm_l2_upper)) else {
        return f32::INFINITY;
    };
    f64_to_f32_ru(ulp_up)
}

/// Compute a conservative upper bound on `max_v ||w_v^BF16||_2` from Plane-0 NVFP4 weights and
/// `row_err_l2` using the triangle inequality `||w_v||_2 <= ||w_hat_v||_2 + ||e_v||_2`.
fn compute_max_row_norm_from_plane0_and_err(
    matrix: &VoronoiProgressiveBf16Matrix,
    row_err_l2: &[f32],
) -> f32 {
    let rows = matrix.rows;
    let cols = matrix.cols;
    let half_k = cols / 2;
    let groups_per_row = cols / NVFP4_GROUP_SIZE;
    let s2_d = f64::from(matrix.scale2);

    let mut max_norm = 0.0_f32;
    for r in 0..rows {
        let err = row_err_l2[r];
        if !err.is_finite() {
            return f32::INFINITY;
        }
        let row_packed = &matrix.w_packed[r * half_k..(r + 1) * half_k];
        let row_scales = &matrix.block_scales[r * groups_per_row..(r + 1) * groups_per_row];

        let mut sum_sq_up = 0.0_f64;
        for (g, &sb) in row_scales.iter().enumerate() {
            let sb_d = f64::from(ue4m3_to_f32(sb));
            let Ok(eff_hi) = mul_up(sb_d, s2_d) else {
                return f32::INFINITY;
            };
            let g_packed = &row_packed[g * 8..(g + 1) * 8];
            for &packed_byte in g_packed {
                for nib in [packed_byte & 0x0F, (packed_byte >> 4) & 0x0F] {
                    let q_abs = f64::from(e2m1_to_f32(nib).abs());
                    let Ok(val_hi) = mul_up(q_abs, eff_hi) else {
                        return f32::INFINITY;
                    };
                    let Ok(sq_up) = mul_up(val_hi, val_hi) else {
                        return f32::INFINITY;
                    };
                    let Ok(next_sum) = add_up(sum_sq_up, sq_up) else {
                        return f32::INFINITY;
                    };
                    sum_sq_up = next_sum;
                }
            }
        }
        let Ok(p0_norm) = sqrt_up(sum_sq_up) else {
            return f32::INFINITY;
        };
        let Ok(total_norm) = add_up(p0_norm, f64::from(err)) else {
            return f32::INFINITY;
        };
        let total_f32 = f64_to_f32_ru(total_norm);
        if !total_f32.is_finite() {
            return f32::INFINITY;
        }
        if total_f32 > max_norm {
            max_norm = total_f32;
        }
    }
    max_norm
}

// ── Matrix Validation ───────────────────────────────────────────────────────

fn validate_voronoi_dims(vocab: usize, hidden: usize) -> Result<(u32, u32)> {
    ensure!(
        vocab >= 1 && hidden >= NVFP4_GROUP_SIZE && hidden.is_multiple_of(NVFP4_GROUP_SIZE),
        "voronoi_lm_head requires vocab >= 1, hidden >= {NVFP4_GROUP_SIZE}, and hidden % {NVFP4_GROUP_SIZE} == 0, got [{vocab}, {hidden}]"
    );
    let _ = vocab
        .checked_mul(hidden)
        .context("voronoi_lm_head: vocab * hidden overflows usize")?;
    let vocab_u32 = u32::try_from(vocab).context("voronoi_lm_head: vocab exceeds u32::MAX")?;
    ensure!(
        vocab_u32 < WITNESS_FAIL_CLOSED_BIT,
        "voronoi_lm_head: vocab {vocab_u32} must be < WITNESS_FAIL_CLOSED_BIT (0x{WITNESS_FAIL_CLOSED_BIT:08x})"
    );
    let hidden_u32 = u32::try_from(hidden).context("voronoi_lm_head: hidden exceeds u32::MAX")?;
    Ok((vocab_u32, hidden_u32))
}

fn validate_voronoi_matrix_structure(matrix: &VoronoiProgressiveBf16Matrix) -> Result<(u32, u32)> {
    let (vocab_u32, hidden_u32) = validate_voronoi_dims(matrix.rows, matrix.cols)?;
    let expected_packed = matrix
        .rows
        .checked_mul(matrix.cols / 2)
        .context("voronoi_lm_head: packed_e2m1 byte count overflow")?;
    ensure!(
        matrix.w_packed.len() == expected_packed,
        "voronoi_lm_head: w_packed length {} != expected {expected_packed}",
        matrix.w_packed.len()
    );
    let expected_scales = matrix
        .rows
        .checked_mul(matrix.cols / NVFP4_GROUP_SIZE)
        .context("voronoi_lm_head: block_scales byte count overflow")?;
    ensure!(
        matrix.block_scales.len() == expected_scales,
        "voronoi_lm_head: block_scales length {} != expected {expected_scales}",
        matrix.block_scales.len()
    );
    if let Some((idx, &sb)) = matrix
        .block_scales
        .iter()
        .enumerate()
        .find(|&(_, &sb)| sb >= 0x7F)
    {
        anyhow::bail!(
            "voronoi_lm_head: block_scales[{idx}]=0x{sb:02x} must be a non-negative finite E4M3 byte in 0x00..=0x7E \
             (signed __nv_fp8_e4m3 in w4a16_gemv_logits decodes 0x7F/0xFF as NaN and 0x80..=0xFE as negative)"
        );
    }
    ensure!(
        matrix.scale2.is_finite() && matrix.scale2 >= 0.0,
        "voronoi_lm_head: scale2={} must be finite and non-negative",
        matrix.scale2
    );
    let expected_offsets = matrix
        .rows
        .checked_add(1)
        .context("voronoi_lm_head: row_offsets length overflow")?;
    ensure!(
        matrix.row_offsets.len() == expected_offsets,
        "voronoi_lm_head: row_offsets length {} != expected {expected_offsets}",
        matrix.row_offsets.len()
    );
    ensure!(
        matrix.row_offsets[0] == 0,
        "voronoi_lm_head: row_offsets[0] must be 0, got {}",
        matrix.row_offsets[0]
    );
    ensure!(
        !matrix.plane1_bytes.is_empty(),
        "voronoi_lm_head: plane1_bytes must be non-empty"
    );
    let mut prev = 0_u32;
    for (idx, &off) in matrix.row_offsets.iter().enumerate() {
        ensure!(
            off >= prev,
            "voronoi_lm_head: row_offsets non-monotonic at index {idx}: {off} < {prev}"
        );
        prev = off;
    }
    ensure!(
        (prev as usize) <= matrix.plane1_bytes.len(),
        "voronoi_lm_head: final row_offset {prev} exceeds plane1_bytes len {}",
        matrix.plane1_bytes.len()
    );
    Ok((vocab_u32, hidden_u32))
}

fn encode_nonneg_f32_slice_as_f16_ru_bytes(values: &[f32], label: &str) -> Result<(Vec<u8>, f32)> {
    let bytes_len = values
        .len()
        .checked_mul(size_of::<u16>())
        .with_context(|| format!("voronoi_lm_head: {label} FP16 byte length overflow"))?;
    let mut bytes = Vec::with_capacity(bytes_len);
    let mut max_val = 0.0_f32;
    for (idx, &v) in values.iter().enumerate() {
        ensure!(
            !v.is_nan() && v >= 0.0,
            "voronoi_lm_head: {label}[{idx}]={v} must be non-negative and non-NaN"
        );
        let bits = f64_nonneg_to_f16_bits_ru(f64::from(v));
        bytes.extend_from_slice(&bits.to_le_bytes());
        if !v.is_finite() {
            max_val = f32::INFINITY;
        } else if max_val.is_finite() && v > max_val {
            max_val = v;
        }
    }
    Ok((bytes, max_val))
}

// ── GPU-Resident Voronoi Weight & Fixed Scratch Buffers ─────────────────────

/// GPU-resident two-plane Voronoi Progressive BF16 LM-head weight matrix.
///
/// Holds Plane-0 NVFP4 weights (`packed_e2m1`, `block_scales`, `scale_2`), Plane-1 Voronoi
/// truncated-binary bitstreams (`bitstream`, `row_byte_offsets`), and outward-rounded IEEE-754
/// FP16 (`__half`) per-row error norms (`row_err_l2_dev`, plus optional `row_norm_l2_dev`)
/// matching `kernels/gb10/common/voronoi_lmhead_refine.cu`.
///
/// Matches [`crate::weight_map::tans_lossless::TansBf16GpuWeight`]: rolls back partial GPU
/// allocations on upload error and provides explicit [`Self::free`]. When owned inside
/// [`VoronoiLmHeadRefiner`], `Drop` automatically releases all GPU buffers.
#[derive(Debug, PartialEq)]
pub struct VoronoiLmHeadGpuWeight {
    /// `[vocab_size, hidden_size / 2]` packed NVFP4 `E2M1` nibbles (Plane 0).
    pub packed_e2m1: DevicePtr,
    /// `[vocab_size, hidden_size / 16]` unsigned `UE4M3` block scales (Plane 0).
    pub block_scales: DevicePtr,
    /// Per-tensor FP32 global NVFP4 scale (`weight_scale_2`, Plane 0).
    pub scale_2: f32,
    /// `[vocab_size + 1]` `u32` byte offsets into `bitstream` (Plane 1).
    pub row_byte_offsets: DevicePtr,
    /// Concatenated byte-aligned per-row Voronoi Plane-1 bitstreams.
    pub bitstream: DevicePtr,
    /// `[vocab_size]` outward-rounded IEEE-754 FP16 (`__half`) upper bounds on
    /// `||w_v^BF16 - w_v^NVFP4||_2` matching `lmhead_collect_witness_set_fp32`.
    pub row_err_l2_dev: DevicePtr,
    /// Optional `[vocab_size]` outward-rounded IEEE-754 FP16 (`__half`) upper bounds on
    /// `||w_v^BF16||_2` (`DevicePtr::NULL` when not uploaded).
    pub row_norm_l2_dev: DevicePtr,
    /// Vocabulary size (`N >= 1`).
    pub vocab_size: usize,
    /// Hidden dimension (`K >= 16`, `K % 16 == 0`).
    pub hidden_size: usize,
    /// Unpadded Plane-1 bitstream byte length.
    pub plane1_bytes_len: usize,
    /// Total GPU bytes allocated across all buffers owned by this weight.
    pub total_gpu_bytes: usize,
    /// Upper bound on `max_v ||w_v^BF16||_2` for sound FP32 dot-product ULP bounding.
    pub max_row_norm_l2_upper: f32,
    /// Upper bound on `max_v ||w_v^BF16 - w_v^NVFP4||_2` for sound FP32 dot-product ULP bounding.
    pub max_row_err_l2_upper: f32,
}

impl VoronoiLmHeadGpuWeight {
    /// Validate and upload a host [`VoronoiProgressiveBf16Matrix`] together with per-row L2
    /// error upper bounds `row_err_l2` (`>= ||w_v^BF16 - w_v^NVFP4||_2`).
    ///
    /// Rolls back and frees all already-allocated GPU buffers if any allocation or H2D copy fails.
    ///
    /// # Errors
    /// Fails closed on structural/dimension mismatch, negative/NaN bounds, byte-size overflow,
    /// or GPU allocation/copy failure.
    pub fn from_voronoi_matrix(
        gpu: &dyn GpuBackend,
        matrix: &VoronoiProgressiveBf16Matrix,
        row_err_l2: &[f32],
    ) -> Result<Self> {
        Self::from_voronoi_matrix_with_norms(gpu, matrix, row_err_l2, None)
    }

    /// Validate and upload a host [`VoronoiProgressiveBf16Matrix`] with per-row L2 error upper
    /// bounds `row_err_l2` and optional per-row BF16 weight L2 norm upper bounds `row_norm_l2`
    /// (needed only when certifying with non-zero hidden activation drift `hidden_drift_l2_upper > 0`).
    ///
    /// # Errors
    /// Fails closed on structural/dimension mismatch, negative/NaN bounds, byte-size overflow,
    /// or GPU allocation/copy failure.
    pub fn from_voronoi_matrix_with_norms(
        gpu: &dyn GpuBackend,
        matrix: &VoronoiProgressiveBf16Matrix,
        row_err_l2: &[f32],
        row_norm_l2: Option<&[f32]>,
    ) -> Result<Self> {
        let _ = validate_voronoi_matrix_structure(matrix)?;
        ensure!(
            row_err_l2.len() == matrix.rows,
            "voronoi_lm_head: row_err_l2 len {} != vocab_size {}",
            row_err_l2.len(),
            matrix.rows
        );
        if let Some(norms) = row_norm_l2 {
            ensure!(
                norms.len() == matrix.rows,
                "voronoi_lm_head: row_norm_l2 len {} != vocab_size {}",
                norms.len(),
                matrix.rows
            );
        }

        let (err_f16_bytes, max_row_err_l2_upper) =
            encode_nonneg_f32_slice_as_f16_ru_bytes(row_err_l2, "row_err_l2")?;

        let (norm_f16_bytes, max_row_norm_l2_upper) = match row_norm_l2 {
            Some(norms) => {
                let (bytes, max_norm) =
                    encode_nonneg_f32_slice_as_f16_ru_bytes(norms, "row_norm_l2")?;
                (Some(bytes), max_norm)
            }
            None => (
                None,
                compute_max_row_norm_from_plane0_and_err(matrix, row_err_l2),
            ),
        };

        let offsets_bytes_len = matrix
            .row_offsets
            .len()
            .checked_mul(size_of::<u32>())
            .context("voronoi_lm_head: row_byte_offsets byte length overflow")?;
        let mut offset_bytes = Vec::with_capacity(offsets_bytes_len);
        for &off in &matrix.row_offsets {
            offset_bytes.extend_from_slice(&off.to_le_bytes());
        }

        let padded_bitstream_len = matrix
            .plane1_bytes
            .len()
            .checked_next_multiple_of(BITSTREAM_UPLOAD_ALIGN)
            .context("voronoi_lm_head: padded bitstream length overflow")?;
        let bitstream_upload: Cow<'_, [u8]> = if padded_bitstream_len == matrix.plane1_bytes.len() {
            Cow::Borrowed(&matrix.plane1_bytes)
        } else {
            let mut padded = Vec::with_capacity(padded_bitstream_len);
            padded.extend_from_slice(&matrix.plane1_bytes);
            padded.resize(padded_bitstream_len, 0);
            Cow::Owned(padded)
        };

        let norm_bytes_len = norm_f16_bytes.as_ref().map_or(0, Vec::len);
        let total_gpu_bytes = matrix
            .w_packed
            .len()
            .checked_add(matrix.block_scales.len())
            .and_then(|b| b.checked_add(offsets_bytes_len))
            .and_then(|b| b.checked_add(padded_bitstream_len))
            .and_then(|b| b.checked_add(err_f16_bytes.len()))
            .and_then(|b| b.checked_add(norm_bytes_len))
            .context("voronoi_lm_head: total GPU byte count overflow")?;

        let mut allocated: Vec<DevicePtr> = Vec::with_capacity(6);
        let alloc_copy =
            |allocated: &mut Vec<DevicePtr>, bytes: &[u8], label: &str| -> Result<DevicePtr> {
                let ptr = gpu.alloc(bytes.len()).with_context(|| {
                    format!(
                        "allocating GPU buffer for voronoi_lm_head {label} ({} bytes)",
                        bytes.len()
                    )
                })?;
                ensure!(
                    !ptr.is_null(),
                    "GPU alloc returned NULL for voronoi_lm_head {label} ({} bytes)",
                    bytes.len()
                );
                allocated.push(ptr);
                gpu.copy_h2d(bytes, ptr).with_context(|| {
                    format!("uploading voronoi_lm_head {label} ({} bytes)", bytes.len())
                })?;
                Ok(ptr)
            };

        let uploaded: Result<(
            DevicePtr,
            DevicePtr,
            DevicePtr,
            DevicePtr,
            DevicePtr,
            DevicePtr,
        )> = (|| {
            let packed_e2m1 = alloc_copy(&mut allocated, &matrix.w_packed, "packed_e2m1")?;
            let block_scales = alloc_copy(&mut allocated, &matrix.block_scales, "block_scales")?;
            let row_byte_offsets = alloc_copy(&mut allocated, &offset_bytes, "row_byte_offsets")?;
            let bitstream = alloc_copy(&mut allocated, &bitstream_upload, "bitstream")?;
            let row_err_l2_dev = alloc_copy(&mut allocated, &err_f16_bytes, "row_err_l2_dev")?;
            let row_norm_l2_dev = match norm_f16_bytes.as_deref() {
                Some(bytes) => alloc_copy(&mut allocated, bytes, "row_norm_l2_dev")?,
                None => DevicePtr::NULL,
            };
            Ok((
                packed_e2m1,
                block_scales,
                row_byte_offsets,
                bitstream,
                row_err_l2_dev,
                row_norm_l2_dev,
            ))
        })();

        let (
            packed_e2m1,
            block_scales,
            row_byte_offsets,
            bitstream,
            row_err_l2_dev,
            row_norm_l2_dev,
        ) = match uploaded {
            Ok(ptrs) => ptrs,
            Err(err) => {
                for ptr in allocated.into_iter().rev() {
                    let _ = gpu.free(ptr);
                }
                return Err(err);
            }
        };

        Ok(Self {
            packed_e2m1,
            block_scales,
            scale_2: matrix.scale2,
            row_byte_offsets,
            bitstream,
            row_err_l2_dev,
            row_norm_l2_dev,
            vocab_size: matrix.rows,
            hidden_size: matrix.cols,
            plane1_bytes_len: matrix.plane1_bytes.len(),
            total_gpu_bytes,
            max_row_norm_l2_upper,
            max_row_err_l2_upper,
        })
    }

    /// Encode host row-major `[vocab, hidden]` BF16 bit patterns into a
    /// [`VoronoiProgressiveBf16Matrix`], compute mathematically sound directed-rounding per-row
    /// L2 error and weight norms, and upload all buffers to GPU memory.
    ///
    /// # Errors
    /// Fails closed if dimensions are invalid, `bf16_bits.len() != vocab * hidden`, Voronoi
    /// encoding fails, or GPU upload fails.
    pub fn from_bf16_weights(
        gpu: &dyn GpuBackend,
        bf16_bits: &[u16],
        vocab: usize,
        hidden: usize,
    ) -> Result<Self> {
        let _ = validate_voronoi_dims(vocab, hidden)?;
        let matrix =
            VoronoiProgressiveBf16Matrix::encode_bf16(bf16_bits, vocab, hidden).map_err(|err| {
                anyhow::anyhow!("voronoi_lm_head encoding failed for [{vocab}, {hidden}]: {err}")
            })?;
        let row_err_l2 = compute_voronoi_row_err_l2_upper(bf16_bits, &matrix)?;
        let row_norm_l2 = compute_bf16_row_norm_l2_upper(bf16_bits, vocab, hidden)?;
        Self::from_voronoi_matrix_with_norms(gpu, &matrix, &row_err_l2, Some(&row_norm_l2))
    }

    /// Download a device-resident row-major `[vocab, hidden]` BF16 LM-head weight, encode it into
    /// two-plane Voronoi Progressive BF16 with sound per-row error norms, and upload to GPU.
    ///
    /// The caller retains ownership of `src_bf16` and may free it after this call succeeds.
    ///
    /// # Errors
    /// Fails closed if `src_bf16` is NULL, dimensions are invalid, D2H copy fails, encoding fails,
    /// or GPU upload fails.
    pub fn from_bf16_device(
        gpu: &dyn GpuBackend,
        src_bf16: DevicePtr,
        vocab: usize,
        hidden: usize,
    ) -> Result<Self> {
        ensure!(
            !src_bf16.is_null(),
            "voronoi_lm_head source BF16 device pointer is NULL for [{vocab}, {hidden}]"
        );
        let _ = validate_voronoi_dims(vocab, hidden)?;
        let raw_bytes_len = vocab
            .checked_mul(hidden)
            .and_then(|elems| elems.checked_mul(size_of::<u16>()))
            .context("voronoi_lm_head: source BF16 byte count overflow")?;
        let mut raw_bytes = vec![0_u8; raw_bytes_len];
        gpu.copy_d2h(src_bf16, &mut raw_bytes).with_context(|| {
            format!("downloading BF16 lm_head [{vocab}, {hidden}] ({raw_bytes_len} bytes)")
        })?;
        let bf16_bits: Vec<u16> = raw_bytes
            .chunks_exact(size_of::<u16>())
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        drop(raw_bytes);
        Self::from_bf16_weights(gpu, &bf16_bits, vocab, hidden)
    }

    /// Borrow a zero-copy [`QuantizedWeight`] view of Plane-0 NVFP4 weights for `w4a16_gemv_logits`.
    ///
    /// Using this view guarantees Plane-0 logits are mathematically coupled to `row_err_l2_dev`.
    #[must_use]
    pub fn plane0_quantized_weight(&self) -> QuantizedWeight {
        QuantizedWeight {
            weight: self.packed_e2m1,
            weight_scale: self.block_scales,
            weight_scale_2: self.scale_2,
            input_scale: DevicePtr::NULL,
        }
    }

    /// Validate all device pointers, dimensions, and `scale_2` before launching any CUDA kernel.
    fn validate_device_state(&self) -> Result<(u32, u32)> {
        let (vocab_u32, hidden_u32) = validate_voronoi_dims(self.vocab_size, self.hidden_size)?;
        ensure!(
            !self.packed_e2m1.is_null(),
            "voronoi_lm_head packed_e2m1 pointer is NULL"
        );
        ensure!(
            !self.block_scales.is_null(),
            "voronoi_lm_head block_scales pointer is NULL"
        );
        ensure!(
            self.scale_2.is_finite() && self.scale_2 >= 0.0,
            "voronoi_lm_head scale_2={} must be finite and non-negative",
            self.scale_2
        );
        ensure!(
            !self.row_byte_offsets.is_null(),
            "voronoi_lm_head row_byte_offsets pointer is NULL"
        );
        ensure!(
            !self.bitstream.is_null(),
            "voronoi_lm_head bitstream pointer is NULL"
        );
        ensure!(
            !self.row_err_l2_dev.is_null(),
            "voronoi_lm_head row_err_l2_dev pointer is NULL"
        );
        Ok((vocab_u32, hidden_u32))
    }

    /// Free all GPU buffers owned by this weight, returning the first error encountered.
    ///
    /// # Errors
    /// Returns the first error reported by `gpu.free`.
    pub fn free(mut self, gpu: &dyn GpuBackend) -> Result<()> {
        self.free_in_place(gpu)
    }

    /// Free all non-null GPU pointers in place and reset them to `DevicePtr::NULL` so double-free
    /// is impossible.
    fn free_in_place(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        let ptrs = [
            std::mem::replace(&mut self.row_norm_l2_dev, DevicePtr::NULL),
            std::mem::replace(&mut self.row_err_l2_dev, DevicePtr::NULL),
            std::mem::replace(&mut self.bitstream, DevicePtr::NULL),
            std::mem::replace(&mut self.row_byte_offsets, DevicePtr::NULL),
            std::mem::replace(&mut self.block_scales, DevicePtr::NULL),
            std::mem::replace(&mut self.packed_e2m1, DevicePtr::NULL),
        ];
        let mut first_err: Option<anyhow::Error> = None;
        for ptr in ptrs {
            if !ptr.is_null()
                && let Err(err) = gpu.free(ptr)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Reusable fixed GPU scratch buffers for Voronoi witness certification & selective refinement.
///
/// Allocated once per [`VoronoiLmHeadRefiner`] — zero per-token GPU or host allocations.
#[derive(Debug)]
pub struct VoronoiLmHeadScratch {
    /// `[max_witnesses + 1]` `u32` device buffer: slots `0..raw_count` hold collected witness IDs,
    /// and slot `raw_count` receives `top_token` so `[top_token] ∪ W` refines in one kernel launch.
    pub witness_ids: DevicePtr,
    /// `[1]` `u32` device atomic witness counter (also reused for `argmax_fp32` before zeroing).
    pub witness_count: DevicePtr,
    /// `[max_witnesses + 1]` `f32` device buffer receiving exact BF16 dot products.
    pub refined_logits: DevicePtr,
    /// Maximum witness rivals admitted before failing closed.
    pub max_witnesses: u32,
    /// Pre-allocated host byte staging for reading back `witness_ids[0..=max_witnesses]`.
    host_witness_ids: Vec<u8>,
    /// Pre-allocated host byte staging for reading back `refined_logits[0..=max_witnesses]`.
    host_refined_logits: Vec<u8>,
    /// Pre-allocated host byte staging for reading back `[hidden_size]` BF16 activation bytes.
    host_hidden_bytes: Vec<u8>,
}

impl VoronoiLmHeadScratch {
    /// Allocate fixed GPU scratch buffers for up to `max_witnesses` witness rivals.
    ///
    /// Rolls back partial allocations if any GPU allocation fails.
    ///
    /// # Errors
    /// Fails closed if `max_witnesses > MAX_ALLOWED_WITNESSES`, byte sizing overflows, or GPU
    /// allocation fails.
    pub fn allocate(gpu: &dyn GpuBackend, max_witnesses: u32) -> Result<Self> {
        Self::allocate_with_hidden_capacity(gpu, max_witnesses, 0)
    }

    /// Allocate fixed GPU scratch buffers plus pre-sized host activation staging for `hidden_size`
    /// BF16 elements (eliminating per-token host allocations).
    ///
    /// # Errors
    /// Fails closed if `max_witnesses > MAX_ALLOWED_WITNESSES`, byte sizing overflows, or GPU
    /// allocation fails.
    pub fn allocate_with_hidden_capacity(
        gpu: &dyn GpuBackend,
        max_witnesses: u32,
        hidden_size: usize,
    ) -> Result<Self> {
        ensure!(
            max_witnesses <= MAX_ALLOWED_WITNESSES,
            "voronoi_lm_head max_witnesses={max_witnesses} exceeds limit {MAX_ALLOWED_WITNESSES}"
        );
        let refine_slots = (max_witnesses as usize)
            .checked_add(1)
            .context("voronoi_lm_head: max_witnesses + 1 overflow")?;
        let ids_bytes = refine_slots
            .checked_mul(size_of::<u32>())
            .context("voronoi_lm_head: witness_ids byte count overflow")?;
        let count_bytes = size_of::<u32>();
        let logits_bytes = refine_slots
            .checked_mul(size_of::<f32>())
            .context("voronoi_lm_head: refined_logits byte count overflow")?;
        let hidden_bytes = hidden_size
            .checked_mul(size_of::<u16>())
            .context("voronoi_lm_head: host hidden byte capacity overflow")?;

        let mut allocated: Vec<DevicePtr> = Vec::with_capacity(3);
        let alloc_buf =
            |allocated: &mut Vec<DevicePtr>, bytes: usize, label: &str| -> Result<DevicePtr> {
                let ptr = gpu.alloc(bytes).with_context(|| {
                    format!("allocating GPU scratch for voronoi_lm_head {label} ({bytes} bytes)")
                })?;
                ensure!(
                    !ptr.is_null(),
                    "GPU alloc returned NULL for voronoi_lm_head {label} ({bytes} bytes)"
                );
                allocated.push(ptr);
                Ok(ptr)
            };

        let result: Result<(DevicePtr, DevicePtr, DevicePtr)> = (|| {
            let witness_ids = alloc_buf(&mut allocated, ids_bytes, "witness_ids")?;
            let witness_count = alloc_buf(&mut allocated, count_bytes, "witness_count")?;
            let refined_logits = alloc_buf(&mut allocated, logits_bytes, "refined_logits")?;
            Ok((witness_ids, witness_count, refined_logits))
        })();

        let (witness_ids, witness_count, refined_logits) = match result {
            Ok(ptrs) => ptrs,
            Err(err) => {
                for ptr in allocated.into_iter().rev() {
                    let _ = gpu.free(ptr);
                }
                return Err(err);
            }
        };

        Ok(Self {
            witness_ids,
            witness_count,
            refined_logits,
            max_witnesses,
            host_witness_ids: vec![0_u8; ids_bytes],
            host_refined_logits: vec![0_u8; logits_bytes],
            host_hidden_bytes: vec![0_u8; hidden_bytes],
        })
    }

    /// Free all GPU scratch buffers, returning the first error encountered.
    ///
    /// # Errors
    /// Returns the first error reported by `gpu.free`.
    pub fn free(mut self, gpu: &dyn GpuBackend) -> Result<()> {
        self.free_in_place(gpu)
    }

    fn free_in_place(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        let ptrs = [
            std::mem::replace(&mut self.refined_logits, DevicePtr::NULL),
            std::mem::replace(&mut self.witness_count, DevicePtr::NULL),
            std::mem::replace(&mut self.witness_ids, DevicePtr::NULL),
        ];
        let mut first_err: Option<anyhow::Error> = None;
        for ptr in ptrs {
            if !ptr.is_null()
                && let Err(err) = gpu.free(ptr)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

// ── Resolved CUDA Kernel Handles & Launch Geometry ──────────────────────────

/// Resolved CUDA kernel handles from module [`VORONOI_LMHEAD_KERNEL_MODULE`].
#[derive(Clone, Copy, Debug)]
pub struct VoronoiLmHeadKernels {
    /// Handle for `lmhead_collect_witness_set_fp32`.
    pub collect_witness: KernelHandle,
    /// Handle for `voronoi_bf16_dequant_rows`.
    pub dequant_rows: KernelHandle,
    /// Handle for `voronoi_bf16_decode_rows_gemv_fp32`.
    pub decode_rows_gemv_fp32: KernelHandle,
}

impl VoronoiLmHeadKernels {
    /// Resolve all three Voronoi LM-head kernels from `gpu`.
    ///
    /// # Errors
    /// Fails closed if any kernel symbol is missing or resolves to `KernelHandle(0)`.
    pub fn resolve(gpu: &dyn GpuBackend) -> Result<Self> {
        let collect_witness = gpu
            .kernel(VORONOI_LMHEAD_KERNEL_MODULE, LMHEAD_COLLECT_WITNESS_KERNEL)
            .with_context(|| {
                format!("resolving {VORONOI_LMHEAD_KERNEL_MODULE}::{LMHEAD_COLLECT_WITNESS_KERNEL}")
            })?;
        let dequant_rows = gpu
            .kernel(
                VORONOI_LMHEAD_KERNEL_MODULE,
                VORONOI_BF16_DEQUANT_ROWS_KERNEL,
            )
            .with_context(|| {
                format!(
                    "resolving {VORONOI_LMHEAD_KERNEL_MODULE}::{VORONOI_BF16_DEQUANT_ROWS_KERNEL}"
                )
            })?;
        let decode_rows_gemv_fp32 = gpu
            .kernel(
                VORONOI_LMHEAD_KERNEL_MODULE,
                VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL,
            )
            .with_context(|| {
                format!(
                    "resolving {VORONOI_LMHEAD_KERNEL_MODULE}::{VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL}"
                )
            })?;
        let kernels = Self {
            collect_witness,
            dequant_rows,
            decode_rows_gemv_fp32,
        };
        kernels.validate()?;
        Ok(kernels)
    }

    fn validate(self) -> Result<()> {
        ensure!(
            self.collect_witness.0 != 0,
            "{LMHEAD_COLLECT_WITNESS_KERNEL} requires a non-zero KernelHandle"
        );
        ensure!(
            self.dequant_rows.0 != 0,
            "{VORONOI_BF16_DEQUANT_ROWS_KERNEL} requires a non-zero KernelHandle"
        );
        ensure!(
            self.decode_rows_gemv_fp32.0 != 0,
            "{VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL} requires a non-zero KernelHandle"
        );
        Ok(())
    }
}

/// Select recommended `(grid_x, block_x)` for Voronoi row-decode kernels matching
/// `kernels/gb10/common/voronoi_lmhead_refine.cu`:
/// - `num_rows <= 64`: `(num_rows, 32)` (1 warp/CTA for maximum SM fan-out on witness sets)
/// - `num_rows > 64`: `(ceil(num_rows / 4), 128)` (4 warps/CTA for bulk row decode)
#[must_use]
pub const fn voronoi_row_decode_launch_geometry(num_rows: u32) -> (u32, u32) {
    if num_rows <= VORONOI_SMALL_WITNESS_ROW_THRESHOLD {
        (num_rows, VORONOI_WARP_THREADS)
    } else {
        (
            num_rows.div_ceil(VORONOI_BULK_WARPS_PER_CTA),
            VORONOI_BULK_BLOCK_THREADS,
        )
    }
}

// ── Typed Low-Level CUDA Launch Wrappers ────────────────────────────────────

/// Kernel 1: Launch `lmhead_collect_witness_set_fp32`.
///
/// Caller MUST zero-initialize `*out_witness_count = 0` on `stream` before launching.
///
/// Grid: `(ceil(vocab / 1024), 1, 1)`  Block: `(256, 1, 1)`  Shared mem: `0 B`.
///
/// # Errors
/// Fails closed before launch on null kernel handle, invalid dimensions or `top_token`, null
/// required pointers, negative/non-finite scalar bounds, or missing `row_norm_l2_upper` when
/// `hidden_drift_l2_upper > 0.0`.
pub fn launch_lmhead_collect_witness_set_fp32(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    approx_logits: DevicePtr,
    row_err_l2_upper: DevicePtr,
    row_norm_l2_upper: DevicePtr,
    vocab: u32,
    top_token: u32,
    hidden_norm_l2_upper: f32,
    hidden_drift_l2_upper: f32,
    extra_logit_ulp_upper: f32,
    max_witnesses: u32,
    out_witness_ids: DevicePtr,
    out_witness_count: DevicePtr,
    stream: u64,
) -> Result<()> {
    ensure!(
        kernel.0 != 0,
        "{LMHEAD_COLLECT_WITNESS_KERNEL} requires a non-zero kernel handle"
    );
    ensure!(
        vocab > 0,
        "{LMHEAD_COLLECT_WITNESS_KERNEL}: vocab must be > 0"
    );
    ensure!(
        top_token < vocab,
        "{LMHEAD_COLLECT_WITNESS_KERNEL}: top_token={top_token} out of bounds for vocab={vocab}"
    );
    ensure!(
        !approx_logits.is_null(),
        "{LMHEAD_COLLECT_WITNESS_KERNEL}: approx_logits pointer is NULL"
    );
    ensure!(
        !row_err_l2_upper.is_null(),
        "{LMHEAD_COLLECT_WITNESS_KERNEL}: row_err_l2_upper pointer is NULL"
    );
    ensure!(
        !out_witness_count.is_null(),
        "{LMHEAD_COLLECT_WITNESS_KERNEL}: out_witness_count pointer is NULL"
    );
    ensure!(
        max_witnesses == 0 || !out_witness_ids.is_null(),
        "{LMHEAD_COLLECT_WITNESS_KERNEL}: out_witness_ids pointer is NULL for max_witnesses={max_witnesses}"
    );
    ensure!(
        hidden_norm_l2_upper.is_finite() && hidden_norm_l2_upper >= 0.0,
        "{LMHEAD_COLLECT_WITNESS_KERNEL}: hidden_norm_l2_upper={hidden_norm_l2_upper} must be finite and >= 0"
    );
    ensure!(
        hidden_drift_l2_upper.is_finite() && hidden_drift_l2_upper >= 0.0,
        "{LMHEAD_COLLECT_WITNESS_KERNEL}: hidden_drift_l2_upper={hidden_drift_l2_upper} must be finite and >= 0"
    );
    ensure!(
        extra_logit_ulp_upper.is_finite() && extra_logit_ulp_upper >= 0.0,
        "{LMHEAD_COLLECT_WITNESS_KERNEL}: extra_logit_ulp_upper={extra_logit_ulp_upper} must be finite and >= 0"
    );
    if hidden_drift_l2_upper > 0.0 {
        ensure!(
            !row_norm_l2_upper.is_null(),
            "{LMHEAD_COLLECT_WITNESS_KERNEL}: row_norm_l2_upper is required when hidden_drift_l2_upper={hidden_drift_l2_upper} > 0"
        );
    }

    let grid_x = div_ceil(vocab, WITNESS_COLLECT_TOKENS_PER_CTA);
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, 1, 1])
        .block([WITNESS_COLLECT_BLOCK_THREADS, 1, 1])
        .arg_ptr(approx_logits)
        .arg_ptr(row_err_l2_upper)
        .arg_ptr(row_norm_l2_upper)
        .arg_u32(vocab)
        .arg_u32(top_token)
        .arg_f32(hidden_norm_l2_upper)
        .arg_f32(hidden_drift_l2_upper)
        .arg_f32(extra_logit_ulp_upper)
        .arg_u32(max_witnesses)
        .arg_ptr(out_witness_ids)
        .arg_ptr(out_witness_count)
        .launch(stream)
}

/// Kernel 4: Launch `lmhead_compute_hidden_seg_l2_upper_bf16`.
///
/// Computes directed-rounding upward `[num_segments]` `f32` L2 norms of `hidden_bf16` directly on
/// GPU with zero host sync (100% CUDA-graph capturable).
///
/// Grid: `(1, 1, 1)`  Block: `(num_segments * 32, 1, 1)`  Shared mem: `0 B`.
///
/// # Errors
/// Fails closed before launch on null handle, null/misaligned pointers, `hidden == 0`,
/// `num_segments` outside `1..=16`, or `hidden % num_segments != 0`.
pub fn launch_lmhead_compute_hidden_seg_l2_upper_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    hidden_bf16: DevicePtr,
    out_seg_l2_upper: DevicePtr,
    hidden: u32,
    num_segments: u32,
    stream: u64,
) -> Result<()> {
    ensure!(
        kernel.0 != 0,
        "{LMHEAD_COMPUTE_HIDDEN_SEG_L2_KERNEL} requires a non-zero kernel handle"
    );
    ensure!(
        !hidden_bf16.is_null() && hidden_bf16.0.is_multiple_of(2),
        "{LMHEAD_COMPUTE_HIDDEN_SEG_L2_KERNEL}: hidden_bf16 must be non-null and 2-byte aligned"
    );
    ensure!(
        !out_seg_l2_upper.is_null() && out_seg_l2_upper.0.is_multiple_of(4),
        "{LMHEAD_COMPUTE_HIDDEN_SEG_L2_KERNEL}: out_seg_l2_upper must be non-null and 4-byte aligned"
    );
    ensure!(
        (1..=LMHEAD_MAX_SEGMENTS).contains(&num_segments),
        "{LMHEAD_COMPUTE_HIDDEN_SEG_L2_KERNEL}: num_segments={num_segments} must be in 1..={LMHEAD_MAX_SEGMENTS}"
    );
    ensure!(
        hidden > 0 && hidden.is_multiple_of(num_segments),
        "{LMHEAD_COMPUTE_HIDDEN_SEG_L2_KERNEL}: hidden={hidden} must be > 0 and divisible by num_segments={num_segments}"
    );

    KernelLaunch::new(gpu, kernel)
        .grid([1, 1, 1])
        .block([num_segments * VORONOI_WARP_THREADS, 1, 1])
        .arg_ptr(hidden_bf16)
        .arg_ptr(out_seg_l2_upper)
        .arg_u32(hidden)
        .arg_u32(num_segments)
        .launch(stream)
}

/// Kernel 5: Launch `lmhead_collect_witness_set_segmented_soa_fp32`.
///
/// Caller MUST zero-initialize `*out_witness_count = 0` on `stream` before launching.
///
/// Grid: `(ceil(vocab / 1024), 1, 1)`  Block: `(256, 1, 1)`  Shared mem: `0 B` dynamic (`192 B` static).
///
/// # Errors
/// Fails closed before launch on null handle, invalid dimensions/stride/segments/`top_token`,
/// null/misaligned required pointers, or negative/non-finite scalar bounds.
#[allow(clippy::too_many_arguments)]
pub fn launch_lmhead_collect_witness_set_segmented_soa_fp32(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    approx_logits: DevicePtr,
    seg_err_l2_upper_soa: DevicePtr,
    row_norm_l2_upper: DevicePtr,
    hidden_seg_l2_upper: DevicePtr,
    vocab: u32,
    v_stride: u32,
    num_segments: u32,
    top_token: u32,
    hidden_drift_l2_upper: f32,
    extra_logit_ulp_upper: f32,
    max_witnesses: u32,
    out_witness_ids: DevicePtr,
    out_witness_count: DevicePtr,
    stream: u64,
) -> Result<()> {
    ensure!(
        kernel.0 != 0,
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL} requires a non-zero kernel handle"
    );
    ensure!(
        vocab > 0 && vocab < WITNESS_FAIL_CLOSED_BIT,
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: vocab={vocab} must be in 1..WITNESS_FAIL_CLOSED_BIT"
    );
    ensure!(
        v_stride >= vocab && v_stride.is_multiple_of(LMHEAD_SOA_STRIDE_ALIGN as u32),
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: v_stride={v_stride} must be >= vocab={vocab} and divisible by {LMHEAD_SOA_STRIDE_ALIGN}"
    );
    ensure!(
        (1..=LMHEAD_MAX_SEGMENTS).contains(&num_segments),
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: num_segments={num_segments} must be in 1..={LMHEAD_MAX_SEGMENTS}"
    );
    ensure!(
        top_token < vocab,
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: top_token={top_token} out of bounds for vocab={vocab}"
    );
    ensure!(
        !approx_logits.is_null() && approx_logits.0.is_multiple_of(4),
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: approx_logits must be non-null and 4-byte aligned"
    );
    ensure!(
        !seg_err_l2_upper_soa.is_null() && seg_err_l2_upper_soa.0.is_multiple_of(2),
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: seg_err_l2_upper_soa must be non-null and 2-byte aligned"
    );
    ensure!(
        !hidden_seg_l2_upper.is_null() && hidden_seg_l2_upper.0.is_multiple_of(4),
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: hidden_seg_l2_upper must be non-null and 4-byte aligned"
    );
    ensure!(
        !out_witness_count.is_null() && out_witness_count.0.is_multiple_of(4),
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: out_witness_count must be non-null and 4-byte aligned"
    );
    ensure!(
        max_witnesses == 0 || (!out_witness_ids.is_null() && out_witness_ids.0.is_multiple_of(4)),
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: out_witness_ids must be non-null and 4-byte aligned for max_witnesses={max_witnesses}"
    );
    ensure!(
        hidden_drift_l2_upper.is_finite() && hidden_drift_l2_upper >= 0.0,
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: hidden_drift_l2_upper={hidden_drift_l2_upper} must be finite and >= 0"
    );
    ensure!(
        extra_logit_ulp_upper.is_finite() && extra_logit_ulp_upper > 0.0,
        "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: extra_logit_ulp_upper={extra_logit_ulp_upper} must be finite and > 0 (pass sound_fp32_dot_ulp_upper(...))"
    );
    if hidden_drift_l2_upper > 0.0 {
        ensure!(
            !row_norm_l2_upper.is_null() && row_norm_l2_upper.0.is_multiple_of(2),
            "{LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL}: row_norm_l2_upper must be non-null and 2-byte aligned when hidden_drift_l2_upper > 0"
        );
    }

    let grid_x = div_ceil(vocab, WITNESS_COLLECT_TOKENS_PER_CTA);
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, 1, 1])
        .block([WITNESS_COLLECT_BLOCK_THREADS, 1, 1])
        .arg_ptr(approx_logits)
        .arg_ptr(seg_err_l2_upper_soa)
        .arg_ptr(row_norm_l2_upper)
        .arg_ptr(hidden_seg_l2_upper)
        .arg_u32(vocab)
        .arg_u32(v_stride)
        .arg_u32(num_segments)
        .arg_u32(top_token)
        .arg_f32(hidden_drift_l2_upper)
        .arg_f32(extra_logit_ulp_upper)
        .arg_u32(max_witnesses)
        .arg_ptr(out_witness_ids)
        .arg_ptr(out_witness_count)
        .launch(stream)
}

/// Kernel 2: Launch `voronoi_bf16_dequant_rows`.
///
/// Decodes `num_rows` exact BF16 rows selected by `row_ids` (or sequential rows `0..num_rows`
/// when `row_ids == DevicePtr::NULL`) into `out_bf16` (`[num_rows, hidden_size]` `u16`).
///
/// Grid/Block: `(num_rows, 32)` for `num_rows <= 64`, `(ceil(num_rows / 4), 128)` for `> 64`.
///
/// # Errors
/// Fails closed before launch on null handle, invalid weight state, `num_rows == 0`, null
/// `out_bf16`, or `row_ids == NULL && num_rows > vocab_size`.
pub fn launch_voronoi_bf16_dequant_rows(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    weight: &VoronoiLmHeadGpuWeight,
    row_ids: DevicePtr,
    out_bf16: DevicePtr,
    num_rows: u32,
    stream: u64,
) -> Result<()> {
    ensure!(
        kernel.0 != 0,
        "{VORONOI_BF16_DEQUANT_ROWS_KERNEL} requires a non-zero kernel handle"
    );
    let (vocab_u32, hidden_u32) = weight.validate_device_state()?;
    ensure!(
        num_rows > 0,
        "{VORONOI_BF16_DEQUANT_ROWS_KERNEL}: num_rows must be > 0"
    );
    ensure!(
        !out_bf16.is_null(),
        "{VORONOI_BF16_DEQUANT_ROWS_KERNEL}: out_bf16 pointer is NULL"
    );
    if row_ids.is_null() {
        ensure!(
            num_rows <= vocab_u32,
            "{VORONOI_BF16_DEQUANT_ROWS_KERNEL}: sequential num_rows={num_rows} exceeds vocab={vocab_u32}"
        );
    }

    let (grid_x, block_x) = voronoi_row_decode_launch_geometry(num_rows);
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, 1, 1])
        .block([block_x, 1, 1])
        .arg_ptr(weight.packed_e2m1)
        .arg_ptr(weight.block_scales)
        .arg_f32(weight.scale_2)
        .arg_ptr(weight.bitstream)
        .arg_ptr(weight.row_byte_offsets)
        .arg_ptr(row_ids)
        .arg_ptr(out_bf16)
        .arg_u32(num_rows)
        .arg_u32(vocab_u32)
        .arg_u32(hidden_u32)
        .launch(stream)
}

/// Kernel 3: Launch `voronoi_bf16_decode_rows_gemv_fp32`.
///
/// Decodes `num_rows` exact BF16 rows selected by `row_ids` (or `0..num_rows` when
/// `row_ids == DevicePtr::NULL`) on the fly and accumulates exact BF16xBF16->FP32 dot products
/// with `hidden_bf16` into `out_exact_logits` (`[num_rows]` `f32`).
///
/// Grid/Block: `(num_rows, 32)` for `num_rows <= 64`, `(ceil(num_rows / 4), 128)` for `> 64`.
///
/// # Errors
/// Fails closed before launch on null handle, invalid weight state, `num_rows == 0`, null
/// `hidden_bf16` or `out_exact_logits`, or `row_ids == NULL && num_rows > vocab_size`.
pub fn launch_voronoi_bf16_decode_rows_gemv_fp32(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    hidden_bf16: DevicePtr,
    weight: &VoronoiLmHeadGpuWeight,
    row_ids: DevicePtr,
    out_exact_logits: DevicePtr,
    num_rows: u32,
    stream: u64,
) -> Result<()> {
    ensure!(
        kernel.0 != 0,
        "{VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL} requires a non-zero kernel handle"
    );
    let (vocab_u32, hidden_u32) = weight.validate_device_state()?;
    ensure!(
        num_rows > 0,
        "{VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL}: num_rows must be > 0"
    );
    ensure!(
        !hidden_bf16.is_null(),
        "{VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL}: hidden_bf16 pointer is NULL"
    );
    ensure!(
        !out_exact_logits.is_null(),
        "{VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL}: out_exact_logits pointer is NULL"
    );
    if row_ids.is_null() {
        ensure!(
            num_rows <= vocab_u32,
            "{VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL}: sequential num_rows={num_rows} exceeds vocab={vocab_u32}"
        );
    }

    let (grid_x, block_x) = voronoi_row_decode_launch_geometry(num_rows);
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, 1, 1])
        .block([block_x, 1, 1])
        .arg_ptr(hidden_bf16)
        .arg_ptr(weight.packed_e2m1)
        .arg_ptr(weight.block_scales)
        .arg_f32(weight.scale_2)
        .arg_ptr(weight.bitstream)
        .arg_ptr(weight.row_byte_offsets)
        .arg_ptr(row_ids)
        .arg_ptr(out_exact_logits)
        .arg_u32(num_rows)
        .arg_u32(vocab_u32)
        .arg_u32(hidden_u32)
        .launch(stream)
}

// ── Live Runtime Operator: VoronoiLmHeadRefiner ─────────────────────────────

/// Live GPU runtime operator combining a GPU-resident [`VoronoiLmHeadGpuWeight`], reusable fixed
/// [`VoronoiLmHeadScratch`], and the three resolved CUDA [`VoronoiLmHeadKernels`].
///
/// Owns RAII cleanup of its GPU weight and scratch allocations via [`Drop`].
pub struct VoronoiLmHeadRefiner {
    gpu: Arc<dyn GpuBackend>,
    weight: VoronoiLmHeadGpuWeight,
    scratch: Mutex<VoronoiLmHeadScratch>,
    kernels: VoronoiLmHeadKernels,
    max_witnesses: u32,
}

impl fmt::Debug for VoronoiLmHeadRefiner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoronoiLmHeadRefiner")
            .field("weight", &self.weight)
            .field("kernels", &self.kernels)
            .field("max_witnesses", &self.max_witnesses)
            .finish_non_exhaustive()
    }
}

impl VoronoiLmHeadRefiner {
    /// Construct a refiner by resolving all three kernels from `gpu` and allocating fixed scratch
    /// buffers for up to `max_witnesses` witness rivals.
    ///
    /// Frees `weight` before returning an error if kernel resolution or scratch allocation fails.
    ///
    /// # Errors
    /// Fails closed if `weight` is invalid, any kernel handle cannot be resolved, or scratch
    /// allocation fails.
    pub fn new(
        gpu: Arc<dyn GpuBackend>,
        weight: VoronoiLmHeadGpuWeight,
        max_witnesses: u32,
    ) -> Result<Self> {
        let kernels = match VoronoiLmHeadKernels::resolve(gpu.as_ref()) {
            Ok(k) => k,
            Err(err) => {
                let _ = weight.free(gpu.as_ref());
                return Err(err);
            }
        };
        Self::with_kernels(gpu, weight, kernels, max_witnesses)
    }

    /// Construct a refiner from pre-resolved [`VoronoiLmHeadKernels`].
    ///
    /// Frees `weight` before returning an error if validation or scratch allocation fails.
    ///
    /// # Errors
    /// Fails closed if any kernel handle is zero, `weight` is invalid, or scratch allocation fails.
    pub fn with_kernels(
        gpu: Arc<dyn GpuBackend>,
        weight: VoronoiLmHeadGpuWeight,
        kernels: VoronoiLmHeadKernels,
        max_witnesses: u32,
    ) -> Result<Self> {
        if let Err(err) = kernels
            .validate()
            .and_then(|()| weight.validate_device_state().map(|_| ()))
        {
            let _ = weight.free(gpu.as_ref());
            return Err(err);
        }
        let scratch = match VoronoiLmHeadScratch::allocate_with_hidden_capacity(
            gpu.as_ref(),
            max_witnesses,
            weight.hidden_size,
        ) {
            Ok(s) => s,
            Err(err) => {
                let _ = weight.free(gpu.as_ref());
                return Err(err);
            }
        };
        Ok(Self {
            gpu,
            weight,
            scratch: Mutex::new(scratch),
            kernels,
            max_witnesses,
        })
    }

    /// Encode host `[vocab, hidden]` BF16 weights into GPU Voronoi Plane-0/Plane-1 storage,
    /// resolve all three CUDA kernels, and allocate fixed scratch buffers.
    ///
    /// # Errors
    /// Propagates validation, encoding, upload, kernel-resolution, or scratch-allocation errors.
    pub fn from_bf16_weights(
        gpu: Arc<dyn GpuBackend>,
        bf16_bits: &[u16],
        vocab: usize,
        hidden: usize,
        max_witnesses: u32,
    ) -> Result<Self> {
        let weight =
            VoronoiLmHeadGpuWeight::from_bf16_weights(gpu.as_ref(), bf16_bits, vocab, hidden)?;
        Self::new(gpu, weight, max_witnesses)
    }

    /// Borrow the GPU-resident Voronoi LM-head weight.
    #[must_use]
    pub fn weight(&self) -> &VoronoiLmHeadGpuWeight {
        &self.weight
    }

    /// Return the resolved Voronoi CUDA kernel handles.
    #[must_use]
    pub fn kernels(&self) -> VoronoiLmHeadKernels {
        self.kernels
    }

    /// Maximum witness rivals admitted before failing closed.
    #[must_use]
    pub fn max_witnesses(&self) -> u32 {
        self.max_witnesses
    }

    /// Run sound witness collection over `approx_logits_fp32` and, when `1 <= |W| <= max_witnesses`,
    /// refine `[top_token] ∪ W` via `voronoi_bf16_decode_rows_gemv_fp32` and patch the exact FP32
    /// logits in-place into `approx_logits_fp32`.
    ///
    /// Returns [`VoronoiWitnessOutcome::FailClosedOverflow`] without mutating `approx_logits_fp32`
    /// whenever witness collection overflows `max_witnesses`, bit 31 is set, scalar bounds or
    /// `top_token` are anomalous, or any decoded exact logit is non-finite.
    ///
    /// # Errors
    /// Returns an error only on null required pointers or GPU driver failures.
    pub fn certify_and_refine_logits_fp32(
        &self,
        hidden_bf16: DevicePtr,
        approx_logits_fp32: DevicePtr,
        top_token: u32,
        hidden_norm_l2_upper: f32,
        hidden_drift_l2_upper: f32,
        extra_logit_ulp_upper: f32,
        stream: u64,
    ) -> Result<VoronoiWitnessOutcome> {
        let mut scratch = self.scratch.lock();
        self.certify_and_refine_logits_fp32_locked(
            &mut scratch,
            hidden_bf16,
            approx_logits_fp32,
            top_token,
            hidden_norm_l2_upper,
            hidden_drift_l2_upper,
            extra_logit_ulp_upper,
            stream,
        )
    }

    /// Automatic end-to-end single-token certification & refinement:
    /// 1. Finds `top_token` on GPU using `argmax_fp32_kernel`.
    /// 2. Reads back `top_token` (4 B) and `hidden_bf16` (`2 * H` B) in a single stream sync to
    ///    compute directed-rounding `hidden_norm_l2_upper` and Higham FP32 `extra_logit_ulp_upper`.
    /// 3. Executes witness collection and selective `[top_token] ∪ W` exact Plane-1 refinement.
    ///
    /// # Errors
    /// Returns an error on null kernel/buffer handles or GPU driver failures.
    pub fn certify_and_refine_logits_fp32_auto(
        &self,
        hidden_bf16: DevicePtr,
        approx_logits_fp32: DevicePtr,
        argmax_fp32_kernel: KernelHandle,
        stream: u64,
    ) -> Result<VoronoiWitnessOutcome> {
        ensure!(
            argmax_fp32_kernel.0 != 0,
            "voronoi_lm_head auto certification requires a non-zero argmax_fp32 kernel handle"
        );
        ensure!(
            !hidden_bf16.is_null() && !approx_logits_fp32.is_null(),
            "voronoi_lm_head auto certification received a NULL device pointer"
        );
        let (vocab_u32, hidden_u32) = self.weight.validate_device_state()?;
        let hidden_bytes = self
            .weight
            .hidden_size
            .checked_mul(size_of::<u16>())
            .context("voronoi_lm_head: hidden BF16 byte size overflow")?;

        let mut scratch = self.scratch.lock();
        if scratch.host_hidden_bytes.len() != hidden_bytes {
            scratch.host_hidden_bytes.resize(hidden_bytes, 0);
        }

        // Reuse `scratch.witness_count` (4 B) for `argmax_fp32` output before zeroing it in step 3.
        argmax_bf16(
            self.gpu.as_ref(),
            argmax_fp32_kernel,
            approx_logits_fp32,
            scratch.witness_count,
            vocab_u32,
            stream,
        )?;

        let mut top_tok_bytes = [0_u8; size_of::<u32>()];
        self.gpu.copy_d2h_pair_on_stream(
            scratch.witness_count,
            &mut top_tok_bytes,
            hidden_bf16,
            &mut scratch.host_hidden_bytes[..hidden_bytes],
            stream,
        )?;
        let top_token = u32::from_le_bytes(top_tok_bytes);
        let hidden_norm_l2_upper =
            compute_bf16_bytes_l2_norm_upper(&scratch.host_hidden_bytes[..hidden_bytes])?;
        let extra_logit_ulp_upper = sound_fp32_dot_ulp_upper(
            hidden_u32,
            self.weight.max_row_norm_l2_upper,
            self.weight.max_row_err_l2_upper,
            hidden_norm_l2_upper,
        );

        self.certify_and_refine_logits_fp32_locked(
            &mut scratch,
            hidden_bf16,
            approx_logits_fp32,
            top_token,
            hidden_norm_l2_upper,
            0.0,
            extra_logit_ulp_upper,
            stream,
        )
    }

    /// Fallback exact BF16 GEMV across all `vocab_size` rows using Voronoi Plane-1 decoding
    /// (`row_ids = NULL`, `num_rows = vocab_size`).
    ///
    /// Used when certification fails closed on overflow/anomaly and no uncompressed BF16 LM-head
    /// slab is kept in VRAM.
    ///
    /// # Errors
    /// Fails closed on null pointers, invalid weight state, or kernel launch error.
    pub fn exact_full_gemv_fp32(
        &self,
        hidden_bf16: DevicePtr,
        out_logits_fp32: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let (vocab_u32, _) = self.weight.validate_device_state()?;
        launch_voronoi_bf16_decode_rows_gemv_fp32(
            self.gpu.as_ref(),
            self.kernels.decode_rows_gemv_fp32,
            hidden_bf16,
            &self.weight,
            DevicePtr::NULL,
            out_logits_fp32,
            vocab_u32,
            stream,
        )
    }

    fn certify_and_refine_logits_fp32_locked(
        &self,
        scratch: &mut VoronoiLmHeadScratch,
        hidden_bf16: DevicePtr,
        approx_logits_fp32: DevicePtr,
        top_token: u32,
        hidden_norm_l2_upper: f32,
        hidden_drift_l2_upper: f32,
        extra_logit_ulp_upper: f32,
        stream: u64,
    ) -> Result<VoronoiWitnessOutcome> {
        ensure!(
            !hidden_bf16.is_null(),
            "voronoi_lm_head certify_and_refine_logits_fp32: hidden_bf16 pointer is NULL"
        );
        ensure!(
            !approx_logits_fp32.is_null(),
            "voronoi_lm_head certify_and_refine_logits_fp32: approx_logits_fp32 pointer is NULL"
        );
        let (vocab_u32, _hidden_u32) = self.weight.validate_device_state()?;

        // Runtime numerical or precondition anomalies fail closed cleanly rather than crashing.
        let scalars_valid = top_token < vocab_u32
            && hidden_norm_l2_upper.is_finite()
            && hidden_norm_l2_upper >= 0.0
            && hidden_drift_l2_upper.is_finite()
            && hidden_drift_l2_upper >= 0.0
            && extra_logit_ulp_upper.is_finite()
            && extra_logit_ulp_upper >= 0.0
            && (hidden_drift_l2_upper == 0.0 || !self.weight.row_norm_l2_dev.is_null());
        if !scalars_valid {
            return Ok(VoronoiWitnessOutcome::FailClosedOverflow {
                raw_count: WITNESS_FAIL_CLOSED_BIT,
                anomaly_flag: true,
            });
        }

        // Step 1: Zero atomic counter and collect witnesses over all `V` logits.
        self.gpu
            .memset_u32_async(scratch.witness_count, 0, 1, stream)
            .context("zeroing voronoi witness_count")?;

        let row_norm_ptr = if hidden_drift_l2_upper > 0.0 {
            self.weight.row_norm_l2_dev
        } else {
            DevicePtr::NULL
        };
        launch_lmhead_collect_witness_set_fp32(
            self.gpu.as_ref(),
            self.kernels.collect_witness,
            approx_logits_fp32,
            self.weight.row_err_l2_dev,
            row_norm_ptr,
            vocab_u32,
            top_token,
            hidden_norm_l2_upper,
            hidden_drift_l2_upper,
            extra_logit_ulp_upper,
            scratch.max_witnesses,
            scratch.witness_ids,
            scratch.witness_count,
            stream,
        )?;

        // Step 2: Read back atomic counter and `approx_logits[top_token]` in one stream sync.
        let top_logit_offset = (top_token as usize)
            .checked_mul(size_of::<f32>())
            .context("voronoi_lm_head: top_token logit byte offset overflow")?;
        let mut count_bytes = [0_u8; size_of::<u32>()];
        let mut top_logit_bytes = [0_u8; size_of::<f32>()];
        self.gpu.copy_d2h_pair_on_stream(
            scratch.witness_count,
            &mut count_bytes,
            approx_logits_fp32.offset(top_logit_offset),
            &mut top_logit_bytes,
            stream,
        )?;
        let raw_count = u32::from_le_bytes(count_bytes);
        let approx_top_logit = f32::from_le_bytes(top_logit_bytes);

        match classify_witness_count(raw_count, scratch.max_witnesses) {
            WitnessCountState::FailClosedOverflow {
                raw_count,
                anomaly_flag,
            } => Ok(VoronoiWitnessOutcome::FailClosedOverflow {
                raw_count,
                anomaly_flag,
            }),
            WitnessCountState::CertifiedZeroWitnesses => {
                if !approx_top_logit.is_finite() {
                    return Ok(VoronoiWitnessOutcome::FailClosedOverflow {
                        raw_count: WITNESS_FAIL_CLOSED_BIT,
                        anomaly_flag: true,
                    });
                }
                Ok(VoronoiWitnessOutcome::CertifiedExactTop {
                    top_token,
                    top_logit: approx_top_logit,
                })
            }
            WitnessCountState::RefineWitnesses { count } => {
                // Step 3: Append `top_token` at `witness_ids[count]` so `[top_token] ∪ W` has
                // `num_rows = count + 1` rows decoded in one selective Voronoi GEMV launch.
                let num_rows = count
                    .checked_add(1)
                    .context("voronoi_lm_head: witness count + 1 overflow")?;
                let append_off = (count as usize)
                    .checked_mul(size_of::<u32>())
                    .context("voronoi_lm_head: witness_ids append offset overflow")?;
                self.gpu
                    .copy_h2d_async(
                        &top_token.to_le_bytes(),
                        scratch.witness_ids.offset(append_off),
                        stream,
                    )
                    .context("appending top_token to voronoi witness_ids")?;

                launch_voronoi_bf16_decode_rows_gemv_fp32(
                    self.gpu.as_ref(),
                    self.kernels.decode_rows_gemv_fp32,
                    hidden_bf16,
                    &self.weight,
                    scratch.witness_ids,
                    scratch.refined_logits,
                    num_rows,
                    stream,
                )?;

                // Step 4: Read back refined row IDs and exact FP32 logits into reusable staging.
                let read_bytes = (num_rows as usize)
                    .checked_mul(size_of::<u32>())
                    .context("voronoi_lm_head: refined rows byte length overflow")?;
                self.gpu.copy_d2h_pair_on_stream(
                    scratch.witness_ids,
                    &mut scratch.host_witness_ids[..read_bytes],
                    scratch.refined_logits,
                    &mut scratch.host_refined_logits[..read_bytes],
                    stream,
                )?;

                // Step 5: Fail-closed validation before mutating `approx_logits_fp32`.
                let mut exact_top_token = u32::MAX;
                let mut exact_top_logit = f32::NEG_INFINITY;
                let mut found_valid = false;
                for i in 0..(num_rows as usize) {
                    let b = i * size_of::<u32>();
                    let row_id = u32::from_le_bytes([
                        scratch.host_witness_ids[b],
                        scratch.host_witness_ids[b + 1],
                        scratch.host_witness_ids[b + 2],
                        scratch.host_witness_ids[b + 3],
                    ]);
                    let exact_logit = f32::from_le_bytes([
                        scratch.host_refined_logits[b],
                        scratch.host_refined_logits[b + 1],
                        scratch.host_refined_logits[b + 2],
                        scratch.host_refined_logits[b + 3],
                    ]);
                    if row_id >= vocab_u32 || !exact_logit.is_finite() {
                        return Ok(VoronoiWitnessOutcome::FailClosedOverflow {
                            raw_count: count | WITNESS_FAIL_CLOSED_BIT,
                            anomaly_flag: true,
                        });
                    }
                    // Deterministic lowest-vocab-index tie-break matching `argmax_fp32`.
                    if !found_valid
                        || exact_logit > exact_top_logit
                        || (exact_logit == exact_top_logit && row_id < exact_top_token)
                    {
                        exact_top_logit = exact_logit;
                        exact_top_token = row_id;
                        found_valid = true;
                    }
                }

                // Step 6: Patch exact FP32 logits in-place into `approx_logits_fp32`.
                for i in 0..(num_rows as usize) {
                    let b = i * size_of::<u32>();
                    let row_id = u32::from_le_bytes([
                        scratch.host_witness_ids[b],
                        scratch.host_witness_ids[b + 1],
                        scratch.host_witness_ids[b + 2],
                        scratch.host_witness_ids[b + 3],
                    ]);
                    let logit_bytes = &scratch.host_refined_logits[b..b + size_of::<f32>()];
                    let dst_off = (row_id as usize)
                        .checked_mul(size_of::<f32>())
                        .context("voronoi_lm_head: logit patch offset overflow")?;
                    self.gpu
                        .copy_h2d_async(logit_bytes, approx_logits_fp32.offset(dst_off), stream)
                        .with_context(|| {
                            format!("patching refined exact FP32 logit for token {row_id}")
                        })?;
                }

                Ok(VoronoiWitnessOutcome::RefinedExact {
                    refined_count: num_rows,
                    exact_top_token,
                    exact_top_logit,
                })
            }
        }
    }
}

impl Drop for VoronoiLmHeadRefiner {
    fn drop(&mut self) {
        if let Err(err) = self.scratch.lock().free_in_place(self.gpu.as_ref()) {
            tracing::warn!(
                error = %err,
                "VoronoiLmHeadRefiner::drop failed to free GPU scratch buffers"
            );
        }
        if let Err(err) = self.weight.free_in_place(self.gpu.as_ref()) {
            tracing::warn!(
                error = %err,
                "VoronoiLmHeadRefiner::drop failed to free GPU Voronoi weight buffers"
            );
        }
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VoronoiLmHeadGpuWeight>();
    assert_send_sync::<VoronoiLmHeadScratch>();
    assert_send_sync::<VoronoiLmHeadKernels>();
    assert_send_sync::<VoronoiLmHeadRefiner>();
};

// ── Unit Tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::ffi::c_void;

    use atlas_quant::progressive_bf16::f32_to_bf16_rne;
    use spark_runtime::gpu::KernelArg;
    use spark_runtime::gpu::mock::MockGpuBackend;

    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum RecordedArg {
        Buffer(u64),
        Bytes(Vec<u8>),
    }

    #[derive(Clone, Debug)]
    struct RecordedLaunch {
        func: u64,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        stream: u64,
        args: Vec<RecordedArg>,
    }

    /// Mock GPU wrapper recording exact typed kernel launch args and optionally simulating
    /// kernel memory side effects for end-to-end refiner state-machine verification.
    struct RecordingMockGpu {
        inner: MockGpuBackend,
        launches: Mutex<Vec<RecordedLaunch>>,
        sim_witness_count: Mutex<Option<u32>>,
        sim_witness_ids: Mutex<Vec<u32>>,
        sim_refined_logits: Mutex<Vec<f32>>,
        sim_argmax_token: Mutex<Option<u32>>,
    }

    impl RecordingMockGpu {
        fn new() -> Self {
            Self {
                inner: MockGpuBackend::new(),
                launches: Mutex::new(Vec::new()),
                sim_witness_count: Mutex::new(None),
                sim_witness_ids: Mutex::new(Vec::new()),
                sim_refined_logits: Mutex::new(Vec::new()),
                sim_argmax_token: Mutex::new(None),
            }
        }

        fn recorded_launches(&self) -> Vec<RecordedLaunch> {
            self.launches.lock().clone()
        }

        fn set_witness_simulation(&self, count: u32, ids: Vec<u32>, refined_logits: Vec<f32>) {
            *self.sim_witness_count.lock() = Some(count);
            *self.sim_witness_ids.lock() = ids;
            *self.sim_refined_logits.lock() = refined_logits;
        }
    }

    impl GpuBackend for RecordingMockGpu {
        fn alloc(&self, bytes: usize) -> Result<DevicePtr> {
            self.inner.alloc(bytes)
        }

        fn alloc_managed(&self, bytes: usize) -> Result<DevicePtr> {
            self.inner.alloc_managed(bytes)
        }

        fn free(&self, ptr: DevicePtr) -> Result<()> {
            self.inner.free(ptr)
        }

        fn copy_h2d(&self, src: &[u8], dst: DevicePtr) -> Result<()> {
            self.inner.copy_h2d(src, dst)
        }

        fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8]) -> Result<()> {
            self.inner.copy_d2h(src, dst)
        }

        fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, bytes: usize) -> Result<()> {
            self.inner.copy_d2d(src, dst, bytes)
        }

        fn launch(
            &self,
            func: KernelHandle,
            grid: [u32; 3],
            block: [u32; 3],
            shared_mem: u32,
            stream: u64,
            params: &mut [*mut c_void],
        ) -> Result<()> {
            self.inner
                .launch(func, grid, block, shared_mem, stream, params)
        }

        fn launch_typed(
            &self,
            func: KernelHandle,
            grid: [u32; 3],
            block: [u32; 3],
            shared_mem: u32,
            stream: u64,
            args: &[KernelArg<'_>],
        ) -> Result<()> {
            let captured: Vec<RecordedArg> = args
                .iter()
                .map(|arg| match *arg {
                    KernelArg::Buffer(p) => RecordedArg::Buffer(p.0),
                    KernelArg::Bytes(b) => RecordedArg::Bytes(b.to_vec()),
                })
                .collect();

            // Optional behavioral simulation keyed by distinct kernel handles in unit tests.
            if func.0 == 101 {
                // Simulated `lmhead_collect_witness_set_fp32`.
                if let Some(count) = *self.sim_witness_count.lock()
                    && let (RecordedArg::Buffer(ids_ptr), RecordedArg::Buffer(cnt_ptr)) =
                        (&captured[9], &captured[10])
                {
                    let ids = self.sim_witness_ids.lock().clone();
                    if !ids.is_empty() && *ids_ptr != 0 {
                        let mut bytes = Vec::with_capacity(ids.len() * 4);
                        for id in ids {
                            bytes.extend_from_slice(&id.to_le_bytes());
                        }
                        self.inner.copy_h2d(&bytes, DevicePtr(*ids_ptr))?;
                    }
                    self.inner
                        .copy_h2d(&count.to_le_bytes(), DevicePtr(*cnt_ptr))?;
                }
            } else if func.0 == 103 {
                // Simulated `voronoi_bf16_decode_rows_gemv_fp32`.
                let logits = self.sim_refined_logits.lock().clone();
                if !logits.is_empty()
                    && let RecordedArg::Buffer(out_ptr) = captured[7]
                {
                    let mut bytes = Vec::with_capacity(logits.len() * 4);
                    for val in logits {
                        bytes.extend_from_slice(&val.to_le_bytes());
                    }
                    self.inner.copy_h2d(&bytes, DevicePtr(out_ptr))?;
                }
            } else if func.0 == 201 {
                // Simulated `argmax_fp32`.
                if let Some(tok) = *self.sim_argmax_token.lock()
                    && let RecordedArg::Buffer(out_ptr) = captured[1]
                {
                    self.inner
                        .copy_h2d(&tok.to_le_bytes(), DevicePtr(out_ptr))?;
                }
            }

            self.launches.lock().push(RecordedLaunch {
                func: func.0,
                grid,
                block,
                shared_mem,
                stream,
                args: captured,
            });
            Ok(())
        }

        fn synchronize(&self, stream: u64) -> Result<()> {
            self.inner.synchronize(stream)
        }

        fn default_stream(&self) -> u64 {
            self.inner.default_stream()
        }

        fn kernel(&self, module: &str, func_name: &str) -> Result<KernelHandle> {
            match (module, func_name) {
                (VORONOI_LMHEAD_KERNEL_MODULE, LMHEAD_COLLECT_WITNESS_KERNEL) => {
                    Ok(KernelHandle(101))
                }
                (VORONOI_LMHEAD_KERNEL_MODULE, VORONOI_BF16_DEQUANT_ROWS_KERNEL) => {
                    Ok(KernelHandle(102))
                }
                (VORONOI_LMHEAD_KERNEL_MODULE, VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL) => {
                    Ok(KernelHandle(103))
                }
                _ => self.inner.kernel(module, func_name),
            }
        }

        fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> Result<()> {
            self.inner.memset(ptr, value, bytes)
        }

        fn memset_async(&self, ptr: DevicePtr, value: u8, bytes: usize, stream: u64) -> Result<()> {
            self.inner.memset_async(ptr, value, bytes, stream)
        }

        fn total_memory(&self) -> Result<usize> {
            self.inner.total_memory()
        }

        fn free_memory(&self) -> Result<usize> {
            self.inner.free_memory()
        }
    }

    fn deterministic_f32s(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
                ((u - 0.5) * 2.0) as f32
            })
            .collect()
    }

    fn deterministic_bf16_bits(len: usize, seed: u64, scale: f32) -> Vec<u16> {
        deterministic_f32s(len, seed)
            .into_iter()
            .map(|v| f32_to_bf16_rne(v * scale))
            .collect()
    }

    #[test]
    fn policy_env_parsing_defaults_off_and_fails_closed() {
        assert_eq!(
            VoronoiExactLmHeadPolicy::default(),
            VoronoiExactLmHeadPolicy::Disabled
        );
        assert_eq!(
            VoronoiExactLmHeadPolicy::parse_optional(None).expect("unset"),
            VoronoiExactLmHeadPolicy::Disabled
        );
        assert_eq!(
            VoronoiExactLmHeadPolicy::parse_optional(Some("")).expect("empty"),
            VoronoiExactLmHeadPolicy::Disabled
        );
        assert_eq!(
            VoronoiExactLmHeadPolicy::parse_optional(Some("   \t\n ")).expect("whitespace"),
            VoronoiExactLmHeadPolicy::Disabled
        );
        for off in ["0", "false", "FALSE", "False", "off", "OFF", " 0 "] {
            assert_eq!(
                VoronoiExactLmHeadPolicy::parse_optional(Some(off)).expect(off),
                VoronoiExactLmHeadPolicy::Disabled,
                "token {off:?} should parse as Disabled"
            );
        }
        for on in ["1", "true", "TRUE", "True", "on", "ON", " 1 "] {
            assert_eq!(
                VoronoiExactLmHeadPolicy::parse_optional(Some(on)).expect(on),
                VoronoiExactLmHeadPolicy::Enabled,
                "token {on:?} should parse as Enabled"
            );
        }
        for bad in ["yes", "no", "2", "-1", "enabled", "voronoi"] {
            let err = VoronoiExactLmHeadPolicy::parse_optional(Some(bad))
                .expect_err("invalid token must fail closed");
            assert_eq!(
                err,
                VoronoiExactLmHeadConfigError::InvalidToken(bad.to_owned())
            );
            assert!(err.to_string().contains(LM_HEAD_VORONOI_EXACT_ENV));
        }

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let bad = OsStr::from_bytes(&[0xFF, 0xFE]);
            let err = VoronoiExactLmHeadPolicy::parse_os(Some(bad))
                .expect_err("non-UTF-8 must fail closed");
            assert_eq!(err, VoronoiExactLmHeadConfigError::NonUtf8);
        }
    }

    #[test]
    fn classify_witness_count_exhaustive_boundaries() {
        let max_w = DEFAULT_MAX_WITNESSES;
        assert_eq!(
            classify_witness_count(0, max_w),
            WitnessCountState::CertifiedZeroWitnesses
        );
        assert_eq!(
            classify_witness_count(0, 0),
            WitnessCountState::CertifiedZeroWitnesses
        );
        assert_eq!(
            classify_witness_count(1, max_w),
            WitnessCountState::RefineWitnesses { count: 1 }
        );
        assert_eq!(
            classify_witness_count(1, 0),
            WitnessCountState::FailClosedOverflow {
                raw_count: 1,
                anomaly_flag: false,
            }
        );
        assert_eq!(
            classify_witness_count(max_w, max_w),
            WitnessCountState::RefineWitnesses { count: max_w }
        );
        assert_eq!(
            classify_witness_count(max_w + 1, max_w),
            WitnessCountState::FailClosedOverflow {
                raw_count: max_w + 1,
                anomaly_flag: false,
            }
        );
        assert_eq!(
            classify_witness_count(WITNESS_FAIL_CLOSED_BIT, max_w),
            WitnessCountState::FailClosedOverflow {
                raw_count: WITNESS_FAIL_CLOSED_BIT,
                anomaly_flag: true,
            }
        );
        assert_eq!(
            classify_witness_count(WITNESS_FAIL_CLOSED_BIT | 1, max_w),
            WitnessCountState::FailClosedOverflow {
                raw_count: WITNESS_FAIL_CLOSED_BIT | 1,
                anomaly_flag: true,
            }
        );
        // Bit-31 anomaly MUST still fail closed even when max_witnesses == u32::MAX.
        assert_eq!(
            classify_witness_count(WITNESS_FAIL_CLOSED_BIT, u32::MAX),
            WitnessCountState::FailClosedOverflow {
                raw_count: WITNESS_FAIL_CLOSED_BIT,
                anomaly_flag: true,
            }
        );
        assert_eq!(
            classify_witness_count(u32::MAX, max_w),
            WitnessCountState::FailClosedOverflow {
                raw_count: u32::MAX,
                anomaly_flag: true,
            }
        );
        assert_eq!(
            classify_witness_count(0x7FFF_FFFF, 0x7FFF_FFFF),
            WitnessCountState::RefineWitnesses { count: 0x7FFF_FFFF }
        );
    }

    #[test]
    fn mock_gpu_abi_launchers_verify_grid_block_args_and_fail_closed() {
        let gpu = RecordingMockGpu::new();
        let (vocab, hidden) = (259_usize, 64_usize);
        let bf16 = deterministic_bf16_bits(vocab * hidden, 0x1234_5678, 0.5);
        let weight = VoronoiLmHeadGpuWeight::from_bf16_weights(&gpu, &bf16, vocab, hidden)
            .expect("upload voronoi weight");

        let logits_ptr = DevicePtr(0x5000_0000);
        let hidden_ptr = DevicePtr(0x5100_0000);
        let ids_ptr = DevicePtr(0x5200_0000);
        let cnt_ptr = DevicePtr(0x5300_0000);
        let out_bf16_ptr = DevicePtr(0x5400_0000);
        let out_logits_ptr = DevicePtr(0x5500_0000);

        // 1. Fail-closed rejections for Kernel 1 (zero launches must occur).
        assert!(
            launch_lmhead_collect_witness_set_fp32(
                &gpu,
                KernelHandle(0),
                logits_ptr,
                weight.row_err_l2_dev,
                DevicePtr::NULL,
                259,
                0,
                1.0,
                0.0,
                0.0,
                256,
                ids_ptr,
                cnt_ptr,
                0,
            )
            .is_err()
        );
        // top_token >= vocab
        assert!(
            launch_lmhead_collect_witness_set_fp32(
                &gpu,
                KernelHandle(101),
                logits_ptr,
                weight.row_err_l2_dev,
                DevicePtr::NULL,
                259,
                259,
                1.0,
                0.0,
                0.0,
                256,
                ids_ptr,
                cnt_ptr,
                0,
            )
            .is_err()
        );
        // hidden_drift > 0 with NULL row_norm_l2_upper
        assert!(
            launch_lmhead_collect_witness_set_fp32(
                &gpu,
                KernelHandle(101),
                logits_ptr,
                weight.row_err_l2_dev,
                DevicePtr::NULL,
                259,
                5,
                1.0,
                0.01,
                0.0,
                256,
                ids_ptr,
                cnt_ptr,
                0,
            )
            .is_err()
        );
        // Negative / NaN / Inf scalar bounds
        for bad in [-0.1_f32, f32::NAN, f32::INFINITY] {
            assert!(
                launch_lmhead_collect_witness_set_fp32(
                    &gpu,
                    KernelHandle(101),
                    logits_ptr,
                    weight.row_err_l2_dev,
                    DevicePtr::NULL,
                    259,
                    5,
                    bad,
                    0.0,
                    0.0,
                    256,
                    ids_ptr,
                    cnt_ptr,
                    0,
                )
                .is_err()
            );
        }
        // Fail-closed rejections for Kernel 2 & Kernel 3.
        assert!(
            launch_voronoi_bf16_dequant_rows(
                &gpu,
                KernelHandle(102),
                &weight,
                DevicePtr::NULL,
                out_bf16_ptr,
                0,
                0,
            )
            .is_err()
        );
        assert!(
            launch_voronoi_bf16_dequant_rows(
                &gpu,
                KernelHandle(102),
                &weight,
                DevicePtr::NULL,
                out_bf16_ptr,
                260, // exceeds vocab=259 when row_ids is NULL
                0,
            )
            .is_err()
        );
        assert!(
            launch_voronoi_bf16_decode_rows_gemv_fp32(
                &gpu,
                KernelHandle(103),
                DevicePtr::NULL,
                &weight,
                ids_ptr,
                out_logits_ptr,
                4,
                0,
            )
            .is_err()
        );
        assert_eq!(
            gpu.recorded_launches().len(),
            0,
            "invalid calls must never issue a GPU launch"
        );

        // 2. Valid Kernel 1 launch: V=248_077 -> grid=(243,1,1), block=(256,1,1), 11 args.
        launch_lmhead_collect_witness_set_fp32(
            &gpu,
            KernelHandle(101),
            logits_ptr,
            weight.row_err_l2_dev,
            weight.row_norm_l2_dev,
            248_077,
            42,
            12.5,
            0.25,
            0.001,
            256,
            ids_ptr,
            cnt_ptr,
            7,
        )
        .expect("valid kernel 1 launch");

        // 3. Valid Kernel 2 launches: small (num_rows=17 <= 64 -> (17, 32)) and bulk (num_rows=65 -> (17, 128)).
        launch_voronoi_bf16_dequant_rows(
            &gpu,
            KernelHandle(102),
            &weight,
            ids_ptr,
            out_bf16_ptr,
            17,
            7,
        )
        .expect("valid small kernel 2 launch");
        launch_voronoi_bf16_dequant_rows(
            &gpu,
            KernelHandle(102),
            &weight,
            DevicePtr::NULL,
            out_bf16_ptr,
            65,
            7,
        )
        .expect("valid bulk kernel 2 launch");

        // 4. Valid Kernel 3 launches: small (num_rows=64 -> (64, 32)) and bulk (num_rows=259 -> (65, 128)).
        launch_voronoi_bf16_decode_rows_gemv_fp32(
            &gpu,
            KernelHandle(103),
            hidden_ptr,
            &weight,
            ids_ptr,
            out_logits_ptr,
            64,
            9,
        )
        .expect("valid small kernel 3 launch");
        launch_voronoi_bf16_decode_rows_gemv_fp32(
            &gpu,
            KernelHandle(103),
            hidden_ptr,
            &weight,
            DevicePtr::NULL,
            out_logits_ptr,
            259,
            9,
        )
        .expect("valid bulk kernel 3 launch");

        let launches = gpu.recorded_launches();
        assert_eq!(launches.len(), 5);

        // Verify Kernel 1 exact ABI (11 args).
        assert_eq!(launches[0].func, 101);
        assert_eq!(launches[0].grid, [243, 1, 1]);
        assert_eq!(launches[0].block, [256, 1, 1]);
        assert_eq!(launches[0].shared_mem, 0);
        assert_eq!(launches[0].stream, 7);
        assert_eq!(launches[0].args.len(), 11);
        assert_eq!(launches[0].args[0], RecordedArg::Buffer(logits_ptr.0));
        assert_eq!(
            launches[0].args[1],
            RecordedArg::Buffer(weight.row_err_l2_dev.0)
        );
        assert_eq!(
            launches[0].args[2],
            RecordedArg::Buffer(weight.row_norm_l2_dev.0)
        );
        assert_eq!(
            launches[0].args[3],
            RecordedArg::Bytes(248_077_u32.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[0].args[4],
            RecordedArg::Bytes(42_u32.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[0].args[5],
            RecordedArg::Bytes(12.5_f32.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[0].args[6],
            RecordedArg::Bytes(0.25_f32.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[0].args[7],
            RecordedArg::Bytes(0.001_f32.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[0].args[8],
            RecordedArg::Bytes(256_u32.to_le_bytes().to_vec())
        );
        assert_eq!(launches[0].args[9], RecordedArg::Buffer(ids_ptr.0));
        assert_eq!(launches[0].args[10], RecordedArg::Buffer(cnt_ptr.0));

        // Verify Kernel 2 exact ABI (10 args) + small vs bulk geometries.
        assert_eq!(launches[1].func, 102);
        assert_eq!(launches[1].grid, [17, 1, 1]);
        assert_eq!(launches[1].block, [32, 1, 1]);
        assert_eq!(launches[1].args.len(), 10);
        assert_eq!(
            launches[1].args[0],
            RecordedArg::Buffer(weight.packed_e2m1.0)
        );
        assert_eq!(
            launches[1].args[1],
            RecordedArg::Buffer(weight.block_scales.0)
        );
        assert_eq!(
            launches[1].args[2],
            RecordedArg::Bytes(weight.scale_2.to_le_bytes().to_vec())
        );
        assert_eq!(launches[1].args[3], RecordedArg::Buffer(weight.bitstream.0));
        assert_eq!(
            launches[1].args[4],
            RecordedArg::Buffer(weight.row_byte_offsets.0)
        );
        assert_eq!(launches[1].args[5], RecordedArg::Buffer(ids_ptr.0));
        assert_eq!(launches[1].args[6], RecordedArg::Buffer(out_bf16_ptr.0));
        assert_eq!(
            launches[1].args[7],
            RecordedArg::Bytes(17_u32.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[1].args[8],
            RecordedArg::Bytes(259_u32.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[1].args[9],
            RecordedArg::Bytes(64_u32.to_le_bytes().to_vec())
        );

        assert_eq!(launches[2].grid, [17, 1, 1]);
        assert_eq!(launches[2].block, [128, 1, 1]);
        assert_eq!(launches[2].args[5], RecordedArg::Buffer(0));

        // Verify Kernel 3 exact ABI (11 args) + small vs bulk geometries.
        assert_eq!(launches[3].func, 103);
        assert_eq!(launches[3].grid, [64, 1, 1]);
        assert_eq!(launches[3].block, [32, 1, 1]);
        assert_eq!(launches[3].stream, 9);
        assert_eq!(launches[3].args.len(), 11);
        assert_eq!(launches[3].args[0], RecordedArg::Buffer(hidden_ptr.0));
        assert_eq!(
            launches[3].args[1],
            RecordedArg::Buffer(weight.packed_e2m1.0)
        );
        assert_eq!(
            launches[3].args[2],
            RecordedArg::Buffer(weight.block_scales.0)
        );
        assert_eq!(
            launches[3].args[3],
            RecordedArg::Bytes(weight.scale_2.to_le_bytes().to_vec())
        );
        assert_eq!(launches[3].args[4], RecordedArg::Buffer(weight.bitstream.0));
        assert_eq!(
            launches[3].args[5],
            RecordedArg::Buffer(weight.row_byte_offsets.0)
        );
        assert_eq!(launches[3].args[6], RecordedArg::Buffer(ids_ptr.0));
        assert_eq!(launches[3].args[7], RecordedArg::Buffer(out_logits_ptr.0));
        assert_eq!(
            launches[3].args[8],
            RecordedArg::Bytes(64_u32.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[3].args[9],
            RecordedArg::Bytes(259_u32.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[3].args[10],
            RecordedArg::Bytes(64_u32.to_le_bytes().to_vec())
        );

        assert_eq!(launches[4].grid, [65, 1, 1]);
        assert_eq!(launches[4].block, [128, 1, 1]);

        weight.free(&gpu).expect("free weight");
        assert_eq!(gpu.inner.alloc_count(), 0, "no leaked GPU allocations");
        assert_eq!(gpu.inner.invalid_free_count(), 0, "no invalid frees");
    }

    #[test]
    fn row_err_l2_bound_is_sound_across_adversarial_weights_and_activations() {
        let (vocab, hidden) = (64_usize, 128_usize);
        let mut bf16_bits = deterministic_bf16_bits(vocab * hidden, 0xCAFE_BEEF, 2.5);

        // Adversarial rows:
        // Row 0: all zeros (exact 0 error).
        for c in 0..hidden {
            bf16_bits[c] = 0x0000;
        }
        // Row 1: alternating huge outliers + tiny subnormals within each 16-element NVFP4 group.
        for c in 0..hidden {
            bf16_bits[hidden + c] = if c % 16 == 0 {
                f32_to_bf16_rne(if c % 32 == 0 { 128.0 } else { -128.0 })
            } else if c % 2 == 0 {
                0x0001 // smallest positive BF16 subnormal
            } else {
                f32_to_bf16_rne(0.375)
            };
        }
        // Row 2: negative zeros and exact E2M1 grid midpoints (maximal NVFP4 quantization error).
        for c in 0..hidden {
            bf16_bits[2 * hidden + c] = if c % 3 == 0 {
                0x8000 // -0.0
            } else {
                f32_to_bf16_rne(if c % 2 == 0 { 0.249 } else { -0.749 })
            };
        }
        // Row 3: large dynamic range across groups.
        for c in 0..hidden {
            bf16_bits[3 * hidden + c] =
                f32_to_bf16_rne(((c as f32) - 63.5) * if c < 16 { 4.0 } else { 0.01 });
        }

        let matrix =
            VoronoiProgressiveBf16Matrix::encode_bf16(&bf16_bits, vocab, hidden).expect("encode");
        let row_err_l2 = compute_voronoi_row_err_l2_upper(&bf16_bits, &matrix).expect("row_err_l2");
        let row_norm_l2 =
            compute_bf16_row_norm_l2_upper(&bf16_bits, vocab, hidden).expect("row_norm_l2");
        assert_eq!(row_err_l2[0], 0.0, "all-zero row must have exact 0 error");
        assert_eq!(row_norm_l2[0], 0.0, "all-zero row must have exact 0 norm");

        // Verify F16 upward rounding never underestimates f32 or exact f64 bounds.
        for (v, &err_f32) in row_err_l2.iter().enumerate() {
            let err_f16 = f16::from_bits(f64_nonneg_to_f16_bits_ru(f64::from(err_f32))).to_f32();
            assert!(
                err_f16 >= err_f32,
                "row {v}: f16 RU bound {err_f16} < f32 bound {err_f32}"
            );
        }

        // Test 12 adversarial activation vectors (random, spiky, aligned with residual e_v!).
        let half_k = hidden / 2;
        let groups_per_row = hidden / NVFP4_GROUP_SIZE;
        let mut test_activations: Vec<Vec<u16>> = (0..8)
            .map(|i| deterministic_bf16_bits(hidden, 0xFACE_0000 + i, 5.0))
            .collect();
        // Spiky activation concentrating all norm on outliers.
        test_activations.push(
            (0..hidden)
                .map(|c| {
                    if c % 16 == 0 {
                        f32_to_bf16_rne(32.0)
                    } else {
                        f32_to_bf16_rne(-0.5)
                    }
                })
                .collect(),
        );
        // Worst-case Cauchy-Schwarz equality activator: h aligned directly with row 1's residual e_1!
        let mut worst_case_h = Vec::with_capacity(hidden);
        for c in 0..hidden {
            let w_ex = bf16_bits_to_f32(bf16_bits[hidden + c]);
            let sb = matrix.block_scales[groups_per_row + c / NVFP4_GROUP_SIZE];
            let byte = matrix.w_packed[half_k + c / 2];
            let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let w_p0 = e2m1_to_f32(nib) * (ue4m3_to_f32(sb) * matrix.scale2);
            worst_case_h.push(f32_to_bf16_rne((w_ex - w_p0) * 10.0));
        }
        test_activations.push(worst_case_h);

        let max_norm = row_norm_l2.iter().copied().fold(0.0_f32, f32::max);
        let max_err = row_err_l2.iter().copied().fold(0.0_f32, f32::max);

        for (h_idx, h_bits) in test_activations.iter().enumerate() {
            let h_norm_upper = compute_bf16_vec_l2_norm_upper(h_bits);
            let extra_ulp =
                sound_fp32_dot_ulp_upper(hidden as u32, max_norm, max_err, h_norm_upper);

            for v in 0..vocab {
                let mut exact_dot_f64 = 0.0_f64;
                let mut nvfp4_dot_f64 = 0.0_f64;
                let mut exact_dot_f32 = 0.0_f32;
                let mut nvfp4_dot_f32 = 0.0_f32;

                for c in 0..hidden {
                    let hv = bf16_bits_to_f32(h_bits[c]);
                    let w_ex = bf16_bits_to_f32(bf16_bits[v * hidden + c]);
                    let sb = matrix.block_scales[v * groups_per_row + c / NVFP4_GROUP_SIZE];
                    let byte = matrix.w_packed[v * half_k + c / 2];
                    let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    let w_p0_f32 = e2m1_to_f32(nib) * (ue4m3_to_f32(sb) * matrix.scale2);

                    exact_dot_f64 += f64::from(w_ex) * f64::from(hv);
                    nvfp4_dot_f64 += f64::from(w_p0_f32) * f64::from(hv);
                    exact_dot_f32 += w_ex * hv;
                    nvfp4_dot_f32 += w_p0_f32 * hv;
                }

                // 1. Exact real Cauchy-Schwarz soundness: |exact - nvfp4| <= row_err_l2[v] * ||h||_2
                let cs_bound_f64 = f64::from(row_err_l2[v]) * f64::from(h_norm_upper);
                let real_diff = (exact_dot_f64 - nvfp4_dot_f64).abs();
                assert!(
                    real_diff <= cs_bound_f64,
                    "Cauchy-Schwarz violation at h={h_idx}, row={v}: |{exact_dot_f64} - {nvfp4_dot_f64}| = {real_diff} > {cs_bound_f64}"
                );

                // 2. FP16-stored bound + FP32 Higham ULP soundness:
                let err_f16 =
                    f16::from_bits(f64_nonneg_to_f16_bits_ru(f64::from(row_err_l2[v]))).to_f32();
                let gpu_bound = f64::from(err_f16) * f64::from(h_norm_upper) + f64::from(extra_ulp);
                let fp32_diff = (f64::from(exact_dot_f32) - f64::from(nvfp4_dot_f32)).abs();
                assert!(
                    fp32_diff <= gpu_bound,
                    "GPU FP32+FP16 bound violation at h={h_idx}, row={v}: fp32_diff={fp32_diff} > gpu_bound={gpu_bound}"
                );
            }
        }
    }

    #[test]
    fn refiner_state_machine_handles_certified_refined_overflow_anomaly_and_drop_cleanup() {
        let gpu = Arc::new(RecordingMockGpu::new());
        let (vocab, hidden) = (32_usize, 32_usize);
        let bf16 = deterministic_bf16_bits(vocab * hidden, 0x9999, 0.25);

        let hidden_dev = gpu.alloc(hidden * 2).expect("alloc hidden");
        let logits_dev = gpu.alloc(vocab * 4).expect("alloc logits");
        let init_logits: Vec<f32> = (0..vocab).map(|i| i as f32 * 0.25).collect();
        let init_bytes: Vec<u8> = init_logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.copy_h2d(&init_bytes, logits_dev).expect("copy logits");

        let refiner = VoronoiLmHeadRefiner::from_bf16_weights(
            Arc::clone(&gpu) as Arc<dyn GpuBackend>,
            &bf16,
            vocab,
            hidden,
            4,
        )
        .expect("build refiner");

        // Case A: CertifiedExactTop (raw_count == 0)
        gpu.set_witness_simulation(0, vec![], vec![]);
        let out_cert = refiner
            .certify_and_refine_logits_fp32(hidden_dev, logits_dev, 31, 1.0, 0.0, 0.0, 0)
            .expect("certify zero witnesses");
        assert_eq!(
            out_cert,
            VoronoiWitnessOutcome::CertifiedExactTop {
                top_token: 31,
                top_logit: 7.75,
            }
        );

        // Case A2: Auto path (`argmax_fp32` + BF16 hidden norm + Higham ULP + witness collect).
        let h_bits = deterministic_bf16_bits(hidden, 0xCAFE_5555, 0.5);
        let h_bytes: Vec<u8> = h_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        gpu.copy_h2d(&h_bytes, hidden_dev).expect("copy hidden");
        *gpu.sim_argmax_token.lock() = Some(31);
        gpu.set_witness_simulation(0, vec![], vec![]);
        let out_auto = refiner
            .certify_and_refine_logits_fp32_auto(hidden_dev, logits_dev, KernelHandle(201), 0)
            .expect("auto certify");
        assert_eq!(
            out_auto,
            VoronoiWitnessOutcome::CertifiedExactTop {
                top_token: 31,
                top_logit: 7.75,
            }
        );

        // Case B: RefinedExact (raw_count == 2 -> refines 3 rows [w0=10, w1=3, top=31] with exact tie on 3 & 10!)
        gpu.set_witness_simulation(2, vec![10, 3], vec![9.5, 9.5, 8.25]);
        let out_ref = refiner
            .certify_and_refine_logits_fp32(hidden_dev, logits_dev, 31, 1.0, 0.0, 0.0, 0)
            .expect("refine witnesses");
        assert_eq!(
            out_ref,
            VoronoiWitnessOutcome::RefinedExact {
                refined_count: 3,
                exact_top_token: 3, // tie 9.5 == 9.5 -> strictly lower index 3 wins
                exact_top_logit: 9.5,
            }
        );
        // Verify in-place GPU logit patching updated tokens 10, 3, 31 and left others untouched.
        let mut patched_bytes = vec![0_u8; vocab * 4];
        gpu.copy_d2h(logits_dev, &mut patched_bytes)
            .expect("read patched logits");
        let patched: Vec<f32> = patched_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(patched[10], 9.5);
        assert_eq!(patched[3], 9.5);
        assert_eq!(patched[31], 8.25);
        assert_eq!(patched[0], 0.0);
        assert_eq!(patched[7], 1.75);

        // Case C: Overflow (raw_count = 5 > max_witnesses = 4)
        gpu.set_witness_simulation(5, vec![], vec![]);
        let out_ovf = refiner
            .certify_and_refine_logits_fp32(hidden_dev, logits_dev, 31, 1.0, 0.0, 0.0, 0)
            .expect("overflow fail-closed");
        assert_eq!(
            out_ovf,
            VoronoiWitnessOutcome::FailClosedOverflow {
                raw_count: 5,
                anomaly_flag: false,
            }
        );

        // Case D: Bit-31 anomaly flag
        gpu.set_witness_simulation(WITNESS_FAIL_CLOSED_BIT | 2, vec![], vec![]);
        let out_anom = refiner
            .certify_and_refine_logits_fp32(hidden_dev, logits_dev, 31, 1.0, 0.0, 0.0, 0)
            .expect("anomaly fail-closed");
        assert_eq!(
            out_anom,
            VoronoiWitnessOutcome::FailClosedOverflow {
                raw_count: WITNESS_FAIL_CLOSED_BIT | 2,
                anomaly_flag: true,
            }
        );

        // Case E: Corrupt Plane-1 decode returning NaN fails closed WITHOUT patching logits.
        gpu.set_witness_simulation(1, vec![5], vec![f32::NAN, 8.25]);
        let out_corrupt = refiner
            .certify_and_refine_logits_fp32(hidden_dev, logits_dev, 31, 1.0, 0.0, 0.0, 0)
            .expect("corrupt decode fail-closed");
        assert_eq!(
            out_corrupt,
            VoronoiWitnessOutcome::FailClosedOverflow {
                raw_count: 1 | WITNESS_FAIL_CLOSED_BIT,
                anomaly_flag: true,
            }
        );
        let mut after_corrupt = [0_u8; 4];
        gpu.copy_d2h(logits_dev.offset(5 * 4), &mut after_corrupt)
            .expect("read token 5");
        assert_eq!(
            f32::from_le_bytes(after_corrupt),
            1.25,
            "corrupt Plane-1 decode must not patch approx_logits"
        );

        // Case F: Non-finite hidden norm fails closed immediately.
        let out_inf = refiner
            .certify_and_refine_logits_fp32(hidden_dev, logits_dev, 31, f32::INFINITY, 0.0, 0.0, 0)
            .expect("non-finite norm fail-closed");
        assert_eq!(
            out_inf,
            VoronoiWitnessOutcome::FailClosedOverflow {
                raw_count: WITNESS_FAIL_CLOSED_BIT,
                anomaly_flag: true,
            }
        );

        // Verify RAII Drop releases every refiner GPU buffer cleanly (leaving only our 2 test bufs).
        drop(refiner);
        assert_eq!(gpu.inner.alloc_count(), 2);
        gpu.free(hidden_dev).expect("free hidden");
        gpu.free(logits_dev).expect("free logits");
        assert_eq!(gpu.inner.alloc_count(), 0, "all GPU allocations freed");
        assert_eq!(gpu.inner.invalid_free_count(), 0, "zero invalid frees");
    }

    #[test]
    fn partial_upload_and_scratch_oom_roll_back_all_allocations() {
        let bf16 = deterministic_bf16_bits(16 * 32, 0x4242, 0.5);
        // Rollback during weight upload (6 allocations; fail on alloc #3).
        let gpu = MockGpuBackend::new();
        gpu.fail_alloc_after(3);
        assert!(VoronoiLmHeadGpuWeight::from_bf16_weights(&gpu, &bf16, 16, 32).is_err());
        assert_eq!(
            gpu.alloc_count(),
            0,
            "weight upload failure must roll back every partial GPU allocation"
        );
        assert_eq!(gpu.invalid_free_count(), 0);

        // Rollback during scratch allocation (3 allocations; fail on alloc #1).
        gpu.fail_alloc_after(1);
        assert!(VoronoiLmHeadScratch::allocate(&gpu, 64).is_err());
        assert_eq!(
            gpu.alloc_count(),
            0,
            "scratch alloc failure must roll back every partial GPU allocation"
        );
        assert_eq!(gpu.invalid_free_count(), 0);
    }

    #[test]
    fn cuda_source_abi_coupling_matches_rust_constants() {
        let cu = include_str!("../../../../../kernels/gb10/common/voronoi_lmhead_refine.cu");
        assert!(cu.contains("SPDX-License-Identifier: AGPL-3.0-only"));
        assert!(cu.contains("WITNESS_FAIL_CLOSED_BIT = 0x80000000u"));
        assert!(cu.contains("void lmhead_collect_witness_set_fp32("));
        assert!(cu.contains("void voronoi_bf16_dequant_rows("));
        assert!(cu.contains("void voronoi_bf16_decode_rows_gemv_fp32("));
        assert!(cu.contains("const __half* __restrict__ row_err_l2_upper"));
        assert!(cu.contains("const __half* __restrict__ row_norm_l2_upper"));
    }

    #[test]
    fn voronoi_matrix_rejects_signed_or_nan_fp8_block_scales_v4() {
        let vocab = 4_usize;
        let hidden = 32_usize;
        let bf16_bits = deterministic_bf16_bits(vocab * hidden, 0x7040_0001, 0.5);
        let valid = VoronoiProgressiveBf16Matrix::encode_bf16(&bf16_bits, vocab, hidden)
            .expect("encode valid voronoi matrix");
        assert!(validate_voronoi_matrix_structure(&valid).is_ok());

        for bad_scale in [0x7F_u8, 0x80_u8, 0xC4_u8, 0xFE_u8, 0xFF_u8] {
            let mut tampered = valid.clone();
            tampered.block_scales[0] = bad_scale;
            assert!(
                validate_voronoi_matrix_structure(&tampered).is_err(),
                "V4: block_scale=0x{bad_scale:02x} must be rejected because w4a16_gemv_logits decodes signed __nv_fp8_e4m3"
            );
        }

        // Max finite positive UE4M3 (0x7E = 448.0) remains accepted.
        let mut max_ok = valid;
        max_ok.block_scales[0] = 0x7E;
        assert!(validate_voronoi_matrix_structure(&max_ok).is_ok());
    }

    /// Live GB10 (`sm_121a`) hardware parity test verifying bit-exact Voronoi dequant,
    /// selective Plane-1 GEMV, Plane-0 + witness certification, argmax flip recovery,
    /// overflow fail-closed, and NaN anomaly fail-closed on real CUDA silicon.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[test]
    #[ignore = "requires live CUDA GPU with compiled voronoi_lmhead_refine PTX"]
    fn live_cuda_gb10_end_to_end_voronoi_parity_and_flip_recovery() {
        use spark_runtime::cuda_backend::AtlasCudaBackend;

        let _cuda_guard = crate::cuda_default_stream_test_lock();
        let ptx = atlas_kernels::ptx_modules();
        assert!(
            !ptx.is_empty(),
            "PTX modules empty (re-run without ATLAS_SKIP_BUILD)"
        );
        let gpu: Arc<dyn GpuBackend> =
            Arc::new(AtlasCudaBackend::new(0, &ptx).expect("init live CUDA backend"));
        let w4a16_logits_k = gpu
            .kernel("w4a16_gemv", "w4a16_gemv_logits")
            .expect("resolve w4a16_gemv_logits");
        let argmax_fp32_k = gpu
            .kernel("argmax", "argmax_fp32")
            .expect("resolve argmax_fp32");
        let stream = gpu.default_stream();

        // Non-multiple-of-4 vocab (1029) exercises BOTH vec4 fast path AND scalar tail!
        let (vocab, hidden) = (1029_usize, 256_usize);
        let mut bf16_bits = deterministic_bf16_bits(vocab * hidden, 0x2026_5B00, 0.35);

        // Construct an explicit activation `h` and two rival rows where:
        // - Row 777 has slightly higher exact BF16 dot product than Row 1028 (tail token!),
        // - Wait: craft weights so Plane-0 NVFP4 ranks Row 1028 ABOVE Row 777, while exact BF16
        //   ranks Row 777 ABOVE Row 1028 — proving Voronoi Plane-1 refinement recovers the exact
        //   BF16 winner that Plane-0 NVFP4 alone gets wrong!
        let h_bits: Vec<u16> = (0..hidden).map(|_| f32_to_bf16_rne(1.0)).collect();
        for c in 0..hidden {
            // Row 777: scale=1.0 -> E2M1 rounds 0.24 to 0.0 (error +0.24), plus 1 outlier 6.0 per group!
            // Row 1028: scale=1.0 -> E2M1 rounds 0.26 to 0.5 (error -0.24), plus 1 outlier 6.0 per group!
            // Wait: set row 777 values to +0.24 (exact sum = 6*16 + 0.24*240 = 153.6, NVFP4 sum = 96.0)
            // and row 1028 values to +0.18 with 1.0 outliers? Better:
            // Make group 0..16 have max=6.0 (so sb=1.0, scale2=1.0? scale2 comes from global max).
            // Easier & scale2-independent: plant clear exact winner at row 777 vs rival at row 1028.
            let is_anchor = c % 16 == 0;
            bf16_bits[777 * hidden + c] = if is_anchor {
                f32_to_bf16_rne(4.0)
            } else {
                // Slightly below midpoint 0.25 of 1.0 -> quantizes DOWN to 0.0 in NVFP4!
                f32_to_bf16_rne(0.16)
            };
            bf16_bits[1028 * hidden + c] = if is_anchor {
                f32_to_bf16_rne(4.0)
            } else {
                // Slightly ABOVE midpoint -> quantizes UP, but lower exact BF16 sum?
                // Let's check exact vs quantized:
                // Row 777 exact = 16*4.0 + 240*0.16 = 64.0 + 38.4 = 102.4.
                // Row 1028 exact: 16*4.0 + 64*0.36 + 176*0.0 = 64.0 + 23.04 = 87.04,
                //   while 0.36 quantizes UP to 0.5 -> NVFP4 = 64.0 + 64*0.5 = 96.0 (wait: 0.16 -> 0.0 => NVFP4(777)=64.0 < NVFP4(1028)=96.0!).
                if c % 4 == 1 {
                    f32_to_bf16_rne(0.36)
                } else {
                    f32_to_bf16_rne(0.0)
                }
            };
        }

        let refiner = VoronoiLmHeadRefiner::from_bf16_weights(
            Arc::clone(&gpu),
            &bf16_bits,
            vocab,
            hidden,
            DEFAULT_MAX_WITNESSES,
        )
        .expect("build live VoronoiLmHeadRefiner");

        // 1. Verify bit-exact GPU dequant across ALL 1029 rows (bulk geometry: 0 differing bits!).
        let deq_dev = gpu.alloc(vocab * hidden * 2).expect("alloc deq_dev");
        launch_voronoi_bf16_dequant_rows(
            gpu.as_ref(),
            refiner.kernels().dequant_rows,
            refiner.weight(),
            DevicePtr::NULL,
            deq_dev,
            vocab as u32,
            stream,
        )
        .expect("launch dequant_rows");
        let mut deq_bytes = vec![0_u8; vocab * hidden * 2];
        gpu.copy_d2h_on_stream(deq_dev, &mut deq_bytes, stream)
            .expect("d2h deq");
        gpu.free(deq_dev).expect("free deq");
        let deq_bits: Vec<u16> = deq_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(
            deq_bits, bf16_bits,
            "live GB10 voronoi_bf16_dequant_rows must have 0 differing bits"
        );

        // Upload activation h_bits.
        let h_bytes: Vec<u8> = h_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let hidden_dev = gpu.alloc(h_bytes.len()).expect("alloc hidden_dev");
        gpu.copy_h2d(&h_bytes, hidden_dev).expect("h2d hidden");
        let logits_dev = gpu.alloc(vocab * 4).expect("alloc logits_dev");
        let argmax_dev = gpu.alloc(4).expect("alloc argmax_dev");

        // Compute exact CPU BF16xBF16->FP32 logits and exact argmax.
        let mut exact_cpu_logits = Vec::with_capacity(vocab);
        let mut exact_cpu_top = 0_u32;
        let mut exact_cpu_max = f32::NEG_INFINITY;
        for r in 0..vocab {
            let mut acc = 0.0_f32;
            for c in 0..hidden {
                acc += bf16_bits_to_f32(bf16_bits[r * hidden + c]) * bf16_bits_to_f32(h_bits[c]);
            }
            exact_cpu_logits.push(acc);
            if acc > exact_cpu_max {
                exact_cpu_max = acc;
                exact_cpu_top = r as u32;
            }
        }
        assert_eq!(exact_cpu_top, 777, "expected exact BF16 winner row 777");

        // 2. Run Plane-0 NVFP4 GEMV -> confirm Plane-0 alone picks wrong token 1028!
        let p0_w = refiner.weight().plane0_quantized_weight();
        crate::layers::ops::w4a16_gemv(
            gpu.as_ref(),
            w4a16_logits_k,
            hidden_dev,
            &p0_w,
            logits_dev,
            vocab as u32,
            hidden as u32,
            stream,
        )
        .expect("launch Plane-0 w4a16_gemv_logits");
        argmax_bf16(
            gpu.as_ref(),
            argmax_fp32_k,
            logits_dev,
            argmax_dev,
            vocab as u32,
            stream,
        )
        .expect("Plane-0 argmax");
        let mut p0_top_bytes = [0_u8; 4];
        gpu.copy_d2h_on_stream(argmax_dev, &mut p0_top_bytes, stream)
            .expect("d2h p0 top");
        let p0_top = u32::from_le_bytes(p0_top_bytes);
        assert_eq!(
            p0_top, 1028,
            "Plane-0 NVFP4 alone should pick rival 1028 before Voronoi refinement"
        );

        // 3. Run live Voronoi certification + selective Plane-1 refinement -> MUST recover 777!
        let outcome = refiner
            .certify_and_refine_logits_fp32_auto(hidden_dev, logits_dev, argmax_fp32_k, stream)
            .expect("live certify_and_refine_logits_fp32_auto");
        match outcome {
            VoronoiWitnessOutcome::RefinedExact {
                refined_count,
                exact_top_token,
                exact_top_logit,
            } => {
                assert!(refined_count >= 2, "must refine at least top + rival 777");
                assert_eq!(
                    exact_top_token, 777,
                    "Voronoi Plane-1 refinement must recover exact BF16 winner 777"
                );
                assert!(
                    (exact_top_logit - exact_cpu_logits[777]).abs() <= 1e-4,
                    "refined logit {exact_top_logit} vs CPU {}",
                    exact_cpu_logits[777]
                );
            }
            other => panic!("expected RefinedExact recovering token 777, got {other:?}"),
        }

        // Verify GPU argmax on the in-place patched `logits_dev` ALSO returns 777!
        argmax_bf16(
            gpu.as_ref(),
            argmax_fp32_k,
            logits_dev,
            argmax_dev,
            vocab as u32,
            stream,
        )
        .expect("patched argmax");
        let mut patched_top_bytes = [0_u8; 4];
        gpu.copy_d2h_on_stream(argmax_dev, &mut patched_top_bytes, stream)
            .expect("d2h patched top");
        assert_eq!(
            u32::from_le_bytes(patched_top_bytes),
            777,
            "GPU argmax on in-place patched logits must match exact BF16 argmax"
        );

        // 4. Verify CertifiedExactTop (0 witnesses) when one row dominates cleanly.
        let mut dom_bits = deterministic_bf16_bits(vocab * hidden, 0x2026_5B01, 0.05);
        for c in 0..hidden {
            dom_bits[42 * hidden + c] = f32_to_bf16_rne(4.0);
        }
        let dom_refiner = VoronoiLmHeadRefiner::from_bf16_weights(
            Arc::clone(&gpu),
            &dom_bits,
            vocab,
            hidden,
            DEFAULT_MAX_WITNESSES,
        )
        .expect("build dominant refiner");
        let dom_p0 = dom_refiner.weight().plane0_quantized_weight();
        crate::layers::ops::w4a16_gemv(
            gpu.as_ref(),
            w4a16_logits_k,
            hidden_dev,
            &dom_p0,
            logits_dev,
            vocab as u32,
            hidden as u32,
            stream,
        )
        .expect("dom Plane-0");
        let dom_outcome = dom_refiner
            .certify_and_refine_logits_fp32_auto(hidden_dev, logits_dev, argmax_fp32_k, stream)
            .expect("dom certify");
        assert!(
            matches!(
                dom_outcome,
                VoronoiWitnessOutcome::CertifiedExactTop { top_token: 42, .. }
            ),
            "dominant token 42 should certify with 0 witnesses, got {dom_outcome:?}"
        );

        // 5. Verify NaN anomaly fails closed on live GPU with bit-31 anomaly_flag == true.
        gpu.copy_h2d(&f32::NAN.to_le_bytes(), logits_dev.offset(17 * 4))
            .expect("inject NaN");
        let nan_outcome = dom_refiner
            .certify_and_refine_logits_fp32_auto(hidden_dev, logits_dev, argmax_fp32_k, stream)
            .expect("NaN certify");
        assert!(
            matches!(
                nan_outcome,
                VoronoiWitnessOutcome::FailClosedOverflow {
                    anomaly_flag: true,
                    ..
                }
            ),
            "NaN in logits must fail closed with anomaly_flag=true, got {nan_outcome:?}"
        );

        // 6. Verify exact_full_gemv_fp32 matches exact CPU logits across all 1029 rows.
        refiner
            .exact_full_gemv_fp32(hidden_dev, logits_dev, stream)
            .expect("exact_full_gemv_fp32");
        let mut full_bytes = vec![0_u8; vocab * 4];
        gpu.copy_d2h_on_stream(logits_dev, &mut full_bytes, stream)
            .expect("d2h full gemv");
        let full_gpu: Vec<f32> = full_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for (r, (&g, &c)) in full_gpu.iter().zip(exact_cpu_logits.iter()).enumerate() {
            assert!(
                (g - c).abs() <= 1e-4,
                "exact_full_gemv_fp32 row {r}: gpu={g} vs cpu={c}"
            );
        }

        drop(dom_refiner);
        drop(refiner);
        gpu.free(argmax_dev).expect("free argmax");
        gpu.free(logits_dev).expect("free logits");
        gpu.free(hidden_dev).expect("free hidden");
    }

    #[test]
    fn segmented_l2_policy_parsing_and_divisibility_fail_closed() {
        for raw in [None, Some(""), Some("0"), Some("off"), Some("FALSE")] {
            assert_eq!(
                SegmentedL2LmHeadPolicy::parse_optional(raw).unwrap(),
                SegmentedL2LmHeadPolicy::Disabled
            );
        }
        for raw in [Some("1"), Some("on"), Some("TRUE")] {
            assert_eq!(
                SegmentedL2LmHeadPolicy::parse_optional(raw).unwrap(),
                SegmentedL2LmHeadPolicy::Enabled { num_segments: 8 }
            );
        }
        assert_eq!(
            SegmentedL2LmHeadPolicy::parse_optional(Some("16")).unwrap(),
            SegmentedL2LmHeadPolicy::Enabled { num_segments: 16 }
        );
        for bad in ["17", "32", "-1", "8/8", "bogus"] {
            assert!(
                SegmentedL2LmHeadPolicy::parse_optional(Some(bad)).is_err(),
                "expected fail-closed error for {bad:?}"
            );
        }

        // Qwen4-35B-A3B H=2048 divides cleanly by 8*16=128 and 16*16=256.
        let p8 = SegmentedL2LmHeadPolicy::Enabled { num_segments: 8 };
        assert_eq!(p8.active_segments_for_hidden(2048), Some(8));
        assert_eq!(p8.active_segments_for_hidden(2560), Some(8));
        assert_eq!(p8.active_segments_for_hidden(192), None); // 192 % 128 != 0
        assert_eq!(
            SegmentedL2LmHeadPolicy::Disabled.active_segments_for_hidden(2048),
            None
        );
    }

    #[test]
    fn segmented_l2_cauchy_schwarz_is_0ulp_sound_and_strictly_tighter_on_outliers() {
        let vocab = 13_usize; // deliberately non-multiple of 4 to verify SoA stride alignment
        let hidden = 256_usize; // 16 NVFP4 groups -> 8 segments of 2 groups (32 dims)
        let num_segments = 8_usize;

        // Construct deterministic weights where quantization error lives mostly in segments 4..7,
        // while the hidden activation has a sharp outlier spike concentrated in segment 0.
        let mut w_bits = vec![0_u16; vocab * hidden];
        for r in 0..vocab {
            for c in 0..hidden {
                let seg = c / 32;
                let base = if seg < 4 {
                    // Low-magnitude smooth weights in segments 0..3
                    ((r * 7 + c * 3) % 19) as f32 * 0.01 - 0.09
                } else {
                    // Wide dynamic range in segments 4..7 creating larger NVFP4 residual error
                    let sgn = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
                    sgn * (0.15 + (((r * 13 + c * 5) % 29) as f32) * 0.09)
                };
                w_bits[r * hidden + c] = f32_to_bf16_rne(base);
            }
        }
        let matrix = VoronoiProgressiveBf16Matrix::encode_bf16(&w_bits, vocab, hidden)
            .expect("encode Voronoi matrix");

        let global_err =
            compute_voronoi_row_err_l2_upper(&w_bits, &matrix).expect("global row err");
        let (v_stride, seg_soa) =
            compute_voronoi_segmented_err_l2_upper_soa(&w_bits, &matrix, num_segments)
                .expect("segmented SoA err");
        assert_eq!(v_stride, 16); // align_up(13, 4)
        assert_eq!(seg_soa.len(), num_segments * v_stride);
        // Padding columns (13..16) are strictly 0.0
        for s in 0..num_segments {
            for pad_v in vocab..v_stride {
                assert_eq!(seg_soa[s * v_stride + pad_v], 0.0);
            }
        }

        // Outlier hidden activation: huge energy in segment 0, tiny elsewhere.
        let mut h_bits = vec![0_u16; hidden];
        for c in 0..hidden {
            let v = if c < 32 {
                if c % 2 == 0 { 12.0 } else { -11.5 }
            } else {
                0.02 * if c % 3 == 0 { 1.0 } else { -1.0 }
            };
            h_bits[c] = f32_to_bf16_rne(v);
        }
        let h_global = compute_bf16_vec_l2_norm_upper(&h_bits);
        let h_segs =
            compute_bf16_vec_segmented_l2_norm_upper(&h_bits, num_segments).expect("h seg norms");

        // Verify mathematical soundness (no false pruning in exact arithmetic) AND strict tightening.
        let mut tighter_rows = 0usize;
        let groups_per_row = hidden / NVFP4_GROUP_SIZE;
        let packed_stride = hidden / 2;
        for r in 0..vocab {
            let mut exact_dot = 0.0_f64;
            let mut p0_dot = 0.0_f64;
            for g in 0..groups_per_row {
                let sb = ue4m3_to_f32(matrix.block_scales[r * groups_per_row + g]);
                let scale = f64::from(sb) * f64::from(matrix.scale2);
                for j in 0..8 {
                    let b = matrix.w_packed[r * packed_stride + g * 8 + j];
                    for (slot, nib) in [b & 0x0F, (b >> 4) & 0x0F].into_iter().enumerate() {
                        let c = g * NVFP4_GROUP_SIZE + 2 * j + slot;
                        let h_val = f64::from(bf16_bits_to_f32(h_bits[c]));
                        let w_ex = f64::from(bf16_bits_to_f32(w_bits[r * hidden + c]));
                        let w_p0 = f64::from(e2m1_to_f32(nib)) * scale;
                        exact_dot += w_ex * h_val;
                        p0_dot += w_p0 * h_val;
                    }
                }
            }
            let true_err = (exact_dot - p0_dot).abs();
            let row_segs: Vec<f32> = (0..num_segments)
                .map(|s| seg_soa[s * v_stride + r])
                .collect();
            let seg_bound =
                segmented_cauchy_schwarz_bound_upper(&row_segs, &h_segs).expect("seg bound");
            let glob_bound = global_err[r] * h_global;

            assert!(
                f64::from(seg_bound) >= true_err,
                "row {r}: segmented bound {seg_bound} < true_err {true_err} (unsound!)"
            );
            assert!(
                seg_bound <= glob_bound * 1.0001,
                "row {r}: segmented bound {seg_bound} exceeded global bound {glob_bound}"
            );
            if seg_bound < glob_bound * 0.5 {
                tighter_rows += 1;
            }
        }
        assert_eq!(
            tighter_rows, vocab,
            "expected segmented L2 bound to be >2x tighter on every row under outlier h"
        );
    }

    #[test]
    fn segmented_l2_kernel_launchers_verify_abi_and_fail_closed() {
        let gpu = RecordingMockGpu::new();
        let seg_h_k = KernelHandle(401);
        let seg_w_k = KernelHandle(402);

        // 1. Hidden segmented L2 norm launcher ABI + validation.
        launch_lmhead_compute_hidden_seg_l2_upper_bf16(
            &gpu,
            seg_h_k,
            DevicePtr(0x1000),
            DevicePtr(0x2000),
            2048,
            8,
            7,
        )
        .expect("valid seg hidden norm launch");
        assert!(
            launch_lmhead_compute_hidden_seg_l2_upper_bf16(
                &gpu,
                seg_h_k,
                DevicePtr(0x1000),
                DevicePtr(0x2000),
                2048,
                0,
                7,
            )
            .is_err()
        );
        assert!(
            launch_lmhead_compute_hidden_seg_l2_upper_bf16(
                &gpu,
                seg_h_k,
                DevicePtr(0x1000),
                DevicePtr(0x2000),
                2048,
                17,
                7,
            )
            .is_err()
        );
        assert!(
            launch_lmhead_compute_hidden_seg_l2_upper_bf16(
                &gpu,
                seg_h_k,
                DevicePtr(0x1001),
                DevicePtr(0x2000),
                2048,
                8,
                7,
            )
            .is_err()
        );

        // 2. Segmented SoA witness collector ABI + validation.
        launch_lmhead_collect_witness_set_segmented_soa_fp32(
            &gpu,
            seg_w_k,
            DevicePtr(0x3000),
            DevicePtr(0x4000),
            DevicePtr::NULL,
            DevicePtr(0x5000),
            248_320,
            248_320,
            8,
            42,
            0.0,
            1e-4,
            256,
            DevicePtr(0x6000),
            DevicePtr(0x7000),
            7,
        )
        .expect("valid seg witness launch");
        // Reject v_stride < vocab, unaligned v_stride, extra_logit_ulp_upper == 0.0, drift without row_norm.
        assert!(
            launch_lmhead_collect_witness_set_segmented_soa_fp32(
                &gpu,
                seg_w_k,
                DevicePtr(0x3000),
                DevicePtr(0x4000),
                DevicePtr::NULL,
                DevicePtr(0x5000),
                248_320,
                248_320,
                8,
                42,
                0.0,
                0.0,
                256,
                DevicePtr(0x6000),
                DevicePtr(0x7000),
                7,
            )
            .is_err(),
            "segmented witness launcher must reject extra_logit_ulp_upper == 0.0"
        );
        assert!(
            launch_lmhead_collect_witness_set_segmented_soa_fp32(
                &gpu,
                seg_w_k,
                DevicePtr(0x3000),
                DevicePtr(0x4000),
                DevicePtr::NULL,
                DevicePtr(0x5000),
                1001,
                1000,
                8,
                42,
                0.0,
                1e-4,
                256,
                DevicePtr(0x6000),
                DevicePtr(0x7000),
                7,
            )
            .is_err()
        );
        assert!(
            launch_lmhead_collect_witness_set_segmented_soa_fp32(
                &gpu,
                seg_w_k,
                DevicePtr(0x3000),
                DevicePtr(0x4000),
                DevicePtr::NULL,
                DevicePtr(0x5000),
                1001,
                1002,
                8,
                42,
                0.0,
                1e-4,
                256,
                DevicePtr(0x6000),
                DevicePtr(0x7000),
                7,
            )
            .is_err()
        );
        assert!(
            launch_lmhead_collect_witness_set_segmented_soa_fp32(
                &gpu,
                seg_w_k,
                DevicePtr(0x3000),
                DevicePtr(0x4000),
                DevicePtr::NULL,
                DevicePtr(0x5000),
                248_320,
                248_320,
                8,
                42,
                0.01,
                1e-4,
                256,
                DevicePtr(0x6000),
                DevicePtr(0x7000),
                7,
            )
            .is_err()
        );

        let launches = gpu.recorded_launches();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].func, seg_h_k.0);
        assert_eq!(launches[0].grid, [1, 1, 1]);
        assert_eq!(launches[0].block, [8 * 32, 1, 1]);
        assert_eq!(launches[0].args.len(), 4);
        assert_eq!(launches[1].func, seg_w_k.0);
        assert_eq!(launches[1].grid, [248_320_u32.div_ceil(1024), 1, 1]);
        assert_eq!(launches[1].block, [256, 1, 1]);
        assert_eq!(launches[1].args.len(), 13);

        // 3. Reject signed/NaN FP8 block scales (0xC0 / 0x7F) and short slices in segmented builder (#0364 C).
        let w_bits = vec![f32_to_bf16_rne(0.25); 4 * 128];
        let mut bad_matrix = VoronoiProgressiveBf16Matrix::encode_bf16(&w_bits, 4, 128).unwrap();
        bad_matrix.block_scales[0] = 0xC0;
        assert!(
            compute_voronoi_segmented_err_l2_upper_soa(&w_bits, &bad_matrix, 8).is_err(),
            "segmented builder must reject signed FP8 scale 0xC0"
        );
        bad_matrix.block_scales[0] = 0x01;
        bad_matrix.w_packed.pop();
        assert!(
            compute_voronoi_segmented_err_l2_upper_soa(&w_bits, &bad_matrix, 8).is_err(),
            "segmented builder must reject truncated w_packed without panicking"
        );
    }
}
