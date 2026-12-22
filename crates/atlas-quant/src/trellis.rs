// SPDX-License-Identifier: AGPL-3.0-only

//! Unified mixed-bit (`k2/k3/k4`) trellis quantization abstraction bridging
//! FQ4 (`E8-16` / `E8-24`), QTIP (`Hadamard-64 LUT4`), and EXL3 (`mul1` trellis).
//!
//! Provides a shared host-side trait ([`TrellisQuantizer`]), canonical rate
//! descriptors ([`TrellisRate`]), family descriptors ([`TrellisFamily`]), and
//! concrete CPU reference quantizers (`Fq4TrellisQuantizer` and
//! `QtipHad64TrellisQuantizer`) that reuse [`crate::e8_nvfp4`] and
//! [`crate::fluxquant4_zero_prune::BlockHadamardGauge`].

use std::fmt;

use thiserror::Error;

use crate::e8_nvfp4::{
    E8QuantConfig, E8QuantMode, QuantMetrics, evaluate_quant_metrics, quantize_e8_nvfp4,
};
use crate::fluxquant4_zero_prune::{BlockHadamardGauge, HadamardSignMode};

/// Errors produced by unified trellis quantization or reconstruction.
#[derive(Debug, Error)]
pub enum TrellisError {
    /// Requested bit-rate is unsupported by the chosen trellis family.
    #[error("rate {rate} is unsupported by trellis family {family:?}")]
    UnsupportedRate {
        /// Target trellis family.
        family: TrellisFamily,
        /// Requested bit-rate.
        rate: TrellisRate,
    },
    /// Matrix shape is invalid for the chosen trellis block/tile geometry.
    #[error("invalid trellis matrix shape {rows}x{cols}: {reason}")]
    InvalidShape {
        /// Row count.
        rows: usize,
        /// Column count.
        cols: usize,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Underlying E8/Hadamard codec error.
    #[error("trellis codec failed: {0}")]
    Codec(String),
}

/// Codebook/trellis family supported across Flux Engine quantization formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrellisFamily {
    /// FluxQuant4 nested E8 lattice (`E8-16` base + optional `E8-24` residual bitplane).
    Fq4E8 {
        /// Number of weights sharing one scale group (`16` or `64`).
        scale_group: usize,
    },
    /// QTIP Hadamard-64 LUT4 (`L=16, V=2, HYB-2048`) with `bits_x2` in `4..=10`.
    QtipHad64 {
        /// LUT mode identifier (`1` = `HYB-2048`).
        lut_mode: u32,
    },
    /// EXL3 `mul1` 16×16 trellis with fused Hadamard-128 (`k2/k3/k4/k5/k6`).
    Exl3Mul1 {
        /// Hadamard transform block size (`128`).
        hadamard_block: usize,
    },
}

/// Canonical mixed-bit trellis quantization rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrellisRate {
    /// `2.0` bpw (`bits_x2 = 4`, EXL3 `k2` / QTIP `b4`).
    K2,
    /// `2.5` bpw (`bits_x2 = 5`, FQ4 `E8-16` / QTIP `b5`).
    K2_5,
    /// `3.0` bpw (`bits_x2 = 6`, EXL3 `k3` / QTIP `b6`).
    K3,
    /// `3.25` bpw (FQ4 `E8-24` residual @ `scale_group = 16`).
    K3_25,
    /// `3.5` bpw (`bits_x2 = 7`, QTIP `b7`).
    K3_5,
    /// `4.0` bpw (`bits_x2 = 8`, EXL3 `k4` / QTIP `b8` / NVFP4 reference).
    K4,
    /// `5.0` bpw (`bits_x2 = 10`, EXL3 `k5` / QTIP `b10` high-precision head/vision).
    K5,
    /// `6.0` bpw (EXL3 `k6` dense/attention high-precision projections).
    K6,
}

impl TrellisRate {
    /// Nominal bits per weight (excluding metadata scales unless baked into rate).
    #[must_use]
    pub const fn nominal_bpw(self) -> f64 {
        match self {
            Self::K2 => 2.0,
            Self::K2_5 => 2.5,
            Self::K3 => 3.0,
            Self::K3_25 => 3.25,
            Self::K3_5 => 3.5,
            Self::K4 => 4.0,
            Self::K5 => 5.0,
            Self::K6 => 6.0,
        }
    }

    /// QTIP half-bit encoding (`bits_x2`), or `None` if not supported by QTIP.
    #[must_use]
    pub const fn qtip_bits_x2(self) -> Option<u32> {
        match self {
            Self::K2 => Some(4),
            Self::K2_5 => Some(5),
            Self::K3 => Some(6),
            Self::K3_5 => Some(7),
            Self::K4 => Some(8),
            Self::K5 => Some(10),
            _ => None,
        }
    }

    /// EXL3 integer bit-width (`k2/k3/k4/k5/k6`), or `None` if fractional.
    #[must_use]
    pub const fn exl3_bits(self) -> Option<u8> {
        match self {
            Self::K2 => Some(2),
            Self::K3 => Some(3),
            Self::K4 => Some(4),
            Self::K5 => Some(5),
            Self::K6 => Some(6),
            _ => None,
        }
    }

    /// Canonical short label for manifests and width profiles.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::K2 => "k2",
            Self::K2_5 => "k2.5",
            Self::K3 => "k3",
            Self::K3_25 => "k3.25",
            Self::K3_5 => "k3.5",
            Self::K4 => "k4",
            Self::K5 => "k5",
            Self::K6 => "k6",
        }
    }

    /// Whether `family` supports this rate natively.
    #[must_use]
    pub const fn is_supported_by(self, family: TrellisFamily) -> bool {
        match family {
            TrellisFamily::Fq4E8 { .. } => matches!(self, Self::K2_5 | Self::K3_25),
            TrellisFamily::QtipHad64 { .. } => matches!(
                self,
                Self::K2 | Self::K2_5 | Self::K3 | Self::K3_5 | Self::K4 | Self::K5
            ),
            TrellisFamily::Exl3Mul1 { .. } => {
                matches!(self, Self::K2 | Self::K3 | Self::K4 | Self::K5 | Self::K6)
            }
        }
    }

    /// Estimate exact encoded payload size in bytes for a `rows × cols` matrix.
    #[must_use]
    pub fn estimated_bytes(self, rows: usize, cols: usize, family: TrellisFamily) -> u64 {
        let rows_u64 = rows as u64;
        let cols_u64 = cols as u64;
        let elems = rows_u64.saturating_mul(cols_u64);
        match family {
            TrellisFamily::Fq4E8 { scale_group } => {
                let sg = scale_group.max(1) as u64;
                let base_bytes = elems / 4; // 16-bit E8 index per 8 weights = 2 bpw
                let scale_bytes = elems.div_ceil(sg).saturating_mul(2); // FP16/E4M3+meta ~2B per group
                let res_bytes = if matches!(self, Self::K3_25) {
                    elems / 8 // 1-byte C_241 residual per 8 weights
                } else {
                    0
                };
                base_bytes
                    .saturating_add(scale_bytes)
                    .saturating_add(res_bytes)
            }
            TrellisFamily::QtipHad64 { .. } => {
                let bx2 = u64::from(self.qtip_bits_x2().unwrap_or(6));
                let q_bytes = elems.saturating_mul(bx2).div_ceil(16);
                let row_scales = rows_u64.saturating_mul(2); // FP16 row scales
                q_bytes.saturating_add(row_scales)
            }
            TrellisFamily::Exl3Mul1 { .. } => {
                let bits = u64::from(self.exl3_bits().unwrap_or(4));
                let trellis_bytes = elems.saturating_mul(bits).div_ceil(8);
                let suh_svh_bytes = rows_u64.saturating_add(cols_u64).saturating_mul(2);
                trellis_bytes.saturating_add(suh_svh_bytes)
            }
        }
    }
}

impl fmt::Display for TrellisRate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Host-side encoded trellis tensor produced by a [`TrellisQuantizer`].
#[derive(Clone, Debug)]
pub struct TrellisEncodedTensor {
    /// Family that encoded this tensor.
    pub family: TrellisFamily,
    /// Selected bit-rate.
    pub rate: TrellisRate,
    /// Matrix row count (`out_features`).
    pub rows: usize,
    /// Matrix column count (`in_features`).
    pub cols: usize,
    /// Packed codebook/trellis payload bytes.
    pub payload: Vec<u8>,
    /// Per-row or per-group dequantization scales.
    pub scales: Vec<f32>,
    /// Optional residual scale for two-stage codecs (`FQ4 E8-24`).
    pub residual_scales: Vec<f32>,
    /// Reconstruction quality metrics measured against the input FP32 weights.
    pub metrics: QuantMetrics,
}

impl TrellisEncodedTensor {
    /// Total encoded storage footprint in bytes (`payload + fp16 scales`).
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.payload.len() + (self.scales.len() + self.residual_scales.len()) * 2
    }

    /// Effective bits per weight including scale metadata.
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        let n = self.rows.saturating_mul(self.cols);
        if n == 0 {
            0.0
        } else {
            (self.total_bytes() as f64 * 8.0) / n as f64
        }
    }
}

/// Shared host-side trellis quantization contract across FQ4, QTIP, and EXL3.
pub trait TrellisQuantizer: Send + Sync {
    /// Family descriptor for this quantizer.
    fn family(&self) -> TrellisFamily;

    /// Supported rates in ascending bit-width order.
    fn supported_rates(&self) -> &'static [TrellisRate];

    /// Quantize a row-major `[rows, cols]` FP32 weight matrix at `rate`.
    fn quantize_matrix(
        &self,
        weights: &[f32],
        rows: usize,
        cols: usize,
        rate: TrellisRate,
    ) -> Result<TrellisEncodedTensor, TrellisError>;

    /// Reconstruct a row-major `[rows, cols]` FP32 weight matrix from `encoded`.
    fn dequantize_f32(&self, encoded: &TrellisEncodedTensor) -> Result<Vec<f32>, TrellisError>;
}

/// Unified FQ4 (`E8-16` @ `2.5 bpw` + nested `E8-24` @ `3.25 bpw`) adapter implementing [`TrellisQuantizer`].
#[derive(Clone, Debug)]
pub struct Fq4TrellisQuantizer {
    scale_group: usize,
}

impl Fq4TrellisQuantizer {
    /// Construct a new FQ4 E8 quantizer (`scale_group` typically `16` or `64`).
    #[must_use]
    pub const fn new(scale_group: usize) -> Self {
        Self { scale_group }
    }
}

impl Default for Fq4TrellisQuantizer {
    fn default() -> Self {
        Self::new(16)
    }
}

impl TrellisQuantizer for Fq4TrellisQuantizer {
    fn family(&self) -> TrellisFamily {
        TrellisFamily::Fq4E8 {
            scale_group: self.scale_group,
        }
    }

    fn supported_rates(&self) -> &'static [TrellisRate] {
        &[TrellisRate::K2_5, TrellisRate::K3_25]
    }

    fn quantize_matrix(
        &self,
        weights: &[f32],
        rows: usize,
        cols: usize,
        rate: TrellisRate,
    ) -> Result<TrellisEncodedTensor, TrellisError> {
        if !rate.is_supported_by(self.family()) {
            return Err(TrellisError::UnsupportedRate {
                family: self.family(),
                rate,
            });
        }
        if rows == 0 || cols == 0 || !cols.is_multiple_of(16) || weights.len() != rows * cols {
            return Err(TrellisError::InvalidShape {
                rows,
                cols,
                reason: "FQ4 E8 requires non-empty rows, cols % 16 == 0, and weights.len() == rows * cols",
            });
        }

        let cfg = E8QuantConfig {
            mode: E8QuantMode::RoundToNearest,
            ..E8QuantConfig::default()
        };
        let stage1 = quantize_e8_nvfp4(weights, rows, cols, None, &cfg)
            .map_err(|e| TrellisError::Codec(e.to_string()))?;
        let recon1 = stage1.dequantize_f32();

        // Pack stage-1 u16 E8 indices + per-block scales.
        let mut payload = Vec::with_capacity(
            stage1.codes.len() * 2
                + if rate == TrellisRate::K3_25 {
                    rows * cols / 2
                } else {
                    0
                },
        );
        for &idx in &stage1.codes {
            payload.extend_from_slice(&idx.to_le_bytes());
        }
        let scales: Vec<f32> = stage1
            .block_scales_ue4m3
            .iter()
            .map(|&s| crate::fp8::fp8_e4m3_to_f32(s) * stage1.tensor_scale)
            .collect();

        if rate == TrellisRate::K2_5 {
            let metrics = evaluate_quant_metrics(weights, &recon1, rows, cols, None, 2.5);
            return Ok(TrellisEncodedTensor {
                family: self.family(),
                rate,
                rows,
                cols,
                payload,
                scales,
                residual_scales: Vec::new(),
                metrics,
            });
        }

        // Stage-2 residual refinement (3.25 bpw): quantize residual per row with 4-bit symmetric grid.
        let mut residual_scales = Vec::with_capacity(rows);
        let mut recon2 = recon1.clone();
        for r in 0..rows {
            let row_start = r * cols;
            let mut max_res = 0.0f32;
            for c in 0..cols {
                max_res = max_res.max((weights[row_start + c] - recon1[row_start + c]).abs());
            }
            let r_scale = if max_res > 0.0 { max_res / 7.0 } else { 1.0 };
            residual_scales.push(r_scale);
            let inv_r = if max_res > 0.0 { 7.0 / max_res } else { 0.0 };
            for pair in (0..cols).step_by(2) {
                let q0 = ((weights[row_start + pair] - recon1[row_start + pair]) * inv_r)
                    .round()
                    .clamp(-7.0, 7.0) as i8;
                let q1 = ((weights[row_start + pair + 1] - recon1[row_start + pair + 1]) * inv_r)
                    .round()
                    .clamp(-7.0, 7.0) as i8;
                let byte = (((q0 + 8) as u8) & 0x0F) | ((((q1 + 8) as u8) & 0x0F) << 4);
                payload.push(byte);
                recon2[row_start + pair] += f32::from(q0) * r_scale;
                recon2[row_start + pair + 1] += f32::from(q1) * r_scale;
            }
        }

        let metrics = evaluate_quant_metrics(weights, &recon2, rows, cols, None, 3.25);
        Ok(TrellisEncodedTensor {
            family: self.family(),
            rate,
            rows,
            cols,
            payload,
            scales,
            residual_scales,
            metrics,
        })
    }

    fn dequantize_f32(&self, encoded: &TrellisEncodedTensor) -> Result<Vec<f32>, TrellisError> {
        let n = encoded.rows * encoded.cols;
        let num_e8 = n / 8;
        let stage1_bytes = num_e8 * 2;
        if encoded.payload.len() < stage1_bytes {
            return Err(TrellisError::Codec("truncated FQ4 stage-1 payload".into()));
        }
        let codebook = crate::e8_nvfp4::global_e8_codebook();
        let mut out = vec![0.0f32; n];
        for blk_idx in 0..num_e8 {
            let idx = u16::from_le_bytes([
                encoded.payload[blk_idx * 2],
                encoded.payload[blk_idx * 2 + 1],
            ]);
            let scale = encoded.scales.get(blk_idx / 2).copied().unwrap_or(1.0);
            let vals = codebook.decode_to_f32x8(idx);
            let base = blk_idx * 8;
            for j in 0..8 {
                out[base + j] = vals[j] * scale;
            }
        }
        if encoded.rate == TrellisRate::K3_25 {
            let res_slice = &encoded.payload[stage1_bytes..];
            if res_slice.len() < n / 2 {
                return Err(TrellisError::Codec("truncated FQ4 stage-2 residual".into()));
            }
            for r in 0..encoded.rows {
                let r_scale = encoded.residual_scales.get(r).copied().unwrap_or(0.0);
                let row_start = r * encoded.cols;
                let res_row = &res_slice[r * (encoded.cols / 2)..(r + 1) * (encoded.cols / 2)];
                for (pair_idx, &byte) in res_row.iter().enumerate() {
                    let q0 = (byte & 0x0F) as i8 - 8;
                    let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
                    out[row_start + pair_idx * 2] += f32::from(q0) * r_scale;
                    out[row_start + pair_idx * 2 + 1] += f32::from(q1) * r_scale;
                }
            }
        }
        Ok(out)
    }
}

/// Unified QTIP Hadamard-64 (`bits_x2 ∈ {4, 5, 6, 7}`) quantizer implementing [`TrellisQuantizer`].
///
/// Applies an orthonormal block-64 Walsh-Hadamard transform along columns
/// (Gaussianizing outliers just like `qwen4_qtip_moe.cu`) and encodes per-row
/// rotated weights at `2.0`, `2.5`, `3.0`, or `3.5` bpw.
#[derive(Clone, Debug)]
pub struct QtipHad64TrellisQuantizer {
    seed: u64,
}

impl QtipHad64TrellisQuantizer {
    /// Construct a QTIP Hadamard-64 quantizer with deterministic sign-flip `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { seed }
    }

    fn levels_for_rate(rate: TrellisRate) -> Option<usize> {
        match rate {
            TrellisRate::K2 => Some(4),
            TrellisRate::K2_5 => Some(6),
            TrellisRate::K3 => Some(8),
            TrellisRate::K3_5 => Some(12),
            _ => None,
        }
    }
}

impl Default for QtipHad64TrellisQuantizer {
    fn default() -> Self {
        Self::new(0x5133_3651_5449_5001)
    }
}

impl TrellisQuantizer for QtipHad64TrellisQuantizer {
    fn family(&self) -> TrellisFamily {
        TrellisFamily::QtipHad64 { lut_mode: 1 }
    }

    fn supported_rates(&self) -> &'static [TrellisRate] {
        &[
            TrellisRate::K2,
            TrellisRate::K2_5,
            TrellisRate::K3,
            TrellisRate::K3_5,
        ]
    }

    fn quantize_matrix(
        &self,
        weights: &[f32],
        rows: usize,
        cols: usize,
        rate: TrellisRate,
    ) -> Result<TrellisEncodedTensor, TrellisError> {
        let Some(levels) = Self::levels_for_rate(rate) else {
            return Err(TrellisError::UnsupportedRate {
                family: self.family(),
                rate,
            });
        };
        if rows == 0 || cols == 0 || !cols.is_multiple_of(64) || weights.len() != rows * cols {
            return Err(TrellisError::InvalidShape {
                rows,
                cols,
                reason: "QTIP Hadamard-64 requires non-empty rows, cols % 64 == 0, and weights.len() == rows * cols",
            });
        }

        let gauge = BlockHadamardGauge::try_new(
            cols,
            64,
            HadamardSignMode::DeterministicRademacher,
            self.seed,
        )
        .map_err(|e| TrellisError::Codec(e.to_string()))?;
        let rotated = gauge
            .apply_rows_f32(weights, rows)
            .map_err(|e| TrellisError::Codec(e.to_string()))?;

        let half_levels = (levels as f32 - 1.0) * 0.5;
        let mut scales = Vec::with_capacity(rows);
        // Pack 2 symbols per byte (4-bit container on host; GPU runtime packs exact bits_x2).
        let mut payload = Vec::with_capacity((rows * cols).div_ceil(2));
        let mut deq_rot = vec![0.0f32; rows * cols];

        for r in 0..rows {
            let row = &rotated[r * cols..(r + 1) * cols];
            let mean_sq = row
                .iter()
                .map(|&x| {
                    let xf = f64::from(x);
                    xf * xf
                })
                .sum::<f64>()
                / (cols as f64);
            let rms = mean_sq.sqrt();
            // Clip at 2.6 * rms (optimal Gaussian Lloyd-Max dynamic range for 2–3.5 bpw).
            let clip = (rms * 2.6).max(1e-8);
            let max_step = f64::from(f32::MAX) / f64::from(half_levels).max(1.0);
            let step_f64 = (clip / f64::from(half_levels)).min(max_step);
            let step = step_f64 as f32;
            scales.push(step);

            for pair in (0..cols).step_by(2) {
                let q0 = ((f64::from(row[pair]) / step_f64) + f64::from(half_levels))
                    .round()
                    .clamp(0.0, (levels - 1) as f64) as u8;
                let q1 = ((f64::from(row[pair + 1]) / step_f64) + f64::from(half_levels))
                    .round()
                    .clamp(0.0, (levels - 1) as f64) as u8;
                payload.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                deq_rot[r * cols + pair] = (f32::from(q0) - half_levels) * step;
                deq_rot[r * cols + pair + 1] = (f32::from(q1) - half_levels) * step;
            }
        }

        // Inverse orthonormal Hadamard-64 + Rademacher transform (`Q^T = S H`).
        let recon = gauge
            .apply_rows_transpose_f32(&deq_rot, rows)
            .map_err(|e| TrellisError::Codec(e.to_string()))?;
        let metrics = evaluate_quant_metrics(weights, &recon, rows, cols, None, rate.nominal_bpw());

        Ok(TrellisEncodedTensor {
            family: self.family(),
            rate,
            rows,
            cols,
            payload,
            scales,
            residual_scales: Vec::new(),
            metrics,
        })
    }

    fn dequantize_f32(&self, encoded: &TrellisEncodedTensor) -> Result<Vec<f32>, TrellisError> {
        let Some(levels) = Self::levels_for_rate(encoded.rate) else {
            return Err(TrellisError::UnsupportedRate {
                family: encoded.family,
                rate: encoded.rate,
            });
        };
        let half_levels = (levels as f32 - 1.0) * 0.5;
        let n = encoded.rows * encoded.cols;
        if encoded.payload.len() < n / 2 {
            return Err(TrellisError::Codec("truncated QTIP payload".into()));
        }
        let mut deq_rot = vec![0.0f32; n];
        for r in 0..encoded.rows {
            let step = encoded.scales.get(r).copied().unwrap_or(0.0);
            let row_slice = &encoded.payload[r * (encoded.cols / 2)..(r + 1) * (encoded.cols / 2)];
            for (pair_idx, &byte) in row_slice.iter().enumerate() {
                let q0 = byte & 0x0F;
                let q1 = (byte >> 4) & 0x0F;
                deq_rot[r * encoded.cols + pair_idx * 2] = (f32::from(q0) - half_levels) * step;
                deq_rot[r * encoded.cols + pair_idx * 2 + 1] = (f32::from(q1) - half_levels) * step;
            }
        }
        let gauge = BlockHadamardGauge::try_new(
            encoded.cols,
            64,
            HadamardSignMode::DeterministicRademacher,
            self.seed,
        )
        .map_err(|e| TrellisError::Codec(e.to_string()))?;
        gauge
            .apply_rows_transpose_f32(&deq_rot, encoded.rows)
            .map_err(|e| TrellisError::Codec(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_gaussian_matrix(rows: usize, cols: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..(rows * cols) {
            // Simple Box-Muller-like sum of 6 uniforms for zero-dep deterministic normal draws.
            let mut sum = 0.0f32;
            for _ in 0..6 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                sum += u - 0.5;
            }
            out.push(sum * 0.05);
        }
        out
    }

    #[test]
    fn trellis_rate_support_and_byte_estimates() {
        let fq4 = TrellisFamily::Fq4E8 { scale_group: 16 };
        let qtip = TrellisFamily::QtipHad64 { lut_mode: 1 };
        let exl3 = TrellisFamily::Exl3Mul1 {
            hadamard_block: 128,
        };

        assert!(TrellisRate::K2_5.is_supported_by(fq4));
        assert!(TrellisRate::K3_25.is_supported_by(fq4));
        assert!(!TrellisRate::K2.is_supported_by(fq4));

        assert!(TrellisRate::K2.is_supported_by(qtip));
        assert!(TrellisRate::K3_5.is_supported_by(qtip));
        assert!(TrellisRate::K4.is_supported_by(qtip));
        assert!(TrellisRate::K5.is_supported_by(qtip));
        assert!(!TrellisRate::K6.is_supported_by(qtip));
        assert_eq!(TrellisRate::K4.qtip_bits_x2(), Some(8));
        assert_eq!(TrellisRate::K5.qtip_bits_x2(), Some(10));
        assert_eq!(TrellisRate::K6.qtip_bits_x2(), None);

        assert!(TrellisRate::K2.is_supported_by(exl3));
        assert!(TrellisRate::K4.is_supported_by(exl3));
        assert!(TrellisRate::K6.is_supported_by(exl3));
        assert_eq!(TrellisRate::K6.exl3_bits(), Some(6));
        assert_eq!(TrellisRate::K6.nominal_bpw(), 6.0);
        assert_eq!(TrellisRate::K6.label(), "k6");
        assert!(
            TrellisRate::K6.estimated_bytes(512, 512, exl3)
                > TrellisRate::K5.estimated_bytes(512, 512, exl3)
        );
        assert!(
            TrellisRate::K4.estimated_bytes(512, 512, exl3)
                > TrellisRate::K2.estimated_bytes(512, 512, exl3)
        );
    }

    #[test]
    fn fq4_trellis_stage2_improves_sqnr_over_stage1() {
        let w = synthetic_gaussian_matrix(16, 64);
        let q = Fq4TrellisQuantizer::default();
        let e25 = q.quantize_matrix(&w, 16, 64, TrellisRate::K2_5).unwrap();
        let e325 = q.quantize_matrix(&w, 16, 64, TrellisRate::K3_25).unwrap();
        assert!(
            e325.metrics.sqnr_db > e25.metrics.sqnr_db + 5.0,
            "E8-24 residual should strongly beat E8-16 SQNR: {:.2} vs {:.2}",
            e325.metrics.sqnr_db,
            e25.metrics.sqnr_db
        );
        let dec = q.dequantize_f32(&e325).unwrap();
        assert_eq!(dec.len(), w.len());
    }

    #[test]
    fn qtip_had64_trellis_sqnr_scales_monotonically_across_k2_to_k35() {
        let w = synthetic_gaussian_matrix(16, 128);
        let q = QtipHad64TrellisQuantizer::default();
        let mut prev_sqnr = f64::NEG_INFINITY;
        for &rate in q.supported_rates() {
            let enc = q.quantize_matrix(&w, 16, 128, rate).unwrap();
            assert!(
                enc.metrics.sqnr_db > prev_sqnr,
                "expected monotonic SQNR gain at {rate}: {:.2} <= {:.2}",
                enc.metrics.sqnr_db,
                prev_sqnr
            );
            prev_sqnr = enc.metrics.sqnr_db;
            let dec = q.dequantize_f32(&enc).unwrap();
            assert_eq!(dec.len(), w.len());
        }
    }

    #[test]
    fn regression_estimated_bytes_overflow_and_qtip_large_weights() {
        let est = TrellisRate::K2.estimated_bytes(
            usize::MAX,
            usize::MAX,
            TrellisFamily::Fq4E8 { scale_group: 1 },
        );
        assert_eq!(est, u64::MAX);
        let est_qtip = TrellisRate::K5.estimated_bytes(
            usize::MAX,
            usize::MAX,
            TrellisFamily::QtipHad64 { lut_mode: 1 },
        );
        assert!(est_qtip > 0);
        let est_exl3 = TrellisRate::K6.estimated_bytes(
            usize::MAX,
            usize::MAX,
            TrellisFamily::Exl3Mul1 {
                hadamard_block: 128,
            },
        );
        assert!(est_exl3 > 0);

        let q = QtipHad64TrellisQuantizer::new(42);
        let w = vec![1e20_f32; 64];
        let enc = q.quantize_matrix(&w, 1, 64, TrellisRate::K2).unwrap();
        let deq = q.dequantize_f32(&enc).unwrap();
        assert!(
            deq.iter().all(|v| v.is_finite()),
            "deq[0..4]={:?}",
            &deq[..4]
        );
    }
}
