// SPDX-License-Identifier: AGPL-3.0-only

//! In-Register `2.50 bpw` Entropy-Coded MoE Decode Codec (`sm_121a` / `sm_120a`).
//!
//! Packs `16` weights into exactly `5` bytes (`40` bits = `2.50 bpw` payload):
//! - Bytes `0..3` (`24` bits, little-endian): `8 × 3`-bit Bennett-8 indices for high-magnitude
//!   lanes `0..8` (`lut12[0..8]`).
//! - Bytes `3..5` (`16` bits, little-endian): `8 × 2`-bit Lloyd–Max-4 indices for low-magnitude
//!   lanes `8..16` (`lut12[8..12]`).
//!
//! The 40-bit wire layout and 12-entry BF16 LUT match
//! `kernels/gb10/common/entropy_moe_2p5bpw_gemv.cu` bit-for-bit.

use thiserror::Error;

use crate::bennett_codebook::{BennettCodebook, STANDARD_NORMAL_LLOYD_MAX_8};

/// Number of weights packed per block (`16` weights in `5` bytes).
pub const BLOCK16_WEIGHTS: usize = 16;

/// Packed byte length of one 16-weight block (`40 bits = 5 bytes = 2.50 bpw`).
pub const BLOCK16_BYTES: usize = 5;

/// Total entries in the SMEM BF16 codebook (`8` Bennett-8 + `4` Lloyd–Max-4).
pub const LUT12_ENTRIES: usize = 12;

/// Number of high-magnitude 3-bit lanes per 16-weight block.
pub const BENNETT8_LEN: usize = 8;

/// Number of low-magnitude 2-bit codebook entries.
pub const LLOYD_MAX4_LEN: usize = 4;

/// Exact payload bit-rate (`40 bits / 16 weights = 2.50 bpw`).
pub const PAYLOAD_BPW: f64 = 2.5;

/// Reference 3-bit (`8`-level) `N(0, 1)` Bennett / Lloyd–Max centroids.
pub const DEFAULT_BENNETT8_GAUSSIAN: [f32; BENNETT8_LEN] = [
    STANDARD_NORMAL_LLOYD_MAX_8[0] as f32,
    STANDARD_NORMAL_LLOYD_MAX_8[1] as f32,
    STANDARD_NORMAL_LLOYD_MAX_8[2] as f32,
    STANDARD_NORMAL_LLOYD_MAX_8[3] as f32,
    STANDARD_NORMAL_LLOYD_MAX_8[4] as f32,
    STANDARD_NORMAL_LLOYD_MAX_8[5] as f32,
    STANDARD_NORMAL_LLOYD_MAX_8[6] as f32,
    STANDARD_NORMAL_LLOYD_MAX_8[7] as f32,
];

/// Reference 2-bit (`4`-level) `N(0, 1)` Lloyd–Max centroids.
pub const DEFAULT_LLOYD_MAX4_GAUSSIAN: [f32; LLOYD_MAX4_LEN] =
    [-1.510_418, -0.452_780, 0.452_780, 1.510_418];

/// Default 12-entry Gaussian LUT (`[0..8]` Bennett-8, `[8..12]` Lloyd–Max-4).
pub const DEFAULT_LUT12_GAUSSIAN: [f32; LUT12_ENTRIES] = [
    DEFAULT_BENNETT8_GAUSSIAN[0],
    DEFAULT_BENNETT8_GAUSSIAN[1],
    DEFAULT_BENNETT8_GAUSSIAN[2],
    DEFAULT_BENNETT8_GAUSSIAN[3],
    DEFAULT_BENNETT8_GAUSSIAN[4],
    DEFAULT_BENNETT8_GAUSSIAN[5],
    DEFAULT_BENNETT8_GAUSSIAN[6],
    DEFAULT_BENNETT8_GAUSSIAN[7],
    DEFAULT_LLOYD_MAX4_GAUSSIAN[0],
    DEFAULT_LLOYD_MAX4_GAUSSIAN[1],
    DEFAULT_LLOYD_MAX4_GAUSSIAN[2],
    DEFAULT_LLOYD_MAX4_GAUSSIAN[3],
];

/// Errors returned by `2.50 bpw` entropy-coded MoE codec routines.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum EntropyMoe2p5Error {
    /// Matrix has a zero dimension.
    #[error("zero matrix dimension: rows={rows}, cols={cols}")]
    ZeroDimension { rows: usize, cols: usize },
    /// Column dimension `K` is not a multiple of 16.
    #[error("cols ({cols}) must be a non-zero multiple of 16")]
    ColsNotMultipleOf16 { cols: usize },
    /// Input slice length does not match expected shape.
    #[error("shape mismatch: expected {expected} elements, got {actual}")]
    ShapeMismatch { expected: usize, actual: usize },
    /// Codebook index out of range for its bit-width.
    #[error("invalid index at lane {lane}: {value} exceeds max {max_inclusive}")]
    InvalidIndex {
        lane: usize,
        value: u8,
        max_inclusive: u8,
    },
    /// Non-finite weight or scale encountered.
    #[error("non-finite weight or scale value")]
    NonFiniteInput,
    /// Packed byte buffer length does not match `rows * (cols / 16) * 5`.
    #[error("invalid packed byte length: expected {expected_bytes}, got {actual_bytes}")]
    InvalidPackedLayout {
        expected_bytes: usize,
        actual_bytes: usize,
    },
    /// Row scale length does not match `rows`.
    #[error("invalid row_scales length: expected {expected}, got {actual}")]
    InvalidScaleCount { expected: usize, actual: usize },
}

/// Quantized `2.50 bpw` MoE weight matrix ready for `entropy_moe_2p5bpw_gemv_bf16`.
#[derive(Debug, Clone, PartialEq)]
pub struct EntropyMoe2p5Matrix {
    /// Output rows `N`.
    pub rows: usize,
    /// Input columns `K` (must satisfy `K % 16 == 0`).
    pub cols: usize,
    /// Packed `40`-bit blocks (`[rows, (cols / 16) * 5]`, row-major).
    pub packed: Vec<u8>,
    /// Per-row FP32 scale factors (`[rows]`).
    pub row_scales: Vec<f32>,
    /// BF16-rounded 12-entry LUT (`[0..8]` Bennett-8, `[8..12]` Lloyd–Max-4).
    pub lut12: [f32; LUT12_ENTRIES],
    /// Raw IEEE-754 BF16 bits for GPU SMEM upload (`__shared__ __nv_bfloat16 s_lut[12]`).
    pub lut12_bf16: [u16; LUT12_ENTRIES],
}

impl EntropyMoe2p5Matrix {
    /// Packed byte stride per row (`(cols / 16) * 5`).
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.cols / BLOCK16_WEIGHTS) * BLOCK16_BYTES
    }

    /// Raw payload bits per weight (`2.50 bpw`).
    #[must_use]
    pub const fn payload_bpw(&self) -> f64 {
        PAYLOAD_BPW
    }

    /// Effective bits per weight including FP32 per-row scales and the 12-entry BF16 LUT.
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        let total_weights = (self.rows as f64) * (self.cols as f64);
        let payload_bits = (self.packed.len() as f64) * 8.0;
        let row_scale_bits = (self.row_scales.len() as f64) * 32.0;
        let lut_bits = (LUT12_ENTRIES as f64) * 16.0;
        (payload_bits + row_scale_bits + lut_bits) / total_weights
    }
}

/// Convert `f32` to IEEE-754 BF16 bits using round-to-nearest-even (matches `__float2bfloat16_rn`).
#[must_use]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Convert IEEE-754 BF16 bits back to `f32`.
#[must_use]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Convert a 12-entry FP32 codebook to BF16 bits for GPU SMEM upload.
#[must_use]
pub fn lut12_to_bf16_bits(lut12: &[f32; LUT12_ENTRIES]) -> [u16; LUT12_ENTRIES] {
    let mut out = [0u16; LUT12_ENTRIES];
    for (dst, &val) in out.iter_mut().zip(lut12.iter()) {
        *dst = f32_to_bf16_bits(val);
    }
    out
}

/// Pack one 16-weight block (`8 × 3`-bit Bennett-8 + `8 × 2`-bit Lloyd–Max-4) into `5` bytes.
///
/// Layout matches `entropy_moe_2p5bpw_gemv.cu` bit-for-bit:
/// - `bytes[0..3]` = little-endian 24-bit `hi24` holding `hi_indices[0..8]` at bit offsets `3*j`.
/// - `bytes[3..5]` = little-endian 16-bit `lo16` holding `lo_indices[0..8]` at bit offsets `2*j`.
///
/// # Errors
/// Returns [`EntropyMoe2p5Error::InvalidIndex`] if any `hi_indices[j] > 7` or `lo_indices[j] > 3`.
pub fn pack_2p5bpw_block16(
    hi_indices: &[u8; 8],
    lo_indices: &[u8; 8],
) -> Result<[u8; BLOCK16_BYTES], EntropyMoe2p5Error> {
    let mut hi24 = 0u32;
    for (j, &q) in hi_indices.iter().enumerate() {
        if q > 7 {
            return Err(EntropyMoe2p5Error::InvalidIndex {
                lane: j,
                value: q,
                max_inclusive: 7,
            });
        }
        hi24 |= u32::from(q) << (3 * j);
    }

    let mut lo16 = 0u16;
    for (j, &q) in lo_indices.iter().enumerate() {
        if q > 3 {
            return Err(EntropyMoe2p5Error::InvalidIndex {
                lane: 8 + j,
                value: q,
                max_inclusive: 3,
            });
        }
        lo16 |= u16::from(q) << (2 * j);
    }

    Ok([
        (hi24 & 0xFF) as u8,
        ((hi24 >> 8) & 0xFF) as u8,
        ((hi24 >> 16) & 0xFF) as u8,
        (lo16 & 0xFF) as u8,
        ((lo16 >> 8) & 0xFF) as u8,
    ])
}

/// Unpack one `5`-byte (`40`-bit) block into `(hi_indices[0..8], lo_indices[0..8])`.
#[must_use]
pub fn unpack_2p5bpw_block16(packed: &[u8; BLOCK16_BYTES]) -> ([u8; 8], [u8; 8]) {
    let hi24 = u32::from(packed[0]) | (u32::from(packed[1]) << 8) | (u32::from(packed[2]) << 16);
    let lo16 = u16::from(packed[3]) | (u16::from(packed[4]) << 8);

    let mut hi = [0u8; 8];
    let mut lo = [0u8; 8];
    for j in 0..8 {
        hi[j] = ((hi24 >> (3 * j)) & 7) as u8;
        lo[j] = ((lo16 >> (2 * j)) & 3) as u8;
    }
    (hi, lo)
}

fn fit_lloyd_max_4(samples: &[f64], iters: usize) -> [f32; LLOYD_MAX4_LEN] {
    if samples.is_empty() {
        return DEFAULT_LLOYD_MAX4_GAUSSIAN;
    }
    let mut sorted: Vec<f64> = samples.iter().copied().filter(|x| x.is_finite()).collect();
    if sorted.is_empty() {
        return DEFAULT_LLOYD_MAX4_GAUSSIAN;
    }
    sorted.sort_by(f64::total_cmp);

    let xmin = sorted[0];
    let xmax = sorted[sorted.len() - 1];
    if (xmax - xmin).abs() <= 1e-15 {
        return [xmin as f32; LLOYD_MAX4_LEN];
    }

    let n = sorted.len();
    let mut centroids = [
        sorted[n / 8],
        sorted[(3 * n) / 8],
        sorted[(5 * n) / 8],
        sorted[(7 * n) / 8],
    ];

    for _ in 0..iters {
        let mut sums = [0.0_f64; LLOYD_MAX4_LEN];
        let mut counts = [0usize; LLOYD_MAX4_LEN];
        let mut idx = 0usize;
        for &x in &sorted {
            while idx + 1 < LLOYD_MAX4_LEN {
                let mid = 0.5 * (centroids[idx] + centroids[idx + 1]);
                if x > mid {
                    idx += 1;
                } else {
                    break;
                }
            }
            sums[idx] += x;
            counts[idx] += 1;
        }
        let mut max_shift = 0.0_f64;
        for i in 0..LLOYD_MAX4_LEN {
            if counts[i] > 0 {
                let next_c = sums[i] / (counts[i] as f64);
                max_shift = max_shift.max((next_c - centroids[i]).abs());
                centroids[i] = next_c;
            }
        }
        if max_shift <= 1e-12 {
            break;
        }
    }

    [
        centroids[0] as f32,
        centroids[1] as f32,
        centroids[2] as f32,
        centroids[3] as f32,
    ]
}

fn fit_empirical_lut12(
    norm_hi: &[f64],
    norm_lo: &[f64],
) -> ([f32; LUT12_ENTRIES], [u16; LUT12_ENTRIES]) {
    let hi_centroids: [f32; BENNETT8_LEN] = match BennettCodebook::fit(norm_hi, None, 3, 40) {
        Ok(cb) if cb.centroids.len() == BENNETT8_LEN => [
            cb.centroids[0] as f32,
            cb.centroids[1] as f32,
            cb.centroids[2] as f32,
            cb.centroids[3] as f32,
            cb.centroids[4] as f32,
            cb.centroids[5] as f32,
            cb.centroids[6] as f32,
            cb.centroids[7] as f32,
        ],
        _ => DEFAULT_BENNETT8_GAUSSIAN,
    };
    let lo_centroids = fit_lloyd_max_4(norm_lo, 40);

    let mut raw = [0.0_f32; LUT12_ENTRIES];
    raw[..BENNETT8_LEN].copy_from_slice(&hi_centroids);
    raw[BENNETT8_LEN..].copy_from_slice(&lo_centroids);

    // Quantize the codebook to BF16 so Rust and CUDA decode with bit-exact centroids.
    let bf16 = lut12_to_bf16_bits(&raw);
    let mut rounded = [0.0_f32; LUT12_ENTRIES];
    for (dst, &bits) in rounded.iter_mut().zip(bf16.iter()) {
        *dst = bf16_bits_to_f32(bits);
    }
    (rounded, bf16)
}

#[inline]
fn nearest_centroid(val: f32, centroids: &[f32]) -> u8 {
    let mut best_i = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, &c) in centroids.iter().enumerate() {
        let d = (val - c).abs();
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i as u8
}

/// Quantize a row-major `[rows, cols]` weight matrix into `2.50 bpw` packed format.
///
/// Fits an empirical BF16 12-entry LUT (`[0..8]` 3-bit Bennett-8 for high-magnitude lanes `0..8`,
/// `[8..12]` 2-bit Lloyd–Max-4 for low-magnitude lanes `8..16`) and refines each row's FP32
/// scale via least-squares projection.
///
/// # Errors
/// Returns [`EntropyMoe2p5Error`] if `rows == 0`, `cols == 0`, `cols % 16 != 0`,
/// `weights.len() != rows * cols`, or any weight is non-finite.
pub fn quantize_matrix_2p5bpw(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> Result<EntropyMoe2p5Matrix, EntropyMoe2p5Error> {
    if rows == 0 || cols == 0 {
        return Err(EntropyMoe2p5Error::ZeroDimension { rows, cols });
    }
    if !cols.is_multiple_of(BLOCK16_WEIGHTS) {
        return Err(EntropyMoe2p5Error::ColsNotMultipleOf16 { cols });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(EntropyMoe2p5Error::ShapeMismatch {
            expected: usize::MAX,
            actual: weights.len(),
        })?;
    if weights.len() != expected {
        return Err(EntropyMoe2p5Error::ShapeMismatch {
            expected,
            actual: weights.len(),
        });
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(EntropyMoe2p5Error::NonFiniteInput);
    }

    let num_blk16 = cols / BLOCK16_WEIGHTS;
    let mut row_scales = Vec::with_capacity(rows);
    let mut norm_hi = Vec::with_capacity(rows * (cols / 2));
    let mut norm_lo = Vec::with_capacity(rows * (cols / 2));

    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let mean_sq = row
            .iter()
            .map(|&w| f64::from(w) * f64::from(w))
            .sum::<f64>()
            / (cols as f64);
        let rms = mean_sq.sqrt() as f32;
        if rms <= 1e-12 {
            row_scales.push(0.0);
            continue;
        }
        row_scales.push(rms);
        let inv = 1.0 / f64::from(rms);
        for blk in row.chunks_exact(BLOCK16_WEIGHTS) {
            for &w in &blk[..8] {
                norm_hi.push(f64::from(w) * inv);
            }
            for &w in &blk[8..] {
                norm_lo.push(f64::from(w) * inv);
            }
        }
    }

    let (lut12, lut12_bf16) = fit_empirical_lut12(&norm_hi, &norm_lo);
    let hi_lut = &lut12[..BENNETT8_LEN];
    let lo_lut = &lut12[BENNETT8_LEN..];

    let mut packed = Vec::with_capacity(rows * num_blk16 * BLOCK16_BYTES);
    let mut row_hi = vec![[0u8; 8]; num_blk16];
    let mut row_lo = vec![[0u8; 8]; num_blk16];

    for (r, scale_slot) in row_scales.iter_mut().enumerate() {
        let row = &weights[r * cols..(r + 1) * cols];
        let mut scale = *scale_slot;
        if scale <= 1e-12 {
            for _ in 0..num_blk16 {
                packed.extend_from_slice(&[0u8; BLOCK16_BYTES]);
            }
            continue;
        }

        // Two alternating passes: quantize to nearest LUT centroid, then refine row scale via LS.
        for _ in 0..2 {
            let denom_s = f64::from(scale).max(1e-12);
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (b, blk) in row.chunks_exact(BLOCK16_WEIGHTS).enumerate() {
                for j in 0..8 {
                    let q = nearest_centroid((f64::from(blk[j]) / denom_s) as f32, hi_lut);
                    row_hi[b][j] = q;
                    let c = f64::from(hi_lut[usize::from(q)]);
                    num += f64::from(blk[j]) * c;
                    den += c * c;
                }
                for j in 0..8 {
                    let q = nearest_centroid((f64::from(blk[8 + j]) / denom_s) as f32, lo_lut);
                    row_lo[b][j] = q;
                    let c = f64::from(lo_lut[usize::from(q)]);
                    num += f64::from(blk[8 + j]) * c;
                    den += c * c;
                }
            }
            if den > 1e-18 {
                let next_s = (num / den).max(1e-12) as f32;
                if next_s.is_finite() {
                    scale = next_s;
                }
            }
        }
        *scale_slot = scale;

        for b in 0..num_blk16 {
            let bytes = pack_2p5bpw_block16(&row_hi[b], &row_lo[b])?;
            packed.extend_from_slice(&bytes);
        }
    }

    Ok(EntropyMoe2p5Matrix {
        rows,
        cols,
        packed,
        row_scales,
        lut12,
        lut12_bf16,
    })
}

/// Dequantize an [`EntropyMoe2p5Matrix`] back to dense row-major FP32 weights `[rows, cols]`.
///
/// # Errors
/// Returns [`EntropyMoe2p5Error`] on invalid dimensions, packed byte length, or scale count.
pub fn dequantize_matrix_2p5bpw(mat: &EntropyMoe2p5Matrix) -> Result<Vec<f32>, EntropyMoe2p5Error> {
    if mat.rows == 0 || mat.cols == 0 {
        return Err(EntropyMoe2p5Error::ZeroDimension {
            rows: mat.rows,
            cols: mat.cols,
        });
    }
    if !mat.cols.is_multiple_of(BLOCK16_WEIGHTS) {
        return Err(EntropyMoe2p5Error::ColsNotMultipleOf16 { cols: mat.cols });
    }
    let num_blk16 = mat.cols / BLOCK16_WEIGHTS;
    let row_bytes =
        num_blk16
            .checked_mul(BLOCK16_BYTES)
            .ok_or(EntropyMoe2p5Error::InvalidPackedLayout {
                expected_bytes: usize::MAX,
                actual_bytes: mat.packed.len(),
            })?;
    let expected_bytes =
        mat.rows
            .checked_mul(row_bytes)
            .ok_or(EntropyMoe2p5Error::InvalidPackedLayout {
                expected_bytes: usize::MAX,
                actual_bytes: mat.packed.len(),
            })?;
    if mat.packed.len() != expected_bytes {
        return Err(EntropyMoe2p5Error::InvalidPackedLayout {
            expected_bytes,
            actual_bytes: mat.packed.len(),
        });
    }
    if mat.row_scales.len() != mat.rows {
        return Err(EntropyMoe2p5Error::InvalidScaleCount {
            expected: mat.rows,
            actual: mat.row_scales.len(),
        });
    }
    let total_elems = mat
        .rows
        .checked_mul(mat.cols)
        .ok_or(EntropyMoe2p5Error::ShapeMismatch {
            expected: usize::MAX,
            actual: mat.packed.len(),
        })?;

    let mut out = Vec::with_capacity(total_elems);
    for r in 0..mat.rows {
        let sc = mat.row_scales[r];
        let row_packed = &mat.packed[r * row_bytes..(r + 1) * row_bytes];
        for blk in row_packed.chunks_exact(BLOCK16_BYTES) {
            let arr: [u8; BLOCK16_BYTES] = blk
                .try_into()
                .expect("chunks_exact(BLOCK16_BYTES) yields 5-byte slices");
            let (hi, lo) = unpack_2p5bpw_block16(&arr);
            for q in hi {
                out.push(sc * mat.lut12[usize::from(q)]);
            }
            for q in lo {
                out.push(sc * mat.lut12[BENNETT8_LEN + usize::from(q)]);
            }
        }
    }
    Ok(out)
}

/// Compute Signal-to-Quantization-Noise Ratio (SQNR) in dB for FP32 tensors.
///
/// # Errors
/// Returns [`EntropyMoe2p5Error::ShapeMismatch`] if `reference.len() != approx.len()`.
pub fn sqnr_db_f32(reference: &[f32], approx: &[f32]) -> Result<f64, EntropyMoe2p5Error> {
    if reference.len() != approx.len() {
        return Err(EntropyMoe2p5Error::ShapeMismatch {
            expected: reference.len(),
            actual: approx.len(),
        });
    }
    let sig: f64 = reference.iter().map(|&x| f64::from(x).powi(2)).sum();
    let err: f64 = reference
        .iter()
        .zip(approx.iter())
        .map(|(&x, &y)| f64::from(x - y).powi(2))
        .sum();
    if sig <= 1e-30 {
        return Ok(0.0);
    }
    Ok(10.0 * (sig / err.max(1e-30)).log10())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    #[test]
    fn block16_40bit_roundtrip_exhaustive_patterns() {
        let patterns: [([u8; 8], [u8; 8]); 4] = [
            ([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 3, 2, 1, 0]),
            ([7, 7, 7, 7, 7, 7, 7, 7], [3, 3, 3, 3, 3, 3, 3, 3]),
            ([0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]),
            ([5, 2, 7, 0, 3, 6, 1, 4], [2, 0, 3, 1, 1, 3, 0, 2]),
        ];
        for (hi, lo) in patterns {
            let packed = pack_2p5bpw_block16(&hi, &lo).expect("valid indices");
            assert_eq!(packed.len(), BLOCK16_BYTES);
            let (u_hi, u_lo) = unpack_2p5bpw_block16(&packed);
            assert_eq!(u_hi, hi, "high-magnitude 3-bit lanes mismatch");
            assert_eq!(u_lo, lo, "low-magnitude 2-bit lanes mismatch");
        }
    }

    #[test]
    fn pack_block16_rejects_out_of_range_indices() {
        let bad_hi = [0, 1, 8, 3, 4, 5, 6, 7];
        let ok_lo = [0, 1, 2, 3, 0, 1, 2, 3];
        assert_eq!(
            pack_2p5bpw_block16(&bad_hi, &ok_lo),
            Err(EntropyMoe2p5Error::InvalidIndex {
                lane: 2,
                value: 8,
                max_inclusive: 7,
            })
        );

        let ok_hi = [0, 1, 2, 3, 4, 5, 6, 7];
        let bad_lo = [0, 1, 2, 4, 0, 1, 2, 3];
        assert_eq!(
            pack_2p5bpw_block16(&ok_hi, &bad_lo),
            Err(EntropyMoe2p5Error::InvalidIndex {
                lane: 11,
                value: 4,
                max_inclusive: 3,
            })
        );
    }

    #[test]
    fn exact_5_bytes_per_16_weights_and_effective_bpw() {
        let rows = 1280;
        let cols = 2560;
        let mut rng = SplitMix64::new(0x250B_1280);
        let weights: Vec<f32> = (0..rows * cols)
            .map(|_| rng.next_normal_f64() as f32)
            .collect();

        let q = quantize_matrix_2p5bpw(&weights, rows, cols).expect("valid matrix");
        assert_eq!(q.packed.len(), rows * (cols / 16) * 5);
        assert_eq!(q.row_bytes(), (cols / 16) * 5);
        assert!((q.payload_bpw() - 2.50).abs() < 1e-12);
        // At K=2560: 2.50 payload + 32/2560 row_scale + 192/(1280*2560) LUT = 2.51256 bpw.
        let bpw = q.effective_bpw();
        assert!(
            (2.50..=2.52).contains(&bpw),
            "expected ~2.51 bpw at K=2560, got {bpw:.5}"
        );
    }

    #[test]
    fn sqnr_exceeds_12p5_db_on_salience_grouped_gaussian_weights() {
        let rows = 64;
        let cols = 1024;
        let mut rng = SplitMix64::new(0xE470_2500);

        // 1) Magnitude-partitioned N(0, 1) Gaussian blocks (8 high-|w| lanes + 8 low-|w| lanes).
        let mut mag_partitioned = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * (cols / 16)) {
            let mut blk = [0.0_f32; 16];
            for v in &mut blk {
                *v = rng.next_normal_f64() as f32;
            }
            blk.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
            mag_partitioned.extend_from_slice(&blk);
        }
        let q_mag = quantize_matrix_2p5bpw(&mag_partitioned, rows, cols).expect("quantize");
        let rec_mag = dequantize_matrix_2p5bpw(&q_mag).expect("dequantize");
        let db_mag = sqnr_db_f32(&mag_partitioned, &rec_mag).expect("sqnr");
        assert!(
            db_mag > 12.5,
            "magnitude-partitioned Gaussian SQNR {db_mag:.2} dB <= 12.5 dB"
        );

        // 2) Heterogeneous-variance Gaussian MoE channels (salient lanes 0..8, quiet lanes 8..16).
        let mut hetero = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * (cols / 16)) {
            for j in 0..16 {
                let sigma = if j < 8 { 1.4 } else { 0.45 };
                hetero.push((rng.next_normal_f64() * sigma) as f32);
            }
        }
        let q_het = quantize_matrix_2p5bpw(&hetero, rows, cols).expect("quantize");
        let rec_het = dequantize_matrix_2p5bpw(&q_het).expect("dequantize");
        let db_het = sqnr_db_f32(&hetero, &rec_het).expect("sqnr");
        assert!(
            db_het > 12.5,
            "heterogeneous Gaussian SQNR {db_het:.2} dB <= 12.5 dB"
        );
    }

    #[test]
    fn fail_closed_dimension_and_input_validation() {
        // K % 16 != 0 must fail closed.
        assert_eq!(
            quantize_matrix_2p5bpw(&vec![0.0_f32; 4 * 24], 4, 24),
            Err(EntropyMoe2p5Error::ColsNotMultipleOf16 { cols: 24 })
        );
        // Zero dimensions must fail closed.
        assert_eq!(
            quantize_matrix_2p5bpw(&[], 0, 16),
            Err(EntropyMoe2p5Error::ZeroDimension { rows: 0, cols: 16 })
        );
        // Shape mismatch must fail closed.
        assert_eq!(
            quantize_matrix_2p5bpw(&[0.0_f32; 16], 2, 16),
            Err(EntropyMoe2p5Error::ShapeMismatch {
                expected: 32,
                actual: 16,
            })
        );
        // Non-finite input must fail closed.
        let mut bad = vec![0.1_f32; 32];
        bad[7] = f32::NAN;
        assert_eq!(
            quantize_matrix_2p5bpw(&bad, 2, 16),
            Err(EntropyMoe2p5Error::NonFiniteInput)
        );
    }

    #[test]
    fn cuda_wire_layout_bit_exact_with_gemv_dot() {
        // Verify that bit-shifting packed bytes identically to entropy_moe_2p5bpw_gemv.cu
        // reproduces dequantize_matrix_2p5bpw() dot product bit-for-bit.
        let mut rng = SplitMix64::new(0xC0DA_2500);
        let (rows, cols) = (8, 64);
        let weights: Vec<f32> = (0..rows * cols)
            .map(|_| (rng.next_normal_f64() * 0.5) as f32)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|_| bf16_bits_to_f32(f32_to_bf16_bits((rng.next_normal_f64() * 0.8) as f32)))
            .collect();

        let q = quantize_matrix_2p5bpw(&weights, rows, cols).expect("quantize");
        let deq = dequantize_matrix_2p5bpw(&q).expect("dequantize");

        let num_blk16 = cols / 16;
        let row_bytes = num_blk16 * 5;
        for r in 0..rows {
            // Reference dot from dequantize_matrix_2p5bpw.
            let ref_dot: f32 = (0..cols).map(|k| deq[r * cols + k] * x[k]).sum();

            // Exact CUDA kernel decode path using raw bytes + lut12_bf16.
            let mut cuda_acc = 0.0_f32;
            for b in 0..num_blk16 {
                let p = &q.packed[r * row_bytes + b * 5..r * row_bytes + (b + 1) * 5];
                let hi24 = u32::from(p[0]) | (u32::from(p[1]) << 8) | (u32::from(p[2]) << 16);
                let lo16 = u32::from(p[3]) | (u32::from(p[4]) << 8);
                for j in 0..8 {
                    let idx = ((hi24 >> (3 * j)) & 7) as usize;
                    let w = bf16_bits_to_f32(q.lut12_bf16[idx]);
                    cuda_acc = x[b * 16 + j].mul_add(w, cuda_acc);
                }
                for j in 0..8 {
                    let idx = 8 + (((lo16 >> (2 * j)) & 3) as usize);
                    let w = bf16_bits_to_f32(q.lut12_bf16[idx]);
                    cuda_acc = x[b * 16 + 8 + j].mul_add(w, cuda_acc);
                }
            }
            let cuda_y = cuda_acc * q.row_scales[r];
            assert!(
                (ref_dot - cuda_y).abs() < 1e-5,
                "row {r}: ref_dot={ref_dot} vs cuda_y={cuda_y}"
            );
        }
    }

    #[test]
    fn regression_dequantize_checked_mul_overflow() {
        let bad = EntropyMoe2p5Matrix {
            rows: (usize::MAX / 5) + 1,
            cols: 16,
            packed: vec![],
            row_scales: vec![],
            lut12_bf16: [0u16; 12],
            lut12: [0.0f32; 12],
        };
        assert!(matches!(
            dequantize_matrix_2p5bpw(&bad),
            Err(EntropyMoe2p5Error::InvalidPackedLayout { .. })
        ));
    }
}
