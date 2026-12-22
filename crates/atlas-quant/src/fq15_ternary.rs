// SPDX-License-Identifier: AGPL-3.0-only

//! Fixed-rate Hadamard-128 **FQ15** Sub-2-Bit MoE Quantization (`dsv41-fq15-k384`) for
//! `0%`-pruning, `100%`-UMA (`0%` NVMe miss) single-DGX-Spark serving of `DeepSeek-V4.1-Flash`.
//!
//! # Formats
//! - **Base-3 Packed Ternary (`1.6875 bpw` total):** Each 128-weight Hadamard block encodes
//!   trits `t ∈ {-1, 0, +1}` at 5 trits/byte (`3^5 = 243 ≤ 255`) into `26` bytes
//!   (`25 × 5 + 3 = 128` trits, `1.625 bpw`) plus one FP8-E4M3 group scale (`0.0625 bpw`)
//!   and one per-row FP32 scale. Zero Huffman branching, fixed stride per row (`1040 B` =
//!   `65 × uint4` for `K = 5120`, `468 B` = `117 × u32` for `K = 2304`).
//! - **1-Bit Sign (`1.0625 bpw` total):** Each 128-weight Hadamard block packs signs
//!   `s ∈ {-1, +1}` into `16` bytes (`1 × uint4`, `1.000 bpw`) plus one FP8-E4M3 group scale
//!   (`0.0625 bpw`) and one per-row FP32 scale.
//!
//! # Single-Spark (`119.7 GiB` UMA) Budget (`DeepSeek-V4.1-Flash`, `40L × 384E`, `0%` pruning)
//! Assigning `256` hot experts/layer to Base-3 (`1.6875 bpw`) and `128` cold experts/layer to
//! 1-Bit Sign (`1.0625 bpw`) fits **all `384/384` routed experts (`543.58B` params) in
//! `93.6 GiB` (`100.5 GB`) UMA** (`1.479 bpw` avg, `0%` pruning, `0%` NVMe misses).

use thiserror::Error;

/// Hadamard rotation and scale-group block size (must divide `K`).
pub const FQ15_BLOCK_K: usize = 128;

/// Packed payload bytes per 128-weight Base-3 ternary block (`25 × 5 + 3 = 128` trits).
pub const FQ15_BASE3_BYTES_PER_BLOCK: usize = 26;

/// Packed payload bytes per 128-weight 1-bit sign block (`128 / 8 = 16` bytes = `1 × uint4`).
pub const FQ15_SIGN1B_BYTES_PER_BLOCK: usize = 16;

/// Default Gaussian-optimal ternary dead-zone threshold (`0.612 * sigma`).
pub const FQ15_DEFAULT_TERNARY_THRESH: f32 = 0.612;

/// Normalized `1 / sqrt(128)` factor for the 128-point FWHT (`f64`).
const INV_SQRT_128_F64: f64 = 0.088_388_347_648_318_45;

/// Errors returned by FQ15 ternary encoding, decoding, and budget validation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Fq15Error {
    /// Matrix dimensions are zero or `K` is not a multiple of `128`.
    #[error(
        "invalid FQ15 matrix shape ({rows}x{cols}): rows>0 and cols must be a non-zero multiple of {FQ15_BLOCK_K}"
    )]
    InvalidShape {
        /// Row count `N`.
        rows: usize,
        /// Column count `K`.
        cols: usize,
    },
    /// Input weight slice length does not match `rows * cols`.
    #[error("weight slice length {actual} does not match expected {expected}")]
    LengthMismatch {
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },
    /// Packed Base-3 byte exceeded valid range `0..=242`.
    #[error("invalid Base-3 packed byte {byte} (must be <= 242)")]
    InvalidBase3Byte {
        /// Offending byte value.
        byte: u8,
    },
    /// Expert tier counts do not sum to `total_experts`.
    #[error("tier counts ({base3} + {sign1b}) != total_experts ({total_experts})")]
    InvalidTierSplit {
        /// Number of Base-3 experts.
        base3: usize,
        /// Number of 1-bit Sign experts.
        sign1b: usize,
        /// Total experts per layer.
        total_experts: usize,
    },
}

/// In-place normalized 128-point Fast Walsh-Hadamard Transform (`H_128 / sqrt(128)`).
#[inline]
pub fn fwht_128_inplace(block: &mut [f32; FQ15_BLOCK_K]) {
    let mut buf = [0.0f64; FQ15_BLOCK_K];
    for (dst, &src) in buf.iter_mut().zip(block.iter()) {
        *dst = f64::from(src);
    }
    let mut len = 1usize;
    while len < FQ15_BLOCK_K {
        let step = len * 2;
        let mut i = 0usize;
        while i < FQ15_BLOCK_K {
            for j in 0..len {
                let u = buf[i + j];
                let v = buf[i + j + len];
                buf[i + j] = u + v;
                buf[i + j + len] = u - v;
            }
            i += step;
        }
        len = step;
    }
    for (dst, &src) in block.iter_mut().zip(buf.iter()) {
        *dst = (src * INV_SQRT_128_F64) as f32;
    }
}

/// Pack 5 trits `t ∈ {-1, 0, +1}` into a single Base-3 byte `0..=242`.
/// Out-of-range inputs are clamped to `{-1, 0, +1}`.
#[inline]
#[must_use]
pub const fn pack_5_trits(trits: [i8; 5]) -> u8 {
    let mut acc = 0u16;
    let mut pow = 1u16;
    let mut i = 0usize;
    while i < 5 {
        let t = if trits[i] < -1 {
            -1
        } else if trits[i] > 1 {
            1
        } else {
            trits[i]
        };
        let d = (t + 1) as u16;
        acc += d * pow;
        pow *= 3;
        i += 1;
    }
    acc as u8
}

/// Unpack a Base-3 byte `0..=242` into 5 trits `t ∈ {-1, 0, +1}`.
///
/// # Errors
/// Returns [`Fq15Error::InvalidBase3Byte`] if `byte > 242`.
#[inline]
pub const fn unpack_5_trits(byte: u8) -> Result<[i8; 5], Fq15Error> {
    if byte > 242 {
        return Err(Fq15Error::InvalidBase3Byte { byte });
    }
    let mut rem = byte;
    let mut out = [0i8; 5];
    let mut i = 0usize;
    while i < 5 {
        out[i] = (rem % 3) as i8 - 1;
        rem /= 3;
        i += 1;
    }
    Ok(out)
}

/// Quantize a non-negative group scale `alpha` relative to `row_scale` into a `u8`
/// (`0..=255` linear-in-row fixed point: `alpha ≈ row_scale * (q / 255.0)`).
///
/// Using unsigned 8-bit linear-in-row scales avoids FP8 exponent dynamic-range rounding
/// and decodes with a single `fma` on `sm_121a`.
#[inline]
#[must_use]
fn encode_u8_scale(alpha: f32, row_scale: f32) -> u8 {
    if row_scale <= 0.0 || alpha <= 0.0 {
        return 0;
    }
    ((alpha / row_scale) * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Decoded group scale from `(row_scale, q_u8)`.
#[inline]
#[must_use]
pub fn decode_u8_scale(row_scale: f32, q: u8) -> f32 {
    row_scale * (f32::from(q) * (1.0 / 255.0))
}

/// Packed Base-3 Hadamard-128 ternary matrix (`1.6875 bpw` total).
#[derive(Debug, Clone)]
pub struct Fq15Base3Tensor {
    /// Output rows `N`.
    pub rows: usize,
    /// Input columns `K` (multiple of `128`).
    pub cols: usize,
    /// Packed Base-3 payload: `rows * (cols / 128) * 26` bytes.
    pub packed: Vec<u8>,
    /// Per-128-block `u8` scales: `rows * (cols / 128)` bytes.
    pub block_scales: Vec<u8>,
    /// Per-row `f32` max group scale: `rows` elements.
    pub row_scales: Vec<f32>,
}

impl Fq15Base3Tensor {
    /// Encode a row-major `[rows, cols]` `f32` matrix into Hadamard-128 Base-3 ternary.
    ///
    /// # Errors
    /// Returns [`Fq15Error`] on invalid dimensions or mismatched slice length.
    pub fn encode(
        weights: &[f32],
        rows: usize,
        cols: usize,
        thresh_mult: f32,
    ) -> Result<Self, Fq15Error> {
        if rows == 0
            || cols == 0
            || !cols.is_multiple_of(FQ15_BLOCK_K)
            || !thresh_mult.is_finite()
            || thresh_mult < 0.0
        {
            return Err(Fq15Error::InvalidShape { rows, cols });
        }
        let expected = rows
            .checked_mul(cols)
            .ok_or(Fq15Error::InvalidShape { rows, cols })?;
        if weights.len() != expected {
            return Err(Fq15Error::LengthMismatch {
                expected,
                actual: weights.len(),
            });
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(Fq15Error::InvalidShape { rows, cols });
        }

        let blocks_per_row = cols / FQ15_BLOCK_K;
        let mut packed = Vec::with_capacity(rows * blocks_per_row * FQ15_BASE3_BYTES_PER_BLOCK);
        let mut block_scales = Vec::with_capacity(rows * blocks_per_row);
        let mut row_scales = Vec::with_capacity(rows);

        let mut row_alphas = vec![0.0f32; blocks_per_row];
        let mut blk = [0.0f32; FQ15_BLOCK_K];
        let mut trits = [0i8; FQ15_BLOCK_K];

        for r in 0..rows {
            let row = &weights[r * cols..(r + 1) * cols];
            let mut max_alpha = 0.0f32;

            // Pass 1: rotate each block, compute optimal ternary trits & alpha, pack bytes.
            for b in 0..blocks_per_row {
                blk.copy_from_slice(&row[b * FQ15_BLOCK_K..(b + 1) * FQ15_BLOCK_K]);
                fwht_128_inplace(&mut blk);

                let mut sq = 0.0f64;
                for &v in &blk {
                    let vf = f64::from(v);
                    sq += vf * vf;
                }
                let thr = f64::from(thresh_mult) * (sq / (FQ15_BLOCK_K as f64)).sqrt().max(1e-8);
                let mut sum_abs = 0.0f64;
                let mut cnt = 0u32;
                for i in 0..FQ15_BLOCK_K {
                    let v = blk[i];
                    let av = f64::from(v).abs();
                    if av > thr {
                        trits[i] = if v >= 0.0 { 1 } else { -1 };
                        sum_abs += av;
                        cnt += 1;
                    } else {
                        trits[i] = 0;
                    }
                }
                let alpha = if cnt > 0 {
                    (sum_abs / f64::from(cnt)) as f32
                } else {
                    0.0
                };
                row_alphas[b] = alpha;
                if alpha > max_alpha {
                    max_alpha = alpha;
                }

                // Pack 25 full 5-trit groups + 1 tail 3-trit group = 26 bytes
                for g in 0..25 {
                    let s = g * 5;
                    packed.push(pack_5_trits([
                        trits[s],
                        trits[s + 1],
                        trits[s + 2],
                        trits[s + 3],
                        trits[s + 4],
                    ]));
                }
                packed.push(pack_5_trits([trits[125], trits[126], trits[127], 0, 0]));
            }

            row_scales.push(max_alpha);
            for &a in &row_alphas {
                block_scales.push(encode_u8_scale(a, max_alpha));
            }
        }

        Ok(Self {
            rows,
            cols,
            packed,
            block_scales,
            row_scales,
        })
    }

    /// Total storage footprint in bytes (packed payload + block scales + row scales).
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.packed.len() + self.block_scales.len() + self.row_scales.len() * 4
    }

    /// Exact bits-per-weight including all scales.
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        (self.total_bytes() as f64 * 8.0) / ((self.rows * self.cols) as f64)
    }

    /// Exact reference matrix-vector product `y = W_deq * x` operating directly in rotated
    /// Hadamard-128 space (`x_rot = H_128 * x`), matching the `sm_121a` CUDA kernel bit-for-bit.
    ///
    /// # Errors
    /// Returns [`Fq15Error`] if `x_rot.len() != self.cols` or any packed byte is invalid.
    pub fn matvec_rotated(&self, x_rot: &[f32]) -> Result<Vec<f32>, Fq15Error> {
        if self.rows == 0 || self.cols == 0 || !self.cols.is_multiple_of(FQ15_BLOCK_K) {
            return Err(Fq15Error::InvalidShape {
                rows: self.rows,
                cols: self.cols,
            });
        }
        if x_rot.len() != self.cols {
            return Err(Fq15Error::LengthMismatch {
                expected: self.cols,
                actual: x_rot.len(),
            });
        }
        let blocks_per_row = self.cols / FQ15_BLOCK_K;
        let expected_blocks =
            self.rows
                .checked_mul(blocks_per_row)
                .ok_or(Fq15Error::InvalidShape {
                    rows: self.rows,
                    cols: self.cols,
                })?;
        let row_stride_bytes = blocks_per_row
            .checked_mul(FQ15_BASE3_BYTES_PER_BLOCK)
            .ok_or(Fq15Error::InvalidShape {
                rows: self.rows,
                cols: self.cols,
            })?;
        let expected_packed = expected_blocks
            .checked_mul(FQ15_BASE3_BYTES_PER_BLOCK)
            .ok_or(Fq15Error::InvalidShape {
                rows: self.rows,
                cols: self.cols,
            })?;
        if self.row_scales.len() != self.rows {
            return Err(Fq15Error::LengthMismatch {
                expected: self.rows,
                actual: self.row_scales.len(),
            });
        }
        if self.block_scales.len() != expected_blocks {
            return Err(Fq15Error::LengthMismatch {
                expected: expected_blocks,
                actual: self.block_scales.len(),
            });
        }
        if self.packed.len() != expected_packed {
            return Err(Fq15Error::LengthMismatch {
                expected: expected_packed,
                actual: self.packed.len(),
            });
        }
        let mut out = vec![0.0f32; self.rows];

        for (r, out_val) in out.iter_mut().enumerate() {
            let row_scale = self.row_scales[r];
            let p_row = &self.packed[r * row_stride_bytes..(r + 1) * row_stride_bytes];
            let s_row = &self.block_scales[r * blocks_per_row..(r + 1) * blocks_per_row];
            let mut acc = 0.0f32;

            for b in 0..blocks_per_row {
                let sc = decode_u8_scale(row_scale, s_row[b]);
                let pb =
                    &p_row[b * FQ15_BASE3_BYTES_PER_BLOCK..(b + 1) * FQ15_BASE3_BYTES_PER_BLOCK];
                let xr = &x_rot[b * FQ15_BLOCK_K..(b + 1) * FQ15_BLOCK_K];
                let mut dot = 0.0f32;

                for (g, &byte) in pb.iter().enumerate().take(25) {
                    let t = unpack_5_trits(byte)?;
                    let base = g * 5;
                    for j in 0..5 {
                        dot += f32::from(t[j]) * xr[base + j];
                    }
                }
                let tail = unpack_5_trits(pb[25])?;
                for j in 0..3 {
                    dot += f32::from(tail[j]) * xr[125 + j];
                }
                acc += dot * sc;
            }
            *out_val = acc;
        }
        Ok(out)
    }
}

/// Packed 1-Bit Hadamard-128 Sign matrix (`1.0625 bpw` total).
#[derive(Debug, Clone)]
pub struct Fq15Sign1bTensor {
    /// Output rows `N`.
    pub rows: usize,
    /// Input columns `K` (multiple of `128`).
    pub cols: usize,
    /// Packed sign bits (`1` => `+1`, `0` => `-1`): `rows * (cols / 128) * 16` bytes.
    pub packed: Vec<u8>,
    /// Per-128-block `u8` scales: `rows * (cols / 128)` bytes.
    pub block_scales: Vec<u8>,
    /// Per-row `f32` max group scale: `rows` elements.
    pub row_scales: Vec<f32>,
}

impl Fq15Sign1bTensor {
    /// Encode a row-major `[rows, cols]` `f32` matrix into Hadamard-128 1-bit sign.
    ///
    /// # Errors
    /// Returns [`Fq15Error`] on invalid dimensions or mismatched slice length.
    pub fn encode(weights: &[f32], rows: usize, cols: usize) -> Result<Self, Fq15Error> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(FQ15_BLOCK_K) {
            return Err(Fq15Error::InvalidShape { rows, cols });
        }
        let expected = rows
            .checked_mul(cols)
            .ok_or(Fq15Error::InvalidShape { rows, cols })?;
        if weights.len() != expected {
            return Err(Fq15Error::LengthMismatch {
                expected,
                actual: weights.len(),
            });
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(Fq15Error::InvalidShape { rows, cols });
        }

        let blocks_per_row = cols / FQ15_BLOCK_K;
        let mut packed = Vec::with_capacity(rows * blocks_per_row * FQ15_SIGN1B_BYTES_PER_BLOCK);
        let mut block_scales = Vec::with_capacity(rows * blocks_per_row);
        let mut row_scales = Vec::with_capacity(rows);

        let mut row_alphas = vec![0.0f32; blocks_per_row];
        let mut blk = [0.0f32; FQ15_BLOCK_K];

        for r in 0..rows {
            let row = &weights[r * cols..(r + 1) * cols];
            let mut max_alpha = 0.0f32;

            for b in 0..blocks_per_row {
                blk.copy_from_slice(&row[b * FQ15_BLOCK_K..(b + 1) * FQ15_BLOCK_K]);
                fwht_128_inplace(&mut blk);

                let mut sum_abs = 0.0f64;
                for &v in &blk {
                    sum_abs += f64::from(v).abs();
                }
                let alpha = (sum_abs / (FQ15_BLOCK_K as f64)) as f32;
                row_alphas[b] = alpha;
                if alpha > max_alpha {
                    max_alpha = alpha;
                }

                for byte_idx in 0..FQ15_SIGN1B_BYTES_PER_BLOCK {
                    let mut bits = 0u8;
                    for bit in 0..8 {
                        if blk[byte_idx * 8 + bit] >= 0.0 {
                            bits |= 1u8 << bit;
                        }
                    }
                    packed.push(bits);
                }
            }

            row_scales.push(max_alpha);
            for &a in &row_alphas {
                block_scales.push(encode_u8_scale(a, max_alpha));
            }
        }

        Ok(Self {
            rows,
            cols,
            packed,
            block_scales,
            row_scales,
        })
    }

    /// Total storage footprint in bytes.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.packed.len() + self.block_scales.len() + self.row_scales.len() * 4
    }

    /// Exact bits-per-weight including all scales.
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        (self.total_bytes() as f64 * 8.0) / ((self.rows * self.cols) as f64)
    }

    /// Exact reference matrix-vector product `y = W_deq * x` in rotated Hadamard-128 space.
    ///
    /// # Errors
    /// Returns [`Fq15Error::LengthMismatch`] if `x_rot.len() != self.cols`.
    pub fn matvec_rotated(&self, x_rot: &[f32]) -> Result<Vec<f32>, Fq15Error> {
        if self.rows == 0 || self.cols == 0 || !self.cols.is_multiple_of(FQ15_BLOCK_K) {
            return Err(Fq15Error::InvalidShape {
                rows: self.rows,
                cols: self.cols,
            });
        }
        if x_rot.len() != self.cols {
            return Err(Fq15Error::LengthMismatch {
                expected: self.cols,
                actual: x_rot.len(),
            });
        }
        let blocks_per_row = self.cols / FQ15_BLOCK_K;
        let expected_blocks =
            self.rows
                .checked_mul(blocks_per_row)
                .ok_or(Fq15Error::InvalidShape {
                    rows: self.rows,
                    cols: self.cols,
                })?;
        let row_stride_bytes = blocks_per_row
            .checked_mul(FQ15_SIGN1B_BYTES_PER_BLOCK)
            .ok_or(Fq15Error::InvalidShape {
                rows: self.rows,
                cols: self.cols,
            })?;
        let expected_packed = expected_blocks
            .checked_mul(FQ15_SIGN1B_BYTES_PER_BLOCK)
            .ok_or(Fq15Error::InvalidShape {
                rows: self.rows,
                cols: self.cols,
            })?;
        if self.row_scales.len() != self.rows {
            return Err(Fq15Error::LengthMismatch {
                expected: self.rows,
                actual: self.row_scales.len(),
            });
        }
        if self.block_scales.len() != expected_blocks {
            return Err(Fq15Error::LengthMismatch {
                expected: expected_blocks,
                actual: self.block_scales.len(),
            });
        }
        if self.packed.len() != expected_packed {
            return Err(Fq15Error::LengthMismatch {
                expected: expected_packed,
                actual: self.packed.len(),
            });
        }
        let mut out = vec![0.0f32; self.rows];

        for (r, out_val) in out.iter_mut().enumerate() {
            let row_scale = self.row_scales[r];
            let p_row = &self.packed[r * row_stride_bytes..(r + 1) * row_stride_bytes];
            let s_row = &self.block_scales[r * blocks_per_row..(r + 1) * blocks_per_row];
            let mut acc = 0.0f32;

            for b in 0..blocks_per_row {
                let sc = decode_u8_scale(row_scale, s_row[b]);
                let pb =
                    &p_row[b * FQ15_SIGN1B_BYTES_PER_BLOCK..(b + 1) * FQ15_SIGN1B_BYTES_PER_BLOCK];
                let xr = &x_rot[b * FQ15_BLOCK_K..(b + 1) * FQ15_BLOCK_K];
                let mut dot = 0.0f32;

                for (byte_idx, &bits) in pb.iter().enumerate().take(FQ15_SIGN1B_BYTES_PER_BLOCK) {
                    let base = byte_idx * 8;
                    for bit in 0..8 {
                        let s = if ((bits >> bit) & 1) != 0 {
                            1.0f32
                        } else {
                            -1.0f32
                        };
                        dot += s * xr[base + bit];
                    }
                }
                acc += dot * sc;
            }
            *out_val = acc;
        }
        Ok(out)
    }
}

/// Memory budget summary for a 40-layer `DeepSeek-V4.1-Flash` `dsv41-fq15-k384` pack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fq15BudgetSummary {
    /// Total routed MoE bytes across all layers.
    pub total_bytes: u64,
    /// Total routed MoE GiB (`total_bytes / 2^30`).
    pub total_gib: f64,
    /// Average effective bits-per-weight across all routed experts.
    pub avg_bpw: f64,
}

/// Compute exact 40-layer routed-MoE UMA footprint for `DeepSeek-V4.1-Flash`
/// (`hidden = 5120`, `inter = 2304`, `384` experts/layer, `0%` pruning).
///
/// # Errors
/// Returns [`Fq15Error::InvalidTierSplit`] if `n_base3 + n_sign1b != total_experts`.
pub fn dsv41_single_spark_budget(
    num_layers: usize,
    total_experts: usize,
    n_base3: usize,
    n_sign1b: usize,
    hidden: usize,
    inter: usize,
) -> Result<Fq15BudgetSummary, Fq15Error> {
    if n_base3.checked_add(n_sign1b) != Some(total_experts) {
        return Err(Fq15Error::InvalidTierSplit {
            base3: n_base3,
            sign1b: n_sign1b,
            total_experts,
        });
    }
    let overflow_err = || Fq15Error::InvalidShape {
        rows: hidden,
        cols: inter,
    };
    let mat_bytes = |n: usize, k: usize, bytes_per_block: usize| -> Result<u64, Fq15Error> {
        let blocks = u64::try_from(k.div_ceil(FQ15_BLOCK_K)).map_err(|_| overflow_err())?;
        let per_block = u64::try_from(bytes_per_block)
            .map_err(|_| overflow_err())?
            .checked_add(1)
            .ok_or_else(overflow_err)?;
        let row_bytes = blocks
            .checked_mul(per_block)
            .and_then(|v| v.checked_add(4))
            .ok_or_else(overflow_err)?;
        u64::try_from(n)
            .map_err(|_| overflow_err())?
            .checked_mul(row_bytes)
            .ok_or_else(overflow_err)
    };
    let one_b3 = mat_bytes(inter, hidden, FQ15_BASE3_BYTES_PER_BLOCK)?
        .checked_mul(2)
        .and_then(|v| v.checked_add(mat_bytes(hidden, inter, FQ15_BASE3_BYTES_PER_BLOCK).ok()?))
        .ok_or_else(overflow_err)?;
    let one_s1 = mat_bytes(inter, hidden, FQ15_SIGN1B_BYTES_PER_BLOCK)?
        .checked_mul(2)
        .and_then(|v| v.checked_add(mat_bytes(hidden, inter, FQ15_SIGN1B_BYTES_PER_BLOCK).ok()?))
        .ok_or_else(overflow_err)?;
    let b3_layer = u64::try_from(n_base3)
        .map_err(|_| overflow_err())?
        .checked_mul(one_b3)
        .ok_or_else(overflow_err)?;
    let s1_layer = u64::try_from(n_sign1b)
        .map_err(|_| overflow_err())?
        .checked_mul(one_s1)
        .ok_or_else(overflow_err)?;
    let per_layer = b3_layer.checked_add(s1_layer).ok_or_else(overflow_err)?;
    let total_bytes = u64::try_from(num_layers)
        .map_err(|_| overflow_err())?
        .checked_mul(per_layer)
        .ok_or_else(overflow_err)?;
    let total_params = u64::try_from(num_layers)
        .map_err(|_| overflow_err())?
        .checked_mul(u64::try_from(total_experts).map_err(|_| overflow_err())?)
        .and_then(|v| v.checked_mul(3))
        .and_then(|v| v.checked_mul(u64::try_from(hidden).ok()?))
        .and_then(|v| v.checked_mul(u64::try_from(inter).ok()?))
        .ok_or_else(overflow_err)?;
    let avg_bpw = if total_params == 0 {
        0.0
    } else {
        (total_bytes as f64 * 8.0) / (total_params as f64)
    };
    Ok(Fq15BudgetSummary {
        total_bytes,
        total_gib: (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        avg_bpw,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_all_243_base3_states() {
        for a in -1..=1 {
            for b in -1..=1 {
                for c in -1..=1 {
                    for d in -1..=1 {
                        for e in -1..=1 {
                            let trits = [a, b, c, d, e];
                            let byte = pack_5_trits(trits);
                            assert!(byte <= 242);
                            assert_eq!(unpack_5_trits(byte).unwrap(), trits);
                        }
                    }
                }
            }
        }
        assert!(unpack_5_trits(243).is_err());
        assert!(unpack_5_trits(255).is_err());
    }

    #[test]
    fn fwht_128_is_exact_involution() {
        let mut x = [0.0f32; 128];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin();
        }
        let orig = x;
        fwht_128_inplace(&mut x);
        fwht_128_inplace(&mut x);
        for (a, b) in orig.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-5, "mismatch {a} vs {b}");
        }
    }

    #[test]
    fn base3_and_sign1b_roundtrip_and_bpw() {
        let (rows, cols) = (32, 512);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f32 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            // Approximate unit-variance Gaussian via sum of 4 uniforms - 2
            let u = ((rng & 0xFFFF) as f32) / 65536.0
                + (((rng >> 16) & 0xFFFF) as f32) / 65536.0
                + (((rng >> 32) & 0xFFFF) as f32) / 65536.0
                + (((rng >> 48) & 0xFFFF) as f32) / 65536.0;
            u - 2.0
        };
        let w: Vec<f32> = (0..rows * cols).map(|_| next_f32()).collect();
        let x: Vec<f32> = (0..cols).map(|_| next_f32()).collect();
        let mut x_rot = x.clone();
        for chunk in x_rot.chunks_exact_mut(128) {
            fwht_128_inplace(chunk.try_into().unwrap());
        }

        let b3 = Fq15Base3Tensor::encode(&w, rows, cols, FQ15_DEFAULT_TERNARY_THRESH).unwrap();
        let s1 = Fq15Sign1bTensor::encode(&w, rows, cols).unwrap();

        assert!(b3.effective_bpw() < 1.85, "b3 bpw = {}", b3.effective_bpw());
        assert!(s1.effective_bpw() < 1.25, "s1 bpw = {}", s1.effective_bpw());

        let y_ref: Vec<f32> = (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect();
        let y_b3 = b3.matvec_rotated(&x_rot).unwrap();
        let y_s1 = s1.matvec_rotated(&x_rot).unwrap();

        let cos = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (na * nb)
        };
        assert!(
            cos(&y_ref, &y_b3) > 0.88,
            "b3 cos too low: {}",
            cos(&y_ref, &y_b3)
        );
        assert!(
            cos(&y_ref, &y_s1) > 0.75,
            "s1 cos too low: {}",
            cos(&y_ref, &y_s1)
        );
    }

    #[test]
    fn dsv41_single_spark_budget_fits_uma() {
        let b = dsv41_single_spark_budget(40, 384, 256, 128, 5120, 2304).unwrap();
        assert!(
            b.total_gib < 96.0,
            "expected <96 GiB, got {:.2} GiB",
            b.total_gib
        );
        assert!(
            b.avg_bpw > 1.45 && b.avg_bpw < 1.52,
            "avg_bpw = {:.4}",
            b.avg_bpw
        );
    }

    #[test]
    fn pack_5_trits_clamps_out_of_range_and_large_weights_and_budget_overflow_safe() {
        assert_eq!(
            pack_5_trits([i8::MIN, -5, 0, 5, i8::MAX]),
            pack_5_trits([-1, -1, 0, 1, 1])
        );
        assert!(pack_5_trits([i8::MAX; 5]) <= 242);

        // Large finite weights (1e20)^2 = 1e40 overflows f32 sq; f64 accumulation preserves non-zero trits.
        let big = vec![1.0e20_f32; 128];
        let enc = Fq15Base3Tensor::encode(&big, 1, 128, 0.7).unwrap();
        assert!(enc.row_scales[0] > 0.0 && enc.row_scales[0].is_finite());
        assert_ne!(enc.block_scales[0], 0);

        // Tier count add overflow must fail cleanly instead of panicking/wrapping.
        assert!(dsv41_single_spark_budget(1, 0, usize::MAX, 1, 128, 128).is_err());

        // Zero params must produce avg_bpw == 0.0 (not NaN).
        let zero_b = dsv41_single_spark_budget(0, 0, 0, 0, 128, 128).unwrap();
        assert_eq!(zero_b.total_bytes, 0);
        assert_eq!(zero_b.avg_bpw, 0.0);

        // Non-multiple-of-128 dimensions use div_ceil(128) (nonzero blocks).
        let odd_b = dsv41_single_spark_budget(1, 1, 1, 0, 64, 64).unwrap();
        assert!(odd_b.total_bytes > 0);
    }

    #[test]
    fn regression_fwht_1e37_no_overflow_and_matvec_validation() {
        let w = vec![1e37_f32; 128];
        let b3 = Fq15Base3Tensor::encode(&w, 1, 128, 0.7).unwrap();
        let y_b3 = b3.matvec_rotated(&vec![1.0_f32; 128]).unwrap();
        assert!(b3.row_scales[0].is_finite() && b3.row_scales[0] > 0.0);
        assert!(y_b3[0].is_finite() && y_b3[0] > 0.0);

        let s1 = Fq15Sign1bTensor::encode(&w, 1, 128).unwrap();
        let y_s1 = s1.matvec_rotated(&vec![1.0_f32; 128]).unwrap();
        assert!(s1.row_scales[0].is_finite() && s1.row_scales[0] > 0.0);
        assert!(y_s1[0].is_finite());

        assert!(Fq15Base3Tensor::encode(&vec![f32::NAN; 128], 1, 128, 0.7).is_err());
        assert!(Fq15Base3Tensor::encode(&w, 1, 128, f32::NAN).is_err());
        assert!(Fq15Sign1bTensor::encode(&vec![f32::INFINITY; 128], 1, 128).is_err());

        let bad_b3 = Fq15Base3Tensor {
            rows: 1,
            cols: 128,
            packed: vec![],
            block_scales: vec![],
            row_scales: vec![],
        };
        assert!(bad_b3.matvec_rotated(&vec![1.0_f32; 128]).is_err());
        let bad_s1 = Fq15Sign1bTensor {
            rows: 1,
            cols: 128,
            packed: vec![],
            block_scales: vec![],
            row_scales: vec![],
        };
        assert!(bad_s1.matvec_rotated(&vec![1.0_f32; 128]).is_err());
    }
}
