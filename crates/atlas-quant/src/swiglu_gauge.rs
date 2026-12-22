// SPDX-License-Identifier: AGPL-3.0-only

//! Exact SwiGLU monomial gauge symmetries, shared-input block-Hadamard rotations,
//! `Folded-Keeper` 2:4 sparse `NVFP4` (`OMMA.SF.SP.168128`) with OBS/Block-LDLQ +
//! Hessian `EoRA`, and cross-expert Hungarian/Sinkhorn neuron alignment (`Git Re-Basin`).
//!
//! For a SwiGLU MLP or MoE expert
//! `f(x) = W_down (SiLU(W_gate x) * (W_up x))`, any monomial transformation
//! `(Pi, D)` in `M_{d_ff} = ({+/- 2^{k_j}})^{d_ff} |x S_{d_ff}` acts offline via:
//! - `W_gate' = Pi W_gate`
//! - `W_up'   = D Pi W_up`
//! - `W_down' = W_down Pi^T D^{-1}`
//!
//! This preserves `f(x)` identically at `0` runtime FLOPs and `0` metadata bytes, while
//! shifting `W_up`'s per-16 `UE4M3` block exponents losslessly and homogenizing or
//! structuring `W_down`'s 16-column `UE4M3` blocks and 4-element 2:4 sparse groups.

use std::fmt;
use thiserror::Error;

/// Number of elements sharing one `UE4M3` scale byte in dense `NVFP4`.
pub const NVFP4_BLOCK_SIZE: usize = 16;

/// Default block dimension for shared-input Walsh-Hadamard orthogonal gauge `H_128`.
pub const HADAMARD_BLOCK_128: usize = 128;

/// Maximum finite representable value in `UE4M3` (`e4m3fn`: `1.75 * 2^8 = 448.0`).
pub const UE4M3_MAX: f32 = 448.0;

/// Maximum finite magnitude in `E2M1` (`6.0`).
pub const E2M1_MAX: f32 = 6.0;

/// Exact lookup table mapping a 4-bit `E2M1` nibble (`0x0..=0xF`) to `f32`.
pub static E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Errors returned by SwiGLU gauge construction, quantization, or alignment routines.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SwigluGaugeError {
    /// Matrix dimensions are zero or fail format alignment constraints.
    #[error("invalid dimensions for {context}: [{rows}, {cols}]")]
    InvalidDimensions {
        /// Tensor or routine context.
        context: &'static str,
        /// Row count.
        rows: usize,
        /// Column count.
        cols: usize,
    },
    /// Slice length does not match expected shape product.
    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
        /// Tensor or routine context.
        context: &'static str,
    },
    /// Provided permutation is not a valid bijection on `0..len`.
    #[error("invalid permutation of length {len}: {detail}")]
    InvalidPermutation {
        /// Expected permutation length.
        len: usize,
        /// Validation failure reason.
        detail: String,
    },
    /// Monomial sign entry is not `+1` or `-1`.
    #[error("invalid monomial sign {value} at index {index} (expected +1 or -1)")]
    InvalidSign {
        /// Neuron index.
        index: usize,
        /// Provided invalid value.
        value: i8,
    },
    /// Exponent shift exceeds safe IEEE-754 / `UE4M3` bounds.
    #[error("invalid dyadic exponent shift {shift} at index {index} (allowed [-24, 24])")]
    InvalidExponentShift {
        /// Neuron index.
        index: usize,
        /// Provided exponent shift.
        shift: i8,
    },
    /// Hadamard block size is not a power of two dividing `dim`.
    #[error("invalid Hadamard block size {block_size} for dimension {dim}")]
    InvalidBlockSize {
        /// Block size requested.
        block_size: usize,
        /// Vector dimension.
        dim: usize,
    },
    /// Damped Hessian failed Cholesky factorization.
    #[error("non-positive-definite Hessian at column {column}")]
    NonPositiveDefiniteHessian {
        /// Column index where Cholesky pivot failed.
        column: usize,
    },
    /// `UE4M3` exponent shift overflowed or underflowed normal `UE4M3` range `[1, 15]`.
    #[error(
        "dyadic UE4M3 shift {shift} out of normal range at row {row}, block {block} (exp={exp})"
    )]
    Ue4m3ShiftOutOfRange {
        /// Row index.
        row: usize,
        /// Block index along K.
        block: usize,
        /// Original 4-bit `UE4M3` exponent.
        exp: u8,
        /// Requested shift.
        shift: i8,
    },
}

// ── Exact E2M1 / UE4M3 Scalar Primitives ────────────────────────────────────

/// Encode a single `f32` into a canonical 4-bit `E2M1` nibble (`-0.0` mapped to `+0.0`).
#[must_use]
#[inline]
pub fn encode_e2m1_rne(x: f32) -> u8 {
    if !x.is_finite() {
        return 0;
    }
    let u = x.to_bits();
    let sign = ((u >> 28) & 8) as u8;
    let abits = u & 0x7FFF_FFFF;
    let mag = u8::from(abits > 0x3E80_0000)
        + u8::from(abits >= 0x3F40_0000)
        + u8::from(abits > 0x3FA0_0000)
        + u8::from(abits >= 0x3FE0_0000)
        + u8::from(abits > 0x4020_0000)
        + u8::from(abits >= 0x4060_0000)
        + u8::from(abits > 0x40A0_0000);
    if mag == 0 { 0 } else { sign | mag }
}

/// Decode a 4-bit `E2M1` nibble (`0x0..=0xF`) to `f32`.
#[must_use]
#[inline]
pub fn decode_e2m1(nibble: u8) -> f32 {
    E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Encode a non-negative `f32` into unsigned `UE4M3` (`0x00..=0x7E`, max `448.0`) using RNE.
#[must_use]
#[inline]
pub fn encode_ue4m3_rne(value: f32) -> u8 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let clamped = value.min(UE4M3_MAX);
    if clamped < 0.015_625 {
        let scaled = clamped * 512.0;
        let floor = scaled.floor();
        let frac = scaled - floor;
        let base = floor as u8;
        let rounded = if frac > 0.5 || (frac == 0.5 && (base & 1) == 1) {
            base + 1
        } else {
            base
        };
        return if rounded >= 8 { 0x08 } else { rounded };
    }
    let bits = clamped.to_bits();
    let f32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f32_mant = bits & 0x007F_FFFF;
    let mut exp = (f32_exp + 7) as u8;
    let mut mant = (f32_mant >> 20) as u8;
    let rem = f32_mant & 0x000F_FFFF;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (mant & 1) == 1) {
        mant += 1;
        if mant == 8 {
            mant = 0;
            exp += 1;
        }
    }
    if exp > 15 || (exp == 15 && mant >= 7) {
        return 0x7E;
    }
    (exp << 3) | mant
}

/// Decode a `UE4M3` / signed `E4M3fn` byte (`NaN` mapped to `0.0`) into `f32`.
#[must_use]
#[inline]
pub fn decode_ue4m3(byte: u8) -> f32 {
    let sign = (byte >> 7) & 1;
    let exp = u32::from((byte >> 3) & 0x0F);
    let mant = u32::from(byte & 0x07);
    let mag = if exp == 0 {
        (mant as f32) * (1.0 / 512.0)
    } else if exp == 15 && mant == 7 {
        0.0
    } else {
        f32::from_bits(((exp + 120) << 23) | (mant << 20))
    };
    if sign != 0 { -mag } else { mag }
}

/// Encode a signed `f32` into `FP8 E4M3fn` (`[-448.0, 448.0]`) using RNE.
#[must_use]
#[inline]
pub fn encode_signed_e4m3_rne(value: f32) -> u8 {
    if !value.is_finite() || value == 0.0 {
        return 0;
    }
    let mag = encode_ue4m3_rne(value.abs());
    if value.is_sign_negative() && mag != 0 {
        mag | 0x80
    } else {
        mag
    }
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn ldexp_f64(x: f64, exp: i32) -> f64 {
    x * 2.0_f64.powi(exp)
}

#[inline]
fn ldexp_f32(x: f32, exp: i32) -> f32 {
    x * 2.0_f32.powi(exp)
}

// ── SwiGLU Weight Container & Exact Reference Forward ───────────────────────

/// Weight matrices `(W_gate, W_up, W_down)` of a single SwiGLU MLP or MoE expert.
///
/// Shapes in row-major order:
/// - `w_gate`: `[d_ff, d_model]`
/// - `w_up`:   `[d_ff, d_model]`
/// - `w_down`: `[d_model, d_ff]`
#[derive(Debug, Clone, PartialEq)]
pub struct SwigluWeights<T> {
    d_model: usize,
    d_ff: usize,
    w_gate: Vec<T>,
    w_up: Vec<T>,
    w_down: Vec<T>,
}

impl<T: Copy> SwigluWeights<T> {
    /// Construct validated SwiGLU weights for `(d_model, d_ff)`.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::InvalidDimensions`] if `d_model == 0` or `d_ff == 0`,
    /// or [`SwigluGaugeError::DimensionMismatch`] if any matrix length disagrees with `d_model * d_ff`.
    pub fn try_new(
        d_model: usize,
        d_ff: usize,
        w_gate: Vec<T>,
        w_up: Vec<T>,
        w_down: Vec<T>,
    ) -> Result<Self, SwigluGaugeError> {
        if d_model == 0 || d_ff == 0 {
            return Err(SwigluGaugeError::InvalidDimensions {
                context: "SwigluWeights",
                rows: d_ff,
                cols: d_model,
            });
        }
        let expected = d_model * d_ff;
        if w_gate.len() != expected {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected,
                actual: w_gate.len(),
                context: "w_gate",
            });
        }
        if w_up.len() != expected {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected,
                actual: w_up.len(),
                context: "w_up",
            });
        }
        if w_down.len() != expected {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected,
                actual: w_down.len(),
                context: "w_down",
            });
        }
        Ok(Self {
            d_model,
            d_ff,
            w_gate,
            w_up,
            w_down,
        })
    }

    /// Model hidden size `d_model`.
    #[must_use]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Intermediate feed-forward size `d_ff`.
    #[must_use]
    pub fn d_ff(&self) -> usize {
        self.d_ff
    }

    /// Gate projection `[d_ff, d_model]`.
    #[must_use]
    pub fn w_gate(&self) -> &[T] {
        &self.w_gate
    }

    /// Up projection `[d_ff, d_model]`.
    #[must_use]
    pub fn w_up(&self) -> &[T] {
        &self.w_up
    }

    /// Down projection `[d_model, d_ff]`.
    #[must_use]
    pub fn w_down(&self) -> &[T] {
        &self.w_down
    }
}

impl SwigluWeights<f64> {
    /// Evaluate `f(x) = W_down (SiLU(W_gate x) * (W_up x))` in `f64` for a batch `[m, d_model]`.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::DimensionMismatch`] if `x_batch.len() != m * d_model`.
    pub fn forward_batch_f64(
        &self,
        x_batch: &[f64],
        m: usize,
    ) -> Result<Vec<f64>, SwigluGaugeError> {
        let expected = m * self.d_model;
        if x_batch.len() != expected {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected,
                actual: x_batch.len(),
                context: "SwigluWeights::forward_batch_f64",
            });
        }
        let mut out = vec![0.0_f64; expected];
        let mut hidden = vec![0.0_f64; self.d_ff];
        for tok in 0..m {
            let x = &x_batch[tok * self.d_model..(tok + 1) * self.d_model];
            for (j, h_slot) in hidden.iter_mut().enumerate() {
                let row = j * self.d_model;
                let mut g = 0.0_f64;
                let mut u = 0.0_f64;
                for (c, &xc) in x.iter().enumerate() {
                    g += self.w_gate[row + c] * xc;
                    u += self.w_up[row + c] * xc;
                }
                *h_slot = silu_f64(g) * u;
            }
            let y = &mut out[tok * self.d_model..(tok + 1) * self.d_model];
            for (r, y_slot) in y.iter_mut().enumerate() {
                let row = r * self.d_ff;
                // Neumaier compensated summation ensures permutation invariance to < 1 ULP (< 1e-15).
                let mut acc = 0.0_f64;
                let mut comp = 0.0_f64;
                for (j, &hj) in hidden.iter().enumerate() {
                    let term = self.w_down[row + j] * hj;
                    let t = acc + term;
                    if acc.abs() >= term.abs() {
                        comp += (acc - t) + term;
                    } else {
                        comp += (term - t) + acc;
                    }
                    acc = t;
                }
                *y_slot = acc + comp;
            }
        }
        Ok(out)
    }
}

impl SwigluWeights<f32> {
    /// Promote all three weight matrices to `f64`.
    #[must_use]
    pub fn to_f64(&self) -> SwigluWeights<f64> {
        SwigluWeights {
            d_model: self.d_model,
            d_ff: self.d_ff,
            w_gate: self.w_gate.iter().map(|&v| f64::from(v)).collect(),
            w_up: self.w_up.iter().map(|&v| f64::from(v)).collect(),
            w_down: self.w_down.iter().map(|&v| f64::from(v)).collect(),
        }
    }

    /// Compute SwiGLU hidden activations `H = SiLU(X W_gate^T) * (X W_up^T)` (`[m, d_ff]`).
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::DimensionMismatch`] if `x_batch.len() != m * d_model`.
    pub fn hidden_activations_f32(
        &self,
        x_batch: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, SwigluGaugeError> {
        let expected = m * self.d_model;
        if x_batch.len() != expected {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected,
                actual: x_batch.len(),
                context: "SwigluWeights::hidden_activations_f32",
            });
        }
        let mut h = vec![0.0_f32; m * self.d_ff];
        for tok in 0..m {
            let x = &x_batch[tok * self.d_model..(tok + 1) * self.d_model];
            let h_row = &mut h[tok * self.d_ff..(tok + 1) * self.d_ff];
            for (j, h_slot) in h_row.iter_mut().enumerate() {
                let row = j * self.d_model;
                let mut g = 0.0_f32;
                let mut u = 0.0_f32;
                for (c, &xc) in x.iter().enumerate() {
                    g += self.w_gate[row + c] * xc;
                    u += self.w_up[row + c] * xc;
                }
                *h_slot = silu_f32(g) * u;
            }
        }
        Ok(h)
    }

    /// Evaluate `f(x) = W_down (SiLU(W_gate x) * (W_up x))` in `f32` for `[m, d_model]`.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::DimensionMismatch`] if `x_batch.len() != m * d_model`.
    pub fn forward_batch_f32(
        &self,
        x_batch: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, SwigluGaugeError> {
        let h = self.hidden_activations_f32(x_batch, m)?;
        let mut out = vec![0.0_f32; m * self.d_model];
        for tok in 0..m {
            let h_row = &h[tok * self.d_ff..(tok + 1) * self.d_ff];
            let y = &mut out[tok * self.d_model..(tok + 1) * self.d_model];
            for (r, y_slot) in y.iter_mut().enumerate() {
                let row = r * self.d_ff;
                let mut acc = 0.0_f32;
                for (j, &hj) in h_row.iter().enumerate() {
                    acc += self.w_down[row + j] * hj;
                }
                *y_slot = acc;
            }
        }
        Ok(out)
    }
}

// ── Dense NVFP4 & 2:4 Sparse NVFP4 Host Tensors ─────────────────────────────

/// Host-side dense `NVFP4` tensor (`E2M1` packed nibbles + per-16 `UE4M3` block scales + `f32` `scale2`).
#[derive(Debug, Clone, PartialEq)]
pub struct Nvfp4Tensor {
    rows: usize,
    cols: usize,
    packed_e2m1: Vec<u8>,
    ue4m3_scales: Vec<u8>,
    global_scale: f32,
}

impl Nvfp4Tensor {
    /// Quantize a row-major `[rows, cols]` `f32` matrix into `NVFP4` using round-to-nearest.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::InvalidDimensions`] if `rows == 0`, `cols == 0`, or `cols % 16 != 0`,
    /// or [`SwigluGaugeError::DimensionMismatch`] if `weights.len() != rows * cols`.
    pub fn quantize_rtn(
        weights: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Self, SwigluGaugeError> {
        let global_max = validate_nvfp4_input(weights, rows, cols)?;
        let global_scale = if global_max > 0.0 {
            global_max / (E2M1_MAX * UE4M3_MAX)
        } else {
            1.0
        };
        Self::quantize_with_global_scale(weights, rows, cols, global_scale)
    }

    /// Quantize `[rows, cols]` into `NVFP4` with a caller-specified `global_scale` (`scale2`).
    ///
    /// # Errors
    /// Returns an error if dimensions are invalid or `global_scale` is non-positive/non-finite.
    pub fn quantize_with_global_scale(
        weights: &[f32],
        rows: usize,
        cols: usize,
        global_scale: f32,
    ) -> Result<Self, SwigluGaugeError> {
        let _ = validate_nvfp4_input(weights, rows, cols)?;
        let safe_global = if global_scale.is_finite() && global_scale > 0.0 {
            global_scale
        } else {
            1.0
        };
        let inv_global = 1.0 / safe_global;
        let blocks_per_row = cols / NVFP4_BLOCK_SIZE;
        let mut packed_e2m1 = vec![0_u8; (rows * cols) / 2];
        let mut ue4m3_scales = vec![0_u8; rows * blocks_per_row];

        for r in 0..rows {
            let row_w = &weights[r * cols..(r + 1) * cols];
            for b in 0..blocks_per_row {
                let blk = &row_w[b * NVFP4_BLOCK_SIZE..(b + 1) * NVFP4_BLOCK_SIZE];
                let mut bmax = 0.0_f32;
                for &v in blk {
                    bmax = bmax.max(v.abs());
                }
                let sc_byte = encode_ue4m3_rne(bmax * inv_global * (1.0 / E2M1_MAX));
                ue4m3_scales[r * blocks_per_row + b] = sc_byte;
                let eff = decode_ue4m3(sc_byte) * safe_global;
                let inv_eff = if eff > 0.0 { 1.0 / eff } else { 0.0 };

                let pack_base = (r * cols + b * NVFP4_BLOCK_SIZE) / 2;
                for pair in 0..8 {
                    let lo = encode_e2m1_rne(blk[2 * pair] * inv_eff);
                    let hi = encode_e2m1_rne(blk[2 * pair + 1] * inv_eff);
                    packed_e2m1[pack_base + pair] = lo | (hi << 4);
                }
            }
        }
        Ok(Self {
            rows,
            cols,
            packed_e2m1,
            ue4m3_scales,
            global_scale: safe_global,
        })
    }

    /// Quantize `[rows, cols]` into `NVFP4` searching neighboring `UE4M3` codes per 16-block
    /// to minimize block squared reconstruction error.
    ///
    /// # Errors
    /// Returns an error if dimensions are invalid.
    pub fn quantize_mse_optimal(
        weights: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Self, SwigluGaugeError> {
        let global_max = validate_nvfp4_input(weights, rows, cols)?;
        let global_scale = if global_max > 0.0 {
            global_max / (E2M1_MAX * UE4M3_MAX)
        } else {
            1.0
        };
        let inv_global = 1.0 / global_scale;
        let blocks_per_row = cols / NVFP4_BLOCK_SIZE;
        let mut packed_e2m1 = vec![0_u8; (rows * cols) / 2];
        let mut ue4m3_scales = vec![0_u8; rows * blocks_per_row];

        for r in 0..rows {
            let row_w = &weights[r * cols..(r + 1) * cols];
            for b in 0..blocks_per_row {
                let blk = &row_w[b * NVFP4_BLOCK_SIZE..(b + 1) * NVFP4_BLOCK_SIZE];
                let mut bmax = 0.0_f32;
                for &v in blk {
                    bmax = bmax.max(v.abs());
                }
                let center = encode_ue4m3_rne(bmax * inv_global * (1.0 / E2M1_MAX));
                let lo_code = center.saturating_sub(6);
                let hi_code = (center + 4).min(0x7E);
                let mut best_code = center;
                let mut best_err = f32::INFINITY;
                for cand in lo_code..=hi_code {
                    let eff = decode_ue4m3(cand) * global_scale;
                    let inv_eff = if eff > 0.0 { 1.0 / eff } else { 0.0 };
                    let mut err = 0.0_f32;
                    for &v in blk {
                        let q = decode_e2m1(encode_e2m1_rne(v * inv_eff)) * eff;
                        let d = v - q;
                        err += d * d;
                    }
                    if err < best_err {
                        best_err = err;
                        best_code = cand;
                    }
                }
                ue4m3_scales[r * blocks_per_row + b] = best_code;
                let eff = decode_ue4m3(best_code) * global_scale;
                let inv_eff = if eff > 0.0 { 1.0 / eff } else { 0.0 };
                let pack_base = (r * cols + b * NVFP4_BLOCK_SIZE) / 2;
                for pair in 0..8 {
                    let lo = encode_e2m1_rne(blk[2 * pair] * inv_eff);
                    let hi = encode_e2m1_rne(blk[2 * pair + 1] * inv_eff);
                    packed_e2m1[pack_base + pair] = lo | (hi << 4);
                }
            }
        }
        Ok(Self {
            rows,
            cols,
            packed_e2m1,
            ue4m3_scales,
            global_scale,
        })
    }

    /// Number of rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Packed canonical `E2M1` nibble pairs (`rows * cols / 2` bytes).
    #[must_use]
    pub fn packed_e2m1(&self) -> &[u8] {
        &self.packed_e2m1
    }

    /// Per-16 `UE4M3` block scale bytes (`rows * cols / 16` bytes).
    #[must_use]
    pub fn ue4m3_scales(&self) -> &[u8] {
        &self.ue4m3_scales
    }

    /// Per-tensor FP32 `scale2` multiplier.
    #[must_use]
    pub fn global_scale(&self) -> f32 {
        self.global_scale
    }

    /// Dequantize into a dense row-major `[rows, cols]` `f32` vector.
    #[must_use]
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.rows * self.cols];
        let blocks_per_row = self.cols / NVFP4_BLOCK_SIZE;
        for r in 0..self.rows {
            for b in 0..blocks_per_row {
                let eff =
                    decode_ue4m3(self.ue4m3_scales[r * blocks_per_row + b]) * self.global_scale;
                let base_idx = r * self.cols + b * NVFP4_BLOCK_SIZE;
                let pack_base = base_idx / 2;
                for pair in 0..8 {
                    let byte = self.packed_e2m1[pack_base + pair];
                    out[base_idx + 2 * pair] = decode_e2m1(byte & 0x0F) * eff;
                    out[base_idx + 2 * pair + 1] = decode_e2m1(byte >> 4) * eff;
                }
            }
        }
        out
    }

    /// Empirical Shannon entropy in bits-per-weight (`bpw`) under the `DFloat4` symbol model
    /// (packed 2-nibble `E2M1` bytes + row-delta `UE4M3` scale bytes).
    #[must_use]
    pub fn shannon_entropy_bpw(&self) -> f64 {
        let total_weights = (self.rows * self.cols) as f64;
        if total_weights == 0.0 {
            return 0.0;
        }
        let mut pair_hist = [0_u64; 256];
        for &b in &self.packed_e2m1 {
            pair_hist[b as usize] += 1;
        }
        let pair_bits = shannon_total_bits(&pair_hist, self.packed_e2m1.len() as u64);

        let blocks_per_row = self.cols / NVFP4_BLOCK_SIZE;
        let mut delta_hist = [0_u64; 256];
        for r in 0..self.rows {
            let mut prev = 0_u8;
            for b in 0..blocks_per_row {
                let cur = self.ue4m3_scales[r * blocks_per_row + b];
                let delta = cur.wrapping_sub(prev);
                delta_hist[delta as usize] += 1;
                prev = cur;
            }
        }
        let scale_bits = shannon_total_bits(&delta_hist, self.ue4m3_scales.len() as u64);
        (pair_bits + scale_bits + 32.0) / total_weights
    }
}

fn validate_nvfp4_input(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> Result<f32, SwigluGaugeError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLOCK_SIZE) {
        return Err(SwigluGaugeError::InvalidDimensions {
            context: "Nvfp4Tensor",
            rows,
            cols,
        });
    }
    let expected = rows * cols;
    if weights.len() != expected {
        return Err(SwigluGaugeError::DimensionMismatch {
            expected,
            actual: weights.len(),
            context: "Nvfp4Tensor::weights",
        });
    }
    let mut gmax = 0.0_f32;
    for &v in weights {
        if v.is_finite() {
            gmax = gmax.max(v.abs());
        }
    }
    Ok(gmax)
}

fn shannon_total_bits(hist: &[u64; 256], total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let n = total as f64;
    let mut bits = 0.0_f64;
    for &c in hist {
        if c > 0 {
            let p = (c as f64) / n;
            bits -= (c as f64) * p.log2();
        }
    }
    bits
}

// ── Part 1A: Lossless SwiGLU Monomial Gauge M_{d_ff} ────────────────────────

/// Element `(Pi, D)` of the SwiGLU Monomial Gauge Group
/// `M_{d_ff} = ({+/- 2^{k_j}})^{d_ff} |x S_{d_ff}`.
///
/// For new neuron index `j in 0..d_ff`:
/// - `perm[j]` gives the source neuron index in `0..d_ff` (`(Pi v)[j] = v[perm[j]]`).
/// - `D_{jj} = signs[j] * 2^{exp_shifts[j]}` scales `W_up[j, :]` and `D_{jj}^{-1}` scales `W_down[:, j]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonomialGauge {
    perm: Vec<usize>,
    signs: Vec<i8>,
    exp_shifts: Vec<i8>,
}

impl MonomialGauge {
    /// Construct the identity gauge of dimension `d_ff`.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::InvalidDimensions`] if `d_ff == 0`.
    pub fn identity(d_ff: usize) -> Result<Self, SwigluGaugeError> {
        if d_ff == 0 {
            return Err(SwigluGaugeError::InvalidDimensions {
                context: "MonomialGauge::identity",
                rows: d_ff,
                cols: d_ff,
            });
        }
        Ok(Self {
            perm: (0..d_ff).collect(),
            signs: vec![1; d_ff],
            exp_shifts: vec![0; d_ff],
        })
    }

    /// Construct and validate a monomial gauge `(perm, signs, exp_shifts)`.
    ///
    /// # Errors
    /// Returns an error if `perm` is not a bijection on `0..d_ff`, any sign is not `+/-1`,
    /// or any exponent shift lies outside `[-24, 24]`.
    pub fn try_new(
        perm: Vec<usize>,
        signs: Vec<i8>,
        exp_shifts: Vec<i8>,
    ) -> Result<Self, SwigluGaugeError> {
        let len = perm.len();
        if len == 0 {
            return Err(SwigluGaugeError::InvalidDimensions {
                context: "MonomialGauge",
                rows: 0,
                cols: 0,
            });
        }
        if signs.len() != len {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: len,
                actual: signs.len(),
                context: "MonomialGauge::signs",
            });
        }
        if exp_shifts.len() != len {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: len,
                actual: exp_shifts.len(),
                context: "MonomialGauge::exp_shifts",
            });
        }
        let mut seen = vec![false; len];
        for (idx, &p) in perm.iter().enumerate() {
            if p >= len {
                return Err(SwigluGaugeError::InvalidPermutation {
                    len,
                    detail: format!("entry {p} at {idx} out of bounds"),
                });
            }
            if seen[p] {
                return Err(SwigluGaugeError::InvalidPermutation {
                    len,
                    detail: format!("duplicate target {p} at {idx}"),
                });
            }
            seen[p] = true;
        }
        for (index, &s) in signs.iter().enumerate() {
            if s != 1 && s != -1 {
                return Err(SwigluGaugeError::InvalidSign { index, value: s });
            }
        }
        for (index, &shift) in exp_shifts.iter().enumerate() {
            if !(-24..=24).contains(&shift) {
                return Err(SwigluGaugeError::InvalidExponentShift { index, shift });
            }
        }
        Ok(Self {
            perm,
            signs,
            exp_shifts,
        })
    }

    /// Intermediate dimension `d_ff`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.perm.len()
    }

    /// Always `false` because validated `MonomialGauge` has `len >= 1`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.perm.is_empty()
    }

    /// Neuron permutation `perm[new_j] = old_j`.
    #[must_use]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Per-neuron sign `+/- 1`.
    #[must_use]
    pub fn signs(&self) -> &[i8] {
        &self.signs
    }

    /// Per-neuron power-of-two shift `k_j`.
    #[must_use]
    pub fn exp_shifts(&self) -> &[i8] {
        &self.exp_shifts
    }

    /// Group composition `next o self` (applying `self`, then `next`).
    ///
    /// # Errors
    /// Returns an error if dimensions mismatch or combined shifts exceed `[-24, 24]`.
    pub fn compose(&self, next: &Self) -> Result<Self, SwigluGaugeError> {
        let n = self.len();
        if next.len() != n {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: n,
                actual: next.len(),
                context: "MonomialGauge::compose",
            });
        }
        let mut perm = vec![0_usize; n];
        let mut signs = vec![1_i8; n];
        let mut exp_shifts = vec![0_i8; n];
        for j in 0..n {
            let mid = next.perm[j];
            perm[j] = self.perm[mid];
            signs[j] = next.signs[j] * self.signs[mid];
            let sum = i16::from(next.exp_shifts[j]) + i16::from(self.exp_shifts[mid]);
            if !(-24..=24).contains(&sum) {
                return Err(SwigluGaugeError::InvalidExponentShift {
                    index: j,
                    shift: sum.clamp(i16::from(i8::MIN), i16::from(i8::MAX)) as i8,
                });
            }
            exp_shifts[j] = sum as i8;
        }
        Self::try_new(perm, signs, exp_shifts)
    }

    /// Exact group inverse `g^{-1}` in `M_{d_ff}` such that `self.compose(&self.inverse()) == identity`.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let n = self.len();
        let mut inv_perm = vec![0_usize; n];
        let mut inv_signs = vec![1_i8; n];
        let mut inv_shifts = vec![0_i8; n];
        for (new_j, &old_j) in self.perm.iter().enumerate() {
            inv_perm[old_j] = new_j;
            inv_signs[old_j] = self.signs[new_j];
            inv_shifts[old_j] = -self.exp_shifts[new_j];
        }
        Self {
            perm: inv_perm,
            signs: inv_signs,
            exp_shifts: inv_shifts,
        }
    }

    /// Apply `(Pi W_gate, D Pi W_up, W_down Pi^T D^{-1})` in `f64` with `0` mantissa rounding.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::DimensionMismatch`] if `weights.d_ff() != self.len()`.
    pub fn apply_f64(
        &self,
        weights: &SwigluWeights<f64>,
    ) -> Result<SwigluWeights<f64>, SwigluGaugeError> {
        let d_ff = weights.d_ff();
        let d_model = weights.d_model();
        if d_ff != self.len() {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: self.len(),
                actual: d_ff,
                context: "MonomialGauge::apply_f64",
            });
        }
        let mut w_gate = vec![0.0_f64; d_ff * d_model];
        let mut w_up = vec![0.0_f64; d_ff * d_model];
        let mut w_down = vec![0.0_f64; d_model * d_ff];

        for new_j in 0..d_ff {
            let old_j = self.perm[new_j];
            let s = f64::from(self.signs[new_j]);
            let k = i32::from(self.exp_shifts[new_j]);
            let dst_row = new_j * d_model;
            let src_row = old_j * d_model;
            w_gate[dst_row..dst_row + d_model]
                .copy_from_slice(&weights.w_gate[src_row..src_row + d_model]);
            for c in 0..d_model {
                w_up[dst_row + c] = ldexp_f64(s * weights.w_up[src_row + c], k);
            }
            for r in 0..d_model {
                w_down[r * d_ff + new_j] = ldexp_f64(s * weights.w_down[r * d_ff + old_j], -k);
            }
        }
        SwigluWeights::try_new(d_model, d_ff, w_gate, w_up, w_down)
    }

    /// Apply `(Pi W_gate, D Pi W_up, W_down Pi^T D^{-1})` in `f32` with `0` mantissa rounding.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::DimensionMismatch`] if `weights.d_ff() != self.len()`.
    pub fn apply_f32(
        &self,
        weights: &SwigluWeights<f32>,
    ) -> Result<SwigluWeights<f32>, SwigluGaugeError> {
        let d_ff = weights.d_ff();
        let d_model = weights.d_model();
        if d_ff != self.len() {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: self.len(),
                actual: d_ff,
                context: "MonomialGauge::apply_f32",
            });
        }
        let mut w_gate = vec![0.0_f32; d_ff * d_model];
        let mut w_up = vec![0.0_f32; d_ff * d_model];
        let mut w_down = vec![0.0_f32; d_model * d_ff];

        for new_j in 0..d_ff {
            let old_j = self.perm[new_j];
            let s = f32::from(self.signs[new_j]);
            let k = i32::from(self.exp_shifts[new_j]);
            let dst_row = new_j * d_model;
            let src_row = old_j * d_model;
            w_gate[dst_row..dst_row + d_model]
                .copy_from_slice(&weights.w_gate[src_row..src_row + d_model]);
            for c in 0..d_model {
                w_up[dst_row + c] = ldexp_f32(s * weights.w_up[src_row + c], k);
            }
            for r in 0..d_model {
                w_down[r * d_ff + new_j] = ldexp_f32(s * weights.w_down[r * d_ff + old_j], -k);
            }
        }
        SwigluWeights::try_new(d_model, d_ff, w_gate, w_up, w_down)
    }

    /// Directly transform an already-quantized `W_up` `Nvfp4Tensor` by permuting rows,
    /// flipping non-zero `E2M1` sign bits where `signs[j] == -1`, and adding `exp_shifts[j]`
    /// directly to normal `UE4M3` exponents (`0`-ULP lossless exponent shift!).
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::Ue4m3ShiftOutOfRange`] if any non-zero `UE4M3` block scale
    /// is subnormal or shifts outside normal `UE4M3` range (`exp in 1..=15`, `<= 448.0`).
    pub fn transform_nvfp4_up_lossless(
        &self,
        up_q: &Nvfp4Tensor,
    ) -> Result<Nvfp4Tensor, SwigluGaugeError> {
        if up_q.rows() != self.len() {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: self.len(),
                actual: up_q.rows(),
                context: "MonomialGauge::transform_nvfp4_up_lossless",
            });
        }
        let cols = up_q.cols();
        let blocks_per_row = cols / NVFP4_BLOCK_SIZE;
        let bytes_per_row = cols / 2;
        let mut packed_e2m1 = vec![0_u8; up_q.packed_e2m1.len()];
        let mut ue4m3_scales = vec![0_u8; up_q.ue4m3_scales.len()];

        for new_j in 0..self.len() {
            let old_j = self.perm[new_j];
            let flip_sign = self.signs[new_j] < 0;
            let shift = self.exp_shifts[new_j];

            for b in 0..blocks_per_row {
                let sc = up_q.ue4m3_scales[old_j * blocks_per_row + b];
                let shifted_sc = if sc == 0 {
                    0
                } else {
                    let exp = (sc >> 3) & 0x0F;
                    let mant = sc & 0x07;
                    if exp == 0 {
                        return Err(SwigluGaugeError::Ue4m3ShiftOutOfRange {
                            row: old_j,
                            block: b,
                            exp,
                            shift,
                        });
                    }
                    let new_exp = i16::from(exp) + i16::from(shift);
                    if !(1..=15).contains(&new_exp) || (new_exp == 15 && mant >= 7) {
                        return Err(SwigluGaugeError::Ue4m3ShiftOutOfRange {
                            row: old_j,
                            block: b,
                            exp,
                            shift,
                        });
                    }
                    ((new_exp as u8) << 3) | mant
                };
                ue4m3_scales[new_j * blocks_per_row + b] = shifted_sc;
            }

            let src_bytes = &up_q.packed_e2m1[old_j * bytes_per_row..(old_j + 1) * bytes_per_row];
            let dst_bytes = &mut packed_e2m1[new_j * bytes_per_row..(new_j + 1) * bytes_per_row];
            if !flip_sign {
                dst_bytes.copy_from_slice(src_bytes);
            } else {
                for (dst, &src) in dst_bytes.iter_mut().zip(src_bytes.iter()) {
                    let lo = src & 0x0F;
                    let hi = src >> 4;
                    let lo_f = if (lo & 0x07) == 0 { 0 } else { lo ^ 0x08 };
                    let hi_f = if (hi & 0x07) == 0 { 0 } else { hi ^ 0x08 };
                    *dst = lo_f | (hi_f << 4);
                }
            }
        }

        Ok(Nvfp4Tensor {
            rows: up_q.rows,
            cols,
            packed_e2m1,
            ue4m3_scales,
            global_scale: up_q.global_scale,
        })
    }
}

// ── Dyadic Scale Balancing & Dense 16-Block Grouping (Part 1C) ──────────────

/// Policy for choosing dyadic diagonal `D_{jj} = 2^{k_j}` shifts on `(W_up, W_down)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DyadicBalanceMode {
    /// Unit diagonal (`k_j = 0`, pure permutation in `S_{d_ff}`).
    #[default]
    Disabled,
    /// Equalize `W_down` column RMS into a single octave using safe `k_j <= 0` shifts
    /// that keep `W_up`'s `global_scale` intact and `UE4M3` scales normal (`W4A16`-optimal).
    WeightColumnOctave {
        /// Maximum downward octave shift magnitude on `W_up` (e.g. `3` or `4`).
        max_octaves: u8,
    },
    /// SmoothQuant-style activation/weight dyadic balance `k_j ~ 0.5 * log2(||w_down[:,j]|| / sigma_h[j])`
    /// so both runtime `h` and `W_down` have matched 16-block scales (`W4A4`-optimal).
    ActivationWeightSmooth {
        /// Maximum octave shift `|k_j|`.
        max_octaves: u8,
    },
}

/// Neuron 16-block grouping strategy for dense `NVFP4` (`W4A16` / `W4A4`) on `W_down`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseGroupingStrategy {
    /// Preserve checkpoint neuron ordering.
    Identity,
    /// Sort neurons monotonically by post-dyadic `W_down` column RMS (`W4A16` scale homogeneity).
    ScaleSorted,
    /// Disperse VIP neurons across 16-blocks via Latin-striped importance tiers.
    LatinStriped,
    /// Group co-activating / row-correlated neurons into 16-blocks (Slepian `amax` minimization).
    CorrelatedActivation,
}

struct NeuronStats {
    down_col_l2: Vec<f64>,
    act_rms: Vec<f64>,
    up_row_max: Vec<f64>,
}

fn compute_neuron_stats(
    weights: &SwigluWeights<f32>,
    hidden_acts: &[f32],
    num_tokens: usize,
) -> Result<NeuronStats, SwigluGaugeError> {
    let d_ff = weights.d_ff();
    let d_model = weights.d_model();
    if num_tokens == 0 || hidden_acts.len() != num_tokens * d_ff {
        return Err(SwigluGaugeError::DimensionMismatch {
            expected: num_tokens.max(1) * d_ff,
            actual: hidden_acts.len(),
            context: "compute_neuron_stats::hidden_acts",
        });
    }
    let mut down_col_l2 = vec![0.0_f64; d_ff];
    for r in 0..d_model {
        let row = r * d_ff;
        for (j, slot) in down_col_l2.iter_mut().enumerate() {
            let v = f64::from(weights.w_down[row + j]);
            *slot += v * v;
        }
    }
    for v in &mut down_col_l2 {
        *v = v.sqrt();
    }

    let mut act_rms = vec![0.0_f64; d_ff];
    for tok in 0..num_tokens {
        let h_row = &hidden_acts[tok * d_ff..(tok + 1) * d_ff];
        for (slot, &hj) in act_rms.iter_mut().zip(h_row.iter()) {
            let v = f64::from(hj);
            *slot += v * v;
        }
    }
    let inv_m = 1.0 / (num_tokens as f64);
    for v in &mut act_rms {
        *v = (*v * inv_m).sqrt().max(1e-12);
    }

    let mut up_row_max = vec![0.0_f64; d_ff];
    for (j, slot) in up_row_max.iter_mut().enumerate() {
        let row = &weights.w_up[j * d_model..(j + 1) * d_model];
        let mut rmax = 0.0_f64;
        for &v in row {
            rmax = rmax.max(f64::from(v.abs()));
        }
        *slot = rmax.max(1e-12);
    }
    Ok(NeuronStats {
        down_col_l2,
        act_rms,
        up_row_max,
    })
}

fn compute_dyadic_shifts_for_neurons(
    down_col_l2: &[f64],
    act_rms: &[f64],
    up_row_max: &[f64],
    mode: DyadicBalanceMode,
) -> Vec<i8> {
    let d_ff = down_col_l2.len();
    match mode {
        DyadicBalanceMode::Disabled => vec![0; d_ff],
        DyadicBalanceMode::WeightColumnOctave { max_octaves } => {
            if max_octaves == 0 {
                return vec![0; d_ff];
            }
            let max_k = i32::from(max_octaves.min(8));
            let mut sorted = down_col_l2.to_vec();
            sorted.sort_by(|a, b| a.total_cmp(b));
            // Target the 90th-percentile column norm so smaller columns scale UP (`k_j <= 0`)
            // without blowing up `W_down` global max or `W_up` global max!
            let target = sorted[(d_ff * 9) / 10].max(1e-12);
            let global_up_max = up_row_max.iter().copied().fold(1e-12_f64, f64::max);
            let mut shifts = vec![0_i8; d_ff];
            for j in 0..d_ff {
                let col_norm = down_col_l2[j].max(1e-12);
                // We want `2^{-k_j} * col_norm ≈ target` => `k_j ≈ round(log2(col_norm / target))`.
                let desired = (col_norm / target).log2().round() as i32;
                // Ensure `2^{k_j} * up_row_max[j] <= global_up_max` so `W_up` global_scale doesn't grow,
                // and row `j` of `W_up` stays well above UE4M3 subnormals.
                let max_up_headroom = (global_up_max / up_row_max[j]).log2().floor() as i32;
                let min_up_floor = ((global_up_max * 2.0_f64.powi(-6)) / up_row_max[j])
                    .log2()
                    .ceil() as i32;
                let lo = (-max_k).max(min_up_floor.min(0));
                let hi = max_k.min(max_up_headroom.max(0));
                shifts[j] = desired.clamp(lo, hi.max(lo)) as i8;
            }
            shifts
        }
        DyadicBalanceMode::ActivationWeightSmooth { max_octaves } => {
            if max_octaves == 0 {
                return vec![0; d_ff];
            }
            let max_k = i32::from(max_octaves.min(8));
            let d_sqrt = (down_col_l2.len() as f64).sqrt();
            let mut raw = vec![0_i32; d_ff];
            for j in 0..d_ff {
                let w_rms = (down_col_l2[j] / d_sqrt).max(1e-12);
                let h_rms = act_rms[j].max(1e-12);
                // `h_j' = 2^{k_j} h_j`, `w_j' = 2^{-k_j} w_j` => balance at `k_j = 0.5 * log2(w_rms / h_rms)`.
                raw[j] = (0.5 * (w_rms / h_rms).log2()).round() as i32;
            }
            // Center by median so overall global scales remain balanced.
            let mut tmp = raw.clone();
            tmp.sort_unstable();
            let med = tmp[d_ff / 2];
            raw.into_iter()
                .map(|k| (k - med).clamp(-max_k, max_k) as i8)
                .collect()
        }
    }
}

/// Construct a lossless dense `NVFP4` [`MonomialGauge`] for `W_down` (`[d_model, d_ff]`).
///
/// # Errors
/// Returns an error if `d_ff % 16 != 0` or `hidden_acts` dimensions do not match `[num_tokens, d_ff]`.
pub fn compute_dense_nvfp4_gauge(
    weights: &SwigluWeights<f32>,
    hidden_acts: &[f32],
    num_tokens: usize,
    strategy: DenseGroupingStrategy,
    dyadic_mode: DyadicBalanceMode,
) -> Result<MonomialGauge, SwigluGaugeError> {
    let d_ff = weights.d_ff();
    let d_model = weights.d_model();
    if !d_ff.is_multiple_of(NVFP4_BLOCK_SIZE) {
        return Err(SwigluGaugeError::InvalidDimensions {
            context: "compute_dense_nvfp4_gauge",
            rows: d_model,
            cols: d_ff,
        });
    }
    let NeuronStats {
        down_col_l2,
        act_rms,
        up_row_max,
    } = compute_neuron_stats(weights, hidden_acts, num_tokens)?;
    let orig_shifts =
        compute_dyadic_shifts_for_neurons(&down_col_l2, &act_rms, &up_row_max, dyadic_mode);

    let scaled_col_l2: Vec<f64> = (0..d_ff)
        .map(|j| ldexp_f64(down_col_l2[j], -i32::from(orig_shifts[j])))
        .collect();
    let scaled_act_rms: Vec<f64> = (0..d_ff)
        .map(|j| ldexp_f64(act_rms[j], i32::from(orig_shifts[j])))
        .collect();
    let importance: Vec<f64> = (0..d_ff).map(|j| down_col_l2[j] * act_rms[j]).collect();

    let perm: Vec<usize> = match strategy {
        DenseGroupingStrategy::Identity => (0..d_ff).collect(),
        DenseGroupingStrategy::ScaleSorted => {
            let mut order: Vec<usize> = (0..d_ff).collect();
            order.sort_by(|&a, &b| {
                let sa = scaled_col_l2[a];
                let sb = scaled_col_l2[b];
                sb.total_cmp(&sa)
            });
            order
        }
        DenseGroupingStrategy::LatinStriped => {
            let mut by_imp: Vec<usize> = (0..d_ff).collect();
            by_imp.sort_by(|&a, &b| importance[b].total_cmp(&importance[a]));
            let num_blocks = d_ff / NVFP4_BLOCK_SIZE;
            let mut blocks = vec![Vec::with_capacity(NVFP4_BLOCK_SIZE); num_blocks];
            for tier in 0..NVFP4_BLOCK_SIZE {
                for b in 0..num_blocks {
                    let src_pos = tier * num_blocks + b;
                    // Latin cyclic shift `(b + tier) % num_blocks` disperses VIPs evenly across blocks.
                    let blk_idx = (b + tier) % num_blocks;
                    blocks[blk_idx].push(by_imp[src_pos]);
                }
            }
            blocks.into_iter().flatten().collect()
        }
        DenseGroupingStrategy::CorrelatedActivation => {
            // Greedy Slepian co-activation + row-magnitude cosine 16-block clustering:
            // Seed each 16-block with the highest-scale unassigned neuron, then pick the 15 neurons
            // maximizing combined normalized |h| cosine + |w_down| cosine + scale proximity!
            build_slepian_correlated_blocks(
                weights,
                hidden_acts,
                num_tokens,
                &scaled_col_l2,
                &scaled_act_rms,
            )
        }
    };

    let exp_shifts: Vec<i8> = perm.iter().map(|&old_j| orig_shifts[old_j]).collect();
    MonomialGauge::try_new(perm, vec![1; d_ff], exp_shifts)
}

fn build_slepian_correlated_blocks(
    weights: &SwigluWeights<f32>,
    hidden_acts: &[f32],
    num_tokens: usize,
    scaled_col_l2: &[f64],
    scaled_act_rms: &[f64],
) -> Vec<usize> {
    let d_ff = weights.d_ff();
    let d_model = weights.d_model();
    // Normalized |h| profiles `[d_ff, m_sub]` and |w_down| profiles `[d_ff, r_sub]`
    let m_sub = num_tokens.min(128);
    let r_sub = d_model.min(256);
    let r_stride = (d_model / r_sub).max(1);

    let mut h_prof = vec![0.0_f32; d_ff * m_sub];
    for j in 0..d_ff {
        let mut norm2 = 0.0_f32;
        for tok in 0..m_sub {
            let v = hidden_acts[tok * d_ff + j].abs();
            h_prof[j * m_sub + tok] = v;
            norm2 += v * v;
        }
        let inv = if norm2 > 0.0 { 1.0 / norm2.sqrt() } else { 0.0 };
        for tok in 0..m_sub {
            h_prof[j * m_sub + tok] *= inv;
        }
    }

    let mut w_prof = vec![0.0_f32; d_ff * r_sub];
    for j in 0..d_ff {
        let mut norm2 = 0.0_f32;
        for rs in 0..r_sub {
            let v = weights.w_down[(rs * r_stride) * d_ff + j].abs();
            w_prof[j * r_sub + rs] = v;
            norm2 += v * v;
        }
        let inv = if norm2 > 0.0 { 1.0 / norm2.sqrt() } else { 0.0 };
        for rs in 0..r_sub {
            w_prof[j * r_sub + rs] *= inv;
        }
    }

    let log_scale: Vec<f64> = (0..d_ff)
        .map(|j| (scaled_col_l2[j].max(1e-12) * scaled_act_rms[j].max(1e-12)).ln())
        .collect();

    let mut used = vec![false; d_ff];
    let mut seed_order: Vec<usize> = (0..d_ff).collect();
    seed_order.sort_by(|&a, &b| scaled_col_l2[b].total_cmp(&scaled_col_l2[a]));

    let mut perm = Vec::with_capacity(d_ff);
    let num_blocks = d_ff / NVFP4_BLOCK_SIZE;
    let mut seed_ptr = 0;

    for _ in 0..num_blocks {
        while seed_ptr < d_ff && used[seed_order[seed_ptr]] {
            seed_ptr += 1;
        }
        let seed = seed_order[seed_ptr];
        used[seed] = true;
        perm.push(seed);

        let mut h_centroid = h_prof[seed * m_sub..(seed + 1) * m_sub].to_vec();
        let mut w_centroid = w_prof[seed * r_sub..(seed + 1) * r_sub].to_vec();
        let seed_ls = log_scale[seed];

        for _slot in 1..NVFP4_BLOCK_SIZE {
            let mut best_j = 0;
            let mut best_score = f64::NEG_INFINITY;
            for cand in 0..d_ff {
                if used[cand] {
                    continue;
                }
                let hc = &h_prof[cand * m_sub..(cand + 1) * m_sub];
                let wc = &w_prof[cand * r_sub..(cand + 1) * r_sub];
                let mut dot_h = 0.0_f32;
                for t in 0..m_sub {
                    dot_h += h_centroid[t] * hc[t];
                }
                let mut dot_w = 0.0_f32;
                for r in 0..r_sub {
                    dot_w += w_centroid[r] * wc[r];
                }
                let scale_pen = (log_scale[cand] - seed_ls).abs();
                let score = 0.55 * f64::from(dot_h) + 0.45 * f64::from(dot_w) - 0.35 * scale_pen;
                if score > best_score {
                    best_score = score;
                    best_j = cand;
                }
            }
            used[best_j] = true;
            perm.push(best_j);
            for t in 0..m_sub {
                h_centroid[t] += h_prof[best_j * m_sub + t];
            }
            for r in 0..r_sub {
                w_centroid[r] += w_prof[best_j * r_sub + r];
            }
        }
    }
    perm
}

// ── Part 1B: Folded-Keeper 2:4 Sparse NVFP4 + OBS/Block-LDLQ + Hessian EoRA ─

/// Construct the **`Folded-Keeper` 2:4 Sparse `NVFP4` Gauge** (`OMMA.SF.SP.168128`) on `M_{d_ff}`.
///
/// 1. Ranks hidden neurons by Hessian-weighted importance `I_j = sigma_{h,j} * ||w_{down,:,j}||_2`.
/// 2. Partitions into top-`d_ff/2` keepers (sorted by post-dyadic `W_down` column RMS so every
///    16-column `UE4M3` block has homogeneous scale) and bottom-`d_ff/2` sacrifices.
/// 3. Pairs each keeper pair `[keeper_a, keeper_b]` with the 2 sacrifice neurons `[sac_a, sac_b]`
///    most correlated in hidden activation `H` so second-order OBS/LDLQ regression onto the
///    2 surviving keepers absorbs maximum sacrifice variance!
///
/// # Errors
/// Returns an error if `d_ff % 16 != 0` or `hidden_acts` dimensions mismatch.
pub fn compute_folded_keeper_gauge(
    weights: &SwigluWeights<f32>,
    hidden_acts: &[f32],
    num_tokens: usize,
    dyadic_mode: DyadicBalanceMode,
) -> Result<MonomialGauge, SwigluGaugeError> {
    let d_ff = weights.d_ff();
    let d_model = weights.d_model();
    if !d_ff.is_multiple_of(NVFP4_BLOCK_SIZE) {
        return Err(SwigluGaugeError::InvalidDimensions {
            context: "compute_folded_keeper_gauge",
            rows: d_model,
            cols: d_ff,
        });
    }
    let NeuronStats {
        down_col_l2,
        act_rms,
        up_row_max,
    } = compute_neuron_stats(weights, hidden_acts, num_tokens)?;
    let orig_shifts =
        compute_dyadic_shifts_for_neurons(&down_col_l2, &act_rms, &up_row_max, dyadic_mode);
    let scaled_col_l2: Vec<f64> = (0..d_ff)
        .map(|j| ldexp_f64(down_col_l2[j], -i32::from(orig_shifts[j])))
        .collect();

    // Rank by Hessian-weighted importance `I_j = sigma_{h,j} * ||w_{down,:,j}||_2`.
    let mut ranked: Vec<usize> = (0..d_ff).collect();
    ranked.sort_by(|&a, &b| {
        let ia = act_rms[a] * down_col_l2[a];
        let ib = act_rms[b] * down_col_l2[b];
        ib.total_cmp(&ia)
    });

    let half = d_ff / 2;
    let mut keepers = ranked[..half].to_vec();
    let sacrifices = ranked[half..].to_vec();

    // Sort keepers by matched post-dyadic W_down column RMS so 16-column UE4M3 blocks are homogeneous.
    keepers.sort_by(|&a, &b| scaled_col_l2[b].total_cmp(&scaled_col_l2[a]));

    // Normalize activation vectors `h_norm[j, :]` for fast cosine matching of sacrifices to keepers.
    let m_sub = num_tokens.min(256);
    let mut h_norm = vec![0.0_f32; d_ff * m_sub];
    for j in 0..d_ff {
        let mut n2 = 0.0_f32;
        for t in 0..m_sub {
            let v = hidden_acts[t * d_ff + j];
            h_norm[j * m_sub + t] = v;
            n2 += v * v;
        }
        let inv = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 0.0 };
        for t in 0..m_sub {
            h_norm[j * m_sub + t] *= inv;
        }
    }

    let mut sac_used = vec![false; sacrifices.len()];
    let num_quads = d_ff / 4;
    let mut perm = Vec::with_capacity(d_ff);

    for q in 0..num_quads {
        let ka = keepers[2 * q];
        let kb = keepers[2 * q + 1];
        let ha = &h_norm[ka * m_sub..(ka + 1) * m_sub];
        let hb = &h_norm[kb * m_sub..(kb + 1) * m_sub];

        let mut pick_sac = || -> usize {
            let mut best_idx = 0;
            let mut best_corr = f32::NEG_INFINITY;
            for (si, &sj) in sacrifices.iter().enumerate() {
                if sac_used[si] {
                    continue;
                }
                let hs = &h_norm[sj * m_sub..(sj + 1) * m_sub];
                let mut da = 0.0_f32;
                let mut db = 0.0_f32;
                for t in 0..m_sub {
                    da += ha[t] * hs[t];
                    db += hb[t] * hs[t];
                }
                // R^2 multiple correlation proxy `da^2 + db^2` maximizes OBS residual cancellation!
                let score = da * da + db * db;
                if score > best_corr {
                    best_corr = score;
                    best_idx = si;
                }
            }
            sac_used[best_idx] = true;
            sacrificed_neuron(&sacrifices, best_idx)
        };

        let sa = pick_sac();
        let sb = pick_sac();
        perm.extend_from_slice(&[ka, kb, sa, sb]);
    }

    let exp_shifts: Vec<i8> = perm.iter().map(|&old_j| orig_shifts[old_j]).collect();
    MonomialGauge::try_new(perm, vec![1; d_ff], exp_shifts)
}

#[inline]
fn sacrificed_neuron(sacrifices: &[usize], idx: usize) -> usize {
    sacrifices[idx]
}

/// Sparsity pattern selection per 4-tuple during 2:4 `NVFP4` quantization (`OMMA.SF.SP.168128`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sparse24PruningPolicy {
    /// Naive per-row top-2 magnitude without Hessian compensation.
    NaiveMagnitude,
    /// Always keep folded slots `(0, 1)` (`[keeper_a, keeper_b]`) + second-order OBS/Block-LDLQ feedback.
    FoldedKeepers01Obs,
    /// Per-row optimal 2-of-4 joint `2x2` OBS pair selection + second-order OBS/Block-LDLQ feedback.
    OptimalObs2Of4,
}

/// Hardware-layout `OMMA.SF.SP.168128` 2:4 structured sparse `NVFP4` tensor (`2.75 bpw`).
#[derive(Debug, Clone, PartialEq)]
pub struct Sparse24Nvfp4Tensor {
    rows: usize,
    cols: usize,
    packed_nz_e2m1: Vec<u8>,
    metadata_pairs: Vec<u8>,
    ue4m3_scales: Vec<u8>,
    global_scale: f32,
}

impl Sparse24Nvfp4Tensor {
    /// Logical dense row count `N`.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Logical dense column count `K`.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Compressed non-zero `E2M1` nibble pairs (`rows * cols / 4` bytes = `2.00 bpw`).
    #[must_use]
    pub fn packed_nz_e2m1(&self) -> &[u8] {
        &self.packed_nz_e2m1
    }

    /// Ordered 2-of-4 index metadata bytes (`rows * cols / 8` bytes = `0.50 bpw` compressed / `OMMA.SF.SP`).
    #[must_use]
    pub fn metadata_pairs(&self) -> &[u8] {
        &self.metadata_pairs
    }

    /// Block `UE4M3` scales (`1` scale per `16` logical elements; hardware `4X` `k128` uses `0.25..0.50 bpw`).
    #[must_use]
    pub fn ue4m3_scales(&self) -> &[u8] {
        &self.ue4m3_scales
    }

    /// Global `f32` `scale2`.
    #[must_use]
    pub fn global_scale(&self) -> f32 {
        self.global_scale
    }

    /// Dequantize into logical dense `[rows, cols]` `f32` matrix.
    #[must_use]
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.rows * self.cols];
        let blocks_per_row = self.cols / NVFP4_BLOCK_SIZE;
        let quads_per_row = self.cols / 4;
        for r in 0..self.rows {
            for q in 0..quads_per_row {
                let b = q / 4;
                let eff =
                    decode_ue4m3(self.ue4m3_scales[r * blocks_per_row + b]) * self.global_scale;
                let nz_byte = self.packed_nz_e2m1[r * quads_per_row + q];
                let v0 = decode_e2m1(nz_byte & 0x0F) * eff;
                let v1 = decode_e2m1(nz_byte >> 4) * eff;
                let meta_idx = (r * quads_per_row + q) / 2;
                let meta_shift = ((r * quads_per_row + q) & 1) * 4;
                let code = (self.metadata_pairs[meta_idx] >> meta_shift) & 0x0F;
                let (i0, i1) = decode_2of4_pair(code);
                let base = r * self.cols + 4 * q;
                out[base + i0] = v0;
                out[base + i1] = v1;
            }
        }
        out
    }

    /// Storage footprint in bits per logical dense weight under `OMMA.SF.SP.168128` (`2.75 bpw`).
    #[must_use]
    pub fn hardware_bpw(&self) -> f64 {
        2.75
    }
}

const VALID_KEEP_PAIRS: [(usize, usize, usize, usize); 6] = [
    (0, 1, 2, 3),
    (0, 2, 1, 3),
    (0, 3, 1, 2),
    (1, 2, 0, 3),
    (1, 3, 0, 2),
    (2, 3, 0, 1),
];

#[inline]
fn encode_2of4_pair(i0: usize, i1: usize) -> u8 {
    match (i0, i1) {
        (0, 1) => 0,
        (0, 2) => 1,
        (0, 3) => 2,
        (1, 2) => 3,
        (1, 3) => 4,
        (2, 3) => 5,
        _ => 0,
    }
}

#[inline]
fn decode_2of4_pair(code: u8) -> (usize, usize) {
    match code {
        0 => (0, 1),
        1 => (0, 2),
        2 => (0, 3),
        3 => (1, 2),
        4 => (1, 3),
        _ => (2, 3),
    }
}

/// Compute regularized empirical Hessian `H = (1/M) X^T X + rel_damp * mean(diag) * I_k` (`[k, k]`).
///
/// # Errors
/// Returns [`SwigluGaugeError::DimensionMismatch`] if `x_batch.len() != num_tokens * k`.
pub fn compute_input_hessian_f64(
    x_batch: &[f32],
    num_tokens: usize,
    k: usize,
    rel_damp: f64,
) -> Result<Vec<f64>, SwigluGaugeError> {
    if num_tokens == 0 || k == 0 || x_batch.len() != num_tokens * k {
        return Err(SwigluGaugeError::DimensionMismatch {
            expected: num_tokens.max(1) * k.max(1),
            actual: x_batch.len(),
            context: "compute_input_hessian_f64",
        });
    }
    let mut h = vec![0.0_f64; k * k];
    let inv_m = 1.0 / (num_tokens as f64);
    for tok in 0..num_tokens {
        let row = &x_batch[tok * k..(tok + 1) * k];
        for i in 0..k {
            let xi = f64::from(row[i]) * inv_m;
            let hi = &mut h[i * k + i..i * k + k];
            for (off, &xj) in row[i..].iter().enumerate() {
                hi[off] += xi * f64::from(xj);
            }
        }
    }
    let mut trace = 0.0_f64;
    for i in 0..k {
        trace += h[i * k + i];
        for j in 0..i {
            h[i * k + j] = h[j * k + i];
        }
    }
    let damp = (rel_damp.max(1e-6)) * (trace / (k as f64)).max(1e-12);
    for i in 0..k {
        h[i * k + i] += damp;
    }
    Ok(h)
}

fn cholesky_lower_f64(a: &[f64], n: usize) -> Result<Vec<f64>, SwigluGaugeError> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            let li = &l[i * n..i * n + j];
            let lj = &l[j * n..j * n + j];
            for t in 0..j {
                sum -= li[t] * lj[t];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return Err(SwigluGaugeError::NonPositiveDefiniteHessian { column: i });
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

fn invert_spd_from_chol(l: &[f64], n: usize) -> Vec<f64> {
    // Invert lower-triangular L -> L_inv, then A^{-1} = L_inv^T L_inv.
    let mut linv = vec![0.0_f64; n * n];
    for i in 0..n {
        linv[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let mut sum = 0.0_f64;
            for t in j..i {
                sum += l[i * n + t] * linv[t * n + j];
            }
            linv[i * n + j] = -sum / l[i * n + i];
        }
    }
    let mut inv = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut sum = 0.0_f64;
            for t in j..n {
                sum += linv[t * n + i] * linv[t * n + j];
            }
            inv[i * n + j] = sum;
            inv[j * n + i] = sum;
        }
    }
    inv
}

/// Upper-triangular Cholesky factor `R` such that `H^{-1} = R^T R` (`(H_{c:,c:})^{-1} = R_{c:,c:}^T R_{c:,c:}`).
fn inverse_hessian_upper_chol(hessian: &[f64], k: usize) -> Result<Vec<f64>, SwigluGaugeError> {
    let l_h = cholesky_lower_f64(hessian, k)?;
    let h_inv = invert_spd_from_chol(&l_h, k);
    let l_hinv = cholesky_lower_f64(&h_inv, k)?;
    let mut r = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in i..k {
            r[i * k + j] = l_hinv[j * k + i];
        }
    }
    Ok(r)
}

/// Quantize `[rows, cols]` into 2:4 structured sparse `NVFP4` (`OMMA.SF.SP.168128`) using
/// second-order `SparseGPT` / `OBS` `2x2` Schur pruning + `Block-LDLQ` quantization error feedback!
///
/// # Errors
/// Returns an error if dimensions are invalid or `hessian` fails Cholesky factorization.
pub fn quantize_sparse24_nvfp4_obs(
    weights: &[f32],
    rows: usize,
    cols: usize,
    hessian: &[f64],
    policy: Sparse24PruningPolicy,
) -> Result<Sparse24Nvfp4Tensor, SwigluGaugeError> {
    let _ = validate_nvfp4_input(weights, rows, cols)?;
    if hessian.len() != cols * cols {
        return Err(SwigluGaugeError::DimensionMismatch {
            expected: cols * cols,
            actual: hessian.len(),
            context: "quantize_sparse24_nvfp4_obs::hessian",
        });
    }

    let blocks_per_row = cols / NVFP4_BLOCK_SIZE;
    let quads_per_row = cols / 4;
    let mut packed_nz_e2m1 = vec![0_u8; rows * quads_per_row];
    let mut metadata_pairs = vec![0_u8; (rows * quads_per_row).div_ceil(2)];
    let mut ue4m3_scales = vec![0_u8; rows * blocks_per_row];

    if policy == Sparse24PruningPolicy::NaiveMagnitude {
        let mut pruned = vec![0.0_f32; rows * cols];
        let mut keep_idx = vec![(0_usize, 1_usize); rows * quads_per_row];
        let mut gmax = 0.0_f32;
        for r in 0..rows {
            for q in 0..quads_per_row {
                let base = r * cols + 4 * q;
                let mut best = (0_usize, 1_usize);
                let mut best_s = -1.0_f32;
                for &(i0, i1, _, _) in &VALID_KEEP_PAIRS {
                    let s = weights[base + i0].abs() + weights[base + i1].abs();
                    if s > best_s {
                        best_s = s;
                        best = (i0, i1);
                    }
                }
                keep_idx[r * quads_per_row + q] = best;
                let v0 = weights[base + best.0];
                let v1 = weights[base + best.1];
                pruned[base + best.0] = v0;
                pruned[base + best.1] = v1;
                gmax = gmax.max(v0.abs()).max(v1.abs());
            }
        }
        let global_scale = if gmax > 0.0 {
            gmax / (E2M1_MAX * UE4M3_MAX)
        } else {
            1.0
        };
        let inv_global = 1.0 / global_scale;
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let blk =
                    &pruned[r * cols + b * NVFP4_BLOCK_SIZE..r * cols + (b + 1) * NVFP4_BLOCK_SIZE];
                let bmax = blk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                let sc = encode_ue4m3_rne(bmax * inv_global * (1.0 / E2M1_MAX));
                ue4m3_scales[r * blocks_per_row + b] = sc;
                let eff = decode_ue4m3(sc) * global_scale;
                let inv_eff = if eff > 0.0 { 1.0 / eff } else { 0.0 };
                for sub_q in 0..4 {
                    let q = 4 * b + sub_q;
                    let (i0, i1) = keep_idx[r * quads_per_row + q];
                    let q_base = r * cols + 4 * q;
                    let lo = encode_e2m1_rne(pruned[q_base + i0] * inv_eff);
                    let hi = encode_e2m1_rne(pruned[q_base + i1] * inv_eff);
                    packed_nz_e2m1[r * quads_per_row + q] = lo | (hi << 4);
                    let code = encode_2of4_pair(i0, i1);
                    let m_idx = (r * quads_per_row + q) / 2;
                    let m_shift = ((r * quads_per_row + q) & 1) * 4;
                    metadata_pairs[m_idx] |= code << m_shift;
                }
            }
        }
        return Ok(Sparse24Nvfp4Tensor {
            rows,
            cols,
            packed_nz_e2m1,
            metadata_pairs,
            ue4m3_scales,
            global_scale,
        });
    }

    // Second-order SparseGPT / OBS + Block-LDLQ path (`U U^T = H^{-1}`).
    let u = inverse_hessian_upper_chol(hessian, cols)?;
    let mut w_work: Vec<f64> = weights.iter().map(|&v| f64::from(v)).collect();
    let mut keep_idx = vec![(0_usize, 1_usize); rows * quads_per_row];

    // Estimate conservative global_scale allowing headroom for OBS keeper magnitude boost (~1.35x).
    let init_max = weights.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    let global_scale = if init_max > 0.0 {
        (((1.35_f64 * f64::from(init_max)) / (f64::from(E2M1_MAX) * f64::from(UE4M3_MAX))) as f32)
            .max(f32::MIN_POSITIVE)
    } else {
        1.0
    };

    for b in 0..blocks_per_row {
        let blk_start = b * NVFP4_BLOCK_SIZE;
        // Step 1: Process the 4 four-tuples inside block `b` sequentially with exact 2x2 OBS updates!
        for sub_q in 0..4 {
            let q = 4 * b + sub_q;
            let c0 = 4 * q;
            let rem_len = cols - c0;

            // Since `H^{-1} = R^T R` with `R` upper-triangular, `(H_{c0:,c0:})^{-1}_{:4, :} = R_{c0..c0+4, c0..c0+4}^T * R_{c0..c0+4, c0:}`!
            let mut g_rows = vec![0.0_f64; 4 * rem_len];
            for loc in 0..4 {
                for t in 0..=loc {
                    let r_tl = u[(c0 + t) * cols + (c0 + loc)];
                    let r_row = &u[(c0 + t) * cols + c0..(c0 + t) * cols + cols];
                    let g_dst = &mut g_rows[loc * rem_len..(loc + 1) * rem_len];
                    for j_rel in t..rem_len {
                        g_dst[j_rel] += r_tl * r_row[j_rel];
                    }
                }
            }

            let mut g4 = [[0.0_f64; 4]; 4];
            for i in 0..4 {
                for j in 0..4 {
                    g4[i][j] = g_rows[i * rem_len + j];
                }
            }

            for r in 0..rows {
                let w_row = &mut w_work[r * cols + c0..(r + 1) * cols];
                let (i0, i1, p0, p1) = match policy {
                    Sparse24PruningPolicy::FoldedKeepers01Obs => (0, 1, 2, 3),
                    Sparse24PruningPolicy::OptimalObs2Of4 => {
                        let mut best_tuple = VALID_KEEP_PAIRS[0];
                        let mut best_loss = f64::INFINITY;
                        for &cand @ (_, _, cp0, cp1) in &VALID_KEEP_PAIRS {
                            let a = g4[cp0][cp0];
                            let d = g4[cp1][cp1];
                            let b_off = g4[cp0][cp1];
                            let det = (a * d - b_off * b_off).max(1e-18);
                            let wp0 = w_row[cp0];
                            let wp1 = w_row[cp1];
                            let loss =
                                (d * wp0 * wp0 - 2.0 * b_off * wp0 * wp1 + a * wp1 * wp1) / det;
                            if loss < best_loss {
                                best_loss = loss;
                                best_tuple = cand;
                            }
                        }
                        best_tuple
                    }
                    Sparse24PruningPolicy::NaiveMagnitude => unreachable!(),
                };

                keep_idx[r * quads_per_row + q] = (i0, i1);
                let a = g4[p0][p0];
                let d = g4[p1][p1];
                let b_off = g4[p0][p1];
                let det = (a * d - b_off * b_off).max(1e-18);
                let wp0 = w_row[p0];
                let wp1 = w_row[p1];
                // Lagrange multipliers `delta = w_P * G_{PP}^{-1}`
                let lam0 = (d * wp0 - b_off * wp1) / det;
                let lam1 = (-b_off * wp0 + a * wp1) / det;

                let gp0 = &g_rows[p0 * rem_len..(p0 + 1) * rem_len];
                let gp1 = &g_rows[p1 * rem_len..(p1 + 1) * rem_len];
                for j_rel in 0..rem_len {
                    w_row[j_rel] -= lam0 * gp0[j_rel] + lam1 * gp1[j_rel];
                }
                w_row[p0] = 0.0;
                w_row[p1] = 0.0;
            }
        }

        // Step 2: Quantize the 8 surviving keepers in block `b` to MSE-optimal NVFP4 (`UE4M3` + `E2M1`),
        // and propagate the quantization residual to future columns `blk_end..cols` via Block-LDLQ!
        let blk_end = blk_start + NVFP4_BLOCK_SIZE;
        let mut q_err = vec![0.0_f64; rows * NVFP4_BLOCK_SIZE];

        for r in 0..rows {
            let mut vals = [0.0_f32; 8];
            let mut bmax = 0.0_f32;
            for sub_q in 0..4 {
                let q = 4 * b + sub_q;
                let (i0, i1) = keep_idx[r * quads_per_row + q];
                let v0 = w_work[r * cols + 4 * q + i0] as f32;
                let v1 = w_work[r * cols + 4 * q + i1] as f32;
                vals[2 * sub_q] = v0;
                vals[2 * sub_q + 1] = v1;
                bmax = bmax.max(v0.abs()).max(v1.abs());
            }

            let center = encode_ue4m3_rne(
                (f64::from(bmax) / (f64::from(global_scale) * f64::from(E2M1_MAX))) as f32,
            );
            let lo_c = center.saturating_sub(5);
            let hi_c = (center + 4).min(0x7E);
            let mut best_c = center;
            let mut best_e = f64::INFINITY;
            for cand in lo_c..=hi_c {
                let eff = f64::from(decode_ue4m3(cand)) * f64::from(global_scale);
                let mut err = 0.0_f64;
                for &v in &vals {
                    let vf = f64::from(v);
                    let scaled = if eff > 0.0 { (vf / eff) as f32 } else { 0.0 };
                    let qv = f64::from(decode_e2m1(encode_e2m1_rne(scaled))) * eff;
                    let df = vf - qv;
                    err += df * df;
                }
                if err < best_e {
                    best_e = err;
                    best_c = cand;
                }
            }
            ue4m3_scales[r * blocks_per_row + b] = best_c;
            let eff_f64 = f64::from(decode_ue4m3(best_c)) * f64::from(global_scale);

            for sub_q in 0..4 {
                let q = 4 * b + sub_q;
                let (i0, i1) = keep_idx[r * quads_per_row + q];
                let v0 = vals[2 * sub_q];
                let v1 = vals[2 * sub_q + 1];
                let s0 = if eff_f64 > 0.0 {
                    (f64::from(v0) / eff_f64) as f32
                } else {
                    0.0
                };
                let s1 = if eff_f64 > 0.0 {
                    (f64::from(v1) / eff_f64) as f32
                } else {
                    0.0
                };
                let n0 = encode_e2m1_rne(s0);
                let n1 = encode_e2m1_rne(s1);
                packed_nz_e2m1[r * quads_per_row + q] = n0 | (n1 << 4);

                let code = encode_2of4_pair(i0, i1);
                let m_idx = (r * quads_per_row + q) / 2;
                let m_shift = ((r * quads_per_row + q) & 1) * 4;
                metadata_pairs[m_idx] |= code << m_shift;

                let q0 = f64::from(decode_e2m1(n0)) * eff_f64;
                let q1 = f64::from(decode_e2m1(n1)) * eff_f64;
                q_err[r * NVFP4_BLOCK_SIZE + 4 * sub_q + i0] = w_work[r * cols + 4 * q + i0] - q0;
                q_err[r * NVFP4_BLOCK_SIZE + 4 * sub_q + i1] = w_work[r * cols + 4 * q + i1] - q1;
            }
        }

        if blk_end < cols {
            // Exact `16x16` upper-triangular Block-LDLQ transfer: `transfer = R_{B,B}^{-1} * R_{B, future}`!
            let fut_len = cols - blk_end;
            let mut transfer = vec![0.0_f64; NVFP4_BLOCK_SIZE * fut_len];
            for i in (0..NVFP4_BLOCK_SIZE).rev() {
                let diag = u[(blk_start + i) * cols + (blk_start + i)];
                let inv_diag = if diag.abs() > 1e-18 { 1.0 / diag } else { 0.0 };
                let r_bf = &u[(blk_start + i) * cols + blk_end..(blk_start + i) * cols + cols];
                for f in 0..fut_len {
                    let mut s = r_bf[f];
                    for m in (i + 1)..NVFP4_BLOCK_SIZE {
                        s -=
                            u[(blk_start + i) * cols + (blk_start + m)] * transfer[m * fut_len + f];
                    }
                    transfer[i * fut_len + f] = s * inv_diag;
                }
            }
            for r in 0..rows {
                let qe = &q_err[r * NVFP4_BLOCK_SIZE..(r + 1) * NVFP4_BLOCK_SIZE];
                let wf = &mut w_work[r * cols + blk_end..(r + 1) * cols];
                for (i, &qei) in qe.iter().enumerate() {
                    if qei == 0.0 {
                        continue;
                    }
                    let tr_row = &transfer[i * fut_len..(i + 1) * fut_len];
                    for (wf_slot, &tr_f) in wf.iter_mut().zip(tr_row.iter()) {
                        *wf_slot -= qei * tr_f;
                    }
                }
            }
        }
    }

    Ok(Sparse24Nvfp4Tensor {
        rows,
        cols,
        packed_nz_e2m1,
        metadata_pairs,
        ue4m3_scales,
        global_scale,
    })
}

/// Training-free `FP8` Hessian-aware `EoRA` low-rank residual compensator `L * R`
/// minimizing `||(W - W_hat - L R) H^{1/2}||_F^2`.
#[derive(Debug, Clone, PartialEq)]
pub struct EoRaFp8Compensator {
    rows: usize,
    cols: usize,
    rank: usize,
    l_fp8: Vec<u8>,
    l_col_scales: Vec<f32>,
    r_fp8: Vec<u8>,
    r_row_scales: Vec<f32>,
}

impl EoRaFp8Compensator {
    /// Fit a rank-`rank` `FP8 E4M3` Hessian `EoRA` compensator to `(w_orig - w_quant)`.
    ///
    /// # Errors
    /// Returns an error if dimensions mismatch or `hessian` is not positive-definite.
    pub fn fit(
        w_orig: &[f32],
        w_quant: &[f32],
        rows: usize,
        cols: usize,
        hessian: &[f64],
        rank: usize,
    ) -> Result<Self, SwigluGaugeError> {
        if rows == 0 || cols == 0 || rank == 0 {
            return Err(SwigluGaugeError::InvalidDimensions {
                context: "EoRaFp8Compensator::fit",
                rows,
                cols,
            });
        }
        let expected = rows
            .checked_mul(cols)
            .ok_or(SwigluGaugeError::InvalidDimensions {
                context: "EoRaFp8Compensator::fit",
                rows,
                cols,
            })?;
        if w_orig.len() != expected || w_quant.len() != expected {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected,
                actual: w_orig.len().min(w_quant.len()),
                context: "EoRaFp8Compensator::weights",
            });
        }
        if w_orig.iter().any(|v| !v.is_finite()) || w_quant.iter().any(|v| !v.is_finite()) {
            return Err(SwigluGaugeError::InvalidDimensions {
                context: "EoRaFp8Compensator::fit: non-finite weights",
                rows,
                cols,
            });
        }
        let expected_h = cols
            .checked_mul(cols)
            .ok_or(SwigluGaugeError::InvalidDimensions {
                context: "EoRaFp8Compensator::hessian",
                rows: cols,
                cols,
            })?;
        if hessian.len() != expected_h {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: expected_h,
                actual: hessian.len(),
                context: "EoRaFp8Compensator::hessian",
            });
        }
        let eff_rank = rank.min(rows).min(cols);
        let c_low = cholesky_lower_f64(hessian, cols)?;

        // Form `A = (W - W_hat) * C` (`[rows, cols]`, since `H = C C^T`, `|| (E - L R) C ||_F^2`).
        let mut a_mat = vec![0.0_f64; rows * cols];
        for r in 0..rows {
            let e_row = r * cols;
            for j in 0..cols {
                let mut acc = 0.0_f64;
                // `C` is lower-triangular: `C[t, j]` non-zero for `t >= j`.
                for t in j..cols {
                    let e_rt = f64::from(w_orig[e_row + t]) - f64::from(w_quant[e_row + t]);
                    acc += e_rt * c_low[t * cols + j];
                }
                a_mat[r * cols + j] = acc;
            }
        }

        let (u_r, sigma_r, vt_r) = truncated_svd_f64(&a_mat, rows, cols, eff_rank);

        // Invert lower-triangular `C` so `R = Sigma_r^{1/2} V_r^T C^{-1}` (`[eff_rank, cols]`).
        let mut c_inv = vec![0.0_f64; cols * cols];
        for i in 0..cols {
            c_inv[i * cols + i] = 1.0 / c_low[i * cols + i];
            for j in 0..i {
                let mut s = 0.0_f64;
                for t in j..i {
                    s += c_low[i * cols + t] * c_inv[t * cols + j];
                }
                c_inv[i * cols + j] = -s / c_low[i * cols + i];
            }
        }

        let mut l_f64 = vec![0.0_f64; rows * eff_rank];
        let mut r_f64 = vec![0.0_f64; eff_rank * cols];
        for p in 0..eff_rank {
            let sq = sigma_r[p].max(0.0).sqrt();
            for r in 0..rows {
                l_f64[r * eff_rank + p] = u_r[r * eff_rank + p] * sq;
            }
            for j in 0..cols {
                // `(V_r^T * C^{-1})[p, j] = sum_{t >= j} vt_r[p, t] * c_inv[t, j]`
                let mut acc = 0.0_f64;
                for t in j..cols {
                    acc += vt_r[p * cols + t] * c_inv[t * cols + j];
                }
                r_f64[p * cols + j] = sq * acc;
            }
        }

        let mut l_fp8 = vec![0_u8; rows * eff_rank];
        let mut l_col_scales = vec![1.0_f32; eff_rank];
        for p in 0..eff_rank {
            let mut cmax = 0.0_f64;
            for r in 0..rows {
                cmax = cmax.max(l_f64[r * eff_rank + p].abs());
            }
            let sc = if cmax > 0.0 {
                ((cmax / f64::from(UE4M3_MAX)) as f32).max(f32::MIN_POSITIVE)
            } else {
                1.0
            };
            l_col_scales[p] = sc;
            let sc_f64 = f64::from(sc);
            for r in 0..rows {
                l_fp8[r * eff_rank + p] =
                    encode_signed_e4m3_rne((l_f64[r * eff_rank + p] / sc_f64) as f32);
            }
        }

        let mut r_fp8 = vec![0_u8; eff_rank * cols];
        let mut r_row_scales = vec![1.0_f32; eff_rank];
        for p in 0..eff_rank {
            let row = &r_f64[p * cols..(p + 1) * cols];
            let rmax = row.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
            let sc = if rmax > 0.0 {
                ((rmax / f64::from(UE4M3_MAX)) as f32).max(f32::MIN_POSITIVE)
            } else {
                1.0
            };
            r_row_scales[p] = sc;
            let sc_f64 = f64::from(sc);
            for j in 0..cols {
                r_fp8[p * cols + j] = encode_signed_e4m3_rne((row[j] / sc_f64) as f32);
            }
        }

        Ok(Self {
            rows,
            cols,
            rank: eff_rank,
            l_fp8,
            l_col_scales,
            r_fp8,
            r_row_scales,
        })
    }

    /// Effective rank `r`.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Overhead in bits per logical dense weight element (`8 * r * (N + K) / (N * K)`).
    #[must_use]
    pub fn overhead_bpw(&self) -> f64 {
        let bits = 8 * self.rank * (self.rows + self.cols) + 64 * self.rank;
        (bits as f64) / ((self.rows * self.cols) as f64)
    }

    /// Materialize `W_hat + dequant(L_fp8) * dequant(R_fp8)` for CPU SQNR evaluation.
    ///
    /// Returns a copy of `base_w` unchanged if `base_w.len() != self.rows * self.cols`.
    #[must_use]
    pub fn add_to_weights_f32(&self, base_w: &[f32]) -> Vec<f32> {
        let mut out = base_w.to_vec();
        let Some(expected) = self.rows.checked_mul(self.cols) else {
            return out;
        };
        if base_w.len() != expected
            || self.l_fp8.len() != self.rows.saturating_mul(self.rank)
            || self.l_col_scales.len() != self.rank
            || self.r_fp8.len() != self.rank.saturating_mul(self.cols)
            || self.r_row_scales.len() != self.rank
        {
            return out;
        }
        let mut l_deq = vec![0.0_f32; self.rows * self.rank];
        let mut r_deq = vec![0.0_f32; self.rank * self.cols];
        for r in 0..self.rows {
            for p in 0..self.rank {
                l_deq[r * self.rank + p] =
                    decode_ue4m3(self.l_fp8[r * self.rank + p]) * self.l_col_scales[p];
            }
        }
        for p in 0..self.rank {
            let sc = self.r_row_scales[p];
            for j in 0..self.cols {
                r_deq[p * self.cols + j] = decode_ue4m3(self.r_fp8[p * self.cols + j]) * sc;
            }
        }
        for r in 0..self.rows {
            let out_row = &mut out[r * self.cols..(r + 1) * self.cols];
            for p in 0..self.rank {
                let lp = l_deq[r * self.rank + p];
                let r_row = &r_deq[p * self.cols..(p + 1) * self.cols];
                for j in 0..self.cols {
                    out_row[j] += lp * r_row[j];
                }
            }
        }
        out
    }
}

/// Deterministic subspace power-iteration + exact cyclic Jacobi SVD for top-`rank` singular triplets.
fn truncated_svd_f64(
    a: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let a_max = a.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    if a_max == 0.0 || !a_max.is_finite() {
        return (
            vec![0.0_f64; rows * rank],
            vec![0.0_f64; rank],
            vec![0.0_f64; rank * cols],
        );
    }
    let a_norm: Vec<f64> = a.iter().map(|&v| v / a_max).collect();
    let q_dim = (rank + 12).min(rows).min(cols);
    // Deterministic Rademacher/sinusoidal sketch `Omega` (`[cols, q_dim]`).
    let mut omega = vec![0.0_f64; cols * q_dim];
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    for val in &mut omega {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let u = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64
            * (1.0 / ((1_u64 << 53) as f64));
        *val = 2.0 * u - 1.0;
    }

    // `Y = A * Omega` (`[rows, q_dim]`), orthonormalize columns via modified Gram-Schmidt,
    // and run 3 subspace power iterations `Y <- orth(A * orth(A^T * Y))` for near-machine-precision top-r SVD!
    let mut q_mat = matmul_f64(&a_norm, rows, cols, &omega, q_dim);
    orthonormalize_cols_mgs(&mut q_mat, rows, q_dim);

    for _iter in 0..3 {
        let mut z = matmul_at_b_f64(&a_norm, rows, cols, &q_mat, q_dim);
        orthonormalize_cols_mgs(&mut z, cols, q_dim);
        q_mat = matmul_f64(&a_norm, rows, cols, &z, q_dim);
        orthonormalize_cols_mgs(&mut q_mat, rows, q_dim);
    }

    // `B = Q^T * A` (`[q_dim, cols]`), `G = B * B^T` (`[q_dim, q_dim]` tiny symmetric!).
    let b_mat = matmul_at_b_f64(&q_mat, rows, q_dim, &a_norm, cols);
    let mut g_sym = vec![0.0_f64; q_dim * q_dim];
    for i in 0..q_dim {
        let bi = &b_mat[i * cols..(i + 1) * cols];
        for j in i..q_dim {
            let bj = &b_mat[j * cols..(j + 1) * cols];
            let mut s = 0.0_f64;
            for c in 0..cols {
                s += bi[c] * bj[c];
            }
            g_sym[i * q_dim + j] = s;
            g_sym[j * q_dim + i] = s;
        }
    }

    let (eigvals, eigvecs) = jacobi_symmetric_eigen(&g_sym, q_dim);
    let mut order: Vec<usize> = (0..q_dim).collect();
    order.sort_by(|&i, &j| eigvals[j].total_cmp(&eigvals[i]));

    let mut u_r = vec![0.0_f64; rows * rank];
    let mut sigma_r = vec![0.0_f64; rank];
    let mut vt_r = vec![0.0_f64; rank * cols];

    for p in 0..rank {
        let idx = order[p];
        let sig = eigvals[idx].max(0.0).sqrt();
        sigma_r[p] = sig * a_max;
        // `u_p = Q * eigvecs[:, idx]`
        for r in 0..rows {
            let mut s = 0.0_f64;
            for t in 0..q_dim {
                s += q_mat[r * q_dim + t] * eigvecs[t * q_dim + idx];
            }
            u_r[r * rank + p] = s;
        }
        if sig > 1e-14 {
            let inv_sig = 1.0 / sig;
            // `v_p^T = (1/sig) * eigvecs[:, idx]^T * B`
            for c in 0..cols {
                let mut s = 0.0_f64;
                for t in 0..q_dim {
                    s += eigvecs[t * q_dim + idx] * b_mat[t * cols + c];
                }
                vt_r[p * cols + c] = s * inv_sig;
            }
        }
    }
    (u_r, sigma_r, vt_r)
}

fn matmul_f64(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let ai = &a[i * k..(i + 1) * k];
        let ci = &mut c[i * n..(i + 1) * n];
        for t in 0..k {
            let ait = ai[t];
            let bt = &b[t * n..(t + 1) * n];
            for j in 0..n {
                ci[j] += ait * bt[j];
            }
        }
    }
    c
}

fn matmul_at_b_f64(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    // Computes `A^T * B` where `A` is `[m, k]` and `B` is `[m, n]` -> `[k, n]`.
    let mut c = vec![0.0_f64; k * n];
    for t in 0..m {
        let at = &a[t * k..(t + 1) * k];
        let bt = &b[t * n..(t + 1) * n];
        for i in 0..k {
            let ati = at[i];
            let ci = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                ci[j] += ati * bt[j];
            }
        }
    }
    c
}

fn orthonormalize_cols_mgs(mat: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        // Two-pass classical/modified Gram-Schmidt for loss-of-orthogonality immunity.
        for _pass in 0..2 {
            for i in 0..j {
                let mut dot = 0.0_f64;
                for r in 0..rows {
                    dot += mat[r * cols + i] * mat[r * cols + j];
                }
                for r in 0..rows {
                    mat[r * cols + j] -= dot * mat[r * cols + i];
                }
            }
        }
        let mut norm2 = 0.0_f64;
        for r in 0..rows {
            let v = mat[r * cols + j];
            norm2 += v * v;
        }
        let inv = if norm2 > 1e-30 {
            1.0 / norm2.sqrt()
        } else {
            0.0
        };
        for r in 0..rows {
            mat[r * cols + j] *= inv;
        }
    }
}

fn jacobi_symmetric_eigen(sym: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = sym.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..40 {
        let mut off_norm = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off_norm += d[p * n + q] * d[p * n + q];
            }
        }
        if off_norm.sqrt() < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = d[p * n + p];
                let aqq = d[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                d[p * n + p] = app - t * apq;
                d[q * n + q] = aqq + t * apq;
                d[p * n + q] = 0.0;
                d[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let drp = d[r * n + p];
                        let drq = d[r * n + q];
                        d[r * n + p] = c * drp - s * drq;
                        d[p * n + r] = d[r * n + p];
                        d[r * n + q] = s * drp + c * drq;
                        d[q * n + r] = d[r * n + q];
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let eigvals = (0..n).map(|i| d[i * n + i]).collect();
    (eigvals, v)
}

// ── Part 2: Shared-Input Block-Walsh-Hadamard Orthogonal Gauge Q ─────────────

/// Sign randomization pattern paired with `I_{d/B} (x) H_B`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HadamardSignPattern {
    /// Pure block-Sylvester Walsh-Hadamard `Q = I_{d/128} (x) H_{128}`.
    #[default]
    Identity,
    /// Orthogonal `Q = (I_{d/128} (x) H_{128}) * diag(s)` with deterministic Rademacher `s_i in {+1, -1}`.
    DeterministicRademacher(u64),
}

/// Shared-input orthogonal gauge `Q = (I_{d/B} (x) H_B) diag(s) in O(d)` with offline RMSNorm `gamma` folding.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockHadamardGauge {
    dim: usize,
    block_size: usize,
    signs: Vec<f64>,
}

impl BlockHadamardGauge {
    /// Construct a validated block-Walsh-Hadamard orthogonal gauge on dimension `dim`.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::InvalidBlockSize`] if `block_size` is `0`, not a power of two,
    /// or does not divide `dim`.
    pub fn try_new(
        dim: usize,
        block_size: usize,
        pattern: HadamardSignPattern,
    ) -> Result<Self, SwigluGaugeError> {
        if dim == 0
            || block_size == 0
            || !block_size.is_power_of_two()
            || !dim.is_multiple_of(block_size)
        {
            return Err(SwigluGaugeError::InvalidBlockSize { block_size, dim });
        }
        let signs = match pattern {
            HadamardSignPattern::Identity => vec![1.0_f64; dim],
            HadamardSignPattern::DeterministicRademacher(seed) => {
                let mut st = seed ^ 0xD1B5_4A32_D192_ED03_u64;
                (0..dim)
                    .map(|_| {
                        st ^= st >> 12;
                        st ^= st << 25;
                        st ^= st >> 27;
                        let bit = (st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 63) & 1;
                        if bit == 0 { 1.0_f64 } else { -1.0_f64 }
                    })
                    .collect()
            }
        };
        Ok(Self {
            dim,
            block_size,
            signs,
        })
    }

    /// Standard `Q = I_{d/128} (x) H_{128}` constructor.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::InvalidBlockSize`] if `dim == 0` or `dim % 128 != 0`.
    pub fn new_h128(dim: usize) -> Result<Self, SwigluGaugeError> {
        Self::try_new(dim, HADAMARD_BLOCK_128, HadamardSignPattern::Identity)
    }

    /// Vector dimension `d`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Hadamard block size `B` (e.g. `128`).
    #[must_use]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Compute runtime normalized + rotated MoE input `x_tilde = Q * (z / rms(z))` (`0` `gamma` multiply!).
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::DimensionMismatch`] if `z_batch.len() != m * dim`.
    pub fn rmsnorm_and_rotate_input_f64(
        &self,
        z_batch: &[f64],
        m: usize,
        eps: f64,
    ) -> Result<Vec<f64>, SwigluGaugeError> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(SwigluGaugeError::InvalidDimensions {
                context: "BlockHadamardGauge::rmsnorm_and_rotate_input_f64: eps must be finite and > 0",
                rows: m,
                cols: self.dim,
            });
        }
        let expected = m
            .checked_mul(self.dim)
            .ok_or(SwigluGaugeError::InvalidDimensions {
                context: "BlockHadamardGauge::rmsnorm_and_rotate_input_f64",
                rows: m,
                cols: self.dim,
            })?;
        if z_batch.len() != expected {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected,
                actual: z_batch.len(),
                context: "BlockHadamardGauge::rmsnorm_and_rotate_input_f64",
            });
        }
        let mut out = vec![0.0_f64; expected];
        let inv_d = 1.0 / (self.dim as f64);
        for tok in 0..m {
            let z = &z_batch[tok * self.dim..(tok + 1) * self.dim];
            let dst = &mut out[tok * self.dim..(tok + 1) * self.dim];
            let z_max = z.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if z_max == 0.0 {
                let inv_rms = 1.0 / eps.sqrt();
                for c in 0..self.dim {
                    dst[c] = z[c] * inv_rms * self.signs[c];
                }
            } else {
                let mut scaled_ms = 0.0_f64;
                for &v in z {
                    let s = v / z_max;
                    scaled_ms += s * s;
                }
                let rms = z_max * (scaled_ms * inv_d + (eps / z_max) / z_max).sqrt();
                for c in 0..self.dim {
                    dst[c] = (z[c] / rms) * self.signs[c];
                }
            }
            fwht_blocks_in_place_f64(dst, self.block_size);
        }
        Ok(out)
    }

    /// Apply `Q x` in `f64` to an already-normalized batch `[m, dim]`.
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::DimensionMismatch`] if `x_batch.len() != m * dim`.
    pub fn rotate_input_f64(
        &self,
        x_batch: &[f64],
        m: usize,
    ) -> Result<Vec<f64>, SwigluGaugeError> {
        let expected = m * self.dim;
        if x_batch.len() != expected {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected,
                actual: x_batch.len(),
                context: "BlockHadamardGauge::rotate_input_f64",
            });
        }
        let mut out = x_batch.to_vec();
        for tok in 0..m {
            let row = &mut out[tok * self.dim..(tok + 1) * self.dim];
            for (slot, &s) in row.iter_mut().zip(self.signs.iter()) {
                *slot *= s;
            }
            fwht_blocks_in_place_f64(row, self.block_size);
        }
        Ok(out)
    }

    /// Fold RMSNorm `gamma` (`[dim]`) and absorb `Q^T` offline into a `[rows, dim]` weight matrix:
    /// `W_tilde = W * diag(gamma) * Q^T` (`f64`).
    ///
    /// # Errors
    /// Returns [`SwigluGaugeError::DimensionMismatch`] if `gamma` or `weights` lengths mismatch.
    pub fn absorb_gamma_and_qt_matrix_f64(
        &self,
        weights: &[f64],
        rows: usize,
        gamma: &[f64],
    ) -> Result<Vec<f64>, SwigluGaugeError> {
        if gamma.len() != self.dim {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: self.dim,
                actual: gamma.len(),
                context: "BlockHadamardGauge::gamma",
            });
        }
        let expected = rows * self.dim;
        if weights.len() != expected {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected,
                actual: weights.len(),
                context: "BlockHadamardGauge::weights",
            });
        }
        // Since `Q = H * S`, `Q^T = S * H^T = S * H`. Thus `W * diag(gamma) * Q^T = (W * diag(gamma * s)) * H`.
        // Compensate the odd-power `1/sqrt(128)` factor so `fwd_scale * absorb_scale == 1/block_size` to 0 ULPs!
        let fwd_scale = 1.0 / (self.block_size as f64).sqrt();
        let inv_correction = 1.0 / ((self.block_size as f64) * fwd_scale * fwd_scale);
        let mut out = weights.to_vec();
        for r in 0..rows {
            let row = &mut out[r * self.dim..(r + 1) * self.dim];
            for (c, slot) in row.iter_mut().enumerate() {
                *slot *= gamma[c] * self.signs[c] * inv_correction;
            }
            fwht_blocks_in_place_f64(row, self.block_size);
        }
        Ok(out)
    }

    /// Fold RMSNorm `gamma` (`[dim]`) and absorb `Q^T` offline into an expert's `(W_gate, W_up)` (`f64`).
    ///
    /// # Errors
    /// Returns an error if `expert.d_model() != self.dim` or `gamma.len() != self.dim`.
    pub fn absorb_into_expert_f64(
        &self,
        expert: &SwigluWeights<f64>,
        gamma: &[f64],
    ) -> Result<SwigluWeights<f64>, SwigluGaugeError> {
        if expert.d_model() != self.dim {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: self.dim,
                actual: expert.d_model(),
                context: "BlockHadamardGauge::absorb_into_expert_f64",
            });
        }
        let d_ff = expert.d_ff();
        let w_gate = self.absorb_gamma_and_qt_matrix_f64(expert.w_gate(), d_ff, gamma)?;
        let w_up = self.absorb_gamma_and_qt_matrix_f64(expert.w_up(), d_ff, gamma)?;
        SwigluWeights::try_new(self.dim, d_ff, w_gate, w_up, expert.w_down().to_vec())
    }

    /// Fold RMSNorm `gamma` (`[dim]`) and absorb `Q^T` offline into an expert's `(W_gate, W_up)` (`f32`,
    /// accumulated in `f64` before `f32` round-to-nearest).
    ///
    /// # Errors
    /// Returns an error if dimensions mismatch.
    pub fn absorb_into_expert_f32(
        &self,
        expert: &SwigluWeights<f32>,
        gamma: &[f32],
    ) -> Result<SwigluWeights<f32>, SwigluGaugeError> {
        let gamma64: Vec<f64> = gamma.iter().map(|&g| f64::from(g)).collect();
        let exp64 = expert.to_f64();
        let rot64 = self.absorb_into_expert_f64(&exp64, &gamma64)?;
        SwigluWeights::try_new(
            self.dim,
            expert.d_ff(),
            rot64.w_gate.into_iter().map(|v| v as f32).collect(),
            rot64.w_up.into_iter().map(|v| v as f32).collect(),
            expert.w_down().to_vec(),
        )
    }
}

/// Fast orthonormal Sylvester Walsh-Hadamard transform in-place over contiguous `block_size` chunks.
///
/// No-op when `block_size == 0` or `block_size` is not a power of two.
pub fn fwht_blocks_in_place_f64(vec: &mut [f64], block_size: usize) {
    if block_size == 0 || !block_size.is_power_of_two() {
        return;
    }
    let scale = 1.0 / (block_size as f64).sqrt();
    for blk in vec.chunks_exact_mut(block_size) {
        let mut len = 1;
        while len < block_size {
            let step = len * 2;
            for start in (0..block_size).step_by(step) {
                for i in 0..len {
                    let u = blk[start + i];
                    let v = blk[start + i + len];
                    blk[start + i] = u + v;
                    blk[start + i + len] = u - v;
                }
            }
            len = step;
        }
        for x in blk.iter_mut() {
            *x *= scale;
        }
    }
}

// ── Part 3: Cross-Expert Hungarian & Sinkhorn Neuron Alignment ───────────────

/// Exact `O(n^3)` Jonker-Volgenant / Kuhn-Munkres minimum-cost linear assignment solver.
///
/// Given row-major `cost` (`[n, n]`), finds bijection `perm` (`perm[row] = col`) minimizing
/// `sum_{i=0}^{n-1} cost[i * n + perm[i]]`.
///
/// # Errors
/// Returns [`SwigluGaugeError::InvalidDimensions`] if `n == 0` or `cost` contains non-finite values, or
/// [`SwigluGaugeError::DimensionMismatch`] if `cost.len() != n * n`.
pub fn hungarian_min_cost_assignment(
    cost: &[f64],
    n: usize,
) -> Result<(Vec<usize>, f64), SwigluGaugeError> {
    if n == 0 {
        return Err(SwigluGaugeError::InvalidDimensions {
            context: "hungarian_min_cost_assignment",
            rows: 0,
            cols: 0,
        });
    }
    let expected = n
        .checked_mul(n)
        .ok_or(SwigluGaugeError::InvalidDimensions {
            context: "hungarian_min_cost_assignment",
            rows: n,
            cols: n,
        })?;
    if cost.len() != expected {
        return Err(SwigluGaugeError::DimensionMismatch {
            expected,
            actual: cost.len(),
            context: "hungarian_min_cost_assignment::cost",
        });
    }
    if !cost.iter().all(|c| c.is_finite()) {
        return Err(SwigluGaugeError::InvalidDimensions {
            context: "hungarian_min_cost_assignment: non-finite cost",
            rows: n,
            cols: n,
        });
    }

    let max_abs = cost.iter().fold(0.0_f64, |m, &c| m.max(c.abs()));
    if max_abs == 0.0 {
        return Ok(((0..n).collect(), 0.0));
    }
    let norm_cost: Vec<f64> = cost.iter().map(|&c| c / max_abs).collect();

    // 1-indexed potentials `u[0..=n]`, `v[0..=n]`, column-to-row match `p[0..=n]`, predecessor `way[0..=n]`.
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0_usize; n + 1];
    let mut way = vec![0_usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0_usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0_usize;
            let row_cost = &norm_cost[(i0 - 1) * n..i0 * n];
            for j in 1..=n {
                if !used[j] {
                    let cur = row_cost[j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if j1 == 0 || !delta.is_finite() {
                return Err(SwigluGaugeError::InvalidDimensions {
                    context: "hungarian_min_cost_assignment: numerical failure",
                    rows: n,
                    cols: n,
                });
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut perm = vec![0_usize; n];
    let mut total_cost = 0.0_f64;
    for (j, &matched_row) in p.iter().enumerate().take(n + 1).skip(1) {
        let row = matched_row - 1;
        let col = j - 1;
        perm[row] = col;
        total_cost += cost[row * n + col];
    }
    Ok((perm, total_cost))
}

/// Log-domain stabilized Sinkhorn-Knopp entropic optimal transport solver on `[n, n]`.
///
/// Returns a doubly-stochastic transport matrix `P` (`row_sum == 1`, `col_sum == 1`)
/// minimizing `<P, C> + epsilon * sum_{i,j} P_{ij} (ln P_{ij} - 1)`.
///
/// # Errors
/// Returns an error if `n == 0`, `cost.len() != n * n`, `cost` has non-finite values, or `epsilon <= 0`.
pub fn sinkhorn_log_stabilized(
    cost: &[f64],
    n: usize,
    epsilon: f64,
    max_iters: usize,
    tol: f64,
) -> Result<Vec<f64>, SwigluGaugeError> {
    if n == 0 || !epsilon.is_finite() || epsilon <= 0.0 || !tol.is_finite() || tol < 0.0 {
        return Err(SwigluGaugeError::InvalidDimensions {
            context: "sinkhorn_log_stabilized",
            rows: n,
            cols: n,
        });
    }
    let expected = n
        .checked_mul(n)
        .ok_or(SwigluGaugeError::InvalidDimensions {
            context: "sinkhorn_log_stabilized",
            rows: n,
            cols: n,
        })?;
    if cost.len() != expected {
        return Err(SwigluGaugeError::DimensionMismatch {
            expected,
            actual: cost.len(),
            context: "sinkhorn_log_stabilized::cost",
        });
    }
    if !cost.iter().all(|c| c.is_finite()) {
        return Err(SwigluGaugeError::InvalidDimensions {
            context: "sinkhorn_log_stabilized: non-finite cost",
            rows: n,
            cols: n,
        });
    }
    // Subtract a global constant shift `c_shift` (transport plan is invariant to additive constants).
    let (c_min, c_max) = cost
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let c_shift = 0.5 * c_min + 0.5 * c_max;
    let shifted_cost: Vec<f64> = cost.iter().map(|&c| c - c_shift).collect();

    let mut f_dual = vec![0.0_f64; n];
    let mut g_dual = vec![0.0_f64; n];

    for _iter in 0..max_iters {
        let mut max_change = 0.0_f64;
        for i in 0..n {
            let row = &shifted_cost[i * n..(i + 1) * n];
            let mut u_max = f64::NEG_INFINITY;
            for j in 0..n {
                u_max = u_max.max(g_dual[j] - row[j]);
            }
            let mut s = 0.0_f64;
            for j in 0..n {
                s += (((g_dual[j] - row[j]) - u_max) / epsilon).exp();
            }
            let new_f = -u_max - epsilon * s.ln();
            max_change = max_change.max((new_f - f_dual[i]).abs());
            f_dual[i] = new_f;
        }
        for j in 0..n {
            let mut u_max = f64::NEG_INFINITY;
            for i in 0..n {
                u_max = u_max.max(f_dual[i] - shifted_cost[i * n + j]);
            }
            let mut s = 0.0_f64;
            for i in 0..n {
                s += (((f_dual[i] - shifted_cost[i * n + j]) - u_max) / epsilon).exp();
            }
            g_dual[j] = -u_max - epsilon * s.ln();
        }
        if max_change < tol * epsilon {
            break;
        }
    }

    let mut plan = vec![0.0_f64; expected];
    for i in 0..n {
        let row = &shifted_cost[i * n..(i + 1) * n];
        let mut u_max = f64::NEG_INFINITY;
        for j in 0..n {
            u_max = u_max.max(g_dual[j] - row[j]);
        }
        let mut s = 0.0_f64;
        for j in 0..n {
            s += (((g_dual[j] - row[j]) - u_max) / epsilon).exp();
        }
        let log_s = s.ln();
        for j in 0..n {
            plan[i * n + j] = (((g_dual[j] - row[j]) - u_max) / epsilon - log_s).exp();
        }
    }
    Ok(plan)
}

/// Symmetry subgroup allowed during Cross-Expert Hungarian neuron alignment (`Git Re-Basin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlignmentGaugeMode {
    /// Pure permutation `Pi_e in S_{d_ff}`.
    PermutationOnly,
    /// Permutation + `(W_up, W_down)` sign reflection `{+/- 1}^{d_ff} |x S_{d_ff}`.
    #[default]
    SignedMonomial,
    /// Full dyadic monomial alignment `{+/- 2^k : |k| <= max_exp_shift}^{d_ff} |x S_{d_ff}`.
    DyadicMonomial {
        /// Maximum dyadic shift `|k|` considered per neuron pair.
        max_exp_shift: u8,
    },
}

/// Summary metrics for aligning a single expert `W^{(e)}` to cluster base `B_c`.
#[derive(Debug, Clone)]
pub struct ExpertAlignmentResult {
    /// Optimal `0`-runtime-cost monomial gauge `(Pi_e, D_e)`.
    pub gauge: MonomialGauge,
    /// Aligned expert weights `W_tilde^{(e)}` (100% functionally identical to `W^{(e)}`).
    pub aligned_expert: SwigluWeights<f32>,
    /// Combined 3-projection residual Frobenius norm `||W^{(e)} - B_c||_F` before alignment.
    pub unaligned_frobenius_norm: f64,
    /// Combined 3-projection residual Frobenius norm `||W_tilde^{(e)} - B_c||_F` after alignment.
    pub aligned_frobenius_norm: f64,
    /// Mean `NVFP4` residual entropy (`bpw`) of `W^{(e)} - B_c` before alignment.
    pub unaligned_delta_entropy_bpw: f64,
    /// Mean `NVFP4` residual entropy (`bpw`) of `W_tilde^{(e)} - B_c` after alignment.
    pub aligned_delta_entropy_bpw: f64,
}

impl fmt::Display for ExpertAlignmentResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "frob {:.4} -> {:.4}, delta_nvfp4_entropy {:.3} -> {:.3} bpw",
            self.unaligned_frobenius_norm,
            self.aligned_frobenius_norm,
            self.unaligned_delta_entropy_bpw,
            self.aligned_delta_entropy_bpw
        )
    }
}

/// Align `expert` to `base` (`min_{g in M_{d_ff}} ||g(expert) - base||_F^2`) via exact Hungarian assignment.
///
/// # Errors
/// Returns an error if `base` and `expert` dimensions disagree or fail `NVFP4` alignment (`% 16 == 0`).
pub fn align_expert_to_base_f32(
    base: &SwigluWeights<f32>,
    expert: &SwigluWeights<f32>,
    mode: AlignmentGaugeMode,
) -> Result<ExpertAlignmentResult, SwigluGaugeError> {
    let d_model = base.d_model();
    let d_ff = base.d_ff();
    if expert.d_model() != d_model || expert.d_ff() != d_ff {
        return Err(SwigluGaugeError::DimensionMismatch {
            expected: d_model * d_ff,
            actual: expert.d_model() * expert.d_ff(),
            context: "align_expert_to_base_f32",
        });
    }

    let (gauge, unaligned_sq, aligned_sq) = solve_monomial_assignment(base, expert, mode)?;
    let aligned_expert = gauge.apply_f32(expert)?;

    let unaligned_delta_entropy_bpw = mean_delta_nvfp4_entropy(base, expert)?;
    let aligned_delta_entropy_bpw = mean_delta_nvfp4_entropy(base, &aligned_expert)?;

    Ok(ExpertAlignmentResult {
        gauge,
        aligned_expert,
        unaligned_frobenius_norm: unaligned_sq.max(0.0).sqrt(),
        aligned_frobenius_norm: aligned_sq.max(0.0).sqrt(),
        unaligned_delta_entropy_bpw,
        aligned_delta_entropy_bpw,
    })
}

fn solve_monomial_assignment(
    base: &SwigluWeights<f32>,
    expert: &SwigluWeights<f32>,
    mode: AlignmentGaugeMode,
) -> Result<(MonomialGauge, f64, f64), SwigluGaugeError> {
    let d_model = base.d_model();
    let d_ff = base.d_ff();

    let row_sq_norms = |m: &[f32]| -> Vec<f64> {
        (0..d_ff)
            .map(|i| {
                let row = &m[i * d_model..(i + 1) * d_model];
                row.iter().map(|&v| f64::from(v) * f64::from(v)).sum()
            })
            .collect()
    };
    let col_sq_norms = |m: &[f32]| -> Vec<f64> {
        let mut out = vec![0.0_f64; d_ff];
        for r in 0..d_model {
            let row = &m[r * d_ff..(r + 1) * d_ff];
            for j in 0..d_ff {
                let v = f64::from(row[j]);
                out[j] += v * v;
            }
        }
        out
    };

    let nb_gate = row_sq_norms(base.w_gate());
    let nb_up = row_sq_norms(base.w_up());
    let nb_down = col_sq_norms(base.w_down());
    let nw_gate = row_sq_norms(expert.w_gate());
    let nw_up = row_sq_norms(expert.w_up());
    let nw_down = col_sq_norms(expert.w_down());

    // Inner-product matrices `[d_ff, d_ff]` for gate, up, and down.
    let mut g_gate = vec![0.0_f64; d_ff * d_ff];
    let mut g_up = vec![0.0_f64; d_ff * d_ff];
    for i in 0..d_ff {
        let bg = &base.w_gate[i * d_model..(i + 1) * d_model];
        let bu = &base.w_up[i * d_model..(i + 1) * d_model];
        for j in 0..d_ff {
            let wg = &expert.w_gate[j * d_model..(j + 1) * d_model];
            let wu = &expert.w_up[j * d_model..(j + 1) * d_model];
            let mut dg = 0.0_f64;
            let mut du = 0.0_f64;
            for c in 0..d_model {
                dg += f64::from(bg[c]) * f64::from(wg[c]);
                du += f64::from(bu[c]) * f64::from(wu[c]);
            }
            g_gate[i * d_ff + j] = dg;
            g_up[i * d_ff + j] = du;
        }
    }

    let mut g_down = vec![0.0_f64; d_ff * d_ff];
    for r in 0..d_model {
        let bd = &base.w_down[r * d_ff..(r + 1) * d_ff];
        let wd = &expert.w_down[r * d_ff..(r + 1) * d_ff];
        for i in 0..d_ff {
            let bdi = f64::from(bd[i]);
            let gd_row = &mut g_down[i * d_ff..(i + 1) * d_ff];
            for j in 0..d_ff {
                gd_row[j] += bdi * f64::from(wd[j]);
            }
        }
    }

    let mut unaligned_sq = 0.0_f64;
    for i in 0..d_ff {
        unaligned_sq += (nb_gate[i] + nw_gate[i] - 2.0 * g_gate[i * d_ff + i])
            + (nb_up[i] + nw_up[i] - 2.0 * g_up[i * d_ff + i])
            + (nb_down[i] + nw_down[i] - 2.0 * g_down[i * d_ff + i]);
    }

    let candidates: Vec<(i8, i8)> = match mode {
        AlignmentGaugeMode::PermutationOnly => vec![(1, 0)],
        AlignmentGaugeMode::SignedMonomial => vec![(1, 0), (-1, 0)],
        AlignmentGaugeMode::DyadicMonomial { max_exp_shift } => {
            let mk = i8::try_from(max_exp_shift.min(6)).unwrap_or(4);
            let mut v = Vec::with_capacity(((2 * mk + 1) * 2) as usize);
            for k in -mk..=mk {
                v.push((1, k));
                v.push((-1, k));
            }
            v
        }
    };

    let mut cost = vec![0.0_f64; d_ff * d_ff];
    let mut best_monomial = vec![(1_i8, 0_i8); d_ff * d_ff];

    for i in 0..d_ff {
        for j in 0..d_ff {
            let gate_c = nb_gate[i] + nw_gate[j] - 2.0 * g_gate[i * d_ff + j];
            let gu = g_up[i * d_ff + j];
            let gd = g_down[i * d_ff + j];
            let mut best_c = f64::INFINITY;
            let mut best_sk = (1_i8, 0_i8);
            for &(s, k) in &candidates {
                let d = ldexp_f64(f64::from(s), i32::from(k));
                let inv_d = ldexp_f64(f64::from(s), -i32::from(k));
                let c_val = gate_c
                    + (nb_up[i] + (d * d) * nw_up[j] - 2.0 * d * gu)
                    + (nb_down[i] + (inv_d * inv_d) * nw_down[j] - 2.0 * inv_d * gd);
                if c_val < best_c {
                    best_c = c_val;
                    best_sk = (s, k);
                }
            }
            cost[i * d_ff + j] = best_c;
            best_monomial[i * d_ff + j] = best_sk;
        }
    }

    let (perm, aligned_sq) = hungarian_min_cost_assignment(&cost, d_ff)?;
    let mut signs = vec![1_i8; d_ff];
    let mut exp_shifts = vec![0_i8; d_ff];
    for (i, &j) in perm.iter().enumerate() {
        let (s, k) = best_monomial[i * d_ff + j];
        signs[i] = s;
        exp_shifts[i] = k;
    }
    let gauge = MonomialGauge::try_new(perm, signs, exp_shifts)?;
    Ok((gauge, unaligned_sq, aligned_sq))
}

/// Quantize a cross-expert residual `delta = W - B` into `NVFP4` with a rate-distortion
/// block scale floor `step_floor_ratio * ref_rms` (`0.25` -> `+12 dB` finer step than dense `NVFP4`)
/// so near-zero aligned neuron residuals quantize to `0x00` instead of amplifying sub-BF16 noise.
///
/// # Errors
/// Returns an error if dimensions are invalid or lengths mismatch.
pub fn quantize_delta_nvfp4_rate_distortion(
    delta: &[f32],
    ref_weights: &[f32],
    rows: usize,
    cols: usize,
    step_floor_ratio: f32,
) -> Result<Nvfp4Tensor, SwigluGaugeError> {
    let delta_max = validate_nvfp4_input(delta, rows, cols)?;
    let ref_max = validate_nvfp4_input(ref_weights, rows, cols)?;
    let ref_rms = {
        let s: f64 = ref_weights
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        (s / ((rows * cols) as f64)).sqrt() as f32
    };
    let top = delta_max.max(ref_max * step_floor_ratio.max(0.05));
    let global_scale = if top > 0.0 {
        top / (E2M1_MAX * UE4M3_MAX)
    } else {
        1.0
    };
    let inv_global = 1.0 / global_scale;
    // Per-block minimum `bmax` floor (`~3 * ref_rms * step_floor_ratio`) prevents `UE4M3` zoom-in on thermal noise.
    let bmax_floor = 3.0 * ref_rms * step_floor_ratio.max(0.01);
    let blocks_per_row = cols / NVFP4_BLOCK_SIZE;
    let mut packed_e2m1 = vec![0_u8; (rows * cols) / 2];
    let mut ue4m3_scales = vec![0_u8; rows * blocks_per_row];

    for r in 0..rows {
        let row_d = &delta[r * cols..(r + 1) * cols];
        for b in 0..blocks_per_row {
            let blk = &row_d[b * NVFP4_BLOCK_SIZE..(b + 1) * NVFP4_BLOCK_SIZE];
            let bmax = blk.iter().fold(bmax_floor, |m, &v| m.max(v.abs()));
            let sc = encode_ue4m3_rne(bmax * inv_global * (1.0 / E2M1_MAX));
            ue4m3_scales[r * blocks_per_row + b] = sc;
            let eff = decode_ue4m3(sc) * global_scale;
            let inv_eff = if eff > 0.0 { 1.0 / eff } else { 0.0 };
            let pack_base = (r * cols + b * NVFP4_BLOCK_SIZE) / 2;
            for pair in 0..8 {
                let lo = encode_e2m1_rne(blk[2 * pair] * inv_eff);
                let hi = encode_e2m1_rne(blk[2 * pair + 1] * inv_eff);
                packed_e2m1[pack_base + pair] = lo | (hi << 4);
            }
        }
    }
    Ok(Nvfp4Tensor {
        rows,
        cols,
        packed_e2m1,
        ue4m3_scales,
        global_scale,
    })
}

fn mean_delta_nvfp4_entropy(
    base: &SwigluWeights<f32>,
    expert: &SwigluWeights<f32>,
) -> Result<f64, SwigluGaugeError> {
    let d_model = base.d_model();
    let d_ff = base.d_ff();
    if !d_model.is_multiple_of(NVFP4_BLOCK_SIZE) || !d_ff.is_multiple_of(NVFP4_BLOCK_SIZE) {
        return Ok(0.0);
    }
    let ent_diff =
        |b: &[f32], w: &[f32], rows: usize, cols: usize| -> Result<f64, SwigluGaugeError> {
            let delta: Vec<f32> = w.iter().zip(b.iter()).map(|(&wv, &bv)| wv - bv).collect();
            let q = quantize_delta_nvfp4_rate_distortion(&delta, w, rows, cols, 0.25)?;
            Ok(q.shannon_entropy_bpw())
        };
    let eg = ent_diff(base.w_gate(), expert.w_gate(), d_ff, d_model)?;
    let eu = ent_diff(base.w_up(), expert.w_up(), d_ff, d_model)?;
    let ed = ent_diff(base.w_down(), expert.w_down(), d_model, d_ff)?;
    Ok((eg + eu + ed) / 3.0)
}

/// Result of alternating `Git Re-Basin` cluster alignment across `E` MoE experts.
#[derive(Debug, Clone)]
pub struct ClusterRebasinResult {
    /// Converged cluster base `B_c` after alternating neuron alignment.
    pub aligned_base: SwigluWeights<f32>,
    /// Per-expert alignment results against `aligned_base`.
    pub experts: Vec<ExpertAlignmentResult>,
    /// Mean residual Frobenius norm against unaligned cluster mean `1/E sum_e W^{(e)}`.
    pub mean_unaligned_frobenius: f64,
    /// Mean residual Frobenius norm against `aligned_base` after `Git Re-Basin`.
    pub mean_aligned_frobenius: f64,
    /// Mean `NVFP4` residual entropy (`bpw`) before alignment.
    pub mean_unaligned_entropy_bpw: f64,
    /// Mean `NVFP4` residual entropy (`bpw`) after alignment.
    pub mean_aligned_entropy_bpw: f64,
}

/// Align a cluster of `E` MoE experts via Medoid-Initialized Alternating Hungarian `Git Re-Basin`.
///
/// # Errors
/// Returns an error if `experts` is empty or expert shapes are inconsistent.
pub fn rebasin_expert_cluster_f32(
    experts: &[SwigluWeights<f32>],
    mode: AlignmentGaugeMode,
    alternating_iters: usize,
) -> Result<ClusterRebasinResult, SwigluGaugeError> {
    if experts.is_empty() {
        return Err(SwigluGaugeError::InvalidDimensions {
            context: "rebasin_expert_cluster_f32",
            rows: 0,
            cols: 0,
        });
    }
    let d_model = experts[0].d_model();
    let d_ff = experts[0].d_ff();
    for exp in experts {
        if exp.d_model() != d_model || exp.d_ff() != d_ff {
            return Err(SwigluGaugeError::DimensionMismatch {
                expected: d_model * d_ff,
                actual: exp.d_model() * exp.d_ff(),
                context: "rebasin_expert_cluster_f32::expert",
            });
        }
    }

    // Compute unaligned cluster mean baseline first for apples-to-apples comparison.
    let unaligned_mean = average_swiglu_experts(experts)?;
    let mut unaligned_frob_sum = 0.0_f64;
    let mut unaligned_ent_sum = 0.0_f64;
    for exp in experts {
        unaligned_frob_sum += frobenius_diff(&unaligned_mean, exp);
        unaligned_ent_sum += mean_delta_nvfp4_entropy(&unaligned_mean, exp)?;
    }

    // Initialize cluster template with Expert 0 (preserving sharp un-blurred neuron features!),
    // then alternate Hungarian Monomial alignment and aligned cluster-mean updates!
    let mut base = experts[0].clone();
    let iters = alternating_iters.max(1);
    let mut current_aligned: Vec<SwigluWeights<f32>> = experts.to_vec();

    for _it in 0..iters {
        for (idx, exp) in experts.iter().enumerate() {
            let (gauge, _, _) = solve_monomial_assignment(&base, exp, mode)?;
            current_aligned[idx] = gauge.apply_f32(exp)?;
        }
        base = average_swiglu_experts(&current_aligned)?;
    }

    let mut results = Vec::with_capacity(experts.len());
    let mut aligned_frob_sum = 0.0_f64;
    let mut aligned_ent_sum = 0.0_f64;
    for exp in experts {
        let res = align_expert_to_base_f32(&base, exp, mode)?;
        aligned_frob_sum += res.aligned_frobenius_norm;
        aligned_ent_sum += res.aligned_delta_entropy_bpw;
        results.push(res);
    }

    let inv_e = 1.0 / (experts.len() as f64);
    Ok(ClusterRebasinResult {
        aligned_base: base,
        experts: results,
        mean_unaligned_frobenius: unaligned_frob_sum * inv_e,
        mean_aligned_frobenius: aligned_frob_sum * inv_e,
        mean_unaligned_entropy_bpw: unaligned_ent_sum * inv_e,
        mean_aligned_entropy_bpw: aligned_ent_sum * inv_e,
    })
}

fn average_swiglu_experts(
    experts: &[SwigluWeights<f32>],
) -> Result<SwigluWeights<f32>, SwigluGaugeError> {
    let d_model = experts[0].d_model();
    let d_ff = experts[0].d_ff();
    let len = d_model * d_ff;
    let inv_e = 1.0 / (experts.len() as f64);
    let mut g = vec![0.0_f64; len];
    let mut u = vec![0.0_f64; len];
    let mut d = vec![0.0_f64; len];
    for exp in experts {
        for i in 0..len {
            g[i] += f64::from(exp.w_gate[i]);
            u[i] += f64::from(exp.w_up[i]);
            d[i] += f64::from(exp.w_down[i]);
        }
    }
    SwigluWeights::try_new(
        d_model,
        d_ff,
        g.into_iter().map(|v| (v * inv_e) as f32).collect(),
        u.into_iter().map(|v| (v * inv_e) as f32).collect(),
        d.into_iter().map(|v| (v * inv_e) as f32).collect(),
    )
}

fn frobenius_diff(a: &SwigluWeights<f32>, b: &SwigluWeights<f32>) -> f64 {
    let mut s = 0.0_f64;
    for (&x, &y) in a.w_gate.iter().zip(b.w_gate.iter()) {
        let d = f64::from(x) - f64::from(y);
        s += d * d;
    }
    for (&x, &y) in a.w_up.iter().zip(b.w_up.iter()) {
        let d = f64::from(x) - f64::from(y);
        s += d * d;
    }
    for (&x, &y) in a.w_down.iter().zip(b.w_down.iter()) {
        let d = f64::from(x) - f64::from(y);
        s += d * d;
    }
    s.sqrt()
}

// ── Quality Metrics ──────────────────────────────────────────────────────────

/// Signal-to-Quantization-Noise Ratio in decibels (`10 * log10(||ref||_2^2 / ||ref - approx||_2^2)`).
#[must_use]
pub fn compute_sqnr_db_f32(reference: &[f32], approx: &[f32]) -> f64 {
    let n = reference.len().min(approx.len());
    let mut sig = 0.0_f64;
    let mut err = 0.0_f64;
    for i in 0..n {
        let r = f64::from(reference[i]);
        let d = r - f64::from(approx[i]);
        sig += r * r;
        err += d * d;
    }
    if err <= 0.0 {
        120.0
    } else if sig <= 0.0 {
        0.0
    } else {
        10.0 * (sig / err).log10()
    }
}

/// Cosine similarity between two `f32` slices accumulated in `f64`.
#[must_use]
pub fn compute_cosine_similarity_f32(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..n {
        let x = f64::from(a[i]);
        let y = f64::from(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 0.0 { 1.0 } else { dot / denom }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SwigluGaugeError>();
    assert_send_sync::<MonomialGauge>();
    assert_send_sync::<BlockHadamardGauge>();
    assert_send_sync::<Nvfp4Tensor>();
    assert_send_sync::<Sparse24Nvfp4Tensor>();
    assert_send_sync::<EoRaFp8Compensator>();
};

// ── Unit Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);

    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(seed ^ 0xA5A5_5A5A_F0F0_0F0F)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn uniform_f64(&mut self, lo: f64, hi: f64) -> f64 {
            let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
            lo + (hi - lo) * u
        }

        fn normal_f64(&mut self) -> f64 {
            let u1 = self.uniform_f64(1e-12, 1.0);
            let u2 = self.uniform_f64(0.0, std::f64::consts::TAU);
            (-2.0 * u1.ln()).sqrt() * u2.cos()
        }

        fn shuffle(&mut self, slice: &mut [usize]) {
            for i in (1..slice.len()).rev() {
                let j = (self.next_u64() as usize) % (i + 1);
                slice.swap(i, j);
            }
        }
    }

    #[test]
    fn test_monomial_gauge_fp64_lossless_across_all_x() {
        let mut rng = TestRng::new(42);
        let d_model = 128;
        let d_ff = 64;
        let m = 16;

        let w_gate: Vec<f64> = (0..d_ff * d_model)
            .map(|_| 0.15 * rng.normal_f64())
            .collect();
        let w_up: Vec<f64> = (0..d_ff * d_model)
            .map(|_| 0.15 * rng.normal_f64())
            .collect();
        let w_down: Vec<f64> = (0..d_model * d_ff)
            .map(|_| 0.15 * rng.normal_f64())
            .collect();
        let weights = SwigluWeights::try_new(d_model, d_ff, w_gate, w_up, w_down)
            .expect("valid SwiGLU weights");

        for trial in 0..8 {
            let mut perm: Vec<usize> = (0..d_ff).collect();
            rng.shuffle(&mut perm);
            let signs: Vec<i8> = (0..d_ff)
                .map(|_| if (rng.next_u64() & 1) == 0 { 1 } else { -1 })
                .collect();
            let shifts: Vec<i8> = (0..d_ff)
                .map(|_| ((rng.next_u64() % 13) as i8) - 6)
                .collect();

            let gauge = MonomialGauge::try_new(perm, signs, shifts).expect("valid gauge");
            let gauged = gauge.apply_f64(&weights).expect("apply gauge");

            // Group inverse must recover exact bit-identical FP64 weights!
            let recovered = gauge.inverse().apply_f64(&gauged).expect("apply inverse");
            assert_eq!(
                recovered, weights,
                "trial {trial}: inverse monomial gauge must be bit-identical in FP64"
            );

            // Forward pass across diverse positive/negative/large/small inputs x must match < 1e-14!
            let x_batch: Vec<f64> = (0..m * d_model)
                .map(|idx| {
                    let scale = if idx % 17 == 0 { 4.5 } else { 0.8 };
                    scale * rng.normal_f64()
                })
                .collect();
            let y_ref = weights.forward_batch_f64(&x_batch, m).expect("ref forward");
            let y_gauged = gauged
                .forward_batch_f64(&x_batch, m)
                .expect("gauged forward");

            let max_abs_err = y_ref
                .iter()
                .zip(y_gauged.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_abs_err < 1e-14,
                "trial {trial}: max FP64 error {max_abs_err:.3e} >= 1e-14"
            );
        }
    }

    #[test]
    fn test_dyadic_gauge_shifts_w_up_ue4m3_exponents_losslessly() {
        let mut rng = TestRng::new(2026);
        let d_model = 64;
        let d_ff = 32;

        // Generate W_up rows with realistic non-degenerate magnitudes so every 16-block
        // lands squarely inside normal UE4M3 exponents (`exp in 5..=11`), leaving +/-3 octaves!
        let global_scale = 0.01_f32;
        let w_up: Vec<f32> = (0..d_ff * d_model)
            .map(|_| {
                let mag = rng.uniform_f64(0.15, 2.5) as f32;
                if (rng.next_u64() & 1) == 0 { mag } else { -mag }
            })
            .collect();
        let w_dummy = vec![0.1_f32; d_ff * d_model];
        let orig_swiglu =
            SwigluWeights::try_new(d_model, d_ff, w_dummy.clone(), w_up.clone(), w_dummy)
                .expect("valid swiglu");

        let mut perm: Vec<usize> = (0..d_ff).collect();
        rng.shuffle(&mut perm);
        let signs: Vec<i8> = (0..d_ff).map(|j| if j % 2 == 0 { 1 } else { -1 }).collect();
        let shifts: Vec<i8> = (0..d_ff).map(|j| ((j % 5) as i8) - 2).collect(); // in [-2, +2]
        let gauge = MonomialGauge::try_new(perm.clone(), signs.clone(), shifts.clone())
            .expect("valid gauge");

        // Path 1: Quantize W_up first, then shift UE4M3 exponents & E2M1 sign bits directly.
        let q_before = Nvfp4Tensor::quantize_with_global_scale(&w_up, d_ff, d_model, global_scale)
            .expect("quantize before");
        let q_shifted = gauge
            .transform_nvfp4_up_lossless(&q_before)
            .expect("lossless UE4M3 exponent shift");

        // Path 2: Apply float monomial gauge first, then quantize W_up' with identical global_scale.
        let gauged_swiglu = gauge.apply_f32(&orig_swiglu).expect("gauged f32");
        let q_after = Nvfp4Tensor::quantize_with_global_scale(
            gauged_swiglu.w_up(),
            d_ff,
            d_model,
            global_scale,
        )
        .expect("quantize after");

        assert_eq!(
            q_shifted.ue4m3_scales(),
            q_after.ue4m3_scales(),
            "UE4M3 scale bytes must shift by exact integer exponent k_j"
        );
        assert_eq!(
            q_shifted.packed_e2m1(),
            q_after.packed_e2m1(),
            "packed E2M1 nibbles must match bit-for-bit"
        );

        let deq_before = q_before.dequantize_f32();
        let deq_after = q_after.dequantize_f32();
        for new_j in 0..d_ff {
            let old_j = perm[new_j];
            let factor = ldexp_f32(f32::from(signs[new_j]), i32::from(shifts[new_j]));
            for c in 0..d_model {
                let expected = factor * deq_before[old_j * d_model + c];
                let got = deq_after[new_j * d_model + c];
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "0-ULP exactness violated at row {new_j}, col {c}: got {got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn test_shared_input_block_hadamard_moe_router_and_experts_lossless() {
        let mut rng = TestRng::new(1337);
        let d_model = 256;
        let d_ff = 64;
        let num_experts = 4;
        let m = 8;

        // Heavy-tailed anisotropic RMSNorm gamma with 15x outlier channels!
        let gamma: Vec<f64> = (0..d_model)
            .map(|c| {
                if c % 31 == 0 {
                    14.5
                } else {
                    0.8 + 0.4 * rng.uniform_f64(0.0, 1.0)
                }
            })
            .collect();
        let w_router: Vec<f64> = (0..num_experts * d_model)
            .map(|_| 0.2 * rng.normal_f64())
            .collect();
        let experts: Vec<SwigluWeights<f64>> = (0..num_experts)
            .map(|_| {
                SwigluWeights::try_new(
                    d_model,
                    d_ff,
                    (0..d_ff * d_model)
                        .map(|_| 0.1 * rng.normal_f64())
                        .collect(),
                    (0..d_ff * d_model)
                        .map(|_| 0.1 * rng.normal_f64())
                        .collect(),
                    (0..d_model * d_ff)
                        .map(|_| 0.1 * rng.normal_f64())
                        .collect(),
                )
                .expect("expert")
            })
            .collect();

        let q_gauge = BlockHadamardGauge::new_h128(d_model).expect("H_128 gauge");
        let w_router_rot = q_gauge
            .absorb_gamma_and_qt_matrix_f64(&w_router, num_experts, &gamma)
            .expect("router absorb");
        let experts_rot: Vec<SwigluWeights<f64>> = experts
            .iter()
            .map(|e| {
                q_gauge
                    .absorb_into_expert_f64(e, &gamma)
                    .expect("expert absorb")
            })
            .collect();

        let z_batch: Vec<f64> = (0..m * d_model).map(|_| 2.0 * rng.normal_f64()).collect();
        let eps = 1e-6_f64;

        // Reference RMSNorm(z) * gamma
        let mut x_ref = vec![0.0_f64; m * d_model];
        for tok in 0..m {
            let z = &z_batch[tok * d_model..(tok + 1) * d_model];
            let ms: f64 = z.iter().map(|&v| v * v).sum::<f64>() / (d_model as f64);
            let inv_rms = 1.0 / (ms + eps).sqrt();
            for c in 0..d_model {
                x_ref[tok * d_model + c] = z[c] * inv_rms * gamma[c];
            }
        }

        // Rotated shared input x_tilde = Q * (z / rms(z))
        let x_tilde = q_gauge
            .rmsnorm_and_rotate_input_f64(&z_batch, m, eps)
            .expect("rotate input");

        // 1. Router logits must match < 1e-13!
        for tok in 0..m {
            for e in 0..num_experts {
                let mut l_ref = 0.0_f64;
                let mut l_rot = 0.0_f64;
                for c in 0..d_model {
                    l_ref += w_router[e * d_model + c] * x_ref[tok * d_model + c];
                    l_rot += w_router_rot[e * d_model + c] * x_tilde[tok * d_model + c];
                }
                assert!(
                    (l_ref - l_rot).abs() < 1e-13,
                    "router logit mismatch: {l_ref} vs {l_rot}"
                );
            }
        }

        // 2. Every expert's SwiGLU output must match < 1e-13!
        for e in 0..num_experts {
            let y_ref = experts[e].forward_batch_f64(&x_ref, m).expect("ref");
            let y_rot = experts_rot[e].forward_batch_f64(&x_tilde, m).expect("rot");
            let max_err = y_ref
                .iter()
                .zip(y_rot.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-13,
                "expert {e} SwiGLU output mismatch under H_128 gauge: {max_err:.3e}"
            );
        }
    }

    #[test]
    fn test_folded_keeper_obs_eora_strictly_beats_naive_sparse24() {
        let mut rng = TestRng::new(99);
        let d_model = 128;
        let d_ff = 64;
        let m = 96;

        // Realistic heavy-tailed expert where 16 VIP neurons carry 6x higher scale & correlated sacrifices.
        let mut w_gate = vec![0.0_f32; d_ff * d_model];
        let mut w_up = vec![0.0_f32; d_ff * d_model];
        let mut w_down = vec![0.0_f32; d_model * d_ff];

        // Cluster 4 VIP neurons consecutively into tuple 0 (`0..4`) to trigger naive 2:4 collision!
        for j in 0..d_ff {
            let is_vip = j < 16;
            let up_scale = if is_vip { 0.45 } else { 0.08 };
            let down_scale = if is_vip { 0.55 } else { 0.09 };
            for c in 0..d_model {
                w_gate[j * d_model + c] = (0.25 * rng.normal_f64()) as f32;
                w_up[j * d_model + c] = (up_scale * rng.normal_f64()) as f32;
            }
            for r in 0..d_model {
                w_down[r * d_ff + j] = (down_scale * rng.normal_f64()) as f32;
            }
        }

        let weights = SwigluWeights::try_new(d_model, d_ff, w_gate, w_up, w_down).expect("weights");
        let x_cal: Vec<f32> = (0..m * d_model).map(|_| rng.normal_f64() as f32).collect();
        let x_eval: Vec<f32> = (0..m * d_model).map(|_| rng.normal_f64() as f32).collect();

        let y_ref = weights.forward_batch_f32(&x_eval, m).expect("y_ref");
        let h_cal = weights.hidden_activations_f32(&x_cal, m).expect("h_cal");
        let h_hess = compute_input_hessian_f64(&h_cal, m, d_ff, 0.01).expect("hessian");

        // Baseline: Naive 2:4 Sparse NVFP4 on W_down (and dense NVFP4 on gate/up for isolated test, plus full 3-proj!)
        let q_gate_base =
            Nvfp4Tensor::quantize_rtn(weights.w_gate(), d_ff, d_model).expect("q_gate");
        let q_up_base = Nvfp4Tensor::quantize_rtn(weights.w_up(), d_ff, d_model).expect("q_up");
        let q_down_naive = quantize_sparse24_nvfp4_obs(
            weights.w_down(),
            d_model,
            d_ff,
            &h_hess,
            Sparse24PruningPolicy::NaiveMagnitude,
        )
        .expect("naive 2:4");
        let swiglu_naive = SwigluWeights::try_new(
            d_model,
            d_ff,
            q_gate_base.dequantize_f32(),
            q_up_base.dequantize_f32(),
            q_down_naive.dequantize_f32(),
        )
        .expect("naive swiglu");
        let y_naive = swiglu_naive.forward_batch_f32(&x_eval, m).expect("y_naive");
        let sqnr_naive = compute_sqnr_db_f32(&y_ref, &y_naive);

        // Folded-Keeper Gauge + OBS/Block-LDLQ + Rank-16 EoRA!
        let fk_gauge = compute_folded_keeper_gauge(
            &weights,
            &h_cal,
            m,
            DyadicBalanceMode::WeightColumnOctave { max_octaves: 3 },
        )
        .expect("fk_gauge");
        let gauged_w = fk_gauge.apply_f32(&weights).expect("apply fk");
        let h_cal_fk = gauged_w
            .hidden_activations_f32(&x_cal, m)
            .expect("h_cal_fk");
        let h_hess_fk = compute_input_hessian_f64(&h_cal_fk, m, d_ff, 0.01).expect("hess fk");

        let q_gate_fk =
            Nvfp4Tensor::quantize_mse_optimal(gauged_w.w_gate(), d_ff, d_model).expect("qg");
        let q_up_fk =
            Nvfp4Tensor::quantize_mse_optimal(gauged_w.w_up(), d_ff, d_model).expect("qu");
        let q_down_fk = quantize_sparse24_nvfp4_obs(
            gauged_w.w_down(),
            d_model,
            d_ff,
            &h_hess_fk,
            Sparse24PruningPolicy::OptimalObs2Of4,
        )
        .expect("fk obs 2:4");
        let down_fk_deq = q_down_fk.dequantize_f32();
        let eora = EoRaFp8Compensator::fit(
            gauged_w.w_down(),
            &down_fk_deq,
            d_model,
            d_ff,
            &h_hess_fk,
            16,
        )
        .expect("eora fit");
        let down_fk_eora = eora.add_to_weights_f32(&down_fk_deq);

        let swiglu_fk = SwigluWeights::try_new(
            d_model,
            d_ff,
            q_gate_fk.dequantize_f32(),
            q_up_fk.dequantize_f32(),
            down_fk_eora,
        )
        .expect("fk swiglu");
        let y_fk = swiglu_fk.forward_batch_f32(&x_eval, m).expect("y_fk");
        let sqnr_fk = compute_sqnr_db_f32(&y_ref, &y_fk);

        assert!(
            sqnr_fk > sqnr_naive + 6.0,
            "Folded-Keeper+OBS+EoRA SQNR ({sqnr_fk:.2} dB) must beat Naive 2:4 ({sqnr_naive:.2} dB) by > 6 dB"
        );
    }

    #[test]
    fn test_hungarian_and_sinkhorn_alignment_rebasin() {
        let mut rng = TestRng::new(777);
        let d_model = 64;
        let d_ff = 32;

        // Verify Sinkhorn bistochastic convergence on a random cost matrix.
        let rand_cost: Vec<f64> = (0..16 * 16).map(|_| rng.uniform_f64(0.1, 3.0)).collect();
        let plan =
            sinkhorn_log_stabilized(&rand_cost, 16, 0.05, 1000, 1e-10).expect("sinkhorn plan");
        for i in 0..16 {
            let rsum: f64 = (0..16).map(|j| plan[i * 16 + j]).sum();
            let csum: f64 = (0..16).map(|r| plan[r * 16 + i]).sum();
            assert!((rsum - 1.0).abs() < 1e-6, "row {i} sum = {rsum}");
            assert!((csum - 1.0).abs() < 1e-6, "col {i} sum = {csum}");
        }

        // Create a shared prototype base expert + 4 experts generated by random monomial gauges + small delta!
        let base_proto = SwigluWeights::try_new(
            d_model,
            d_ff,
            (0..d_ff * d_model)
                .map(|_| 0.3 * rng.normal_f64() as f32)
                .collect(),
            (0..d_ff * d_model)
                .map(|_| 0.3 * rng.normal_f64() as f32)
                .collect(),
            (0..d_model * d_ff)
                .map(|_| 0.3 * rng.normal_f64() as f32)
                .collect(),
        )
        .expect("proto");

        let mut experts = Vec::new();
        for _e in 0..4 {
            let noisy = SwigluWeights::try_new(
                d_model,
                d_ff,
                base_proto
                    .w_gate()
                    .iter()
                    .map(|&v| v + 0.04 * (rng.normal_f64() as f32))
                    .collect(),
                base_proto
                    .w_up()
                    .iter()
                    .map(|&v| v + 0.04 * (rng.normal_f64() as f32))
                    .collect(),
                base_proto
                    .w_down()
                    .iter()
                    .map(|&v| v + 0.04 * (rng.normal_f64() as f32))
                    .collect(),
            )
            .expect("noisy");

            let mut perm: Vec<usize> = (0..d_ff).collect();
            rng.shuffle(&mut perm);
            let signs: Vec<i8> = (0..d_ff)
                .map(|_| if (rng.next_u64() & 1) == 0 { 1 } else { -1 })
                .collect();
            let shifts: Vec<i8> = (0..d_ff)
                .map(|_| ((rng.next_u64() % 3) as i8) - 1)
                .collect();
            let scramble = MonomialGauge::try_new(perm, signs, shifts).expect("scramble");
            experts.push(scramble.apply_f32(&noisy).expect("scrambled expert"));
        }

        let rebasin = rebasin_expert_cluster_f32(
            &experts,
            AlignmentGaugeMode::DyadicMonomial { max_exp_shift: 2 },
            2,
        )
        .expect("rebasin");

        assert!(
            rebasin.mean_aligned_frobenius < 0.25 * rebasin.mean_unaligned_frobenius,
            "Hungarian Re-Basin Frobenius norm ({:.4}) must drop > 4x vs unaligned ({:.4})",
            rebasin.mean_aligned_frobenius,
            rebasin.mean_unaligned_frobenius
        );
        assert!(
            rebasin.mean_aligned_entropy_bpw + 0.5 < rebasin.mean_unaligned_entropy_bpw,
            "NVFP4 delta entropy must drop substantially: {:.3} vs {:.3} bpw",
            rebasin.mean_aligned_entropy_bpw,
            rebasin.mean_unaligned_entropy_bpw
        );

        // Verify every aligned expert remains 100% functionally lossless vs its scrambled original!
        let x_test: Vec<f64> = (0..6 * d_model).map(|_| rng.normal_f64()).collect();
        for (orig, res) in experts.iter().zip(rebasin.experts.iter()) {
            let y0 = orig.to_f64().forward_batch_f64(&x_test, 6).expect("y0");
            let y1 = res
                .aligned_expert
                .to_f64()
                .forward_batch_f64(&x_test, 6)
                .expect("y1");
            let err = y0
                .iter()
                .zip(y1.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(err < 1e-13, "aligned expert altered function: {err:.3e}");
        }
    }

    #[test]
    fn test_dense_nvfp4_grouping_strategies_improve_anisotropic_w_down() {
        let mut rng = TestRng::new(2027);
        let d_model = 128;
        let d_ff = 64;
        let m = 64;

        // Every 16-block initially mixes 2 outlier W_down columns (10x RMS, quiet W_up)
        // with 14 quiet W_down columns (1x RMS, active W_up) so all 64 neurons carry equal output power!
        let mut w_gate = vec![0.0_f32; d_ff * d_model];
        let mut w_up = vec![0.0_f32; d_ff * d_model];
        let mut w_down = vec![0.0_f32; d_model * d_ff];
        for j in 0..d_ff {
            let is_outlier = j % 8 == 0;
            let up_mult = if is_outlier { 0.05 } else { 0.40 };
            let col_mult = if is_outlier { 0.80 } else { 0.08 };
            for c in 0..d_model {
                w_gate[j * d_model + c] = (0.2 * rng.normal_f64()) as f32;
                w_up[j * d_model + c] = (up_mult * rng.normal_f64()) as f32;
            }
            for r in 0..d_model {
                w_down[r * d_ff + j] = (col_mult * rng.normal_f64()) as f32;
            }
        }
        let weights = SwigluWeights::try_new(d_model, d_ff, w_gate, w_up, w_down).expect("weights");
        let x_cal: Vec<f32> = (0..m * d_model).map(|_| rng.normal_f64() as f32).collect();
        let x_eval: Vec<f32> = (0..m * d_model).map(|_| rng.normal_f64() as f32).collect();
        let y_ref = weights.forward_batch_f32(&x_eval, m).expect("y_ref");
        let h_cal = weights.hidden_activations_f32(&x_cal, m).expect("h_cal");

        let eval_strategy = |strat: DenseGroupingStrategy,
                             dyadic: DyadicBalanceMode|
         -> (f64, f64) {
            let g = compute_dense_nvfp4_gauge(&weights, &h_cal, m, strat, dyadic).expect("gauge");
            let gw = g.apply_f32(&weights).expect("apply");
            let qg = Nvfp4Tensor::quantize_rtn(gw.w_gate(), d_ff, d_model).expect("qg");
            let qu = Nvfp4Tensor::quantize_rtn(gw.w_up(), d_ff, d_model).expect("qu");
            let qd = Nvfp4Tensor::quantize_rtn(gw.w_down(), d_model, d_ff).expect("qd");
            let qd_deq = qd.dequantize_f32();
            let only_down_q = SwigluWeights::try_new(
                d_model,
                d_ff,
                gw.w_gate().to_vec(),
                gw.w_up().to_vec(),
                qd_deq.clone(),
            )
            .expect("only_down_q");
            let y_down_only = only_down_q
                .forward_batch_f32(&x_eval, m)
                .expect("y_down_only");
            let w_down_func_sqnr = compute_sqnr_db_f32(&y_ref, &y_down_only);

            let deq = SwigluWeights::try_new(
                d_model,
                d_ff,
                qg.dequantize_f32(),
                qu.dequantize_f32(),
                qd_deq,
            )
            .expect("deq");
            let y = deq.forward_batch_f32(&x_eval, m).expect("y");
            (w_down_func_sqnr, compute_sqnr_db_f32(&y_ref, &y))
        };

        let (wd_id, sqnr_id) =
            eval_strategy(DenseGroupingStrategy::Identity, DyadicBalanceMode::Disabled);
        let (wd_sorted, sqnr_sorted) = eval_strategy(
            DenseGroupingStrategy::ScaleSorted,
            DyadicBalanceMode::WeightColumnOctave { max_octaves: 4 },
        );
        let (wd_latin, sqnr_latin) = eval_strategy(
            DenseGroupingStrategy::LatinStriped,
            DyadicBalanceMode::WeightColumnOctave { max_octaves: 4 },
        );
        let (wd_corr, sqnr_corr) = eval_strategy(
            DenseGroupingStrategy::CorrelatedActivation,
            DyadicBalanceMode::WeightColumnOctave { max_octaves: 4 },
        );

        assert!(
            wd_sorted > wd_id + 4.0 && sqnr_sorted > sqnr_id + 2.5,
            "ScaleSorted+Dyadic (W_down_func {wd_sorted:.2} vs {wd_id:.2} dB, SwiGLU {sqnr_sorted:.2} vs {sqnr_id:.2} dB)"
        );
        assert!(
            wd_corr > wd_id + 4.0 && sqnr_corr > sqnr_id + 2.5,
            "CorrelatedActivation+Dyadic (W_down_func {wd_corr:.2} vs {wd_id:.2} dB, SwiGLU {sqnr_corr:.2} vs {sqnr_id:.2} dB)"
        );
        assert!(
            wd_latin > wd_id + 3.0 && sqnr_latin > sqnr_id + 2.0,
            "LatinStriped+Dyadic (W_down_func {wd_latin:.2} vs {wd_id:.2} dB, SwiGLU {sqnr_latin:.2} vs {sqnr_id:.2} dB)"
        );
    }

    #[test]
    fn regression_hungarian_sinkhorn_fwht_sparse24_rmsnorm_eora_edge_cases() {
        // P0: Hungarian must terminate on extreme finite costs and reject NaN.
        let (perm, cost) =
            hungarian_min_cost_assignment(&[-1e308, 1e308, -1e308, 1e308], 2).expect("finite");
        assert_eq!(perm.len(), 2);
        assert!(cost.is_finite());
        assert!(hungarian_min_cost_assignment(&[f64::NAN], 1).is_err());

        // P1: fwht_blocks_in_place_f64 must not panic on block_size=0 or non-pow2.
        let mut v4 = vec![1.0_f64; 4];
        fwht_blocks_in_place_f64(&mut v4, 0);
        let mut v3 = vec![1.0_f64; 3];
        fwht_blocks_in_place_f64(&mut v3, 3);

        // P1: Sinkhorn must stay finite and doubly stochastic on large costs with small eps.
        let plan = sinkhorn_log_stabilized(&[1e307; 4], 2, 0.01, 10, 1e-6).expect("sinkhorn");
        assert!(
            plan.iter()
                .all(|v| v.is_finite() && (*v - 0.5).abs() < 1e-12)
        );
        assert!(sinkhorn_log_stabilized(&[f64::NAN], 1, 0.1, 5, 1e-6).is_err());

        // P1: Sparse 2:4 OBS must not overflow global_scale on 3e38.
        let w_big = vec![3.0e38_f32; 16];
        let mut h16 = vec![0.0_f64; 16 * 16];
        for i in 0..16 {
            h16[i * 16 + i] = 1.0;
        }
        let s24 =
            quantize_sparse24_nvfp4_obs(&w_big, 1, 16, &h16, Sparse24PruningPolicy::OptimalObs2Of4)
                .expect("sparse24 3e38");
        assert!(s24.global_scale().is_finite());
        let deq = s24.dequantize_f32();
        assert!(deq.iter().all(|v| v.is_finite()));

        // P1: BlockHadamardGauge::rmsnorm_and_rotate_input_f64 rejects eps <= 0.
        let g = BlockHadamardGauge::try_new(4, 4, HadamardSignPattern::Identity).unwrap();
        assert!(g.rmsnorm_and_rotate_input_f64(&[0.0; 4], 1, -1.0).is_err());
        assert!(g.rmsnorm_and_rotate_input_f64(&[0.0; 4], 1, 0.0).is_err());

        // P1 & P2: EoRaFp8Compensator handles short base_w without OOB and preserves 1e-37 residuals.
        let mut h4 = vec![0.0_f64; 16];
        for i in 0..4 {
            h4[i * 4 + i] = 1.0;
        }
        let comp = EoRaFp8Compensator::fit(&[1e-37_f32; 8], &[0.0_f32; 8], 2, 4, &h4, 1)
            .expect("fit 1e-37");
        let short_out = comp.add_to_weights_f32(&[0.0_f32; 1]);
        assert_eq!(short_out.len(), 1);
        let full_out = comp.add_to_weights_f32(&[0.0_f32; 8]);
        assert!(
            full_out.iter().all(|&v| v.is_finite() && v > 0.5e-37),
            "full_out={full_out:?}"
        );
    }
}
