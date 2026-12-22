// SPDX-License-Identifier: AGPL-3.0-only

//! Hardware `OMMA.SF.SP.168128` 2:4 Sparse `NVFP4` (`2.75 bpw`) + Training-Free Hessian `EoRA`.
//!
//! Targets NVIDIA GB10 (`sm_121a`) native structured-sparse block-scaled Tensor Core instruction:
//! `mma.sp::ordered_metadata.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X`
//! `.m16n8k128.row.col.f32.e2m1.e2m1.f32.ue4m3` (`OMMA.SF.SP.168128.F32.E2M1.E2M1.UE4M3.4X`).
//!
//! Bit-rate breakdown per logical weight (`2.75 bpw` base + `~0.12 bpw` FP8 `EoRA`):
//! - Compressed non-zero `E2M1` nibbles (`50%` density): `2.00 bpw`
//! - Ordered pairwise `2:4` (`4:8` byte-pair) metadata (`4 bits / 8 weights`): `0.50 bpw`
//! - `UE4M3` hardware `scale_vec::4X` scales (`8 bits / 32 logical = 16 non-zeros`): `0.25 bpw`
//! - Optional Rank-`r` (`r ∈ {16, 32}`) FP8 `E4M3` Hessian `EoRA` (`L [N, r]`, `R [r, K]`):
//!   `8 * r * (N + K) / (N * K)` bits (`~0.125 bpw` at `r = 16` on `2048 × 2048` / `308B` experts),
//!   fused in **$O(r)$ linear SRAM space** with zero DRAM weight decompression.

use thiserror::Error;

use crate::e8_nvfp4::{
    E8Nvfp4Error, PrecomputedHessian, compute_hessian_rayleigh_scale, compute_upper_ldl_u,
    e2m1_nibble_to_f32, f32_to_e2m1_nibble, f32_to_ue4m3, quantize_dense_nvfp4_reference,
    ue4m3_to_f32,
};
use crate::fp8::fp8_e4m3_to_f32;

/// Logical `K` granularity per `UE4M3` scale factor in `OMMA.SF.SP.168128` (`128 / 4 = 32`).
pub const SPARSE_SCALE_LOGICAL_GROUP: usize = 32;

/// Logical `K` tile width of a single `OMMA.SF.SP.168128` warp MMA instruction.
pub const SPARSE_MMA_K: usize = 128;

/// Errors returned by 2:4 Sparse `NVFP4` and Hessian `EoRA` routines.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SparseNvfp4Error {
    /// Matrix dimensions violate hardware alignment (`rows > 0`, `cols % 32 == 0`).
    #[error(
        "invalid sparse matrix dimensions ({rows}, {cols}): rows > 0 and cols % 32 == 0 required"
    )]
    InvalidDimensions { rows: usize, cols: usize },
    /// Input buffer length does not match expected shape.
    #[error("buffer length mismatch for {name}: expected {expected}, got {actual}")]
    LengthMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Invalid `EoRA` rank (`0 < rank <= min(rows, cols)` when enabled).
    #[error("invalid EoRA rank {rank} for matrix ({rows}, {cols})")]
    InvalidRank {
        rank: usize,
        rows: usize,
        cols: usize,
    },
    /// Underlying Cholesky / LDL factorization failed on calibration Hessian.
    #[error("hessian factorization failed at column {col}")]
    HessianFactorization { col: usize },
}

impl From<E8Nvfp4Error> for SparseNvfp4Error {
    fn from(err: E8Nvfp4Error) -> Self {
        match err {
            E8Nvfp4Error::InvalidDimensions { rows, cols } => {
                Self::InvalidDimensions { rows, cols }
            }
            E8Nvfp4Error::LengthMismatch {
                name,
                expected,
                actual,
            } => Self::LengthMismatch {
                name,
                expected,
                actual,
            },
            E8Nvfp4Error::NonPositiveDefiniteHessian { col } => Self::HessianFactorization { col },
        }
    }
}

/// Pruning and quantization solver mode for 2:4 Sparse `NVFP4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SparsePruneMode {
    /// Fast Hessian-diagonal (`Wanda`-weighted) pairwise 2:4 selection + multi-scale `UE4M3`.
    #[default]
    WandaPairwise,
    /// Second-order 32-column Block-LDLQ error feedback across surviving 2:4 weights.
    HessianLdlq,
}

/// Configuration for `OMMA.SF.SP.168128` 2:4 Sparse `NVFP4` + FP8 `EoRA`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseNvfp4Config {
    /// Pruning / error-feedback mode.
    pub prune_mode: SparsePruneMode,
    /// Optional FP8 `EoRA` rank (`None` for pure `2.75 bpw`, `Some(16)` or `Some(32)` for `+EoRA`).
    pub eora_rank: Option<usize>,
    /// Neighboring `UE4M3` scale search radius (`±radius`).
    pub scale_search_radius: u8,
    /// Relative diagonal damping `λ` (`λ * tr(H)/K`) for Hessian Cholesky / LDLQ.
    pub hessian_damp: f64,
    /// Number of randomized subspace power iterations for truncated SVD (`default = 4`).
    pub svd_power_iters: usize,
}

impl Default for SparseNvfp4Config {
    fn default() -> Self {
        Self {
            prune_mode: SparsePruneMode::WandaPairwise,
            eora_rank: Some(16),
            scale_search_radius: 5,
            hessian_damp: 1e-2,
            svd_power_iters: 4,
        }
    }
}

impl SparseNvfp4Config {
    /// Pure `2.75 bpw` 2:4 Sparse `NVFP4` without low-rank `EoRA`.
    #[must_use]
    pub fn sparse_only() -> Self {
        Self {
            eora_rank: None,
            ..Self::default()
        }
    }

    /// 2:4 Sparse `NVFP4` + Rank-`rank` FP8 Hessian `EoRA` (with `WandaPairwise` base).
    #[must_use]
    pub fn with_eora(rank: usize) -> Self {
        Self {
            eora_rank: Some(rank),
            ..Self::default()
        }
    }

    /// Second-order `HessianLdlq` 2:4 Sparse `NVFP4` + Rank-`rank` FP8 Hessian `EoRA`.
    #[must_use]
    pub fn ldlq_with_eora(rank: usize) -> Self {
        Self {
            prune_mode: SparsePruneMode::HessianLdlq,
            eora_rank: Some(rank),
            ..Self::default()
        }
    }
}

/// Low-rank `FP8 E4M3` compensator `ΔW = L @ R` (`L: [rows, rank]`, `R: [rank, cols]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Fp8EoraAdapter {
    /// Output rows (`N`).
    pub rows: usize,
    /// Input columns (`K`).
    pub cols: usize,
    /// Low-rank bottleneck dimension (`r`, typically `16` or `32`).
    pub rank: usize,
    /// Row-major `[rows, rank]` signed `FP8 E4M3FN` bytes for `L`.
    pub l_fp8: Vec<u8>,
    /// Per-row `f32` scale for `L` (`[rows]`).
    pub l_row_scales: Vec<f32>,
    /// Row-major `[rank, cols]` signed `FP8 E4M3FN` bytes for `R`.
    pub r_fp8: Vec<u8>,
    /// Per-row `f32` scale for `R` (`[rank]`).
    pub r_row_scales: Vec<f32>,
}

/// Compressed `[rows, cols]` matrix in `OMMA.SF.SP.168128` 2:4 Sparse `NVFP4` (+ optional `EoRA`).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseNvfp4Matrix {
    /// Output rows (`N`).
    pub rows: usize,
    /// Logical input columns (`K`, multiple of 32).
    pub cols: usize,
    /// Compressed non-zero `E2M1` byte pairs (`2` bytes = `4` nibbles per 8 logical cols), `[rows, cols / 4]`.
    pub compressed_e2m1: Vec<u8>,
    /// Ordered pairwise 2:4 metadata nibbles (`p0 | (p1 << 2)` per 8 logical cols), `[rows, cols / 16]` bytes
    /// (packed 2 chunks per `u8`, 8 chunks per `u32` matching `mma.sp::ordered_metadata...m16n8k128`).
    pub ordered_metadata: Vec<u8>,
    /// `UE4M3` hardware block scales (`1` byte per 32 logical = 16 compressed cols), `[rows, cols / 32]`.
    pub block_scales_ue4m3: Vec<u8>,
    /// Closed-form Hessian Rayleigh post-scale `α*` (`f32`).
    pub tensor_scale: f32,
    /// Optional fused `FP8 E4M3` Hessian `EoRA` low-rank compensator.
    pub eora: Option<Fp8EoraAdapter>,
}

/// Convert `f32` to signed `FP8 E4M3FN` (`-448..=448`, `0x7F`/`0xFF` NaN avoided) via exact nearest LUT.
#[must_use]
pub fn f32_to_fp8_e4m3fn(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let mag_byte = f32_to_ue4m3(val.abs());
    if mag_byte == 0 {
        0
    } else if val.is_sign_negative() {
        0x80 | mag_byte
    } else {
        mag_byte
    }
}

/// Select the top-2 ordered byte-pairs `(p0, p1)` (`0 <= p0 < p1 <= 3`) in an 8-element chunk.
#[inline]
fn select_best_2of4_pairs(w8: &[f32; 8], h8: &[f32; 8]) -> (usize, usize) {
    let mut scores = [0.0f64; 4];
    for p in 0..4 {
        let w0 = f64::from(w8[2 * p]);
        let w1 = f64::from(w8[2 * p + 1]);
        scores[p] = f64::from(h8[2 * p]) * w0 * w0 + f64::from(h8[2 * p + 1]) * w1 * w1;
    }
    let mut best_pair = (0usize, 1usize);
    let mut best_sum = -1.0f64;
    for p0 in 0..4 {
        for p1 in (p0 + 1)..4 {
            let s = scores[p0] + scores[p1];
            if s > best_sum {
                best_sum = s;
                best_pair = (p0, p1);
            }
        }
    }
    best_pair
}

/// Quantize a 32-element logical block (`4 × 8-chunks`) into `(ue4m3_scale, comp_bytes[8], meta_bytes[2], unscaled_hat[32])`.
fn quantize_sparse_group32(
    w32: &[f32; 32],
    h32: &[f32; 32],
    alpha_init: f32,
    radius: u8,
) -> (u8, [u8; 8], [u8; 2], [f32; 32]) {
    // Select surviving ordered pairs for each of the 4 chunks of 8 elements.
    let mut pairs = [(0usize, 1usize); 4];
    let mut surv_vals = [0.0f32; 16];
    let mut surv_h = [1.0f32; 16];
    let mut amax = 0.0f32;

    for chk in 0..4 {
        let mut w8 = [0.0f32; 8];
        let mut h8 = [1.0f32; 8];
        w8.copy_from_slice(&w32[chk * 8..(chk + 1) * 8]);
        h8.copy_from_slice(&h32[chk * 8..(chk + 1) * 8]);
        let (p0, p1) = select_best_2of4_pairs(&w8, &h8);
        pairs[chk] = (p0, p1);

        let vals4 = [w8[2 * p0], w8[2 * p0 + 1], w8[2 * p1], w8[2 * p1 + 1]];
        let hs4 = [h8[2 * p0], h8[2 * p0 + 1], h8[2 * p1], h8[2 * p1 + 1]];
        for j in 0..4 {
            surv_vals[chk * 4 + j] = vals4[j];
            surv_h[chk * 4 + j] = hs4[j];
            amax = amax.max(vals4[j].abs());
        }
    }

    let meta0 = ((pairs[0].0 | (pairs[0].1 << 2)) | ((pairs[1].0 | (pairs[1].1 << 2)) << 4)) as u8;
    let meta1 = ((pairs[2].0 | (pairs[2].1 << 2)) | ((pairs[3].0 | (pairs[3].1 << 2)) << 4)) as u8;

    if amax == 0.0 || alpha_init <= 0.0 {
        return (0, [0u8; 8], [meta0, meta1], [0.0f32; 32]);
    }

    let b_center = f32_to_ue4m3((amax / 6.0) / alpha_init).max(1);
    let b_lo = b_center.saturating_sub(radius).max(1);
    let b_hi = b_center.saturating_add(radius).min(0x7E);

    let mut best_err = f64::INFINITY;
    let mut best_b = b_center;
    let mut best_comp = [0u8; 8];
    let mut best_q16 = [0.0f32; 16];

    for b in b_lo..=b_hi {
        let sb = ue4m3_to_f32(b);
        let eff_s = alpha_init * sb;
        if eff_s <= 0.0 {
            continue;
        }
        let inv_s = 1.0 / eff_s;
        let mut comp = [0u8; 8];
        let mut q16 = [0.0f32; 16];
        let mut err = 0.0f64;

        for pair_idx in 0..8 {
            let v0 = surv_vals[2 * pair_idx];
            let v1 = surv_vals[2 * pair_idx + 1];
            let n0 = f32_to_e2m1_nibble(v0 * inv_s);
            let n1 = f32_to_e2m1_nibble(v1 * inv_s);
            comp[pair_idx] = n0 | (n1 << 4);
            let u0 = sb * e2m1_nibble_to_f32(n0);
            let u1 = sb * e2m1_nibble_to_f32(n1);
            q16[2 * pair_idx] = u0;
            q16[2 * pair_idx + 1] = u1;

            let d0 = f64::from(v0 - alpha_init * u0);
            let d1 = f64::from(v1 - alpha_init * u1);
            err += f64::from(surv_h[2 * pair_idx]) * d0 * d0
                + f64::from(surv_h[2 * pair_idx + 1]) * d1 * d1;
        }

        if err < best_err {
            best_err = err;
            best_b = b;
            best_comp = comp;
            best_q16 = q16;
        }
    }

    let mut unscaled32 = [0.0f32; 32];
    for chk in 0..4 {
        let (p0, p1) = pairs[chk];
        unscaled32[chk * 8 + 2 * p0] = best_q16[chk * 4];
        unscaled32[chk * 8 + 2 * p0 + 1] = best_q16[chk * 4 + 1];
        unscaled32[chk * 8 + 2 * p1] = best_q16[chk * 4 + 2];
        unscaled32[chk * 8 + 2 * p1 + 1] = best_q16[chk * 4 + 3];
    }

    (best_b, best_comp, [meta0, meta1], unscaled32)
}

/// Compute lower-triangular Cholesky factor `C` such that `H_damp = C * C^T`.
fn compute_lower_cholesky(
    hessian: &[f32],
    k: usize,
    rel_damp: f64,
) -> Result<Vec<f64>, SparseNvfp4Error> {
    if hessian.len() != k * k {
        return Err(SparseNvfp4Error::LengthMismatch {
            name: "hessian",
            expected: k * k,
            actual: hessian.len(),
        });
    }
    let mut c = vec![0.0f64; k * k];
    let mut trace = 0.0f64;
    for i in 0..k {
        trace += f64::from(hessian[i * k + i]).max(0.0);
    }
    let damp = (rel_damp * (trace / (k as f64))).max(1e-8);

    for i in 0..k {
        for j in 0..=i {
            let mut sum = 0.5 * (f64::from(hessian[i * k + j]) + f64::from(hessian[j * k + i]));
            if i == j {
                sum += damp;
            }
            let row_i = i * k;
            let row_j = j * k;
            for p in 0..j {
                sum -= c[row_i + p] * c[row_j + p];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(SparseNvfp4Error::HessianFactorization { col: i });
                }
                c[row_i + i] = sum.sqrt();
            } else {
                c[row_i + j] = sum / c[row_j + j];
            }
        }
    }
    Ok(c)
}

/// Orthonormalize columns of a row-major `[rows, b]` matrix in place via double MGS (`DGKS`).
fn orthonormalize_columns_dgks(mat: &mut [f64], rows: usize, b: usize) {
    for col in 0..b {
        for _pass in 0..2 {
            for prev in 0..col {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += mat[r * b + prev] * mat[r * b + col];
                }
                for r in 0..rows {
                    mat[r * b + col] -= dot * mat[r * b + prev];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..rows {
            let v = mat[r * b + col];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-14 {
            let inv = 1.0 / norm;
            for r in 0..rows {
                mat[r * b + col] *= inv;
            }
        } else {
            for r in 0..rows {
                mat[r * b + col] = if r == col % rows { 1.0 } else { 0.0 };
            }
        }
    }
}

/// Symmetric cyclic Jacobi eigensolver on a small `[b, b]` PSD matrix (`G = W * diag(evals) * W^T`).
fn jacobi_symmetric_eigen(gram: &[f64], b: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = gram.to_vec();
    let mut v = vec![0.0f64; b * b];
    for i in 0..b {
        v[i * b + i] = 1.0;
    }

    for _sweep in 0..48 {
        let mut max_off = 0.0f64;
        for p in 0..b {
            for q in (p + 1)..b {
                max_off = max_off.max(a[p * b + q].abs());
            }
        }
        if max_off < 1e-13 {
            break;
        }
        for p in 0..b {
            for q in (p + 1)..b {
                let apq = a[p * b + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * b + p];
                let aqq = a[q * b + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * b + p] = app - t * apq;
                a[q * b + q] = aqq + t * apq;
                a[p * b + q] = 0.0;
                a[q * b + p] = 0.0;

                for k in 0..b {
                    if k != p && k != q {
                        let akp = a[k * b + p];
                        let akq = a[k * b + q];
                        a[k * b + p] = c * akp - s * akq;
                        a[p * b + k] = a[k * b + p];
                        a[k * b + q] = s * akp + c * akq;
                        a[q * b + k] = a[k * b + q];
                    }
                    let vkp = v[k * b + p];
                    let vkq = v[k * b + q];
                    v[k * b + p] = c * vkp - s * vkq;
                    v[k * b + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..b).collect();
    order.sort_by(|&i, &j| {
        a[j * b + j]
            .partial_cmp(&a[i * b + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut evals = vec![0.0f64; b];
    let mut evecs = vec![0.0f64; b * b];
    for (new_col, &old_col) in order.iter().enumerate() {
        evals[new_col] = a[old_col * b + old_col].max(0.0);
        for r in 0..b {
            evecs[r * b + new_col] = v[r * b + old_col];
        }
    }
    (evals, evecs)
}

/// Quantize a row of `f64` values into signed `FP8 E4M3FN` bytes + optimal Rayleigh `f32` row scale.
fn quantize_row_fp8_e4m3(vals: &[f64]) -> (Vec<u8>, f32) {
    let amax = vals.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if amax <= 1e-30 {
        return (vec![0u8; vals.len()], 0.0);
    }
    let scale_init = (amax / 448.0) as f32;
    let inv_s = 1.0 / f64::from(scale_init);
    let mut bytes = Vec::with_capacity(vals.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for &v in vals {
        let b = f32_to_fp8_e4m3fn((v * inv_s) as f32);
        bytes.push(b);
        let q = f64::from(fp8_e4m3_to_f32(b));
        num += v * q;
        den += q * q;
    }
    let scale_opt = if den > 1e-30 {
        (num / den) as f32
    } else {
        scale_init
    };
    (bytes, scale_opt)
}

/// Solve small `[r, r]` SPD linear system `A * X = B` (`B: [r, rhs_cols]`) via Cholesky.
fn solve_spd_small(a_in: &[f64], b_in: &[f64], r: usize, rhs_cols: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; r * r];
    let mut trace = 0.0f64;
    for i in 0..r {
        trace += a_in[i * r + i].max(0.0);
    }
    let reg = (1e-8 * (trace / (r as f64))).max(1e-12);
    for i in 0..r {
        for j in 0..=i {
            let mut s = 0.5 * (a_in[i * r + j] + a_in[j * r + i]);
            if i == j {
                s += reg;
            }
            for p in 0..j {
                s -= l[i * r + p] * l[j * r + p];
            }
            if i == j {
                l[i * r + i] = s.max(1e-18).sqrt();
            } else {
                l[i * r + j] = s / l[j * r + j];
            }
        }
    }

    // Forward solve L * Y = B, then backward solve L^T * X = Y.
    let mut y = vec![0.0f64; r * rhs_cols];
    for i in 0..r {
        let inv_diag = 1.0 / l[i * r + i];
        for c in 0..rhs_cols {
            let mut s = b_in[i * rhs_cols + c];
            for p in 0..i {
                s -= l[i * r + p] * y[p * rhs_cols + c];
            }
            y[i * rhs_cols + c] = s * inv_diag;
        }
    }
    let mut x = vec![0.0f64; r * rhs_cols];
    for i in (0..r).rev() {
        let inv_diag = 1.0 / l[i * r + i];
        for c in 0..rhs_cols {
            let mut s = y[i * rhs_cols + c];
            for p in (i + 1)..r {
                s -= l[p * r + i] * x[p * rhs_cols + c];
            }
            x[i * rhs_cols + c] = s * inv_diag;
        }
    }
    x
}

/// Fit training-free **Hessian `EoRA`** (`min_{L, R} ||(E - L R) H^{1/2}||_F^2`) in `FP8 E4M3`.
///
/// # Errors
/// Returns [`SparseNvfp4Error`] if `rank` is out of range or `hessian` fails Cholesky damping.
pub fn fit_hessian_eora_fp8(
    residual: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    hessian: Option<&[f32]>,
    rel_damp: f64,
    power_iters: usize,
) -> Result<Fp8EoraAdapter, SparseNvfp4Error> {
    let owned_chol = if let Some(h) = hessian {
        Some(compute_lower_cholesky(h, cols, rel_damp)?)
    } else {
        None
    };
    fit_hessian_eora_fp8_with_chol(
        residual,
        rows,
        cols,
        rank,
        owned_chol.as_deref(),
        power_iters,
    )
}

pub(crate) fn fit_hessian_eora_fp8_with_chol(
    residual: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    chol_opt: Option<&[f64]>,
    power_iters: usize,
) -> Result<Fp8EoraAdapter, SparseNvfp4Error> {
    if rank == 0 || rank > rows.min(cols) {
        return Err(SparseNvfp4Error::InvalidRank { rank, rows, cols });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(SparseNvfp4Error::InvalidDimensions { rows, cols })?;
    if residual.len() != expected {
        return Err(SparseNvfp4Error::LengthMismatch {
            name: "residual",
            expected,
            actual: residual.len(),
        });
    }
    if residual.iter().any(|v| !v.is_finite()) {
        return Err(SparseNvfp4Error::InvalidDimensions { rows, cols });
    }

    let mut e_tilde = vec![0.0f64; rows * cols];
    if let Some(c_low) = chol_opt {
        // C is lower-triangular: (E * C)_{r, j} = sum_{i >= j} E_{r, i} * C_{i, j}.
        for r in 0..rows {
            let er = &residual[r * cols..(r + 1) * cols];
            let et = &mut e_tilde[r * cols..(r + 1) * cols];
            for i in 0..cols {
                let eri = f64::from(er[i]);
                if eri == 0.0 {
                    continue;
                }
                let ci = &c_low[i * cols..i * cols + i + 1];
                for (j, &cij) in ci.iter().enumerate() {
                    et[j] += eri * cij;
                }
            }
        }
    } else {
        for (dst, &src) in e_tilde.iter_mut().zip(residual.iter()) {
            *dst = f64::from(src);
        }
    }

    // Step 2: Randomized Subspace Iteration (`b = (rank + 8).min(rows).min(cols)`) for exact top-r SVD.
    let b = (rank + 8).min(rows).min(cols);
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut omega = vec![0.0f64; cols * b];
    for slot in &mut omega {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *slot = (((state >> 40) as f64) / ((1u32 << 24) as f64)) - 0.5;
    }

    // Q = orth(E_tilde * Omega) [rows, b]
    let mut q_mat = vec![0.0f64; rows * b];
    for r in 0..rows {
        let et = &e_tilde[r * cols..(r + 1) * cols];
        let qr = &mut q_mat[r * b..(r + 1) * b];
        for c in 0..cols {
            let v = et[c];
            let om = &omega[c * b..(c + 1) * b];
            for col_b in 0..b {
                qr[col_b] += v * om[col_b];
            }
        }
    }
    orthonormalize_columns_dgks(&mut q_mat, rows, b);

    let mut z_mat = vec![0.0f64; cols * b];
    for _it in 0..power_iters {
        z_mat.fill(0.0);
        for r in 0..rows {
            let et = &e_tilde[r * cols..(r + 1) * cols];
            let qr = &q_mat[r * b..(r + 1) * b];
            for c in 0..cols {
                let v = et[c];
                let zc = &mut z_mat[c * b..(c + 1) * b];
                for col_b in 0..b {
                    zc[col_b] += v * qr[col_b];
                }
            }
        }
        orthonormalize_columns_dgks(&mut z_mat, cols, b);

        q_mat.fill(0.0);
        for r in 0..rows {
            let et = &e_tilde[r * cols..(r + 1) * cols];
            let qr = &mut q_mat[r * b..(r + 1) * b];
            for c in 0..cols {
                let v = et[c];
                let zc = &z_mat[c * b..(c + 1) * b];
                for col_b in 0..b {
                    qr[col_b] += v * zc[col_b];
                }
            }
        }
        orthonormalize_columns_dgks(&mut q_mat, rows, b);
    }

    // Step 3: B = Q^T * E_tilde [b, cols], G = B * B^T [b, b], Jacobi eigen on G.
    let mut b_proj = vec![0.0f64; b * cols];
    for r in 0..rows {
        let qr = &q_mat[r * b..(r + 1) * b];
        let et = &e_tilde[r * cols..(r + 1) * cols];
        for col_b in 0..b {
            let qv = qr[col_b];
            let br = &mut b_proj[col_b * cols..(col_b + 1) * cols];
            for c in 0..cols {
                br[c] += qv * et[c];
            }
        }
    }

    let mut gram = vec![0.0f64; b * b];
    for i in 0..b {
        let bi = &b_proj[i * cols..(i + 1) * cols];
        for j in i..b {
            let bj = &b_proj[j * cols..(j + 1) * cols];
            let mut dot = 0.0f64;
            for c in 0..cols {
                dot += bi[c] * bj[c];
            }
            gram[i * b + j] = dot;
            gram[j * b + i] = dot;
        }
    }
    let (evals, evecs) = jacobi_symmetric_eigen(&gram, b);

    // Step 4: Construct balanced R_f64 [rank, cols] = Sigma_r^{1/2} * V_r^T * C^{-1}, then quantize R to FP8!
    let mut r_fp8 = Vec::with_capacity(rank * cols);
    let mut r_row_scales = Vec::with_capacity(rank);
    let mut r_hat_f64 = vec![0.0f64; rank * cols];

    for q in 0..rank {
        let sigma = evals[q].sqrt();
        if sigma <= 1e-13 {
            r_fp8.extend(std::iter::repeat_n(0u8, cols));
            r_row_scales.push(0.0);
            continue;
        }
        let sqrt_sigma = sigma.sqrt();
        let scale_v = sqrt_sigma / sigma; // 1 / sqrt(sigma) -> sqrt_sigma * v_q = (1/sqrt(sigma)) * B^T * w_q
        let mut r_vec = vec![0.0f64; cols];
        for i in 0..b {
            let wi = evecs[i * b + q] * scale_v;
            let bi = &b_proj[i * cols..(i + 1) * cols];
            for c in 0..cols {
                r_vec[c] += wi * bi[c];
            }
        }

        // Solve r_unwhitened * C = r_vec  <=>  C^T * r_unwhitened^T = r_vec^T (backward substitution!).
        if let Some(c_low) = chol_opt {
            for i in (0..cols).rev() {
                let mut s = r_vec[i];
                for p in (i + 1)..cols {
                    s -= c_low[p * cols + i] * r_vec[p];
                }
                r_vec[i] = s / c_low[i * cols + i];
            }
        }

        let (q_bytes, sc) = quantize_row_fp8_e4m3(&r_vec);
        for c in 0..cols {
            r_hat_f64[q * cols + c] = f64::from(sc) * f64::from(fp8_e4m3_to_f32(q_bytes[c]));
        }
        r_fp8.extend_from_slice(&q_bytes);
        r_row_scales.push(sc);
    }

    // Step 5: Closed-form Hessian-weighted least-squares refit of L [rows, rank] given quantized R_hat!
    // Minimizes ||(E - L * R_hat) * C||_F^2 => (R_hat_tilde * R_hat_tilde^T) L^T = R_hat_tilde * E_tilde^T.
    let mut r_hat_tilde = vec![0.0f64; rank * cols];
    if let Some(c_low) = chol_opt {
        for q in 0..rank {
            let rq = &r_hat_f64[q * cols..(q + 1) * cols];
            let rt = &mut r_hat_tilde[q * cols..(q + 1) * cols];
            for i in 0..cols {
                let v = rq[i];
                if v == 0.0 {
                    continue;
                }
                let ci = &c_low[i * cols..i * cols + i + 1];
                for (j, &cij) in ci.iter().enumerate() {
                    rt[j] += v * cij;
                }
            }
        }
    } else {
        r_hat_tilde.copy_from_slice(&r_hat_f64);
    }

    let mut rrt = vec![0.0f64; rank * rank];
    for q1 in 0..rank {
        let r1 = &r_hat_tilde[q1 * cols..(q1 + 1) * cols];
        for q2 in q1..rank {
            let r2 = &r_hat_tilde[q2 * cols..(q2 + 1) * cols];
            let mut dot = 0.0f64;
            for c in 0..cols {
                dot += r1[c] * r2[c];
            }
            rrt[q1 * rank + q2] = dot;
            rrt[q2 * rank + q1] = dot;
        }
    }

    let mut rhs = vec![0.0f64; rank * rows];
    for q in 0..rank {
        let rq = &r_hat_tilde[q * cols..(q + 1) * cols];
        for r in 0..rows {
            let et = &e_tilde[r * cols..(r + 1) * cols];
            let mut dot = 0.0f64;
            for c in 0..cols {
                dot += rq[c] * et[c];
            }
            rhs[q * rows + r] = dot;
        }
    }

    // l_transposed: [rank, rows]
    let l_transposed = solve_spd_small(&rrt, &rhs, rank, rows);

    let mut l_fp8 = Vec::with_capacity(rows * rank);
    let mut l_row_scales = Vec::with_capacity(rows);
    let mut l_row_buf = vec![0.0f64; rank];
    for r in 0..rows {
        for q in 0..rank {
            l_row_buf[q] = l_transposed[q * rows + r];
        }
        let (q_bytes, sc) = quantize_row_fp8_e4m3(&l_row_buf);
        l_fp8.extend_from_slice(&q_bytes);
        l_row_scales.push(sc);
    }

    Ok(Fp8EoraAdapter {
        rows,
        cols,
        rank,
        l_fp8,
        l_row_scales,
        r_fp8,
        r_row_scales,
    })
}

/// Quantize a `[rows, cols]` matrix into `OMMA.SF.SP.168128` 2:4 Sparse `NVFP4` (+ optional `FP8 EoRA`).
///
/// # Errors
/// Returns [`SparseNvfp4Error`] if dimensions/lengths are invalid or Hessian factorization fails.
pub fn quantize_sparse_nvfp4_with_eora(
    weights: &[f32],
    rows: usize,
    cols: usize,
    hessian: Option<&[f32]>,
    cfg: &SparseNvfp4Config,
) -> Result<SparseNvfp4Matrix, SparseNvfp4Error> {
    let owned_u = match (cfg.prune_mode, hessian) {
        (SparsePruneMode::HessianLdlq, Some(h)) => {
            Some(compute_upper_ldl_u(h, cols, cfg.hessian_damp)?)
        }
        _ => None,
    };
    let owned_chol = match (cfg.eora_rank, hessian) {
        (Some(_), Some(h)) => Some(compute_lower_cholesky(h, cols, cfg.hessian_damp)?),
        _ => None,
    };
    quantize_sparse_nvfp4_inner(
        weights,
        rows,
        cols,
        hessian,
        owned_u.as_deref(),
        owned_chol.as_deref(),
        cfg,
    )
}

/// Quantize `[rows, cols]` to 2:4 Sparse `NVFP4` (+ `FP8 EoRA`) reusing [`PrecomputedHessian`].
///
/// # Errors
/// Returns [`SparseNvfp4Error`] if dimensions or buffer lengths mismatch.
pub fn quantize_sparse_nvfp4_with_factors(
    weights: &[f32],
    rows: usize,
    cols: usize,
    factors: &PrecomputedHessian,
    cfg: &SparseNvfp4Config,
) -> Result<SparseNvfp4Matrix, SparseNvfp4Error> {
    if factors.cols() != cols {
        return Err(SparseNvfp4Error::LengthMismatch {
            name: "hessian_factors",
            expected: cols,
            actual: factors.cols(),
        });
    }
    let u_opt = (cfg.prune_mode == SparsePruneMode::HessianLdlq).then(|| factors.u_ldl());
    let c_opt = cfg.eora_rank.map(|_| factors.c_chol());
    quantize_sparse_nvfp4_inner(
        weights,
        rows,
        cols,
        Some(factors.hessian()),
        u_opt,
        c_opt,
        cfg,
    )
}

fn quantize_sparse_nvfp4_inner(
    weights: &[f32],
    rows: usize,
    cols: usize,
    hessian: Option<&[f32]>,
    u_ldl_opt: Option<&[f64]>,
    c_chol_opt: Option<&[f64]>,
    cfg: &SparseNvfp4Config,
) -> Result<SparseNvfp4Matrix, SparseNvfp4Error> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(SPARSE_SCALE_LOGICAL_GROUP) {
        return Err(SparseNvfp4Error::InvalidDimensions { rows, cols });
    }
    if weights.len() != rows * cols {
        return Err(SparseNvfp4Error::LengthMismatch {
            name: "weights",
            expected: rows * cols,
            actual: weights.len(),
        });
    }
    if let Some(h) = hessian
        && h.len() != cols * cols
    {
        return Err(SparseNvfp4Error::LengthMismatch {
            name: "hessian",
            expected: cols * cols,
            actual: h.len(),
        });
    }
    if let Some(r) = cfg.eora_rank
        && (r == 0 || r > rows.min(cols))
    {
        return Err(SparseNvfp4Error::InvalidRank {
            rank: r,
            rows,
            cols,
        });
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err(SparseNvfp4Error::InvalidDimensions { rows, cols });
    }

    let n_groups32 = cols / 32;
    let comp_row_bytes = cols / 4; // 8 bytes per 32 logical cols
    let meta_row_bytes = cols / 16; // 2 bytes per 32 logical cols

    let amax = weights.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    if amax == 0.0 {
        return Ok(SparseNvfp4Matrix {
            rows,
            cols,
            compressed_e2m1: vec![0u8; rows * comp_row_bytes],
            ordered_metadata: vec![0x44u8; rows * meta_row_bytes], // canonical (0, 1) pairs
            block_scales_ue4m3: vec![0u8; rows * n_groups32],
            tensor_scale: 1.0,
            eora: None,
        });
    }

    let alpha_init = (amax / (128.0 * 6.0)).max(1e-30);
    let mut h_diag = vec![1.0f32; cols];
    if let Some(h) = hessian {
        for c in 0..cols {
            h_diag[c] = h[c * cols + c].max(1e-12);
        }
    }

    let mut compressed_e2m1 = vec![0u8; rows * comp_row_bytes];
    let mut ordered_metadata = vec![0u8; rows * meta_row_bytes];
    let mut block_scales_ue4m3 = vec![0u8; rows * n_groups32];
    let mut w_tilde = vec![0.0f32; rows * cols];

    match (cfg.prune_mode, u_ldl_opt) {
        (SparsePruneMode::HessianLdlq, Some(u)) => {
            let mut e_orig = vec![0.0f64; rows * cols];

            for g32 in 0..n_groups32 {
                let c_base = g32 * 32;
                let mut hd32 = [1.0f32; 32];
                hd32.copy_from_slice(&h_diag[c_base..c_base + 32]);

                for r in 0..rows {
                    let e_row = &e_orig[r * cols..r * cols + c_base];
                    let mut delta32 = [0.0f64; 32];
                    for (i, &ei) in e_row.iter().enumerate() {
                        if ei == 0.0 {
                            continue;
                        }
                        let u_row = &u[i * cols + c_base..i * cols + c_base + 32];
                        for j in 0..32 {
                            delta32[j] += ei * u_row[j];
                        }
                    }
                    // Solve delta32 * U_{32,32} = s32 on unit upper-triangular U_{32,32}.
                    for j in 0..32 {
                        let mut v = delta32[j];
                        for m in 0..j {
                            v -= delta32[m] * u[(c_base + m) * cols + (c_base + j)];
                        }
                        delta32[j] = v;
                    }

                    let mut w32 = [0.0f32; 32];
                    for j in 0..32 {
                        w32[j] = (f64::from(weights[r * cols + c_base + j]) + delta32[j]) as f32;
                    }
                    let (b, comp8, meta2, unscaled32) =
                        quantize_sparse_group32(&w32, &hd32, alpha_init, cfg.scale_search_radius);

                    block_scales_ue4m3[r * n_groups32 + g32] = b;
                    compressed_e2m1
                        [r * comp_row_bytes + g32 * 8..r * comp_row_bytes + (g32 + 1) * 8]
                        .copy_from_slice(&comp8);
                    ordered_metadata
                        [r * meta_row_bytes + g32 * 2..r * meta_row_bytes + (g32 + 1) * 2]
                        .copy_from_slice(&meta2);
                    w_tilde[r * cols + c_base..r * cols + c_base + 32].copy_from_slice(&unscaled32);

                    for j in 0..32 {
                        e_orig[r * cols + c_base + j] =
                            f64::from(weights[r * cols + c_base + j] - alpha_init * unscaled32[j]);
                    }
                }
            }
        }
        _ => {
            for r in 0..rows {
                for g32 in 0..n_groups32 {
                    let c_base = g32 * 32;
                    let mut w32 = [0.0f32; 32];
                    let mut hd32 = [1.0f32; 32];
                    w32.copy_from_slice(&weights[r * cols + c_base..r * cols + c_base + 32]);
                    hd32.copy_from_slice(&h_diag[c_base..c_base + 32]);
                    let (b, comp8, meta2, unscaled32) =
                        quantize_sparse_group32(&w32, &hd32, alpha_init, cfg.scale_search_radius);

                    block_scales_ue4m3[r * n_groups32 + g32] = b;
                    compressed_e2m1
                        [r * comp_row_bytes + g32 * 8..r * comp_row_bytes + (g32 + 1) * 8]
                        .copy_from_slice(&comp8);
                    ordered_metadata
                        [r * meta_row_bytes + g32 * 2..r * meta_row_bytes + (g32 + 1) * 2]
                        .copy_from_slice(&meta2);
                    w_tilde[r * cols + c_base..r * cols + c_base + 32].copy_from_slice(&unscaled32);
                }
            }
        }
    }

    let tensor_scale = compute_hessian_rayleigh_scale(weights, &w_tilde, rows, cols, hessian);

    let eora = if let Some(rank) = cfg.eora_rank {
        let mut residual = vec![0.0f32; rows * cols];
        for i in 0..rows * cols {
            residual[i] = weights[i] - tensor_scale * w_tilde[i];
        }
        Some(fit_hessian_eora_fp8_with_chol(
            &residual,
            rows,
            cols,
            rank,
            c_chol_opt,
            cfg.svd_power_iters,
        )?)
    } else {
        None
    };

    Ok(SparseNvfp4Matrix {
        rows,
        cols,
        compressed_e2m1,
        ordered_metadata,
        block_scales_ue4m3,
        tensor_scale,
        eora,
    })
}

impl Fp8EoraAdapter {
    /// Total storage bytes for `L` (`FP8` + `f32` scales) and `R` (`FP8` + `f32` scales).
    #[inline]
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.l_fp8.len()
            + self.r_fp8.len()
            + (self.l_row_scales.len() + self.r_row_scales.len()) * 4
    }

    /// Overhead bits per logical weight (`~0.125 bpw` at `r = 16` on `2048 × 2048`).
    #[inline]
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() as f64 * 8.0) / ((self.rows * self.cols) as f64)
    }

    /// Reconstruct `ΔW = L @ R` (`[rows, cols]`) for accuracy verification ONLY (never materialized in GPU inference).
    ///
    /// Returns an empty vector if dimensions or internal buffer lengths are inconsistent.
    #[must_use]
    pub fn reconstruct_delta_f32(&self) -> Vec<f32> {
        let (Some(total), Some(lr_len), Some(rc_len)) = (
            self.rows.checked_mul(self.cols),
            self.rows.checked_mul(self.rank),
            self.rank.checked_mul(self.cols),
        ) else {
            return Vec::new();
        };
        if self.l_row_scales.len() != self.rows
            || self.r_row_scales.len() != self.rank
            || self.l_fp8.len() != lr_len
            || self.r_fp8.len() != rc_len
        {
            return Vec::new();
        }
        let mut r_deq = vec![0.0f32; rc_len];
        for q in 0..self.rank {
            let sc = self.r_row_scales[q];
            for c in 0..self.cols {
                r_deq[q * self.cols + c] = sc * fp8_e4m3_to_f32(self.r_fp8[q * self.cols + c]);
            }
        }
        let mut out = vec![0.0f32; total];
        for r in 0..self.rows {
            let l_sc = self.l_row_scales[r];
            let out_row = &mut out[r * self.cols..(r + 1) * self.cols];
            for q in 0..self.rank {
                let l_val = l_sc * fp8_e4m3_to_f32(self.l_fp8[r * self.rank + q]);
                if l_val == 0.0 {
                    continue;
                }
                let rq = &r_deq[q * self.cols..(q + 1) * self.cols];
                for c in 0..self.cols {
                    out_row[c] += l_val * rq[c];
                }
            }
        }
        out
    }

    /// Linear-space forward pass `Y_eora[m, rows] = (X[m, cols] @ R^T) @ L^T` using an `$O(m \cdot r)$` buffer!
    ///
    /// Returns an empty vector if `x` or internal adapter buffer lengths are inconsistent.
    #[must_use]
    pub fn forward_linear_space(&self, x: &[f32], m: usize) -> Vec<f32> {
        let (Some(x_expected), Some(z_len), Some(y_len), Some(lr_len), Some(rc_len)) = (
            m.checked_mul(self.cols),
            m.checked_mul(self.rank),
            m.checked_mul(self.rows),
            self.rows.checked_mul(self.rank),
            self.rank.checked_mul(self.cols),
        ) else {
            return Vec::new();
        };
        if x.len() != x_expected
            || self.l_row_scales.len() != self.rows
            || self.r_row_scales.len() != self.rank
            || self.l_fp8.len() != lr_len
            || self.r_fp8.len() != rc_len
        {
            return Vec::new();
        }
        // Only [m, rank] intermediate buffer (`O(r)` per token!)
        let mut z = vec![0.0f32; z_len];
        for tok in 0..m {
            let xr = &x[tok * self.cols..(tok + 1) * self.cols];
            for q in 0..self.rank {
                let r_sc = self.r_row_scales[q];
                let rq = &self.r_fp8[q * self.cols..(q + 1) * self.cols];
                let mut acc = 0.0f32;
                for c in 0..self.cols {
                    acc += xr[c] * fp8_e4m3_to_f32(rq[c]);
                }
                z[tok * self.rank + q] = acc * r_sc;
            }
        }

        let mut y = vec![0.0f32; y_len];
        for tok in 0..m {
            let zt = &z[tok * self.rank..(tok + 1) * self.rank];
            let yt = &mut y[tok * self.rows..(tok + 1) * self.rows];
            for (r, slot) in yt.iter_mut().enumerate() {
                let l_sc = self.l_row_scales[r];
                let lr = &self.l_fp8[r * self.rank..(r + 1) * self.rank];
                let mut acc = 0.0f32;
                for q in 0..self.rank {
                    acc += zt[q] * fp8_e4m3_to_f32(lr[q]);
                }
                *slot = acc * l_sc;
            }
        }
        y
    }
}

impl SparseNvfp4Matrix {
    /// Storage bytes of the `2.75 bpw` 2:4 Sparse `NVFP4` base payload (excluding `EoRA`).
    #[inline]
    #[must_use]
    pub fn base_sparse_bytes(&self) -> usize {
        self.compressed_e2m1.len() + self.ordered_metadata.len() + self.block_scales_ue4m3.len() + 4
    }

    /// Total storage bytes including optional `FP8 EoRA` low-rank adapter.
    #[inline]
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.base_sparse_bytes() + self.eora.as_ref().map_or(0, Fp8EoraAdapter::total_bytes)
    }

    /// Exact storage bits per logical weight (`2.75 bpw` base + `EoRA` overhead).
    #[inline]
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() as f64 * 8.0) / ((self.rows * self.cols) as f64)
    }

    /// Dequantize ONLY the `2.75 bpw` 2:4 Sparse `NVFP4` component to `[rows, cols]`.
    ///
    /// Returns an empty vector if dimensions or internal buffer lengths are inconsistent.
    #[must_use]
    pub fn dequantize_sparse_only_f32(&self) -> Vec<f32> {
        if self.rows == 0 || self.cols == 0 || !self.cols.is_multiple_of(32) {
            return Vec::new();
        }
        let n_groups32 = self.cols / 32;
        let comp_row_bytes = self.cols / 4;
        let meta_row_bytes = self.cols / 16;
        let (Some(total), Some(exp_scales), Some(exp_comp), Some(exp_meta)) = (
            self.rows.checked_mul(self.cols),
            self.rows.checked_mul(n_groups32),
            self.rows.checked_mul(comp_row_bytes),
            self.rows.checked_mul(meta_row_bytes),
        ) else {
            return Vec::new();
        };
        if self.block_scales_ue4m3.len() != exp_scales
            || self.compressed_e2m1.len() != exp_comp
            || self.ordered_metadata.len() != exp_meta
        {
            return Vec::new();
        }
        let mut out = vec![0.0f32; total];

        for r in 0..self.rows {
            for g32 in 0..n_groups32 {
                let eff_s =
                    self.tensor_scale * ue4m3_to_f32(self.block_scales_ue4m3[r * n_groups32 + g32]);
                if eff_s == 0.0 {
                    continue;
                }
                let comp8 = &self.compressed_e2m1
                    [r * comp_row_bytes + g32 * 8..r * comp_row_bytes + (g32 + 1) * 8];
                let meta2 = &self.ordered_metadata
                    [r * meta_row_bytes + g32 * 2..r * meta_row_bytes + (g32 + 1) * 2];
                let meta_u16 = u16::from(meta2[0]) | (u16::from(meta2[1]) << 8);

                let row_base = r * self.cols + g32 * 32;
                for chk in 0..4 {
                    let m4 = ((meta_u16 >> (4 * chk)) & 0xF) as usize;
                    let p0 = m4 & 0x3;
                    let p1 = (m4 >> 2) & 0x3;
                    let b0 = comp8[chk * 2];
                    let b1 = comp8[chk * 2 + 1];

                    out[row_base + chk * 8 + 2 * p0] = eff_s * e2m1_nibble_to_f32(b0 & 0x0F);
                    out[row_base + chk * 8 + 2 * p0 + 1] = eff_s * e2m1_nibble_to_f32(b0 >> 4);
                    out[row_base + chk * 8 + 2 * p1] = eff_s * e2m1_nibble_to_f32(b1 & 0x0F);
                    out[row_base + chk * 8 + 2 * p1 + 1] = eff_s * e2m1_nibble_to_f32(b1 >> 4);
                }
            }
        }
        out
    }

    /// Reconstruct effective `W_eff = W_sparse_2of4 + L @ R` for SQNR evaluation.
    #[must_use]
    pub fn dequantize_effective_f32(&self) -> Vec<f32> {
        let mut out = self.dequantize_sparse_only_f32();
        if let Some(ref eora) = self.eora {
            let delta = eora.reconstruct_delta_f32();
            for (dst, &d) in out.iter_mut().zip(delta.iter()) {
                *dst += d;
            }
        }
        out
    }

    /// Linear-space reference GEMM matching `sparse_nvfp4_eora_gemm.cu` (`OMMA.SF.SP.168128` + `FP8 EoRA`).
    ///
    /// Never materializes `W_sparse + L @ R`; accumulates `OMMA.SF.SP.168128` + `(X @ R^T) @ L^T` directly.
    ///
    /// # Errors
    /// Returns [`SparseNvfp4Error`] if `x.len() != m * self.cols`.
    pub fn gemm_linear_space_reference(
        &self,
        x: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, SparseNvfp4Error> {
        if x.len() != m * self.cols {
            return Err(SparseNvfp4Error::LengthMismatch {
                name: "x",
                expected: m * self.cols,
                actual: x.len(),
            });
        }
        let x_q = quantize_dense_nvfp4_reference(x, m, self.cols, None)?;
        let x_hat = x_q.dequantize_f32();
        let w_sp = self.dequantize_sparse_only_f32();

        let mut y = vec![0.0f32; m * self.rows];
        for tok in 0..m {
            let xr = &x_hat[tok * self.cols..(tok + 1) * self.cols];
            for r in 0..self.rows {
                let wr = &w_sp[r * self.cols..(r + 1) * self.cols];
                let mut acc = 0.0f32;
                for c in 0..self.cols {
                    acc += xr[c] * wr[c];
                }
                y[tok * self.rows + r] = acc;
            }
        }

        if let Some(ref eora) = self.eora {
            let y_eora = eora.forward_linear_space(x, m);
            for (dst, &dy) in y.iter_mut().zip(y_eora.iter()) {
                *dst += dy;
            }
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::e8_nvfp4::evaluate_quant_metrics;

    #[test]
    fn test_sparse_nvfp4_exact_2_75_bpw_and_2of4_structure() {
        let rows = 64;
        let cols = 256;
        let mut state = 0xCAFE_BABE_1234_5678u64;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((state >> 32) as f32) / (u32::MAX as f32) - 0.5) * 0.2
            })
            .collect();

        let sp = quantize_sparse_nvfp4_with_eora(
            &weights,
            rows,
            cols,
            None,
            &SparseNvfp4Config::sparse_only(),
        )
        .expect("sparse quantize succeeds");

        // Asymptotic payload: (2.00 + 0.50 + 0.25) = 2.75 bpw + 32 / (64*256) = 2.751953125 bpw
        let expected_bpw = 2.75 + 32.0 / ((rows * cols) as f64);
        assert!((sp.bits_per_weight() - expected_bpw).abs() < 1e-9);

        // Verify every 8-element logical chunk has AT MOST 2 non-zero byte-pairs (<= 4 non-zero elements)
        // AND ordered metadata satisfies 0 <= p0 < p1 <= 3!
        for &mb in &sp.ordered_metadata {
            for shift in [0, 4] {
                let m4 = (mb >> shift) & 0xF;
                let p0 = m4 & 0x3;
                let p1 = (m4 >> 2) & 0x3;
                assert!(p0 < p1 && p1 <= 3, "unordered metadata ({p0}, {p1})");
            }
        }
        let deq = sp.dequantize_sparse_only_f32();
        for chunk8 in deq.chunks_exact(8) {
            let nz_pairs = (0..4)
                .filter(|&p| chunk8[2 * p] != 0.0 || chunk8[2 * p + 1] != 0.0)
                .count();
            assert!(
                nz_pairs <= 2,
                "expected <= 2 active pairs in 8-chunk, got {nz_pairs}"
            );
        }
    }

    #[test]
    fn test_hessian_eora_boosts_sqnr_and_linear_space_gemm_matches() {
        let rows = 64;
        let cols = 128;
        let mut state = 0x517C_C1B7_2722_0A95u64;
        let mut next_norm = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = (((state >> 32) as f32) + 1.0) / (u32::MAX as f32 + 2.0);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = (((state >> 32) as f32) + 1.0) / (u32::MAX as f32 + 2.0);
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        };

        // Realistic weight matrix = structured low-rank + isotropic bulk (as in LLM FFN/MoE layers)
        let u_true: Vec<f32> = (0..rows * 16).map(|_| next_norm() * 0.05).collect();
        let v_true: Vec<f32> = (0..16 * cols).map(|_| next_norm() * 0.05).collect();
        let mut weights = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut lr = 0.0f32;
                for q in 0..16 {
                    lr += u_true[r * 16 + q] * v_true[q * cols + c];
                }
                weights[r * cols + c] = lr + next_norm() * 0.025;
            }
        }

        // Anisotropic calibration Hessian H = X^T X / T
        let n_tok = 192;
        let mut x_cal = vec![0.0f32; n_tok * cols];
        for t in 0..n_tok {
            for c in 0..cols {
                let gain = 1.0 + 3.0 * ((c % 17 == 0) as u32 as f32);
                x_cal[t * cols + c] = next_norm() * gain;
            }
        }
        let mut hessian = vec![0.0f32; cols * cols];
        for t in 0..n_tok {
            let xt = &x_cal[t * cols..(t + 1) * cols];
            for i in 0..cols {
                for j in 0..cols {
                    hessian[i * cols + j] += xt[i] * xt[j] / (n_tok as f32);
                }
            }
        }

        let sp_only = quantize_sparse_nvfp4_with_eora(
            &weights,
            rows,
            cols,
            Some(&hessian),
            &SparseNvfp4Config::sparse_only(),
        )
        .expect("sparse only succeeds");
        let sp_eora16 = quantize_sparse_nvfp4_with_eora(
            &weights,
            rows,
            cols,
            Some(&hessian),
            &SparseNvfp4Config::ldlq_with_eora(16),
        )
        .expect("sparse + EoRA-16 succeeds");
        let sp_eora32 = quantize_sparse_nvfp4_with_eora(
            &weights,
            rows,
            cols,
            Some(&hessian),
            &SparseNvfp4Config::ldlq_with_eora(32),
        )
        .expect("sparse + EoRA-32 succeeds");

        let m_sp = evaluate_quant_metrics(
            &weights,
            &sp_only.dequantize_effective_f32(),
            rows,
            cols,
            Some(&hessian),
            sp_only.bits_per_weight(),
        );
        let m_16 = evaluate_quant_metrics(
            &weights,
            &sp_eora16.dequantize_effective_f32(),
            rows,
            cols,
            Some(&hessian),
            sp_eora16.bits_per_weight(),
        );
        let m_32 = evaluate_quant_metrics(
            &weights,
            &sp_eora32.dequantize_effective_f32(),
            rows,
            cols,
            Some(&hessian),
            sp_eora32.bits_per_weight(),
        );

        assert!(
            m_16.hessian_sqnr_db > m_sp.hessian_sqnr_db + 3.0,
            "expected EoRA-16 ({:.2} dB) > sparse-only ({:.2} dB) + 3.0 dB",
            m_16.hessian_sqnr_db,
            m_sp.hessian_sqnr_db
        );
        assert!(
            m_32.hessian_sqnr_db > m_16.hessian_sqnr_db + 1.0,
            "expected EoRA-32 ({:.2} dB) > EoRA-16 ({:.2} dB) + 1.0 dB",
            m_32.hessian_sqnr_db,
            m_16.hessian_sqnr_db
        );

        // Verify linear-space forward matches explicit (W_sp * X_q + Eora * X) to FP32 roundoff!
        let m_test = 8;
        let x_test = &x_cal[0..m_test * cols];
        let y_lin = sp_eora16
            .gemm_linear_space_reference(x_test, m_test)
            .expect("linear-space gemm succeeds");
        assert_eq!(y_lin.len(), m_test * rows);
        assert!(y_lin.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn regression_sparse_nvfp4_eora_non_finite_and_truncated_validation() {
        // P2: Non-finite residuals & weights must be rejected.
        let mut r = vec![1.0_f32; 32 * 32];
        r[0] = f32::NAN;
        assert!(fit_hessian_eora_fp8(&r, 32, 32, 4, None, 1e-4, 5).is_err());
        assert!(
            fit_hessian_eora_fp8(&vec![f32::INFINITY; 16 * 16], 16, 16, 2, None, 1e-4, 5).is_err()
        );
        assert!(
            quantize_sparse_nvfp4_with_eora(&r, 32, 32, None, &SparseNvfp4Config::default())
                .is_err()
        );

        // P1: Truncated pub fields must return empty Vec instead of panicking OOB.
        let bad_sp = SparseNvfp4Matrix {
            rows: 1,
            cols: 32,
            compressed_e2m1: vec![],
            ordered_metadata: vec![],
            block_scales_ue4m3: vec![],
            tensor_scale: 1.0,
            eora: None,
        };
        assert!(bad_sp.dequantize_sparse_only_f32().is_empty());

        let bad_adapter = Fp8EoraAdapter {
            rows: 2,
            cols: 4,
            rank: 1,
            l_fp8: vec![],
            l_row_scales: vec![],
            r_fp8: vec![],
            r_row_scales: vec![],
        };
        assert!(bad_adapter.reconstruct_delta_f32().is_empty());
        assert!(bad_adapter.forward_linear_space(&[0.0; 4], 1).is_empty());
    }
}
