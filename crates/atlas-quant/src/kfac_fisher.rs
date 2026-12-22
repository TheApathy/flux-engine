// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #1: Second-Order Information Geometry — K-FAC Fisher Preconditioning.
//!
//! Models layer curvature as `F ≈ G_out ⊗ H_in` with input covariance
//! `H_in = (1/M) X^T X + λ_in I ∈ R^{K×K}` and output Fisher sensitivity
//! `G_out = diag(g_1, ..., g_N)`. Provides cross-row weighted MSE evaluation,
//! block-row sensitivity weights for codebook fitting, and K-FAC optimal scale
//! estimation.

use thiserror::Error;

use crate::linalg::{checked_mat_len, matmul_f64, validate_sym_psd};

/// Errors raised by K-FAC Fisher operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum KfacError {
    /// Matrix or vector dimensions are zero or mismatched.
    #[error("invalid K-FAC dimensions for {context}: {detail}")]
    InvalidDimensions {
        /// Context string.
        context: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Non-finite or negative regularization / Fisher entry.
    #[error("invalid K-FAC scalar parameter `{name}`")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
    },
    /// Underlying linear algebra / PSD check failure.
    #[error("K-FAC linear algebra error: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Kronecker-factored Fisher curvature `(G_out, H_in)` for an `[N, K]` linear layer.
#[derive(Debug, Clone, PartialEq)]
pub struct KfacFactors {
    rows: usize,
    cols: usize,
    /// Input second-moment matrix `[K, K]` (damped SPD).
    h_in: Vec<f64>,
    /// Output diagonal Fisher sensitivities `[N]` (`g_i >= 0`).
    g_out: Vec<f64>,
    /// Diagonal damping applied to `H_in`.
    damping: f64,
}

impl KfacFactors {
    /// Validate and construct [`KfacFactors`] from precomputed `(h_in, g_out)`.
    ///
    /// # Errors
    /// Returns [`KfacError`] if dimensions mismatch or entries are non-finite / negative.
    pub fn try_new(
        rows: usize,
        cols: usize,
        mut h_in: Vec<f64>,
        g_out: Vec<f64>,
        damping: f64,
    ) -> Result<Self, KfacError> {
        if rows == 0 || cols == 0 {
            return Err(KfacError::InvalidDimensions {
                context: "KfacFactors::try_new",
                detail: format!("rows={rows}, cols={cols} must be > 0"),
            });
        }
        let _ = checked_mat_len(rows, cols, "KfacFactors::try_new")?;
        let kk = checked_mat_len(cols, cols, "h_in")?;
        if h_in.len() != kk {
            return Err(KfacError::InvalidDimensions {
                context: "h_in",
                detail: format!("expected {kk}, got {}", h_in.len()),
            });
        }
        if g_out.len() != rows {
            return Err(KfacError::InvalidDimensions {
                context: "g_out",
                detail: format!("expected {rows}, got {}", g_out.len()),
            });
        }
        if !damping.is_finite() || damping < 0.0 {
            return Err(KfacError::InvalidParameter { name: "damping" });
        }
        validate_sym_psd(&h_in, cols, "h_in")?;
        if g_out.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(KfacError::InvalidParameter { name: "g_out" });
        }
        for i in 0..cols {
            h_in[i * cols + i] += damping;
            if !h_in[i * cols + i].is_finite() {
                return Err(KfacError::InvalidParameter { name: "damping" });
            }
        }
        Ok(Self {
            rows,
            cols,
            h_in,
            g_out,
            damping,
        })
    }

    /// Estimate `H_in = (1/M) X^T X + damping * I` and `G_out[i] = (1/M) sum_m dY[m,i]^2`.
    ///
    /// - `x`: `[num_samples, cols]` row-major calibration inputs.
    /// - `dy`: `[num_samples, rows]` row-major output loss gradients.
    ///
    /// # Errors
    /// Returns [`KfacError`] on empty samples or mismatched lengths.
    pub fn from_activations_and_grads(
        x: &[f64],
        dy: &[f64],
        num_samples: usize,
        rows: usize,
        cols: usize,
        damping: f64,
    ) -> Result<Self, KfacError> {
        let mc = checked_mat_len(num_samples, cols, "x")?;
        let mr = checked_mat_len(num_samples, rows, "dy")?;
        if num_samples == 0 || rows == 0 || cols == 0 {
            return Err(KfacError::InvalidDimensions {
                context: "from_activations_and_grads",
                detail: format!("samples={num_samples}, rows={rows}, cols={cols}"),
            });
        }
        if x.len() != mc || dy.len() != mr {
            return Err(KfacError::InvalidDimensions {
                context: "from_activations_and_grads",
                detail: format!("x.len={}, dy.len={}", x.len(), dy.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(KfacError::InvalidParameter { name: "x" });
        }
        if dy.iter().any(|v| !v.is_finite()) {
            return Err(KfacError::InvalidParameter { name: "dy" });
        }
        let inv_m = 1.0 / (num_samples as f64);
        let mut h_in = vec![0.0_f64; cols * cols];
        for s in 0..num_samples {
            let xr = &x[s * cols..(s + 1) * cols];
            for i in 0..cols {
                let xi = xr[i] * inv_m;
                for j in 0..cols {
                    h_in[i * cols + j] += xi * xr[j];
                }
            }
        }
        let mut g_out = vec![0.0_f64; rows];
        for s in 0..num_samples {
            let dyr = &dy[s * rows..(s + 1) * rows];
            for (dst, &g) in g_out.iter_mut().zip(dyr.iter()) {
                *dst += g * g * inv_m;
            }
        }
        Self::try_new(rows, cols, h_in, g_out, damping)
    }

    /// Output row count `N`.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Input column count `K`.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Borrow input curvature `H_in` (`[K, K]`).
    #[must_use]
    pub fn h_in(&self) -> &[f64] {
        &self.h_in
    }

    /// Borrow diagonal output Fisher `G_out` (`[N]`).
    #[must_use]
    pub fn g_out(&self) -> &[f64] {
        &self.g_out
    }

    /// Applied diagonal damping.
    #[must_use]
    pub const fn damping(&self) -> f64 {
        self.damping
    }

    /// Total K-FAC Fisher trace curvature `tr(G_out) * tr(H_in)`.
    #[must_use]
    pub fn fisher_curvature(&self) -> f64 {
        let tr_g: f64 = self.g_out.iter().sum();
        let mut tr_h = 0.0_f64;
        for i in 0..self.cols {
            tr_h += self.h_in[i * self.cols + i];
        }
        tr_g * tr_h
    }

    /// Average `G_out` sensitivity per `block_rows`-row tile for weighted codebook fitting.
    ///
    /// # Errors
    /// Returns [`KfacError::InvalidDimensions`] if `block_rows == 0`.
    pub fn block_row_weights(&self, block_rows: usize) -> Result<Vec<f64>, KfacError> {
        if block_rows == 0 {
            return Err(KfacError::InvalidDimensions {
                context: "block_row_weights",
                detail: "block_rows must be > 0".to_string(),
            });
        }
        let n_blocks = self.rows.div_ceil(block_rows);
        let mut weights = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let start = b * block_rows;
            let end = (start + block_rows).min(self.rows);
            let sum: f64 = self.g_out[start..end].iter().sum();
            weights.push(sum / ((end - start) as f64));
        }
        Ok(weights)
    }

    /// Compute full K-FAC weighted error `tr(G_out (W_hat - W) H_in (W_hat - W)^T)`.
    ///
    /// # Errors
    /// Returns [`KfacError::InvalidDimensions`] if `w` or `w_hat` length != `rows * cols`.
    pub fn weighted_mse(&self, w: &[f64], w_hat: &[f64]) -> Result<f64, KfacError> {
        self.check_mat(w, "w")?;
        self.check_mat(w_hat, "w_hat")?;
        let diff: Vec<f64> = w_hat.iter().zip(w.iter()).map(|(&a, &b)| a - b).collect();
        let eh = matmul_f64(&diff, &self.h_in, self.rows, self.cols, self.cols);
        let mut acc = 0.0_f64;
        for r in 0..self.rows {
            let g = self.g_out[r];
            if g == 0.0 {
                continue;
            }
            let e_row = &diff[r * self.cols..(r + 1) * self.cols];
            let eh_row = &eh[r * self.cols..(r + 1) * self.cols];
            let row_quad: f64 = e_row.iter().zip(eh_row.iter()).map(|(&e, &v)| e * v).sum();
            acc += g * row_quad;
        }
        Ok(acc)
    }

    /// Compute input-only `H_in` weighted error `tr((W_hat - W) H_in (W_hat - W)^T)` (uniform `G_out = I`).
    ///
    /// # Errors
    /// Returns [`KfacError::InvalidDimensions`] if `w` or `w_hat` length != `rows * cols`.
    pub fn input_only_mse(&self, w: &[f64], w_hat: &[f64]) -> Result<f64, KfacError> {
        self.check_mat(w, "w")?;
        self.check_mat(w_hat, "w_hat")?;
        let diff: Vec<f64> = w_hat.iter().zip(w.iter()).map(|(&a, &b)| a - b).collect();
        let eh = matmul_f64(&diff, &self.h_in, self.rows, self.cols, self.cols);
        let mut acc = 0.0_f64;
        for (&e, &v) in diff.iter().zip(eh.iter()) {
            acc += e * v;
        }
        Ok(acc)
    }

    /// Closed-form K-FAC Rayleigh optimal tensor scale `α* = tr(G W H W_tilde^T) / tr(G W_tilde H W_tilde^T)`.
    ///
    /// # Errors
    /// Returns [`KfacError::InvalidDimensions`] if matrix shapes mismatch.
    pub fn optimal_tensor_scale(&self, w: &[f64], w_tilde: &[f64]) -> Result<f64, KfacError> {
        self.check_mat(w, "w")?;
        self.check_mat(w_tilde, "w_tilde")?;
        let wh = matmul_f64(w_tilde, &self.h_in, self.rows, self.cols, self.cols);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for r in 0..self.rows {
            let g = self.g_out[r];
            let w_row = &w[r * self.cols..(r + 1) * self.cols];
            let wt_row = &w_tilde[r * self.cols..(r + 1) * self.cols];
            let wh_row = &wh[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.cols {
                num += g * w_row[c] * wh_row[c];
                den += g * wt_row[c] * wh_row[c];
            }
        }
        if den > 1e-30 && num.is_finite() {
            Ok(num / den)
        } else {
            Ok(1.0)
        }
    }

    /// Uniform symmetric integer quantization with K-FAC-optimal global scale `s*`.
    ///
    /// Searches scale candidates minimizing `tr(G_out (Q_s(W) - W) H_in (Q_s(W) - W)^T)`.
    ///
    /// # Errors
    /// Returns [`KfacError`] if `bits` is outside `2..=8` or `w.len() != rows * cols`.
    pub fn quantize_tensor_scaled(
        &self,
        w: &[f64],
        bits: u8,
    ) -> Result<(f64, Vec<f64>), KfacError> {
        self.check_mat(w, "w")?;
        if !(2..=8).contains(&bits) {
            return Err(KfacError::InvalidParameter { name: "bits" });
        }
        let qmax = ((1i32 << (bits - 1)) - 1) as f64;
        let amax = w.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if amax == 0.0 {
            return Ok((1.0, vec![0.0; w.len()]));
        }
        let w_norm: Vec<f64> = w.iter().map(|&v| v / amax).collect();
        let mut best_scale = amax / qmax;
        let mut best_err = f64::INFINITY;
        let mut best_q = vec![0.0_f64; w.len()];

        for step in 20..=120u32 {
            let ratio = f64::from(step) / 100.0;
            let s = (amax / qmax) * ratio;
            if !s.is_finite() || s <= 0.0 || !(qmax * s).is_finite() {
                continue;
            }
            let s_norm = ratio / qmax;
            let q_norm: Vec<f64> = w_norm
                .iter()
                .map(|&v| {
                    if v == 0.0 {
                        0.0
                    } else {
                        (v / s_norm).round().clamp(-qmax, qmax) * s_norm
                    }
                })
                .collect();
            let err = self.weighted_mse(&w_norm, &q_norm)?;
            if err < best_err {
                best_err = err;
                best_scale = s;
                best_q = w
                    .iter()
                    .map(|&v| {
                        if v == 0.0 {
                            0.0
                        } else {
                            (v / s).round().clamp(-qmax, qmax) * s
                        }
                    })
                    .collect();
            }
        }
        Ok((best_scale, best_q))
    }

    fn check_mat(&self, mat: &[f64], name: &'static str) -> Result<(), KfacError> {
        let expected = self.rows * self.cols;
        if mat.len() != expected {
            return Err(KfacError::InvalidDimensions {
                context: name,
                detail: format!("expected {expected}, got {}", mat.len()),
            });
        }
        if mat.iter().any(|v| !v.is_finite()) {
            return Err(KfacError::InvalidParameter { name });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    #[test]
    fn kfac_strictly_reduces_gout_weighted_mse_over_input_only() {
        let mut rng = SplitMix64::new(0x1234_5678);
        let rows = 16;
        let cols = 16;
        let mut w = vec![0.0_f64; rows * cols];
        // Rows 0..4 have small weights (0.2) but huge output Fisher sensitivity (g=100.0);
        // rows 4..16 have large outlier weights (4.0) with tiny Fisher sensitivity (g=0.01).
        for r in 0..rows {
            let amp = if r < 4 { 0.2 } else { 4.0 };
            for c in 0..cols {
                w[r * cols + c] = amp * rng.next_normal_f64();
            }
        }
        let mut h_in = vec![0.0_f64; cols * cols];
        for i in 0..cols {
            h_in[i * cols + i] = 1.0 + 0.1 * (i as f64);
        }
        let g_out: Vec<f64> = (0..rows)
            .map(|r| if r < 4 { 100.0 } else { 0.01 })
            .collect();

        let kfac = KfacFactors::try_new(rows, cols, h_in.clone(), g_out, 1e-4).unwrap();
        let input_only = KfacFactors::try_new(rows, cols, h_in, vec![1.0; rows], 1e-4).unwrap();

        let (_s_kfac, q_kfac) = kfac.quantize_tensor_scaled(&w, 3).unwrap();
        let (_s_in, q_in) = input_only.quantize_tensor_scaled(&w, 3).unwrap();

        let err_kfac = kfac.weighted_mse(&w, &q_kfac).unwrap();
        let err_in = kfac.weighted_mse(&w, &q_in).unwrap();
        assert!(
            err_kfac < err_in,
            "expected K-FAC weighted MSE ({err_kfac}) < input-only ({err_in})"
        );

        let block_w = kfac.block_row_weights(4).unwrap();
        assert_eq!(block_w.len(), 4);
        assert!(block_w[0] > block_w[1]);

        // Reject negative-definite/asymmetric h_in and NaN weights.
        assert!(KfacFactors::try_new(2, 2, vec![-1.0, 0.0, 0.0, 1.0], vec![1.0; 2], 0.0).is_err());
        assert!(KfacFactors::try_new(2, 2, vec![1.0, 0.5, 0.0, 1.0], vec![1.0; 2], 0.0).is_err());
        assert!(kfac.weighted_mse(&vec![f64::NAN; rows * cols], &w).is_err());
    }

    #[test]
    fn regression_kfac_damping_overflow_indefinite_and_subnormal_scales() {
        // Damping overflow must be rejected.
        assert!(matches!(
            KfacFactors::try_new(1, 1, vec![1e308], vec![1.0], 1e308),
            Err(KfacError::InvalidParameter { name: "damping" })
        ));
        // Indefinite large off-diagonal matrix must be rejected.
        assert!(KfacFactors::try_new(1, 2, vec![0.0, 1e200, 1e200, 0.0], vec![1.0], 0.0).is_err());
        // Valid large SPD scalar [1e308] must be accepted.
        assert!(KfacFactors::try_new(1, 1, vec![1e308], vec![1.0], 0.0).is_ok());

        // Subnormal and huge finite weights must quantize cleanly.
        let m2 = KfacFactors::try_new(1, 2, vec![1.0, 0.0, 0.0, 1.0], vec![1.0], 0.0).unwrap();
        let (s_sub, q_sub) = m2.quantize_tensor_scaled(&[0.0, 1e-320], 8).unwrap();
        assert!(s_sub.is_finite() && q_sub.iter().all(|v| v.is_finite()));
        assert_eq!(q_sub[0], 0.0);

        let m1 = KfacFactors::try_new(1, 1, vec![1.0], vec![1.0], 0.0).unwrap();
        let (s_big, q_big) = m1.quantize_tensor_scaled(&[1e308], 2).unwrap();
        assert!(s_big.is_finite() && q_big[0].is_finite() && (q_big[0] - 1e308).abs() <= 1e296);
    }
}
