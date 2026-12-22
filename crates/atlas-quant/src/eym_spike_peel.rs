// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #2: Eckart–Young–Mirsky Spike Peeling (`W = Q(W - U V^T) + U V^T`).
//!
//! Computes Fisher-weighted truncated SVD of `W_tilde = G_out^{1/2} W H_in^{1/2}`
//! and maps the rank-`r` low-rank spike subspace back into original coordinates:
//! `U = G_out^{-1/2} U_r Σ_r^{1/2}`, `V^T = Σ_r^{1/2} V_r^T H_in^{-1/2}`, leaving a
//! lower-kurtosis residual `R = W - U V^T` for bulk quantization.

use thiserror::Error;

use crate::linalg::{matmul_f64, matvec_f64, sym_matrix_power, thin_svd_f64};

/// Errors produced by EYM spike peeling.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum EymError {
    /// Invalid matrix dimensions, rank, or buffer length.
    #[error("invalid EYM spike-peeling input for {context}: {detail}")]
    InvalidInput {
        /// Context string.
        context: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Underlying linear algebra / SVD failure.
    #[error("linear algebra error during EYM spike peeling: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Low-rank EYM spike decomposition `W = residual + U V^T`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpikePeelDecomposition {
    /// Output rows `N`.
    pub rows: usize,
    /// Input columns `K`.
    pub cols: usize,
    /// Peeled rank `r`.
    pub rank: usize,
    /// Left spike factor `[N, r]` row-major.
    pub u: Vec<f64>,
    /// Right spike factor `[r, K]` row-major.
    pub vt: Vec<f64>,
    /// Residual matrix `R = W - U V^T` (`[N, K]`).
    pub residual: Vec<f64>,
    /// Top-`r` singular values of the weighted matrix `G_out^{1/2} W H_in^{1/2}`.
    pub singular_values: Vec<f64>,
}

impl SpikePeelDecomposition {
    /// Compute Fisher-weighted rank-`r` EYM spike peeling on `w` (`[rows, cols]`).
    ///
    /// - `g_out`: diagonal output Fisher sensitivities `[rows]` (pass `1.0`s for unweighted).
    /// - `h_in`: symmetric positive-semidefinite input Hessian `[cols, cols]`.
    ///
    /// # Errors
    /// Returns [`EymError`] if dimensions mismatch, `rank == 0`, or `rank > min(rows, cols)`.
    pub fn compute(
        w: &[f64],
        rows: usize,
        cols: usize,
        g_out: &[f64],
        h_in: &[f64],
        rank: usize,
    ) -> Result<Self, EymError> {
        if rows == 0 || cols == 0 || rank == 0 || rank > rows.min(cols) {
            return Err(EymError::InvalidInput {
                context: "SpikePeelDecomposition::compute",
                detail: format!("rows={rows}, cols={cols}, rank={rank}"),
            });
        }
        if w.len() != rows * cols || g_out.len() != rows || h_in.len() != cols * cols {
            return Err(EymError::InvalidInput {
                context: "SpikePeelDecomposition::compute",
                detail: format!("w={}, g_out={}, h_in={}", w.len(), g_out.len(), h_in.len()),
            });
        }
        if w.iter().any(|v| !v.is_finite()) || h_in.iter().any(|v| !v.is_finite()) {
            return Err(EymError::InvalidInput {
                context: "SpikePeelDecomposition::compute",
                detail: "non-finite entry in w or h_in".to_string(),
            });
        }
        if g_out.iter().any(|&g| !g.is_finite() || g <= 0.0) {
            return Err(EymError::InvalidInput {
                context: "g_out",
                detail: "all g_out entries must be finite and > 0".to_string(),
            });
        }

        let eps = 1e-8;
        let g_sqrt: Vec<f64> = g_out.iter().map(|&g| g.sqrt()).collect();
        let g_inv_sqrt: Vec<f64> = g_sqrt.iter().map(|&gs| 1.0 / gs).collect();
        let h_sqrt = sym_matrix_power(h_in, cols, 0.5, eps)?;
        let h_inv_sqrt = sym_matrix_power(h_in, cols, -0.5, eps)?;

        // W_tilde = G^{1/2} * W * H^{1/2}
        let mut gw = vec![0.0_f64; rows * cols];
        for r in 0..rows {
            let gs = g_sqrt[r];
            for c in 0..cols {
                gw[r * cols + c] = gs * w[r * cols + c];
            }
        }
        let w_tilde = matmul_f64(&gw, &h_sqrt, rows, cols, cols);

        let (u_full, s_full, vt_full) = thin_svd_f64(&w_tilde, rows, cols)?;
        let full_r = s_full.len();

        let mut u = vec![0.0_f64; rows * rank];
        let mut singular_values = Vec::with_capacity(rank);

        // Extract top-r and map back:
        // U  = G^{-1/2} * U_r * Sigma_r^{1/2}
        // Vt = Sigma_r^{1/2} * Vt_r * H^{-1/2}
        let mut vt_scaled = vec![0.0_f64; rank * cols];
        for k in 0..rank {
            let sv = s_full[k].max(0.0);
            singular_values.push(sv);
            let s_half = sv.sqrt();
            for r in 0..rows {
                u[r * rank + k] = g_inv_sqrt[r] * u_full[r * full_r + k] * s_half;
            }
            for c in 0..cols {
                vt_scaled[k * cols + c] = s_half * vt_full[k * cols + c];
            }
        }
        let vt = matmul_f64(&vt_scaled, &h_inv_sqrt, rank, cols, cols);

        let uv = matmul_f64(&u, &vt, rows, rank, cols);
        let residual: Vec<f64> = w
            .iter()
            .zip(uv.iter())
            .map(|(&wi, &uvi)| wi - uvi)
            .collect();

        Ok(Self {
            rows,
            cols,
            rank,
            u,
            vt,
            residual,
            singular_values,
        })
    }

    /// Reconstruct `W_hat = Q(R) + U V^T`.
    ///
    /// # Errors
    /// Returns [`EymError::InvalidInput`] if `q_residual.len() != rows * cols`.
    pub fn reconstruct(&self, q_residual: &[f64]) -> Result<Vec<f64>, EymError> {
        if q_residual.len() != self.rows * self.cols {
            return Err(EymError::InvalidInput {
                context: "reconstruct",
                detail: format!(
                    "expected {}, got {}",
                    self.rows * self.cols,
                    q_residual.len()
                ),
            });
        }
        let uv = matmul_f64(&self.u, &self.vt, self.rows, self.rank, self.cols);
        Ok(q_residual
            .iter()
            .zip(uv.iter())
            .map(|(&q, &s)| q + s)
            .collect())
    }

    /// Factored forward pass `y = Q(R) x + U (V^T x)`.
    ///
    /// # Errors
    /// Returns [`EymError::InvalidInput`] if lengths mismatch.
    pub fn forward(&self, q_residual: &[f64], x: &[f64]) -> Result<Vec<f64>, EymError> {
        if q_residual.len() != self.rows * self.cols || x.len() != self.cols {
            return Err(EymError::InvalidInput {
                context: "forward",
                detail: format!("q_residual={}, x={}", q_residual.len(), x.len()),
            });
        }
        let mut y = matvec_f64(q_residual, x, self.rows, self.cols);
        let vtx = matvec_f64(&self.vt, x, self.rank, self.cols);
        let uvx = matvec_f64(&self.u, &vtx, self.rows, self.rank);
        for (dst, &add) in y.iter_mut().zip(uvx.iter()) {
            *dst += add;
        }
        Ok(y)
    }
}

/// Sample kurtosis `E[(x - μ)^4] / (E[(x - μ)^2])^2` (Gaussian = `3.0`).
#[must_use]
pub fn kurtosis(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let n = vals.len() as f64;
    let mean: f64 = vals.iter().map(|&v| v / n).sum();
    if !mean.is_finite() {
        return 0.0;
    }
    let max_dev = vals
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max((v - mean).abs()));
    if !max_dev.is_finite() || max_dev == 0.0 {
        return 0.0;
    }
    let mut m2 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &v in vals {
        let d = (v - mean) / max_dev;
        let d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= n;
    m4 /= n;
    if m2 <= 1e-30 { 0.0 } else { m4 / (m2 * m2) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kfac_fisher::KfacFactors;
    use crate::linalg::SplitMix64;

    fn rtn_symmetric(w: &[f64], bits: u8) -> Vec<f64> {
        let qmax = ((1i32 << (bits - 1)) - 1) as f64;
        let amax = w.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        if amax == 0.0 {
            return vec![0.0; w.len()];
        }
        let s = amax / qmax;
        w.iter()
            .map(|&v| (v / s).round().clamp(-qmax, qmax) * s)
            .collect()
    }

    #[test]
    fn spike_peeling_reduces_kurtosis_and_weighted_error() {
        let mut rng = SplitMix64::new(0xBEEF_0002);
        let rows = 24;
        let cols = 24;
        // Construct bulk Gaussian matrix + strong rank-2 spike outlier matrix.
        let mut w = vec![0.0_f64; rows * cols];
        let mut u_true = vec![0.0_f64; rows * 2];
        let mut v_true = vec![0.0_f64; 2 * cols];
        for i in 0..rows {
            u_true[i * 2] = if i < 2 {
                8.0
            } else {
                0.2 * rng.next_normal_f64()
            };
            u_true[i * 2 + 1] = if i == 3 {
                7.5
            } else {
                0.2 * rng.next_normal_f64()
            };
        }
        for j in 0..cols {
            v_true[j] = if j < 3 {
                5.0
            } else {
                0.2 * rng.next_normal_f64()
            };
            v_true[cols + j] = if j == 4 {
                6.0
            } else {
                0.2 * rng.next_normal_f64()
            };
        }
        let spike = matmul_f64(&u_true, &v_true, rows, 2, cols);
        for i in 0..rows * cols {
            w[i] = 0.25 * rng.next_normal_f64() + spike[i];
        }

        let g_out: Vec<f64> = (0..rows).map(|r| if r < 4 { 10.0 } else { 1.0 }).collect();
        let mut h_in = vec![0.0_f64; cols * cols];
        for c in 0..cols {
            h_in[c * cols + c] = if c < 5 { 4.0 } else { 1.0 };
        }

        let decomp = SpikePeelDecomposition::compute(&w, rows, cols, &g_out, &h_in, 2).unwrap();
        let k_orig = kurtosis(&w);
        let k_res = kurtosis(&decomp.residual);
        assert!(
            k_res < k_orig,
            "residual kurtosis ({k_res}) should be < original ({k_orig})"
        );

        let q_unpeeled = rtn_symmetric(&w, 3);
        let q_res = rtn_symmetric(&decomp.residual, 3);
        let w_hat_peeled = decomp.reconstruct(&q_res).unwrap();

        let kfac = KfacFactors::try_new(rows, cols, h_in, g_out, 0.0).unwrap();
        let err_unpeeled = kfac.weighted_mse(&w, &q_unpeeled).unwrap();
        let err_peeled = kfac.weighted_mse(&w, &w_hat_peeled).unwrap();
        assert!(
            err_peeled < err_unpeeled,
            "peeled weighted MSE ({err_peeled}) must be < unpeeled ({err_unpeeled})"
        );

        let x: Vec<f64> = (0..cols).map(|_| rng.next_normal_f64()).collect();
        let y_direct = matvec_f64(&w_hat_peeled, &x, rows, cols);
        let y_factored = decomp.forward(&q_res, &x).unwrap();
        for (a, b) in y_direct.iter().zip(y_factored.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn regression_kurtosis_large_values_no_overflow() {
        let k = kurtosis(&[0.0, 1e80]);
        assert!(k.is_finite() && (k - 1.0).abs() < 1e-12, "k={k}");
        let k2 = kurtosis(&[0.0, 1e308]);
        assert!(k2.is_finite() && (k2 - 1.0).abs() < 1e-12, "k2={k2}");
    }
}
