// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #14: Non-Orthogonal `GL(d)` Symplectic/Whitening Gauge (`Q K^T` & `K^T V`).
//!
//! Computes exact SVD cross-whitening from regularized head covariances `Σ_Q, Σ_K ∈ R^{d×d}`:
//! `Σ_Q^{1/2} Σ_K^{1/2} = U Λ V^T`,
//! `M^T = Λ^{1/2} U^T Σ_Q^{-1/2}`, `M^{-1} = Λ^{1/2} V^T Σ_K^{-1/2}`,
//! guaranteeing exact inner-product invariance `(M^T q)^T (M^{-1} k) == q^T k` AND
//! simultaneous covariance equalization `Cov(M^T q) == Cov(M^{-1} k) == Λ`.

use thiserror::Error;

use crate::linalg::{
    checked_mat_len, matmul_f64, matvec_f64, sym_matrix_power, thin_svd_f64, transpose_f64,
    validate_sym_psd,
};

/// Errors produced by `GL(d)` cross-whitening gauge construction.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GlWhiteningError {
    /// Invalid dimensions or regularization parameter.
    #[error("invalid GL(d) whitening input for {context}: {detail}")]
    InvalidInput {
        /// Context string.
        context: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Underlying linear algebra error.
    #[error("linear algebra error in GL(d) whitening: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Paired non-orthogonal whitening transform `(M^T, M^{-1}) ∈ GL(d)` for `(q, k)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GlWhiteningGauge {
    /// Subspace dimension `d` (e.g., `d_nope`).
    pub dim: usize,
    /// Left whitening operator `M^T` (`[d, d]` row-major), applied to `q`.
    pub m_t: Vec<f64>,
    /// Right inverse-transpose operator `M^{-1}` (`[d, d]` row-major), applied to `k`.
    pub m_inv: Vec<f64>,
    /// Equalized common covariance spectrum `Λ` (`[d]`, singular values of `Σ_Q^{1/2} Σ_K^{1/2}`).
    pub equalized_spectrum: Vec<f64>,
}

impl GlWhiteningGauge {
    /// Construct `(M^T, M^{-1})` from SPD/regularized covariances `Σ_Q, Σ_K ∈ R^{d×d}`.
    ///
    /// # Errors
    /// Returns [`GlWhiteningError`] if shapes mismatch or `ridge < 0.0`.
    pub fn from_covariances(
        sigma_q: &[f64],
        sigma_k: &[f64],
        dim: usize,
        ridge: f64,
    ) -> Result<Self, GlWhiteningError> {
        let dd = checked_mat_len(dim, dim, "GlWhiteningGauge::from_covariances")?;
        if dim == 0 || sigma_q.len() != dd || sigma_k.len() != dd {
            return Err(GlWhiteningError::InvalidInput {
                context: "GlWhiteningGauge::from_covariances",
                detail: format!("dim={dim}, sq={}, sk={}", sigma_q.len(), sigma_k.len()),
            });
        }
        if !ridge.is_finite() || ridge < 0.0 {
            return Err(GlWhiteningError::InvalidInput {
                context: "ridge",
                detail: "ridge must be finite and >= 0".to_string(),
            });
        }
        validate_sym_psd(sigma_q, dim, "sigma_q")?;
        validate_sym_psd(sigma_k, dim, "sigma_k")?;

        let mut sq_reg = sigma_q.to_vec();
        let mut sk_reg = sigma_k.to_vec();
        for i in 0..dim {
            sq_reg[i * dim + i] += ridge;
            sk_reg[i * dim + i] += ridge;
        }

        let eps = 1e-10;
        let sq_half = sym_matrix_power(&sq_reg, dim, 0.5, eps)?;
        let sq_inv_half = sym_matrix_power(&sq_reg, dim, -0.5, eps)?;
        let sk_half = sym_matrix_power(&sk_reg, dim, 0.5, eps)?;
        let sk_inv_half = sym_matrix_power(&sk_reg, dim, -0.5, eps)?;

        let cross = matmul_f64(&sq_half, &sk_half, dim, dim, dim);
        let (u, lambda, vt) = thin_svd_f64(&cross, dim, dim)?;

        // M^T  = Λ^{1/2} U^T Σ_Q^{-1/2}
        // M^-1 = Λ^{1/2} V^T Σ_K^{-1/2}
        let ut = transpose_f64(&u, dim, dim);
        let mut lam_ut = vec![0.0_f64; dim * dim];
        let mut lam_vt = vec![0.0_f64; dim * dim];
        for r in 0..dim {
            let lh = lambda[r].max(0.0).sqrt();
            for c in 0..dim {
                lam_ut[r * dim + c] = lh * ut[r * dim + c];
                lam_vt[r * dim + c] = lh * vt[r * dim + c];
            }
        }
        let m_t = matmul_f64(&lam_ut, &sq_inv_half, dim, dim, dim);
        let m_inv = matmul_f64(&lam_vt, &sk_inv_half, dim, dim, dim);

        Ok(Self {
            dim,
            m_t,
            m_inv,
            equalized_spectrum: lambda,
        })
    }

    /// Estimate sample covariances from `[num_samples, dim]` `q_samples, k_samples` and build gauge.
    ///
    /// # Errors
    /// Returns [`GlWhiteningError`] on invalid/non-finite sample shapes or `ridge < 0.0`.
    pub fn from_samples(
        q_samples: &[f64],
        k_samples: &[f64],
        num_samples: usize,
        dim: usize,
        ridge: f64,
    ) -> Result<Self, GlWhiteningError> {
        let nd = checked_mat_len(num_samples, dim, "GlWhiteningGauge::from_samples")?;
        if num_samples == 0 || dim == 0 || q_samples.len() != nd || k_samples.len() != nd {
            return Err(GlWhiteningError::InvalidInput {
                context: "GlWhiteningGauge::from_samples",
                detail: format!("samples={num_samples}, dim={dim}"),
            });
        }
        if q_samples.iter().any(|v| !v.is_finite()) || k_samples.iter().any(|v| !v.is_finite()) {
            return Err(GlWhiteningError::InvalidInput {
                context: "GlWhiteningGauge::from_samples",
                detail: "non-finite sample value".to_string(),
            });
        }
        let cov = |xs: &[f64]| -> Vec<f64> {
            let inv_n = 1.0 / (num_samples as f64);
            let mut c = vec![0.0_f64; dim * dim];
            for s in 0..num_samples {
                let row = &xs[s * dim..(s + 1) * dim];
                for i in 0..dim {
                    let xi = row[i] * inv_n;
                    for j in 0..dim {
                        c[i * dim + j] += xi * row[j];
                    }
                }
            }
            c
        };
        Self::from_covariances(&cov(q_samples), &cov(k_samples), dim, ridge)
    }

    /// Transform query vector `q' = M^T q`.
    ///
    /// # Errors
    /// Returns [`GlWhiteningError::InvalidInput`] if `q.len() != dim`.
    pub fn transform_q(&self, q: &[f64]) -> Result<Vec<f64>, GlWhiteningError> {
        if q.len() != self.dim || q.iter().any(|v| !v.is_finite()) {
            return Err(GlWhiteningError::InvalidInput {
                context: "transform_q",
                detail: format!("expected finite len {}, got {}", self.dim, q.len()),
            });
        }
        Ok(matvec_f64(&self.m_t, q, self.dim, self.dim))
    }

    /// Transform key vector `k' = M^{-1} k`.
    ///
    /// # Errors
    /// Returns [`GlWhiteningError::InvalidInput`] if `k.len() != dim`.
    pub fn transform_k(&self, k: &[f64]) -> Result<Vec<f64>, GlWhiteningError> {
        if k.len() != self.dim || k.iter().any(|v| !v.is_finite()) {
            return Err(GlWhiteningError::InvalidInput {
                context: "transform_k",
                detail: format!("expected finite len {}, got {}", self.dim, k.len()),
            });
        }
        Ok(matvec_f64(&self.m_inv, k, self.dim, self.dim))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{SplitMix64, frob_sq_f64};

    #[test]
    fn gl_whitening_preserves_inner_products_and_equalizes_covariances() {
        let mut rng = SplitMix64::new(0x61_0014);
        let dim = 12;
        let n = 128;

        // Anisotropic, differently oriented Q and K distributions.
        let mut q_samples = vec![0.0_f64; n * dim];
        let mut k_samples = vec![0.0_f64; n * dim];
        for s in 0..n {
            for c in 0..dim {
                let zq = rng.next_normal_f64();
                let zk = rng.next_normal_f64();
                q_samples[s * dim + c] = zq * if c < 3 { 8.0 } else { 0.25 };
                k_samples[s * dim + c] = zk * if c >= dim - 3 { 7.0 } else { 0.3 };
            }
            // Introduce cross-channel correlation
            q_samples[s * dim + 1] += 0.6 * q_samples[s * dim];
            k_samples[s * dim + 2] -= 0.5 * k_samples[s * dim + dim - 1];
        }

        let gauge = GlWhiteningGauge::from_samples(&q_samples, &k_samples, n, dim, 1e-8).unwrap();

        // 1. Exact inner-product invariance: (M^T q)^T (M^-1 k) == q^T k.
        let mut q_prime = vec![0.0_f64; n * dim];
        let mut k_prime = vec![0.0_f64; n * dim];
        for s in 0..n {
            let q = &q_samples[s * dim..(s + 1) * dim];
            let k = &k_samples[s * dim..(s + 1) * dim];
            let qp = gauge.transform_q(q).unwrap();
            let kp = gauge.transform_k(k).unwrap();
            let dot_orig: f64 = q.iter().zip(k.iter()).map(|(&a, &b)| a * b).sum();
            let dot_new: f64 = qp.iter().zip(kp.iter()).map(|(&a, &b)| a * b).sum();
            let rel_err = (dot_new - dot_orig).abs() / dot_orig.abs().max(1.0);
            assert!(rel_err < 1e-5, "inner product rel_err={rel_err}");
            q_prime[s * dim..(s + 1) * dim].copy_from_slice(&qp);
            k_prime[s * dim..(s + 1) * dim].copy_from_slice(&kp);
        }

        // 2. Simultaneous covariance equalization: Cov(q') == Cov(k') == diag(Λ).
        let inv_n = 1.0 / (n as f64);
        let mut cov_qp = vec![0.0_f64; dim * dim];
        let mut cov_kp = vec![0.0_f64; dim * dim];
        for s in 0..n {
            for i in 0..dim {
                for j in 0..dim {
                    cov_qp[i * dim + j] += q_prime[s * dim + i] * q_prime[s * dim + j] * inv_n;
                    cov_kp[i * dim + j] += k_prime[s * dim + i] * k_prime[s * dim + j] * inv_n;
                }
            }
        }
        let cov_diff: Vec<f64> = cov_qp
            .iter()
            .zip(cov_kp.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let diff_norm = frob_sq_f64(&cov_diff).sqrt();
        assert!(diff_norm < 1e-3, "||Cov(q') - Cov(k')||_F = {diff_norm}");

        // Exact algebraic check with regularized Σ_Q, Σ_K: M^T Σ_Q M == M^-1 Σ_K M^-T == diag(Λ).
        let sq_test = matmul_f64(
            &gauge.m_t,
            &{
                let mut sq = vec![0.0_f64; dim * dim];
                for s in 0..n {
                    for i in 0..dim {
                        for j in 0..dim {
                            sq[i * dim + j] +=
                                q_samples[s * dim + i] * q_samples[s * dim + j] * inv_n;
                        }
                    }
                }
                for i in 0..dim {
                    sq[i * dim + i] += 1e-8;
                }
                sq
            },
            dim,
            dim,
            dim,
        );
        let mt_sq_m = matmul_f64(
            &sq_test,
            &transpose_f64(&gauge.m_t, dim, dim),
            dim,
            dim,
            dim,
        );
        for i in 0..dim {
            for j in 0..dim {
                let target = if i == j {
                    gauge.equalized_spectrum[i]
                } else {
                    0.0
                };
                assert!(
                    (mt_sq_m[i * dim + j] - target).abs() < 1e-5,
                    "cov(q')[{i},{j}] = {} != {target}",
                    mt_sq_m[i * dim + j]
                );
            }
        }

        // Reject NaN and non-PSD/asymmetric covariances cleanly.
        assert!(
            GlWhiteningGauge::from_covariances(
                &[1.0, f64::NAN, f64::NAN, 1.0],
                &[1.0, 0.0, 0.0, 1.0],
                2,
                0.0,
            )
            .is_err()
        );
        assert!(
            GlWhiteningGauge::from_covariances(
                &[-1.0, 0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0, 1.0],
                2,
                0.0,
            )
            .is_err()
        );
        assert!(gauge.transform_q(&vec![f64::NAN; dim]).is_err());
    }
}
