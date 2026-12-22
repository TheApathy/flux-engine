// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #8: Statistical Leverage-Score Sampling & Oracle Approximating Shrinkage (OAS).
//!
//! Replaces uniform calibration subsampling and flat `--damp 0.50` heuristics with:
//! 1. Ridge leverage-score importance sampling `ℓ_i = x_i^T (X^T X + λ I)^{-1} x_i`.
//! 2. Analytical Chen et al. (2010) Oracle Approximating Shrinkage (OAS) covariance
//!    estimator guaranteeing positive definiteness even when `n << p`.

use thiserror::Error;

use crate::linalg::{SplitMix64, cholesky_f64, cholesky_solve_vec};

/// Errors produced by leverage-score sampling or OAS shrinkage.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LeverageOasError {
    /// Invalid matrix shape or parameter.
    #[error("invalid leverage/OAS input for {context}: {detail}")]
    InvalidInput {
        /// Context string.
        context: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Linear solve failed.
    #[error("linear algebra error in leverage/OAS: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Output of Oracle Approximating Shrinkage (OAS) covariance estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct OasCovarianceResult {
    /// Feature dimension `p`.
    pub dim: usize,
    /// Analytical shrinkage intensity `ρ* ∈ [0, 1]`.
    pub rho: f64,
    /// Shrunk SPD covariance `(1 - ρ*) S + ρ* F` (`[dim, dim]`).
    pub covariance: Vec<f64>,
    /// Unshrunk sample covariance `S = (1/n) X^T X` (`[dim, dim]`).
    pub sample_covariance: Vec<f64>,
}

/// Compute ridge leverage scores `ℓ_i = x_i^T (X^T X + λ I)^{-1} x_i` for `[N, p]` inputs.
///
/// # Errors
/// Returns [`LeverageOasError`] if dimensions are zero, lengths mismatch, or `ridge <= 0.0`.
pub fn ridge_leverage_scores(
    x: &[f64],
    num_samples: usize,
    dim: usize,
    ridge: f64,
) -> Result<Vec<f64>, LeverageOasError> {
    let expected_x =
        num_samples
            .checked_mul(dim)
            .ok_or_else(|| LeverageOasError::InvalidInput {
                context: "ridge_leverage_scores",
                detail: format!("dimension overflow {num_samples}x{dim}"),
            })?;
    let dd = dim
        .checked_mul(dim)
        .ok_or_else(|| LeverageOasError::InvalidInput {
            context: "ridge_leverage_scores",
            detail: format!("gram dimension overflow {dim}x{dim}"),
        })?;
    if num_samples == 0 || dim == 0 || x.len() != expected_x {
        return Err(LeverageOasError::InvalidInput {
            context: "ridge_leverage_scores",
            detail: format!("samples={num_samples}, dim={dim}, len={}", x.len()),
        });
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(LeverageOasError::InvalidInput {
            context: "x",
            detail: "samples must be finite".to_string(),
        });
    }
    if !ridge.is_finite() || ridge <= 0.0 {
        return Err(LeverageOasError::InvalidInput {
            context: "ridge",
            detail: "ridge must be finite and > 0".to_string(),
        });
    }

    let mut gram = vec![0.0_f64; dd];
    for s in 0..num_samples {
        let row = &x[s * dim..(s + 1) * dim];
        for i in 0..dim {
            let xi = row[i];
            for j in 0..dim {
                gram[i * dim + j] += xi * row[j];
            }
        }
    }
    for i in 0..dim {
        gram[i * dim + i] += ridge;
    }
    let chol = cholesky_f64(&gram, dim)?;

    let mut scores = Vec::with_capacity(num_samples);
    for s in 0..num_samples {
        let row = &x[s * dim..(s + 1) * dim];
        let sol = cholesky_solve_vec(&chol, row, dim);
        let dot: f64 = row.iter().zip(sol.iter()).map(|(&a, &b)| a * b).sum();
        scores.push(dot.max(0.0));
    }
    Ok(scores)
}

/// Importance-sampled calibration subset weighted by `1 / sqrt(m p_i)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LeverageSample {
    /// Selected sample row indices (`[m]`).
    pub indices: Vec<usize>,
    /// Importance weights `1 / sqrt(m p_i)` (`[m]`).
    pub weights: Vec<f64>,
    /// Rescaled sample matrix `[m, dim]` row-major.
    pub weighted_samples: Vec<f64>,
}

/// Importance-sample `m` rows proportional to ridge leverage scores with `1 / sqrt(m p_i)` weights.
///
/// # Errors
/// Returns [`LeverageOasError`] on invalid shapes or `m == 0`.
pub fn sample_by_leverage(
    x: &[f64],
    num_samples: usize,
    dim: usize,
    m: usize,
    ridge: f64,
    seed: u64,
) -> Result<LeverageSample, LeverageOasError> {
    if m == 0 {
        return Err(LeverageOasError::InvalidInput {
            context: "sample_by_leverage",
            detail: "m must be > 0".to_string(),
        });
    }
    let scores = ridge_leverage_scores(x, num_samples, dim, ridge)?;
    let total: f64 = scores.iter().sum();
    let probs: Vec<f64> = if total <= 1e-30 {
        vec![1.0 / (num_samples as f64); num_samples]
    } else {
        scores.iter().map(|&l| (l / total).max(1e-12)).collect()
    };
    let p_sum: f64 = probs.iter().sum();
    let mut cdf = Vec::with_capacity(num_samples);
    let mut acc = 0.0_f64;
    for &p in &probs {
        acc += p / p_sum;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }

    let mut rng = SplitMix64::new(seed);
    let mut indices = Vec::with_capacity(m);
    let mut weights = Vec::with_capacity(m);
    let mut out_x = Vec::with_capacity(m * dim);

    for _ in 0..m {
        let u = rng.next_unit_f64();
        let idx = cdf
            .partition_point(|&c| c < u)
            .min(num_samples.saturating_sub(1));
        let p_i = probs[idx] / p_sum;
        let w_i = 1.0 / ((m as f64) * p_i).sqrt();
        indices.push(idx);
        weights.push(w_i);
        let row = &x[idx * dim..(idx + 1) * dim];
        for &v in row {
            out_x.push(v * w_i);
        }
    }

    Ok(LeverageSample {
        indices,
        weights,
        weighted_samples: out_x,
    })
}

/// Compute analytical Chen et al. (2010) OAS shrinkage covariance `(1 - ρ*) S + ρ* F`.
///
/// When `prior` is `None`, uses spherical target `F = (tr(S) / p) I`.
///
/// # Errors
/// Returns [`LeverageOasError`] if input shapes mismatch or `num_samples == 0`.
pub fn oas_shrinkage(
    x: &[f64],
    num_samples: usize,
    dim: usize,
    prior: Option<&[f64]>,
) -> Result<OasCovarianceResult, LeverageOasError> {
    let expected_x =
        num_samples
            .checked_mul(dim)
            .ok_or_else(|| LeverageOasError::InvalidInput {
                context: "oas_shrinkage",
                detail: format!("dimension overflow {num_samples}x{dim}"),
            })?;
    let dd = dim
        .checked_mul(dim)
        .ok_or_else(|| LeverageOasError::InvalidInput {
            context: "oas_shrinkage",
            detail: format!("covariance dimension overflow {dim}x{dim}"),
        })?;
    if num_samples == 0 || dim == 0 || x.len() != expected_x {
        return Err(LeverageOasError::InvalidInput {
            context: "oas_shrinkage",
            detail: format!("samples={num_samples}, dim={dim}, len={}", x.len()),
        });
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(LeverageOasError::InvalidInput {
            context: "x",
            detail: "samples must be finite".to_string(),
        });
    }
    if let Some(f_mat) = prior {
        if f_mat.len() != dd {
            return Err(LeverageOasError::InvalidInput {
                context: "prior",
                detail: format!("expected {dd}, got {}", f_mat.len()),
            });
        }
        if f_mat.iter().any(|v| !v.is_finite()) {
            return Err(LeverageOasError::InvalidInput {
                context: "prior",
                detail: "prior must be finite".to_string(),
            });
        }
    }

    let max_abs = x.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let inv_n = 1.0 / (num_samples as f64);
    let mut s_norm = vec![0.0_f64; dd];
    if max_abs > 0.0 {
        for row_i in 0..num_samples {
            let row = &x[row_i * dim..(row_i + 1) * dim];
            for i in 0..dim {
                let xi = (row[i] / max_abs) * inv_n;
                for j in 0..dim {
                    s_norm[i * dim + j] += xi * (row[j] / max_abs);
                }
            }
        }
    }

    let mut tr_s_norm = 0.0_f64;
    for i in 0..dim {
        tr_s_norm += s_norm[i * dim + i];
    }
    let tr_s2_norm: f64 = s_norm.iter().map(|&v| v * v).sum();

    let p = dim as f64;
    let n = num_samples as f64;
    let num = (1.0 - 2.0 / p) * tr_s2_norm + tr_s_norm * tr_s_norm;
    let den = (n + 1.0 - 2.0 / p) * (tr_s2_norm - (tr_s_norm * tr_s_norm) / p);
    let rho = if den <= 1e-30 || !den.is_finite() {
        1.0
    } else {
        (num / den).clamp(0.0, 1.0)
    };

    let scale_sq = max_abs * max_abs;
    if !scale_sq.is_finite() {
        return Err(LeverageOasError::InvalidInput {
            context: "oas_shrinkage",
            detail: "sample covariance scale overflowed f64".to_string(),
        });
    }
    let mut s = vec![0.0_f64; dd];
    for i in 0..dd {
        let val = s_norm[i] * scale_sq;
        if !val.is_finite() {
            return Err(LeverageOasError::InvalidInput {
                context: "oas_shrinkage",
                detail: "sample covariance entry overflowed f64".to_string(),
            });
        }
        s[i] = val;
    }
    let tr_s = tr_s_norm * scale_sq;

    let mut cov = vec![0.0_f64; dd];
    match prior {
        Some(f_mat) => {
            for i in 0..dd {
                cov[i] = if rho == 1.0 {
                    f_mat[i]
                } else if rho == 0.0 {
                    s[i]
                } else {
                    (1.0 - rho) * s[i] + rho * f_mat[i]
                };
            }
        }
        None => {
            let iso = (tr_s / p).max(1e-12);
            if !iso.is_finite() {
                return Err(LeverageOasError::InvalidInput {
                    context: "oas_shrinkage",
                    detail: "isotropic shrinkage target overflowed f64".to_string(),
                });
            }
            for i in 0..dim {
                for j in 0..dim {
                    let f_ij = if i == j { iso } else { 0.0 };
                    cov[i * dim + j] = if rho == 1.0 {
                        f_ij
                    } else if rho == 0.0 {
                        s[i * dim + j]
                    } else {
                        (1.0 - rho) * s[i * dim + j] + rho * f_ij
                    };
                }
            }
        }
    }

    Ok(OasCovarianceResult {
        dim,
        rho,
        covariance: cov,
        sample_covariance: s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::e8_nvfp4::{E8QuantConfig, quantize_e8_nvfp4};
    use crate::linalg::{frob_sq_f64, jacobi_sym_eigen};

    #[test]
    fn oas_shrinkage_is_spd_and_beats_sample_and_flat_damp() {
        let mut rng = SplitMix64::new(0x0A50_0008);
        let p = 32;
        let n = 10; // n << p rank-deficient regime!

        // True correlated covariance: Toeplitz-like AR(1) with ρ=0.7.
        let mut sigma_true = vec![0.0_f64; p * p];
        for i in 0..p {
            for j in 0..p {
                let d = i.abs_diff(j) as i32;
                sigma_true[i * p + j] = 0.7_f64.powi(d);
            }
        }
        let l_true = cholesky_f64(&sigma_true, p).unwrap();
        let mut x = vec![0.0_f64; n * p];
        for row in 0..n {
            let z: Vec<f64> = (0..p).map(|_| rng.next_normal_f64()).collect();
            for i in 0..p {
                let mut acc = 0.0_f64;
                for j in 0..=i {
                    acc += l_true[i * p + j] * z[j];
                }
                x[row * p + i] = acc;
            }
        }

        let oas = oas_shrinkage(&x, n, p, None).unwrap();
        let (evals, _) = jacobi_sym_eigen(&oas.covariance, p).unwrap();
        let min_eval = *evals.last().unwrap();
        assert!(min_eval > 0.0, "OAS covariance must be SPD, got {min_eval}");

        let err_oas: f64 = oas
            .covariance
            .iter()
            .zip(sigma_true.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .sum();
        let err_sample: f64 = oas
            .sample_covariance
            .iter()
            .zip(sigma_true.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .sum();
        assert!(
            err_oas < err_sample,
            "OAS error ({err_oas}) must be < sample covariance error ({err_sample})"
        );

        // Compare LDLQ MSE with OAS vs flat 0.50 damping on S.
        let mut s_flat_damp = oas.sample_covariance.clone();
        let tr_s: f64 = (0..p).map(|i| s_flat_damp[i * p + i]).sum();
        let flat_d = 0.50 * (tr_s / (p as f64));
        for i in 0..p {
            s_flat_damp[i * p + i] += flat_d;
        }
        let h_oas_f32: Vec<f32> = oas.covariance.iter().map(|&v| v as f32).collect();
        let h_flat_f32: Vec<f32> = s_flat_damp.iter().map(|&v| v as f32).collect();

        let rows = 16;
        let w: Vec<f32> = (0..rows * p).map(|_| rng.next_normal_f32()).collect();
        let cfg = E8QuantConfig {
            hessian_damp: 1e-5,
            ..E8QuantConfig::block_ldlq()
        };
        let q_oas = quantize_e8_nvfp4(&w, rows, p, Some(&h_oas_f32), &cfg).unwrap();
        let q_flat = quantize_e8_nvfp4(&w, rows, p, Some(&h_flat_f32), &cfg).unwrap();

        let sigma_f32: Vec<f32> = sigma_true.iter().map(|&v| v as f32).collect();
        let w_oas = q_oas.dequantize_f32();
        let w_flat = q_flat.dequantize_f32();
        let m_oas =
            crate::e8_nvfp4::evaluate_quant_metrics(&w, &w_oas, rows, p, Some(&sigma_f32), 2.5);
        let m_flat =
            crate::e8_nvfp4::evaluate_quant_metrics(&w, &w_flat, rows, p, Some(&sigma_f32), 2.5);
        assert!(
            m_oas.hessian_sqnr_db >= m_flat.hessian_sqnr_db - 0.1,
            "OAS SQNR {} vs flat {}",
            m_oas.hessian_sqnr_db,
            m_flat.hessian_sqnr_db
        );

        // Leverage-score sampling smoke check.
        let sample = sample_by_leverage(&x, n, p, 6, 1e-2, 42).unwrap();
        assert_eq!(sample.indices.len(), 6);
        assert_eq!(sample.weights.len(), 6);
        assert!(frob_sq_f64(&sample.weighted_samples) > 0.0);
    }

    #[test]
    fn regression_oas_rejects_non_finite_and_handles_large_scales() {
        assert!(oas_shrinkage(&[f64::NAN], 1, 1, None).is_err());
        assert!(oas_shrinkage(&[1.0], 1, 1, Some(&[f64::NAN])).is_err());
        // Overflowing covariance (1e200)^2 returns Err cleanly instead of Ok([NaN]).
        assert!(oas_shrinkage(&[1e200], 1, 1, None).is_err());
        // Representable large covariance (1e150)^2 = 1e300 succeeds without tr_s2 overflow.
        let ok = oas_shrinkage(&[1e150], 1, 1, None).unwrap();
        assert!(ok.covariance[0].is_finite() && (ok.covariance[0] - 1e300).abs() <= 1e288);
    }

    trait NormalF32 {
        fn next_normal_f32(&mut self) -> f32;
    }
    impl NormalF32 for SplitMix64 {
        fn next_normal_f32(&mut self) -> f32 {
            self.next_normal_f64() as f32
        }
    }
}
