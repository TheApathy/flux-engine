// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #13: Spectral `ΣΔ` (Sigma–Delta) Noise-Shaping Quantization Along `K`.
//!
//! Row-wise error feedback along input dimension `K`:
//! `u_k = w_k + α_1 e_{k-1} + α_2 e_{k-2}`, `q_k = Q(u_k)`, `e_k = u_k - q_k`,
//! pushing quantization noise out of high-energy low-frequency / principal Hessian
//! modes into low-energy high-frequency eigenmodes of `H`.

use thiserror::Error;

use crate::linalg::{checked_mat_len, matmul_f64, validate_sym_psd};

/// Errors raised by Sigma–Delta noise-shaping quantization.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SigmaDeltaError {
    /// Invalid matrix dimensions, bit width, or filter coefficients.
    #[error("invalid Sigma-Delta input: {0}")]
    InvalidInput(&'static str),
    /// Linear algebra / PSD validation error.
    #[error("Sigma-Delta linear algebra error: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Filter order for Sigma–Delta noise shaping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigmaDeltaOrder {
    /// Order 0 (memoryless RTN).
    Zero,
    /// First-order noise shaping (`α_1`).
    First,
    /// Second-order noise shaping (`α_1, α_2`).
    Second,
}

/// Stability-clamped filter coefficients `(α_1, α_2)` inside the Schur–Cohn stability triangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SigmaDeltaCoeffs {
    /// First-tap feedback weight `α_1`.
    pub alpha1: f64,
    /// Second-tap feedback weight `α_2`.
    pub alpha2: f64,
}

impl SigmaDeltaCoeffs {
    /// Construct and validate coefficients inside the Schur–Cohn stability triangle
    /// (`|α_2| < 1`, `α_1 + α_2 < 1`, `α_2 - α_1 < 1`) or mild `<= 1` boundary.
    ///
    /// # Errors
    /// Returns [`SigmaDeltaError::InvalidInput`] if non-finite or unstable.
    pub fn try_new(alpha1: f64, alpha2: f64) -> Result<Self, SigmaDeltaError> {
        if !alpha1.is_finite() || !alpha2.is_finite() {
            return Err(SigmaDeltaError::InvalidInput("non-finite coefficients"));
        }
        // Stability of z^2 - α_1 z - α_2: roots inside unit disk iff:
        // α_2 > -1, α_1 + α_2 <= 1, α_2 - α_1 <= 1.
        if alpha2 <= -1.0 || alpha1 + alpha2 >= 1.0 || alpha2 - alpha1 >= 1.0 {
            return Err(SigmaDeltaError::InvalidInput(
                "coefficients outside Schur-Cohn stability triangle",
            ));
        }
        Ok(Self { alpha1, alpha2 })
    }

    /// Default stable coefficients for `order`.
    #[must_use]
    pub const fn for_order(order: SigmaDeltaOrder) -> Self {
        match order {
            SigmaDeltaOrder::Zero => Self {
                alpha1: 0.0,
                alpha2: 0.0,
            },
            SigmaDeltaOrder::First => Self {
                alpha1: 0.85,
                alpha2: 0.0,
            },
            SigmaDeltaOrder::Second => Self {
                alpha1: 1.35,
                alpha2: -0.45,
            },
        }
    }
}

/// Output of Sigma–Delta quantization on an `[N, K]` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct SigmaDeltaOutput {
    /// Quantized reconstructed matrix `[N, K]`.
    pub quantized: Vec<f64>,
    /// Maximum absolute error state `max_{r,k} |e_{r,k}|` encountered.
    pub max_error_state: f64,
    /// Filter coefficients used.
    pub coeffs: SigmaDeltaCoeffs,
}

/// Quantize `w` (`[rows, cols]`) row-wise along `K` using uniform symmetric `bits`-bit
/// quantization with Sigma–Delta noise shaping.
///
/// # Errors
/// Returns [`SigmaDeltaError`] if shapes mismatch or `bits` is outside `2..=8`.
pub fn quantize_sigma_delta(
    w: &[f64],
    rows: usize,
    cols: usize,
    bits: u8,
    coeffs: SigmaDeltaCoeffs,
) -> Result<SigmaDeltaOutput, SigmaDeltaError> {
    let n_elems = checked_mat_len(rows, cols, "quantize_sigma_delta")?;
    if rows == 0 || cols == 0 || w.len() != n_elems || !(2..=8).contains(&bits) {
        return Err(SigmaDeltaError::InvalidInput(
            "invalid shape or bit width (expected 2..=8)",
        ));
    }
    if w.iter().any(|v| !v.is_finite()) || !coeffs.alpha1.is_finite() || !coeffs.alpha2.is_finite()
    {
        return Err(SigmaDeltaError::InvalidInput("non-finite weight entry"));
    }
    let qmax = ((1i32 << (bits - 1)) - 1) as f64;
    let mut quantized = vec![0.0_f64; rows * cols];
    let mut max_error_state = 0.0_f64;

    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let q_row = &mut quantized[r * cols..(r + 1) * cols];
        let amax = row.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        if amax == 0.0 {
            continue;
        }
        let scale = amax / qmax;
        if !scale.is_finite() || scale <= 0.0 {
            continue;
        }
        let clamp_e = 2.0 * scale;

        let mut e_prev1 = 0.0_f64;
        let mut e_prev2 = 0.0_f64;
        for c in 0..cols {
            let u = row[c] + coeffs.alpha1 * e_prev1 + coeffs.alpha2 * e_prev2;
            let q = if u == 0.0 {
                0.0
            } else {
                (u / scale).round().clamp(-qmax, qmax) * scale
            };
            let e = (u - q).clamp(-clamp_e, clamp_e);
            max_error_state = max_error_state.max(e.abs());
            q_row[c] = q;
            e_prev2 = e_prev1;
            e_prev1 = e;
        }
    }

    Ok(SigmaDeltaOutput {
        quantized,
        max_error_state,
        coeffs,
    })
}

/// Fit stability-constrained `(α_1, α_2)` minimizing `tr((Q - W) H (Q - W)^T)` for given `H`.
///
/// # Errors
/// Returns [`SigmaDeltaError`] on shape mismatch or invalid `bits`.
pub fn fit_h_spectral_sigma_delta(
    w: &[f64],
    h: &[f64],
    rows: usize,
    cols: usize,
    bits: u8,
    order: SigmaDeltaOrder,
) -> Result<SigmaDeltaOutput, SigmaDeltaError> {
    let n_elems = checked_mat_len(rows, cols, "fit_h_spectral_sigma_delta")?;
    let kk = checked_mat_len(cols, cols, "fit_h_spectral_sigma_delta")?;
    if rows == 0 || cols == 0 || w.len() != n_elems || h.len() != kk {
        return Err(SigmaDeltaError::InvalidInput("shape mismatch"));
    }
    if w.iter().any(|v| !v.is_finite()) {
        return Err(SigmaDeltaError::InvalidInput("non-finite weight entry"));
    }
    validate_sym_psd(h, cols, "fit_h_spectral_sigma_delta")?;
    if matches!(order, SigmaDeltaOrder::Zero) {
        return quantize_sigma_delta(w, rows, cols, bits, SigmaDeltaCoeffs::for_order(order));
    }

    let mut candidates = Vec::new();
    match order {
        SigmaDeltaOrder::Zero => {}
        SigmaDeltaOrder::First => {
            for i in -9..=9 {
                let a1 = f64::from(i) * 0.1;
                if let Ok(c) = SigmaDeltaCoeffs::try_new(a1, 0.0) {
                    candidates.push(c);
                }
            }
        }
        SigmaDeltaOrder::Second => {
            for i in -8..=16 {
                let a1 = f64::from(i) * 0.1;
                for j in -8..=4 {
                    let a2 = f64::from(j) * 0.1;
                    if let Ok(c) = SigmaDeltaCoeffs::try_new(a1, a2) {
                        candidates.push(c);
                    }
                }
            }
        }
    }

    let mut best_err = f64::INFINITY;
    let mut best_out =
        quantize_sigma_delta(w, rows, cols, bits, SigmaDeltaCoeffs::for_order(order))?;
    for c in candidates {
        let out = quantize_sigma_delta(w, rows, cols, bits, c)?;
        let err = h_weighted_mse(w, &out.quantized, h, rows, cols);
        if err < best_err {
            best_err = err;
            best_out = out;
        }
    }
    Ok(best_out)
}

/// Compute `tr((Q - W) H (Q - W)^T)`.
///
/// Returns `0.0` for empty `0`-sized matrices and `f64::INFINITY` if slice lengths mismatch `(rows, cols)`.
#[must_use]
pub fn h_weighted_mse(w: &[f64], q: &[f64], h: &[f64], rows: usize, cols: usize) -> f64 {
    let (Some(n_elems), Some(hh)) = (rows.checked_mul(cols), cols.checked_mul(cols)) else {
        return f64::INFINITY;
    };
    if w.len() != n_elems || q.len() != n_elems || h.len() != hh {
        return f64::INFINITY;
    }
    if n_elems == 0 {
        return 0.0;
    }
    let diff: Vec<f64> = q.iter().zip(w.iter()).map(|(&a, &b)| a - b).collect();
    let eh = matmul_f64(&diff, h, rows, cols, cols);
    diff.iter().zip(eh.iter()).map(|(&e, &v)| e * v).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    #[test]
    fn sigma_delta_reduces_low_freq_h_error_with_bounded_state() {
        let mut rng = SplitMix64::new(0x5D_0013);
        let rows = 16;
        let cols = 64;
        // Smooth / correlated input Hessian H (low-frequency AR(1) along K with ρ=0.92).
        let mut h = vec![0.0_f64; cols * cols];
        for i in 0..cols {
            for j in 0..cols {
                h[i * cols + j] = 0.92_f64.powi(i.abs_diff(j) as i32);
            }
        }
        let w: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal_f64()).collect();

        let rtn = quantize_sigma_delta(
            &w,
            rows,
            cols,
            3,
            SigmaDeltaCoeffs::for_order(SigmaDeltaOrder::Zero),
        )
        .unwrap();
        let sd1 =
            fit_h_spectral_sigma_delta(&w, &h, rows, cols, 3, SigmaDeltaOrder::First).unwrap();
        let sd2 =
            fit_h_spectral_sigma_delta(&w, &h, rows, cols, 3, SigmaDeltaOrder::Second).unwrap();

        let err_rtn = h_weighted_mse(&w, &rtn.quantized, &h, rows, cols);
        let err_sd1 = h_weighted_mse(&w, &sd1.quantized, &h, rows, cols);
        let err_sd2 = h_weighted_mse(&w, &sd2.quantized, &h, rows, cols);

        assert!(sd1.max_error_state.is_finite() && sd1.max_error_state < 10.0);
        assert!(sd2.max_error_state.is_finite() && sd2.max_error_state < 10.0);
        assert!(err_sd1 < err_rtn, "err_sd1={err_sd1} vs err_rtn={err_rtn}");
        assert!(err_sd2 < err_rtn, "err_sd2={err_sd2} vs err_rtn={err_rtn}");

        assert!(
            quantize_sigma_delta(
                &[1.0, f64::NAN, 0.0, 1.0],
                2,
                2,
                3,
                SigmaDeltaCoeffs::for_order(SigmaDeltaOrder::First),
            )
            .is_err()
        );
        assert!(
            fit_h_spectral_sigma_delta(
                &[1.0; 4],
                &[-1.0, 0.0, 0.0, 1.0],
                2,
                2,
                3,
                SigmaDeltaOrder::First,
            )
            .is_err()
        );
    }

    #[test]
    fn regression_sigma_delta_subnormal_and_h_mse_bounds() {
        let out = quantize_sigma_delta(
            &[0.0, 1e-320],
            1,
            2,
            8,
            SigmaDeltaCoeffs::for_order(SigmaDeltaOrder::First),
        )
        .unwrap();
        assert!(
            out.quantized.iter().all(|v| v.is_finite()),
            "out={:?}",
            out.quantized
        );
        assert_eq!(out.quantized[0], 0.0);
        assert!(out.quantized[1] > 0.0);

        assert!(h_weighted_mse(&[1.0; 4], &[2.0; 4], &[1.0; 1], 2, 2).is_infinite());
    }
}
