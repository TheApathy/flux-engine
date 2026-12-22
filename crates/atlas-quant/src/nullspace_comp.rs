// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #5: Recurrent-State & Cross-Layer Nullspace Compensation.
//!
//! Fits post-quantization diagonal scale compensation `s` minimizing
//! `||W_hat diag(s) X - Y_ref||_F^2 + λ ||s - 1||_2^2` via exact SPD Schur-product
//! linear solve, and aligns GDN slow-decay eigenmodes `(δ A_log, δ b_dt)` for
//! `α_t = exp(-exp(A_log) * softplus(u_t + b_dt))`.

use thiserror::Error;

use crate::linalg::{cholesky_f64, cholesky_solve_vec, matmul_f64, transpose_f64};

/// Errors returned by nullspace & GDN eigenmode compensation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum NullspaceCompError {
    /// Input dimensions are zero or mismatched.
    #[error("invalid nullspace compensation shape for {context}: {detail}")]
    InvalidShape {
        /// Context string.
        context: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Invalid scalar hyperparameter.
    #[error("invalid parameter `{0}`")]
    InvalidParameter(&'static str),
    /// Linear algebra error.
    #[error("linear solve failed: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Fitted GDN slow-decay parameter compensation `(a_log, dt_bias)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnDecayAlignment {
    /// Updated `A_log` parameter.
    pub a_log: f64,
    /// Updated `dt_bias` parameter.
    pub dt_bias: f64,
    /// Mean squared decay-factor error before alignment.
    pub initial_mse: f64,
    /// Mean squared decay-factor error after alignment.
    pub final_mse: f64,
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Evaluate GDN scalar decay `α(u; a_log, dt_bias) = exp(-exp(a_log) * softplus(u + dt_bias))`.
#[inline]
#[must_use]
pub fn gdn_decay_alpha(u: f64, a_log: f64, dt_bias: f64) -> f64 {
    let g = a_log.clamp(-20.0, 20.0).exp();
    let sp = softplus(u + dt_bias);
    (-g * sp).exp()
}

/// Solve `min_s ||W_hat diag(s) X - Y_ref||_F^2 + ridge * ||s - 1||_2^2`.
///
/// Shapes:
/// - `w_hat`: `[rows, cols]` row-major
/// - `x`: `[cols, num_samples]` row-major
/// - `y_ref`: `[rows, num_samples]` row-major
///
/// # Errors
/// Returns [`NullspaceCompError`] if shapes mismatch or `ridge <= 0.0`.
pub fn solve_ridge_nullspace_scales(
    w_hat: &[f64],
    x: &[f64],
    y_ref: &[f64],
    rows: usize,
    cols: usize,
    num_samples: usize,
    ridge: f64,
) -> Result<Vec<f64>, NullspaceCompError> {
    if rows == 0 || cols == 0 || num_samples == 0 {
        return Err(NullspaceCompError::InvalidShape {
            context: "solve_ridge_nullspace_scales",
            detail: format!("rows={rows}, cols={cols}, num_samples={num_samples}"),
        });
    }
    let expected_w = rows
        .checked_mul(cols)
        .ok_or_else(|| NullspaceCompError::InvalidShape {
            context: "solve_ridge_nullspace_scales",
            detail: format!("w_hat dimension overflow {rows}x{cols}"),
        })?;
    let expected_x =
        cols.checked_mul(num_samples)
            .ok_or_else(|| NullspaceCompError::InvalidShape {
                context: "solve_ridge_nullspace_scales",
                detail: format!("x dimension overflow {cols}x{num_samples}"),
            })?;
    let expected_y =
        rows.checked_mul(num_samples)
            .ok_or_else(|| NullspaceCompError::InvalidShape {
                context: "solve_ridge_nullspace_scales",
                detail: format!("y_ref dimension overflow {rows}x{num_samples}"),
            })?;
    let expected_a = cols
        .checked_mul(cols)
        .ok_or_else(|| NullspaceCompError::InvalidShape {
            context: "solve_ridge_nullspace_scales",
            detail: format!("gram dimension overflow {cols}x{cols}"),
        })?;
    if w_hat.len() != expected_w || x.len() != expected_x || y_ref.len() != expected_y {
        return Err(NullspaceCompError::InvalidShape {
            context: "solve_ridge_nullspace_scales",
            detail: format!(
                "w_hat={}, x={}, y_ref={}",
                w_hat.len(),
                x.len(),
                y_ref.len()
            ),
        });
    }
    if !ridge.is_finite() || ridge <= 0.0 {
        return Err(NullspaceCompError::InvalidParameter("ridge"));
    }
    if w_hat.iter().any(|v| !v.is_finite()) {
        return Err(NullspaceCompError::InvalidParameter("w_hat"));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(NullspaceCompError::InvalidParameter("x"));
    }
    if y_ref.iter().any(|v| !v.is_finite()) {
        return Err(NullspaceCompError::InvalidParameter("y_ref"));
    }

    let wt = transpose_f64(w_hat, rows, cols);
    let wtw = matmul_f64(&wt, w_hat, cols, rows, cols); // [K, K]
    let xt = transpose_f64(x, cols, num_samples);
    let xxt = matmul_f64(x, &xt, cols, num_samples, cols); // [K, K]
    let wty = matmul_f64(&wt, y_ref, cols, rows, num_samples); // [K, M]

    // Hessian A = (W^T W) ⊙ (X X^T) + ridge * I (SPD by Schur product theorem).
    let mut a = vec![0.0_f64; expected_a];
    let mut rhs = vec![0.0_f64; cols];
    for i in 0..cols {
        for j in 0..cols {
            let mut v = wtw[i * cols + j] * xxt[i * cols + j];
            if i == j {
                v += ridge;
            }
            a[i * cols + j] = v;
        }
        let mut diag_wtyxt = 0.0_f64;
        let wty_row = &wty[i * num_samples..(i + 1) * num_samples];
        let x_row = &x[i * num_samples..(i + 1) * num_samples];
        for (&a_im, &x_im) in wty_row.iter().zip(x_row.iter()) {
            diag_wtyxt += a_im * x_im;
        }
        rhs[i] = diag_wtyxt + ridge;
    }

    let chol = cholesky_f64(&a, cols)?;
    Ok(cholesky_solve_vec(&chol, &rhs, cols))
}

/// Align GDN decay parameters `(a_log, dt_bias)` on calibration sequence `u_quant` vs `alpha_ref`.
///
/// Uses damped Gauss-Newton steps to minimize `mean_t (α(u_quant[t]; a_log, dt_bias) - alpha_ref[t])^2`.
///
/// # Errors
/// Returns [`NullspaceCompError`] on empty or mismatched input sequences.
pub fn align_gdn_decay_eigenmodes(
    u_quant: &[f64],
    alpha_ref: &[f64],
    init_a_log: f64,
    init_dt_bias: f64,
    iters: usize,
) -> Result<GdnDecayAlignment, NullspaceCompError> {
    if u_quant.is_empty() || u_quant.len() != alpha_ref.len() {
        return Err(NullspaceCompError::InvalidShape {
            context: "align_gdn_decay_eigenmodes",
            detail: format!("u_quant={}, alpha_ref={}", u_quant.len(), alpha_ref.len()),
        });
    }
    if !init_a_log.is_finite() || !init_dt_bias.is_finite() {
        return Err(NullspaceCompError::InvalidParameter("init_params"));
    }
    if u_quant.iter().any(|v| !v.is_finite()) {
        return Err(NullspaceCompError::InvalidParameter("u_quant"));
    }
    if alpha_ref.iter().any(|v| !v.is_finite()) {
        return Err(NullspaceCompError::InvalidParameter("alpha_ref"));
    }

    let n = u_quant.len() as f64;
    let eval_mse = |al: f64, db: f64| -> f64 {
        let mut s = 0.0_f64;
        for (&u, &aref) in u_quant.iter().zip(alpha_ref.iter()) {
            let d = gdn_decay_alpha(u, al, db) - aref;
            s += d * d;
        }
        s / n
    };

    let initial_mse = eval_mse(init_a_log, init_dt_bias);
    let mut a_log = init_a_log;
    let mut dt_bias = init_dt_bias;
    let mut cur_mse = initial_mse;
    let damp = 1e-4;

    for _ in 0..iters {
        let mut j00 = damp;
        let mut j01 = 0.0_f64;
        let mut j11 = damp;
        let mut g0 = 0.0_f64;
        let mut g1 = 0.0_f64;

        let g_exp = a_log.clamp(-20.0, 20.0).exp();
        for (&u, &aref) in u_quant.iter().zip(alpha_ref.iter()) {
            let z = u + dt_bias;
            let sp = softplus(z);
            let sig = sigmoid(z);
            let alpha = (-g_exp * sp).exp();
            let err = alpha - aref;
            let (da, db) = if alpha == 0.0 || !sp.is_finite() {
                (0.0, 0.0)
            } else {
                (-alpha * g_exp * sp, -alpha * g_exp * sig)
            };
            j00 += da * da;
            j01 += da * db;
            j11 += db * db;
            g0 += da * err;
            g1 += db * err;
        }

        let det = j00 * j11 - j01 * j01;
        if !det.is_finite() || det.abs() < 1e-18 {
            break;
        }
        let step_a = -(j11 * g0 - j01 * g1) / det;
        let step_b = -(-j01 * g0 + j00 * g1) / det;
        if !step_a.is_finite() || !step_b.is_finite() {
            break;
        }

        let mut scale = 1.0_f64;
        let mut improved = false;
        for _ in 0..10 {
            let na = a_log + scale * step_a;
            let nb = dt_bias + scale * step_b;
            let nmse = eval_mse(na, nb);
            if nmse < cur_mse {
                a_log = na;
                dt_bias = nb;
                cur_mse = nmse;
                improved = true;
                break;
            }
            scale *= 0.5;
        }
        if !improved {
            break;
        }
    }

    Ok(GdnDecayAlignment {
        a_log,
        dt_bias,
        initial_mse,
        final_mse: cur_mse,
    })
}

/// Simulate scalar 1D linear recurrence `h_t = α_t h_{t-1} + v_t` over `T` steps.
#[must_use]
pub fn simulate_gdn_recurrence(alphas: &[f64], inputs: &[f64]) -> Vec<f64> {
    let mut states = Vec::with_capacity(alphas.len().min(inputs.len()));
    let mut h = 0.0_f64;
    for (&a, &v) in alphas.iter().zip(inputs.iter()) {
        h = a * h + v;
        states.push(h);
    }
    states
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    #[test]
    fn nullspace_and_gdn_alignment_improve_hidden_trajectory() {
        let mut rng = SplitMix64::new(0x6D4_0005);
        let rows = 8;
        let cols = 12;
        let m = 48;
        let w_true: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal_f64()).collect();
        // Quantized weight with systematic attenuation across columns.
        let w_hat: Vec<f64> = w_true.iter().map(|&v| (v * 2.0).round() * 0.45).collect();
        let x: Vec<f64> = (0..cols * m).map(|_| rng.next_normal_f64()).collect();
        let y_ref = matmul_f64(&w_true, &x, rows, cols, m);
        let y_before = matmul_f64(&w_hat, &x, rows, cols, m);

        let s = solve_ridge_nullspace_scales(&w_hat, &x, &y_ref, rows, cols, m, 1e-2).unwrap();
        let mut w_comp = w_hat.clone();
        for r in 0..rows {
            for c in 0..cols {
                w_comp[r * cols + c] *= s[c];
            }
        }
        let y_after = matmul_f64(&w_comp, &x, rows, cols, m);
        let err_before: f64 = y_before
            .iter()
            .zip(y_ref.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .sum();
        let err_after: f64 = y_after
            .iter()
            .zip(y_ref.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .sum();
        assert!(err_after < err_before);

        // 256-token GDN slow-decay alignment test.
        let t_len = 256;
        let u_true: Vec<f64> = (0..t_len).map(|_| rng.next_normal_f64() * 0.5).collect();
        let u_quant: Vec<f64> = u_true.iter().map(|&u| u * 0.85 - 0.25).collect();
        let a_log_true = -2.2_f64;
        let dt_bias_true = -1.0_f64;
        let alpha_ref: Vec<f64> = u_true
            .iter()
            .map(|&u| gdn_decay_alpha(u, a_log_true, dt_bias_true))
            .collect();
        let alpha_before: Vec<f64> = u_quant
            .iter()
            .map(|&u| gdn_decay_alpha(u, a_log_true, dt_bias_true))
            .collect();

        let aligned =
            align_gdn_decay_eigenmodes(&u_quant, &alpha_ref, a_log_true, dt_bias_true, 25).unwrap();
        assert!(aligned.final_mse < aligned.initial_mse);

        let alpha_after: Vec<f64> = u_quant
            .iter()
            .map(|&u| gdn_decay_alpha(u, aligned.a_log, aligned.dt_bias))
            .collect();
        let seq_in: Vec<f64> = (0..t_len).map(|t| ((t as f64) * 0.1).sin()).collect();
        let h_ref = simulate_gdn_recurrence(&alpha_ref, &seq_in);
        let h_before = simulate_gdn_recurrence(&alpha_before, &seq_in);
        let h_after = simulate_gdn_recurrence(&alpha_after, &seq_in);

        let cos_sim = |a: &[f64], b: &[f64]| -> f64 {
            let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            let na: f64 = a.iter().map(|&x| x * x).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| x * x).sum::<f64>().sqrt();
            dot / (na * nb)
        };
        assert!(cos_sim(&h_after, &h_ref) > cos_sim(&h_before, &h_ref));
    }

    #[test]
    fn regression_nullspace_rejects_non_finite_and_handles_extreme_gdn_inputs() {
        assert!(solve_ridge_nullspace_scales(&[1.0], &[1.0], &[f64::NAN], 1, 1, 1, 1e-4).is_err());
        assert!(align_gdn_decay_eigenmodes(&[0.0], &[f64::NAN], 0.0, 0.0, 5).is_err());

        let aligned = align_gdn_decay_eigenmodes(&[1e308], &[0.5], 0.0, 1e308, 2).unwrap();
        assert!(aligned.a_log.is_finite());
        assert!(aligned.dt_bias.is_finite());
        assert!(aligned.initial_mse.is_finite() && aligned.final_mse.is_finite());
    }
}
