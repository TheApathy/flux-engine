// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #20: Global ADMM / Proximal-Splitting Discrete Quantization.
//!
//! Solves `min_{Q ∈ Q_set} tr((Q - W) H (Q - W)^T)` on row-major `[N, K]` matrices via
//! Alternating Direction Method of Multipliers:
//! 1. `Z^{(k+1)} = (W H + ρ (Q^{(k)} - U^{(k)})) (H + ρ I)^{-1}` (precomputed Cholesky)
//! 2. `Q^{(k+1)} = Π_Q(Z^{(k+1)} + U^{(k)})`
//! 3. `U^{(k+1)} = U^{(k)} + Z^{(k+1)} - Q^{(k+1)}`

use thiserror::Error;

use crate::linalg::{cholesky_f64, cholesky_solve_right, matmul_f64, validate_sym_psd};

/// Errors produced by ADMM discrete quantization.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AdmmError {
    /// Invalid matrix dimensions, buffer lengths, or hyperparameters.
    #[error("invalid ADMM input: {0}")]
    InvalidInput(&'static str),
    /// Cholesky factorization of `H + ρ I` failed.
    #[error("linear algebra error in ADMM: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Hyperparameters for [`solve_admm_with_init`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmmConfig {
    /// Initial proximal penalty parameter `ρ > 0`.
    pub rho: f64,
    /// Multiplicative continuation factor applied to `ρ` each step (`>= 1.0`, `1.0` = constant `ρ`).
    pub rho_growth: f64,
    /// Number of ADMM iterations.
    pub iters: usize,
}

impl AdmmConfig {
    /// Constant-penalty ADMM configuration (`rho_growth = 1.0`).
    #[must_use]
    pub const fn constant(rho: f64, iters: usize) -> Self {
        Self {
            rho,
            rho_growth: 1.0,
            iters,
        }
    }
}

/// Result of ADMM quantization on an `[N, K]` weight matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmmQuantResult {
    /// Best quantized matrix `Q*` (`[N, K]`, row-major) under `tr((Q - W) H (Q - W)^T)`.
    pub quantized: Vec<f64>,
    /// Initial `H`-weighted MSE before ADMM iterations.
    pub initial_h_mse: f64,
    /// Final/best `H`-weighted MSE after ADMM iterations.
    pub best_h_mse: f64,
    /// `H`-weighted MSE history per iteration.
    pub history_h_mse: Vec<f64>,
}

/// Evaluate Hessian-weighted MSE `tr((Q - W) H (Q - W)^T)`.
///
/// Returns `0.0` for empty `0`-sized matrices and `f64::INFINITY` if slice lengths mismatch `(rows, cols)`.
#[must_use]
pub fn hessian_mse(w: &[f64], q: &[f64], h: &[f64], rows: usize, cols: usize) -> f64 {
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

/// Per-row uniform symmetric `bits`-bit projection `Π_Q(X)` with precomputed per-row scales.
///
/// # Errors
/// Returns [`AdmmError::InvalidInput`] if dimensions mismatch, `bits` is not in `2..=8`,
/// or `x` / `row_scales` contain non-finite values.
pub fn project_per_row_uniform(
    x: &[f64],
    row_scales: &[f64],
    rows: usize,
    cols: usize,
    bits: u8,
) -> Result<Vec<f64>, AdmmError> {
    if !(2..=8).contains(&bits) {
        return Err(AdmmError::InvalidInput("bits must be in 2..=8"));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(AdmmError::InvalidInput("dimension overflow"))?;
    if rows == 0 || cols == 0 || x.len() != expected || row_scales.len() != rows {
        return Err(AdmmError::InvalidInput("projection shape mismatch"));
    }
    if x.iter().any(|v| !v.is_finite()) || row_scales.iter().any(|v| !v.is_finite()) {
        return Err(AdmmError::InvalidInput("non-finite projection input"));
    }
    let qmax = ((1i32 << (bits - 1)) - 1) as f64;
    let mut out = vec![0.0_f64; expected];
    for (r, &s) in row_scales.iter().enumerate() {
        if s <= 0.0 {
            continue;
        }
        let src = &x[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = if v == 0.0 {
                0.0
            } else {
                (v / s).round().clamp(-qmax, qmax) * s
            };
        }
    }
    Ok(out)
}

/// Compute per-row symmetric quantization scales from `W` (`max_c |W_{rc}| / qmax`).
///
/// # Errors
/// Returns [`AdmmError::InvalidInput`] if dimensions mismatch, `bits` is not in `2..=8`,
/// or `w` contains non-finite values.
pub fn compute_row_scales(
    w: &[f64],
    rows: usize,
    cols: usize,
    bits: u8,
) -> Result<Vec<f64>, AdmmError> {
    if !(2..=8).contains(&bits) {
        return Err(AdmmError::InvalidInput("bits must be in 2..=8"));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(AdmmError::InvalidInput("dimension overflow"))?;
    if rows == 0 || cols == 0 || w.len() != expected {
        return Err(AdmmError::InvalidInput("compute_row_scales shape mismatch"));
    }
    if w.iter().any(|v| !v.is_finite()) {
        return Err(AdmmError::InvalidInput("non-finite weight entry"));
    }
    let qmax = ((1i32 << (bits - 1)) - 1) as f64;
    Ok((0..rows)
        .map(|r| {
            let amax = w[r * cols..(r + 1) * cols]
                .iter()
                .fold(0.0_f64, |a, &v| a.max(v.abs()));
            if amax == 0.0 { 1.0 } else { amax / qmax }
        })
        .collect())
}

/// Run ADMM with a caller-provided discrete projection operator `project_fn` and optional `q_init`.
///
/// # Errors
/// Returns [`AdmmError`] if dimensions mismatch, inputs are non-finite, `H` is not symmetric PSD,
/// `cfg.rho <= 0.0`, `project_fn` returns mismatched length, or `H + ρ I` is not SPD.
pub fn solve_admm_with_init<F>(
    w: &[f64],
    h: &[f64],
    rows: usize,
    cols: usize,
    cfg: AdmmConfig,
    q_init: Option<&[f64]>,
    mut project_fn: F,
) -> Result<AdmmQuantResult, AdmmError>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let n_elems = rows
        .checked_mul(cols)
        .ok_or(AdmmError::InvalidInput("matrix dimension overflow"))?;
    let hh = cols
        .checked_mul(cols)
        .ok_or(AdmmError::InvalidInput("Hessian dimension overflow"))?;
    if rows == 0 || cols == 0 || w.len() != n_elems || h.len() != hh {
        return Err(AdmmError::InvalidInput("matrix or Hessian shape mismatch"));
    }
    if w.iter().any(|v| !v.is_finite()) {
        return Err(AdmmError::InvalidInput("non-finite weight entry"));
    }
    validate_sym_psd(h, cols, "solve_admm_with_init")?;
    if let Some(qi) = q_init
        && (qi.len() != n_elems || qi.iter().any(|v| !v.is_finite()))
    {
        return Err(AdmmError::InvalidInput("invalid q_init"));
    }
    if !cfg.rho.is_finite() || cfg.rho <= 0.0 || !cfg.rho_growth.is_finite() || cfg.rho_growth < 1.0
    {
        return Err(AdmmError::InvalidInput(
            "rho must be > 0 and rho_growth >= 1.0",
        ));
    }

    let wh = matmul_f64(w, h, rows, cols, cols);
    let mut cur_rho = cfg.rho;
    let build_chol = |r_val: f64| -> Result<Vec<f64>, AdmmError> {
        let mut h_rho = h.to_vec();
        for i in 0..cols {
            h_rho[i * cols + i] += r_val;
        }
        Ok(cholesky_f64(&h_rho, cols)?)
    };
    let mut chol = build_chol(cur_rho)?;

    let mut q = match q_init {
        Some(qi) => qi.to_vec(),
        None => project_fn(w),
    };
    if q.len() != n_elems || q.iter().any(|v| !v.is_finite()) {
        return Err(AdmmError::InvalidInput(
            "project_fn returned invalid buffer",
        ));
    }
    let initial_h_mse = hessian_mse(w, &q, h, rows, cols);
    let mut best_q = q.clone();
    let mut best_h_mse = initial_h_mse;
    let mut history_h_mse = Vec::with_capacity(cfg.iters);
    let mut u = vec![0.0_f64; n_elems];
    let mut rhs = vec![0.0_f64; n_elems];
    let mut v_in = vec![0.0_f64; n_elems];

    for iter in 0..cfg.iters {
        if iter > 0 && cfg.rho_growth > 1.0 {
            cur_rho *= cfg.rho_growth;
            chol = build_chol(cur_rho)?;
        }
        for i in 0..n_elems {
            rhs[i] = wh[i] + cur_rho * (q[i] - u[i]);
        }
        let z = cholesky_solve_right(&chol, &rhs, rows, cols);
        for i in 0..n_elems {
            v_in[i] = z[i] + u[i];
        }
        q = project_fn(&v_in);
        if q.len() != n_elems || q.iter().any(|v| !v.is_finite()) {
            return Err(AdmmError::InvalidInput(
                "project_fn returned invalid buffer",
            ));
        }
        for i in 0..n_elems {
            u[i] += z[i] - q[i];
        }
        let err = hessian_mse(w, &q, h, rows, cols);
        history_h_mse.push(err);
        if err < best_h_mse {
            best_h_mse = err;
            best_q.copy_from_slice(&q);
        }
    }

    Ok(AdmmQuantResult {
        quantized: best_q,
        initial_h_mse,
        best_h_mse,
        history_h_mse,
    })
}

/// Run ADMM with a caller-provided discrete projection operator `project_fn`.
///
/// # Errors
/// Returns [`AdmmError`] if dimensions mismatch, `rho <= 0.0`, or `H + ρ I` is not SPD.
pub fn solve_admm_with_projector<F>(
    w: &[f64],
    h: &[f64],
    rows: usize,
    cols: usize,
    rho: f64,
    iters: usize,
    project_fn: F,
) -> Result<AdmmQuantResult, AdmmError>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    solve_admm_with_init(
        w,
        h,
        rows,
        cols,
        AdmmConfig::constant(rho, iters),
        None,
        project_fn,
    )
}

/// Convenience ADMM solver for per-row uniform symmetric `bits`-bit quantization (`bits ∈ 2..=8`).
///
/// # Errors
/// Returns [`AdmmError`] if inputs are invalid.
pub fn solve_admm_uniform(
    w: &[f64],
    h: &[f64],
    rows: usize,
    cols: usize,
    bits: u8,
    rho: f64,
    iters: usize,
) -> Result<AdmmQuantResult, AdmmError> {
    let scales = compute_row_scales(w, rows, cols, bits)?;
    solve_admm_with_init(
        w,
        h,
        rows,
        cols,
        AdmmConfig::constant(rho, iters),
        None,
        |x| project_per_row_uniform(x, &scales, rows, cols, bits).unwrap_or_default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice_polish::babai_ldlq_init;
    use crate::linalg::SplitMix64;

    #[test]
    fn admm_strictly_improves_over_one_pass_ldlq_on_ill_conditioned_hessian() {
        let mut rng = SplitMix64::new(0xAD44_0020);
        let rows = 12;
        let cols = 24;

        // Ill-conditioned Toeplitz Hessian H_{ij} = 0.92^{|i-j|} (cond > 50) where
        // greedy left-to-right LDLQ accumulates clamping/horizon error.
        let mut h = vec![0.0_f64; cols * cols];
        for i in 0..cols {
            for j in 0..cols {
                h[i * cols + j] = 0.92_f64.powi(i.abs_diff(j) as i32);
            }
            h[i * cols + i] += 1e-3;
        }
        let tr_h: f64 = (0..cols).map(|i| h[i * cols + i]).sum();

        let w: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal_f64()).collect();
        let scales = compute_row_scales(&w, rows, cols, 2).unwrap();

        // One-pass Babai/LDLQ baseline at 2-bit (where greedy error feedback saturates).
        let q_ldlq = babai_ldlq_init(&w, &h, &scales, rows, cols, 2).unwrap();
        let mse_ldlq = hessian_mse(&w, &q_ldlq, &h, rows, cols);

        // Continuation ADMM (ρ < H_{jj} initially so dual U explores across barriers,
        // then anneals upward) refining LDLQ at 2-bit.
        let rho0 = (tr_h / (cols as f64)) * 0.45;
        let admm_res = solve_admm_with_init(
            &w,
            &h,
            rows,
            cols,
            AdmmConfig {
                rho: rho0,
                rho_growth: 1.025,
                iters: 80,
            },
            Some(&q_ldlq),
            |x| project_per_row_uniform(x, &scales, rows, cols, 2).unwrap(),
        )
        .unwrap();

        assert!(
            admm_res.best_h_mse < mse_ldlq,
            "ADMM H-MSE ({}) must be strictly < one-pass LDLQ ({mse_ldlq})",
            admm_res.best_h_mse
        );

        // Reject invalid bits, NaN, asymmetric/non-PSD Hessian, and mismatched project_fn output.
        assert!(compute_row_scales(&w, rows, cols, 0).is_err());
        assert!(project_per_row_uniform(&w, &scales, rows, cols, 9).is_err());
        assert!(
            solve_admm_uniform(
                &[f64::NAN, 1.0, 1.0, 1.0],
                &[1.0, 0.0, 0.0, 1.0],
                2,
                2,
                3,
                1.0,
                2
            )
            .is_err()
        );
        assert!(solve_admm_uniform(&[1.0; 4], &[1.0, 0.5, 0.0, 1.0], 2, 2, 3, 1.0, 2).is_err());
        assert!(
            solve_admm_with_init(
                &[1.0; 4],
                &[1.0, 0.0, 0.0, 1.0],
                2,
                2,
                AdmmConfig::constant(1.0, 2),
                None,
                |_| vec![0.0; 2]
            )
            .is_err()
        );
    }

    #[test]
    fn regression_hessian_mse_bounds_and_subnormal_projection() {
        // Short h must not panic OOB.
        assert!(hessian_mse(&[1.0; 4], &[2.0; 4], &[1.0; 1], 2, 2).is_infinite());

        // Subnormal scale must not produce 0.0 * Inf = NaN.
        let proj = project_per_row_uniform(&[0.0], &[1e-320], 1, 1, 4).unwrap();
        assert_eq!(proj, vec![0.0]);
        let res = solve_admm_uniform(&[0.0, 1e-310], &[1.0, 0.0, 0.0, 1.0], 1, 2, 8, 1.0, 2)
            .expect("subnormal ADMM");
        assert!(res.quantized.iter().all(|v| v.is_finite()));
    }
}
