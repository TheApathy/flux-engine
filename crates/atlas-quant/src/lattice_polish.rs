// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #21: Babai + Cyclic Coordinate Descent (CCD) & Pairwise 2-Opt Lattice Polishing.
//!
//! Post-quantization polishing on row-major `[N, K]` integer-grid matrices (`Q_{r,c} = s_r * z_{r,c}`):
//! 1. Babai nearest-plane (`LDL` backward error feedback) initialization,
//! 2. Exact `O(K)` incremental-gradient CCD 1-opt using `g = (Q - W) H`,
//! 3. Pairwise 2-opt `(+1/-1)` moves on top-Fisher columns accepting iff `Δ < 0`.

use thiserror::Error;

use crate::admm::hessian_mse;
use crate::linalg::{checked_mat_len, matmul_f64, validate_sym_psd};

/// Errors raised by Babai / CCD / 2-opt lattice polishing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PolishError {
    /// Invalid dimensions, bit width, or non-SPD Hessian.
    #[error("invalid lattice polish input: {0}")]
    InvalidInput(&'static str),
    /// Linear algebra / PSD validation error.
    #[error("lattice polish linear algebra error: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Configuration for [`polish_ccd_and_2opt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolishConfig {
    /// Symmetric integer grid bit width (`2..=8`).
    pub bits: u8,
    /// Maximum cyclic coordinate descent sweeps (`1-opt`).
    pub ccd_sweeps: usize,
    /// Number of top-Fisher columns (by `H_{ii}`) evaluated in pairwise `2-opt`.
    pub top_fisher_cols: usize,
}

impl Default for PolishConfig {
    fn default() -> Self {
        Self {
            bits: 3,
            ccd_sweeps: 6,
            top_fisher_cols: 12,
        }
    }
}

/// Output of Babai + CCD + 2-opt polishing.
#[derive(Debug, Clone, PartialEq)]
pub struct PolishResult {
    /// Polished quantized matrix `[N, K]`.
    pub quantized: Vec<f64>,
    /// Initial `H`-weighted MSE prior to polishing.
    pub initial_h_mse: f64,
    /// Final `H`-weighted MSE after CCD + 2-opt.
    pub final_h_mse: f64,
    /// Number of accepted 1-opt CCD moves.
    pub accepted_1opt: usize,
    /// Number of accepted 2-opt pairwise moves.
    pub accepted_2opt: usize,
    /// Monotonic `H`-MSE trajectory recorded after every accepted move (optional).
    pub accepted_h_mse_trace: Vec<f64>,
}

/// Compute unit-upper-triangular `U` from `H = U D U^T` (reverse-order LDL) for Babai init.
fn upper_ldl_u(h: &[f64], cols: usize) -> Result<Vec<f64>, PolishError> {
    let mut a = h.to_vec();
    let mut trace = 0.0_f64;
    for i in 0..cols {
        for j in 0..cols {
            a[i * cols + j] = 0.5 * h[i * cols + j] + 0.5 * h[j * cols + i];
        }
        trace += a[i * cols + i].max(0.0);
    }
    let damp = (1e-8 * (trace / (cols as f64))).max(1e-12);
    for i in 0..cols {
        a[i * cols + i] += damp;
    }

    let mut u = vec![0.0_f64; cols * cols];
    let mut d = vec![0.0_f64; cols];
    for j in (0..cols).rev() {
        let mut dj = a[j * cols + j];
        for m in (j + 1)..cols {
            dj -= u[j * cols + m] * u[j * cols + m] * d[m];
        }
        if !dj.is_finite() || dj <= 1e-15 {
            return Err(PolishError::InvalidInput(
                "Hessian is not positive definite",
            ));
        }
        d[j] = dj;
        u[j * cols + j] = 1.0;
        let inv_dj = 1.0 / dj;
        for i in 0..j {
            let mut s = a[i * cols + j];
            for m in (j + 1)..cols {
                s -= u[i * cols + m] * u[j * cols + m] * d[m];
            }
            u[i * cols + j] = s * inv_dj;
        }
    }
    Ok(u)
}

/// Babai nearest-plane (`LDLQ`) initialization on `[N, K]` with per-row scales `s_r` and `bits`.
///
/// # Errors
/// Returns [`PolishError::InvalidInput`] on shape mismatch or singular Hessian.
pub fn babai_ldlq_init(
    w: &[f64],
    h: &[f64],
    row_scales: &[f64],
    rows: usize,
    cols: usize,
    bits: u8,
) -> Result<Vec<f64>, PolishError> {
    let n_elems = checked_mat_len(rows, cols, "babai_ldlq_init")?;
    let kk = checked_mat_len(cols, cols, "babai_ldlq_init")?;
    if rows == 0
        || cols == 0
        || w.len() != n_elems
        || h.len() != kk
        || row_scales.len() != rows
        || !(2..=8).contains(&bits)
    {
        return Err(PolishError::InvalidInput("invalid dimensions or bits"));
    }
    if w.iter().any(|v| !v.is_finite()) || row_scales.iter().any(|v| !v.is_finite()) {
        return Err(PolishError::InvalidInput("non-finite weight or scale"));
    }
    validate_sym_psd(h, cols, "babai_ldlq_init")?;
    let u = upper_ldl_u(h, cols)?;
    let qmax = ((1i32 << (bits - 1)) - 1) as f64;
    let mut q = vec![0.0_f64; rows * cols];

    for r in 0..rows {
        let s = row_scales[r];
        if s <= 0.0 {
            continue;
        }
        let w_row = &w[r * cols..(r + 1) * cols];
        let q_row = &mut q[r * cols..(r + 1) * cols];
        let mut e_row = vec![0.0_f64; cols];
        for c in 0..cols {
            let mut feedback = 0.0_f64;
            for i in 0..c {
                feedback += e_row[i] * u[i * cols + c];
            }
            let target = w_row[c] + feedback;
            let qv = if target == 0.0 {
                0.0
            } else {
                (target / s).round().clamp(-qmax, qmax) * s
            };
            q_row[c] = qv;
            e_row[c] = w_row[c] - qv;
        }
    }
    Ok(q)
}

/// Polish an initial quantized `[N, K]` matrix via CCD 1-opt and top-Fisher pairwise 2-opt.
///
/// # Errors
/// Returns [`PolishError::InvalidInput`] on shape mismatch or invalid parameters.
pub fn polish_ccd_and_2opt(
    w: &[f64],
    q_init: &[f64],
    h: &[f64],
    row_scales: &[f64],
    rows: usize,
    cols: usize,
    cfg: PolishConfig,
) -> Result<PolishResult, PolishError> {
    let n_elems = checked_mat_len(rows, cols, "polish_ccd_and_2opt")?;
    let kk = checked_mat_len(cols, cols, "polish_ccd_and_2opt")?;
    if rows == 0
        || cols == 0
        || w.len() != n_elems
        || q_init.len() != n_elems
        || h.len() != kk
        || row_scales.len() != rows
        || !(2..=8).contains(&cfg.bits)
    {
        return Err(PolishError::InvalidInput("invalid dimensions or bits"));
    }
    if w.iter().any(|v| !v.is_finite())
        || q_init.iter().any(|v| !v.is_finite())
        || row_scales.iter().any(|v| !v.is_finite())
    {
        return Err(PolishError::InvalidInput("non-finite input"));
    }
    validate_sym_psd(h, cols, "polish_ccd_and_2opt")?;

    let qmax_i32 = (1i32 << (cfg.bits - 1)) - 1;
    let qmax = f64::from(qmax_i32);
    let mut q = q_init.to_vec();
    let mut q_int = vec![0i32; n_elems];
    for (r, &s) in row_scales.iter().enumerate() {
        if s <= 0.0 {
            continue;
        }
        let row_off = r * cols;
        for j in 0..cols {
            let v = q[row_off + j];
            q_int[row_off + j] = if v == 0.0 {
                0
            } else {
                (v / s).round().clamp(-qmax, qmax) as i32
            };
        }
    }
    let initial_h_mse = hessian_mse(w, &q, h, rows, cols);
    let mut cur_h_mse = initial_h_mse;
    let mut trace = Vec::new();

    // g = (Q - W) H, updated incrementally in O(K) per accepted move.
    let diff: Vec<f64> = q.iter().zip(w.iter()).map(|(&a, &b)| a - b).collect();
    let mut g = matmul_f64(&diff, h, rows, cols, cols);

    let mut accepted_1opt = 0usize;
    let mut accepted_2opt = 0usize;

    // 1. Cyclic Coordinate Descent (1-opt).
    for _ in 0..cfg.ccd_sweeps {
        let mut sweep_improved = false;
        for (r, &s) in row_scales.iter().enumerate() {
            if s <= 0.0 {
                continue;
            }
            let max_val = qmax * s;
            let row_off = r * cols;
            for j in 0..cols {
                let hjj = h[j * cols + j];
                let grj = g[row_off + j];
                let q_cur = q[row_off + j];
                let z_cur = q_int[row_off + j];

                let mut best_d_int = 0i32;
                let mut best_delta = 0.0_f64;
                let mut best_obj = -1e-12_f64;

                for &d_int in &[-1i32, 1i32] {
                    let z_new = z_cur + d_int;
                    if !(-qmax_i32..=qmax_i32).contains(&z_new) {
                        continue;
                    }
                    let step = f64::from(d_int) * s;
                    let q_new = q_cur + step;
                    if q_new.abs() > max_val * (1.0 + 1e-9) {
                        continue;
                    }
                    let d_obj = hjj * step * step + 2.0 * grj * step;
                    if d_obj < best_obj {
                        best_obj = d_obj;
                        best_delta = step;
                        best_d_int = d_int;
                    }
                }

                if best_d_int != 0 {
                    q_int[row_off + j] += best_d_int;
                    q[row_off + j] += best_delta;
                    let h_row = &h[j * cols..(j + 1) * cols];
                    let g_row = &mut g[row_off..row_off + cols];
                    for (gd, &hv) in g_row.iter_mut().zip(h_row.iter()) {
                        *gd += best_delta * hv;
                    }
                    cur_h_mse += best_obj;
                    trace.push(cur_h_mse);
                    accepted_1opt += 1;
                    sweep_improved = true;
                }
            }
        }
        if !sweep_improved {
            break;
        }
    }

    // 2. Pairwise 2-opt (+s / -s) on top-Fisher columns sorted by H_{ii}.
    let k_top = cfg.top_fisher_cols.min(cols);
    if k_top >= 2 {
        let mut top_cols: Vec<(f64, usize)> = (0..cols).map(|c| (h[c * cols + c], c)).collect();
        top_cols.sort_by(|a, b| b.0.total_cmp(&a.0));
        let active: Vec<usize> = top_cols.into_iter().take(k_top).map(|(_, c)| c).collect();

        for (r, &s) in row_scales.iter().enumerate() {
            if s <= 0.0 {
                continue;
            }
            let max_val = qmax * s;
            let row_off = r * cols;
            for a_idx in 0..active.len() {
                let i = active[a_idx];
                let hii = h[i * cols + i];
                for &j in &active[(a_idx + 1)..] {
                    let hjj = h[j * cols + j];
                    let hij = h[i * cols + j];
                    let qi = q[row_off + i];
                    let qj = q[row_off + j];
                    let zi = q_int[row_off + i];
                    let zj = q_int[row_off + j];
                    let gri = g[row_off + i];
                    let grj = g[row_off + j];

                    let mut best_pair = None;
                    let mut best_obj = -1e-12_f64;
                    for &d_int_i in &[-1i32, 1i32] {
                        let zi_new = zi + d_int_i;
                        if !(-qmax_i32..=qmax_i32).contains(&zi_new) {
                            continue;
                        }
                        let di = f64::from(d_int_i) * s;
                        if (qi + di).abs() > max_val * (1.0 + 1e-9) {
                            continue;
                        }
                        for &d_int_j in &[-1i32, 1i32] {
                            let zj_new = zj + d_int_j;
                            if !(-qmax_i32..=qmax_i32).contains(&zj_new) {
                                continue;
                            }
                            let dj = f64::from(d_int_j) * s;
                            if (qj + dj).abs() > max_val * (1.0 + 1e-9) {
                                continue;
                            }
                            let d_obj = hii * di * di
                                + hjj * dj * dj
                                + 2.0 * hij * di * dj
                                + 2.0 * gri * di
                                + 2.0 * grj * dj;
                            if d_obj < best_obj {
                                best_obj = d_obj;
                                best_pair = Some((d_int_i, d_int_j, di, dj));
                            }
                        }
                    }

                    if let Some((d_int_i, d_int_j, di, dj)) = best_pair {
                        q_int[row_off + i] += d_int_i;
                        q_int[row_off + j] += d_int_j;
                        q[row_off + i] += di;
                        q[row_off + j] += dj;
                        let hi_row = &h[i * cols..(i + 1) * cols];
                        let hj_row = &h[j * cols..(j + 1) * cols];
                        let g_row = &mut g[row_off..row_off + cols];
                        for c in 0..cols {
                            g_row[c] += di * hi_row[c] + dj * hj_row[c];
                        }
                        cur_h_mse += best_obj;
                        trace.push(cur_h_mse);
                        accepted_2opt += 1;
                    }
                }
            }
        }
    }

    let final_h_mse = hessian_mse(w, &q, h, rows, cols);
    Ok(PolishResult {
        quantized: q,
        initial_h_mse,
        final_h_mse,
        accepted_1opt,
        accepted_2opt,
        accepted_h_mse_trace: trace,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admm::compute_row_scales;
    use crate::linalg::SplitMix64;

    #[test]
    fn babai_ccd_2opt_monotonically_improves_h_mse() {
        let mut rng = SplitMix64::new(0x21_9011);
        let rows = 8;
        let cols = 24;
        // Correlated non-diagonal Hessian H.
        let mut x = vec![0.0_f64; 32 * cols];
        for r in 0..32 {
            let f = rng.next_normal_f64();
            for c in 0..cols {
                x[r * cols + c] = 0.8 * f + 0.6 * rng.next_normal_f64();
            }
        }
        let mut h = vec![0.0_f64; cols * cols];
        for r in 0..32 {
            for i in 0..cols {
                for j in 0..cols {
                    h[i * cols + j] += x[r * cols + i] * x[r * cols + j] / 32.0;
                }
            }
        }
        for i in 0..cols {
            h[i * cols + i] += 1e-3;
        }

        let w: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal_f64()).collect();
        let scales = compute_row_scales(&w, rows, cols, 3).unwrap();
        let q_babai = babai_ldlq_init(&w, &h, &scales, rows, cols, 3).unwrap();

        let cfg = PolishConfig {
            bits: 3,
            ccd_sweeps: 6,
            top_fisher_cols: 12,
        };
        let res = polish_ccd_and_2opt(&w, &q_babai, &h, &scales, rows, cols, cfg).unwrap();
        assert!(res.accepted_1opt + res.accepted_2opt > 0);
        assert!(res.final_h_mse < res.initial_h_mse);

        // Monotonic non-increasing trace on every accepted move.
        let mut prev = res.initial_h_mse;
        for &val in &res.accepted_h_mse_trace {
            assert!(val < prev + 1e-10, "non-monotonic trace: {val} >= {prev}");
            prev = val;
        }
        assert!((prev - res.final_h_mse).abs() < 1e-8);

        // Reject negative-definite/asymmetric H and NaN inputs.
        assert!(
            polish_ccd_and_2opt(
                &[0.0; 4],
                &[0.0; 4],
                &[-2.0, 0.0, 0.0, 1.0],
                &[1.0; 2],
                2,
                2,
                PolishConfig::default(),
            )
            .is_err()
        );
        assert!(
            polish_ccd_and_2opt(
                &[0.0; 4],
                &[0.0; 4],
                &[1.0, 0.5, 0.0, 1.0],
                &[1.0; 2],
                2,
                2,
                PolishConfig::default(),
            )
            .is_err()
        );
    }

    #[test]
    fn regression_babai_subnormal_and_polish_integer_grid_bounds() {
        let q = babai_ldlq_init(&[0.0], &[1.0], &[1e-320], 1, 1, 4).unwrap();
        assert_eq!(q, vec![0.0]);

        let cfg = PolishConfig {
            bits: 2,
            ccd_sweeps: 5,
            top_fisher_cols: 0,
        };
        let pr = polish_ccd_and_2opt(&[5e-10], &[1e-10], &[1e10], &[1e-10], 1, 1, cfg).unwrap();
        assert!(
            pr.quantized[0].abs() <= 1e-10 * (1.0 + 1e-9),
            "exceeded 2-bit integer range: {:?}",
            pr.quantized
        );
    }
}
