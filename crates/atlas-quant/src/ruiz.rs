// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #6: Ruiz / Sinkhorn–Knopp Matrix Equilibration.
//!
//! Iteratively equilibrates row and column `l_inf` norms via
//! `d_r^{(t)}[i] = 1 / sqrt(max_j |W_{ij}^{(t)}| + eps)`,
//! `d_c^{(t)}[j] = 1 / sqrt(max_i |d_r^{(t)}[i] W_{ij}^{(t)}| + eps)`,
//! producing `W_eq = diag(d_row) * W * diag(d_col)` with exact inverse foldability
//! `W = diag(d_row)^{-1} * W_eq * diag(d_col)^{-1}`.

use thiserror::Error;

use crate::linalg::thin_svd_f64;

/// Errors returned by Ruiz matrix equilibration.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RuizError {
    /// Invalid matrix dimensions or mismatched slice length.
    #[error("invalid Ruiz input for {context}: {detail}")]
    InvalidInput {
        /// Context string.
        context: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Invalid scalar parameter.
    #[error("invalid Ruiz parameter `{0}`")]
    InvalidParameter(&'static str),
}

/// Result of Ruiz `l_inf` matrix equilibration `W_eq = D_row W D_col`.
#[derive(Debug, Clone, PartialEq)]
pub struct RuizEquilibration {
    /// Row count `N`.
    pub rows: usize,
    /// Column count `K`.
    pub cols: usize,
    /// Left diagonal scaling factors `d_row` (`[N]`, strictly positive).
    pub d_row: Vec<f64>,
    /// Right diagonal scaling factors `d_col` (`[K]`, strictly positive).
    pub d_col: Vec<f64>,
    /// Equilibrated matrix `diag(d_row) * W * diag(d_col)` (`[N, K]`).
    pub equilibrated: Vec<f64>,
}

impl RuizEquilibration {
    /// Equilibrate `w` (`[rows, cols]`) for `iters` alternating `l_inf` sweeps (default `12`).
    ///
    /// # Errors
    /// Returns [`RuizError`] if dimensions are zero, lengths mismatch, or `eps <= 0.0`.
    pub fn equilibrate(
        w: &[f64],
        rows: usize,
        cols: usize,
        iters: usize,
        eps: f64,
    ) -> Result<Self, RuizError> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| RuizError::InvalidInput {
                context: "RuizEquilibration::equilibrate",
                detail: format!("dimension overflow {rows}x{cols}"),
            })?;
        if rows == 0 || cols == 0 || w.len() != expected {
            return Err(RuizError::InvalidInput {
                context: "RuizEquilibration::equilibrate",
                detail: format!("rows={rows}, cols={cols}, len={}", w.len()),
            });
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(RuizError::InvalidParameter("eps"));
        }
        if w.iter().any(|v| !v.is_finite()) {
            return Err(RuizError::InvalidParameter("w"));
        }

        let mut cur = w.to_vec();
        let mut d_row = vec![1.0_f64; rows];
        let mut d_col = vec![1.0_f64; cols];

        for _ in 0..iters {
            // Row step
            for r in 0..rows {
                let row = &mut cur[r * cols..(r + 1) * cols];
                let rmax = row.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                if rmax == 0.0 {
                    continue;
                }
                let sr = 1.0 / rmax.max(eps).sqrt();
                let next_d = d_row[r] * sr;
                if !next_d.is_finite() || next_d <= 0.0 {
                    continue;
                }
                d_row[r] = next_d;
                for v in row.iter_mut() {
                    *v *= sr;
                }
            }
            // Column step
            for c in 0..cols {
                let mut cmax = 0.0_f64;
                for r in 0..rows {
                    cmax = cmax.max(cur[r * cols + c].abs());
                }
                if cmax == 0.0 {
                    continue;
                }
                let sc = 1.0 / cmax.max(eps).sqrt();
                let next_d = d_col[c] * sc;
                if !next_d.is_finite() || next_d <= 0.0 {
                    continue;
                }
                d_col[c] = next_d;
                for r in 0..rows {
                    cur[r * cols + c] *= sc;
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            d_row,
            d_col,
            equilibrated: cur,
        })
    }

    /// Map a quantized equilibrated matrix back to original coordinates: `D_row^{-1} M D_col^{-1}`.
    ///
    /// # Errors
    /// Returns [`RuizError::InvalidInput`] if `mat.len() != rows * cols`.
    pub fn unequilibrate(&self, mat: &[f64]) -> Result<Vec<f64>, RuizError> {
        let expected = self
            .rows
            .checked_mul(self.cols)
            .ok_or_else(|| RuizError::InvalidInput {
                context: "RuizEquilibration::unequilibrate",
                detail: format!("dimension overflow {}x{}", self.rows, self.cols),
            })?;
        if mat.len() != expected || self.d_row.len() != self.rows || self.d_col.len() != self.cols {
            return Err(RuizError::InvalidInput {
                context: "RuizEquilibration::unequilibrate",
                detail: format!("expected {expected}, got {}", mat.len()),
            });
        }
        let mut out = vec![0.0_f64; mat.len()];
        for r in 0..self.rows {
            let dr = self.d_row[r];
            for c in 0..self.cols {
                out[r * self.cols + c] = (mat[r * self.cols + c] / dr) / self.d_col[c];
            }
        }
        Ok(out)
    }
}

/// Ratio of max to min nonzero row/column `l_inf` norms (`1.0` = perfectly equilibrated).
#[must_use]
pub fn linf_dynamic_range_ratio(w: &[f64], rows: usize, cols: usize) -> f64 {
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(w.len()) {
        return 1.0;
    }
    let mut r_max = 0.0_f64;
    let mut r_min = f64::INFINITY;
    for r in 0..rows {
        let m = w[r * cols..(r + 1) * cols]
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if m > 0.0 {
            r_max = r_max.max(m);
            r_min = r_min.min(m);
        }
    }
    let mut c_max = 0.0_f64;
    let mut c_min = f64::INFINITY;
    for c in 0..cols {
        let mut m = 0.0_f64;
        for r in 0..rows {
            m = m.max(w[r * cols + c].abs());
        }
        if m > 0.0 {
            c_max = c_max.max(m);
            c_min = c_min.min(m);
        }
    }
    let row_ratio = if r_min.is_finite() {
        r_max / r_min
    } else {
        1.0
    };
    let col_ratio = if c_min.is_finite() {
        c_max / c_min
    } else {
        1.0
    };
    row_ratio.max(col_ratio)
}

/// Spectral condition number `σ_max / σ_min` for condition-number checks.
#[must_use]
pub fn condition_number(w: &[f64], rows: usize, cols: usize) -> f64 {
    let Ok((_, s, _)) = thin_svd_f64(w, rows, cols) else {
        return f64::INFINITY;
    };
    let smax = s.first().copied().unwrap_or(0.0);
    let smin = s.last().copied().unwrap_or(0.0);
    if smin <= 1e-15 {
        f64::INFINITY
    } else {
        smax / smin
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    #[test]
    fn ruiz_equilibration_reduces_dynamic_range_condition_and_preserves_identity() {
        let mut rng = SplitMix64::new(0x2012_0006);
        let rows = 12;
        let cols = 12;
        let mut w = vec![0.0_f64; rows * cols];
        for r in 0..rows {
            let row_scale = 2.0_f64.powi((r as i32) - 6);
            for c in 0..cols {
                let col_scale = 1.5_f64.powi((c as i32) - 6);
                w[r * cols + c] = row_scale * col_scale * rng.next_normal_f64();
            }
        }

        let ratio0 = linf_dynamic_range_ratio(&w, rows, cols);
        let eq1 = RuizEquilibration::equilibrate(&w, rows, cols, 1, 1e-12).unwrap();
        let ratio1 = linf_dynamic_range_ratio(&eq1.equilibrated, rows, cols);
        let eq12 = RuizEquilibration::equilibrate(&w, rows, cols, 12, 1e-12).unwrap();
        let ratio12 = linf_dynamic_range_ratio(&eq12.equilibrated, rows, cols);

        assert!(ratio1 < ratio0);
        assert!(ratio12 < ratio1);
        assert!(ratio12 < 1.05, "expected near-unit ratio, got {ratio12}");

        let cond_before = condition_number(&w, rows, cols);
        let cond_after = condition_number(&eq12.equilibrated, rows, cols);
        assert!(
            cond_after <= cond_before,
            "cond_after={cond_after} should be <= cond_before={cond_before}"
        );

        let restored = eq12.unequilibrate(&eq12.equilibrated).unwrap();
        for (a, b) in w.iter().zip(restored.iter()) {
            assert!((a - b).abs() < 1e-6 * a.abs().max(1.0));
        }
    }

    #[test]
    fn regression_ruiz_extreme_eps_zero_rows_and_non_finite() {
        let eq1 = RuizEquilibration::equilibrate(&[1e308], 1, 1, 1, 1e308).unwrap();
        assert!(eq1.d_row[0].is_finite() && eq1.d_row[0] > 0.0);
        assert!(eq1.d_col[0].is_finite() && eq1.d_col[0] > 0.0);
        let un1 = eq1.unequilibrate(&eq1.equilibrated).unwrap();
        assert!(
            un1[0].is_finite() && (un1[0] - 1e308).abs() <= 1e296,
            "un1={un1:?}"
        );

        let eq2 = RuizEquilibration::equilibrate(&[0.0], 1, 1, 60, 1e-12).unwrap();
        assert!(eq2.d_row[0].is_finite() && eq2.d_row[0] > 0.0);
        assert!(eq2.d_col[0].is_finite() && eq2.d_col[0] > 0.0);

        assert!(RuizEquilibration::equilibrate(&[f64::INFINITY], 1, 1, 1, 1e-12).is_err());
        assert!(RuizEquilibration::equilibrate(&[f64::NAN], 1, 1, 1, 1e-12).is_err());
    }
}
