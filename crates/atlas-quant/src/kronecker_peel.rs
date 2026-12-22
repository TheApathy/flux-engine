// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #19: Nearest Kronecker Product Decomposition (`W ≈ A ⊗ B + Q(R)`).
//!
//! Uses Van Loan–Pitsianis rearrangement `R(W) ∈ R^{(m_1 n_1) × (m_2 n_2)}` and rank-1 SVD
//! to extract `A ∈ R^{m_1 × n_1}`, `B ∈ R^{m_2 × n_2}`, leaving a lower-energy residual
//! `R = W - A ⊗ B` for quantization and evaluating `(A ⊗ B) x` in factored form.

use thiserror::Error;

use crate::linalg::{frob_sq_f64, matmul_f64, thin_svd_f64, transpose_f64};

/// Errors produced by Kronecker product decomposition.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum KroneckerError {
    /// Matrix shape cannot be factored into `(m1 * m2, n1 * n2)` or slice length mismatches.
    #[error("invalid Kronecker shape for {context}: {detail}")]
    InvalidShape {
        /// Context string.
        context: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Underlying SVD failure.
    #[error("SVD failed during Kronecker decomposition: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Rank-1 Nearest Kronecker Product decomposition `W = A ⊗ B + residual`.
#[derive(Debug, Clone, PartialEq)]
pub struct KroneckerPeel {
    /// Outer factor rows `m1` (`rows = m1 * m2`).
    pub m1: usize,
    /// Outer factor cols `n1` (`cols = n1 * n2`).
    pub n1: usize,
    /// Inner factor rows `m2`.
    pub m2: usize,
    /// Inner factor cols `n2`.
    pub n2: usize,
    /// Left factor `A` (`[m1, n1]`, row-major).
    pub a: Vec<f64>,
    /// Right factor `B` (`[m2, n2]`, row-major).
    pub b: Vec<f64>,
    /// Residual `R = W - A ⊗ B` (`[m1 * m2, n1 * n2]`, row-major).
    pub residual: Vec<f64>,
    /// Leading singular value `σ_1` of the Van Loan–Pitsianis rearrangement.
    pub sigma1: f64,
}

impl KroneckerPeel {
    /// Compute the Van Loan–Pitsianis nearest Kronecker product `W ≈ A ⊗ B`.
    ///
    /// Requires `w.len() == (m1 * m2) * (n1 * n2)` with all factors `> 0`.
    ///
    /// # Errors
    /// Returns [`KroneckerError`] on invalid factor dimensions or SVD failure.
    pub fn decompose(
        w: &[f64],
        m1: usize,
        n1: usize,
        m2: usize,
        n2: usize,
    ) -> Result<Self, KroneckerError> {
        if m1 == 0 || n1 == 0 || m2 == 0 || n2 == 0 {
            return Err(KroneckerError::InvalidShape {
                context: "KroneckerPeel::decompose",
                detail: format!("factors must be > 0: ({m1}, {n1}, {m2}, {n2})"),
            });
        }
        let rows = m1
            .checked_mul(m2)
            .ok_or_else(|| KroneckerError::InvalidShape {
                context: "KroneckerPeel::decompose",
                detail: format!("rows overflow {m1}*{m2}"),
            })?;
        let cols = n1
            .checked_mul(n2)
            .ok_or_else(|| KroneckerError::InvalidShape {
                context: "KroneckerPeel::decompose",
                detail: format!("cols overflow {n1}*{n2}"),
            })?;
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| KroneckerError::InvalidShape {
                context: "KroneckerPeel::decompose",
                detail: format!("matrix size overflow {rows}*{cols}"),
            })?;
        if w.len() != expected {
            return Err(KroneckerError::InvalidShape {
                context: "KroneckerPeel::decompose",
                detail: format!("expected {expected}, got {}", w.len()),
            });
        }

        // Van Loan–Pitsianis rearrangement R(W): [(m1*n1), (m2*n2)]
        let r_rows = m1
            .checked_mul(n1)
            .ok_or_else(|| KroneckerError::InvalidShape {
                context: "KroneckerPeel::decompose",
                detail: format!("r_rows overflow {m1}*{n1}"),
            })?;
        let r_cols = m2
            .checked_mul(n2)
            .ok_or_else(|| KroneckerError::InvalidShape {
                context: "KroneckerPeel::decompose",
                detail: format!("r_cols overflow {m2}*{n2}"),
            })?;
        let mut rearranged = vec![0.0_f64; expected];
        for i1 in 0..m1 {
            for j1 in 0..n1 {
                let rr = i1 * n1 + j1;
                for i2 in 0..m2 {
                    let wr = i1 * m2 + i2;
                    for j2 in 0..n2 {
                        let wc = j1 * n2 + j2;
                        let rc = i2 * n2 + j2;
                        rearranged[rr * r_cols + rc] = w[wr * cols + wc];
                    }
                }
            }
        }

        let (u, s, vt) = thin_svd_f64(&rearranged, r_rows, r_cols)?;
        let r_rank = s.len();
        let sigma1 = s[0].max(0.0);
        let s_half = sigma1.sqrt();

        let mut a = Vec::with_capacity(r_rows);
        for rr in 0..r_rows {
            a.push(s_half * u[rr * r_rank]);
        }
        let mut b = Vec::with_capacity(r_cols);
        for &v in vt.iter().take(r_cols) {
            b.push(s_half * v);
        }

        let kron = kron_product(&a, m1, n1, &b, m2, n2);
        let residual: Vec<f64> = w
            .iter()
            .zip(kron.iter())
            .map(|(&wi, &ki)| wi - ki)
            .collect();

        Ok(Self {
            m1,
            n1,
            m2,
            n2,
            a,
            b,
            residual,
            sigma1,
        })
    }

    /// Factored Kronecker matvec `(A ⊗ B) x` without materializing `[rows, cols]`.
    ///
    /// Reshapes `x` (`[n1 * n2]`) as `X_rm ∈ R^{n1 × n2}` and computes `A * X_rm * B^T`
    /// (equivalently `vec(B * X_cm * A^T)`).
    ///
    /// # Errors
    /// Returns [`KroneckerError::InvalidShape`] if `x.len() != n1 * n2`.
    pub fn matvec_kron(&self, x: &[f64]) -> Result<Vec<f64>, KroneckerError> {
        let cols = self
            .n1
            .checked_mul(self.n2)
            .ok_or_else(|| KroneckerError::InvalidShape {
                context: "matvec_kron",
                detail: format!("cols overflow {}*{}", self.n1, self.n2),
            })?;
        if x.len() != cols
            || self.m1.checked_mul(self.n1) != Some(self.a.len())
            || self.m2.checked_mul(self.n2) != Some(self.b.len())
        {
            return Err(KroneckerError::InvalidShape {
                context: "matvec_kron",
                detail: format!("expected {cols}, got {}", x.len()),
            });
        }
        // X_rm: [n1, n2], B^T: [n2, m2] => tmp = X_rm * B^T: [n1, m2]
        let bt = transpose_f64(&self.b, self.m2, self.n2);
        let tmp = matmul_f64(x, &bt, self.n1, self.n2, self.m2);
        // A: [m1, n1], tmp: [n1, m2] => out: [m1, m2] row-major
        Ok(matmul_f64(&self.a, &tmp, self.m1, self.n1, self.m2))
    }

    /// Frobenius norm of residual `||W - A ⊗ B||_F`.
    #[must_use]
    pub fn residual_frob_norm(&self) -> f64 {
        frob_sq_f64(&self.residual).sqrt()
    }
}

/// Explicit Kronecker product `A ⊗ B` (`[m1 * m2, n1 * n2]`, row-major).
///
/// Returns an empty vector if factor dimensions overflow or disagree with `a.len()` / `b.len()`.
#[must_use]
pub fn kron_product(a: &[f64], m1: usize, n1: usize, b: &[f64], m2: usize, n2: usize) -> Vec<f64> {
    let (Some(a_len), Some(b_len), Some(rows), Some(cols)) = (
        m1.checked_mul(n1),
        m2.checked_mul(n2),
        m1.checked_mul(m2),
        n1.checked_mul(n2),
    ) else {
        return Vec::new();
    };
    if a.len() != a_len || b.len() != b_len {
        return Vec::new();
    }
    let Some(total) = rows.checked_mul(cols) else {
        return Vec::new();
    };
    let mut out = vec![0.0_f64; total];
    for i1 in 0..m1 {
        for j1 in 0..n1 {
            let aij = a[i1 * n1 + j1];
            for i2 in 0..m2 {
                let r = i1 * m2 + i2;
                for j2 in 0..n2 {
                    let c = j1 * n2 + j2;
                    out[r * cols + c] = aij * b[i2 * n2 + j2];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{SplitMix64, matvec_f64};

    #[test]
    fn kronecker_peel_matches_explicit_identity_and_reduces_residual_norm() {
        let mut rng = SplitMix64::new(0x4204_0019);
        let (m1, n1, m2, n2) = (4, 6, 8, 4);
        let rows = m1 * m2;
        let cols = n1 * n2;

        let a_true: Vec<f64> = (0..m1 * n1).map(|_| rng.next_normal_f64() * 2.0).collect();
        let b_true: Vec<f64> = (0..m2 * n2).map(|_| rng.next_normal_f64() * 2.0).collect();
        let mut w = kron_product(&a_true, m1, n1, &b_true, m2, n2);
        for v in &mut w {
            *v += 0.1 * rng.next_normal_f64();
        }

        let peel = KroneckerPeel::decompose(&w, m1, n1, m2, n2).unwrap();
        let w_norm = frob_sq_f64(&w).sqrt();
        let res_norm = peel.residual_frob_norm();
        assert!(
            res_norm < 0.25 * w_norm,
            "residual norm {res_norm} should be << W norm {w_norm}"
        );

        let x: Vec<f64> = (0..cols).map(|_| rng.next_normal_f64()).collect();
        let y_factored = peel.matvec_kron(&x).unwrap();
        let ab = kron_product(&peel.a, m1, n1, &peel.b, m2, n2);
        let y_explicit = matvec_f64(&ab, &x, rows, cols);

        let diff_sq: f64 = y_factored
            .iter()
            .zip(y_explicit.iter())
            .map(|(&u, &v)| (u - v).powi(2))
            .sum();
        assert!(diff_sq.sqrt() < 1e-10);
    }

    #[test]
    fn regression_kron_product_bounds_and_decompose_overflow() {
        assert!(kron_product(&[], 2, 2, &[1.0], 1, 1).is_empty());
        assert!(KroneckerPeel::decompose(&[], usize::MAX / 2 + 1, 1, 2, 1).is_err());
    }
}
