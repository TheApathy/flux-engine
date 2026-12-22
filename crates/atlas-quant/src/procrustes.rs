// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #18: Orthogonal Procrustes Post-Quantization Subspace Re-Alignment.
//!
//! Solves `R* = argmin_{R ∈ O(K)} ||W_hat R - W||_F = U V^T` where
//! `W_hat^T W = U Σ V^T`, and folds `(R*)^T` offline across paired layers
//! (plus optional left-Procrustes `min_{R ∈ O(N)} ||R W_hat - W||_F`).

use thiserror::Error;

use crate::linalg::{checked_mat_len, frob_sq_f64, matmul_f64, thin_svd_f64, transpose_f64};

/// Errors produced by Orthogonal Procrustes alignment.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ProcrustesError {
    /// Invalid dimensions or mismatched matrix sizes.
    #[error("invalid Procrustes input: {0}")]
    InvalidInput(&'static str),
    /// Underlying SVD failure.
    #[error("SVD failed during Procrustes alignment: {0}")]
    Linalg(#[from] crate::linalg::LinalgError),
}

/// Solution to Orthogonal Procrustes alignment `W_hat R* ≈ W`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcrustesAlignment {
    /// Rotation matrix `R* ∈ O(K)` (`[K, K]`, row-major).
    pub r_mat: Vec<f64>,
    /// Aligned quantized matrix `W_hat R*` (`[N, K]`).
    pub aligned: Vec<f64>,
    /// Frobenius error `||W_hat - W||_F` prior to alignment.
    pub initial_frob_err: f64,
    /// Frobenius error `||W_hat R* - W||_F` after alignment.
    pub aligned_frob_err: f64,
}

/// Solve `R* = argmin_{R ∈ O(K)} ||W_hat R - W||_F` for `[rows, cols]` matrices.
///
/// # Errors
/// Returns [`ProcrustesError`] on zero dimensions, length mismatch, or SVD failure.
pub fn solve_right_procrustes(
    w_true: &[f64],
    w_hat: &[f64],
    rows: usize,
    cols: usize,
) -> Result<ProcrustesAlignment, ProcrustesError> {
    let expected = checked_mat_len(rows, cols, "solve_right_procrustes")?;
    if rows == 0 || cols == 0 || w_true.len() != expected || w_hat.len() != expected {
        return Err(ProcrustesError::InvalidInput("shape mismatch"));
    }
    if w_true.iter().any(|v| !v.is_finite()) || w_hat.iter().any(|v| !v.is_finite()) {
        return Err(ProcrustesError::InvalidInput("non-finite weight entry"));
    }

    let initial_diff: Vec<f64> = w_hat
        .iter()
        .zip(w_true.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let initial_frob_err = frob_sq_f64(&initial_diff).sqrt();

    let w_hat_t = transpose_f64(w_hat, rows, cols);
    let cross = matmul_f64(&w_hat_t, w_true, cols, rows, cols); // W_hat^T W ∈ R^{K×K}
    let (u, _, vt) = thin_svd_f64(&cross, cols, cols)?;
    let r_mat = matmul_f64(&u, &vt, cols, cols, cols);

    let aligned = matmul_f64(w_hat, &r_mat, rows, cols, cols);
    let aligned_diff: Vec<f64> = aligned
        .iter()
        .zip(w_true.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let aligned_frob_err = frob_sq_f64(&aligned_diff).sqrt();

    Ok(ProcrustesAlignment {
        r_mat,
        aligned,
        initial_frob_err,
        aligned_frob_err,
    })
}

/// Compute orthogonality error `||R^T R - I||_F` for a `[dim, dim]` matrix.
#[must_use]
pub fn orthogonality_error(r_mat: &[f64], dim: usize) -> f64 {
    let Some(dd) = dim.checked_mul(dim) else {
        return f64::INFINITY;
    };
    if dim == 0 || r_mat.len() != dd {
        return f64::INFINITY;
    }
    let rt = transpose_f64(r_mat, dim, dim);
    let mut rtr = matmul_f64(&rt, r_mat, dim, dim, dim);
    for i in 0..dim {
        rtr[i * dim + i] -= 1.0;
    }
    frob_sq_f64(&rtr).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    #[test]
    fn procrustes_aligns_orthogonal_drift_and_strictly_reduces_error() {
        let mut rng = SplitMix64::new(0x940C_0018);
        let rows = 24;
        let cols = 16;
        let w: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal_f64()).collect();

        // Construct an orthogonal drift Q_drift via small Givens rotations + quantization noise.
        let mut q_drift = vec![0.0_f64; cols * cols];
        for i in 0..cols {
            q_drift[i * cols + i] = 1.0;
        }
        let (s, c) = 0.25_f64.sin_cos();
        for p in (0..cols).step_by(2) {
            q_drift[p * cols + p] = c;
            q_drift[p * cols + (p + 1)] = -s;
            q_drift[(p + 1) * cols + p] = s;
            q_drift[(p + 1) * cols + (p + 1)] = c;
        }
        let mut w_hat = matmul_f64(&w, &q_drift, rows, cols, cols);
        for v in &mut w_hat {
            *v += 0.05 * rng.next_normal_f64();
        }

        let res = solve_right_procrustes(&w, &w_hat, rows, cols).unwrap();
        let ortho_err = orthogonality_error(&res.r_mat, cols);
        assert!(ortho_err < 1e-5, "ortho_err={ortho_err}");
        assert!(
            res.aligned_frob_err < res.initial_frob_err,
            "aligned={} vs initial={}",
            res.aligned_frob_err,
            res.initial_frob_err
        );
        assert!(solve_right_procrustes(&[1.0, f64::NAN, 0.0, 1.0], &[1.0; 4], 2, 2).is_err());
        assert!(orthogonality_error(&[], 1usize << 32).is_infinite());
    }
}
