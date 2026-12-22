// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #3: Stiefel-Manifold & Butterfly Orthogonal Gauges.
//!
//! Learns data-aware orthogonal rotations `Q ∈ O(d)` minimizing fourth-moment
//! activation/weight kurtosis `L(Q) = sum_i ||Q x_i||_4^4` via:
//! 1. Cayley retraction on the Stiefel manifold (`StiefelGauge`), and
//! 2. Structured `O(B log B)` Butterfly Givens factor chains (`ButterflyGauge`).

use thiserror::Error;

use crate::linalg::{frob_sq_f64, matmul_f64, transpose_f64};

/// Errors returned by Stiefel or Butterfly orthogonal gauge optimization.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StiefelError {
    /// Dimension or sample buffer shape is invalid.
    #[error("invalid Stiefel/Butterfly input for {context}: {detail}")]
    InvalidInput {
        /// Context string.
        context: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Linear solve failed during Cayley retraction.
    #[error("singular Cayley linear system at row {row}")]
    SingularCayley {
        /// Row index.
        row: usize,
    },
}

/// Dense orthogonal gauge `Q ∈ O(dim)` learned by Cayley retraction on the Stiefel manifold.
#[derive(Debug, Clone, PartialEq)]
pub struct StiefelGauge {
    dim: usize,
    /// Row-major `[dim, dim]` orthogonal matrix `Q`.
    q: Vec<f64>,
}

impl StiefelGauge {
    /// Identity orthogonal gauge of dimension `dim`.
    ///
    /// # Errors
    /// Returns [`StiefelError::InvalidInput`] if `dim == 0`.
    pub fn identity(dim: usize) -> Result<Self, StiefelError> {
        let dd = dim
            .checked_mul(dim)
            .ok_or_else(|| StiefelError::InvalidInput {
                context: "StiefelGauge::identity",
                detail: "dim overflow".to_string(),
            })?;
        if dim == 0 {
            return Err(StiefelError::InvalidInput {
                context: "StiefelGauge::identity",
                detail: "dim must be > 0".to_string(),
            });
        }
        let mut q = vec![0.0_f64; dd];
        for i in 0..dim {
            q[i * dim + i] = 1.0;
        }
        Ok(Self { dim, q })
    }

    /// Initialize from a custom square matrix `q` (`[dim, dim]`), checking finiteness and orthogonality.
    ///
    /// # Errors
    /// Returns [`StiefelError::InvalidInput`] on zero/overflow dim, length mismatch, non-finite
    /// entries, or `||Q^T Q - I||_F > 1e-4`.
    pub fn from_matrix(dim: usize, q: Vec<f64>) -> Result<Self, StiefelError> {
        let expected = dim
            .checked_mul(dim)
            .ok_or_else(|| StiefelError::InvalidInput {
                context: "StiefelGauge::from_matrix",
                detail: "dim overflow".to_string(),
            })?;
        if dim == 0 || q.len() != expected || q.iter().any(|v| !v.is_finite()) {
            return Err(StiefelError::InvalidInput {
                context: "StiefelGauge::from_matrix",
                detail: format!("invalid or non-finite matrix dim={dim}, len={}", q.len()),
            });
        }
        let gauge = Self { dim, q };
        let err = gauge.orthogonality_error();
        if !err.is_finite() || err > 1e-4 {
            return Err(StiefelError::InvalidInput {
                context: "StiefelGauge::from_matrix",
                detail: format!("matrix not orthogonal (err={err})"),
            });
        }
        Ok(gauge)
    }

    /// Optimize `Q ∈ O(dim)` via Cayley retraction to minimize `sum_i ||Q x_i||_4^4`.
    ///
    /// `samples` is row-major `[num_samples, dim]`.
    ///
    /// # Errors
    /// Returns [`StiefelError`] if shapes mismatch or Cayley solve fails.
    pub fn fit_kurtosis(
        dim: usize,
        samples: &[f64],
        num_samples: usize,
        iters: usize,
        step_size: f64,
    ) -> Result<Self, StiefelError> {
        let mut gauge = Self::identity(dim)?;
        let expected = num_samples
            .checked_mul(dim)
            .ok_or_else(|| StiefelError::InvalidInput {
                context: "StiefelGauge::fit_kurtosis",
                detail: format!("dimension overflow {num_samples}x{dim}"),
            })?;
        if num_samples == 0 || samples.len() != expected || samples.iter().any(|v| !v.is_finite()) {
            return Err(StiefelError::InvalidInput {
                context: "StiefelGauge::fit_kurtosis",
                detail: format!("invalid/non-finite samples={num_samples}x{dim}"),
            });
        }
        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(StiefelError::InvalidInput {
                context: "step_size",
                detail: "step_size must be finite and > 0".to_string(),
            });
        }

        let mut cur_loss = kurtosis_l4_loss(&gauge.q, dim, samples, num_samples);
        let scale = 1.0 / (num_samples as f64);

        for _ in 0..iters {
            // Euclidean gradient G = 4/M * sum_s (y_s^3) x_s^T
            let mut grad = vec![0.0_f64; dim * dim];
            let mut y = vec![0.0_f64; dim];
            for s in 0..num_samples {
                let x = &samples[s * dim..(s + 1) * dim];
                for (r, y_slot) in y.iter_mut().enumerate() {
                    let row = &gauge.q[r * dim..(r + 1) * dim];
                    let mut acc = 0.0_f64;
                    for (a, b) in row.iter().zip(x.iter()) {
                        acc += a * b;
                    }
                    *y_slot = acc;
                }
                for r in 0..dim {
                    let g3 = 4.0 * scale * y[r] * y[r] * y[r];
                    let g_row = &mut grad[r * dim..(r + 1) * dim];
                    for (dst, &xc) in g_row.iter_mut().zip(x.iter()) {
                        *dst += g3 * xc;
                    }
                }
            }

            // Skew-symmetric tangent A = G Q^T - Q G^T
            let qt = transpose_f64(&gauge.q, dim, dim);
            let gqt = matmul_f64(&grad, &qt, dim, dim, dim);
            let mut skew = vec![0.0_f64; dim * dim];
            let mut max_a = 0.0_f64;
            for i in 0..dim {
                for j in 0..dim {
                    let v = gqt[i * dim + j] - gqt[j * dim + i];
                    skew[i * dim + j] = v;
                    max_a = max_a.max(v.abs());
                }
            }
            if max_a < 1e-14 {
                break;
            }

            // Normalize skew step so initial step is scale-invariant, with backtracking line search.
            let mut eta = step_size / max_a.max(1.0);
            let mut accepted = false;
            for _ in 0..10 {
                let q_cand = cayley_step(&skew, &gauge.q, dim, eta)?;
                let cand_loss = kurtosis_l4_loss(&q_cand, dim, samples, num_samples);
                if cand_loss <= cur_loss {
                    gauge.q = q_cand;
                    cur_loss = cand_loss;
                    accepted = true;
                    break;
                }
                eta *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        Ok(gauge)
    }

    /// Gauge dimension `d`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Orthogonal matrix `Q` (`[dim, dim]`, row-major).
    #[must_use]
    pub fn matrix(&self) -> &[f64] {
        &self.q
    }

    /// Frobenius orthogonality error `||Q^T Q - I||_F`.
    #[must_use]
    pub fn orthogonality_error(&self) -> f64 {
        let qt = transpose_f64(&self.q, self.dim, self.dim);
        let qtq = matmul_f64(&qt, &self.q, self.dim, self.dim, self.dim);
        let mut diff = qtq;
        for i in 0..self.dim {
            diff[i * self.dim + i] -= 1.0;
        }
        frob_sq_f64(&diff).sqrt()
    }

    /// Rotate row-major vectors `X` (`[num_samples, dim]`) via `X Q^T`.
    ///
    /// # Errors
    /// Returns [`StiefelError::InvalidInput`] if `samples.len()` is not a multiple of `dim`.
    pub fn transform(&self, samples: &[f64]) -> Result<Vec<f64>, StiefelError> {
        if !samples.len().is_multiple_of(self.dim) {
            return Err(StiefelError::InvalidInput {
                context: "StiefelGauge::transform",
                detail: format!("len {} not divisible by {}", samples.len(), self.dim),
            });
        }
        let n = samples.len() / self.dim;
        let qt = transpose_f64(&self.q, self.dim, self.dim);
        Ok(matmul_f64(samples, &qt, n, self.dim, self.dim))
    }
}

/// Structured Butterfly orthogonal factor chain `Q = prod_{s=0}^{log2(B)-1} B_s(θ_s)`.
#[derive(Debug, Clone, PartialEq)]
pub struct ButterflyGauge {
    dim: usize,
    /// Stage angles `[log2(dim)][dim / 2]` for `(i, i ^ (1 << s))` Givens rotations.
    thetas: Vec<Vec<f64>>,
}

impl ButterflyGauge {
    /// Construct a Butterfly gauge initialized to Sylvester-Hadamard angles (`θ = π/4`) or zero.
    ///
    /// # Errors
    /// Returns [`StiefelError::InvalidInput`] if `dim < 2` or not a power of two.
    pub fn hadamard_init(dim: usize) -> Result<Self, StiefelError> {
        if dim < 2 || !dim.is_power_of_two() {
            return Err(StiefelError::InvalidInput {
                context: "ButterflyGauge::hadamard_init",
                detail: format!("dim={dim} must be power of two >= 2"),
            });
        }
        let stages = dim.trailing_zeros() as usize;
        let frac_pi_4 = std::f64::consts::FRAC_PI_4;
        Ok(Self {
            dim,
            thetas: vec![vec![frac_pi_4; dim / 2]; stages],
        })
    }

    /// Fit Butterfly Givens angles to minimize fourth-moment kurtosis `sum_i ||Q x_i||_4^4`.
    ///
    /// # Errors
    /// Returns [`StiefelError::InvalidInput`] on invalid dimension or sample slice.
    pub fn fit_kurtosis(
        dim: usize,
        samples: &[f64],
        num_samples: usize,
        sweeps: usize,
    ) -> Result<Self, StiefelError> {
        let expected = num_samples
            .checked_mul(dim)
            .ok_or_else(|| StiefelError::InvalidInput {
                context: "ButterflyGauge::fit_kurtosis",
                detail: format!("dimension overflow {num_samples}x{dim}"),
            })?;
        if num_samples == 0 || samples.len() != expected || samples.iter().any(|v| !v.is_finite()) {
            return Err(StiefelError::InvalidInput {
                context: "ButterflyGauge::fit_kurtosis",
                detail: format!(
                    "invalid/non-finite num_samples={num_samples}, len={}",
                    samples.len()
                ),
            });
        }
        let mut gauge = Self::hadamard_init(dim)?;
        let mut cur_loss = gauge.kurtosis_l4(samples, num_samples);
        let deltas = [0.25_f64, -0.25, 0.08, -0.08, 0.02, -0.02];

        for _ in 0..sweeps {
            let mut improved = false;
            for s in 0..gauge.thetas.len() {
                for p in 0..(dim / 2) {
                    let orig = gauge.thetas[s][p];
                    let mut best_theta = orig;
                    for &d in &deltas {
                        gauge.thetas[s][p] = orig + d;
                        let loss = gauge.kurtosis_l4(samples, num_samples);
                        if loss < cur_loss - 1e-12 {
                            cur_loss = loss;
                            best_theta = orig + d;
                            improved = true;
                        }
                    }
                    gauge.thetas[s][p] = best_theta;
                }
            }
            if !improved {
                break;
            }
        }
        Ok(gauge)
    }

    /// Apply forward Butterfly transform `y = Q x` in-place in `O(B log B)` ops.
    ///
    /// # Errors
    /// Returns [`StiefelError::InvalidInput`] if `x.len() != self.dim`.
    pub fn forward_vec_inplace(&self, x: &mut [f64]) -> Result<(), StiefelError> {
        self.apply_stages(x, false)
    }

    /// Apply inverse Butterfly transform `x = Q^T y` in-place in `O(B log B)` ops.
    ///
    /// # Errors
    /// Returns [`StiefelError::InvalidInput`] if `y.len() != self.dim`.
    pub fn inverse_vec_inplace(&self, y: &mut [f64]) -> Result<(), StiefelError> {
        self.apply_stages(y, true)
    }

    fn apply_stages(&self, v: &mut [f64], inverse: bool) -> Result<(), StiefelError> {
        if v.len() != self.dim {
            return Err(StiefelError::InvalidInput {
                context: if inverse {
                    "ButterflyGauge::inverse_vec_inplace"
                } else {
                    "ButterflyGauge::forward_vec_inplace"
                },
                detail: format!("expected len {}, got {}", self.dim, v.len()),
            });
        }
        let n_stages = self.thetas.len();
        for step in 0..n_stages {
            let s = if inverse { n_stages - 1 - step } else { step };
            let stride = 1usize << s;
            let mut pair_idx = 0usize;
            for base in (0..self.dim).step_by(stride * 2) {
                for off in 0..stride {
                    let (i, j) = (base + off, base + off + stride);
                    let (sin_t, cos_t) = self.thetas[s][pair_idx].sin_cos();
                    let (vi, vj) = (v[i], v[j]);
                    if inverse {
                        v[i] = cos_t * vi - sin_t * vj;
                        v[j] = sin_t * vi + cos_t * vj;
                    } else {
                        v[i] = cos_t * vi + sin_t * vj;
                        v[j] = -sin_t * vi + cos_t * vj;
                    }
                    pair_idx += 1;
                }
            }
        }
        Ok(())
    }

    /// Materialize the dense `[dim, dim]` orthogonal matrix `Q`.
    #[must_use]
    pub fn to_matrix(&self) -> Vec<f64> {
        let mut q = vec![0.0_f64; self.dim * self.dim];
        let mut col = vec![0.0_f64; self.dim];
        for c in 0..self.dim {
            col.fill(0.0);
            col[c] = 1.0;
            let _ = self.forward_vec_inplace(&mut col);
            for r in 0..self.dim {
                q[r * self.dim + c] = col[r];
            }
        }
        q
    }

    fn kurtosis_l4(&self, samples: &[f64], num_samples: usize) -> f64 {
        let mut total = 0.0_f64;
        let mut buf = vec![0.0_f64; self.dim];
        for s in 0..num_samples {
            buf.copy_from_slice(&samples[s * self.dim..(s + 1) * self.dim]);
            let _ = self.forward_vec_inplace(&mut buf);
            total += buf.iter().map(|&v| v.powi(4)).sum::<f64>();
        }
        total / (num_samples as f64)
    }
}

fn kurtosis_l4_loss(q: &[f64], dim: usize, samples: &[f64], num_samples: usize) -> f64 {
    let mut total = 0.0_f64;
    for s in 0..num_samples {
        let x = &samples[s * dim..(s + 1) * dim];
        for r in 0..dim {
            let y: f64 = q[r * dim..(r + 1) * dim]
                .iter()
                .zip(x.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            total += y.powi(4);
        }
    }
    total / (num_samples as f64)
}

/// Solve `(I + eta/2 * A) Q_next = (I - eta/2 * A) Q`.
fn cayley_step(skew: &[f64], q: &[f64], dim: usize, eta: f64) -> Result<Vec<f64>, StiefelError> {
    let h = 0.5 * eta;
    let mut lhs = vec![0.0_f64; dim * dim];
    let mut rhs_a = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let eye = if i == j { 1.0 } else { 0.0 };
            lhs[i * dim + j] = eye + h * skew[i * dim + j];
            rhs_a[i * dim + j] = eye - h * skew[i * dim + j];
        }
    }
    let mut rhs = matmul_f64(&rhs_a, q, dim, dim, dim);

    // Gaussian elimination with partial pivoting on [lhs | rhs].
    for col in 0..dim {
        let mut pivot_row = col;
        let mut pivot_val = lhs[col * dim + col].abs();
        for r in (col + 1)..dim {
            let val = lhs[r * dim + col].abs();
            if val > pivot_val {
                pivot_val = val;
                pivot_row = r;
            }
        }
        if pivot_val < 1e-14 || !pivot_val.is_finite() {
            return Err(StiefelError::SingularCayley { row: col });
        }
        if pivot_row != col {
            for c in 0..dim {
                lhs.swap(col * dim + c, pivot_row * dim + c);
                rhs.swap(col * dim + c, pivot_row * dim + c);
            }
        }
        let inv_piv = 1.0 / lhs[col * dim + col];
        lhs[col * dim + col..col * dim + dim]
            .iter_mut()
            .for_each(|v| *v *= inv_piv);
        rhs[col * dim..col * dim + dim]
            .iter_mut()
            .for_each(|v| *v *= inv_piv);
        for r in 0..dim {
            let factor = lhs[r * dim + col];
            if r == col || factor == 0.0 {
                continue;
            }
            for c in col..dim {
                lhs[r * dim + c] -= factor * lhs[col * dim + c];
            }
            for c in 0..dim {
                rhs[r * dim + c] -= factor * rhs[col * dim + c];
            }
        }
    }
    Ok(rhs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{SplitMix64, sylvester_wht_inplace};

    #[test]
    fn stiefel_and_butterfly_reduce_kurtosis_and_preserve_orthogonality() {
        let mut rng = SplitMix64::new(0x571E_FE13);
        let dim = 16;
        let num_samples = 64;
        // Heavy-tailed channel-aligned spikes: channel 0 has huge amplitude, others small.
        let mut samples = vec![0.0_f64; num_samples * dim];
        for s in 0..num_samples {
            for c in 0..dim {
                let amp = if c == 0 { 10.0 } else { 0.3 };
                samples[s * dim + c] = amp * rng.next_normal_f64();
            }
        }

        // Baseline Sylvester-Hadamard L4 kurtosis
        let mut had_samples = samples.clone();
        let mut had_l4 = 0.0_f64;
        for s in 0..num_samples {
            let sl = &mut had_samples[s * dim..(s + 1) * dim];
            sylvester_wht_inplace(sl).unwrap();
            had_l4 += sl.iter().map(|&v| v.powi(4)).sum::<f64>();
        }
        had_l4 /= num_samples as f64;

        let stiefel = StiefelGauge::fit_kurtosis(dim, &samples, num_samples, 30, 0.5).unwrap();
        assert!(stiefel.orthogonality_error() < 1e-5);
        let rot = stiefel.transform(&samples).unwrap();
        let stiefel_l4 = rot.iter().map(|&v| v.powi(4)).sum::<f64>() / (num_samples as f64);
        let orig_l4 = samples.iter().map(|&v| v.powi(4)).sum::<f64>() / (num_samples as f64);
        assert!(stiefel_l4 < orig_l4 && stiefel_l4 <= had_l4 + 1e-6);

        let bfly = ButterflyGauge::fit_kurtosis(dim, &samples, num_samples, 3).unwrap();
        let bfly_stiefel = StiefelGauge::from_matrix(dim, bfly.to_matrix()).unwrap();
        assert!(bfly_stiefel.orthogonality_error() < 1e-10);
        assert!(bfly.kurtosis_l4(&samples, num_samples) <= had_l4 + 1e-6);

        let mut v = samples[..dim].to_vec();
        let orig_v = v.clone();
        bfly.forward_vec_inplace(&mut v).unwrap();
        bfly.inverse_vec_inplace(&mut v).unwrap();
        assert!(orig_v.iter().zip(&v).all(|(a, b)| (a - b).abs() < 1e-12));
        assert!(bfly.forward_vec_inplace(&mut [0.0; 4]).is_err());
        assert!(bfly.inverse_vec_inplace(&mut [0.0; 4]).is_err());
        assert!(StiefelGauge::from_matrix(2, vec![1.0, 1.0, 0.0, 1.0]).is_err());
        assert!(StiefelGauge::from_matrix(2, vec![1.0, f64::NAN, 0.0, 1.0]).is_err());
        assert!(ButterflyGauge::fit_kurtosis(2, &[f64::NAN, 1.0], 1, 1).is_err());
        assert!(ButterflyGauge::fit_kurtosis(2, &[], usize::MAX / 2 + 1, 1).is_err());
    }
}
