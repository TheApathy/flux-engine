// SPDX-License-Identifier: AGPL-3.0-only

//! Directed-rounding certified quantization drift and gauge orthogonality bounds (Tier W2).
//!
//! Provides mathematically sound IEEE-754 binary64 outward-rounded interval arithmetic
//! primitives and proof-carrying spectral, Frobenius, and orthogonality upper bounds:
//!
//! - **Frobenius bound**: outward-rounded upper bound $\ge \|W - \hat{W}\|_F$.
//! - **Schur spectral bound**: outward-rounded upper bound
//!   $\ge \sqrt{\|E\|_1 \|E\|_\infty} \ge \|E\|_2$.
//! - **Weyl deflated spectral bound**: constructs an untrusted rank-$r$ approximation
//!   $E_r = U \Sigma V^T$ via implicit power iteration, then *certifies* both
//!   $\overline{\|E_r\|_2} \ge \|U\|_2 \|\Sigma\|_2 \|V\|_2$ (via certified Gram
//!   orthogonality bounds on $U$ and $V$) and $\overline{\|E - E_r\|_F}$ via outward-rounded
//!   interval arithmetic, yielding a sound upper bound
//!   $\|E\|_2 \le \min(\overline{\|E\|_F}, \overline{\sqrt{\|E\|_1\|E\|_\infty}}, \overline{\|E_r\|_2} + \overline{\|E - E_r\|_F})$.
//! - **Gauge orthogonality bound**: outward-rounded upper bound $\ge \|Q^T Q - I\|_F$
//!   for Hadamard, Stiefel, and Procrustes gauge transforms.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum implicit power-iteration steps per singular triplet proposal.
const MAX_POWER_ITERS: usize = 24;

/// Relative convergence tolerance on the untrusted Rayleigh quotient proposal.
const POWER_ITER_REL_TOL: f64 = 1e-8;

/// Errors returned by directed-rounding weight certification routines.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum WeightCertError {
    /// An input contained `NaN` or `±Inf`.
    #[error("non-finite floating-point value in {context}")]
    NonFinite {
        /// Calling routine context.
        context: &'static str,
    },
    /// An input violated a mathematical domain precondition (e.g. negative `sqrt` or zero divisor).
    #[error("invalid mathematical domain in {context}: {detail}")]
    InvalidDomain {
        /// Calling routine context.
        context: &'static str,
        /// Human-readable reason.
        detail: &'static str,
    },
    /// Intermediate or output value overflowed finite IEEE-754 binary64 range.
    #[error("floating-point overflow in {context}")]
    Overflow {
        /// Calling routine context.
        context: &'static str,
    },
    /// Matrix or vector shape is zero, mismatched, or overflows `usize`.
    #[error("invalid shape in {context}: {detail}")]
    InvalidShape {
        /// Calling routine context.
        context: &'static str,
        /// Human-readable reason.
        detail: String,
    },
}

/// Directed-rounding IEEE-754 binary64 upward addition returning $r \ge a + b$.
///
/// # Proof of Soundness
/// Under IEEE-754 default round-to-nearest-even (`RN`), for finite $a, b$ with finite
/// $s = \mathrm{RN}(a + b)$, no representable binary64 value lies strictly between $s$
/// and $s^+ = \mathrm{next\_up}(s)$. If $a + b > s^+$ held, then $|(a + b) - s^+| < |(a + b) - s|$,
/// contradicting $s = \mathrm{RN}(a + b)$. Therefore $a + b \le s^+$. Exact zero and exact
/// cancellation ($a = -b$) return the exact sum without inflation.
///
/// # Errors
/// Returns [`WeightCertError::NonFinite`] if either input is non-finite, or
/// [`WeightCertError::Overflow`] if the upward-rounded result exceeds `f64::MAX`.
#[inline]
pub fn add_up(a: f64, b: f64) -> Result<f64, WeightCertError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(WeightCertError::NonFinite { context: "add_up" });
    }
    if a == 0.0 {
        return Ok(if b == 0.0 { 0.0 } else { b });
    }
    if b == 0.0 {
        return Ok(a);
    }
    if a == -b {
        return Ok(0.0);
    }
    let sum = a + b;
    if !sum.is_finite() {
        return Err(WeightCertError::Overflow { context: "add_up" });
    }
    let up = sum.next_up();
    if !up.is_finite() {
        return Err(WeightCertError::Overflow { context: "add_up" });
    }
    Ok(up)
}

/// Directed-rounding IEEE-754 binary64 downward addition returning $r \le a + b$.
///
/// # Proof of Soundness
/// Dual to [`add_up`]: for finite $s = \mathrm{RN}(a + b)$ and $s^- = \mathrm{next\_down}(s)$,
/// $a + b < s^-$ would contradict $s = \mathrm{RN}(a + b)$, so $s^- \le a + b$.
///
/// # Errors
/// Returns [`WeightCertError::NonFinite`] on non-finite inputs or
/// [`WeightCertError::Overflow`] if the downward-rounded result overflows `-f64::MAX`.
#[inline]
pub fn add_down(a: f64, b: f64) -> Result<f64, WeightCertError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(WeightCertError::NonFinite {
            context: "add_down",
        });
    }
    if a == 0.0 {
        return Ok(if b == 0.0 { 0.0 } else { b });
    }
    if b == 0.0 {
        return Ok(a);
    }
    if a == -b {
        return Ok(0.0);
    }
    let sum = a + b;
    if !sum.is_finite() {
        return Err(WeightCertError::Overflow {
            context: "add_down",
        });
    }
    let dn = sum.next_down();
    if !dn.is_finite() {
        return Err(WeightCertError::Overflow {
            context: "add_down",
        });
    }
    Ok(dn)
}

/// Directed-rounding IEEE-754 binary64 upward subtraction returning $r \ge a - b$.
///
/// # Errors
/// Propagates [`WeightCertError::NonFinite`] or [`WeightCertError::Overflow`] from [`add_up`].
#[inline]
pub fn sub_up(a: f64, b: f64) -> Result<f64, WeightCertError> {
    add_up(a, -b)
}

/// Directed-rounding IEEE-754 binary64 downward subtraction returning $r \le a - b$.
///
/// # Errors
/// Propagates [`WeightCertError::NonFinite`] or [`WeightCertError::Overflow`] from [`add_down`].
#[inline]
pub fn sub_down(a: f64, b: f64) -> Result<f64, WeightCertError> {
    add_down(a, -b)
}

/// Directed-rounding IEEE-754 binary64 upward multiplication returning $r \ge a \cdot b$.
///
/// # Proof of Soundness
/// If $a = 0$ or $b = 0$, the exact product is $0$. Otherwise, for finite $p = \mathrm{RN}(ab)$,
/// $ab > p^+ = \mathrm{next\_up}(p)$ is impossible under round-to-nearest-even, including
/// subnormal underflow ($p = \pm 0.0 \implies p^+ = 2^{-1074} > \frac{1}{2} \cdot 2^{-1074} \ge ab$).
/// Therefore $ab \le p^+$.
///
/// # Errors
/// Returns [`WeightCertError::NonFinite`] on non-finite inputs or
/// [`WeightCertError::Overflow`] if the upward-rounded product exceeds `f64::MAX`.
#[inline]
pub fn mul_up(a: f64, b: f64) -> Result<f64, WeightCertError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(WeightCertError::NonFinite { context: "mul_up" });
    }
    if a == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let prod = a * b;
    if !prod.is_finite() {
        return Err(WeightCertError::Overflow { context: "mul_up" });
    }
    let up = prod.next_up();
    if !up.is_finite() {
        return Err(WeightCertError::Overflow { context: "mul_up" });
    }
    Ok(up)
}

/// Directed-rounding IEEE-754 binary64 downward multiplication returning $r \le a \cdot b$.
///
/// # Proof of Soundness
/// Dual to [`mul_up`]: for finite $p = \mathrm{RN}(ab)$, $ab < p^- = \mathrm{next\_down}(p)$
/// contradicts round-to-nearest-even (including underflow to $\pm 0.0$, where
/// $p^- = -2^{-1074} < -\frac{1}{2} \cdot 2^{-1074} \le ab$). Thus $p^- \le ab$.
///
/// # Errors
/// Returns [`WeightCertError::NonFinite`] on non-finite inputs or
/// [`WeightCertError::Overflow`] if the downward-rounded product overflows `-f64::MAX`.
#[inline]
pub fn mul_down(a: f64, b: f64) -> Result<f64, WeightCertError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(WeightCertError::NonFinite {
            context: "mul_down",
        });
    }
    if a == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let prod = a * b;
    if !prod.is_finite() {
        return Err(WeightCertError::Overflow {
            context: "mul_down",
        });
    }
    let dn = prod.next_down();
    if !dn.is_finite() {
        return Err(WeightCertError::Overflow {
            context: "mul_down",
        });
    }
    Ok(dn)
}

/// Directed-rounding IEEE-754 binary64 upward division returning $r \ge a / b$.
///
/// # Proof of Soundness
/// Rejects non-finite operands and $b = 0$. When $a = 0$, returns exact $0$. Otherwise
/// $q = \mathrm{RN}(a / b)$ satisfies $a / b \le q^+ = \mathrm{next\_up}(q)$ by the
/// IEEE-754 correctly-rounded division guarantee (including underflow to $\pm 0.0$).
///
/// # Errors
/// Returns [`WeightCertError::NonFinite`] on non-finite inputs,
/// [`WeightCertError::InvalidDomain`] if `b == 0.0`, or
/// [`WeightCertError::Overflow`] if the upward-rounded quotient exceeds `f64::MAX`.
#[inline]
pub fn div_up(a: f64, b: f64) -> Result<f64, WeightCertError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(WeightCertError::NonFinite { context: "div_up" });
    }
    if b == 0.0 {
        return Err(WeightCertError::InvalidDomain {
            context: "div_up",
            detail: "division by zero",
        });
    }
    if a == 0.0 {
        return Ok(0.0);
    }
    let quot = a / b;
    if !quot.is_finite() {
        return Err(WeightCertError::Overflow { context: "div_up" });
    }
    let up = quot.next_up();
    if !up.is_finite() {
        return Err(WeightCertError::Overflow { context: "div_up" });
    }
    Ok(up)
}

/// Directed-rounding IEEE-754 binary64 downward division returning $r \le a / b$.
///
/// # Errors
/// Returns [`WeightCertError::NonFinite`] on non-finite inputs,
/// [`WeightCertError::InvalidDomain`] if `b == 0.0`, or
/// [`WeightCertError::Overflow`] if the downward-rounded quotient overflows `-f64::MAX`.
#[inline]
pub fn div_down(a: f64, b: f64) -> Result<f64, WeightCertError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(WeightCertError::NonFinite {
            context: "div_down",
        });
    }
    if b == 0.0 {
        return Err(WeightCertError::InvalidDomain {
            context: "div_down",
            detail: "division by zero",
        });
    }
    if a == 0.0 {
        return Ok(0.0);
    }
    let quot = a / b;
    if !quot.is_finite() {
        return Err(WeightCertError::Overflow {
            context: "div_down",
        });
    }
    let dn = quot.next_down();
    if !dn.is_finite() {
        return Err(WeightCertError::Overflow {
            context: "div_down",
        });
    }
    Ok(dn)
}

/// Directed-rounding IEEE-754 binary64 upward square root returning $r \ge \sqrt{a}$.
///
/// # Proof of Soundness
/// IEEE-754 mandates correctly-rounded `sqrt` (`RN`). For $a = 0$, $\sqrt{0} = 0$ is exact.
/// For finite $a > 0$, $s = \mathrm{RN}(\sqrt{a}) \le \sqrt{\mathrm{f64::MAX}} \approx 1.34 \times 10^{154}$,
/// so $s^+ = \mathrm{next\_up}(s)$ is always finite and satisfies $\sqrt{a} \le s^+$.
///
/// # Errors
/// Returns [`WeightCertError::NonFinite`] if `a` is non-finite or
/// [`WeightCertError::InvalidDomain`] if `a < 0.0`.
#[inline]
pub fn sqrt_up(a: f64) -> Result<f64, WeightCertError> {
    if !a.is_finite() {
        return Err(WeightCertError::NonFinite { context: "sqrt_up" });
    }
    if a < 0.0 {
        return Err(WeightCertError::InvalidDomain {
            context: "sqrt_up",
            detail: "negative radicand",
        });
    }
    if a == 0.0 {
        return Ok(0.0);
    }
    let root = a.sqrt();
    if !root.is_finite() {
        return Err(WeightCertError::Overflow { context: "sqrt_up" });
    }
    let up = root.next_up();
    if !up.is_finite() {
        return Err(WeightCertError::Overflow { context: "sqrt_up" });
    }
    Ok(up)
}

/// Directed-rounding IEEE-754 binary64 downward square root returning $0 \le r \le \sqrt{a}$.
///
/// # Errors
/// Returns [`WeightCertError::NonFinite`] if `a` is non-finite or
/// [`WeightCertError::InvalidDomain`] if `a < 0.0`.
#[inline]
pub fn sqrt_down(a: f64) -> Result<f64, WeightCertError> {
    if !a.is_finite() {
        return Err(WeightCertError::NonFinite {
            context: "sqrt_down",
        });
    }
    if a < 0.0 {
        return Err(WeightCertError::InvalidDomain {
            context: "sqrt_down",
            detail: "negative radicand",
        });
    }
    if a == 0.0 {
        return Ok(0.0);
    }
    let root = a.sqrt();
    if !root.is_finite() {
        return Err(WeightCertError::Overflow {
            context: "sqrt_down",
        });
    }
    let dn = root.next_down().max(0.0);
    Ok(dn)
}

/// Directed-rounding upper bound on $|a - b|$.
///
/// # Proof of Soundness
/// If $a = b$, exact $|a - b| = 0$. Otherwise $\max(a, b) > \min(a, b)$, so
/// $|a - b| = \max(a, b) - \min(a, b) \le \mathrm{add\_up}(\max(a, b), -\min(a, b))$.
///
/// # Errors
/// Returns [`WeightCertError::NonFinite`] or [`WeightCertError::Overflow`].
#[inline]
pub fn abs_diff_up(a: f64, b: f64) -> Result<f64, WeightCertError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(WeightCertError::NonFinite {
            context: "abs_diff_up",
        });
    }
    if a == b {
        return Ok(0.0);
    }
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    add_up(hi, -lo)
}

/// Closed outward-rounded IEEE-754 binary64 interval `[lo, hi]`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    const ZERO: Self = Self { lo: 0.0, hi: 0.0 };
    const ONE: Self = Self { lo: 1.0, hi: 1.0 };

    #[inline]
    fn sub_points(a: f64, b: f64) -> Result<Self, WeightCertError> {
        Ok(Self {
            lo: sub_down(a, b)?,
            hi: sub_up(a, b)?,
        })
    }

    #[inline]
    fn mul_points(a: f64, b: f64) -> Result<Self, WeightCertError> {
        Ok(Self {
            lo: mul_down(a, b)?,
            hi: mul_up(a, b)?,
        })
    }

    #[inline]
    fn add(self, rhs: Self) -> Result<Self, WeightCertError> {
        Ok(Self {
            lo: add_down(self.lo, rhs.lo)?,
            hi: add_up(self.hi, rhs.hi)?,
        })
    }

    #[inline]
    fn sub(self, rhs: Self) -> Result<Self, WeightCertError> {
        Ok(Self {
            lo: sub_down(self.lo, rhs.hi)?,
            hi: sub_up(self.hi, rhs.lo)?,
        })
    }

    #[inline]
    fn mul_point(self, scalar: f64) -> Result<Self, WeightCertError> {
        if !scalar.is_finite() {
            return Err(WeightCertError::NonFinite {
                context: "Interval::mul_point",
            });
        }
        if scalar == 0.0 {
            return Ok(Self::ZERO);
        }
        if scalar > 0.0 {
            Ok(Self {
                lo: mul_down(self.lo, scalar)?,
                hi: mul_up(self.hi, scalar)?,
            })
        } else {
            Ok(Self {
                lo: mul_down(self.hi, scalar)?,
                hi: mul_up(self.lo, scalar)?,
            })
        }
    }

    /// Exact upper bound on `max_{x in [lo, hi]} |x|`.
    #[inline]
    fn abs_upper(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}

/// Mathematically sound directed-rounding upper bounds on quantization drift $E = W - \hat{W}$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CertifiedDriftBounds {
    /// Sound upper bound $\ge \|W - \hat{W}\|_F$.
    pub frobenius_upper: f64,
    /// Sound upper bound $\ge \sqrt{\|E\|_1 \|E\|_\infty} \ge \|E\|_2$ (Schur's theorem).
    pub schur_spectral_upper: f64,
    /// Tight sound upper bound $\ge \|E\|_2$ via rank-$r$ Weyl deflation, clamped by
    /// `min(frobenius_upper, schur_spectral_upper, weyl_raw)`.
    pub weyl_spectral_upper: f64,
    /// Sound upper bound $\ge \max_{i,j} |W_{ij} - \hat{W}_{ij}|$.
    pub max_abs_error: f64,
    /// Sound upper bound $\ge \|W - \hat{W}\|_F / \|W\|_F$ (`0.0` when $E = 0$, `+inf` when $W = 0 \land E \ne 0$).
    pub relative_frobenius_upper: f64,
}

/// Compute mathematically sound directed-rounding upper bounds on quantization drift
/// $E = W - \hat{W}$ for row-major `[rows, cols]` matrices.
///
/// `deflate_rank` controls how many top singular components are deflated via implicit
/// power iteration before certifying the residual via Weyl's inequality. Setting
/// `deflate_rank = 0` skips deflation and sets `weyl_spectral_upper = min(frobenius_upper, schur_spectral_upper)`.
///
/// # Errors
/// Returns [`WeightCertError`] if `rows == 0`, `cols == 0`, `rows * cols` overflows,
/// slice lengths mismatch, any entry is non-finite, or an intermediate bound overflows `f64`.
pub fn certify_matrix_drift(
    reference: &[f32],
    quantized: &[f32],
    rows: usize,
    cols: usize,
    deflate_rank: usize,
) -> Result<CertifiedDriftBounds, WeightCertError> {
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| WeightCertError::InvalidShape {
            context: "certify_matrix_drift",
            detail: format!("dimension overflow {rows}x{cols}"),
        })?;
    if rows == 0 || cols == 0 || reference.len() != total || quantized.len() != total {
        return Err(WeightCertError::InvalidShape {
            context: "certify_matrix_drift",
            detail: format!(
                "expected {rows}x{cols} ({total} elements), got ref={} quant={}",
                reference.len(),
                quantized.len()
            ),
        });
    }

    let mut frob_sq_up = 0.0_f64;
    let mut ref_sq_dn = 0.0_f64;
    let mut max_abs_error = 0.0_f64;
    let mut row_l1_up = vec![0.0_f64; rows];
    let mut col_l1_up = vec![0.0_f64; cols];
    let mut best_row = 0usize;
    let mut best_row_l1 = 0.0_f64;

    for (i, row_l1) in row_l1_up.iter_mut().enumerate() {
        let row_offset = i * cols;
        let mut r_sum = 0.0_f64;
        for (k, col_l1) in col_l1_up.iter_mut().enumerate() {
            let idx = row_offset + k;
            let r_val = f64::from(reference[idx]);
            let q_val = f64::from(quantized[idx]);
            if !r_val.is_finite() || !q_val.is_finite() {
                return Err(WeightCertError::NonFinite {
                    context: "certify_matrix_drift",
                });
            }

            let ref_sq = mul_down(r_val, r_val)?.max(0.0);
            ref_sq_dn = add_down(ref_sq_dn, ref_sq)?.max(0.0);

            let e_up = abs_diff_up(r_val, q_val)?;
            if e_up > max_abs_error {
                max_abs_error = e_up;
            }
            let e_sq = mul_up(e_up, e_up)?;
            frob_sq_up = add_up(frob_sq_up, e_sq)?;
            r_sum = add_up(r_sum, e_up)?;
            *col_l1 = add_up(*col_l1, e_up)?;
        }
        *row_l1 = r_sum;
        if r_sum > best_row_l1 {
            best_row_l1 = r_sum;
            best_row = i;
        }
    }

    let frobenius_upper = sqrt_up(frob_sq_up)?;
    let inf_norm_up = row_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let one_norm_up = col_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let schur_spectral_upper = sqrt_up(mul_up(one_norm_up, inf_norm_up)?)?;

    let relative_frobenius_upper = if frobenius_upper == 0.0 {
        0.0
    } else {
        let ref_frob_dn = sqrt_down(ref_sq_dn)?;
        if ref_frob_dn > 0.0 {
            div_up(frobenius_upper, ref_frob_dn)?
        } else {
            f64::INFINITY
        }
    };

    let base_spectral_upper = frobenius_upper.min(schur_spectral_upper);
    let max_rank = deflate_rank.min(rows).min(cols);

    let weyl_spectral_upper = if max_rank == 0 || max_abs_error == 0.0 {
        base_spectral_upper
    } else {
        match certified_weyl_deflation_upper(
            reference,
            quantized,
            rows,
            cols,
            max_rank,
            max_abs_error,
            best_row,
        ) {
            Ok(Some(weyl_raw)) => base_spectral_upper.min(weyl_raw),
            Ok(None) => base_spectral_upper,
            Err(err) => return Err(err),
        }
    };

    Ok(CertifiedDriftBounds {
        frobenius_upper,
        schur_spectral_upper,
        weyl_spectral_upper,
        max_abs_error,
        relative_frobenius_upper,
    })
}

/// Compute a mathematically sound directed-rounding upper bound on $\|Q^T Q - I\|_F$
/// for a row-major `[dim, dim]` square matrix `q`.
///
/// # Proof of Soundness
/// Each entry $(Q^T Q - I)_{ij} = \sum_{k=0}^{d-1} Q_{ki} Q_{kj} - \delta_{ij}$ is
/// enclosed in an outward-rounded interval $[l_{ij}, u_{ij}]$ via [`Interval`].
/// Then $|(Q^T Q - I)_{ij}| \le m_{ij} = \max(|l_{ij}|, |u_{ij}|)$, and by symmetry
/// of $Q^T Q - I$,
/// $\|Q^T Q - I\|_F^2 = \sum_i (Q^T Q - I)_{ii}^2 + 2 \sum_{i < j} (Q^T Q - I)_{ij}^2$,
/// which is summed upward with [`mul_up`]/[`add_up`] and square-rooted with [`sqrt_up`].
///
/// # Errors
/// Returns [`WeightCertError`] if `dim == 0`, `dim * dim` overflows, `q.len() != dim * dim`,
/// any entry is non-finite, or intermediate bounds overflow `f64`.
pub fn certify_orthogonality_upper(q: &[f64], dim: usize) -> Result<f64, WeightCertError> {
    let expected = dim
        .checked_mul(dim)
        .ok_or_else(|| WeightCertError::InvalidShape {
            context: "certify_orthogonality_upper",
            detail: format!("dimension overflow {dim}x{dim}"),
        })?;
    if dim == 0 || q.len() != expected {
        return Err(WeightCertError::InvalidShape {
            context: "certify_orthogonality_upper",
            detail: format!(
                "expected {dim}x{dim} ({expected} elements), got {}",
                q.len()
            ),
        });
    }
    if q.iter().any(|v| !v.is_finite()) {
        return Err(WeightCertError::NonFinite {
            context: "certify_orthogonality_upper",
        });
    }

    let mut sum_sq_up = 0.0_f64;
    for i in 0..dim {
        for j in i..dim {
            let mut acc = Interval::ZERO;
            for k in 0..dim {
                let prod = Interval::mul_points(q[k * dim + i], q[k * dim + j])?;
                acc = acc.add(prod)?;
            }
            if i == j {
                acc = acc.sub(Interval::ONE)?;
            }
            let mag = acc.abs_upper();
            let sq = mul_up(mag, mag)?;
            let contrib = if i == j { sq } else { add_up(sq, sq)? };
            sum_sq_up = add_up(sum_sq_up, contrib)?;
        }
    }
    sqrt_up(sum_sq_up)
}

/// Sound upper bound on $\|M\|_2$ for a column-stored `[dim_rows, rank]` factor `cols`.
///
/// Uses $\|M\|_2^2 = \|M^T M\|_2 \le 1 + \|M^T M - I_r\|_F$ (and additionally
/// $\|m_0\|_2 \le \sqrt{\overline{\|m_0\|_2^2}}$ when `rank == 1`).
fn certified_factor_spectral_upper(
    cols: &[Vec<f64>],
    dim_rows: usize,
) -> Result<f64, WeightCertError> {
    let rank = cols.len();
    let mut gram_err_sq_up = 0.0_f64;
    let mut single_col_sq_up = 0.0_f64;

    for (a, col_a) in cols.iter().enumerate() {
        for (b, col_b) in cols.iter().enumerate().skip(a) {
            let mut acc = Interval::ZERO;
            for (&va, &vb) in col_a.iter().zip(col_b.iter()).take(dim_rows) {
                let prod = Interval::mul_points(va, vb)?;
                acc = acc.add(prod)?;
            }
            if rank == 1 && a == 0 && b == 0 {
                single_col_sq_up = acc.hi.max(0.0);
            }
            if a == b {
                acc = acc.sub(Interval::ONE)?;
            }
            let mag = acc.abs_upper();
            let sq = mul_up(mag, mag)?;
            let contrib = if a == b { sq } else { add_up(sq, sq)? };
            gram_err_sq_up = add_up(gram_err_sq_up, contrib)?;
        }
    }

    let delta_frob_up = sqrt_up(gram_err_sq_up)?;
    let gram_bound = sqrt_up(add_up(1.0, delta_frob_up)?)?;
    if rank == 1 {
        let direct_bound = sqrt_up(single_col_sq_up)?;
        Ok(gram_bound.min(direct_bound))
    } else {
        Ok(gram_bound)
    }
}

/// Propose up to `max_rank` singular components via scale-normalized implicit power iteration,
/// then compute a mathematically sound Weyl upper bound on $\|E\|_2$.
fn certified_weyl_deflation_upper(
    reference: &[f32],
    quantized: &[f32],
    rows: usize,
    cols: usize,
    max_rank: usize,
    scale: f64,
    best_row: usize,
) -> Result<Option<f64>, WeightCertError> {
    let inv_scale = 1.0 / scale;
    if !inv_scale.is_finite() || inv_scale <= 0.0 {
        return Ok(None);
    }

    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(max_rank);
    let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(max_rank);
    let mut sigmas_scaled: Vec<f64> = Vec::with_capacity(max_rank);
    let mut sigmas: Vec<f64> = Vec::with_capacity(max_rank);

    let mut u_buf = vec![0.0_f64; rows];
    let mut v_buf = vec![0.0_f64; cols];

    for comp in 0..max_rank {
        // Initialize deterministic right vector candidate.
        if comp == 0 {
            let row_start = best_row * cols;
            for k in 0..cols {
                v_buf[k] = (f64::from(reference[row_start + k])
                    - f64::from(quantized[row_start + k]))
                    * inv_scale;
            }
        } else {
            for (k, slot) in v_buf.iter_mut().enumerate() {
                // Deterministic pseudo-orthogonal seed using golden-ratio Weyl sequence.
                let phase = ((comp.wrapping_add(1) as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((k as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    >> 11) as f64
                    * (1.0 / ((1u64 << 53) as f64));
                *slot = phase - 0.5;
            }
        }
        orthogonalize_twice(&mut v_buf, &v_cols);
        if !normalize_in_place(&mut v_buf) {
            break;
        }

        let mut prev_sigma = 0.0_f64;
        let mut converged_sigma = 0.0_f64;

        for iter in 0..MAX_POWER_ITERS {
            // u_buf = (E / scale - sum_{t < comp} sigma_t u_t v_t^T) * v_buf
            for (i, u_slot) in u_buf.iter_mut().enumerate() {
                let row_start = i * cols;
                let mut acc = 0.0_f64;
                for (k, &vk) in v_buf.iter().enumerate() {
                    let e = (f64::from(reference[row_start + k])
                        - f64::from(quantized[row_start + k]))
                        * inv_scale;
                    acc += e * vk;
                }
                *u_slot = acc;
            }
            for t in 0..u_cols.len() {
                let dot: f64 = v_cols[t].iter().zip(&v_buf).map(|(&a, &b)| a * b).sum();
                let coeff = sigmas_scaled[t] * dot;
                for (u_slot, &ut) in u_buf.iter_mut().zip(&u_cols[t]) {
                    *u_slot -= coeff * ut;
                }
            }
            orthogonalize_twice(&mut u_buf, &u_cols);
            let u_norm = vec_l2_norm(&u_buf);
            if !u_norm.is_finite() || u_norm <= 1e-15 {
                converged_sigma = 0.0;
                break;
            }
            let inv_u = 1.0 / u_norm;
            for slot in &mut u_buf {
                *slot *= inv_u;
            }

            // v_buf = (E / scale - sum_{t < comp} sigma_t u_t v_t^T)^T * u_buf
            v_buf.fill(0.0);
            for (i, &ui) in u_buf.iter().enumerate() {
                if ui == 0.0 {
                    continue;
                }
                let row_start = i * cols;
                for (k, v_slot) in v_buf.iter_mut().enumerate() {
                    let e = (f64::from(reference[row_start + k])
                        - f64::from(quantized[row_start + k]))
                        * inv_scale;
                    *v_slot += e * ui;
                }
            }
            for t in 0..u_cols.len() {
                let dot: f64 = u_cols[t].iter().zip(&u_buf).map(|(&a, &b)| a * b).sum();
                let coeff = sigmas_scaled[t] * dot;
                for (v_slot, &vt) in v_buf.iter_mut().zip(&v_cols[t]) {
                    *v_slot -= coeff * vt;
                }
            }
            orthogonalize_twice(&mut v_buf, &v_cols);
            let v_norm = vec_l2_norm(&v_buf);
            if !v_norm.is_finite() || v_norm <= 1e-15 {
                converged_sigma = 0.0;
                break;
            }
            let inv_v = 1.0 / v_norm;
            for slot in &mut v_buf {
                *slot *= inv_v;
            }
            converged_sigma = v_norm;

            if iter >= 1
                && (converged_sigma - prev_sigma).abs() <= POWER_ITER_REL_TOL * converged_sigma
            {
                break;
            }
            prev_sigma = converged_sigma;
        }

        let true_sigma = converged_sigma * scale;
        if !true_sigma.is_finite() || converged_sigma <= 1e-15 {
            break;
        }
        sigmas_scaled.push(converged_sigma);
        sigmas.push(true_sigma);
        u_cols.push(u_buf.clone());
        v_cols.push(v_buf.clone());
    }

    if sigmas.is_empty() {
        return Ok(None);
    }

    // ── Certification phase (independent of how U, Sigma, V were proposed) ──
    let u_spec_up = certified_factor_spectral_upper(&u_cols, rows)?;
    let v_spec_up = certified_factor_spectral_upper(&v_cols, cols)?;
    let sigma_max = sigmas.iter().copied().fold(0.0_f64, f64::max);
    let er_spec_up = mul_up(mul_up(u_spec_up, sigma_max)?, v_spec_up)?;

    // Outward-rounded Frobenius norm of residual E - U Sigma V^T.
    let rank = sigmas.len();
    let mut su_row = vec![Interval::ZERO; rank];
    let mut res_frob_sq_up = 0.0_f64;

    for (i, (ref_row, quant_row)) in reference
        .chunks_exact(cols)
        .zip(quantized.chunks_exact(cols))
        .enumerate()
    {
        for (su_slot, (&sigma_j, u_col)) in su_row.iter_mut().zip(sigmas.iter().zip(&u_cols)) {
            *su_slot = Interval::mul_points(sigma_j, u_col[i])?;
        }
        for (k, (&r_val, &q_val)) in ref_row.iter().zip(quant_row).enumerate() {
            let mut res = Interval::sub_points(f64::from(r_val), f64::from(q_val))?;
            for (su, v_col) in su_row.iter().zip(&v_cols) {
                let term = su.mul_point(v_col[k])?;
                res = res.sub(term)?;
            }
            let mag = res.abs_upper();
            let sq = mul_up(mag, mag)?;
            res_frob_sq_up = add_up(res_frob_sq_up, sq)?;
        }
    }

    let res_frob_up = sqrt_up(res_frob_sq_up)?;
    Ok(Some(add_up(er_spec_up, res_frob_up)?))
}

fn vec_l2_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &x in v {
        max_abs = max_abs.max(x.abs());
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let inv = 1.0 / max_abs;
    let sq_sum: f64 = v
        .iter()
        .map(|&x| {
            let s = x * inv;
            s * s
        })
        .sum();
    max_abs * sq_sum.sqrt()
}

fn orthogonalize_twice(vec: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for b in basis {
            let dot: f64 = vec.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            for (slot, &bi) in vec.iter_mut().zip(b.iter()) {
                *slot -= dot * bi;
            }
        }
    }
}

fn normalize_in_place(v: &mut [f64]) -> bool {
    let norm = vec_l2_norm(v);
    if !norm.is_finite() || norm <= 1e-15 {
        return false;
    }
    let inv = 1.0 / norm;
    for slot in v {
        *slot *= inv;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{SplitMix64, sylvester_wht_inplace, thin_svd_f64};

    fn true_norms(reference: &[f32], quantized: &[f32], rows: usize, cols: usize) -> (f64, f64) {
        let err: Vec<f64> = reference
            .iter()
            .zip(quantized.iter())
            .map(|(&r, &q)| f64::from(r) - f64::from(q))
            .collect();
        let frob = err.iter().map(|&x| x * x).sum::<f64>().sqrt();
        let (_, s, _) = thin_svd_f64(&err, rows, cols).expect("thin_svd_f64");
        let spec = s.first().copied().unwrap_or(0.0);
        (spec, frob)
    }

    #[test]
    fn directed_rounding_primitives_bound_exact_results_and_reject_non_finite() {
        // Exact 0 preserved without inflation.
        assert_eq!(add_up(0.0, 0.0).unwrap(), 0.0);
        assert_eq!(add_up(1.5, -1.5).unwrap(), 0.0);
        assert_eq!(mul_up(0.0, 1e300).unwrap(), 0.0);
        assert_eq!(div_up(0.0, 7.0).unwrap(), 0.0);
        assert_eq!(sqrt_up(0.0).unwrap(), 0.0);

        // Subnormal underflow in mul_up stays strictly positive (>= exact positive product).
        let tiny = 1e-200_f64;
        let underflow_up = mul_up(tiny, tiny).unwrap();
        assert!(
            underflow_up > 0.0,
            "expected positive upper bound on underflow"
        );
        assert_eq!(underflow_up, f64::from_bits(1));

        // 1/3 upward vs downward bracket exact 1/3.
        let third_dn = div_down(1.0, 3.0).unwrap();
        let third_up = div_up(1.0, 3.0).unwrap();
        assert!(third_dn < 1.0 / 3.0 || (third_dn == 1.0 / 3.0 && third_dn * 3.0 <= 1.0));
        assert!(third_up > third_dn);
        assert!(mul_up(third_up, 3.0).unwrap() >= 1.0);
        assert!(mul_down(third_dn, 3.0).unwrap() <= 1.0);

        // sqrt_up(2)^2 >= 2 and sqrt_down(2)^2 <= 2.
        let s2_up = sqrt_up(2.0).unwrap();
        let s2_dn = sqrt_down(2.0).unwrap();
        assert!(s2_up * s2_up >= 2.0);
        assert!(s2_dn * s2_dn <= 2.0);

        // Non-finite and domain errors fail closed.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(add_up(bad, 1.0).is_err());
            assert!(add_up(1.0, bad).is_err());
            assert!(mul_up(bad, 1.0).is_err());
            assert!(div_up(bad, 1.0).is_err());
            assert!(div_up(1.0, bad).is_err());
            assert!(sqrt_up(bad).is_err());
        }
        assert!(div_up(1.0, 0.0).is_err());
        assert!(div_up(1.0, -0.0).is_err());
        assert!(sqrt_up(-1e-300).is_err());
        assert!(add_up(f64::MAX, f64::MAX).is_err());
        assert!(mul_up(f64::MAX, 2.0).is_err());
    }

    #[test]
    fn bounds_hold_and_weyl_is_tight_on_rank1_matrix() {
        let rows = 16;
        let cols = 12;
        let mut rng = SplitMix64::new(0xC3A7_0001);
        let u: Vec<f32> = (0..rows).map(|_| rng.next_normal_f64() as f32).collect();
        let v: Vec<f32> = (0..cols).map(|_| rng.next_normal_f64() as f32).collect();

        let reference: Vec<f32> = (0..rows * cols)
            .map(|_| (rng.next_normal_f64() * 2.0) as f32)
            .collect();
        let mut quantized = reference.clone();
        for i in 0..rows {
            for j in 0..cols {
                quantized[i * cols + j] = reference[i * cols + j] - u[i] * v[j];
            }
        }

        let (true_spec, true_frob) = true_norms(&reference, &quantized, rows, cols);
        let bounds = certify_matrix_drift(&reference, &quantized, rows, cols, 2).unwrap();

        assert!(
            bounds.frobenius_upper >= true_frob,
            "frob {} < true {}",
            bounds.frobenius_upper,
            true_frob
        );
        assert!(
            bounds.schur_spectral_upper >= true_spec,
            "schur {} < true {}",
            bounds.schur_spectral_upper,
            true_spec
        );
        assert!(
            bounds.weyl_spectral_upper >= true_spec,
            "weyl {} < true {}",
            bounds.weyl_spectral_upper,
            true_spec
        );
        // On a rank-1 error matrix, Weyl deflation matches the true spectral norm closely.
        assert!(
            bounds.weyl_spectral_upper <= true_spec * (1.0 + 1e-6),
            "weyl {} not tight vs true {}",
            bounds.weyl_spectral_upper,
            true_spec
        );
    }

    #[test]
    fn bounds_hold_on_ill_conditioned_diagonal_and_random_matrices() {
        // 1. Diagonal matrix with condition number 1e6.
        let n = 16;
        let mut ref_diag = vec![0.0_f32; n * n];
        let mut q_diag = vec![0.0_f32; n * n];
        for i in 0..n {
            ref_diag[i * n + i] = 10.0_f32;
            let err = if i == 0 { 1.0_f32 } else { 1e-6_f32 };
            q_diag[i * n + i] = 10.0_f32 - err;
        }
        let bounds = certify_matrix_drift(&ref_diag, &q_diag, n, n, 4).unwrap();
        assert!(bounds.weyl_spectral_upper >= 1.0);
        assert!(bounds.schur_spectral_upper >= 1.0);
        assert!(bounds.frobenius_upper >= 1.0);
        assert!(bounds.weyl_spectral_upper <= 1.0 + 1e-5);

        // 2. Ill-conditioned spiked random matrix (rank-2 spike + small dense noise).
        let rows = 24;
        let cols = 20;
        let mut rng = SplitMix64::new(0xC3A7_0002);
        let reference: Vec<f32> = (0..rows * cols)
            .map(|_| rng.next_normal_f64() as f32)
            .collect();
        let mut quantized = reference.clone();
        for s in 0..2 {
            let amp = if s == 0 { 50.0_f32 } else { 10.0_f32 };
            let u: Vec<f32> = (0..rows).map(|_| rng.next_normal_f64() as f32).collect();
            let v: Vec<f32> = (0..cols).map(|_| rng.next_normal_f64() as f32).collect();
            for i in 0..rows {
                for j in 0..cols {
                    quantized[i * cols + j] -= amp * u[i] * v[j];
                }
            }
        }
        for val in &mut quantized {
            *val += (1e-3 * rng.next_normal_f64()) as f32;
        }

        let (true_spec, true_frob) = true_norms(&reference, &quantized, rows, cols);
        let bounds = certify_matrix_drift(&reference, &quantized, rows, cols, 3).unwrap();
        assert!(bounds.frobenius_upper >= true_frob);
        assert!(bounds.schur_spectral_upper >= true_spec);
        assert!(bounds.weyl_spectral_upper >= true_spec);
        // Weyl deflation beats plain Frobenius on spiked error matrices.
        assert!(
            bounds.weyl_spectral_upper < bounds.frobenius_upper,
            "expected weyl ({}) < frob ({})",
            bounds.weyl_spectral_upper,
            bounds.frobenius_upper
        );
    }

    #[test]
    fn bounds_hold_on_extreme_scale_1e20_and_subnormal_matrices() {
        // Extreme large scale (~1e20).
        let rows = 8;
        let cols = 8;
        let reference = vec![1e20_f32; rows * cols];
        let mut quantized = reference.clone();
        for i in 0..rows {
            quantized[i * cols + i] = 0.0;
        }
        // Error matrix is 1e20 * I_8 -> true spectral norm = 1e20, true Frobenius = sqrt(8) * 1e20.
        let true_spec = f64::from(1e20_f32);
        let true_frob = (rows as f64).sqrt() * true_spec;
        let bounds = certify_matrix_drift(&reference, &quantized, rows, cols, 4).unwrap();
        assert!(bounds.frobenius_upper >= true_frob);
        assert!(bounds.schur_spectral_upper >= true_spec);
        assert!(bounds.weyl_spectral_upper >= true_spec);
        assert!(bounds.max_abs_error >= true_spec);
        assert!(bounds.relative_frobenius_upper.is_finite());

        // Subnormal f32 scale (~1.4e-45 to 1e-40).
        let sub = f32::from_bits(0x0000_0040); // subnormal f32
        let ref_sub = vec![sub; 4 * 4];
        let mut q_sub = ref_sub.clone();
        q_sub[0] = 0.0;
        q_sub[5] = 0.0;
        let exact_sub = f64::from(sub);
        let bounds_sub = certify_matrix_drift(&ref_sub, &q_sub, 4, 4, 2).unwrap();
        assert!(bounds_sub.frobenius_upper >= (2.0_f64).sqrt() * exact_sub);
        assert!(bounds_sub.schur_spectral_upper >= exact_sub);
        assert!(bounds_sub.weyl_spectral_upper >= exact_sub);
        assert!(bounds_sub.weyl_spectral_upper <= exact_sub * 1.001);
        assert!(bounds_sub.max_abs_error >= exact_sub);
    }

    #[test]
    fn identical_matrices_certify_exact_zero_and_non_finite_is_rejected() {
        let w = vec![1.0_f32, -2.5, 3.25, 0.0];
        let bounds = certify_matrix_drift(&w, &w, 2, 2, 2).unwrap();
        assert_eq!(bounds.frobenius_upper, 0.0);
        assert_eq!(bounds.schur_spectral_upper, 0.0);
        assert_eq!(bounds.weyl_spectral_upper, 0.0);
        assert_eq!(bounds.max_abs_error, 0.0);
        assert_eq!(bounds.relative_frobenius_upper, 0.0);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(certify_matrix_drift(&[1.0, bad, 0.0, 1.0], &[1.0; 4], 2, 2, 1).is_err());
            assert!(certify_matrix_drift(&[1.0; 4], &[1.0, bad, 0.0, 1.0], 2, 2, 1).is_err());
        }
        assert!(certify_matrix_drift(&[], &[], 0, 2, 1).is_err());
        assert!(certify_matrix_drift(&[1.0; 3], &[1.0; 4], 2, 2, 1).is_err());
    }

    #[test]
    fn certify_orthogonality_upper_bounds_hadamard_and_perturbed_matrices() {
        // Identity matrix.
        let dim = 8;
        let mut eye = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            eye[i * dim + i] = 1.0;
        }
        let eye_bound = certify_orthogonality_upper(&eye, dim).unwrap();
        assert!((0.0..1e-13).contains(&eye_bound), "eye_bound={eye_bound}");

        // Normalized 8x8 Hadamard matrix via Sylvester WHT.
        let mut had = vec![0.0_f64; dim * dim];
        for col in 0..dim {
            let mut e = vec![0.0_f64; dim];
            e[col] = 1.0;
            sylvester_wht_inplace(&mut e).unwrap();
            for row in 0..dim {
                had[row * dim + col] = e[row];
            }
        }
        let had_bound = certify_orthogonality_upper(&had, dim).unwrap();
        assert!(had_bound < 1e-12, "had_bound={had_bound}");

        // Known non-orthogonal 2x2 diagonal Q = diag(1 + eps, 1) with exact dyadic eps = 2^-10
        // so `1.0 + eps` and `||Q^T Q - I||_F = 2*eps + eps^2` are exact binary64 values.
        let eps = 1.0_f64 / 1024.0;
        let q = [1.0 + eps, 0.0, 0.0, 1.0];
        let exact = 2.0 * eps + eps * eps;
        let bound = certify_orthogonality_upper(&q, 2).unwrap();
        assert!(bound >= exact, "bound {bound} < exact {exact}");
        assert!(bound <= exact + 1e-12, "bound {bound} too loose vs {exact}");

        // Rejects non-finite and invalid shapes.
        assert!(certify_orthogonality_upper(&[1.0, f64::NAN, 0.0, 1.0], 2).is_err());
        assert!(certify_orthogonality_upper(&[1.0, f64::INFINITY, 0.0, 1.0], 2).is_err());
        assert!(certify_orthogonality_upper(&[], 0).is_err());
        assert!(certify_orthogonality_upper(&[1.0; 3], 2).is_err());
    }
}
