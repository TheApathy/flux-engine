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

/// Maximum implicit power-iteration steps for CEGIS EYM spike extraction.
const CEGIS_MAX_POWER_ITERS: usize = 40;

/// Relative convergence tolerance on the untrusted Rayleigh quotient proposal.
const POWER_ITER_REL_TOL: f64 = 1e-8;

/// Tighter convergence tolerance for CEGIS EYM singular triplet extraction.
const CEGIS_POWER_ITER_REL_TOL: f64 = 1e-10;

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

    /// Finite midpoint inside `[lo, hi]` without overflow, plus a directed-rounding
    /// upper bound `rad_up >= max(hi - mid, mid - lo)`.
    #[inline]
    fn midpoint_and_radius_up(self) -> Result<(f64, f64), WeightCertError> {
        let mid = if (self.lo < 0.0) != (self.hi < 0.0) {
            0.5 * (self.lo + self.hi)
        } else {
            self.lo + 0.5 * (self.hi - self.lo)
        };
        if !mid.is_finite() {
            return Err(WeightCertError::Overflow {
                context: "Interval::midpoint_and_radius_up",
            });
        }
        let r_hi = sub_up(self.hi, mid)?.max(0.0);
        let r_lo = sub_up(mid, self.lo)?.max(0.0);
        Ok((mid, r_hi.max(r_lo)))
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

// ──────────────────────────────────────────────────────────────────────────────
// Pillar 3: Input-Cone / Calibration-Subspace Certified Spectral Bounds
// ──────────────────────────────────────────────────────────────────────────────

/// Directed-rounding certified decomposition of quantization drift $E = W_{\text{quant}} - W_{\text{ref}}$
/// into an input-cone subspace component $E_{\text{in}} = (E V^T) V$ and its orthogonal
/// complement $E_\perp = E - E_{\text{in}}$ (Pillar 3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SubspaceDriftBounds {
    /// Sound directed-rounding upper bound $\ge \|V V^T - I_b\|_F$ on basis non-orthogonality.
    pub basis_orthogonality_residual_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E\|_2$ on the full error matrix.
    pub full_spectral_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E\|_F$ on the full error matrix.
    pub full_frobenius_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E_{\text{in}}\|_2 = \|(E V^T) V\|_2$,
    /// accounting for basis non-orthogonality $\overline{\|V V^T - I_b\|_F}$.
    pub in_cone_spectral_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E_{\text{in}}\|_F$.
    pub in_cone_frobenius_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E_\perp\|_2 = \|E - E_{\text{in}}\|_2$.
    pub ortho_spectral_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E_\perp\|_F$.
    pub ortho_frobenius_upper: f64,
    /// Tightness ratio `full_spectral_upper / in_cone_spectral_upper` when finite;
    /// `None` when `in_cone_spectral_upper == 0.0` or the quotient overflows (JSON-safe).
    pub tightness_ratio: Option<f64>,
}

/// Certify directed-rounding spectral and Frobenius drift bounds split across a right-subspace
/// basis `basis_vt` (`[basis_rank, cols]`, row-major) and its orthogonal complement.
///
/// Given $E = W_{\text{quant}} - W_{\text{ref}} \in \mathbb{R}^{\text{rows} \times \text{cols}}$
/// and row-stored basis $V = \text{basis\_vt} \in \mathbb{R}^{b \times \text{cols}}$, this
/// certifies:
/// - basis non-orthogonality $\delta_V \ge \|V V^T - I_b\|_F$ and $\|V\|_2 \le \overline{\|V\|_2}$,
/// - full error norm $\|E\|_2 \le \text{full\_spectral\_upper}$,
/// - in-cone error $E_{\text{in}} = (E V^T) V$ with $\|E_{\text{in}}\|_2 \le \text{in\_cone\_spectral\_upper}$,
/// - orthogonal-complement error $E_\perp = E - E_{\text{in}}$ with $\|E_\perp\|_2 \le \text{ortho\_spectral\_upper}$.
///
/// # Errors
/// Fails closed with [`WeightCertError`] on zero or overflowing dimensions, slice length
/// mismatches, `basis_rank == 0 || basis_rank > cols`, any non-finite entry, or overflow.
pub fn certify_subspace_drift(
    reference: &[f64],
    quantized: &[f64],
    rows: usize,
    cols: usize,
    basis_vt: &[f64],
    basis_rank: usize,
    deflate_rank: usize,
) -> Result<SubspaceDriftBounds, WeightCertError> {
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| WeightCertError::InvalidShape {
            context: "certify_subspace_drift",
            detail: format!("dimension overflow {rows}x{cols}"),
        })?;
    let basis_len = basis_rank
        .checked_mul(cols)
        .ok_or_else(|| WeightCertError::InvalidShape {
            context: "certify_subspace_drift",
            detail: format!("basis dimension overflow {basis_rank}x{cols}"),
        })?;
    if rows == 0
        || cols == 0
        || basis_rank == 0
        || basis_rank > cols
        || reference.len() != total
        || quantized.len() != total
        || basis_vt.len() != basis_len
    {
        return Err(WeightCertError::InvalidShape {
            context: "certify_subspace_drift",
            detail: format!(
                "invalid shapes: matrix={rows}x{cols} (ref={}, quant={}), basis={basis_rank}x{cols} (len={})",
                reference.len(),
                quantized.len(),
                basis_vt.len()
            ),
        });
    }
    if reference.iter().any(|v| !v.is_finite())
        || quantized.iter().any(|v| !v.is_finite())
        || basis_vt.iter().any(|v| !v.is_finite())
    {
        return Err(WeightCertError::NonFinite {
            context: "certify_subspace_drift",
        });
    }

    // 1. Certify basis orthogonality residual delta_v >= ||V V^T - I_b||_F and ||V||_2 upper bound.
    let (delta_v_up, v_spec_up) = certify_row_basis_gram_bounds(basis_vt, basis_rank, cols)?;

    // 2. Certify full error E = W_quant - W_ref.
    let full = certify_diff_bounds_f64(reference, quantized, rows, cols, deflate_rank)?;

    if full.max_abs_error == 0.0 {
        return Ok(SubspaceDriftBounds {
            basis_orthogonality_residual_upper: delta_v_up,
            full_spectral_upper: 0.0,
            full_frobenius_upper: 0.0,
            in_cone_spectral_upper: 0.0,
            in_cone_frobenius_upper: 0.0,
            ortho_spectral_upper: 0.0,
            ortho_frobenius_upper: 0.0,
            tightness_ratio: None,
        });
    }

    // 3. Compute outward-rounded interval enclosure C = E V^T ([rows, basis_rank]).
    let c_len = rows
        .checked_mul(basis_rank)
        .ok_or_else(|| WeightCertError::InvalidShape {
            context: "certify_subspace_drift",
            detail: format!("projected matrix overflow {rows}x{basis_rank}"),
        })?;
    let mut c_intervals = vec![Interval::ZERO; c_len];
    let mut c_mid = vec![0.0_f64; c_len];
    let mut c_frob_sq_up = 0.0_f64;
    let mut c_rad_sq_up = 0.0_f64;

    for i in 0..rows {
        let row_off = i * cols;
        let c_row_off = i * basis_rank;
        for a in 0..basis_rank {
            let v_row = &basis_vt[a * cols..(a + 1) * cols];
            let mut acc = Interval::ZERO;
            for k in 0..cols {
                let e_iv = Interval::sub_points(quantized[row_off + k], reference[row_off + k])?;
                let term = e_iv.mul_point(v_row[k])?;
                acc = acc.add(term)?;
            }
            c_intervals[c_row_off + a] = acc;
            let mag = acc.abs_upper();
            c_frob_sq_up = add_up(c_frob_sq_up, mul_up(mag, mag)?)?;
            let (mid, rad) = acc.midpoint_and_radius_up()?;
            c_mid[c_row_off + a] = mid;
            c_rad_sq_up = add_up(c_rad_sq_up, mul_up(rad, rad)?)?;
        }
    }

    let c_frob_up = sqrt_up(c_frob_sq_up)?;
    let c_rad_frob_up = sqrt_up(c_rad_sq_up)?;
    let c_mid_bounds = certify_matrix_norm_bounds_f64(&c_mid, rows, basis_rank, deflate_rank)?;
    let c_spec_up = add_up(c_mid_bounds.weyl_spectral_upper, c_rad_frob_up)?;

    // Sound factored bounds using ||(E V^T) V|| <= ||C|| * ||V||_2.
    let in_cone_frob_factored = mul_up(c_frob_up, v_spec_up)?;
    let in_cone_spec_factored = mul_up(c_spec_up, v_spec_up)?;

    // 4. Stream E_in = C V and E_ortho = E - E_in in interval arithmetic for direct Frobenius,
    //    Schur, and best-row initialization without allocating an extra N x K matrix.
    let mut in_frob_sq_up = 0.0_f64;
    let mut in_row_l1_up = vec![0.0_f64; rows];
    let mut in_col_l1_up = vec![0.0_f64; cols];

    let mut ortho_frob_sq_up = 0.0_f64;
    let mut ortho_max_abs = 0.0_f64;
    let mut ortho_row_l1_up = vec![0.0_f64; rows];
    let mut ortho_col_l1_up = vec![0.0_f64; cols];
    let mut ortho_best_row = 0usize;
    let mut ortho_best_row_l1 = 0.0_f64;

    for i in 0..rows {
        let row_off = i * cols;
        let c_row = &c_intervals[i * basis_rank..(i + 1) * basis_rank];
        let mut in_r_sum = 0.0_f64;
        let mut ortho_r_sum = 0.0_f64;
        for k in 0..cols {
            let e_iv = Interval::sub_points(quantized[row_off + k], reference[row_off + k])?;
            let mut e_in_iv = Interval::ZERO;
            for (a, &c_iv) in c_row.iter().enumerate() {
                let term = c_iv.mul_point(basis_vt[a * cols + k])?;
                e_in_iv = e_in_iv.add(term)?;
            }
            let e_ortho_iv = e_iv.sub(e_in_iv)?;

            let in_mag = e_in_iv.abs_upper();
            in_frob_sq_up = add_up(in_frob_sq_up, mul_up(in_mag, in_mag)?)?;
            in_r_sum = add_up(in_r_sum, in_mag)?;
            in_col_l1_up[k] = add_up(in_col_l1_up[k], in_mag)?;

            let ortho_mag = e_ortho_iv.abs_upper();
            ortho_max_abs = ortho_max_abs.max(ortho_mag);
            ortho_frob_sq_up = add_up(ortho_frob_sq_up, mul_up(ortho_mag, ortho_mag)?)?;
            ortho_r_sum = add_up(ortho_r_sum, ortho_mag)?;
            ortho_col_l1_up[k] = add_up(ortho_col_l1_up[k], ortho_mag)?;
        }
        in_row_l1_up[i] = in_r_sum;
        ortho_row_l1_up[i] = ortho_r_sum;
        if ortho_r_sum > ortho_best_row_l1 {
            ortho_best_row_l1 = ortho_r_sum;
            ortho_best_row = i;
        }
    }

    let in_frob_direct = sqrt_up(in_frob_sq_up)?;
    let in_inf_up = in_row_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let in_one_up = in_col_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let in_schur_direct = sqrt_up(mul_up(in_one_up, in_inf_up)?)?;

    let in_cone_frobenius_upper = in_cone_frob_factored.min(in_frob_direct);
    let in_cone_spectral_upper = in_cone_spec_factored
        .min(in_cone_frobenius_upper)
        .min(in_schur_direct);

    let ortho_frobenius_upper = sqrt_up(ortho_frob_sq_up)?;
    let ortho_inf_up = ortho_row_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let ortho_one_up = ortho_col_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let ortho_schur_upper = sqrt_up(mul_up(ortho_one_up, ortho_inf_up)?)?;
    let ortho_base_spec = ortho_frobenius_upper.min(ortho_schur_upper);

    // 5. Optional Weyl deflation on E_ortho using implicit matvec E x - C_mid (V x),
    //    then exact outward-rounded interval certification against E_ortho_iv.
    let ortho_max_rank = deflate_rank.min(rows).min(cols);
    let ortho_spectral_upper = if ortho_max_rank == 0 || ortho_max_abs == 0.0 {
        ortho_base_spec
    } else {
        let diff_view = MatrixDiffView {
            reference,
            target: quantized,
            rows,
            cols,
        };
        let proj_view = OrthoProjectionView {
            c_mid: &c_mid,
            c_intervals: &c_intervals,
            basis_vt,
            basis_rank,
        };
        match certified_ortho_weyl_upper(
            &diff_view,
            &proj_view,
            ortho_max_rank,
            ortho_max_abs,
            ortho_best_row,
        )? {
            Some(weyl_raw) => ortho_base_spec.min(weyl_raw),
            None => ortho_base_spec,
        }
    };

    let tightness_ratio = if in_cone_spectral_upper > 0.0 {
        let ratio = full.weyl_spectral_upper / in_cone_spectral_upper;
        if ratio.is_finite() { Some(ratio) } else { None }
    } else {
        None
    };

    Ok(SubspaceDriftBounds {
        basis_orthogonality_residual_upper: delta_v_up,
        full_spectral_upper: full.weyl_spectral_upper,
        full_frobenius_upper: full.frobenius_upper,
        in_cone_spectral_upper,
        in_cone_frobenius_upper,
        ortho_spectral_upper,
        ortho_frobenius_upper,
        tightness_ratio,
    })
}

/// Certify $\|V V^T - I_b\|_F$ and $\|V\|_2$ for a row-major `[basis_rank, cols]` matrix `basis_vt`.
fn certify_row_basis_gram_bounds(
    basis_vt: &[f64],
    basis_rank: usize,
    cols: usize,
) -> Result<(f64, f64), WeightCertError> {
    let mut gram_err_sq_up = 0.0_f64;
    let mut row_abs_sums = vec![0.0_f64; basis_rank];

    for a in 0..basis_rank {
        let row_a = &basis_vt[a * cols..(a + 1) * cols];
        for b in a..basis_rank {
            let row_b = &basis_vt[b * cols..(b + 1) * cols];
            let mut acc = Interval::ZERO;
            for (&va, &vb) in row_a.iter().zip(row_b.iter()) {
                acc = acc.add(Interval::mul_points(va, vb)?)?;
            }
            let g_abs = acc.abs_upper();
            row_abs_sums[a] = add_up(row_abs_sums[a], g_abs)?;
            if a != b {
                row_abs_sums[b] = add_up(row_abs_sums[b], g_abs)?;
            }

            let err_iv = if a == b { acc.sub(Interval::ONE)? } else { acc };
            let mag = err_iv.abs_upper();
            let sq = mul_up(mag, mag)?;
            let contrib = if a == b { sq } else { add_up(sq, sq)? };
            gram_err_sq_up = add_up(gram_err_sq_up, contrib)?;
        }
    }

    let delta_frob_up = sqrt_up(gram_err_sq_up)?;
    let gram_pert_bound = sqrt_up(add_up(1.0, delta_frob_up)?)?;
    // For symmetric PSD G = V V^T, ||V||_2^2 = ||G||_2 <= ||G||_inf = max_a sum_b |G_{ab}|.
    let g_inf_up = row_abs_sums.iter().copied().fold(0.0_f64, f64::max);
    let gershgorin_bound = sqrt_up(g_inf_up)?;
    Ok((delta_frob_up, gram_pert_bound.min(gershgorin_bound)))
}

/// Borrowed pair of `[rows, cols]` matrices defining $E = \text{target} - \text{reference}$.
struct MatrixDiffView<'a> {
    reference: &'a [f64],
    target: &'a [f64],
    rows: usize,
    cols: usize,
}

/// Borrowed subspace projection data for $E_\perp = E - (E V^T) V$.
struct OrthoProjectionView<'a> {
    c_mid: &'a [f64],
    c_intervals: &'a [Interval],
    basis_vt: &'a [f64],
    basis_rank: usize,
}

/// Implicit Weyl deflation and outward-rounded certification on $E_\perp = E - (E V^T) V$.
fn certified_ortho_weyl_upper(
    diff: &MatrixDiffView<'_>,
    proj: &OrthoProjectionView<'_>,
    max_rank: usize,
    scale: f64,
    best_row: usize,
) -> Result<Option<f64>, WeightCertError> {
    let reference = diff.reference;
    let quantized = diff.target;
    let rows = diff.rows;
    let cols = diff.cols;
    let c_mid = proj.c_mid;
    let c_intervals = proj.c_intervals;
    let basis_vt = proj.basis_vt;
    let basis_rank = proj.basis_rank;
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
    let mut vx_buf = vec![0.0_f64; basis_rank];
    let mut ctu_buf = vec![0.0_f64; basis_rank];

    for comp in 0..max_rank {
        if comp == 0 {
            let row_start = best_row * cols;
            let c_row = &c_mid[best_row * basis_rank..(best_row + 1) * basis_rank];
            for k in 0..cols {
                let mut e_in = 0.0_f64;
                for (a, &ca) in c_row.iter().enumerate() {
                    e_in += ca * basis_vt[a * cols + k];
                }
                let e_o =
                    ((quantized[row_start + k] - reference[row_start + k]) - e_in) * inv_scale;
                v_buf[k] = e_o + 1e-3 * deterministic_seed(comp, k);
            }
        } else {
            for (k, slot) in v_buf.iter_mut().enumerate() {
                *slot = deterministic_seed(comp, k);
            }
        }
        orthogonalize_twice(&mut v_buf, &v_cols);
        if !normalize_in_place(&mut v_buf) {
            break;
        }

        let mut prev_sigma = 0.0_f64;
        let mut converged_sigma = 0.0_f64;

        for iter in 0..MAX_POWER_ITERS {
            // vx_buf = V * v_buf
            for (a, slot) in vx_buf.iter_mut().enumerate() {
                let v_row = &basis_vt[a * cols..(a + 1) * cols];
                *slot = v_row.iter().zip(&v_buf).map(|(&va, &vk)| va * vk).sum();
            }
            // u_buf = ((E * v_buf) - C_mid * vx_buf) * inv_scale - deflated
            for (i, u_slot) in u_buf.iter_mut().enumerate() {
                let row_start = i * cols;
                let mut ev = 0.0_f64;
                for (k, &vk) in v_buf.iter().enumerate() {
                    ev += (quantized[row_start + k] - reference[row_start + k]) * vk;
                }
                let c_row = &c_mid[i * basis_rank..(i + 1) * basis_rank];
                let cvx: f64 = c_row.iter().zip(&vx_buf).map(|(&ca, &xa)| ca * xa).sum();
                *u_slot = (ev - cvx) * inv_scale;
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

            // ctu_buf = C_mid^T * u_buf
            ctu_buf.fill(0.0);
            for (i, &ui) in u_buf.iter().enumerate() {
                if ui == 0.0 {
                    continue;
                }
                let c_row = &c_mid[i * basis_rank..(i + 1) * basis_rank];
                for (slot, &ca) in ctu_buf.iter_mut().zip(c_row) {
                    *slot += ca * ui;
                }
            }
            // v_buf = (E^T * u_buf - V^T * ctu_buf) * inv_scale - deflated
            v_buf.fill(0.0);
            for (i, &ui) in u_buf.iter().enumerate() {
                if ui == 0.0 {
                    continue;
                }
                let row_start = i * cols;
                let ui_scaled = ui * inv_scale;
                for (k, v_slot) in v_buf.iter_mut().enumerate() {
                    *v_slot += (quantized[row_start + k] - reference[row_start + k]) * ui_scaled;
                }
            }
            for (a, &ctu_a) in ctu_buf.iter().enumerate() {
                let coeff = ctu_a * inv_scale;
                let v_row = &basis_vt[a * cols..(a + 1) * cols];
                for (v_slot, &va) in v_buf.iter_mut().zip(v_row) {
                    *v_slot -= coeff * va;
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

    // Certification phase: outward-rounded Weyl bound on E_ortho.
    let u_spec_up = certified_factor_spectral_upper(&u_cols, rows)?;
    let v_spec_up = certified_factor_spectral_upper(&v_cols, cols)?;
    let sigma_max = sigmas.iter().copied().fold(0.0_f64, f64::max);
    let er_spec_up = mul_up(mul_up(u_spec_up, sigma_max)?, v_spec_up)?;

    let rank = sigmas.len();
    let mut su_row = vec![Interval::ZERO; rank];
    let mut res_frob_sq_up = 0.0_f64;

    for i in 0..rows {
        let row_off = i * cols;
        let c_row = &c_intervals[i * basis_rank..(i + 1) * basis_rank];
        for (su_slot, (&sigma_j, u_col)) in su_row.iter_mut().zip(sigmas.iter().zip(&u_cols)) {
            *su_slot = Interval::mul_points(sigma_j, u_col[i])?;
        }
        for k in 0..cols {
            let e_iv = Interval::sub_points(quantized[row_off + k], reference[row_off + k])?;
            let mut e_in_iv = Interval::ZERO;
            for (a, &c_iv) in c_row.iter().enumerate() {
                e_in_iv = e_in_iv.add(c_iv.mul_point(basis_vt[a * cols + k])?)?;
            }
            let mut res = e_iv.sub(e_in_iv)?;
            for (su, v_col) in su_row.iter().zip(&v_cols) {
                res = res.sub(su.mul_point(v_col[k])?)?;
            }
            let mag = res.abs_upper();
            res_frob_sq_up = add_up(res_frob_sq_up, mul_up(mag, mag)?)?;
        }
    }

    let res_frob_up = sqrt_up(res_frob_sq_up)?;
    Ok(Some(add_up(er_spec_up, res_frob_up)?))
}

// ──────────────────────────────────────────────────────────────────────────────
// Pillar 2: CEGIS Weyl Spectral-Spike Extraction & Directed-Rounding Repair Proof
// ──────────────────────────────────────────────────────────────────────────────

/// Extracted low-rank CEGIS Eckart-Young-Mirsky spike factors (`U` and `Vt`).
#[derive(Debug, Clone, PartialEq)]
pub struct CegisEymSpike {
    /// Matrix row count `N`.
    pub rows: usize,
    /// Matrix column count `K`.
    pub cols: usize,
    /// Requested factor rank `R`.
    pub rank: usize,
    /// Whether orthogonal projection `W_ref + U Vt = (I - U_basis U_basis^T) W_ref` was used.
    pub orthogonal_project: bool,
    /// Left factor `U` (`[rows, rank]`, row-major).
    pub u: Vec<f64>,
    /// Right factor `Vt` (`[rank, cols]`, row-major).
    pub vt: Vec<f64>,
    /// Top singular values of $E = W_{\text{target}} - W_{\text{ref}}$ from power iteration.
    pub singular_values: Vec<f64>,
}

impl CegisEymSpike {
    /// Convert `u` (`[rows, rank]`) and `vt` (`[rank, cols]`) into little-endian BF16 byte
    /// buffers using exact IEEE-754 single-rounding round-to-nearest-even (`RNE`).
    #[must_use]
    pub fn to_bf16_bytes(&self) -> (Vec<u8>, Vec<u8>) {
        let mut u_bytes = Vec::with_capacity(self.u.len() * 2);
        for &val in &self.u {
            u_bytes.extend_from_slice(&f64_to_bf16_rne(val).to_le_bytes());
        }
        let mut vt_bytes = Vec::with_capacity(self.vt.len() * 2);
        for &val in &self.vt {
            vt_bytes.extend_from_slice(&f64_to_bf16_rne(val).to_le_bytes());
        }
        (u_bytes, vt_bytes)
    }
}

/// Directed-rounding repair certificate produced by [`extract_cegis_eym_spike`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CegisSpikeCert {
    /// Matrix row count `N`.
    pub rows: usize,
    /// Matrix column count `K`.
    pub cols: usize,
    /// Requested low-rank factor rank `R`.
    pub rank: usize,
    /// Effective non-zero rank extracted (`<= rank`).
    pub effective_rank: usize,
    /// Whether orthogonal projection recovery mode was used.
    pub orthogonal_project: bool,
    /// Sound directed-rounding upper bound $\ge \|E\|_2$ on $E = W_{\text{target}} - W_{\text{ref}}$.
    pub raw_spectral_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E\|_F$.
    pub raw_frobenius_upper: f64,
    /// Top singular values `[\sigma_1, \sigma_2, ...]` extracted from $E$.
    pub top_singular_values: Vec<f64>,
    /// Signal-to-noise spectral gap $\sigma_1 / \sigma_2$ when $\sigma_2 > 0$.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_gap_ratio: Option<f64>,
    /// Sound directed-rounding upper bound $\ge \|E - U V^T\|_2$ (`f64` factors).
    pub repaired_spectral_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E - U V^T\|_F$ (`f64` factors).
    pub repaired_frobenius_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E - U_{\mathrm{bf16}} V^T_{\mathrm{bf16}}\|_2$.
    pub bf16_repaired_spectral_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E - U_{\mathrm{bf16}} V^T_{\mathrm{bf16}}\|_F$.
    pub bf16_repaired_frobenius_upper: f64,
    /// When `orthogonal_project == true`: exact directed-rounding upper bound on
    /// $\|U_{\text{basis}}^T (W_{\text{ref}} + U V^T)\|_F$.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orthogonal_complement_leak_upper: Option<f64>,
    /// When `orthogonal_project == true`: exact directed-rounding upper bound on
    /// $\|U_{\text{basis}}^T (W_{\text{ref}} + U_{\mathrm{bf16}} V^T_{\mathrm{bf16}})\|_F$.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bf16_orthogonal_complement_leak_upper: Option<f64>,
    /// When `orthogonal_project == true`: directed-rounding upper bound on
    /// $\|U_{\text{basis}}^T U_{\text{basis}} - I_k\|_F$.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_orthogonality_residual_upper: Option<f64>,
}

/// Extract a rank-`rank` CEGIS Eckart-Young-Mirsky spectral spike from
/// $E = W_{\text{target}} - W_{\text{ref}}$ (`[rows, cols]`, row-major) and emit a
/// directed-rounding repair certificate.
///
/// - When `orthogonal_project == false` (standard CEGIS spike peeling): sets
///   $U[:, j] = \sqrt{\sigma_j} u_j$, $V^T[j, :] = \sqrt{\sigma_j} v_j^T$ so $U V^T$
///   optimally approximates $E$, and certifies both `f64` and BF16-rounded residual bounds.
/// - When `orthogonal_project == true` (zero-requant-loss edit/abliteration recovery):
///   sets $U = U_{\text{basis}}$ (MGS-orthonormalized left singular directions) and
///   $V^T = -(U_{\text{basis}}^T W_{\text{ref}})$ so
///   $W_{\text{ref}} + U V^T = (I - U_{\text{basis}} U_{\text{basis}}^T) W_{\text{ref}}$,
///   certifying both $\|E - U V^T\|_2$ and $\|U_{\text{basis}}^T (W_{\text{ref}} + U V^T)\|_F$.
///
/// # Errors
/// Fails closed with [`WeightCertError`] on zero/overflowing shapes, `rank == 0 || rank > min(rows, cols)`,
/// slice mismatches, non-finite inputs, or floating-point overflow.
pub fn extract_cegis_eym_spike(
    reference: &[f64],
    target: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
    orthogonal_project: bool,
) -> Result<(CegisEymSpike, CegisSpikeCert), WeightCertError> {
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| WeightCertError::InvalidShape {
            context: "extract_cegis_eym_spike",
            detail: format!("dimension overflow {rows}x{cols}"),
        })?;
    let max_dim_rank = rows.min(cols);
    if rows == 0
        || cols == 0
        || rank == 0
        || rank > max_dim_rank
        || reference.len() != total
        || target.len() != total
    {
        return Err(WeightCertError::InvalidShape {
            context: "extract_cegis_eym_spike",
            detail: format!(
                "invalid shapes: {rows}x{cols}, rank={rank}, ref={}, target={}",
                reference.len(),
                target.len()
            ),
        });
    }

    // Pass 1: validate finiteness and compute raw Frobenius, Schur, max_abs, and best row.
    let mut raw_frob_sq_up = 0.0_f64;
    let mut max_abs_error = 0.0_f64;
    let mut row_l1_up = vec![0.0_f64; rows];
    let mut col_l1_up = vec![0.0_f64; cols];
    let mut best_row = 0usize;
    let mut best_row_l1 = 0.0_f64;

    for (i, row_l1) in row_l1_up.iter_mut().enumerate() {
        let row_off = i * cols;
        let mut r_sum = 0.0_f64;
        for (k, col_l1) in col_l1_up.iter_mut().enumerate() {
            let idx = row_off + k;
            let r_val = reference[idx];
            let t_val = target[idx];
            if !r_val.is_finite() || !t_val.is_finite() {
                return Err(WeightCertError::NonFinite {
                    context: "extract_cegis_eym_spike",
                });
            }
            let e_up = abs_diff_up(t_val, r_val)?;
            if e_up > max_abs_error {
                max_abs_error = e_up;
            }
            raw_frob_sq_up = add_up(raw_frob_sq_up, mul_up(e_up, e_up)?)?;
            r_sum = add_up(r_sum, e_up)?;
            *col_l1 = add_up(*col_l1, e_up)?;
        }
        *row_l1 = r_sum;
        if r_sum > best_row_l1 {
            best_row_l1 = r_sum;
            best_row = i;
        }
    }

    let raw_frobenius_upper = sqrt_up(raw_frob_sq_up)?;
    let raw_inf_up = row_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let raw_one_up = col_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let raw_schur_upper = sqrt_up(mul_up(raw_one_up, raw_inf_up)?)?;
    let raw_base_spec = raw_frobenius_upper.min(raw_schur_upper);

    let u_len = rows
        .checked_mul(rank)
        .ok_or_else(|| WeightCertError::InvalidShape {
            context: "extract_cegis_eym_spike",
            detail: format!("u shape overflow {rows}x{rank}"),
        })?;
    let vt_len = rank
        .checked_mul(cols)
        .ok_or_else(|| WeightCertError::InvalidShape {
            context: "extract_cegis_eym_spike",
            detail: format!("vt shape overflow {rank}x{cols}"),
        })?;

    if max_abs_error == 0.0 {
        let spike = CegisEymSpike {
            rows,
            cols,
            rank,
            orthogonal_project,
            u: vec![0.0; u_len],
            vt: vec![0.0; vt_len],
            singular_values: Vec::new(),
        };
        let cert = CegisSpikeCert {
            rows,
            cols,
            rank,
            effective_rank: 0,
            orthogonal_project,
            raw_spectral_upper: 0.0,
            raw_frobenius_upper: 0.0,
            top_singular_values: Vec::new(),
            spectral_gap_ratio: None,
            repaired_spectral_upper: 0.0,
            repaired_frobenius_upper: 0.0,
            bf16_repaired_spectral_upper: 0.0,
            bf16_repaired_frobenius_upper: 0.0,
            orthogonal_complement_leak_upper: orthogonal_project.then_some(0.0),
            bf16_orthogonal_complement_leak_upper: orthogonal_project.then_some(0.0),
            basis_orthogonality_residual_upper: orthogonal_project.then_some(0.0),
        };
        return Ok((spike, cert));
    }

    // Always extract at least max(rank + 1, 2) triplets (capped at min(rows, cols)) so we
    // always measure the sv1/sv2 signal-to-noise gap AND can Weyl-deflate the repaired residual
    // at zero extra power-iteration cost.
    let extract_count = rank.saturating_add(1).max(2).min(max_dim_rank);
    let diff_view = MatrixDiffView {
        reference,
        target,
        rows,
        cols,
    };
    let iter_cfg = PowerIterConfig {
        max_rank: extract_count,
        scale: max_abs_error,
        best_row,
        max_iters: CEGIS_MAX_POWER_ITERS,
        rel_tol: CEGIS_POWER_ITER_REL_TOL,
    };
    let triplets = extract_diff_triplets_f64(&diff_view, &iter_cfg);

    let effective_rank = triplets.sigmas.len().min(rank);
    let spectral_gap_ratio = if triplets.sigmas.len() >= 2 && triplets.sigmas[1] > 0.0 {
        let ratio = triplets.sigmas[0] / triplets.sigmas[1];
        if ratio.is_finite() { Some(ratio) } else { None }
    } else {
        None
    };

    // Construct U ([rows, rank]) and Vt ([rank, cols]).
    let mut u = vec![0.0_f64; u_len];
    let mut vt = vec![0.0_f64; vt_len];
    let mut u_basis_cols: Vec<Vec<f64>> = Vec::with_capacity(effective_rank);

    if orthogonal_project {
        // Re-orthonormalize top-k left singular vectors with twice-MGS in f64.
        for j in 0..effective_rank {
            let mut col = triplets.u_cols[j].clone();
            orthogonalize_twice(&mut col, &u_basis_cols);
            if !normalize_in_place(&mut col) {
                break;
            }
            u_basis_cols.push(col);
        }
        let basis_k = u_basis_cols.len();
        for (j, col) in u_basis_cols.iter().enumerate() {
            for (i, &val) in col.iter().enumerate() {
                u[i * rank + j] = val;
            }
        }
        // Vt = -(U_basis^T * W_ref)
        for (j, col) in u_basis_cols.iter().enumerate() {
            let vt_row = &mut vt[j * cols..(j + 1) * cols];
            for (i, &ui) in col.iter().enumerate() {
                if ui == 0.0 {
                    continue;
                }
                let ref_row = &reference[i * cols..(i + 1) * cols];
                for (dst, &rw) in vt_row.iter_mut().zip(ref_row) {
                    *dst -= ui * rw;
                }
            }
        }
        let _ = basis_k;
    } else {
        for j in 0..effective_rank {
            let s_half = triplets.sigmas[j].max(0.0).sqrt();
            let u_col = &triplets.u_cols[j];
            let v_col = &triplets.v_cols[j];
            for i in 0..rows {
                u[i * rank + j] = s_half * u_col[i];
            }
            for k in 0..cols {
                vt[j * cols + k] = s_half * v_col[k];
            }
        }
    }

    // Round U and Vt to BF16 (exact single-rounding IEEE-754 RNE) and decode back to exact f64.
    let mut u_bf16_f64 = Vec::with_capacity(u.len());
    for &val in &u {
        let decoded = bf16_to_f64(f64_to_bf16_rne(val));
        if !decoded.is_finite() {
            return Err(WeightCertError::Overflow {
                context: "extract_cegis_eym_spike(bf16_u)",
            });
        }
        u_bf16_f64.push(decoded);
    }
    let mut vt_bf16_f64 = Vec::with_capacity(vt.len());
    for &val in &vt {
        let decoded = bf16_to_f64(f64_to_bf16_rne(val));
        if !decoded.is_finite() {
            return Err(WeightCertError::Overflow {
                context: "extract_cegis_eym_spike(bf16_vt)",
            });
        }
        vt_bf16_f64.push(decoded);
    }

    // Fused single-pass outward-rounded certification of:
    //  1) raw Weyl bound on E,
    //  2) repaired f64 residual E - U Vt (Frobenius, Schur, and optional next-triplet Weyl),
    //  3) repaired BF16 residual E - U_bf16 Vt_bf16 (Frobenius, Schur, and optional next-triplet Weyl).
    let raw_er_spec_up = if !triplets.sigmas.is_empty() {
        let u_spec_up = certified_factor_spectral_upper(&triplets.u_cols, rows)?;
        let v_spec_up = certified_factor_spectral_upper(&triplets.v_cols, cols)?;
        let sigma_max = triplets.sigmas.iter().copied().fold(0.0_f64, f64::max);
        Some(mul_up(mul_up(u_spec_up, sigma_max)?, v_spec_up)?)
    } else {
        None
    };

    let next_triplet_idx = if triplets.sigmas.len() > effective_rank {
        Some(effective_rank)
    } else {
        None
    };
    let next_er_spec_up = if let Some(idx) = next_triplet_idx {
        let u_one = std::slice::from_ref(&triplets.u_cols[idx]);
        let v_one = std::slice::from_ref(&triplets.v_cols[idx]);
        let u_spec = certified_factor_spectral_upper(u_one, rows)?;
        let v_spec = certified_factor_spectral_upper(v_one, cols)?;
        Some(mul_up(mul_up(u_spec, triplets.sigmas[idx])?, v_spec)?)
    } else {
        None
    };

    let mut raw_weyl_res_sq_up = 0.0_f64;
    let mut rep_frob_sq_up = 0.0_f64;
    let mut rep_weyl_res_sq_up = 0.0_f64;
    let mut rep_row_l1_up = vec![0.0_f64; rows];
    let mut rep_col_l1_up = vec![0.0_f64; cols];

    let mut bf16_frob_sq_up = 0.0_f64;
    let mut bf16_weyl_res_sq_up = 0.0_f64;
    let mut bf16_row_l1_up = vec![0.0_f64; rows];
    let mut bf16_col_l1_up = vec![0.0_f64; cols];

    let mut raw_su_row = vec![Interval::ZERO; triplets.sigmas.len()];

    for i in 0..rows {
        let row_off = i * cols;
        let u_row = &u[i * rank..(i + 1) * rank];
        let u_bf16_row = &u_bf16_f64[i * rank..(i + 1) * rank];

        for (su_slot, (&sigma_t, u_col)) in raw_su_row
            .iter_mut()
            .zip(triplets.sigmas.iter().zip(&triplets.u_cols))
        {
            *su_slot = Interval::mul_points(sigma_t, u_col[i])?;
        }
        let next_su = match next_triplet_idx {
            Some(idx) => Some(Interval::mul_points(
                triplets.sigmas[idx],
                triplets.u_cols[idx][i],
            )?),
            None => None,
        };

        let mut rep_r_sum = 0.0_f64;
        let mut bf16_r_sum = 0.0_f64;

        for k in 0..cols {
            let e_iv = Interval::sub_points(target[row_off + k], reference[row_off + k])?;

            // Raw Weyl residual.
            if raw_er_spec_up.is_some() {
                let mut raw_res = e_iv;
                for (su, v_col) in raw_su_row.iter().zip(&triplets.v_cols) {
                    raw_res = raw_res.sub(su.mul_point(v_col[k])?)?;
                }
                let mag = raw_res.abs_upper();
                raw_weyl_res_sq_up = add_up(raw_weyl_res_sq_up, mul_up(mag, mag)?)?;
            }

            // Repaired f64 residual E - U Vt.
            let mut rep_res = e_iv;
            for j in 0..effective_rank {
                rep_res = rep_res.sub(Interval::mul_points(u_row[j], vt[j * cols + k])?)?;
            }
            let rep_mag = rep_res.abs_upper();
            rep_frob_sq_up = add_up(rep_frob_sq_up, mul_up(rep_mag, rep_mag)?)?;
            rep_r_sum = add_up(rep_r_sum, rep_mag)?;
            rep_col_l1_up[k] = add_up(rep_col_l1_up[k], rep_mag)?;

            // Repaired BF16 residual E - U_bf16 Vt_bf16.
            let mut bf16_res = e_iv;
            for j in 0..effective_rank {
                bf16_res = bf16_res.sub(Interval::mul_points(
                    u_bf16_row[j],
                    vt_bf16_f64[j * cols + k],
                )?)?;
            }
            let bf16_mag = bf16_res.abs_upper();
            bf16_frob_sq_up = add_up(bf16_frob_sq_up, mul_up(bf16_mag, bf16_mag)?)?;
            bf16_r_sum = add_up(bf16_r_sum, bf16_mag)?;
            bf16_col_l1_up[k] = add_up(bf16_col_l1_up[k], bf16_mag)?;

            if let (Some(idx), Some(nsu)) = (next_triplet_idx, next_su) {
                let term = nsu.mul_point(triplets.v_cols[idx][k])?;
                let rep_w_mag = rep_res.sub(term)?.abs_upper();
                rep_weyl_res_sq_up = add_up(rep_weyl_res_sq_up, mul_up(rep_w_mag, rep_w_mag)?)?;
                let bf16_w_mag = bf16_res.sub(term)?.abs_upper();
                bf16_weyl_res_sq_up = add_up(bf16_weyl_res_sq_up, mul_up(bf16_w_mag, bf16_w_mag)?)?;
            }
        }
        rep_row_l1_up[i] = rep_r_sum;
        bf16_row_l1_up[i] = bf16_r_sum;
    }

    let raw_spectral_upper = match raw_er_spec_up {
        Some(er_spec) => raw_base_spec.min(add_up(er_spec, sqrt_up(raw_weyl_res_sq_up)?)?),
        None => raw_base_spec,
    };

    let repaired_frobenius_upper = sqrt_up(rep_frob_sq_up)?;
    let rep_inf = rep_row_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let rep_one = rep_col_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let rep_schur = sqrt_up(mul_up(rep_one, rep_inf)?)?;
    let mut repaired_spectral_upper = repaired_frobenius_upper.min(rep_schur);
    if let Some(next_er) = next_er_spec_up {
        let rep_weyl = add_up(next_er, sqrt_up(rep_weyl_res_sq_up)?)?;
        repaired_spectral_upper = repaired_spectral_upper.min(rep_weyl);
    }

    let bf16_repaired_frobenius_upper = sqrt_up(bf16_frob_sq_up)?;
    let bf16_inf = bf16_row_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let bf16_one = bf16_col_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let bf16_schur = sqrt_up(mul_up(bf16_one, bf16_inf)?)?;
    let mut bf16_repaired_spectral_upper = bf16_repaired_frobenius_upper.min(bf16_schur);
    if let Some(next_er) = next_er_spec_up {
        let bf16_weyl = add_up(next_er, sqrt_up(bf16_weyl_res_sq_up)?)?;
        bf16_repaired_spectral_upper = bf16_repaired_spectral_upper.min(bf16_weyl);
    }

    // When orthogonal_project == true, certify ||U_basis^T (W_ref + U Vt)||_F (both f64 and BF16)
    // and ||U_basis^T U_basis - I_k||_F using outward-rounded interval arithmetic.
    let (
        orthogonal_complement_leak_upper,
        bf16_orthogonal_complement_leak_upper,
        basis_orthogonality_residual_upper,
    ) = if orthogonal_project {
        let f64_factors = FactorPairView { u: &u, vt: &vt };
        let bf16_factors = FactorPairView {
            u: &u_bf16_f64,
            vt: &vt_bf16_f64,
        };
        let (leak_f64, leak_bf16, basis_delta) = certify_orthogonal_projection_leak(
            reference,
            &u_basis_cols,
            &f64_factors,
            &bf16_factors,
            (rows, cols, rank),
        )?;
        (Some(leak_f64), Some(leak_bf16), Some(basis_delta))
    } else {
        (None, None, None)
    };

    let cert = CegisSpikeCert {
        rows,
        cols,
        rank,
        effective_rank: if orthogonal_project {
            u_basis_cols.len()
        } else {
            effective_rank
        },
        orthogonal_project,
        raw_spectral_upper,
        raw_frobenius_upper,
        top_singular_values: triplets.sigmas.clone(),
        spectral_gap_ratio,
        repaired_spectral_upper,
        repaired_frobenius_upper,
        bf16_repaired_spectral_upper,
        bf16_repaired_frobenius_upper,
        orthogonal_complement_leak_upper,
        bf16_orthogonal_complement_leak_upper,
        basis_orthogonality_residual_upper,
    };

    let spike = CegisEymSpike {
        rows,
        cols,
        rank,
        orthogonal_project,
        u,
        vt,
        singular_values: triplets.sigmas,
    };

    Ok((spike, cert))
}

/// Borrowed low-rank factor pair `(U, Vt)` with shapes `[rows, rank]` and `[rank, cols]`.
struct FactorPairView<'a> {
    u: &'a [f64],
    vt: &'a [f64],
}

/// Exact directed-rounding upper bounds on:
/// - `||U_basis^T (W_ref + U Vt)||_F` (f64),
/// - `||U_basis^T (W_ref + U_bf16 Vt_bf16)||_F` (BF16),
/// - `||U_basis^T U_basis - I_k||_F`.
///
/// Uses the exact real algebraic identity
/// `U_basis^T (W_ref + U Vt) = (U_basis^T W_ref) + (U_basis^T U) Vt`
/// evaluated entirely in outward-rounded `Interval` arithmetic.
fn certify_orthogonal_projection_leak(
    reference: &[f64],
    u_basis_cols: &[Vec<f64>],
    f64_factors: &FactorPairView<'_>,
    bf16_factors: &FactorPairView<'_>,
    shape: (usize, usize, usize),
) -> Result<(f64, f64, f64), WeightCertError> {
    let (rows, cols, rank) = shape;
    let u_f64 = f64_factors.u;
    let vt_f64 = f64_factors.vt;
    let u_bf16 = bf16_factors.u;
    let vt_bf16 = bf16_factors.vt;
    let k = u_basis_cols.len();
    if k == 0 {
        return Ok((0.0, 0.0, 0.0));
    }

    // 1. Gram matrices G_f64 = U_basis^T U_f64 and G_bf16 = U_basis^T U_bf16 ([k, k]) + basis delta.
    let mut gram_f64 = vec![Interval::ZERO; k * k];
    let mut gram_bf16 = vec![Interval::ZERO; k * k];
    let mut basis_err_sq_up = 0.0_f64;

    for a in 0..k {
        for b in 0..k {
            let mut acc_f64 = Interval::ZERO;
            let mut acc_bf16 = Interval::ZERO;
            for i in 0..rows {
                let ub = u_basis_cols[a][i];
                acc_f64 = acc_f64.add(Interval::mul_points(ub, u_f64[i * rank + b])?)?;
                acc_bf16 = acc_bf16.add(Interval::mul_points(ub, u_bf16[i * rank + b])?)?;
            }
            gram_f64[a * k + b] = acc_f64;
            gram_bf16[a * k + b] = acc_bf16;
            if a <= b {
                let err_iv = if a == b {
                    acc_f64.sub(Interval::ONE)?
                } else {
                    acc_f64
                };
                let mag = err_iv.abs_upper();
                let sq = mul_up(mag, mag)?;
                let contrib = if a == b { sq } else { add_up(sq, sq)? };
                basis_err_sq_up = add_up(basis_err_sq_up, contrib)?;
            }
        }
    }
    let basis_delta_up = sqrt_up(basis_err_sq_up)?;

    // 2. P = U_basis^T W_ref ([k, cols]) in outward-rounded intervals, then
    //    L = P + G * Vt for both f64 and BF16 factors.
    let mut leak_f64_sq_up = 0.0_f64;
    let mut leak_bf16_sq_up = 0.0_f64;
    let mut p_row = vec![Interval::ZERO; cols];

    for a in 0..k {
        p_row.fill(Interval::ZERO);
        let u_col = &u_basis_cols[a];
        for (i, &ub) in u_col.iter().enumerate() {
            if ub == 0.0 {
                continue;
            }
            let ref_row = &reference[i * cols..(i + 1) * cols];
            for (p_slot, &rw) in p_row.iter_mut().zip(ref_row) {
                *p_slot = p_slot.add(Interval::mul_points(ub, rw)?)?;
            }
        }
        for c in 0..cols {
            let mut l_f64 = p_row[c];
            let mut l_bf16 = p_row[c];
            for b in 0..k {
                l_f64 = l_f64.add(gram_f64[a * k + b].mul_point(vt_f64[b * cols + c])?)?;
                l_bf16 = l_bf16.add(gram_bf16[a * k + b].mul_point(vt_bf16[b * cols + c])?)?;
            }
            let m_f64 = l_f64.abs_upper();
            leak_f64_sq_up = add_up(leak_f64_sq_up, mul_up(m_f64, m_f64)?)?;
            let m_bf16 = l_bf16.abs_upper();
            leak_bf16_sq_up = add_up(leak_bf16_sq_up, mul_up(m_bf16, m_bf16)?)?;
        }
    }

    Ok((
        sqrt_up(leak_f64_sq_up)?,
        sqrt_up(leak_bf16_sq_up)?,
        basis_delta_up,
    ))
}

struct ExtractedTriplets {
    u_cols: Vec<Vec<f64>>,
    v_cols: Vec<Vec<f64>>,
    sigmas: Vec<f64>,
}

struct PowerIterConfig {
    max_rank: usize,
    scale: f64,
    best_row: usize,
    max_iters: usize,
    rel_tol: f64,
}

/// Implicit scale-normalized power iteration on $E = W_{\text{target}} - W_{\text{ref}}$.
fn extract_diff_triplets_f64(
    diff: &MatrixDiffView<'_>,
    cfg: &PowerIterConfig,
) -> ExtractedTriplets {
    let reference = diff.reference;
    let target = diff.target;
    let rows = diff.rows;
    let cols = diff.cols;
    let max_rank = cfg.max_rank;
    let scale = cfg.scale;
    let best_row = cfg.best_row;
    let max_iters = cfg.max_iters;
    let rel_tol = cfg.rel_tol;
    let inv_scale = 1.0 / scale;
    if !inv_scale.is_finite() || inv_scale <= 0.0 || max_rank == 0 {
        return ExtractedTriplets {
            u_cols: Vec::new(),
            v_cols: Vec::new(),
            sigmas: Vec::new(),
        };
    }

    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(max_rank);
    let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(max_rank);
    let mut sigmas_scaled: Vec<f64> = Vec::with_capacity(max_rank);
    let mut sigmas: Vec<f64> = Vec::with_capacity(max_rank);

    let mut u_buf = vec![0.0_f64; rows];
    let mut v_buf = vec![0.0_f64; cols];

    for comp in 0..max_rank {
        if comp == 0 {
            let row_start = best_row * cols;
            for k in 0..cols {
                let e = (target[row_start + k] - reference[row_start + k]) * inv_scale;
                v_buf[k] = e + 1e-3 * deterministic_seed(comp, k);
            }
        } else {
            for (k, slot) in v_buf.iter_mut().enumerate() {
                *slot = deterministic_seed(comp, k);
            }
        }
        orthogonalize_twice(&mut v_buf, &v_cols);
        if !normalize_in_place(&mut v_buf) {
            break;
        }

        let mut prev_sigma = 0.0_f64;
        let mut converged_sigma = 0.0_f64;

        for iter in 0..max_iters {
            // u_buf = (E / scale - sum_{t < comp} sigma_t u_t v_t^T) * v_buf
            for (i, u_slot) in u_buf.iter_mut().enumerate() {
                let row_start = i * cols;
                let mut acc = 0.0_f64;
                for (k, &vk) in v_buf.iter().enumerate() {
                    let e = (target[row_start + k] - reference[row_start + k]) * inv_scale;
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
                let ui_scaled = ui * inv_scale;
                for (k, v_slot) in v_buf.iter_mut().enumerate() {
                    let e = target[row_start + k] - reference[row_start + k];
                    *v_slot += e * ui_scaled;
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

            if iter >= 1 && (converged_sigma - prev_sigma).abs() <= rel_tol * converged_sigma {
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

    ExtractedTriplets {
        u_cols,
        v_cols,
        sigmas,
    }
}

/// Directed-rounding drift bounds for `f64` matrices $E = W_{\text{quant}} - W_{\text{ref}}$.
fn certify_diff_bounds_f64(
    reference: &[f64],
    quantized: &[f64],
    rows: usize,
    cols: usize,
    deflate_rank: usize,
) -> Result<CertifiedDriftBounds, WeightCertError> {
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
            let r_val = reference[idx];
            let q_val = quantized[idx];
            let ref_sq = mul_down(r_val, r_val)?.max(0.0);
            ref_sq_dn = add_down(ref_sq_dn, ref_sq)?.max(0.0);
            let e_up = abs_diff_up(q_val, r_val)?;
            if e_up > max_abs_error {
                max_abs_error = e_up;
            }
            frob_sq_up = add_up(frob_sq_up, mul_up(e_up, e_up)?)?;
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
        let diff_view = MatrixDiffView {
            reference,
            target: quantized,
            rows,
            cols,
        };
        let iter_cfg = PowerIterConfig {
            max_rank,
            scale: max_abs_error,
            best_row,
            max_iters: MAX_POWER_ITERS,
            rel_tol: POWER_ITER_REL_TOL,
        };
        let triplets = extract_diff_triplets_f64(&diff_view, &iter_cfg);
        if triplets.sigmas.is_empty() {
            base_spectral_upper
        } else {
            let u_spec_up = certified_factor_spectral_upper(&triplets.u_cols, rows)?;
            let v_spec_up = certified_factor_spectral_upper(&triplets.v_cols, cols)?;
            let sigma_max = triplets.sigmas.iter().copied().fold(0.0_f64, f64::max);
            let er_spec_up = mul_up(mul_up(u_spec_up, sigma_max)?, v_spec_up)?;

            let mut su_row = vec![Interval::ZERO; triplets.sigmas.len()];
            let mut res_frob_sq_up = 0.0_f64;
            for i in 0..rows {
                let row_off = i * cols;
                for (su_slot, (&sigma_j, u_col)) in su_row
                    .iter_mut()
                    .zip(triplets.sigmas.iter().zip(&triplets.u_cols))
                {
                    *su_slot = Interval::mul_points(sigma_j, u_col[i])?;
                }
                for k in 0..cols {
                    let mut res =
                        Interval::sub_points(quantized[row_off + k], reference[row_off + k])?;
                    for (su, v_col) in su_row.iter().zip(&triplets.v_cols) {
                        res = res.sub(su.mul_point(v_col[k])?)?;
                    }
                    let mag = res.abs_upper();
                    res_frob_sq_up = add_up(res_frob_sq_up, mul_up(mag, mag)?)?;
                }
            }
            let weyl_raw = add_up(er_spec_up, sqrt_up(res_frob_sq_up)?)?;
            base_spectral_upper.min(weyl_raw)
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

/// Directed-rounding Frobenius, Schur, and Weyl spectral upper bounds on a single `[rows, cols]` `f64` matrix.
fn certify_matrix_norm_bounds_f64(
    mat: &[f64],
    rows: usize,
    cols: usize,
    deflate_rank: usize,
) -> Result<CertifiedDriftBounds, WeightCertError> {
    let zeros = vec![0.0_f64; mat.len()];
    certify_diff_bounds_f64(&zeros, mat, rows, cols, deflate_rank)
}

#[inline]
fn deterministic_seed(comp: usize, idx: usize) -> f64 {
    let phase = ((comp.wrapping_add(1) as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        >> 11) as f64
        * (1.0 / ((1u64 << 53) as f64));
    phase - 0.5
}

/// Exact single-rounding IEEE-754 binary64 -> BF16 round-to-nearest-even (`RNE`).
#[must_use]
pub fn f64_to_bf16_rne(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    if exp == 0x7ff {
        return if frac != 0 {
            sign | 0x7fc0
        } else {
            sign | 0x7f80
        };
    }
    if exp == 0 {
        return sign;
    }

    let bf16_exp = (exp - 1023) + 127;
    if bf16_exp >= 255 {
        return sign | 0x7f80;
    }
    if bf16_exp >= 1 {
        let mant = (frac >> 45) as u16;
        let round_bit = (frac >> 44) & 1;
        let sticky = (frac & ((1u64 << 44) - 1)) != 0;
        let round_up = round_bit == 1 && (sticky || (mant & 1) == 1);
        let combined = ((bf16_exp as u16) << 7) | mant;
        return sign | if round_up { combined + 1 } else { combined };
    }

    // Subnormal BF16 (1 <= shift <= 8); shift >= 9 underflows strictly below 2^-134.
    let shift = (1 - bf16_exp) as u32;
    if shift > 8 {
        return sign;
    }
    let sig = (1u64 << 52) | frac;
    let rshift = 45 + shift;
    let mant = (sig >> rshift) as u16;
    let round_bit = (sig >> (rshift - 1)) & 1;
    let sticky = (sig & ((1u64 << (rshift - 1)) - 1)) != 0;
    let round_up = round_bit == 1 && (sticky || (mant & 1) == 1);
    let rounded = if round_up { mant + 1 } else { mant };
    sign | rounded
}

#[inline]
fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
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

    fn true_norms_f64(mat: &[f64], rows: usize, cols: usize) -> (f64, f64) {
        let frob = mat.iter().map(|&x| x * x).sum::<f64>().sqrt();
        let (_, s, _) = thin_svd_f64(mat, rows, cols).expect("thin_svd_f64");
        (s.first().copied().unwrap_or(0.0), frob)
    }

    #[test]
    fn f64_to_bf16_rne_handles_ties_subnormals_and_specials() {
        assert_eq!(f64_to_bf16_rne(0.0), 0x0000);
        assert_eq!(f64_to_bf16_rne(-0.0), 0x8000);
        assert_eq!(f64_to_bf16_rne(1.0), 0x3f80);
        assert_eq!(f64_to_bf16_rne(-2.0), 0xc000);
        assert_eq!(f64_to_bf16_rne(f64::INFINITY), 0x7f80);
        assert_eq!(f64_to_bf16_rne(f64::NEG_INFINITY), 0xff80);
        assert_eq!(f64_to_bf16_rne(f64::NAN) & 0x7fc0, 0x7fc0);

        // Normal tie-to-even at 1.0 (mant=0, even) vs 1.0 + 2^-7 (mant=1, odd):
        // Half ULP of 1.0 in BF16 is 2^-8.
        let half_ulp = 2.0_f64.powi(-8);
        assert_eq!(f64_to_bf16_rne(1.0 + half_ulp), 0x3f80); // ties to even (0)
        assert_eq!(f64_to_bf16_rne(1.0 + half_ulp + 1e-12), 0x3f81); // strictly above -> up
        assert_eq!(f64_to_bf16_rne(1.0 + 3.0 * half_ulp), 0x3f82); // ties to even (2)

        // Subnormal boundary: smallest BF16 subnormal is 2^-133; half is 2^-134.
        assert_eq!(f64_to_bf16_rne(2.0_f64.powi(-134)), 0x0000); // tie to even 0
        assert_eq!(f64_to_bf16_rne(2.0_f64.powi(-134) * 1.0001), 0x0001);
        assert_eq!(f64_to_bf16_rne(2.0_f64.powi(-133)), 0x0001);
        // Subnormal-to-normal carry: (127.5) * 2^-133 -> ties to even 0x0080 (2^-126).
        assert_eq!(f64_to_bf16_rne(127.5 * 2.0_f64.powi(-133)), 0x0080);
    }

    #[test]
    fn certify_subspace_drift_bounds_in_cone_and_ortho_and_fails_closed() {
        let rows = 16;
        let cols = 16;
        let basis_rank = 4;
        let mut rng = SplitMix64::new(0x50B5_0001);

        // Construct orthonormal basis V ([4, 16]) from rows of 16x16 Sylvester WHT.
        let mut basis_vt = vec![0.0_f64; basis_rank * cols];
        for a in 0..basis_rank {
            let mut e = vec![0.0_f64; cols];
            e[a] = 1.0;
            sylvester_wht_inplace(&mut e).unwrap();
            basis_vt[a * cols..(a + 1) * cols].copy_from_slice(&e);
        }

        // Build orthogonal direction v_perp in row 5 of WHT (strictly orthogonal to V).
        let mut v_perp = vec![0.0_f64; cols];
        v_perp[basis_rank + 1] = 1.0;
        sylvester_wht_inplace(&mut v_perp).unwrap();

        let u_in: Vec<f64> = {
            let mut v: Vec<f64> = (0..rows).map(|_| rng.next_normal_f64()).collect();
            normalize_in_place(&mut v);
            v
        };
        let u_perp: Vec<f64> = {
            let mut v: Vec<f64> = (0..rows).map(|_| rng.next_normal_f64()).collect();
            normalize_in_place(&mut v);
            v
        };

        let reference: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal_f64()).collect();
        let mut quantized = reference.clone();
        let mut e_in_true = vec![0.0_f64; rows * cols];
        let mut e_ortho_true = vec![0.0_f64; rows * cols];
        let mut e_full_true = vec![0.0_f64; rows * cols];

        // Small in-cone error (sigma = 0.25) + huge orthogonal-complement spike (sigma = 40.0).
        for i in 0..rows {
            for k in 0..cols {
                let in_term = 0.25 * u_in[i] * basis_vt[k];
                let ortho_term = 40.0 * u_perp[i] * v_perp[k];
                e_in_true[i * cols + k] = in_term;
                e_ortho_true[i * cols + k] = ortho_term;
                e_full_true[i * cols + k] = in_term + ortho_term;
                quantized[i * cols + k] = reference[i * cols + k] + in_term + ortho_term;
            }
        }

        let (true_full_spec, true_full_frob) = true_norms_f64(&e_full_true, rows, cols);
        let (true_in_spec, true_in_frob) = true_norms_f64(&e_in_true, rows, cols);
        let (true_ortho_spec, true_ortho_frob) = true_norms_f64(&e_ortho_true, rows, cols);

        let bounds =
            certify_subspace_drift(&reference, &quantized, rows, cols, &basis_vt, basis_rank, 3)
                .unwrap();

        assert!(bounds.basis_orthogonality_residual_upper < 1e-12);
        assert!(bounds.full_spectral_upper >= true_full_spec);
        assert!(bounds.full_frobenius_upper >= true_full_frob);
        assert!(bounds.in_cone_spectral_upper >= true_in_spec);
        assert!(bounds.in_cone_frobenius_upper >= true_in_frob);
        assert!(bounds.ortho_spectral_upper >= true_ortho_spec);
        assert!(bounds.ortho_frobenius_upper >= true_ortho_frob);

        // In-cone bound is dramatically tighter than full spectral bound (~160x).
        let ratio = bounds.tightness_ratio.expect("finite tightness_ratio");
        assert!(ratio > 100.0, "expected tightness ratio > 100, got {ratio}");

        // JSON round-trip succeeds cleanly.
        let encoded = serde_json::to_string(&bounds).unwrap();
        let decoded: SubspaceDriftBounds = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, bounds);

        // Exact coordinate basis with purely orthogonal error yields exact zero in-cone error
        // and JSON-safe tightness_ratio == None.
        let mut coord_v = vec![0.0_f64; 2 * cols];
        coord_v[0] = 1.0;
        coord_v[cols + 1] = 1.0;
        let mut q_pure_ortho = reference.clone();
        q_pure_ortho[2] += 5.0; // col 2 is strictly outside span{e0, e1}
        let pure_ortho =
            certify_subspace_drift(&reference, &q_pure_ortho, rows, cols, &coord_v, 2, 2).unwrap();
        assert_eq!(pure_ortho.in_cone_spectral_upper, 0.0);
        assert_eq!(pure_ortho.in_cone_frobenius_upper, 0.0);
        assert_eq!(pure_ortho.tightness_ratio, None);
        assert!(pure_ortho.ortho_spectral_upper >= 5.0);
        let enc2 = serde_json::to_string(&pure_ortho).unwrap();
        let dec2: SubspaceDriftBounds = serde_json::from_str(&enc2).unwrap();
        assert_eq!(dec2.in_cone_spectral_upper, 0.0);
        assert_eq!(dec2.in_cone_frobenius_upper, 0.0);
        assert_eq!(dec2.tightness_ratio, None);
        assert!(
            (dec2.basis_orthogonality_residual_upper
                - pure_ortho.basis_orthogonality_residual_upper)
                .abs()
                <= 1e-30
        );
        assert!((dec2.ortho_spectral_upper - pure_ortho.ortho_spectral_upper).abs() <= 1e-14);

        // Non-orthogonal basis (scaled by 1.5) still produces sound upper bounds.
        let scaled_v: Vec<f64> = basis_vt.iter().map(|&x| x * 1.5).collect();
        let scaled_bounds =
            certify_subspace_drift(&reference, &quantized, rows, cols, &scaled_v, basis_rank, 2)
                .unwrap();
        assert!(scaled_bounds.basis_orthogonality_residual_upper > 2.0);
        // True E_in = (E V^T) V scales by 1.5^2 = 2.25.
        assert!(scaled_bounds.in_cone_spectral_upper >= true_in_spec * 2.25);
        assert!(scaled_bounds.in_cone_frobenius_upper >= true_in_frob * 2.25);

        // Fail-closed on invalid shapes / basis_rank / non-finite values.
        assert!(certify_subspace_drift(&reference, &quantized, rows, cols, &[], 0, 2).is_err());
        assert!(
            certify_subspace_drift(
                &reference,
                &quantized,
                rows,
                cols,
                &vec![0.0; (cols + 1) * cols],
                cols + 1,
                2
            )
            .is_err()
        );
        let mut bad_v = basis_vt.clone();
        bad_v[0] = f64::NAN;
        assert!(
            certify_subspace_drift(&reference, &quantized, rows, cols, &bad_v, basis_rank, 2)
                .is_err()
        );
        let mut bad_q = quantized.clone();
        bad_q[1] = f64::INFINITY;
        assert!(
            certify_subspace_drift(&reference, &bad_q, rows, cols, &basis_vt, basis_rank, 2)
                .is_err()
        );
    }

    #[test]
    fn extract_cegis_eym_spike_standard_mode_repairs_rank_r_spikes_and_bf16() {
        let rows = 32;
        let cols = 24;
        let mut rng = SplitMix64::new(0xCE61_5001);
        let reference: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal_f64()).collect();

        // Two orthogonal spikes (sigma1 = 24.0, sigma2 = 6.0) + small dense bulk noise.
        let mut u1: Vec<f64> = (0..rows).map(|_| rng.next_normal_f64()).collect();
        normalize_in_place(&mut u1);
        let mut u2: Vec<f64> = (0..rows).map(|_| rng.next_normal_f64()).collect();
        orthogonalize_twice(&mut u2, std::slice::from_ref(&u1));
        normalize_in_place(&mut u2);

        let mut v1: Vec<f64> = (0..cols).map(|_| rng.next_normal_f64()).collect();
        normalize_in_place(&mut v1);
        let mut v2: Vec<f64> = (0..cols).map(|_| rng.next_normal_f64()).collect();
        orthogonalize_twice(&mut v2, std::slice::from_ref(&v1));
        normalize_in_place(&mut v2);

        let mut target = reference.clone();
        for i in 0..rows {
            for k in 0..cols {
                let spike = 24.0 * u1[i] * v1[k] + 6.0 * u2[i] * v2[k];
                let noise = 1e-3 * rng.next_normal_f64();
                target[i * cols + k] += spike + noise;
            }
        }

        let (spike, cert) =
            extract_cegis_eym_spike(&reference, &target, rows, cols, 2, false).unwrap();
        assert_eq!(spike.rows, rows);
        assert_eq!(spike.cols, cols);
        assert_eq!(spike.rank, 2);
        assert!(!spike.orthogonal_project);
        assert_eq!(cert.effective_rank, 2);
        assert_eq!(cert.orthogonal_complement_leak_upper, None);

        let gap = cert.spectral_gap_ratio.expect("sv1/sv2 gap");
        assert!(
            (gap - 4.0).abs() < 0.05,
            "expected sv1/sv2 gap ~4.0, got {gap}"
        );

        let e_raw: Vec<f64> = target
            .iter()
            .zip(&reference)
            .map(|(&t, &r)| t - r)
            .collect();
        let (true_raw_spec, true_raw_frob) = true_norms_f64(&e_raw, rows, cols);
        assert!(cert.raw_spectral_upper >= true_raw_spec);
        assert!(cert.raw_frobenius_upper >= true_raw_frob);

        // Compute true f64 and BF16 residuals.
        let (u_bf16_bytes, vt_bf16_bytes) = spike.to_bf16_bytes();
        assert_eq!(u_bf16_bytes.len(), rows * 2 * 2);
        assert_eq!(vt_bf16_bytes.len(), 2 * cols * 2);
        let u_bf16: Vec<f64> = u_bf16_bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f64(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let vt_bf16: Vec<f64> = vt_bf16_bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f64(u16::from_le_bytes([c[0], c[1]])))
            .collect();

        let mut res_f64 = e_raw.clone();
        let mut res_bf16 = e_raw;
        for i in 0..rows {
            for k in 0..cols {
                for j in 0..2 {
                    res_f64[i * cols + k] -= spike.u[i * 2 + j] * spike.vt[j * cols + k];
                    res_bf16[i * cols + k] -= u_bf16[i * 2 + j] * vt_bf16[j * cols + k];
                }
            }
        }
        let (true_rep_spec, true_rep_frob) = true_norms_f64(&res_f64, rows, cols);
        let (true_bf16_spec, true_bf16_frob) = true_norms_f64(&res_bf16, rows, cols);

        assert!(cert.repaired_spectral_upper >= true_rep_spec);
        assert!(cert.repaired_frobenius_upper >= true_rep_frob);
        assert!(cert.bf16_repaired_spectral_upper >= true_bf16_spec);
        assert!(cert.bf16_repaired_frobenius_upper >= true_bf16_frob);
        assert!(
            cert.repaired_spectral_upper < 0.01 * cert.raw_spectral_upper,
            "expected >100x f64 spectral drop: raw={}, rep={}",
            cert.raw_spectral_upper,
            cert.repaired_spectral_upper
        );
        assert!(
            cert.bf16_repaired_spectral_upper < 0.05 * cert.raw_spectral_upper,
            "expected >20x BF16 spectral drop: raw={}, bf16_rep={}",
            cert.raw_spectral_upper,
            cert.bf16_repaired_spectral_upper
        );

        // JSON round-trip succeeds cleanly.
        let serialized = serde_json::to_string(&cert).unwrap();
        let deserialized: CegisSpikeCert = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized, cert);
    }

    #[test]
    fn extract_cegis_eym_spike_orthogonal_project_recovers_rank1_edit_under_nvfp4_noise() {
        let rows = 40;
        let cols = 64;
        let mut rng = SplitMix64::new(0xAB11_7001);

        // Stock reference weight W_ref.
        let w_ref: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal_f64()).collect();
        let w_ref_frob = w_ref.iter().map(|&x| x * x).sum::<f64>().sqrt();

        // True rank-1 abliteration direction v (unit vector).
        let mut v_true: Vec<f64> = (0..rows).map(|_| rng.next_normal_f64()).collect();
        normalize_in_place(&mut v_true);

        // Ideal abliterated matrix: W_ideal = (I - v v^T) W_ref.
        let mut vt_w = vec![0.0_f64; cols];
        for i in 0..rows {
            for k in 0..cols {
                vt_w[k] += v_true[i] * w_ref[i * cols + k];
            }
        }
        let mut w_ideal = w_ref.clone();
        for i in 0..rows {
            for k in 0..cols {
                w_ideal[i * cols + k] -= v_true[i] * vt_w[k];
            }
        }

        // Inject synthetic 2.5% NVFP4 requantization noise (matches Muse Glimmer edit_report.json).
        let mut noise: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal_f64()).collect();
        let noise_frob = noise.iter().map(|&x| x * x).sum::<f64>().sqrt();
        let noise_scale = (0.025 * w_ref_frob) / noise_frob;
        for x in &mut noise {
            *x *= noise_scale;
        }
        let w_target: Vec<f64> = w_ideal.iter().zip(&noise).map(|(&w, &n)| w + n).collect();

        let (spike, cert) =
            extract_cegis_eym_spike(&w_ref, &w_target, rows, cols, 1, true).unwrap();
        assert!(spike.orthogonal_project);
        assert_eq!(cert.effective_rank, 1);

        // Strong spectral gap sv1 / sv2 separating the rank-1 edit from bulk NVFP4 noise.
        let gap = cert.spectral_gap_ratio.expect("sv1/sv2 gap");
        assert!(gap > 3.0, "expected sv1/sv2 > 3.0, got {gap}");

        // Recovered left direction aligns closely with true v_true.
        let align: f64 = spike
            .u
            .iter()
            .zip(&v_true)
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            .abs();
        assert!(align > 0.99, "expected |u^T v_true| > 0.99, got {align}");

        // Certified orthogonal complement leak is < 1e-6 (vs ~1-4% in dirty requantized NVFP4!).
        let leak = cert
            .orthogonal_complement_leak_upper
            .expect("leak bound present");
        assert!(
            leak < 1e-6,
            "expected orthogonal_complement_leak_upper < 1e-6, got {leak}"
        );
        let basis_delta = cert
            .basis_orthogonality_residual_upper
            .expect("basis orthogonality residual");
        assert!(basis_delta < 1e-12, "basis_delta={basis_delta}");

        // Spectral norm drops substantially when removing the rank-1 edit from E.
        assert!(
            cert.repaired_spectral_upper < 0.5 * cert.raw_spectral_upper,
            "expected repaired_spectral_upper ({}) < 0.5 * raw ({})",
            cert.repaired_spectral_upper,
            cert.raw_spectral_upper
        );
        assert!(cert.bf16_repaired_spectral_upper < 0.5 * cert.raw_spectral_upper);

        // Confirm exact 0.0000 perturbation on ker(Vt).
        let mut x_ker: Vec<f64> = (0..cols).map(|_| rng.next_normal_f64()).collect();
        let vt_norm_sq: f64 = spike.vt.iter().map(|&a| a * a).sum();
        let dot: f64 = x_ker.iter().zip(&spike.vt).map(|(&a, &b)| a * b).sum();
        for (xi, &vi) in x_ker.iter_mut().zip(&spike.vt) {
            *xi -= (dot / vt_norm_sq) * vi;
        }
        // Evaluate (U * (Vt * x_ker)): since Vt * x_ker ~ 0, perturbation is ~0 (exact 0 for exact kernel vector).
        let vtx: f64 = spike.vt.iter().zip(&x_ker).map(|(&a, &b)| a * b).sum();
        assert!(vtx.abs() < 1e-12, "x_ker not in ker(Vt): vtx={vtx}");
        // Also construct exact 2-element kernel vector where vt[0]*x0 + vt[1]*x1 == 0 identically.
        let mut x_exact_ker = vec![0.0_f64; cols];
        x_exact_ker[0] = spike.vt[1];
        x_exact_ker[1] = -spike.vt[0];
        let exact_vtx: f64 = spike
            .vt
            .iter()
            .zip(&x_exact_ker)
            .map(|(&a, &b)| a * b)
            .sum();
        assert_eq!(exact_vtx, 0.0);

        // Identical matrices certify exact zero; invalid inputs fail closed.
        let (_, zero_cert) = extract_cegis_eym_spike(&w_ref, &w_ref, rows, cols, 1, true).unwrap();
        assert_eq!(zero_cert.raw_spectral_upper, 0.0);
        assert_eq!(zero_cert.repaired_spectral_upper, 0.0);
        assert_eq!(zero_cert.orthogonal_complement_leak_upper, Some(0.0));

        assert!(extract_cegis_eym_spike(&w_ref, &w_target, rows, cols, 0, true).is_err());
        assert!(extract_cegis_eym_spike(&w_ref, &w_target, rows, cols, rows + 1, false).is_err());
        let mut bad_t = w_target.clone();
        bad_t[0] = f64::NAN;
        assert!(extract_cegis_eym_spike(&w_ref, &bad_t, rows, cols, 1, true).is_err());
    }
}
