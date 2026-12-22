// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #7: Bregman-Divergence & Shift-Invariant Gauge Quantization (`lm_head` & Routers).
//!
//! Exploits softmax translation invariance `softmax((W - 1 c^T) x) == softmax(W x)`:
//! 1. Subtracts optimal probability-weighted column mean `c_j* = sum_i π_i W_{ij}`
//!    before quantization, eliminating DC bias across vocabulary/expert rows.
//! 2. Weights per-row scale optimization by softmax-Jacobian diagonal curvature
//!    `s_i = sqrt(E[p_i (1 - p_i)] + eps)` matching KL divergence locally.

use thiserror::Error;

/// Errors raised by Bregman softmax gauge quantization.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BregmanError {
    /// Invalid dimensions or mismatched slice length.
    #[error("invalid Bregman softmax input for {context}: {detail}")]
    InvalidInput {
        /// Context string.
        context: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Invalid scalar parameter.
    #[error("invalid parameter `{0}`")]
    InvalidParameter(&'static str),
}

/// Output of shift-invariant column centering `W_shifted = W - 1 * c^T`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShiftedLogitWeights {
    /// Output classes / experts `N`.
    pub rows: usize,
    /// Input hidden dimension `K`.
    pub cols: usize,
    /// Subtracted column DC shift `c*` (`[K]`).
    pub col_shift: Vec<f64>,
    /// Shifted weight matrix `[N, K]`.
    pub shifted: Vec<f64>,
}

/// Numerically stable softmax over a logit vector.
#[must_use]
pub fn softmax_f64(logits: &[f64]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    if logits.iter().any(|z| z.is_nan()) {
        return vec![0.0; logits.len()];
    }
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max_l == f64::NEG_INFINITY {
        return vec![1.0 / (logits.len() as f64); logits.len()];
    }
    if max_l == f64::INFINITY {
        let inf_cnt = logits.iter().filter(|&&z| z == f64::INFINITY).count();
        let p = 1.0 / (inf_cnt.max(1) as f64);
        return logits
            .iter()
            .map(|&z| if z == f64::INFINITY { p } else { 0.0 })
            .collect();
    }
    let mut probs: Vec<f64> = logits.iter().map(|&z| (z - max_l).exp()).collect();
    let sum: f64 = probs.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    probs
}

/// Compute KL divergence `KL(p || q) = sum_i p_i ln(p_i / (q_i + eps))`.
#[must_use]
pub fn kl_divergence_f64(p: &[f64], q: &[f64], eps: f64) -> f64 {
    let safe_eps = if eps.is_finite() && eps > 0.0 {
        eps
    } else {
        0.0
    };
    p.iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| {
            if !pi.is_finite() || pi <= 0.0 {
                0.0
            } else {
                let denom = qi + safe_eps;
                if !denom.is_finite() || denom <= 0.0 {
                    f64::INFINITY
                } else {
                    pi * (pi / denom).ln()
                }
            }
        })
        .sum()
}

/// Subtract optimal DC column mean `c_j* = sum_i π_i W_{ij}` (`π` uniform if `None`).
///
/// # Errors
/// Returns [`BregmanError`] on empty shapes, mismatched lengths, or invalid `class_probs`.
pub fn shift_invariant_center(
    w: &[f64],
    rows: usize,
    cols: usize,
    class_probs: Option<&[f64]>,
) -> Result<ShiftedLogitWeights, BregmanError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| BregmanError::InvalidInput {
            context: "shift_invariant_center",
            detail: "dimension overflow".to_string(),
        })?;
    if rows == 0 || cols == 0 || w.len() != expected {
        return Err(BregmanError::InvalidInput {
            context: "shift_invariant_center",
            detail: format!("rows={rows}, cols={cols}, len={}", w.len()),
        });
    }
    if w.iter().any(|v| !v.is_finite()) {
        return Err(BregmanError::InvalidParameter("w"));
    }
    let pi: Vec<f64> = match class_probs {
        Some(p) => {
            if p.len() != rows {
                return Err(BregmanError::InvalidInput {
                    context: "class_probs",
                    detail: format!("expected {rows}, got {}", p.len()),
                });
            }
            if p.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(BregmanError::InvalidParameter("class_probs"));
            }
            let sum: f64 = p.iter().sum();
            if !sum.is_finite() || sum <= 0.0 {
                return Err(BregmanError::InvalidParameter("class_probs"));
            }
            p.iter().map(|&v| v / sum).collect()
        }
        None => vec![1.0 / (rows as f64); rows],
    };

    let mut col_shift = vec![0.0_f64; cols];
    for (r, &p) in pi.iter().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        for (dst, &wv) in col_shift.iter_mut().zip(row.iter()) {
            *dst += p * wv;
        }
    }

    let mut shifted = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        let src = &w[r * cols..(r + 1) * cols];
        let dst = &mut shifted[r * cols..(r + 1) * cols];
        for ((d, &s), &c) in dst.iter_mut().zip(src.iter()).zip(col_shift.iter()) {
            let diff = s - c;
            if !diff.is_finite() {
                return Err(BregmanError::InvalidParameter("w"));
            }
            *d = diff;
        }
    }

    Ok(ShiftedLogitWeights {
        rows,
        cols,
        col_shift,
        shifted,
    })
}

/// Compute softmax-Jacobian row weights `s_i = sqrt(E[p_i (1 - p_i)] + eps)` from `[M, N]` probs.
///
/// # Errors
/// Returns [`BregmanError`] if shapes mismatch, probabilities are negative/non-finite, or `eps <= 0.0`.
pub fn softmax_jacobian_row_weights(
    probs_samples: &[f64],
    num_samples: usize,
    num_classes: usize,
    eps: f64,
) -> Result<Vec<f64>, BregmanError> {
    let expected = num_samples
        .checked_mul(num_classes)
        .ok_or(BregmanError::InvalidInput {
            context: "softmax_jacobian_row_weights",
            detail: format!("dimension overflow {num_samples}x{num_classes}"),
        })?;
    if num_samples == 0 || num_classes == 0 || probs_samples.len() != expected {
        return Err(BregmanError::InvalidInput {
            context: "softmax_jacobian_row_weights",
            detail: format!(
                "samples={num_samples}, classes={num_classes}, len={}",
                probs_samples.len()
            ),
        });
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(BregmanError::InvalidParameter("eps"));
    }
    if probs_samples.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return Err(BregmanError::InvalidInput {
            context: "softmax_jacobian_row_weights",
            detail: "probabilities must be finite and non-negative".to_string(),
        });
    }
    let mut acc = vec![0.0_f64; num_classes];
    for m in 0..num_samples {
        let row = &probs_samples[m * num_classes..(m + 1) * num_classes];
        for (dst, &p) in acc.iter_mut().zip(row.iter()) {
            *dst += p * (1.0 - p).max(0.0);
        }
    }
    let inv_m = 1.0 / (num_samples as f64);
    Ok(acc.into_iter().map(|v| (v * inv_m + eps).sqrt()).collect())
}

/// Quantize shifted logit/router weights using Jacobian row-weighted symmetric scale search.
///
/// # Errors
/// Returns [`BregmanError`] if inputs mismatch or `bits` is outside `2..=8`.
pub fn quantize_bregman_softmax(
    w: &[f64],
    rows: usize,
    cols: usize,
    class_probs: Option<&[f64]>,
    row_weights: Option<&[f64]>,
    bits: u8,
) -> Result<(ShiftedLogitWeights, Vec<f64>), BregmanError> {
    if !(2..=8).contains(&bits) {
        return Err(BregmanError::InvalidParameter("bits"));
    }
    let shifted_w = shift_invariant_center(w, rows, cols, class_probs)?;
    let rw: Vec<f64> = match row_weights {
        Some(rw) => {
            if rw.len() != rows {
                return Err(BregmanError::InvalidInput {
                    context: "row_weights",
                    detail: format!("expected {rows}, got {}", rw.len()),
                });
            }
            if rw.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(BregmanError::InvalidInput {
                    context: "row_weights",
                    detail: "row weights must be finite and non-negative".to_string(),
                });
            }
            rw.to_vec()
        }
        None => vec![1.0; rows],
    };

    let qmax = ((1i32 << (bits - 1)) - 1) as f64;
    let amax = shifted_w
        .shifted
        .iter()
        .fold(0.0_f64, |a, &b| a.max(b.abs()));
    if amax == 0.0 {
        return Ok((shifted_w, vec![0.0; rows * cols]));
    }

    let rw_max = rw.iter().copied().fold(0.0_f64, f64::max);
    let rw_norm: Vec<f64> = if rw_max > 0.0 {
        rw.iter().map(|&v| v / rw_max).collect()
    } else {
        vec![1.0; rows]
    };

    let mut best_err = f64::INFINITY;
    let mut best_q = vec![0.0_f64; rows * cols];
    for pct in 25..=110u32 {
        let ratio = f64::from(pct) / 100.0;
        let scale = ((amax / qmax) * ratio).max(f64::from_bits(1));
        if !scale.is_finite() || !(qmax * scale).is_finite() {
            continue;
        }
        let mut err = 0.0_f64;
        let mut q = vec![0.0_f64; rows * cols];
        for r in 0..rows {
            let w_r = rw_norm[r] * rw_norm[r];
            for c in 0..cols {
                let v = shifted_w.shifted[r * cols + c];
                let qv = if v == 0.0 {
                    0.0
                } else {
                    (v / scale).round().clamp(-qmax, qmax) * scale
                };
                q[r * cols + c] = qv;
                let dn = (v - qv) / amax;
                err += w_r * dn * dn;
            }
        }
        if err.is_finite() && err < best_err {
            best_err = err;
            best_q = q;
        }
    }

    Ok((shifted_w, best_q))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{SplitMix64, matvec_f64};

    #[test]
    fn bregman_softmax_invariance_and_kl_flip_reduction() {
        let mut rng = SplitMix64::new(0xB4E6_0007);
        let rows = 32;
        let cols = 16;
        let m = 128;

        // Weight matrix with large shared column DC bias across all rows + small discriminative residual.
        let dc_bias: Vec<f64> = (0..cols).map(|_| 4.0 * rng.next_normal_f64()).collect();
        let mut w = vec![0.0_f64; rows * cols];
        for r in 0..rows {
            let amp = if r < 8 { 0.35 } else { 0.15 };
            for c in 0..cols {
                w[r * cols + c] = dc_bias[c] + amp * rng.next_normal_f64();
            }
        }
        let xs: Vec<Vec<f64>> = (0..m)
            .map(|_| (0..cols).map(|_| rng.next_normal_f64()).collect())
            .collect();

        let mut probs_all = Vec::with_capacity(m * rows);
        let mut mean_p = vec![0.0_f64; rows];
        for x in &xs {
            let logits = matvec_f64(&w, x, rows, cols);
            let p = softmax_f64(&logits);
            for (dst, &pi) in mean_p.iter_mut().zip(p.iter()) {
                *dst += pi / (m as f64);
            }
            probs_all.extend_from_slice(&p);
        }

        // Verify exact shift invariance.
        let shifted = shift_invariant_center(&w, rows, cols, Some(&mean_p)).unwrap();
        for x in &xs[..16] {
            let p_orig = softmax_f64(&matvec_f64(&w, x, rows, cols));
            let p_shift = softmax_f64(&matvec_f64(&shifted.shifted, x, rows, cols));
            let max_diff = p_orig
                .iter()
                .zip(p_shift.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-6,
                "softmax shift invariance violated: {max_diff}"
            );
        }

        // Unshifted 3-bit RTN quantization vs Bregman shifted + Jacobian-weighted quantization.
        let qmax = 3.0;
        let amax_raw = w.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        let s_raw = amax_raw / qmax;
        let q_raw: Vec<f64> = w
            .iter()
            .map(|&v| (v / s_raw).round().clamp(-qmax, qmax) * s_raw)
            .collect();

        let jac_w = softmax_jacobian_row_weights(&probs_all, m, rows, 1e-4).unwrap();
        let (_, q_breg) =
            quantize_bregman_softmax(&w, rows, cols, Some(&mean_p), Some(&jac_w), 3).unwrap();

        let argmax = |v: &[f64]| -> usize {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        let mut kl_raw = 0.0_f64;
        let mut kl_breg = 0.0_f64;
        let mut flips_raw = 0usize;
        let mut flips_breg = 0usize;
        for (idx, x) in xs.iter().enumerate() {
            let p_ref = &probs_all[idx * rows..(idx + 1) * rows];
            let top_ref = argmax(p_ref);
            let p_raw = softmax_f64(&matvec_f64(&q_raw, x, rows, cols));
            let p_breg = softmax_f64(&matvec_f64(&q_breg, x, rows, cols));
            kl_raw += kl_divergence_f64(p_ref, &p_raw, 1e-12);
            kl_breg += kl_divergence_f64(p_ref, &p_breg, 1e-12);
            if argmax(&p_raw) != top_ref {
                flips_raw += 1;
            }
            if argmax(&p_breg) != top_ref {
                flips_breg += 1;
            }
        }
        assert!(kl_breg < kl_raw, "kl_breg={kl_breg} vs kl_raw={kl_raw}");
        assert!(
            flips_breg <= flips_raw,
            "flips_breg={flips_breg} vs flips_raw={flips_raw}"
        );
        // Reject negative/non-finite class probabilities, weights, probs_samples, and row_weights.
        assert!(shift_invariant_center(&w, rows, cols, Some(&vec![-0.1; rows])).is_err());
        assert!(shift_invariant_center(&[f64::NAN; 4], 2, 2, None).is_err());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01] {
            assert!(softmax_jacobian_row_weights(&[0.5, bad, 0.25, 0.75], 2, 2, 1e-4).is_err());
            assert!(
                quantize_bregman_softmax(&[1.0, -1.0, 2.0, -2.0], 2, 2, None, Some(&[1.0, bad]), 4)
                    .is_err()
            );
        }
    }

    #[test]
    fn regression_bregman_extreme_scales_subnormal_and_softmax_kl_guards() {
        // With 2 rows and 1 col, column mean is 0 so shifted = [1e307, -1e307], exercising scale search.
        let (_, q_big) = quantize_bregman_softmax(&[1e307, -1e307], 2, 1, None, None, 4).unwrap();
        assert!(
            q_big[0].is_finite() && (q_big[0] - 1e307).abs() < 1e306,
            "q_big={q_big:?}"
        );
        assert!(
            q_big[1].is_finite() && (q_big[1] + 1e307).abs() < 1e306,
            "q_big={q_big:?}"
        );

        // Single-row matrix centers to identically zero and remains finite.
        let (_, q_1row) = quantize_bregman_softmax(&[1e307, -1e307], 1, 2, None, None, 4).unwrap();
        assert_eq!(q_1row, vec![0.0, 0.0]);

        // Subnormal values with 2 rows preserve non-zero signs and avoid 0 * (1/s) = NaN.
        let (_, q_sub) =
            quantize_bregman_softmax(&[0.0, 1e-320, 0.0, -1e-320], 2, 2, None, None, 8).unwrap();
        assert!(q_sub.iter().all(|v| v.is_finite()));
        assert_eq!(q_sub[0], 0.0);
        assert_eq!(q_sub[2], 0.0);
        assert!(q_sub[1] > 0.0 && q_sub[3] < 0.0, "q_sub={q_sub:?}");

        let sm = softmax_f64(&[f64::NEG_INFINITY]);
        assert!(sm.iter().all(|v| v.is_finite()) && (sm[0] - 1.0).abs() < 1e-12);

        let kl = kl_divergence_f64(&[1.0], &[-1.0], 0.0);
        assert!(!kl.is_nan() && kl.is_infinite());
    }
}
