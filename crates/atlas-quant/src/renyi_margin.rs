// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #23: `α`-Rényi / Top-`k` Margin-Weighted Calibration Loss (`α = 2`, `χ^2`-Divergence).
//!
//! Combines top-`k` (`k = 16`) Rényi-2 (`χ^2`) divergence:
//! `L_{Rényi-2}(p || q) = log sum_{v ∈ V_topk} p_v^2 / (q_v + eps)`
//! with exponential margin-preservation loss anchored at teacher argmax `v_1`:
//! `L_margin(z, z_hat) = sum_{v ∈ V_topk \ {v_1}} exp(-(z_{v_1} - z_v) / τ_m) * ((z_hat_{v_1} - z_hat_v) - (z_{v_1} - z_v))^2`
//! and provides exact analytical gradients wrt student logits `z_hat`.

use thiserror::Error;

use crate::bregman_softmax::softmax_f64;

/// Errors raised by Rényi-2 + margin loss evaluation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RenyiMarginError {
    /// Invalid logits length, `top_k == 0`, or invalid temperature / regularization.
    #[error("invalid Renyi-margin input: {0}")]
    InvalidInput(&'static str),
}

/// Configuration for `L_{Rényi-2} + L_margin`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenyiMarginConfig {
    /// Number of top teacher tokens included in `V_topk` (default `16`).
    pub top_k: usize,
    /// Margin exponential decay temperature `τ_m > 0` (default `1.0`).
    pub tau_margin: f64,
    /// Stability floor `eps > 0` inside `q_v + eps` (default `1e-8`).
    pub eps: f64,
    /// Weight on `L_{Rényi-2}` (default `1.0`).
    pub renyi_weight: f64,
    /// Weight on `L_margin` (default `1.0`).
    pub margin_weight: f64,
}

impl Default for RenyiMarginConfig {
    fn default() -> Self {
        Self {
            top_k: 16,
            tau_margin: 1.0,
            eps: 1e-8,
            renyi_weight: 1.0,
            margin_weight: 1.0,
        }
    }
}

/// Loss breakdown and exact analytical gradient wrt student logits `z_hat`.
#[derive(Debug, Clone, PartialEq)]
pub struct RenyiMarginOutput {
    /// Top-`k` Rényi-2 divergence `log sum (p_v^2 / (q_v + eps))`.
    pub renyi2_loss: f64,
    /// Exponential margin preservation loss.
    pub margin_loss: f64,
    /// Combined scalar objective `renyi_weight * renyi2_loss + margin_weight * margin_loss`.
    pub total_loss: f64,
    /// Exact gradient `∂total_loss / ∂z_hat` (`[vocab]`).
    pub grad_z_hat: Vec<f64>,
}

/// Evaluate `L_{Rényi-2}(p || q) + L_margin(z, z_hat)` and its analytical gradient wrt `z_hat`.
///
/// # Errors
/// Returns [`RenyiMarginError::InvalidInput`] on empty/mismatched logits or invalid config params.
pub fn renyi2_margin_loss_and_grad(
    z_teacher: &[f64],
    z_student: &[f64],
    cfg: RenyiMarginConfig,
) -> Result<RenyiMarginOutput, RenyiMarginError> {
    let vocab = z_teacher.len();
    if vocab == 0 || z_student.len() != vocab {
        return Err(RenyiMarginError::InvalidInput(
            "teacher and student logits must be non-empty and equal length",
        ));
    }
    if cfg.top_k == 0
        || !cfg.tau_margin.is_finite()
        || cfg.tau_margin <= 0.0
        || !cfg.eps.is_finite()
        || cfg.eps <= 0.0
        || !cfg.renyi_weight.is_finite()
        || cfg.renyi_weight < 0.0
        || !cfg.margin_weight.is_finite()
        || cfg.margin_weight < 0.0
    {
        return Err(RenyiMarginError::InvalidInput("invalid RenyiMarginConfig"));
    }
    if z_teacher.iter().any(|v| !v.is_finite()) || z_student.iter().any(|v| !v.is_finite()) {
        return Err(RenyiMarginError::InvalidInput("non-finite logits"));
    }

    let p = softmax_f64(z_teacher);
    let q = softmax_f64(z_student);

    // Select top-k indices by teacher logits (deterministic tie-break by index).
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&a, &b| {
        z_teacher[b]
            .total_cmp(&z_teacher[a])
            .then_with(|| a.cmp(&b))
    });
    let k = cfg.top_k.min(vocab);
    let topk = &order[..k];
    let v1 = topk[0];

    // 1. Renyi-2 loss: log( sum_{v in topk} p_v^2 / (q_v + eps) )
    let mut terms = vec![0.0_f64; vocab];
    let mut s_renyi = 0.0_f64;
    for &v in topk {
        let denom = q[v] + cfg.eps;
        let term = (p[v] / denom) * p[v];
        terms[v] = term;
        s_renyi += term;
    }
    let renyi2_loss = s_renyi.max(1e-30).ln();

    // ∂L_renyi / ∂q_v = -(p_v^2 / (q_v + eps)^2) / s_renyi for v in topk, else 0.
    // Since q = softmax(z_hat), ∂L/∂z_hat_j = q_j * g_j - q_j * sum_i q_i g_i.
    // Computing `qg_v = q_v * g_v = -(term_v / s_renyi) * (q_v / (q_v + eps))` avoids
    // `(q_v + eps)^2` underflow and `0 * Inf = NaN` completely because both ratios lie in [0, 1].
    let mut qg = vec![0.0_f64; vocab];
    let s_denom = s_renyi.max(1e-30);
    for &v in topk {
        if q[v] == 0.0 || terms[v] == 0.0 {
            continue;
        }
        let denom = q[v] + cfg.eps;
        let weight_v = if s_denom.is_infinite() {
            if terms[v].is_infinite() { 1.0 } else { 0.0 }
        } else {
            terms[v] / s_denom
        };
        qg[v] = -weight_v * (q[v] / denom);
    }
    let mean_qg: f64 = qg.iter().sum();

    let mut grad_z_hat = vec![0.0_f64; vocab];
    for j in 0..vocab {
        let d_renyi = qg[j] - q[j] * mean_qg;
        if cfg.renyi_weight > 0.0 {
            grad_z_hat[j] += cfg.renyi_weight * d_renyi;
        }
    }

    // 2. Margin loss over topk \ {v1}
    let mut margin_loss = 0.0_f64;
    for &v in &topk[1..] {
        let m_true = z_teacher[v1] - z_teacher[v];
        let w_m = (-m_true / cfg.tau_margin).exp();
        if w_m == 0.0 || !m_true.is_finite() {
            continue;
        }
        let m_hat = z_student[v1] - z_student[v];
        let diff = m_hat - m_true;
        margin_loss += (w_m * diff) * diff;

        if cfg.margin_weight > 0.0 {
            let d_m = cfg.margin_weight * 2.0 * (w_m * diff);
            grad_z_hat[v1] += d_m;
            grad_z_hat[v] -= d_m;
        }
    }

    let total_loss = if cfg.renyi_weight == 0.0 {
        0.0
    } else {
        cfg.renyi_weight * renyi2_loss
    } + if cfg.margin_weight == 0.0 {
        0.0
    } else {
        cfg.margin_weight * margin_loss
    };
    Ok(RenyiMarginOutput {
        renyi2_loss,
        margin_loss,
        total_loss,
        grad_z_hat,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bregman_softmax::kl_divergence_f64;
    use crate::linalg::{SplitMix64, matvec_f64};

    #[test]
    fn renyi2_margin_loss_finite_grad_exact_and_fewer_argmax_flips() {
        let z_t = vec![5.2, 5.0, 4.1, 2.0, -1.0, 0.5, 3.8, 1.2];
        let z_s = vec![4.7, 4.9, 4.0, 2.3, -0.5, 0.7, 3.5, 1.0];
        let cfg = RenyiMarginConfig {
            top_k: 6,
            tau_margin: 1.0,
            eps: 1e-8,
            renyi_weight: 1.0,
            margin_weight: 1.0,
        };
        let out = renyi2_margin_loss_and_grad(&z_t, &z_s, cfg).unwrap();
        assert!(out.renyi2_loss.is_finite());
        assert!(out.margin_loss.is_finite());
        assert!(out.total_loss.is_finite());

        // Central finite-difference verification of ∂L / ∂z_hat.
        let h = 1e-6;
        for j in 0..z_s.len() {
            let mut zp = z_s.clone();
            let mut zm = z_s.clone();
            zp[j] += h;
            zm[j] -= h;
            let lp = renyi2_margin_loss_and_grad(&z_t, &zp, cfg)
                .unwrap()
                .total_loss;
            let lm = renyi2_margin_loss_and_grad(&z_t, &zm, cfg)
                .unwrap()
                .total_loss;
            let fd = (lp - lm) / (2.0 * h);
            let diff = (fd - out.grad_z_hat[j]).abs();
            assert!(
                diff < 1e-6,
                "grad mismatch at {j}: analytical={}, fd={fd}",
                out.grad_z_hat[j]
            );
        }

        // Compare top-1 argmax flip rate when optimizing a 1D scale α on quantized logits:
        // Teacher has tight top-1/top-2 gap on some tokens and big tail outlier logits.
        let mut rng = SplitMix64::new(0x23_0023);
        let vocab = 16;
        let dim = 8;
        let n_tok = 64;
        let w: Vec<f64> = (0..vocab * dim).map(|_| rng.next_normal_f64()).collect();
        let w_q: Vec<f64> = w
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                // Deliberately perturb low-logit tail rows vs top rows.
                let r = i / dim;
                let noise = if r < 2 { 0.08 } else { 0.65 } * rng.next_normal_f64();
                (v * 2.0 + noise).round() * 0.5
            })
            .collect();
        let xs: Vec<Vec<f64>> = (0..n_tok)
            .map(|_| (0..dim).map(|_| rng.next_normal_f64()).collect())
            .collect();

        let argmax = |v: &[f64]| -> usize {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        let mut best_alpha_mse = 1.0;
        let mut best_mse = f64::INFINITY;
        let mut best_alpha_rm = 1.0;
        let mut best_rm = f64::INFINITY;

        for step in 50..=150u32 {
            let alpha = f64::from(step) / 100.0;
            let mut mse_sum = 0.0_f64;
            let mut rm_sum = 0.0_f64;
            for x in &xs {
                let zt = matvec_f64(&w, x, vocab, dim);
                let zs: Vec<f64> = matvec_f64(&w_q, x, vocab, dim)
                    .into_iter()
                    .map(|v| v * alpha)
                    .collect();
                mse_sum += zt
                    .iter()
                    .zip(zs.iter())
                    .map(|(&a, &b)| (a - b).powi(2))
                    .sum::<f64>();
                rm_sum += renyi2_margin_loss_and_grad(&zt, &zs, cfg)
                    .unwrap()
                    .total_loss;
            }
            if mse_sum < best_mse {
                best_mse = mse_sum;
                best_alpha_mse = alpha;
            }
            if rm_sum < best_rm {
                best_rm = rm_sum;
                best_alpha_rm = alpha;
            }
        }

        let mut flips_mse = 0usize;
        let mut flips_rm = 0usize;
        let mut kl_sum_rm = 0.0_f64;
        for x in &xs {
            let zt = matvec_f64(&w, x, vocab, dim);
            let top_t = argmax(&zt);
            let z_mse: Vec<f64> = matvec_f64(&w_q, x, vocab, dim)
                .into_iter()
                .map(|v| v * best_alpha_mse)
                .collect();
            let z_rm: Vec<f64> = matvec_f64(&w_q, x, vocab, dim)
                .into_iter()
                .map(|v| v * best_alpha_rm)
                .collect();
            if argmax(&z_mse) != top_t {
                flips_mse += 1;
            }
            if argmax(&z_rm) != top_t {
                flips_rm += 1;
            }
            kl_sum_rm += kl_divergence_f64(&softmax_f64(&zt), &softmax_f64(&z_rm), 1e-12);
        }
        assert!(kl_sum_rm.is_finite());
        assert!(
            flips_rm <= flips_mse,
            "flips_rm={flips_rm} should be <= flips_mse={flips_mse}"
        );
        // Reject NaN/non-finite/negative config scalars.
        let mut bad = cfg;
        bad.eps = f64::NAN;
        assert!(renyi2_margin_loss_and_grad(&z_t, &z_s, bad).is_err());
        let mut bad_w = cfg;
        bad_w.renyi_weight = f64::INFINITY;
        assert!(renyi2_margin_loss_and_grad(&z_t, &z_s, bad_w).is_err());
        let mut bad_mw = cfg;
        bad_mw.margin_weight = -1.0;
        assert!(renyi2_margin_loss_and_grad(&z_t, &z_s, bad_mw).is_err());
    }

    #[test]
    fn regression_renyi_margin_underflow_and_overflow_finite_grads() {
        let cfg = RenyiMarginConfig {
            top_k: 2,
            tau_margin: 1.0,
            eps: 1e-165,
            renyi_weight: 1.0,
            margin_weight: 1.0,
        };
        let out1 = renyi2_margin_loss_and_grad(&[1.0, 0.0], &[0.0, 1000.0], cfg).unwrap();
        assert!(out1.renyi2_loss.is_finite());
        assert!(out1.margin_loss.is_finite());
        assert!(out1.total_loss.is_finite());
        assert!(
            out1.grad_z_hat.iter().all(|v| v.is_finite()),
            "grad={:?}",
            out1.grad_z_hat
        );

        let out2 = renyi2_margin_loss_and_grad(
            &[1e308, -1e308],
            &[0.0, 0.0],
            RenyiMarginConfig::default(),
        )
        .unwrap();
        assert!(out2.total_loss.is_finite() && out2.margin_loss == 0.0);
        assert!(
            out2.grad_z_hat.iter().all(|v| v.is_finite()),
            "grad={:?}",
            out2.grad_z_hat
        );
    }
}
