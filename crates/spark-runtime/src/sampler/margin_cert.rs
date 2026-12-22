// SPDX-License-Identifier: AGPL-3.0-only

//! Directed-rounding RMSNorm sphere-contraction bounds and per-token BF16-exactness certification.
//!
//! Provides sound IEEE-754 outward-rounded interval primitives ([`add_up`], [`sub_down`],
//! [`mul_up`], [`div_up`], [`sqrt_up`]), an analytical spectral-norm upper bound on the
//! RMSNorm Jacobian ([`rmsnorm_jacobian_upper`]), compositional residual-stream logit-error
//! propagation ([`propagate_logit_error_upper`]), and a per-token greedy argmax exactness
//! certifier ([`certify_greedy_argmax`]) with zero-allocation tracking ([`BatchMarginTracker`]).
//!
//! All certification paths are **fail-closed**: any `NaN`, `±Inf`, negative bound, inverted
//! interval, zero hidden dimension, or arithmetic overflow returns `None` or
//! [`MarginCertDecision::Uncertifiable`].

use serde::{Deserialize, Serialize};

use crate::autoematic::{AutoEmaticGateConfig, AutoEmaticPrecisionLevel, EntropyGateSignal};

/// Largest integer exactly representable in IEEE-754 `f64` (`2^53`).
const F64_EXACT_INT_MAX: u64 = 1u64 << 53;

// ── Exact outward-rounded IEEE-754 interval primitives ──────────────────────────
//
// Under IEEE-754 round-to-nearest-even (the standard Rust/hardware rounding mode),
// every elementary arithmetic operation (`+`, `-`, `*`, `/`, `sqrt`) is correctly
// rounded within 0.5 ULP of the exact real result. Stepping the finite rounded
// result by one representable value (`next_up` / `next_down`) therefore strictly
// encloses the true real value across normal, power-of-two boundary, and subnormal
// regimes. Non-finite inputs are propagated rather than pulled back into finite
// range (`(-inf).next_up() == -f64::MAX` is explicitly avoided).

/// Directed-rounding upper bound `>= a + b` over the reals.
///
/// Exact zero identities (`0.0 + x == x`) are preserved so zero-drift paths remain
/// exact. Non-finite inputs propagate IEEE-754 results without pulling `-inf` back
/// into finite range; finite negative overflow maps to `-f64::MAX`, which is a valid
/// finite upper bound on a true sum strictly below `-f64::MAX`.
#[inline]
#[must_use]
pub fn add_up(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    if a == 0.0 {
        return if b == 0.0 { 0.0 } else { b };
    }
    if b == 0.0 {
        return a;
    }
    let r = a + b;
    if r.is_finite() {
        r.next_up()
    } else if r == f64::NEG_INFINITY {
        -f64::MAX
    } else {
        r
    }
}

/// Directed-rounding lower bound `<= a + b` over the reals.
///
/// Exact zero identities are preserved. Finite positive overflow maps to `f64::MAX`,
/// which is a valid lower bound on a true sum strictly above `f64::MAX`.
#[inline]
#[must_use]
pub fn add_down(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    if a == 0.0 {
        return if b == 0.0 { 0.0 } else { b };
    }
    if b == 0.0 {
        return a;
    }
    let r = a + b;
    if r.is_finite() {
        r.next_down()
    } else if r == f64::INFINITY {
        f64::MAX
    } else {
        r
    }
}

/// Directed-rounding lower bound `<= a - b` over the reals.
///
/// Exact equality (`a == b => 0.0`) and zero identities are preserved. Non-finite
/// inputs propagate without pulling `+inf` back to `f64::MAX`; finite positive
/// overflow maps to `f64::MAX`.
#[inline]
#[must_use]
pub fn sub_down(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a - b;
    }
    if a == b {
        return 0.0;
    }
    if b == 0.0 {
        return a;
    }
    if a == 0.0 {
        return -b;
    }
    let r = a - b;
    if r.is_finite() {
        r.next_down()
    } else if r == f64::INFINITY {
        f64::MAX
    } else {
        r
    }
}

/// Directed-rounding upper bound `>= a * b` over the reals.
///
/// Exact zero products (`0.0 * x == 0.0` for finite operands) remain `0.0`.
/// Non-zero products that underflow to `±0.0` step to the smallest positive
/// subnormal (`f64::from_bits(1)`). Finite negative overflow maps to `-f64::MAX`.
#[inline]
#[must_use]
pub fn mul_up(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let r = a * b;
    if r.is_finite() {
        r.next_up()
    } else if r == f64::NEG_INFINITY {
        -f64::MAX
    } else {
        r
    }
}

/// Directed-rounding lower bound `<= a * b` over the reals.
///
/// Exact zero products remain `0.0`. Finite positive overflow maps to `f64::MAX`.
#[inline]
#[must_use]
pub fn mul_down(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let r = a * b;
    if r.is_finite() {
        r.next_down()
    } else if r == f64::INFINITY {
        f64::MAX
    } else {
        r
    }
}

/// Directed-rounding upper bound `>= a / b` over the reals.
///
/// Division by zero or non-finite inputs propagate standard IEEE-754 non-finite
/// values (`+inf`, `-inf`, `NaN`). Zero numerator with finite non-zero denominator
/// returns exact `0.0`.
#[inline]
#[must_use]
pub fn div_up(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || b == 0.0 {
        return a / b;
    }
    if a == 0.0 {
        return 0.0;
    }
    let r = a / b;
    if r.is_finite() {
        r.next_up()
    } else if r == f64::NEG_INFINITY {
        -f64::MAX
    } else {
        r
    }
}

/// Directed-rounding upper bound `>= sqrt(x)` over the reals.
///
/// Returns `0.0` for `±0.0`, `NaN` for negative or `NaN` inputs, and `+inf` for `+inf`.
#[inline]
#[must_use]
pub fn sqrt_up(x: f64) -> f64 {
    if !x.is_finite() || x < 0.0 {
        return x.sqrt();
    }
    if x == 0.0 {
        return 0.0;
    }
    let r = x.sqrt();
    if r.is_finite() { r.next_up() } else { r }
}

/// Directed-rounding lower bound `<= sqrt(x)` over the reals.
///
/// Returns `0.0` for `±0.0`, `NaN` for negative or `NaN` inputs, and `+inf` for `+inf`.
#[inline]
#[must_use]
pub fn sqrt_down(x: f64) -> f64 {
    if !x.is_finite() || x < 0.0 {
        return x.sqrt();
    }
    if x == 0.0 {
        return 0.0;
    }
    let r = x.sqrt();
    if r.is_finite() {
        r.next_down().max(0.0)
    } else {
        r
    }
}

/// Sound `(lower, upper)` `f64` enclosure of a `usize` integer (exact up to `2^53`).
#[inline]
fn usize_to_f64_bounds(n: usize) -> (f64, f64) {
    let f = n as f64;
    if (n as u64) <= F64_EXACT_INT_MAX {
        (f, f)
    } else {
        (f.next_down(), f.next_up())
    }
}

// ── Theorem 1: Analytical RMSNorm Sphere-Contraction Jacobian Bound ───────────

/// Directed-rounding upper bound on the spectral norm `||J_RMSNorm(x)||_2`.
///
/// For `RMSNorm(x) = w * x / sqrt(||x||_2^2 / d + eps)`, the Jacobian satisfies
/// `J_RMSNorm(x) = diag(w) * (I - x x^T / (||x||_2^2 + d * eps)) / sqrt(||x||_2^2 / d + eps)`.
/// Because `I - x x^T / (||x||_2^2 + d * eps)` is symmetric positive semidefinite with
/// eigenvalues in `[0, 1]`, its spectral norm is at most `1`, yielding:
///
/// ```text
/// ||J_RMSNorm(x)||_2 <= sqrt(d) * ||w||_inf / sqrt(||x||_2^2 + d * eps)
/// ```
///
/// Every intermediate operation is rounded outward (numerator upward, denominator downward)
/// so the returned value is provably `>= ||J_RMSNorm(x)||_2` for every `x` with
/// `||x||_2 >= x_norm_lower`.
///
/// Returns `None` (uncertifiable) if `hidden_dim == 0`, any input is non-finite or
/// negative, the denominator lower bound is non-positive, or the bound overflows `f64`.
#[must_use]
pub fn rmsnorm_jacobian_upper(
    hidden_dim: usize,
    x_norm_lower: f64,
    eps: f64,
    weight_inf_upper: f64,
) -> Option<f64> {
    if hidden_dim == 0
        || !x_norm_lower.is_finite()
        || x_norm_lower < 0.0
        || !eps.is_finite()
        || eps < 0.0
        || !weight_inf_upper.is_finite()
        || weight_inf_upper < 0.0
    {
        return None;
    }

    let (d_lo, d_hi) = usize_to_f64_bounds(hidden_dim);

    let sqrt_d_hi = sqrt_up(d_hi);
    let num_hi = mul_up(sqrt_d_hi, weight_inf_upper);
    if !num_hi.is_finite() || num_hi < 0.0 {
        return None;
    }

    let x_sq_lo = mul_down(x_norm_lower, x_norm_lower).max(0.0);
    let d_eps_lo = mul_down(d_lo, eps).max(0.0);
    let radicand_lo = add_down(x_sq_lo, d_eps_lo).max(0.0);
    // Soundness: sqrt(x^2 + d * eps) >= x for all x >= 0 and d * eps >= 0.
    // Taking `.max(x_norm_lower)` stays strictly <= the true denominator while
    // avoiding precision loss when `x_norm_lower^2` overflows or underflows.
    let denom_lo = sqrt_down(radicand_lo).max(x_norm_lower);
    if !denom_lo.is_finite() || denom_lo <= 0.0 {
        return None;
    }

    let bound = div_up(num_hi, denom_lo);
    (bound.is_finite() && bound >= 0.0).then_some(bound)
}

/// Directed-rounding upper bound on `||RMSNorm(x)||_2` for `||x||_2 <= x_norm_upper`.
///
/// Since `r / sqrt(r^2 + d * eps)` is monotonically increasing for `r >= 0` and
/// bounded above by `1`, `||RMSNorm(x)||_2 <= min(sqrt(d) * ||w||_inf, sqrt(d) * ||w||_inf * r / sqrt(r^2 + d * eps))`.
///
/// Returns `None` on invalid inputs or `0 / 0` (`x_norm_upper == 0.0` with `eps == 0.0`).
#[must_use]
pub fn rmsnorm_output_norm_upper(
    hidden_dim: usize,
    x_norm_upper: f64,
    eps: f64,
    weight_inf_upper: f64,
) -> Option<f64> {
    if hidden_dim == 0
        || !x_norm_upper.is_finite()
        || x_norm_upper < 0.0
        || !eps.is_finite()
        || eps < 0.0
        || !weight_inf_upper.is_finite()
        || weight_inf_upper < 0.0
    {
        return None;
    }

    let (d_lo, d_hi) = usize_to_f64_bounds(hidden_dim);
    let sphere_bound = mul_up(sqrt_up(d_hi), weight_inf_upper);
    if !sphere_bound.is_finite() || sphere_bound < 0.0 {
        return None;
    }

    if x_norm_upper == 0.0 {
        let d_eps_lo = mul_down(d_lo, eps);
        return (d_eps_lo.is_finite() && d_eps_lo > 0.0).then_some(0.0);
    }

    let x_sq_lo = mul_down(x_norm_upper, x_norm_upper).max(0.0);
    let d_eps_lo = mul_down(d_lo, eps).max(0.0);
    let radicand_lo = add_down(x_sq_lo, d_eps_lo).max(0.0);
    let denom_lo = sqrt_down(radicand_lo).max(x_norm_upper);
    if !denom_lo.is_finite() || denom_lo <= 0.0 {
        return None;
    }

    let num_hi = mul_up(sphere_bound, x_norm_upper);
    let ratio_bound = div_up(num_hi, denom_lo);
    if ratio_bound.is_finite() && ratio_bound >= 0.0 {
        Some(ratio_bound.min(sphere_bound))
    } else {
        // `num_hi` overflowed for huge `x_norm_upper`, where `r / sqrt(r^2 + d*eps) <= 1`
        // guarantees the sphere cap `sqrt(d) * ||w||_inf` still holds.
        Some(sphere_bound)
    }
}

// ── Theorem 2: Compositional Forward Logit-Error Envelope ─────────────────────

/// Per-layer certified weight-drift and activation-norm envelope for one Transformer block.
///
/// Models a Pre-Norm residual block with sequential attention and MLP sublayers:
/// `h_mid = h_in + F_attn(RMSNorm_1(h_in))`, `h_out = h_mid + F_mlp(RMSNorm_2(h_mid))`.
/// Because the sequential propagation bound dominates the parallel-residual bound, it is
/// sound for both sequential Pre-Norm and parallel-residual Transformer architectures.
///
/// `x_norm_lower` and `x_norm_upper` must bracket the observed quantized Euclidean norms
/// entering both sublayer RMSNorms (`min(||h_in||_2, ||h_mid||_2) >= x_norm_lower` and
/// `max(||h_in||_2, ||h_mid||_2) <= x_norm_upper`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerDriftEnvelope {
    /// Hidden dimension `d` of the residual stream.
    pub hidden_dim: usize,
    /// Certified operator-norm weight drift upper bound `||F_attn_quant - F_attn_bf16||_op`.
    pub attn_drift_upper: f64,
    /// Certified operator-norm weight drift upper bound `||F_mlp_quant - F_mlp_bf16||_op`.
    pub mlp_drift_upper: f64,
    /// Certified Lipschitz / operator-norm upper bound of the BF16 attention map on normalized inputs.
    pub attn_op_norm_upper: f64,
    /// Certified Lipschitz / operator-norm upper bound of the BF16 MLP map on normalized inputs.
    pub mlp_op_norm_upper: f64,
    /// Upper bound on `||w||_inf` across the block's RMSNorm scale weights.
    pub rmsnorm_weight_inf_upper: f64,
    /// RMSNorm stability constant `eps` (`>= 0.0`).
    pub eps: f64,
    /// Lower bound on the observed quantized residual-stream norm `||x||_2` in this layer.
    pub x_norm_lower: f64,
    /// Upper bound on the observed quantized residual-stream norm `||x||_2` in this layer.
    pub x_norm_upper: f64,
}

impl LayerDriftEnvelope {
    fn is_valid(&self) -> bool {
        self.hidden_dim > 0
            && self.attn_drift_upper.is_finite()
            && self.attn_drift_upper >= 0.0
            && self.mlp_drift_upper.is_finite()
            && self.mlp_drift_upper >= 0.0
            && self.attn_op_norm_upper.is_finite()
            && self.attn_op_norm_upper >= 0.0
            && self.mlp_op_norm_upper.is_finite()
            && self.mlp_op_norm_upper >= 0.0
            && self.rmsnorm_weight_inf_upper.is_finite()
            && self.rmsnorm_weight_inf_upper >= 0.0
            && self.eps.is_finite()
            && self.eps >= 0.0
            && self.x_norm_lower.is_finite()
            && self.x_norm_lower >= 0.0
            && self.x_norm_upper.is_finite()
            && self.x_norm_upper >= self.x_norm_lower
    }
}

/// Optional final RMSNorm envelope applied between the last residual layer and the LM head.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FinalNormEnvelope {
    /// Hidden dimension `d` of the final residual stream.
    pub hidden_dim: usize,
    /// Upper bound on `||w_final||_inf` of the final RMSNorm weights.
    pub weight_inf_upper: f64,
    /// Final RMSNorm stability constant `eps` (`>= 0.0`).
    pub eps: f64,
    /// Lower bound on the observed final residual norm `||h_L||_2`.
    pub x_norm_lower: f64,
    /// Upper bound on the observed final residual norm `||h_L||_2`.
    pub x_norm_upper: f64,
}

impl FinalNormEnvelope {
    fn is_valid(&self) -> bool {
        self.hidden_dim > 0
            && self.weight_inf_upper.is_finite()
            && self.weight_inf_upper >= 0.0
            && self.eps.is_finite()
            && self.eps >= 0.0
            && self.x_norm_lower.is_finite()
            && self.x_norm_lower >= 0.0
            && self.x_norm_upper.is_finite()
            && self.x_norm_upper >= self.x_norm_lower
    }
}

/// Certified LM-head projection drift, operator norm, and Higham ULP rounding envelope.
///
/// Both `lm_head_drift_upper` and `lm_head_op_norm_upper` may be either the tighter
/// induced `2 -> inf` norm (`max_i ||W_{i,:}||_2`) or the full spectral norm `||W||_2`,
/// since `||W||_{2 -> inf} <= ||W||_2`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LmHeadDriftEnvelope {
    /// Certified `2 -> inf` (or spectral) weight-drift upper bound `||W_head_quant - W_head_bf16||`.
    pub lm_head_drift_upper: f64,
    /// Certified `2 -> inf` (or spectral) operator-norm upper bound `||W_head_bf16||`.
    pub lm_head_op_norm_upper: f64,
    /// Directed-rounding Higham ULP accumulation margin for the LM-head projection.
    pub higham_ulp_margin: f64,
    /// Upper bound on the observed LM-head input norm `||u||_2` (used when `final_norm` is `None`).
    pub input_norm_upper: f64,
    /// Optional final RMSNorm between the last Transformer block and the LM head.
    pub final_norm: Option<FinalNormEnvelope>,
}

impl LmHeadDriftEnvelope {
    fn is_valid(&self) -> bool {
        self.lm_head_drift_upper.is_finite()
            && self.lm_head_drift_upper >= 0.0
            && self.lm_head_op_norm_upper.is_finite()
            && self.lm_head_op_norm_upper >= 0.0
            && self.higham_ulp_margin.is_finite()
            && self.higham_ulp_margin >= 0.0
            && self.input_norm_upper.is_finite()
            && self.input_norm_upper >= 0.0
            && self.final_norm.is_none_or(|n| n.is_valid())
    }
}

/// Propagate a residual-stream Euclidean error upper bound across one [`LayerDriftEnvelope`].
///
/// Uses the Mean Value Theorem on the segment between `h_quant` and `h_bf16`: every point on
/// the segment has Euclidean norm at least `max(0, x_norm_lower - delta)` by the reverse
/// triangle inequality, ensuring the RMSNorm Jacobian bound is valid everywhere along the path.
///
/// Returns `None` on invalid inputs or if the propagated bound overflows `f64`.
#[must_use]
pub fn propagate_layer_error_upper(delta_in_upper: f64, layer: &LayerDriftEnvelope) -> Option<f64> {
    if !delta_in_upper.is_finite() || delta_in_upper < 0.0 || !layer.is_valid() {
        return None;
    }

    let u_norm_upper = rmsnorm_output_norm_upper(
        layer.hidden_dim,
        layer.x_norm_upper,
        layer.eps,
        layer.rmsnorm_weight_inf_upper,
    )?;

    // Attention sublayer: h_mid = h_in + F_attn(RMSNorm_1(h_in))
    let attn_seg_norm_lower = sub_down(layer.x_norm_lower, delta_in_upper).max(0.0);
    let attn_rms_jac = rmsnorm_jacobian_upper(
        layer.hidden_dim,
        attn_seg_norm_lower,
        layer.eps,
        layer.rmsnorm_weight_inf_upper,
    )?;
    let attn_lip = mul_up(layer.attn_op_norm_upper, attn_rms_jac);
    let attn_prop = mul_up(attn_lip, delta_in_upper);
    let attn_drift = mul_up(layer.attn_drift_upper, u_norm_upper);
    let delta_mid = add_up(delta_in_upper, add_up(attn_prop, attn_drift));
    if !delta_mid.is_finite() || delta_mid < 0.0 {
        return None;
    }

    // MLP sublayer: h_out = h_mid + F_mlp(RMSNorm_2(h_mid))
    let mlp_seg_norm_lower = sub_down(layer.x_norm_lower, delta_mid).max(0.0);
    let mlp_rms_jac = rmsnorm_jacobian_upper(
        layer.hidden_dim,
        mlp_seg_norm_lower,
        layer.eps,
        layer.rmsnorm_weight_inf_upper,
    )?;
    let mlp_lip = mul_up(layer.mlp_op_norm_upper, mlp_rms_jac);
    let mlp_prop = mul_up(mlp_lip, delta_mid);
    let mlp_drift = mul_up(layer.mlp_drift_upper, u_norm_upper);
    let delta_next = add_up(delta_mid, add_up(mlp_prop, mlp_drift));
    (delta_next.is_finite() && delta_next >= 0.0).then_some(delta_next)
}

/// Propagate a residual-stream Euclidean error upper bound across all Transformer layers.
///
/// Starting from `initial_delta_upper` (`>= ||h_0_quant - h_0_bf16||_2`), applies
/// [`propagate_layer_error_upper`] sequentially for every layer in `layers`.
///
/// Returns `None` if `initial_delta_upper` or any layer is invalid, or if the bound overflows.
#[must_use]
pub fn propagate_residual_error_upper(
    initial_delta_upper: f64,
    layers: &[LayerDriftEnvelope],
) -> Option<f64> {
    if !initial_delta_upper.is_finite() || initial_delta_upper < 0.0 {
        return None;
    }
    let mut delta = if initial_delta_upper == 0.0 {
        0.0
    } else {
        initial_delta_upper
    };
    for layer in layers {
        delta = propagate_layer_error_upper(delta, layer)?;
    }
    Some(delta)
}

/// Propagate per-layer certified drift bounds to a sound logit `l_inf` error upper bound `B_t`.
///
/// Guarantees `B_t >= ||z_quant - z_bf16||_inf` under directed outward IEEE-754 rounding:
///
/// 1. Propagates residual error `delta_0 -> delta_L` through every layer in `layers`.
/// 2. Applies optional `lm_head.final_norm` RMSNorm contraction to obtain `(delta_final, u_norm_upper)`.
/// 3. Bounds `||z_quant - z_bf16||_inf <= lm_head_drift_upper * u_norm_upper + lm_head_op_norm_upper * delta_final + higham_ulp_margin`.
///
/// Returns `None` (uncertifiable) on any invalid/non-finite/negative parameter or overflow.
#[must_use]
pub fn propagate_logit_error_upper(
    initial_delta_upper: f64,
    layers: &[LayerDriftEnvelope],
    lm_head: &LmHeadDriftEnvelope,
) -> Option<f64> {
    if !lm_head.is_valid() {
        return None;
    }

    let delta_final_residual = propagate_residual_error_upper(initial_delta_upper, layers)?;

    let (delta_head_in, u_norm_upper) = match lm_head.final_norm {
        Some(norm) => {
            let seg_norm_lower = sub_down(norm.x_norm_lower, delta_final_residual).max(0.0);
            let final_jac = rmsnorm_jacobian_upper(
                norm.hidden_dim,
                seg_norm_lower,
                norm.eps,
                norm.weight_inf_upper,
            )?;
            let delta_post_norm = mul_up(final_jac, delta_final_residual);
            if !delta_post_norm.is_finite() || delta_post_norm < 0.0 {
                return None;
            }
            let u_hi = rmsnorm_output_norm_upper(
                norm.hidden_dim,
                norm.x_norm_upper,
                norm.eps,
                norm.weight_inf_upper,
            )?;
            (delta_post_norm, u_hi)
        }
        None => (delta_final_residual, lm_head.input_norm_upper),
    };

    let drift_term = mul_up(lm_head.lm_head_drift_upper, u_norm_upper);
    let prop_term = mul_up(lm_head.lm_head_op_norm_upper, delta_head_in);
    let total_upper = add_up(add_up(drift_term, prop_term), lm_head.higham_ulp_margin);

    (total_upper.is_finite() && total_upper >= 0.0).then_some(total_upper)
}

// ── Theorem 3: Per-Token Greedy Argmax Exactness Certificate ──────────────────

/// Per-token greedy argmax BF16-exactness certification outcome.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MarginCertDecision {
    /// Greedy argmax `token_id` is mathematically guaranteed to match exact BF16.
    ///
    /// Holds strictly when `margin_lower > 2 * error_radius_upper`, proving
    /// `z_bf16[top1] - z_bf16[j] >= (z_quant[top1] - z_quant[j]) - 2 * B_t > 0`
    /// for every `j != token_id`.
    CertifiedBf16Exact {
        /// Certified argmax token ID.
        token_id: u32,
        /// Directed-rounding lower bound on `top1_logit - top2_logit`.
        margin_lower: f64,
        /// Certified logit `l_inf` error radius upper bound `B_t`.
        error_radius_upper: f64,
        /// Directed-rounding lower bound on `margin_lower - 2 * B_t` (`>= 0.0`).
        safety_slack: f64,
    },
    /// Finite logits and error bound failed the strict `margin_lower > 2 * B_t` test.
    ///
    /// Signals Certified Selective-Precision Decoding / AutoEMatic to escalate precision.
    NeedsRefinement {
        /// Provisional quantized argmax token ID.
        token_id: u32,
        /// Directed-rounding lower bound on `top1_logit - top2_logit`.
        margin_lower: f64,
        /// Certified logit `l_inf` error radius upper bound `B_t`.
        error_radius_upper: f64,
    },
    /// Certification could not be evaluated (`NaN`, `±Inf`, negative radius, or `top1 < top2`).
    Uncertifiable,
}

impl MarginCertDecision {
    /// Returns `true` iff this decision mathematically certifies BF16 greedy exactness.
    #[inline]
    #[must_use]
    pub const fn is_certified_exact(self) -> bool {
        matches!(self, Self::CertifiedBf16Exact { .. })
    }

    /// Returns `true` iff precision escalation is required (fail-closed on [`Self::Uncertifiable`]).
    #[inline]
    #[must_use]
    pub const fn needs_precision_escalation(self) -> bool {
        !self.is_certified_exact()
    }

    /// Strict certified selective-precision choice: keep `Nvfp4` iff BF16-exact, else `AutoFp6`.
    #[inline]
    #[must_use]
    pub const fn certified_precision(self) -> AutoEmaticPrecisionLevel {
        match self {
            Self::CertifiedBf16Exact { .. } => AutoEmaticPrecisionLevel::Nvfp4,
            Self::NeedsRefinement { .. } | Self::Uncertifiable => AutoEmaticPrecisionLevel::AutoFp6,
        }
    }

    /// Combine margin certification with an [`EntropyGateSignal`] and [`AutoEmaticGateConfig`].
    ///
    /// - [`Self::CertifiedBf16Exact`] stays at `Nvfp4` (provably BF16-exact; no escalation needed).
    /// - [`Self::NeedsRefinement`] defers to `gate.evaluate(signal)`.
    /// - [`Self::Uncertifiable`] fails closed to `AutoFp6`.
    #[inline]
    #[must_use]
    pub fn resolve_precision_with_entropy_gate(
        self,
        signal: EntropyGateSignal,
        gate: AutoEmaticGateConfig,
    ) -> AutoEmaticPrecisionLevel {
        match self {
            Self::CertifiedBf16Exact { .. } => AutoEmaticPrecisionLevel::Nvfp4,
            Self::NeedsRefinement { .. } => gate.evaluate(signal),
            Self::Uncertifiable => AutoEmaticPrecisionLevel::AutoFp6,
        }
    }

    /// Project this margin certification decision into an [`EntropyGateSignal`] POD.
    ///
    /// Allows existing AutoEMatic layer trackers and speculative verifiers to consume
    /// certified margin decisions without allocation. Certified tokens emit zero entropy
    /// and a conservative two-class worst-case probability margin `tanh(safety_slack / 2)`;
    /// uncertified or uncertifiable tokens emit maximal entropy (`1.0`) and zero margin.
    #[must_use]
    pub fn to_entropy_gate_signal(self, layer_rel_delta: Option<f32>) -> EntropyGateSignal {
        match self {
            Self::CertifiedBf16Exact { safety_slack, .. } => {
                let worst_case_prob_margin = (safety_slack * 0.5).tanh().clamp(0.0, 1.0) as f32;
                EntropyGateSignal {
                    topk_entropy: 0.0,
                    top1_margin: worst_case_prob_margin,
                    layer_rel_delta,
                }
            }
            Self::NeedsRefinement { .. } | Self::Uncertifiable => EntropyGateSignal {
                topk_entropy: 1.0,
                top1_margin: 0.0,
                layer_rel_delta,
            },
        }
    }
}

/// Certify whether the quantized greedy argmax `top1_id` is provably identical to exact BF16.
///
/// Computes a sound lower bound `margin_lower <= top1_logit - top2_logit` and a sound upper
/// bound `two_b_upper >= 2 * logit_error_upper_b`. Returns
/// [`MarginCertDecision::CertifiedBf16Exact`] iff all inputs are finite,
/// `logit_error_upper_b >= 0.0`, `top1_logit >= top2_logit`, and
/// `margin_lower > two_b_upper`.
///
/// Fails closed to [`MarginCertDecision::Uncertifiable`] on `NaN`, `±Inf`, negative error
/// radius, or inverted `top1_logit < top2_logit`.
#[must_use]
pub fn certify_greedy_argmax(
    top1_id: u32,
    top1_logit: f32,
    top2_logit: f32,
    logit_error_upper_b: f64,
) -> MarginCertDecision {
    if !top1_logit.is_finite()
        || !top2_logit.is_finite()
        || !logit_error_upper_b.is_finite()
        || logit_error_upper_b < 0.0
        || top1_logit < top2_logit
    {
        return MarginCertDecision::Uncertifiable;
    }

    let error_radius_upper = if logit_error_upper_b == 0.0 {
        0.0
    } else {
        logit_error_upper_b
    };

    // `f64::from(f32)` is lossless for all finite `f32` values.
    let margin_lower = sub_down(f64::from(top1_logit), f64::from(top2_logit));
    let two_b_upper = mul_up(2.0, error_radius_upper);

    if !margin_lower.is_finite() || margin_lower < 0.0 {
        return MarginCertDecision::Uncertifiable;
    }

    if two_b_upper.is_finite() && margin_lower > two_b_upper {
        let safety_slack = sub_down(margin_lower, two_b_upper).max(0.0);
        MarginCertDecision::CertifiedBf16Exact {
            token_id: top1_id,
            margin_lower,
            error_radius_upper,
            safety_slack,
        }
    } else {
        MarginCertDecision::NeedsRefinement {
            token_id: top1_id,
            margin_lower,
            error_radius_upper,
        }
    }
}

/// Extract `(top1_id, top1_logit, top2_logit)` from a full vocabulary logit slice.
///
/// Uses first-index-wins tie-breaking (matching [`crate::sampler::argmax_first_wins_f32`]).
/// Returns `None` if fewer than 2 logits are present or any element is `NaN` or `+Inf`
/// (grammar-masked `-Inf` entries are skipped unless fewer than two finite logits remain).
#[must_use]
pub fn top2_finite_logits(logits: &[f32]) -> Option<(u32, f32, f32)> {
    if logits.len() < 2 {
        return None;
    }
    let mut top1: Option<(u32, f32)> = None;
    let mut top2: Option<f32> = None;

    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() || val == f32::INFINITY {
            return None;
        }
        if val == f32::NEG_INFINITY {
            continue;
        }
        let token_id = u32::try_from(idx).ok()?;
        match top1 {
            None => top1 = Some((token_id, val)),
            Some((_, best)) if val > best => {
                top2 = Some(best);
                top1 = Some((token_id, val));
            }
            Some(_) => {
                if top2.is_none_or(|second| val > second) {
                    top2 = Some(val);
                }
            }
        }
    }

    let (top1_id, top1_val) = top1?;
    let top2_val = top2?;
    Some((top1_id, top1_val, top2_val))
}

/// Zero-allocation running accumulator of per-token margin certification statistics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchMarginTracker {
    /// Total tokens evaluated.
    pub total_tokens: u64,
    /// Tokens mathematically certified BF16-exact.
    pub certified_exact_tokens: u64,
    /// Tokens with finite margin `<= 2 * B_t` requiring precision refinement.
    pub needs_refinement_tokens: u64,
    /// Tokens that could not be certified (`NaN`/`±Inf`/negative bound/inverted logits).
    pub uncertifiable_tokens: u64,
    /// Largest certified `error_radius_upper` observed across finite decisions (`0.0` initially).
    pub max_error_radius_upper: f64,
    /// Tightest `safety_slack` observed across certified-exact tokens (`None` until first certified token).
    pub min_certified_slack: Option<f64>,
}

impl Default for BatchMarginTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchMarginTracker {
    /// Create an empty tracker with all counts zeroed.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total_tokens: 0,
            certified_exact_tokens: 0,
            needs_refinement_tokens: 0,
            uncertifiable_tokens: 0,
            max_error_radius_upper: 0.0,
            min_certified_slack: None,
        }
    }

    /// Record one [`MarginCertDecision`] while preserving count conservation.
    pub fn record(&mut self, decision: MarginCertDecision) {
        let Some(next_total) = self.total_tokens.checked_add(1) else {
            return;
        };
        self.total_tokens = next_total;

        match decision {
            MarginCertDecision::CertifiedBf16Exact {
                error_radius_upper,
                safety_slack,
                ..
            } => {
                self.certified_exact_tokens += 1;
                if error_radius_upper.is_finite()
                    && error_radius_upper > self.max_error_radius_upper
                {
                    self.max_error_radius_upper = error_radius_upper;
                }
                if safety_slack.is_finite() {
                    self.min_certified_slack = Some(match self.min_certified_slack {
                        Some(prev) => prev.min(safety_slack),
                        None => safety_slack,
                    });
                }
            }
            MarginCertDecision::NeedsRefinement {
                error_radius_upper, ..
            } => {
                self.needs_refinement_tokens += 1;
                if error_radius_upper.is_finite()
                    && error_radius_upper > self.max_error_radius_upper
                {
                    self.max_error_radius_upper = error_radius_upper;
                }
            }
            MarginCertDecision::Uncertifiable => {
                self.uncertifiable_tokens += 1;
            }
        }
    }

    /// Record `decision` and resolve the AutoEMatic precision level using `signal` and `gate`.
    #[must_use]
    pub fn record_with_entropy_gate(
        &mut self,
        decision: MarginCertDecision,
        signal: EntropyGateSignal,
        gate: AutoEmaticGateConfig,
    ) -> AutoEmaticPrecisionLevel {
        self.record(decision);
        decision.resolve_precision_with_entropy_gate(signal, gate)
    }

    /// Fraction of evaluated tokens certified BF16-exact in `[0.0, 1.0]` (`0.0` when empty).
    #[inline]
    #[must_use]
    pub fn certified_ratio(&self) -> f64 {
        if self.total_tokens == 0 {
            0.0
        } else {
            self.certified_exact_tokens as f64 / self.total_tokens as f64
        }
    }

    /// Returns `true` iff at least one token was evaluated and every token was certified exact.
    #[inline]
    #[must_use]
    pub const fn all_certified(&self) -> bool {
        self.total_tokens > 0 && self.certified_exact_tokens == self.total_tokens
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LayerDriftEnvelope>();
    assert_send_sync::<FinalNormEnvelope>();
    assert_send_sync::<LmHeadDriftEnvelope>();
    assert_send_sync::<MarginCertDecision>();
    assert_send_sync::<BatchMarginTracker>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::argmax_first_wins_f32;

    /// Deterministic SplitMix64 PRNG for reproducible adversarial stress tests.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in `[-1.0, 1.0]`.
        fn next_signed(&mut self) -> f64 {
            let bits = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            bits * 2.0 - 1.0
        }
    }

    fn rmsnorm_exact(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
        let d = x.len() as f64;
        let sq_sum: f64 = x.iter().map(|v| v * v).sum();
        let inv_rms = 1.0 / (sq_sum / d + eps).sqrt();
        x.iter()
            .zip(w.iter())
            .map(|(&xi, &wi)| wi * xi * inv_rms)
            .collect()
    }

    fn l2_norm(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    fn matvec(mat: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        mat.iter()
            .map(|row| row.iter().zip(x.iter()).map(|(a, b)| a * b).sum())
            .collect()
    }

    fn frobenius_norm(mat: &[Vec<f64>]) -> f64 {
        mat.iter()
            .flat_map(|row| row.iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn directed_rounding_encloses_exact_values_and_preserves_zero() {
        // Exact zeros
        assert_eq!(add_up(0.0, 0.0), 0.0);
        assert_eq!(add_up(0.0, 3.5), 3.5);
        assert_eq!(add_up(3.5, 0.0), 3.5);
        assert_eq!(sub_down(4.25, 4.25), 0.0);
        assert_eq!(mul_up(2.0, 0.0), 0.0);
        assert_eq!(mul_up(0.0, 7.0), 0.0);
        assert_eq!(div_up(0.0, 5.0), 0.0);
        assert_eq!(sqrt_up(0.0), 0.0);
        assert_eq!(sqrt_down(0.0), 0.0);

        // Outward rounding encloses non-exact binary fractions (1/3, 0.1 + 0.2, sqrt(2))
        let one_third_up = div_up(1.0, 3.0);
        assert!(one_third_up > 1.0 / 3.0);
        assert!(mul_up(3.0, one_third_up) > 1.0);

        let sum_up = add_up(1.0, 1e-16);
        assert!(sum_up > 1.0);
        assert!(sub_down(1.0, 1e-16) < 1.0);

        let sqrt2_up = sqrt_up(2.0);
        let sqrt2_down = sqrt_down(2.0);
        assert!(sqrt2_down * sqrt2_down < 2.0);
        assert!(sqrt2_up * sqrt2_up > 2.0);

        // Overflow & non-finite safety: never pull -inf/+inf back into finite range!
        assert_eq!(add_up(f64::NEG_INFINITY, 1.0), f64::NEG_INFINITY);
        assert_eq!(sub_down(f64::INFINITY, 1.0), f64::INFINITY);
        assert!(add_up(f64::NAN, 1.0).is_nan());
        assert!(sub_down(1.0, f64::NAN).is_nan());
        assert!(mul_up(f64::NAN, 2.0).is_nan());
        assert!(div_up(1.0, 0.0).is_infinite());
        assert!(div_up(0.0, 0.0).is_nan());
        assert!(sqrt_up(-1.0).is_nan());
        assert!(sqrt_down(-1.0).is_nan());

        // Finite overflow stays sound
        assert_eq!(add_up(f64::MAX, f64::MAX), f64::INFINITY);
        assert_eq!(add_up(-f64::MAX, -f64::MAX), -f64::MAX);
        assert_eq!(sub_down(f64::MAX, -f64::MAX), f64::MAX);
        assert_eq!(sub_down(-f64::MAX, f64::MAX), f64::NEG_INFINITY);

        // Non-zero subnormal underflow steps strictly upward
        let tiny = f64::MIN_POSITIVE * 1e-10;
        assert!(mul_up(tiny, tiny) > 0.0);
    }

    #[test]
    fn rmsnorm_jacobian_upper_rejects_invalid_and_bounds_empirical_lipschitz() {
        // Invalid inputs fail closed
        assert_eq!(rmsnorm_jacobian_upper(0, 1.0, 1e-6, 1.0), None);
        assert_eq!(rmsnorm_jacobian_upper(64, -0.1, 1e-6, 1.0), None);
        assert_eq!(rmsnorm_jacobian_upper(64, f64::NAN, 1e-6, 1.0), None);
        assert_eq!(rmsnorm_jacobian_upper(64, f64::INFINITY, 1e-6, 1.0), None);
        assert_eq!(rmsnorm_jacobian_upper(64, 1.0, -1e-6, 1.0), None);
        assert_eq!(rmsnorm_jacobian_upper(64, 1.0, f64::NAN, 1.0), None);
        assert_eq!(rmsnorm_jacobian_upper(64, 1.0, 1e-6, -0.5), None);
        assert_eq!(rmsnorm_jacobian_upper(64, 1.0, 1e-6, f64::INFINITY), None);
        assert_eq!(rmsnorm_jacobian_upper(64, 0.0, 0.0, 1.0), None);

        // Zero weight gives exact 0.0 when denominator is strictly positive
        assert_eq!(rmsnorm_jacobian_upper(64, 0.0, 1e-6, 0.0), Some(0.0));

        // Zero norm lower bound still produces finite global bound ||w||_inf / sqrt(eps)
        let global_bound = rmsnorm_jacobian_upper(128, 0.0, 1e-6, 2.0)
            .expect("global RMSNorm Jacobian bound must be finite for eps > 0");
        assert!(global_bound >= 2.0 / 1e-3);

        // Empirical Jacobian & secant verification across random vectors and weights
        let mut rng = SplitMix64(0x5eed_cafe_1234_5678);
        let d = 32;
        let eps = 1e-5;
        for _ in 0..200 {
            let x: Vec<f64> = (0..d).map(|_| rng.next_signed() * 3.0).collect();
            let dx: Vec<f64> = (0..d).map(|_| rng.next_signed() * 0.05).collect();
            let y: Vec<f64> = x.iter().zip(dx.iter()).map(|(a, b)| a + b).collect();
            let w: Vec<f64> = (0..d).map(|_| rng.next_signed() * 2.5).collect();
            let w_inf = w.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

            let dx_norm = l2_norm(&dx);
            if dx_norm == 0.0 {
                continue;
            }
            // Lower bound on ||(1-t)x + t*y||_2 for t in [0, 1] via reverse triangle inequality
            let seg_norm_lower = (l2_norm(&x) - dx_norm).max(0.0);
            let lip_upper = rmsnorm_jacobian_upper(d, seg_norm_lower, eps, w_inf)
                .expect("finite valid RMSNorm inputs must yield a bound");

            let out_x = rmsnorm_exact(&x, &w, eps);
            let out_y = rmsnorm_exact(&y, &w, eps);
            let observed_ratio = l2_diff(&out_x, &out_y) / dx_norm;

            assert!(
                observed_ratio <= lip_upper,
                "RMSNorm secant ratio {observed_ratio} exceeded bound {lip_upper}"
            );
        }
    }

    #[test]
    fn compositional_forward_envelope_bounds_multilayer_perturbed_transformer() {
        let mut rng = SplitMix64(0xdead_beef_0001_0002);
        let d = 12usize;
        let vocab = 24usize;
        let num_layers = 4usize;
        let eps = 1e-5;

        for trial in 0..50 {
            // Build BF16 reference weights and quantized perturbed weights
            let mut attn_bf16 = Vec::with_capacity(num_layers);
            let mut attn_quant = Vec::with_capacity(num_layers);
            let mut mlp_bf16 = Vec::with_capacity(num_layers);
            let mut mlp_quant = Vec::with_capacity(num_layers);
            let mut w_rms1 = Vec::with_capacity(num_layers);
            let mut w_rms2 = Vec::with_capacity(num_layers);

            for _ in 0..num_layers {
                let a: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 0.05).collect())
                    .collect();
                let da: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 1e-4).collect())
                    .collect();
                let aq: Vec<Vec<f64>> = a
                    .iter()
                    .zip(da.iter())
                    .map(|(r, dr)| r.iter().zip(dr.iter()).map(|(x, y)| x + y).collect())
                    .collect();

                let m: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 0.05).collect())
                    .collect();
                let dm: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 1e-4).collect())
                    .collect();
                let mq: Vec<Vec<f64>> = m
                    .iter()
                    .zip(dm.iter())
                    .map(|(r, dr)| r.iter().zip(dr.iter()).map(|(x, y)| x + y).collect())
                    .collect();

                let wr1: Vec<f64> = (0..d)
                    .map(|_| 0.8 + 0.4 * rng.next_signed().abs())
                    .collect();
                let wr2: Vec<f64> = (0..d)
                    .map(|_| 0.8 + 0.4 * rng.next_signed().abs())
                    .collect();

                attn_bf16.push(a);
                attn_quant.push(aq);
                mlp_bf16.push(m);
                mlp_quant.push(mq);
                w_rms1.push(wr1);
                w_rms2.push(wr2);
            }

            let w_final: Vec<f64> = (0..d)
                .map(|_| 1.0 + 0.2 * rng.next_signed().abs())
                .collect();
            let head_bf16: Vec<Vec<f64>> = (0..vocab)
                .map(|_| (0..d).map(|_| rng.next_signed() * 0.3).collect())
                .collect();
            let head_delta: Vec<Vec<f64>> = (0..vocab)
                .map(|_| (0..d).map(|_| rng.next_signed() * 1e-4).collect())
                .collect();
            let head_quant: Vec<Vec<f64>> = head_bf16
                .iter()
                .zip(head_delta.iter())
                .map(|(r, dr)| r.iter().zip(dr.iter()).map(|(x, y)| x + y).collect())
                .collect();

            // Input hidden state with small initial perturbation
            let h0_bf16: Vec<f64> = (0..d).map(|_| rng.next_signed() * 2.0 + 0.5).collect();
            let h0_err: Vec<f64> = (0..d).map(|_| rng.next_signed() * 1e-4).collect();
            let h0_quant: Vec<f64> = h0_bf16
                .iter()
                .zip(h0_err.iter())
                .map(|(a, b)| a + b)
                .collect();
            let initial_delta_upper = l2_diff(&h0_quant, &h0_bf16).next_up();

            // Run both networks forward and record envelopes
            let mut h_bf16 = h0_bf16;
            let mut h_quant = h0_quant;
            let mut envelopes = Vec::with_capacity(num_layers);
            let mut running_delta = initial_delta_upper;

            for l in 0..num_layers {
                let norm_in_q = l2_norm(&h_quant);
                let u1_b = rmsnorm_exact(&h_bf16, &w_rms1[l], eps);
                let u1_q = rmsnorm_exact(&h_quant, &w_rms1[l], eps);
                let attn_b = matvec(&attn_bf16[l], &u1_b);
                let attn_q = matvec(&attn_quant[l], &u1_q);
                for i in 0..d {
                    h_bf16[i] += attn_b[i];
                    h_quant[i] += attn_q[i];
                }
                let norm_mid_q = l2_norm(&h_quant);

                let u2_b = rmsnorm_exact(&h_bf16, &w_rms2[l], eps);
                let u2_q = rmsnorm_exact(&h_quant, &w_rms2[l], eps);
                let mlp_b = matvec(&mlp_bf16[l], &u2_b);
                let mlp_q = matvec(&mlp_quant[l], &u2_q);
                for i in 0..d {
                    h_bf16[i] += mlp_b[i];
                    h_quant[i] += mlp_q[i];
                }

                // Frobenius norm upper-bounds spectral norm: ||M||_2 <= ||M||_F
                let da_mat: Vec<Vec<f64>> = attn_quant[l]
                    .iter()
                    .zip(attn_bf16[l].iter())
                    .map(|(rq, rb)| rq.iter().zip(rb.iter()).map(|(x, y)| x - y).collect())
                    .collect();
                let dm_mat: Vec<Vec<f64>> = mlp_quant[l]
                    .iter()
                    .zip(mlp_bf16[l].iter())
                    .map(|(rq, rb)| rq.iter().zip(rb.iter()).map(|(x, y)| x - y).collect())
                    .collect();

                let w_inf = w_rms1[l]
                    .iter()
                    .chain(w_rms2[l].iter())
                    .map(|v| v.abs())
                    .fold(0.0_f64, f64::max);

                let env = LayerDriftEnvelope {
                    hidden_dim: d,
                    attn_drift_upper: frobenius_norm(&da_mat).next_up(),
                    mlp_drift_upper: frobenius_norm(&dm_mat).next_up(),
                    attn_op_norm_upper: frobenius_norm(&attn_bf16[l]).next_up(),
                    mlp_op_norm_upper: frobenius_norm(&mlp_bf16[l]).next_up(),
                    rmsnorm_weight_inf_upper: w_inf,
                    eps,
                    x_norm_lower: norm_in_q.min(norm_mid_q).next_down().max(0.0),
                    x_norm_upper: norm_in_q.max(norm_mid_q).next_up(),
                };

                running_delta = propagate_layer_error_upper(running_delta, &env)
                    .expect("layer propagation must succeed");
                let empirical_layer_err = l2_diff(&h_quant, &h_bf16);
                assert!(
                    empirical_layer_err <= running_delta,
                    "trial {trial} layer {l}: empirical error {empirical_layer_err} exceeded bound {running_delta}"
                );
                envelopes.push(env);
            }

            // Final RMSNorm + LM head
            let final_norm_q = l2_norm(&h_quant);
            let u_final_b = rmsnorm_exact(&h_bf16, &w_final, eps);
            let u_final_q = rmsnorm_exact(&h_quant, &w_final, eps);
            let logits_b = matvec(&head_bf16, &u_final_b);
            let logits_q = matvec(&head_quant, &u_final_q);

            let head_op_2_inf = head_bf16
                .iter()
                .map(|row| l2_norm(row))
                .fold(0.0_f64, f64::max)
                .next_up();
            let head_drift_2_inf = head_delta
                .iter()
                .map(|row| l2_norm(row))
                .fold(0.0_f64, f64::max)
                .next_up();
            let w_final_inf = w_final.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

            let lm_head = LmHeadDriftEnvelope {
                lm_head_drift_upper: head_drift_2_inf,
                lm_head_op_norm_upper: head_op_2_inf,
                higham_ulp_margin: 1e-12,
                input_norm_upper: 0.0,
                final_norm: Some(FinalNormEnvelope {
                    hidden_dim: d,
                    weight_inf_upper: w_final_inf,
                    eps,
                    x_norm_lower: final_norm_q.next_down().max(0.0),
                    x_norm_upper: final_norm_q.next_up(),
                }),
            };

            let b_t = propagate_logit_error_upper(initial_delta_upper, &envelopes, &lm_head)
                .expect("logit error propagation must succeed");

            let empirical_linf = logits_q
                .iter()
                .zip(logits_b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                empirical_linf <= b_t,
                "trial {trial}: empirical logit l_inf drift {empirical_linf} exceeded B_t {b_t}"
            );
        }
    }

    #[test]
    fn propagate_logit_error_fails_closed_on_invalid_inputs() {
        let valid_layer = LayerDriftEnvelope {
            hidden_dim: 16,
            attn_drift_upper: 1e-4,
            mlp_drift_upper: 1e-4,
            attn_op_norm_upper: 1.0,
            mlp_op_norm_upper: 1.0,
            rmsnorm_weight_inf_upper: 1.0,
            eps: 1e-6,
            x_norm_lower: 2.0,
            x_norm_upper: 4.0,
        };
        let valid_head = LmHeadDriftEnvelope {
            lm_head_drift_upper: 1e-4,
            lm_head_op_norm_upper: 2.0,
            higham_ulp_margin: 1e-6,
            input_norm_upper: 4.0,
            final_norm: None,
        };

        assert!(propagate_logit_error_upper(0.0, &[valid_layer], &valid_head).is_some());
        // Negative initial delta
        assert_eq!(
            propagate_logit_error_upper(-1e-6, &[valid_layer], &valid_head),
            None
        );
        // Inverted layer norm interval
        let mut bad_layer = valid_layer;
        bad_layer.x_norm_lower = 5.0;
        assert_eq!(
            propagate_logit_error_upper(0.0, &[bad_layer], &valid_head),
            None
        );
        // NaN in LM head
        let mut bad_head = valid_head;
        bad_head.higham_ulp_margin = f64::NAN;
        assert_eq!(
            propagate_logit_error_upper(0.0, &[valid_layer], &bad_head),
            None
        );
        // Overflow across explosive layers fails closed
        let mut explosive = valid_layer;
        explosive.attn_op_norm_upper = 1e200;
        explosive.mlp_op_norm_upper = 1e200;
        assert_eq!(
            propagate_logit_error_upper(1.0, &[explosive, explosive], &valid_head),
            None
        );
    }

    #[test]
    fn certify_greedy_argmax_handles_boundaries_and_fail_closed_cases() {
        // Strict certification when margin > 2 * B_t
        let cert = certify_greedy_argmax(42, 5.0, 2.0, 1.0);
        match cert {
            MarginCertDecision::CertifiedBf16Exact {
                token_id,
                margin_lower,
                error_radius_upper,
                safety_slack,
            } => {
                assert_eq!(token_id, 42);
                assert!(margin_lower <= 3.0 && margin_lower > 2.999999999);
                assert_eq!(error_radius_upper, 1.0);
                assert!(safety_slack > 0.999999999 && safety_slack <= 1.0);
            }
            other => panic!("expected CertifiedBf16Exact, got {other:?}"),
        }

        // Exact boundary margin == 2 * B_t must NOT certify (needs strict >)
        let boundary = certify_greedy_argmax(7, 4.0, 2.0, 1.0);
        assert!(matches!(
            boundary,
            MarginCertDecision::NeedsRefinement { token_id: 7, .. }
        ));

        // Exact tie with zero error must NOT certify (tie-break could flip under any noise)
        let tie = certify_greedy_argmax(3, 1.5, 1.5, 0.0);
        assert!(matches!(
            tie,
            MarginCertDecision::NeedsRefinement {
                token_id: 3,
                margin_lower,
                error_radius_upper,
            } if margin_lower == 0.0 && error_radius_upper == 0.0
        ));

        // Strict separation with exact 0.0 error certifies
        let zero_err = certify_greedy_argmax(9, 1.5, 1.0, 0.0);
        assert!(zero_err.is_certified_exact());

        // Huge finite error radius where 2 * B overflows f64 -> NeedsRefinement, never Certified
        let huge_err = certify_greedy_argmax(11, 100.0, 0.0, f64::MAX);
        assert!(matches!(
            huge_err,
            MarginCertDecision::NeedsRefinement { token_id: 11, .. }
        ));

        // Fail-closed Uncertifiable cases
        assert_eq!(
            certify_greedy_argmax(1, f32::NAN, 1.0, 0.1),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_greedy_argmax(1, 2.0, f32::NAN, 0.1),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_greedy_argmax(1, f32::INFINITY, 1.0, 0.1),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_greedy_argmax(1, 2.0, f32::NEG_INFINITY, 0.1),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_greedy_argmax(1, 2.0, 1.0, f64::NAN),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_greedy_argmax(1, 2.0, 1.0, f64::INFINITY),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_greedy_argmax(1, 2.0, 1.0, -1e-9),
            MarginCertDecision::Uncertifiable
        );
        // Inverted top1 < top2
        assert_eq!(
            certify_greedy_argmax(1, 1.0, 2.0, 0.01),
            MarginCertDecision::Uncertifiable
        );
    }

    #[test]
    fn adversarial_brute_force_confirms_certified_argmax_cannot_flip() {
        let mut rng = SplitMix64(0xbaad_f00d_cafe_0042);
        let mut certified_cases = 0usize;
        let mut refinement_cases = 0usize;

        for trial in 0..400 {
            let vocab = 32usize;
            let mut logits_q = vec![0.0f32; vocab];
            for slot in &mut logits_q {
                *slot = (rng.next_signed() * 12.0) as f32;
            }
            // Pick an error radius spanning below, near, and above half the margin
            let (top1_id, top1_val, top2_val) =
                top2_finite_logits(&logits_q).expect("finite random logits have top2");
            assert_eq!(top1_id, argmax_first_wins_f32(&logits_q));

            let half_margin = (f64::from(top1_val) - f64::from(top2_val)) * 0.5;
            let scale = match trial % 4 {
                0 => 0.25,
                1 => 0.999999,
                2 => 1.0,
                _ => 1.25,
            };
            let b_t = (half_margin * scale).max(0.0);
            let decision = certify_greedy_argmax(top1_id, top1_val, top2_val, b_t);

            match decision {
                MarginCertDecision::CertifiedBf16Exact { token_id, .. } => {
                    certified_cases += 1;
                    assert_eq!(token_id, top1_id);

                    // 1. Worst-case adversarial perturbation: push top1 down by B_t, all others up by B_t!
                    let top1_worst = f64::from(logits_q[top1_id as usize]) - b_t;
                    for (j, &zj) in logits_q.iter().enumerate() {
                        if j as u32 == top1_id {
                            continue;
                        }
                        let challenger_worst = f64::from(zj) + b_t;
                        assert!(
                            top1_worst > challenger_worst,
                            "trial {trial}: adversarial worst-case flipped certified argmax (top1={top1_worst}, challenger={challenger_worst})"
                        );
                    }

                    // 2. Random perturbation vectors with |delta_i| <= B_t
                    for _ in 0..32 {
                        let mut perturbed = [0.0f64; 32];
                        for (j, &zj) in logits_q.iter().enumerate() {
                            perturbed[j] = f64::from(zj) + rng.next_signed() * b_t;
                        }
                        let mut best_idx = 0usize;
                        let mut best_val = f64::NEG_INFINITY;
                        for (j, &val) in perturbed.iter().enumerate() {
                            if val > best_val {
                                best_val = val;
                                best_idx = j;
                            }
                        }
                        assert_eq!(
                            best_idx as u32, top1_id,
                            "trial {trial}: random bounded perturbation flipped certified argmax"
                        );
                    }
                }
                MarginCertDecision::NeedsRefinement { .. } => {
                    refinement_cases += 1;
                    // Mutation/tightness witness: for scale > 1.0, worst-case perturbation CAN flip!
                    if scale > 1.0 && half_margin > 1e-6 {
                        let top1_worst = f64::from(top1_val) - b_t;
                        let top2_best = f64::from(top2_val) + b_t;
                        assert!(top2_best > top1_worst);
                    }
                }
                MarginCertDecision::Uncertifiable => {
                    panic!("finite non-negative trial {trial} must not be Uncertifiable");
                }
            }
        }

        // Anti-vacuity: ensure both CertifiedBf16Exact and NeedsRefinement were exercised
        assert!(certified_cases > 100, "certified_cases={certified_cases}");
        assert!(
            refinement_cases > 100,
            "refinement_cases={refinement_cases}"
        );
    }

    #[test]
    fn batch_margin_tracker_and_entropy_gate_integration() {
        let mut tracker = BatchMarginTracker::new();
        assert_eq!(tracker.certified_ratio(), 0.0);
        assert!(!tracker.all_certified());
        assert_eq!(tracker.min_certified_slack, None);

        let gate = AutoEmaticGateConfig::canonical(); // threshold = 0.10
        let high_entropy_sig = EntropyGateSignal {
            topk_entropy: 0.85,
            top1_margin: 0.05,
            layer_rel_delta: None,
        };
        let low_entropy_sig = EntropyGateSignal {
            topk_entropy: 0.02,
            top1_margin: 0.95,
            layer_rel_delta: None,
        };

        // 1. Certified BF16-exact overrides high entropy -> stays NVFP4!
        let d1 = certify_greedy_argmax(10, 6.0, 2.0, 0.5);
        assert_eq!(
            tracker.record_with_entropy_gate(d1, high_entropy_sig, gate),
            AutoEmaticPrecisionLevel::Nvfp4
        );
        assert_eq!(d1.certified_precision(), AutoEmaticPrecisionLevel::Nvfp4);
        assert!(tracker.all_certified());
        let sig1 = d1.to_entropy_gate_signal(Some(0.1));
        assert_eq!(sig1.topk_entropy, 0.0);
        assert!(sig1.top1_margin > 0.5);

        // 2. NeedsRefinement with low entropy stays NVFP4 under hybrid gate,
        //    but escalates under high entropy or strict certified_precision.
        let d2 = certify_greedy_argmax(11, 2.5, 2.0, 0.6);
        assert_eq!(
            tracker.record_with_entropy_gate(d2, low_entropy_sig, gate),
            AutoEmaticPrecisionLevel::Nvfp4
        );
        assert_eq!(
            d2.resolve_precision_with_entropy_gate(high_entropy_sig, gate),
            AutoEmaticPrecisionLevel::AutoFp6
        );
        assert_eq!(d2.certified_precision(), AutoEmaticPrecisionLevel::AutoFp6);
        assert_eq!(d2.to_entropy_gate_signal(None).topk_entropy, 1.0);

        // 3. Uncertifiable always fails closed to AutoFp6 even under low entropy!
        let d3 = certify_greedy_argmax(12, f32::NAN, 1.0, 0.1);
        assert_eq!(
            tracker.record_with_entropy_gate(d3, low_entropy_sig, gate),
            AutoEmaticPrecisionLevel::AutoFp6
        );
        assert_eq!(d3.certified_precision(), AutoEmaticPrecisionLevel::AutoFp6);

        // Conservation & running extrema checks
        assert_eq!(tracker.total_tokens, 3);
        assert_eq!(tracker.certified_exact_tokens, 1);
        assert_eq!(tracker.needs_refinement_tokens, 1);
        assert_eq!(tracker.uncertifiable_tokens, 1);
        assert!(!tracker.all_certified());
        assert!((tracker.max_error_radius_upper - 0.6).abs() < 1e-12);
        assert!(
            tracker
                .min_certified_slack
                .is_some_and(|s| s > 2.99 && s <= 3.0)
        );
        assert!((tracker.certified_ratio() - (1.0 / 3.0)).abs() < 1e-12);

        // Copy trait check (zero heap allocation)
        let copy = tracker;
        assert_eq!(copy, tracker);
    }
}
