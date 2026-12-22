// SPDX-License-Identifier: AGPL-3.0-only

//! Directed-rounding RMSNorm sphere-contraction bounds, Sandwich-Norm / Logit-Softcap
//! contraction theorems, per-token BF16-exactness certification, pairwise witness
//! contradiction, MoE top-`k` router certification, and stride-`W` strong-inductive
//! error propagation.
//!
//! Provides sound IEEE-754 outward-rounded interval primitives ([`add_up`], [`sub_down`],
//! [`mul_up`], [`div_up`], [`div_down`], [`sqrt_up`]), an analytical spectral-norm upper
//! bound on the RMSNorm Jacobian ([`rmsnorm_jacobian_upper`]), compositional Pre-Norm and
//! Sandwich-Norm residual-stream logit-error propagation ([`propagate_logit_error_upper`],
//! [`propagate_sandwich_layer_error_upper`], [`propagate_sandwich_stack_logit_error_upper`]),
//! monotone logit-softcap contraction ([`LogitSoftcapEnvelope`],
//! [`certify_softcapped_greedy_argmax`]), a per-token greedy argmax exactness certifier
//! ([`certify_greedy_argmax`]), a closed-loop sampler bridge ([`CertifiedMarginProfile`])
//! with zero-allocation tracking ([`BatchMarginTracker`]), row-wise quantifier witness
//! elimination and pairwise differential contradiction ([`certify_pairwise_witness_argmax`],
//! [`select_exact_from_witnesses`]), contrapositive MoE top-`k` router certification
//! ([`certify_moe_topk_routing`]), and strong-inductive stride-`W` block error propagation
//! ([`propagate_stride_w_error_upper`]).
//!
//! All certification paths are **fail-closed**: any `NaN`, `±Inf`, negative bound, inverted
//! interval, zero hidden dimension, length mismatch, or arithmetic overflow returns `None`,
//! `Err(`[`MarginCertError`]`)`, or [`MarginCertDecision::Uncertifiable`].

use std::collections::{HashMap, hash_map::Entry};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::autoematic::{
    AutoEmaticGateConfig, AutoEmaticPrecisionLevel, EntropyGateSignal, MarginRefineConfig,
};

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

/// Directed-rounding lower bound `<= a / b` over the reals.
///
/// Division by zero or non-finite inputs propagate standard IEEE-754 non-finite
/// values (`+inf`, `-inf`, `NaN`). Zero numerator with finite non-zero denominator
/// returns exact `0.0`. Finite positive overflow maps to `f64::MAX`.
#[inline]
#[must_use]
pub fn div_down(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || b == 0.0 {
        return a / b;
    }
    if a == 0.0 {
        return 0.0;
    }
    let r = a / b;
    if r.is_finite() {
        r.next_down()
    } else if r == f64::INFINITY {
        f64::MAX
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

/// Directed-rounding conversion from finite non-negative `f64` to `f32` (`>= x`).
///
/// Returns `None` if `x` is non-finite, negative, or exceeds `f32::MAX`.
#[inline]
fn f64_to_f32_up(x: f64) -> Option<f32> {
    if !x.is_finite() || x < 0.0 {
        return None;
    }
    if x == 0.0 {
        return Some(0.0);
    }
    let y = x as f32;
    if !y.is_finite() {
        return None;
    }
    if f64::from(y) < x {
        let up = y.next_up();
        up.is_finite().then_some(up)
    } else {
        Some(y)
    }
}

/// Directed-rounding global Euclidean sphere radius upper bound `>= sqrt(d) * ||w||_inf`
/// for any `RMSNorm(x)` output vector regardless of input norm.
#[inline]
fn rmsnorm_sphere_radius_upper(hidden_dim: usize, weight_inf_upper: f64) -> Option<f64> {
    if hidden_dim == 0 || !weight_inf_upper.is_finite() || weight_inf_upper < 0.0 {
        return None;
    }
    let (_, d_hi) = usize_to_f64_bounds(hidden_dim);
    let radius = mul_up(sqrt_up(d_hi), weight_inf_upper);
    (radius.is_finite() && radius >= 0.0).then_some(radius)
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

// ── Theorem 4: Sandwich-Norm Layer Contraction (Muse Glimmer 1.5 / Gemma-4) ──

/// Per-layer certified envelope for a Sandwich-Norm Transformer decoder block.
///
/// Models architectures with both Pre-RMSNorm and Post-RMSNorm around every sublayer
/// (e.g., Muse Glimmer 1.5 30B with centered `1 + w` RMSNorms and `pre_eps = 1e-5`,
/// `post_eps = 1e-8`, plus Gemma-4):
///
/// ```text
/// h_mid = h_in  + PostAttnNorm(Attn(PreAttnNorm(h_in)))
/// h_out = h_mid + PostFfnNorm(Ffn(PreFfnNorm(h_mid)))
/// ```
///
/// For centered RMSNorm (`(1 + w) * x / rms(x)`), pass `||1 + w||_inf` as the norm
/// weight infinity-norm upper bound. When `attn_gated` is `true`, the attention branch
/// applies elementwise `sigmoid(g) in (0, 1)` gating whose derivative satisfies
/// `|d/dg sigmoid(g)| <= 0.25`, and `attn_gate_drift_upper` upper-bounds the pre-sigmoid
/// gate perturbation `||g_quant - g_bf16||_inf` (or conservatively `||g_quant - g_bf16||_2`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SandwichLayerDriftEnvelope {
    /// Hidden dimension `d` of the residual stream.
    pub hidden_dim: usize,
    /// Stability constant `eps` for Pre-Attention and Pre-FFN RMSNorms (`>= 0.0`, e.g. `1e-5`).
    pub pre_eps: f64,
    /// Stability constant `eps` for Post-Attention and Post-FFN RMSNorms (`>= 0.0`, e.g. `1e-8`).
    pub post_eps: f64,
    /// Upper bound on `||w_pre_attn||_inf` (or `||1 + w||_inf` for centered RMSNorm).
    pub pre_attn_norm_weight_inf_upper: f64,
    /// Lower bound on the observed quantized residual norm `||h_in||_2` entering Pre-Attn norm.
    pub pre_attn_input_norm_lower: f64,
    /// Certified Lipschitz / spectral norm upper bound of BF16 attention on normalized inputs.
    pub attn_spectral_upper: f64,
    /// Certified operator-norm weight drift `||Attn_quant - Attn_bf16||_op`.
    pub attn_drift_spectral_upper: f64,
    /// Whether the attention output passes through an elementwise `sigmoid(gate)` gate.
    pub attn_gated: bool,
    /// Upper bound on pre-sigmoid gate perturbation `||g_quant - g_bf16||_inf` (used when `attn_gated`).
    pub attn_gate_drift_upper: f64,
    /// Upper bound on `||w_post_attn||_inf` (or `||1 + w||_inf` for centered RMSNorm).
    pub post_attn_norm_weight_inf_upper: f64,
    /// Lower bound on the observed quantized attention output norm entering Post-Attn norm.
    pub post_attn_input_norm_lower: f64,
    /// Upper bound on `||w_pre_ffn||_inf` (or `||1 + w||_inf` for centered RMSNorm).
    pub pre_ffn_norm_weight_inf_upper: f64,
    /// Lower bound on the observed quantized residual norm `||h_mid||_2` entering Pre-FFN norm.
    pub pre_ffn_input_norm_lower: f64,
    /// Certified Lipschitz / spectral norm upper bound of BF16 FFN on normalized inputs.
    pub ffn_spectral_upper: f64,
    /// Certified operator-norm weight drift `||Ffn_quant - Ffn_bf16||_op`.
    pub ffn_drift_spectral_upper: f64,
    /// Upper bound on `||w_post_ffn||_inf` (or `||1 + w||_inf` for centered RMSNorm).
    pub post_ffn_norm_weight_inf_upper: f64,
    /// Lower bound on the observed quantized FFN output norm entering Post-FFN norm.
    pub post_ffn_input_norm_lower: f64,
}

impl SandwichLayerDriftEnvelope {
    fn is_valid(&self) -> bool {
        self.hidden_dim > 0
            && self.pre_eps.is_finite()
            && self.pre_eps >= 0.0
            && self.post_eps.is_finite()
            && self.post_eps >= 0.0
            && self.pre_attn_norm_weight_inf_upper.is_finite()
            && self.pre_attn_norm_weight_inf_upper >= 0.0
            && self.pre_attn_input_norm_lower.is_finite()
            && self.pre_attn_input_norm_lower >= 0.0
            && self.attn_spectral_upper.is_finite()
            && self.attn_spectral_upper >= 0.0
            && self.attn_drift_spectral_upper.is_finite()
            && self.attn_drift_spectral_upper >= 0.0
            && self.attn_gate_drift_upper.is_finite()
            && self.attn_gate_drift_upper >= 0.0
            && self.post_attn_norm_weight_inf_upper.is_finite()
            && self.post_attn_norm_weight_inf_upper >= 0.0
            && self.post_attn_input_norm_lower.is_finite()
            && self.post_attn_input_norm_lower >= 0.0
            && self.pre_ffn_norm_weight_inf_upper.is_finite()
            && self.pre_ffn_norm_weight_inf_upper >= 0.0
            && self.pre_ffn_input_norm_lower.is_finite()
            && self.pre_ffn_input_norm_lower >= 0.0
            && self.ffn_spectral_upper.is_finite()
            && self.ffn_spectral_upper >= 0.0
            && self.ffn_drift_spectral_upper.is_finite()
            && self.ffn_drift_spectral_upper >= 0.0
            && self.post_ffn_norm_weight_inf_upper.is_finite()
            && self.post_ffn_norm_weight_inf_upper >= 0.0
            && self.post_ffn_input_norm_lower.is_finite()
            && self.post_ffn_input_norm_lower >= 0.0
    }
}

/// Propagate a residual-stream Euclidean error upper bound across one Sandwich-Norm layer.
///
/// Combines:
/// 1. Pre-RMSNorm Jacobian contraction capped by its global sphere diameter `2 * sqrt(d) * ||w_pre||_inf`.
/// 2. Sublayer spectral propagation + weight drift, plus `min(1.0, 0.25 * attn_gate_drift_upper) * ||Attn_bf16|| * R_pre`
///    for `sigmoid(g)` attention gating when `env.attn_gated` is `true` (exact Lipschitz constant `0.25`).
/// 3. Post-RMSNorm MVT Jacobian contraction `L_post * delta_branch` capped by the global
///    post-norm sphere diameter `2 * sqrt(d) * ||w_post||_inf`, keeping deep 52-layer stacks
///    strictly bounded rather than exponentially divergent.
///
/// Returns `None` (fail-closed) on invalid/non-finite/negative inputs, zero-norm singularities
/// with `eps == 0`, or arithmetic overflow.
#[must_use]
pub fn propagate_sandwich_layer_error_upper(
    input_error_upper: f64,
    env: &SandwichLayerDriftEnvelope,
) -> Option<f64> {
    if !input_error_upper.is_finite() || input_error_upper < 0.0 || !env.is_valid() {
        return None;
    }

    let delta_in = if input_error_upper == 0.0 {
        0.0
    } else {
        input_error_upper
    };

    // ── Sublayer 1: Pre-Attn RMSNorm -> Attention (+ optional Sigmoid gate) -> Post-Attn RMSNorm ──
    let u_pre_attn_sphere =
        rmsnorm_sphere_radius_upper(env.hidden_dim, env.pre_attn_norm_weight_inf_upper)?;
    let pre_attn_diam = mul_up(2.0, u_pre_attn_sphere);
    if !pre_attn_diam.is_finite() || pre_attn_diam < 0.0 {
        return None;
    }

    let pre_attn_seg_lo = sub_down(env.pre_attn_input_norm_lower, delta_in).max(0.0);
    let l_pre_attn = rmsnorm_jacobian_upper(
        env.hidden_dim,
        pre_attn_seg_lo,
        env.pre_eps,
        env.pre_attn_norm_weight_inf_upper,
    )?;
    let delta_u_attn_raw = mul_up(l_pre_attn, delta_in);
    if !delta_u_attn_raw.is_finite() || delta_u_attn_raw < 0.0 {
        return None;
    }
    let delta_u_attn = delta_u_attn_raw.min(pre_attn_diam);

    let attn_prop = mul_up(env.attn_spectral_upper, delta_u_attn);
    let attn_drift = mul_up(env.attn_drift_spectral_upper, u_pre_attn_sphere);
    let delta_attn_raw = add_up(attn_prop, attn_drift);

    let delta_attn_branch = if env.attn_gated {
        // |sigmoid(a) - sigmoid(b)| <= min(1.0, 0.25 * |a - b|) and sigmoid(g) in (0, 1).
        // ||sigmoid(g_q) * a_q - sigmoid(g_b) * a_b||_2
        //   <= ||a_q - a_b||_2 + min(1, 0.25 * ||g_q - g_b||_inf) * ||a_b||_2.
        let gate_lip = mul_up(0.25, env.attn_gate_drift_upper);
        if !gate_lip.is_finite() || gate_lip < 0.0 {
            return None;
        }
        let gate_lip_capped = gate_lip.min(1.0);
        let a_norm_upper = mul_up(env.attn_spectral_upper, u_pre_attn_sphere);
        let gate_err = mul_up(gate_lip_capped, a_norm_upper);
        add_up(delta_attn_raw, gate_err)
    } else {
        delta_attn_raw
    };
    if !delta_attn_branch.is_finite() || delta_attn_branch < 0.0 {
        return None;
    }

    let post_attn_seg_lo = sub_down(env.post_attn_input_norm_lower, delta_attn_branch).max(0.0);
    let l_post_attn = rmsnorm_jacobian_upper(
        env.hidden_dim,
        post_attn_seg_lo,
        env.post_eps,
        env.post_attn_norm_weight_inf_upper,
    )?;
    let post_attn_sphere =
        rmsnorm_sphere_radius_upper(env.hidden_dim, env.post_attn_norm_weight_inf_upper)?;
    let post_attn_diam_cap = mul_up(2.0, post_attn_sphere);
    if !post_attn_diam_cap.is_finite() || post_attn_diam_cap < 0.0 {
        return None;
    }
    let post_attn_jac_bound = mul_up(l_post_attn, delta_attn_branch);
    let delta_post_attn = if post_attn_jac_bound.is_finite() && post_attn_jac_bound >= 0.0 {
        post_attn_jac_bound.min(post_attn_diam_cap)
    } else {
        post_attn_diam_cap
    };

    let delta_mid = add_up(delta_in, delta_post_attn);
    if !delta_mid.is_finite() || delta_mid < 0.0 {
        return None;
    }

    // ── Sublayer 2: Pre-FFN RMSNorm -> FFN -> Post-FFN RMSNorm ──────────────────────────────
    let u_pre_ffn_sphere =
        rmsnorm_sphere_radius_upper(env.hidden_dim, env.pre_ffn_norm_weight_inf_upper)?;
    let pre_ffn_diam = mul_up(2.0, u_pre_ffn_sphere);
    if !pre_ffn_diam.is_finite() || pre_ffn_diam < 0.0 {
        return None;
    }

    let pre_ffn_seg_lo = sub_down(env.pre_ffn_input_norm_lower, delta_mid).max(0.0);
    let l_pre_ffn = rmsnorm_jacobian_upper(
        env.hidden_dim,
        pre_ffn_seg_lo,
        env.pre_eps,
        env.pre_ffn_norm_weight_inf_upper,
    )?;
    let delta_u_ffn_raw = mul_up(l_pre_ffn, delta_mid);
    if !delta_u_ffn_raw.is_finite() || delta_u_ffn_raw < 0.0 {
        return None;
    }
    let delta_u_ffn = delta_u_ffn_raw.min(pre_ffn_diam);

    let ffn_prop = mul_up(env.ffn_spectral_upper, delta_u_ffn);
    let ffn_drift = mul_up(env.ffn_drift_spectral_upper, u_pre_ffn_sphere);
    let delta_ffn_branch = add_up(ffn_prop, ffn_drift);
    if !delta_ffn_branch.is_finite() || delta_ffn_branch < 0.0 {
        return None;
    }

    let post_ffn_seg_lo = sub_down(env.post_ffn_input_norm_lower, delta_ffn_branch).max(0.0);
    let l_post_ffn = rmsnorm_jacobian_upper(
        env.hidden_dim,
        post_ffn_seg_lo,
        env.post_eps,
        env.post_ffn_norm_weight_inf_upper,
    )?;
    let post_ffn_sphere =
        rmsnorm_sphere_radius_upper(env.hidden_dim, env.post_ffn_norm_weight_inf_upper)?;
    let post_ffn_diam_cap = mul_up(2.0, post_ffn_sphere);
    if !post_ffn_diam_cap.is_finite() || post_ffn_diam_cap < 0.0 {
        return None;
    }
    let post_ffn_jac_bound = mul_up(l_post_ffn, delta_ffn_branch);
    let delta_post_ffn = if post_ffn_jac_bound.is_finite() && post_ffn_jac_bound >= 0.0 {
        post_ffn_jac_bound.min(post_ffn_diam_cap)
    } else {
        post_ffn_diam_cap
    };

    let delta_out = add_up(delta_mid, delta_post_ffn);
    (delta_out.is_finite() && delta_out >= 0.0).then_some(delta_out)
}

/// Propagate residual error through a full Sandwich-Norm decoder stack, optional final RMSNorm,
/// LM head, and optional [`LogitSoftcapEnvelope`] to obtain a sound logit `l_inf` error upper bound.
///
/// If `final_norm` is `Some`, it takes precedence over `lm_head.final_norm`; otherwise
/// `lm_head.final_norm` is applied when present. When `softcap` is `Some`, the raw logit error
/// radius is contracted through Theorem 5 (`min(pre_scale * B_raw, 2 * cap)`).
///
/// Returns `None` (fail-closed) on any invalid parameter, zero-norm singularity, or overflow.
#[must_use]
pub fn propagate_sandwich_stack_logit_error_upper(
    input_error_upper: f64,
    layers: &[SandwichLayerDriftEnvelope],
    final_norm: Option<&FinalNormEnvelope>,
    lm_head: &LmHeadDriftEnvelope,
    softcap: Option<&LogitSoftcapEnvelope>,
) -> Option<f64> {
    if !input_error_upper.is_finite()
        || input_error_upper < 0.0
        || !lm_head.is_valid()
        || !final_norm.is_none_or(|n| n.is_valid())
    {
        return None;
    }

    let mut delta = if input_error_upper == 0.0 {
        0.0
    } else {
        input_error_upper
    };
    for layer in layers {
        delta = propagate_sandwich_layer_error_upper(delta, layer)?;
    }

    let effective_final_norm = final_norm.copied().or(lm_head.final_norm);
    let (delta_head_in, u_norm_upper) = match effective_final_norm {
        Some(norm) => {
            let seg_norm_lower = sub_down(norm.x_norm_lower, delta).max(0.0);
            let final_jac = rmsnorm_jacobian_upper(
                norm.hidden_dim,
                seg_norm_lower,
                norm.eps,
                norm.weight_inf_upper,
            )?;
            let final_sphere = rmsnorm_sphere_radius_upper(norm.hidden_dim, norm.weight_inf_upper)?;
            let final_diam_cap = mul_up(2.0, final_sphere);
            if !final_diam_cap.is_finite() || final_diam_cap < 0.0 {
                return None;
            }
            let jac_bound = mul_up(final_jac, delta);
            let delta_post_norm = if jac_bound.is_finite() && jac_bound >= 0.0 {
                jac_bound.min(final_diam_cap)
            } else {
                final_diam_cap
            };
            let u_hi = rmsnorm_output_norm_upper(
                norm.hidden_dim,
                norm.x_norm_upper,
                norm.eps,
                norm.weight_inf_upper,
            )?;
            (delta_post_norm, u_hi)
        }
        None => (delta, lm_head.input_norm_upper),
    };

    let drift_term = mul_up(lm_head.lm_head_drift_upper, u_norm_upper);
    let prop_term = mul_up(lm_head.lm_head_op_norm_upper, delta_head_in);
    let raw_logit_upper = add_up(add_up(drift_term, prop_term), lm_head.higham_ulp_margin);
    if !raw_logit_upper.is_finite() || raw_logit_upper < 0.0 {
        return None;
    }

    match softcap {
        Some(sc) => {
            let lip = sc.global_lipschitz_upper()?;
            let two_cap = mul_up(2.0, sc.cap);
            if !two_cap.is_finite() || two_cap < 0.0 {
                return None;
            }
            let scaled = mul_up(lip, raw_logit_upper);
            let contracted = if scaled.is_finite() && scaled >= 0.0 {
                scaled.min(two_cap)
            } else {
                two_cap
            };
            (contracted.is_finite() && contracted >= 0.0).then_some(contracted)
        }
        None => Some(raw_logit_upper),
    }
}

// ── Theorem 5: Logit-Softcap Monotone Contraction ─────────────────────────────

/// Certified monotone contraction envelope for logit softcapping `f(z) = cap * tanh(pre_scale * z / cap)`.
///
/// Because `f'(z) = pre_scale * sech^2(pre_scale * z / cap)` is strictly positive and
/// bounded above by `pre_scale` everywhere, softcapping both preserves strict logit order
/// (greedy argmax invariance) and contracts quantization logit error by at least
/// `1 / pre_scale` globally (e.g., `~5.1x` for Muse Glimmer 1.5), with exponential
/// `sech^2` tightening away from zero.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitSoftcapEnvelope {
    /// Softcap saturation asymptote `c > 0` (`20.0` for Muse Glimmer 1.5; `30.0` for Gemma-2/4).
    pub cap: f64,
    /// Pre-tanh logit scale `s > 0` (`0.19611613513818404` for Muse Glimmer 1.5; `1.0` for Gemma).
    pub pre_scale: f64,
}

impl LogitSoftcapEnvelope {
    /// Exact logit-softcap envelope for Muse Glimmer 1.5 30B (`cap = 20.0`, `pre_scale = 1 / sqrt(26)`).
    #[inline]
    #[must_use]
    pub const fn muse_glimmer_1_5() -> Self {
        Self {
            cap: 20.0,
            pre_scale: 0.196_116_135_138_184_04,
        }
    }

    /// Standard logit-softcap envelope for Gemma-2 / Gemma-4 (`cap = 30.0`, `pre_scale = 1.0`).
    #[inline]
    #[must_use]
    pub const fn gemma_4() -> Self {
        Self {
            cap: 30.0,
            pre_scale: 1.0,
        }
    }

    /// Global Lipschitz upper bound `sup_{z in R} f'(z) = pre_scale`.
    ///
    /// Returns `None` if `cap` or `pre_scale` is non-finite or `<= 0.0`.
    #[inline]
    #[must_use]
    pub fn global_lipschitz_upper(&self) -> Option<f64> {
        if !self.cap.is_finite()
            || self.cap <= 0.0
            || !self.pre_scale.is_finite()
            || self.pre_scale <= 0.0
        {
            return None;
        }
        Some(self.pre_scale)
    }

    /// Directed-rounding upper bound on `sup_{z in [z_lo, z_hi]} pre_scale * sech^2(pre_scale * z / cap)`.
    ///
    /// Because `sech^2(u)` is even and strictly decreasing in `|u|`, intervals containing `0.0`
    /// return `pre_scale`; intervals bounded away from `0.0` compute a sound lower bound
    /// `u_min <= pre_scale * min(|z_lo|, |z_hi|) / cap` and bound
    /// `sech^2(u_min) = 4 / (e^{u_min} + e^{-u_min})^2 <= 4 * exp(-2 * u_min)` using outward-rounded
    /// `exp` (+2 ULP safety margin across libm implementations), capped by `1.0`.
    ///
    /// Returns `None` on invalid envelope parameters, non-finite bounds, or `z_lo > z_hi`.
    #[must_use]
    pub fn local_lipschitz_upper(&self, z_lo: f64, z_hi: f64) -> Option<f64> {
        let global = self.global_lipschitz_upper()?;
        if !z_lo.is_finite() || !z_hi.is_finite() || z_lo > z_hi {
            return None;
        }
        if z_lo <= 0.0 && z_hi >= 0.0 {
            return Some(global);
        }

        let a_min = z_lo.abs().min(z_hi.abs());
        let ratio_lo = div_down(a_min, self.cap).max(0.0);
        let u_min = mul_down(self.pre_scale, ratio_lo).max(0.0);
        let two_u_lo = mul_down(2.0, u_min).max(0.0);

        let exp_raw = (-two_u_lo).exp();
        if !exp_raw.is_finite() || exp_raw < 0.0 {
            return None;
        }
        // +2 ULP safety margin guarantees soundness across libm `exp` implementations,
        // including exact subnormal underflow (`0.0.next_up().next_up() > exp(-746)`).
        let exp_up = exp_raw.next_up().next_up();
        if !exp_up.is_finite() {
            return Some(global);
        }

        let sech2_upper = mul_up(4.0, exp_up).min(1.0);
        if sech2_upper >= 1.0 {
            return Some(global);
        }
        let local = mul_up(self.pre_scale, sech2_upper).min(global);
        (local.is_finite() && local >= 0.0).then_some(local)
    }
}

/// Certify BF16 greedy argmax parity directly on post-softcap logits under Theorem 5.
///
/// Because `f(z) = cap * tanh(pre_scale * z / cap)` is strictly increasing and globally
/// `pre_scale`-Lipschitz, a raw logit `l_inf` error radius `B_raw` maps to a post-softcap
/// error radius `B_cap <= eff_lip * B_raw`. When both top-2 softcapped logits lie strictly
/// on the same side of `0.0` inside `(-cap, cap)` and remain bounded away from `0.0` across
/// `[z_2_raw - B_raw, z_1_raw + B_raw]`, `eff_lip` is soundly tightened via
/// [`LogitSoftcapEnvelope::local_lipschitz_upper`].
///
/// Certifies [`MarginCertDecision::CertifiedBf16Exact`] whenever
/// `sub_down(top1_cap, top2_cap) > mul_up(2.0, B_cap)`, guaranteeing bit-exact greedy argmax
/// parity with unquantized BF16 across every vocabulary token. Fails closed to
/// [`MarginCertDecision::Uncertifiable`] on invalid/non-finite inputs or overflow.
#[must_use]
pub fn certify_softcapped_greedy_argmax(
    softcapped_logits: &[f32],
    raw_logit_error_radius_upper: f64,
    softcap: &LogitSoftcapEnvelope,
) -> MarginCertDecision {
    let Some(global_lip) = softcap.global_lipschitz_upper() else {
        return MarginCertDecision::Uncertifiable;
    };
    if !raw_logit_error_radius_upper.is_finite() || raw_logit_error_radius_upper < 0.0 {
        return MarginCertDecision::Uncertifiable;
    }
    let Some((top1_id, top1_cap, top2_cap)) = top2_finite_logits(softcapped_logits) else {
        return MarginCertDecision::Uncertifiable;
    };

    let b_raw = if raw_logit_error_radius_upper == 0.0 {
        0.0
    } else {
        raw_logit_error_radius_upper
    };

    let mut eff_lip = global_lip;
    let y1 = f64::from(top1_cap);
    let y2 = f64::from(top2_cap);
    // Only attempt local `sech^2` tightening when both top-2 softcapped logits share a strict
    // sign and lie inside the valid softcap range `[-cap, cap]` with the near-zero endpoint
    // strictly interior (`|y_near| < cap`).
    let near_zero_endpoint = if y2 > 0.0 && y1 <= softcap.cap && y2 < softcap.cap {
        Some(top2_cap)
    } else if y1 < 0.0 && y2 >= -softcap.cap && y1 > -softcap.cap {
        Some(top1_cap)
    } else {
        None
    };

    if let Some(y_near_f32) = near_zero_endpoint {
        // Step down 2 f32 ULPs to safely absorb f32/tanhf output rounding before inverting `atanh`.
        let y_near_abs_lo = f64::from(y_near_f32.abs().next_down().next_down()).max(0.0);
        let t_lo = div_down(y_near_abs_lo, softcap.cap).max(0.0);
        if t_lo > 0.0 && t_lo < 1.0 {
            let atanh_raw = t_lo.atanh();
            if atanh_raw.is_finite() && atanh_raw > 0.0 {
                // -2 f64 ULPs ensures `atanh_lo <= atanh(t_lo)` across libm implementations.
                let atanh_lo = atanh_raw.next_down().next_down().max(0.0);
                let inv_scale_lo = div_down(softcap.cap, softcap.pre_scale).max(0.0);
                let z_near_abs_lo = mul_down(inv_scale_lo, atanh_lo).max(0.0);
                let dist_lo = sub_down(z_near_abs_lo, b_raw);
                if dist_lo.is_finite()
                    && dist_lo > 0.0
                    && let Some(local_lip) = softcap.local_lipschitz_upper(dist_lo, dist_lo)
                {
                    eff_lip = eff_lip.min(local_lip);
                }
            }
        }
    }

    let b_cap = mul_up(eff_lip, b_raw);
    if !b_cap.is_finite() || b_cap < 0.0 {
        return MarginCertDecision::Uncertifiable;
    }

    certify_greedy_argmax(top1_id, top1_cap, top2_cap, b_cap)
}

// ── Closed-Loop Certificate-to-Sampler Bridge ─────────────────────────────────

/// Precomputed per-checkpoint margin certification profile bridging formal bounds to sampling.
///
/// Stores the pre-softcap raw logit `l_inf` error radius upper bound, optional
/// [`LogitSoftcapEnvelope`], and the directed-rounding `f32` margin threshold
/// `recommended_margin_refine_tau = ceil_f32(2.0 * effective_radius)` that plugs directly
/// into [`MarginRefineConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertifiedMarginProfile {
    /// Precomputed raw (pre-softcap) logit `l_inf` error radius upper bound `B_raw`.
    pub logit_error_radius_upper: f64,
    /// Optional logit-softcap contraction envelope (e.g. [`LogitSoftcapEnvelope::muse_glimmer_1_5`]).
    pub softcap: Option<LogitSoftcapEnvelope>,
    /// Sound upward-rounded `f32` refinement skip threshold `ceil_f32(2.0 * effective_radius)`.
    pub recommended_margin_refine_tau: f32,
}

impl CertifiedMarginProfile {
    /// Construct a validated [`CertifiedMarginProfile`] from a raw logit error radius upper bound
    /// and optional [`LogitSoftcapEnvelope`].
    ///
    /// Returns `None` if `raw_logit_error_radius_upper` is non-finite or negative, `softcap`
    /// is invalid, or `recommended_margin_refine_tau` overflows `f32`.
    #[must_use]
    pub fn new(
        raw_logit_error_radius_upper: f64,
        softcap: Option<LogitSoftcapEnvelope>,
    ) -> Option<Self> {
        if !raw_logit_error_radius_upper.is_finite() || raw_logit_error_radius_upper < 0.0 {
            return None;
        }
        let raw_radius = if raw_logit_error_radius_upper == 0.0 {
            0.0
        } else {
            raw_logit_error_radius_upper
        };
        let effective_radius = match softcap {
            Some(sc) => {
                let lip = sc.global_lipschitz_upper()?;
                let two_cap = mul_up(2.0, sc.cap);
                if !two_cap.is_finite() || two_cap < 0.0 {
                    return None;
                }
                let scaled = mul_up(lip, raw_radius);
                if scaled.is_finite() && scaled >= 0.0 {
                    scaled.min(two_cap)
                } else {
                    two_cap
                }
            }
            None => raw_radius,
        };
        let two_eff = mul_up(2.0, effective_radius);
        let recommended_margin_refine_tau = f64_to_f32_up(two_eff)?;

        Some(Self {
            logit_error_radius_upper: raw_radius,
            softcap,
            recommended_margin_refine_tau,
        })
    }

    /// Build a [`CertifiedMarginProfile`] from a Sandwich-Norm decoder stack (Theorem 4),
    /// optional final RMSNorm, LM head envelope, and optional [`LogitSoftcapEnvelope`] (Theorem 5).
    ///
    /// Returns `None` (fail-closed) if propagation or profile validation fails.
    #[must_use]
    pub fn from_sandwich_stack(
        input_error_upper: f64,
        layers: &[SandwichLayerDriftEnvelope],
        final_norm: Option<&FinalNormEnvelope>,
        lm_head: &LmHeadDriftEnvelope,
        softcap: Option<LogitSoftcapEnvelope>,
    ) -> Option<Self> {
        let raw_radius = propagate_sandwich_stack_logit_error_upper(
            input_error_upper,
            layers,
            final_norm,
            lm_head,
            None,
        )?;
        Self::new(raw_radius, softcap)
    }

    /// Global effective logit `l_inf` error radius upper bound (contracted by `softcap` if present).
    #[must_use]
    pub fn effective_logit_error_radius_upper(&self) -> Option<f64> {
        if !self.logit_error_radius_upper.is_finite() || self.logit_error_radius_upper < 0.0 {
            return None;
        }
        let raw_radius = if self.logit_error_radius_upper == 0.0 {
            0.0
        } else {
            self.logit_error_radius_upper
        };
        match self.softcap {
            Some(sc) => {
                let lip = sc.global_lipschitz_upper()?;
                let two_cap = mul_up(2.0, sc.cap);
                if !two_cap.is_finite() || two_cap < 0.0 {
                    return None;
                }
                let scaled = mul_up(lip, raw_radius);
                let eff = if scaled.is_finite() && scaled >= 0.0 {
                    scaled.min(two_cap)
                } else {
                    two_cap
                };
                (eff.is_finite() && eff >= 0.0).then_some(eff)
            }
            None => Some(raw_radius),
        }
    }

    /// Convert `recommended_margin_refine_tau` directly into a validated [`MarginRefineConfig`].
    #[must_use]
    pub fn margin_refine_config(&self) -> Option<MarginRefineConfig> {
        MarginRefineConfig::try_new(self.recommended_margin_refine_tau).ok()
    }

    /// Certify one decoding step's logits against this profile and record the decision in `tracker`.
    ///
    /// When `self.softcap` is `Some`, `logits` must be post-softcap logits and certification
    /// uses [`certify_softcapped_greedy_argmax`]; when `None`, certification uses
    /// [`top2_finite_logits`] and [`certify_greedy_argmax`].
    #[must_use]
    pub fn certify_step(
        &self,
        logits: &[f32],
        tracker: &mut BatchMarginTracker,
    ) -> MarginCertDecision {
        let decision = match &self.softcap {
            Some(sc) => certify_softcapped_greedy_argmax(logits, self.logit_error_radius_upper, sc),
            None => match top2_finite_logits(logits) {
                Some((top1_id, top1_logit, top2_logit)) => certify_greedy_argmax(
                    top1_id,
                    top1_logit,
                    top2_logit,
                    self.logit_error_radius_upper,
                ),
                None => MarginCertDecision::Uncertifiable,
            },
        };
        tracker.record(decision);
        decision
    }
}

// ── Certification Error Type ──────────────────────────────────────────────────

/// Validation and numerical-soundness failures for fail-closed certification routines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MarginCertError {
    /// Input logit slice was empty or contained no finite unmasked candidates.
    EmptyInput,
    /// Per-row/per-expert bound slice lengths did not match the logit slice length.
    LengthMismatch {
        /// Number of logits provided.
        logits_len: usize,
        /// Number of per-row error bounds provided.
        err_bounds_len: usize,
        /// Number of per-row weight norms provided.
        norm_bounds_len: usize,
    },
    /// Requested MoE top-`k` count was `0` or exceeded the number of experts.
    InvalidTopK {
        /// Requested `k`.
        k: usize,
        /// Available expert count.
        num_experts: usize,
    },
    /// A scalar parameter (norm, drift, or ULP margin) was non-finite or negative.
    InvalidScalarBound,
    /// A logit entry was non-finite (`NaN`, `+Inf`, or disallowed `-Inf`).
    NonFiniteLogit {
        /// Index of the offending logit entry.
        index: usize,
    },
    /// A per-row/per-expert error bound or weight norm was non-finite or negative.
    InvalidRowBound {
        /// Index of the offending row or expert.
        index: usize,
    },
    /// The pairwise difference-norm callback returned a non-finite or negative value.
    InvalidPairwiseDiffNorm {
        /// Top candidate token index.
        top_index: usize,
        /// Rival candidate token index.
        rival_index: usize,
    },
    /// Directed-rounding `f64` bound evaluation overflowed finite range.
    ArithmeticOverflow,
}

impl fmt::Display for MarginCertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyInput => write!(f, "empty or fully masked logit input"),
            Self::LengthMismatch {
                logits_len,
                err_bounds_len,
                norm_bounds_len,
            } => write!(
                f,
                "slice length mismatch: logits={logits_len}, err_bounds={err_bounds_len}, norm_bounds={norm_bounds_len}"
            ),
            Self::InvalidTopK { k, num_experts } => {
                write!(f, "invalid top-k={k} for {num_experts} experts")
            }
            Self::InvalidScalarBound => write!(f, "non-finite or negative scalar bound"),
            Self::NonFiniteLogit { index } => write!(f, "non-finite logit at index {index}"),
            Self::InvalidRowBound { index } => {
                write!(f, "non-finite or negative row bound at index {index}")
            }
            Self::InvalidPairwiseDiffNorm {
                top_index,
                rival_index,
            } => write!(
                f,
                "non-finite or negative pairwise diff norm for ({top_index}, {rival_index})"
            ),
            Self::ArithmeticOverflow => write!(f, "directed-rounding f64 bound overflow"),
        }
    }
}

impl std::error::Error for MarginCertError {}

/// Directed-rounding per-row linear projection error upper bound
/// `>= row_err_l2 * hidden_norm_l2 + row_norm_l2 * hidden_drift_l2 + extra_ulp`.
///
/// Assumes all inputs have been validated finite and non-negative, with scalar `-0.0`
/// already normalized to `0.0`.
#[inline]
fn row_logit_error_upper(
    row_err_l2: f32,
    row_norm_l2: f32,
    hidden_norm_l2: f64,
    hidden_drift_l2: f64,
    extra_ulp: f64,
) -> Option<f64> {
    let err = if row_err_l2 == 0.0 {
        0.0
    } else {
        f64::from(row_err_l2)
    };
    let norm = if row_norm_l2 == 0.0 {
        0.0
    } else {
        f64::from(row_norm_l2)
    };
    let weight_term = mul_up(err, hidden_norm_l2);
    let drift_term = mul_up(norm, hidden_drift_l2);
    let bound = add_up(add_up(weight_term, drift_term), extra_ulp);
    (bound.is_finite() && bound >= 0.0).then_some(bound)
}

// ── Theorem 6: Row-Wise Quantifier Witness Set & Pairwise Differential Contradiction ──

/// Result of row-wise quantifier witness elimination and pairwise differential contradiction
/// for greedy argmax certification (Theorem 6).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairwiseWitnessCert {
    /// Provisional argmax token index of `approx_logits` (smallest index wins exact ties).
    pub top_token: usize,
    /// `true` iff `witness_indices` is empty, certifying `top_token` is BF16-exact.
    pub certified_exact: bool,
    /// Sorted indices of rival tokens not provably eliminated without BF16 refinement.
    ///
    /// Whenever `certified_exact` is `false`, the true BF16 argmax is mathematically
    /// guaranteed to lie inside `{top_token} U witness_indices`.
    pub witness_indices: Vec<usize>,
    /// Number of rival tokens provably eliminated with zero BF16 refinement (including
    /// grammar-masked `-Inf` rivals).
    ///
    /// Always satisfies `1 + witness_indices.len() + zero_refinement_eliminated == vocab_size`.
    pub zero_refinement_eliminated: usize,
}

/// Certify greedy argmax exactness using row-wise error intervals and optional pairwise
/// differential contradiction (Theorem 6).
///
/// For each vocabulary row `v`, bounds the exact BF16 logit deviation using the exact
/// decomposition `w_v^BF16 . h^BF16 - w_v^hat . h^hat = (w_v^BF16 - w_v^hat) . h^hat + w_v^BF16 . (h^BF16 - h^hat)`:
///
/// ```text
/// b_v = round_up(row_err_l2_upper[v] * hidden_norm_l2_upper
///              + row_norm_l2_upper[v] * hidden_drift_l2_upper
///              + extra_logit_ulp_upper)
/// ```
///
/// Every rival `v != top_token` with `add_up(approx_logits[v], b_v) < sub_down(approx_logits[top_token], b_top)`
/// is provably eliminated with zero BF16 reads. Any surviving shortlist rival is optionally
/// tested by pairwise differential contradiction using `pairwise_diff_norm_fn(top_token, v)`
/// (`>= ||w_top^BF16 - w_v^BF16||_2`):
///
/// ```text
/// sub_down(z_hat[top], z_hat[v]) > round_up((e_top + e_v) * ||h_hat||_2
///                                         + ||w_top - w_v||_2 * delta_h
///                                         + 2 * extra_logit_ulp_upper)
/// ```
///
/// Grammar-masked `-Inf` rivals are skipped cleanly and counted as eliminated without
/// refinement.
///
/// # Errors
/// Fails closed with [`MarginCertError`] if slice lengths mismatch, no finite unmasked
/// logits exist, any logit is `NaN` or `+Inf`, any scalar or per-row bound is non-finite
/// or negative, `pairwise_diff_norm_fn` returns a non-finite or negative value, or
/// directed-rounding `f64` arithmetic overflows.
pub fn certify_pairwise_witness_argmax(
    approx_logits: &[f32],
    row_err_l2_upper: &[f32],
    row_norm_l2_upper: &[f32],
    hidden_norm_l2_upper: f64,
    hidden_drift_l2_upper: f64,
    extra_logit_ulp_upper: f64,
    pairwise_diff_norm_fn: Option<&dyn Fn(usize, usize) -> f64>,
) -> Result<PairwiseWitnessCert, MarginCertError> {
    let n = approx_logits.len();
    if n != row_err_l2_upper.len() || n != row_norm_l2_upper.len() {
        return Err(MarginCertError::LengthMismatch {
            logits_len: n,
            err_bounds_len: row_err_l2_upper.len(),
            norm_bounds_len: row_norm_l2_upper.len(),
        });
    }
    if n == 0 {
        return Err(MarginCertError::EmptyInput);
    }
    if !hidden_norm_l2_upper.is_finite()
        || hidden_norm_l2_upper < 0.0
        || !hidden_drift_l2_upper.is_finite()
        || hidden_drift_l2_upper < 0.0
        || !extra_logit_ulp_upper.is_finite()
        || extra_logit_ulp_upper < 0.0
    {
        return Err(MarginCertError::InvalidScalarBound);
    }

    let h_norm = if hidden_norm_l2_upper == 0.0 {
        0.0
    } else {
        hidden_norm_l2_upper
    };
    let h_drift = if hidden_drift_l2_upper == 0.0 {
        0.0
    } else {
        hidden_drift_l2_upper
    };
    let extra_ulp = if extra_logit_ulp_upper == 0.0 {
        0.0
    } else {
        extra_logit_ulp_upper
    };

    // Single validation + argmax pass (smallest index wins exact ties, matching `top2_finite_logits`).
    let mut best: Option<(usize, f32)> = None;
    for v in 0..n {
        let val = approx_logits[v];
        if val.is_nan() || val == f32::INFINITY {
            return Err(MarginCertError::NonFiniteLogit { index: v });
        }
        let err = row_err_l2_upper[v];
        let norm = row_norm_l2_upper[v];
        if !err.is_finite() || err < 0.0 || !norm.is_finite() || norm < 0.0 {
            return Err(MarginCertError::InvalidRowBound { index: v });
        }
        if val == f32::NEG_INFINITY {
            continue;
        }
        if best.is_none_or(|(_, best_val)| val > best_val) {
            best = Some((v, val));
        }
    }

    let Some((top_token, top_logit)) = best else {
        return Err(MarginCertError::EmptyInput);
    };

    let b_top = row_logit_error_upper(
        row_err_l2_upper[top_token],
        row_norm_l2_upper[top_token],
        h_norm,
        h_drift,
        extra_ulp,
    )
    .ok_or(MarginCertError::ArithmeticOverflow)?;
    let l_top = sub_down(f64::from(top_logit), b_top);
    if !l_top.is_finite() {
        return Err(MarginCertError::ArithmeticOverflow);
    }

    let err_top = if row_err_l2_upper[top_token] == 0.0 {
        0.0
    } else {
        f64::from(row_err_l2_upper[top_token])
    };
    let two_ulp = mul_up(2.0, extra_ulp);

    let mut witness_indices = Vec::new();
    let mut zero_refinement_eliminated = 0usize;

    for v in 0..n {
        if v == top_token {
            continue;
        }
        let val = approx_logits[v];
        if val == f32::NEG_INFINITY {
            zero_refinement_eliminated += 1;
            continue;
        }

        let b_v = row_logit_error_upper(
            row_err_l2_upper[v],
            row_norm_l2_upper[v],
            h_norm,
            h_drift,
            extra_ulp,
        )
        .ok_or(MarginCertError::ArithmeticOverflow)?;
        let u_v = add_up(f64::from(val), b_v);
        if !u_v.is_finite() {
            return Err(MarginCertError::ArithmeticOverflow);
        }

        // Row-wise interval elimination: exact z_v <= u_v < l_top <= exact z_top.
        if u_v < l_top {
            zero_refinement_eliminated += 1;
            continue;
        }

        // Optional pairwise differential contradiction for surviving shortlist rivals.
        if let Some(diff_fn) = pairwise_diff_norm_fn {
            let diff_norm_raw = diff_fn(top_token, v);
            if !diff_norm_raw.is_finite() || diff_norm_raw < 0.0 {
                return Err(MarginCertError::InvalidPairwiseDiffNorm {
                    top_index: top_token,
                    rival_index: v,
                });
            }
            let diff_norm = if diff_norm_raw == 0.0 {
                0.0
            } else {
                diff_norm_raw
            };
            let err_v = if row_err_l2_upper[v] == 0.0 {
                0.0
            } else {
                f64::from(row_err_l2_upper[v])
            };
            let margin_lo = sub_down(f64::from(top_logit), f64::from(val));
            let err_sum = add_up(err_top, err_v);
            let weight_term = mul_up(err_sum, h_norm);
            let drift_term = mul_up(diff_norm, h_drift);
            let pair_bound = add_up(add_up(weight_term, drift_term), two_ulp);
            if margin_lo.is_finite() && pair_bound.is_finite() && margin_lo > pair_bound {
                zero_refinement_eliminated += 1;
                continue;
            }
        }

        witness_indices.push(v);
    }

    let certified_exact = witness_indices.is_empty();
    Ok(PairwiseWitnessCert {
        top_token,
        certified_exact,
        witness_indices,
        zero_refinement_eliminated,
    })
}

/// Select the provably BF16-exact argmax from `{top_token} U witness_indices`.
///
/// Verifies that every required candidate in `{top_token} U witness_indices` is present
/// in `exact_logits_for_candidates`, carries a finite `f32` logit, and has no conflicting
/// duplicate entries. Breaks exact ties deterministically to the smallest token index
/// (matching [`top2_finite_logits`] and [`crate::sampler::argmax_first_wins_f32`]).
///
/// Returns `None` (fail-closed) if any required candidate is missing, non-finite, or
/// duplicated with conflicting values.
#[must_use]
pub fn select_exact_from_witnesses(
    top_token: usize,
    witness_indices: &[usize],
    exact_logits_for_candidates: &[(usize, f32)],
) -> Option<usize> {
    let mut exact_map: HashMap<usize, Option<f32>> =
        HashMap::with_capacity(exact_logits_for_candidates.len());
    for &(id, val) in exact_logits_for_candidates {
        match exact_map.entry(id) {
            Entry::Vacant(slot) => {
                slot.insert(val.is_finite().then_some(val));
            }
            Entry::Occupied(mut slot) => {
                let consistent = match *slot.get() {
                    Some(prev) if val.is_finite() && prev == val => Some(prev),
                    _ => None,
                };
                slot.insert(consistent);
            }
        }
    }

    let mut best: Option<(usize, f32)> = None;
    for candidate in std::iter::once(top_token).chain(witness_indices.iter().copied()) {
        let val = (*exact_map.get(&candidate)?)?;
        best = match best {
            None => Some((candidate, val)),
            Some((best_id, best_val))
                if val > best_val || (val == best_val && candidate < best_id) =>
            {
                Some((candidate, val))
            }
            Some(prev) => Some(prev),
        };
    }

    best.map(|(id, _)| id)
}

// ── Theorem 7: Contrapositive-TopK-MoE Router Certification ───────────────────

/// Result of contrapositive MoE top-`k` router exactness certification (Theorem 7).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoeTopKCert {
    /// Deterministic top-`k` expert indices from `approx_gate_logits` (descending gate logit,
    /// tie-broken to smallest expert index).
    pub topk_indices: Vec<usize>,
    /// `true` iff `l_in > u_out`, certifying the exact BF16 top-`k` expert set equals `topk_indices`.
    pub certified_exact: bool,
    /// Sound lower bound `min_{i in S_k} sub_down(g_hat[i], b_i)` across selected experts.
    pub l_in: f64,
    /// Sound upper bound `max_{j not in S_k} add_up(g_hat[j], b_j)` across unselected experts
    /// (`-Inf` when `k == num_experts`).
    pub u_out: f64,
    /// Selected experts in `S_k` with `l_i <= u_out` that could potentially drop out of top-`k`.
    ///
    /// Every expert in `S_k \ witness_in` is provably locked IN to the exact BF16 top-`k` set.
    pub witness_in: Vec<usize>,
    /// Unselected experts outside `S_k` with `u_j >= l_in` that could potentially enter top-`k`.
    ///
    /// Every expert outside `S_k U witness_out` is provably locked OUT of the exact BF16 top-`k` set.
    pub witness_out: Vec<usize>,
}

/// Certify exact BF16 MoE top-`k` expert routing via DeMorgan contrapositive interval
/// separation (Theorem 7).
///
/// Computes a sound outward-rounded per-expert gate-logit error bound `b_e`:
///
/// ```text
/// b_e = round_up(expert_err_l2_upper[e] * input_norm_l2_upper
///              + expert_norm_l2_upper[e] * input_drift_l2_upper
///              + extra_ulp_upper)
/// ```
///
/// Let `S_k` be the deterministic top-`k` experts of `approx_gate_logits`,
/// `l_in = min_{i in S_k} sub_down(g_hat[i], b_i)`, and
/// `u_out = max_{j not in S_k} add_up(g_hat[j], b_j)` (`-Inf` when `k == E`).
/// Whenever `l_in > u_out`, every `i in S_k` strictly dominates every `j not in S_k`
/// under exact BF16 evaluation (`certified_exact = true`, zero BF16 router reads required).
/// Otherwise, refining only `witness_in U witness_out` in BF16 guarantees 100% exact top-`k`
/// expert selection because all other experts are provably locked in or out.
///
/// # Errors
/// Fails closed with [`MarginCertError`] if slice lengths mismatch, input is empty,
/// `k == 0` or `k > num_experts`, any scalar or per-expert bound is non-finite or negative,
/// any gate logit is non-finite (`NaN` or `±Inf`), or directed-rounding `f64` arithmetic overflows.
pub fn certify_moe_topk_routing(
    approx_gate_logits: &[f32],
    k: usize,
    expert_err_l2_upper: &[f32],
    expert_norm_l2_upper: &[f32],
    input_norm_l2_upper: f64,
    input_drift_l2_upper: f64,
    extra_ulp_upper: f64,
) -> Result<MoeTopKCert, MarginCertError> {
    let num_experts = approx_gate_logits.len();
    if num_experts != expert_err_l2_upper.len() || num_experts != expert_norm_l2_upper.len() {
        return Err(MarginCertError::LengthMismatch {
            logits_len: num_experts,
            err_bounds_len: expert_err_l2_upper.len(),
            norm_bounds_len: expert_norm_l2_upper.len(),
        });
    }
    if num_experts == 0 {
        return Err(MarginCertError::EmptyInput);
    }
    if k == 0 || k > num_experts {
        return Err(MarginCertError::InvalidTopK { k, num_experts });
    }
    if !input_norm_l2_upper.is_finite()
        || input_norm_l2_upper < 0.0
        || !input_drift_l2_upper.is_finite()
        || input_drift_l2_upper < 0.0
        || !extra_ulp_upper.is_finite()
        || extra_ulp_upper < 0.0
    {
        return Err(MarginCertError::InvalidScalarBound);
    }

    let x_norm = if input_norm_l2_upper == 0.0 {
        0.0
    } else {
        input_norm_l2_upper
    };
    let x_drift = if input_drift_l2_upper == 0.0 {
        0.0
    } else {
        input_drift_l2_upper
    };
    let extra_ulp = if extra_ulp_upper == 0.0 {
        0.0
    } else {
        extra_ulp_upper
    };

    let mut bounds = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let g = approx_gate_logits[e];
        if !g.is_finite() {
            return Err(MarginCertError::NonFiniteLogit { index: e });
        }
        let err = expert_err_l2_upper[e];
        let norm = expert_norm_l2_upper[e];
        if !err.is_finite() || err < 0.0 || !norm.is_finite() || norm < 0.0 {
            return Err(MarginCertError::InvalidRowBound { index: e });
        }
        let b_e = row_logit_error_upper(err, norm, x_norm, x_drift, extra_ulp)
            .ok_or(MarginCertError::ArithmeticOverflow)?;
        let g_f64 = f64::from(g);
        let lo = sub_down(g_f64, b_e);
        let hi = add_up(g_f64, b_e);
        if !lo.is_finite() || !hi.is_finite() {
            return Err(MarginCertError::ArithmeticOverflow);
        }
        bounds.push((lo, hi));
    }

    // Deterministic descending value sort with smallest-index tie-breaking (`-0.0 == +0.0`).
    let mut order: Vec<usize> = (0..num_experts).collect();
    order.sort_by(|&a, &b| {
        approx_gate_logits[b]
            .partial_cmp(&approx_gate_logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    let topk_indices = order[..k].to_vec();
    let out_indices = &order[k..];

    let l_in = topk_indices
        .iter()
        .map(|&i| bounds[i].0)
        .fold(f64::INFINITY, f64::min);
    let u_out = out_indices
        .iter()
        .map(|&j| bounds[j].1)
        .fold(f64::NEG_INFINITY, f64::max);

    if l_in > u_out {
        Ok(MoeTopKCert {
            topk_indices,
            certified_exact: true,
            l_in,
            u_out,
            witness_in: Vec::new(),
            witness_out: Vec::new(),
        })
    } else {
        let witness_in = topk_indices
            .iter()
            .copied()
            .filter(|&i| bounds[i].0 <= u_out)
            .collect();
        let witness_out = out_indices
            .iter()
            .copied()
            .filter(|&j| bounds[j].1 >= l_in)
            .collect();
        Ok(MoeTopKCert {
            topk_indices,
            certified_exact: false,
            l_in,
            u_out,
            witness_in,
            witness_out,
        })
    }
}

// ── Theorem 8: Strong-Inductive Stride-W Layer Error Propagation ──────────────

/// Per-block strong-inductive transition, injection, and curvature certificate for
/// stride-`W` Duhamel block composition (Theorem 8).
///
/// Captures the exact composed transition spectral norm `psi_b >= ||prod_{j in b} A_j||_2`
/// across a stride-`W` block of Transformer layers (avoiding the pessimistic 1-step
/// Bernoulli product `prod_{j in b} (1 + L_j)`), together with intra-block quantization
/// error injection and the second-order Taylor remainder curvature bound `H_b`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrideBlockCert {
    /// Sound upper bound on the composed stride-`W` transition spectral norm `||prod_{j in b} A_j||_2`.
    pub composed_transition_norm_upper: f64,
    /// Sound upper bound on quantization error injected within block `b` (propagated to block exit).
    pub intra_block_injection_upper: f64,
    /// Sound upper bound `H_b` on the block's second-derivative curvature norm for `0.5 * H_b * delta^2`.
    pub quadratic_curvature_upper: f64,
}

impl StrideBlockCert {
    fn is_valid(&self) -> bool {
        self.composed_transition_norm_upper.is_finite()
            && self.composed_transition_norm_upper >= 0.0
            && self.intra_block_injection_upper.is_finite()
            && self.intra_block_injection_upper >= 0.0
            && self.quadratic_curvature_upper.is_finite()
            && self.quadratic_curvature_upper >= 0.0
    }
}

/// Propagate a residual-stream Euclidean drift upper bound across stride-`W` composed
/// layer blocks via strong induction (Theorem 8).
///
/// Applies the strictly outward-rounded `f64` block recurrence:
///
/// ```text
/// delta_{b+1} = round_up(psi_b * delta_b + inj_b + 0.5 * curv_b * delta_b^2)
/// ```
///
/// Returns `None` (fail-closed) if `initial_drift_upper` or any block parameter is
/// non-finite or negative, or if any intermediate or output bound overflows `f64`.
#[must_use]
pub fn propagate_stride_w_error_upper(
    initial_drift_upper: f64,
    blocks: &[StrideBlockCert],
) -> Option<f64> {
    if !initial_drift_upper.is_finite() || initial_drift_upper < 0.0 {
        return None;
    }

    let mut delta = if initial_drift_upper == 0.0 {
        0.0
    } else {
        initial_drift_upper
    };

    for block in blocks {
        if !block.is_valid() {
            return None;
        }
        let psi = if block.composed_transition_norm_upper == 0.0 {
            0.0
        } else {
            block.composed_transition_norm_upper
        };
        let inj = if block.intra_block_injection_upper == 0.0 {
            0.0
        } else {
            block.intra_block_injection_upper
        };
        let curv = if block.quadratic_curvature_upper == 0.0 {
            0.0
        } else {
            block.quadratic_curvature_upper
        };

        let linear = mul_up(psi, delta);
        let quad = if curv == 0.0 || delta == 0.0 {
            0.0
        } else {
            let half_curv = mul_up(0.5, curv);
            let delta_sq = mul_up(delta, delta);
            mul_up(half_curv, delta_sq)
        };
        let next = add_up(add_up(linear, inj), quad);
        if !next.is_finite() || next < 0.0 {
            return None;
        }
        delta = next;
    }

    Some(delta)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LayerDriftEnvelope>();
    assert_send_sync::<FinalNormEnvelope>();
    assert_send_sync::<LmHeadDriftEnvelope>();
    assert_send_sync::<SandwichLayerDriftEnvelope>();
    assert_send_sync::<LogitSoftcapEnvelope>();
    assert_send_sync::<CertifiedMarginProfile>();
    assert_send_sync::<MarginCertDecision>();
    assert_send_sync::<BatchMarginTracker>();
    assert_send_sync::<MarginCertError>();
    assert_send_sync::<PairwiseWitnessCert>();
    assert_send_sync::<MoeTopKCert>();
    assert_send_sync::<StrideBlockCert>();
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

    fn sigmoid_exact(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu_exact(x: f64) -> f64 {
        x * sigmoid_exact(x)
    }

    fn centered_rmsnorm_exact(x: &[f64], w_delta: &[f64], eps: f64) -> Vec<f64> {
        let w_eff: Vec<f64> = w_delta.iter().map(|&w| 1.0 + w).collect();
        rmsnorm_exact(x, &w_eff, eps)
    }

    fn softcap_exact(z: f64, sc: &LogitSoftcapEnvelope) -> f64 {
        sc.cap * (sc.pre_scale * z / sc.cap).tanh()
    }

    #[test]
    fn div_down_encloses_exact_values_and_preserves_zero() {
        assert_eq!(div_down(0.0, 5.0), 0.0);
        assert_eq!(div_down(0.0, -5.0), 0.0);

        let one_third_down = div_down(1.0, 3.0);
        let one_third_up = div_up(1.0, 3.0);
        assert!(one_third_down < 1.0 / 3.0);
        assert!(one_third_down < one_third_up);
        assert!(mul_down(3.0, one_third_down) < 1.0);

        // Non-finite and division-by-zero propagation
        assert!(div_down(f64::NAN, 2.0).is_nan());
        assert!(div_down(1.0, f64::NAN).is_nan());
        assert_eq!(div_down(f64::INFINITY, 2.0), f64::INFINITY);
        assert_eq!(div_down(f64::NEG_INFINITY, 2.0), f64::NEG_INFINITY);
        assert!(div_down(1.0, 0.0).is_infinite());
        assert!(div_down(0.0, 0.0).is_nan());

        // Finite overflow stays sound
        assert_eq!(div_down(f64::MAX, 0.5), f64::MAX);
        assert_eq!(div_down(-f64::MAX, 0.5), f64::NEG_INFINITY);

        // Subnormal positive underflow stays <= true value
        let tiny = f64::MIN_POSITIVE;
        assert!(div_down(tiny, 1e20) <= tiny / 1e20);
    }

    #[test]
    fn sandwich_layer_error_upper_handles_gating_sphere_cap_and_fail_closed() {
        let base = SandwichLayerDriftEnvelope {
            hidden_dim: 16,
            pre_eps: 1e-5,
            post_eps: 1e-8,
            pre_attn_norm_weight_inf_upper: 1.2,
            pre_attn_input_norm_lower: 4.0,
            attn_spectral_upper: 1.5,
            attn_drift_spectral_upper: 1e-4,
            attn_gated: true,
            attn_gate_drift_upper: 0.0,
            post_attn_norm_weight_inf_upper: 1.1,
            post_attn_input_norm_lower: 2.0,
            pre_ffn_norm_weight_inf_upper: 1.2,
            pre_ffn_input_norm_lower: 4.0,
            ffn_spectral_upper: 1.8,
            ffn_drift_spectral_upper: 1e-4,
            post_ffn_norm_weight_inf_upper: 1.1,
            post_ffn_input_norm_lower: 2.0,
        };

        // Exact zero drift + zero input error stays exact 0.0
        let mut zero_drift = base;
        zero_drift.attn_drift_spectral_upper = 0.0;
        zero_drift.ffn_drift_spectral_upper = 0.0;
        assert_eq!(
            propagate_sandwich_layer_error_upper(0.0, &zero_drift),
            Some(0.0)
        );

        // Gated sigmoid 0.25 Lipschitz drift strictly increases bound when attn_gated == true
        let ungated = SandwichLayerDriftEnvelope {
            attn_gated: false,
            attn_gate_drift_upper: 0.02,
            ..base
        };
        let gated_no_drift = base;
        let gated_with_drift = SandwichLayerDriftEnvelope {
            attn_gated: true,
            attn_gate_drift_upper: 0.02,
            ..base
        };
        let d_ungated = propagate_sandwich_layer_error_upper(1e-3, &ungated)
            .expect("valid ungated layer must succeed");
        let d_gated_zero = propagate_sandwich_layer_error_upper(1e-3, &gated_no_drift)
            .expect("valid gated zero-drift layer must succeed");
        let d_gated_pos = propagate_sandwich_layer_error_upper(1e-3, &gated_with_drift)
            .expect("valid gated drift layer must succeed");
        assert_eq!(d_ungated, d_gated_zero);
        assert!(d_gated_pos > d_gated_zero);

        // Post-norm global sphere-diameter cap keeps 52 deep layers strictly linearly bounded
        let mut high_gain = base;
        high_gain.attn_spectral_upper = 10.0;
        high_gain.ffn_spectral_upper = 10.0;
        high_gain.post_attn_input_norm_lower = 0.1;
        high_gain.post_ffn_input_norm_lower = 0.1;

        let mut sandwich_delta = 0.05;
        for _ in 0..52 {
            sandwich_delta = propagate_sandwich_layer_error_upper(sandwich_delta, &high_gain)
                .expect("52-layer sandwich stack must stay finite");
        }
        // Per-layer maximum residual increment is strictly capped by
        // 2 * sqrt(d) * (w_post_attn + w_post_ffn) = 2 * 4 * (1.1 + 1.1) = 17.6
        let linear_ceiling = 0.05 + 52.0 * (2.0 * 4.0 * 2.2) * 1.001;
        assert!(
            sandwich_delta <= linear_ceiling,
            "52-layer sandwich bound {sandwich_delta} exceeded linear sphere-diameter cap {linear_ceiling}"
        );

        // Fail-closed invalid inputs
        assert_eq!(propagate_sandwich_layer_error_upper(-1e-6, &base), None);
        assert_eq!(propagate_sandwich_layer_error_upper(f64::NAN, &base), None);
        assert_eq!(
            propagate_sandwich_layer_error_upper(f64::INFINITY, &base),
            None
        );

        let mut bad_dim = base;
        bad_dim.hidden_dim = 0;
        assert_eq!(propagate_sandwich_layer_error_upper(0.0, &bad_dim), None);

        let mut bad_gate_nan = base;
        bad_gate_nan.attn_gated = false;
        bad_gate_nan.attn_gate_drift_upper = f64::NAN;
        assert_eq!(
            propagate_sandwich_layer_error_upper(0.0, &bad_gate_nan),
            None
        );

        let mut zero_norm_zero_eps = base;
        zero_norm_zero_eps.pre_eps = 0.0;
        zero_norm_zero_eps.pre_attn_input_norm_lower = 0.0;
        assert_eq!(
            propagate_sandwich_layer_error_upper(0.0, &zero_norm_zero_eps),
            None
        );

        // Huge finite branch gain (1e300) is still safely clamped by Post-RMSNorm sphere diameter
        let mut huge_finite = base;
        huge_finite.attn_spectral_upper = 1e300;
        huge_finite.attn_drift_spectral_upper = 1e300;
        let clamped = propagate_sandwich_layer_error_upper(1.0, &huge_finite)
            .expect("finite branch error must be clamped by post-norm sphere diameter");
        assert!(clamped <= 1.0 + 2.0 * 4.0 * 2.2 * 1.001);

        // True f64 overflow in branch arithmetic or residual addition fails closed to None
        let mut overflowing = base;
        overflowing.attn_spectral_upper = 1e308;
        overflowing.attn_drift_spectral_upper = 1e308;
        assert_eq!(
            propagate_sandwich_layer_error_upper(1.0, &overflowing),
            None
        );
        assert_eq!(propagate_sandwich_layer_error_upper(f64::MAX, &base), None);
    }

    #[test]
    fn muse_glimmer_52_layer_sandwich_norm_empirical_simulation() {
        let mut rng = SplitMix64(0x1530_b052_cafe_a11e);
        let d = 8usize;
        let ffn_dim = 12usize;
        let vocab = 16usize;
        let num_layers = 52usize;
        let pre_eps = 1e-5_f64;
        let post_eps = 1e-8_f64;
        let softcap = LogitSoftcapEnvelope::muse_glimmer_1_5();

        for trial in 0..50 {
            let mut h_bf16: Vec<f64> = (0..d).map(|_| rng.next_signed() * 2.0 + 0.3).collect();
            let h0_err: Vec<f64> = (0..d).map(|_| rng.next_signed() * 1e-5).collect();
            let mut h_quant: Vec<f64> = h_bf16
                .iter()
                .zip(h0_err.iter())
                .map(|(a, b)| a + b)
                .collect();
            let initial_delta_upper = l2_diff(&h_quant, &h_bf16).next_up();

            let mut layers = Vec::with_capacity(num_layers);
            let mut running_delta = initial_delta_upper;

            for layer_idx in 0..num_layers {
                // 4 centered (1 + w) RMSNorms per Muse Glimmer 1.5 layer
                let w_pre_attn: Vec<f64> = (0..d).map(|_| rng.next_signed() * 0.15).collect();
                let w_post_attn: Vec<f64> = (0..d).map(|_| rng.next_signed() * 0.15).collect();
                let w_pre_ffn: Vec<f64> = (0..d).map(|_| rng.next_signed() * 0.15).collect();
                let w_post_ffn: Vec<f64> = (0..d).map(|_| rng.next_signed() * 0.15).collect();

                let pre_attn_w_inf = w_pre_attn
                    .iter()
                    .map(|&w| (1.0 + w).abs())
                    .fold(0.0_f64, f64::max)
                    .next_up();
                let post_attn_w_inf = w_post_attn
                    .iter()
                    .map(|&w| (1.0 + w).abs())
                    .fold(0.0_f64, f64::max)
                    .next_up();
                let pre_ffn_w_inf = w_pre_ffn
                    .iter()
                    .map(|&w| (1.0 + w).abs())
                    .fold(0.0_f64, f64::max)
                    .next_up();
                let post_ffn_w_inf = w_post_ffn
                    .iter()
                    .map(|&w| (1.0 + w).abs())
                    .fold(0.0_f64, f64::max)
                    .next_up();

                // Attention weights + sigmoid gate weights (BF16 vs perturbed quantized)
                let attn_b: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 0.08).collect())
                    .collect();
                let d_attn: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 2e-5).collect())
                    .collect();
                let attn_q: Vec<Vec<f64>> = attn_b
                    .iter()
                    .zip(d_attn.iter())
                    .map(|(r, dr)| r.iter().zip(dr.iter()).map(|(x, y)| x + y).collect())
                    .collect();

                let gate_b: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 0.08).collect())
                    .collect();
                let d_gate: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 2e-5).collect())
                    .collect();
                let gate_q: Vec<Vec<f64>> = gate_b
                    .iter()
                    .zip(d_gate.iter())
                    .map(|(r, dr)| r.iter().zip(dr.iter()).map(|(x, y)| x + y).collect())
                    .collect();

                // SwiGLU FFN weights: W_down(SiLU(W_gate * u) * (W_up * u))
                let wg_b: Vec<Vec<f64>> = (0..ffn_dim)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 0.08).collect())
                    .collect();
                let d_wg: Vec<Vec<f64>> = (0..ffn_dim)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 2e-5).collect())
                    .collect();
                let wg_q: Vec<Vec<f64>> = wg_b
                    .iter()
                    .zip(d_wg.iter())
                    .map(|(r, dr)| r.iter().zip(dr.iter()).map(|(x, y)| x + y).collect())
                    .collect();

                let wu_b: Vec<Vec<f64>> = (0..ffn_dim)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 0.08).collect())
                    .collect();
                let d_wu: Vec<Vec<f64>> = (0..ffn_dim)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 2e-5).collect())
                    .collect();
                let wu_q: Vec<Vec<f64>> = wu_b
                    .iter()
                    .zip(d_wu.iter())
                    .map(|(r, dr)| r.iter().zip(dr.iter()).map(|(x, y)| x + y).collect())
                    .collect();

                let wd_b: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..ffn_dim).map(|_| rng.next_signed() * 0.08).collect())
                    .collect();
                let d_wd: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..ffn_dim).map(|_| rng.next_signed() * 2e-5).collect())
                    .collect();
                let wd_q: Vec<Vec<f64>> = wd_b
                    .iter()
                    .zip(d_wd.iter())
                    .map(|(r, dr)| r.iter().zip(dr.iter()).map(|(x, y)| x + y).collect())
                    .collect();

                // ── Forward Pass: Attention Sublayer ──
                let pre_attn_norm_q = l2_norm(&h_quant);
                let u_attn_b = centered_rmsnorm_exact(&h_bf16, &w_pre_attn, pre_eps);
                let u_attn_q = centered_rmsnorm_exact(&h_quant, &w_pre_attn, pre_eps);

                let a_b = matvec(&attn_b, &u_attn_b);
                let a_q = matvec(&attn_q, &u_attn_q);
                let g_b = matvec(&gate_b, &u_attn_b);
                let g_q = matvec(&gate_q, &u_attn_q);

                let y_attn_b: Vec<f64> = a_b
                    .iter()
                    .zip(g_b.iter())
                    .map(|(&ai, &gi)| sigmoid_exact(gi) * ai)
                    .collect();
                let y_attn_q: Vec<f64> = a_q
                    .iter()
                    .zip(g_q.iter())
                    .map(|(&ai, &gi)| sigmoid_exact(gi) * ai)
                    .collect();
                let post_attn_in_norm_q = l2_norm(&y_attn_q);

                let p_attn_b = centered_rmsnorm_exact(&y_attn_b, &w_post_attn, post_eps);
                let p_attn_q = centered_rmsnorm_exact(&y_attn_q, &w_post_attn, post_eps);
                for i in 0..d {
                    h_bf16[i] += p_attn_b[i];
                    h_quant[i] += p_attn_q[i];
                }

                // ── Forward Pass: SwiGLU FFN Sublayer ──
                let pre_ffn_norm_q = l2_norm(&h_quant);
                let u_ffn_b = centered_rmsnorm_exact(&h_bf16, &w_pre_ffn, pre_eps);
                let u_ffn_q = centered_rmsnorm_exact(&h_quant, &w_pre_ffn, pre_eps);

                let fg_b = matvec(&wg_b, &u_ffn_b);
                let fu_b = matvec(&wu_b, &u_ffn_b);
                let act_b: Vec<f64> = fg_b
                    .iter()
                    .zip(fu_b.iter())
                    .map(|(&g, &u)| silu_exact(g) * u)
                    .collect();
                let y_ffn_b = matvec(&wd_b, &act_b);

                let fg_q = matvec(&wg_q, &u_ffn_q);
                let fu_q = matvec(&wu_q, &u_ffn_q);
                let act_q: Vec<f64> = fg_q
                    .iter()
                    .zip(fu_q.iter())
                    .map(|(&g, &u)| silu_exact(g) * u)
                    .collect();
                let y_ffn_q = matvec(&wd_q, &act_q);
                let post_ffn_in_norm_q = l2_norm(&y_ffn_q);

                let p_ffn_b = centered_rmsnorm_exact(&y_ffn_b, &w_post_ffn, post_eps);
                let p_ffn_q = centered_rmsnorm_exact(&y_ffn_q, &w_post_ffn, post_eps);
                for i in 0..d {
                    h_bf16[i] += p_ffn_b[i];
                    h_quant[i] += p_ffn_q[i];
                }

                // ── Sound analytical bounds for SwiGLU and Gated Attention ──
                let r_pre_attn = rmsnorm_sphere_radius_upper(d, pre_attn_w_inf).unwrap();
                let pre_attn_seg_lo =
                    sub_down(pre_attn_norm_q.next_down().max(0.0), running_delta).max(0.0);
                let l_pre_attn =
                    rmsnorm_jacobian_upper(d, pre_attn_seg_lo, pre_eps, pre_attn_w_inf).unwrap();
                let delta_u_attn_bound =
                    mul_up(l_pre_attn, running_delta).min(mul_up(2.0, r_pre_attn));
                let gate_drift_bound = (frobenius_norm(&d_gate) * r_pre_attn
                    + frobenius_norm(&gate_b) * delta_u_attn_bound)
                    * (1.0 + 1e-12);

                let r_pre_ffn = rmsnorm_sphere_radius_upper(d, pre_ffn_w_inf).unwrap();
                let n_wg_b = frobenius_norm(&wg_b);
                let n_wu_b = frobenius_norm(&wu_b);
                let n_wd_b = frobenius_norm(&wd_b);
                let n_wg_q = frobenius_norm(&wg_q);
                let n_wu_q = frobenius_norm(&wu_q);
                let n_dwg = frobenius_norm(&d_wg);
                let n_dwu = frobenius_norm(&d_wu);
                let n_dwd = frobenius_norm(&d_wd);

                // |SiLU'(x)| <= 1.1 and |SiLU(x)| <= |x| everywhere => exact Lipschitz & drift bounds on ||u|| <= R
                let ffn_spectral_upper =
                    (2.1 * r_pre_ffn * n_wd_b * n_wg_b * n_wu_b) * (1.0 + 1e-12);
                let ffn_drift_spectral_upper = (n_dwd * n_wg_q * n_wu_q
                    + n_wd_b * (1.1 * n_dwg * n_wu_q + n_wg_b * n_dwu))
                    * r_pre_ffn
                    * (1.0 + 1e-12);

                let env = SandwichLayerDriftEnvelope {
                    hidden_dim: d,
                    pre_eps,
                    post_eps,
                    pre_attn_norm_weight_inf_upper: pre_attn_w_inf,
                    pre_attn_input_norm_lower: pre_attn_norm_q.next_down().max(0.0),
                    attn_spectral_upper: frobenius_norm(&attn_b) * (1.0 + 1e-12),
                    attn_drift_spectral_upper: frobenius_norm(&d_attn) * (1.0 + 1e-12),
                    attn_gated: true,
                    attn_gate_drift_upper: gate_drift_bound,
                    post_attn_norm_weight_inf_upper: post_attn_w_inf,
                    post_attn_input_norm_lower: post_attn_in_norm_q.next_down().max(0.0),
                    pre_ffn_norm_weight_inf_upper: pre_ffn_w_inf,
                    pre_ffn_input_norm_lower: pre_ffn_norm_q.next_down().max(0.0),
                    ffn_spectral_upper,
                    ffn_drift_spectral_upper,
                    post_ffn_norm_weight_inf_upper: post_ffn_w_inf,
                    post_ffn_input_norm_lower: post_ffn_in_norm_q.next_down().max(0.0),
                };

                running_delta = propagate_sandwich_layer_error_upper(running_delta, &env)
                    .expect("sandwich layer propagation must succeed");
                let empirical_layer_err = l2_diff(&h_quant, &h_bf16);
                assert!(
                    empirical_layer_err <= running_delta,
                    "trial {trial} layer {layer_idx}: empirical l2 error {empirical_layer_err} exceeded sandwich bound {running_delta}"
                );
                layers.push(env);
            }

            // Final centered RMSNorm + LM Head + Muse Glimmer 1.5 Logit Softcap
            let w_final: Vec<f64> = (0..d).map(|_| rng.next_signed() * 0.15).collect();
            let w_final_inf = w_final
                .iter()
                .map(|&w| (1.0 + w).abs())
                .fold(0.0_f64, f64::max)
                .next_up();
            let head_b: Vec<Vec<f64>> = (0..vocab)
                .map(|_| (0..d).map(|_| rng.next_signed() * 0.25).collect())
                .collect();
            let d_head: Vec<Vec<f64>> = (0..vocab)
                .map(|_| (0..d).map(|_| rng.next_signed() * 2e-5).collect())
                .collect();
            let head_q: Vec<Vec<f64>> = head_b
                .iter()
                .zip(d_head.iter())
                .map(|(r, dr)| r.iter().zip(dr.iter()).map(|(x, y)| x + y).collect())
                .collect();

            let final_norm_q = l2_norm(&h_quant);
            let u_final_b = centered_rmsnorm_exact(&h_bf16, &w_final, pre_eps);
            let u_final_q = centered_rmsnorm_exact(&h_quant, &w_final, pre_eps);
            let raw_logits_b = matvec(&head_b, &u_final_b);
            let raw_logits_q = matvec(&head_q, &u_final_q);
            let capped_logits_b: Vec<f64> = raw_logits_b
                .iter()
                .map(|&z| softcap_exact(z, &softcap))
                .collect();
            let capped_logits_q: Vec<f64> = raw_logits_q
                .iter()
                .map(|&z| softcap_exact(z, &softcap))
                .collect();

            let head_op_2_inf = head_b
                .iter()
                .map(|row| l2_norm(row))
                .fold(0.0_f64, f64::max)
                .next_up();
            let head_drift_2_inf = d_head
                .iter()
                .map(|row| l2_norm(row))
                .fold(0.0_f64, f64::max)
                .next_up();

            let final_norm = FinalNormEnvelope {
                hidden_dim: d,
                weight_inf_upper: w_final_inf,
                eps: pre_eps,
                x_norm_lower: final_norm_q.next_down().max(0.0),
                x_norm_upper: final_norm_q.next_up(),
            };
            let lm_head = LmHeadDriftEnvelope {
                lm_head_drift_upper: head_drift_2_inf,
                lm_head_op_norm_upper: head_op_2_inf,
                higham_ulp_margin: 1e-12,
                input_norm_upper: 0.0,
                final_norm: None,
            };

            let b_raw = propagate_sandwich_stack_logit_error_upper(
                initial_delta_upper,
                &layers,
                Some(&final_norm),
                &lm_head,
                None,
            )
            .expect("raw sandwich stack propagation must succeed");
            let b_cap = propagate_sandwich_stack_logit_error_upper(
                initial_delta_upper,
                &layers,
                Some(&final_norm),
                &lm_head,
                Some(&softcap),
            )
            .expect("softcapped sandwich stack propagation must succeed");

            let empirical_raw_linf = raw_logits_q
                .iter()
                .zip(raw_logits_b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let empirical_cap_linf = capped_logits_q
                .iter()
                .zip(capped_logits_b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);

            assert!(
                empirical_raw_linf <= b_raw,
                "trial {trial}: empirical raw logit l_inf {empirical_raw_linf} exceeded B_raw {b_raw}"
            );
            assert!(
                empirical_cap_linf <= b_cap,
                "trial {trial}: empirical softcapped logit l_inf {empirical_cap_linf} exceeded B_cap {b_cap}"
            );
            assert!(
                b_cap < b_raw / 5.0,
                "trial {trial}: Muse Glimmer softcap must contract error by >5x (b_raw={b_raw}, b_cap={b_cap})"
            );
        }
    }

    #[test]
    fn logit_softcap_muse_glimmer_contraction_and_1000_interval_local_sech2_soundness() {
        let mg = LogitSoftcapEnvelope::muse_glimmer_1_5();
        assert_eq!(mg.cap, 20.0);
        assert_eq!(mg.pre_scale, 0.196_116_135_138_184_04);

        let global_lip = mg
            .global_lipschitz_upper()
            .expect("Muse Glimmer softcap must have valid global Lipschitz bound");
        let contraction_ratio = 1.0 / global_lip;
        assert!(
            contraction_ratio > 5.09 && contraction_ratio < 5.11,
            "expected ~5.1x contraction for Muse Glimmer 1.5, got {contraction_ratio}"
        );

        let gemma = LogitSoftcapEnvelope::gemma_4();
        assert_eq!(gemma.global_lipschitz_upper(), Some(1.0));

        // Fail-closed invalid envelopes & intervals
        let invalid_envs = [
            LogitSoftcapEnvelope {
                cap: 0.0,
                pre_scale: 0.2,
            },
            LogitSoftcapEnvelope {
                cap: -20.0,
                pre_scale: 0.2,
            },
            LogitSoftcapEnvelope {
                cap: f64::NAN,
                pre_scale: 0.2,
            },
            LogitSoftcapEnvelope {
                cap: f64::INFINITY,
                pre_scale: 0.2,
            },
            LogitSoftcapEnvelope {
                cap: 20.0,
                pre_scale: 0.0,
            },
            LogitSoftcapEnvelope {
                cap: 20.0,
                pre_scale: -0.1,
            },
            LogitSoftcapEnvelope {
                cap: 20.0,
                pre_scale: f64::NAN,
            },
        ];
        for bad in invalid_envs {
            assert_eq!(bad.global_lipschitz_upper(), None);
            assert_eq!(bad.local_lipschitz_upper(-1.0, 1.0), None);
        }
        assert_eq!(mg.local_lipschitz_upper(5.0, 4.0), None);
        assert_eq!(mg.local_lipschitz_upper(f64::NAN, 1.0), None);
        assert_eq!(mg.local_lipschitz_upper(1.0, f64::INFINITY), None);

        // 1,000 randomized intervals across negative, positive, zero-crossing, and extreme regimes
        let mut rng = SplitMix64(0x5ec4_2000_1000_0001);
        let mut strictly_tighter_count = 0usize;
        let mut zero_crossing_count = 0usize;
        let mut negative_only_count = 0usize;
        let mut positive_only_count = 0usize;

        for idx in 0..1000 {
            let (z_lo, z_hi) = match idx % 5 {
                // Strictly positive away from 0
                0 => {
                    let a = 1.0 + rng.next_signed().abs() * 400.0;
                    let width = rng.next_signed().abs() * 200.0;
                    positive_only_count += 1;
                    (a, a + width)
                }
                // Strictly negative away from 0
                1 => {
                    let b = -(1.0 + rng.next_signed().abs() * 400.0);
                    let width = rng.next_signed().abs() * 200.0;
                    negative_only_count += 1;
                    (b - width, b)
                }
                // Zero-crossing
                2 => {
                    let lo = -(rng.next_signed().abs() * 200.0);
                    let hi = rng.next_signed().abs() * 200.0;
                    zero_crossing_count += 1;
                    (lo, hi)
                }
                // Close to zero (both signs)
                3 => {
                    let a = rng.next_signed() * 5.0;
                    let b = rng.next_signed() * 5.0;
                    (a.min(b), a.max(b))
                }
                // Extreme saturation regime (tests exp underflow safety)
                _ => {
                    let scale = if idx % 2 == 0 { 1.0 } else { -1.0 };
                    let a = scale * (500.0 + rng.next_signed().abs() * 1e6);
                    let b = a + scale * (10.0 + rng.next_signed().abs() * 1e4);
                    (a.min(b), a.max(b))
                }
            };

            let local_lip = mg
                .local_lipschitz_upper(z_lo, z_hi)
                .expect("valid finite interval must yield local Lipschitz bound");
            assert!(
                local_lip <= global_lip,
                "interval [{z_lo}, {z_hi}]: local {local_lip} exceeded global {global_lip}"
            );
            if local_lip < global_lip {
                strictly_tighter_count += 1;
            }

            // Analytical supremum of s * sech^2(s * z / c) on [z_lo, z_hi]
            let true_sup = if z_lo <= 0.0 && z_hi >= 0.0 {
                mg.pre_scale
            } else {
                let a_min = z_lo.abs().min(z_hi.abs());
                let u = mg.pre_scale * a_min / mg.cap;
                let cosh_u = u.cosh();
                if cosh_u.is_finite() {
                    mg.pre_scale / (cosh_u * cosh_u)
                } else {
                    0.0
                }
            };
            assert!(
                local_lip >= true_sup,
                "interval [{z_lo}, {z_hi}]: local bound {local_lip} fell below analytical sup {true_sup}"
            );

            // Empirical secants inside [z_lo, z_hi]
            let span = z_hi - z_lo;
            if span > 1e-9 && span.is_finite() {
                for s_idx in 0..8 {
                    let t1 = (s_idx as f64) / 8.0;
                    let t2 = ((s_idx + 1) as f64) / 8.0;
                    let za = z_lo + span * t1;
                    let zb = z_lo + span * t2;
                    let secant =
                        (softcap_exact(zb, &mg) - softcap_exact(za, &mg)).abs() / (zb - za).abs();
                    assert!(
                        secant <= local_lip,
                        "interval [{z_lo}, {z_hi}]: secant {secant} between {za} and {zb} exceeded {local_lip}"
                    );
                }
            }
        }

        assert!(positive_only_count >= 200);
        assert!(negative_only_count >= 200);
        assert!(zero_crossing_count >= 200);
        assert!(
            strictly_tighter_count >= 400,
            "local sech^2 bound must strictly tighten away from zero (got {strictly_tighter_count})"
        );
    }

    #[test]
    fn adversarial_brute_force_400_trials_softcapped_argmax_never_flips() {
        let mut rng = SplitMix64(0x911a_0400_50f7_ca99);
        let sc = LogitSoftcapEnvelope::muse_glimmer_1_5();
        let global_lip = sc.global_lipschitz_upper().unwrap();

        let mut certified_cases = 0usize;
        let mut refinement_cases = 0usize;
        let mut local_tightened_wins = 0usize;

        for trial in 0..400 {
            let vocab = 24usize;
            let mut y_q = vec![0.0_f32; vocab];

            match trial % 4 {
                // Regime 0: high-magnitude positive top-2 with zero & negative distractors
                0 => {
                    for slot in &mut y_q {
                        *slot = (rng.next_signed() * 14.0) as f32;
                    }
                    y_q[0] = 0.0; // distractor right at peak derivative z = 0!
                    y_q[1] = -18.5;
                    let base = 16.5 + rng.next_signed().abs() * 2.5;
                    let gap = 0.25 + rng.next_signed().abs() * 0.7;
                    y_q[2] = (base + gap).min(19.9) as f32;
                    y_q[3] = base as f32;
                }
                // Regime 1: high-magnitude negative top-2 (all logits strongly negative)
                1 => {
                    for slot in &mut y_q {
                        *slot = (-19.5 + rng.next_signed().abs() * 1.5) as f32;
                    }
                    let top2 = -18.0 - rng.next_signed().abs() * 1.0;
                    let gap = 0.25 + rng.next_signed().abs() * 0.8;
                    y_q[4] = (top2 + gap).min(-15.5) as f32;
                    y_q[5] = top2 as f32;
                }
                // Regime 2: centered around 0 (global Lipschitz regime)
                2 => {
                    for slot in &mut y_q {
                        *slot = (rng.next_signed() * 10.0) as f32;
                    }
                }
                // Regime 3: includes grammar-masked -Inf tokens
                _ => {
                    for (j, slot) in y_q.iter_mut().enumerate() {
                        if j % 3 == 0 {
                            *slot = f32::NEG_INFINITY;
                        } else {
                            *slot = (rng.next_signed() * 18.0) as f32;
                        }
                    }
                }
            }

            let (top1_id, top1_cap, top2_cap) =
                top2_finite_logits(&y_q).expect("trial logits must have >= 2 finite entries");
            assert_eq!(top1_id, argmax_first_wins_f32(&y_q));

            // Exact raw logits corresponding to the observed f32 softcapped logits
            let z_q: Vec<f64> = y_q
                .iter()
                .map(|&y| {
                    if y == f32::NEG_INFINITY {
                        f64::NEG_INFINITY
                    } else {
                        (sc.cap / sc.pre_scale) * (f64::from(y) / sc.cap).atanh()
                    }
                })
                .collect();

            let raw_half_margin = (z_q[top1_id as usize]
                - z_q
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j as u32 != top1_id)
                    .map(|(_, &z)| z)
                    .fold(f64::NEG_INFINITY, f64::max))
                * 0.5;
            let cap_margin = f64::from(top1_cap) - f64::from(top2_cap);

            // Span below global threshold, between global & local thresholds, and above true raw half-margin
            let b_raw = match (trial / 4) % 4 {
                0 => (cap_margin / (2.0 * global_lip) * 0.5).max(0.0),
                1 => (cap_margin / (2.0 * global_lip) * 1.4).max(0.0),
                2 => (raw_half_margin * 0.65).max(0.0),
                _ => (raw_half_margin * 1.25).max(0.0),
            };

            let decision = certify_softcapped_greedy_argmax(&y_q, b_raw, &sc);
            match decision {
                MarginCertDecision::CertifiedBf16Exact {
                    token_id,
                    error_radius_upper,
                    ..
                } => {
                    certified_cases += 1;
                    assert_eq!(token_id, top1_id);
                    if cap_margin <= 2.0 * global_lip * b_raw {
                        local_tightened_wins += 1;
                        assert!(error_radius_upper < mul_up(global_lip, b_raw));
                    }

                    // 1. Worst-case adversarial raw perturbation: -B_raw on top1, +B_raw on ALL others
                    let top1_raw_worst = z_q[top1_id as usize] - b_raw;
                    let top1_cap_worst = softcap_exact(top1_raw_worst, &sc);
                    for (j, &zj) in z_q.iter().enumerate() {
                        if j as u32 == top1_id || zj == f64::NEG_INFINITY {
                            continue;
                        }
                        let chall_raw_worst = zj + b_raw;
                        let chall_cap_worst = softcap_exact(chall_raw_worst, &sc);
                        assert!(
                            top1_raw_worst > chall_raw_worst,
                            "trial {trial}: worst-case raw perturbation flipped certified argmax (top1={top1_raw_worst}, chall={chall_raw_worst}, b_raw={b_raw})"
                        );
                        assert!(
                            top1_cap_worst > chall_cap_worst,
                            "trial {trial}: worst-case softcapped perturbation flipped certified argmax"
                        );
                    }

                    // 2. 32 random bounded raw perturbations |delta_j| <= B_raw
                    for _ in 0..32 {
                        let mut best_idx = 0usize;
                        let mut best_cap = f64::NEG_INFINITY;
                        for (j, &zj) in z_q.iter().enumerate() {
                            if zj == f64::NEG_INFINITY {
                                continue;
                            }
                            let capped = softcap_exact(zj + rng.next_signed() * b_raw, &sc);
                            if capped > best_cap {
                                best_cap = capped;
                                best_idx = j;
                            }
                        }
                        assert_eq!(
                            best_idx as u32, top1_id,
                            "trial {trial}: random raw perturbation flipped certified argmax"
                        );
                    }
                }
                MarginCertDecision::NeedsRefinement { .. } => {
                    refinement_cases += 1;
                }
                MarginCertDecision::Uncertifiable => {
                    panic!("valid finite trial {trial} must not be Uncertifiable");
                }
            }
        }

        // Anti-vacuity checks
        assert!(certified_cases > 100, "certified_cases={certified_cases}");
        assert!(
            refinement_cases > 100,
            "refinement_cases={refinement_cases}"
        );
        assert!(
            local_tightened_wins > 20,
            "local sech^2 tightening must certify cases beyond global bound (got {local_tightened_wins})"
        );

        // Fail-closed cases for certify_softcapped_greedy_argmax
        assert_eq!(
            certify_softcapped_greedy_argmax(&[1.0], 0.1, &sc),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_softcapped_greedy_argmax(&[f32::NAN, 1.0], 0.1, &sc),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_softcapped_greedy_argmax(&[f32::INFINITY, 1.0], 0.1, &sc),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_softcapped_greedy_argmax(&[5.0, 2.0], -0.1, &sc),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_softcapped_greedy_argmax(&[5.0, 2.0], f64::NAN, &sc),
            MarginCertDecision::Uncertifiable
        );
        assert_eq!(
            certify_softcapped_greedy_argmax(
                &[5.0, 2.0],
                0.1,
                &LogitSoftcapEnvelope {
                    cap: -1.0,
                    pre_scale: 0.2
                }
            ),
            MarginCertDecision::Uncertifiable
        );
        // Exact tie with zero error must not certify
        assert!(matches!(
            certify_softcapped_greedy_argmax(&[4.0, 4.0], 0.0, &sc),
            MarginCertDecision::NeedsRefinement { token_id: 0, .. }
        ));
    }

    #[test]
    fn certified_margin_profile_sandwich_bridge_and_tracker() {
        let layer = SandwichLayerDriftEnvelope {
            hidden_dim: 32,
            pre_eps: 1e-5,
            post_eps: 1e-8,
            pre_attn_norm_weight_inf_upper: 1.1,
            pre_attn_input_norm_lower: 6.0,
            attn_spectral_upper: 0.9,
            attn_drift_spectral_upper: 5e-5,
            attn_gated: true,
            attn_gate_drift_upper: 1e-4,
            post_attn_norm_weight_inf_upper: 1.1,
            post_attn_input_norm_lower: 4.0,
            pre_ffn_norm_weight_inf_upper: 1.1,
            pre_ffn_input_norm_lower: 6.0,
            ffn_spectral_upper: 1.0,
            ffn_drift_spectral_upper: 5e-5,
            post_ffn_norm_weight_inf_upper: 1.1,
            post_ffn_input_norm_lower: 4.0,
        };
        let layers = [layer; 4];
        let final_norm = FinalNormEnvelope {
            hidden_dim: 32,
            weight_inf_upper: 1.1,
            eps: 1e-5,
            x_norm_lower: 6.0,
            x_norm_upper: 8.0,
        };
        let lm_head = LmHeadDriftEnvelope {
            lm_head_drift_upper: 1e-4,
            lm_head_op_norm_upper: 2.0,
            higham_ulp_margin: 1e-6,
            input_norm_upper: 0.0,
            final_norm: None,
        };

        let mg = LogitSoftcapEnvelope::muse_glimmer_1_5();
        let profile_capped = CertifiedMarginProfile::from_sandwich_stack(
            1e-5,
            &layers,
            Some(&final_norm),
            &lm_head,
            Some(mg),
        )
        .expect("softcapped profile must build");
        let profile_raw = CertifiedMarginProfile::from_sandwich_stack(
            1e-5,
            &layers,
            Some(&final_norm),
            &lm_head,
            None,
        )
        .expect("raw profile must build");

        assert_eq!(
            profile_capped.logit_error_radius_upper,
            profile_raw.logit_error_radius_upper
        );
        let eff_capped = profile_capped
            .effective_logit_error_radius_upper()
            .expect("effective radius must be finite");
        let eff_raw = profile_raw
            .effective_logit_error_radius_upper()
            .expect("effective radius must be finite");
        assert!(eff_capped < eff_raw / 5.0);

        // recommended_margin_refine_tau is strictly >= 2.0 * effective_radius and plugs into MarginRefineConfig
        assert!(f64::from(profile_capped.recommended_margin_refine_tau) >= 2.0 * eff_capped);
        assert!(f64::from(profile_raw.recommended_margin_refine_tau) >= 2.0 * eff_raw);
        assert!(
            profile_capped.recommended_margin_refine_tau
                < profile_raw.recommended_margin_refine_tau / 5.0
        );
        let refine_cfg = profile_capped
            .margin_refine_config()
            .expect("recommended tau must build valid MarginRefineConfig");
        assert_eq!(
            refine_cfg.tau(),
            profile_capped.recommended_margin_refine_tau
        );

        // Step-by-step certification + BatchMarginTracker updates
        let mut tracker = BatchMarginTracker::new();
        let d_cert = profile_capped.certify_step(&[1.0, 12.0, 2.0, -3.0], &mut tracker);
        assert!(matches!(
            d_cert,
            MarginCertDecision::CertifiedBf16Exact { token_id: 1, .. }
        ));

        let d_ref = profile_capped.certify_step(&[1.0, 1.0001, 0.5], &mut tracker);
        assert!(matches!(
            d_ref,
            MarginCertDecision::NeedsRefinement { token_id: 1, .. }
        ));

        let d_unc = profile_capped.certify_step(&[f32::NAN, 2.0], &mut tracker);
        assert_eq!(d_unc, MarginCertDecision::Uncertifiable);

        assert_eq!(tracker.total_tokens, 3);
        assert_eq!(tracker.certified_exact_tokens, 1);
        assert_eq!(tracker.needs_refinement_tokens, 1);
        assert_eq!(tracker.uncertifiable_tokens, 1);
        assert!(tracker.min_certified_slack.is_some());

        // Non-softcapped profile also works through certify_step
        let mut raw_tracker = BatchMarginTracker::new();
        let d_raw_cert = profile_raw.certify_step(&[15.0, 1.0, -2.0], &mut raw_tracker);
        assert!(d_raw_cert.is_certified_exact());
        assert!(raw_tracker.all_certified());

        // JSON serialization round-trip
        let json =
            serde_json::to_string(&profile_capped).expect("CertifiedMarginProfile must serialize");
        let parsed: CertifiedMarginProfile =
            serde_json::from_str(&json).expect("CertifiedMarginProfile must deserialize");
        assert_eq!(parsed, profile_capped);

        // Fail-closed constructor checks
        assert_eq!(CertifiedMarginProfile::new(-0.1, None), None);
        assert_eq!(CertifiedMarginProfile::new(f64::NAN, None), None);
        assert_eq!(CertifiedMarginProfile::new(f64::MAX, None), None);
    }

    fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let rows = a.len();
        let mid = b.len();
        let cols = b[0].len();
        let mut out = vec![vec![0.0_f64; cols]; rows];
        for i in 0..rows {
            for k in 0..mid {
                let aik = a[i][k];
                for j in 0..cols {
                    out[i][j] += aik * b[k][j];
                }
            }
        }
        out
    }

    #[test]
    fn pairwise_witness_argmax_500_adversarial_trials_zero_false_positives() {
        let mut rng = SplitMix64(0x600d_b00c_0006_0500);
        let mut certified_rowwise = 0usize;
        let mut certified_pairwise_only = 0usize;
        let mut uncertified_with_witnesses = 0usize;
        let mut pairwise_extra_eliminations = 0usize;

        for trial in 0..560 {
            let vocab = 32usize;
            let dim = 16usize;

            // Construct concrete BF16 head weights, quantized weights, exact hidden state, and approx hidden state.
            let h_hat: Vec<f64> = (0..dim).map(|_| rng.next_signed() * 1.5).collect();
            let h_drift_scale = match trial % 4 {
                0 => 0.0, // exact-body / quant-head regime
                1 => 0.02,
                2 => 0.25, // correlated-row regime where pairwise diff shines
                _ => 0.08,
            };
            let dh: Vec<f64> = (0..dim)
                .map(|_| rng.next_signed() * h_drift_scale)
                .collect();
            let h_bf16: Vec<f64> = h_hat.iter().zip(dh.iter()).map(|(a, b)| a + b).collect();

            // Shared base direction in regime 2 creates correlated rows with small ||w_top - w_v||_2
            // even though ||w_v||_2 is large!
            let base_row: Vec<f64> = (0..dim).map(|_| rng.next_signed() * 2.0).collect();

            let mut w_bf16 = Vec::with_capacity(vocab);
            let mut w_hat = Vec::with_capacity(vocab);
            let mut row_err_upper = Vec::with_capacity(vocab);
            let mut row_norm_upper = Vec::with_capacity(vocab);
            let mut approx_logits = Vec::with_capacity(vocab);
            let mut exact_logits = Vec::with_capacity(vocab);

            let err_scale = match (trial / 4) % 4 {
                0 => 1e-4,
                1 => 2e-2,
                2 => 8e-2,
                _ => 0.25,
            };

            for v in 0..vocab {
                let wb: Vec<f64> = if trial % 4 == 2 {
                    base_row
                        .iter()
                        .map(|&b| b + rng.next_signed() * 0.12)
                        .collect()
                } else {
                    (0..dim).map(|_| rng.next_signed() * 1.8).collect()
                };
                let dw: Vec<f64> = (0..dim).map(|_| rng.next_signed() * err_scale).collect();
                let wq: Vec<f64> = wb.iter().zip(dw.iter()).map(|(a, b)| a - b).collect();

                let exact_z = dot_f64(&wb, &h_bf16);
                let approx_z_f64 = dot_f64(&wq, &h_hat);
                let approx_z_f32 = approx_z_f64 as f32;

                // Grammar-mask a subset of tokens in regime 3 (leaving at least 4 finite).
                let is_masked = trial % 4 == 3 && v >= 4 && v % 5 == 0;
                if is_masked {
                    approx_logits.push(f32::NEG_INFINITY);
                    exact_logits.push(f32::NEG_INFINITY);
                } else {
                    approx_logits.push(approx_z_f32);
                    exact_logits.push(exact_z as f32);
                }

                // Sound f32 upper bounds on ||w_v^BF16 - w_v^approx||_2 and ||w_v^BF16||_2.
                let err_u = f64_to_f32_up(l2_diff(&wb, &wq).next_up().next_up()).unwrap();
                let norm_u = f64_to_f32_up(l2_norm(&wb).next_up().next_up()).unwrap();
                row_err_upper.push(err_u);
                row_norm_upper.push(norm_u);
                w_bf16.push(wb);
                w_hat.push(wq);
            }

            // Cover f64->f32 cast error on approx_logits and exact_logits inside extra_logit_ulp_upper.
            let mut max_cast_err = 0.0_f64;
            for v in 0..vocab {
                if approx_logits[v].is_finite() {
                    let exact_z = dot_f64(&w_bf16[v], &h_bf16);
                    let approx_z = dot_f64(&w_hat[v], &h_hat);
                    let cast_err = (f64::from(approx_logits[v]) - approx_z).abs()
                        + (f64::from(exact_logits[v]) - exact_z).abs();
                    max_cast_err = max_cast_err.max(cast_err);
                }
            }
            let extra_ulp = add_up(max_cast_err, 1e-6);
            let h_norm_upper = l2_norm(&h_hat).next_up().next_up();
            let h_drift_upper = if h_drift_scale == 0.0 {
                0.0
            } else {
                l2_norm(&dh).next_up().next_up()
            };

            let cert_row = certify_pairwise_witness_argmax(
                &approx_logits,
                &row_err_upper,
                &row_norm_upper,
                h_norm_upper,
                h_drift_upper,
                extra_ulp,
                None,
            )
            .expect("valid trial inputs must certify or produce witnesses");

            let diff_fn = |t: usize, v: usize| l2_diff(&w_bf16[t], &w_bf16[v]).next_up().next_up();
            let cert_pair = certify_pairwise_witness_argmax(
                &approx_logits,
                &row_err_upper,
                &row_norm_upper,
                h_norm_upper,
                h_drift_upper,
                extra_ulp,
                Some(&diff_fn),
            )
            .expect("valid pairwise trial inputs must succeed");

            assert_eq!(cert_row.top_token, cert_pair.top_token);
            assert_eq!(
                cert_row.top_token as u32,
                argmax_first_wins_f32(&approx_logits)
            );
            assert_eq!(
                1 + cert_row.witness_indices.len() + cert_row.zero_refinement_eliminated,
                vocab
            );
            assert_eq!(
                1 + cert_pair.witness_indices.len() + cert_pair.zero_refinement_eliminated,
                vocab
            );
            assert_eq!(
                cert_row.certified_exact,
                cert_row.witness_indices.is_empty()
            );
            assert_eq!(
                cert_pair.certified_exact,
                cert_pair.witness_indices.is_empty()
            );
            assert!(
                cert_pair.witness_indices.len() <= cert_row.witness_indices.len(),
                "pairwise contraction must never enlarge witness set"
            );
            pairwise_extra_eliminations +=
                cert_row.witness_indices.len() - cert_pair.witness_indices.len();

            if cert_row.certified_exact {
                certified_rowwise += 1;
            } else if cert_pair.certified_exact {
                certified_pairwise_only += 1;
            } else {
                uncertified_with_witnesses += 1;
            }

            let true_argmax = argmax_first_wins_f32(&exact_logits) as usize;

            // 1. Concrete exact BF16 soundness (zero false positives) for BOTH row-wise & pairwise.
            for cert in [&cert_row, &cert_pair] {
                if cert.certified_exact {
                    assert_eq!(
                        cert.top_token, true_argmax,
                        "trial {trial}: certified argmax disagreed with true BF16 argmax"
                    );
                } else {
                    assert!(
                        true_argmax == cert.top_token
                            || cert.witness_indices.contains(&true_argmax),
                        "trial {trial}: true BF16 argmax {true_argmax} escaped {{top={}, witnesses={:?}}}",
                        cert.top_token,
                        cert.witness_indices
                    );
                }

                // Selective refinement using ONLY `{top_token} U witness_indices` must recover exact BF16 argmax!
                let mut shortlist = Vec::with_capacity(1 + cert.witness_indices.len());
                shortlist.push((cert.top_token, exact_logits[cert.top_token]));
                for &w_idx in &cert.witness_indices {
                    shortlist.push((w_idx, exact_logits[w_idx]));
                }
                let refined =
                    select_exact_from_witnesses(cert.top_token, &cert.witness_indices, &shortlist)
                        .expect("complete finite witness shortlist must select exact argmax");
                assert_eq!(
                    refined, true_argmax,
                    "trial {trial}: witness shortlist selection missed true BF16 argmax"
                );
            }

            // 2. Worst-case adversarial scalar perturbation for row-wise certified trials:
            // push top_token down by its bound b_top and EVERY unmasked rival up by its bound b_v!
            if cert_row.certified_exact {
                let b_top = row_logit_error_upper(
                    row_err_upper[cert_row.top_token],
                    row_norm_upper[cert_row.top_token],
                    h_norm_upper,
                    h_drift_upper,
                    extra_ulp,
                )
                .unwrap();
                let top_worst = f64::from(approx_logits[cert_row.top_token]) - b_top;
                for v in 0..vocab {
                    if v == cert_row.top_token || approx_logits[v] == f32::NEG_INFINITY {
                        continue;
                    }
                    let b_v = row_logit_error_upper(
                        row_err_upper[v],
                        row_norm_upper[v],
                        h_norm_upper,
                        h_drift_upper,
                        extra_ulp,
                    )
                    .unwrap();
                    let rival_worst = f64::from(approx_logits[v]) + b_v;
                    assert!(
                        top_worst > rival_worst,
                        "trial {trial} rival {v}: adversarial worst-case flipped row-wise certified argmax"
                    );
                }
            }

            // 3. Adversarial hidden-drift perturbation for pairwise certified trials:
            // align delta_h directly along (w_v - w_top) to maximize (z_v - z_top)!
            if cert_pair.certified_exact {
                let t = cert_pair.top_token;
                for v in 0..vocab {
                    if v == t || approx_logits[v] == f32::NEG_INFINITY {
                        continue;
                    }
                    let diff_norm = l2_diff(&w_bf16[t], &w_bf16[v]);
                    let worst_pair_shift =
                        (f64::from(row_err_upper[t]) + f64::from(row_err_upper[v])) * h_norm_upper
                            + diff_norm * h_drift_upper
                            + 2.0 * extra_ulp;
                    let approx_gap = f64::from(approx_logits[t]) - f64::from(approx_logits[v]);
                    assert!(
                        approx_gap > worst_pair_shift,
                        "trial {trial} rival {v}: adversarial pairwise shift flipped certified argmax"
                    );
                }
            }
        }

        // Anti-vacuity checks across all certification regimes.
        assert!(
            certified_rowwise > 50,
            "certified_rowwise={certified_rowwise}"
        );
        assert!(
            uncertified_with_witnesses > 50,
            "uncertified_with_witnesses={uncertified_with_witnesses}"
        );
        assert!(
            pairwise_extra_eliminations > 50,
            "pairwise differential contradiction must eliminate extra rivals (got {pairwise_extra_eliminations}, pairwise_only_certs={certified_pairwise_only})"
        );
    }

    #[test]
    fn pairwise_witness_argmax_and_select_exact_edge_and_fail_closed_cases() {
        // Grammar-masked -Inf rivals are cleanly skipped; single unmasked token certifies exact.
        let masked_cert = certify_pairwise_witness_argmax(
            &[f32::NEG_INFINITY, 2.5, f32::NEG_INFINITY, f32::NEG_INFINITY],
            &[0.1, 0.2, 0.3, 0.4],
            &[1.0, 1.0, 1.0, 1.0],
            3.0,
            0.5,
            1e-4,
            None,
        )
        .expect("single finite token with grammar-masked rivals must certify");
        assert_eq!(masked_cert.top_token, 1);
        assert!(masked_cert.certified_exact);
        assert!(masked_cert.witness_indices.is_empty());
        assert_eq!(masked_cert.zero_refinement_eliminated, 3);

        // Exact tie with zero error must NOT certify (smallest index is top_token; tied rival is witness).
        let tie_cert = certify_pairwise_witness_argmax(
            &[1.0, 4.0, 4.0, -2.0],
            &[0.0; 4],
            &[1.0; 4],
            2.0,
            0.0,
            0.0,
            Some(&|_, _| 0.0),
        )
        .expect("exact tie with finite bounds must return witness set");
        assert_eq!(tie_cert.top_token, 1);
        assert!(!tie_cert.certified_exact);
        assert_eq!(tie_cert.witness_indices, vec![2]);
        assert_eq!(tie_cert.zero_refinement_eliminated, 2);

        // Fail-closed error checks
        assert_eq!(
            certify_pairwise_witness_argmax(&[], &[], &[], 1.0, 0.0, 0.0, None),
            Err(MarginCertError::EmptyInput)
        );
        assert_eq!(
            certify_pairwise_witness_argmax(
                &[f32::NEG_INFINITY, f32::NEG_INFINITY],
                &[0.0, 0.0],
                &[1.0, 1.0],
                1.0,
                0.0,
                0.0,
                None
            ),
            Err(MarginCertError::EmptyInput)
        );
        assert_eq!(
            certify_pairwise_witness_argmax(&[1.0, 2.0], &[0.1], &[1.0, 1.0], 1.0, 0.0, 0.0, None),
            Err(MarginCertError::LengthMismatch {
                logits_len: 2,
                err_bounds_len: 1,
                norm_bounds_len: 2,
            })
        );
        assert_eq!(
            certify_pairwise_witness_argmax(
                &[1.0, f32::NAN],
                &[0.0, 0.0],
                &[1.0, 1.0],
                1.0,
                0.0,
                0.0,
                None
            ),
            Err(MarginCertError::NonFiniteLogit { index: 1 })
        );
        assert_eq!(
            certify_pairwise_witness_argmax(
                &[f32::INFINITY, 1.0],
                &[0.0, 0.0],
                &[1.0, 1.0],
                1.0,
                0.0,
                0.0,
                None
            ),
            Err(MarginCertError::NonFiniteLogit { index: 0 })
        );
        assert_eq!(
            certify_pairwise_witness_argmax(
                &[1.0, 2.0],
                &[0.0, 0.0],
                &[1.0, 1.0],
                -0.1,
                0.0,
                0.0,
                None
            ),
            Err(MarginCertError::InvalidScalarBound)
        );
        assert_eq!(
            certify_pairwise_witness_argmax(
                &[1.0, 2.0],
                &[0.0, 0.0],
                &[1.0, 1.0],
                1.0,
                f64::NAN,
                0.0,
                None
            ),
            Err(MarginCertError::InvalidScalarBound)
        );
        assert_eq!(
            certify_pairwise_witness_argmax(
                &[1.0, 2.0],
                &[0.0, -0.01],
                &[1.0, 1.0],
                1.0,
                0.0,
                0.0,
                None
            ),
            Err(MarginCertError::InvalidRowBound { index: 1 })
        );
        assert_eq!(
            certify_pairwise_witness_argmax(
                &[2.0, 1.9],
                &[0.5, 0.5],
                &[1.0, 1.0],
                1.0,
                0.0,
                0.0,
                Some(&|_, _| f64::NAN)
            ),
            Err(MarginCertError::InvalidPairwiseDiffNorm {
                top_index: 0,
                rival_index: 1,
            })
        );
        assert_eq!(
            certify_pairwise_witness_argmax(
                &[2.0, 1.9],
                &[0.5, 0.5],
                &[1.0, 1.0],
                1.0,
                0.0,
                0.0,
                Some(&|_, _| -1.0)
            ),
            Err(MarginCertError::InvalidPairwiseDiffNorm {
                top_index: 0,
                rival_index: 1,
            })
        );
        assert_eq!(
            certify_pairwise_witness_argmax(
                &[2.0, 1.0],
                &[f32::MAX, 0.0],
                &[1.0, 1.0],
                f64::MAX,
                0.0,
                0.0,
                None
            ),
            Err(MarginCertError::ArithmeticOverflow)
        );

        // `select_exact_from_witnesses` correctness, deterministic tie-breaking, and fail-closed checks
        assert_eq!(
            select_exact_from_witnesses(3, &[1, 5], &[(5, 2.0), (1, 2.0), (3, 1.5)]),
            Some(1)
        );
        assert_eq!(select_exact_from_witnesses(4, &[], &[(4, -0.5)]), Some(4));
        // Duplicate with identical value is accepted; conflicting duplicate fails closed.
        assert_eq!(
            select_exact_from_witnesses(2, &[7], &[(2, 1.0), (2, 1.0), (7, 1.2)]),
            Some(7)
        );
        assert_eq!(
            select_exact_from_witnesses(2, &[7], &[(2, 1.0), (2, 1.5), (7, 1.2)]),
            None
        );
        // Missing top_token or missing witness fails closed.
        assert_eq!(select_exact_from_witnesses(2, &[7], &[(7, 1.2)]), None);
        assert_eq!(select_exact_from_witnesses(2, &[7], &[(2, 1.2)]), None);
        // Non-finite required candidates (NaN, +Inf, -Inf) fail closed.
        assert_eq!(
            select_exact_from_witnesses(2, &[7], &[(2, 1.0), (7, f32::NAN)]),
            None
        );
        assert_eq!(
            select_exact_from_witnesses(2, &[7], &[(2, f32::INFINITY), (7, 1.0)]),
            None
        );
        assert_eq!(
            select_exact_from_witnesses(2, &[7], &[(2, 1.0), (7, f32::NEG_INFINITY)]),
            None
        );
    }

    #[test]
    fn moe_topk_routing_256_experts_soundness_and_witness_locking() {
        let mut rng = SplitMix64(0x0256_0008_c047_7007);
        let num_experts = 256usize;
        let mut certified_trials = 0usize;
        let mut uncertified_trials = 0usize;
        let mut partial_lock_trials = 0usize;

        for trial in 0..320 {
            let k = match trial % 4 {
                0 | 1 => 8,
                2 => 2,
                _ => 1,
            };

            let mut approx_logits = Vec::with_capacity(num_experts);
            let mut expert_err = Vec::with_capacity(num_experts);
            let mut expert_norm = Vec::with_capacity(num_experts);

            for e in 0..num_experts {
                // Inject clear high-logit leaders on half the trials so both certified and
                // partial-lock uncertified regimes are thoroughly exercised.
                let base = if trial % 2 == 0 && e < k {
                    4.0 + (k - e) as f64 * 0.5 + rng.next_signed() * 0.2
                } else {
                    rng.next_signed() * 2.0
                };
                approx_logits.push(base as f32);
                expert_err.push((0.005 + rng.next_signed().abs() * 0.04) as f32);
                expert_norm.push((0.5 + rng.next_signed().abs() * 1.5) as f32);
            }

            let input_norm = 2.5;
            let input_drift = match (trial / 4) % 4 {
                0 => 0.0,
                1 => 0.05,
                2 => 0.35,
                _ => 0.9,
            };
            let extra_ulp = 1e-5;

            let cert = certify_moe_topk_routing(
                &approx_logits,
                k,
                &expert_err,
                &expert_norm,
                input_norm,
                input_drift,
                extra_ulp,
            )
            .expect("valid 256-expert router trial must succeed");

            assert_eq!(cert.topk_indices.len(), k);

            // Compute per-expert true real-arithmetic error bounds b_e for worst-case perturbation.
            let b_per_expert: Vec<f64> = (0..num_experts)
                .map(|e| {
                    f64::from(expert_err[e]) * input_norm
                        + f64::from(expert_norm[e]) * input_drift
                        + extra_ulp
                })
                .collect();

            // Worst-case adversarial perturbation: push every i in S_k DOWN by b_i,
            // and push every j not in S_k UP by b_j!
            let mut worst_case_logits = vec![0.0_f64; num_experts];
            let mut in_sk = vec![false; num_experts];
            for &i in &cert.topk_indices {
                in_sk[i] = true;
            }
            for e in 0..num_experts {
                worst_case_logits[e] = if in_sk[e] {
                    f64::from(approx_logits[e]) - b_per_expert[e]
                } else {
                    f64::from(approx_logits[e]) + b_per_expert[e]
                };
            }

            let mut worst_order: Vec<usize> = (0..num_experts).collect();
            worst_order.sort_by(|&a, &b| {
                worst_case_logits[b]
                    .partial_cmp(&worst_case_logits[a])
                    .unwrap()
                    .then_with(|| a.cmp(&b))
            });
            let mut worst_topk = worst_order[..k].to_vec();
            worst_topk.sort_unstable();

            let mut approx_topk_sorted = cert.topk_indices.clone();
            approx_topk_sorted.sort_unstable();

            if cert.certified_exact {
                certified_trials += 1;
                assert!(cert.l_in > cert.u_out);
                assert!(cert.witness_in.is_empty());
                assert!(cert.witness_out.is_empty());
                assert_eq!(
                    worst_topk, approx_topk_sorted,
                    "trial {trial}: worst-case adversarial perturbation flipped certified MoE top-k!"
                );

                // Also verify 16 random bounded perturbations preserve exact top-k set.
                for _ in 0..16 {
                    let perturbed: Vec<f64> = (0..num_experts)
                        .map(|e| f64::from(approx_logits[e]) + rng.next_signed() * b_per_expert[e])
                        .collect();
                    let mut ord: Vec<usize> = (0..num_experts).collect();
                    ord.sort_by(|&a, &b| {
                        perturbed[b]
                            .partial_cmp(&perturbed[a])
                            .unwrap()
                            .then_with(|| a.cmp(&b))
                    });
                    let mut got = ord[..k].to_vec();
                    got.sort_unstable();
                    assert_eq!(
                        got, approx_topk_sorted,
                        "trial {trial}: random bounded perturbation flipped certified MoE top-k"
                    );
                }
            } else {
                uncertified_trials += 1;
                assert!(cert.l_in <= cert.u_out);
                assert!(!cert.witness_in.is_empty());
                assert!(!cert.witness_out.is_empty());

                if cert.witness_in.len() < k && cert.witness_out.len() < num_experts - k {
                    partial_lock_trials += 1;
                }

                // Every expert in S_k \ witness_in MUST stay locked IN under worst-case perturbation!
                for &i in &cert.topk_indices {
                    if !cert.witness_in.contains(&i) {
                        assert!(
                            worst_topk.contains(&i),
                            "trial {trial}: locked-in expert {i} dropped out under worst-case perturbation"
                        );
                    }
                }
                // Every expert in S_k^c \ witness_out MUST stay locked OUT under worst-case perturbation!
                for (e, &is_in_sk) in in_sk.iter().enumerate() {
                    if !is_in_sk && !cert.witness_out.contains(&e) {
                        assert!(
                            !worst_topk.contains(&e),
                            "trial {trial}: locked-out expert {e} entered top-k under worst-case perturbation"
                        );
                    }
                }

                // Selective refinement of ONLY `witness_in U witness_out` recovers 100% exact BF16 top-k!
                let mut locked_in: Vec<usize> = cert
                    .topk_indices
                    .iter()
                    .copied()
                    .filter(|i| !cert.witness_in.contains(i))
                    .collect();
                let mut candidates: Vec<usize> = cert
                    .witness_in
                    .iter()
                    .chain(cert.witness_out.iter())
                    .copied()
                    .collect();
                candidates.sort_by(|&a, &b| {
                    worst_case_logits[b]
                        .partial_cmp(&worst_case_logits[a])
                        .unwrap()
                        .then_with(|| a.cmp(&b))
                });
                let remaining = k - locked_in.len();
                locked_in.extend_from_slice(&candidates[..remaining]);
                locked_in.sort_unstable();
                assert_eq!(
                    locked_in, worst_topk,
                    "trial {trial}: witness-only refinement disagreed with exact full top-k"
                );
            }
        }

        // Anti-vacuity assertions
        assert!(certified_trials > 50, "certified_trials={certified_trials}");
        assert!(
            uncertified_trials > 50,
            "uncertified_trials={uncertified_trials}"
        );
        assert!(
            partial_lock_trials > 20,
            "partial_lock_trials={partial_lock_trials}"
        );

        // Edge case: k == E always certifies exact with u_out == -Inf
        let all_k = certify_moe_topk_routing(
            &[0.1, -0.0, 0.0, 2.0],
            4,
            &[0.5; 4],
            &[1.0; 4],
            2.0,
            1.0,
            1e-3,
        )
        .expect("k == E must succeed");
        assert!(all_k.certified_exact);
        assert_eq!(all_k.u_out, f64::NEG_INFINITY);
        assert!(all_k.witness_in.is_empty());
        assert!(all_k.witness_out.is_empty());
        // Check deterministic tie-breaking on -0.0 vs +0.0: index 1 (-0.0) precedes index 2 (+0.0)
        assert_eq!(all_k.topk_indices, vec![3, 0, 1, 2]);

        // Exact boundary tie at k-th / (k+1)-th with zero error must NOT certify
        let boundary_tie = certify_moe_topk_routing(
            &[5.0, 2.0, 2.0, 1.0],
            2,
            &[0.0; 4],
            &[1.0; 4],
            1.0,
            0.0,
            0.0,
        )
        .expect("exact boundary tie must return witness sets");
        assert!(!boundary_tie.certified_exact);
        assert_eq!(boundary_tie.topk_indices, vec![0, 1]);
        assert_eq!(boundary_tie.witness_in, vec![1]);
        assert_eq!(boundary_tie.witness_out, vec![2]);

        // Fail-closed error checks
        assert_eq!(
            certify_moe_topk_routing(&[], 1, &[], &[], 1.0, 0.0, 0.0),
            Err(MarginCertError::EmptyInput)
        );
        assert_eq!(
            certify_moe_topk_routing(&[1.0, 2.0], 0, &[0.0, 0.0], &[1.0, 1.0], 1.0, 0.0, 0.0),
            Err(MarginCertError::InvalidTopK {
                k: 0,
                num_experts: 2
            })
        );
        assert_eq!(
            certify_moe_topk_routing(&[1.0, 2.0], 3, &[0.0, 0.0], &[1.0, 1.0], 1.0, 0.0, 0.0),
            Err(MarginCertError::InvalidTopK {
                k: 3,
                num_experts: 2
            })
        );
        assert_eq!(
            certify_moe_topk_routing(&[1.0, 2.0], 1, &[0.0], &[1.0, 1.0], 1.0, 0.0, 0.0),
            Err(MarginCertError::LengthMismatch {
                logits_len: 2,
                err_bounds_len: 1,
                norm_bounds_len: 2,
            })
        );
        assert_eq!(
            certify_moe_topk_routing(&[1.0, f32::NAN], 1, &[0.0, 0.0], &[1.0, 1.0], 1.0, 0.0, 0.0),
            Err(MarginCertError::NonFiniteLogit { index: 1 })
        );
        assert_eq!(
            certify_moe_topk_routing(
                &[1.0, f32::NEG_INFINITY],
                1,
                &[0.0, 0.0],
                &[1.0, 1.0],
                1.0,
                0.0,
                0.0
            ),
            Err(MarginCertError::NonFiniteLogit { index: 1 })
        );
        assert_eq!(
            certify_moe_topk_routing(&[1.0, 2.0], 1, &[0.0, 0.0], &[1.0, -1.0], 1.0, 0.0, 0.0),
            Err(MarginCertError::InvalidRowBound { index: 1 })
        );
        assert_eq!(
            certify_moe_topk_routing(&[1.0, 2.0], 1, &[0.0, 0.0], &[1.0, 1.0], 1.0, -0.1, 0.0),
            Err(MarginCertError::InvalidScalarBound)
        );
        assert_eq!(
            certify_moe_topk_routing(
                &[1.0, 2.0],
                1,
                &[f32::MAX, 0.0],
                &[1.0, 1.0],
                f64::MAX,
                0.0,
                0.0
            ),
            Err(MarginCertError::ArithmeticOverflow)
        );
    }

    #[test]
    fn stride_w_error_propagation_soundness_and_qwen25_tightening() {
        let mut rng = SplitMix64(0x571d_e006_0024_0008);
        let d = 6usize;
        let stride_w = 6usize;
        let num_blocks = 4usize; // 24 layers total = 4 blocks x stride 6

        // 1. Concrete 24-layer nonlinear trajectory soundness vs weak 1-step Bernoulli product.
        for trial in 0..100 {
            let mut h_bf16: Vec<f64> = (0..d).map(|_| rng.next_signed() * 1.0).collect();
            let init_err: Vec<f64> = (0..d).map(|_| rng.next_signed() * 1e-3).collect();
            let mut h_quant: Vec<f64> = h_bf16
                .iter()
                .zip(init_err.iter())
                .map(|(a, b)| a + b)
                .collect();
            let init_delta = l2_diff(&h_quant, &h_bf16).next_up();

            let mut blocks = Vec::with_capacity(num_blocks);
            let mut weak_delta = init_delta;

            for _b in 0..num_blocks {
                // Build stride-6 layers with alternating opposite-sign residual updates (I + M_j)
                // so individual ||I + M_j||_2 ~ 1 + ||M_j||_2 while composed ||prod (I + M_j)||_2 stays small!
                let mut composed = vec![vec![0.0_f64; d]; d];
                for (i, row) in composed.iter_mut().enumerate() {
                    row[i] = 1.0;
                }

                let mut step_norms = Vec::with_capacity(stride_w);
                let base_m: Vec<Vec<f64>> = (0..d)
                    .map(|_| (0..d).map(|_| rng.next_signed() * 0.22).collect())
                    .collect();

                for j in 0..stride_w {
                    let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                    let mut a_j = vec![vec![0.0_f64; d]; d];
                    for r in 0..d {
                        for c in 0..d {
                            let jitter = rng.next_signed() * 0.01;
                            a_j[r][c] =
                                (if r == c { 1.0 } else { 0.0 }) + sign * base_m[r][c] + jitter;
                        }
                    }
                    // Weak 1-step upper bound: 1 + ||M_j||_F
                    let mut m_j = a_j.clone();
                    for (i, row) in m_j.iter_mut().enumerate() {
                        row[i] -= 1.0;
                    }
                    step_norms.push(add_up(1.0, frobenius_norm(&m_j).next_up()));
                    composed = matmul(&a_j, &composed);
                }

                // Concrete block map:
                //   Phi_bf16(h) = composed * h + 0.5 * c * ||h - h_ref||_2^2 * e_0
                //   Phi_quant(h) = Phi_bf16(h) + inj_vec
                // Notice at h = h_bf16 the quadratic term vanishes and its exact Hessian operator norm is `c`!
                let c_curv = 0.05_f64;
                let inj_vec: Vec<f64> = (0..d).map(|_| rng.next_signed() * 1e-4).collect();
                let inj_upper = l2_norm(&inj_vec).next_up();

                let h_b_next = matvec(&composed, &h_bf16);
                let mut h_q_next = matvec(&composed, &h_quant);
                let diff_norm = l2_diff(&h_quant, &h_bf16);
                h_q_next[0] += 0.5 * c_curv * diff_norm * diff_norm;
                for i in 0..d {
                    h_q_next[i] += inj_vec[i];
                }
                h_bf16 = h_b_next;
                h_quant = h_q_next;

                // Sound analytical upper bound on ||P||_2:
                // ||P||_2 <= ||I||_2 + ||P - I||_2 <= 1 + ||P - I||_F.
                let mut comp_minus_i = composed.clone();
                for (i, row) in comp_minus_i.iter_mut().enumerate() {
                    row[i] -= 1.0;
                }
                let psi_upper = add_up(1.0, frobenius_norm(&comp_minus_i).next_up());

                // Weak 1-step Bernoulli product across the same stride-6 block
                let mut weak_block_prod = 1.0_f64;
                for &l_j in &step_norms {
                    weak_block_prod = mul_up(weak_block_prod, l_j);
                }
                assert!(
                    psi_upper < weak_block_prod,
                    "trial {trial}: stride-6 composed bound {psi_upper} must beat 1-step product {weak_block_prod}"
                );
                weak_delta = add_up(
                    add_up(mul_up(weak_block_prod, weak_delta), inj_upper),
                    mul_up(mul_up(0.5, c_curv), mul_up(weak_delta, weak_delta)),
                );

                blocks.push(StrideBlockCert {
                    composed_transition_norm_upper: psi_upper,
                    intra_block_injection_upper: inj_upper,
                    quadratic_curvature_upper: c_curv,
                });

                let stride_delta = propagate_stride_w_error_upper(init_delta, &blocks)
                    .expect("valid stride-W block propagation must succeed");
                let empirical_err = l2_diff(&h_quant, &h_bf16);
                assert!(
                    empirical_err <= stride_delta,
                    "trial {trial}: empirical error {empirical_err} exceeded stride-W bound {stride_delta}"
                );
                assert!(
                    stride_delta < weak_delta,
                    "trial {trial}: stride-W bound {stride_delta} must stay strictly tighter than 1-step {weak_delta}"
                );
            }
        }

        // 2. Live Qwen2.5-0.5B 24-layer stride-W=6 tightening demonstration (>100x tighter than 1-step):
        //    Measured 24L cumulative amplification: stride-6 composed product 5.377 vs weak 1-step 617.253.
        let psi_per_block = 5.377_f64.powf(0.25); // 4 blocks -> prod = 5.377
        let weak_per_block = 617.253_f64.powf(0.25); // 4 blocks -> prod = 617.253
        let init_drift = 1e-4_f64;
        let inj_per_block = 1e-5_f64;
        let curv_per_block = 1e-3_f64;

        let stride_blocks = [StrideBlockCert {
            composed_transition_norm_upper: psi_per_block,
            intra_block_injection_upper: inj_per_block,
            quadratic_curvature_upper: curv_per_block,
        }; 4];
        let weak_blocks = [StrideBlockCert {
            composed_transition_norm_upper: weak_per_block,
            intra_block_injection_upper: inj_per_block,
            quadratic_curvature_upper: curv_per_block,
        }; 4];

        let stride_final = propagate_stride_w_error_upper(init_drift, &stride_blocks)
            .expect("Qwen2.5 stride-6 propagation must succeed");
        let weak_final = propagate_stride_w_error_upper(init_drift, &weak_blocks)
            .expect("Qwen2.5 weak 1-step propagation must succeed");
        let tightening_factor = weak_final / stride_final;
        assert!(
            tightening_factor > 100.0,
            "expected >100x tightening at W=6 (5.377 vs 617.253), got {tightening_factor}x (stride={stride_final}, weak={weak_final})"
        );

        // 3. Edge cases & fail-closed checks
        assert_eq!(propagate_stride_w_error_upper(-0.0, &[]), Some(0.0));
        assert_eq!(
            propagate_stride_w_error_upper(
                0.0,
                &[StrideBlockCert {
                    composed_transition_norm_upper: 3.0,
                    intra_block_injection_upper: 0.0,
                    quadratic_curvature_upper: 10.0,
                }]
            ),
            Some(0.0)
        );
        // Purely linear block with large delta avoids spurious 0.0 * inf = NaN
        let linear_large = propagate_stride_w_error_upper(
            1e200,
            &[StrideBlockCert {
                composed_transition_norm_upper: 1.0,
                intra_block_injection_upper: 0.0,
                quadratic_curvature_upper: 0.0,
            }],
        )
        .expect("purely linear block with large finite delta must not produce NaN");
        assert!(linear_large >= 1e200 && linear_large.is_finite());

        // Invalid / overflowing inputs fail closed to None
        assert_eq!(propagate_stride_w_error_upper(-1e-9, &[]), None);
        assert_eq!(propagate_stride_w_error_upper(f64::NAN, &[]), None);
        assert_eq!(propagate_stride_w_error_upper(f64::INFINITY, &[]), None);
        assert_eq!(
            propagate_stride_w_error_upper(
                0.1,
                &[StrideBlockCert {
                    composed_transition_norm_upper: -1.0,
                    intra_block_injection_upper: 0.0,
                    quadratic_curvature_upper: 0.0,
                }]
            ),
            None
        );
        assert_eq!(
            propagate_stride_w_error_upper(
                0.1,
                &[StrideBlockCert {
                    composed_transition_norm_upper: 1.0,
                    intra_block_injection_upper: f64::NAN,
                    quadratic_curvature_upper: 0.0,
                }]
            ),
            None
        );
        assert_eq!(
            propagate_stride_w_error_upper(
                0.1,
                &[StrideBlockCert {
                    composed_transition_norm_upper: 1.0,
                    intra_block_injection_upper: 0.0,
                    quadratic_curvature_upper: f64::INFINITY,
                }]
            ),
            None
        );
        assert_eq!(
            propagate_stride_w_error_upper(
                1e200,
                &[StrideBlockCert {
                    composed_transition_norm_upper: 1.0,
                    intra_block_injection_upper: 0.0,
                    quadratic_curvature_upper: 1.0,
                }]
            ),
            None
        );

        // Display + serde round-trip coverage for new public types
        let err = MarginCertError::InvalidTopK {
            k: 0,
            num_experts: 8,
        };
        assert!(!err.to_string().is_empty());
        let err_json = serde_json::to_string(&err).expect("MarginCertError serializes");
        let err_back: MarginCertError =
            serde_json::from_str(&err_json).expect("MarginCertError deserializes");
        assert_eq!(err_back, err);

        let sample_block = StrideBlockCert {
            composed_transition_norm_upper: 1.5,
            intra_block_injection_upper: 0.0625,
            quadratic_curvature_upper: 0.007_812_5,
        };
        let block_json = serde_json::to_string(&sample_block).expect("StrideBlockCert serializes");
        let block_back: StrideBlockCert =
            serde_json::from_str(&block_json).expect("StrideBlockCert deserializes");
        assert_eq!(block_back, sample_block);

        let sample_witness = PairwiseWitnessCert {
            top_token: 3,
            certified_exact: false,
            witness_indices: vec![1, 7],
            zero_refinement_eliminated: 29,
        };
        let w_json =
            serde_json::to_string(&sample_witness).expect("PairwiseWitnessCert serializes");
        let w_back: PairwiseWitnessCert =
            serde_json::from_str(&w_json).expect("PairwiseWitnessCert deserializes");
        assert_eq!(w_back, sample_witness);

        let sample_moe = MoeTopKCert {
            topk_indices: vec![2, 5],
            certified_exact: true,
            l_in: 3.5,
            u_out: 1.25,
            witness_in: Vec::new(),
            witness_out: Vec::new(),
        };
        let m_json = serde_json::to_string(&sample_moe).expect("MoeTopKCert serializes");
        let m_back: MoeTopKCert = serde_json::from_str(&m_json).expect("MoeTopKCert deserializes");
        assert_eq!(m_back, sample_moe);
    }
}
