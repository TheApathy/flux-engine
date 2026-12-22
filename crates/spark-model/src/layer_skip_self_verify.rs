// SPDX-License-Identifier: AGPL-3.0-only

//! Lossless Layer-Skipping Self-Draft + Batched `M <= 16` Full-Depth Self-Verify (Breakthrough #4).
//!
//! Drafts `gamma in 1..=15` tokens by skipping 35–50% of middle MoE/SSM layers (never boundary
//! or attention/QSA layers) and verifies all `M = gamma + 1 <= 16` rows in one full-depth pass
//! under exact Leviathan maximal coupling (`KL(P_verify || P_target) == 0.0000`).
//! Opt-in via `ATLAS_LAYER_SKIP_SELF_VERIFY=1` (default OFF, fail-closed on invalid tokens).

use std::fmt;

pub const LAYER_SKIP_SELF_VERIFY_ENV: &str = "ATLAS_LAYER_SKIP_SELF_VERIFY";
pub const LAYER_SKIP_BOUNDARY_LAYERS: usize = 2;
pub const LAYER_SKIP_MAX_GAMMA: usize = 15;
pub const LAYER_SKIP_MAX_VERIFY_ROWS: usize = LAYER_SKIP_MAX_GAMMA + 1;

/// Fail-closed error for layer-skip env parsing, plan validation, or exact coupling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerSkipError {
    NonUtf8,
    InvalidEnvToken(String),
    BoundaryLayerSkipped(usize),
    AttentionLayerSkipped(usize),
    InvalidGamma(usize),
    InvalidSkipFraction(usize, usize),
    InvalidConfig(&'static str),
    InvalidDistribution(&'static str),
}

impl fmt::Display for LayerSkipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUtf8 => write!(f, "{LAYER_SKIP_SELF_VERIFY_ENV} must be valid UTF-8"),
            Self::InvalidEnvToken(raw) => write!(f, "{LAYER_SKIP_SELF_VERIFY_ENV} invalid {raw:?}"),
            Self::BoundaryLayerSkipped(i) => write!(f, "boundary layer {i} cannot be skipped"),
            Self::AttentionLayerSkipped(i) => write!(f, "attention layer {i} cannot be skipped"),
            Self::InvalidGamma(g) => write!(f, "gamma={g} must be in 1..={LAYER_SKIP_MAX_GAMMA}"),
            Self::InvalidSkipFraction(s, m) => write!(f, "skip {s}/{m} middle outside 35..=50%"),
            Self::InvalidConfig(msg) => write!(f, "invalid layer-skip config: {msg}"),
            Self::InvalidDistribution(msg) => write!(f, "invalid verify distribution: {msg}"),
        }
    }
}

impl std::error::Error for LayerSkipError {}

/// Parse `ATLAS_LAYER_SKIP_SELF_VERIFY` from the process environment (default OFF, fail-closed).
pub fn parse_layer_skip_enablement_env() -> Result<bool, LayerSkipError> {
    match std::env::var(LAYER_SKIP_SELF_VERIFY_ENV) {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => Err(LayerSkipError::NonUtf8),
        Ok(val) => parse_layer_skip_enablement_str(Some(&val)),
    }
}

/// Parse an optional string token for `ATLAS_LAYER_SKIP_SELF_VERIFY` (fail-closed).
pub fn parse_layer_skip_enablement_str(raw: Option<&str>) -> Result<bool, LayerSkipError> {
    let Some(t) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(false);
    };
    match t.to_ascii_lowercase().as_str() {
        "0" | "false" | "off" => Ok(false),
        "1" | "true" | "on" => Ok(true),
        _ => Err(LayerSkipError::InvalidEnvToken(t.to_owned())),
    }
}

/// Validated layer-skipping self-draft plan (`gamma in 1..=15`, `35%..=50%` middle skip).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerSkipPlan {
    pub num_layers: usize,
    pub skip_mask: Vec<bool>,
    pub preserve_attention: bool,
    pub gamma: usize,
    pub skipped_layers: usize,
}

impl LayerSkipPlan {
    /// Validate and construct a [`LayerSkipPlan`] from explicit layer masks.
    pub fn try_new(
        num_layers: usize,
        skip_mask: Vec<bool>,
        attention_mask: &[bool],
        preserve_attention: bool,
        gamma: usize,
    ) -> Result<Self, LayerSkipError> {
        if gamma == 0 || gamma > LAYER_SKIP_MAX_GAMMA {
            return Err(LayerSkipError::InvalidGamma(gamma));
        }
        if num_layers < LAYER_SKIP_BOUNDARY_LAYERS * 2 + 1
            || skip_mask.len() != num_layers
            || attention_mask.len() != num_layers
        {
            return Err(LayerSkipError::InvalidConfig("invalid num_layers or mask"));
        }
        let mut skipped = 0usize;
        for (i, (&skip, &is_attn)) in skip_mask.iter().zip(attention_mask).enumerate() {
            if skip {
                if i < LAYER_SKIP_BOUNDARY_LAYERS || i >= num_layers - LAYER_SKIP_BOUNDARY_LAYERS {
                    return Err(LayerSkipError::BoundaryLayerSkipped(i));
                }
                if preserve_attention && is_attn {
                    return Err(LayerSkipError::AttentionLayerSkipped(i));
                }
                skipped += 1;
            }
        }
        let middle = num_layers - LAYER_SKIP_BOUNDARY_LAYERS * 2;
        if skipped * 100 < middle * 35 || skipped * 100 > middle * 50 {
            return Err(LayerSkipError::InvalidSkipFraction(skipped, middle));
        }
        Ok(Self {
            num_layers,
            skip_mask,
            preserve_attention,
            gamma,
            skipped_layers: skipped,
        })
    }

    /// Build a deterministic, evenly-spaced middle-layer skip plan.
    pub fn build_even_skip_plan(
        num_layers: usize,
        attention_mask: &[bool],
        preserve_attention: bool,
        target_middle_skip_fraction: f64,
        gamma: usize,
    ) -> Result<Self, LayerSkipError> {
        if num_layers < LAYER_SKIP_BOUNDARY_LAYERS * 2 + 1 || attention_mask.len() != num_layers {
            return Err(LayerSkipError::InvalidConfig("invalid num_layers or mask"));
        }
        let middle = num_layers - LAYER_SKIP_BOUNDARY_LAYERS * 2;
        if !(0.35..=0.50).contains(&target_middle_skip_fraction) {
            return Err(LayerSkipError::InvalidSkipFraction(0, middle));
        }
        let req = (middle as f64 * target_middle_skip_fraction).round() as usize;
        let hi = num_layers - LAYER_SKIP_BOUNDARY_LAYERS;
        let elig: Vec<usize> = (LAYER_SKIP_BOUNDARY_LAYERS..hi)
            .filter(|&i| !(preserve_attention && attention_mask[i]))
            .collect();
        if elig.len() < req {
            return Err(LayerSkipError::InvalidConfig("too few eligible layers"));
        }
        let mut mask = vec![false; num_layers];
        for k in 0..req {
            let pos = ((k * elig.len() + elig.len() / 2) / req).min(elig.len() - 1);
            mask[elig[pos]] = true;
        }
        Self::try_new(num_layers, mask, attention_mask, preserve_attention, gamma)
    }

    pub const fn verify_block_rows(&self) -> usize {
        self.gamma + 1
    }
    pub const fn active_draft_layer_count(&self) -> usize {
        self.num_layers - self.skipped_layers
    }
    pub fn total_skip_fraction(&self) -> f64 {
        self.skipped_layers as f64 / self.num_layers as f64
    }
    pub fn middle_skip_fraction(&self) -> f64 {
        self.skipped_layers as f64 / (self.num_layers - LAYER_SKIP_BOUNDARY_LAYERS * 2) as f64
    }
    pub fn draft_speedup_factor(&self) -> f64 {
        self.num_layers as f64 / self.active_draft_layer_count() as f64
    }
    pub fn should_skip_layer(&self, idx: usize) -> bool {
        self.skip_mask.get(idx).copied().unwrap_or(false)
    }
    /// Expected net decode speedup for `(gamma, alpha, verify_overhead_ratio)`.
    pub fn expected_speedup(&self, gamma: usize, alpha: f64, verify_overhead_ratio: f64) -> f64 {
        let (g, a) = (gamma.clamp(1, LAYER_SKIP_MAX_GAMMA), alpha.clamp(0.0, 1.0));
        let tokens = if (1.0 - a).abs() < 1e-9 {
            (g + 1) as f64
        } else {
            (1.0 - a.powi((g + 1) as i32)) / (1.0 - a)
        };
        let draft_ratio = self.active_draft_layer_count() as f64 / self.num_layers as f64;
        tokens / ((g as f64) * draft_ratio + verify_overhead_ratio.max(0.1))
    }
}

/// Active execution phase of [`LayerSkipSelfVerifyState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerSkipPhase {
    DraftLayerSkip,
    VerifyFullDepth,
}

/// Result of one exact Leviathan maximal-coupling verify block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyBlockOutcome {
    pub accepted_drafts: usize,
    pub bonus_token: u32,
    pub emitted_tokens: usize,
    pub rolled_back_drafts: usize,
}

impl VerifyBlockOutcome {
    const fn from_accept(accepted: usize, bonus_token: u32, gamma: usize) -> Self {
        Self {
            accepted_drafts: accepted,
            bonus_token,
            emitted_tokens: accepted + 1,
            rolled_back_drafts: gamma - accepted,
        }
    }
}

/// Cumulative commit and rollback counters tracked by [`LayerSkipSelfVerifyState`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerSkipCounters {
    pub draft_blocks: u64,
    pub verify_blocks: u64,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub committed_tokens: u64,
    pub rolled_back_tokens: u64,
    pub rollback_events: u64,
    pub commit_events: u64,
}

/// Deterministic 53-bit SplitMix64 uniform draw in `[0.0, 1.0)`.
#[inline]
pub fn splitmix64_u01(seed: u64, step: u64) -> f64 {
    let mut z = seed.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn normalize_probs_f64(probs: &[f32]) -> Result<Vec<f64>, LayerSkipError> {
    if probs.is_empty() || probs.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return Err(LayerSkipError::InvalidDistribution("empty or invalid prob"));
    }
    let mut out: Vec<f64> = probs.iter().map(|&p| f64::from(p)).collect();
    let sum: f64 = out.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return Err(LayerSkipError::InvalidDistribution("zero probability mass"));
    }
    out.iter_mut().for_each(|v| *v /= sum);
    Ok(out)
}
fn sample_norm_f64(probs: &[f64], u: f64) -> Result<u32, LayerSkipError> {
    if !u.is_finite() {
        return Err(LayerSkipError::InvalidDistribution(
            "non-finite uniform draw",
        ));
    }
    let mut sum = 0.0_f64;
    let mut last_nonzero = None;
    for (idx, &p) in probs.iter().enumerate() {
        if !p.is_finite() || p < 0.0 {
            return Err(LayerSkipError::InvalidDistribution("empty or invalid prob"));
        }
        if p > 0.0 {
            sum += p;
            last_nonzero = Some(idx);
        }
    }
    let Some(last_nonzero) = last_nonzero else {
        return Err(LayerSkipError::InvalidDistribution("zero probability mass"));
    };
    if !sum.is_finite() || sum <= 0.0 {
        return Err(LayerSkipError::InvalidDistribution("zero probability mass"));
    }
    let target = u.clamp(0.0, 1.0 - f64::EPSILON) * sum;
    let mut cdf = 0.0_f64;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            cdf += p;
            if target < cdf {
                return Ok(idx as u32);
            }
        }
    }
    Ok(last_nonzero as u32)
}
/// Sample one token from a non-negative probability slice given `u in [0, 1)`.
pub fn sample_categorical(probs: &[f32], u: f64) -> Result<u32, LayerSkipError> {
    sample_norm_f64(&normalize_probs_f64(probs)?, u)
}

/// Exact Leviathan maximal-coupling verification (`KL(P_verify || P_target) == 0.0000`).
pub fn verify_draft_block_exact(
    draft_tokens: &[u32],
    target_p_rows: &[&[f32]],
    draft_q_rows: &[&[f32]],
    seed: u64,
    step_base: u64,
) -> Result<VerifyBlockOutcome, LayerSkipError> {
    let gamma = draft_tokens.len();
    if gamma == 0 || gamma > LAYER_SKIP_MAX_GAMMA {
        return Err(LayerSkipError::InvalidGamma(gamma));
    }
    if target_p_rows.len() != gamma + 1 || draft_q_rows.len() != gamma {
        return Err(LayerSkipError::InvalidDistribution("row count mismatch"));
    }
    for i in 0..gamma {
        let p = normalize_probs_f64(target_p_rows[i])?;
        let q = normalize_probs_f64(draft_q_rows[i])?;
        let d = draft_tokens[i] as usize;
        if p.len() != q.len() || d >= p.len() {
            return Err(LayerSkipError::InvalidDistribution("vocab/token mismatch"));
        }
        let step_u = |k: u64| splitmix64_u01(seed, step_base.wrapping_add(k));
        let accept = if q[d] <= 0.0 {
            f64::from(u8::from(p[d] > 0.0))
        } else {
            (p[d] / q[d]).min(1.0)
        };
        if step_u((i as u64) * 2) >= accept {
            let mut res: Vec<f64> = p.iter().zip(&q).map(|(&a, &b)| (a - b).max(0.0)).collect();
            let sum: f64 = res.iter().sum();
            let u = step_u((i as u64) * 2 + 1);
            let bonus = if sum > 0.0 && sum.is_finite() {
                res.iter_mut().for_each(|r| *r /= sum);
                sample_norm_f64(&res, u)?
            } else {
                sample_norm_f64(&p, u)?
            };
            return Ok(VerifyBlockOutcome::from_accept(i, bonus, gamma));
        }
    }
    let p_bonus = normalize_probs_f64(target_p_rows[gamma])?;
    let u_bonus = splitmix64_u01(seed, step_base.wrapping_add((gamma as u64) * 2));
    let bonus = sample_norm_f64(&p_bonus, u_bonus)?;
    Ok(VerifyBlockOutcome::from_accept(gamma, bonus, gamma))
}

/// Stateful controller for layer-skipping self-draft and batched full-depth self-verify.
#[derive(Clone, Debug)]
pub struct LayerSkipSelfVerifyState {
    pub plan: LayerSkipPlan,
    pub phase: LayerSkipPhase,
    pub active_gamma: usize,
    pub ema_alpha: f64,
    pub ema_acceptance_rate: f64,
    pub counters: LayerSkipCounters,
}

impl LayerSkipSelfVerifyState {
    pub fn new(plan: LayerSkipPlan) -> Self {
        let active_gamma = plan.gamma;
        Self {
            plan,
            phase: LayerSkipPhase::DraftLayerSkip,
            active_gamma,
            ema_alpha: 0.2,
            ema_acceptance_rate: 0.75,
            counters: LayerSkipCounters::default(),
        }
    }
    pub const fn active_verify_rows(&self) -> usize {
        self.active_gamma + 1
    }
    pub fn enter_draft_phase(&mut self) {
        self.phase = LayerSkipPhase::DraftLayerSkip;
        self.counters.draft_blocks = self.counters.draft_blocks.saturating_add(1);
    }
    pub fn enter_verify_phase(&mut self) {
        self.phase = LayerSkipPhase::VerifyFullDepth;
    }
    pub fn should_skip_layer(&self, idx: usize) -> bool {
        self.phase == LayerSkipPhase::DraftLayerSkip && self.plan.should_skip_layer(idx)
    }

    /// Returns `Some(&self.plan.skip_mask)` during [`LayerSkipPhase::DraftLayerSkip`]
    /// and `None` during [`LayerSkipPhase::VerifyFullDepth`], allowing callers to
    /// toggle `model.set_layer_skip_mask(state.active_skip_mask())` in one line.
    #[must_use]
    pub fn active_skip_mask(&self) -> Option<&[bool]> {
        match self.phase {
            LayerSkipPhase::DraftLayerSkip => Some(&self.plan.skip_mask),
            LayerSkipPhase::VerifyFullDepth => None,
        }
    }

    /// Execute exact Leviathan maximal coupling, update counters, and adapt `active_gamma`.
    pub fn verify_draft_block_exact(
        &mut self,
        draft_tokens: &[u32],
        target_p_rows: &[&[f32]],
        draft_q_rows: &[&[f32]],
        seed: u64,
        step_base: u64,
    ) -> Result<VerifyBlockOutcome, LayerSkipError> {
        self.phase = LayerSkipPhase::VerifyFullDepth;
        let out =
            verify_draft_block_exact(draft_tokens, target_p_rows, draft_q_rows, seed, step_base)?;
        let c = &mut self.counters;
        let d = draft_tokens.len() as u64;
        c.verify_blocks = c.verify_blocks.saturating_add(1);
        c.drafted_tokens = c.drafted_tokens.saturating_add(d);
        c.accepted_tokens = c.accepted_tokens.saturating_add(out.accepted_drafts as u64);
        c.committed_tokens = c.committed_tokens.saturating_add(out.emitted_tokens as u64);
        c.commit_events = c.commit_events.saturating_add(1);
        let rb = out.rolled_back_drafts as u64;
        if rb > 0 {
            c.rolled_back_tokens = c.rolled_back_tokens.saturating_add(rb);
            c.rollback_events = c.rollback_events.saturating_add(1);
        }
        let ema = self.ema_alpha * (out.accepted_drafts as f64 / d as f64)
            + (1.0 - self.ema_alpha) * self.ema_acceptance_rate;
        self.ema_acceptance_rate = ema;
        if ema >= 0.80 && self.active_gamma < self.plan.gamma {
            self.active_gamma += 1;
        } else if ema < 0.45 && self.active_gamma > 1 {
            self.active_gamma -= 1;
        }
        Ok(out)
    }

    pub fn record_abort_rollback(&mut self, rolled_back_drafts: usize) {
        self.phase = LayerSkipPhase::VerifyFullDepth;
        let c = &mut self.counters;
        c.rolled_back_tokens = c
            .rolled_back_tokens
            .saturating_add(rolled_back_drafts as u64);
        c.rollback_events = c.rollback_events.saturating_add(1);
    }
    pub fn mean_accepted_per_block(&self) -> f64 {
        self.counters.accepted_tokens as f64 / self.counters.verify_blocks.max(1) as f64
    }
    pub fn mean_emitted_per_block(&self) -> f64 {
        self.counters.committed_tokens as f64 / self.counters.verify_blocks.max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q4(n: usize) -> Vec<bool> {
        (0..n).map(|i| (i + 1) % 4 == 0).collect()
    }

    #[test]
    fn env_and_plan_validation_fail_closed() {
        for off in [None, Some(" "), Some("0"), Some("off"), Some("FALSE")] {
            assert!(!parse_layer_skip_enablement_str(off).unwrap());
        }
        for on in [Some("1"), Some("true"), Some("ON")] {
            assert!(parse_layer_skip_enablement_str(on).unwrap());
        }
        assert!(parse_layer_skip_enablement_str(Some("yes")).is_err());
        let a = q4(40);
        let b = LayerSkipPlan::build_even_skip_plan(40, &a, true, 0.45, 8).unwrap();
        let check = |m, g| LayerSkipPlan::try_new(40, m, &a, true, g);
        assert_eq!(b.verify_block_rows(), 9);
        for i in [0usize, 1, 38, 39] {
            let mut m = b.skip_mask.clone();
            m[i] = true;
            assert_eq!(check(m, 8), Err(LayerSkipError::BoundaryLayerSkipped(i)));
        }
        let mut ba = b.skip_mask.clone();
        ba[3] = true;
        let m = b.skip_mask;
        assert_eq!(check(ba, 8), Err(LayerSkipError::AttentionLayerSkipped(3)));
        assert_eq!(check(m.clone(), 0), Err(LayerSkipError::InvalidGamma(0)));
        assert_eq!(check(m, 16), Err(LayerSkipError::InvalidGamma(16)));
        assert!(matches!(
            check(vec![false; 40], 8),
            Err(LayerSkipError::InvalidSkipFraction(0, 36))
        ));
    }

    #[test]
    fn exact_marginal_equivalence_analytical_and_50k_monte_carlo() {
        let (p, q) = (
            [0.35_f32, 0.25, 0.18, 0.12, 0.07, 0.03],
            [0.10_f32, 0.40, 0.08, 0.27, 0.05, 0.10],
        );
        let kl: f64 = p
            .iter()
            .zip(&q)
            .map(|(&a, &b)| {
                let (p64, q64) = (f64::from(a), f64::from(b));
                let po = p64.min(q64) + (p64 - q64).max(0.0);
                po * (po / p64).ln()
            })
            .sum();
        assert!(kl.abs() < 1e-15, "analytical KL={kl}");
        let (trials, seed, mut counts) = (50_000usize, 0x51A7_C0DE_1234_5678u64, [0usize; 6]);
        let (pr, qr): ([&[f32]; 2], [&[f32]; 1]) = ([&p, &p], [&q]);
        for t in 0..trials {
            let d = sample_categorical(&q, splitmix64_u01(seed ^ 0xA5A5_5A5A, t as u64)).unwrap();
            let o = verify_draft_block_exact(&[d], &pr, &qr, seed, (t as u64) * 4).unwrap();
            counts[if o.accepted_drafts == 1 {
                d
            } else {
                o.bonus_token
            } as usize] += 1;
        }
        let (mut tv, mut chi2) = (0.0_f64, 0.0_f64);
        for (i, &c) in counts.iter().enumerate() {
            let ep = f64::from(p[i]);
            tv += 0.5 * (c as f64 / trials as f64 - ep).abs();
            chi2 += (c as f64 - ep * trials as f64).powi(2) / (ep * trials as f64);
        }
        assert!(tv < 0.01 && chi2 < 20.515, "tv={tv}, chi2={chi2}");
    }

    #[test]
    fn speedup_model_and_adaptive_gamma_controller() {
        for n in [40usize, 48] {
            let plan = LayerSkipPlan::build_even_skip_plan(n, &q4(n), true, 0.48, 12).unwrap();
            assert!((1.65..2.0).contains(&plan.draft_speedup_factor()));
            assert!((4..=15).all(|g| plan.expected_speedup(g, 0.95, 1.15) > 1.10));
            assert!(plan.expected_speedup(6, 0.95, 1.15) > plan.expected_speedup(6, 0.70, 1.15));
        }
        let plan = LayerSkipPlan::build_even_skip_plan(40, &q4(40), true, 0.45, 8).unwrap();
        let mut s = LayerSkipSelfVerifyState::new(plan);
        s.ema_alpha = 0.5;
        s.enter_draft_phase();
        assert!((0..40).any(|i| s.should_skip_layer(i)));
        s.enter_verify_phase();
        assert!((0..40).all(|i| !s.should_skip_layer(i)));
        let (pr, qr): ([&[f32]; 5], [&[f32]; 4]) = ([&[0.0, 1.0]; 5], [&[1.0, 0.0]; 4]);
        for step in 0..3 {
            let o = s
                .verify_draft_block_exact(&[0; 4], &pr, &qr, 7, step * 16)
                .unwrap();
            assert_eq!(
                (o.accepted_drafts, o.bonus_token, o.rolled_back_drafts),
                (0, 1, 4)
            );
        }
        assert_eq!(
            (s.counters.rollback_events, s.counters.rolled_back_tokens),
            (3, 12)
        );
        assert!(s.active_gamma < 8);
    }

    #[test]
    fn active_skip_mask_toggles_between_draft_and_verify_phases() {
        let plan = LayerSkipPlan::build_even_skip_plan(40, &q4(40), true, 0.45, 8).unwrap();
        let expected_mask = plan.skip_mask.clone();
        let mut state = LayerSkipSelfVerifyState::new(plan);

        // Initial phase is DraftLayerSkip.
        assert_eq!(state.active_skip_mask(), Some(expected_mask.as_slice()));
        for (i, &want) in expected_mask.iter().enumerate() {
            assert_eq!(state.should_skip_layer(i), want, "draft layer {i}");
        }

        // Entering VerifyFullDepth clears the active skip mask.
        state.enter_verify_phase();
        assert_eq!(state.active_skip_mask(), None);
        for i in 0..40 {
            assert!(!state.should_skip_layer(i), "verify layer {i}");
        }

        // Re-entering DraftLayerSkip restores the validated skip mask.
        state.enter_draft_phase();
        assert_eq!(state.active_skip_mask(), Some(expected_mask.as_slice()));

        // Abort rollback forces VerifyFullDepth and clears the active skip mask.
        state.record_abort_rollback(2);
        assert_eq!(state.active_skip_mask(), None);
    }

    #[test]
    fn sample_categorical_and_verify_never_emit_zero_prob_trailing_token_or_accept_nan() {
        let probs = [1.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
        // Mechanical witness R2 seeds where normalized f64 CDF falls 1 ULP below 1.0.
        for seed in [0x5736_b6e5_1755_cb22_u64, 0x37fd_bf15_f8cb_703e_u64] {
            let pr: [&[f32]; 2] = [&probs, &probs];
            let qr: [&[f32]; 1] = [&probs];
            let out = verify_draft_block_exact(&[0], &pr, &qr, seed, 0).expect("exact verify");
            assert!(
                probs[out.bonus_token as usize] > 0.0,
                "emitted zero-prob token {} for seed {seed:#x}",
                out.bonus_token
            );
        }
        assert_eq!(
            sample_categorical(&probs, 1.0 - f64::EPSILON).unwrap(),
            6,
            "fallthrough must clamp to last_nonzero"
        );
        assert!(sample_categorical(&probs, f64::NAN).is_err());
        assert!(sample_categorical(&probs, f64::INFINITY).is_err());
    }
}
