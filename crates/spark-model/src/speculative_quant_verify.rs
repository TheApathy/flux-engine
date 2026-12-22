// SPDX-License-Identifier: AGPL-3.0-only

//! Fast-Quant Draft + Batched `M <= 16` BF16/Dense Exact Self-Verification (Theorem #25).
//!
//! Enables zero-external-drafter speculative decoding with `gamma in 1..=15`
//! (`M = gamma + 1 <= 16` verify block) under two dual-view residencies:
//! 1. [`DualViewResidency::DualPlaneNvfp4`]: `W_hi` (`4.5 bpw`) fast draft view +
//!    `W_hi + 0.125 * W_lo` (`8.5 bpw`) verify view (`gemm_autoematic.rs`).
//! 2. [`DualViewResidency::QtipWithResidentVerify`]: decode-only QTIP
//!    (`standalone_prefill == false`) draft view paired with resident native
//!    BF16/NVFP4/FP8 verify weights, gated by a fail-closed UMA headroom guard.
//!
//! Opt-in only via `ATLAS_QUANT_DRAFT_BF16_VERIFY=1` or `--quant-draft-bf16-verify`.

use std::fmt;

use crate::REJECTION_Q_ROW_CAP;

/// Default draft-distribution candidate stride (`q_cand_ids` / `q_probs` columns per row).
pub use crate::REJECTION_Q_STRIDE;

/// Rows reserved per sequence slot inside `(q_cand_ids, q_probs)`
/// (`64` slots × `16` rows/slot = `1024` = `REJECTION_Q_ROW_CAP`).
///
/// Distinct from [`REJECTION_Q_STRIDE`] (`20`), which is the candidate columns per row.
pub const REJECTION_SLOT_STRIDE: usize = QUANT_VERIFY_MAX_BLOCK_ROWS;

/// Environment variable activating Theorem #25 quant-draft / exact-verify mode.
pub const QUANT_DRAFT_BF16_VERIFY_ENV: &str = "ATLAS_QUANT_DRAFT_BF16_VERIFY";

/// Maximum draft tokens per verify step (`gamma + 1 <= 16` verify rows).
pub const QUANT_VERIFY_MAX_GAMMA: usize = 15;

/// Maximum verify block width (`M = gamma + 1 <= 16`).
pub const QUANT_VERIFY_MAX_BLOCK_ROWS: usize = QUANT_VERIFY_MAX_GAMMA + 1;

/// Default safety headroom reserved on UMA systems (16 GiB).
pub const DEFAULT_QUANT_VERIFY_UMA_HEADROOM_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Active precision view inside [`QuantSelfVerifyProposer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantViewMode {
    /// Fast quantized draft forward (`W_hi` 4.5 bpw or QTIP decode-only).
    DraftFastQuant,
    /// Exact resident verify forward (`W_hi + 0.125 * W_lo` or BF16/NVFP4).
    VerifyExactDense,
}

/// Dual-view weight residency admitted for Theorem #25 self-verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualViewResidency {
    /// Shared-scale `DualPlaneNvfp4Weight` (`W_hi` draft + `W_hi + 0.125 * W_lo` verify).
    DualPlaneNvfp4 { weight_bytes: usize },
    /// Decode-only QTIP draft paired with resident native BF16/NVFP4/FP8 verify weights.
    QtipWithResidentVerify {
        qtip_draft_bytes: usize,
        verify_resident_bytes: usize,
        standalone_prefill: bool,
    },
}

impl DualViewResidency {
    /// Total resident weight footprint requiring UMA headroom verification.
    #[must_use]
    pub const fn total_resident_bytes(self) -> usize {
        match self {
            Self::DualPlaneNvfp4 { weight_bytes } => weight_bytes,
            Self::QtipWithResidentVerify {
                qtip_draft_bytes,
                verify_resident_bytes,
                ..
            } => qtip_draft_bytes.saturating_add(verify_resident_bytes),
        }
    }
}

/// Fail-closed error returned by Theorem #25 configuration, admission, or coupling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantVerifyError {
    NonUtf8,
    InvalidToken(String),
    InvalidGamma {
        gamma: usize,
        max_gamma: usize,
    },
    StandalonePrefillDisallowed,
    InsufficientUmaHeadroom {
        available_bytes: usize,
        required_bytes: usize,
        headroom_bytes: usize,
    },
    Overflow(&'static str),
    InvalidDistribution(&'static str),
}

impl fmt::Display for QuantVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUtf8 => write!(f, "{QUANT_DRAFT_BF16_VERIFY_ENV} must contain valid UTF-8"),
            Self::InvalidToken(raw) => write!(
                f,
                "{QUANT_DRAFT_BF16_VERIFY_ENV} must be 0/1/false/true/off/on, got {raw:?}"
            ),
            Self::InvalidGamma { gamma, max_gamma } => write!(
                f,
                "quant self-verify gamma={gamma} must be in 1..={max_gamma} (M <= 16)"
            ),
            Self::StandalonePrefillDisallowed => write!(
                f,
                "QTIP quant self-verify requires decode-only QTIP (standalone_prefill=false) \
                 paired with resident BF16/NVFP4 verify weights"
            ),
            Self::InsufficientUmaHeadroom {
                available_bytes,
                required_bytes,
                headroom_bytes,
            } => write!(
                f,
                "insufficient UMA headroom for dual-view residency: available={available_bytes} B, \
                 required={required_bytes} B + headroom={headroom_bytes} B"
            ),
            Self::Overflow(ctx) => write!(f, "checked integer overflow in {ctx}"),
            Self::InvalidDistribution(msg) => write!(f, "invalid verify distribution: {msg}"),
        }
    }
}

impl std::error::Error for QuantVerifyError {}

/// Validated configuration for [`QuantSelfVerifyProposer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantSelfVerifyConfig {
    pub enabled: bool,
    pub gamma: usize,
    pub uma_headroom_bytes: usize,
}

impl Default for QuantSelfVerifyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            gamma: 8,
            uma_headroom_bytes: DEFAULT_QUANT_VERIFY_UMA_HEADROOM_BYTES,
        }
    }
}

impl QuantSelfVerifyConfig {
    /// Construct and validate a configuration (`gamma` in `1..=15`).
    ///
    /// # Errors
    /// Returns [`QuantVerifyError::InvalidGamma`] if `gamma == 0 || gamma > 15`.
    pub fn try_new(
        enabled: bool,
        gamma: usize,
        uma_headroom_bytes: usize,
    ) -> Result<Self, QuantVerifyError> {
        if gamma == 0 || gamma > QUANT_VERIFY_MAX_GAMMA {
            return Err(QuantVerifyError::InvalidGamma {
                gamma,
                max_gamma: QUANT_VERIFY_MAX_GAMMA,
            });
        }
        Ok(Self {
            enabled,
            gamma,
            uma_headroom_bytes,
        })
    }

    /// Parse `ATLAS_QUANT_DRAFT_BF16_VERIFY` from the process environment.
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or unrecognized tokens.
    pub fn parse_enablement_env() -> Result<bool, QuantVerifyError> {
        let raw = std::env::var_os(QUANT_DRAFT_BF16_VERIFY_ENV);
        Self::parse_enablement_os(raw.as_deref())
    }

    /// Parse an optional OS string for `ATLAS_QUANT_DRAFT_BF16_VERIFY`.
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or invalid boolean tokens.
    pub fn parse_enablement_os(raw: Option<&std::ffi::OsStr>) -> Result<bool, QuantVerifyError> {
        let Some(os_val) = raw else {
            return Ok(false);
        };
        let utf8 = os_val.to_str().ok_or(QuantVerifyError::NonUtf8)?;
        Self::parse_enablement_str(Some(utf8))
    }

    /// Parse an optional string token for `ATLAS_QUANT_DRAFT_BF16_VERIFY`.
    ///
    /// # Errors
    /// Fails closed on unrecognized non-empty tokens.
    pub fn parse_enablement_str(raw: Option<&str>) -> Result<bool, QuantVerifyError> {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(false);
        };
        match trimmed.to_ascii_lowercase().as_str() {
            "0" | "false" | "off" => Ok(false),
            "1" | "true" | "on" => Ok(true),
            _ => Err(QuantVerifyError::InvalidToken(trimmed.to_owned())),
        }
    }
}

/// Fail-closed UMA headroom preflight guard using checked arithmetic.
///
/// # Errors
/// Returns [`QuantVerifyError::Overflow`] or [`QuantVerifyError::InsufficientUmaHeadroom`]
/// when `available_uma_bytes < required_bytes + headroom_bytes`.
pub fn check_uma_headroom(
    available_uma_bytes: usize,
    required_bytes: usize,
    headroom_bytes: usize,
) -> Result<(), QuantVerifyError> {
    let needed = required_bytes
        .checked_add(headroom_bytes)
        .ok_or(QuantVerifyError::Overflow("uma_headroom_bytes"))?;
    if available_uma_bytes < needed {
        return Err(QuantVerifyError::InsufficientUmaHeadroom {
            available_bytes: available_uma_bytes,
            required_bytes,
            headroom_bytes,
        });
    }
    Ok(())
}

/// Verify `M <= 16` `q_row` non-aliasing bounds against [`REJECTION_SLOT_STRIDE`] (`16` rows/slot)
/// and `REJECTION_Q_ROW_CAP` (`1024` total rows = `64` slots × `16` rows) from `device_topk.rs`.
///
/// # Errors
/// Returns an error if `block_rows == 0 || block_rows > 16` or slot range exceeds `REJECTION_Q_ROW_CAP`.
pub fn validate_verify_qrow_bounds(
    slot_idx: usize,
    block_rows: usize,
) -> Result<(), QuantVerifyError> {
    if block_rows == 0 || block_rows > QUANT_VERIFY_MAX_BLOCK_ROWS {
        return Err(QuantVerifyError::InvalidGamma {
            gamma: block_rows.saturating_sub(1),
            max_gamma: QUANT_VERIFY_MAX_GAMMA,
        });
    }
    if REJECTION_SLOT_STRIDE < QUANT_VERIFY_MAX_BLOCK_ROWS {
        return Err(QuantVerifyError::Overflow("REJECTION_SLOT_STRIDE < 16"));
    }
    let start = slot_idx
        .checked_mul(REJECTION_SLOT_STRIDE)
        .ok_or(QuantVerifyError::Overflow("q_row_start"))?;
    let end = start
        .checked_add(block_rows)
        .ok_or(QuantVerifyError::Overflow("q_row_end"))?;
    if end > REJECTION_Q_ROW_CAP {
        return Err(QuantVerifyError::Overflow(
            "q_row exceeds REJECTION_Q_ROW_CAP",
        ));
    }
    Ok(())
}

/// Dual-view proposer and exact `M <= 16` verifier controller (Theorem #25).
#[derive(Clone, Debug)]
pub struct QuantSelfVerifyProposer {
    config: QuantSelfVerifyConfig,
    residency: DualViewResidency,
    view_mode: QuantViewMode,
    drafted_total: u64,
    accepted_total: u64,
    verify_steps: u64,
}

impl QuantSelfVerifyProposer {
    /// Admit and initialize a [`QuantSelfVerifyProposer`] after checking residency
    /// and UMA headroom preflight guards.
    ///
    /// # Errors
    /// Fails closed if `gamma` is invalid, `standalone_prefill == true` on QTIP,
    /// or UMA headroom is insufficient.
    pub fn try_new(
        config: QuantSelfVerifyConfig,
        residency: DualViewResidency,
        available_uma_bytes: usize,
    ) -> Result<Self, QuantVerifyError> {
        let validated = QuantSelfVerifyConfig::try_new(
            config.enabled,
            config.gamma,
            config.uma_headroom_bytes,
        )?;
        if let DualViewResidency::QtipWithResidentVerify {
            standalone_prefill: true,
            ..
        } = residency
        {
            return Err(QuantVerifyError::StandalonePrefillDisallowed);
        }
        check_uma_headroom(
            available_uma_bytes,
            residency.total_resident_bytes(),
            validated.uma_headroom_bytes,
        )?;
        Ok(Self {
            config: validated,
            residency,
            view_mode: QuantViewMode::DraftFastQuant,
            drafted_total: 0,
            accepted_total: 0,
            verify_steps: 0,
        })
    }

    /// Current active weight view (`DraftFastQuant` or `VerifyExactDense`).
    #[must_use]
    pub const fn view_mode(&self) -> QuantViewMode {
        self.view_mode
    }

    /// Configured draft depth `gamma` (`1..=15`).
    #[must_use]
    pub const fn gamma(&self) -> usize {
        self.config.gamma
    }

    /// Resident dual-view backing descriptor.
    #[must_use]
    pub const fn residency(&self) -> DualViewResidency {
        self.residency
    }

    /// Switch active forward execution to fast quantized drafting (`W_hi` or QTIP).
    pub fn switch_to_draft(&mut self) {
        self.view_mode = QuantViewMode::DraftFastQuant;
    }

    /// Switch active forward execution to exact batched verification (`M <= 16`).
    pub fn switch_to_verify(&mut self) {
        self.view_mode = QuantViewMode::VerifyExactDense;
    }

    /// Validate and return the batched verify row count `draft_len + 1 <= 16`.
    ///
    /// # Errors
    /// Returns [`QuantVerifyError::InvalidGamma`] if `draft_len == 0` or `draft_len > self.gamma`.
    pub fn verify_block_rows(&self, draft_len: usize) -> Result<usize, QuantVerifyError> {
        if draft_len == 0 || draft_len > self.config.gamma {
            return Err(QuantVerifyError::InvalidGamma {
                gamma: draft_len,
                max_gamma: self.config.gamma,
            });
        }
        Ok(draft_len + 1)
    }

    /// Record statistics for one verify step.
    pub fn record_step(&mut self, drafted: usize, accepted: usize) {
        self.drafted_total = self.drafted_total.saturating_add(drafted as u64);
        self.accepted_total = self.accepted_total.saturating_add(accepted as u64);
        self.verify_steps = self.verify_steps.saturating_add(1);
    }

    /// Mean accepted draft tokens per verify step.
    #[must_use]
    pub fn mean_accepted(&self) -> f64 {
        if self.verify_steps == 0 {
            0.0
        } else {
            self.accepted_total as f64 / self.verify_steps as f64
        }
    }
}

#[inline]
#[must_use]
fn splitmix64_raw(seed: u64, step: u64) -> u64 {
    let mut z = seed.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
#[must_use]
fn splitmix64_u01_f64(seed: u64, step: u64) -> f64 {
    ((splitmix64_raw(seed, step) >> 11) as f64) * (1.0_f64 / ((1u64 << 53) as f64))
}

/// Deterministic SplitMix64 uniform draw strictly in `[0.0, 1.0)`.
///
/// Uses an exact 24-bit dyadic rational (`(z >> 40) * 2^-24`), guaranteeing every
/// returned `f32` satisfies `0.0 <= u < 1.0` without rounding to `1.0`.
#[inline]
#[must_use]
pub fn splitmix64_u01(seed: u64, step: u64) -> f32 {
    let z = splitmix64_raw(seed, step);
    // Exact 24-bit mantissa in [0, 2^24 - 1] scaled by exact 2^-24 stays strictly in [0, 1).
    ((z >> 40) as f32) * (1.0_f32 / ((1u32 << 24) as f32))
}

fn validate_and_normalize_f64(probs: &[f32]) -> Result<Vec<f64>, QuantVerifyError> {
    if probs.is_empty() {
        return Err(QuantVerifyError::InvalidDistribution(
            "empty probability row",
        ));
    }
    let mut out = Vec::with_capacity(probs.len());
    let mut sum = 0.0_f64;
    for &p in probs {
        if !p.is_finite() || p < 0.0 {
            return Err(QuantVerifyError::InvalidDistribution(
                "negative or non-finite probability",
            ));
        }
        let pf = f64::from(p);
        out.push(pf);
        sum += pf;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(QuantVerifyError::InvalidDistribution(
            "zero probability mass",
        ));
    }
    for v in &mut out {
        *v /= sum;
    }
    Ok(out)
}

fn sample_categorical_f64(probs: &[f64], u: f64) -> Result<u32, QuantVerifyError> {
    if probs.is_empty() {
        return Err(QuantVerifyError::InvalidDistribution(
            "empty probability row",
        ));
    }
    if !u.is_finite() {
        return Err(QuantVerifyError::InvalidDistribution(
            "non-finite uniform draw",
        ));
    }
    let mut sum = 0.0_f64;
    let mut last_nonzero = None;
    for (idx, &p) in probs.iter().enumerate() {
        if !p.is_finite() || p < 0.0 {
            return Err(QuantVerifyError::InvalidDistribution(
                "negative or non-finite probability",
            ));
        }
        if p > 0.0 {
            sum += p;
            last_nonzero = Some(idx);
        }
    }
    let Some(last_nonzero) = last_nonzero else {
        return Err(QuantVerifyError::InvalidDistribution(
            "zero probability mass",
        ));
    };
    if !sum.is_finite() || sum <= 0.0 {
        return Err(QuantVerifyError::InvalidDistribution(
            "zero probability mass",
        ));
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

/// Sample a single token from `probs` given finite `u in [0, 1)`.
///
/// Guarantees a zero-probability token is never returned.
pub fn sample_categorical(probs: &[f32], u: f32) -> Result<u32, QuantVerifyError> {
    if !u.is_finite() {
        return Err(QuantVerifyError::InvalidDistribution(
            "non-finite uniform draw",
        ));
    }
    let norm = validate_and_normalize_f64(probs)?;
    sample_categorical_f64(&norm, f64::from(u))
}

/// Exact Leviathan maximal-coupling verification for a block of `gamma` drafts
/// (`p_rows.len() == draft_tokens.len() + 1 <= 16`).
///
/// Returns `(num_accepted, bonus_token)` where `num_accepted in 0..=draft_tokens.len()`.
/// Guarantees exact marginal equivalence (`KL(P_verify || P_target) = 0`) regardless
/// of draft-model divergence `q != p`.
///
/// # Errors
/// Returns [`QuantVerifyError`] on invalid row counts, vocab mismatches, or
/// non-finite/negative distributions.
pub fn leviathan_maximal_coupling_verify(
    draft_tokens: &[u32],
    p_rows: &[&[f32]],
    q_rows: &[&[f32]],
    seed: u64,
    step_base: u64,
) -> Result<(usize, u32), QuantVerifyError> {
    let gamma = draft_tokens.len();
    if gamma == 0 || gamma > QUANT_VERIFY_MAX_GAMMA {
        return Err(QuantVerifyError::InvalidGamma {
            gamma,
            max_gamma: QUANT_VERIFY_MAX_GAMMA,
        });
    }
    if p_rows.len() != gamma + 1 || q_rows.len() != gamma {
        return Err(QuantVerifyError::InvalidDistribution(
            "expected p_rows.len() == gamma + 1 and q_rows.len() == gamma",
        ));
    }
    let mut p_norms = Vec::with_capacity(gamma + 1);
    for &p in p_rows {
        p_norms.push(validate_and_normalize_f64(p)?);
    }
    let mut q_norms = Vec::with_capacity(gamma);
    for (i, &q) in q_rows.iter().enumerate() {
        let q_norm = validate_and_normalize_f64(q)?;
        if p_norms[i].len() != q_norm.len() {
            return Err(QuantVerifyError::InvalidDistribution(
                "p/q vocab mismatch or empty",
            ));
        }
        if (draft_tokens[i] as usize) >= p_norms[i].len() {
            return Err(QuantVerifyError::InvalidDistribution(
                "draft token out of vocab",
            ));
        }
        q_norms.push(q_norm);
    }

    for i in 0..gamma {
        let p = &p_norms[i];
        let q = &q_norms[i];
        let d = draft_tokens[i] as usize;
        let pv = p[d];
        let qv = q[d];
        let accept_prob = if qv <= 0.0 {
            if pv > 0.0 { 1.0 } else { 0.0 }
        } else {
            (pv / qv).min(1.0)
        };
        let u_acc = splitmix64_u01_f64(seed, step_base.wrapping_add((i as u64) * 2));
        if u_acc >= accept_prob {
            let residual: Vec<f64> = p
                .iter()
                .zip(q.iter())
                .map(|(&pi, &qi)| (pi - qi).max(0.0))
                .collect();
            let res_sum: f64 = residual.iter().sum();
            let u_res = splitmix64_u01_f64(seed, step_base.wrapping_add((i as u64) * 2 + 1));
            let bonus = if res_sum > 0.0 && res_sum.is_finite() {
                sample_categorical_f64(&residual, u_res)?
            } else {
                sample_categorical_f64(p, u_res)?
            };
            return Ok((i, bonus));
        }
    }
    let u_bonus = splitmix64_u01_f64(seed, step_base.wrapping_add((gamma as u64) * 2));
    let bonus = sample_categorical_f64(&p_norms[gamma], u_bonus)?;
    Ok((gamma, bonus))
}

std::thread_local! {
    static ACTIVE_QUANT_VIEW: std::cell::Cell<Option<QuantViewMode>> = const { std::cell::Cell::new(None) };
}

pub(crate) struct QuantViewScopeGuard(Option<QuantViewMode>);
impl Drop for QuantViewScopeGuard {
    fn drop(&mut self) {
        ACTIVE_QUANT_VIEW.with(|c| c.set(self.0));
    }
}
pub(crate) fn enter_quant_view_scope(mode: Option<QuantViewMode>) -> QuantViewScopeGuard {
    QuantViewScopeGuard(ACTIVE_QUANT_VIEW.with(|c| c.replace(mode)))
}
#[must_use]
pub(crate) fn current_quant_view_mode() -> Option<QuantViewMode> {
    ACTIVE_QUANT_VIEW.with(std::cell::Cell::get)
}

#[cfg(test)]
#[path = "speculative_quant_verify_tests.rs"]
mod tests;

#[cfg(test)]
mod p0_regression_tests {
    use super::*;

    #[test]
    fn splitmix64_u01_strictly_unit_interval_and_rejects_bad_samples() {
        for seed in [
            0xaf98_9bf3_a65d_a049_u64,
            0xc216_829c_5a8f_dcef_u64,
            0,
            u64::MAX,
        ] {
            let u32_val = splitmix64_u01(seed, 0);
            assert!(
                (0.0_f32..1.0_f32).contains(&u32_val),
                "u32_val={u32_val} out of [0, 1)"
            );
            let u64_val = splitmix64_u01_f64(seed, 0);
            assert!(
                (0.0_f64..1.0_f64).contains(&u64_val),
                "u64_val={u64_val} out of [0, 1)"
            );
        }
        assert_eq!(sample_categorical(&[0.0, 1.0], 0.0).unwrap(), 1);
        assert_eq!(sample_categorical(&[1.0, 0.0], 0.999_999_94).unwrap(), 0);
        assert!(sample_categorical(&[1.0, 0.0], f32::NAN).is_err());
        assert!(sample_categorical(&[1.0, 0.0], f32::INFINITY).is_err());
    }

    #[test]
    fn leviathan_validates_full_rows_and_falls_back_when_residual_is_zero() {
        // Witness R1c: p <= q within 1 ULP must not fail with "zero probability mass".
        let p = [0.499_999_94_f32, 0.5];
        let q = [0.5_f32, 0.5];
        let (acc, bonus) =
            leviathan_maximal_coupling_verify(&[0], &[&p, &p], &[&q], 0xaf98_9bf3_a65d_a049, 0)
                .expect("near-equal normalized rows must succeed");
        assert!(acc <= 1);
        assert!(bonus < 2);

        // Non-finite or negative entries at k != d must fail closed.
        let p_bad = [0.1_f32, f32::NAN, 0.9];
        let p_ok = [1.0_f32, 0.0, 0.0];
        let q_bad = [0.9_f32, -10.0, 0.1];
        assert!(
            leviathan_maximal_coupling_verify(&[0], &[&p_bad, &p_ok], &[&q_bad], 1, 0).is_err()
        );
    }

    #[test]
    fn qrow_bounds_uses_slot_stride_16_across_all_64_slots() {
        assert_eq!(REJECTION_SLOT_STRIDE, 16);
        assert_eq!(REJECTION_Q_STRIDE, 20);
        for slot in 0..64 {
            assert!(
                validate_verify_qrow_bounds(slot, 16).is_ok(),
                "slot {slot} with 16 rows must fit in 1024-row buffer"
            );
        }
        assert!(validate_verify_qrow_bounds(64, 1).is_err());
        assert!(validate_verify_qrow_bounds(0, 0).is_err());
        assert!(validate_verify_qrow_bounds(0, 17).is_err());
    }
}
