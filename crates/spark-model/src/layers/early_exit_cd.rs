// SPDX-License-Identifier: AGPL-3.0-only

//! Adaptive plausibility-constrained early-exit Contrastive Decoding (`CD`).
//!
//! Implements Li et al. (*Contrastive Decoding: Open-ended Text Generation as
//! Optimization*) and Chuang et al. (*DoLa: Decoding by Contrasting Layers*)
//! over a mature target distribution (layer-`L` final logits) and a premature
//! or draft amateur distribution (for example, an early-exit layer or draft
//! head logits).
//!
//! Given target logits `z_T` and amateur logits `z_A`, the adaptive
//! plausibility set `V_head` retains only tokens whose target probability is at
//! least `alpha * max_j p_T(j)`:
//!
//! ```text
//! p_T(i) >= alpha * max_j p_T(j)  <=>  z_T[i] >= max_j z_T[j] + ln(alpha)
//! ```
//!
//! Evaluating the plausibility mask directly in logit space cancels the target
//! log-partition constant `Z_T` on both sides, requiring zero `exp`/reduction
//! work to identify `V_head`. Plausible tokens receive calibrated contrastive
//! log-probabilities `(1 + omega) * log_p_T[i] - omega * log_p_A[i]`, while
//! implausible tokens (`z_T[i] < max_j z_T[j] + ln(alpha)`) are masked to
//! [`f32::NEG_INFINITY`] so amateur subtraction never promotes low-probability
//! hallucinations.

use std::fmt;
use std::sync::OnceLock;

/// Default contrastive weight `omega` (`0.0` disables contrastive decoding).
pub const DEFAULT_EARLY_EXIT_CD_OMEGA: f32 = 0.0;

/// Default Li et al. adaptive plausibility ratio `alpha` (`0.10`).
pub const DEFAULT_EARLY_EXIT_CD_ALPHA: f32 = 0.10;

/// Primary process environment variable controlling contrastive weight `omega`.
pub const ENV_ATLAS_EARLY_EXIT_CD_OMEGA: &str = "ATLAS_EARLY_EXIT_CD_OMEGA";

/// Alias environment variable controlling contrastive weight `omega`.
pub const ENV_FLUX_EARLY_EXIT_CD_OMEGA: &str = "FLUX_EARLY_EXIT_CD_OMEGA";

/// Primary process environment variable controlling plausibility ratio `alpha`.
pub const ENV_ATLAS_EARLY_EXIT_CD_ALPHA: &str = "ATLAS_EARLY_EXIT_CD_ALPHA";

/// Alias environment variable controlling plausibility ratio `alpha`.
pub const ENV_FLUX_EARLY_EXIT_CD_ALPHA: &str = "FLUX_EARLY_EXIT_CD_ALPHA";

/// Floor applied to `log_p_amateur` when the amateur head assigns `-inf` to a
/// target-plausible token (`exp(-80) ~ 1.8e-35`, well below FP32 softmax ULP),
/// preventing `-omega * (-inf) -> +inf` from producing `Inf - Inf = NaN` in
/// downstream temperature/softmax passes.
const MIN_AMATEUR_LOG_PROB: f64 = -80.0;

/// Errors returned when validating [`EarlyExitCdConfig`] or applying
/// contrastive decoding to mismatched logit buffers.
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub enum EarlyExitCdError {
    /// `omega` was negative, infinite, or `NaN` (expected finite `>= 0.0`).
    InvalidOmega(f32),
    /// `alpha` was outside `(0.0, 1.0]` or non-finite.
    InvalidAlpha(f32),
    /// `target_logits` and `amateur_logits` had different lengths.
    VocabLengthMismatch {
        /// Length of `target_logits`.
        target_len: usize,
        /// Length of `amateur_logits`.
        amateur_len: usize,
    },
    /// Batched buffer length was not an exact multiple of a non-zero `vocab_size`.
    InvalidBatchShape {
        /// Total element count in the logit slice.
        total_len: usize,
        /// Expected per-row vocabulary width.
        vocab_size: usize,
    },
}

impl fmt::Display for EarlyExitCdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOmega(omega) => {
                write!(
                    f,
                    "invalid early-exit CD omega {omega}: expected finite value >= 0.0"
                )
            }
            Self::InvalidAlpha(alpha) => {
                write!(
                    f,
                    "invalid early-exit CD alpha {alpha}: expected finite value in (0.0, 1.0]"
                )
            }
            Self::VocabLengthMismatch {
                target_len,
                amateur_len,
            } => {
                write!(
                    f,
                    "early-exit CD vocab length mismatch: target={target_len}, amateur={amateur_len}"
                )
            }
            Self::InvalidBatchShape {
                total_len,
                vocab_size,
            } => {
                write!(
                    f,
                    "invalid early-exit CD batch shape: total_len={total_len}, vocab_size={vocab_size}"
                )
            }
        }
    }
}

impl std::error::Error for EarlyExitCdError {}

/// Validated configuration for adaptive plausibility-constrained Contrastive Decoding.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct EarlyExitCdConfig {
    omega: f32,
    alpha: f32,
}

impl EarlyExitCdConfig {
    /// Disabled configuration (`omega = 0.0`, `alpha = 0.10`), acting as an O(1) no-op.
    pub const fn disabled() -> Self {
        Self {
            omega: DEFAULT_EARLY_EXIT_CD_OMEGA,
            alpha: DEFAULT_EARLY_EXIT_CD_ALPHA,
        }
    }

    /// Construct the default disabled configuration (`omega = 0.0`, `alpha = 0.10`).
    pub const fn new() -> Self {
        Self::disabled()
    }

    /// Construct a validated [`EarlyExitCdConfig`].
    ///
    /// # Errors
    /// Returns [`EarlyExitCdError::InvalidOmega`] if `omega` is negative or
    /// non-finite, or [`EarlyExitCdError::InvalidAlpha`] if `alpha` is not in
    /// `(0.0, 1.0]`.
    pub fn try_new(omega: f32, alpha: f32) -> Result<Self, EarlyExitCdError> {
        if !omega.is_finite() || omega < 0.0 {
            return Err(EarlyExitCdError::InvalidOmega(omega));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
            return Err(EarlyExitCdError::InvalidAlpha(alpha));
        }
        // Normalize `-0.0` to `+0.0` so `PartialEq` and formatting are canonical.
        let canonical_omega = if omega == 0.0 { 0.0 } else { omega };
        Ok(Self {
            omega: canonical_omega,
            alpha,
        })
    }

    /// Resolve configuration from explicit raw environment strings.
    ///
    /// Precedence:
    /// - `omega`: `ATLAS_EARLY_EXIT_CD_OMEGA`, else `FLUX_EARLY_EXIT_CD_OMEGA`, else `0.0`.
    /// - `alpha`: `ATLAS_EARLY_EXIT_CD_ALPHA`, else `FLUX_EARLY_EXIT_CD_ALPHA`, else `0.10`.
    ///
    /// Invalid or out-of-range environment values log a warning and fail closed
    /// (`omega -> 0.0`, `alpha -> 0.10`).
    pub fn from_env_vars(
        atlas_omega: Option<&str>,
        flux_omega: Option<&str>,
        atlas_alpha: Option<&str>,
        flux_alpha: Option<&str>,
    ) -> Self {
        let omega = parse_omega_env(atlas_omega, ENV_ATLAS_EARLY_EXIT_CD_OMEGA)
            .or_else(|| parse_omega_env(flux_omega, ENV_FLUX_EARLY_EXIT_CD_OMEGA))
            .unwrap_or(DEFAULT_EARLY_EXIT_CD_OMEGA);

        let alpha = parse_alpha_env(atlas_alpha, ENV_ATLAS_EARLY_EXIT_CD_ALPHA)
            .or_else(|| parse_alpha_env(flux_alpha, ENV_FLUX_EARLY_EXIT_CD_ALPHA))
            .unwrap_or(DEFAULT_EARLY_EXIT_CD_ALPHA);

        Self { omega, alpha }
    }

    /// Read [`EarlyExitCdConfig`] from the current process environment.
    pub fn from_env() -> Self {
        let atlas_omega = std::env::var(ENV_ATLAS_EARLY_EXIT_CD_OMEGA).ok();
        let flux_omega = std::env::var(ENV_FLUX_EARLY_EXIT_CD_OMEGA).ok();
        let atlas_alpha = std::env::var(ENV_ATLAS_EARLY_EXIT_CD_ALPHA).ok();
        let flux_alpha = std::env::var(ENV_FLUX_EARLY_EXIT_CD_ALPHA).ok();
        Self::from_env_vars(
            atlas_omega.as_deref(),
            flux_omega.as_deref(),
            atlas_alpha.as_deref(),
            flux_alpha.as_deref(),
        )
    }

    /// Return the process-wide cached [`EarlyExitCdConfig`] resolved once via [`Self::from_env`].
    pub fn cached_from_env() -> Self {
        static CONFIG: OnceLock<EarlyExitCdConfig> = OnceLock::new();
        *CONFIG.get_or_init(Self::from_env)
    }

    /// Contrastive amateur subtraction weight `omega >= 0.0`.
    #[inline]
    #[must_use]
    pub const fn omega(&self) -> f32 {
        self.omega
    }

    /// Adaptive plausibility threshold ratio `alpha` in `(0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Whether contrastive decoding is active (`omega > 0.0`).
    #[inline]
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.omega > 0.0
    }
}

impl Default for EarlyExitCdConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Diagnostic statistics from one [`apply_contrastive_logits_in_place`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarlyExitCdStats {
    /// `true` when `omega > 0.0` and `target_logits` was non-empty.
    pub applied: bool,
    /// Number of tokens retained inside the adaptive plausibility head `V_head`.
    pub plausible_count: usize,
    /// Number of implausible or non-finite tokens masked to [`f32::NEG_INFINITY`].
    pub masked_count: usize,
    /// Maximum finite target logit `z_max` prior to contrastive adjustment.
    pub max_target_logit: f32,
    /// Direct logit plausibility threshold `z_max + ln(alpha)`.
    pub plausibility_cutoff: f32,
    /// Target log-partition `ln(sum_j exp(z_T[j]))` accumulated in FP64.
    pub target_log_z: f64,
    /// Amateur log-partition `ln(sum_j exp(z_A[j]))` accumulated in FP64.
    pub amateur_log_z: f64,
}

impl EarlyExitCdStats {
    const fn skipped(vocab_len: usize) -> Self {
        Self {
            applied: false,
            plausible_count: vocab_len,
            masked_count: 0,
            max_target_logit: f32::NAN,
            plausibility_cutoff: f32::NEG_INFINITY,
            target_log_z: f64::NAN,
            amateur_log_z: f64::NAN,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct LogPartitionSummary {
    max_finite: f32,
    finite_count: usize,
    pos_inf_count: usize,
    log_z: f64,
}

fn summarize_log_partition(logits: &[f32]) -> LogPartitionSummary {
    let mut max_finite = f32::NEG_INFINITY;
    let mut finite_count = 0usize;
    let mut pos_inf_count = 0usize;

    for &z in logits {
        if z.is_finite() {
            finite_count += 1;
            if z > max_finite {
                max_finite = z;
            }
        } else if z == f32::INFINITY {
            pos_inf_count += 1;
        }
    }

    if pos_inf_count > 0 || finite_count == 0 {
        return LogPartitionSummary {
            max_finite,
            finite_count,
            pos_inf_count,
            log_z: f64::INFINITY,
        };
    }

    let max_f64 = f64::from(max_finite);
    let mut sum_exp = 0.0_f64;
    for &z in logits {
        if z.is_finite() {
            sum_exp += (f64::from(z) - max_f64).exp();
        }
    }
    let log_z = if sum_exp > 0.0 && sum_exp.is_finite() {
        max_f64 + sum_exp.ln()
    } else {
        max_f64
    };

    LogPartitionSummary {
        max_finite,
        finite_count,
        pos_inf_count,
        log_z,
    }
}

#[inline]
fn clamp_finite_f32(val: f64) -> f32 {
    val.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32
}

#[inline]
fn amateur_log_prob(z_a: f32, summary: &LogPartitionSummary, fallback_log_p: f64) -> f64 {
    if z_a.is_nan() {
        // Corrupt amateur lane: fall back to target log-prob so NaN never poisons output.
        return fallback_log_p;
    }
    if summary.pos_inf_count > 0 {
        return if z_a == f32::INFINITY {
            -(summary.pos_inf_count as f64).ln()
        } else {
            MIN_AMATEUR_LOG_PROB
        };
    }
    if summary.finite_count == 0 || !summary.log_z.is_finite() {
        return fallback_log_p;
    }
    if z_a.is_finite() {
        (f64::from(z_a) - summary.log_z).max(MIN_AMATEUR_LOG_PROB)
    } else {
        // `z_a == -inf`: amateur assigns zero support to a target-plausible token.
        MIN_AMATEUR_LOG_PROB
    }
}

/// Apply plausibility-constrained Contrastive Decoding in place onto `target_logits`.
///
/// When `!config.is_enabled()` (`omega == 0.0`) or `target_logits.is_empty()`,
/// `target_logits` is left bit-identical without scanning the vocabulary.
///
/// For active `omega > 0.0`:
/// 1. Computes `max_target` and the direct logit plausibility threshold
///    `cutoff = max_target + alpha.ln()` (`p_T(i) >= alpha * p_T_max` without an
///    extra `exp` pass for masking).
/// 2. Masks every implausible or non-finite token (`z_T[i] < cutoff`) to
///    [`f32::NEG_INFINITY`].
/// 3. Replaces every plausible token (`z_T[i] >= cutoff`) with the calibrated
///    contrastive log-score `(1.0 + omega) * log_p_target[i] - omega * log_p_amateur[i]`.
///
/// # Errors
/// Returns [`EarlyExitCdError::VocabLengthMismatch`] if `target_logits.len()`
/// and `amateur_logits.len()` differ.
pub fn apply_contrastive_logits_in_place(
    target_logits: &mut [f32],
    amateur_logits: &[f32],
    config: EarlyExitCdConfig,
) -> Result<EarlyExitCdStats, EarlyExitCdError> {
    if target_logits.len() != amateur_logits.len() {
        return Err(EarlyExitCdError::VocabLengthMismatch {
            target_len: target_logits.len(),
            amateur_len: amateur_logits.len(),
        });
    }
    if !config.is_enabled() || target_logits.is_empty() {
        return Ok(EarlyExitCdStats::skipped(target_logits.len()));
    }

    let target_summary = summarize_log_partition(target_logits);

    // Degenerate target distribution: `+inf` spikes dominate all finite logits.
    if target_summary.pos_inf_count > 0 {
        let amateur_summary = summarize_log_partition(amateur_logits);
        let log_p_t = -(target_summary.pos_inf_count as f64).ln();
        let omega = f64::from(config.omega());
        let mut plausible_count = 0usize;
        let mut masked_count = 0usize;
        for (z_t, &z_a) in target_logits.iter_mut().zip(amateur_logits) {
            if *z_t == f32::INFINITY {
                let log_p_a = amateur_log_prob(z_a, &amateur_summary, log_p_t);
                *z_t = clamp_finite_f32((1.0 + omega) * log_p_t - omega * log_p_a);
                plausible_count += 1;
            } else {
                *z_t = f32::NEG_INFINITY;
                masked_count += 1;
            }
        }
        return Ok(EarlyExitCdStats {
            applied: true,
            plausible_count,
            masked_count,
            max_target_logit: f32::INFINITY,
            plausibility_cutoff: f32::INFINITY,
            target_log_z: f64::INFINITY,
            amateur_log_z: amateur_summary.log_z,
        });
    }

    // Degenerate all-`-inf` / all-`NaN` target slice: sanitize any `NaN` to `-inf`.
    if target_summary.finite_count == 0 {
        let vocab_len = target_logits.len();
        target_logits.fill(f32::NEG_INFINITY);
        return Ok(EarlyExitCdStats {
            applied: true,
            plausible_count: 0,
            masked_count: vocab_len,
            max_target_logit: f32::NEG_INFINITY,
            plausibility_cutoff: f32::NEG_INFINITY,
            target_log_z: f64::NEG_INFINITY,
            amateur_log_z: f64::NEG_INFINITY,
        });
    }

    let amateur_summary = summarize_log_partition(amateur_logits);
    let max_target = target_summary.max_finite;
    let ln_alpha_f32 = config.alpha().ln();
    let cutoff_f32 = max_target + ln_alpha_f32;
    let cutoff_f64 = f64::from(max_target) + f64::from(ln_alpha_f32);
    let use_f32_cutoff = cutoff_f32.is_finite();

    let omega = f64::from(config.omega());
    let one_plus_omega = 1.0 + omega;
    let target_log_z = target_summary.log_z;

    let mut plausible_count = 0usize;
    let mut masked_count = 0usize;

    for (z_t, &z_a) in target_logits.iter_mut().zip(amateur_logits) {
        let raw_t = *z_t;
        let is_plausible = if !raw_t.is_finite() {
            false
        } else if use_f32_cutoff {
            raw_t >= cutoff_f32
        } else {
            f64::from(raw_t) >= cutoff_f64
        };

        if is_plausible {
            let log_p_target = f64::from(raw_t) - target_log_z;
            let log_p_amateur = amateur_log_prob(z_a, &amateur_summary, log_p_target);
            let combined = one_plus_omega * log_p_target - omega * log_p_amateur;
            *z_t = clamp_finite_f32(combined);
            plausible_count += 1;
        } else {
            *z_t = f32::NEG_INFINITY;
            masked_count += 1;
        }
    }

    Ok(EarlyExitCdStats {
        applied: true,
        plausible_count,
        masked_count,
        max_target_logit: max_target,
        plausibility_cutoff: if use_f32_cutoff {
            cutoff_f32
        } else {
            clamp_finite_f32(cutoff_f64)
        },
        target_log_z,
        amateur_log_z: amateur_summary.log_z,
    })
}

/// Apply [`apply_contrastive_logits_in_place`] across a row-major `[rows, vocab_size]` batch.
///
/// Returns the total number of plausible tokens retained across all rows.
///
/// # Errors
/// Returns [`EarlyExitCdError::VocabLengthMismatch`] if the buffers differ in
/// length, or [`EarlyExitCdError::InvalidBatchShape`] if `vocab_size == 0` or
/// `target_logits.len()` is not divisible by `vocab_size`.
pub fn apply_contrastive_logits_batched_in_place(
    target_logits: &mut [f32],
    amateur_logits: &[f32],
    vocab_size: usize,
    config: EarlyExitCdConfig,
) -> Result<usize, EarlyExitCdError> {
    if target_logits.len() != amateur_logits.len() {
        return Err(EarlyExitCdError::VocabLengthMismatch {
            target_len: target_logits.len(),
            amateur_len: amateur_logits.len(),
        });
    }
    if vocab_size == 0 || !target_logits.len().is_multiple_of(vocab_size) {
        return Err(EarlyExitCdError::InvalidBatchShape {
            total_len: target_logits.len(),
            vocab_size,
        });
    }
    if !config.is_enabled() || target_logits.is_empty() {
        return Ok(target_logits.len());
    }

    let mut total_plausible = 0usize;
    for (t_row, a_row) in target_logits
        .chunks_exact_mut(vocab_size)
        .zip(amateur_logits.chunks_exact(vocab_size))
    {
        let stats = apply_contrastive_logits_in_place(t_row, a_row, config)?;
        total_plausible += stats.plausible_count;
    }
    Ok(total_plausible)
}

fn parse_omega_env(raw: Option<&str>, var_name: &str) -> Option<f32> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<f32>() {
        Ok(val) if val.is_finite() && val >= 0.0 => Some(if val == 0.0 { 0.0 } else { val }),
        _ => {
            tracing::warn!(
                "{var_name}={trimmed:?} is invalid (expected finite float >= 0.0); failing closed to disabled (0.0)"
            );
            Some(DEFAULT_EARLY_EXIT_CD_OMEGA)
        }
    }
}

fn parse_alpha_env(raw: Option<&str>, var_name: &str) -> Option<f32> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<f32>() {
        Ok(val) if val.is_finite() && val > 0.0 && val <= 1.0 => Some(val),
        _ => {
            tracing::warn!(
                "{var_name}={trimmed:?} is invalid (expected finite float in (0.0, 1.0]); falling back to {DEFAULT_EARLY_EXIT_CD_ALPHA}"
            );
            Some(DEFAULT_EARLY_EXIT_CD_ALPHA)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_omega_is_exact_bitwise_noop() {
        let cfg = EarlyExitCdConfig::default();
        assert!(!cfg.is_enabled());
        assert_eq!(cfg.omega(), 0.0);
        assert_eq!(cfg.alpha(), DEFAULT_EARLY_EXIT_CD_ALPHA);

        let original = vec![
            1.25_f32,
            -0.0_f32,
            42.5_f32,
            f32::NEG_INFINITY,
            -9.75_f32,
            0.125_f32,
        ];
        let amateur = vec![100.0_f32, -50.0, 0.0, 12.0, -3.0, 99.0];
        let mut target = original.clone();

        let stats = apply_contrastive_logits_in_place(&mut target, &amateur, cfg)
            .expect("equal-length slices must succeed");
        assert!(!stats.applied);
        assert_eq!(stats.plausible_count, original.len());
        assert_eq!(stats.masked_count, 0);
        for (got, want) in target.iter().zip(&original) {
            assert_eq!(got.to_bits(), want.to_bits(), "expected bit-identical noop");
        }
    }

    #[test]
    fn config_validation_and_env_precedence() {
        assert!(EarlyExitCdConfig::try_new(-0.1, 0.1).is_err());
        assert!(EarlyExitCdConfig::try_new(f32::NAN, 0.1).is_err());
        assert!(EarlyExitCdConfig::try_new(f32::INFINITY, 0.1).is_err());
        assert!(EarlyExitCdConfig::try_new(0.5, 0.0).is_err());
        assert!(EarlyExitCdConfig::try_new(0.5, -0.2).is_err());
        assert!(EarlyExitCdConfig::try_new(0.5, 1.01).is_err());
        assert!(EarlyExitCdConfig::try_new(0.5, f32::NAN).is_err());

        // ATLAS_* overrides FLUX_*; FLUX_* applies when ATLAS_* is unset.
        let cfg_flux = EarlyExitCdConfig::from_env_vars(None, Some("0.35"), None, Some("0.20"));
        assert!(cfg_flux.is_enabled());
        assert!((cfg_flux.omega() - 0.35).abs() < 1e-6);
        assert!((cfg_flux.alpha() - 0.20).abs() < 1e-6);

        let cfg_atlas = EarlyExitCdConfig::from_env_vars(
            Some("0.60"),
            Some("0.35"),
            Some("0.05"),
            Some("0.20"),
        );
        assert!((cfg_atlas.omega() - 0.60).abs() < 1e-6);
        assert!((cfg_atlas.alpha() - 0.05).abs() < 1e-6);

        // Malformed values fail closed safely.
        let cfg_bad =
            EarlyExitCdConfig::from_env_vars(Some("not-a-float"), Some("0.5"), Some("9.9"), None);
        assert!(!cfg_bad.is_enabled());
        assert_eq!(cfg_bad.omega(), 0.0);
        assert_eq!(cfg_bad.alpha(), DEFAULT_EARLY_EXIT_CD_ALPHA);
    }

    #[test]
    fn exact_alpha_plausibility_boundary_matches_probability_ratio() {
        let alpha = 0.10_f32;
        let cfg = EarlyExitCdConfig::try_new(0.50, alpha).expect("valid config");
        let max_z = 8.0_f32;
        let exact_cutoff = max_z + alpha.ln();
        // One IEEE-754 ULP below `exact_cutoff` (positive float ->bits - 1 is smaller).
        let one_ulp_below = f32::from_bits(exact_cutoff.to_bits() - 1);
        let one_ulp_above = f32::from_bits(exact_cutoff.to_bits() + 1);

        let raw_target = [max_z, one_ulp_above, exact_cutoff, one_ulp_below, 1.0_f32];
        // Verify log-space equivalence against explicit normalized probabilities!
        let log_z = summarize_log_partition(&raw_target).log_z;
        let p_max = (f64::from(max_z) - log_z).exp();
        assert!((f64::from(one_ulp_above) - log_z).exp() >= f64::from(alpha) * p_max);
        assert!((f64::from(one_ulp_below) - log_z).exp() < f64::from(alpha) * p_max);

        // Give the implausible token index 4 a strongly negative amateur logit (-50)
        // to prove amateur subtraction NEVER rescues implausible hallucinations.
        let amateur = [2.0_f32, 2.0, 2.0, -20.0, -50.0];
        let mut target = raw_target;

        let stats = apply_contrastive_logits_in_place(&mut target, &amateur, cfg)
            .expect("contrastive logits should succeed");
        assert!(stats.applied);
        assert_eq!(stats.plausible_count, 3);
        assert_eq!(stats.masked_count, 2);
        assert_eq!(stats.plausibility_cutoff.to_bits(), exact_cutoff.to_bits());

        assert!(target[0].is_finite(), "z_max must stay plausible");
        assert!(target[1].is_finite(), "cutoff + 1 ULP must stay plausible");
        assert!(target[2].is_finite(), "exact cutoff must stay plausible");
        assert_eq!(
            target[3],
            f32::NEG_INFINITY,
            "cutoff - 1 ULP must be masked"
        );
        assert_eq!(
            target[4],
            f32::NEG_INFINITY,
            "low-prob token with tiny amateur prob must stay masked"
        );
    }

    #[test]
    fn alpha_one_keeps_only_greedy_top_ties() {
        let cfg = EarlyExitCdConfig::try_new(1.0, 1.0).expect("alpha=1.0 is valid");
        let mut target = vec![5.0_f32, 4.9999_f32, 5.0_f32, -2.0_f32];
        let amateur = vec![3.0_f32, -10.0_f32, 1.0_f32, -10.0_f32];

        let stats = apply_contrastive_logits_in_place(&mut target, &amateur, cfg)
            .expect("contrastive apply");
        assert_eq!(stats.plausible_count, 2);
        assert_eq!(stats.masked_count, 2);
        assert!(target[0].is_finite() && target[2].is_finite());
        assert_eq!(target[1], f32::NEG_INFINITY);
        assert_eq!(target[3], f32::NEG_INFINITY);
        // Token 2 had lower amateur probability than token 0, so token 2 wins among top ties!
        assert!(
            target[2] > target[0],
            "lower amateur logit must boost tied target token: {:?}",
            target
        );
    }

    #[test]
    fn suppresses_surface_distractor_on_synthetic_10_option_mmlu_logits() {
        // Synthetic 10-option MMLU-Pro vocabulary slice (`A`..`J` at indices 0..10 + tail tokens):
        // - Option `B` (idx 1) is a surface-cue distractor slightly ahead in raw target logits
        //   (`4.10` vs `3.95` for true Option `D` at idx 3), AND heavily favored by the shallow
        //   early-exit amateur layer (`5.20` on `B` vs `1.10` on `D`).
        // - Option `J` (idx 9) is an implausible hallucination (`-1.50` in target, `-12.0` in amateur)
        //   that naive unconstrained CD `(1+w)*z_T - w*z_A` would artificially inflate!
        let mut target = vec![
            1.20_f32,  // A
            4.10_f32,  // B (surface distractor, raw argmax)
            1.50_f32,  // C
            3.95_f32,  // D (true reasoning answer: p_D / p_B = exp(-0.15) = 0.861 >= alpha=0.10)
            0.80_f32,  // E
            0.40_f32,  // F
            0.10_f32,  // G
            -0.30_f32, // H
            -0.90_f32, // I
            -1.50_f32, // J (implausible hallucination)
            -4.00_f32, // filler vocab token
            -6.00_f32, // filler vocab token
        ];
        let amateur = vec![
            1.80_f32,  // A
            5.20_f32,  // B (amateur strongly fixated on surface distractor)
            1.90_f32,  // C
            1.10_f32,  // D (amateur misses deep multi-hop answer)
            1.40_f32,  // E
            1.00_f32,  // F
            0.90_f32,  // G
            0.50_f32,  // H
            0.20_f32,  // I
            -12.0_f32, // J (very low amateur logit — trap for unconstrained CD!)
            -3.00_f32, -5.00_f32,
        ];

        // Verify raw argmax before CD picks distractor B (idx 1).
        let raw_argmax = target
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .expect("non-empty");
        assert_eq!(raw_argmax, 1, "precondition: distractor B leads raw logits");

        let cfg = EarlyExitCdConfig::try_new(0.50, 0.10).expect("valid CD config");
        let stats = apply_contrastive_logits_in_place(&mut target, &amateur, cfg)
            .expect("CD should succeed");

        // Cutoff = 4.10 + ln(0.10) = 4.10 - 2.302585 = 1.797415 -> ONLY B (4.10) and D (3.95) are plausible!
        assert_eq!(stats.plausible_count, 2);
        assert_eq!(stats.masked_count, 10);
        assert_eq!(
            target[9],
            f32::NEG_INFINITY,
            "implausible option J must be masked despite very negative amateur logit"
        );

        let cd_argmax = target
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .expect("non-empty");
        assert_eq!(
            cd_argmax, 3,
            "contrastive decoding must promote true answer D over amateur-favored distractor B"
        );
    }

    #[test]
    fn shift_invariance_matches_closed_form_log_probabilities() {
        let cfg = EarlyExitCdConfig::try_new(0.75, 0.20).expect("valid config");
        let base_target = [3.0_f32, 2.5_f32, 2.0_f32, -4.0_f32];
        let base_amateur = [1.0_f32, 2.0_f32, 0.5_f32, 3.0_f32];

        let mut t1 = base_target;
        let mut t2 = base_target.map(|z| z + 500.0);
        let a2 = base_amateur.map(|z| z - 250.0);

        apply_contrastive_logits_in_place(&mut t1, &base_amateur, cfg).expect("t1");
        apply_contrastive_logits_in_place(&mut t2, &a2, cfg).expect("t2");

        for (x, y) in t1.iter().zip(&t2) {
            if x.is_infinite() {
                assert_eq!(*x, f32::NEG_INFINITY);
                assert_eq!(*y, f32::NEG_INFINITY);
            } else {
                assert!(
                    (x - y).abs() < 1e-5,
                    "normalized CD logits must be shift-invariant: {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn numerical_stability_under_extreme_logits_nan_and_infinities() {
        let cfg = EarlyExitCdConfig::try_new(1.0, 0.10).expect("valid config");

        // 1. Extreme finite `f32::MAX` / `f32::MIN` + `NaN` + `-inf` in target & amateur.
        let mut target = vec![
            1.0e38_f32,
            1.0e38_f32,
            -1.0e38_f32,
            f32::NAN,
            f32::NEG_INFINITY,
        ];
        let amateur = vec![
            -1.0e38_f32,
            f32::NAN,
            1.0e38_f32,
            0.0_f32,
            f32::NEG_INFINITY,
        ];
        let stats = apply_contrastive_logits_in_place(&mut target, &amateur, cfg)
            .expect("extreme finite + NaN");
        assert_eq!(stats.plausible_count, 2);
        assert_eq!(stats.masked_count, 3);
        assert!(target[0].is_finite() && !target[0].is_nan());
        assert!(target[1].is_finite() && !target[1].is_nan());
        assert_eq!(target[2], f32::NEG_INFINITY);
        assert_eq!(target[3], f32::NEG_INFINITY);
        assert_eq!(target[4], f32::NEG_INFINITY);

        // 2. Near-`f32::MIN` maximum target logit where `max_target + alpha.ln()` underflows `f32`.
        let mut tiny_target = vec![f32::MIN, f32::NEG_INFINITY, f32::NAN];
        let tiny_amateur = vec![0.0_f32, 0.0_f32, 0.0_f32];
        let tiny_stats = apply_contrastive_logits_in_place(&mut tiny_target, &tiny_amateur, cfg)
            .expect("f32::MIN target");
        assert_eq!(tiny_stats.plausible_count, 1);
        assert!(tiny_target[0].is_finite());
        assert_eq!(tiny_target[1], f32::NEG_INFINITY);
        assert_eq!(tiny_target[2], f32::NEG_INFINITY);

        // 3. `+inf` spike in target logits and `-inf` in amateur logits -> finite output, zero NaNs.
        let mut inf_target = vec![f32::INFINITY, 10.0_f32, f32::NAN];
        let inf_amateur = vec![f32::NEG_INFINITY, 5.0_f32, 1.0_f32];
        let inf_stats = apply_contrastive_logits_in_place(&mut inf_target, &inf_amateur, cfg)
            .expect("+inf target");
        assert_eq!(inf_stats.plausible_count, 1);
        assert!(inf_target[0].is_finite());
        assert_eq!(inf_target[1], f32::NEG_INFINITY);
        assert_eq!(inf_target[2], f32::NEG_INFINITY);

        // 4. All-`-inf` / `NaN` target slice -> clean all-`-inf`, zero NaNs.
        let mut dead_target = vec![f32::NEG_INFINITY, f32::NAN];
        let dead_amateur = vec![1.0_f32, 2.0_f32];
        let dead_stats = apply_contrastive_logits_in_place(&mut dead_target, &dead_amateur, cfg)
            .expect("all non-finite target");
        assert_eq!(dead_stats.plausible_count, 0);
        assert_eq!(dead_target, vec![f32::NEG_INFINITY, f32::NEG_INFINITY]);
    }

    #[test]
    fn length_mismatch_and_batched_helper_contracts() {
        let cfg = EarlyExitCdConfig::try_new(0.5, 0.1).expect("valid config");
        let mut t = vec![1.0_f32, 2.0, 3.0];
        let a_short = vec![1.0_f32, 2.0];
        assert_eq!(
            apply_contrastive_logits_in_place(&mut t, &a_short, cfg),
            Err(EarlyExitCdError::VocabLengthMismatch {
                target_len: 3,
                amateur_len: 2,
            })
        );

        let mut batch_t = vec![4.0_f32, 3.9, -5.0, 2.0, 2.0, -8.0];
        let batch_a = vec![4.5_f32, 1.0, -5.0, 0.5, 3.0, -8.0];
        assert!(apply_contrastive_logits_batched_in_place(&mut batch_t, &batch_a, 0, cfg).is_err());
        assert!(apply_contrastive_logits_batched_in_place(&mut batch_t, &batch_a, 4, cfg).is_err());

        let kept = apply_contrastive_logits_batched_in_place(&mut batch_t, &batch_a, 3, cfg)
            .expect("2x3 batch");
        assert_eq!(kept, 4);
        assert!(batch_t[1] > batch_t[0]);
        assert_eq!(batch_t[2], f32::NEG_INFINITY);
        assert!(batch_t[3] > batch_t[4]);
        assert_eq!(batch_t[5], f32::NEG_INFINITY);
    }
}
