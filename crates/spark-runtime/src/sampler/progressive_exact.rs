// SPDX-License-Identifier: AGPL-3.0-only

//! Progressive Exactness ("Anytime BF16") decoding controller.
//!
//! Couples a resident quantized Plane-0 model (for example, `4.5 bpw` NVFP4) with an
//! on-demand Plane-1 exact BF16 residual provider gated by [`CertifiedMarginProfile`].
//! On steps whose Plane-0 logit margin strictly exceeds `2 * B_t`, the controller proves
//! greedy argmax identity with unquantized BF16 on the zero-allocation hot path and reads
//! zero Plane-1 bytes. On knife-edge or uncertifiable steps, the controller escalates to
//! Plane-1 exact BF16 recomputation (single-step or batched across a speculative window),
//! preserving `0.0` argmax divergence from exact BF16 when `fail_closed_exact` is enabled.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::sampler::margin_cert::{BatchMarginTracker, CertifiedMarginProfile, MarginCertDecision};

/// Raw bits-per-weight baseline for uncompressed BF16 weights.
const BF16_BITS_PER_WEIGHT: f64 = 16.0;

/// On-demand exact BF16 residual provider invoked only when Plane-0 cannot certify argmax parity.
pub trait Plane1ExactOracle {
    /// Error type returned if Plane-1 exact recomputation cannot complete.
    type Error;

    /// Recompute exact unquantized BF16 logits for decode step `step_idx` using
    /// Plane-0 weights plus Plane-1 lossless BF16 residuals.
    ///
    /// # Errors
    /// Returns `Self::Error` if the Plane-1 residual store or compute backend fails.
    fn recompute_exact_bf16_logits(&mut self, step_idx: usize) -> Result<Vec<f32>, Self::Error>;
}

impl<O: Plane1ExactOracle + ?Sized> Plane1ExactOracle for &mut O {
    type Error = O::Error;

    fn recompute_exact_bf16_logits(&mut self, step_idx: usize) -> Result<Vec<f32>, Self::Error> {
        (**self).recompute_exact_bf16_logits(step_idx)
    }
}

/// Configuration for [`ProgressiveExactnessController`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProgressiveExactnessConfig {
    /// Certified Plane-0 logit `l_inf` error envelope (with optional logit-softcap contraction).
    pub profile: CertifiedMarginProfile,
    /// Resident Plane-0 memory footprint in bits per weight (e.g., `4.5` for NVFP4).
    pub plane0_bpw: f64,
    /// On-demand Plane-1 lossless BF16 residual footprint in bits per weight (e.g., `6.5` for tANS-BF16).
    pub plane1_bpw: f64,
    /// Optional soft escalation-rate budget in `[0.0, 1.0]` for telemetry alerting; never weakens
    /// exactness when `fail_closed_exact` is `true`.
    pub max_escalation_budget: Option<f64>,
    /// When `true` (default), every uncertified or uncertifiable step escalates to Plane-1 and
    /// fails closed on oracle errors so exact BF16 parity is mathematically guaranteed.
    pub fail_closed_exact: bool,
}

impl ProgressiveExactnessConfig {
    /// Build a fail-closed progressive exactness configuration with no soft budget alert.
    #[inline]
    #[must_use]
    pub const fn new(profile: CertifiedMarginProfile, plane0_bpw: f64, plane1_bpw: f64) -> Self {
        Self {
            profile,
            plane0_bpw,
            plane1_bpw,
            max_escalation_budget: None,
            fail_closed_exact: true,
        }
    }

    /// Validate all numerical invariants of this configuration.
    ///
    /// # Errors
    /// Returns [`ProgressiveConfigError`] if `plane0_bpw` or `plane1_bpw` is non-finite or
    /// non-positive, their sum overflows `f64`, `max_escalation_budget` is outside `[0.0, 1.0]`,
    /// or `profile` contains invalid margin/softcap parameters.
    pub fn validate(&self) -> Result<(), ProgressiveConfigError> {
        if !self.plane0_bpw.is_finite() || self.plane0_bpw <= 0.0 {
            return Err(ProgressiveConfigError::InvalidPlane0Bpw(self.plane0_bpw));
        }
        if !self.plane1_bpw.is_finite() || self.plane1_bpw <= 0.0 {
            return Err(ProgressiveConfigError::InvalidPlane1Bpw(self.plane1_bpw));
        }
        if !(self.plane0_bpw + self.plane1_bpw).is_finite() {
            return Err(ProgressiveConfigError::TotalBandwidthOverflow {
                plane0_bpw: self.plane0_bpw,
                plane1_bpw: self.plane1_bpw,
            });
        }
        if let Some(budget) = self.max_escalation_budget
            && (!budget.is_finite() || !(0.0..=1.0).contains(&budget))
        {
            return Err(ProgressiveConfigError::InvalidEscalationBudget(budget));
        }
        let tau = self.profile.recommended_margin_refine_tau;
        if self.profile.effective_logit_error_radius_upper().is_none()
            || !tau.is_finite()
            || tau < 0.0
        {
            return Err(ProgressiveConfigError::InvalidMarginProfile);
        }
        Ok(())
    }
}

/// Validation failures returned by [`ProgressiveExactnessController::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProgressiveConfigError {
    /// `plane0_bpw` was non-finite or `<= 0.0`.
    InvalidPlane0Bpw(f64),
    /// `plane1_bpw` was non-finite or `<= 0.0`.
    InvalidPlane1Bpw(f64),
    /// `plane0_bpw + plane1_bpw` overflowed `f64`.
    TotalBandwidthOverflow {
        /// Configured Plane-0 bits per weight.
        plane0_bpw: f64,
        /// Configured Plane-1 bits per weight.
        plane1_bpw: f64,
    },
    /// `max_escalation_budget` was non-finite or outside `[0.0, 1.0]`.
    InvalidEscalationBudget(f64),
    /// Embedded [`CertifiedMarginProfile`] failed fail-closed validity checks.
    InvalidMarginProfile,
}

impl fmt::Display for ProgressiveConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidPlane0Bpw(bpw) => {
                write!(f, "plane0_bpw must be finite and positive (got {bpw})")
            }
            Self::InvalidPlane1Bpw(bpw) => {
                write!(f, "plane1_bpw must be finite and positive (got {bpw})")
            }
            Self::TotalBandwidthOverflow {
                plane0_bpw,
                plane1_bpw,
            } => write!(
                f,
                "plane0_bpw ({plane0_bpw}) + plane1_bpw ({plane1_bpw}) overflows f64"
            ),
            Self::InvalidEscalationBudget(budget) => write!(
                f,
                "max_escalation_budget must be finite and in [0.0, 1.0] (got {budget})"
            ),
            Self::InvalidMarginProfile => {
                write!(
                    f,
                    "certified margin profile is invalid or contains non-finite bounds"
                )
            }
        }
    }
}

impl std::error::Error for ProgressiveConfigError {}

/// Reason why a decode step escalated from Plane-0 to Plane-1 exact BF16 recomputation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EscalationReason {
    /// Plane-0 top-2 margin did not strictly exceed `2 * B_t`.
    MarginBelowCertifiedThreshold,
    /// Plane-0 logits or margin envelope were uncertifiable (`NaN`, `+Inf`, or `< 2` finite logits).
    UncertifiablePlane0Logits,
    /// Plane-1 exact verification was explicitly forced as an audit sample.
    ForcedAuditSample,
}

/// Resolution outcome for a single progressive-exactness decoding step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ProgressiveStepOutcome {
    /// Plane-0 argmax was mathematically proved identical to exact BF16 with zero Plane-1 reads.
    CertifiedPlane0Exact {
        /// Certified BF16-exact greedy token ID.
        token_id: u32,
        /// Directed-rounding lower bound on `top1_logit - top2_logit`.
        margin_lower: f64,
        /// Certified logit `l_inf` error radius upper bound `B_t`.
        error_radius_upper: f64,
    },
    /// Plane-1 exact BF16 recomputation executed to determine the canonical greedy token.
    EscalatedToPlane1Exact {
        /// Provisional Plane-0 greedy argmax token ID, when Plane-0 produced a finite argmax.
        plane0_token_id: Option<u32>,
        /// Canonical exact BF16 greedy token ID (lowest ID wins ties).
        exact_token_id: u32,
        /// `true` iff Plane-0 produced a different provisional token than `exact_token_id`.
        prevented_argmax_flip: bool,
        /// Trigger for Plane-1 escalation.
        reason: EscalationReason,
    },
    /// Unverified Plane-0 fallback used only when `fail_closed_exact == false` and the Plane-1
    /// oracle returned an error. Sets `exact_bf16_equivalence_guaranteed()` to `false`.
    UnverifiedPlane0Fallback {
        /// Unverified Plane-0 provisional greedy token ID.
        token_id: u32,
    },
}

impl ProgressiveStepOutcome {
    /// Emitted greedy token ID regardless of resolution path.
    #[inline]
    #[must_use]
    pub const fn token_id(self) -> u32 {
        match self {
            Self::CertifiedPlane0Exact { token_id, .. }
            | Self::UnverifiedPlane0Fallback { token_id } => token_id,
            Self::EscalatedToPlane1Exact { exact_token_id, .. } => exact_token_id,
        }
    }

    /// Returns `true` iff this step has mathematical exact BF16 argmax parity.
    #[inline]
    #[must_use]
    pub const fn is_bf16_exact(self) -> bool {
        matches!(
            self,
            Self::CertifiedPlane0Exact { .. } | Self::EscalatedToPlane1Exact { .. }
        )
    }

    /// Returns `true` iff Plane-1 exact recomputation ran for this step.
    #[inline]
    #[must_use]
    pub const fn escalated_to_plane1(self) -> bool {
        matches!(self, Self::EscalatedToPlane1Exact { .. })
    }
}

/// Cumulative runtime telemetry for [`ProgressiveExactnessController`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProgressiveTelemetry {
    /// Total tokens resolved by the controller.
    pub total_tokens: u64,
    /// Tokens certified BF16-exact directly at Plane-0 with zero Plane-1 traffic.
    pub plane0_certified_exact_tokens: u64,
    /// Tokens resolved via Plane-1 exact BF16 recomputation.
    pub plane1_escalated_tokens: u64,
    /// Tokens resolved via unverified Plane-0 fallback (only possible if `fail_closed_exact == false`).
    pub unverified_fallback_tokens: u64,
    /// Number of escalated tokens where Plane-1 prevented a Plane-0 greedy argmax flip.
    pub argmax_flips_prevented: u64,
    /// Configured Plane-0 footprint in bits per weight.
    pub plane0_bpw: f64,
    /// Configured Plane-1 residual footprint in bits per weight.
    pub plane1_bpw: f64,
}

impl ProgressiveTelemetry {
    /// Fraction of tokens certified directly at Plane-0 in `[0.0, 1.0]` (`0.0` when empty).
    #[inline]
    #[must_use]
    pub fn plane0_hit_rate(&self) -> f64 {
        if self.total_tokens == 0 {
            0.0
        } else {
            (self.plane0_certified_exact_tokens as f64 / self.total_tokens as f64).clamp(0.0, 1.0)
        }
    }

    /// Fraction of tokens escalated to Plane-1 in `[0.0, 1.0]` (`0.0` when empty).
    #[inline]
    #[must_use]
    pub fn escalation_rate(&self) -> f64 {
        if self.total_tokens == 0 {
            0.0
        } else {
            (self.plane1_escalated_tokens as f64 / self.total_tokens as f64).clamp(0.0, 1.0)
        }
    }

    /// Amortized memory bandwidth in bits per weight: `plane0_bpw + escalation_rate * plane1_bpw`.
    #[inline]
    #[must_use]
    pub fn effective_bandwidth_bpw(&self) -> f64 {
        self.plane0_bpw + self.escalation_rate() * self.plane1_bpw
    }

    /// Fractional bandwidth savings relative to raw 16-bit BF16 (`1.0 - effective_bpw / 16.0`).
    #[inline]
    #[must_use]
    pub fn bandwidth_savings_vs_bf16(&self) -> f64 {
        1.0 - self.effective_bandwidth_bpw() / BF16_BITS_PER_WEIGHT
    }

    /// Returns `true` iff zero unverified fallbacks occurred and every recorded token was either
    /// certified exact at Plane-0 or computed exactly at Plane-1.
    #[inline]
    #[must_use]
    pub const fn exact_bf16_equivalence_guaranteed(&self) -> bool {
        if self.unverified_fallback_tokens != 0 {
            return false;
        }
        match self
            .plane0_certified_exact_tokens
            .checked_add(self.plane1_escalated_tokens)
        {
            Some(exact_total) => exact_total == self.total_tokens,
            None => false,
        }
    }
}

/// Failure modes returned by [`ProgressiveExactnessController`] step resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProgressiveStepError<E> {
    /// Plane-1 exact BF16 oracle failed while `fail_closed_exact` was enabled or no valid
    /// Plane-0 fallback token existed.
    OracleFailed {
        /// Decode step or window index where the oracle failed.
        step_idx: usize,
        /// Underlying error from the Plane-1 oracle.
        source: E,
    },
    /// Plane-1 oracle returned an empty logit vector.
    EmptyPlane1Logits {
        /// Decode step or window index with empty Plane-1 logits.
        step_idx: usize,
    },
    /// Plane-1 oracle returned `NaN`, `+Inf`, or all-`-Inf` logits.
    NonFinitePlane1Logits {
        /// Decode step or window index with invalid Plane-1 logits.
        step_idx: usize,
    },
    /// Plane-1 logit vector length exceeded `u32::MAX + 1`.
    VocabIndexOverflow {
        /// Decode step or window index with oversized vocabulary.
        step_idx: usize,
        /// Observed logit vector length.
        vocab_len: usize,
    },
    /// Speculative batch oracle returned a different number of logit rows than requested.
    BatchOracleLengthMismatch {
        /// Number of uncertified window positions requested.
        expected: usize,
        /// Number of logit rows returned by the batch oracle.
        actual: usize,
    },
    /// Telemetry token counter reached `u64::MAX` and cannot advance without overflow.
    TokenCounterOverflow,
}

impl<E: fmt::Display> fmt::Display for ProgressiveStepError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OracleFailed { step_idx, source } => {
                write!(
                    f,
                    "plane-1 exact oracle failed at step {step_idx}: {source}"
                )
            }
            Self::EmptyPlane1Logits { step_idx } => {
                write!(
                    f,
                    "plane-1 exact oracle returned empty logits at step {step_idx}"
                )
            }
            Self::NonFinitePlane1Logits { step_idx } => write!(
                f,
                "plane-1 exact oracle returned non-finite or all-neg-inf logits at step {step_idx}"
            ),
            Self::VocabIndexOverflow {
                step_idx,
                vocab_len,
            } => write!(
                f,
                "plane-1 vocab length {vocab_len} exceeds u32 token IDs at step {step_idx}"
            ),
            Self::BatchOracleLengthMismatch { expected, actual } => write!(
                f,
                "speculative batch oracle returned {actual} logit rows for {expected} uncertified indices"
            ),
            Self::TokenCounterOverflow => {
                write!(f, "progressive telemetry token counter overflow")
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ProgressiveStepError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::OracleFailed { source, .. } => Some(source),
            Self::EmptyPlane1Logits { .. }
            | Self::NonFinitePlane1Logits { .. }
            | Self::VocabIndexOverflow { .. }
            | Self::BatchOracleLengthMismatch { .. }
            | Self::TokenCounterOverflow => None,
        }
    }
}

/// Zero-allocation hot-path Progressive Exactness ("Anytime BF16") controller.
///
/// Certifies Plane-0 logits against [`CertifiedMarginProfile`] and escalates only
/// uncertified or uncertifiable steps to [`Plane1ExactOracle`]. All error paths are
/// atomic: controller telemetry and [`BatchMarginTracker`] state are updated only when
/// a step or speculative window succeeds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgressiveExactnessController {
    config: ProgressiveExactnessConfig,
    telemetry: ProgressiveTelemetry,
    margin_tracker: BatchMarginTracker,
}

impl ProgressiveExactnessController {
    /// Construct a validated controller from `config`.
    ///
    /// # Errors
    /// Returns [`ProgressiveConfigError`] if any configuration parameter is invalid.
    pub fn new(config: ProgressiveExactnessConfig) -> Result<Self, ProgressiveConfigError> {
        config.validate()?;
        let telemetry = ProgressiveTelemetry {
            total_tokens: 0,
            plane0_certified_exact_tokens: 0,
            plane1_escalated_tokens: 0,
            unverified_fallback_tokens: 0,
            argmax_flips_prevented: 0,
            plane0_bpw: config.plane0_bpw,
            plane1_bpw: config.plane1_bpw,
        };
        Ok(Self {
            config,
            telemetry,
            margin_tracker: BatchMarginTracker::new(),
        })
    }

    /// Active validated progressive-exactness configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &ProgressiveExactnessConfig {
        &self.config
    }

    /// Snapshot of cumulative progressive-exactness telemetry.
    #[inline]
    #[must_use]
    pub const fn telemetry(&self) -> ProgressiveTelemetry {
        self.telemetry
    }

    /// Snapshot of the underlying [`BatchMarginTracker`] for Plane-0 decisions.
    #[inline]
    #[must_use]
    pub const fn margin_tracker(&self) -> BatchMarginTracker {
        self.margin_tracker
    }

    /// Returns `true` when an optional `max_escalation_budget` is configured and the
    /// observed escalation rate currently exceeds it.
    ///
    /// This is purely a telemetry alert signal and never disables Plane-1 escalation.
    #[inline]
    #[must_use]
    pub fn escalation_budget_exceeded(&self) -> bool {
        self.config.max_escalation_budget.is_some_and(|budget| {
            self.telemetry.total_tokens > 0 && self.telemetry.escalation_rate() > budget
        })
    }

    /// Resolve one decode step on the zero-allocation certified Plane-0 fast path, escalating
    /// to `oracle` iff Plane-0 cannot mathematically certify exact BF16 greedy argmax parity.
    ///
    /// # Errors
    /// Returns [`ProgressiveStepError`] if the telemetry counter would overflow, `oracle` fails
    /// under `fail_closed_exact` (or without a finite Plane-0 provisional token), or `oracle`
    /// returns empty/non-finite Plane-1 logits. Controller state is left unchanged on error.
    pub fn decide_step<O: Plane1ExactOracle>(
        &mut self,
        step_idx: usize,
        plane0_logits: &[f32],
        oracle: &mut O,
    ) -> Result<ProgressiveStepOutcome, ProgressiveStepError<O::Error>> {
        self.resolve_single_step(
            step_idx,
            plane0_logits,
            oracle,
            StepAuditMode::CertifiedFastPath,
        )
    }

    /// Resolve one decode step while unconditionally auditing against `oracle`, even when
    /// Plane-0 certifies BF16 exactness.
    ///
    /// Certified steps record [`EscalationReason::ForcedAuditSample`]; uncertified steps keep
    /// their natural escalation reason.
    ///
    /// # Errors
    /// Same fail-closed error conditions as [`Self::decide_step`].
    pub fn decide_step_forced_audit<O: Plane1ExactOracle>(
        &mut self,
        step_idx: usize,
        plane0_logits: &[f32],
        oracle: &mut O,
    ) -> Result<ProgressiveStepOutcome, ProgressiveStepError<O::Error>> {
        self.resolve_single_step(step_idx, plane0_logits, oracle, StepAuditMode::ForcedAudit)
    }

    /// Resolve a speculative draft window `plane0_window` of length `gamma`, batching all
    /// uncertified positions into at most one `oracle_batch` call.
    ///
    /// Positions certified BF16-exact at Plane-0 are resolved immediately with zero Plane-1
    /// traffic. If every position in `plane0_window` is certified exact (or the window is
    /// empty), `oracle_batch` is never invoked. Otherwise, `oracle_batch` is called once with
    /// the strictly ascending slice of uncertified window indices `0..gamma`.
    ///
    /// # Errors
    /// Returns [`ProgressiveStepError`] on counter overflow, oracle failure (under
    /// `fail_closed_exact` or missing Plane-0 fallback), batch length mismatch, or invalid
    /// Plane-1 logits. Controller state is left unchanged on error.
    pub fn decide_speculative_window<F, E>(
        &mut self,
        plane0_window: &[&[f32]],
        oracle_batch: F,
    ) -> Result<Vec<ProgressiveStepOutcome>, ProgressiveStepError<E>>
    where
        F: FnOnce(&[usize]) -> Result<Vec<Vec<f32>>, E>,
    {
        let gamma = plane0_window.len();
        let next_total = self
            .telemetry
            .total_tokens
            .checked_add(gamma as u64)
            .ok_or(ProgressiveStepError::TokenCounterOverflow)?;

        if gamma == 0 {
            return Ok(Vec::new());
        }

        let mut candidate_tracker = self.margin_tracker;
        let mut outcomes = Vec::with_capacity(gamma);
        let mut uncertified_indices: Vec<usize> = Vec::new();
        let mut uncertified_meta: Vec<(Option<u32>, EscalationReason)> = Vec::new();
        let mut certified_count = 0u64;

        for (j, &logits) in plane0_window.iter().enumerate() {
            let decision = self
                .config
                .profile
                .certify_step(logits, &mut candidate_tracker);
            match decision {
                MarginCertDecision::CertifiedBf16Exact {
                    token_id,
                    margin_lower,
                    error_radius_upper,
                    ..
                } => {
                    certified_count += 1;
                    outcomes.push(ProgressiveStepOutcome::CertifiedPlane0Exact {
                        token_id,
                        margin_lower,
                        error_radius_upper,
                    });
                }
                MarginCertDecision::NeedsRefinement { token_id, .. } => {
                    uncertified_indices.push(j);
                    uncertified_meta.push((
                        Some(token_id),
                        EscalationReason::MarginBelowCertifiedThreshold,
                    ));
                    // Placeholder unconditionally overwritten below before returning Ok.
                    outcomes.push(ProgressiveStepOutcome::UnverifiedPlane0Fallback { token_id });
                }
                MarginCertDecision::Uncertifiable => {
                    let plane0_token_id = canonical_exact_argmax_for_step::<E>(j, logits).ok();
                    uncertified_indices.push(j);
                    uncertified_meta
                        .push((plane0_token_id, EscalationReason::UncertifiablePlane0Logits));
                    // Placeholder unconditionally overwritten below before returning Ok.
                    outcomes.push(ProgressiveStepOutcome::UnverifiedPlane0Fallback { token_id: 0 });
                }
            }
        }

        if uncertified_indices.is_empty() {
            self.margin_tracker = candidate_tracker;
            self.telemetry.total_tokens = next_total;
            self.telemetry.plane0_certified_exact_tokens += certified_count;
            return Ok(outcomes);
        }

        let mut escalated_count = 0u64;
        let mut fallback_count = 0u64;
        let mut flips_prevented = 0u64;

        match oracle_batch(&uncertified_indices) {
            Ok(exact_rows) => {
                if exact_rows.len() != uncertified_indices.len() {
                    return Err(ProgressiveStepError::BatchOracleLengthMismatch {
                        expected: uncertified_indices.len(),
                        actual: exact_rows.len(),
                    });
                }
                for ((&idx, (plane0_token_id, reason)), exact_logits) in uncertified_indices
                    .iter()
                    .zip(uncertified_meta)
                    .zip(exact_rows.iter())
                {
                    let exact_token_id = canonical_exact_argmax_for_step(idx, exact_logits)?;
                    let prevented_argmax_flip =
                        plane0_token_id.is_some_and(|p0| p0 != exact_token_id);
                    if prevented_argmax_flip {
                        flips_prevented += 1;
                    }
                    escalated_count += 1;
                    outcomes[idx] = ProgressiveStepOutcome::EscalatedToPlane1Exact {
                        plane0_token_id,
                        exact_token_id,
                        prevented_argmax_flip,
                        reason,
                    };
                }
            }
            Err(source) => {
                if self.config.fail_closed_exact {
                    return Err(ProgressiveStepError::OracleFailed {
                        step_idx: uncertified_indices[0],
                        source,
                    });
                }
                for (&idx, (plane0_token_id, _)) in uncertified_indices.iter().zip(uncertified_meta)
                {
                    let Some(token_id) = plane0_token_id else {
                        return Err(ProgressiveStepError::OracleFailed {
                            step_idx: idx,
                            source,
                        });
                    };
                    fallback_count += 1;
                    outcomes[idx] = ProgressiveStepOutcome::UnverifiedPlane0Fallback { token_id };
                }
            }
        }

        self.margin_tracker = candidate_tracker;
        self.telemetry.total_tokens = next_total;
        self.telemetry.plane0_certified_exact_tokens += certified_count;
        self.telemetry.plane1_escalated_tokens += escalated_count;
        self.telemetry.unverified_fallback_tokens += fallback_count;
        self.telemetry.argmax_flips_prevented += flips_prevented;
        Ok(outcomes)
    }

    fn resolve_single_step<O: Plane1ExactOracle>(
        &mut self,
        step_idx: usize,
        plane0_logits: &[f32],
        oracle: &mut O,
        audit_mode: StepAuditMode,
    ) -> Result<ProgressiveStepOutcome, ProgressiveStepError<O::Error>> {
        let next_total = self
            .telemetry
            .total_tokens
            .checked_add(1)
            .ok_or(ProgressiveStepError::TokenCounterOverflow)?;

        let mut candidate_tracker = self.margin_tracker;
        let decision = self
            .config
            .profile
            .certify_step(plane0_logits, &mut candidate_tracker);

        let (plane0_token_id, reason) = match decision {
            MarginCertDecision::CertifiedBf16Exact {
                token_id,
                margin_lower,
                error_radius_upper,
                ..
            } => {
                if matches!(audit_mode, StepAuditMode::CertifiedFastPath) {
                    self.margin_tracker = candidate_tracker;
                    self.telemetry.total_tokens = next_total;
                    self.telemetry.plane0_certified_exact_tokens += 1;
                    return Ok(ProgressiveStepOutcome::CertifiedPlane0Exact {
                        token_id,
                        margin_lower,
                        error_radius_upper,
                    });
                }
                (Some(token_id), EscalationReason::ForcedAuditSample)
            }
            MarginCertDecision::NeedsRefinement { token_id, .. } => (
                Some(token_id),
                EscalationReason::MarginBelowCertifiedThreshold,
            ),
            MarginCertDecision::Uncertifiable => (
                canonical_exact_argmax_for_step::<O::Error>(step_idx, plane0_logits).ok(),
                EscalationReason::UncertifiablePlane0Logits,
            ),
        };

        let exact_logits = match oracle.recompute_exact_bf16_logits(step_idx) {
            Ok(logits) => logits,
            Err(source) => {
                if !self.config.fail_closed_exact
                    && let Some(token_id) = plane0_token_id
                {
                    self.margin_tracker = candidate_tracker;
                    self.telemetry.total_tokens = next_total;
                    self.telemetry.unverified_fallback_tokens += 1;
                    return Ok(ProgressiveStepOutcome::UnverifiedPlane0Fallback { token_id });
                }
                return Err(ProgressiveStepError::OracleFailed { step_idx, source });
            }
        };

        let exact_token_id = canonical_exact_argmax_for_step(step_idx, &exact_logits)?;
        let prevented_argmax_flip = plane0_token_id.is_some_and(|p0| p0 != exact_token_id);

        self.margin_tracker = candidate_tracker;
        self.telemetry.total_tokens = next_total;
        self.telemetry.plane1_escalated_tokens += 1;
        if prevented_argmax_flip {
            self.telemetry.argmax_flips_prevented += 1;
        }

        Ok(ProgressiveStepOutcome::EscalatedToPlane1Exact {
            plane0_token_id,
            exact_token_id,
            prevented_argmax_flip,
            reason,
        })
    }
}

/// Internal mode switch avoiding public `bool` parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepAuditMode {
    CertifiedFastPath,
    ForcedAudit,
}

/// Canonical exact argmax over `logits` with lowest-token-ID tie-breaking.
///
/// Rejects empty slices, any `NaN` or `+Inf` entry, all-`-Inf` slices, and indices exceeding
/// `u32::MAX` fail-closed. Grammar-masked `-Inf` entries are skipped as long as at least one
/// finite logit remains.
fn canonical_exact_argmax_for_step<E>(
    step_idx: usize,
    logits: &[f32],
) -> Result<u32, ProgressiveStepError<E>> {
    if logits.is_empty() {
        return Err(ProgressiveStepError::EmptyPlane1Logits { step_idx });
    }
    if u32::try_from(logits.len() - 1).is_err() {
        return Err(ProgressiveStepError::VocabIndexOverflow {
            step_idx,
            vocab_len: logits.len(),
        });
    }

    let mut best: Option<(u32, f32)> = None;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() || val == f32::INFINITY {
            return Err(ProgressiveStepError::NonFinitePlane1Logits { step_idx });
        }
        if val == f32::NEG_INFINITY {
            continue;
        }
        let token_id = idx as u32;
        if best.is_none_or(|(_, best_val)| val > best_val) {
            best = Some((token_id, val));
        }
    }

    best.map(|(token_id, _)| token_id)
        .ok_or(ProgressiveStepError::NonFinitePlane1Logits { step_idx })
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ProgressiveExactnessConfig>();
    assert_send_sync::<ProgressiveConfigError>();
    assert_send_sync::<EscalationReason>();
    assert_send_sync::<ProgressiveStepOutcome>();
    assert_send_sync::<ProgressiveTelemetry>();
    assert_send_sync::<ProgressiveExactnessController>();
    assert_send_sync::<ProgressiveStepError<std::io::Error>>();
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::sampler::margin_cert::LogitSoftcapEnvelope;

    /// Deterministic SplitMix64 PRNG for reproducible simulation and adversarial tests.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in `[0.0, 1.0)`.
        fn next_unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
        }

        /// Uniform in `[-1.0, 1.0)`.
        fn next_signed(&mut self) -> f64 {
            self.next_unit() * 2.0 - 1.0
        }
    }

    /// Reference exact softcap `cap * tanh(pre_scale * z / cap)` cast to `f32`.
    fn apply_softcap_f32(raw_logits: &[f64], sc: &LogitSoftcapEnvelope) -> Vec<f32> {
        raw_logits
            .iter()
            .map(|&z| (sc.cap * (sc.pre_scale * z / sc.cap).tanh()) as f32)
            .collect()
    }

    /// Test oracle serving precomputed exact BF16 logits and counting every invocation.
    struct MapOracle {
        exact_by_step: BTreeMap<usize, Vec<f32>>,
        calls: Vec<usize>,
    }

    impl MapOracle {
        fn new(exact_by_step: BTreeMap<usize, Vec<f32>>) -> Self {
            Self {
                exact_by_step,
                calls: Vec::new(),
            }
        }
    }

    impl Plane1ExactOracle for MapOracle {
        type Error = String;

        fn recompute_exact_bf16_logits(
            &mut self,
            step_idx: usize,
        ) -> Result<Vec<f32>, Self::Error> {
            self.calls.push(step_idx);
            self.exact_by_step
                .get(&step_idx)
                .cloned()
                .ok_or_else(|| format!("missing exact logits for step {step_idx}"))
        }
    }

    struct AlwaysFailOracle;

    impl Plane1ExactOracle for AlwaysFailOracle {
        type Error = &'static str;

        fn recompute_exact_bf16_logits(
            &mut self,
            _step_idx: usize,
        ) -> Result<Vec<f32>, Self::Error> {
            Err("plane-1 tiered store offline")
        }
    }

    #[test]
    fn config_validation_fails_closed_on_invalid_bpw_budget_and_profile() {
        let valid_profile =
            CertifiedMarginProfile::new(1.5, Some(LogitSoftcapEnvelope::muse_glimmer_1_5()))
                .expect("valid Muse Glimmer profile must construct");
        let base = ProgressiveExactnessConfig::new(valid_profile, 4.5, 6.5);
        assert!(ProgressiveExactnessController::new(base).is_ok());

        // Invalid plane0_bpw
        for bad in [0.0, -0.0, -4.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut cfg = base;
            cfg.plane0_bpw = bad;
            assert!(
                matches!(
                    ProgressiveExactnessController::new(cfg),
                    Err(ProgressiveConfigError::InvalidPlane0Bpw(_))
                ),
                "plane0_bpw={bad} must fail closed"
            );
        }

        // Invalid plane1_bpw
        for bad in [0.0, -0.0, -6.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut cfg = base;
            cfg.plane1_bpw = bad;
            assert!(
                matches!(
                    ProgressiveExactnessController::new(cfg),
                    Err(ProgressiveConfigError::InvalidPlane1Bpw(_))
                ),
                "plane1_bpw={bad} must fail closed"
            );
        }

        // Total bandwidth overflow
        let mut overflow_cfg = base;
        overflow_cfg.plane0_bpw = f64::MAX;
        overflow_cfg.plane1_bpw = f64::MAX;
        assert!(matches!(
            ProgressiveExactnessController::new(overflow_cfg),
            Err(ProgressiveConfigError::TotalBandwidthOverflow { .. })
        ));

        // Invalid escalation budgets
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut cfg = base;
            cfg.max_escalation_budget = Some(bad);
            assert!(
                matches!(
                    ProgressiveExactnessController::new(cfg),
                    Err(ProgressiveConfigError::InvalidEscalationBudget(_))
                ),
                "budget={bad} must fail closed"
            );
        }
        for ok_budget in [Some(0.0), Some(0.15), Some(1.0), None] {
            let mut cfg = base;
            cfg.max_escalation_budget = ok_budget;
            assert!(ProgressiveExactnessController::new(cfg).is_ok());
        }

        // Invalid margin profile fields
        let mut bad_radius_cfg = base;
        bad_radius_cfg.profile.logit_error_radius_upper = -0.1;
        assert_eq!(
            ProgressiveExactnessController::new(bad_radius_cfg).unwrap_err(),
            ProgressiveConfigError::InvalidMarginProfile
        );

        let mut nan_radius_cfg = base;
        nan_radius_cfg.profile.logit_error_radius_upper = f64::NAN;
        assert_eq!(
            ProgressiveExactnessController::new(nan_radius_cfg).unwrap_err(),
            ProgressiveConfigError::InvalidMarginProfile
        );

        let mut bad_softcap_cfg = base;
        bad_softcap_cfg.profile.softcap = Some(LogitSoftcapEnvelope {
            cap: 0.0,
            pre_scale: 0.2,
        });
        assert_eq!(
            ProgressiveExactnessController::new(bad_softcap_cfg).unwrap_err(),
            ProgressiveConfigError::InvalidMarginProfile
        );

        let mut bad_tau_cfg = base;
        bad_tau_cfg.profile.recommended_margin_refine_tau = f32::NAN;
        assert_eq!(
            ProgressiveExactnessController::new(bad_tau_cfg).unwrap_err(),
            ProgressiveConfigError::InvalidMarginProfile
        );

        // Display impl sanity check
        assert!(
            !ProgressiveConfigError::InvalidMarginProfile
                .to_string()
                .is_empty()
        );
    }

    #[test]
    fn muse_glimmer_200_token_trace_achieves_100_percent_bf16_exact_parity() {
        let softcap = LogitSoftcapEnvelope::muse_glimmer_1_5();
        let b_raw = 2.0_f64;
        // Leave tiny headroom for f32 cast rounding so true |z_q_raw - z_bf16_raw| <= b_raw holds strictly.
        let adv_eps = b_raw * 0.995;
        let profile = CertifiedMarginProfile::new(b_raw, Some(softcap))
            .expect("Muse Glimmer profile must be valid");

        let config = ProgressiveExactnessConfig {
            profile,
            plane0_bpw: 4.5,
            plane1_bpw: 6.5,
            max_escalation_budget: Some(0.25),
            fail_closed_exact: true,
        };
        let mut controller =
            ProgressiveExactnessController::new(config).expect("config must validate");

        let mut rng = SplitMix64(0x611a_0015_2026_0200);
        let vocab = 64usize;
        let num_steps = 200usize;

        let mut plane0_trace: Vec<Vec<f32>> = Vec::with_capacity(num_steps);
        let mut exact_map: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut exact_truth_tokens: Vec<u32> = Vec::with_capacity(num_steps);
        let mut raw_plane0_mismatches = 0u64;

        for step in 0..num_steps {
            // ~85% confident steps (margin >> 2 * B_cap), ~15% knife-edge steps (30 of 200).
            let is_knife_edge = step % 20 < 3;

            let mut z_bf16_raw = vec![0.0_f64; vocab];
            for slot in &mut z_bf16_raw {
                *slot = -6.0 + rng.next_signed() * 4.0;
            }
            let top1_idx = (rng.next_u64() as usize) % vocab;
            let top2_idx = (top1_idx + 1 + ((rng.next_u64() as usize) % (vocab - 1))) % vocab;

            if is_knife_edge {
                // Tight raw separation (< 2 * b_raw) so worst-case Plane-0 perturbation can flip argmax.
                let base_level = 12.0 + rng.next_unit() * 6.0;
                let true_gap = 0.25 + rng.next_unit() * 0.85;
                z_bf16_raw[top1_idx] = base_level + true_gap;
                z_bf16_raw[top2_idx] = base_level;
            } else {
                // Confident step: large raw separation so post-softcap margin strictly exceeds 2 * B_cap
                // even after worst-case adversarial Plane-0 perturbation.
                let runner_up = 4.0 + rng.next_unit() * 4.0;
                let margin_raw = 14.0 + rng.next_unit() * 8.0;
                z_bf16_raw[top2_idx] = runner_up;
                z_bf16_raw[top1_idx] = runner_up + margin_raw;
            }

            // Inject worst-case adversarial Plane-0 perturbation bounded by |delta| <= adv_eps <= B_raw:
            // push true top-1 DOWN by adv_eps and true top-2 UP by adv_eps, and randomize others within [-adv_eps, adv_eps].
            let mut z_plane0_raw = z_bf16_raw.clone();
            for (j, slot) in z_plane0_raw.iter_mut().enumerate() {
                let delta = if j == top1_idx {
                    -adv_eps
                } else if j == top2_idx {
                    adv_eps
                } else {
                    rng.next_signed() * adv_eps
                };
                *slot += delta;
            }

            let exact_cap = apply_softcap_f32(&z_bf16_raw, &softcap);
            let plane0_cap = apply_softcap_f32(&z_plane0_raw, &softcap);

            let exact_token = canonical_exact_argmax_for_step::<()>(step, &exact_cap)
                .expect("exact BF16 logits must be finite");
            let plane0_token = canonical_exact_argmax_for_step::<()>(step, &plane0_cap)
                .expect("plane-0 logits must be finite");
            assert_eq!(exact_token, top1_idx as u32);
            if plane0_token != exact_token {
                raw_plane0_mismatches += 1;
            }

            plane0_trace.push(plane0_cap);
            exact_map.insert(step, exact_cap);
            exact_truth_tokens.push(exact_token);
        }

        // Anti-vacuity: Plane-0 alone really did suffer argmax flips on knife-edge tokens!
        assert!(
            raw_plane0_mismatches >= 20,
            "expected substantial raw Plane-0 flips on knife-edge tokens, got {raw_plane0_mismatches}"
        );

        let mut oracle = MapOracle::new(exact_map);
        let mut exact_matches = 0usize;

        for (step, plane0_logits) in plane0_trace.iter().enumerate() {
            let outcome = controller
                .decide_step(step, plane0_logits, &mut oracle)
                .expect("progressive step must succeed");
            assert!(outcome.is_bf16_exact());
            if outcome.token_id() == exact_truth_tokens[step] {
                exact_matches += 1;
            }
            assert_eq!(
                outcome.token_id(),
                exact_truth_tokens[step],
                "step {step}: progressive controller diverged from exact BF16!"
            );
        }

        let tel = controller.telemetry();
        let tracker = controller.margin_tracker();

        // 200/200 (100.0%) exact BF16 parity!
        assert_eq!(exact_matches, num_steps);
        assert_eq!(tel.total_tokens, 200);
        assert_eq!(tel.plane0_certified_exact_tokens, 170);
        assert_eq!(tel.plane1_escalated_tokens, 30);
        assert_eq!(tracker.total_tokens, 200);
        assert_eq!(oracle.calls.len() as u64, tel.plane1_escalated_tokens);
        assert_eq!(tel.unverified_fallback_tokens, 0);
        assert!(tel.exact_bf16_equivalence_guaranteed());

        // Flips prevented matches actual raw Plane-0 mismatches (30/30 knife-edge flips saved)!
        assert_eq!(tel.argmax_flips_prevented, 30);
        assert_eq!(tel.argmax_flips_prevented, raw_plane0_mismatches);
        assert!(tel.argmax_flips_prevented > 0);

        // Bandwidth and hit-rate guarantees (85.0% Plane-0 hit, 15.0% escalation, 5.475 bpw, 65.78% savings)
        assert!((tel.plane0_hit_rate() - 0.85).abs() < 1e-12);
        assert!((tel.escalation_rate() - 0.15).abs() < 1e-12);
        assert!((tel.effective_bandwidth_bpw() - 5.475).abs() < 1e-12);
        assert!((tel.bandwidth_savings_vs_bf16() - (1.0 - 5.475 / 16.0)).abs() < 1e-12);
        assert!(
            tel.plane0_hit_rate() > 0.75,
            "plane0_hit_rate={} expected > 0.75",
            tel.plane0_hit_rate()
        );
        assert!(
            tel.effective_bandwidth_bpw().is_finite() && tel.effective_bandwidth_bpw() < 6.0,
            "effective_bandwidth_bpw={} expected < 6.0",
            tel.effective_bandwidth_bpw()
        );
        assert!(
            tel.bandwidth_savings_vs_bf16() > 0.62,
            "bandwidth_savings_vs_bf16={} expected > 0.62",
            tel.bandwidth_savings_vs_bf16()
        );
        assert!(!controller.escalation_budget_exceeded());

        // Monotonicity check: higher escalation rate strictly increases effective_bandwidth_bpw
        let mut prev_bw = 0.0_f64;
        for esc in 0..=10u64 {
            let sample_tel = ProgressiveTelemetry {
                total_tokens: 10,
                plane0_certified_exact_tokens: 10 - esc,
                plane1_escalated_tokens: esc,
                unverified_fallback_tokens: 0,
                argmax_flips_prevented: 0,
                plane0_bpw: 4.5,
                plane1_bpw: 6.5,
            };
            let bw = sample_tel.effective_bandwidth_bpw();
            assert!(bw.is_finite());
            if esc > 0 {
                assert!(
                    bw > prev_bw,
                    "bandwidth must be strictly monotonic in escalation rate"
                );
            }
            prev_bw = bw;
        }
    }

    #[test]
    fn speculative_batched_window_invokes_oracle_once_for_uncertified_indices_only() {
        let profile = CertifiedMarginProfile::new(0.5, None).expect("valid profile");
        let config = ProgressiveExactnessConfig::new(profile, 4.5, 6.5);
        let mut controller =
            ProgressiveExactnessController::new(config).expect("config must validate");

        // gamma = 8 draft positions:
        // Certified at Plane-0 (margin > 2 * 0.5 = 1.0): indices 0, 2, 3, 5, 6
        // Uncertified:
        //   - idx 1: knife-edge NeedsRefinement where Plane-0 picked token 1 but exact BF16 picks token 2 (flip saved!)
        //   - idx 4: knife-edge NeedsRefinement where Plane-0 picked token 0 and exact BF16 agrees on token 0
        //   - idx 7: Plane-0 has NaN -> UncertifiablePlane0Logits, Plane-1 recovers exact token 3
        let w0 = [5.0f32, 1.0, 0.5, -1.0]; // certified: token 0
        let w1 = [0.0f32, 2.2, 2.0, -1.0]; // knife-edge: Plane-0 says 1, exact says 2
        let w2 = [0.2f32, 0.1, 6.0, 1.0]; // certified: token 2
        let w3 = [0.0f32, 0.5, 1.0, 4.5]; // certified: token 3
        let w4 = [3.1f32, 2.5, 0.0, -2.0]; // knife-edge: Plane-0 says 0, exact says 0
        let w5 = [0.0f32, 8.0, 2.0, 1.0]; // certified: token 1
        let w6 = [7.0f32, 1.0, 2.0, 0.0]; // certified: token 0
        let w7 = [1.0f32, f32::NAN, 2.0, 3.0]; // uncertifiable: exact says 3

        let window: [&[f32]; 8] = [&w0, &w1, &w2, &w3, &w4, &w5, &w6, &w7];
        let exact_for_idx = |idx: usize| -> Vec<f32> {
            match idx {
                1 => vec![0.0, 1.9, 2.4, -1.0], // exact argmax = 2 (saved flip from 1!)
                4 => vec![3.3, 2.4, 0.0, -2.0], // exact argmax = 0
                7 => vec![1.0, 0.5, 2.0, 4.0],  // exact argmax = 3
                other => panic!("oracle_batch called unexpectedly for certified index {other}"),
            }
        };

        let mut batch_calls = 0usize;
        let mut seen_indices = Vec::new();
        let outcomes = controller
            .decide_speculative_window(&window, |indices| -> Result<Vec<Vec<f32>>, String> {
                batch_calls += 1;
                seen_indices = indices.to_vec();
                Ok(indices.iter().map(|&idx| exact_for_idx(idx)).collect())
            })
            .expect("speculative window must succeed");

        assert_eq!(batch_calls, 1, "batch oracle must be invoked exactly ONCE");
        assert_eq!(seen_indices, vec![1, 4, 7]);
        assert_eq!(outcomes.len(), 8);

        let expected_tokens = [0u32, 2, 2, 3, 0, 1, 0, 3];
        for (j, (outcome, &expected)) in outcomes.iter().zip(expected_tokens.iter()).enumerate() {
            assert_eq!(outcome.token_id(), expected, "mismatch at window index {j}");
            assert!(outcome.is_bf16_exact());
        }

        assert!(matches!(
            outcomes[1],
            ProgressiveStepOutcome::EscalatedToPlane1Exact {
                plane0_token_id: Some(1),
                exact_token_id: 2,
                prevented_argmax_flip: true,
                reason: EscalationReason::MarginBelowCertifiedThreshold,
            }
        ));
        assert!(matches!(
            outcomes[4],
            ProgressiveStepOutcome::EscalatedToPlane1Exact {
                plane0_token_id: Some(0),
                exact_token_id: 0,
                prevented_argmax_flip: false,
                reason: EscalationReason::MarginBelowCertifiedThreshold,
            }
        ));
        assert!(matches!(
            outcomes[7],
            ProgressiveStepOutcome::EscalatedToPlane1Exact {
                plane0_token_id: None,
                exact_token_id: 3,
                prevented_argmax_flip: false,
                reason: EscalationReason::UncertifiablePlane0Logits,
            }
        ));

        let tel = controller.telemetry();
        assert_eq!(tel.total_tokens, 8);
        assert_eq!(tel.plane0_certified_exact_tokens, 5);
        assert_eq!(tel.plane1_escalated_tokens, 3);
        assert_eq!(tel.argmax_flips_prevented, 1);
        assert!(tel.exact_bf16_equivalence_guaranteed());

        // All-certified speculative window invokes oracle ZERO times!
        let all_cert: [&[f32]; 8] = [&w0, &w2, &w3, &w5, &w6, &w0, &w2, &w3];
        let mut zero_calls = 0usize;
        let cert_outcomes = controller
            .decide_speculative_window(&all_cert, |_| -> Result<Vec<Vec<f32>>, String> {
                zero_calls += 1;
                Ok(Vec::new())
            })
            .expect("all-certified window must succeed");
        assert_eq!(zero_calls, 0);
        assert_eq!(cert_outcomes.len(), 8);
        assert!(cert_outcomes.iter().all(|o| !o.escalated_to_plane1()));
        assert_eq!(controller.telemetry().total_tokens, 16);
        assert_eq!(controller.telemetry().plane0_certified_exact_tokens, 13);

        // Batch length mismatch fails closed without mutating controller state
        let before_tel = controller.telemetry();
        let before_tracker = controller.margin_tracker();
        let err = controller
            .decide_speculative_window(&window, |_| -> Result<Vec<Vec<f32>>, String> {
                Ok(vec![vec![1.0, 2.0]]) // only 1 row instead of 3
            })
            .unwrap_err();
        assert_eq!(
            err,
            ProgressiveStepError::BatchOracleLengthMismatch {
                expected: 3,
                actual: 1
            }
        );
        assert_eq!(controller.telemetry(), before_tel);
        assert_eq!(controller.margin_tracker(), before_tracker);
    }

    #[test]
    fn fail_closed_on_nan_inf_plane0_plane1_oracle_errors_and_tie_breaks() {
        let profile = CertifiedMarginProfile::new(0.25, None).expect("valid profile");
        let config = ProgressiveExactnessConfig::new(profile, 4.5, 6.5);
        let mut controller =
            ProgressiveExactnessController::new(config).expect("config must validate");

        // 1. Plane-0 NaN / +Inf / empty escalate as UncertifiablePlane0Logits and recover exact BF16
        let mut exact_map = BTreeMap::new();
        exact_map.insert(0, vec![f32::NEG_INFINITY, 2.0, 2.0, 1.0]); // tie -> lower ID 1 wins, -Inf skipped!
        exact_map.insert(1, vec![-0.0, 0.0, -1.0]); // -0.0 == 0.0 -> lower ID 0 wins!
        exact_map.insert(2, vec![f32::NEG_INFINITY, -3.5, f32::NEG_INFINITY]); // single finite token 1!
        let mut oracle = MapOracle::new(exact_map);

        let o0 = controller
            .decide_step(0, &[f32::NAN, 1.0, 2.0, 3.0], &mut oracle)
            .expect("Plane-1 recovers from Plane-0 NaN");
        assert_eq!(
            o0,
            ProgressiveStepOutcome::EscalatedToPlane1Exact {
                plane0_token_id: None,
                exact_token_id: 1,
                prevented_argmax_flip: false,
                reason: EscalationReason::UncertifiablePlane0Logits,
            }
        );

        let o1 = controller
            .decide_step(1, &[f32::INFINITY, 1.0, 2.0], &mut oracle)
            .expect("Plane-1 recovers from Plane-0 +Inf");
        assert_eq!(o1.token_id(), 0);

        let o2 = controller
            .decide_step(2, &[], &mut oracle)
            .expect("Plane-1 recovers from empty Plane-0");
        assert_eq!(o2.token_id(), 1);

        // 2. Plane-1 bad logits (empty, NaN, +Inf, all -Inf) fail closed with atomic rollback!
        let mut bad_plane1_map = BTreeMap::new();
        bad_plane1_map.insert(10, vec![]);
        bad_plane1_map.insert(11, vec![1.0, f32::NAN, 3.0]);
        bad_plane1_map.insert(12, vec![1.0, f32::INFINITY, 3.0]);
        bad_plane1_map.insert(13, vec![f32::NEG_INFINITY, f32::NEG_INFINITY]);
        let mut bad_oracle = MapOracle::new(bad_plane1_map);

        let snap_tel = controller.telemetry();
        let snap_tracker = controller.margin_tracker();
        let knife_edge = [1.0f32, 1.1, 0.0];

        assert_eq!(
            controller.decide_step(10, &knife_edge, &mut bad_oracle),
            Err(ProgressiveStepError::EmptyPlane1Logits { step_idx: 10 })
        );
        assert_eq!(
            controller.decide_step(11, &knife_edge, &mut bad_oracle),
            Err(ProgressiveStepError::NonFinitePlane1Logits { step_idx: 11 })
        );
        assert_eq!(
            controller.decide_step(12, &knife_edge, &mut bad_oracle),
            Err(ProgressiveStepError::NonFinitePlane1Logits { step_idx: 12 })
        );
        assert_eq!(
            controller.decide_step(13, &knife_edge, &mut bad_oracle),
            Err(ProgressiveStepError::NonFinitePlane1Logits { step_idx: 13 })
        );
        assert_eq!(controller.telemetry(), snap_tel);
        assert_eq!(controller.margin_tracker(), snap_tracker);

        // 3. Oracle error fails closed when fail_closed_exact == true (atomic rollback)
        let mut failing = AlwaysFailOracle;
        assert_eq!(
            controller.decide_step(20, &knife_edge, &mut failing),
            Err(ProgressiveStepError::OracleFailed {
                step_idx: 20,
                source: "plane-1 tiered store offline",
            })
        );
        assert_eq!(controller.telemetry(), snap_tel);
        assert_eq!(controller.margin_tracker(), snap_tracker);

        // 4. Non-fail-closed mode falls back ONLY when oracle fails AND Plane-0 has valid argmax,
        //    immediately clearing exact_bf16_equivalence_guaranteed().
        let mut relaxed_cfg = config;
        relaxed_cfg.fail_closed_exact = false;
        let mut relaxed =
            ProgressiveExactnessController::new(relaxed_cfg).expect("valid relaxed config");

        let fb = relaxed
            .decide_step(0, &knife_edge, &mut failing)
            .expect("relaxed mode falls back when Plane-0 has valid token");
        assert_eq!(
            fb,
            ProgressiveStepOutcome::UnverifiedPlane0Fallback { token_id: 1 }
        );
        assert!(!fb.is_bf16_exact());
        assert!(!relaxed.telemetry().exact_bf16_equivalence_guaranteed());
        assert_eq!(relaxed.telemetry().unverified_fallback_tokens, 1);

        // Even in relaxed mode, Plane-0 NaN + offline oracle STILL fails closed (never invents token 0!)
        assert!(matches!(
            relaxed.decide_step(1, &[f32::NAN, 1.0], &mut failing),
            Err(ProgressiveStepError::OracleFailed { step_idx: 1, .. })
        ));
        assert_eq!(relaxed.telemetry().total_tokens, 1);
    }

    #[test]
    fn soft_budget_alert_never_weakens_exactness_and_forced_audit_works() {
        let profile = CertifiedMarginProfile::new(0.5, None).expect("valid profile");
        let config = ProgressiveExactnessConfig {
            profile,
            plane0_bpw: 4.5,
            plane1_bpw: 6.5,
            max_escalation_budget: Some(0.05),
            fail_closed_exact: true,
        };
        let mut controller =
            ProgressiveExactnessController::new(config).expect("config must validate");

        let mut exact_map = BTreeMap::new();
        exact_map.insert(0, vec![0.0, 2.0, 2.3]); // exact token 2 (saves flip from 1)
        exact_map.insert(1, vec![9.0, 1.0, 0.0]); // forced audit on certified step (exact token 0)
        let mut oracle = MapOracle::new(exact_map);

        // Step 0: knife-edge -> escalates (escalation_rate = 1.0 > 0.05 -> alert trips, exactness stays guaranteed!)
        let o0 = controller
            .decide_step(0, &[0.0, 2.1, 2.0], &mut oracle)
            .expect("must escalate even beyond soft budget");
        assert!(matches!(
            o0,
            ProgressiveStepOutcome::EscalatedToPlane1Exact {
                plane0_token_id: Some(1),
                exact_token_id: 2,
                prevented_argmax_flip: true,
                reason: EscalationReason::MarginBelowCertifiedThreshold,
            }
        ));
        assert!(controller.escalation_budget_exceeded());
        assert!(controller.telemetry().exact_bf16_equivalence_guaranteed());

        // Step 1: certified at Plane-0, but forced audit runs Plane-1 with ForcedAuditSample
        let o1 = controller
            .decide_step_forced_audit(1, &[9.0, 1.0, 0.0], &mut oracle)
            .expect("forced audit must succeed");
        assert_eq!(
            o1,
            ProgressiveStepOutcome::EscalatedToPlane1Exact {
                plane0_token_id: Some(0),
                exact_token_id: 0,
                prevented_argmax_flip: false,
                reason: EscalationReason::ForcedAuditSample,
            }
        );
        assert_eq!(oracle.calls, vec![0, 1]);
        assert!(controller.telemetry().exact_bf16_equivalence_guaranteed());

        // Serde JSON round-trip on config, telemetry, and outcome
        let cfg_json = serde_json::to_string(controller.config()).expect("serialize config");
        let cfg_back: ProgressiveExactnessConfig =
            serde_json::from_str(&cfg_json).expect("deserialize config");
        assert_eq!(cfg_back, *controller.config());

        let tel_json = serde_json::to_string(&controller.telemetry()).expect("serialize telemetry");
        let tel_back: ProgressiveTelemetry =
            serde_json::from_str(&tel_json).expect("deserialize telemetry");
        assert_eq!(tel_back, controller.telemetry());
    }

    #[test]
    fn edge_cases_empty_window_relaxed_batch_overflow_and_error_sources() {
        let profile = CertifiedMarginProfile::new(0.5, None).expect("valid profile");
        let config = ProgressiveExactnessConfig::new(profile, 4.5, 6.5);
        let mut controller =
            ProgressiveExactnessController::new(config).expect("config must validate");

        // 1. Empty telemetry & empty speculative window
        let empty_tel = controller.telemetry();
        assert_eq!(empty_tel.plane0_hit_rate(), 0.0);
        assert_eq!(empty_tel.escalation_rate(), 0.0);
        assert_eq!(empty_tel.effective_bandwidth_bpw(), 4.5);
        assert!(empty_tel.exact_bf16_equivalence_guaranteed());

        let mut empty_calls = 0usize;
        let empty_out = controller
            .decide_speculative_window(&[], |_| -> Result<Vec<Vec<f32>>, String> {
                empty_calls += 1;
                Ok(Vec::new())
            })
            .expect("empty window must succeed");
        assert!(empty_out.is_empty());
        assert_eq!(empty_calls, 0);

        // 2. Speculative window atomic rollback on non-finite Plane-1 row
        let w0 = [5.0f32, 1.0]; // certified
        let w1 = [2.1f32, 2.0]; // needs refinement
        let err = controller
            .decide_speculative_window(&[&w0, &w1], |_| -> Result<Vec<Vec<f32>>, String> {
                Ok(vec![vec![f32::NAN, 1.0]])
            })
            .unwrap_err();
        assert_eq!(
            err,
            ProgressiveStepError::NonFinitePlane1Logits { step_idx: 1 }
        );
        assert_eq!(controller.telemetry().total_tokens, 0);
        assert_eq!(controller.margin_tracker().total_tokens, 0);

        // 3. Relaxed-mode speculative window falls back when all uncertified slots have valid Plane-0 tokens,
        //    but still fails closed when any uncertified slot has NaN in Plane-0.
        let mut relaxed_cfg = config;
        relaxed_cfg.fail_closed_exact = false;
        let mut relaxed =
            ProgressiveExactnessController::new(relaxed_cfg).expect("valid relaxed config");

        let fb_out = relaxed
            .decide_speculative_window(&[&w0, &w1], |_| -> Result<Vec<Vec<f32>>, &str> {
                Err("offline")
            })
            .expect("relaxed batch falls back on valid Plane-0 tokens");
        assert!(matches!(
            fb_out[0],
            ProgressiveStepOutcome::CertifiedPlane0Exact { token_id: 0, .. }
        ));
        assert_eq!(
            fb_out[1],
            ProgressiveStepOutcome::UnverifiedPlane0Fallback { token_id: 0 }
        );
        assert!(!relaxed.telemetry().exact_bf16_equivalence_guaranteed());

        let w_nan = [f32::NAN, 1.0];
        let snap = relaxed.telemetry();
        let err = relaxed
            .decide_speculative_window(&[&w0, &w_nan], |_| -> Result<Vec<Vec<f32>>, &str> {
                Err("offline")
            })
            .unwrap_err();
        assert_eq!(
            err,
            ProgressiveStepError::OracleFailed {
                step_idx: 1,
                source: "offline",
            }
        );
        assert_eq!(relaxed.telemetry(), snap);

        // 4. Token counter overflow guard & telemetry exactness conservation checks
        controller.telemetry.total_tokens = u64::MAX;
        let mut failing = AlwaysFailOracle;
        assert_eq!(
            controller.decide_step(0, &w0, &mut failing),
            Err(ProgressiveStepError::TokenCounterOverflow)
        );

        let mismatched_tel = ProgressiveTelemetry {
            total_tokens: 10,
            plane0_certified_exact_tokens: 5,
            plane1_escalated_tokens: 4,
            unverified_fallback_tokens: 0,
            argmax_flips_prevented: 0,
            plane0_bpw: 4.5,
            plane1_bpw: 6.5,
        };
        assert!(!mismatched_tel.exact_bf16_equivalence_guaranteed());

        let overflow_tel = ProgressiveTelemetry {
            total_tokens: 0,
            plane0_certified_exact_tokens: u64::MAX,
            plane1_escalated_tokens: 1,
            unverified_fallback_tokens: 0,
            argmax_flips_prevented: 0,
            plane0_bpw: 4.5,
            plane1_bpw: 6.5,
        };
        assert!(!overflow_tel.exact_bf16_equivalence_guaranteed());

        // 5. std::error::Error::source() & Display on ProgressiveStepError<std::io::Error>
        use std::error::Error as _;
        let io_err = ProgressiveStepError::OracleFailed {
            step_idx: 7,
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing shard"),
        };
        assert!(io_err.source().is_some());
        assert!(io_err.to_string().contains("step 7"));

        let empty_err: ProgressiveStepError<std::io::Error> =
            ProgressiveStepError::EmptyPlane1Logits { step_idx: 3 };
        assert!(empty_err.source().is_none());
        assert!(empty_err.to_string().contains("step 3"));
    }
}
