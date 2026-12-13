// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #24: Opt-in logit-margin-gated dynamic BF16 Pass-2 refinement for
//! `qwen4_lm_head_1bit`.
//!
//! When neither `--margin-refine-tau` nor `ATLAS_MARGIN_SPINE_REFINE_TAU` is
//! set, [`active_margin_refine_config`] returns `Ok(None)` and the baseline
//! `qwen4_lm_head_bf16_refine_k` runs untouched with zero overhead.
//!
//! When configured with finite `tau >= 0.0`, rows whose Pass-1 top-2 margin
//! satisfies `is_finite(z1) && is_finite(z2) && (z1 - z2) >= tau` skip Pass-2
//! exact BF16 dot products (`margin_skip[m] = 1`), failing closed to full BF16
//! refinement on any NaN/Inf score.

use std::sync::atomic::{AtomicU32, Ordering};

use spark_runtime::autoematic::{MarginRefineConfig, MarginRefineError};

/// Sentinel `u32::MAX` (NaN bit pattern) indicates no CLI override was set.
const NO_CLI_OVERRIDE: u32 = u32::MAX;

static CLI_TAU_BITS: AtomicU32 = AtomicU32::new(NO_CLI_OVERRIDE);

/// Install or clear a process-wide `--margin-refine-tau` override from CLI/server startup.
///
/// # Errors
/// Fails closed with [`MarginRefineError::ThresholdOutOfRange`] if `tau` is
/// `Some(v)` where `v` is NaN, infinite, or negative.
pub fn set_margin_refine_tau(tau: Option<f32>) -> Result<(), MarginRefineError> {
    match tau {
        Some(v) => {
            let cfg = MarginRefineConfig::try_new(v)?;
            CLI_TAU_BITS.store(cfg.tau().to_bits(), Ordering::Release);
            Ok(())
        }
        None => {
            CLI_TAU_BITS.store(NO_CLI_OVERRIDE, Ordering::Release);
            Ok(())
        }
    }
}

/// Resolve the active margin-refine configuration (CLI override takes precedence
/// over `ATLAS_MARGIN_SPINE_REFINE_TAU`).
///
/// # Errors
/// Fails closed if `ATLAS_MARGIN_SPINE_REFINE_TAU` is set to a non-UTF-8,
/// non-numeric, NaN, infinite, or negative value.
pub fn active_margin_refine_config() -> Result<Option<MarginRefineConfig>, MarginRefineError> {
    let bits = CLI_TAU_BITS.load(Ordering::Acquire);
    if bits != NO_CLI_OVERRIDE {
        let tau = f32::from_bits(bits);
        return MarginRefineConfig::try_new(tau).map(Some);
    }
    MarginRefineConfig::from_env()
}

/// Monotonic gate predicate mirroring `qwen4_lm_head_merge_top128_margin_k`.
#[inline]
#[must_use]
pub fn should_skip_row_refine(cfg: MarginRefineConfig, z1: f32, z2: f32) -> bool {
    cfg.should_skip_bf16_refine(z1, z2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_override_validates_monotonically_and_fails_closed() {
        set_margin_refine_tau(None).unwrap();
        assert!(set_margin_refine_tau(Some(-0.01)).is_err());
        assert!(set_margin_refine_tau(Some(f32::NAN)).is_err());
        assert!(set_margin_refine_tau(Some(f32::INFINITY)).is_err());

        set_margin_refine_tau(Some(1.5)).unwrap();
        let cfg = active_margin_refine_config().unwrap().unwrap();
        assert!((cfg.tau() - 1.5).abs() < 1e-6);
        assert!(should_skip_row_refine(cfg, 4.0, 2.5));
        assert!(should_skip_row_refine(cfg, 5.0, 2.0));
        assert!(!should_skip_row_refine(cfg, 4.0, 2.6));
        assert!(!should_skip_row_refine(cfg, f32::NAN, 0.0));
        assert!(!should_skip_row_refine(cfg, 4.0, f32::NAN));
        assert!(!should_skip_row_refine(cfg, f32::INFINITY, 1.0));

        // Reset so other tests in the process see default OFF.
        set_margin_refine_tau(None).unwrap();
        assert!(active_margin_refine_config().unwrap().is_none());
    }
}
