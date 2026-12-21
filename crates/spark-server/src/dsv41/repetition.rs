// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 repetition controls (matching the DeepSeek-V4.1 reference
//! decoding contract; see `THIRD_PARTY_NOTICES.md`). Presence and frequency
//! penalties are handled by the shared sampler.
//!
//! - **Cycle breaker, ON by default** (`ATLAS_DSV41_CYCLE_BREAK` / `DSV41_CYCLE_BREAK`, default 1):
//!   when the generated history ends in an exact block of period `p <= 16`
//!   repeated 4 times (exact reference parity), or a medium-period block
//!   `17 <= p <= ATLAS_DSV41_CYCLE_MAX_PERIOD` (default 64, clamp `16..=64`)
//!   repeated 3 times, the token that would continue the cycle is banned for
//!   one step.
//! - **No-repeat-ngram** (`DSV41_NO_REPEAT_NGRAM`, default 0):
//!   implements HuggingFace `NoRepeatNGramLogitsProcessor` semantics.
//!
//! Both controls operate strictly on generated tokens, not the prompt.

use std::sync::RwLock;

pub const CYCLE_REPEATS: usize = 4;
/// Maximum period checked at [`CYCLE_REPEATS`] (`4×`) — exact reference parity.
pub const CYCLE_SHORT_MAX_PERIOD: usize = 16;
/// Repeat count required for medium-period cycles (`17..=CYCLE_MAX_PERIOD`).
pub const CYCLE_LONG_REPEATS: usize = 3;
/// Default maximum period checked by [`cycle_token`].
pub const CYCLE_MAX_PERIOD: usize = 64;
/// Maximum generated-history suffix inspected by [`cycle_token`]
/// (`CYCLE_MAX_PERIOD * CYCLE_LONG_REPEATS` = `192`, covering `16 * 4 = 64` as well).
pub const CYCLE_WINDOW: usize = CYCLE_MAX_PERIOD * CYCLE_LONG_REPEATS;

/// The token that would continue an exact trailing cycle up to `max_period`:
/// `p in 1..=16` requires `4×` repeats (exact reference parity);
/// `p in 17..=max_period` requires `3×` repeats.
#[must_use]
pub fn cycle_token_with_max_period(history: &[u32], max_period: usize) -> Option<u32> {
    let len = history.len();
    if len < CYCLE_REPEATS {
        return None;
    }
    let short_cap = CYCLE_SHORT_MAX_PERIOD
        .min(max_period)
        .min(len / CYCLE_REPEATS);
    for p in 1..=short_cap {
        let block = &history[len - p..];
        if (1..CYCLE_REPEATS).all(|i| &history[len - p * (i + 1)..len - p * i] == block) {
            return Some(block[0]);
        }
    }
    if max_period > CYCLE_SHORT_MAX_PERIOD {
        let long_cap = max_period.min(len / CYCLE_LONG_REPEATS);
        for p in (CYCLE_SHORT_MAX_PERIOD + 1)..=long_cap {
            let block = &history[len - p..];
            if (1..CYCLE_LONG_REPEATS).all(|i| &history[len - p * (i + 1)..len - p * i] == block) {
                return Some(block[0]);
            }
        }
    }
    None
}

/// `Penalties._cycle_token` extended to medium-period cycles (`p <= 64`, `3×` for `p > 16`).
#[must_use]
pub fn cycle_token(history: &[u32]) -> Option<u32> {
    cycle_token_with_max_period(history, CYCLE_MAX_PERIOD)
}

/// `Penalties._banned_ngram_tokens`: every token that followed an earlier
/// occurrence of the last `n - 1` tokens (or every previously generated token
/// when `n == 1`). Sorted, deduplicated.
pub fn banned_ngram_tokens(history: &[u32], n: usize) -> Vec<u32> {
    let len = history.len();
    if n == 0 || len < n {
        return Vec::new();
    }
    if n == 1 {
        let mut banned = history.to_vec();
        banned.sort_unstable();
        banned.dedup();
        return banned;
    }
    let prefix = &history[len - (n - 1)..];
    let mut banned: Vec<u32> = (0..=len - n)
        .filter(|&i| &history[i..i + n - 1] == prefix)
        .map(|i| history[i + n - 1])
        .collect();
    banned.sort_unstable();
    banned.dedup();
    banned
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub cycle_break: bool,
    pub no_repeat_ngram: usize,
    pub cycle_max_period: usize,
}

const OFF: Config = Config {
    cycle_break: false,
    no_repeat_ngram: 0,
    cycle_max_period: 0,
};

// Not a OnceLock: a model swap re-runs `configure`, and a server that swaps
// from deepseek_v41 to another model must stop banning its tokens.
static CONFIG: RwLock<Config> = RwLock::new(OFF);

fn resolve_config(
    model_is_dsv41: bool,
    atlas_cycle_break: Option<&str>,
    legacy_cycle_break: Option<&str>,
    no_repeat_ngram: Option<&str>,
    cycle_max_period: Option<&str>,
) -> Config {
    let cycle_break_raw = atlas_cycle_break.or(legacy_cycle_break);
    let cycle_break = model_is_dsv41 && cycle_break_raw.unwrap_or("1") == "1";
    Config {
        cycle_break,
        no_repeat_ngram: if model_is_dsv41 {
            no_repeat_ngram
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0)
        } else {
            0
        },
        cycle_max_period: if cycle_break {
            cycle_max_period
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(CYCLE_MAX_PERIOD)
                .clamp(CYCLE_SHORT_MAX_PERIOD, CYCLE_MAX_PERIOD)
        } else {
            0
        },
    }
}

/// Called on every model load with whether the served model is deepseek_v41.
/// Reads the same environment variables as the Python engine plus
/// `ATLAS_DSV41_CYCLE_MAX_PERIOD` (default 64, clamped `16..=64`).
pub fn configure(model_is_dsv41: bool) {
    let atlas_cycle_break = std::env::var("ATLAS_DSV41_CYCLE_BREAK").ok();
    let legacy_cycle_break = std::env::var("DSV41_CYCLE_BREAK").ok();
    let no_repeat_ngram = std::env::var("DSV41_NO_REPEAT_NGRAM").ok();
    let cycle_max_period = std::env::var("ATLAS_DSV41_CYCLE_MAX_PERIOD").ok();
    let cfg = resolve_config(
        model_is_dsv41,
        atlas_cycle_break.as_deref(),
        legacy_cycle_break.as_deref(),
        no_repeat_ngram.as_deref(),
        cycle_max_period.as_deref(),
    );
    *CONFIG.write().unwrap_or_else(|e| e.into_inner()) = cfg;
    if model_is_dsv41 {
        tracing::info!(
            "deepseek_v41 repetition controls: cycle_break={} cycle_max_period={} no_repeat_ngram={}",
            cfg.cycle_break,
            cfg.cycle_max_period,
            cfg.no_repeat_ngram
        );
    }
}

#[cfg(test)]
thread_local! {
    static TEST_CONFIG_OVERRIDE: std::cell::Cell<Option<Config>> = const { std::cell::Cell::new(None) };
}

/// Current DeepSeek-V4.1 repetition-control configuration.
#[must_use]
pub fn config() -> Config {
    #[cfg(test)]
    if let Some(cfg) = TEST_CONFIG_OVERRIDE.with(std::cell::Cell::get) {
        return cfg;
    }
    *CONFIG.read().unwrap_or_else(|e| e.into_inner())
}

/// Whether `no_repeat_ngram` banning is currently active.
#[must_use]
pub fn no_repeat_ngram_active() -> bool {
    config().no_repeat_ngram > 0
}

/// Return the token banned by the cycle breaker for `history` when enabled.
#[must_use]
pub fn cycle_token_if_enabled(history: &[u32]) -> Option<u32> {
    let cfg = config();
    let max_period = if cfg.cycle_max_period == 0 {
        CYCLE_MAX_PERIOD
    } else {
        cfg.cycle_max_period
    };
    cfg.cycle_break
        .then(|| cycle_token_with_max_period(history, max_period))
        .flatten()
}

/// Thread-local RAII guard overriding repetition configuration inside unit tests
/// without affecting parallel tests on other threads.
#[cfg(test)]
pub(crate) struct TestConfigGuard {
    prev: Option<Config>,
}

#[cfg(test)]
impl TestConfigGuard {
    pub(crate) fn new(cfg: Config) -> Self {
        let prev = TEST_CONFIG_OVERRIDE.with(|cell| cell.replace(Some(cfg)));
        Self { prev }
    }
}

#[cfg(test)]
impl Drop for TestConfigGuard {
    fn drop(&mut self) {
        TEST_CONFIG_OVERRIDE.with(|cell| cell.set(self.prev));
    }
}

/// Whether [`apply`] can ban anything. The scheduler's GPU-argmax fast path
/// never sees host logits, so while this is true it must take the host path.
pub fn active() -> bool {
    let cfg = config();
    cfg.cycle_break || cfg.no_repeat_ngram > 0
}

/// Ban, in place, what the Python engine would ban at this step. Returns
/// true when anything was banned. A no-op unless [`configure`] enabled it.
pub fn apply(logits: &mut [f32], history: &[u32]) -> bool {
    let cfg = config();
    if !cfg.cycle_break && cfg.no_repeat_ngram == 0 {
        return false;
    }
    let mut hit = false;
    let mut ban = |t: u32| {
        if let Some(l) = logits.get_mut(t as usize) {
            *l = f32::NEG_INFINITY;
            hit = true;
        }
    };
    for t in banned_ngram_tokens(history, cfg.no_repeat_ngram) {
        ban(t);
    }
    let max_period = if cfg.cycle_max_period == 0 {
        CYCLE_MAX_PERIOD
    } else {
        cfg.cycle_max_period
    };
    if cfg.cycle_break
        && let Some(t) = cycle_token_with_max_period(history, max_period)
    {
        ban(t);
    }
    hit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_penalties() {
        let path = format!(
            "{}/tests/fixtures/dsv41/repetition.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let fx: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let cases = fx["cases"].as_array().unwrap();
        let (mut cycles, mut bans) = (0, 0);
        for c in cases {
            let h: Vec<u32> = c["history"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let want = c["cycle"].as_u64().map(|x| x as u32);
            assert_eq!(
                cycle_token_with_max_period(&h, CYCLE_SHORT_MAX_PERIOD),
                want,
                "cycle {h:?}"
            );
            cycles += usize::from(want.is_some());
            for n in [0usize, 2, 3, 4] {
                let want: Vec<u32> = c[format!("ngram{n}")]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect();
                assert_eq!(banned_ngram_tokens(&h, n), want, "ngram{n} {h:?}");
                bans += usize::from(!want.is_empty());
            }
        }
        // Both answers occur: the comparison can fail either way.
        assert!(
            cycles > 10 && cycles < cases.len() && bans > 10,
            "{cycles} cycles, {bans} bans"
        );
    }

    /// NEGATIVE CONTROL: three repeats instead of four must disagree with Python.
    #[test]
    fn a_three_repeat_breaker_is_caught() {
        let three = |h: &[u32]| -> Option<u32> {
            let len = h.len();
            (1..=16.min(len / 3)).find_map(|p| {
                let b = &h[len - p..];
                (1..3)
                    .all(|i| &h[len - p * (i + 1)..len - p * i] == b)
                    .then(|| b[0])
            })
        };
        let h = [9, 1, 2, 1, 2, 1, 2];
        assert_ne!(three(&h), cycle_token(&h));
    }

    #[test]
    fn no_repeat_unigram_bans_all_seen_tokens() {
        assert_eq!(banned_ngram_tokens(&[], 1), Vec::<u32>::new());
        assert_eq!(banned_ngram_tokens(&[7], 1), vec![7]);
        assert_eq!(banned_ngram_tokens(&[5, 2, 5, 1, 2], 1), vec![1, 2, 5]);
    }

    #[test]
    fn atlas_cycle_break_env_takes_precedence_over_legacy_env() {
        assert_eq!(CYCLE_WINDOW, 192);

        // Canonical ATLAS_DSV41_CYCLE_BREAK overrides legacy DSV41_CYCLE_BREAK in both directions.
        assert!(
            !resolve_config(true, Some("0"), Some("1"), None, None).cycle_break,
            "ATLAS_DSV41_CYCLE_BREAK=0 must beat legacy DSV41_CYCLE_BREAK=1"
        );
        assert!(
            resolve_config(true, Some("1"), Some("0"), None, None).cycle_break,
            "ATLAS_DSV41_CYCLE_BREAK=1 must beat legacy DSV41_CYCLE_BREAK=0"
        );

        // Falls back to legacy DSV41_CYCLE_BREAK when ATLAS_* is absent, and defaults ON.
        assert!(
            !resolve_config(true, None, Some("0"), None, None).cycle_break,
            "legacy DSV41_CYCLE_BREAK=0 applies when ATLAS_* is unset"
        );
        assert!(
            resolve_config(true, None, Some("1"), None, None).cycle_break,
            "legacy DSV41_CYCLE_BREAK=1 applies when ATLAS_* is unset"
        );
        let default_cfg = resolve_config(true, None, None, None, None);
        assert!(
            default_cfg.cycle_break,
            "cycle_break defaults ON for deepseek_v41 when neither env var is set"
        );
        assert_eq!(default_cfg.cycle_max_period, 64);

        // ATLAS_DSV41_CYCLE_MAX_PERIOD clamps into 16..=64 and honors 16 for strict Python parity.
        assert_eq!(
            resolve_config(true, None, None, None, Some("16")).cycle_max_period,
            16
        );
        assert_eq!(
            resolve_config(true, None, None, None, Some("4")).cycle_max_period,
            16
        );
        assert_eq!(
            resolve_config(true, None, None, None, Some("128")).cycle_max_period,
            64
        );

        // Non-DeepSeek models stay completely disabled regardless of env vars.
        assert_eq!(
            resolve_config(false, Some("1"), Some("1"), Some("4"), Some("64")),
            OFF,
            "non-dsv41 models must leave repetition controls disabled"
        );
    }

    #[test]
    fn medium_period_cycles_p24_p48_p64_trigger_at_three_repeats_without_false_positives() {
        for period in [24usize, 48, 64] {
            let block: Vec<u32> = (1000..1000 + period as u32).collect();
            let prefix: Vec<u32> = (1..25).collect();

            // 2x repeats must NOT trigger (no false positives on ordinary parallel structure).
            let mut two = prefix.clone();
            two.extend_from_slice(&block);
            two.extend_from_slice(&block);
            assert_eq!(
                cycle_token(&two),
                None,
                "period {period} repeated only 2x must not trigger"
            );

            // 3x repeats MUST catch and ban block[0].
            let mut three = two;
            three.extend_from_slice(&block);
            assert_eq!(
                cycle_token(&three),
                Some(block[0]),
                "period {period} repeated 3x must ban continuing token"
            );
            // Strict Python parity mode (max_period=16) ignores p > 16.
            assert_eq!(
                cycle_token_with_max_period(&three, CYCLE_SHORT_MAX_PERIOD),
                None,
                "max_period=16 must ignore period {period}"
            );
        }

        // Period 65 (> CYCLE_MAX_PERIOD) must NOT trigger at 3x.
        let p65: Vec<u32> = (2000..2065).collect();
        let mut three_p65 = Vec::new();
        for _ in 0..3 {
            three_p65.extend_from_slice(&p65);
        }
        assert_eq!(cycle_token(&three_p65), None);
    }
}
