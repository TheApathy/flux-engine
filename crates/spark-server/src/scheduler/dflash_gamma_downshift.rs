// SPDX-License-Identifier: AGPL-3.0-only

//! Hysteresis-guarded DFlash draft-width downshift for low-acceptance streams.
//!
//! A wide DFlash block (`gamma = 15`, a 16-row target verify) pays off on code
//! and math, where a frame routinely accepts 4-15 drafts. On high-entropy text
//! (random filler, novel prose) a frame accepts 0-1 drafts, so 14 of the 16
//! verify rows are wasted target compute, and a narrow `K = 6..8` verify emits
//! the same tokens per frame at a markedly higher frame rate.
//!
//! [`GammaDownshift`] is a small per-sequence state machine over three width
//! tiers ([`GammaTier`]):
//!
//! * every request starts at [`GammaTier::Full`] and stays there for at least
//!   [`GammaDownshiftConfig::warmup_frames`] settled frames;
//! * an exponential moving average of accepted drafts per frame
//!   (`ema_accept`) must stay below [`GammaDownshiftConfig::downshift_below`]
//!   for [`GammaDownshiftConfig::low_streak_frames`] consecutive frames before
//!   the width drops to [`GammaTier::Mid`] (or [`GammaTier::Deep`] when the
//!   average is also below [`GammaDownshiftConfig::deep_below`]);
//! * any frame that accepts every drafted token, or an average at or above
//!   [`GammaDownshiftConfig::snap_back_at`], snaps straight back to full width.
//!
//! The controller never changes what the drafter proposes: the drafter still
//! emits its full trained block (so every draft position is computed with the
//! same block context as before), and the scheduler only verifies the first
//! [`frame_width`] drafts. Verification is exact, so the committed text is
//! unchanged; only the target verify width varies.
//!
//! Scope: single-sequence (`live == 1`) flat greedy DFlash frames whose
//! proposed width exceeds [`GammaDownshiftConfig::mid_width`]. Batched cohorts,
//! tree payloads, sampled-q frames, EP, deterministic-batch mode and the legacy
//! model-side `ATLAS_DFLASH_ADAPTIVE_GAMMA` / `ATLAS_DFLASH_ACCEPT_FALLBACK`
//! policies keep the configured width.
//!
//! `ATLAS_DFLASH2_ADAPTIVE_GAMMA`: unset or `1` enables the controller (the
//! default); `0` disables it. Any other value keeps the default and logs a
//! warning once.

use std::collections::HashMap;
use std::sync::OnceLock;

use parking_lot::Mutex;

/// Selector for the scheduler-side DFlash width downshift (default on).
pub(super) const DOWNSHIFT_ENV: &str = "ATLAS_DFLASH2_ADAPTIVE_GAMMA";

/// Bound on tracked per-sequence controllers before the least recently used
/// entry is evicted (matches `adaptive_depth`'s per-sequence cap).
const MAX_TRACKED_SEQS: usize = 256;

/// Tunables for [`GammaDownshift`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct GammaDownshiftConfig {
    /// Settled frames that must be observed before any downshift.
    pub warmup_frames: u32,
    /// Consecutive frames with `ema_accept < downshift_below` required to
    /// leave full width.
    pub low_streak_frames: u32,
    /// EMA smoothing factor applied to each frame's accepted-draft count.
    pub ema_alpha: f32,
    /// Average accepted drafts below which a frame counts as low.
    pub downshift_below: f32,
    /// Average accepted drafts below which the deep width is selected.
    pub deep_below: f32,
    /// Average accepted drafts at or above which full width is restored.
    pub snap_back_at: f32,
    /// Draft width of [`GammaTier::Mid`] (`K = mid_width + 1`).
    pub mid_width: usize,
    /// Draft width of [`GammaTier::Deep`] (`K = deep_width + 1`).
    pub deep_width: usize,
}

impl GammaDownshiftConfig {
    /// Production defaults: full width for the first four frames, then
    /// `gamma 7` below an average of 2.15 accepted drafts and `gamma 5` below
    /// 1.75, with an instant return to full width on a full-frame hit or an
    /// average of at least 2.6.
    pub(super) const DEFAULT: Self = Self {
        warmup_frames: 4,
        low_streak_frames: 4,
        ema_alpha: 0.3,
        downshift_below: 2.15,
        deep_below: 1.75,
        snap_back_at: 2.6,
        mid_width: 7,
        deep_width: 5,
    };

    /// Calibrated defaults for `block_size = 8` (`proposed` in `5..=7`, e.g.
    /// `Qwen4-35B-A3B-DFlash2`): keep full `K = 8` on code/structured, and
    /// step down to `gamma = 4` (`K = 5`, `r5` `t8` worklist tier) on
    /// sustained low-acceptance prose or `<think>` spans, snapping back to
    /// full width immediately on any `4/4` hit or `ema >= 2.45`.
    pub(super) const BLOCK8: Self = Self {
        warmup_frames: 4,
        low_streak_frames: 4,
        ema_alpha: 0.3,
        downshift_below: 2.15,
        deep_below: 1.75,
        snap_back_at: 2.45,
        mid_width: 4,
        deep_width: 4,
    };

    /// Calibrated defaults for `block_size = 16` (`gamma = 15`, e.g.
    /// `Qwen4-35B-A3B-DSpark16`): full `gamma = 15` (`K = 16`) on code/math,
    /// stepping down along the `15 -> 7 -> 4` ladder (`K = 8` mid tier,
    /// `K = 5` deep tier) on sustained low-acceptance prose or `<think>` spans,
    /// snapping back to full width on any full-frame hit or `ema >= 2.6`.
    #[allow(dead_code)]
    pub(super) const BLOCK16: Self = Self {
        warmup_frames: 4,
        low_streak_frames: 4,
        ema_alpha: 0.3,
        downshift_below: 2.15,
        deep_below: 1.75,
        snap_back_at: 2.6,
        mid_width: 7,
        deep_width: 4,
    };

    /// Select the downshift profile for an explicit drafter `block_size`.
    #[must_use]
    #[allow(dead_code)]
    pub(super) const fn for_block_size(block_size: usize) -> Self {
        if block_size <= 8 {
            Self::BLOCK8
        } else if block_size == 16 {
            Self::BLOCK16
        } else {
            Self::DEFAULT
        }
    }

    #[must_use]
    pub(super) const fn for_max_proposed(max_proposed: usize) -> Self {
        if max_proposed <= 7 {
            Self::BLOCK8
        } else if max_proposed >= 15 {
            Self::BLOCK16
        } else {
            Self::DEFAULT
        }
    }
}

impl Default for GammaDownshiftConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Width tier selected by [`GammaDownshift`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum GammaTier {
    /// The configured (proposed) width.
    #[default]
    Full,
    /// [`GammaDownshiftConfig::mid_width`] drafts.
    Mid,
    /// [`GammaDownshiftConfig::deep_width`] drafts.
    Deep,
}

/// Per-sequence downshift state machine. See the module documentation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct GammaDownshift {
    tier: GammaTier,
    frames: u32,
    low_streak: u32,
    ema_accept: Option<f32>,
}

impl GammaDownshift {
    /// A fresh controller at full width with no history.
    pub(super) const fn new() -> Self {
        Self {
            tier: GammaTier::Full,
            frames: 0,
            low_streak: 0,
            ema_accept: None,
        }
    }

    /// Current width tier.
    pub(super) const fn tier(&self) -> GammaTier {
        self.tier
    }

    /// EMA of accepted drafts per settled frame (`None` before the first frame).
    pub(super) const fn ema_accept(&self) -> Option<f32> {
        self.ema_accept
    }

    /// Draft width to verify out of a `proposed`-wide frame.
    ///
    /// Never exceeds `proposed`, and never narrows a frame that is already at
    /// or below [`GammaDownshiftConfig::mid_width`].
    #[must_use]
    pub(super) fn width(&self, cfg: &GammaDownshiftConfig, proposed: usize) -> usize {
        if proposed <= cfg.mid_width {
            return proposed;
        }
        match self.tier {
            GammaTier::Full => proposed,
            GammaTier::Mid => cfg.mid_width,
            GammaTier::Deep => cfg.deep_width.min(cfg.mid_width),
        }
    }

    /// Fold one settled frame (`accepted` of `drafted` drafts) into the state.
    pub(super) fn observe(&mut self, cfg: &GammaDownshiftConfig, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let accepted = accepted.min(drafted);
        self.frames = self.frames.saturating_add(1);
        let sample = accepted as f32;
        let ema = self
            .ema_accept
            .map_or(sample, |prev| prev + cfg.ema_alpha * (sample - prev));
        self.ema_accept = Some(ema);

        let full_hit = accepted == drafted;
        if full_hit || ema >= cfg.snap_back_at {
            self.tier = GammaTier::Full;
            self.low_streak = 0;
            return;
        }
        self.low_streak = if ema < cfg.downshift_below {
            self.low_streak.saturating_add(1)
        } else {
            0
        };
        self.tier = match self.tier {
            GammaTier::Full
                if self.frames >= cfg.warmup_frames && self.low_streak >= cfg.low_streak_frames =>
            {
                if ema < cfg.deep_below {
                    GammaTier::Deep
                } else {
                    GammaTier::Mid
                }
            }
            GammaTier::Mid if ema < cfg.deep_below => GammaTier::Deep,
            GammaTier::Deep if ema >= cfg.downshift_below => GammaTier::Mid,
            tier => tier,
        };
    }
}

/// Parse [`DOWNSHIFT_ENV`]: `None` when the value is malformed.
#[must_use]
pub(super) fn parse_enabled(raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim) {
        None | Some("1") => Some(true),
        Some("0") => Some(false),
        Some(_) => None,
    }
}

/// Inputs that independently disqualify the downshift for the whole process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ProcessGates {
    /// `ATLAS_DETERMINISTIC_BATCH=1`: keep one verify width for reproducibility.
    pub deterministic_batch: bool,
    /// Legacy model-side `ATLAS_DFLASH_ADAPTIVE_GAMMA=1` already shrinks blocks.
    pub legacy_adaptive_gamma: bool,
    /// `ATLAS_DFLASH_ACCEPT_FALLBACK=1` owns low-acceptance handling.
    pub accept_fallback: bool,
    /// `ATLAS_DFLASH_K16_ACCEPTANCE_FIXTURE=1` requires exact 16-row frames.
    pub k16_fixture: bool,
}

impl ProcessGates {
    fn from_env() -> Self {
        let is_one = |name: &str| std::env::var(name).ok().as_deref().map(str::trim) == Some("1");
        Self {
            deterministic_batch:
                spark_model::layers::deterministic_batch::deterministic_batch_enabled(),
            legacy_adaptive_gamma: is_one("ATLAS_DFLASH_ADAPTIVE_GAMMA"),
            accept_fallback: is_one("ATLAS_DFLASH_ACCEPT_FALLBACK"),
            k16_fixture: is_one("ATLAS_DFLASH_K16_ACCEPTANCE_FIXTURE"),
        }
    }

    const fn any(self) -> bool {
        self.deterministic_batch
            || self.legacy_adaptive_gamma
            || self.accept_fallback
            || self.k16_fixture
    }
}

/// Resolve the process-wide enable decision from the selector and gates.
#[must_use]
pub(super) fn resolve_enabled(raw: Option<&str>, gates: ProcessGates) -> bool {
    let selected = parse_enabled(raw).unwrap_or_else(|| {
        tracing::warn!(
            value = raw.unwrap_or_default(),
            "{DOWNSHIFT_ENV} must be 0 or 1; keeping the default (enabled)"
        );
        true
    });
    selected && !gates.any()
}

/// Whether the downshift is enabled for this process (parsed once).
pub(super) fn enabled() -> bool {
    let read_live = || {
        let raw = std::env::var(DOWNSHIFT_ENV).ok();
        let enabled = resolve_enabled(raw.as_deref(), ProcessGates::from_env());
        tracing::info!(enabled, selector = DOWNSHIFT_ENV, "DFLASH_GAMMA_DOWNSHIFT");
        enabled
    };
    #[cfg(not(test))]
    {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(read_live)
    }
    #[cfg(test)]
    {
        read_live()
    }
}

/// Per-frame route facts that decide whether a frame may be narrowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FrameRoute {
    pub proposer_is_dflash: bool,
    pub live_seqs: usize,
    pub is_ep: bool,
    pub has_tree_payload: bool,
    pub has_sampled_proposal: bool,
}

impl FrameRoute {
    /// Single-sequence flat greedy DFlash frame on one rank.
    #[must_use]
    pub(super) const fn eligible(self) -> bool {
        self.proposer_is_dflash
            && self.live_seqs <= 1
            && !self.is_ep
            && !self.has_tree_payload
            && !self.has_sampled_proposal
    }
}

#[derive(Debug)]
struct Entry {
    controller: GammaDownshift,
    max_proposed: usize,
    last_used: u64,
}

/// Process-wide per-sequence controller table keyed by
/// `ActiveSeq::depth_controller_key`.
#[derive(Debug, Default)]
struct Store {
    tick: u64,
    per_seq: HashMap<u64, Entry>,
}

impl Store {
    fn touch_or_insert(
        &mut self,
        seq_key: u64,
        proposed_hint: usize,
    ) -> (&mut GammaDownshift, usize) {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if !self.per_seq.contains_key(&seq_key)
            && self.per_seq.len() >= MAX_TRACKED_SEQS
            && let Some(oldest) = self
                .per_seq
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(&key, _)| key)
        {
            self.per_seq.remove(&oldest);
        }
        let entry = self.per_seq.entry(seq_key).or_insert(Entry {
            controller: GammaDownshift::new(),
            max_proposed: proposed_hint,
            last_used: tick,
        });
        entry.max_proposed = entry.max_proposed.max(proposed_hint);
        entry.last_used = tick;
        (&mut entry.controller, entry.max_proposed)
    }
}

static STORE: OnceLock<Mutex<Store>> = OnceLock::new();

fn store() -> &'static Mutex<Store> {
    STORE.get_or_init(|| Mutex::new(Store::default()))
}

/// Optional minimum draft-width floor (`ATLAS_DFLASH2_ADAPTIVE_GAMMA_MIN_WIDTH`)
/// preventing dense models from downshifting into sub-`K=8` tiers that save
/// zero weight bandwidth while discarding accepted drafts.
fn min_width_floor() -> usize {
    #[cfg(not(test))]
    {
        static FLOOR: OnceLock<usize> = OnceLock::new();
        *FLOOR.get_or_init(|| {
            std::env::var("ATLAS_DFLASH2_ADAPTIVE_GAMMA_MIN_WIDTH")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0)
        })
    }
    #[cfg(test)]
    {
        0
    }
}

/// Verify width for `seq_key`'s next frame of `proposed` drafts.
///
/// Returns `proposed` unchanged when the downshift is disabled, the route is
/// ineligible, or the sequence's controller is at full width.
#[must_use]
pub(super) fn frame_width(seq_key: u64, proposed: usize, route: FrameRoute) -> usize {
    if !route.eligible() || !enabled() {
        return proposed;
    }
    let mut guard = store().lock();
    let (controller, max_proposed) = guard.touch_or_insert(seq_key, proposed);
    let mut cfg = GammaDownshiftConfig::for_max_proposed(max_proposed);
    let floor = min_width_floor();
    if floor > 0 {
        cfg.mid_width = cfg.mid_width.max(floor);
        cfg.deep_width = cfg.deep_width.max(floor);
    }
    if proposed <= cfg.mid_width {
        return proposed;
    }
    let width = controller.width(&cfg, proposed);
    width.clamp(1, proposed)
}

/// Fold one settled DFlash frame into `seq_key`'s controller.
pub(super) fn record_settled(seq_key: u64, drafted: usize, accepted: usize) {
    if drafted == 0 || !enabled() {
        return;
    }
    let mut guard = store().lock();
    let (controller, max_proposed) = guard.touch_or_insert(seq_key, drafted);
    let cfg = GammaDownshiftConfig::for_max_proposed(max_proposed);
    let before = controller.tier();
    controller.observe(&cfg, drafted, accepted);
    let after = controller.tier();
    if before != after {
        tracing::debug!(
            seq_key,
            ?before,
            ?after,
            ema_accept = controller.ema_accept().unwrap_or_default(),
            drafted,
            accepted,
            "DFLASH_GAMMA_DOWNSHIFT tier change"
        );
    }
}

/// Drop a retired sequence's controller when its slot is freed.
pub(super) fn retire_seq(seq_key: u64) {
    if let Some(mutex) = STORE.get() {
        mutex.lock().per_seq.remove(&seq_key);
    }
}

#[cfg(test)]
#[path = "dflash_gamma_downshift_tests.rs"]
mod dflash_gamma_downshift_tests;

#[cfg(test)]
mod block16_downshift_tests {
    use super::*;

    #[test]
    fn block16_ladder_transitions_15_to_7_to_4_and_snaps_back() {
        let cfg = GammaDownshiftConfig::for_block_size(16);
        assert_eq!(cfg, GammaDownshiftConfig::BLOCK16);
        assert_eq!(
            GammaDownshiftConfig::for_block_size(8),
            GammaDownshiftConfig::BLOCK8
        );

        let mut ctl = GammaDownshift::new();
        assert_eq!(ctl.width(&cfg, 15), 15);
        // 4 warmup frames accepting 2/15 -> EMA = 2.0 (in [1.75, 2.15)) -> Mid (7).
        for _ in 0..4 {
            assert_eq!(ctl.width(&cfg, 15), 15);
            ctl.observe(&cfg, 15, 2);
        }
        assert_eq!(ctl.tier(), GammaTier::Mid);
        assert_eq!(ctl.width(&cfg, 15), 7);

        // Sustained 1/7 accepts pull EMA below 1.75 -> Deep (4).
        for _ in 0..4 {
            ctl.observe(&cfg, 7, 1);
        }
        assert_eq!(ctl.tier(), GammaTier::Deep);
        assert_eq!(ctl.width(&cfg, 15), 4);

        // Full hit (4/4) snaps back to Full (15) immediately.
        ctl.observe(&cfg, 4, 4);
        assert_eq!(ctl.tier(), GammaTier::Full);
        assert_eq!(ctl.width(&cfg, 15), 15);
    }
}
