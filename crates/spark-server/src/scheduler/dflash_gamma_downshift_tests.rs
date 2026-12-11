// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

const CFG: GammaDownshiftConfig = GammaDownshiftConfig::DEFAULT;
const GAMMA: usize = 15;

/// Drive a controller through `accepted` frames, verifying at the width the
/// controller selects each frame (the accepted count is clamped to it, as the
/// verifier cannot accept more drafts than it was given). Returns the width
/// used for every frame.
fn run(ctl: &mut GammaDownshift, accepted: impl IntoIterator<Item = usize>) -> Vec<usize> {
    accepted
        .into_iter()
        .map(|want| {
            let width = ctl.width(&CFG, GAMMA);
            ctl.observe(&CFG, width, want.min(width));
            width
        })
        .collect()
}

/// Deterministic xorshift so trajectory tests need no RNG dependency.
fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn fresh_controller_is_full_width() {
    let ctl = GammaDownshift::new();
    assert_eq!(ctl.tier(), GammaTier::Full);
    assert_eq!(ctl.ema_accept(), None);
    assert_eq!(ctl.width(&CFG, GAMMA), GAMMA);
}

#[test]
fn coding_and_math_trajectories_stay_at_full_gamma() {
    // accepted >= 3 on every frame (AL >= 4): never leaves full width.
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    for _ in 0..64 {
        let mut ctl = GammaDownshift::new();
        let frames: Vec<usize> = (0..400)
            .map(|_| 3 + (xorshift(&mut seed) % 13) as usize)
            .collect();
        let widths = run(&mut ctl, frames);
        assert!(widths.iter().all(|&w| w == GAMMA), "{widths:?}");
    }
}

#[test]
fn bursty_full_frame_hits_keep_full_gamma() {
    // A full 15-draft hit followed by long rejection runs (typical of code
    // with boilerplate bursts) keeps the average far above the snap-back bar.
    let mut ctl = GammaDownshift::new();
    let pattern = [15, 0, 0, 0, 15, 1, 0, 0, 15, 0, 1, 0];
    let widths = run(&mut ctl, pattern.iter().copied().cycle().take(600));
    assert!(widths.iter().all(|&w| w == GAMMA), "{widths:?}");
}

#[test]
fn warmup_holds_full_width_for_the_first_four_frames() {
    let mut ctl = GammaDownshift::new();
    let widths = run(&mut ctl, [0, 0, 0]);
    assert_eq!(widths, [GAMMA; 3]);
    assert_eq!(ctl.tier(), GammaTier::Full);
    // The fourth consecutive low frame is the earliest downshift.
    run(&mut ctl, [0]);
    assert_eq!(ctl.tier(), GammaTier::Deep);
    assert_eq!(ctl.width(&CFG, GAMMA), 5);
}

#[test]
fn persistent_single_accept_stream_downshifts_to_k6() {
    // AL ~= 2 (one accepted draft per frame): deep tier, gamma 5 / K = 6.
    let mut ctl = GammaDownshift::new();
    let widths = run(&mut ctl, std::iter::repeat_n(1, 200));
    assert_eq!(&widths[..4], &[GAMMA; 4]);
    assert!(widths[4..].iter().all(|&w| w == 5), "{widths:?}");
    assert!(ctl.ema_accept().unwrap() < CFG.deep_below);
}

#[test]
fn persistent_two_accept_stream_downshifts_to_k8() {
    // AL ~= 3 (two accepted drafts per frame): mid tier, gamma 7 / K = 8.
    let mut ctl = GammaDownshift::new();
    let widths = run(&mut ctl, std::iter::repeat_n(2, 200));
    assert_eq!(&widths[..4], &[GAMMA; 4]);
    assert!(widths[4..].iter().all(|&w| w == 7), "{widths:?}");
}

#[test]
fn mixed_low_stream_downshifts_and_stays_narrow() {
    // AL 1.65-2.0 filler: accepted in {0, 1} with an occasional 2.
    let mut ctl = GammaDownshift::new();
    let pattern = [1, 0, 1, 1, 0, 2, 1, 0];
    let widths = run(&mut ctl, pattern.iter().copied().cycle().take(400));
    let narrow = widths.iter().filter(|&&w| w < GAMMA).count();
    assert!(narrow >= 396, "only {narrow}/400 narrow frames");
    assert!(widths[4..].iter().all(|&w| w == 5 || w == 7));
}

#[test]
fn full_hit_at_reduced_width_snaps_back_instantly() {
    let mut ctl = GammaDownshift::new();
    run(&mut ctl, std::iter::repeat_n(0, 8));
    assert_eq!(ctl.tier(), GammaTier::Deep);
    // Accept all five drafts of the narrow frame: the very next frame is full.
    ctl.observe(&CFG, 5, 5);
    assert_eq!(ctl.tier(), GammaTier::Full);
    assert_eq!(ctl.width(&CFG, GAMMA), GAMMA);
    // The streak restarts, so three more low frames do not downshift again.
    run(&mut ctl, [0, 0, 0]);
    assert_eq!(ctl.tier(), GammaTier::Full);
    run(&mut ctl, [0]);
    assert_ne!(ctl.tier(), GammaTier::Full);
}

#[test]
fn rising_average_snaps_back_without_a_full_hit() {
    let mut ctl = GammaDownshift::new();
    run(&mut ctl, std::iter::repeat_n(2, 8));
    assert_eq!(ctl.tier(), GammaTier::Mid);
    // 6 of 7 accepted: never a full hit, but the EMA crosses 2.6 quickly.
    let mut frames = 0;
    while ctl.tier() != GammaTier::Full {
        ctl.observe(&CFG, 7, 6);
        frames += 1;
        assert!(frames <= 3, "snap-back took {frames} frames");
    }
    assert!(ctl.ema_accept().unwrap() >= CFG.snap_back_at);
}

#[test]
fn deep_tier_relaxes_to_mid_before_full() {
    let mut ctl = GammaDownshift::new();
    run(&mut ctl, std::iter::repeat_n(0, 8));
    assert_eq!(ctl.tier(), GammaTier::Deep);
    // Three of five accepted: average climbs through [2.15, 2.6) on the way up.
    let mut seen_mid = false;
    for _ in 0..10 {
        ctl.observe(&CFG, 5, 3);
        seen_mid |= ctl.tier() == GammaTier::Mid;
        if ctl.tier() == GammaTier::Full {
            break;
        }
    }
    assert!(seen_mid);
    assert_eq!(ctl.tier(), GammaTier::Full);
}

#[test]
fn topic_switch_from_code_to_filler_needs_a_sustained_low_streak() {
    let mut ctl = GammaDownshift::new();
    run(&mut ctl, std::iter::repeat_n(12, 20));
    let widths = run(&mut ctl, std::iter::repeat_n(0, 40));
    let first_narrow = widths.iter().position(|&w| w < GAMMA).unwrap();
    // The EMA needs several frames to fall below 2.15, then four more low
    // frames of hysteresis before the first narrow verify.
    assert!(first_narrow >= 8, "downshifted after {first_narrow} frames");
    assert!(widths[first_narrow..].iter().all(|&w| w < GAMMA));
}

#[test]
fn zero_draft_frames_are_ignored() {
    let mut ctl = GammaDownshift::new();
    for _ in 0..10 {
        ctl.observe(&CFG, 0, 0);
    }
    assert_eq!(ctl, GammaDownshift::new());
}

#[test]
fn narrow_proposals_are_never_narrowed_further() {
    let mut ctl = GammaDownshift::new();
    run(&mut ctl, std::iter::repeat_n(0, 8));
    assert_eq!(ctl.tier(), GammaTier::Deep);
    for proposed in 0..=CFG.mid_width {
        assert_eq!(ctl.width(&CFG, proposed), proposed);
    }
    assert_eq!(ctl.width(&CFG, 8), 5);
    assert_eq!(ctl.width(&CFG, GAMMA), 5);
}

#[test]
fn selector_parsing_defaults_on_and_fails_open_to_default() {
    assert_eq!(parse_enabled(None), Some(true));
    assert_eq!(parse_enabled(Some("1")), Some(true));
    assert_eq!(parse_enabled(Some(" 0 ")), Some(false));
    assert_eq!(parse_enabled(Some("yes")), None);
    let none = ProcessGates::default();
    assert!(resolve_enabled(None, none));
    assert!(resolve_enabled(Some("1"), none));
    assert!(!resolve_enabled(Some("0"), none));
    assert!(resolve_enabled(Some("bogus"), none));
}

#[test]
fn process_gates_disable_the_downshift() {
    let gates = [
        ProcessGates {
            deterministic_batch: true,
            ..ProcessGates::default()
        },
        ProcessGates {
            legacy_adaptive_gamma: true,
            ..ProcessGates::default()
        },
        ProcessGates {
            accept_fallback: true,
            ..ProcessGates::default()
        },
        ProcessGates {
            k16_fixture: true,
            ..ProcessGates::default()
        },
    ];
    for gate in gates {
        assert!(!resolve_enabled(None, gate), "{gate:?}");
        assert!(!resolve_enabled(Some("1"), gate), "{gate:?}");
    }
}

#[test]
fn only_single_sequence_flat_dflash_frames_are_eligible() {
    let base = FrameRoute {
        proposer_is_dflash: true,
        live_seqs: 1,
        is_ep: false,
        has_tree_payload: false,
        has_sampled_proposal: false,
    };
    assert!(base.eligible());
    for route in [
        FrameRoute {
            proposer_is_dflash: false,
            ..base
        },
        FrameRoute {
            live_seqs: 2,
            ..base
        },
        FrameRoute {
            is_ep: true,
            ..base
        },
        FrameRoute {
            has_tree_payload: true,
            ..base
        },
        FrameRoute {
            has_sampled_proposal: true,
            ..base
        },
    ] {
        assert!(!route.eligible(), "{route:?}");
    }
}

#[test]
fn store_evicts_least_recently_used_controller() {
    let mut store = Store::default();
    for key in 0..MAX_TRACKED_SEQS as u64 {
        store.touch_or_insert(key, GAMMA);
    }
    // Refresh key 0 so key 1 becomes the oldest.
    store.touch_or_insert(0, GAMMA).0.observe(&CFG, 15, 0);
    store.touch_or_insert(u64::MAX, GAMMA);
    assert_eq!(store.per_seq.len(), MAX_TRACKED_SEQS);
    assert!(store.per_seq.contains_key(&0));
    assert!(!store.per_seq.contains_key(&1));
    assert_eq!(store.per_seq[&0].controller.ema_accept(), Some(0.0));
}

#[test]
fn per_sequence_controllers_are_isolated_and_retired() {
    let route = FrameRoute {
        proposer_is_dflash: true,
        live_seqs: 1,
        is_ep: false,
        has_tree_payload: false,
        has_sampled_proposal: false,
    };
    if !enabled() {
        // A process-level gate (e.g. ATLAS_DETERMINISTIC_BATCH=1 in the test
        // environment) keeps every width unchanged.
        assert_eq!(frame_width(0xD0F7, GAMMA, route), GAMMA);
        return;
    }
    let low = 0xD0F7_0001;
    let high = 0xD0F7_0002;
    for _ in 0..8 {
        record_settled(low, GAMMA, 1);
        record_settled(high, GAMMA, 9);
    }
    assert_eq!(frame_width(low, GAMMA, route), 4);
    assert_eq!(frame_width(high, GAMMA, route), GAMMA);
    // Batched cohorts keep the configured width even for a downshifted seq.
    assert_eq!(
        frame_width(
            low,
            GAMMA,
            FrameRoute {
                live_seqs: 2,
                ..route
            }
        ),
        GAMMA
    );
    retire_seq(low);
    assert_eq!(frame_width(low, GAMMA, route), GAMMA);
    retire_seq(high);
}

#[test]
fn block8_gamma7_downshifts_to_r5_k5_and_snaps_back_on_full_hit() {
    let route = FrameRoute {
        proposer_is_dflash: true,
        live_seqs: 1,
        is_ep: false,
        has_tree_payload: false,
        has_sampled_proposal: false,
    };
    if !enabled() {
        return;
    }
    let seq = 0xB8_0007;
    for _ in 0..4 {
        assert_eq!(frame_width(seq, 7, route), 7);
        record_settled(seq, 7, 1);
    }
    assert_eq!(frame_width(seq, 7, route), 4);
    // Settled narrow frames keep max_proposed=7 and stay at 4 until a 4/4 hit.
    record_settled(seq, 4, 1);
    assert_eq!(frame_width(seq, 7, route), 4);
    record_settled(seq, 4, 4);
    assert_eq!(frame_width(seq, 7, route), 7);
    retire_seq(seq);
}
