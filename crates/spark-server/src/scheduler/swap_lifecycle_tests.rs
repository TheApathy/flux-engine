// SPDX-License-Identifier: AGPL-3.0-only

//! Pure, GPU-free swap metadata round-trip tests.
use super::*;
use spark_model::traits::SequenceState;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;
fn seq_state() -> SequenceState {
    SequenceState {
        tokens: vec![3, 5, 8],
        block_table: vec![13, 21],
        seq_len: 3,
        qwen4_qsa_required: false,
        layer_states: Vec::new(),
        rotary_positions: spark_model::traits::RotaryPositions::identity(),
        proposer_state: None,
        proposer_state_alt: None,
        slot_idx: 0,
        marconi_skip_to: 0,
        session_hash: 0,
        cache_salt: 0,
        vision_cache_salt_applied: false,
        collect_prompt_logprobs: false,
        collect_prompt_top_logprobs: 0,
        prompt_logprobs: Vec::new(),
        verify_frame: None,
        chunked_prefill_meta: None,
        qwen4_prefill_lineage: spark_model::traits::Qwen4PrefillLineage::Unset,
        cached_prefix_tokens: 0,
        kv_valid_tokens: 0,
        prompt_len: 3,
        disk_block_ids: Vec::new(),
        mtp_lastk_host_buf: Vec::new(),
        mtp_lastk_host_filled: 0,
        mtp_lastk_end_abs: 0,
        disk_last_offloaded_per_layer: Vec::new(),
    }
}
fn restored_seq_state() -> SequenceState {
    let mut seq = seq_state();
    seq.tokens.clear();
    seq.block_table.clear();
    seq.seq_len = 0;
    seq
}
pub(super) type Fixture = (
    ActiveSeq,
    Arc<AtomicBool>,
    tokio::sync::mpsc::Receiver<StreamEvent>,
);
pub(super) fn active_seq(committed_probe: bool) -> Fixture {
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    let now = Instant::now();
    let output_tokens = vec![34; 64];
    let mut adaptive = crate::adaptive_sampler::AdaptiveSamplingState::new(0.9);
    adaptive.update_zone(false, false, true);
    for _ in 0..9 {
        adaptive.observe_entropy(&[8.0, -8.0]);
    }
    adaptive.update_lz_ratio(&output_tokens);
    let mut difficulty_probe = crate::scheduler::thinking_efficiency::DifficultyProbe::default();
    for _ in 0..if committed_probe { 48 } else { 47 } {
        difficulty_probe.observe(0.75);
    }
    let thinking_budget = Some(if committed_probe {
        difficulty_probe.commit(512).expect("probe must commit")
    } else {
        512
    });
    let mut ssm_rollback_ring = SsmDecodeRing::new(2);
    assert_eq!(ssm_rollback_ring.record(32), Some(0));

    (
        ActiveSeq {
            stop_cause: None,
            defer_emit: Default::default(),
            seq: seq_state(),
            session_hash: 55,
            prompt_prefix_hash: 55,
            prefix_hash: 55,
            record_state: super::continuation::RecordState::Live,
            reset_proof: None,
            last_token: 34,
            output_tokens,
            max_output_tokens: 1000,
            remaining: 811,
            min_tokens: 7,
            eos_tokens: vec![99],
            ignore_eos: true,
            finished: true,
            sink: ResponseSink::Streaming(tx),
            intervention_ledger: None,
            cancel_flag: Some(Arc::clone(&cancel)),
            temperature: 0.9,
            top_k: 17,
            top_p: 0.91,
            top_n_sigma: 0.2,
            min_p: 0.03,
            repetition_penalty: 0.87,
            repetition_penalty_window: 19,
            presence_penalty: 0.4,
            frequency_penalty: 0.6,
            lz_penalty: 0.42,
            dry_multiplier: 0.9,
            dry_base: 1.6,
            dry_allowed_length: 4,
            dry_sequence_breakers: vec![89],
            logit_bias: vec![(144, -0.5)],
            inside_thinking: false,
            enable_thinking: true,
            thinking_budget,
            spontaneous_think_budget: 511,
            thinking_tokens: 37,
            force_end_thinking: true,
            consecutive_confident: 6,
            in_code_fence: true,
            think_end_token: Some(233),
            think_start_token: Some(234),
            think_ended: true,
            think_just_ended: true,
            think_skip_count: 3,
            post_think_gate_steps: 4,
            tool_call_end_token: Some(377),
            require_tool_call: false,
            tool_call_start_token: Some(378),
            tool_call_opened: true,
            inside_tool_body: true,
            suppress_tool_call: true,
            disable_mtp: true,
            content_started: true,
            content_tokens: 61,
            prose_tokens_since_last_tool: 19,
            think_watchdog_fires: 2,
            rollback_count: 1,
            ssm_rollback_ring,
            grammar_state: None,
            pending_drafts: vec![610, 987],
            draft_origin: DraftOrigin::default(),
            last_verify_accepted: 0,
            self_context: Default::default(),
            pending_tree_payload: Some(spark_model::layers::DDTreePayload {
                tree_token_ids: vec![610, 987],
                parent_indices: vec![-1, 0],
            }),
            pending_dflash_sampled_proposal: None,
            last_token_time: now - Duration::from_secs(9),
            request_start: now - Duration::from_secs(30),
            decode_start: now - Duration::from_secs(20),
            seed: Some(1597),
            top_logprobs: Some(3),
            logprobs_data: Vec::new(),
            timeout_at: Some(now + Duration::from_secs(30)),
            decode_timeout_at: Some(now + Duration::from_secs(30)),
            stall_mark: StallMark::default(),
            adaptive,
            cached_prompt_tokens: 11,
            difficulty_probe,
            think_nudge: None,
            budget_nudge: None,
            channel_close: crate::scheduler::think_budget_nudge::ChannelCloseState {
                policy: crate::scheduler::think_budget_nudge::ChannelClosePolicy::ToolOpen,
                post_close_guard:
                    crate::scheduler::think_budget_nudge::PostCloseHeaderGuard::AfterTo,
            },
        },
        cancel,
        rx,
    )
}
pub(super) fn round_trip(active: ActiveSeq, resumed_at: Instant) -> ActiveSeq {
    let tokens = active.seq.tokens.clone();
    let seq_len = active.seq.seq_len;
    let num_blocks = active.seq.block_table.len();
    let swapped = pack_swapped_seq(active, tokens, seq_len, num_blocks, 41);
    assert_eq!(swapped.num_blocks, 2);
    assert_eq!(swapped.swap_id, 41);
    restore_swapped_seq(restored_seq_state(), swapped, 3, resumed_at)
}
#[test]
fn round_trip_preserves_live_policy_and_resets_gpu_transients() {
    let (active, external_cancel, mut rx) = active_seq(false);
    let request_start = active.request_start;
    let decode_start = active.decode_start;
    let timeout_at = active.timeout_at;
    let adaptive_temperature = active.adaptive.effective_temperature();
    let difficulty_mean = active.difficulty_probe.mean_confidence();
    let resumed_at = Instant::now() + Duration::from_secs(2);
    let mut resumed = round_trip(active, resumed_at);
    assert_eq!(resumed.seq.tokens, vec![3, 5, 8]);
    assert_eq!(resumed.seq.seq_len, 3);
    assert_eq!(resumed.output_tokens, vec![34; 64]);
    assert_eq!(resumed.seed, Some(1597));
    assert_eq!(resumed.max_output_tokens, 1000);
    assert_eq!(resumed.remaining, 811);
    assert_eq!(resumed.min_tokens, 7);
    assert_eq!(resumed.eos_tokens, vec![99]);
    assert!(resumed.ignore_eos);
    assert_eq!(resumed.temperature.to_bits(), 0.9_f32.to_bits());
    assert_eq!(resumed.top_k, 17);
    assert_eq!(resumed.top_p.to_bits(), 0.91_f32.to_bits());
    assert_eq!(resumed.thinking_budget, Some(512));
    assert_eq!(resumed.spontaneous_think_budget, 511);
    assert_eq!(resumed.thinking_tokens, 37);
    assert!(resumed.force_end_thinking);
    assert_eq!(
        resumed.channel_close.policy,
        crate::scheduler::think_budget_nudge::ChannelClosePolicy::ToolOpen
    );
    assert_eq!(
        resumed.channel_close.post_close_guard,
        crate::scheduler::think_budget_nudge::PostCloseHeaderGuard::AfterTo
    );
    assert_eq!(resumed.repetition_penalty_window, 19);
    assert_eq!(resumed.lz_penalty.to_bits(), 0.42_f32.to_bits());
    assert!(resumed.content_started);
    assert_eq!(resumed.content_tokens, 61);
    assert_eq!(resumed.prose_tokens_since_last_tool, 19);
    assert_eq!(resumed.think_watchdog_fires, 2);
    assert_eq!(resumed.rollback_count, 1);
    assert!(resumed.inside_tool_body);
    assert_eq!(
        resumed.adaptive.effective_temperature().to_bits(),
        adaptive_temperature.to_bits()
    );
    assert_eq!(resumed.difficulty_probe.mean_confidence(), difficulty_mean);
    assert!(!resumed.difficulty_probe.ready());
    resumed.difficulty_probe.observe(0.75);
    assert!(resumed.difficulty_probe.ready());
    assert!(resumed.difficulty_probe.commit(512).is_some());
    assert_eq!(resumed.difficulty_probe.commit(512), None);
    assert!(!resumed.finished);
    assert!(resumed.grammar_state.is_none());
    assert!(resumed.pending_drafts.is_empty());
    assert!(resumed.pending_tree_payload.is_none());
    assert!(resumed.pending_dflash_sampled_proposal.is_none());
    assert!(resumed.ssm_rollback_ring.is_enabled());
    assert_eq!(resumed.ssm_rollback_ring.len(), 0);
    assert_eq!(resumed.ssm_rollback_ring.record(65), Some(0));
    assert_eq!(resumed.ssm_rollback_ring.record(66), Some(1));
    assert_eq!(resumed.ssm_rollback_ring.record(67), Some(2));
    assert_eq!(resumed.ssm_rollback_ring.len(), 3);
    assert_eq!(resumed.last_token_time, resumed_at);
    assert_eq!(resumed.request_start, request_start);
    assert_eq!(resumed.decode_start, decode_start);
    assert_eq!(resumed.timeout_at, timeout_at);

    let restored_cancel = resumed
        .cancel_flag
        .as_ref()
        .expect("cancel flag must survive");
    assert!(Arc::ptr_eq(restored_cancel, &external_cancel));
    let ResponseSink::Streaming(tx) = &resumed.sink else {
        panic!("sink kind changed")
    };
    tx.try_send(StreamEvent::Error("sink-sentinel".into()))
        .unwrap();
    assert!(matches!(rx.try_recv(), Ok(StreamEvent::Error(msg)) if msg == "sink-sentinel"));
    external_cancel.store(true, Ordering::Release);
    let output_before_cancel = resumed.output_tokens.clone();
    let remaining_before_cancel = resumed.remaining;
    crate::scheduler::emit_step::emit_token(&mut resumed, 42, None);
    assert!(resumed.finished);
    assert_eq!(resumed.output_tokens, output_before_cancel);
    assert_eq!(resumed.remaining, remaining_before_cancel);
}

#[test]
fn effective_seed_tracks_output_position_without_mutating_request_base() {
    let (mut active, _cancel, _rx) = active_seq(false);
    let request_seed = active
        .seed
        .expect("fixture must carry an effective request seed");

    assert_eq!(
        active.sampling_params(active.temperature).seed,
        Some(request_seed.wrapping_add(64))
    );
    assert_eq!(active.seed, Some(request_seed));

    active.output_tokens.push(55);
    assert_eq!(
        active.sampling_params(active.temperature).seed,
        Some(request_seed.wrapping_add(65))
    );
    assert_eq!(active.seed, Some(request_seed));
}

#[test]
fn round_trip_keeps_committed_difficulty_probe_closed_with_evidence() {
    let (active, _cancel, _rx) = active_seq(true);
    let mean_before = active
        .difficulty_probe
        .mean_confidence()
        .expect("fixture evidence");
    let committed_budget = active.thinking_budget;

    let mut resumed = round_trip(active, Instant::now());
    assert_eq!(
        resumed
            .difficulty_probe
            .mean_confidence()
            .expect("round-trip must retain committed probe evidence")
            .to_bits(),
        mean_before.to_bits()
    );
    assert!(!resumed.difficulty_probe.ready());
    assert_eq!(resumed.difficulty_probe.commit(512), None);
    assert_eq!(resumed.thinking_budget, committed_budget);
}

/// Slot bookkeeping of `swap_out_sequence` (C1 / M5), with the recording
/// mock model and a throw-away spill directory.
mod swap_out_slots {
    use super::*;
    use crate::scheduler::test_fixtures::{active_seq, model};

    fn spill() -> (tempfile::TempDir, KvSpillManager) {
        let dir = tempfile::tempdir().expect("spill tempdir");
        let mgr = KvSpillManager::new(dir.path().join("swap"), 1 << 20).expect("spill manager");
        (dir, mgr)
    }

    fn slots(active: &[ActiveSeq]) -> Vec<usize> {
        active.iter().map(|a| a.seq.slot_idx).collect()
    }

    /// The survivor moved into the victim's vector index is compacted into
    /// the VICTIM's slot, never into the index (which a chunked prefill
    /// outside `active` may own).
    #[test]
    fn swap_out_compacts_the_survivor_into_the_victim_slot() {
        let m = model::recording();
        let (_dir, mut spill) = spill();
        let mut active = vec![
            active_seq(ResponseSink::Blocking(None), 0),
            active_seq(ResponseSink::Blocking(None), 3),
            active_seq(ResponseSink::Blocking(None), 4),
        ];

        let swapped = swap_out_sequence(&m, &mut active, 1, &mut spill).expect("swap out");

        assert_eq!(swapped.num_blocks, 0);
        assert_eq!(*m.compacts.lock().unwrap(), vec![(4, 3)]);
        assert_eq!(slots(&active), vec![0, 3]);
        assert_eq!(
            *m.frees.lock().unwrap(),
            vec![3],
            "the victim releases its slot BEFORE the survivor claims it (claim-first)"
        );
    }

    /// Claim-first: a victim slot the pool will not hand over is refused
    /// (`Ok(false)`); the survivor stays put and the victim is still saved,
    /// freed and returned as swapped.
    #[test]
    fn swap_out_leaves_the_survivor_in_place_when_the_pool_refuses_the_victim_slot() {
        let m = model::recording();
        m.held_slots.lock().unwrap().push(3);
        let (_dir, mut spill) = spill();
        let mut active = vec![
            active_seq(ResponseSink::Blocking(None), 0),
            active_seq(ResponseSink::Blocking(None), 3),
            active_seq(ResponseSink::Blocking(None), 4),
        ];

        let swapped = swap_out_sequence(&m, &mut active, 1, &mut spill).expect("swap out");

        assert_eq!(swapped.swap_id, 0);
        assert_eq!(*m.compacts.lock().unwrap(), vec![(4, 3)], "attempted");
        assert_eq!(slots(&active), vec![0, 4], "refused: survivor untouched");
        assert_eq!(*m.frees.lock().unwrap(), vec![3]);
    }

    /// M5: a compaction failure must not lose the victim. It has already
    /// left `active`, so it is freed in its own slot and still returned to
    /// the caller as a swapped sequence; the survivor keeps its slot.
    #[test]
    fn swap_out_keeps_the_victim_when_compaction_fails() {
        let m = model::recording();
        m.fail_compact.store(true, Ordering::SeqCst);
        let (_dir, mut spill) = spill();
        let mut active = vec![
            active_seq(ResponseSink::Blocking(None), 0),
            active_seq(ResponseSink::Blocking(None), 3),
            active_seq(ResponseSink::Blocking(None), 4),
        ];

        let swapped = swap_out_sequence(&m, &mut active, 1, &mut spill)
            .expect("a failed compaction must not abort the swap-out");

        assert_eq!(swapped.swap_id, 0);
        assert_eq!(*m.compacts.lock().unwrap(), vec![(4, 3)], "attempted");
        assert_eq!(slots(&active), vec![0, 4], "survivor untouched");
        assert_eq!(
            *m.frees.lock().unwrap(),
            vec![3],
            "the victim released its real slot before the failed attempt"
        );
    }

    /// A survivor already below the victim's slot is left where it is.
    #[test]
    fn swap_out_skips_compaction_when_the_survivor_sits_lower() {
        let m = model::recording();
        let (_dir, mut spill) = spill();
        let mut active = vec![
            active_seq(ResponseSink::Blocking(None), 0),
            active_seq(ResponseSink::Blocking(None), 4),
            active_seq(ResponseSink::Blocking(None), 2),
        ];

        swap_out_sequence(&m, &mut active, 1, &mut spill).expect("swap out");

        assert!(m.compacts.lock().unwrap().is_empty());
        assert_eq!(slots(&active), vec![0, 2]);
        assert_eq!(*m.frees.lock().unwrap(), vec![4]);
    }

    #[test]
    fn swap_out_and_resume_with_wht_int4_compresses_bf16_kv_3_88x_and_restores_cleanly() {
        use spark_runtime::wht_int4::SwapKvQuant;

        fn f32_to_bf16_le(v: f32) -> [u8; 2] {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7FFF + lsb) >> 16;
            (rounded as u16).to_le_bytes()
        }
        fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
            f32::from_bits((u32::from(lo) | (u32::from(hi) << 8)) << 16)
        }

        let head_dim = 256usize;
        let vecs_per_block = 32usize; // e.g. block_size=8 * nkv=4 * (K+V=2)/2 -> 32 vecs = 16,384 B/block
        let num_blocks = 2usize;
        let mut blocks = Vec::with_capacity(num_blocks);
        for blk in 0..num_blocks {
            let mut raw = Vec::with_capacity(vecs_per_block * head_dim * 2);
            for v in 0..vecs_per_block {
                for i in 0..head_dim {
                    let val = if i == 7 {
                        20.0
                    } else if i == 135 {
                        -18.5
                    } else {
                        (((blk * 977 + v * 41 + i * 13) as f32) * 0.037).sin()
                    };
                    raw.extend_from_slice(&f32_to_bf16_le(val));
                }
            }
            blocks.push(raw);
        }
        let ssm_tail: Vec<u8> = (0..128u8).map(|b| b.wrapping_mul(37)).collect();

        // 1. Uncompressed swap (`SwapKvQuant::None`)
        let m_none = model::recording();
        *m_none.swap_kv_fixture.lock().unwrap() =
            Some((head_dim, blocks.clone(), ssm_tail.clone()));
        let dir_none = tempfile::tempdir().expect("tempdir none");
        let mut spill_none =
            KvSpillManager::with_kv_quant(dir_none.path().join("swap"), 1 << 20, SwapKvQuant::None)
                .expect("spill none");
        let mut a_none = active_seq(ResponseSink::Blocking(None), 0);
        a_none.seq.tokens = vec![3, 5, 8];
        a_none.seq.seq_len = 3;
        a_none.seq.block_table = vec![0, 1];
        let mut active_none = vec![a_none];
        let swapped_none =
            swap_out_sequence(&m_none, &mut active_none, 0, &mut spill_none).expect("swap none");
        let bytes_none = spill_none.used_bytes();
        assert_eq!(
            bytes_none as usize,
            num_blocks * vecs_per_block * head_dim * 2 + ssm_tail.len()
        );
        let _resumed_none = resume_swapped_seq(None, None, &m_none, swapped_none, &mut spill_none)
            .expect("resume none");

        // 2. WHT-INT4 swap (`SwapKvQuant::WhtInt4`): 132 B/vec vs 512 B/vec = 3.88x KV compression!
        let m_wht = model::recording();
        *m_wht.swap_kv_fixture.lock().unwrap() = Some((head_dim, blocks.clone(), ssm_tail.clone()));
        let dir_wht = tempfile::tempdir().expect("tempdir wht");
        let mut spill_wht = KvSpillManager::with_kv_quant(
            dir_wht.path().join("swap"),
            1 << 20,
            SwapKvQuant::WhtInt4,
        )
        .expect("spill wht");
        let mut a_wht = active_seq(ResponseSink::Blocking(None), 0);
        a_wht.seq.tokens = vec![3, 5, 8];
        a_wht.seq.seq_len = 3;
        a_wht.seq.block_table = vec![0, 1];
        let mut active_wht = vec![a_wht];
        let swapped_wht =
            swap_out_sequence(&m_wht, &mut active_wht, 0, &mut spill_wht).expect("swap wht");
        let bytes_wht = spill_wht.used_bytes();
        let expected_wht_kv = num_blocks * vecs_per_block * 132;
        assert_eq!(bytes_wht as usize, 8 + expected_wht_kv + ssm_tail.len());
        let kv_ratio =
            (num_blocks * vecs_per_block * head_dim * 2) as f64 / (expected_wht_kv as f64);
        assert!(kv_ratio > 3.87 && kv_ratio < 3.89, "kv_ratio={kv_ratio}");

        let resumed_wht = resume_swapped_seq(None, None, &m_wht, swapped_wht, &mut spill_wht)
            .expect("resume wht");
        assert_eq!(resumed_wht.seq.block_table, vec![0, 1]);
        assert_eq!(spill_wht.used_bytes(), 0);

        let (restored_blocks, restored_tail) = m_wht
            .swap_kv_restored
            .lock()
            .unwrap()
            .take()
            .expect("restored payload");
        assert_eq!(
            restored_tail, ssm_tail,
            "SSM tail must survive byte-for-byte"
        );
        for (orig_blk, rest_blk) in blocks.iter().zip(restored_blocks.iter()) {
            let orig_f: Vec<f32> = orig_blk
                .chunks_exact(2)
                .map(|c| bf16_le_to_f32(c[0], c[1]))
                .collect();
            let rest_f: Vec<f32> = rest_blk
                .chunks_exact(2)
                .map(|c| bf16_le_to_f32(c[0], c[1]))
                .collect();
            let dot: f32 = orig_f.iter().zip(&rest_f).map(|(&a, &b)| a * b).sum();
            let na: f32 = orig_f.iter().map(|&a| a * a).sum::<f32>().sqrt();
            let nb: f32 = rest_f.iter().map(|&b| b * b).sum::<f32>().sqrt();
            let err: f32 = orig_f
                .iter()
                .zip(&rest_f)
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt();
            assert!(err / na < 0.11, "restored block rel_l2={}", err / na);
            assert!(
                dot / (na * nb) > 0.994,
                "restored block cos_sim={}",
                dot / (na * nb)
            );
        }
    }

    #[test]
    fn resume_swapped_seq_removes_spill_file_on_claim_error() {
        let m = model::recording();
        let (dir, mut spill) = spill();
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        let mut active = vec![active_seq(ResponseSink::Blocking(Some(tx)), 0)];
        let swapped = swap_out_sequence(&m, &mut active, 0, &mut spill).expect("swap out");
        let swap_path = dir
            .path()
            .join("swap")
            .join(format!("swap_{}.bin", swapped.swap_id));
        assert!(swap_path.exists(), "spill file must exist after swap_out");

        *m.alloc_error.lock().unwrap() = Some("injected claim failure".to_string());
        let err = resume_swapped_seq(None, None, &m, swapped, &mut spill)
            .err()
            .expect("claim failure must error");
        assert!(
            err.to_string().contains("injected claim failure"),
            "{err:#}"
        );
        assert!(
            !swap_path.exists(),
            "spill file must be deleted on resume_swapped_seq claim failure"
        );
        assert_eq!(spill.used_bytes(), 0);
        let client_err = match rx.try_recv().expect("client must receive swap-in error") {
            Ok(_) => panic!("expected Err"),
            Err(e) => e,
        };
        assert!(
            client_err.to_string().contains("Swap-in failed"),
            "{client_err:#}"
        );
    }
}
