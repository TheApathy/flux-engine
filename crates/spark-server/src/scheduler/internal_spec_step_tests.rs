// SPDX-License-Identifier: AGPL-3.0-only

use std::sync::atomic::Ordering;

use super::*;

#[path = "internal_spec_step_test_support.rs"]
mod fixture;
#[path = "internal_spec_model_test_support.rs"]
mod model_support;
use fixture::active;
use model_support::{BatchVerifyReply, LOGITS, TestModel, VOCAB, VerifyReply};

fn step_batch(model: &TestModel, active: &mut Vec<ActiveSeq>, cache: &mut Vec<bool>) {
    step_internal_spec_batch(
        model,
        active,
        cache,
        Some(120),
        Some(121),
        None,
        Some(122),
        Some(123),
        &[],
        false,
    );
}

fn active_batch(
    n: usize,
) -> (
    Vec<ActiveSeq>,
    Vec<tokio::sync::oneshot::Receiver<Result<crate::api::InferenceResponse>>>,
) {
    let mut seqs = Vec::with_capacity(n);
    let mut rxs = Vec::with_capacity(n);
    for slot in 0..n {
        let (mut one, rx) = active();
        one[0].seq.slot_idx = slot;
        seqs.push(one.remove(0));
        rxs.push(rx);
    }
    (seqs, rxs)
}

fn step(model: &TestModel, active: &mut Vec<ActiveSeq>, cache: &mut Vec<bool>) {
    step_internal_spec(
        model,
        active,
        cache,
        Some(120),
        Some(121),
        None,
        Some(122),
        Some(123),
        &[],
        false,
    );
}

#[test]
fn dispatches_verify_commits_matching_prefix_and_selects_following_row() {
    let model = TestModel::new(
        VerifyReply::Frame(vec![10, 11, 12], vec![10, 99, 12, 77]),
        99,
    );
    let (mut active, _rx) = active();
    let mut cache = vec![true];
    step(&model, &mut active, &mut cache);

    assert_eq!(model.verify_calls.load(Ordering::SeqCst), 1);
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 0);
    assert_eq!(*model.commits.lock().unwrap(), vec![1]);
    assert_eq!(active[0].seq.seq_len, 5, "input plus one draft committed");
    assert_eq!(active[0].output_tokens, vec![10, 99]);
    assert_eq!(
        model.argmax_ptr.load(Ordering::SeqCst),
        LOGITS.0 + (VOCAB * 2) as u64,
        "bonus must come from the row after the accepted prefix"
    );
}

#[test]
fn rejection_commits_zero_drafts_and_rolls_verify_frame_back_to_input() {
    let model = TestModel::new(VerifyReply::Frame(vec![10, 11], vec![42, 11, 12]), 42);
    let (mut active, _rx) = active();
    let before = active[0].seq.seq_len;
    let mut cache = vec![true];
    step(&model, &mut active, &mut cache);

    assert_eq!(*model.commits.lock().unwrap(), vec![0]);
    assert_eq!(active[0].seq.seq_len, before + 1);
    assert_eq!(active[0].output_tokens, vec![42]);
    assert_eq!(model.argmax_ptr.load(Ordering::SeqCst), LOGITS.0);
}

#[test]
fn near_max_seq_is_the_only_safe_plain_decode_fallback() {
    let model = TestModel::new(VerifyReply::NearEnd, 55);
    let (mut active, _rx) = active();
    let mut cache = vec![true];
    step(&model, &mut active, &mut cache);

    assert_eq!(model.verify_calls.load(Ordering::SeqCst), 1);
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 1);
    assert!(model.commits.lock().unwrap().is_empty());
    assert_eq!(active[0].output_tokens, vec![55]);
}

#[test]
fn verify_and_commit_errors_terminate_without_blind_replay() {
    for commit_error in [false, true] {
        let reply = if commit_error {
            VerifyReply::Frame(vec![10], vec![10, 11])
        } else {
            VerifyReply::Error
        };
        let model = TestModel::new(reply, 88);
        model.commit_error.store(commit_error, Ordering::SeqCst);
        let (mut active, mut rx) = active();
        let mut cache = vec![true];
        step(&model, &mut active, &mut cache);

        assert!(active.is_empty() && cache.is_empty());
        assert_eq!(model.decode_calls.load(Ordering::SeqCst), 0);
        assert_eq!(model.free_calls.load(Ordering::SeqCst), 1);
        assert!(rx.try_recv().expect("error response").is_err());
    }
}

#[test]
fn decode_logits_error_clears_cache_on_finish_to_keep_retire_invariant() {
    let model = TestModel::new(VerifyReply::Frame(vec![10], vec![10, 11]), 11);
    model.argmax_error.store(true, Ordering::SeqCst);
    let (mut active, mut rx) = active();
    let mut cache = vec![true];
    step(&model, &mut active, &mut cache);

    assert!(active.is_empty());
    assert!(
        cache.is_empty(),
        "cache_on_finish must stay aligned with active so retire_finished_sequences does not panic"
    );
    retire_finished_sequences(&model, &mut active, &mut cache);
    assert!(rx.try_recv().expect("error response").is_err());
}

#[test]
fn sampled_internal_requests_hold_on_serial_before_ngram_dispatch() {
    let model = TestModel::new(VerifyReply::NearEnd, 1);
    let (mut active, _rx) = active();
    assert!(internal_spec_eligible(&active[0], &model, false));
    active[0].think_ended = true;
    assert!(
        internal_spec_eligible(&active[0], &model, false),
        "post-thinking / non-thinking greedy requests must admit internal DSpark"
    );
    active[0].think_ended = false;
    active[0].temperature = 1.0;
    assert!(!internal_spec_eligible(&active[0], &model, false));

    const SOURCE: &str = include_str!("mod.rs");
    let internal = SOURCE
        .find("if use_internal_spec")
        .expect("internal dispatch");
    let ngram = SOURCE
        .find("else if use_ngram_speculative")
        .expect("ngram dispatch");
    assert!(
        internal < ngram,
        "internal model dispatch must precede external paths"
    );
    let internal_arm = &SOURCE[internal..ngram];
    assert!(internal_arm.contains("step_internal_spec("));
    assert!(internal_arm.contains("step_internal_spec_batch("));
    assert!(
        internal_arm.contains("step_decode_only("),
        "sampled/ineligible internal requests must stay serial, never fall through to ngram"
    );
}

#[test]
fn batch_spec_handles_mixed_accept_counts_structural_stops_and_room_boundary() {
    // 3 sequences verifying k=3 drafts each:
    // - seq 0: accepts 2 drafts (10, 11), mismatch at draft 2 -> bonus 50
    // - seq 1: draft 0 is structural think_start (121) -> accepts 0 -> bonus 121
    // - seq 2: all 3 drafts match, but output_room == 1 -> max_drafts = 0 -> bonus 30 finishes
    let model = TestModel::new_batch(
        BatchVerifyReply::Frames(vec![
            (vec![10, 11, 12], vec![10, 11, 50, 51]),
            (vec![121, 21, 22], vec![121, 21, 22, 23]),
            (vec![30, 31, 32], vec![30, 31, 32, 33]),
        ]),
        vec![50, 121, 30],
    );
    let (mut active, _rxs) = active_batch(3);
    active[2].max_output_tokens = 1;
    active[2].remaining = 1;
    let mut cache = vec![true; 3];
    step_batch(&model, &mut active, &mut cache);

    assert_eq!(model.batch_verify_calls.load(Ordering::SeqCst), 1);
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 0);
    assert_eq!(*model.batch_commits.lock().unwrap(), vec![vec![2, 0, 0]]);
    assert_eq!(active[0].output_tokens, vec![10, 11, 50]);
    assert_eq!(active[0].seq.seq_len, 6, "input + 2 accepted drafts");
    assert!(
        active[1].inside_thinking && active[1].output_tokens.is_empty(),
        "structural <think> draft must be rejected so process_decode_logits transitions into thinking"
    );
    assert_eq!(active[1].seq.seq_len, 4, "input + 0 accepted drafts");
    assert_eq!(active[2].output_tokens, vec![30]);
    assert!(
        active[2].finished,
        "seq 2 with output_room == 1 must finish cleanly on its exact single bonus token"
    );
    assert!(cache[2], "clean room-boundary finish remains cacheable");
    assert_eq!(model.argmax_ptr.load(Ordering::SeqCst), LOGITS.0);
}

#[test]
fn batch_spec_near_end_falls_back_to_plain_batch_decode() {
    let model = TestModel::new_batch(BatchVerifyReply::NearEnd, vec![41, 42]);
    let (mut active, _rxs) = active_batch(2);
    let mut cache = vec![true; 2];
    step_batch(&model, &mut active, &mut cache);

    assert_eq!(model.batch_verify_calls.load(Ordering::SeqCst), 1);
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 1);
    assert!(model.batch_commits.lock().unwrap().is_empty());
    assert_eq!(active[0].output_tokens, vec![41]);
    assert_eq!(active[1].output_tokens, vec![42]);
}

#[test]
fn batch_spec_errors_terminate_entire_cohort_without_replay() {
    for commit_error in [false, true] {
        let reply = if commit_error {
            BatchVerifyReply::Frames(vec![
                (vec![10, 11], vec![10, 11, 12]),
                (vec![20, 21], vec![20, 21, 22]),
            ])
        } else {
            BatchVerifyReply::Error
        };
        let model = TestModel::new_batch(reply, vec![12, 22]);
        model.commit_error.store(commit_error, Ordering::SeqCst);
        let (mut active, mut rxs) = active_batch(2);
        let mut cache = vec![true; 2];
        step_batch(&model, &mut active, &mut cache);

        assert!(active.is_empty() && cache.is_empty());
        assert_eq!(model.decode_calls.load(Ordering::SeqCst), 0);
        assert_eq!(model.free_calls.load(Ordering::SeqCst), 2);
        for rx in &mut rxs {
            assert!(rx.try_recv().expect("error response").is_err());
        }
    }
}

#[test]
fn single_spec_reserves_one_slot_for_bonus_token_and_keeps_cacheable() {
    // output_room == 1 with 3 matching drafts: must accept 0 so the bonus token
    // completes the sequence cleanly through process_decode_logits without
    // disabling prefix caching.
    let model = TestModel::new(
        VerifyReply::Frame(vec![10, 11, 12], vec![10, 11, 12, 13]),
        10,
    );
    let (mut active, _rx) = active();
    active[0].max_output_tokens = 1;
    active[0].remaining = 1;
    let mut cache = vec![true];
    step(&model, &mut active, &mut cache);

    assert_eq!(*model.commits.lock().unwrap(), vec![0]);
    assert_eq!(active[0].output_tokens, vec![10]);
    assert!(active[0].finished, "output_room == 1 must finish cleanly");
    assert!(cache[0], "clean room-boundary finish must remain cacheable");
    assert_eq!(model.argmax_ptr.load(Ordering::SeqCst), LOGITS.0);

    // output_room == 2 with 3 matching drafts: accept 1 draft, emit bonus as token 2.
    let model = TestModel::new(
        VerifyReply::Frame(vec![10, 11, 12], vec![10, 11, 12, 13]),
        11,
    );
    let (mut seqs, _rx) = fixture::active();
    seqs[0].max_output_tokens = 2;
    seqs[0].remaining = 2;
    let mut cache = vec![true];
    step(&model, &mut seqs, &mut cache);

    assert_eq!(*model.commits.lock().unwrap(), vec![1]);
    assert_eq!(seqs[0].output_tokens, vec![10, 11]);
    assert!(seqs[0].finished, "output_room == 2 must finish cleanly");
    assert!(cache[0], "clean room-boundary finish must remain cacheable");
    assert_eq!(
        model.argmax_ptr.load(Ordering::SeqCst),
        LOGITS.0 + (VOCAB * 2) as u64,
        "bonus must come from row 1 after accepting draft 0"
    );
}

#[test]
fn max_spec_drafts_respects_thinking_budget_and_answer_runway() {
    let (mut seqs, _rx) = active();
    let a = &mut seqs[0];
    a.max_output_tokens = 128;
    a.remaining = 128;
    assert_eq!(max_spec_drafts(a), 127);

    // Explicit thinking budget caps drafts strictly before the budget boundary.
    a.inside_thinking = true;
    a.thinking_budget = Some(10);
    a.thinking_tokens = 8;
    assert_eq!(thinking_draft_limit(a), Some(2));
    assert_eq!(max_spec_drafts(a), 1);
    a.thinking_tokens = 10;
    assert_eq!(thinking_draft_limit(a), Some(0));
    assert_eq!(max_spec_drafts(a), 0);

    // Without explicit budget, answer runway caps drafts before forced `</think>`.
    a.thinking_budget = None;
    a.thinking_tokens = 0;
    let runway = super::confidence::min_answer_runway(128);
    let runway_start = 128usize.saturating_sub(runway);
    a.output_tokens.resize(runway_start.saturating_sub(3), 5);
    assert_eq!(thinking_draft_limit(a), Some(3));
    assert_eq!(max_spec_drafts(a), 2);
}

fn bf16_row(hot: &[(usize, f32)], base: f32) -> Vec<u8> {
    let mut vals = vec![base; VOCAB];
    for &(idx, val) in hot {
        vals[idx] = val;
    }
    let mut out = Vec::with_capacity(VOCAB * 2);
    for v in vals {
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn f32_probs_row(entries: &[(usize, f32)]) -> Vec<u8> {
    let mut vals = vec![0.0f32; VOCAB];
    for &(idx, val) in entries {
        vals[idx] = val;
    }
    let mut out = Vec::with_capacity(VOCAB * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn step_sampled(model: &TestModel, active: &mut Vec<ActiveSeq>, cache: &mut Vec<bool>) {
    step_internal_spec_sampled(
        model,
        active,
        cache,
        Some(120),
        Some(121),
        None,
        Some(122),
        Some(123),
        &[],
        false,
    );
}

#[test]
fn widen_bf16_row_preserves_exact_f32_upper_bits() {
    let row = bf16_row(&[(3, 2.5), (17, -1.0)], 0.0);
    let mut out = Vec::new();
    widen_bf16_row_to_f32_le(&row, &mut out);
    assert_eq!(out.len(), VOCAB * 4);
    let get = |i: usize| f32::from_le_bytes(out[i * 4..(i + 1) * 4].try_into().unwrap());
    assert_eq!(get(3), 2.5);
    assert_eq!(get(17), -1.0);
    assert_eq!(get(0), 0.0);
}

#[test]
fn sampled_draft_uniforms_are_domain_separated_from_verify_uniforms() {
    let seed = Some(42);
    let draft_u = sampled_draft_uniforms(seed, 5, 4);
    assert_eq!(draft_u.len(), 4);
    assert!(
        draft_u
            .iter()
            .all(|&u| u.is_finite() && (0.0..1.0).contains(&u))
    );
    for (i, &du) in draft_u.iter().enumerate() {
        let verify_u =
            super::super::stochastic_verify::position_uniforms(seed.map(|s| s + 5 + i as u64));
        assert_ne!(du.to_bits(), verify_u.accept.to_bits());
        assert_ne!(du.to_bits(), verify_u.residual.to_bits());
    }
}

#[test]
fn sampled_spec_accepts_matching_drafts_and_samples_bonus() {
    let mut logits = Vec::new();
    logits.extend_from_slice(&bf16_row(&[(10, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(11, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(12, 20.0)], -20.0));
    let mut q_probs = Vec::new();
    q_probs.extend_from_slice(&f32_probs_row(&[(10, 1.0)]));
    q_probs.extend_from_slice(&f32_probs_row(&[(11, 1.0)]));
    let model = TestModel::new_sampled(
        VerifyReply::Frame(vec![10, 11], vec![10, 11, 12]),
        4,
        logits,
        Some(q_probs),
    );
    let (mut seqs, _rx) = active();
    seqs[0].temperature = 0.8;
    seqs[0].seed = Some(99);
    let mut cache = vec![true];
    step_sampled(&model, &mut seqs, &mut cache);

    let sp = model
        .last_spec_sampling
        .lock()
        .unwrap()
        .clone()
        .expect("SpecSampling passed");
    assert_eq!(sp.temperature, 0.8);
    assert_eq!(sp.draft_uniforms.len(), 4);
    assert_eq!(*model.commits.lock().unwrap(), vec![2]);
    assert_eq!(seqs[0].output_tokens, vec![10, 11, 12]);
    assert_eq!(seqs[0].last_token, 12);
    assert!(cache[0]);
}

#[test]
fn sampled_spec_rejects_unsupported_draft_to_exact_residual() {
    let mut logits = Vec::new();
    logits.extend_from_slice(&bf16_row(&[(33, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(44, 20.0)], -20.0));
    let q_probs = f32_probs_row(&[(10, 1.0)]);
    let model = TestModel::new_sampled(
        VerifyReply::Frame(vec![10], vec![33, 44]),
        2,
        logits,
        Some(q_probs),
    );
    let (mut seqs, _rx) = active();
    seqs[0].temperature = 1.0;
    seqs[0].seed = Some(7);
    let mut cache = vec![true];
    step_sampled(&model, &mut seqs, &mut cache);

    assert_eq!(*model.commits.lock().unwrap(), vec![0]);
    assert_eq!(seqs[0].output_tokens, vec![33]);
    assert_eq!(seqs[0].last_token, 33);
}

#[test]
fn sampled_spec_accepts_structural_token_without_resampling() {
    let mut logits = Vec::new();
    logits.extend_from_slice(&bf16_row(&[(120, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(55, 20.0)], -20.0));
    let q_probs = f32_probs_row(&[(120, 1.0)]);
    let model = TestModel::new_sampled(
        VerifyReply::Frame(vec![120], vec![120, 55]),
        2,
        logits,
        Some(q_probs),
    );
    let (mut seqs, _rx) = active();
    seqs[0].temperature = 0.7;
    seqs[0].inside_thinking = true;
    seqs[0].seed = Some(13);
    let mut cache = vec![true];
    step_sampled(&model, &mut seqs, &mut cache);

    assert_eq!(*model.commits.lock().unwrap(), vec![0]);
    assert_eq!(seqs[0].output_tokens, vec![120]);
    assert_eq!(seqs[0].last_token, 120);
}

#[test]
fn sampled_spec_falls_back_when_max_drafts_zero() {
    let model = TestModel::new_sampled(VerifyReply::NearEnd, 0, Vec::new(), None);
    let (mut seqs, _rx) = active();
    seqs[0].temperature = 0.9;
    let mut cache = vec![true];
    step_sampled(&model, &mut seqs, &mut cache);

    assert_eq!(model.verify_calls.load(Ordering::SeqCst), 0);
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn sampled_spec_fails_closed_when_draft_probs_missing_or_corrupt() {
    // Missing q buffer.
    let model = TestModel::new_sampled(
        VerifyReply::Frame(vec![10], vec![10, 11]),
        2,
        bf16_row(&[(10, 20.0)], -20.0).repeat(2),
        None,
    );
    let (mut seqs, mut rx) = active();
    seqs[0].temperature = 0.8;
    let mut cache = vec![true];
    step_sampled(&model, &mut seqs, &mut cache);
    assert!(seqs.is_empty() && cache.is_empty());
    assert!(rx.try_recv().expect("error reply").is_err());

    // Zero q[draft] / unnormalized row.
    let model = TestModel::new_sampled(
        VerifyReply::Frame(vec![10], vec![10, 11]),
        2,
        bf16_row(&[(10, 20.0)], -20.0).repeat(2),
        Some(f32_probs_row(&[(11, 0.5)])),
    );
    let (mut seqs, mut rx) = active();
    seqs[0].temperature = 0.8;
    let mut cache = vec![true];
    step_sampled(&model, &mut seqs, &mut cache);
    assert!(seqs.is_empty() && cache.is_empty());
    assert!(rx.try_recv().expect("error reply").is_err());
}

/// Wrapper around [`TestModel`] that resolves offset `LOGITS` pointers in
/// `copy_logits_to_host` so greedy DSpark bonus-row host fallback tests can
/// inspect arbitrary verify rows without mutating shared test fixtures.
struct OffsetLogitsModel(TestModel);

impl spark_model::traits::Model for OffsetLogitsModel {
    fn synchronize_stream(&self, stream: u64) -> anyhow::Result<()> {
        self.0.synchronize_stream(stream)
    }
    fn prefill(
        &self,
        tokens: &[u32],
        seq: &mut spark_model::traits::SequenceState,
        stream: u64,
    ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
        self.0.prefill(tokens, seq, stream)
    }
    fn prefill_chunk(
        &self,
        tokens: &[u32],
        seq: &mut spark_model::traits::SequenceState,
        offset: usize,
        total_len: usize,
        is_last: bool,
        stream: u64,
    ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
        self.0
            .prefill_chunk(tokens, seq, offset, total_len, is_last, stream)
    }
    fn decode(
        &self,
        token: u32,
        seq: &mut spark_model::traits::SequenceState,
        stream: u64,
    ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
        self.0.decode(token, seq, stream)
    }
    fn decode_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut spark_model::traits::SequenceState],
        stream: u64,
    ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
        self.0.decode_batch(tokens, seqs, stream)
    }
    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }
    fn bind_gpu_to_thread(&self) -> anyhow::Result<()> {
        self.0.bind_gpu_to_thread()
    }
    fn alloc_sequence(&self) -> anyhow::Result<spark_model::traits::SequenceState> {
        self.0.alloc_sequence()
    }
    fn copy_logits_to_host(
        &self,
        ptr: spark_runtime::gpu::DevicePtr,
        dst: &mut [u8],
    ) -> anyhow::Result<()> {
        if ptr == model_support::Q_PROBS {
            return self.0.copy_logits_to_host(ptr, dst);
        }
        if ptr.0 >= LOGITS.0 {
            let off = (ptr.0 - LOGITS.0) as usize;
            let src = self.0.target_logits.lock().unwrap();
            anyhow::ensure!(
                off + dst.len() <= src.len(),
                "offset target logits buffer too short (off={off}, len={}, total={})",
                dst.len(),
                src.len()
            );
            dst.copy_from_slice(&src[off..off + dst.len()]);
            return Ok(());
        }
        self.0.copy_logits_to_host(ptr, dst)
    }
    fn logits_buffer_ptr(&self) -> spark_runtime::gpu::DevicePtr {
        self.0.logits_buffer_ptr()
    }
    fn argmax_on_device(
        &self,
        ptr: spark_runtime::gpu::DevicePtr,
        stream: u64,
    ) -> anyhow::Result<u32> {
        self.0.argmax_on_device(ptr, stream)
    }
    fn argmax_batch(
        &self,
        ptr: spark_runtime::gpu::DevicePtr,
        n: usize,
        stream: u64,
    ) -> anyhow::Result<Vec<u32>> {
        self.0.argmax_batch(ptr, n, stream)
    }
    fn hidden_after_norm(&self) -> spark_runtime::gpu::DevicePtr {
        self.0.hidden_after_norm()
    }
    fn decode_verify(
        &self,
        tokens: &[u32],
        seq: &mut spark_model::traits::SequenceState,
        stream: u64,
    ) -> anyhow::Result<Vec<u32>> {
        self.0.decode_verify(tokens, seq, stream)
    }
    fn checkpoint_ssm_states(
        &self,
        seq: &mut spark_model::traits::SequenceState,
    ) -> anyhow::Result<()> {
        self.0.checkpoint_ssm_states(seq)
    }
    fn rollback_ssm_states(
        &self,
        seq: &mut spark_model::traits::SequenceState,
        steps: usize,
    ) -> anyhow::Result<()> {
        self.0.rollback_ssm_states(seq, steps)
    }
    fn generate_speculative(
        &self,
        tokens: &[u32],
        params: &spark_runtime::sampler::SamplingParams,
        max_tokens: usize,
    ) -> anyhow::Result<spark_model::engine::GenerateResult> {
        self.0.generate_speculative(tokens, params, max_tokens)
    }
    fn has_proposer(&self) -> bool {
        self.0.has_proposer()
    }
    fn has_self_speculative(&self) -> bool {
        self.0.has_self_speculative()
    }
    fn has_internal_spec(&self) -> bool {
        self.0.has_internal_spec()
    }
    fn internal_spec_max_drafts(&self) -> usize {
        self.0.internal_spec_max_drafts()
    }
    fn spec_draft_probs(&self) -> Option<spark_runtime::gpu::DevicePtr> {
        self.0.spec_draft_probs()
    }
    fn spec_verify(
        &self,
        token: u32,
        seq: &mut spark_model::traits::SequenceState,
        sampling: Option<&spark_model::traits::SpecSampling>,
        max_drafts: Option<usize>,
        stream: u64,
    ) -> anyhow::Result<Option<(Vec<u32>, Vec<u32>)>> {
        self.0.spec_verify(token, seq, sampling, max_drafts, stream)
    }
    fn spec_commit(
        &self,
        seq: &mut spark_model::traits::SequenceState,
        accepted: usize,
        stream: u64,
    ) -> anyhow::Result<()> {
        self.0.spec_commit(seq, accepted, stream)
    }
    fn supports_batched_internal_spec(&self) -> bool {
        self.0.supports_batched_internal_spec()
    }
    fn spec_verify_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut spark_model::traits::SequenceState],
        stream: u64,
    ) -> anyhow::Result<Option<Vec<(Vec<u32>, Vec<u32>)>>> {
        self.0.spec_verify_batch(tokens, seqs, stream)
    }
    fn spec_commit_batch(
        &self,
        seqs: &mut [&mut spark_model::traits::SequenceState],
        accepted: &[usize],
        stream: u64,
    ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
        self.0.spec_commit_batch(seqs, accepted, stream)
    }
    fn decode_draft(
        &self,
        token: u32,
        seq: &mut spark_model::traits::SequenceState,
        stream: u64,
    ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
        self.0.decode_draft(token, seq, stream)
    }
    fn cache_sequence(&self, seq: &spark_model::traits::SequenceState) {
        self.0.cache_sequence(seq)
    }
    fn free_sequence(&self, seq: &mut spark_model::traits::SequenceState) -> anyhow::Result<()> {
        self.0.free_sequence(seq)
    }
    fn compact_sequence(
        &self,
        seq: &mut spark_model::traits::SequenceState,
        slot: usize,
    ) -> anyhow::Result<bool> {
        self.0.compact_sequence(seq, slot)
    }
    fn decode_verify_graphed(
        &self,
        tokens: &[u32; 2],
        seq: &mut spark_model::traits::SequenceState,
        stream: u64,
    ) -> anyhow::Result<[u32; 2]> {
        self.0.decode_verify_graphed(tokens, seq, stream)
    }
    fn decode_verify_graphed_k3(
        &self,
        tokens: &[u32; 3],
        seq: &mut spark_model::traits::SequenceState,
        stream: u64,
    ) -> anyhow::Result<[u32; 3]> {
        self.0.decode_verify_graphed_k3(tokens, seq, stream)
    }
    fn decode_verify_graphed_k4(
        &self,
        tokens: &[u32; 4],
        seq: &mut spark_model::traits::SequenceState,
        stream: u64,
    ) -> anyhow::Result<[u32; 4]> {
        self.0.decode_verify_graphed_k4(tokens, seq, stream)
    }
    fn save_hidden_for_mtp(&self, pos: usize, stream: u64) -> anyhow::Result<()> {
        self.0.save_hidden_for_mtp(pos, stream)
    }
    fn run_mtp_propose(
        &self,
        token: u32,
        pos: usize,
        seq: &mut spark_model::traits::SequenceState,
        stream: u64,
    ) -> anyhow::Result<Option<u32>> {
        self.0.run_mtp_propose(token, pos, seq, stream)
    }
    fn run_mtp_propose_multi(
        &self,
        token: u32,
        pos: usize,
        count: usize,
        seq: &mut spark_model::traits::SequenceState,
        stream: u64,
        mask: Option<&[i32]>,
    ) -> anyhow::Result<Vec<u32>> {
        spark_model::traits::Model::run_mtp_propose_multi(
            &self.0, token, pos, count, seq, stream, mask,
        )
    }
    fn trim_proposer_state(
        &self,
        seq: &mut spark_model::traits::SequenceState,
        new_len: usize,
        stream: u64,
    ) -> anyhow::Result<()> {
        self.0.trim_proposer_state(seq, new_len, stream)
    }
}

fn ascii_ebnf_grammar(ebnf: &str) -> crate::grammar::GrammarState {
    let mut vocab: Vec<String> = (0u8..127).map(|b| String::from(b as char)).collect();
    vocab.push("<eos>".to_string());
    assert_eq!(vocab.len(), VOCAB);
    let mut engine = crate::grammar::GrammarEngine::new(&vocab, &[127]).expect("grammar engine");
    let compiled = engine.compile_ebnf(ebnf, "root").expect("compile ebnf");
    crate::grammar::GrammarState::new(&compiled, engine.vocab_size()).expect("grammar state")
}

#[test]
fn cycle_break_allows_dspark_when_idle_and_truncates_mid_frame_cycle() {
    let _guard = crate::dsv41::repetition::TestConfigGuard::new(crate::dsv41::repetition::Config {
        cycle_break: true,
        no_repeat_ngram: 0,
        cycle_max_period: crate::dsv41::repetition::CYCLE_MAX_PERIOD,
    });

    let mut logits = Vec::new();
    for _ in 0..4 {
        logits.extend_from_slice(&bf16_row(&[(7, 20.0), (15, 10.0)], -20.0));
    }
    let inner = TestModel::new_sampled(
        VerifyReply::Frame(vec![7, 7, 7], vec![7, 7, 7, 7]),
        3,
        logits,
        None,
    );
    let model = OffsetLogitsModel(inner);

    let (mut seqs, _rx) = active();
    seqs[0].output_tokens = vec![7, 7, 7];
    assert!(
        internal_spec_eligible(&seqs[0], &model, false),
        "cycle_break=true must admit DSpark when history has no active 4x cycle"
    );

    // An already-active 4x cycle immediately defers to plain decode without wasting verify.
    seqs[0].output_tokens.push(7);
    assert!(
        !internal_spec_eligible(&seqs[0], &model, false),
        "active 4x cycle at position 0 must bypass DSpark for one plain host decode step"
    );
    seqs[0].output_tokens.pop();

    // Non-zero no_repeat_ngram still blocks DSpark.
    {
        let _ngram_guard =
            crate::dsv41::repetition::TestConfigGuard::new(crate::dsv41::repetition::Config {
                cycle_break: true,
                no_repeat_ngram: 3,
                cycle_max_period: crate::dsv41::repetition::CYCLE_MAX_PERIOD,
            });
        assert!(
            !internal_spec_eligible(&seqs[0], &model, false),
            "no_repeat_ngram > 0 must keep DSpark disabled"
        );
    }

    let mut cache = vec![true];
    step_internal_spec(
        &model,
        &mut seqs,
        &mut cache,
        Some(120),
        Some(121),
        None,
        None,
        None,
        &[],
        false,
    );

    assert_eq!(
        *model.0.commits.lock().unwrap(),
        vec![1],
        "draft 0 (7) completes [7,7,7,7]; draft 1 must stop before continuing the cycle"
    );
    assert_eq!(
        seqs[0].output_tokens,
        vec![7, 7, 7, 7, 15],
        "bonus row 1 must ban 7 via cycle_break and select second-best token 15"
    );
}

#[test]
fn greedy_dspark_dormant_grammar_in_thinking_and_handoff_at_think_end() {
    let mut logits = Vec::new();
    logits.extend_from_slice(&bf16_row(&[(65, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(66, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(120, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(97, 20.0)], -20.0));
    let inner = TestModel::new_sampled(
        VerifyReply::Frame(vec![65, 66, 120], vec![65, 66, 120, 97]),
        3,
        logits,
        None,
    );
    let model = OffsetLogitsModel(inner);

    let (mut seqs, _rx) = active();
    seqs[0].max_output_tokens = 64;
    seqs[0].remaining = 64;
    seqs[0].inside_thinking = true;
    seqs[0].think_end_token = Some(120);
    seqs[0].grammar_state = Some(ascii_ebnf_grammar(r#"root ::= "ab""#));

    assert!(
        common_spec_eligible_with_serving(&seqs[0], &model, false, true),
        "DSpark must remain eligible during DeepSeek-V4.1 <think> with dormant grammar attached"
    );

    let mut cache = vec![true];
    step_internal_spec(
        &model,
        &mut seqs,
        &mut cache,
        Some(120),
        Some(121),
        None,
        None,
        None,
        &[],
        false,
    );

    assert_eq!(
        *model.0.commits.lock().unwrap(),
        vec![2],
        "non-structural thinking drafts (65, 66) must be accepted despite being grammar-illegal"
    );
    assert_eq!(seqs[0].output_tokens, vec![65, 66, 120]);
    assert!(
        !seqs[0].inside_thinking && seqs[0].think_ended,
        "</think> bonus token must transition cleanly out of thinking"
    );
    assert_eq!(
        seqs[0]
            .grammar_state
            .as_ref()
            .expect("grammar remains attached")
            .num_history_steps(),
        0,
        "dormant thinking grammar must not advance during <think> or on </think>"
    );
}

#[test]
fn greedy_dspark_content_grammar_accepts_legal_and_forced_without_double_advance() {
    // Pos 0: 'a' (97) | 'b' (98)  -> choice
    // Pos 1: 'c' (99)             -> Coalescence forced token
    // Pos 2: 'd' (100) | 'e' (101)-> choice ('A' = 65 is grammar-illegal)
    // Pos 3: 'f' (102)            -> Coalescence forced token
    let gs = ascii_ebnf_grammar(r#"root ::= ("a" | "b") "c" ("d" | "e") "f""#);
    let mut logits = Vec::new();
    logits.extend_from_slice(&bf16_row(&[(97, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(65, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(65, 30.0), (100, 15.0), (101, 5.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(102, 20.0)], -20.0));

    let inner = TestModel::new_sampled(
        VerifyReply::Frame(vec![97, 99, 65], vec![97, 65, 65, 102]),
        3,
        logits,
        None,
    );
    let model = OffsetLogitsModel(inner);

    let (mut seqs, _rx) = active();
    seqs[0].grammar_state = Some(gs);
    assert!(
        internal_spec_eligible(&seqs[0], &model, false),
        "content grammar must admit greedy DSpark"
    );

    let mut cache = vec![true];
    step_internal_spec(
        &model,
        &mut seqs,
        &mut cache,
        Some(120),
        Some(121),
        None,
        None,
        None,
        &[],
        false,
    );

    assert_eq!(
        *model.0.commits.lock().unwrap(),
        vec![2],
        "must accept legal draft 97 and forced draft 99 (despite raw argmax 65), rejecting illegal 65"
    );
    assert_eq!(
        seqs[0].output_tokens,
        vec![97, 99, 100],
        "bonus row 2 must mask illegal 65 and emit legal 100 ('d')"
    );
    let gs = seqs[0].grammar_state.as_mut().expect("grammar attached");
    assert_eq!(
        gs.num_history_steps(),
        3,
        "grammar must advance exactly once per committed content token (no double-advance)"
    );
    assert_eq!(
        gs.forced_token(),
        Some(102),
        "matcher position must sit cleanly before forced token 'f' (102)"
    );
}

#[test]
fn sampled_dspark_enforces_grammar_and_mid_frame_cycle_break_without_all_neginf() {
    let _guard = crate::dsv41::repetition::TestConfigGuard::new(crate::dsv41::repetition::Config {
        cycle_break: true,
        no_repeat_ngram: 0,
        cycle_max_period: crate::dsv41::repetition::CYCLE_MAX_PERIOD,
    });

    // Part A: grammar-illegal draft has p=0 and rejects to legal residual; rollback prevents double-advance.
    let gs = ascii_ebnf_grammar(r#"root ::= ("a" | "b") ("c" | "d") "e""#);
    let mut logits = Vec::new();
    logits.extend_from_slice(&bf16_row(&[(65, 40.0), (97, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(65, 40.0), (99, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(101, 20.0)], -20.0));
    let mut q_probs = Vec::new();
    q_probs.extend_from_slice(&f32_probs_row(&[(97, 1.0)]));
    q_probs.extend_from_slice(&f32_probs_row(&[(65, 1.0)]));
    let model = TestModel::new_sampled(
        VerifyReply::Frame(vec![97, 65], vec![65, 65, 101]),
        2,
        logits,
        Some(q_probs),
    );
    let (mut seqs, _rx) = active();
    seqs[0].temperature = 0.7;
    seqs[0].seed = Some(11);
    seqs[0].grammar_state = Some(gs);
    let mut cache = vec![true];
    step_internal_spec_sampled(
        &model,
        &mut seqs,
        &mut cache,
        Some(120),
        Some(121),
        None,
        None,
        None,
        &[],
        false,
    );
    assert_eq!(*model.commits.lock().unwrap(), vec![1]);
    assert_eq!(seqs[0].output_tokens, vec![97, 99]);
    let gs = seqs[0].grammar_state.as_mut().expect("grammar attached");
    assert_eq!(
        gs.num_history_steps(),
        2,
        "sampled DSpark must roll back transient grammar advances before spec_commit"
    );
    assert_eq!(gs.forced_token(), Some(101));

    // Part B: mid-frame cycle completion in sampled DSpark bans draft 1 and rejects to token 15.
    let mut cycle_logits = Vec::new();
    cycle_logits.extend_from_slice(&bf16_row(&[(7, 30.0), (15, 0.0)], -20.0));
    cycle_logits.extend_from_slice(&bf16_row(&[(7, 30.0), (15, 20.0)], -20.0));
    cycle_logits.extend_from_slice(&bf16_row(&[(15, 20.0)], -20.0));
    let mut cycle_q = Vec::new();
    cycle_q.extend_from_slice(&f32_probs_row(&[(7, 1.0)]));
    cycle_q.extend_from_slice(&f32_probs_row(&[(7, 1.0)]));
    let cycle_model = TestModel::new_sampled(
        VerifyReply::Frame(vec![7, 7], vec![7, 7, 15]),
        2,
        cycle_logits,
        Some(cycle_q),
    );
    let (mut cycle_seqs, _rx2) = active();
    cycle_seqs[0].temperature = 0.7;
    cycle_seqs[0].seed = Some(19);
    cycle_seqs[0].output_tokens = vec![7, 7, 7];
    let mut cache2 = vec![true];
    step_internal_spec_sampled(
        &cycle_model,
        &mut cycle_seqs,
        &mut cache2,
        Some(120),
        Some(121),
        None,
        None,
        None,
        &[],
        false,
    );
    assert_eq!(*cycle_model.commits.lock().unwrap(), vec![1]);
    assert_eq!(cycle_seqs[0].output_tokens, vec![7, 7, 7, 7, 15]);

    // Part C: single-legal-token cycle collision must not produce an all-(-inf) row.
    let mut single_legal = vec![f32::NEG_INFINITY; VOCAB];
    single_legal[7] = 12.0;
    apply_cycle_break_guarded(&mut single_legal, &[7, 7, 7, 7]);
    assert!(
        single_legal[7].is_finite(),
        "must preserve sole remaining finite logit on cycle collision"
    );

    let mut two_legal = vec![f32::NEG_INFINITY; VOCAB];
    two_legal[7] = 12.0;
    two_legal[15] = 4.0;
    apply_cycle_break_guarded(&mut two_legal, &[7, 7, 7, 7]);
    assert_eq!(two_legal[7], f32::NEG_INFINITY);
    assert!(two_legal[15].is_finite());
}

#[test]
fn batch_sampled_spec_verifies_pointmass_with_grammar_and_post_think_guard() {
    let _guard = crate::dsv41::repetition::TestConfigGuard::new(crate::dsv41::repetition::Config {
        cycle_break: true,
        no_repeat_ngram: 0,
        cycle_max_period: crate::dsv41::repetition::CYCLE_MAX_PERIOD,
    });

    // Agent 4 #16: non-DeepSeek post-think requests must NOT bypass post-think masks in sampled DSpark.
    let check_model = TestModel::new(VerifyReply::NearEnd, 1);
    let (mut check_seqs, _rx) = active();
    check_seqs[0].temperature = 0.7;
    check_seqs[0].think_ended = true;
    check_seqs[0].inside_thinking = false;
    assert!(
        !internal_spec_sampled_eligible_with_serving(&check_seqs[0], &check_model, false, false),
        "non-DeepSeek post-think sampled request must not enter sampled DSpark"
    );
    assert!(
        internal_spec_sampled_eligible_with_serving(&check_seqs[0], &check_model, false, true),
        "DeepSeek-V4.1 post-think sampled request may enter sampled DSpark"
    );

    // Batched sampled C=2 with PointMass verification:
    // - Seq 0: active grammar with choice + Coalescence forced token + legal bonus
    // - Seq 1: mid-frame cycle_break rejection at draft 1 -> residual 15
    let mut logits = Vec::new();
    // Seq 0 rows (block_len = 3):
    logits.extend_from_slice(&bf16_row(&[(65, 40.0), (97, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(65, 40.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(65, 40.0), (100, 20.0)], -20.0));
    // Seq 1 rows (block_len = 3):
    logits.extend_from_slice(&bf16_row(&[(7, 30.0), (15, 0.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(7, 30.0), (15, 20.0)], -20.0));
    logits.extend_from_slice(&bf16_row(&[(15, 20.0)], -20.0));

    let model = TestModel::new_batch(
        BatchVerifyReply::Frames(vec![
            (vec![97, 99], vec![65, 65, 65]),
            (vec![7, 7], vec![7, 7, 15]),
        ]),
        vec![100, 15],
    );
    *model.target_logits.lock().unwrap() = logits;

    let (mut seqs, _rxs) = active_batch(2);
    seqs[0].temperature = 0.7;
    seqs[0].seed = Some(5);
    seqs[0].grammar_state = Some(ascii_ebnf_grammar(
        r#"root ::= ("a" | "b") "c" ("d" | "e")"#,
    ));
    seqs[1].temperature = 0.7;
    seqs[1].seed = Some(9);
    seqs[1].output_tokens = vec![7, 7, 7];

    let mut cache = vec![true; 2];
    step_internal_spec_batch_sampled(
        &model,
        &mut seqs,
        &mut cache,
        Some(120),
        Some(121),
        None,
        None,
        None,
        &[],
        false,
    );

    assert_eq!(*model.batch_commits.lock().unwrap(), vec![vec![2, 1]]);
    assert_eq!(seqs[0].output_tokens, vec![97, 99, 100]);
    assert_eq!(
        seqs[0]
            .grammar_state
            .as_ref()
            .expect("grammar attached")
            .num_history_steps(),
        3
    );
    assert_eq!(seqs[1].output_tokens, vec![7, 7, 7, 7, 15]);
}

#[test]
fn internal_drafts_and_sampled_bonus_each_toggle_fence_once() {
    for (first, bonus, before, after) in [
        (40, 41, false, true),
        (40, 41, true, false),
        (41, 40, false, true),
        (40, 40, false, false),
    ] {
        let (mut seqs, _rx) = active();
        let seq = &mut seqs[0];
        seq.inside_thinking = true;
        seq.enable_thinking = true;
        seq.think_end_token = Some(120);
        seq.in_code_fence = before;
        seq.temperature = 0.7;
        seq.seed = Some(91);
        let logits = [
            bf16_row(&[(first, 40.0)], -20.0),
            bf16_row(&[(bonus, 40.0)], -20.0),
        ]
        .concat();
        let model = TestModel::new_sampled(
            VerifyReply::Frame(vec![first as u32], vec![first as u32, bonus as u32]),
            1,
            logits,
            Some(f32_probs_row(&[(first, 1.0)])),
        );
        step_internal_spec_sampled(
            &model,
            &mut seqs,
            &mut vec![true],
            Some(120),
            Some(121),
            Some(40),
            None,
            None,
            &[],
            false,
        );
        assert_eq!(*model.commits.lock().unwrap(), vec![1]);
        assert_eq!(seqs[0].in_code_fence, after);
    }
}

#[test]
fn batch_sampled_fences_are_lane_local() {
    let model = TestModel::new_batch(
        BatchVerifyReply::Frames(vec![(vec![40], vec![40, 41]), (vec![41], vec![41, 40])]),
        vec![41, 40],
    );
    *model.target_logits.lock().unwrap() = [40, 41, 41, 40]
        .into_iter()
        .flat_map(|id| bf16_row(&[(id, 40.0)], -20.0))
        .collect();
    let (mut seqs, _rxs) = active_batch(2);
    for seq in &mut seqs {
        seq.inside_thinking = true;
        seq.enable_thinking = true;
        seq.think_end_token = Some(120);
        seq.temperature = 0.7;
        seq.seed = Some(91);
    }
    seqs[1].in_code_fence = true;
    step_internal_spec_batch_sampled(
        &model,
        &mut seqs,
        &mut vec![true; 2],
        Some(120),
        Some(121),
        Some(40),
        None,
        None,
        &[],
        false,
    );
    assert_eq!(*model.batch_commits.lock().unwrap(), vec![vec![1, 1]]);
    assert!(seqs[0].in_code_fence);
    assert!(!seqs[1].in_code_fence);
}

#[test]
fn greedy_internal_fence_at_budget_defers_close() {
    let model = TestModel::new_sampled(
        VerifyReply::Frame(vec![40], vec![40, 41]),
        1,
        [
            bf16_row(&[(40, 40.0)], -20.0),
            bf16_row(&[(41, 40.0)], -20.0),
        ]
        .concat(),
        None,
    );
    model.next_token.store(41, Ordering::SeqCst);
    let model = OffsetLogitsModel(model);
    let (mut seqs, _rx) = active();
    let seq = &mut seqs[0];
    seq.inside_thinking = true;
    seq.enable_thinking = true;
    seq.think_end_token = Some(120);
    seq.thinking_budget = Some(100);
    seq.thinking_tokens = 98;
    seq.remaining = 4096;
    seq.max_output_tokens = 4096;
    step_internal_spec(
        &model,
        &mut seqs,
        &mut vec![true],
        Some(120),
        Some(121),
        Some(40),
        None,
        None,
        &[],
        false,
    );
    assert_eq!(*model.0.commits.lock().unwrap(), vec![1]);
    assert_eq!(seqs[0].output_tokens, vec![40, 41]);
    assert!(seqs[0].in_code_fence);
    assert!(seqs[0].force_end_thinking);
    assert!(!super::super::confidence::should_inject_think_end(
        seqs[0].force_end_thinking,
        seqs[0].in_code_fence,
        false
    ));
}

#[test]
fn dspark_stays_active_during_thinking_with_think_nudge_and_yields_only_during_injection() {
    use crate::scheduler::think_nudge::{
        NewlineClass, ThinkNudgeConfig, ThinkNudgePolicy, ThinkNudgeState,
    };

    let _rep_guard =
        crate::dsv41::repetition::TestConfigGuard::new(crate::dsv41::repetition::Config {
            cycle_break: false,
            no_repeat_ngram: 0,
            cycle_max_period: 0,
        });
    let model = TestModel::new(VerifyReply::NearEnd, 1);
    let (mut seqs, _rx) = active();
    let seq = &mut seqs[0];
    seq.inside_thinking = true;
    seq.enable_thinking = true;
    seq.think_ended = false;
    seq.max_output_tokens = 4096;
    seq.remaining = 4096;
    seq.thinking_budget = None;

    let policy = ThinkNudgePolicy {
        min_tokens: 16,
        window: 16,
        rate: 0.25,
        min_gap: 32,
        boundary_wait: 4,
        ngram: 2,
        max_nudges: 1,
    };
    let newline = vec![NewlineClass::Other as u8; 128];
    let cfg = std::sync::Arc::new(
        ThinkNudgeConfig::build(policy, |_| Ok(vec![49, 50, 51]), newline, &[])
            .expect("valid think nudge config"),
    );
    seq.think_nudge = Some(Box::new(ThinkNudgeState::new(cfg)));

    // Watching inside `<think>` with no pending injection MUST keep DSpark eligible.
    assert!(!crate::scheduler::think_nudge::injection_pending(seq));
    assert!(
        common_spec_eligible_with_serving(seq, &model, false, true),
        "DSpark must stay active while ThinkNudge is watching inside <think>"
    );

    // At 19 observations the next 40 expires the four-token boundary wait.
    // The committed frame must end there, before the forced token 49.
    for sampled in [false, true] {
        let (mut lanes, _rx) = active();
        let lane = &mut lanes[0];
        lane.inside_thinking = true;
        lane.enable_thinking = true;
        lane.think_end_token = Some(120);
        lane.max_output_tokens = 4096;
        lane.remaining = 4096;
        lane.think_nudge = seq.think_nudge.clone();
        for _ in 0..19 {
            lane.thinking_tokens += 1;
            lane.output_tokens.push(40);
            crate::scheduler::think_nudge::on_thinking_token(lane, 40);
        }
        assert!(!crate::scheduler::think_nudge::injection_pending(lane));
        lane.temperature = if sampled { 0.7 } else { 0.0 };
        lane.seed = Some(42);
        let model = TestModel::new_sampled(
            VerifyReply::Frame(vec![40, 40], vec![40, 40, 40]),
            2,
            bf16_row(&[(40, 40.0)], -20.0).repeat(3),
            Some(f32_probs_row(&[(40, 1.0)]).repeat(2)),
        );
        if sampled {
            step_sampled(&model, &mut lanes, &mut vec![true]);
            assert_eq!(*model.commits.lock().unwrap(), vec![0]);
        } else {
            model.next_token.store(40, Ordering::SeqCst);
            let model = OffsetLogitsModel(model);
            step_internal_spec(
                &model,
                &mut lanes,
                &mut vec![true],
                Some(120),
                Some(121),
                None,
                None,
                None,
                &[],
                false,
            );
            assert_eq!(*model.0.commits.lock().unwrap(), vec![0]);
        }
        assert_eq!(lanes[0].output_tokens.len(), 20);
        assert_eq!(
            crate::scheduler::think_nudge::forced_token(&lanes[0]),
            Some(49)
        );
    }

    // Feed repetitive thinking tokens until ThinkNudge queues an injection.
    for _ in 0..40 {
        seq.thinking_tokens += 1;
        seq.output_tokens.push(40);
        crate::scheduler::think_nudge::on_thinking_token(seq, 40);
        if crate::scheduler::think_nudge::injection_pending(seq) {
            break;
        }
    }
    assert!(
        crate::scheduler::think_nudge::injection_pending(seq),
        "repetitive thinking must arm injection_pending"
    );
    assert!(
        !common_spec_eligible_with_serving(seq, &model, false, true),
        "DSpark must yield during active ThinkNudge token injection"
    );

    // Commit the forced nudge tokens; once complete, DSpark immediately resumes.
    while let Some(tok) = crate::scheduler::think_nudge::forced_token(seq) {
        seq.thinking_tokens += 1;
        seq.output_tokens.push(tok);
        crate::scheduler::think_nudge::on_thinking_token(seq, tok);
    }
    assert!(!crate::scheduler::think_nudge::injection_pending(seq));
    assert!(
        common_spec_eligible_with_serving(seq, &model, false, true),
        "DSpark must resume immediately after ThinkNudge injection finishes"
    );
}

#[test]
fn cycle_tail_window_catches_medium_period_loops_p24_p48_p64() {
    let _guard = crate::dsv41::repetition::TestConfigGuard::new(crate::dsv41::repetition::Config {
        cycle_break: true,
        no_repeat_ngram: 0,
        cycle_max_period: crate::dsv41::repetition::CYCLE_MAX_PERIOD,
    });
    for period in [24usize, 48, 64] {
        let block: Vec<u32> = (200..200 + period as u32).collect();
        let mut history: Vec<u32> = (1..30).collect();
        history.extend_from_slice(&block);
        history.extend_from_slice(&block);
        let mut window = CycleTailWindow::from_history(&history);
        assert_eq!(
            window.cycle_token(),
            None,
            "2x period {period} is not a cycle"
        );
        for &tok in &block[..period - 1] {
            window.push(tok);
            assert_eq!(window.cycle_token(), None);
        }
        window.push(block[period - 1]);
        assert_eq!(
            window.cycle_token(),
            Some(block[0]),
            "3x period {period} must trigger inside stack CycleTailWindow"
        );
    }
}
