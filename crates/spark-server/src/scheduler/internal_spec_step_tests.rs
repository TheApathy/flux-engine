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
