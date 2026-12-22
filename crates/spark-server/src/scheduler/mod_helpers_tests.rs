// SPDX-License-Identifier: AGPL-3.0-only

//! GPU-free tests for the per-iteration helpers: retire-path slot
//! compaction and the pending-queue hand-off.

use super::*;
use crate::scheduler::test_fixtures::{active_seq, model};

/// `(from, to)` slot moves the model saw.
fn compacts(m: &model::TestModel) -> Vec<(usize, usize)> {
    m.compacts.lock().unwrap().clone()
}

/// `slot_idx` of every sequence the scheduler asked the model to free.
fn frees(m: &model::TestModel) -> Vec<usize> {
    m.frees.lock().unwrap().clone()
}

fn slots(active: &[ActiveSeq]) -> Vec<usize> {
    active.iter().map(|a| a.seq.slot_idx).collect()
}

/// C1: a finished sequence at vector index 1 owns slot 3 while a chunked
/// prefill (not in `active`) owns slot 1. The survivor that `swap_remove`
/// moves into index 1 must be compacted into slot 3 — the retired slot —
/// never into slot 1, which would overwrite the prefill's recurrent state
/// and leak slot 3 behind the `usize::MAX` sentinel.
#[test]
fn retire_compacts_the_survivor_into_the_retired_slot_not_the_vector_index() {
    let m = model::recording();
    let mut active = vec![
        active_seq(ResponseSink::Blocking(None), 0),
        active_seq(ResponseSink::Blocking(None), 3),
        active_seq(ResponseSink::Blocking(None), 4),
    ];
    active[1].finished = true;
    let mut cache = vec![false; 3];

    retire_finished_sequences(&m, &mut active, &mut cache);

    assert_eq!(
        compacts(&m),
        vec![(4, 3)],
        "survivor moves into the retired slot"
    );
    assert!(
        compacts(&m).iter().all(|&(_, to)| to != 1),
        "slot 1 belongs to a prefill outside `active` and must never be a destination"
    );
    assert_eq!(slots(&active), vec![0, 3]);
    assert_eq!(
        frees(&m),
        vec![3],
        "the retired sequence releases its own slot BEFORE the survivor claims it"
    );
    assert_eq!(cache, vec![false; 2]);
}

/// Claim-first (upstream 11e83f5b): a destination the pool will not hand
/// over — owned by a sequence the active list cannot see — is refused with
/// `Ok(false)`, and the survivor stays on its source slot. Nothing is
/// overwritten and the retired sequence still released its own slot.
#[test]
fn retire_leaves_the_survivor_in_place_when_the_pool_refuses_the_vacated_slot() {
    let m = model::recording();
    m.held_slots.lock().unwrap().push(3);
    let mut active = vec![
        active_seq(ResponseSink::Blocking(None), 0),
        active_seq(ResponseSink::Blocking(None), 3),
        active_seq(ResponseSink::Blocking(None), 4),
    ];
    active[1].finished = true;
    let mut cache = vec![false; 3];

    retire_finished_sequences(&m, &mut active, &mut cache);

    assert_eq!(compacts(&m), vec![(4, 3)], "the claim was attempted");
    assert_eq!(
        slots(&active),
        vec![0, 4],
        "refused: survivor keeps its source"
    );
    assert_eq!(
        frees(&m),
        vec![3],
        "the retired sequence's own free still runs"
    );
}

/// A model-level post-copy barrier failure is reported as `Err` with the
/// survivor still bound to its source slot. The scheduler must free only the
/// retired destination and must never sentinel it as a completed migration.
#[test]
fn retire_after_compaction_failure_keeps_survivor_and_frees_destination_owner() {
    use std::sync::atomic::Ordering;

    let m = model::recording();
    m.fail_compact.store(true, Ordering::SeqCst);
    let mut active = vec![
        active_seq(ResponseSink::Blocking(None), 0),
        active_seq(ResponseSink::Blocking(None), 3),
        active_seq(ResponseSink::Blocking(None), 4),
    ];
    active[1].finished = true;
    let mut cache = vec![false; 3];

    retire_finished_sequences(&m, &mut active, &mut cache);

    assert_eq!(compacts(&m), vec![(4, 3)]);
    assert_eq!(slots(&active), vec![0, 4], "survivor keeps its source");
    assert_eq!(
        frees(&m),
        vec![3],
        "only the retired destination owner is freed, and before the attempt"
    );
}

/// Production copy/synchronization errors fail-stop before returning to the
/// scheduler's destination cleanup. Host ownership moves only after success.
#[test]
fn model_compaction_commits_host_ownership_only_after_copy_sync() {
    let source = include_str!("../../../spark-model/src/model/trait_impl/sequence.rs");
    let body = source
        .split("pub(super) fn compact_sequence_dispatch")
        .nth(1)
        .expect("compact_sequence_dispatch source");
    let body: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    let copy = body
        .find(".copy_slot(old_slot,new_slot")
        .expect("device copy");
    let barrier = body
        .find("before_reuse(||self.gpu.synchronize(stream)")
        .expect("copy barrier");
    let host_commit = body.find("seq.slot_idx=new_slot").expect("host commit");
    let source_release = body
        .find("self.ssm_pool.release_slot(old_slot)")
        .expect("source release");

    assert!(copy < barrier);
    assert!(barrier < host_commit);
    assert!(host_commit < source_release);
}

/// The production allocation path must arm exact-slot rollback in the same
/// expression that claims the slot, before any fallible zeroing or state
/// construction, and disarm it only after the complete SequenceState exists.
#[test]
fn model_allocation_arms_rollback_for_every_post_claim_failure() {
    let source = include_str!("../../../spark-model/src/model/trait_impl/meta.rs");
    let helper = source
        .split("fn claim_slot_transaction")
        .nth(1)
        .expect("claim_slot_transaction source");
    let helper = helper
        .split("impl TransformerModel")
        .next()
        .expect("claim helper boundary");
    assert!(helper.contains("let slot = claim()?;"));
    assert!(helper.contains("Ok((slot, ClaimedSlotRollback::new(slot, rollback)))"));

    let body = source
        .split("fn alloc_sequence_inner")
        .nth(1)
        .expect("alloc_sequence_inner source");
    let claim = body
        .find("let (slot, mut slot_rollback) = claim_slot_transaction(")
        .expect("transactional slot claim");
    let first_setup = body
        .find("ple.zero_slot(slot")
        .expect("fallible slot setup");
    let state = body
        .find("let mut state = SequenceState {")
        .expect("completed sequence state");
    let commit = body
        .find("slot_rollback.commit()")
        .expect("rollback disarm");

    assert!(claim < first_setup);
    assert!(first_setup < state);
    assert!(state < commit);
}

/// C1: when the survivor already sits in a lower slot than the retired one,
/// there is nothing to compact; the retired sequence must then release its
/// own slot instead of being sentinel'd (which leaked it).
#[test]
fn retire_frees_the_retired_slot_when_the_survivor_already_sits_lower() {
    let m = model::recording();
    let mut active = vec![
        active_seq(ResponseSink::Blocking(None), 0),
        active_seq(ResponseSink::Blocking(None), 4),
        active_seq(ResponseSink::Blocking(None), 2),
    ];
    active[1].finished = true;
    let mut cache = vec![false; 3];

    retire_finished_sequences(&m, &mut active, &mut cache);

    assert!(compacts(&m).is_empty(), "no upward move, no copy");
    assert_eq!(slots(&active), vec![0, 2], "the survivor keeps its slot");
    assert_eq!(
        frees(&m),
        vec![4],
        "the retired sequence releases its real slot"
    );
}

/// Retiring the last element never compacts; the retired slot is released.
#[test]
fn retire_of_the_last_element_releases_its_slot_without_compaction() {
    let m = model::recording();
    let mut active = vec![
        active_seq(ResponseSink::Blocking(None), 0),
        active_seq(ResponseSink::Blocking(None), 5),
    ];
    active[1].finished = true;
    let mut cache = vec![false; 2];

    retire_finished_sequences(&m, &mut active, &mut cache);

    assert!(compacts(&m).is_empty());
    assert_eq!(slots(&active), vec![0]);
    assert_eq!(frees(&m), vec![5]);
}

/// M1: the receiver thread must park at the pending-queue cap so the bounded
/// tokio request channel eventually reports `Full` to nonblocking HTTP
/// admission.
mod pending_queue {
    use super::*;
    use crate::scheduler::test_fixtures::{blocking_request, prefill_in_progress};
    use crate::scheduling_policy::FifoPolicy;
    use std::time::{Duration, Instant};
    use tokio::sync::mpsc::error::TrySendError;

    fn pending() -> Arc<(Mutex<PendingQueue>, Condvar)> {
        Arc::new((
            Mutex::new(PendingQueue {
                requests: Vec::new(),
                closed: false,
            }),
            Condvar::new(),
        ))
    }

    fn queued(p: &Arc<(Mutex<PendingQueue>, Condvar)>) -> usize {
        p.0.lock().requests.len()
    }

    fn wait_until(mut pred: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !pred() {
            if Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// `try_send` with retries: the receiver may be between `recv` and
    /// `push`, in which case a capacity-1 channel is momentarily full.
    fn send(tx: &tokio::sync::mpsc::Sender<InferenceRequest>, mut req: InferenceRequest) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            req = match tx.try_send(req) {
                Ok(()) => return,
                Err(TrySendError::Full(req)) => req,
                Err(TrySendError::Closed(_)) => panic!("request channel closed"),
            };
            assert!(Instant::now() < deadline, "request channel never accepted");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn cap_defaults_to_four_batches_with_a_floor_and_honours_the_override() {
        assert_eq!(pending_queue_cap_with(None, 8), 32);
        assert_eq!(pending_queue_cap_with(None, 16), 64);
        assert_eq!(pending_queue_cap_with(None, 1), 32);
        assert_eq!(pending_queue_cap_with(Some(" 7 "), 16), 7);
        assert_eq!(
            pending_queue_cap_with(Some("0"), 16),
            64,
            "zero is not a cap"
        );
        assert_eq!(pending_queue_cap_with(Some("many"), 16), 64);
    }

    #[test]
    fn receiver_parks_at_capacity_so_the_request_channel_bound_applies() {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let p = pending();
        let _receiver = spawn_request_receiver(rx, Arc::clone(&p), 2);
        let mut clients = Vec::new();

        // Two requests fill the pending queue. The third is either parked in
        // the channel or already held by the receiver while it waits to push.
        for i in 0..3 {
            let (req, client) = blocking_request(vec![i]);
            send(&tx, req);
            clients.push(client);
        }
        assert!(wait_until(|| queued(&p) == 2));
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(queued(&p), 2, "the receiver parks at the cap");

        // There can be one extra receiver-owned request between blocking_recv
        // and the bounded pending push. Therefore at most one further request
        // fits in the capacity-1 channel before truthful overload is reported.
        let mut accepted_after_cap = 0usize;
        for i in 3..5 {
            let (req, client) = blocking_request(vec![i]);
            clients.push(client);
            match tx.try_send(req) {
                Ok(()) => accepted_after_cap += 1,
                Err(TrySendError::Full(_)) => break,
                Err(TrySendError::Closed(_)) => panic!("request channel closed"),
            }
        }
        assert!(
            accepted_after_cap <= 1,
            "pending cap + one receiver-held request + channel capacity is the hard bound"
        );

        // Closing plus repeated drains eventually lets the receiver publish
        // every already-admitted request and then mark the queue closed.
        drop(tx);
        while !p.0.lock().closed {
            let _ = drain_pending_requests(&p, &[], &[], &FifoPolicy, 8);
        }
        let _ = drain_pending_requests(&p, &[], &[], &FifoPolicy, 8);
        assert!(p.0.lock().closed);
    }

    #[test]
    fn scheduler_unwind_joins_receiver_and_errors_every_admitted_request() {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let p = pending();
        let mut clients = Vec::new();
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _receiver = spawn_request_receiver(rx, Arc::clone(&p), 1);
            // One pending, one receiver-held, and one channel-buffered request.
            for i in 0..3 {
                let (request, client) = blocking_request(vec![i]);
                send(&tx, request);
                clients.push(client);
            }
            assert!(wait_until(|| queued(&p) == 1));
            panic!("injected scheduler failure");
        }));

        assert!(unwind.is_err());
        assert!(
            tx.is_closed(),
            "receiver is dropped and joined before unwind returns"
        );
        assert!(p.0.lock().closed);
        assert!(p.0.lock().requests.is_empty());
        for mut client in clients {
            let error = match client.try_recv().expect("explicit queued error") {
                Err(error) => error,
                Ok(_) => panic!("queued request unexpectedly succeeded"),
            };
            assert!(error.to_string().contains("Scheduler stopped"));
        }
    }

    #[test]
    fn closing_a_full_pending_queue_rejects_the_receiver_held_request() {
        let p = pending();
        let (first, _client) = blocking_request(vec![1]);
        assert!(push_pending_bounded(&p, first, 1).is_none());
        let (second, client) = blocking_request(vec![2]);
        let worker_pending = Arc::clone(&p);
        let worker =
            std::thread::spawn(move || push_pending_bounded(&worker_pending, second, 1).is_some());
        p.0.lock().closed = true;
        p.1.notify_all();
        assert!(worker.join().unwrap());
        assert!(client.blocking_recv().is_err());
        assert_eq!(queued(&p), 1, "nothing is pushed after closure");
    }

    #[test]
    fn sends_racing_receiver_shutdown_never_leave_an_admitted_sink_alive() {
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        let p = pending();
        let receiver = spawn_request_receiver(rx, p, 1);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let sender_barrier = Arc::clone(&barrier);
        let sender = std::thread::spawn(move || {
            let mut accepted = Vec::new();
            sender_barrier.wait();
            for i in 0..64 {
                let (request, client) = blocking_request(vec![i]);
                match tx.try_send(request) {
                    Ok(()) => accepted.push(client),
                    Err(TrySendError::Full(_)) => {}
                    Err(TrySendError::Closed(_)) => break,
                }
            }
            accepted
        });
        barrier.wait();
        drop(receiver);
        for mut client in sender.join().unwrap() {
            assert!(matches!(client.try_recv(), Ok(Err(_))));
        }
    }

    #[test]
    fn srpt_pending_drain_orders_shortest_first_with_fifo_tie_break_and_fifo_fallback() {
        let (long_req, _c0) = blocking_request(vec![1; 4_096]);
        let (short_a, _c1) = blocking_request(vec![2; 128]);
        let (mid_req, _c2) = blocking_request(vec![3; 512]);
        let (short_b, _c3) = blocking_request(vec![4; 128]);
        let requests = [long_req, short_a, mid_req, short_b];
        let infos: Vec<PendingRequestInfo> = requests
            .iter()
            .enumerate()
            .map(|(i, r)| PendingRequestInfo {
                prompt_len: r.prompt_len(),
                index: i,
            })
            .collect();

        // Disabled -> preserves strict FifoPolicy order.
        assert_eq!(
            select_pending_with_srpt(&FifoPolicy, &requests, &infos, 3, true, false),
            vec![0, 1, 2]
        );
        // Enabled -> shortest prompts first, equal lengths keep FIFO tie-break (1 before 3).
        assert_eq!(
            select_pending_with_srpt(&FifoPolicy, &requests, &infos, 3, true, true),
            vec![1, 3, 2]
        );
        // Multiple pending while busy (idle_drain = false) also selects shortest first.
        assert_eq!(
            select_pending_with_srpt(&FifoPolicy, &requests, &infos, 2, false, true),
            vec![1, 3]
        );
    }

    fn vision_blocking_request(
        prompt: Vec<u32>,
    ) -> (
        InferenceRequest,
        tokio::sync::oneshot::Receiver<anyhow::Result<InferenceResponse>>,
    ) {
        let (mut req, rx) = blocking_request(prompt);
        if let InferenceRequest::Blocking { image_pixels, .. } = &mut req {
            image_pixels.push((vec![0.5f32; 4], 2, 2));
        }
        (req, rx)
    }

    #[test]
    fn vision_drain_serializes_exclusively_without_starving_or_mixing_text() {
        let p = pending();
        let (t1, _c1) = blocking_request(vec![10; 16]);
        let (t2, _c2) = blocking_request(vec![20; 16]);
        let (v1, _c3) = vision_blocking_request(vec![30; 64]);
        let (t3, _c4) = blocking_request(vec![40; 8]);
        let (t4, _c5) = blocking_request(vec![50; 8]);
        p.0.lock().requests.extend([t1, t2, v1, t3, t4]);

        // 1. Idle queue [t1, t2, v1, t3, t4] at C=8 admits only the leading text
        //    prefix [t1, t2] and stops before v1 (even with SRPT enabled).
        let batch1 = drain_pending_requests_for_tick(&p, &[], &[], &[], &FifoPolicy, 8, true);
        let tokens1: Vec<u32> = batch1.iter().map(|r| r.prompt_tokens()[0]).collect();
        assert_eq!(tokens1, vec![10, 20]);
        assert!(batch1.iter().all(|r| !r.has_images()));
        assert_eq!(queued(&p), 3, "v1, t3, t4 remain queued");

        // 2. While text work is active, head-of-line v1 holds the FIFO barrier:
        //    neither v1 nor the shorter trailing t3/t4 may leapfrog.
        let busy = vec![active_seq(ResponseSink::Blocking(None), 0)];
        let blocked = drain_pending_requests_for_tick(&p, &busy, &[], &[], &FifoPolicy, 8, true);
        assert!(
            blocked.is_empty(),
            "head-of-line vision request must wait for active text to drain and block trailing text"
        );
        assert_eq!(queued(&p), 3);

        // 3. Same barrier while a prefill is still in flight.
        let in_prefill = vec![crate::scheduler::test_fixtures::prefill_in_progress(
            ResponseSink::Blocking(None),
        )];
        let blocked_prefill =
            drain_pending_requests_for_tick(&p, &[], &in_prefill, &[], &FifoPolicy, 8, true);
        assert!(blocked_prefill.is_empty());

        // 4. Once active and prefilling drain, v1 is admitted strictly solo.
        let solo_vision = drain_pending_requests_for_tick(&p, &[], &[], &[], &FifoPolicy, 8, true);
        assert_eq!(solo_vision.len(), 1);
        assert!(solo_vision[0].has_images());
        assert_eq!(solo_vision[0].prompt_tokens()[0], 30);
        assert_eq!(queued(&p), 2, "t3 and t4 wait behind the solo vision turn");

        // 5. After the solo vision turn finishes (active/prefilling empty again),
        //    trailing text requests resume batched concurrency at C>1.
        let batch2 = drain_pending_requests_for_tick(&p, &[], &[], &[], &FifoPolicy, 8, true);
        let tokens2: Vec<u32> = batch2.iter().map(|r| r.prompt_tokens()[0]).collect();
        assert_eq!(tokens2, vec![40, 50]);
        assert!(batch2.iter().all(|r| !r.has_images()));
        assert_eq!(queued(&p), 0);
    }

    #[test]
    fn vision_max_slots_env_parses_clamps_and_fails_closed() {
        assert_eq!(parse_vision_max_slots(None), 1);
        assert_eq!(parse_vision_max_slots(Some("")), 1);
        assert_eq!(parse_vision_max_slots(Some("   ")), 1);
        assert_eq!(parse_vision_max_slots(Some("0")), 1);
        assert_eq!(parse_vision_max_slots(Some("-2")), 1);
        assert_eq!(parse_vision_max_slots(Some("two")), 1);
        assert_eq!(parse_vision_max_slots(Some("1")), 1);
        assert_eq!(parse_vision_max_slots(Some(" 2 ")), 2);
        assert_eq!(parse_vision_max_slots(Some("8")), 8);
        assert_eq!(parse_vision_max_slots(Some("16")), 8);
        assert_eq!(
            parse_vision_max_slots(Some("999999999999999999999999999")),
            1
        );
    }

    #[test]
    fn vision_drain_with_one_slot_preserves_solo_fifo_barrier() {
        let p = pending();
        let gate = super::super::queue_gate::QueueGate::new();
        let (v1, _c1) = vision_blocking_request(vec![11; 32]);
        let (v2, _c2) = vision_blocking_request(vec![22; 32]);
        let (t1, _c3) = blocking_request(vec![33; 8]);
        p.0.lock().requests.extend([v1, v2, t1]);

        let first = drain_pending_requests_with_vision_slots(
            &p,
            &[],
            &[],
            &[],
            &FifoPolicy,
            8,
            &gate,
            true,
            1,
        );
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].prompt_tokens()[0], 11);
        assert_eq!(queued(&p), 2);

        let busy = vec![active_seq(ResponseSink::Blocking(None), 0)];
        let blocked = drain_pending_requests_with_vision_slots(
            &p,
            &busy,
            &[],
            &[],
            &FifoPolicy,
            8,
            &gate,
            true,
            1,
        );
        assert!(blocked.is_empty());

        let second = drain_pending_requests_with_vision_slots(
            &p,
            &[],
            &[],
            &[],
            &FifoPolicy,
            8,
            &gate,
            true,
            1,
        );
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].prompt_tokens()[0], 22);

        let text = drain_pending_requests_with_vision_slots(
            &p,
            &[],
            &[],
            &[],
            &FifoPolicy,
            8,
            &gate,
            true,
            1,
        );
        assert_eq!(text.len(), 1);
        assert!(!text[0].has_images());
        assert_eq!(text[0].prompt_tokens()[0], 33);
        assert_eq!(queued(&p), 0);
    }

    #[test]
    fn vision_drain_with_two_slots_admits_pair_and_holds_third_until_slot_frees() {
        let p = pending();
        let gate = super::super::queue_gate::QueueGate::new();
        let (v1, _c1) = vision_blocking_request(vec![101; 32]);
        let (v2, _c2) = vision_blocking_request(vec![102; 32]);
        let (v3, _c3) = vision_blocking_request(vec![103; 32]);
        let (t1, _c4) = blocking_request(vec![104; 8]);
        p.0.lock().requests.extend([v1, v2, v3, t1]);

        // 1. Idle queue admits 2 concurrent vision requests, holding v3 and t1.
        let batch1 = drain_pending_requests_with_vision_slots(
            &p,
            &[],
            &[],
            &[],
            &FifoPolicy,
            8,
            &gate,
            true,
            2,
        );
        let ids1: Vec<u32> = batch1.iter().map(|r| r.prompt_tokens()[0]).collect();
        assert_eq!(ids1, vec![101, 102]);
        assert!(batch1.iter().all(InferenceRequest::has_images));
        assert_eq!(queued(&p), 2, "v3 and t1 remain queued");

        // 2. While 2 sequences are in flight, v3 is held (and t1 cannot leapfrog).
        let two_active = vec![
            active_seq(ResponseSink::Blocking(None), 0),
            active_seq(ResponseSink::Blocking(None), 1),
        ];
        let held_active = drain_pending_requests_with_vision_slots(
            &p,
            &two_active,
            &[],
            &[],
            &FifoPolicy,
            8,
            &gate,
            true,
            2,
        );
        assert!(held_active.is_empty());

        let one_active = vec![active_seq(ResponseSink::Blocking(None), 0)];
        let one_prefill = vec![crate::scheduler::test_fixtures::prefill_in_progress(
            ResponseSink::Blocking(None),
        )];
        let held_mixed = drain_pending_requests_with_vision_slots(
            &p,
            &one_active,
            &one_prefill,
            &[],
            &FifoPolicy,
            8,
            &gate,
            true,
            2,
        );
        assert!(held_mixed.is_empty());

        // 3. Once one slot frees (in_flight == 1), v3 is admitted without mixing t1.
        let batch2 = drain_pending_requests_with_vision_slots(
            &p,
            &one_active,
            &[],
            &[],
            &FifoPolicy,
            8,
            &gate,
            true,
            2,
        );
        let ids2: Vec<u32> = batch2.iter().map(|r| r.prompt_tokens()[0]).collect();
        assert_eq!(ids2, vec![103]);
        assert!(batch2[0].has_images());
        assert_eq!(queued(&p), 1, "t1 remains queued behind v3");

        // 4. Trailing text request drains once vision head-of-line clears.
        let batch3 = drain_pending_requests_with_vision_slots(
            &p,
            &[],
            &[],
            &[],
            &FifoPolicy,
            8,
            &gate,
            true,
            2,
        );
        assert_eq!(batch3.len(), 1);
        assert!(!batch3[0].has_images());
        assert_eq!(batch3[0].prompt_tokens()[0], 104);
        assert_eq!(queued(&p), 0);
    }

    #[test]
    fn drain_does_not_deadlock_on_empty_pending_when_swapped_seqs_exist() {
        let m = model::recording();
        m.free_blocks
            .store(16, std::sync::atomic::Ordering::Relaxed);
        let dir = tempfile::tempdir().expect("spill tempdir");
        let mut spill = KvSpillManager::new(dir.path().join("swap"), 1 << 20).expect("spill");
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        let mut seq0 = active_seq(ResponseSink::Blocking(Some(tx)), 0);
        seq0.seq.tokens = vec![3, 5, 8];
        seq0.seq.seq_len = 3;
        seq0.seq.block_table = vec![0, 1];
        let mut active = vec![seq0];
        let swapped_seq = swap_out_sequence(&m, &mut active, 0, &mut spill).expect("swap out");
        assert!(active.is_empty());

        // Pending queue is empty and open; with a swapped sequence waiting,
        // `drain_pending_requests_for_tick` MUST return immediately rather than
        // blocking forever on `cv.wait`.
        let p = pending();
        let mut swapped = vec![swapped_seq];
        let drained =
            drain_pending_requests_for_tick(&p, &[], &[], &swapped, &FifoPolicy, 8, false);
        assert!(drained.is_empty());

        // Resuming restores the sequence into `active` cleanly.
        resume_swapped_sequences(
            &m,
            &mut active,
            &[],
            &mut swapped,
            Some(&mut spill),
            8,
            false,
            None,
            None,
        );
        assert_eq!(active.len(), 1);
        assert!(swapped.is_empty());
        assert_eq!(spill.used_bytes(), 0);
        assert!(rx.try_recv().is_err(), "resumed seq stays live");
    }

    #[test]
    fn shutdown_and_expiry_deliver_errors_and_delete_spill_files_for_swapped_seqs() {
        let m = model::recording();
        let dir = tempfile::tempdir().expect("spill tempdir");
        let mut spill = KvSpillManager::new(dir.path().join("swap"), 1 << 20).expect("spill");

        // 1. Shutdown error delivery.
        let (tx_shut, mut rx_shut) = tokio::sync::oneshot::channel();
        let mut active_shut = vec![active_seq(ResponseSink::Blocking(Some(tx_shut)), 0)];
        let mut sw_shut = swap_out_sequence(&m, &mut active_shut, 0, &mut spill).expect("swap out");
        let _ = spill.remove_file(sw_shut.swap_id);
        terminate_swapped_seq_on_shutdown(&mut sw_shut);
        let err = match rx_shut
            .try_recv()
            .expect("shutdown must deliver error to swapped sink")
        {
            Ok(_) => panic!("expected error"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("Scheduler stopped"), "{err:#}");

        // 2. Expired swapped entry is pruned with error delivery and spill cleanup.
        let (tx_exp, mut rx_exp) = tokio::sync::mpsc::channel(4);
        let mut active_exp = vec![active_seq(ResponseSink::Streaming(tx_exp), 1)];
        active_exp[0].timeout_at = Some(
            Instant::now()
                .checked_sub(Duration::from_secs(1))
                .unwrap_or_else(Instant::now),
        );
        let sw_exp = swap_out_sequence(&m, &mut active_exp, 0, &mut spill).expect("swap out");
        let swap_path = dir
            .path()
            .join("swap")
            .join(format!("swap_{}.bin", sw_exp.swap_id));
        assert!(swap_path.exists(), "spill file should exist before prune");
        let mut active = Vec::new();
        let mut swapped = vec![sw_exp];
        resume_swapped_sequences(
            &m,
            &mut active,
            &[],
            &mut swapped,
            Some(&mut spill),
            8,
            false,
            None,
            None,
        );
        assert!(active.is_empty());
        assert!(swapped.is_empty());
        assert!(
            !swap_path.exists(),
            "expired swapped spill file must be deleted"
        );
        assert!(matches!(
            rx_exp.try_recv(),
            Ok(StreamEvent::Error(msg)) if msg.contains("timed out")
        ));
    }

    #[test]
    fn resume_swapped_sequences_counts_prefilling_toward_max_batch_size() {
        let m = model::recording();
        let dir = tempfile::tempdir().expect("spill tempdir");
        let mut spill = KvSpillManager::new(dir.path().join("swap"), 1 << 20).expect("spill");
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        let mut seq0 = active_seq(ResponseSink::Blocking(Some(tx)), 0);
        seq0.seq.tokens = vec![3, 5, 8];
        seq0.seq.seq_len = 3;
        seq0.seq.block_table = vec![0, 1];
        let mut active = vec![seq0];
        let swapped_seq = swap_out_sequence(&m, &mut active, 0, &mut spill).expect("swap out");
        let mut swapped = vec![swapped_seq];
        let prefilling = vec![prefill_in_progress(ResponseSink::Blocking(None))];

        // With `max_batch_size == 1` and 1 sequence already in `prefilling`,
        // `resume_swapped_sequences` must NOT pop or allocate for the swapped seq.
        resume_swapped_sequences(
            &m,
            &mut active,
            &prefilling,
            &mut swapped,
            Some(&mut spill),
            1,
            false,
            None,
            None,
        );
        assert!(active.is_empty(), "must not exceed max_batch_size");
        assert_eq!(swapped.len(), 1, "swapped sequence must remain queued");
        assert!(
            rx.try_recv().is_err(),
            "swapped sequence must not be destroyed when prefilling occupies batch capacity"
        );
    }
}
