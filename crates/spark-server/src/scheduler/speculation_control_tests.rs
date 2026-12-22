// SPDX-License-Identifier: AGPL-3.0-only

use super::{speculation_routes, target_only_receipt};

#[test]
fn global_control_disables_dspark_like_internal_spec_with_trait_default() {
    // Dsv41Model advertises internal speculation but does not carry the
    // TransformerModel-only last-K control field.  The server-owned bool must
    // still disable its scheduler route.
    assert_eq!(speculation_routes(true, true, false, false), (false, false));
}

#[test]
fn global_control_disables_loaded_qwen_proposer_route() {
    assert_eq!(speculation_routes(true, false, true, true), (false, false));
}

#[test]
fn admitted_routes_are_unchanged_when_control_is_clear() {
    assert_eq!(speculation_routes(false, true, false, false), (true, false));
    assert_eq!(speculation_routes(false, false, true, true), (false, true));
}

#[test]
fn target_only_scheduler_logs_the_ordinary_path_receipt() {
    // FLUX_DISABLE_SPECULATION=1 / FLUX_SPEC_MODE=none: no proposer is built.
    assert_eq!(
        target_only_receipt(false, 0, false, false).as_deref(),
        Some(
            "SPECULATION_CONTROL_RECEIPT schema=1 control=unloaded proposer_loaded=false scheduler_path=ordinary-target-only use_mtp=false num_drafts=0"
        )
    );
    // ATLAS_DISABLE_SPECULATION=1 with the proposer still loaded.
    let (internal, mtp) = speculation_routes(true, false, true, true);
    let receipt = target_only_receipt(internal, usize::from(mtp), true, true).unwrap();
    assert!(
        receipt
            .contains("control=disabled proposer_loaded=true scheduler_path=ordinary-target-only")
    );
    assert!(
        target_only_receipt(false, 0, true, false)
            .unwrap()
            .contains("control=not-requested")
    );
}

#[test]
fn speculating_schedulers_log_no_target_only_receipt() {
    assert_eq!(target_only_receipt(false, 4, true, false), None);
    assert_eq!(target_only_receipt(true, 0, false, false), None);
}

#[test]
fn select_gate_arm_swaps_proposer_state_on_both_active_and_prefilling() {
    use std::any::Any;
    use std::sync::atomic::Ordering;

    use spark_model::speculative::ProposerState;

    use super::mtp_gate::{ArmSpec, PROPOSER_ARM_ALT};
    use super::select_gate_arm;
    use super::test_fixtures::{active_seq, model, prefill_in_progress};
    use super::types::ResponseSink;

    struct DummyProposerState(u32);
    impl ProposerState for DummyProposerState {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    let m = model::recording();
    m.batched_k5.store(true, Ordering::SeqCst);

    let mut active = vec![active_seq(ResponseSink::Blocking(None), 0)];
    active[0].seq.proposer_state = Some(Box::new(DummyProposerState(10)));
    active[0].seq.proposer_state_alt = Some(Box::new(DummyProposerState(20)));

    let mut prefilling = vec![prefill_in_progress(ResponseSink::Blocking(None))];
    prefilling[0].seq.proposer_state = Some(Box::new(DummyProposerState(30)));
    prefilling[0].seq.proposer_state_alt = Some(Box::new(DummyProposerState(40)));

    let alt_arm = ArmSpec::spec("alt", PROPOSER_ARM_ALT, 0, 4);
    select_gate_arm(&m, &mut active, &mut prefilling, alt_arm).expect("arm switch succeeds");

    assert_eq!(
        active[0]
            .seq
            .proposer_state
            .as_deref()
            .and_then(|s| s.as_any().downcast_ref::<DummyProposerState>())
            .map(|s| s.0),
        Some(20)
    );
    assert_eq!(
        active[0]
            .seq
            .proposer_state_alt
            .as_deref()
            .and_then(|s| s.as_any().downcast_ref::<DummyProposerState>())
            .map(|s| s.0),
        Some(10)
    );
    assert_eq!(
        prefilling[0]
            .seq
            .proposer_state
            .as_deref()
            .and_then(|s| s.as_any().downcast_ref::<DummyProposerState>())
            .map(|s| s.0),
        Some(40),
        "prefilling sequence must swap proposer_state in lockstep with model arm switch"
    );
    assert_eq!(
        prefilling[0]
            .seq
            .proposer_state_alt
            .as_deref()
            .and_then(|s| s.as_any().downcast_ref::<DummyProposerState>())
            .map(|s| s.0),
        Some(30)
    );
}

#[test]
fn fail_closed_deterministic_batch_tick_drains_swapped_sequences() {
    use super::fail_closed_deterministic_batch_tick;
    use super::lifecycle::swap_out_sequence;
    use super::test_fixtures::{active_seq, model};
    use super::types::ResponseSink;
    use spark_model::layers::deterministic_batch::DeterministicBatchEnvError;
    use spark_runtime::kv_spill::KvSpillManager;

    let m = model::recording();
    let dir = tempfile::tempdir().expect("spill tempdir");
    let mut spill = KvSpillManager::new(dir.path().join("swap"), 1 << 20).expect("spill");
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    let mut active = vec![active_seq(ResponseSink::Blocking(Some(tx)), 0)];
    let swapped_seq = swap_out_sequence(&m, &mut active, 0, &mut spill).expect("swap out");
    let mut swapped = vec![swapped_seq];
    let mut prefilling = Vec::new();
    let err = DeterministicBatchEnvError::InvalidValue("bogus".to_owned());

    fail_closed_deterministic_batch_tick(
        &m,
        Vec::new(),
        &mut prefilling,
        &mut active,
        &mut swapped,
        Some(&mut spill),
        0,
        &err,
    );

    assert!(
        swapped.is_empty(),
        "swapped sequences must be drained fail-closed"
    );
    assert_eq!(
        spill.used_bytes(),
        0,
        "spill files must be removed on fail-closed"
    );
    assert!(
        matches!(rx.try_recv(), Ok(Err(e)) if e.to_string().contains("bogus")),
        "swapped sequence sink must receive the deterministic-batch error"
    );
}
