// SPDX-License-Identifier: AGPL-3.0-only

//! Per-iteration helpers used by `scheduler::run`:
//!   • install_high_speed_swap — orchestrator install after CUDA bind
//!   • drain_pending_requests — pop policy-selected reqs off the queue
//!   • retire_finished_sequences — swap_remove + slot compaction

use parking_lot::{Condvar, Mutex};
use spark_model::traits::Model;
use std::sync::Arc;

use super::*;
use crate::api::InferenceRequest;
use crate::scheduling_policy::{ActiveSeqTiming, PendingRequestInfo, SchedulingPolicy};

/// Install --high-speed-swap orchestrator after bind_gpu_to_thread.
pub(super) fn install_high_speed_swap(
    model: &dyn Model,
    cfg: Option<spark_storage::HighSpeedSwapConfig>,
) {
    let Some(cfg) = cfg else { return };
    match model.high_speed_swap_dims() {
        Some(dims) => {
            tracing::info!(
                "--high-speed-swap installing: dir={}, scratch={} blocks, qd={}, rank={}, \
                 model: {} layers × {}/{} (q/kv) heads × hd={}, bs={}, max_blocks={}",
                cfg.dir.display(),
                cfg.resident_blocks,
                cfg.qd,
                cfg.rank,
                dims.num_layers,
                dims.num_q_heads,
                dims.num_kv_heads,
                dims.head_dim,
                dims.block_size,
                dims.max_blocks_per_layer,
            );
            // Use the model's default stream (cuMemcpyHtoDAsync(stream=0))
            // for orchestrator setup. The hot-path API takes its own stream.
            if let Err(e) = spark_storage::install_local(0, cfg, dims) {
                tracing::error!("--high-speed-swap install failed: {e:#}");
            } else {
                tracing::info!("--high-speed-swap orchestrator installed on scheduler thread");
                if let Ok(raw) = std::env::var("ATLAS_HIGH_SPEED_SWAP_REPLACE") {
                    let trimmed = raw.trim();
                    if !trimmed.is_empty()
                        && trimmed != "0"
                        && !trimmed.eq_ignore_ascii_case("false")
                    {
                        tracing::warn!(
                            value = trimmed,
                            "ATLAS_HIGH_SPEED_SWAP_REPLACE is not implemented and is ignored."
                        );
                    }
                }
            }
        }
        None => {
            tracing::warn!(
                "--high-speed-swap requested but model does not expose high_speed_swap_dims; \
                 orchestrator NOT installed"
            );
        }
    }
}

/// Depth of the scheduler-side pending queue before the receiver thread
/// stops draining the tokio request channel. `ATLAS_PENDING_QUEUE_CAP`
/// overrides; the default keeps a few batches' worth of work queued so a
/// burst still pipelines, while an abandoned-client flood cannot grow host
/// memory without bound (each queued request owns its prompt tokens and
/// image pixels).
pub(super) fn pending_queue_cap(max_batch_size: usize) -> usize {
    pending_queue_cap_with(
        std::env::var("ATLAS_PENDING_QUEUE_CAP").ok().as_deref(),
        max_batch_size,
    )
}

fn pending_queue_cap_with(override_var: Option<&str>, max_batch_size: usize) -> usize {
    let default = max_batch_size.saturating_mul(4).max(32);
    override_var
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// Receiver thread: blocks on the tokio request channel and hands each
/// request to the scheduler through the pending queue + condvar.
///
/// Bounded: the tokio channel is sized `max_num_seqs`, but this thread used
/// to drain it into an unbounded `Vec` immediately, so the bound never
/// applied — every HTTP request was accepted and parked here forever (prompt
/// tokens, image pixels, grammar specs and all) with no backpressure on
/// `request_tx.send().await`. Parking here while the queue holds `cap`
/// requests lets the tokio channel fill, which is what finally makes the
/// handlers return overload from their nonblocking admission attempt.
/// `drain_pending_requests` wakes this thread when it takes requests; both
/// waiter kinds share the condvar, hence `notify_all`.
pub(super) fn spawn_request_receiver(
    request_rx: tokio::sync::mpsc::Receiver<InferenceRequest>,
    pending: Arc<(Mutex<PendingQueue>, Condvar)>,
    cap: usize,
) -> request_receiver::RequestReceiver {
    request_receiver::RequestReceiver::spawn(request_rx, pending, cap)
}

fn push_pending_bounded(
    pending: &(Mutex<PendingQueue>, Condvar),
    req: InferenceRequest,
    cap: usize,
) -> Option<InferenceRequest> {
    let (mtx, cv) = pending;
    let mut g = mtx.lock();
    while g.requests.len() >= cap && !g.closed {
        cv.wait(&mut g);
    }
    if g.closed {
        return Some(req);
    }
    super::admission::record_pending_enqueued(&req, Instant::now());
    g.requests.push(req);
    crate::metrics::compat_metrics::set_waiting_count(g.requests.len());
    drop(g);
    cv.notify_all();
    None
}

#[path = "request_receiver.rs"]
mod request_receiver;

fn burst_gather_quiet_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        if let Ok(raw) = std::env::var("ATLAS_SCHED_BURST_GATHER_MS")
            && let Ok(parsed) = raw.parse::<u64>()
        {
            return parsed;
        }
        if std::env::var("ATLAS_QWEN4_VERIFY_FAST_HOST")
            .ok()
            .as_deref()
            == Some("1")
        {
            8
        } else {
            0
        }
    })
}

/// Default concurrent vision-request slot limit (solo FIFO barrier, zero extra VRAM).
const DEFAULT_VISION_MAX_SLOTS: usize = 1;
/// Upper bound for `ATLAS_VISION_MAX_SLOTS`.
const MAX_VISION_MAX_SLOTS: usize = 8;

/// Parse `ATLAS_VISION_MAX_SLOTS`, defaulting to `1`, clamping valid positive
/// integers to `1..=8`, and failing closed to `1` on invalid or zero values.
#[must_use]
pub(crate) fn parse_vision_max_slots(raw: Option<&str>) -> usize {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_VISION_MAX_SLOTS;
    };
    match trimmed.parse::<usize>() {
        Ok(n) if n >= DEFAULT_VISION_MAX_SLOTS => n.min(MAX_VISION_MAX_SLOTS),
        _ => DEFAULT_VISION_MAX_SLOTS,
    }
}

/// Read `ATLAS_VISION_MAX_SLOTS` from the process environment (default `1`,
/// clamped to `1..=8`, fail-closed to `1` on invalid values).
#[must_use]
pub(crate) fn vision_max_slots_from_env() -> usize {
    parse_vision_max_slots(std::env::var("ATLAS_VISION_MAX_SLOTS").ok().as_deref())
}

/// Drain pending request queue and policy-select prefills to start.
#[cfg(test)]
pub(super) fn drain_pending_requests(
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
) -> Vec<InferenceRequest> {
    drain_pending_requests_for_tick(
        pending,
        active,
        prefilling,
        &[],
        policy,
        max_batch_size,
        false,
    )
}

/// Drain pending request queue using the same `ATLAS_PREFILL_SRPT` default
/// resolution as in-flight continuation (`interleave_active` defaults SRPT on).
pub(super) fn drain_pending_requests_for_tick(
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    swapped: &[SwappedSeq],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
    interleave_active: bool,
) -> Vec<InferenceRequest> {
    drain_pending_requests_with_vision_slots(
        pending,
        active,
        prefilling,
        swapped,
        policy,
        max_batch_size,
        &super::queue_gate::QUEUE_GATE,
        interleave_active,
        vision_max_slots_from_env(),
    )
}

#[cfg(test)]
pub(super) fn drain_pending_requests_with_gate(
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
    gate: &super::queue_gate::QueueGate,
) -> Vec<InferenceRequest> {
    drain_pending_requests_with_gate_and_srpt(
        pending,
        active,
        prefilling,
        policy,
        max_batch_size,
        gate,
        false,
    )
}

#[cfg_attr(not(test), allow(dead_code))]
fn drain_pending_requests_with_gate_and_srpt(
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
    gate: &super::queue_gate::QueueGate,
    interleave_active: bool,
) -> Vec<InferenceRequest> {
    drain_pending_requests_with_vision_slots(
        pending,
        active,
        prefilling,
        &[],
        policy,
        max_batch_size,
        gate,
        interleave_active,
        DEFAULT_VISION_MAX_SLOTS,
    )
}

/// Stable identity of a queued [`InferenceRequest`] without altering
/// `PendingQueue`'s struct layout. Pairing [`super::admission::PendingEnqueueKey`]
/// with the monotonic enqueue timestamp prevents pointer-reuse ABA between the
/// lock-free SLO peek and the final removal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingRequestId {
    key: super::admission::PendingEnqueueKey,
    enqueued_at: Option<Instant>,
}

impl PendingRequestId {
    pub(super) fn from_request(req: &InferenceRequest) -> Self {
        Self {
            key: super::admission::pending_enqueue_key(req),
            enqueued_at: super::admission::lookup_pending_enqueued(req),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PeekedPendingCandidate {
    candidate: super::prefill_slo::Candidate,
    id: PendingRequestId,
}

fn pending_srpt_candidates(requests: &[InferenceRequest]) -> Vec<(u64, usize)> {
    requests
        .iter()
        .map(|req| {
            let key = super::prefill_slo::prefill_srpt::pending_wait_key(
                req.prompt_tokens().as_ptr() as usize,
                req.prompt_len(),
            );
            (key, req.prompt_len())
        })
        .collect()
}

/// Non-mutating pending-queue selector mirroring [`select_pending_with_srpt`].
fn peek_pending_with_srpt(
    policy: &dyn SchedulingPolicy,
    requests: &[InferenceRequest],
    infos: &[PendingRequestInfo],
    cap: usize,
    idle_drain: bool,
    srpt_cfg: super::prefill_slo::prefill_srpt::SrptConfig,
    tracker: Option<&super::prefill_slo::prefill_srpt::SrptWaitTracker>,
) -> Vec<usize> {
    if srpt_cfg.enabled && (idle_drain || requests.len() > 1) {
        let candidates = pending_srpt_candidates(requests);
        return match tracker {
            Some(local) => local.peek_pending_order(srpt_cfg, &candidates, cap),
            None => {
                super::prefill_slo::prefill_srpt::peek_pending_indices(srpt_cfg, &candidates, cap)
            }
        };
    }
    policy.select_prefills(infos, cap)
}

fn commit_pending_srpt_selection(
    srpt_cfg: super::prefill_slo::prefill_srpt::SrptConfig,
    requests: &[InferenceRequest],
    selected: &[usize],
    tracker: Option<&mut super::prefill_slo::prefill_srpt::SrptWaitTracker>,
) {
    let candidates = pending_srpt_candidates(requests);
    match tracker {
        Some(local) => local.commit_pending_selection(srpt_cfg, &candidates, selected),
        None => super::prefill_slo::prefill_srpt::commit_pending_selection(
            srpt_cfg,
            &candidates,
            selected,
        ),
    }
}

/// Non-mutating peek of the next pending prompt index for PLE queue prefetch
/// when `ATLAS_PREFILL_SRPT_SLO_ALIGN=1` is active.
#[must_use]
pub(super) fn peek_next_pending_prompt_index(
    requests: &[InferenceRequest],
    policy: &dyn SchedulingPolicy,
    active_len: usize,
    prefilling_len: usize,
    interleave_active: bool,
) -> Option<usize> {
    if requests.is_empty() {
        return None;
    }
    if requests[0].has_images() {
        return Some(0);
    }
    let text_prefix_len = requests
        .iter()
        .position(InferenceRequest::has_images)
        .unwrap_or(requests.len());
    let text_requests = &requests[..text_prefix_len];
    let infos: Vec<PendingRequestInfo> = text_requests
        .iter()
        .enumerate()
        .map(|(i, req)| PendingRequestInfo {
            prompt_len: req.prompt_len(),
            index: i,
        })
        .collect();
    let srpt_cfg = super::prefill_slo::prefill_srpt::SrptConfig::from_env(interleave_active);
    let idle_drain = active_len == 0 && prefilling_len == 0;
    peek_pending_with_srpt(policy, text_requests, &infos, 1, idle_drain, srpt_cfg, None)
        .first()
        .copied()
}

/// Phase 1 of an aligned SLO tick: acquire `pending`, prune dead entries,
/// perform a non-mutating peek of the next admissible request, record its
/// stable identity, and release `pending` BEFORE `plan_tick` runs.
#[allow(clippy::too_many_arguments)]
fn peek_pending_candidate_for_tick(
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    swapped: &[SwappedSeq],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
    vision_in_flight: bool,
    gate: &super::queue_gate::QueueGate,
    srpt_cfg: super::prefill_slo::prefill_srpt::SrptConfig,
    max_vision_slots: usize,
    tracker: Option<&super::prefill_slo::prefill_srpt::SrptWaitTracker>,
) -> Option<PeekedPendingCandidate> {
    let (ref mtx, ref cv) = **pending;
    let mut g = mtx.lock();
    let pruned = super::admission::prune_dead_pending_requests(&mut g.requests, Instant::now());
    if pruned > 0 {
        gate.leave(pruned);
        cv.notify_all();
    }
    if vision_in_flight || g.requests.is_empty() {
        return None;
    }
    let timings: Vec<ActiveSeqTiming> = active
        .iter()
        .map(|a| ActiveSeqTiming {
            last_token_time: a.last_token_time,
        })
        .collect();
    if !policy.should_prefill(&timings) {
        return None;
    }
    let in_flight = active.len() + prefilling.len();
    let cap_hint = max_batch_size.saturating_sub(in_flight);
    if cap_hint == 0 {
        return None;
    }
    let max_vision_slots = max_vision_slots.clamp(DEFAULT_VISION_MAX_SLOTS, MAX_VISION_MAX_SLOTS);
    let chosen_idx = if g.requests[0].has_images() {
        if max_vision_slots <= 1 {
            (active.is_empty() && prefilling.is_empty() && swapped.is_empty()).then_some(0)
        } else {
            (max_vision_slots.saturating_sub(in_flight).min(cap_hint) > 0).then_some(0)
        }
    } else {
        let text_prefix_len = g
            .requests
            .iter()
            .position(InferenceRequest::has_images)
            .unwrap_or(g.requests.len());
        let text_requests = &g.requests[..text_prefix_len];
        let infos: Vec<PendingRequestInfo> = text_requests
            .iter()
            .enumerate()
            .map(|(i, req)| PendingRequestInfo {
                prompt_len: req.prompt_len(),
                index: i,
            })
            .collect();
        let idle_drain = active.is_empty() && prefilling.is_empty();
        peek_pending_with_srpt(
            policy,
            text_requests,
            &infos,
            cap_hint,
            idle_drain,
            srpt_cfg,
            tracker,
        )
        .first()
        .copied()
    }?;
    let req = g.requests.get(chosen_idx)?;
    Some(PeekedPendingCandidate {
        candidate: super::prefill_slo::Candidate {
            offset: 0,
            remaining: req.prompt_len(),
        },
        id: PendingRequestId::from_request(req),
    })
}

/// Phase 3 of an aligned SLO tick: remove the exact `pinned_target` by ID (or
/// fall through to normal drain when no single-request SLO target was pinned).
///
/// If `pinned_target` disappeared between Phase 1 and Phase 3 (e.g. concurrent
/// cancellation), returns an empty batch without falling back to a different
/// request so the caller can clear the stale SLO plan cleanly.
#[allow(clippy::too_many_arguments)]
fn drain_pending_requests_with_target(
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    swapped: &[SwappedSeq],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
    gate: &super::queue_gate::QueueGate,
    srpt_cfg: super::prefill_slo::prefill_srpt::SrptConfig,
    max_vision_slots: usize,
    pinned_target: Option<PendingRequestId>,
    tracker: Option<&mut super::prefill_slo::prefill_srpt::SrptWaitTracker>,
) -> (Vec<InferenceRequest>, bool) {
    let Some(target_id) = pinned_target else {
        let drained = drain_pending_requests_with_vision_slots_and_srpt_cfg(
            pending,
            active,
            prefilling,
            swapped,
            policy,
            max_batch_size,
            gate,
            srpt_cfg,
            max_vision_slots,
            tracker,
        );
        let has_remaining = !pending.0.lock().requests.is_empty();
        return (drained, has_remaining);
    };

    let (ref mtx, ref cv) = **pending;
    let mut g = mtx.lock();
    let pruned = super::admission::prune_dead_pending_requests(&mut g.requests, Instant::now());
    if pruned > 0 {
        gate.leave(pruned);
        cv.notify_all();
    }

    let timings: Vec<ActiveSeqTiming> = active
        .iter()
        .map(|a| ActiveSeqTiming {
            last_token_time: a.last_token_time,
        })
        .collect();
    let in_flight = active.len() + prefilling.len();
    if g.requests.is_empty() || !policy.should_prefill(&timings) {
        crate::metrics::compat_metrics::set_scheduler_counts(in_flight, g.requests.len());
        return (Vec::new(), !g.requests.is_empty());
    }

    let cap = max_batch_size.saturating_sub(in_flight);
    if cap == 0 {
        crate::metrics::compat_metrics::set_scheduler_counts(in_flight, g.requests.len());
        return (Vec::new(), !g.requests.is_empty());
    }

    let Some(target_pos) = g
        .requests
        .iter()
        .position(|req| PendingRequestId::from_request(req) == target_id)
    else {
        crate::metrics::compat_metrics::set_scheduler_counts(in_flight, g.requests.len());
        return (Vec::new(), !g.requests.is_empty());
    };

    let max_vision_slots = max_vision_slots.clamp(DEFAULT_VISION_MAX_SLOTS, MAX_VISION_MAX_SLOTS);
    let selected = if g.requests[0].has_images() {
        if max_vision_slots <= 1 {
            if target_pos == 0 && active.is_empty() && prefilling.is_empty() && swapped.is_empty() {
                vec![0]
            } else {
                crate::metrics::compat_metrics::set_scheduler_counts(in_flight, g.requests.len());
                return (Vec::new(), !g.requests.is_empty());
            }
        } else {
            let vision_headroom = max_vision_slots.saturating_sub(in_flight).min(cap);
            let vision_prefix_len = g
                .requests
                .iter()
                .position(|req| !req.has_images())
                .unwrap_or(g.requests.len());
            if vision_headroom == 0 || target_pos >= vision_prefix_len {
                crate::metrics::compat_metrics::set_scheduler_counts(in_flight, g.requests.len());
                return (Vec::new(), !g.requests.is_empty());
            }
            let mut picks = Vec::with_capacity(vision_headroom.min(vision_prefix_len));
            picks.push(target_pos);
            for idx in 0..vision_prefix_len {
                if picks.len() >= vision_headroom {
                    break;
                }
                if idx != target_pos {
                    picks.push(idx);
                }
            }
            picks
        }
    } else {
        let text_prefix_len = g
            .requests
            .iter()
            .position(InferenceRequest::has_images)
            .unwrap_or(g.requests.len());
        if target_pos >= text_prefix_len {
            crate::metrics::compat_metrics::set_scheduler_counts(in_flight, g.requests.len());
            return (Vec::new(), !g.requests.is_empty());
        }
        let text_requests = &g.requests[..text_prefix_len];
        let idle_drain = active.is_empty() && prefilling.is_empty();
        let mut picks = Vec::with_capacity(cap.min(text_prefix_len));
        picks.push(target_pos);
        if cap > 1 && text_prefix_len > 1 {
            let infos: Vec<PendingRequestInfo> = text_requests
                .iter()
                .enumerate()
                .map(|(i, req)| PendingRequestInfo {
                    prompt_len: req.prompt_len(),
                    index: i,
                })
                .collect();
            let ranked = peek_pending_with_srpt(
                policy,
                text_requests,
                &infos,
                cap,
                idle_drain,
                srpt_cfg,
                tracker.as_deref(),
            );
            for idx in ranked {
                if picks.len() >= cap {
                    break;
                }
                if idx != target_pos {
                    picks.push(idx);
                }
            }
        }
        if srpt_cfg.enabled && (idle_drain || text_prefix_len > 1) {
            commit_pending_srpt_selection(srpt_cfg, text_requests, &picks, tracker);
        }
        picks
    };

    let mut remove_indices = selected.clone();
    remove_indices.sort_unstable_by(|a, b| b.cmp(a));
    let mut taken: Vec<(usize, InferenceRequest)> = Vec::with_capacity(selected.len());
    for idx in remove_indices {
        taken.push((idx, g.requests.remove(idx)));
    }

    let mut result = Vec::with_capacity(selected.len());
    for &sel_idx in &selected {
        if let Some(pos) = taken.iter().position(|(i, _)| *i == sel_idx) {
            let (_, req) = taken.swap_remove(pos);
            result.push(req);
        }
    }
    crate::metrics::compat_metrics::set_scheduler_counts(in_flight, g.requests.len());
    if !result.is_empty() {
        cv.notify_all();
    }
    (result, !g.requests.is_empty())
}

/// Plan one SLO tick and drain pending requests with aligned candidate
/// selection (`ATLAS_PREFILL_SRPT_SLO_ALIGN=1`).
///
/// Lock discipline: `pending.0` is never held across `slo_interleave.plan_tick`
/// or `drain_pending_requests_with_target`. `plan_tick` runs exactly once per
/// tick; if the pinned pending request vanished before removal, returns empty
/// and clears the stale SLO decision instead of falling back to another prompt.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_and_drain_for_tick_aligned(
    slo_interleave: &mut super::prefill_slo::SloRuntime,
    legacy_tick: Option<&super::prefill_interleave::TickPlan>,
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    swapped: &[SwappedSeq],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
    vision_in_flight: bool,
    prefill_sees_active: bool,
    prefill_chunk_with_active_decode: Option<usize>,
    tick_chunk_tokens: usize,
    single_chunk_required: bool,
) -> (super::prefill_slo::TickPlan, Vec<InferenceRequest>) {
    let srpt_cfg = super::prefill_slo::prefill_srpt::SrptConfig::from_env(slo_interleave.engaged());
    plan_and_drain_for_tick_aligned_inner(
        slo_interleave,
        legacy_tick,
        pending,
        active,
        prefilling,
        swapped,
        policy,
        max_batch_size,
        vision_in_flight,
        prefill_sees_active,
        prefill_chunk_with_active_decode,
        tick_chunk_tokens,
        single_chunk_required,
        &super::queue_gate::QUEUE_GATE,
        srpt_cfg,
        vision_max_slots_from_env(),
        None,
        || {},
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_and_drain_for_tick_aligned_inner(
    slo_interleave: &mut super::prefill_slo::SloRuntime,
    legacy_tick: Option<&super::prefill_interleave::TickPlan>,
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    swapped: &[SwappedSeq],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
    vision_in_flight: bool,
    prefill_sees_active: bool,
    prefill_chunk_with_active_decode: Option<usize>,
    tick_chunk_tokens: usize,
    single_chunk_required: bool,
    gate: &super::queue_gate::QueueGate,
    srpt_cfg: super::prefill_slo::prefill_srpt::SrptConfig,
    max_vision_slots: usize,
    tracker: Option<&mut super::prefill_slo::prefill_srpt::SrptWaitTracker>,
    after_plan: impl FnOnce(),
) -> (super::prefill_slo::TickPlan, Vec<InferenceRequest>) {
    let (slo_candidate, pinned_target) = if !prefilling.is_empty() {
        let idx = if prefilling.len() > 1 && prefill_sees_active {
            super::phase_continue_prefills::peek_active_continue_index(prefilling, srpt_cfg)
        } else {
            0
        };
        let p = &prefilling[idx];
        (
            Some(super::prefill_slo::Candidate {
                offset: p.chunk_offset,
                remaining: p.prompt_tokens.len().saturating_sub(p.chunk_offset),
            }),
            None,
        )
    } else {
        let peeked = peek_pending_candidate_for_tick(
            pending,
            active,
            prefilling,
            swapped,
            policy,
            max_batch_size,
            vision_in_flight,
            gate,
            srpt_cfg,
            max_vision_slots,
            tracker.as_deref(),
        );
        (peeked.map(|p| p.candidate), peeked.map(|p| p.id))
    };

    let mut tick_plan = slo_interleave.plan_tick(
        slo_candidate,
        prefill_sees_active,
        prefill_chunk_with_active_decode,
        tick_chunk_tokens,
        single_chunk_required,
    );
    let admit_batch_cap = if vision_in_flight {
        0
    } else if slo_interleave.engaged()
        && prefilling.is_empty()
        && prefill_sees_active
        && pinned_target.is_none()
    {
        // Close the peek->drain arrival race while decoding under SLO: if no
        // request was admissible at Phase 1 (empty queue or `should_prefill`
        // false), admit nothing this tick so a fresh arrival waits for the
        // next tick's aligned SLO plan instead of entering unplanned at 512.
        0
    } else {
        match legacy_tick {
            Some(tick) => tick.drain_limit(max_batch_size, active.len(), prefilling.len()),
            None => tick_plan.admission_batch_cap(max_batch_size, active.len(), prefilling.len()),
        }
    };

    after_plan();

    let pinned_for_drain = tick_plan
        .plan
        .slo
        .is_some()
        .then_some(pinned_target)
        .flatten();
    let (new_reqs, has_remaining_pending) = drain_pending_requests_with_target(
        pending,
        active,
        prefilling,
        swapped,
        policy,
        admit_batch_cap,
        gate,
        srpt_cfg,
        max_vision_slots,
        pinned_for_drain,
        tracker,
    );
    if pinned_for_drain.is_some() && new_reqs.is_empty() {
        tick_plan.plan.slo = None;
        slo_interleave.clear_stale_decision(has_remaining_pending);
    }
    (tick_plan, new_reqs)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn drain_pending_requests_with_vision_slots(
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    swapped: &[SwappedSeq],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
    gate: &super::queue_gate::QueueGate,
    interleave_active: bool,
    max_vision_slots: usize,
) -> Vec<InferenceRequest> {
    let srpt_cfg = super::prefill_slo::prefill_srpt::SrptConfig::from_env(interleave_active);
    drain_pending_requests_with_vision_slots_and_srpt_cfg(
        pending,
        active,
        prefilling,
        swapped,
        policy,
        max_batch_size,
        gate,
        srpt_cfg,
        max_vision_slots,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn drain_pending_requests_with_vision_slots_and_srpt_cfg(
    pending: &Arc<(Mutex<PendingQueue>, Condvar)>,
    active: &[ActiveSeq],
    prefilling: &[PrefillInProgress],
    swapped: &[SwappedSeq],
    policy: &dyn SchedulingPolicy,
    max_batch_size: usize,
    gate: &super::queue_gate::QueueGate,
    srpt_cfg: super::prefill_slo::prefill_srpt::SrptConfig,
    max_vision_slots: usize,
    tracker: Option<&mut super::prefill_slo::prefill_srpt::SrptWaitTracker>,
) -> Vec<InferenceRequest> {
    let (ref mtx, ref cv) = **pending;
    let mut g = mtx.lock();
    if active.is_empty() && prefilling.is_empty() && swapped.is_empty() {
        // Block until signalled (no busy-wait, no polling).
        if g.requests.is_empty() {
            crate::metrics::compat_metrics::set_scheduler_counts(0, 0);
        }
        while g.requests.is_empty() && !g.closed {
            cv.wait(&mut g);
        }
        if g.closed && g.requests.is_empty() {
            crate::metrics::compat_metrics::set_scheduler_counts(0, 0);
            return Vec::new();
        }
        let quiet_ms = burst_gather_quiet_ms();
        if quiet_ms > 0
            && max_batch_size > 1
            && !g.closed
            && g.requests.len() < max_batch_size
            && !g.requests.iter().any(InferenceRequest::has_images)
        {
            let quiet = std::time::Duration::from_millis(quiet_ms);
            let mut deadline = Instant::now() + std::time::Duration::from_millis(quiet_ms * 5);
            let ingress_cap = Instant::now() + std::time::Duration::from_millis(quiet_ms * 20);
            while g.requests.len() < max_batch_size
                && !g.closed
                && !g.requests.iter().any(InferenceRequest::has_images)
            {
                let now = Instant::now();
                let in_flight = crate::metrics::in_flight_ingress();
                if in_flight > 0 && deadline < ingress_cap {
                    deadline =
                        (now + std::time::Duration::from_millis(quiet_ms * 5)).min(ingress_cap);
                }
                if now >= deadline {
                    break;
                }
                let prev_len = g.requests.len();
                let wait = quiet.min(deadline - now);
                let _ = cv.wait_for(&mut g, wait);
                if g.requests.len() == prev_len && crate::metrics::in_flight_ingress() == 0 {
                    break;
                }
            }
        }
    }

    // Prune disconnected, cancelled, retiring, or expired requests while
    // waiting — BEFORE `should_prefill` or `cap == 0` early returns — so
    // dead requests release host memory, `QUEUE_GATE` places, and
    // pending-queue headroom instead of starving live arrivals.
    let pruned = super::admission::prune_dead_pending_requests(&mut g.requests, Instant::now());
    if pruned > 0 {
        gate.leave(pruned);
        cv.notify_all();
    }

    // Ask policy whether to accept prefills this iteration.
    let timings: Vec<ActiveSeqTiming> = active
        .iter()
        .map(|a| ActiveSeqTiming {
            last_token_time: a.last_token_time,
        })
        .collect();

    if g.requests.is_empty() || !policy.should_prefill(&timings) {
        crate::metrics::compat_metrics::set_scheduler_counts(
            active.len() + prefilling.len(),
            g.requests.len(),
        );
        return Vec::new();
    }

    // Account for both active and in-progress prefilling sequences.
    let cap = max_batch_size.saturating_sub(active.len() + prefilling.len());
    if cap == 0 {
        crate::metrics::compat_metrics::set_scheduler_counts(
            active.len() + prefilling.len(),
            g.requests.len(),
        );
        return Vec::new();
    }

    // Vision embeddings are bounded by `max_vision_slots` (`ATLAS_VISION_MAX_SLOTS`,
    // default 1). At `max_vision_slots == 1`, image requests execute exclusively
    // (drain active/prefilling work first, admit solo, and hold later requests until
    // the vision turn finishes). When `max_vision_slots > 1`, admit up to
    // `max_vision_slots - in_flight` leading image requests without mixing text
    // and vision in the same drain batch.
    let max_vision_slots = max_vision_slots.clamp(DEFAULT_VISION_MAX_SLOTS, MAX_VISION_MAX_SLOTS);
    let in_flight = active.len() + prefilling.len();
    let selected = if g.requests[0].has_images() {
        if max_vision_slots <= 1 {
            if active.is_empty() && prefilling.is_empty() && swapped.is_empty() {
                vec![0]
            } else {
                crate::metrics::compat_metrics::set_scheduler_counts(in_flight, g.requests.len());
                return Vec::new();
            }
        } else {
            let vision_headroom = max_vision_slots.saturating_sub(in_flight).min(cap);
            if vision_headroom == 0 {
                crate::metrics::compat_metrics::set_scheduler_counts(in_flight, g.requests.len());
                return Vec::new();
            }
            let vision_prefix_len = g
                .requests
                .iter()
                .position(|req| !req.has_images())
                .unwrap_or(g.requests.len());
            (0..vision_prefix_len.min(vision_headroom)).collect()
        }
    } else {
        let text_prefix_len = g
            .requests
            .iter()
            .position(InferenceRequest::has_images)
            .unwrap_or(g.requests.len());
        let text_requests = &g.requests[..text_prefix_len];
        let infos: Vec<PendingRequestInfo> = text_requests
            .iter()
            .enumerate()
            .map(|(i, req)| PendingRequestInfo {
                prompt_len: req.prompt_len(),
                index: i,
            })
            .collect();
        select_pending_with_srpt_cfg(
            policy,
            text_requests,
            &infos,
            cap,
            active.is_empty() && prefilling.is_empty(),
            srpt_cfg,
            tracker,
        )
    };

    // Remove selected indices from pending (reverse order to preserve indices).
    let mut remove_indices = selected.clone();
    remove_indices.sort_unstable_by(|a, b| b.cmp(a));
    let mut taken: Vec<(usize, InferenceRequest)> = Vec::with_capacity(selected.len());
    for idx in remove_indices {
        taken.push((idx, g.requests.remove(idx)));
    }

    // Re-sort into policy-selected order.
    let mut result = Vec::with_capacity(selected.len());
    for &sel_idx in &selected {
        if let Some(pos) = taken.iter().position(|(i, _)| *i == sel_idx) {
            let (_, req) = taken.swap_remove(pos);
            result.push(req);
        }
    }
    crate::metrics::compat_metrics::set_scheduler_counts(
        active.len() + prefilling.len(),
        g.requests.len(),
    );
    if !result.is_empty() {
        // The receiver thread parks on this condvar while the queue is at
        // capacity (see `scheduler::run`); room was just made.
        cv.notify_all();
    }
    result
}

/// Select pending request indices: shortest-prompt-first with anti-starvation
/// aging and FIFO tie-breaking when SRPT is enabled (`ATLAS_PREFILL_SRPT=1`,
/// or unset while SLO interleave is active), otherwise deferring to
/// `policy.select_prefills`.
#[cfg_attr(not(test), allow(dead_code))]
fn select_pending_with_srpt(
    policy: &dyn SchedulingPolicy,
    requests: &[InferenceRequest],
    infos: &[PendingRequestInfo],
    cap: usize,
    idle_drain: bool,
    srpt_enabled: bool,
) -> Vec<usize> {
    let srpt_cfg = super::prefill_slo::prefill_srpt::SrptConfig {
        enabled: srpt_enabled,
        ..super::prefill_slo::prefill_srpt::SrptConfig::default()
    };
    select_pending_with_srpt_cfg(policy, requests, infos, cap, idle_drain, srpt_cfg, None)
}

fn select_pending_with_srpt_cfg(
    policy: &dyn SchedulingPolicy,
    requests: &[InferenceRequest],
    infos: &[PendingRequestInfo],
    cap: usize,
    idle_drain: bool,
    srpt_cfg: super::prefill_slo::prefill_srpt::SrptConfig,
    tracker: Option<&mut super::prefill_slo::prefill_srpt::SrptWaitTracker>,
) -> Vec<usize> {
    if srpt_cfg.enabled && (idle_drain || requests.len() > 1) {
        let candidates = pending_srpt_candidates(requests);
        return match tracker {
            Some(local) => local.select_pending_order(srpt_cfg, &candidates, cap),
            None => {
                super::prefill_slo::prefill_srpt::select_pending_indices(srpt_cfg, &candidates, cap)
            }
        };
    }
    policy.select_prefills(infos, cap)
}

/// Retire finished sequences. After swap_remove, the last element moves to
/// position i. Compact its SSM states into the slot the RETIRED sequence
/// owned, so the pool stays dense without ever touching a slot held by a
/// sequence that is not in `active` (chunked prefills and swap-ins claim
/// pool slots too, and the LIFO free list hands them out in arbitrary order,
/// so vector index `i` is NOT a safe compaction destination).
///
/// Every batched decode path addresses recurrent state through
/// `seq.layer_states` / `seq.slot_idx` (pointer tables, slot-keyed graphs),
/// so no consumer requires `slot_idx == index`.
///
/// ORDER (upstream 11e83f5b, claim-first): the retired sequence is finished
/// — and its slot RELEASED to the pool — BEFORE the survivor is compacted
/// onto it. `Model::compact_sequence` only accepts a target it can claim
/// from the free list, so a slot anyone still owns (the retired sequence
/// before its release, a prefilling request the active list cannot see) is
/// refused with `Ok(false)` and the survivor stays where it is. Contiguity
/// is best-effort; no path needs it for correctness. The scheduler runs on
/// one thread, so nothing can claim the vacated slot between the release
/// and the survivor's claim.
pub(super) fn retire_finished_sequences(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
) {
    assert_eq!(active.len(), cache_on_finish.len());
    let mut i = 0;
    while i < active.len() {
        if active[i].finished {
            let (mut a, cache_sequence) = if model.hc_mult() > 0 {
                (active.remove(i), cache_on_finish.remove(i))
            } else {
                (active.swap_remove(i), cache_on_finish.swap_remove(i))
            };
            // Destination = the retired sequence's own slot (`a.seq.slot_idx`),
            // never the vector index `i`: a chunked prefill or a swap-in may
            // own slot `i` while not being represented in `active`, and the
            // old `compact(.., i)` overwrote that request's SSM/PLE state and
            // leaked the retired sequence's real slot (sentinel set, slot
            // never released) whenever `a.seq.slot_idx != i`.
            let retired_slot = a.seq.slot_idx;
            // Finish FIRST: streams Done, admits the prefix-cache snapshot
            // (read from the retired slot, still intact) and frees the KV
            // blocks and the slot. Only a free slot is a legal target below.
            finish_sequence_with_cache(model, &mut a, cache_sequence);
            // The v1 Qwen4 concurrency route is deliberately slot-stable.
            // Per-row C1 decode is slot-agnostic, so leave the swapped
            // survivor in its original slot there.
            if model.hc_mult() == 0
                && i < active.len()
                && retired_slot != usize::MAX
                && active[i].seq.slot_idx > retired_slot
            {
                compact_survivor_into_vacated_slot(model, &mut active[i], retired_slot, "retire");
            }
        } else {
            i += 1;
        }
    }
}

/// Compact `survivor` DOWN into `vacated`, a slot its previous owner has
/// already released. `compact_sequence` claims the target from the pool
/// before copying; a refusal (`Ok(false)`) means the slot is still owned —
/// a bookkeeping fault upstream of this call — and the survivor is left in
/// place rather than overwriting the owner's recurrent state. A model-side
/// error likewise leaves the survivor bound to its source slot (the trait
/// contract), so nothing is freed or sentinelled here.
pub(super) fn compact_survivor_into_vacated_slot(
    model: &dyn Model,
    survivor: &mut ActiveSeq,
    vacated: usize,
    site: &str,
) {
    let from = survivor.seq.slot_idx;
    match model.compact_sequence(&mut survivor.seq, vacated) {
        Ok(true) => {}
        Ok(false) => tracing::error!(
            "{site}: slot {vacated} was released by its owner yet the pool \
             refused the claim (still owned); survivor stays on slot {from}"
        ),
        Err(e) => tracing::error!("{site} compact_sequence: {e:#}"),
    }
}

/// Truncate a CSK-verified sequence down to `target_len`, failing closed (and
/// notifying the client sink) if the verifier failed to advance `seq_len` past
/// `target_len`.
pub(super) fn truncate_csk_verify_extent(
    a: &mut ActiveSeq,
    orig_len: usize,
    target_len: usize,
    k: usize,
) -> bool {
    if target_len > a.seq.seq_len {
        tracing::error!(
            orig_len,
            target_len,
            seq_len = a.seq.seq_len,
            k,
            "CSK verify did not advance seq_len past target_len"
        );
        fail_speculative_step(
            a,
            "CSK verify seq_len invariant",
            format!("seq_len {} < target_len {target_len}", a.seq.seq_len),
        );
        return false;
    }
    a.seq.tokens.truncate(target_len);
    a.seq.seq_len = target_len;
    true
}

/// Reconcile host token buffers and GPU recurrent/verify state when a CSK
/// sequence finishes mid-emission (`consumed_rows` in `0..=k`).
pub(super) fn reconcile_terminal_csk_verify(
    model: &dyn Model,
    a: &mut ActiveSeq,
    orig_len: usize,
    consumed_rows: usize,
    k: usize,
) {
    let final_len = orig_len + consumed_rows;
    a.seq.tokens.truncate(final_len);
    a.seq.seq_len = final_len;
    let res = if consumed_rows == 0 {
        super::verify_dflash_step::rollback_failed_verify_frame(model, &mut a.seq, k)
    } else {
        model.commit_verify_state_async(&mut a.seq, consumed_rows, k)
    };
    if let Err(e) = res {
        tracing::error!("CSK K{k} terminal reconcile (consumed={consumed_rows}): {e:#}");
        fail_speculative_step(a, "CSK terminal reconcile", e);
    }
}

/// Retire scheduler-side per-sequence tracking state for a swapped sequence
/// whose slot was already released on swap-out.
pub(super) fn retire_swapped_seq_tracking(session_hash: u64) {
    super::adaptive_depth::retire_seq(session_hash);
    super::dflash_gamma_downshift::retire_seq(session_hash);
    super::verify_dflash_step::prune_branch_audit_stash(session_hash);
}

/// Deliver a terminal shutdown error to a swapped sequence and retire its
/// scheduler-side tracking state.
pub(super) fn terminate_swapped_seq_on_shutdown(s: &mut SwappedSeq) {
    send_error_to_sink(&mut s.sink, "Scheduler stopped");
    retire_swapped_seq_tracking(s.session_hash);
}

fn swapped_prune_reason(s: &SwappedSeq, now: Instant, retiring: bool) -> Option<&'static str> {
    if retiring {
        return Some("Server shutting down");
    }
    if s.cancel_flag
        .as_ref()
        .is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
    {
        return Some("Request cancelled while swapped out");
    }
    let sink_closed = match &s.sink {
        ResponseSink::Blocking(Some(tx)) => tx.is_closed(),
        ResponseSink::Blocking(None) => true,
        ResponseSink::Streaming(tx) => tx.is_closed(),
    };
    if sink_closed {
        return Some("Client disconnected while swapped out");
    }
    if s.decode_timeout_at
        .or(s.timeout_at)
        .is_some_and(|deadline| now >= deadline)
    {
        return Some("Request timed out while swapped out");
    }
    None
}

/// Prune dead/expired entries from `swapped` (delivering errors and removing
/// spill files), then resume any swapped sequences that fit into free KV blocks.
///
/// When the scheduler is otherwise completely idle (`active.is_empty() &&
/// prefilling.is_empty() && !vision_in_flight`) and no remaining swapped
/// sequence can be resumed, fails those unresumable entries cleanly so the main
/// loop can neither deadlock nor spin.
#[allow(clippy::too_many_arguments)]
pub(super) fn resume_swapped_sequences(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    prefilling: &[PrefillInProgress],
    swapped: &mut Vec<SwappedSeq>,
    mut spill_manager: Option<&mut KvSpillManager>,
    max_batch_size: usize,
    vision_in_flight: bool,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
) {
    if swapped.is_empty() {
        return;
    }

    let now = Instant::now();
    let retiring = super::retirement::requested();
    let mut i = 0;
    while i < swapped.len() {
        if let Some(reason) = swapped_prune_reason(&swapped[i], now, retiring) {
            let mut s = swapped.remove(i);
            if let Some(spill) = spill_manager.as_deref_mut() {
                let _ = spill.remove_file(s.swap_id);
            }
            send_error_to_sink(&mut s.sink, reason);
            retire_swapped_seq_tracking(s.session_hash);
        } else {
            i += 1;
        }
    }

    if !vision_in_flight && let Some(spill) = spill_manager.as_deref_mut() {
        let mut resumed_any = true;
        while resumed_any
            && !swapped.is_empty()
            && active.len().saturating_add(prefilling.len()) < max_batch_size
        {
            resumed_any = false;
            let free = model.num_free_blocks();
            if let Some(idx) = swapped.iter().position(|s| s.num_blocks <= free) {
                let s = swapped.remove(idx);
                match resume_swapped_seq(think_end_token, think_start_token, model, s, spill) {
                    Ok(a) => {
                        tracing::info!(
                            "Swap-in: restored seq (seq_len={}, blocks={})",
                            a.seq.seq_len,
                            a.seq.block_table.len(),
                        );
                        active.push(a);
                        resumed_any = true;
                    }
                    Err(e) => {
                        tracing::error!("Swap-in failed: {e:#}");
                    }
                }
            }
        }
    }

    // Fail-closed anti-spin guard: if no active/prefill work holds any blocks
    // and we are not blocked on vision, any remaining swapped entry cannot fit
    // even an empty pool (or has no spill manager) and would otherwise spin.
    if active.is_empty() && prefilling.is_empty() && !vision_in_flight && !swapped.is_empty() {
        for mut s in swapped.drain(..) {
            if let Some(spill) = spill_manager.as_deref_mut() {
                let _ = spill.remove_file(s.swap_id);
            }
            tracing::error!(
                swap_id = s.swap_id,
                required_blocks = s.num_blocks,
                free_blocks = model.num_free_blocks(),
                "Swap-in impossible on idle scheduler; failing swapped sequence"
            );
            send_error_to_sink(
                &mut s.sink,
                "Swap-in failed: insufficient KV blocks to resume swapped sequence",
            );
            retire_swapped_seq_tracking(s.session_hash);
        }
    }
}

#[cfg(test)]
#[path = "mod_helpers_tests.rs"]
mod tests;
