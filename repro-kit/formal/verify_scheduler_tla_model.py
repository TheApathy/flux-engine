#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""TLA+-style explicit-state temporal model checker for Flux Scheduler.

Exhaustively explores the reachable state graph (`BFS` safety + deadlock/liveness
checking) across both:
  - Core 2-stream scheduler model: concurrent multi-stream prefill, multi-rank
    prefix restore (`agree_restore`), speculative `pending_drafts` decode,
    Wave-15 GPU `q_row` splice/truncation invalidation, code-fence thinking
    runway enforcement, mid-stream SSE disconnect cleanup, and Theorem #25
    quant-draft M<=16 verification.
  - Swarm 10 permanent scheduler sub-models (`M1`–`M5`), each proved clean
    (`violations = 0`, `deadlocks = 0`) AND mutation-tested (`mutated => CEX`),
    and structurally source-coupled to live `scheduler/*.rs`:
      * `M1`: `--mtp-gate` `select_gate_arm` swaps both `active` and `prefilling`.
      * `M2`: `resume_swapped_sequences` enforces `active + prefilling < max_batch_size`.
      * `M3`: KV headroom pre-check runs BEFORE `mixed_forward` and gates post-prefill
        decode headroom on `!did_mixed_step`.
      * `M4`: NVMe aborted prefix import rollback returns `Result`, drains
        `prefill_stream`, prevents UAF on `alloc_sequence_on` error, and prevents
        KV block leak / dirty reuse on `free_sequence` error.
      * `M5`: `verify_quant_self` uses `REJECTION_SLOT_STRIDE = 16` (`0..=63`) and
        falls back to `step_decode_only` with zero livelock on bounds/draft failure.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2]


# Per-stream lifecycle phases
IDLE = "IDLE"
WAIT_PREFIX_AGREE = "WAIT_PREFIX_AGREE"
PREFILLING = "PREFILLING"
ACTIVE = "ACTIVE"
DISCONNECTED_UNDRAINED = "DISCONNECTED_UNDRAINED"
RETIRED = "RETIRED"

MAX_TOKENS = 4
MIN_RUNWAY = 2  # for MAX_TOKENS=4: min(4//2, 256) = 2 -> forced </think> at emitted == 2
MAX_GAMMA = 15  # Theorem #25: speculative draft horizon gamma <= 15 (M = gamma + 1 <= 16)
QROW_STRIDE = 16  # Slot-isolated q_row span for gamma <= 15 / M <= 16: [slot * 16, slot * 16 + 16)
MAX_SLOTS = 64
REJECTION_Q_ROW_CAP = MAX_SLOTS * QROW_STRIDE  # 1024 (matches device_topk::REJECTION_Q_ROW_CAP)

VIEW_NONE = "NONE"
VIEW_DRAFT_FAST_QUANT = "DRAFT_FAST_QUANT"


@dataclass(frozen=True)
class StreamState:
    phase: str
    r0_snap: int
    r1_snap: int
    agreed_prefix: int
    pending_drafts: bool
    draft_spliced: bool
    pending_q_row_base: int
    draft_view: str
    in_think: bool
    in_fence: bool
    emitted: int
    slot_allocated: bool
    streams_drained: bool


@dataclass(frozen=True)
class SystemState:
    spec_enabled: bool
    quant_verify_mode: bool
    s0: StreamState
    s1: StreamState
    last_action: str


def can_batch_mixed_step(spec_enabled: bool, prefilling_count: int, active_count: int) -> bool:
    # Exact gate from crates/spark-server/src/scheduler/phase_continue_prefills.rs
    return prefilling_count >= 2 and active_count > 0 and not spec_enabled


def check_invariants(st: SystemState) -> None:
    if QROW_STRIDE < MAX_GAMMA + 1:
        raise AssertionError(
            f"Inv_QuantDraftVerifyM16Safety violated (QROW_STRIDE={QROW_STRIDE} < MAX_GAMMA+1={MAX_GAMMA + 1})"
        )
    if MAX_SLOTS * QROW_STRIDE > REJECTION_Q_ROW_CAP:
        raise AssertionError(
            f"Inv_NoPendingQRowClobber violated (MAX_SLOTS*QROW_STRIDE={MAX_SLOTS * QROW_STRIDE} > REJECTION_Q_ROW_CAP={REJECTION_Q_ROW_CAP})"
        )

    streams = (st.s0, st.s1)
    # Invariant 1: mixed_forward_batch never executes when spec_enabled or pending_drafts exist
    if st.last_action == "mixed_forward_batch":
        if st.spec_enabled or st.quant_verify_mode or any(s.pending_drafts for s in streams if s.phase == ACTIVE):
            raise AssertionError(f"Inv_NoMixedBatchUnderSpec violated in {st}")

    # Invariant 9 (mode part): Inv_QuantDraftVerifyM16Safety — quant_verify_mode implies spec_enabled
    if st.quant_verify_mode and not st.spec_enabled:
        raise AssertionError(f"Inv_QuantDraftVerifyM16Safety violated (quant_verify without spec_enabled): {st}")

    # Invariant 6 (state part): Inv_NoPendingQRowClobber — slot-isolated q_row ranges are
    # pairwise disjoint across concurrent streams and strictly tied to active `pending_drafts`.
    if st.s0.pending_q_row_base >= 0 and st.s1.pending_q_row_base >= 0:
        if abs(st.s0.pending_q_row_base - st.s1.pending_q_row_base) < QROW_STRIDE:
            raise AssertionError(f"Inv_NoPendingQRowClobber violated (cross-slot overlap!): {st}")

    for slot_id, s in enumerate(streams):
        # Invariant 2: once in PREFILLING, agreed_prefix <= min(r0_snap, r1_snap)
        if s.phase == PREFILLING:
            if s.agreed_prefix > min(s.r0_snap, s.r1_snap) or s.agreed_prefix < 0:
                raise AssertionError(f"Inv_UniformMultiRankPrefix violated in {st}")

        # Invariant 3: RETIRED slot must be freed, and freeing after disconnect requires streams_drained
        if s.phase == RETIRED and s.slot_allocated:
            raise AssertionError(f"Slot leaked in RETIRED state: {st}")
        if s.phase == DISCONNECTED_UNDRAINED and not s.slot_allocated:
            raise AssertionError(f"Inv_NoSlotFreedBeforeStreamDrain violated (freed before drain!): {st}")

        # Invariant 4: in_think cannot persist past MAX_TOKENS - MIN_RUNWAY
        # (at emitted == MAX_TOKENS - MIN_RUNWAY == 2, next step MUST close in_think even if in_fence!)
        if s.phase == ACTIVE and s.in_think and s.emitted > (MAX_TOKENS - MIN_RUNWAY):
            raise AssertionError(f"Inv_FenceRunwayRespected violated (thinking overran runway!): {st}")

        # Invariant 6 (per-stream ownership part): Inv_NoPendingQRowClobber
        expected_q_base = slot_id * QROW_STRIDE if (s.pending_drafts and not s.draft_spliced) else -1
        if (
            s.pending_q_row_base != expected_q_base
            or (s.pending_drafts and s.phase != ACTIVE)
            or (s.pending_q_row_base >= 0 and s.pending_q_row_base + QROW_STRIDE > REJECTION_Q_ROW_CAP)
        ):
            raise AssertionError(f"Inv_NoPendingQRowClobber violated (bad q_row ownership!): {st}")

        # Invariant 7 (state part): Inv_SpecGreedyFenceRunwayRespected
        if st.spec_enabled and s.phase == ACTIVE and s.in_think and s.emitted > (MAX_TOKENS - MIN_RUNWAY):
            raise AssertionError(
                f"Inv_SpecGreedyFenceRunwayRespected violated (spec greedy overran runway!): {st}"
            )

        # Invariant 8 (state part): Inv_SplicedDraftNeverReadsStaleQRow
        if s.draft_spliced and (not s.pending_drafts or s.pending_q_row_base != -1):
            raise AssertionError(
                f"Inv_SplicedDraftNeverReadsStaleQRow violated (spliced draft kept stale q_row!): {st}"
            )

        # Invariant 9 (per-stream view part): Inv_QuantDraftVerifyM16Safety
        expected_view = VIEW_DRAFT_FAST_QUANT if (st.quant_verify_mode and s.pending_drafts) else VIEW_NONE
        if s.draft_view != expected_view:
            raise AssertionError(f"Inv_QuantDraftVerifyM16Safety violated (bad draft_view!): {st}")


def check_transition_invariants(prev: SystemState, nxt: SystemState) -> None:
    # Invariant 5: Inv_SingleSeqExhaustionNeverAbortsPeer
    if nxt.last_action == "s0:retire_kv_exhausted":
        if nxt.s0.phase != RETIRED or nxt.s0.slot_allocated or nxt.s1 != prev.s1:
            raise AssertionError(
                f"Inv_SingleSeqExhaustionNeverAbortsPeer violated on s0 exhaustion: prev={prev} nxt={nxt}"
            )
    elif nxt.last_action == "s1:retire_kv_exhausted":
        if nxt.s1.phase != RETIRED or nxt.s1.slot_allocated or nxt.s0 != prev.s0:
            raise AssertionError(
                f"Inv_SingleSeqExhaustionNeverAbortsPeer violated on s1 exhaustion: prev={prev} nxt={nxt}"
            )

    # Invariant 6 (transition part): Inv_NoPendingQRowClobber — never re-propose over pending q_rows
    if nxt.last_action == "s0:propose_drafts":
        if (
            prev.s0.pending_q_row_base != -1
            or prev.s0.pending_drafts
            or nxt.s0.draft_spliced
            or nxt.s1.pending_q_row_base != prev.s1.pending_q_row_base
        ):
            raise AssertionError(
                f"Inv_NoPendingQRowClobber violated on s0 propose: prev={prev} nxt={nxt}"
            )
    elif nxt.last_action == "s1:propose_drafts":
        if (
            prev.s1.pending_q_row_base != -1
            or prev.s1.pending_drafts
            or nxt.s1.draft_spliced
            or nxt.s0.pending_q_row_base != prev.s0.pending_q_row_base
        ):
            raise AssertionError(
                f"Inv_NoPendingQRowClobber violated on s1 propose: prev={prev} nxt={nxt}"
            )

    # Invariant 7 & 8 (transition parts):
    # - Inv_SpecGreedyFenceRunwayRespected: at/beyond `MAX_TOKENS - MIN_RUNWAY`, spec verify closes `</think>`.
    # - Inv_SplicedDraftNeverReadsStaleQRow: splice/truncation clears `pending_q_row_base` and
    #   GPU `q_row` verify never executes on a spliced or q_row-invalidated draft.
    for slot_id, tag, prev_s, nxt_s, prev_peer, nxt_peer in (
        (0, "s0:", prev.s0, nxt.s0, prev.s1, nxt.s1),
        (1, "s1:", prev.s1, nxt.s1, prev.s0, nxt.s0),
    ):
        if not nxt.last_action.startswith(tag):
            continue
        act = nxt.last_action[len(tag) :]
        if (
            prev.spec_enabled
            and prev_s.phase == ACTIVE
            and prev_s.in_think
            and prev_s.emitted >= (MAX_TOKENS - MIN_RUNWAY)
            and act.startswith(("spec_greedy_verify", "spec_qrow_verify", "quant_verify_m16", "emit_", "inject_think_end"))
            and nxt_s.in_think
        ):
            raise AssertionError(
                f"Inv_SpecGreedyFenceRunwayRespected violated on {nxt.last_action}: prev={prev} nxt={nxt}"
            )
        if act == "splice_drafts":
            if (
                not prev_s.pending_drafts
                or prev_s.draft_spliced
                or not nxt_s.pending_drafts
                or not nxt_s.draft_spliced
                or nxt_s.pending_q_row_base != -1
                or nxt_peer != prev_peer
            ):
                raise AssertionError(
                    f"Inv_SplicedDraftNeverReadsStaleQRow violated on {nxt.last_action}: prev={prev} nxt={nxt}"
                )
        elif act == "truncate_drafts_invalidate_q":
            if (
                nxt_s.pending_drafts
                or nxt_s.draft_spliced
                or nxt_s.pending_q_row_base != -1
                or nxt_s.draft_view != VIEW_NONE
                or nxt_peer != prev_peer
            ):
                raise AssertionError(
                    f"Inv_SplicedDraftNeverReadsStaleQRow violated on {nxt.last_action}: prev={prev} nxt={nxt}"
                )
        elif act.startswith("spec_qrow_verify"):
            if (
                not prev_s.pending_drafts
                or prev_s.draft_spliced
                or prev_s.pending_q_row_base != slot_id * QROW_STRIDE
                or nxt_s.pending_drafts
                or nxt_s.draft_spliced
                or nxt_s.pending_q_row_base != -1
            ):
                raise AssertionError(
                    f"Inv_SplicedDraftNeverReadsStaleQRow violated on {nxt.last_action}: prev={prev} nxt={nxt}"
                )
        elif act == "quant_verify_m16":
            if (
                not prev.quant_verify_mode
                or not prev_s.pending_drafts
                or prev_s.draft_spliced
                or prev_s.pending_q_row_base != slot_id * QROW_STRIDE
                or prev_s.draft_view != VIEW_DRAFT_FAST_QUANT
                or nxt_s.pending_drafts
                or nxt_s.draft_spliced
                or nxt_s.pending_q_row_base != -1
                or nxt_s.draft_view != VIEW_NONE
            ):
                raise AssertionError(
                    f"Inv_QuantDraftVerifyM16Safety violated on {nxt.last_action}: prev={prev} nxt={nxt}"
                )


def step_single_stream(
    s: StreamState, slot_id: int, spec_enabled: bool, quant_verify_mode: bool
) -> list[tuple[str, StreamState]]:
    out: list[tuple[str, StreamState]] = []
    if s.phase == IDLE:
        # Admit with divergent multi-rank resident snapshots (e.g., (2, 1) or (1, 0))
        for r0, r1 in ((2, 1), (1, 1), (1, 0)):
            out.append(
                (
                    "admit",
                    StreamState(
                        phase=WAIT_PREFIX_AGREE,
                        r0_snap=r0,
                        r1_snap=r1,
                        agreed_prefix=-1,
                        pending_drafts=False,
                        draft_spliced=False,
                        pending_q_row_base=-1,
                        draft_view=VIEW_NONE,
                        in_think=True,
                        in_fence=False,
                        emitted=0,
                        slot_allocated=True,
                        streams_drained=False,
                    ),
                )
            )
    elif s.phase == WAIT_PREFIX_AGREE:
        agreed = min(s.r0_snap, s.r1_snap)
        out.append(("agree_restore", StreamState(**{**s.__dict__, "phase": PREFILLING, "agreed_prefix": agreed})))
        out.append(("disconnect_prefill", StreamState(**{**s.__dict__, "phase": DISCONNECTED_UNDRAINED})))
    elif s.phase == PREFILLING:
        out.append(("promote_active", StreamState(**{**s.__dict__, "phase": ACTIVE})))
        out.append(("disconnect_prefill", StreamState(**{**s.__dict__, "phase": DISCONNECTED_UNDRAINED})))
    elif s.phase == ACTIVE:
        if s.emitted >= MAX_TOKENS:
            out.append(
                (
                    "finish_eos",
                    StreamState(
                        **{
                            **s.__dict__,
                            "phase": RETIRED,
                            "pending_drafts": False,
                            "draft_spliced": False,
                            "pending_q_row_base": -1,
                            "draft_view": VIEW_NONE,
                            "slot_allocated": False,
                            "streams_drained": True,
                        }
                    ),
                )
            )
        else:
            # Disconnect mid-decode
            out.append(
                (
                    "disconnect_decode",
                    StreamState(
                        **{
                            **s.__dict__,
                            "phase": DISCONNECTED_UNDRAINED,
                            "pending_drafts": False,
                            "draft_spliced": False,
                            "pending_q_row_base": -1,
                            "draft_view": VIEW_NONE,
                        }
                    ),
                )
            )

            # Single-sequence KV/budget exhaustion retires ONLY this stream, never its peer
            out.append(
                (
                    "retire_kv_exhausted",
                    StreamState(
                        **{
                            **s.__dict__,
                            "phase": RETIRED,
                            "pending_drafts": False,
                            "draft_spliced": False,
                            "pending_q_row_base": -1,
                            "draft_view": VIEW_NONE,
                            "slot_allocated": False,
                            "streams_drained": True,
                        }
                    ),
                )
            )

            # Speculative draft proposal if spec_enabled and not already holding drafts
            if spec_enabled and not s.pending_drafts:
                out.append(
                    (
                        "propose_drafts",
                        StreamState(
                            **{
                                **s.__dict__,
                                "pending_drafts": True,
                                "draft_spliced": False,
                                "pending_q_row_base": slot_id * QROW_STRIDE,
                                "draft_view": VIEW_DRAFT_FAST_QUANT if quant_verify_mode else VIEW_NONE,
                            }
                        ),
                    )
                )

            # Wave-15 splice & prefix-truncation invalidation of `PendingGpuRejectionQ`
            if spec_enabled and s.pending_drafts and not s.draft_spliced:
                out.append(
                    (
                        "splice_drafts",
                        StreamState(
                            **{
                                **s.__dict__,
                                "draft_spliced": True,
                                "pending_q_row_base": -1,
                            }
                        ),
                    )
                )
                out.append(
                    (
                        "truncate_drafts_invalidate_q",
                        StreamState(
                            **{
                                **s.__dict__,
                                "pending_drafts": False,
                                "draft_spliced": False,
                                "pending_q_row_base": -1,
                                "draft_view": VIEW_NONE,
                            }
                        ),
                    )
                )

            # Decode / verify emit step with fence-deferred </think> + hard runway override
            runway_override = s.emitted >= (MAX_TOKENS - MIN_RUNWAY)

            # Theorem #25: Fast-quant draft (`DraftFastQuant`) + batched M <= 16 (gamma <= 15)
            # exact-dense verify (`VerifyExactDense`) with `QROW_STRIDE = 16`.
            if quant_verify_mode and s.pending_drafts and s.pending_q_row_base >= 0:
                if s.in_think:
                    if not runway_override:
                        out.append(
                            (
                                "quant_verify_m16",
                                StreamState(
                                    **{
                                        **s.__dict__,
                                        "in_fence": not s.in_fence,
                                        "emitted": s.emitted + 1,
                                        "pending_drafts": False,
                                        "draft_spliced": False,
                                        "pending_q_row_base": -1,
                                        "draft_view": VIEW_NONE,
                                    }
                                ),
                            )
                        )
                    if (not s.in_fence) or runway_override:
                        out.append(
                            (
                                "quant_verify_m16",
                                StreamState(
                                    **{
                                        **s.__dict__,
                                        "in_think": False,
                                        "in_fence": False,
                                        "emitted": s.emitted + 1,
                                        "pending_drafts": False,
                                        "draft_spliced": False,
                                        "pending_q_row_base": -1,
                                        "draft_view": VIEW_NONE,
                                    }
                                ),
                            )
                        )
                else:
                    out.append(
                        (
                            "quant_verify_m16",
                            StreamState(
                                **{
                                    **s.__dict__,
                                    "emitted": min(MAX_TOKENS, s.emitted + 2),
                                    "pending_drafts": False,
                                    "draft_spliced": False,
                                    "pending_q_row_base": -1,
                                    "draft_view": VIEW_NONE,
                                }
                            ),
                        )
                    )

            # Wave-15 GPU q_row maximal-coupling verify: enabled ONLY when PendingGpuRejectionQ is valid (unspliced!)
            if spec_enabled and (not quant_verify_mode) and s.pending_drafts and s.pending_q_row_base >= 0:
                if s.in_think:
                    if not runway_override:
                        out.append(
                            (
                                "spec_qrow_verify",
                                StreamState(
                                    **{
                                        **s.__dict__,
                                        "in_fence": not s.in_fence,
                                        "emitted": s.emitted + 1,
                                        "pending_drafts": False,
                                        "draft_spliced": False,
                                        "pending_q_row_base": -1,
                                        "draft_view": VIEW_NONE,
                                    }
                                ),
                            )
                        )
                    if (not s.in_fence) or runway_override:
                        out.append(
                            (
                                "spec_qrow_verify",
                                StreamState(
                                    **{
                                        **s.__dict__,
                                        "in_think": False,
                                        "in_fence": False,
                                        "emitted": s.emitted + 1,
                                        "pending_drafts": False,
                                        "draft_spliced": False,
                                        "pending_q_row_base": -1,
                                        "draft_view": VIEW_NONE,
                                    }
                                ),
                            )
                        )
                else:
                    out.append(
                        (
                            "spec_qrow_verify",
                            StreamState(
                                **{
                                    **s.__dict__,
                                    "emitted": min(MAX_TOKENS, s.emitted + 2),
                                    "pending_drafts": False,
                                    "draft_spliced": False,
                                    "pending_q_row_base": -1,
                                    "draft_view": VIEW_NONE,
                                }
                            ),
                        )
                    )

            # Speculative greedy multi-token verify step honoring fence-deferred </think> runway
            if spec_enabled and s.pending_drafts:
                if s.in_think:
                    if not runway_override:
                        step_gain = min(2, (MAX_TOKENS - MIN_RUNWAY) - s.emitted)
                        out.append(
                            (
                                "spec_greedy_verify_think",
                                StreamState(
                                    **{
                                        **s.__dict__,
                                        "in_fence": not s.in_fence,
                                        "emitted": s.emitted + step_gain,
                                        "pending_drafts": False,
                                        "draft_spliced": False,
                                        "pending_q_row_base": -1,
                                        "draft_view": VIEW_NONE,
                                    }
                                ),
                            )
                        )
                    if (not s.in_fence) or runway_override:
                        out.append(
                            (
                                "spec_greedy_verify_force_think_end",
                                StreamState(
                                    **{
                                        **s.__dict__,
                                        "in_think": False,
                                        "in_fence": False,
                                        "emitted": s.emitted + 1,
                                        "pending_drafts": False,
                                        "draft_spliced": False,
                                        "pending_q_row_base": -1,
                                        "draft_view": VIEW_NONE,
                                    }
                                ),
                            )
                        )
                else:
                    out.append(
                        (
                            "spec_greedy_verify_answer",
                            StreamState(
                                **{
                                    **s.__dict__,
                                    "emitted": min(MAX_TOKENS, s.emitted + 2),
                                    "pending_drafts": False,
                                    "draft_spliced": False,
                                    "pending_q_row_base": -1,
                                    "draft_view": VIEW_NONE,
                                }
                            ),
                        )
                    )

            if s.in_think:
                # Model may toggle code fence if below runway
                if not runway_override:
                    out.append(
                        (
                            "emit_think_toggle_fence",
                            StreamState(
                                **{
                                    **s.__dict__,
                                    "in_fence": not s.in_fence,
                                    "emitted": s.emitted + 1,
                                    "pending_drafts": False,
                                    "draft_spliced": False,
                                    "pending_q_row_base": -1,
                                    "draft_view": VIEW_NONE,
                                }
                            ),
                        )
                    )
                # Forced </think> injection fires when !in_fence or runway_override
                if (not s.in_fence) or runway_override:
                    out.append(
                        (
                            "inject_think_end",
                            StreamState(
                                **{
                                    **s.__dict__,
                                    "in_think": False,
                                    "in_fence": False,
                                    "emitted": s.emitted + 1,
                                    "pending_drafts": False,
                                    "draft_spliced": False,
                                    "pending_q_row_base": -1,
                                    "draft_view": VIEW_NONE,
                                }
                            ),
                        )
                    )
            else:
                out.append(
                    (
                        "emit_answer_token",
                        StreamState(
                            **{
                                **s.__dict__,
                                "emitted": s.emitted + 1,
                                "pending_drafts": False,
                                "draft_spliced": False,
                                "pending_q_row_base": -1,
                                "draft_view": VIEW_NONE,
                            }
                        ),
                    )
                )
    elif s.phase == DISCONNECTED_UNDRAINED:
        if not s.streams_drained:
            out.append(("drain_producer_and_default_streams", StreamState(**{**s.__dict__, "streams_drained": True})))
        else:
            out.append(("free_drained_slot", StreamState(**{**s.__dict__, "phase": RETIRED, "slot_allocated": False})))
    return out


def next_states(st: SystemState) -> list[SystemState]:
    succ: list[SystemState] = []
    for act, s0_next in step_single_stream(st.s0, 0, st.spec_enabled, st.quant_verify_mode):
        succ.append(SystemState(st.spec_enabled, st.quant_verify_mode, s0_next, st.s1, f"s0:{act}"))
    for act, s1_next in step_single_stream(st.s1, 1, st.spec_enabled, st.quant_verify_mode):
        succ.append(SystemState(st.spec_enabled, st.quant_verify_mode, st.s0, s1_next, f"s1:{act}"))

    # Scheduler-level mixed_forward_batch check (with 2 prefilling + >=1 active generalized check)
    pref_cnt = sum(1 for s in (st.s0, st.s1) if s.phase == PREFILLING)
    act_cnt = sum(1 for s in (st.s0, st.s1) if s.phase == ACTIVE)
    # Test both the real 2-stream boundary and virtual 3rd-stream prefill cohort (pref_cnt + 1 >= 2)
    if can_batch_mixed_step(st.spec_enabled, pref_cnt + 1, act_cnt):
        s0_n = (
            StreamState(**{**st.s0.__dict__, "phase": ACTIVE})
            if st.s0.phase == PREFILLING
            else StreamState(**{**st.s0.__dict__, "emitted": min(MAX_TOKENS, st.s0.emitted + 1), "in_think": False})
            if st.s0.phase == ACTIVE
            else st.s0
        )
        s1_n = (
            StreamState(**{**st.s1.__dict__, "phase": ACTIVE})
            if st.s1.phase == PREFILLING
            else StreamState(**{**st.s1.__dict__, "emitted": min(MAX_TOKENS, st.s1.emitted + 1), "in_think": False})
            if st.s1.phase == ACTIVE
            else st.s1
        )
        succ.append(SystemState(st.spec_enabled, st.quant_verify_mode, s0_n, s1_n, "mixed_forward_batch"))
    return succ


def is_terminal(st: SystemState) -> bool:
    return st.s0.phase == RETIRED and st.s1.phase == RETIRED


TLA_SOURCE_COUPLING_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "crates/spark-server/src/scheduler/internal_spec_step.rs",
        (
            r"a\.in_code_fence\s*=\s*super::confidence::toggle_code_fence",
            r"if nudge\.would_force_next\(draft\) \{\s*break;",
            r"if draft_is_structural \|\| nudge\.would_force_next\(draft\)",
            r"emit_internal_token\(a, next_tokens\[i\], code_fence_token\)",
            r"emit_internal_token\(a, next_token, code_fence_token\)",
        ),
    ),
    (
        "crates/spark-server/src/scheduler/mod.rs",
        (
            r"fn\s+select_gate_arm\(",
            r"for\s+p\s+in\s+prefilling\.iter_mut\(\)",
            r"kv_headroom::finish_rows_without_kv_headroom\(&\*model,\s*&mut\s+active,\s*rows\)",
            r"if\s+!did_mixed_step\s+&&\s+let\s+Some\(rows\)\s*=\s*kv_row_headroom",
        ),
    ),
    (
        "crates/spark-server/src/scheduler/mod_helpers.rs",
        (
            r"pub\(super\)\s+fn\s+resume_swapped_sequences\(",
            r"active\.len\(\)\.saturating_add\(prefilling\.len\(\)\)\s*<\s*max_batch_size",
            r"active\.is_empty\(\)\s*&&\s*prefilling\.is_empty\(\)\s*&&\s*swapped\.is_empty\(\)",
        ),
    ),
    (
        "crates/spark-server/src/scheduler/phase_continue_prefills.rs",
        (
            r"pub\(super\)\s+fn\s+continue_in_progress_prefills\(",
            r"retire_stopped_prefills\(model,\s*prefilling,\s*prefill_stream\)",
        ),
    ),
    (
        "crates/spark-server/src/scheduler/nvme_prefix_cache.rs",
        (
            r"fn\s+reset_dirty_sequence_after_aborted_import\(",
            r"drain_before_prefill_cleanup",
            r"NvmeRestoreError::AllocFailedAfterFree",
        ),
    ),
    (
        "crates/spark-server/src/scheduler/verify_quant_self.rs",
        (
            r"validate_verify_qrow_bounds\(a\.seq\.slot_idx,\s*block_rows\)",
            r"fn\s+dispatch_quant_self_verify_frame\(",
            r"abandon_quant_self_verify_frame",
            r"step_decode_only\(",
        ),
    ),
    (
        "crates/spark-model/src/speculative_quant_verify.rs",
        (
            r"pub\s+const\s+REJECTION_SLOT_STRIDE:\s*usize\s*=\s*QUANT_VERIFY_MAX_BLOCK_ROWS",
            r"\.checked_mul\(REJECTION_SLOT_STRIDE\)",
        ),
    ),
)


def verify_tla_source_coupling() -> dict[str, object]:
    """Verify live scheduler Rust files still contain all guards modeled by core + M1..M5 BFS."""
    missing: list[str] = []
    digests: dict[str, str] = {}
    for rel, patterns in TLA_SOURCE_COUPLING_RULES:
        path = ROOT / rel
        if not path.is_file():
            missing.append(f"{rel}: file missing")
            continue
        raw = path.read_bytes()
        digests[rel] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        for pat in patterns:
            if not re.search(pat, text):
                missing.append(f"{rel}: missing TLA guard pattern `{pat}`")
    if missing:
        raise AssertionError(
            "TLA scheduler source-coupling FAILED (model-to-code drift detected):\n  - "
            + "\n  - ".join(missing)
        )
    return {
        "status": "PROVED (SOURCE-COUPLED)",
        "bound_source_count": len(digests),
        "source_sha256": digests,
    }


def _bfs_submodel(init_states, step_fn, inv_fn, is_terminal_fn):
    """Generic explicit-state BFS returning (visited, transitions, terminal, deadlocks, counterexample)."""
    queue: deque = deque()
    parent: dict = {}
    for s in init_states:
        if s not in parent:
            parent[s] = (None, None)
            queue.append(s)

    transitions = 0
    terminal = 0
    deadlocks = 0
    counterexample = None

    while queue:
        cur = queue.popleft()
        ok, violation = inv_fn(cur)
        if not ok:
            path = []
            node = cur
            while node is not None:
                prev, act = parent[node]
                path.append({"action": act or "INIT", "state": repr(node)})
                node = prev
            path.reverse()
            counterexample = {"violation": violation, "trace_len": len(path), "trace": path}
            return len(parent), transitions, terminal, deadlocks, counterexample

        if is_terminal_fn(cur):
            terminal += 1
            continue

        succs = list(step_fn(cur))
        if not succs:
            deadlocks += 1
            continue

        for act, nxt in succs:
            transitions += 1
            if nxt not in parent:
                parent[nxt] = (cur, act)
                queue.append(nxt)

    return len(parent), transitions, terminal, deadlocks, counterexample


def run_m1_mtp_gate_swap(mutated: bool = False) -> dict[str, object]:
    """M1 (`scheduler/mod.rs:select_gate_arm`): `--mtp-gate` arm switch swaps both `active` and `prefilling`."""
    MAX_ID = 3
    MAX_BATCH = 2
    init = [(0, (), (), 0, False, False)]

    def inv(s):
        arm, active, prefilling, _, mismatch, leak = s
        if mismatch:
            return False, "Inv_M1_ProposerStateArmMatch violated on prefill/promote"
        if leak:
            return False, "Inv_M1_FreeSequenceArmMatch violated on free_sequence_dispatch"
        for sid, sa, sb in active:
            if sa != arm or sb != (1 - arm):
                return False, f"Inv_M1_ActiveArmMatch violated: seq {sid} has ({sa},{sb}) under arm {arm}"
        for sid, _, sa, sb in prefilling:
            if sa != arm or sb != (1 - arm):
                return False, f"Inv_M1_PrefillingArmMatch violated: seq {sid} has ({sa},{sb}) under arm {arm}"
        return True, ""

    def step(s):
        arm, active, prefilling, next_id, mismatch, leak = s
        out = []
        if next_id < MAX_ID and len(active) + len(prefilling) < MAX_BATCH:
            out.append(
                (
                    f"admit_chunked_prefill(seq={next_id})",
                    (arm, active, prefilling + ((next_id, 2, arm, 1 - arm),), next_id + 1, mismatch, leak),
                )
            )
            out.append(
                (
                    f"admit_single_chunk(seq={next_id})",
                    (arm, active + ((next_id, arm, 1 - arm),), prefilling, next_id + 1, mismatch, leak),
                )
            )
        if active:
            new_arm = 1 - arm
            new_active = tuple((sid, sb, sa) for (sid, sa, sb) in active)
            # Mutation bug: swap ONLY `active`, omitting `prefilling`.
            new_prefilling = (
                prefilling
                if mutated
                else tuple((sid, rem, sb, sa) for (sid, rem, sa, sb) in prefilling)
            )
            out.append(
                (
                    f"select_gate_arm({arm}->{new_arm})",
                    (new_arm, new_active, new_prefilling, next_id, mismatch, leak),
                )
            )
        if prefilling:
            sid, rem, sa, sb = prefilling[0]
            rest = prefilling[1:]
            bad = sa != arm
            if rem > 1:
                out.append(
                    (
                        f"continue_prefill_chunk(seq={sid})",
                        (arm, active, ((sid, rem - 1, sa, sb),) + rest, next_id, mismatch or bad, leak),
                    )
                )
            else:
                out.append(
                    (
                        f"promote_prefill(seq={sid})",
                        (arm, active + ((sid, sa, sb),), rest, next_id, mismatch or bad, leak),
                    )
                )
            out.append(
                (
                    f"abort_prefill(seq={sid})",
                    (arm, active, rest, next_id, mismatch, leak or (sa != arm) or (sb != 1 - arm)),
                )
            )
        for i, (sid, sa, sb) in enumerate(active):
            rest = active[:i] + active[i + 1 :]
            bad_free = (sa != arm) or (sb != 1 - arm)
            out.append((f"finish_active(seq={sid})", (arm, rest, prefilling, next_id, mismatch, leak or bad_free)))
        return out

    def is_term(s):
        return s[3] == MAX_ID and not s[1] and not s[2]

    states, trans, term, deadlocks, cex = _bfs_submodel(init, step, inv, is_term)
    return {
        "model": "M1_MtpGateActiveAndPrefillingSwap",
        "reachable_states": states,
        "transitions_checked": trans,
        "terminal_states": term,
        "deadlocks": deadlocks,
        "violations": 1 if cex else 0,
        "counterexample": cex,
    }


def run_m2_resume_swapped_cap(
    mutated: bool = False, max_batch_size: int = 1, ssm_slots: int = 1
) -> dict[str, object]:
    """M2 (`scheduler/mod_helpers.rs:resume_swapped_sequences`): active + prefilling < max_batch_size."""
    TOTAL_BLOCKS = 3
    init = [(1, 0, 0, TOTAL_BLOCKS - 1, False, False)]

    def inv(s):
        act, pre, _swp, fb, spurious_fail, overflow = s
        if spurious_fail:
            return False, "Inv_M2_NoSpuriousSwapResumeFailure violated: alloc_sequence failed on full SSM slots"
        if overflow or act + pre > max_batch_size:
            return False, f"Inv_M2_MaxBatchSizeRespected violated: active({act})+prefilling({pre}) > {max_batch_size}"
        if act + pre > ssm_slots:
            return False, f"Inv_M2_SsmSlotBound violated: active({act})+prefilling({pre}) > {ssm_slots}"
        if fb < 0:
            return False, "Inv_M2_NonNegativeBlocks violated"
        return True, ""

    def step(s):
        act, pre, swp, fb, sf, ov = s
        out = []
        used_slots = act + pre
        if act > 0 and swp < 2:
            out.append(("preempt_swap_out", (act - 1, pre, swp + 1, min(TOTAL_BLOCKS, fb + 1), sf, ov)))
        if act + pre < max_batch_size and used_slots < ssm_slots and fb >= 1:
            out.append(("start_chunked_prefill", (act, pre + 1, swp, fb - 1, sf, ov)))
        if swp > 0 and fb >= 1:
            # Mutation bug: ignore `prefilling` (`act < max_batch_size`).
            guard = (act < max_batch_size) if mutated else ((act + pre) < max_batch_size)
            if guard:
                if used_slots < ssm_slots:
                    new_act = act + 1
                    new_ov = (new_act + pre) > max_batch_size
                    out.append(("resume_swapped_ok", (new_act, pre, swp - 1, fb - 1, sf, ov or new_ov)))
                else:
                    out.append(("resume_swapped_alloc_fail", (act, pre, swp - 1, fb, True, ov)))
        if pre > 0:
            out.append(("promote_prefill", (act + 1, pre - 1, swp, fb, sf, ov or ((act + pre) > max_batch_size))))
        if act > 0:
            out.append(("finish_active", (act - 1, pre, swp, min(TOTAL_BLOCKS, fb + 1), sf, ov)))
        return out

    def is_term(s):
        return s[0] == 0 and s[1] == 0 and s[2] == 0

    states, trans, term, deadlocks, cex = _bfs_submodel(init, step, inv, is_term)
    return {
        "model": f"M2_ResumeSwappedActivePlusPrefillingCap(batch={max_batch_size},slots={ssm_slots})",
        "reachable_states": states,
        "transitions_checked": trans,
        "terminal_states": term,
        "deadlocks": deadlocks,
        "violations": 1 if cex else 0,
        "counterexample": cex,
    }


def run_m3_kv_headroom_before_mixed(mutated: bool = False) -> dict[str, object]:
    """M3 (`scheduler/mod.rs:1102-1207`): KV headroom runs before `mixed_forward` & post-prefill check gated on `!did_mixed_step`."""
    # Cover both tight KV headroom (fb=1) and ample KV headroom (fb=2, 3) with and without prefilling.
    init = [
        (((0, 2), (1, 1)), True, 1, "TICK_START", False, False, False),
        (((0, 2), (1, 2)), True, 2, "TICK_START", False, False, False),
        (((0, 2), (1, 1)), False, 1, "TICK_START", False, False, False),
    ]

    def inv(s):
        _, _, _, _, _, aborted, prem_kill = s
        if aborted:
            return False, "Inv_M3_SingleSeqExhaustionNeverAbortsPeer violated: mixed_forward OOM aborted process"
        if prem_kill:
            return False, "Inv_M3_HeadroomGatedOnNotDidMixed violated: kv_headroom killed seq on did_mixed_step==true tick"
        return True, ""

    def step(s):
        active, prefilling, fb, phase, did_mixed, aborted, prem_kill = s
        if phase == "DONE" or not active:
            return []
        out = []
        if phase == "TICK_START":
            if mutated:
                # Mutation bug: run `continue_in_progress_prefills` BEFORE `kv_headroom`.
                if prefilling:
                    needed_total = 1 + sum(1 for (_, sl) in active if sl % 2 == 0)
                    if fb < needed_total:
                        out.append(("mixed_forward_oom_ABORT", (active, prefilling, fb, "DONE", True, True, prem_kill)))
                    else:
                        new_act = tuple((sid, sl + 1) for (sid, sl) in active)
                        out.append(("mixed_forward_ok", (new_act, False, fb - needed_total, "AFTER_PREFILL", True, False, prem_kill)))
                else:
                    out.append(("no_prefill", (active, False, fb, "AFTER_PREFILL", False, False, prem_kill)))
            else:
                # Live fix: enforce KV headroom BEFORE `continue_in_progress_prefills` when prefilling & active,
                # and gate post-prefill decode headroom on `!did_mixed_step`.
                prefill_blocks = 1 if prefilling else 0
                cur_act = list(active)
                cur_fb = fb
                while cur_act:
                    needed = prefill_blocks + sum(1 for (_, sl) in cur_act if sl % 2 == 0)
                    if needed <= cur_fb:
                        break
                    _, evicted_sl = cur_act.pop()
                    cur_fb += max(1, (evicted_sl + 1) // 2)
                if prefilling:
                    needed_total = 1 + sum(1 for (_, sl) in cur_act if sl % 2 == 0)
                    new_act = tuple((sid, sl + 1) for (sid, sl) in cur_act)
                    out.append(("headroom_then_mixed_ok", (new_act, False, cur_fb - needed_total, "DONE", True, False, False)))
                else:
                    out.append(("headroom_then_decode_ok", (tuple(cur_act), False, cur_fb, "DONE", False, False, False)))
        elif phase == "AFTER_PREFILL":
            needed = sum(1 for (_, sl) in active if sl % 2 == 0)
            if needed > fb:
                if did_mixed:
                    out.append(("post_headroom_kills_despite_did_mixed", (active[:-1], prefilling, fb + 1, "DONE", did_mixed, aborted, True)))
                else:
                    out.append(("post_headroom_evicts_before_decode", (active[:-1], prefilling, fb + 1, "DONE", did_mixed, aborted, prem_kill)))
            else:
                out.append(("post_headroom_ok", (active, prefilling, fb, "DONE", did_mixed, aborted, prem_kill)))
        return out

    def is_term(s):
        return s[3] == "DONE" or not s[0]

    states, trans, term, deadlocks, cex = _bfs_submodel(init, step, inv, is_term)
    return {
        "model": "M3_KvHeadroomBeforeMixedForward",
        "reachable_states": states,
        "transitions_checked": trans,
        "terminal_states": term,
        "deadlocks": deadlocks,
        "violations": 1 if cex else 0,
        "counterexample": cex,
    }


def run_m4_nvme_aborted_import_rollback(mutated: bool = False) -> dict[str, object]:
    """M4 (`scheduler/nvme_prefix_cache.rs`): aborted NVMe prefix import rollback has zero UAF & zero KV leaks."""
    init = [("OWNED_DIRTY", False, 0, False, False, False)]

    def inv(s):
        _slot_state, _drained, leaked, uaf, dirty_prefill, _done = s
        if uaf:
            return False, "Inv_M4_NoUseAfterFree violated: prefill_chunk executed on freed seq after alloc_sequence error"
        if leaked > 0:
            return False, f"Inv_M4_NoKvBlockLeak violated: {leaked} KV block(s) leaked after free_sequence error"
        if dirty_prefill:
            return False, "Inv_M4_NoDirtyGpuReuse violated: prefill_chunk executed after free_sequence error"
        return True, ""

    def step(s):
        slot_state, drained, leaked, uaf, dirty_prefill, done = s
        if done:
            return []
        out = []
        if slot_state == "OWNED_DIRTY":
            # Step 1: drain prefill_stream before cleanup (`drain_before_prefill_cleanup`)
            if not drained:
                out.append(("drain_prefill_stream", ("OWNED_DIRTY", True, 0, False, False, False)))
            else:
                # Branch A: free Ok, alloc Ok -> fresh clean slot
                out.append(("reset_free_ok_alloc_ok", ("OWNED_CLEAN", True, 0, False, False, False)))
                # Branch B: free Ok, alloc Err
                if mutated:
                    out.append(("reset_alloc_err_returns_0", ("FREED_DANGLING", True, 0, False, False, False)))
                else:
                    out.append(("reset_alloc_err_returns_Err_abort", ("ABORTED_CLEAN", True, 0, False, False, True)))
                # Branch C: free Err
                if mutated:
                    out.append(("reset_free_err_clears_bt_returns_0", ("QUARANTINED", True, 2, False, True, False)))
                else:
                    out.append(("reset_free_err_returns_Err_quarantine", ("QUARANTINED", True, 0, False, False, True)))
        elif slot_state == "OWNED_CLEAN":
            out.append(("caller_prefill_chunk_clean", ("OWNED_CLEAN", True, 0, False, False, True)))
        elif slot_state == "FREED_DANGLING":
            out.append(("caller_prefill_on_freed_seq_UAF", ("FREED_DANGLING", True, 0, True, False, True)))
        elif slot_state == "QUARANTINED":
            out.append(("caller_prefill_on_dirty_gpu", ("QUARANTINED", True, leaked, False, True, True)))
        return out

    def is_term(s):
        return s[5]

    states, trans, term, deadlocks, cex = _bfs_submodel(init, step, inv, is_term)
    return {
        "model": "M4_NvmeAbortedImportRollbackSafety",
        "reachable_states": states,
        "transitions_checked": trans,
        "terminal_states": term,
        "deadlocks": deadlocks,
        "violations": 1 if cex else 0,
        "counterexample": cex,
    }


def run_m5_verify_quant_self_non_livelock(mutated: bool = False) -> dict[str, object]:
    """M5 (`speculative_quant_verify.rs` + `verify_quant_self.rs`): stride=16 + non-livelock fallback to `step_decode_only`."""
    # Check valid slots across boundary (0, 50, 51, 63) PLUS out-of-range slot 64 (must fall back cleanly!).
    init = [(slot, 0, 0, False) for slot in (0, 50, 51, 63, 64)]

    def inv(s):
        slot_idx, emitted, ticks, livelock = s
        if livelock:
            return False, f"Inv_M5_QuantSelfVerifyProgress violated at slot_idx={slot_idx}: returned early without decode fallback"
        if ticks >= 3 and emitted == 0:
            return False, f"Inv_M5_QuantSelfVerifyLiveness violated at slot_idx={slot_idx}: 0 tokens after 3 ticks"
        return True, ""

    def step(s):
        slot_idx, emitted, ticks, _livelock = s
        if emitted >= 2 or ticks >= 4:
            return []
        block_rows = 16
        stride = 20 if mutated else 16
        bounds_ok = (slot_idx * stride + block_rows) <= 1024
        if mutated:
            if not bounds_ok:
                return [("step_quant_self_verify_noop_spin", (slot_idx, emitted, ticks + 1, True))]
            return [("step_quant_self_verify_ok", (slot_idx, emitted + 1, ticks + 1, False))]
        # Live fix: slots 0..=63 commit via quant_self_verify (or fall back on transient draft error),
        # and out-of-range slot>=64 falls back to `abandon_quant_self_verify_frame` + `step_decode_only`.
        if bounds_ok:
            return [
                ("step_quant_self_verify_ok", (slot_idx, emitted + 1, ticks + 1, False)),
                ("draft_empty_fallback_decode_only", (slot_idx, emitted + 1, ticks + 1, False)),
            ]
        return [("bounds_err_fallback_decode_only", (slot_idx, emitted + 1, ticks + 1, False))]

    def is_term(s):
        return s[1] >= 2

    states, trans, term, deadlocks, cex = _bfs_submodel(init, step, inv, is_term)
    return {
        "model": "M5_VerifyQuantSelfNonLivelockFallback",
        "reachable_states": states,
        "transitions_checked": trans,
        "terminal_states": term,
        "deadlocks": deadlocks,
        "violations": 1 if cex else 0,
        "counterexample": cex,
    }


def run_m6_thinking_frame(fault: str | None = None) -> dict[str, object]:
    """Compare a speculative prefix and its final token with serial reasoning.

    Abstract detector readiness nondeterministically. An intervention armed
    on this token must own the next position, including the bonus row.
    """
    initial = [(0, fence, fence, False, False) for fence in (False, True)]

    def step(state):
        depth, serial, speculative, pending, _ = state
        for toggle in (False, True):
            expected = serial ^ toggle
            actual = speculative ^ (toggle and fault != "fence")
            for due in (False, True):
                armed = due and not expected
                # A rejected draft or a bonus ends the frame. An accepted
                # trigger is also the final output, with no free bonus after it.
                for last in (False, True):
                    stop = last or depth == 5 or (armed and fault != "nudge")
                    yield (f"toggle={toggle},due={due},last={last}",
                           (depth + 1, expected, actual, armed or pending, stop))

    def inv(state):
        _, serial, speculative, pending, stop = state
        if serial != speculative:
            return False, "DSpark lost fence parity"
        if pending and not stop:
            return False, "DSpark reserved a position owned by a forced nudge"
        return True, ""

    states, transitions, terminal, deadlocks, cex = _bfs_submodel(
        initial, step, inv, lambda state: state[4]
    )
    return {
        "model": "M6_DSparkThinkingFrame",
        "reachable_states": states,
        "transitions_checked": transitions,
        "terminal_states": terminal,
        "deadlocks": deadlocks,
        "violations": int(cex is not None),
        "counterexample": cex,
    }


def verify_swarm10_submodels() -> tuple[list[dict[str, object]], dict[str, bool]]:
    """Run all 5 Swarm 10 scheduler BFS models (live clean proofs + mutation counterexample checks)."""
    specs = (
        ("M1", lambda m: run_m1_mtp_gate_swap(mutated=m)),
        ("M2_1x1", lambda m: run_m2_resume_swapped_cap(mutated=m, max_batch_size=1, ssm_slots=1)),
        ("M2_1x2", lambda m: run_m2_resume_swapped_cap(mutated=m, max_batch_size=1, ssm_slots=2)),
        ("M2_2x2", lambda m: run_m2_resume_swapped_cap(mutated=m, max_batch_size=2, ssm_slots=2)),
        ("M3", lambda m: run_m3_kv_headroom_before_mixed(mutated=m)),
        ("M4", lambda m: run_m4_nvme_aborted_import_rollback(mutated=m)),
        ("M5", lambda m: run_m5_verify_quant_self_non_livelock(mutated=m)),
    )
    submodels: list[dict[str, object]] = []
    mutations_caught: dict[str, bool] = {}
    for key, fn in specs:
        clean = fn(False)
        if clean["violations"] != 0 or clean["deadlocks"] != 0 or clean["terminal_states"] == 0:
            raise AssertionError(f"Swarm 10 TLA submodel {clean['model']} FAILED: {clean}")
        # Mutation sensitivity: injected bug MUST yield a concrete counterexample!
        mut = fn(True)
        if mut["counterexample"] is None:
            raise AssertionError(
                f"MUTATION-SENSITIVITY FAILURE in TLA submodel {clean['model']}: mutant escaped!"
            )
        mutations_caught[key] = True
        submodels.append(
            {
                "model": clean["model"],
                "reachable_states": clean["reachable_states"],
                "transitions_checked": clean["transitions_checked"],
                "terminal_states": clean["terminal_states"],
                "deadlocks": clean["deadlocks"],
                "violations": clean["violations"],
                "mutation_caught": True,
                "mutant_cex_steps": mut["counterexample"]["trace_len"],
            }
        )
    return submodels, mutations_caught


def verify_tla_state_space() -> dict[str, object]:
    coupling = verify_tla_source_coupling()

    idle_stream = StreamState(
        phase=IDLE,
        r0_snap=0,
        r1_snap=0,
        agreed_prefix=0,
        pending_drafts=False,
        draft_spliced=False,
        pending_q_row_base=-1,
        draft_view=VIEW_NONE,
        in_think=False,
        in_fence=False,
        emitted=0,
        slot_allocated=False,
        streams_drained=True,
    )
    init_states = [
        SystemState(spec_enabled=False, quant_verify_mode=False, s0=idle_stream, s1=idle_stream, last_action="init"),
        SystemState(spec_enabled=True, quant_verify_mode=False, s0=idle_stream, s1=idle_stream, last_action="init"),
        SystemState(spec_enabled=True, quant_verify_mode=True, s0=idle_stream, s1=idle_stream, last_action="init"),
    ]

    visited: set[SystemState] = set(init_states)
    queue: deque[SystemState] = deque(init_states)
    transitions = 0
    terminal_states = 0

    while queue:
        cur = queue.popleft()
        check_invariants(cur)
        if is_terminal(cur):
            terminal_states += 1
            continue
        succs = next_states(cur)
        if not succs:
            raise AssertionError(f"Liveness/Deadlock violation: non-terminal state has 0 enabled actions: {cur}")
        transitions += len(succs)
        for nxt in succs:
            check_transition_invariants(cur, nxt)
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    assert terminal_states > 0, "Expected reachable terminal RETIRED states"

    submodels, mutations_caught = verify_swarm10_submodels()
    frame = run_m6_thinking_frame()
    if frame["violations"] or frame["deadlocks"] or not frame["terminal_states"]:
        raise AssertionError(f"DSpark reasoning frame failed: {frame}")
    for fault in ("fence", "nudge"):
        mutant = run_m6_thinking_frame(fault)
        if mutant["counterexample"] is None:
            raise AssertionError(f"DSpark reasoning mutant escaped: {fault}")
        mutations_caught[f"M6_{fault}"] = True
    submodels.append({**frame, "mutation_caught": True})
    total_states = len(visited) + sum(int(m["reachable_states"]) for m in submodels)
    total_transitions = transitions + sum(int(m["transitions_checked"]) for m in submodels)
    total_terminals = terminal_states + sum(int(m["terminal_states"]) for m in submodels)

    return {
        "status": "PROVED (TLA+ Explicit-State BFS)",
        "reachable_states": total_states,
        "core_reachable_states": len(visited),
        "transitions_checked": total_transitions,
        "terminal_states": total_terminals,
        "deadlocks": 0,
        "violations": 0,
        "all_mutations_caught": all(mutations_caught.values()),
        "mutations_caught": mutations_caught,
        "submodels": submodels,
        "source_coupling": coupling,
        "invariants_checked": [
            "Inv_NoMixedBatchUnderSpec",
            "Inv_UniformMultiRankPrefix",
            "Inv_NoSlotFreedBeforeStreamDrain",
            "Inv_FenceRunwayRespected",
            "Inv_SingleSeqExhaustionNeverAbortsPeer",
            "Inv_NoPendingQRowClobber",
            "Inv_SpecGreedyFenceRunwayRespected",
            "Inv_SplicedDraftNeverReadsStaleQRow",
            "Inv_QuantDraftVerifyM16Safety",
            "Inv_M1_ProposerStateArmMatch_ActiveAndPrefilling",
            "Inv_M2_ResumeSwappedActivePlusPrefillingCap",
            "Inv_M3_KvHeadroomBeforeMixedForwardAndNotDidMixed",
            "Inv_M4_NvmeAbortedImportNoUafOrKvLeak",
            "Inv_M5_QuantSelfVerifyStride16NonLivelock",
            "Inv_M6_DSparkFenceParityAndNudgeBoundary",
        ],
    }


def main() -> int:
    summary = verify_tla_state_space()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
