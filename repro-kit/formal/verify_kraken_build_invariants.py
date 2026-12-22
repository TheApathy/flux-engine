#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Kraken-style source-coupled Z3 SMT formal invariants for Flux Engine builds.

Inspired by Google Security Engineering's "Formal Verification in the Age of
LLMs: Trust, Scale, and Kraken" (Dec 2026), every theorem in this module:
  1. Exposes separate `(premises, negated_conclusion)` builders so
     `verify_spec_soundness.py` can mechanically prove both non-vacuity
     (`premises` alone is SAT) and mutation sensitivity (breaking the invariant
     yields a concrete SAT counterexample).
  2. Couples directly to the live production Rust/YAML sources (Theorem K6),
     eliminating silent drift between formal specs and shipped engine code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Callable

import z3


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class KrakenTheoremResult:
    name: str
    status: str
    elapsed_ms: float
    statement: str
    bound_sources: tuple[str, ...]


def _prove_pair(
    name: str,
    statement: str,
    bound_sources: tuple[str, ...],
    builder: Callable[[bool], tuple[list[z3.BoolRef], list[z3.BoolRef]]],
) -> KrakenTheoremResult:
    t0 = time.perf_counter()
    premises, neg_conclusion = builder(False)
    solver = z3.Solver()
    solver.add(*premises)
    solver.add(*neg_conclusion)
    res = solver.check()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res != z3.unsat:
        model = str(solver.model()) if res == z3.sat else str(res)
        raise AssertionError(
            f"Kraken theorem FAILED for {name}: status={res}, counterexample={model}"
        )
    return KrakenTheoremResult(
        name=name,
        status="PROVED (UNSAT)",
        elapsed_ms=round(elapsed_ms, 2),
        statement=statement,
        bound_sources=bound_sources,
    )


def build_k1_swap_env_isolation(mutated: bool = False) -> tuple[list[z3.BoolRef], list[z3.BoolRef]]:
    """K1: Cross-model `swap_env` isolation across `exec()` and `offload`."""
    # Symbolic key provenance:
    #   0 = operator-exported (must survive reexec/offload)
    #   1 = recipe/profile-injected (must be stripped)
    #   2 = auto_profile-synthesized (must be stripped)
    #   3 = FLUX_->ATLAS_ alias of a profile-owned key (must be stripped)
    #   4 = dflash_lookup-implied control (must be stripped)
    provenance = z3.Int("provenance")
    new_profile_sets = z3.Bool("new_profile_sets")

    premises = [provenance >= 0, provenance <= 4]

    # Production behavior: every non-operator key (1..=4) is recorded in `profile_set`.
    # Mutation bug: `auto_profile` (provenance == 2) fails to call `record_profile_set`.
    if mutated:
        in_profile_set = z3.Or(provenance == 1, provenance == 3, provenance == 4)
    else:
        in_profile_set = provenance >= 1

    # `reexec_env` strips any key in `profile_set` and then applies `new_profile_sets`.
    survives_strip = z3.Not(in_profile_set)
    present_after_offload = survives_strip
    present_after_switch = z3.Or(survives_strip, new_profile_sets)

    # Safety property:
    #   (a) Operator keys (0) always survive offload and switch.
    #   (b) Non-operator keys (1..=4) never survive offload, and survive switch
    #       only if explicitly set by the target model's new profile.
    prop_operator = z3.Implies(
        provenance == 0,
        z3.And(present_after_offload, present_after_switch),
    )
    prop_no_leak = z3.Implies(
        provenance >= 1,
        z3.And(
            z3.Not(present_after_offload),
            z3.Implies(z3.Not(new_profile_sets), z3.Not(present_after_switch)),
        ),
    )
    return premises, [z3.Not(z3.And(prop_operator, prop_no_leak))]


def build_k2_kv_pool_pure_attn_no_bloat(
    mutated: bool = False,
) -> tuple[list[z3.BoolRef], list[z3.BoolRef]]:
    """K2: Pure-attention models never widen KV pool to `ssm_cache_slots` & respect UMA budget."""
    ssm_layers = z3.Int("ssm_layers")
    prefix_active = z3.Bool("prefix_active")
    max_batch = z3.Int("max_batch")
    ssm_cache_slots = z3.Int("ssm_cache_slots")
    mem_avail = z3.Int("mem_avail")
    floor_bytes = z3.Int("floor_bytes")
    step6_reserve = z3.Int("step6_reserve")
    merged_gateup_on = z3.Bool("merged_gateup_on")
    merged_gateup_bytes = z3.Int("merged_gateup_bytes")

    premises = [
        ssm_layers >= 0,
        ssm_layers <= 128,
        max_batch >= 1,
        max_batch <= 64,
        ssm_cache_slots >= max_batch,
        ssm_cache_slots <= 256,
        mem_avail >= 0,
        floor_bytes >= 0,
        step6_reserve >= 0,
        merged_gateup_bytes > 0,
        merged_gateup_bytes <= 16 * (1 << 30),
    ]

    # Production behavior: only widen KV slots when prefix_active AND ssm_layers > 0.
    # Mutation bug: forget `ssm_layers > 0` gate (3x KV bloat on Muse Glimmer).
    if mutated:
        widen = z3.And(prefix_active, ssm_cache_slots > max_batch)
    else:
        widen = z3.And(prefix_active, ssm_layers > 0, ssm_cache_slots > max_batch)
    effective_slots = z3.If(widen, ssm_cache_slots, max_batch)

    total_reserve = floor_bytes + step6_reserve + z3.If(merged_gateup_on, merged_gateup_bytes, 0)
    kv_budget = z3.If(mem_avail > total_reserve, mem_avail - total_reserve, 0)

    prop_no_bloat = z3.Implies(
        z3.Or(ssm_layers == 0, z3.Not(prefix_active)),
        effective_slots == max_batch,
    )
    prop_bounded = z3.Implies(
        mem_avail >= total_reserve,
        kv_budget + total_reserve <= mem_avail,
    )
    prop_merged_reserved = z3.Implies(
        z3.And(merged_gateup_on, mem_avail >= total_reserve),
        kv_budget + floor_bytes + step6_reserve + merged_gateup_bytes <= mem_avail,
    )
    return premises, [z3.Not(z3.And(prop_no_bloat, prop_bounded, prop_merged_reserved))]


def build_k3_dsv41_uma_headroom_floor_dominance(
    mutated: bool = False,
) -> tuple[list[z3.BoolRef], list[z3.BoolRef]]:
    """K3: DeepSeek-V4.1 `Fq15RoutedMoe` UMA headroom dominates startup floor + batch reserve."""
    requested = z3.BitVec("requested", 64)
    startup_floor = z3.BitVec("startup_floor", 64)
    safety_margin = z3.BitVecVal(512 << 20, 64)
    min_floor_7p5g = z3.BitVecVal((15 * (1 << 30)) // 2, 64)
    max_batch = z3.BitVec("max_batch", 64)
    per_seq = z3.BitVecVal(300 << 20, 64)
    floor_override = z3.Bool("floor_override")

    # Realistic hardware envelope (< 1 TiB RAM, batch <= 64) so additions don't wrap.
    one_tib = z3.BitVecVal(1 << 40, 64)
    premises = [
        z3.ULE(requested, one_tib),
        z3.ULE(startup_floor, one_tib),
        z3.UGE(startup_floor, z3.BitVecVal(4 << 30, 64)),
        z3.ULE(max_batch, z3.BitVecVal(64, 64)),
    ]

    eff_batch = z3.If(z3.UGT(max_batch, z3.BitVecVal(1, 64)), max_batch, z3.BitVecVal(1, 64))
    batch_reserve = eff_batch * per_seq
    dynamic_min = startup_floor + safety_margin + batch_reserve
    min_safe = z3.If(z3.UGT(dynamic_min, min_floor_7p5g), dynamic_min, min_floor_7p5g)

    # Production behavior: clamp up to `min_safe` unless `floor_override` is explicitly set.
    # Mutation bug: honor raw `requested` (e.g. 4.5 GiB) without clamping to `startup_floor`.
    if mutated:
        clamped = requested
    else:
        clamped = z3.If(
            floor_override,
            requested,
            z3.If(z3.ULT(requested, min_safe), min_safe, requested),
        )

    prop_dominates = z3.Implies(
        z3.Not(floor_override),
        z3.And(
            z3.UGE(clamped, startup_floor + safety_margin + batch_reserve),
            z3.UGE(clamped, min_floor_7p5g),
            z3.UGE(clamped, requested),
        ),
    )
    prop_override_honored = z3.Implies(floor_override, clamped == requested)
    return premises, [z3.Not(z3.And(prop_dominates, prop_override_honored))]


def build_k4_glimmer_grammar_and_tool_close_safety(
    mutated: bool = False,
) -> tuple[list[z3.BoolRef], list[z3.BoolRef]]:
    """K4: Muse Glimmer grammar dormancy across `<|eom|>` & request-aware tool channel close."""
    was_thinking = z3.Bool("was_thinking")
    has_grammar = z3.Bool("has_grammar")
    # token_event: 0 = regular token, 1 = natural <|eom|>, 2 = close-tail <|message|> commit
    token_event = z3.Int("token_event")
    tools_active = z3.Bool("tools_active")
    # tool_choice: 0 = None, 1 = Auto/Required, 2 = Specific
    tool_choice = z3.Int("tool_choice")

    premises = [
        token_event >= 0,
        token_event <= 2,
        tool_choice >= 0,
        tool_choice <= 2,
    ]

    # Production grammar transition on multi-token channel-close model:
    #   - If `was_thinking` and `token_event == 1` (`<|eom|>`) and `has_grammar`:
    #     keep `still_thinking = True` (grammar dormant) while forcing `<|start|>assistant to=user<|message|>`.
    # Mutation bug: flip `still_thinking = False` immediately on `<|eom|>`, activating XGrammar early.
    if mutated:
        still_thinking = z3.If(
            z3.Not(was_thinking),
            z3.BoolVal(False),
            z3.If(token_event == 0, z3.BoolVal(True), z3.BoolVal(False)),
        )
    else:
        still_thinking = z3.If(
            z3.Not(was_thinking),
            z3.BoolVal(False),
            z3.If(
                token_event == 2,
                z3.BoolVal(False),
                z3.If(token_event == 1, has_grammar, z3.BoolVal(True)),
            ),
        )
    grammar_active = z3.And(has_grammar, z3.Not(still_thinking))

    # Request-aware channel close target:
    #   0 = UserChannel (`to=user<|message|>`)
    #   1 = ToolOpen (`to` + post-close self/thought ban)
    #   2 = SpecificTool (`to=<fn><|message|>`)
    close_mode = z3.If(
        z3.Or(z3.Not(tools_active), tool_choice == 0),
        z3.IntVal(0),
        z3.If(tool_choice == 2, z3.IntVal(2), z3.IntVal(1)),
    )

    prop_no_early_grammar = z3.Implies(
        z3.And(was_thinking, token_event == 1),
        z3.Not(grammar_active),
    )
    prop_commit_activates = z3.Implies(
        z3.And(was_thinking, token_event == 2),
        z3.And(z3.Not(still_thinking), grammar_active == has_grammar),
    )
    prop_tool_safe_close = z3.Implies(
        z3.And(tools_active, tool_choice >= 1),
        close_mode != 0,
    )
    prop_specific_exact = z3.Implies(
        z3.And(tools_active, tool_choice == 2),
        close_mode == 2,
    )
    return premises, [
        z3.Not(
            z3.And(
                prop_no_early_grammar,
                prop_commit_activates,
                prop_tool_safe_close,
                prop_specific_exact,
            )
        )
    ]


def build_k5_explicit_kv_dtype_preservation(
    mutated: bool = False,
) -> tuple[list[z3.BoolRef], list[z3.BoolRef]]:
    """K5: Explicit `--kv-cache-dtype` CLI flag is never overwritten by model defaults."""
    # dtype encoding: 0 = fp8, 1 = bf16, 2 = int4
    explicit_present = z3.Bool("explicit_present")
    explicit_val = z3.Int("explicit_val")
    model_default = z3.Int("model_default")

    premises = [
        explicit_val >= 0,
        explicit_val <= 2,
        model_default >= 0,
        model_default <= 2,
    ]

    # Production behavior: `Option<String>` distinguishes `Some("fp8")` from `None`.
    # Mutation bug: treat `explicit_val == 0` ("fp8") as if flag were omitted!
    if mutated:
        resolved = z3.If(
            z3.And(explicit_present, explicit_val != 0),
            explicit_val,
            model_default,
        )
    else:
        resolved = z3.If(explicit_present, explicit_val, model_default)

    prop_explicit = z3.Implies(explicit_present, resolved == explicit_val)
    prop_omitted = z3.Implies(z3.Not(explicit_present), resolved == model_default)
    return premises, [z3.Not(z3.And(prop_explicit, prop_omitted))]


def build_k7_xgrammar_object_props_clamp(
    mutated: bool = False,
) -> tuple[list[z3.BoolRef], list[z3.BoolRef]]:
    """K7: Clamping JSON Schema `maxProperties`/`minProperties` in `i64` prevents `i32` wrap OOB."""
    n = z3.BitVec("n_props", 64)
    max_props = z3.BitVec("max_props", 64)
    # Valid JSON Schema non-negative safe integers (up to 2^53 - 1) and realistic object sizes.
    premises = [
        z3.UGE(n, z3.BitVecVal(2, 64)),
        z3.ULE(n, z3.BitVecVal(256, 64)),
        max_props >= z3.BitVecVal(0, 64),
        max_props <= z3.BitVecVal((1 << 53) - 1, 64),
    ]

    # Production fix: clamp in i64 before narrowing to i32, and saturate subtraction at 0.
    # Mutation bug: raw `max_props as i32` wraps `2^31` to `i32::MIN`, then `- 1` wraps to `i32::MAX`.
    if mutated:
        max_cap32 = z3.Extract(31, 0, max_props)
        kmax_last = z3.If(max_cap32 < z3.Extract(31, 0, n), max_cap32, z3.Extract(31, 0, n))
        kmax_prev = kmax_last - z3.BitVecVal(1, 32)
    else:
        clamped64 = z3.If(max_props < n, max_props, n)
        max_cap32 = z3.Extract(31, 0, clamped64)
        kmax_last = max_cap32
        kmax_prev = z3.If(
            kmax_last > z3.BitVecVal(0, 32),
            kmax_last - z3.BitVecVal(1, 32),
            z3.BitVecVal(0, 32),
        )

    n32 = z3.Extract(31, 0, n)
    prop_in_bounds = z3.And(
        kmax_last >= z3.BitVecVal(0, 32),
        kmax_last <= n32,
        kmax_prev >= z3.BitVecVal(0, 32),
        kmax_prev <= kmax_last,
    )
    return premises, [z3.Not(prop_in_bounds)]


def build_k8_dflash_narrowed_vocab_promotion(
    mutated: bool = False,
) -> tuple[list[z3.BoolRef], list[z3.BoolRef]]:
    """K8: DFlash2 promotes CLI default `100_000`/`0` to narrowed `config_vocab` when `drafter >= config`."""
    config_vocab = z3.Int("config_vocab")
    drafter_vocab = z3.Int("drafter_vocab")
    requested_vocab = z3.Int("requested_vocab")
    default_cli = 100_000

    premises = [
        config_vocab > default_cli,
        config_vocab <= 300_000,
        drafter_vocab >= config_vocab,
        drafter_vocab <= 300_000,
        requested_vocab >= 0,
        requested_vocab <= 300_000,
    ]

    # Production fix: promote `0` or `DEFAULT_CLI_MTP_VOCAB_SIZE` whenever `drafter_vocab >= config_vocab`.
    # Mutation bug: require strict equality `drafter_vocab == config_vocab` (truncates Qwen4 248077 vs 248320).
    if mutated:
        promote = z3.And(
            drafter_vocab == config_vocab,
            z3.Or(requested_vocab == 0, requested_vocab == default_cli),
        )
    else:
        promote = z3.And(
            drafter_vocab >= config_vocab,
            z3.Or(requested_vocab == 0, requested_vocab == default_cli),
        )
    resolved = z3.If(
        promote,
        config_vocab,
        z3.If(requested_vocab < config_vocab, requested_vocab, config_vocab),
    )

    prop_default_full = z3.Implies(
        z3.Or(requested_vocab == 0, requested_vocab == default_cli),
        resolved == config_vocab,
    )
    prop_explicit_cap = z3.Implies(
        z3.And(requested_vocab > 0, requested_vocab != default_cli, requested_vocab <= config_vocab),
        resolved == requested_vocab,
    )
    return premises, [z3.Not(z3.And(prop_default_full, prop_explicit_cap))]


def build_k9_scheduler_swapped_no_deadlock(
    mutated: bool = False,
) -> tuple[list[z3.BoolRef], list[z3.BoolRef]]:
    """K9: Scheduler `cv.wait` never parks when `swapped > 0`, preventing permanent client hangs."""
    active = z3.Int("active")
    prefilling = z3.Int("prefilling")
    swapped = z3.Int("swapped")
    pending = z3.Int("pending")
    closed = z3.Bool("closed")

    premises = [
        active >= 0,
        active <= 64,
        prefilling >= 0,
        prefilling <= 64,
        swapped >= 0,
        swapped <= 64,
        pending >= 0,
        pending <= 64,
    ]

    # Production fix: only enter `cv.wait` when active == 0 && prefilling == 0 && swapped == 0.
    # Mutation bug: omit `swapped == 0` -> blocks forever when pending == 0 && swapped > 0.
    if mutated:
        enters_cv_wait = z3.And(active == 0, prefilling == 0, pending == 0, z3.Not(closed))
    else:
        enters_cv_wait = z3.And(
            active == 0, prefilling == 0, swapped == 0, pending == 0, z3.Not(closed)
        )

    prop_no_deadlock = z3.Implies(swapped > 0, z3.Not(enters_cv_wait))
    prop_idle_sleeps = z3.Implies(
        z3.And(active == 0, prefilling == 0, swapped == 0, pending == 0, z3.Not(closed)),
        enters_cv_wait,
    )
    return premises, [z3.Not(z3.And(prop_no_deadlock, prop_idle_sleeps))]


def build_k10_kv_spill_and_turbo3_bounds(
    mutated: bool = False,
) -> tuple[list[z3.BoolRef], list[z3.BoolRef]]:
    """K10: `KvSpillManager::has_space` never wraps `u64` & `Turbo3` never under-allocates bytes."""
    used = z3.BitVec("used", 64)
    est = z3.BitVec("est", 64)
    max_b = z3.BitVec("max_b", 64)
    elems = z3.Int("elems")

    premises = [
        elems >= 1,
        elems <= 1_000_000,
    ]

    # Production fix: checked_add on u64 + ceiling `(elems * 3 + 7) / 8` for Turbo3.
    # Mutation bug: wrapping `used + est <= max_b` + floor `(elems / 8) * 3 + ((elems % 8) * 3) / 8`.
    used_ext = z3.ZeroExt(1, used)
    est_ext = z3.ZeroExt(1, est)
    max_ext = z3.ZeroExt(1, max_b)
    exact_sum = used_ext + est_ext
    no_overflow = z3.ULE(exact_sum, z3.BitVecVal((1 << 64) - 1, 65))
    if mutated:
        has_space = z3.ULE(used + est, max_b)
        turbo3_bytes = (elems / 8) * 3 + ((elems % 8) * 3) / 8
    else:
        has_space = z3.And(no_overflow, z3.ULE(used + est, max_b))
        turbo3_bytes = (elems * 3 + 7) / 8

    prop_quota = z3.Implies(has_space, z3.ULE(exact_sum, max_ext))
    prop_turbo3_fits = turbo3_bytes * 8 >= elems * 3
    return premises, [z3.Not(z3.And(prop_quota, prop_turbo3_fits))]


THEOREM_SPECS: tuple[
    tuple[str, str, tuple[str, ...], Callable[[bool], tuple[list[z3.BoolRef], list[z3.BoolRef]]]],
    ...,
] = (
    (
        "K1_SwapEnvCrossModelIsolation",
        "forall env key provenance in {operator, recipe, auto_profile, flux_alias, dflash_lookup}: offload & switch strip 100% of non-operator keys while preserving 100% of operator keys",
        (
            "crates/spark-server/src/main_modules/swap_env.rs",
            "crates/spark-server/src/main_modules/auto_profile.rs",
            "crates/spark-server/src/main.rs",
        ),
        build_k1_swap_env_isolation,
    ),
    (
        "K2_KvPoolPureAttentionNoSsmBloat",
        "forall ssm_layers, prefix_active, max_batch, cache_slots, merged_gateup: pure-attention models keep effective_slots == max_batch and kv_budget + step6 + merged_gateup + floor <= MemAvailable",
        (
            "crates/spark-model/src/factory/build.rs",
            "crates/spark-server/src/main_modules/serve_phases/preflight.rs",
            "crates/spark-server/src/main_modules/serve_phases/fit_estimate.rs",
        ),
        build_k2_kv_pool_pure_attn_no_bloat,
    ),
    (
        "K3_Dsv41UmaHeadroomFloorDominance",
        "forall u64 requested, startup_floor, batch<=64: !floor_override => clamped UMA headroom >= max(startup_floor + 512 MiB + max(batch,1)*300 MiB, 7.5 GiB)",
        (
            "crates/spark-model/src/weight_loader/deepseek_v41/fq15_moe.rs",
            "crates/spark-server/src/main_modules/serve_phases/preflight.rs",
        ),
        build_k3_dsv41_uma_headroom_floor_dominance,
    ),
    (
        "K4_MuseGlimmerGrammarChannelCloseSafety",
        "forall thinking/grammar/tool states: natural <|eom|> never activates XGrammar before <|message|>, and tools_active forced close never traps into to=user",
        (
            "crates/spark-server/src/scheduler/think_budget_nudge.rs",
            "crates/spark-server/src/muse_glimmer.rs",
        ),
        build_k4_glimmer_grammar_and_tool_close_safety,
    ),
    (
        "K5_ExplicitKvDtypePreservation",
        "forall explicit Option<KvDtype> and model_default: Some(d) is preserved verbatim (including Some(fp8)) while None resolves to model_default",
        (
            "crates/spark-server/src/cli.rs",
            "crates/spark-server/src/main_modules/auto_profile.rs",
            "crates/spark-server/src/main_modules/serve_phases/kv_cache.rs",
        ),
        build_k5_explicit_kv_dtype_preservation,
    ),
    (
        "K7_XGrammarObjectPropsClampNoOverflow",
        "forall n in 2..=256, maxProperties in 0..2^53: i64 clamp + saturating_sub(1) prevents i32 wrap OOB panic in xgrammar",
        ("crates/xgrammar/src/schema/gen_object_props_constrained.rs",),
        build_k7_xgrammar_object_props_clamp,
    ),
    (
        "K8_DFlashTargetVocabPromotionNarrowed",
        "forall drafter_vocab >= config_vocab > 100k: CLI default 100k/0 promotes to full narrowed config_vocab while explicit caps are preserved",
        (
            "crates/spark-model/src/factory/build.rs",
            "crates/spark-server/src/main_modules/model_catalog.rs",
        ),
        build_k8_dflash_narrowed_vocab_promotion,
    ),
    (
        "K9_SchedulerSwappedWakeAndNoDeadlock",
        "forall active, prefilling, swapped, pending: scheduler cv.wait never parks while swapped > 0",
        (
            "crates/spark-server/src/scheduler/mod_helpers.rs",
            "crates/spark-server/src/scheduler/mod.rs",
        ),
        build_k9_scheduler_swapped_no_deadlock,
    ),
    (
        "K10_KvSpillTurbo3AndDisaggBoundsSafety",
        "forall u64 used, est, max_b and elems in 1..=1e6: checked_add prevents quota bypass wrap and Turbo3 bytes*8 >= elems*3",
        (
            "crates/spark-runtime/src/kv_spill.rs",
            "crates/spark-runtime/src/kv_cache.rs",
        ),
        build_k10_kv_spill_and_turbo3_bounds,
    ),
)

SOURCE_COUPLING_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "crates/spark-model/src/factory/build.rs",
        (
            r"fn effective_kv_ssm_cache_slots_for_pool",
            r"ATLAS_CUBLASLT_NVFP4_MERGED_GATEUP",
            r"drafter\.vocab_size\s*>=\s*config\.vocab_size",
        ),
    ),
    (
        "crates/spark-model/src/weight_loader/deepseek_v41/fq15_moe.rs",
        (
            r"fn effective_fq15_uma_headroom_bytes",
            r"floor_override_selected",
        ),
    ),
    (
        "crates/spark-model/src/weight_loader/deepseek_v41/fq4_arena.rs",
        (
            r"fn effective_fq4_uma_headroom_bytes",
            r"fn resolve_fq4_resident_slots",
        ),
    ),
    (
        "crates/spark-server/src/main_modules/swap_env.rs",
        (
            r"pub\(crate\)\s+fn\s+record_profile_set",
            r"fn\s+process_flags_with_bound",
        ),
    ),
    (
        "crates/spark-server/src/main_modules/auto_profile.rs",
        (
            r"record_profile_set",
            r"ATLAS_MEM_FLOOR_MIB",
            r"GLM53_BLACKWELL_DEFAULTS",
        ),
    ),
    (
        "crates/spark-server/src/cli.rs",
        (
            r"pub\s+kv_cache_dtype:\s*Option<String>",
            r"fn\s+effective_kv_cache_dtype",
        ),
    ),
    (
        "crates/spark-server/src/main_modules/serve_phases/kv_cache.rs",
        (r"fn\s+resolve_effective_kv_dtype_str",),
    ),
    (
        "crates/spark-server/src/scheduler/think_budget_nudge.rs",
        (
            r"fn\s+should_defer_eom_for_grammar",
            r"enum\s+ChannelClosePolicy",
        ),
    ),
    (
        "crates/spark-server/src/main_modules/serve_phases/preflight.rs",
        (
            r"fn\s+preflight_reserve_dsv41",
            r"merged_gate_up_bytes",
        ),
    ),
    (
        "crates/spark-server/src/main_modules/model_catalog.rs",
        (
            r"fn\s+pair_drafter_with",
            r"--max-batch-size",
        ),
    ),
    (
        "crates/spark-server/src/recipe/builtin/muse-glimmer-1.5-30b-dflash2-local.yaml",
        (r"resident_gb:\s*3[2-9]",),
    ),
    (
        "crates/xgrammar/src/schema/gen_object_props_constrained.rs",
        (
            r"saturating_sub\(1\)",
            r"\.min\(i64::from\(n\)\)",
        ),
    ),
    (
        "crates/spark-runtime/src/kv_spill.rs",
        (r"checked_add\(estimated_bytes\)",),
    ),
    (
        "crates/spark-runtime/src/kv_cache.rs",
        (r"\.div_ceil\(8\)",),
    ),
    (
        "crates/spark-runtime/src/radix_tree/inner.rs",
        (r"struct\s+SubblockPinGroup",),
    ),
    (
        "crates/spark-server/src/main_modules/mem_watch.rs",
        (
            r'"/decisions"',
            r'"/systemone"',
            r'"/v1/systemone"',
        ),
    ),
    (
        "crates/spark-server/src/main_modules/middleware.rs",
        (r"fn\s+is_rate_limited_path",),
    ),
    (
        "crates/spark-server/src/api/model_control.rs",
        (r"WriteGate",),
    ),
    (
        "crates/spark-server/src/api/disagg.rs",
        (r"vocab_size",),
    ),
)

FORBIDDEN_SOURCE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "crates/spark-server/src/main_modules/serve_phases/build.rs",
        (r"std::env::set_var",),
    ),
)


def verify_source_coupling() -> tuple[KrakenTheoremResult, dict[str, str]]:
    """K6: Verify live production Rust & YAML files still implement the modeled guards."""
    t0 = time.perf_counter()
    digests: dict[str, str] = {}
    missing: list[str] = []
    bound: list[str] = []
    for rel, patterns in SOURCE_COUPLING_RULES:
        bound.append(rel)
        path = ROOT / rel
        if not path.is_file():
            missing.append(f"{rel}: file missing")
            continue
        raw = path.read_bytes()
        digests[rel] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        for pat in patterns:
            if not re.search(pat, text):
                missing.append(f"{rel}: missing required guard pattern `{pat}`")
    for rel, patterns in FORBIDDEN_SOURCE_PATTERNS:
        path = ROOT / rel
        if not path.is_file():
            missing.append(f"{rel}: file missing")
            continue
        raw = path.read_bytes()
        digests[rel] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        for pat in patterns:
            if re.search(pat, text):
                missing.append(f"{rel}: forbidden pattern `{pat}` present")
    if missing:
        raise AssertionError(
            "K6_SourceCoupledProductionFidelity FAILED (model-to-code drift detected):\n  - "
            + "\n  - ".join(missing)
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return (
        KrakenTheoremResult(
            name="K6_SourceCoupledProductionFidelity",
            status="PROVED (SOURCE-COUPLED)",
            elapsed_ms=round(elapsed_ms, 2),
            statement=(
                f"all {len(SOURCE_COUPLING_RULES)} live production Rust/YAML files match their "
                "modeled formal guards and SHA-256 digests are recorded in TCB attestation"
            ),
            bound_sources=tuple(bound),
        ),
        digests,
    )


def verify_all_kraken_invariants() -> dict[str, object]:
    proofs: list[KrakenTheoremResult] = []
    for name, stmt, sources, builder in THEOREM_SPECS:
        proofs.append(_prove_pair(name, stmt, sources, builder))
    k6, digests = verify_source_coupling()
    proofs.append(k6)
    return {
        "suite": "kraken-build-invariants",
        "z3_version": z3.get_version_string(),
        "proved_count": len(proofs),
        "proofs": [asdict(p) for p in proofs],
        "source_sha256": digests,
    }


def main() -> int:
    payload = verify_all_kraken_invariants()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
