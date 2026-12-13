# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #4: Shannon Reverse Water-Filling Global Bit Allocation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np


SUPPORTED_QTIP_BITS_X2: tuple[int, ...] = (4, 5, 6, 7, 8, 10)


@dataclass(frozen=True)
class WaterFillingAllocation:
    """Result of continuous reverse water-filling + discrete bits_x2 projection."""

    continuous_bpw: np.ndarray
    bits_x2: np.ndarray
    mu: float
    total_bytes: int
    target_bytes: int
    expected_distortion: float


def solve_continuous_water_filling(
    sensitivities: Sequence[float] | np.ndarray,
    weights_count: Sequence[int] | np.ndarray,
    target_bpw: float,
    b_min: float = 2.0,
    b_max: float = 5.0,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Solve b_i*(mu) = clip(0.5 * log2(lambda_i / mu), b_min, b_max) matching target_bpw."""
    lam = np.maximum(np.asarray(sensitivities, dtype=np.float64), 1e-18)
    cnt = np.asarray(weights_count, dtype=np.float64)
    if lam.ndim != 1 or cnt.shape != lam.shape or lam.size == 0:
        raise ValueError("sensitivities and weights_count must be matching non-empty 1D arrays")
    if np.any(cnt <= 0):
        raise ValueError("weights_count entries must be positive")
    total_w = float(np.sum(cnt))
    if target_bpw <= b_min + 1e-12:
        return np.full_like(lam, b_min), float(np.max(lam) * (2.0 ** (-2.0 * b_min)))
    if target_bpw >= b_max - 1e-12:
        return np.full_like(lam, b_max), float(np.min(lam) * (2.0 ** (-2.0 * b_max)))

    mu_lo = float(np.min(lam) * (2.0 ** (-2.0 * b_max))) * 0.5
    mu_hi = float(np.max(lam) * (2.0 ** (-2.0 * b_min))) * 2.0

    def avg_rate(mu: float) -> tuple[float, np.ndarray]:
        b = np.clip(0.5 * np.log2(lam / mu), b_min, b_max)
        return float(np.sum(cnt * b) / total_w), b

    b_mid = np.full_like(lam, target_bpw)
    mu_mid = 0.5 * (mu_lo + mu_hi)
    for _ in range(120):
        mu_mid = math.sqrt(mu_lo * mu_hi)
        rate, b_mid = avg_rate(mu_mid)
        if abs(rate - target_bpw) <= tol:
            break
        if rate > target_bpw:
            mu_lo = mu_mid
        else:
            mu_hi = mu_mid
    return b_mid, mu_mid


def solve_reverse_water_filling(
    sensitivities: Sequence[float] | np.ndarray,
    weights_count: Sequence[int] | np.ndarray,
    target_bpw: float,
    candidate_bits_x2: Sequence[int] = SUPPORTED_QTIP_BITS_X2,
    overhead_bytes_per_unit: Sequence[int] | np.ndarray | None = None,
) -> WaterFillingAllocation:
    """Solve continuous reverse water-filling and greedy Pareto-steepest projection."""
    cand = sorted(set(int(b) for b in candidate_bits_x2))
    if not cand:
        raise ValueError("candidate_bits_x2 must be non-empty")
    lam = np.maximum(np.asarray(sensitivities, dtype=np.float64), 1e-18)
    cnt = np.asarray(weights_count, dtype=np.int64)
    n_units = lam.shape[0]
    overhead = (
        np.zeros(n_units, dtype=np.int64)
        if overhead_bytes_per_unit is None
        else np.asarray(overhead_bytes_per_unit, dtype=np.int64)
    )
    if overhead.shape != (n_units,):
        raise ValueError(f"overhead_bytes_per_unit shape {overhead.shape} != ({n_units},)")

    b_min = cand[0] * 0.5
    b_max = cand[-1] * 0.5
    cont_bpw, mu = solve_continuous_water_filling(lam, cnt, target_bpw, b_min=b_min, b_max=b_max)

    total_w = int(np.sum(cnt))
    target_bytes = int(math.floor(target_bpw * float(total_w) / 8.0 + float(np.sum(overhead)) + 1e-9))

    def unit_bytes(idx: int, bx2: int) -> int:
        # Payload bytes = ceil(cnt * bx2 / 16), matching Rust qtip_packed_bytes
        return int((int(cnt[idx]) * bx2 + 15) // 16 + int(overhead[idx]))

    def unit_dist(idx: int, bx2: int) -> float:
        # Total weighted distortion = cnt * lambda * 2^{-bx2}, matching Rust reverse_water_filling.rs
        return float(cnt[idx]) * float(lam[idx]) * (2.0 ** (-float(bx2)))

    # Start at minimum candidate rate and greedily apply steepest (-dD / dBytes) steps
    # (including zero-byte distortion-reducing upgrades when db == 0).
    chosen_idx = np.zeros(n_units, dtype=np.int64)
    cur_bytes = sum(unit_bytes(i, cand[0]) for i in range(n_units))
    if cur_bytes > target_bytes:
        raise ValueError(f"infeasible water-filling target_bytes={target_bytes} < min_bytes={cur_bytes}")

    while True:
        best_i = -1
        best_slope = -1.0
        best_db = 0
        # First take any zero-byte distortion-reducing upgrades (db == 0, dd > 0)
        for i in range(n_units):
            ci = int(chosen_idx[i])
            if ci + 1 >= len(cand):
                continue
            bx_cur = cand[ci]
            bx_nxt = cand[ci + 1]
            db = unit_bytes(i, bx_nxt) - unit_bytes(i, bx_cur)
            if db == 0:
                dd = unit_dist(i, bx_cur) - unit_dist(i, bx_nxt)
                if dd > 0.0:
                    best_i = i
                    best_db = 0
                    break
        if best_i >= 0:
            chosen_idx[best_i] += 1
            continue

        for i in range(n_units):
            ci = int(chosen_idx[i])
            if ci + 1 >= len(cand):
                continue
            bx_cur = cand[ci]
            bx_nxt = cand[ci + 1]
            db = unit_bytes(i, bx_nxt) - unit_bytes(i, bx_cur)
            if cur_bytes + db <= target_bytes and db > 0:
                dd = unit_dist(i, bx_cur) - unit_dist(i, bx_nxt)
                slope = dd / float(db)
                if slope > best_slope:
                    best_slope = slope
                    best_i = i
                    best_db = db
        if best_i < 0:
            break
        chosen_idx[best_i] += 1
        cur_bytes += best_db

    bits_x2 = np.array([cand[int(i)] for i in chosen_idx], dtype=np.uint8)
    expected_dist = sum(unit_dist(i, int(bits_x2[i])) for i in range(n_units))
    return WaterFillingAllocation(
        continuous_bpw=cont_bpw,
        bits_x2=bits_x2,
        mu=mu,
        total_bytes=cur_bytes,
        target_bytes=target_bytes,
        expected_distortion=expected_dist,
    )


def pack_per_expert_qtip_tensors(
    expert_w13_q_list: Sequence[np.ndarray],
    expert_w2_q_list: Sequence[np.ndarray],
    expert_bits_x2: Sequence[int] | np.ndarray,
    layer_prefix: str,
) -> dict[str, np.ndarray]:
    """Pack variable-rate per-expert QTIP payloads and offset directories per SPEC.md #4.

    Emits:
      - `{lp}.mlp.experts.qtip_expert_bits_x2` (`uint8 [E]`)
      - `{lp}.mlp.experts.qtip_w13_expert_offsets` (`uint64 [E + 1]`)
      - `{lp}.mlp.experts.qtip_w2_expert_offsets` (`uint64 [E + 1]`)
      - `{lp}.mlp.experts.qtip_w13_q` (`uint8 [...]` concatenated)
      - `{lp}.mlp.experts.qtip_w2_q` (`uint8 [...]` concatenated)
    """
    n_exp = len(expert_bits_x2)
    if len(expert_w13_q_list) != n_exp or len(expert_w2_q_list) != n_exp:
        raise ValueError("expert lists and expert_bits_x2 lengths must match")
    bits_arr = np.asarray(expert_bits_x2, dtype=np.uint8)
    w13_offs = np.zeros(n_exp + 1, dtype=np.uint64)
    w2_offs = np.zeros(n_exp + 1, dtype=np.uint64)
    w13_chunks: list[np.ndarray] = []
    w2_chunks: list[np.ndarray] = []

    for e in range(n_exp):
        c13 = np.ascontiguousarray(expert_w13_q_list[e], dtype=np.uint8).reshape(-1)
        c2 = np.ascontiguousarray(expert_w2_q_list[e], dtype=np.uint8).reshape(-1)
        w13_offs[e + 1] = w13_offs[e] + np.uint64(c13.nbytes)
        w2_offs[e + 1] = w2_offs[e] + np.uint64(c2.nbytes)
        w13_chunks.append(c13)
        w2_chunks.append(c2)

    return {
        f"{layer_prefix}.mlp.experts.qtip_expert_bits_x2": bits_arr,
        f"{layer_prefix}.mlp.experts.qtip_w13_expert_offsets": w13_offs,
        f"{layer_prefix}.mlp.experts.qtip_w2_expert_offsets": w2_offs,
        f"{layer_prefix}.mlp.experts.qtip_w13_q": np.concatenate(w13_chunks) if w13_chunks else np.empty(0, dtype=np.uint8),
        f"{layer_prefix}.mlp.experts.qtip_w2_q": np.concatenate(w2_chunks) if w2_chunks else np.empty(0, dtype=np.uint8),
    }
