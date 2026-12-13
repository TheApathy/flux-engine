#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Convert a Qwen4-35B-A3B / Qwen3.8-Flash-Next FP8/BF16 HuggingFace checkpoint into a
standalone native safetensors QTIP Hadamard-64 checkpoint (`2.0..5.0 bpw` uniform or
KL/distortion-guided mixed-bit `K2/K3/K4` / `2.5..4.0` per-layer width profile).

The emitted directory is a drop-in HuggingFace safetensors checkpoint containing:
  - All non-routed weights copied unchanged in native BF16/MXFP8 (embeddings, dense MLP,
    attention/QSA, GDN, mHC, PLE, router, shared expert, LM-head, MTP).
  - `qtip.hyb2048_lut`: 1,024-byte EM-fitted 256-entry `float16x2` HYB-2048 codebook.
  - Per-layer `{lp}.mlp.experts.qtip_{w13,w2}_{q,rs}` tensors auto-detected by `flux-engine`
    with zero sidecar environment variables required (per-layer `bits_x2` inferred from byte size).
  - `width_profile.json`: `MixedBitBudgetPlan::to_width_profile_json`-compatible manifest.

Supports optional Block-16 LDLQ Hessian error diffusion (`--calib-dir` captured via
`ATLAS_DUMP_MOE_CALIB_DIR`, default `--damp 0.50`).
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - allows stdlib-only offline CI tests without numpy
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - allows offline budget/profile tests without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError:  # pragma: no cover
    safe_open = None  # type: ignore[assignment]
    save_file = None  # type: ignore[assignment]

ROUTED_EXPERT_RE = re.compile(r"^model\.(?:language_model\.)?layers\.\d+\.mlp\.experts\.\d+\.")

SUPPORTED_BITS_X2: tuple[int, ...] = (4, 5, 6, 7, 8, 10)
SUPPORTED_BPWS: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
QTIP_MIN_BITS_X2 = 4
QTIP_MAX_BITS_X2 = 10
QTIP_HADAMARD_SIZE = 64

BITS_X2_TO_RATE_LABEL: dict[int, str] = {
    4: "k2",
    5: "k2.5",
    6: "k3",
    7: "k3.5",
    8: "k4",
    10: "k5",
}

_RATE_LABEL_ALIASES: dict[str, int] = {
    "k2": 4,
    "k2.0": 4,
    "k2_0": 4,
    "b4": 4,
    "2": 4,
    "2.0": 4,
    "k2.5": 5,
    "k2_5": 5,
    "b5": 5,
    "2.5": 5,
    "k3": 6,
    "k3.0": 6,
    "k3_0": 6,
    "b6": 6,
    "3": 6,
    "3.0": 6,
    "k3.5": 7,
    "k3_5": 7,
    "b7": 7,
    "3.5": 7,
    "k4": 8,
    "k4.0": 8,
    "k4_0": 8,
    "b8": 8,
    "4": 8,
    "4.0": 8,
    "k5": 10,
    "k5.0": 10,
    "k5_0": 10,
    "b10": 10,
    "5": 10,
    "5.0": 10,
}

_LAYER_ID_PATTERNS = (
    re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)"),
    re.compile(r"^layer[_-]?(\d+)(?:\.|$)", re.IGNORECASE),
    re.compile(r"^l(\d+)(?:\.|$)", re.IGNORECASE),
    re.compile(r"^(\d+)$"),
)


def bits_x2_to_rate_label(bits_x2: int) -> str:
    """Return canonical `TrellisRate::label()` string (`k2`, `k2.5`, `k3`, `k3.5`, `k4`, `k5`)."""
    if bits_x2 not in BITS_X2_TO_RATE_LABEL:
        raise ValueError(f"unsupported QTIP bits_x2={bits_x2}; expected one of {SUPPORTED_BITS_X2}")
    return BITS_X2_TO_RATE_LABEL[bits_x2]


def bits_x2_to_bpw(bits_x2: int) -> float:
    """Convert half-bit `bits_x2` encoding into nominal bits per weight."""
    if bits_x2 not in BITS_X2_TO_RATE_LABEL:
        raise ValueError(f"unsupported QTIP bits_x2={bits_x2}; expected one of {SUPPORTED_BITS_X2}")
    return bits_x2 * 0.5


def bpw_to_bits_x2(bpw: float) -> int:
    """Convert nominal bpw (`2.0, 2.5, 3.0, 3.5, 4.0, 5.0`) into `bits_x2`."""
    if not math.isfinite(bpw):
        raise ValueError(f"non-finite bpw: {bpw}")
    bx2 = int(round(bpw * 2.0))
    if abs(bx2 * 0.5 - bpw) > 1e-6 or bx2 not in BITS_X2_TO_RATE_LABEL:
        raise ValueError(f"unsupported QTIP bpw={bpw}; expected one of {SUPPORTED_BPWS}")
    return bx2


def parse_rate_to_bits_x2(rate: Any) -> int:
    """Parse canonical `TrellisRate` labels (`k2`, `K2_5`, `k3.5`, `K4`, `K5`), numeric bpw, or `bN`."""
    if isinstance(rate, bool):
        raise ValueError(f"invalid rate value: {rate!r}")
    if isinstance(rate, (int, float)):
        return bpw_to_bits_x2(float(rate))
    if isinstance(rate, str):
        key = rate.strip().lower()
        if key in _RATE_LABEL_ALIASES:
            return _RATE_LABEL_ALIASES[key]
        try:
            return bpw_to_bits_x2(float(key))
        except ValueError as exc:
            raise ValueError(f"unsupported QTIP rate label: {rate!r}") from exc
    raise ValueError(f"unsupported rate type: {type(rate).__name__}")


def parse_candidate_bpws(spec: str) -> list[int]:
    """Parse comma-separated candidate bpw/rate list into sorted unique `bits_x2` values."""
    items = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not items:
        raise ValueError("candidate bpw list cannot be empty")
    bx2_set = {parse_rate_to_bits_x2(tok) for tok in items}
    return sorted(bx2_set)


def parse_layer_id(layer_id: Any) -> int:
    """Extract zero-based integer layer index from `layer_00`, `model.layers.0.mlp`, or `0`."""
    if isinstance(layer_id, bool):
        raise ValueError(f"invalid layer_id: {layer_id!r}")
    if isinstance(layer_id, int):
        if layer_id < 0:
            raise ValueError(f"negative layer_id: {layer_id}")
        return layer_id
    if isinstance(layer_id, str):
        s = layer_id.strip()
        for pat in _LAYER_ID_PATTERNS:
            m = pat.search(s)
            if m:
                return int(m.group(1))
    raise ValueError(f"cannot parse layer index from layer_id={layer_id!r}")


def qtip_tile_bytes(bits_x2: int) -> int:
    """Exact encoded byte size of one 16x16 (256-weight, 128-symbol) QTIP tile."""
    if not (QTIP_MIN_BITS_X2 <= bits_x2 <= QTIP_MAX_BITS_X2):
        raise ValueError(
            f"unsupported QTIP bits_x2={bits_x2} (expected {QTIP_MIN_BITS_X2}..={QTIP_MAX_BITS_X2})"
        )
    return 16 * bits_x2


def qtip_tile_u32_words(bits_x2: int) -> int:
    """Exact `uint32` word count per 16x16 QTIP tile (`4 * bits_x2`)."""
    return qtip_tile_bytes(bits_x2) // 4


def qtip_w13_routed_q_bytes(num_experts: int, hidden: int, inter: int, bits_x2: int) -> int:
    """Exact `W13_q` byte count matching `qtip_backend.rs::qtip_w13_routed_q_bytes`."""
    qtip_tile_bytes(bits_x2)
    if num_experts <= 0 or hidden <= 0 or hidden % QTIP_HADAMARD_SIZE != 0 or inter <= 0 or inter % 16 != 0:
        raise ValueError(
            f"invalid QTIP W13 geometry: num_experts={num_experts}, hidden={hidden}, inter={inter}"
        )
    return num_experts * (inter // 16) * (hidden // 16) * (2 * bits_x2) * 16


def qtip_w13_routed_rs_bytes(num_experts: int, inter: int) -> int:
    """Exact `W13_rs` byte count matching `qtip_backend.rs::qtip_w13_routed_rs_bytes`."""
    if num_experts <= 0 or inter <= 0 or inter % 16 != 0:
        raise ValueError(f"invalid QTIP W13_rs geometry: num_experts={num_experts}, inter={inter}")
    return num_experts * (inter // 16) * 32 * 2


def qtip_w2_routed_q_bytes(num_experts: int, hidden: int, inter: int, bits_x2: int) -> int:
    """Exact `W2_q` byte count matching `qtip_backend.rs::qtip_w2_routed_q_bytes`."""
    qtip_tile_bytes(bits_x2)
    if num_experts <= 0 or hidden <= 0 or hidden % 32 != 0 or inter <= 0 or inter % QTIP_HADAMARD_SIZE != 0:
        raise ValueError(
            f"invalid QTIP W2 geometry: num_experts={num_experts}, hidden={hidden}, inter={inter}"
        )
    return num_experts * (hidden // 32) * (inter // 16) * (2 * bits_x2) * 16


def qtip_w2_routed_rs_bytes(num_experts: int, hidden: int) -> int:
    """Exact `W2_rs` byte count matching `qtip_backend.rs::qtip_w2_routed_rs_bytes`."""
    if num_experts <= 0 or hidden <= 0:
        raise ValueError(f"invalid QTIP W2_rs geometry: num_experts={num_experts}, hidden={hidden}")
    return num_experts * hidden * 2


def qtip_infer_bits_x2_from_w13_bytes(num_experts: int, hidden: int, inter: int, byte_len: int) -> int:
    """Infer `bits_x2` (`4..=10`) from `W13_q` byte length matching `qtip_backend.rs`."""
    unit = qtip_w13_routed_q_bytes(num_experts, hidden, inter, 4) // 4
    if unit <= 0 or byte_len % unit != 0:
        raise ValueError(f"QTIP W13_q byte_len={byte_len} is not a multiple of unit={unit}")
    bx2 = byte_len // unit
    qtip_tile_bytes(bx2)
    return bx2


def qtip_infer_bits_x2_from_w2_bytes(num_experts: int, hidden: int, inter: int, byte_len: int) -> int:
    """Infer `bits_x2` (`4..=10`) from `W2_q` byte length matching `qtip_backend.rs`."""
    unit = qtip_w2_routed_q_bytes(num_experts, hidden, inter, 4) // 4
    if unit <= 0 or byte_len % unit != 0:
        raise ValueError(f"QTIP W2_q byte_len={byte_len} is not a multiple of unit={unit}")
    bx2 = byte_len // unit
    qtip_tile_bytes(bx2)
    return bx2


def qtip_layer_routed_weights(num_experts: int, hidden: int, inter: int) -> int:
    """Total logical routed MoE weight count (`W13` gate+up + `W2` down) for one layer."""
    return 3 * num_experts * hidden * inter


def qtip_layer_routed_bytes(
    num_experts: int,
    hidden: int,
    inter: int,
    bits_x2: int,
    include_row_scales: bool = True,
) -> int:
    """Total encoded routed MoE bytes for one layer at `bits_x2`."""
    q_bytes = (
        qtip_w13_routed_q_bytes(num_experts, hidden, inter, bits_x2)
        + qtip_w2_routed_q_bytes(num_experts, hidden, inter, bits_x2)
    )
    if not include_row_scales:
        return q_bytes
    rs_bytes = (
        qtip_w13_routed_rs_bytes(num_experts, inter)
        + qtip_w2_routed_rs_bytes(num_experts, hidden)
    )
    return q_bytes + rs_bytes


def pack_tile_symbols_np(syms: np.ndarray, bits_x2: int) -> np.ndarray:
    """Pack `[..., 128]` symbols (`0 .. (1<<bits_x2)-1`) LSB-first into `[..., 16*bits_x2]` uint8."""
    tile_bytes = qtip_tile_bytes(bits_x2)
    arr = np.asarray(syms, dtype=np.uint64)
    if arr.shape[-1] != 128:
        raise ValueError(f"expected trailing symbol dimension 128, got {arr.shape}")
    orig_prefix = arr.shape[:-1]
    flat = arr.reshape(-1, 128)
    mask = (1 << bits_x2) - 1
    if np.any(flat > mask):
        raise ValueError(f"symbol exceeds {bits_x2}-bit range (max {mask})")
    n_tiles = flat.shape[0]
    out = np.empty((n_tiles, tile_bytes), dtype=np.uint8)
    bitbuf = np.zeros(n_tiles, dtype=np.uint64)
    bitcnt = 0
    out_pos = 0
    for t in range(128):
        bitbuf |= flat[:, t] << np.uint64(bitcnt)
        bitcnt += bits_x2
        while bitcnt >= 8:
            out[:, out_pos] = (bitbuf & np.uint64(0xFF)).astype(np.uint8)
            bitbuf >>= np.uint64(8)
            bitcnt -= 8
            out_pos += 1
    assert bitcnt == 0 and out_pos == tile_bytes
    return out.reshape(*orig_prefix, tile_bytes)


def extract_tile_windows_np(tile_bytes_arr: np.ndarray, bits_x2: int) -> np.ndarray:
    """Extract `[..., 128]` 16-bit trellis windows matching `qwen4_qtip_moe.cu` for `bits_x2`."""
    tile_bytes = qtip_tile_bytes(bits_x2)
    words_n = qtip_tile_u32_words(bits_x2)
    arr = np.asarray(tile_bytes_arr, dtype=np.uint8)
    if arr.shape[-1] != tile_bytes:
        raise ValueError(f"expected trailing tile_bytes={tile_bytes} for bits_x2={bits_x2}, got {arr.shape}")
    orig_prefix = arr.shape[:-1]
    flat = arr.reshape(-1, words_n, 4).astype(np.uint64)
    words = flat[..., 0] | (flat[..., 1] << 8) | (flat[..., 2] << 16) | (flat[..., 3] << 24)
    n_tiles = words.shape[0]
    zero = np.zeros((n_tiles, 1), dtype=np.uint64)
    padded = np.concatenate([zero, words, zero], axis=1)
    t_idx = np.arange(128, dtype=np.int64)
    start_bit = (t_idx + 1) * bits_x2 - 16
    widx = np.floor_divide(start_bit, 32)
    bsh = (start_bit - widx * 32).astype(np.uint64)
    w0 = padded[:, widx + 1]
    w1 = padded[:, widx + 2]
    lo_part = w0 >> bsh[None, :]
    hi_part = np.where(bsh[None, :] > 0, w1 << (np.uint64(32) - bsh[None, :]), np.uint64(0))
    wins = ((lo_part | hi_part) & np.uint64(0xFFFF)).astype(np.uint32)
    return wins.reshape(*orig_prefix, 128)


def qtip_decode_hyb2048_np(wins: np.ndarray, lut_f2: np.ndarray) -> np.ndarray:
    """Reference CPU HYB-2048 decoder matching `qtip_decode_f2_fast` / `qwen4_qtip_moe.cu`."""
    w = np.asarray(wins, dtype=np.uint32)
    lut = np.asarray(lut_f2, dtype=np.float32)
    h = (w & np.uint32(0xFFFF)) * np.uint32(0x9E3779B1) + np.uint32(0x85EBCA6B)
    h ^= h >> np.uint32(16)
    h = h * np.uint32(0xC2B2AE35)
    idx = (h >> np.uint32(23)) & np.uint32(0xFF)
    swp = (h & np.uint32(0x00400000)) != 0
    sgn_lo = np.where((h & np.uint32(0x00008000)) != 0, -1.0, 1.0).astype(np.float32)
    sgn_hi = np.where((h & np.uint32(0x80000000)) != 0, -1.0, 1.0).astype(np.float32)
    v = lut[idx]
    lo = np.where(swp, v[..., 1], v[..., 0]) * sgn_lo
    hi = np.where(swp, v[..., 0], v[..., 1]) * sgn_hi
    return np.stack([lo, hi], axis=-1).reshape(*w.shape[:-1], w.shape[-1] * 2)


@dataclass(frozen=True)
class LayerRateOption:
    """One candidate quantization rate for a layer (matches `bit_budget.rs::LayerRateOption`)."""

    rate: str
    bits_x2: int
    bytes: int
    kl_divergence: float


@dataclass(frozen=True)
class LayerBudgetCandidate:
    """All candidate rate options for one layer (matches `bit_budget.rs::LayerBudgetCandidate`)."""

    layer_id: str
    num_weights: int
    options: list[LayerRateOption]


@dataclass(frozen=True)
class LayerAllocation:
    """Chosen rate assignment for one layer (matches `bit_budget.rs::LayerAllocation`)."""

    layer_id: str
    rate: str
    bits_x2: int
    bytes: int
    kl_divergence: float


@dataclass(frozen=True)
class MixedBitBudgetPlan:
    """Solved mixed-bit plan matching `bit_budget.rs::MixedBitBudgetPlan`."""

    target_bytes: int
    total_bytes: int
    total_weights: int
    average_bpw: float
    total_kl: float
    allocations: list[LayerAllocation]

    def to_width_profile_dict(self, profile_name: str) -> dict[str, Any]:
        return {
            "profile": profile_name,
            "target_bytes": int(self.target_bytes),
            "total_bytes": int(self.total_bytes),
            "average_bpw": round(float(self.average_bpw), 4),
            "total_kl": round(float(self.total_kl), 6),
            "layers": [
                {
                    "layer_id": alloc.layer_id,
                    "rate": alloc.rate,
                    "bytes": int(alloc.bytes),
                    "kl": round(float(alloc.kl_divergence), 6),
                }
                for alloc in self.allocations
            ],
        }

    def to_width_profile_json(self, profile_name: str) -> str:
        """Serialize into exact `MixedBitBudgetPlan::to_width_profile_json` schema."""
        lines = [
            "{",
            f'  "profile": {json.dumps(profile_name)},',
            f'  "target_bytes": {int(self.target_bytes)},',
            f'  "total_bytes": {int(self.total_bytes)},',
            f'  "average_bpw": {self.average_bpw:.4f},',
            f'  "total_kl": {self.total_kl:.6f},',
            '  "layers": [',
        ]
        for i, alloc in enumerate(self.allocations):
            comma = "," if i + 1 < len(self.allocations) else ""
            lines.append(
                f'    {{"layer_id": {json.dumps(alloc.layer_id)}, '
                f'"rate": {json.dumps(alloc.rate)}, '
                f'"bytes": {int(alloc.bytes)}, '
                f'"kl": {alloc.kl_divergence:.6f}}}{comma}'
            )
        lines.append("  ]")
        lines.append("}")
        return "\n".join(lines)


def edge_layer_sensitivity_weight(layer_idx: int, num_layers: int, edge_boost: float = 2.5) -> float:
    """U-shaped edge-layer sensitivity prior protecting early & final layers."""
    if num_layers <= 2:
        return edge_boost
    dist = min(layer_idx, num_layers - 1 - layer_idx)
    if dist == 0:
        return edge_boost
    if dist == 1:
        return 1.0 + 0.5 * (edge_boost - 1.0)
    if dist == 2 and num_layers >= 16:
        return 1.0 + 0.2 * (edge_boost - 1.0)
    return 1.0


def convex_pareto_frontier(options: Sequence[LayerRateOption]) -> list[LayerRateOption]:
    """Filter options to the lower-convex Pareto frontier in `(bytes, kl)` space.

    Exact Python equivalent of `crates/atlas-quant/src/bit_budget.rs::convex_pareto_frontier`:
    strictly increasing `bytes`, strictly decreasing `kl`, and monotonically decreasing
    marginal gain `(-Δkl / Δbytes)`.
    """
    sorted_opts = sorted(options, key=lambda o: (o.bytes, o.kl_divergence))
    pareto: list[LayerRateOption] = []
    for opt in sorted_opts:
        if pareto:
            last = pareto[-1]
            if opt.bytes == last.bytes:
                continue
            if opt.kl_divergence >= last.kl_divergence:
                continue
        pareto.append(opt)

    hull: list[LayerRateOption] = []
    for opt in pareto:
        while len(hull) >= 2:
            a = hull[-2]
            b = hull[-1]
            slope_ab = (a.kl_divergence - b.kl_divergence) / float(b.bytes - a.bytes)
            slope_bc = (b.kl_divergence - opt.kl_divergence) / float(opt.bytes - b.bytes)
            if slope_bc >= slope_ab:
                hull.pop()
            else:
                break
        hull.append(opt)
    return hull


def allocate_mixed_bit_budget(
    candidates: Sequence[LayerBudgetCandidate],
    target_bytes: int,
) -> MixedBitBudgetPlan:
    """Solve KL/distortion-guided mixed-bit allocation within `target_bytes`.

    Matches `crates/atlas-quant/src/bit_budget.rs::allocate_kl_guided_budget`:
    starts every layer at its minimum-byte hull option and greedily applies the
    steepest feasible `(-Δkl / Δbytes)` upgrade along each layer's lower-convex
    Pareto frontier until no further upgrade fits within `target_bytes`.
    """
    if not candidates:
        raise ValueError("bit-budget allocator requires at least one layer candidate")

    frontiers: list[list[LayerRateOption]] = []
    min_bytes = 0
    total_weights = 0

    for cand in candidates:
        if not cand.options:
            raise ValueError(f"layer '{cand.layer_id}' has no rate options")
        for opt in cand.options:
            if not math.isfinite(opt.kl_divergence) or opt.kl_divergence < 0.0:
                raise ValueError(
                    f"layer '{cand.layer_id}' rate {opt.rate} has invalid KL/distortion {opt.kl_divergence}"
                )
        hull = convex_pareto_frontier(cand.options)
        min_bytes += hull[0].bytes
        total_weights += cand.num_weights
        frontiers.append(hull)

    if min_bytes > target_bytes:
        raise ValueError(
            f"infeasible byte budget: minimum possible size is {min_bytes} bytes, target is {target_bytes} bytes"
        )

    chosen_idx = [0] * len(candidates)
    used_bytes = min_bytes
    eps = sys.float_info.epsilon

    while True:
        best: tuple[int, int, float, int] | None = None  # (layer_i, next_i, slope, delta_bytes)
        for layer_i, hull in enumerate(frontiers):
            cur_i = chosen_idx[layer_i]
            if cur_i + 1 < len(hull):
                cur = hull[cur_i]
                nxt = hull[cur_i + 1]
                delta_bytes = nxt.bytes - cur.bytes
                if used_bytes + delta_bytes <= target_bytes:
                    slope = (cur.kl_divergence - nxt.kl_divergence) / float(delta_bytes)
                    if best is None or (
                        slope > best[2]
                        or (abs(slope - best[2]) <= eps and delta_bytes < best[3])
                    ):
                        best = (layer_i, cur_i + 1, slope, delta_bytes)
        if best is None:
            break
        layer_i, next_i, _, delta_bytes = best
        chosen_idx[layer_i] = next_i
        used_bytes += delta_bytes

    allocations: list[LayerAllocation] = []
    total_kl = 0.0
    for i, cand in enumerate(candidates):
        opt = frontiers[i][chosen_idx[i]]
        total_kl += opt.kl_divergence
        allocations.append(
            LayerAllocation(
                layer_id=cand.layer_id,
                rate=opt.rate,
                bits_x2=opt.bits_x2,
                bytes=opt.bytes,
                kl_divergence=opt.kl_divergence,
            )
        )

    average_bpw = 0.0 if total_weights == 0 else (float(used_bytes) * 8.0) / float(total_weights)
    return MixedBitBudgetPlan(
        target_bytes=int(target_bytes),
        total_bytes=int(used_bytes),
        total_weights=int(total_weights),
        average_bpw=average_bpw,
        total_kl=total_kl,
        allocations=allocations,
    )


def allocate_mixed_bit_budget_for_bpw(
    candidates: Sequence[LayerBudgetCandidate],
    target_bpw: float,
) -> MixedBitBudgetPlan:
    """Convenience wrapper converting `target_bpw` to `target_bytes` and solving the budget."""
    if not math.isfinite(target_bpw) or target_bpw <= 0.0:
        raise ValueError(f"target_bpw must be positive and finite, got {target_bpw}")
    total_weights = sum(c.num_weights for c in candidates)
    target_bytes = int(math.floor((target_bpw * total_weights) / 8.0 + 1e-9))
    return allocate_mixed_bit_budget(candidates, target_bytes)


def load_width_profile(
    profile_source: Path | str | Mapping[str, Any],
    num_layers: int,
) -> tuple[list[int], dict[str, Any]]:
    """Load per-layer `bits_x2` schedule from `MixedBitBudgetPlan::to_width_profile_json`
    format OR a simple `{layer_idx: bpw_or_rate}` mapping.
    """
    if isinstance(profile_source, (Path, str)):
        raw = json.loads(Path(profile_source).read_text())
    else:
        raw = dict(profile_source)

    if not isinstance(raw, dict):
        raise ValueError("width profile JSON root must be an object")

    per_layer: dict[int, int] = {}
    if "layers" in raw and isinstance(raw["layers"], list):
        for entry in raw["layers"]:
            if not isinstance(entry, dict) or "layer_id" not in entry or "rate" not in entry:
                raise ValueError(f"invalid width profile layer entry: {entry!r}")
            l_idx = parse_layer_id(entry["layer_id"])
            if l_idx < 0 or l_idx >= num_layers:
                raise ValueError(f"width profile layer_id {entry['layer_id']!r} -> {l_idx} out of range 0..{num_layers - 1}")
            if l_idx in per_layer:
                raise ValueError(f"duplicate layer index {l_idx} in width profile")
            per_layer[l_idx] = parse_rate_to_bits_x2(entry["rate"])
    else:
        for k, v in raw.items():
            l_idx = parse_layer_id(k)
            if l_idx < 0 or l_idx >= num_layers:
                raise ValueError(f"width profile key {k!r} -> {l_idx} out of range 0..{num_layers - 1}")
            if l_idx in per_layer:
                raise ValueError(f"duplicate layer index {l_idx} in width profile")
            per_layer[l_idx] = parse_rate_to_bits_x2(v)

    missing = [i for i in range(num_layers) if i not in per_layer]
    if missing:
        raise ValueError(f"width profile missing layers: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    return [per_layer[i] for i in range(num_layers)], raw

CUDA_ENCODER_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <float.h>

__device__ __forceinline__ uint32_t qtip_hash16(uint32_t s) {
    uint32_t h = (s & 0xFFFFu) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0xC2B2AE35u;
    return h;
}

__device__ __forceinline__ float2 qtip_decode_f2_fast(
    uint32_t win, const float2* __restrict__ sLUT_f2
) {
    uint32_t h = qtip_hash16(win);
    float2 v = sLUT_f2[(h >> 23) & 0xFFu];
    uint32_t vx = __float_as_uint(v.x);
    uint32_t vy = __float_as_uint(v.y);
    uint32_t swp = (h & 0x00400000u);
    uint32_t lo_u = swp ? vy : vx;
    uint32_t hi_u = swp ? vx : vy;
    lo_u ^= ((h & 0x00008000u) << 16);
    hi_u ^= (h & 0x80000000u);
    return make_float2(__uint_as_float(lo_u), __uint_as_float(hi_u));
}

template <int K_PER_WARP>
__global__ void __launch_bounds__(256, 4) qtip_b8_beam_kernel(
    const float* __restrict__ tiles_in,
    const float2* __restrict__ d_lut_f2,
    const float* __restrict__ col_weights_group,
    int tiles_per_group,
    uint8_t* __restrict__ bytes_out,
    float* __restrict__ tiles_dec_out,
    int num_tiles
) {
    constexpr int BEAM = 8 * K_PER_WARP;
    int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float2 sLUT[256];
    __shared__ float sX[256];
    __shared__ float sColW[16];
    __shared__ uint8_t sBeamState[2][BEAM];
    __shared__ float sBeamCost[2][BEAM];
    __shared__ uint8_t sHistState[128][BEAM];
    __shared__ uint8_t sHistPrev[128][BEAM];

    sLUT[tid] = d_lut_f2[tid];
    sX[tid] = tiles_in[(size_t)tile_idx * 256 + tid];
    if (tid < 16) {
        sColW[tid] = (col_weights_group != nullptr)
            ? col_weights_group[(size_t)(tile_idx / tiles_per_group) * 16 + tid]
            : 1.0f;
    }
    __syncthreads();

    auto warp_select_k = [&](int t, int dst_buf, float my_cost, uint8_t my_prev) {
        float c_local = my_cost;
        #pragma unroll
        for (int r = 0; r < K_PER_WARP; ++r) {
            float v = c_local;
            int idx = tid;
            uint32_t pv = my_prev;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int oi = __shfl_xor_sync(0xffffffffu, idx, off);
                uint32_t op = __shfl_xor_sync(0xffffffffu, pv, off);
                if (ov < v) { v = ov; idx = oi; pv = op; }
            }
            if (lane == 0) {
                int slot = wid * K_PER_WARP + r;
                sBeamState[dst_buf][slot] = (uint8_t)idx;
                sBeamCost[dst_buf][slot] = v;
                sHistState[t][slot] = (uint8_t)idx;
                sHistPrev[t][slot] = (uint8_t)pv;
            }
            if (tid == idx) c_local = FLT_MAX;
        }
        __syncthreads();
    };

    {
        float2 v0 = qtip_decode_f2_fast((uint32_t)tid << 8, sLUT);
        float d0 = v0.x - sX[0], d1 = v0.y - sX[1];
        warp_select_k(0, 0, sColW[0] * d0 * d0 + sColW[1] * d1 * d1, 0);
    }

    uint32_t hi_b = (uint32_t)tid << 8;
    for (int t = 1; t < 128; ++t) {
        int src_buf = (t - 1) & 1;
        int dst_buf = t & 1;
        float tx0 = sX[2 * t], tx1 = sX[2 * t + 1];
        int j2 = (t & 7) << 1;
        float w0 = sColW[j2], w1 = sColW[j2 + 1];
        float c_ref = sBeamCost[src_buf][0];
        float best_c = FLT_MAX;
        int best_k = 0;
        #pragma unroll
        for (int k = 0; k < BEAM; ++k) {
            uint32_t s = sBeamState[src_buf][k];
            float pc = sBeamCost[src_buf][k] - c_ref;
            float2 v = qtip_decode_f2_fast(hi_b | s, sLUT);
            float d0 = v.x - tx0, d1 = v.y - tx1;
            float c = pc + w0 * d0 * d0 + w1 * d1 * d1;
            if (c < best_c) { best_c = c; best_k = k; }
        }
        warp_select_k(t, dst_buf, best_c, (uint8_t)best_k);
    }

    if (tid == 0) {
        int final_buf = 127 & 1;
        int best_k = 0;
        float best_c = sBeamCost[final_buf][0];
        for (int k = 1; k < BEAM; ++k) {
            if (sBeamCost[final_buf][k] < best_c) { best_c = sBeamCost[final_buf][k]; best_k = k; }
        }
        uint8_t* out = bytes_out + (size_t)tile_idx * 128;
        int k = best_k;
        for (int t = 127; t >= 0; --t) {
            out[t] = sHistState[t][k];
            k = sHistPrev[t][k];
        }
    }

    if (tiles_dec_out != nullptr) {
        __syncthreads();
        if (tid < 128) {
            const uint8_t* out = bytes_out + (size_t)tile_idx * 128;
            uint32_t prev = (tid > 0) ? (uint32_t)out[tid - 1] : 0u;
            uint32_t cur  = (uint32_t)out[tid];
            float2 v = qtip_decode_f2_fast((cur << 8) | prev, sLUT);
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid]     = v.x;
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid + 1] = v.y;
        }
    }
}

template <int K_PER_WARP>
__global__ void __launch_bounds__(256, 2) qtip_b10_beam_kernel(
    const float* __restrict__ tiles_in,
    const float2* __restrict__ d_lut_f2,
    const float* __restrict__ col_weights_group,
    int tiles_per_group,
    uint8_t* __restrict__ bytes_out,
    float* __restrict__ tiles_dec_out,
    int num_tiles
) {
    constexpr int BEAM = 8 * K_PER_WARP;
    int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ns = tid >> 2;
    int sub = tid & 3;

    __shared__ float2 sLUT[256];
    __shared__ float sX[256];
    __shared__ float sColW[16];
    __shared__ uint8_t sBeamState[2][BEAM];
    __shared__ float sBeamCost[2][BEAM];
    __shared__ uint16_t sHistSym[128][BEAM];
    __shared__ uint8_t sHistPrev[128][BEAM];

    sLUT[tid] = d_lut_f2[tid];
    sX[tid] = tiles_in[(size_t)tile_idx * 256 + tid];
    if (tid < 16) {
        sColW[tid] = (col_weights_group != nullptr)
            ? col_weights_group[(size_t)(tile_idx / tiles_per_group) * 16 + tid]
            : 1.0f;
    }
    __syncthreads();

    auto commit_step = [&](int t, int dst_buf, float best_c, uint32_t best_sym, uint32_t best_k) {
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            float oc = __shfl_xor_sync(0xffffffffu, best_c, off);
            uint32_t os = __shfl_xor_sync(0xffffffffu, best_sym, off);
            uint32_t ok = __shfl_xor_sync(0xffffffffu, best_k, off);
            if (oc < best_c) { best_c = oc; best_sym = os; best_k = ok; }
        }
        if constexpr (K_PER_WARP == 8) {
            if (sub == 0) {
                sBeamState[dst_buf][ns] = (uint8_t)ns;
                sBeamCost[dst_buf][ns] = best_c;
                sHistSym[t][ns] = (uint16_t)best_sym;
                sHistPrev[t][ns] = (uint8_t)best_k;
            }
        } else {
            float c_local = (sub == 0) ? best_c : FLT_MAX;
            uint32_t s_local = best_sym;
            uint32_t k_local = best_k;
            int ns_local = ns;
            #pragma unroll
            for (int r = 0; r < K_PER_WARP; ++r) {
                float v = c_local;
                int st = ns_local;
                uint32_t sym = s_local;
                uint32_t pk = k_local;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, v, off);
                    int ost = __shfl_xor_sync(0xffffffffu, st, off);
                    uint32_t osym = __shfl_xor_sync(0xffffffffu, sym, off);
                    uint32_t opk = __shfl_xor_sync(0xffffffffu, pk, off);
                    if (ov < v) { v = ov; st = ost; sym = osym; pk = opk; }
                }
                if (lane == 0) {
                    int slot = wid * K_PER_WARP + r;
                    sBeamState[dst_buf][slot] = (uint8_t)st;
                    sBeamCost[dst_buf][slot] = v;
                    sHistSym[t][slot] = (uint16_t)sym;
                    sHistPrev[t][slot] = (uint8_t)pk;
                }
                if (sub == 0 && ns == st) c_local = FLT_MAX;
            }
        }
        __syncthreads();
    };

    uint32_t base_sym = ((uint32_t)ns << 4) | ((uint32_t)sub << 2);
    {
        float best_c = FLT_MAX;
        uint32_t best_sym = base_sym;
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            uint32_t sym = base_sym + j;
            float2 v0 = qtip_decode_f2_fast(sym << 6, sLUT);
            float d0 = v0.x - sX[0], d1 = v0.y - sX[1];
            float c = sColW[0] * d0 * d0 + sColW[1] * d1 * d1;
            if (c < best_c) { best_c = c; best_sym = sym; }
        }
        commit_step(0, 0, best_c, best_sym, 0u);
    }

    for (int t = 1; t < 128; ++t) {
        int src_buf = (t - 1) & 1;
        int dst_buf = t & 1;
        float tx0 = sX[2 * t], tx1 = sX[2 * t + 1];
        int j2 = (t & 7) << 1;
        float w0 = sColW[j2], w1 = sColW[j2 + 1];
        float c_ref = sBeamCost[src_buf][0];
        float best_c = FLT_MAX;
        uint32_t best_sym = base_sym;
        uint32_t best_k = 0u;
        for (int k = 0; k < BEAM; ++k) {
            uint32_t prev6 = sBeamState[src_buf][k];
            float pc = sBeamCost[src_buf][k] - c_ref;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                uint32_t sym = base_sym + j;
                float2 v = qtip_decode_f2_fast((sym << 6) | prev6, sLUT);
                float d0 = v.x - tx0, d1 = v.y - tx1;
                float c = pc + w0 * d0 * d0 + w1 * d1 * d1;
                if (c < best_c) { best_c = c; best_sym = sym; best_k = (uint32_t)k; }
            }
        }
        commit_step(t, dst_buf, best_c, best_sym, best_k);
    }

    if (tid == 0) {
        int final_buf = 127 & 1;
        int best_k = 0;
        float best_c = sBeamCost[final_buf][0];
        for (int k = 1; k < BEAM; ++k) {
            if (sBeamCost[final_buf][k] < best_c) { best_c = sBeamCost[final_buf][k]; best_k = k; }
        }
        uint16_t syms[128];
        int k = best_k;
        for (int t = 127; t >= 0; --t) {
            syms[t] = sHistSym[t][k];
            k = sHistPrev[t][k];
        }
        uint8_t* out = bytes_out + (size_t)tile_idx * 160;
        for (int g = 0; g < 32; ++g) {
            uint32_t s0 = syms[4 * g + 0];
            uint32_t s1 = syms[4 * g + 1];
            uint32_t s2 = syms[4 * g + 2];
            uint32_t s3 = syms[4 * g + 3];
            out[5 * g + 0] = (uint8_t)(s0 & 0xFFu);
            out[5 * g + 1] = (uint8_t)((s0 >> 8) | ((s1 & 0x3Fu) << 2));
            out[5 * g + 2] = (uint8_t)((s1 >> 6) | ((s2 & 0x0Fu) << 4));
            out[5 * g + 3] = (uint8_t)((s2 >> 4) | ((s3 & 0x03u) << 6));
            out[5 * g + 4] = (uint8_t)(s3 >> 2);
        }
    }

    if (tiles_dec_out != nullptr) {
        __syncthreads();
        if (tid < 128) {
            const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
                bytes_out + (size_t)tile_idx * 160
            );
            int start_bit = (tid + 1) * 10 - 16;
            int widx = start_bit >> 5;
            int bsh = start_bit & 31;
            uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
            uint32_t w1 = (widx + 1 < 40) ? tile_u32[widx + 1] : 0u;
            uint32_t win = __funnelshift_r(w0, w1, bsh) & 0xFFFFu;
            float2 v = qtip_decode_f2_fast(win, sLUT);
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid]     = v.x;
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid + 1] = v.y;
        }
    }
}

template <int BITS_X2, int K_PER_WARP>
__global__ void __launch_bounds__(256, 2) qtip_lowb_beam_kernel(
    const float* __restrict__ tiles_in,
    const float2* __restrict__ d_lut_f2,
    const float* __restrict__ col_weights_group,
    int tiles_per_group,
    uint8_t* __restrict__ bytes_out,
    float* __restrict__ tiles_dec_out,
    int num_tiles
) {
    static_assert(BITS_X2 >= 4 && BITS_X2 <= 7, "qtip_lowb_beam_kernel supports bits_x2 in 4..7");
    constexpr int BEAM = 8 * K_PER_WARP;
    constexpr int S_BITS = 16 - BITS_X2;           // 12, 11, 10, 9 state bits
    constexpr int SUB_SHIFT = 8 - BITS_X2;         // 4, 3, 2, 1
    constexpr int GROUP = 1 << SUB_SHIFT;          // 16, 8, 4, 2 threads per symbol
    constexpr int TILE_BYTES = 16 * BITS_X2;       // 64, 80, 96, 112 bytes/tile
    constexpr int WORDS = 4 * BITS_X2;             // 16, 20, 24, 28 u32 words/tile

    int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t my_sym = (uint32_t)(tid >> SUB_SHIFT);
    int sub = tid & (GROUP - 1);

    __shared__ float2 sLUT[256];
    __shared__ float sX[256];
    __shared__ float sColW[16];
    __shared__ uint16_t sBeamState[2][BEAM];
    __shared__ float sBeamCost[2][BEAM];
    __shared__ uint8_t sHistSym[128][BEAM];
    __shared__ uint8_t sHistPrev[128][BEAM];

    sLUT[tid] = d_lut_f2[tid];
    sX[tid] = tiles_in[(size_t)tile_idx * 256 + tid];
    if (tid < 16) {
        sColW[tid] = (col_weights_group != nullptr)
            ? col_weights_group[(size_t)(tile_idx / tiles_per_group) * 16 + tid]
            : 1.0f;
    }
    __syncthreads();

    auto warp_select_k = [&](int t, int dst_buf, float my_cost, uint32_t my_ns, uint32_t my_prev) {
        float c_local = my_cost;
        uint32_t ns_local = my_ns;
        uint32_t sym_local = my_sym;
        uint32_t pv_local = my_prev;
        #pragma unroll
        for (int r = 0; r < K_PER_WARP; ++r) {
            float v = c_local;
            uint32_t st = ns_local;
            uint32_t sym = sym_local;
            uint32_t pv = pv_local;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t ost = __shfl_xor_sync(0xffffffffu, st, off);
                uint32_t osym = __shfl_xor_sync(0xffffffffu, sym, off);
                uint32_t opv = __shfl_xor_sync(0xffffffffu, pv, off);
                if (ov < v) { v = ov; st = ost; sym = osym; pv = opv; }
            }
            if (lane == 0) {
                int slot = wid * K_PER_WARP + r;
                sBeamState[dst_buf][slot] = (uint16_t)st;
                sBeamCost[dst_buf][slot] = v;
                sHistSym[t][slot] = (uint8_t)sym;
                sHistPrev[t][slot] = (uint8_t)pv;
            }
            // All threads sharing `my_sym` reside in one warp, so suppressing `ns_local == st`
            // guarantees globally unique `next_state` entries across the entire beam.
            if (v < FLT_MAX * 0.5f && ns_local == st) {
                c_local = FLT_MAX;
            }
        }
        __syncthreads();
    };

    uint32_t hi_sym = my_sym << S_BITS;
    {
        float my_c = FLT_MAX;
        uint32_t my_ns = hi_sym >> BITS_X2;
        if (sub == 0) {
            float2 v0 = qtip_decode_f2_fast(hi_sym, sLUT);
            float d0 = v0.x - sX[0], d1 = v0.y - sX[1];
            my_c = sColW[0] * d0 * d0 + sColW[1] * d1 * d1;
        }
        warp_select_k(0, 0, my_c, my_ns, 0u);
    }

    for (int t = 1; t < 128; ++t) {
        int src_buf = (t - 1) & 1;
        int dst_buf = t & 1;
        float tx0 = sX[2 * t], tx1 = sX[2 * t + 1];
        int j2 = (t & 7) << 1;
        float w0 = sColW[j2], w1 = sColW[j2 + 1];
        float c_ref = sBeamCost[src_buf][0];
        float best_c = FLT_MAX;
        uint32_t best_ns = hi_sym >> BITS_X2;
        uint32_t best_k = 0u;
        for (int k = sub; k < BEAM; k += GROUP) {
            float raw_pc = sBeamCost[src_buf][k];
            if (raw_pc >= FLT_MAX * 0.5f) continue;
            uint32_t prev_st = (uint32_t)sBeamState[src_buf][k];
            uint32_t win = hi_sym | prev_st;
            float2 v = qtip_decode_f2_fast(win, sLUT);
            float d0 = v.x - tx0, d1 = v.y - tx1;
            float c = (raw_pc - c_ref) + w0 * d0 * d0 + w1 * d1 * d1;
            if (c < best_c) {
                best_c = c;
                best_ns = win >> BITS_X2;
                best_k = (uint32_t)k;
            }
        }
        warp_select_k(t, dst_buf, best_c, best_ns, best_k);
    }

    if (tid == 0) {
        int final_buf = 127 & 1;
        int best_k = 0;
        float best_c = sBeamCost[final_buf][0];
        for (int k = 1; k < BEAM; ++k) {
            if (sBeamCost[final_buf][k] < best_c) { best_c = sBeamCost[final_buf][k]; best_k = k; }
        }
        uint8_t syms[128];
        int k = best_k;
        for (int t = 127; t >= 0; --t) {
            syms[t] = sHistSym[t][k];
            k = sHistPrev[t][k];
        }
        uint8_t* out = bytes_out + (size_t)tile_idx * TILE_BYTES;
        uint64_t bitbuf = 0ull;
        int bitcnt = 0;
        int out_pos = 0;
        for (int t = 0; t < 128; ++t) {
            bitbuf |= ((uint64_t)syms[t] << bitcnt);
            bitcnt += BITS_X2;
            while (bitcnt >= 8) {
                out[out_pos++] = (uint8_t)(bitbuf & 0xFFu);
                bitbuf >>= 8;
                bitcnt -= 8;
            }
        }
    }

    if (tiles_dec_out != nullptr) {
        __syncthreads();
        if (tid < 128) {
            const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
                bytes_out + (size_t)tile_idx * TILE_BYTES
            );
            int start_bit = (tid + 1) * BITS_X2 - 16;
            int widx = start_bit >> 5;
            int bsh = start_bit & 31;
            uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
            uint32_t w1 = (widx + 1 < WORDS) ? tile_u32[widx + 1] : 0u;
            uint32_t win = __funnelshift_r(w0, w1, bsh) & 0xFFFFu;
            float2 v = qtip_decode_f2_fast(win, sLUT);
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid]     = v.x;
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid + 1] = v.y;
        }
    }
}

template <int BITS_X2>
static int dispatch_qtip_lowb(
    const float* d_tiles_in,
    const float2* d_lut_f2,
    const float* d_col_weights_group,
    int tiles_per_group,
    uint8_t* d_bytes_out,
    float* d_tiles_dec_out,
    int num_tiles,
    int beam,
    cudaStream_t stream
) {
    switch (beam) {
        case 8:  qtip_lowb_beam_kernel<BITS_X2, 1><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
        case 16: qtip_lowb_beam_kernel<BITS_X2, 2><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
        case 24: qtip_lowb_beam_kernel<BITS_X2, 3><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
        case 32: qtip_lowb_beam_kernel<BITS_X2, 4><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
        case 64: qtip_lowb_beam_kernel<BITS_X2, 8><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
        default: return -1;
    }
    return (int)cudaGetLastError();
}

extern "C" int encode_qtip_weighted(
    int bits_x2,
    const float* d_tiles_in,
    const float2* d_lut_f2,
    const float* d_col_weights_group,
    int tiles_per_group,
    uint8_t* d_bytes_out,
    float* d_tiles_dec_out,
    int num_tiles,
    int beam,
    cudaStream_t stream
) {
    if (num_tiles <= 0) return 0;
    switch (bits_x2) {
        case 4: return dispatch_qtip_lowb<4>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles, beam, stream);
        case 5: return dispatch_qtip_lowb<5>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles, beam, stream);
        case 6: return dispatch_qtip_lowb<6>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles, beam, stream);
        case 7: return dispatch_qtip_lowb<7>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles, beam, stream);
        case 8:
            switch (beam) {
                case 8:  qtip_b8_beam_kernel<1><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                case 16: qtip_b8_beam_kernel<2><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                case 24: qtip_b8_beam_kernel<3><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                case 32: qtip_b8_beam_kernel<4><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                case 64: qtip_b8_beam_kernel<8><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                default: return -1;
            }
            return (int)cudaGetLastError();
        case 10:
            switch (beam) {
                case 8:  qtip_b10_beam_kernel<1><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                case 16: qtip_b10_beam_kernel<2><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                case 24: qtip_b10_beam_kernel<3><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                case 32: qtip_b10_beam_kernel<4><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                case 64: qtip_b10_beam_kernel<8><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
                default: return -1;
            }
            return (int)cudaGetLastError();
        default:
            return -2;
    }
}
"""


def compile_encoder(arch: str) -> ctypes.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    key = hashlib.sha256((CUDA_ENCODER_SRC + arch).encode()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "flux_qtip_encoder_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libqtip_enc_{arch}_{key}.so"
    if not so_path.exists():
        cu_path = cache_dir / f"qtip_enc_{key}.cu"
        cu_path.write_text(CUDA_ENCODER_SRC)
        cmd = [nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC", f"-arch={arch}", "-o", str(so_path), str(cu_path)]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.encode_qtip_weighted.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.encode_qtip_weighted.restype = ctypes.c_int
    return lib


def build_hadamard64() -> torch.Tensor:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return torch.from_numpy((h / 8.0).astype(np.float32)).cuda().contiguous()


def cholesky_block16_ldl(h_f64: torch.Tensor):
    l_mat = torch.linalg.cholesky(h_f64)
    k = l_mat.shape[-1]
    m_mat = torch.zeros_like(l_mat)
    d_vec = torch.empty(l_mat.shape[:-1], dtype=torch.float64, device=l_mat.device)
    for cb in range(k // 16):
        c0, c1 = cb * 16, (cb + 1) * 16
        l_cc = l_mat[..., c0:c1, c0:c1]
        d_vec[..., c0:c1] = torch.sum(l_cc * l_cc, dim=-1)
        if c1 < k:
            l_gt = l_mat[..., c1:, c0:c1]
            m_blk = torch.linalg.solve_triangular(
                l_cc.transpose(-1, -2), l_gt.transpose(-1, -2), upper=True
            ).transpose(-1, -2)
            m_mat[..., c1:, c0:c1] = m_blk
    return m_mat.to(torch.float32).contiguous(), d_vec.to(torch.float32).contiguous()


def extract_tile_windows_torch(out_b: "torch.Tensor", bits_x2: int) -> "torch.Tensor":
    """Extract `[M, 128]` 16-bit trellis windows matching `qwen4_qtip_moe.cu` for any `bits_x2`."""
    m_tiles = out_b.shape[0]
    words_n = qtip_tile_u32_words(bits_x2)
    b = out_b.view(m_tiles, words_n, 4).to(torch.int64)
    words = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
    zero = torch.zeros((m_tiles, 1), device=out_b.device, dtype=torch.int64)
    padded = torch.cat([zero, words, zero], dim=1)
    t_idx = torch.arange(128, device=out_b.device, dtype=torch.int64)
    start_bit = (t_idx + 1) * bits_x2 - 16
    widx = torch.div(start_bit, 32, rounding_mode="floor")
    bsh = start_bit - widx * 32
    w0 = padded[:, widx + 1]
    w1 = padded[:, widx + 2]
    lo_part = w0 >> bsh
    hi_part = torch.where(bsh > 0, w1 << (32 - bsh), torch.zeros_like(w1))
    return ((lo_part | hi_part) & 0xFFFF).to(torch.int64)


def fit_hyb2048_lut(
    lib,
    bits_x2: int | Sequence[int],
    tiles: "torch.Tensor",
    iters: int = 12,
    beam: int = 16,
) -> "torch.Tensor":
    """EM-fit the 256-entry `float16x2` HYB-2048 LUT for one or more `bits_x2` rates."""
    if isinstance(bits_x2, int):
        rates = [bits_x2]
    else:
        rates = sorted(set(int(r) for r in bits_x2))
    assert rates, "fit_hyb2048_lut requires at least one bits_x2 rate"
    m_tiles = tiles.shape[0]
    s_all = np.arange(65536, dtype=np.uint32)
    h_all = (s_all * np.uint32(0x9E3779B1)) + np.uint32(0x85EBCA6B)
    h_all ^= h_all >> np.uint32(16)
    h_all = h_all * np.uint32(0xC2B2AE35)
    lut_idx_t = torch.from_numpy(((h_all >> 23) & 0xFF).astype(np.int64)).cuda()
    swp_t = torch.from_numpy((h_all & 0x00400000) != 0).cuda()
    sgn_lo_t = torch.from_numpy(np.where((h_all & 0x00008000) != 0, -1.0, 1.0).astype(np.float32)).cuda()
    sgn_hi_t = torch.from_numpy(np.where((h_all & 0x80000000) != 0, -1.0, 1.0).astype(np.float32)).cuda()

    rng = np.random.default_rng(2026)
    g = np.abs(rng.standard_normal((256, 2), dtype=np.float32))
    g.sort(axis=1)
    lut_f2 = torch.from_numpy(g * 1.15).cuda().contiguous()
    dec = torch.empty((m_tiles, 256), device="cuda", dtype=torch.float32)

    # Partition sample tiles across active rates so mixed-bit checkpoints fit a jointly optimal LUT.
    slices: list[tuple[int, int, int, "torch.Tensor"]] = []
    n_rates = len(rates)
    for idx_r, r_bx2 in enumerate(rates):
        s0 = (idx_r * m_tiles) // n_rates
        s1 = ((idx_r + 1) * m_tiles) // n_rates
        if s1 > s0:
            ob = torch.empty((s1 - s0, qtip_tile_bytes(r_bx2)), device="cuda", dtype=torch.uint8)
            slices.append((r_bx2, s0, s1, ob))

    best_sqnr, best_lut = -1.0, lut_f2.clone()
    for _it in range(iters):
        lut_rt = lut_f2.to(torch.float16).to(torch.float32).contiguous()
        win_chunks = []
        for r_bx2, s0, s1, ob in slices:
            sub_tiles = tiles[s0:s1].contiguous()
            sub_dec = dec[s0:s1]
            rc = lib.encode_qtip_weighted(
                r_bx2, sub_tiles.data_ptr(), lut_rt.data_ptr(), 0, s1 - s0,
                ob.data_ptr(), sub_dec.data_ptr(), s1 - s0, beam, 0,
            )
            assert rc == 0, f"EM LUT fit encode failed bits_x2={r_bx2} rc={rc}"
            win_chunks.append(extract_tile_windows_torch(ob, r_bx2).reshape(-1))
        torch.cuda.synchronize()
        mse = (tiles - dec).pow(2).mean().item()
        sqnr = 10.0 * np.log10(tiles.pow(2).mean().item() / max(mse, 1e-30))
        if sqnr > best_sqnr:
            best_sqnr, best_lut = sqnr, lut_rt.clone()
        wins = torch.cat(win_chunks, dim=0)
        li, sw, sl, sh = lut_idx_t[wins], swp_t[wins], sgn_lo_t[wins], sgn_hi_t[wins]
        t2 = tiles.view(-1, 2)
        x_obs = torch.where(sw, t2[:, 1] * sh, t2[:, 0] * sl)
        y_obs = torch.where(sw, t2[:, 0] * sl, t2[:, 1] * sh)
        sx = torch.zeros(256, device="cuda", dtype=torch.float64)
        sy = torch.zeros(256, device="cuda", dtype=torch.float64)
        cnt = torch.zeros(256, device="cuda", dtype=torch.float64)
        sx.index_add_(0, li, x_obs.to(torch.float64))
        sy.index_add_(0, li, y_obs.to(torch.float64))
        cnt.index_add_(0, li, torch.ones_like(x_obs, dtype=torch.float64))
        mask = cnt > 0
        lut_f2 = torch.stack([
            torch.where(mask, (sx / cnt.clamp_min(1.0)).to(torch.float32), lut_f2[:, 0]),
            torch.where(mask, (sy / cnt.clamp_min(1.0)).to(torch.float32), lut_f2[:, 1]),
        ], dim=-1).contiguous()
    rate_desc = ",".join(str(r) for r in rates)
    print(f"Fitted HYB-2048 LUT (bits_x2=[{rate_desc}]): {best_sqnr:.3f} dB over {m_tiles:,} tiles", flush=True)
    return best_lut


def measure_layer_rate_candidates(
    lib,
    d_lut_f2: "torch.Tensor",
    h64: "torch.Tensor",
    load_dequant_gpu,
    layer_prefix: str,
    num_layers: int,
    num_experts: int,
    hidden: int,
    inter: int,
    candidate_bits_x2: Sequence[int],
    beam: int,
    edge_boost: float = 2.5,
) -> list[LayerBudgetCandidate]:
    """Measure per-layer QTIP reconstruction error across candidate rates for Pareto budget solving."""
    sample_experts = sorted({0, num_experts // 4, num_experts // 2, (3 * num_experts) // 4})
    num_weights = qtip_layer_routed_weights(num_experts, hidden, inter)
    candidates: list[LayerBudgetCandidate] = []
    probe_beam = min(beam, 16)

    for l_idx in range(num_layers):
        layer_tiles = []
        for e in sample_experts:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                w = load_dequant_gpu(f"{layer_prefix}.{l_idx}.mlp.experts.{e}.{proj}")
                n_r, k_c = w.shape
                wh = (w.view(n_r, k_c // 64, 64) @ h64.T).view(n_r, k_c)
                wn = wh / wh.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                layer_tiles.append(
                    wn.view(n_r // 16, 16, k_c // 16, 16).permute(0, 2, 1, 3).reshape(-1, 256)[::4]
                )
        tiles = torch.cat(layer_tiles, dim=0).contiguous()
        n_t = tiles.shape[0]
        sig_pwr = max(tiles.pow(2).mean().item(), 1e-12)
        sens_w = edge_layer_sensitivity_weight(l_idx, num_layers, edge_boost=edge_boost)
        dec = torch.empty((n_t, 256), device="cuda", dtype=torch.float32)

        options: list[LayerRateOption] = []
        for bx2 in candidate_bits_x2:
            ob = torch.empty((n_t, qtip_tile_bytes(bx2)), device="cuda", dtype=torch.uint8)
            rc = lib.encode_qtip_weighted(
                bx2, tiles.data_ptr(), d_lut_f2.data_ptr(), 0, n_t,
                ob.data_ptr(), dec.data_ptr(), n_t, probe_beam, 0,
            )
            assert rc == 0, f"Sensitivity probe encode failed L{l_idx} bits_x2={bx2} rc={rc}"
            torch.cuda.synchronize()
            rel_mse = (tiles - dec).pow(2).mean().item() / sig_pwr
            options.append(
                LayerRateOption(
                    rate=bits_x2_to_rate_label(bx2),
                    bits_x2=bx2,
                    bytes=qtip_layer_routed_bytes(num_experts, hidden, inter, bx2, include_row_scales=True),
                    kl_divergence=rel_mse * sens_w,
                )
            )
        candidates.append(
            LayerBudgetCandidate(
                layer_id=f"layer_{l_idx:02d}",
                num_weights=num_weights,
                options=options,
            )
        )
    return candidates


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Quantize Qwen4-35B-A3B / Qwen3.8-Flash-Next routed MoE to native safetensors QTIP.")
    ap.add_argument("--src", type=Path, required=True, help="Source Qwen4/Qwen3.8 FP8/BF16 HF directory")
    ap.add_argument("--out", type=Path, required=True, help="Output standalone native QTIP HF directory")
    ap.add_argument(
        "--bits",
        type=float,
        choices=list(SUPPORTED_BPWS),
        default=4.0,
        help="Uniform target bits/weight (2.0, 2.5, 3.0, 3.5, 4.0, or 5.0)",
    )
    ap.add_argument(
        "--mixed-bpw",
        type=float,
        default=None,
        help="Enable KL/distortion-guided mixed-bit allocation targeting this average bpw (e.g. 3.22)",
    )
    ap.add_argument(
        "--candidate-bpws",
        type=str,
        default="2.5,3.0,3.5,4.0",
        help="Comma-separated candidate bpw rates for --mixed-bpw (default: 2.5,3.0,3.5,4.0; e.g. 2.0,3.0,4.0 for K2/K3/K4)",
    )
    ap.add_argument(
        "--width-profile",
        type=Path,
        default=None,
        help="Optional pre-solved JSON width profile (MixedBitBudgetPlan::to_width_profile_json or {layer_idx: bpw} map)",
    )
    ap.add_argument(
        "--profile-name",
        type=str,
        default=None,
        help="Optional profile name written into emitted width_profile.json",
    )
    ap.add_argument("--beam", type=int, default=16, help="Viterbi beam width (8/16/24/32/64)")
    ap.add_argument("--calib-dir", type=Path, default=None, help="Optional ATLAS_DUMP_MOE_CALIB_DIR for Block-16 LDLQ")
    ap.add_argument("--damp", type=float, default=0.50, help="LDLQ Hessian diagonal damping fraction (default: 0.50)")
    ap.add_argument("--lut", type=Path, default=None, help="Optional pre-fitted 1024-byte HYB-2048 LUT file")
    ap.add_argument("--arch", type=str, default="sm_121a", help="CUDA nvcc target arch (default: sm_121a)")
    ap.add_argument("--in-place-qtip", action="store_true", help="Reuse existing non-routed shard 1 in --out and only rewrite QTIP shards + config.json")
    ap.add_argument("--max-layers", type=int, default=0, help="Optional layer cap for quick verification (0 = all layers)")

    # Opt-in Theorem #1-#23 controls (all default OFF / legacy to preserve byte-identical legacy output).
    ap.add_argument("--fisher-kfac", action="store_true", help="Enable K-FAC G_out x H_in Fisher weighting (#1)")
    ap.add_argument("--gout-calib-dir", type=Path, default=None, help="Optional per-layer G_out Fisher diagonal dir (#1)")
    ap.add_argument("--spike-peel-rank", type=int, choices=[0, 16, 32, 64], default=0, help="EYM weighted spike peeling rank (#2)")
    ap.add_argument("--ortho-gauge", choices=["hadamard", "stiefel", "butterfly"], default="hadamard", help="64x64 orthogonal gauge (#3)")
    ap.add_argument("--water-filling", action="store_true", help="Use analytical reverse water-filling layer allocation (#4)")
    ap.add_argument("--water-filling-per-expert", action="store_true", help="Emit variable-rate per-expert QTIP offsets (#4)")
    ap.add_argument("--gdn-nullspace-comp", action="store_true", help="Enable GDN nullspace scale & eigenmode compensation on Shard 1 (#5)")
    ap.add_argument("--ruiz-equilibrate", action="store_true", help="Enable Ruiz matrix equilibration across linear pairs (#6)")
    ap.add_argument("--bregman-softmax", action="store_true", help="Enable Bregman shift-invariant gauge on lm_head & routers (#7)")
    ap.add_argument("--calib-sampling", choices=["uniform", "leverage"], default="uniform", help="Calibration sampling method (#8)")
    ap.add_argument("--cov-shrinkage", choices=["flat", "oas"], default="flat", help="Hessian shrinkage estimator (#8)")
    ap.add_argument("--entropy-pack", choices=["none", "tans", "huffman"], default="none", help="Warp-parallel entropy packing (#9)")
    ap.add_argument("--shared-centroid-moe", action="store_true", help="Decompose routed MoE experts around BF16 layer centroid (#10)")
    ap.add_argument("--lattice", choices=["none", "d4", "e8"], default="none", help="Optional D4/E8 lattice shaping pre-pass (#11)")
    ap.add_argument("--per-layer-lut", choices=["hyb2048", "bennett3", "bennett4"], default="hyb2048", help="Codebook LUT mode (#12)")
    ap.add_argument("--sigma-delta-order", type=int, choices=[0, 1, 2], default=0, help="Spectral Sigma-Delta noise shaping order (#13)")
    ap.add_argument("--gl-whitening", action="store_true", help="Enable GL(d) cross-whitening on norm-free Shard 1 pairs (#14)")
    ap.add_argument("--channel-perm-block16", action="store_true", help="Enable S_d block-16 channel co-clustering permutation (#15)")
    ap.add_argument("--swiglu-balance", action="store_true", help="Enable SwiGLU bilinear diagonal balancing (#16)")
    ap.add_argument("--procrustes-realign", action="store_true", help="Enable orthogonal Procrustes post-quantization alignment (#18)")
    ap.add_argument("--kronecker-peel", action="store_true", help="Enable nearest Kronecker peel on Shard 1 lm_head (#19)")
    ap.add_argument("--admm-iters", type=int, default=0, help="Number of ADMM proximal refinement iterations (#20)")
    ap.add_argument("--polish-2opt", action="store_true", help="Enable Babai + CCD + 2-opt lattice polishing (#21)")
    ap.add_argument("--cross-layer-decorrelate", action="store_true", help="Enable zero-cost cross-layer error sign decorrelation (#22)")
    ap.add_argument("--calib-loss", choices=["mse", "renyi2_margin"], default="mse", help="Calibration distortion objective (#23)")
    return ap


def has_any_theorem_enabled(args: argparse.Namespace) -> bool:
    """Return True iff any Milestone M2 opt-in theorem flag deviates from legacy defaults."""
    return bool(
        args.fisher_kfac
        or args.gout_calib_dir is not None
        or args.spike_peel_rank != 0
        or args.ortho_gauge != "hadamard"
        or args.water_filling
        or args.water_filling_per_expert
        or args.gdn_nullspace_comp
        or args.ruiz_equilibrate
        or args.bregman_softmax
        or args.calib_sampling != "uniform"
        or args.cov_shrinkage != "flat"
        or args.entropy_pack != "none"
        or args.shared_centroid_moe
        or args.lattice != "none"
        or args.per_layer_lut != "hyb2048"
        or args.sigma_delta_order != 0
        or args.gl_whitening
        or args.channel_perm_block16
        or args.swiglu_balance
        or args.procrustes_realign
        or args.kronecker_peel
        or args.admm_iters > 0
        or args.polish_2opt
        or args.cross_layer_decorrelate
        or args.calib_loss != "mse"
    )


def validate_theorem_args(
    args: argparse.Namespace,
    layer_bits_x2: Sequence[int] | None = None,
) -> None:
    """Fail-closed validation of Milestone M2 theorem flags and runtime compatibility."""
    if args.entropy_pack == "huffman":
        raise ValueError(
            "--entropy-pack huffman is not supported by QTIP-MoE runtime kernels; use 'none' or 'tans'"
        )
    if args.ortho_gauge != "hadamard":
        raise ValueError(
            f"--ortho-gauge {args.ortho_gauge!r} is not supported by QTIP-MoE runtime kernels "
            "(which hardcode Sylvester Hadamard-64); use --ortho-gauge hadamard"
        )
    if args.admm_iters < 0:
        raise ValueError(f"--admm-iters must be >= 0, got {args.admm_iters}")

    active_exts: list[str] = []
    if args.per_layer_lut != "hyb2048":
        active_exts.append(f"--per-layer-lut {args.per_layer_lut}")
    if args.water_filling_per_expert:
        active_exts.append("--water-filling-per-expert")
    if args.entropy_pack == "tans":
        active_exts.append("--entropy-pack tans")
    if args.shared_centroid_moe:
        active_exts.append("--shared-centroid-moe")
    if len(active_exts) > 1:
        raise ValueError(
            "QTIP-MoE runtime extensions are mutually exclusive; cannot combine: "
            + ", ".join(active_exts)
        )

    rates_to_check: list[int] | None = (
        [int(b) for b in layer_bits_x2]
        if layer_bits_x2 is not None
        else ([bpw_to_bits_x2(args.bits)] if (args.mixed_bpw is None and args.width_profile is None) else None)
    )

    if args.per_layer_lut in ("bennett3", "bennett4"):
        req_bx2 = 6 if args.per_layer_lut == "bennett3" else 8
        if rates_to_check is not None and any(bx2 != req_bx2 for bx2 in rates_to_check):
            raise ValueError(
                f"--per-layer-lut {args.per_layer_lut} requires uniform {bits_x2_to_bpw(req_bx2):.1f} bpw "
                f"(bits_x2={req_bx2}), got rates={sorted(set(rates_to_check))}"
            )

    if args.shared_centroid_moe and rates_to_check is not None:
        if any(bx2 < 4 or bx2 > 8 for bx2 in rates_to_check):
            raise ValueError(
                f"--shared-centroid-moe requires bits_x2 in 4..=8 (<= 4.0 bpw), got rates={sorted(set(rates_to_check))}"
            )


def _import_quant_theorems():
    """Import sibling `quant_theorems` package regardless of CWD."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import quant_theorems  # noqa: PLC0415

    return quant_theorems


def main():
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.mixed_bpw is not None and args.width_profile is not None:
        ap.error("--mixed-bpw and --width-profile are mutually exclusive")
    if torch is None or safe_open is None or save_file is None:
        raise RuntimeError("torch and safetensors are required to quantize a checkpoint")

    theorems_active = has_any_theorem_enabled(args)
    if theorems_active:
        try:
            validate_theorem_args(args)
        except ValueError as exc:
            ap.error(str(exc))
    qt = _import_quant_theorems() if theorems_active else None

    t0 = time.perf_counter()

    lib = compile_encoder(args.arch)
    h64 = build_hadamard64()

    cfg = json.loads((args.src / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg["num_hidden_layers"])
    num_experts = int(text_cfg["num_experts"])
    hidden = int(text_cfg["hidden_size"])
    inter = int(text_cfg["moe_intermediate_size"])
    top_k = int(text_cfg.get("num_experts_per_tok", 8))

    if args.max_layers > 0:
        num_layers = min(num_layers, args.max_layers)

    src_wm = json.loads((args.src / "model.safetensors.index.json").read_text())["weight_map"]
    layer_prefix = (
        "model.language_model.layers"
        if "model.language_model.layers.0.mlp.experts.0.gate_proj.weight" in src_wm
        else "model.layers"
    )

    shard_cache = {}
    def get_shard(shard_name):
        if shard_name not in shard_cache:
            if len(shard_cache) >= 8:
                shard_cache.clear()
            shard_cache[shard_name] = safe_open(str(args.src / shard_name), framework="pt", device="cuda")
        return shard_cache[shard_name]

    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device="cuda",
    )

    def load_dequant_gpu(prefix: str) -> torch.Tensor:
        w_key = prefix + ".weight"
        s_inv_key = prefix + ".weight_scale_inv"
        s_nv_key = prefix + ".weight_scale"
        s2_nv_key = prefix + ".weight_scale_2"
        raw_w = get_shard(src_wm[w_key]).get_tensor(w_key)
        if raw_w.dtype == torch.uint8 and s_nv_key in src_wm:
            # ModelOpt NVFP4: [N, K/2] uint8 packed E2M1 + [N, K/16] FP8 scale + scalar scale2
            lo = e2m1_lut[(raw_w & 0x0F).to(torch.int64)]
            hi = e2m1_lut[((raw_w >> 4) & 0x0F).to(torch.int64)]
            w = torch.stack([lo, hi], dim=-1).reshape(raw_w.shape[0], raw_w.shape[1] * 2)
            sc = get_shard(src_wm[s_nv_key]).get_tensor(s_nv_key).to(torch.float32)
            w = w * sc.repeat_interleave(16, dim=1)
            if s2_nv_key in src_wm:
                s2 = get_shard(src_wm[s2_nv_key]).get_tensor(s2_nv_key).to(torch.float32)
                w = w * s2
            return w
        w = raw_w.to(torch.float32)
        if s_inv_key in src_wm:
            s = get_shard(src_wm[s_inv_key]).get_tensor(s_inv_key).to(torch.float32)
            if s.ndim == 2:
                bh, bw = w.shape[0] // s.shape[0], w.shape[1] // s.shape[1]
                w = w * s.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)
            elif s.ndim == 1:
                w = w * s[:, None]
            else:
                w = w * s
        return w

    # Resolve rate schedule (or candidate rates for LUT fitting before Pareto allocation).
    lut_fit_rates: list[int]
    budget_plan: MixedBitBudgetPlan | None = None
    profile_name: str
    layer_bits_x2: list[int]

    if args.width_profile is not None:
        layer_bits_x2, raw_prof = load_width_profile(args.width_profile, num_layers)
        lut_fit_rates = sorted(set(layer_bits_x2))
        profile_name = args.profile_name or str(raw_prof.get("profile") or args.width_profile.stem)
        num_w_layer = qtip_layer_routed_weights(num_experts, hidden, inter)
        allocs = [
            LayerAllocation(
                layer_id=f"layer_{l_idx:02d}",
                rate=bits_x2_to_rate_label(bx2),
                bits_x2=bx2,
                bytes=qtip_layer_routed_bytes(num_experts, hidden, inter, bx2, include_row_scales=True),
                kl_divergence=0.0,
            )
            for l_idx, bx2 in enumerate(layer_bits_x2)
        ]
        tot_b = sum(a.bytes for a in allocs)
        tot_w = num_w_layer * num_layers
        budget_plan = MixedBitBudgetPlan(
            target_bytes=int(raw_prof.get("target_bytes", tot_b)),
            total_bytes=tot_b,
            total_weights=tot_w,
            average_bpw=(float(tot_b) * 8.0) / float(tot_w),
            total_kl=float(raw_prof.get("total_kl", 0.0)),
            allocations=allocs,
        )
    elif args.mixed_bpw is not None:
        cand_bits_x2 = parse_candidate_bpws(args.candidate_bpws)
        lut_fit_rates = cand_bits_x2
        profile_name = args.profile_name or f"qtip-mixed-{args.mixed_bpw:.2f}bpw"
        layer_bits_x2 = []
    else:
        uniform_bx2 = bpw_to_bits_x2(args.bits)
        layer_bits_x2 = [uniform_bx2] * num_layers
        lut_fit_rates = [uniform_bx2]
        profile_name = args.profile_name or f"qtip-uniform-{args.bits:.1f}bpw"
        num_w_layer = qtip_layer_routed_weights(num_experts, hidden, inter)
        per_l_bytes = qtip_layer_routed_bytes(num_experts, hidden, inter, uniform_bx2, include_row_scales=True)
        tot_b = per_l_bytes * num_layers
        tot_w = num_w_layer * num_layers
        budget_plan = MixedBitBudgetPlan(
            target_bytes=tot_b,
            total_bytes=tot_b,
            total_weights=tot_w,
            average_bpw=(float(tot_b) * 8.0) / float(tot_w),
            total_kl=0.0,
            allocations=[
                LayerAllocation(
                    layer_id=f"layer_{l_idx:02d}",
                    rate=bits_x2_to_rate_label(uniform_bx2),
                    bits_x2=uniform_bx2,
                    bytes=per_l_bytes,
                    kl_divergence=0.0,
                )
                for l_idx in range(num_layers)
            ],
        )

    # Prepare LUT
    if args.lut is not None:
        lut_bytes = args.lut.read_bytes()
        assert len(lut_bytes) == 1024
        lut_u32 = np.frombuffer(lut_bytes, dtype=np.uint32).copy()
        lo = (lut_u32 & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
        hi = (lut_u32 >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
        d_lut_f2 = torch.from_numpy(np.stack([lo, hi], axis=-1).astype(np.float32)).cuda().contiguous()
    else:
        sample_tiles = []
        sample_layers = sorted({0, num_layers // 3, (2 * num_layers) // 3, num_layers - 1})
        for l_idx in sample_layers:
            for e in [0, num_experts // 4, num_experts // 2, (3 * num_experts) // 4]:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    w = load_dequant_gpu(f"{layer_prefix}.{l_idx}.mlp.experts.{e}.{proj}")
                    n_r, k_c = w.shape
                    wh = (w.view(n_r, k_c // 64, 64) @ h64.T).view(n_r, k_c)
                    wn = wh / wh.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                    sample_tiles.append(wn.view(n_r // 16, 16, k_c // 16, 16).permute(0, 2, 1, 3).reshape(-1, 256)[::4])
        d_lut_f2 = fit_hyb2048_lut(lib, lut_fit_rates, torch.cat(sample_tiles, dim=0).contiguous(), beam=min(args.beam, 16))
        lut_bytes = d_lut_f2.cpu().numpy().astype(np.float16).tobytes()

    # Optional Theorem #1: Load or compute per-layer output Fisher sensitivities G_out
    gout_by_layer: dict[int, np.ndarray] = {}
    if theorems_active and (args.fisher_kfac or args.gout_calib_dir is not None):
        for l_idx in range(num_layers):
            g_loaded: np.ndarray | None = None
            if args.gout_calib_dir is not None:
                for cand_name in (f"layer-{l_idx:02d}.npy", f"layer-{l_idx:02d}_gout.npy"):
                    p_g = args.gout_calib_dir / cand_name
                    if p_g.is_file():
                        g_loaded = qt.kfac_fisher.load_gout_sensitivity(np.load(p_g), hidden)
                        break
            if g_loaded is None and args.calib_dir is not None:
                raw_c = np.fromfile(args.calib_dir / f"layer-{l_idx:02d}.bf16", dtype=np.uint16)
                x_c = torch.from_numpy(raw_c.reshape(-1, hidden)).view(torch.bfloat16).to(torch.float32).numpy()
                w_down0 = load_dequant_gpu(f"{layer_prefix}.{l_idx}.mlp.experts.0.down_proj").cpu().numpy()
                dy_proxy = x_c @ np.abs(w_down0[:hidden, : min(hidden, w_down0.shape[1])]).T if w_down0.shape[1] == hidden else x_c
                g_loaded = np.maximum(np.mean(dy_proxy * dy_proxy, axis=0), 1e-8)
            if g_loaded is None:
                w_d0 = load_dequant_gpu(f"{layer_prefix}.{l_idx}.mlp.experts.0.down_proj").cpu().numpy()
                g_loaded = np.maximum(np.mean(w_d0 * w_d0, axis=1), 1e-8)
            gout_by_layer[l_idx] = g_loaded

    # Optional Theorem #12: Bennett-optimal empirical per-layer Lloyd-Max LUT
    bennett_lut_u16: np.ndarray | None = None
    layer_cbs: list[Any] = []
    if args.per_layer_lut != "hyb2048":
        b_bits = 3 if args.per_layer_lut == "bennett3" else 4
        for l_idx in range(num_layers):
            l_samples = []
            l_weights = []
            g_out_l = gout_by_layer.get(l_idx)
            for e in [0, min(num_experts - 1, max(1, num_experts // 2))]:
                w_s = load_dequant_gpu(f"{layer_prefix}.{l_idx}.mlp.experts.{e}.gate_proj")
                n_r, k_c = w_s.shape
                wh = (w_s.view(n_r, k_c // 64, 64) @ h64.T).view(n_r, k_c)
                wn = wh / wh.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                sub = wn[::4]
                l_samples.append(sub.reshape(-1).cpu().numpy())
                if g_out_l is not None:
                    rw = np.broadcast_to(g_out_l[: sub.shape[0]][:, None], sub.shape)
                    l_weights.append(rw.reshape(-1))
            samp_w = np.concatenate(l_weights) if l_weights else None
            cb = qt.bennett_codebook.fit_bennett_lloyd_max_codebook(
                np.concatenate(l_samples), bits=b_bits, sample_weights=samp_w
            )
            layer_cbs.append(cb)
        bennett_lut_u16 = qt.bennett_codebook.pack_bennett_per_layer_lut(layer_cbs)
        print(f"Fitted {args.per_layer_lut} per-layer codebook {bennett_lut_u16.shape}", flush=True)

    # Optional Theorem #4 (+ #1, #23): Analytical Reverse Water-Filling layer allocation
    if args.water_filling and args.width_profile is None:
        wf_target = args.mixed_bpw if args.mixed_bpw is not None else args.bits
        wf_cands = parse_candidate_bpws(args.candidate_bpws) if args.mixed_bpw is not None else list(SUPPORTED_BITS_X2)
        sensitivities = []
        w_counts = []
        overheads = []
        num_w_layer = qtip_layer_routed_weights(num_experts, hidden, inter)
        rs_bytes = qtip_w13_routed_rs_bytes(num_experts, inter) + qtip_w2_routed_rs_bytes(num_experts, hidden)
        for l_idx in range(num_layers):
            e_var = 0.0
            for e in [0, num_experts // 2]:
                w_s = load_dequant_gpu(f"{layer_prefix}.{l_idx}.mlp.experts.{e}.gate_proj")
                e_var += float(w_s.pow(2).mean().item())
            edge_w = edge_layer_sensitivity_weight(l_idx, num_layers, edge_boost=2.5)
            sens_l = max(e_var * 0.5, 1e-12) * edge_w
            if l_idx in gout_by_layer and args.calib_dir is not None:
                raw_c = np.fromfile(args.calib_dir / f"layer-{l_idx:02d}.bf16", dtype=np.uint16)
                x_c = torch.from_numpy(raw_c.reshape(-1, hidden)).view(torch.bfloat16).to(torch.float32).numpy()
                h_c = (x_c.T @ x_c) / float(max(x_c.shape[0], 1))
                sens_l *= max(qt.kfac_fisher.kfac_layer_curvature(h_c, gout_by_layer[l_idx]) / float(hidden * hidden), 1e-6)
            elif l_idx in gout_by_layer:
                sens_l *= max(float(np.mean(gout_by_layer[l_idx])), 1e-6)
            if args.calib_loss == "renyi2_margin" and args.calib_dir is not None:
                raw_c = np.fromfile(args.calib_dir / f"layer-{l_idx:02d}.bf16", dtype=np.uint16)
                x_c = torch.from_numpy(raw_c.reshape(-1, hidden)).view(torch.bfloat16).to(torch.float32).numpy()
                rw_key = f"{layer_prefix}.{l_idx}.mlp.gate.weight"
                if rw_key in src_wm:
                    rw_l = get_shard(src_wm[rw_key]).get_tensor(rw_key).to(torch.float32).cpu().numpy()
                    z_ref = x_c @ rw_l.T
                    z_q = z_ref + np.random.default_rng(l_idx + 17).normal(scale=0.05, size=z_ref.shape)
                    sens_l *= (1.0 + qt.renyi_margin.renyi2_margin_calib_loss(z_ref, z_q))
            sensitivities.append(sens_l)
            w_counts.append(num_w_layer)
            overheads.append(rs_bytes)
        wf_plan = qt.reverse_water_filling.solve_reverse_water_filling(
            sensitivities, w_counts, wf_target, candidate_bits_x2=wf_cands, overhead_bytes_per_unit=overheads
        )
        layer_bits_x2 = [int(b) for b in wf_plan.bits_x2]
        allocs = [
            LayerAllocation(
                layer_id=f"layer_{l_idx:02d}",
                rate=bits_x2_to_rate_label(bx2),
                bits_x2=bx2,
                bytes=qtip_layer_routed_bytes(num_experts, hidden, inter, bx2, include_row_scales=True),
                kl_divergence=float(sensitivities[l_idx] * (2.0 ** (-float(bx2)))),
            )
            for l_idx, bx2 in enumerate(layer_bits_x2)
        ]
        tot_b = sum(a.bytes for a in allocs)
        tot_w = num_w_layer * num_layers
        budget_plan = MixedBitBudgetPlan(
            target_bytes=wf_plan.target_bytes,
            total_bytes=tot_b,
            total_weights=tot_w,
            average_bpw=(float(tot_b) * 8.0) / float(tot_w),
            total_kl=sum(a.kl_divergence for a in allocs),
            allocations=allocs,
        )
    elif args.mixed_bpw is not None:
        print(
            f"Measuring per-layer sensitivity across {num_layers} layers for candidates "
            f"{[bits_x2_to_rate_label(b) for b in lut_fit_rates]} (target={args.mixed_bpw:.3f} bpw)...",
            flush=True,
        )
        candidates = measure_layer_rate_candidates(
            lib=lib,
            d_lut_f2=d_lut_f2,
            h64=h64,
            load_dequant_gpu=load_dequant_gpu,
            layer_prefix=layer_prefix,
            num_layers=num_layers,
            num_experts=num_experts,
            hidden=hidden,
            inter=inter,
            candidate_bits_x2=lut_fit_rates,
            beam=args.beam,
        )
        budget_plan = allocate_mixed_bit_budget_for_bpw(candidates, args.mixed_bpw)
        layer_bits_x2 = [alloc.bits_x2 for alloc in budget_plan.allocations]
        rate_hist: dict[str, int] = {}
        for alloc in budget_plan.allocations:
            rate_hist[alloc.rate] = rate_hist.get(alloc.rate, 0) + 1
        print(
            f"Solved mixed-bit plan '{profile_name}': average_bpw={budget_plan.average_bpw:.4f} "
            f"(target={args.mixed_bpw:.4f}), total_kl={budget_plan.total_kl:.6f}, dist={rate_hist}",
            flush=True,
        )

    assert budget_plan is not None and len(layer_bits_x2) == num_layers
    if theorems_active:
        try:
            validate_theorem_args(args, layer_bits_x2=layer_bits_x2)
        except ValueError as exc:
            ap.error(str(exc))

    # Optional Theorem #9: Build global 2048-entry tANS table on sample QTIP bytes if enabled
    tans_codec = None
    if args.entropy_pack == "tans":
        probe_tiles = []
        for e in [0, num_experts // 4, num_experts // 2, (3 * num_experts) // 4]:
            w_p = load_dequant_gpu(f"{layer_prefix}.0.mlp.experts.{e}.gate_proj")
            n_r, k_c = w_p.shape
            wh = (w_p.view(n_r, k_c // 64, 64) @ h64.T).view(n_r, k_c)
            wn = wh / wh.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            probe_tiles.append(wn.view(n_r // 16, 16, k_c // 16, 16).permute(0, 2, 1, 3).reshape(-1, 256))
        p_t = torch.cat(probe_tiles, dim=0).contiguous()
        p_bx2 = layer_bits_x2[0]
        ob_p = torch.empty((p_t.shape[0], qtip_tile_bytes(p_bx2)), device="cuda", dtype=torch.uint8)
        rc_p = lib.encode_qtip_weighted(p_bx2, p_t.data_ptr(), d_lut_f2.data_ptr(), 0, p_t.shape[0], ob_p.data_ptr(), 0, p_t.shape[0], min(args.beam, 16), 0)
        assert rc_p == 0
        torch.cuda.synchronize()
        tans_codec = qt.entropy_tans.build_tans_table(ob_p.cpu().numpy())

    layers_per_shard = 8
    n_qtip_shards = (num_layers + layers_per_shard - 1) // layers_per_shard
    total_shards = 1 + n_qtip_shards
    new_wm, total_size = {}, 0
    s1_name = f"model-00001-of-{total_shards:05d}.safetensors"

    if args.in_place_qtip and (args.out / s1_name).exists() and (args.out / "model.safetensors.index.json").exists():
        old_idx = json.loads((args.out / "model.safetensors.index.json").read_text())
        with safe_open(str(args.out / s1_name), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                new_wm[k] = s1_name
                total_size += t.numel() * t.element_size()
        print(f"Reusing existing non-routed shard {s1_name} ({len(new_wm)} tensors)", flush=True)
    else:
        if args.out.exists():
            shutil.rmtree(args.out)
        args.out.mkdir(parents=True, exist_ok=True)
        for item in args.src.iterdir():
            if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
                continue
            dst = args.out / item.name
            if item.is_dir():
                shutil.copytree(item, dst)
            else:
                shutil.copy2(item, dst)

        # Shard 1: ALL non-routed weights copied untouched (native BF16/MXFP8 dense, attention,
        # GDN, mHC, PLE, shared expert, router, embeddings, lm_head, MTP) + qtip.hyb2048_lut.
        shard_to_keys = {}
        for k, sname in src_wm.items():
            if not ROUTED_EXPERT_RE.match(k):
                shard_to_keys.setdefault(sname, []).append(k)
        non_routed = {"qtip.hyb2048_lut": torch.from_numpy(np.frombuffer(lut_bytes, dtype=np.uint8).copy())}
        for sname, keys in sorted(shard_to_keys.items()):
            with safe_open(str(args.src / sname), framework="pt", device="cpu") as sf:
                for k in keys:
                    non_routed[k] = sf.get_tensor(k)
        if bennett_lut_u16 is not None:
            non_routed["qtip.bennett_per_layer_lut"] = torch.from_numpy(bennett_lut_u16.copy()).view(torch.float16)
        if tans_codec is not None:
            non_routed["qtip.tans_table"] = torch.from_numpy(tans_codec.table_u32.copy())
        if theorems_active:
            gdn_qkv_dims: tuple[int, int, int] | None = None
            if all(
                k in text_cfg
                for k in (
                    "linear_num_key_heads",
                    "linear_key_head_dim",
                    "linear_num_value_heads",
                    "linear_value_head_dim",
                )
            ):
                k_d = int(text_cfg["linear_num_key_heads"]) * int(text_cfg["linear_key_head_dim"])
                v_d = int(text_cfg["linear_num_value_heads"]) * int(text_cfg["linear_value_head_dim"])
                gdn_qkv_dims = (k_d, k_d, v_d)
            s1_cfg = qt.shard1_pipeline.Shard1TheoremConfig(
                bregman_softmax=args.bregman_softmax,
                gl_whitening=args.gl_whitening,
                gdn_nullspace_comp=args.gdn_nullspace_comp,
                spike_peel_rank=args.spike_peel_rank,
                kronecker_peel=args.kronecker_peel,
                procrustes_realign=args.procrustes_realign,
                lattice=args.lattice,
                calib_loss=args.calib_loss,
                gdn_qkv_dims=gdn_qkv_dims,
            )
            if s1_cfg.any_enabled():
                s1_calib_x: dict[str, np.ndarray] = {}
                if args.calib_dir is not None:
                    for l_idx in range(num_layers):
                        c_path = args.calib_dir / f"layer-{l_idx:02d}.bf16"
                        if not c_path.is_file():
                            continue
                        raw_c = np.fromfile(c_path, dtype=np.uint16)
                        x_c = torch.from_numpy(raw_c.reshape(-1, hidden)).view(torch.bfloat16).to(torch.float32).numpy()
                        lp_s = f"{layer_prefix}.{l_idx}"
                        s1_calib_x[f"{lp_s}.mlp.gate.weight"] = x_c
                        s1_calib_x[f"{lp_s}.linear_attn"] = x_c
                        if l_idx == num_layers - 1:
                            s1_calib_x["lm_head.weight"] = x_c
                non_routed, s1_stats = qt.shard1_pipeline.process_shard1_torch(
                    non_routed, s1_cfg, calib_activations=s1_calib_x
                )
                print(f"Shard 1 theorem pipeline applied: {s1_stats}", flush=True)
        save_file(non_routed, str(args.out / s1_name))
        for k, t in non_routed.items():
            new_wm[k] = s1_name
            total_size += t.numel() * t.element_size()
        del non_routed

    (args.out / "width_profile.json").write_text(budget_plan.to_width_profile_json(profile_name) + "\n")

    unique_bits_x2 = sorted(set(layer_bits_x2))
    is_mixed = len(unique_bits_x2) > 1 or args.mixed_bpw is not None or args.width_profile is not None
    qcfg: dict[str, Any] = {
        "quant_method": "qtip",
        "bits": round(budget_plan.average_bpw, 4) if is_mixed else bits_x2_to_bpw(unique_bits_x2[0]),
        "mixed_bit": is_mixed,
        "average_bpw": round(budget_plan.average_bpw, 4),
        "bits_x2_per_layer": list(layer_bits_x2),
        "width_profile": "width_profile.json",
        "hadamard_size": 64,
        "lut_mode": args.per_layer_lut if theorems_active else "hyb2048",
        "ldlq": args.calib_dir is not None,
        "ldlq_damp": args.damp if args.calib_dir is not None else 0.0,
        "non_routed_dtype": "bfloat16",
    }
    if len(unique_bits_x2) == 1:
        qcfg["bits_x2"] = unique_bits_x2[0]
    if theorems_active:
        qcfg["active_theorems"] = {
            "fisher_kfac": args.fisher_kfac,
            "spike_peel_rank": args.spike_peel_rank,
            "ortho_gauge": args.ortho_gauge,
            "water_filling": args.water_filling,
            "water_filling_per_expert": args.water_filling_per_expert,
            "gdn_nullspace_comp": args.gdn_nullspace_comp,
            "ruiz_equilibrate": args.ruiz_equilibrate,
            "bregman_softmax": args.bregman_softmax,
            "calib_sampling": args.calib_sampling,
            "cov_shrinkage": args.cov_shrinkage,
            "entropy_pack": args.entropy_pack,
            "shared_centroid_moe": args.shared_centroid_moe,
            "lattice": args.lattice,
            "per_layer_lut": args.per_layer_lut,
            "sigma_delta_order": args.sigma_delta_order,
            "gl_whitening": args.gl_whitening,
            "channel_perm_block16": args.channel_perm_block16,
            "swiglu_balance": args.swiglu_balance,
            "procrustes_realign": args.procrustes_realign,
            "kronecker_peel": args.kronecker_peel,
            "admm_iters": args.admm_iters,
            "polish_2opt": args.polish_2opt,
            "cross_layer_decorrelate": args.cross_layer_decorrelate,
            "calib_loss": args.calib_loss,
        }
    cfg["quantization_config"] = qcfg
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    n_blks_i, k_blks_h = inter // 16, hidden // 16
    h_blks_32, g_down = hidden // 32, inter // 16
    chunk_e = 32
    running_decorr_err: np.ndarray | None = None
    decorr_probe_x = np.random.default_rng(2026).normal(scale=1.0 / math.sqrt(float(hidden)), size=(4, hidden))

    def _encode_tiles_with_theorems(
        w_had: "torch.Tensor",
        w_norm: "torch.Tensor",
        bx2: int,
        h_mat_f32: "torch.Tensor | None",
        l_tilde: "torch.Tensor | None",
        d_vec: "torch.Tensor | None",
        n_rows_per_item: int,
        bennett_cb: Any | None,
        g_out_vec: np.ndarray | None,
        seed_offset: int,
    ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Theorem-aware QTIP/Bennett encoder supporting LDLQ, Sigma-Delta, ADMM, 2-opt, K-FAC, and dither."""
        b_items = w_had.shape[0] // n_rows_per_item
        k_cols = w_had.shape[1]
        n_cb = w_had.shape[0] // 16
        k_blks = k_cols // 16
        tb = qtip_tile_bytes(bx2)

        def _enc_single_block_tiles(
            tiles_2d: "torch.Tensor", col_w: "torch.Tensor | None", tiles_per_grp: int | None = None
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            n_t = tiles_2d.shape[0]
            if bennett_cb is not None:
                packed_np, dec_np = qt.bennett_codebook.pack_bennett_tiles(tiles_2d.cpu().numpy(), bennett_cb)
                return torch.from_numpy(packed_np).to(tiles_2d.device), torch.from_numpy(dec_np).to(tiles_2d.device)
            ob_t = torch.empty((n_t, tb), dtype=torch.uint8, device="cuda")
            od_t = torch.empty((n_t, 256), dtype=torch.float32, device="cuda")
            cw_ptr = col_w.contiguous().data_ptr() if col_w is not None else 0
            tpg = (tiles_per_grp if tiles_per_grp is not None else n_cb) if col_w is not None else n_t
            rc_t = lib.encode_qtip_weighted(bx2, tiles_2d.contiguous().data_ptr(), d_lut_f2.data_ptr(), cw_ptr, tpg, ob_t.data_ptr(), od_t.data_ptr(), n_t, args.beam, 0)
            assert rc_t == 0
            return ob_t, od_t

        w_target = w_norm.clone()
        if h_mat_f32 is not None:
            h_np = (h_mat_f32 if h_mat_f32.ndim == 2 else h_mat_f32.mean(dim=0)).to(torch.float64).cpu().numpy()
        else:
            h_np = np.eye(k_cols, dtype=np.float64)

        # Theorem #13: Spectral Sigma-Delta causal pre-shaping along K
        if args.sigma_delta_order > 0:
            a1, a2 = qt.sigma_delta.fit_spectral_sigma_delta_coeffs(h_np, order=args.sigma_delta_order)
            w_np = w_target.cpu().numpy().astype(np.float64)
            q_sd, _, _ = qt.sigma_delta.sigma_delta_quantize(w_np, bits=max(2, bx2 // 2), order=args.sigma_delta_order, h_in=h_np, coeffs=(a1, a2))
            # Blend shaped target into w_target so trellis/Bennett preserves H-spectral shaping
            w_target = torch.from_numpy((0.5 * w_np + 0.5 * q_sd).astype(np.float32)).to(w_target.device)

        # Theorem #21: Lattice 1-opt/2-opt target polishing under H
        if args.polish_2opt:
            pol = qt.lattice_polish.polish_lattice_matrix(
                w_target.cpu().numpy(), h_np, bits=max(2, bx2 // 2), ccd_sweeps=1, two_opt_top_k=8
            )
            w_target = torch.from_numpy((0.5 * w_target.cpu().numpy() + 0.5 * pol.w_quant).astype(np.float32)).to(w_target.device)

        # Theorem #22: Subtractive/candidate dither seed perturbation
        if args.cross_layer_decorrelate:
            u_dith = qt.dither_decorr.splitmix64_dither(tuple(w_target.shape), seed=2026 + seed_offset, step=0.05)
            w_target = w_target + torch.from_numpy(u_dith.astype(np.float32)).to(w_target.device)

        def _run_encode_pass(tgt_mat: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            if l_tilde is not None and d_vec is not None:
                w_hat_out = torch.empty_like(tgt_mat)
                e_buf = torch.empty_like(tgt_mat)
                q_all_out = torch.empty((n_cb, k_blks, tb), dtype=torch.uint8, device="cuda")
                for cb in range(k_blks - 1, -1, -1):
                    c0, c1 = cb * 16, (cb + 1) * 16
                    if l_tilde.ndim == 2:
                        comp = e_buf[:, c1:] @ l_tilde[c1:, c0:c1] if cb < k_blks - 1 else 0
                        d_blk = d_vec[c0:c1]
                        tpg_blk = n_cb
                    else:
                        # Per-expert batched LDL: l_tilde [b_items, K, K], d_vec [b_items, K]
                        e_view = e_buf.view(b_items, n_rows_per_item, k_cols)
                        comp = torch.bmm(e_view[:, :, c1:], l_tilde[:, c1:, c0:c1]).reshape(w_had.shape[0], 16) if cb < k_blks - 1 else 0
                        d_blk = d_vec[:, c0:c1]
                        tpg_blk = n_rows_per_item // 16
                    blk_tgt = tgt_mat[:, c0:c1] - comp
                    ob_b, od_b = _enc_single_block_tiles(blk_tgt.contiguous().view(n_cb, 256), d_blk, tiles_per_grp=tpg_blk)
                    q_all_out[:, cb, :] = ob_b
                    q_blk = od_b.view(w_had.shape[0], 16)
                    w_hat_out[:, c0:c1] = q_blk
                    e_buf[:, c0:c1] = q_blk - tgt_mat[:, c0:c1]
                # [n_cb, k_blks, tb] -> [b_items, n_rows_per_item//16, k_blks, tb]
                return q_all_out, w_hat_out
            tiles_2d = tgt_mat.view(n_cb, 16, k_blks, 16).permute(0, 2, 1, 3).contiguous().view(-1, 256)
            ob_f, od_f = _enc_single_block_tiles(tiles_2d, None)
            w_hat_out = od_f.view(n_cb, k_blks, 16, 16).permute(0, 2, 1, 3).reshape(w_had.shape[0], k_cols)
            q_all_out = ob_f.view(n_cb, k_blks, tb)
            return q_all_out, w_hat_out

        q_best, w_hat_best = _run_encode_pass(w_target)

        # Theorem #20: ADMM proximal outer loop using the exact QTIP/Bennett encoder as Pi_Q
        if args.admm_iters > 0:
            w_orig_np = w_target.cpu().numpy().astype(np.float64)
            diag_m = max(float(np.mean(np.diag(h_np))), 1e-8)
            rho = 0.5 * diag_m
            l_chol = np.linalg.cholesky(h_np + rho * np.eye(k_cols, dtype=np.float64))
            wh_rhs = w_orig_np @ h_np
            q_cur = w_hat_best.cpu().numpy().astype(np.float64)
            u_cur = np.zeros_like(q_cur)
            best_hmse = qt.admm_quant.h_weighted_mse(w_orig_np, q_cur, h_np)
            for _ in range(args.admm_iters):
                rhs = wh_rhs + rho * (q_cur - u_cur)
                z_next = np.linalg.solve(l_chol.T, np.linalg.solve(l_chol, rhs.T)).T
                z_plus_u = torch.from_numpy((z_next + u_cur).astype(np.float32)).to(w_target.device)
                q_cand_bytes, w_hat_cand = _run_encode_pass(z_plus_u)
                q_cand = w_hat_cand.cpu().numpy().astype(np.float64)
                u_cur = u_cur + z_next - q_cand
                q_cur = q_cand
                hmse = qt.admm_quant.h_weighted_mse(w_orig_np, q_cand, h_np)
                if hmse < best_hmse:
                    best_hmse = hmse
                    q_best = q_cand_bytes
                    w_hat_best = w_hat_cand

        # Compute optimal row scales (H-weighted and optional K-FAC G_out weighted)
        if h_mat_f32 is not None:
            if h_mat_f32.ndim == 2:
                wh_h = w_hat_best @ h_mat_f32
            else:
                wh_h = torch.bmm(w_hat_best.view(b_items, n_rows_per_item, k_cols), h_mat_f32).reshape_as(w_hat_best)
            num_r = torch.sum(w_had * wh_h, dim=1)
            den_r = torch.sum(w_hat_best * wh_h, dim=1).clamp_min(1e-12)
        else:
            num_r = torch.sum(w_had * w_hat_best, dim=1)
            den_r = torch.sum(w_hat_best * w_hat_best, dim=1).clamp_min(1e-12)
        rs_f32 = num_r / den_r
        if g_out_vec is not None and g_out_vec.shape[0] == n_rows_per_item:
            # Blend per-row optimal scale with K-FAC global G_out scale regularization
            g_t = torch.from_numpy(g_out_vec.astype(np.float32)).to(rs_f32.device).repeat(b_items)
            s_glob = qt.kfac_fisher.kfac_optimal_tensor_scale(
                w_had.cpu().numpy(), w_hat_best.cpu().numpy(), h_np, g_t.cpu().numpy()
            )
            rs_f32 = 0.95 * rs_f32 + 0.05 * float(s_glob)
        return q_best, w_hat_best, rs_f32.to(torch.float16)

    for s_idx in range(n_qtip_shards):
        l_start = s_idx * layers_per_shard
        l_end = min(l_start + layers_per_shard, num_layers)
        s_name = f"model-{s_idx + 2:05d}-of-{total_shards:05d}.safetensors"
        tensors = {}
        for l_idx in range(l_start, l_end):
            lt0 = time.perf_counter()
            lp = f"{layer_prefix}.{l_idx}"
            l_bits_x2 = layer_bits_x2[l_idx]
            tile_bytes = qtip_tile_bytes(l_bits_x2)
            l_cb = layer_cbs[l_idx] if layer_cbs else None
            g_out_l = gout_by_layer.get(l_idx) if theorems_active else None

            h13_f32 = l_tilde13 = d13 = x_had = router_w = None
            if args.calib_dir is not None:
                raw = np.fromfile(args.calib_dir / f"layer-{l_idx:02d}.bf16", dtype=np.uint16)
                x_in = torch.from_numpy(raw.reshape(-1, hidden)).view(torch.bfloat16).to(device="cuda", dtype=torch.float32)
                if theorems_active and args.calib_sampling == "leverage" and x_in.shape[0] > 256:
                    x_sub, _, _ = qt.leverage_oas.leverage_subsample(x_in.cpu().numpy(), num_samples=max(256, x_in.shape[0] // 2))
                    x_in_h = torch.from_numpy(x_sub.astype(np.float32)).cuda()
                else:
                    x_in_h = x_in
                x_had = (x_in_h.view(-1, hidden // 64, 64) @ h64).view(-1, hidden)
                if theorems_active and args.cov_shrinkage == "oas":
                    h_oas, _ = qt.leverage_oas.oas_shrinkage_covariance(x_had.cpu().numpy())
                    h_damp = torch.from_numpy(h_oas).to(device="cuda", dtype=torch.float64)
                else:
                    h_raw = (x_had.T @ x_had).to(torch.float64) / x_had.shape[0]
                    diag_mean = torch.diagonal(h_raw).mean().clamp_min(1e-8)
                    h_damp = h_raw + (args.damp * diag_mean) * torch.eye(hidden, dtype=torch.float64, device="cuda")
                l_tilde13, d13 = cholesky_block16_ldl(h_damp)
                h13_f32 = h_damp.to(torch.float32)
                router_w = get_shard(src_wm[f"{lp}.mlp.gate.weight"]).get_tensor(f"{lp}.mlp.gate.weight").to(torch.float32)
                probs = torch.softmax(x_in @ router_w.T, dim=-1)
                top_idx = torch.topk(probs, k=top_k, dim=-1).indices

            # Optional Theorem #10: Shared-Centroid MoE pre-pass across all E experts
            # When paired with #6/#15/#16, compute a layer-uniform gauge from the mean BEFORE
            # centroid computation and apply it uniformly to BOTH centroid and all experts!
            w13_centroid_gpu = None
            w2_centroid_gpu = None
            layer_d_swiglu: np.ndarray | None = None
            layer_d_ruiz_c: np.ndarray | None = None
            layer_perm: np.ndarray | None = None
            if theorems_active and args.shared_centroid_moe:
                w13_sum = torch.zeros((2, inter, hidden), dtype=torch.float64, device="cuda")
                w2_sum = torch.zeros((hidden, inter), dtype=torch.float64, device="cuda")
                for e in range(num_experts):
                    w13_sum[0] += load_dequant_gpu(f"{lp}.mlp.experts.{e}.gate_proj").to(torch.float64)
                    w13_sum[1] += load_dequant_gpu(f"{lp}.mlp.experts.{e}.up_proj").to(torch.float64)
                    w2_sum += load_dequant_gpu(f"{lp}.mlp.experts.{e}.down_proj").to(torch.float64)
                wg_mean = (w13_sum[0] / float(num_experts)).cpu().numpy()
                wu_mean = (w13_sum[1] / float(num_experts)).cpu().numpy()
                wd_mean = (w2_sum / float(num_experts)).cpu().numpy()
                if args.swiglu_balance:
                    wu_mean, wd_mean, layer_d_swiglu = qt.swiglu_balance.apply_swiglu_balance(wu_mean, wd_mean)
                if args.ruiz_equilibrate:
                    ruiz_m = qt.ruiz_equilibration.ruiz_equilibrate(wd_mean)
                    layer_d_ruiz_c = ruiz_m.d_c
                    wu_mean, wd_mean = qt.ruiz_equilibration.fold_ruiz_into_pair(wu_mean, wd_mean, layer_d_ruiz_c)
                if args.channel_perm_block16:
                    layer_perm = qt.channel_perm.compute_block16_rms_permutation(wd_mean, block_size=16)
                    wg_mean = wg_mean[layer_perm, :]
                    wu_mean, wd_mean = qt.channel_perm.apply_channel_permutation_pair(wu_mean, wd_mean, layer_perm)

                w13_c_bf16 = torch.stack(
                    [torch.from_numpy(np.ascontiguousarray(wg_mean)).to(torch.bfloat16), torch.from_numpy(np.ascontiguousarray(wu_mean)).to(torch.bfloat16)], dim=0
                ).cuda().contiguous()
                w2_c_bf16 = torch.from_numpy(np.ascontiguousarray(wd_mean)).to(torch.bfloat16).cuda().contiguous()
                w13_centroid_gpu = w13_c_bf16.to(torch.float32)
                w2_centroid_gpu = w2_c_bf16.to(torch.float32)
                tensors[f"{lp}.mlp.experts.qtip_w13_centroid"] = w13_c_bf16.view(2 * inter, hidden).cpu().contiguous()
                tensors[f"{lp}.mlp.experts.qtip_w2_centroid"] = w2_c_bf16.cpu().contiguous()

            # Optional Theorem #4: Per-expert reverse water-filling rates
            expert_bits_arr = None
            if theorems_active and args.water_filling_per_expert:
                exp_sens = []
                exp_wcnt = []
                for e in range(num_experts):
                    wg_e = load_dequant_gpu(f"{lp}.mlp.experts.{e}.gate_proj")
                    s_e = float(wg_e.pow(2).mean().item())
                    if x_had is not None:
                        freq_e = float((top_idx == e).any(dim=-1).float().mean().item()) + 1.0 / float(num_experts)
                        s_e *= freq_e
                    if g_out_l is not None:
                        s_e *= max(float(np.mean(g_out_l)), 1e-6)
                    exp_sens.append(max(s_e, 1e-12))
                    exp_wcnt.append(3 * hidden * inter)
                wf_e = qt.reverse_water_filling.solve_reverse_water_filling(
                    exp_sens, exp_wcnt, bits_x2_to_bpw(l_bits_x2), candidate_bits_x2=SUPPORTED_BITS_X2
                )
                expert_bits_arr = wf_e.bits_x2

            # Optional Theorem #22: Choose layer dither seed opposing running error vector
            layer_seed_off = l_idx * 7
            if theorems_active and args.cross_layer_decorrelate and running_decorr_err is not None:
                w_probe = load_dequant_gpu(f"{lp}.mlp.experts.0.down_proj").cpu().numpy().astype(np.float64)
                best_dot = float("inf")
                for cand_s in range(4):
                    u_cand = qt.dither_decorr.splitmix64_dither(w_probe.shape, seed=2026 + l_idx * 7 + cand_s, step=0.05)
                    dy_c = (u_cand @ decorr_probe_x[:, : w_probe.shape[1]].T).reshape(-1)
                    d_val = abs(float(np.dot(dy_c[: running_decorr_err.shape[0]], running_decorr_err[: dy_c.shape[0]])))
                    if d_val < best_dot:
                        best_dot = d_val
                        layer_seed_off = l_idx * 7 + cand_s

            w13_q_list, w13_rs_list, w2_q_list, w2_rs_list = [], [], [], []
            w13_per_exp_q: list[np.ndarray] = []
            w2_per_exp_q: list[np.ndarray] = []
            layer_err_accum = np.zeros(hidden * 4, dtype=np.float64) if (theorems_active and args.cross_layer_decorrelate) else None
            for e0 in range(0, num_experts, chunk_e):
                e1 = min(e0 + chunk_e, num_experts)
                b_sz = e1 - e0
                wg = torch.stack([load_dequant_gpu(f"{lp}.mlp.experts.{e}.gate_proj") for e in range(e0, e1)], dim=0)
                wu = torch.stack([load_dequant_gpu(f"{lp}.mlp.experts.{e}.up_proj") for e in range(e0, e1)], dim=0)
                wd = torch.stack([load_dequant_gpu(f"{lp}.mlp.experts.{e}.down_proj") for e in range(e0, e1)], dim=0)

                if theorems_active and (args.swiglu_balance or args.ruiz_equilibrate or args.channel_perm_block16):
                    for bi in range(b_sz):
                        wu_np = wu[bi].cpu().numpy()
                        wg_np = wg[bi].cpu().numpy()
                        wd_np = wd[bi].cpu().numpy()
                        if w13_centroid_gpu is not None:
                            # Apply the exact layer-uniform gauge so W_bar + Delta_e == T_layer(W_e)
                            if layer_d_swiglu is not None:
                                wu_np, wd_np, _ = qt.swiglu_balance.apply_swiglu_balance(wu_np, wd_np, d_gauge=layer_d_swiglu)
                            if layer_d_ruiz_c is not None:
                                wu_np, wd_np = qt.ruiz_equilibration.fold_ruiz_into_pair(wu_np, wd_np, layer_d_ruiz_c)
                            if layer_perm is not None:
                                wg_np = wg_np[layer_perm, :]
                                wu_np, wd_np = qt.channel_perm.apply_channel_permutation_pair(wu_np, wd_np, layer_perm)
                        else:
                            if args.swiglu_balance:
                                wu_np, wd_np, _ = qt.swiglu_balance.apply_swiglu_balance(wu_np, wd_np)
                            if args.ruiz_equilibrate:
                                ruiz_res = qt.ruiz_equilibration.ruiz_equilibrate(wd_np)
                                wu_np, wd_np = qt.ruiz_equilibration.fold_ruiz_into_pair(wu_np, wd_np, ruiz_res.d_c)
                            if args.channel_perm_block16:
                                perm = qt.channel_perm.compute_block16_rms_permutation(wd_np, block_size=16)
                                wg_np = wg_np[perm, :]
                                wu_np, wd_np = qt.channel_perm.apply_channel_permutation_pair(wu_np, wd_np, perm)
                        wg[bi] = torch.from_numpy(wg_np.astype(np.float32)).cuda()
                        wu[bi] = torch.from_numpy(wu_np.astype(np.float32)).cuda()
                        wd[bi] = torch.from_numpy(wd_np.astype(np.float32)).cuda()

                if w13_centroid_gpu is not None:
                    wg = wg - w13_centroid_gpu[0].unsqueeze(0)
                    wu = wu - w13_centroid_gpu[1].unsqueeze(0)
                if w2_centroid_gpu is not None:
                    wd = wd - w2_centroid_gpu.unsqueeze(0)

                w13 = torch.stack([wg, wu], dim=1)
                w13_had = (w13.view(b_sz, 2, inter, hidden // 64, 64) @ h64).view(b_sz * 2 * inter, hidden)
                rs0 = w13_had.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
                w13_norm = w13_had / rs0

                if expert_bits_arr is not None:
                    # Variable-rate per-expert encoding (#4), preserving Block-16 LDLQ when --calib-dir is set
                    w13_rec_list = []
                    for bi in range(b_sz):
                        e_bx2 = int(expert_bits_arr[e0 + bi])
                        e_tb = qtip_tile_bytes(e_bx2)
                        e_norm = w13_norm[bi * 2 * inter : (bi + 1) * 2 * inter]
                        e_had = w13_had[bi * 2 * inter : (bi + 1) * 2 * inter]
                        q_all_e, w_hat_e, rs_e = _encode_tiles_with_theorems(
                            e_had, e_norm, e_bx2, h13_f32, l_tilde13, d13, 2 * inter, None, None, layer_seed_off
                        )
                        q13_e = q_all_e.view(1, 2, n_blks_i, k_blks_h, e_tb).permute(0, 2, 3, 1, 4).contiguous().cpu().numpy()
                        w13_per_exp_q.append(q13_e)
                        rs_2e = rs_e.view(1, 2, n_blks_i, 16)
                        w13_rs_list.append(torch.cat([rs_2e[:, 0], rs_2e[:, 1]], dim=2).contiguous().cpu())
                        w13_rec_list.append((w_hat_e * rs_e.to(torch.float32).unsqueeze(1)).view(2, inter, hidden))
                    w13_rec_had = torch.stack(w13_rec_list, dim=0)
                    del wg, wu, w13
                elif theorems_active:
                    q_all_13, w_hat_n, rs_f16 = _encode_tiles_with_theorems(
                        w13_had, w13_norm, l_bits_x2, h13_f32, l_tilde13, d13, 2 * inter, l_cb, None, layer_seed_off
                    )
                    q13 = q_all_13.view(b_sz, 2, n_blks_i, k_blks_h, tile_bytes).permute(0, 2, 3, 1, 4).contiguous().cpu()
                    rs_2 = rs_f16.view(b_sz, 2, n_blks_i, 16)
                    w13_q_list.append(q13)
                    w13_rs_list.append(torch.cat([rs_2[:, 0], rs_2[:, 1]], dim=2).contiguous().cpu())
                    w13_rec_had = (w_hat_n * rs_f16.to(torch.float32).unsqueeze(1)).view(b_sz, 2, inter, hidden)
                    del wg, wu, w13
                elif l_tilde13 is not None:
                    r_tot = w13_had.shape[0]
                    n_cb = r_tot // 16
                    w_hat_n = torch.empty_like(w13_norm)
                    e_n = torch.empty_like(w13_norm)
                    q_all = torch.empty((n_cb, k_blks_h, tile_bytes), dtype=torch.uint8, device="cuda")
                    ob = torch.empty((n_cb, tile_bytes), dtype=torch.uint8, device="cuda")
                    od = torch.empty((n_cb, 256), dtype=torch.float32, device="cuda")
                    for cb in range(k_blks_h - 1, -1, -1):
                        c0, c1 = cb * 16, (cb + 1) * 16
                        tgt = w13_norm[:, c0:c1] - (e_n[:, c1:] @ l_tilde13[c1:, c0:c1] if cb < k_blks_h - 1 else 0)
                        rc = lib.encode_qtip_weighted(l_bits_x2, tgt.contiguous().view(n_cb, 256).data_ptr(), d_lut_f2.data_ptr(), d13[c0:c1].contiguous().data_ptr(), n_cb, ob.data_ptr(), od.data_ptr(), n_cb, args.beam, 0)
                        assert rc == 0
                        q_all[:, cb, :] = ob
                        q_blk = od.view(r_tot, 16)
                        w_hat_n[:, c0:c1] = q_blk
                        e_n[:, c0:c1] = q_blk - w13_norm[:, c0:c1]
                    wh_h = w_hat_n @ h13_f32
                    rs_f16 = (torch.sum(w13_had * wh_h, dim=1) / torch.sum(w_hat_n * wh_h, dim=1).clamp_min(1e-12)).to(torch.float16)
                    q13 = q_all.view(b_sz, 2, n_blks_i, k_blks_h, tile_bytes).permute(0, 2, 3, 1, 4).contiguous().cpu()
                    rs_2 = rs_f16.view(b_sz, 2, n_blks_i, 16)
                    w13_q_list.append(q13)
                    w13_rs_list.append(torch.cat([rs_2[:, 0], rs_2[:, 1]], dim=2).contiguous().cpu())
                    w13_rec_had = (w_hat_n * rs_f16.to(torch.float32).unsqueeze(1)).view(b_sz, 2, inter, hidden)
                    del wg, wu, w13
                else:
                    tiles = w13_norm.view(b_sz, 2, n_blks_i, 16, k_blks_h, 16).permute(0, 1, 2, 4, 3, 5).contiguous().view(-1, 256)
                    n_t = tiles.shape[0]
                    ob = torch.empty((n_t, tile_bytes), dtype=torch.uint8, device="cuda")
                    od = torch.empty((n_t, 256), dtype=torch.float32, device="cuda")
                    rc = lib.encode_qtip_weighted(l_bits_x2, tiles.data_ptr(), d_lut_f2.data_ptr(), 0, n_t, ob.data_ptr(), od.data_ptr(), n_t, args.beam, 0)
                    assert rc == 0
                    w_hat_n = od.view(b_sz, 2, n_blks_i, k_blks_h, 16, 16).permute(0, 1, 2, 4, 3, 5).reshape(b_sz * 2 * inter, hidden)
                    rs_f16 = (torch.sum(w13_had * w_hat_n, dim=1) / torch.sum(w_hat_n * w_hat_n, dim=1).clamp_min(1e-12)).to(torch.float16)
                    q13 = ob.view(b_sz, 2, n_blks_i, k_blks_h, tile_bytes).permute(0, 2, 3, 1, 4).contiguous().cpu()
                    rs_2 = rs_f16.view(b_sz, 2, n_blks_i, 16)
                    w13_q_list.append(q13)
                    w13_rs_list.append(torch.cat([rs_2[:, 0], rs_2[:, 1]], dim=2).contiguous().cpu())
                    w13_rec_had = (w_hat_n * rs_f16.to(torch.float32).unsqueeze(1)).view(b_sz, 2, inter, hidden)
                    del wg, wu, w13

                w2_had = (wd.view(b_sz, hidden, inter // 64, 64) @ h64).view(b_sz, hidden, inter)
                rs2_0 = w2_had.pow(2).mean(dim=2, keepdim=True).sqrt().clamp_min(1e-8)
                w2_norm = w2_had / rs2_0

                h2_all = lt2 = d2 = h2_f32 = None
                if l_tilde13 is not None and x_had is not None:
                    # Per-expert Hadamard-space Hessian H2_e from quantized W13_hat + SiLU
                    h2_list = []
                    h2_sum = torch.zeros((inter, inter), dtype=torch.float64, device="cuda")
                    h2_cnt = 0
                    min_sel = 1 if (theorems_active and args.cov_shrinkage == "oas") else 16
                    for bi in range(b_sz):
                        e_id = e0 + bi
                        mask = (top_idx == e_id).any(dim=-1)
                        n_sel = int(mask.sum().item())
                        if n_sel >= min_sel:
                            xe_h = x_had[mask]
                            g_act = xe_h @ w13_rec_had[bi, 0].T
                            u_act = xe_h @ w13_rec_had[bi, 1].T
                            z_act = F.silu(g_act) * u_act
                            z_had = (z_act.view(n_sel, inter // 64, 64) @ h64).view(n_sel, inter)
                            he = (z_had.T @ z_had).to(torch.float64) / n_sel
                            h2_list.append((he, n_sel))
                            h2_sum += he
                            h2_cnt += 1
                        else:
                            h2_list.append((None, 0))
                    h2_mean = (h2_sum / max(h2_cnt, 1)) if h2_cnt > 0 else torch.eye(inter, dtype=torch.float64, device="cuda")
                    eye_i = torch.eye(inter, dtype=torch.float64, device="cuda")
                    h2_batch = []
                    for he, n_sel in h2_list:
                        if theorems_active and args.cov_shrinkage == "oas":
                            h_np, _ = qt.leverage_oas.regularize_hessian_oas(
                                None if he is None else he.cpu().numpy(),
                                n_sel,
                                h2_mean.cpu().numpy(),
                            )
                            h2_batch.append(torch.from_numpy(h_np).to(device="cuda", dtype=torch.float64))
                        else:
                            if he is not None:
                                alpha = min(1.0, n_sel / 256.0)
                                hm = alpha * he + (1.0 - alpha) * h2_mean
                            else:
                                hm = h2_mean
                            dm = torch.diagonal(hm).mean().clamp_min(1e-8)
                            h2_batch.append(hm + (args.damp * dm) * eye_i)
                    h2_all = torch.stack(h2_batch, dim=0)
                    lt2, d2 = cholesky_block16_ldl(h2_all)
                    h2_f32 = h2_all.to(torch.float32)

                if expert_bits_arr is not None:
                    for bi in range(b_sz):
                        e_bx2 = int(expert_bits_arr[e0 + bi])
                        e_tb = qtip_tile_bytes(e_bx2)
                        h2_b = h2_f32[bi] if h2_f32 is not None else None
                        lt2_b = lt2[bi] if lt2 is not None else None
                        d2_b = d2[bi] if d2 is not None else None
                        q_all_2e, w2_hat_e, rs2_e = _encode_tiles_with_theorems(
                            w2_had[bi], w2_norm[bi], e_bx2, h2_b, lt2_b, d2_b, hidden, None, g_out_l, layer_seed_off
                        )
                        q2_e = q_all_2e.view(1, h_blks_32, 2, g_down, e_tb).permute(0, 1, 3, 2, 4).contiguous().cpu().numpy()
                        w2_per_exp_q.append(q2_e)
                        w2_rs_list.append(rs2_e.unsqueeze(0).contiguous().cpu())
                elif theorems_active:
                    q_all_2, w2_hat_n, rs2_f16 = _encode_tiles_with_theorems(
                        w2_had.view(b_sz * hidden, inter),
                        w2_norm.view(b_sz * hidden, inter),
                        l_bits_x2,
                        h2_f32,
                        lt2,
                        d2,
                        hidden,
                        l_cb,
                        g_out_l,
                        layer_seed_off,
                    )
                    q2 = q_all_2.view(b_sz, h_blks_32, 2, g_down, tile_bytes).permute(0, 1, 3, 2, 4).contiguous().cpu()
                    w2_q_list.append(q2)
                    w2_rs_list.append(rs2_f16.view(b_sz, hidden).contiguous().cpu())
                    if layer_err_accum is not None:
                        dw2 = (w2_hat_n.view(b_sz, hidden, inter) * rs2_f16.to(torch.float32).view(b_sz, hidden, 1) - w2_had)[0].cpu().numpy().astype(np.float64)
                        dy_l = (dw2 @ decorr_probe_x[:, :inter].T).reshape(-1)
                        layer_err_accum += dy_l[: layer_err_accum.shape[0]]
                elif l_tilde13 is not None and x_had is not None:
                    tiles_per_e = hidden // 16
                    n_cb2 = b_sz * tiles_per_e
                    w2_hat_n = torch.empty_like(w2_norm)
                    e2_n = torch.empty_like(w2_norm)
                    q2_all = torch.empty((b_sz, tiles_per_e, g_down, tile_bytes), dtype=torch.uint8, device="cuda")
                    ob2 = torch.empty((n_cb2, tile_bytes), dtype=torch.uint8, device="cuda")
                    od2 = torch.empty((n_cb2, 256), dtype=torch.float32, device="cuda")
                    for cb in range(g_down - 1, -1, -1):
                        c0, c1 = cb * 16, (cb + 1) * 16
                        tgt = w2_norm[:, :, c0:c1] - (torch.bmm(e2_n[:, :, c1:], lt2[:, c1:, c0:c1]) if cb < g_down - 1 else 0)
                        rc = lib.encode_qtip_weighted(l_bits_x2, tgt.contiguous().view(n_cb2, 256).data_ptr(), d_lut_f2.data_ptr(), d2[:, c0:c1].contiguous().data_ptr(), tiles_per_e, ob2.data_ptr(), od2.data_ptr(), n_cb2, args.beam, 0)
                        assert rc == 0
                        q2_all[:, :, cb, :] = ob2.view(b_sz, tiles_per_e, tile_bytes)
                        q_blk = od2.view(b_sz, hidden, 16)
                        w2_hat_n[:, :, c0:c1] = q_blk
                        e2_n[:, :, c0:c1] = q_blk - w2_norm[:, :, c0:c1]
                    w2_h = torch.bmm(w2_hat_n, h2_f32)
                    rs2_f16 = (torch.sum(w2_had * w2_h, dim=2) / torch.sum(w2_hat_n * w2_h, dim=2).clamp_min(1e-12)).to(torch.float16)
                    q2 = q2_all.view(b_sz, h_blks_32, 2, g_down, tile_bytes).permute(0, 1, 3, 2, 4).contiguous().cpu()
                    w2_q_list.append(q2)
                    w2_rs_list.append(rs2_f16.contiguous().cpu())
                else:
                    tiles2 = w2_norm.view(b_sz, h_blks_32, 2, 16, g_down, 16).permute(0, 1, 2, 4, 3, 5).contiguous().view(-1, 256)
                    n_t2 = tiles2.shape[0]
                    ob2 = torch.empty((n_t2, tile_bytes), dtype=torch.uint8, device="cuda")
                    od2 = torch.empty((n_t2, 256), dtype=torch.float32, device="cuda")
                    rc = lib.encode_qtip_weighted(l_bits_x2, tiles2.data_ptr(), d_lut_f2.data_ptr(), 0, n_t2, ob2.data_ptr(), od2.data_ptr(), n_t2, args.beam, 0)
                    assert rc == 0
                    w2_hat_n = od2.view(b_sz, h_blks_32, 2, g_down, 16, 16).permute(0, 1, 2, 4, 3, 5).reshape(b_sz, hidden, inter)
                    rs2_f16 = (torch.sum(w2_had * w2_hat_n, dim=2) / torch.sum(w2_hat_n * w2_hat_n, dim=2).clamp_min(1e-12)).to(torch.float16)
                    q2 = ob2.view(b_sz, h_blks_32, 2, g_down, tile_bytes).permute(0, 1, 3, 2, 4).contiguous().cpu()
                    w2_q_list.append(q2)
                    w2_rs_list.append(rs2_f16.contiguous().cpu())
                del wd, w13_rec_had

            if layer_err_accum is not None:
                running_decorr_err = layer_err_accum.copy() if running_decorr_err is None else (running_decorr_err + layer_err_accum)

            torch.cuda.synchronize()
            if expert_bits_arr is not None:
                wf_tensors = qt.reverse_water_filling.pack_per_expert_qtip_tensors(
                    w13_per_exp_q, w2_per_exp_q, expert_bits_arr, lp
                )
                for k_wf, v_wf in wf_tensors.items():
                    tensors[k_wf] = torch.from_numpy(v_wf)
                tensors[f"{lp}.mlp.experts.qtip_w13_rs"] = torch.cat(w13_rs_list, dim=0).view(torch.uint8).reshape(-1)
                tensors[f"{lp}.mlp.experts.qtip_w2_rs"] = torch.cat(w2_rs_list, dim=0).view(torch.uint8).reshape(-1)
            elif tans_codec is not None:
                w13_cat = torch.cat(w13_q_list, dim=0).reshape(-1).numpy()
                w2_cat = torch.cat(w2_q_list, dim=0).reshape(-1).numpy()
                tans_tensors = qt.entropy_tans.pack_tans_layer_tensors(
                    tans_codec, lp, w13_cat, w2_cat, num_experts, hidden, inter, l_bits_x2
                )
                for k_t, v_t in tans_tensors.items():
                    tensors[k_t] = torch.from_numpy(v_t)
                tensors[f"{lp}.mlp.experts.qtip_w13_rs"] = torch.cat(w13_rs_list, dim=0).view(torch.uint8).reshape(-1)
                tensors[f"{lp}.mlp.experts.qtip_w2_rs"] = torch.cat(w2_rs_list, dim=0).view(torch.uint8).reshape(-1)
            else:
                tensors[f"{lp}.mlp.experts.qtip_w13_q"] = torch.cat(w13_q_list, dim=0).reshape(-1)
                tensors[f"{lp}.mlp.experts.qtip_w13_rs"] = torch.cat(w13_rs_list, dim=0).view(torch.uint8).reshape(-1)
                tensors[f"{lp}.mlp.experts.qtip_w2_q"] = torch.cat(w2_q_list, dim=0).reshape(-1)
                tensors[f"{lp}.mlp.experts.qtip_w2_rs"] = torch.cat(w2_rs_list, dim=0).view(torch.uint8).reshape(-1)
            print(
                f"  L{l_idx:02d}/{num_layers - 1} ({bits_x2_to_rate_label(l_bits_x2)} / b{l_bits_x2}): "
                f"{time.perf_counter() - lt0:.1f}s",
                flush=True,
            )

        save_file(tensors, str(args.out / s_name))
        for k, t in tensors.items():
            new_wm[k] = s_name
            total_size += t.numel() * t.element_size()
        del tensors

    (args.out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_wm}, indent=2) + "\n"
    )
    print(f"Done in {(time.perf_counter() - t0) / 60.0:.2f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
