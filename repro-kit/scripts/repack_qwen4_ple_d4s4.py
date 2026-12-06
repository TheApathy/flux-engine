#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Repack Qwen4-35B-A3B's resident PLE n-gram table to D4S4 (~2.125 bpw) or NVFP4 (~4.5 bpw).

D4S4 format (``--mode d4s4``, ``format = qwen4-ple-d4s4-v1``)
------------------------------------------------------------
* Each PLE row of logical width ``W`` is zero-padded to ``Wp = ceil(W / 64) * 64``
  and split into 64-column groups.
* Optional block-64 Walsh-Hadamard rotation (``--hadamard 64``): every group is
  rotated by the orthonormal ``H_64 / 8`` before quantization. Because
  ``(H_64 / 8)^2 = I`` the decoder applies the same transform again.
* Every 4 consecutive (rotated) floats are replaced by one ``u8`` index into a
  fixed 256-entry codebook of D4 checkerboard-lattice points: all integer
  4-vectors whose coordinate sum is even, sorted by
  ``(norm_sq, c0, c1, c2, c3)``, first 256 kept (shells 0, 2, 4, 6, 8 complete
  plus the first 87 points of shell 10). Coordinates are small integers
  (``|c| <= 3``); the scale is carried entirely by the group scale.
* One ``F8_E4M3`` scale byte per 64-column group, multiplied by one ``F32``
  per-tensor global scale. Storage: ``8 bits / 4 cols + 8 bits / 64 cols =
  2.125 bpw``.

Decode (bit-exact contract shared with ``d4s4.rs`` and ``qwen4_ple_d4s4.cu``)::

    s = f32(e4m3(scale_byte)) * global_scale            # one f32 multiply (RNE)
    hadamard == 0 : x[j] = f32(cb[code[j / 4]][j % 4]) * s
    hadamard == 64: h = FWHT64_int(cb coords of the group)   # exact integers
                    x[j] = f32(h[j]) * (s * 0.125)           # 0.125 is exact
    bf16 = round_nearest_even(x)

The integer FWHT uses the standard butterfly ``(lo, hi) <- (lo + hi, lo - hi)``
with strides 1, 2, 4, ..., 32.

NVFP4 format (``--mode nvfp4``, ``format = qwen4-ple-nvfp4-v1``)
--------------------------------------------------------------
Group-16 E2M1 nibbles (low nibble = even column) + one ``F8_E4M3`` scale per
16 columns + an ``F32`` global scale (4.5 bpw). With ``--hadamard 64`` the
dequantized f32 group of 64 is passed through the float FWHT (same butterfly
order) and multiplied by 0.125.

Checkpoint Repack Layout
------------------------
When ``--output`` is a checkpoint directory (the default), unchanged
``.safetensors`` shards that contain zero quantized PLE tensors are symlinked
via ``os.symlink`` by default (``--symlink-unchanged-shards``, or copied when
``--copy-unchanged-shards`` is given), while shards containing PLE tensors are
stream-repacked with ``.{mode}_codes`` (U8), ``.{mode}_scales`` (F8_E4M3), and
``.{mode}_global_scale`` (F32 [1]) tensors alongside an updated
``model.safetensors.index.json`` and ``ple_d4s4_manifest.json``.

When ``--output`` ends with ``ple-d4s4`` (sidecar layout), one safetensors
shard per source PLE tensor (``ple-<mode>-NNNN.safetensors``) plus
``manifest.json`` is written inside ``ple-d4s4/``.

Projection for Qwen4-35B-A3B (19.1 GiB FP8 PLE table, row width 128):
D4S4 -> 19.1 * 2.125 / 8 = ~5.07 GiB resident (~3.76x vs FP8, ~7.53x vs BF16);
NVFP4 -> 19.1 * 4.5 / 8 = ~10.7 GiB.

The implementation is NumPy-only so it runs inside the serving container.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

for _blas_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_blas_env, "1")

import numpy as np

D4S4_FORMAT_TAG = "qwen4-ple-d4s4-v1"
NVFP4_FORMAT_TAG = "qwen4-ple-nvfp4-v1"
MANIFEST_DIR = "ple-d4s4"
MANIFEST_NAME = "manifest.json"
CHECKPOINT_MANIFEST_NAME = "ple_d4s4_manifest.json"

D4S4_GROUP = 64
NVFP4_GROUP = 16
HADAMARD_BLOCK = 64
CODEBOOK_ENTRIES = 256
# Shells 0, 2, 4, 6, 8 occupy indices 0..168 (sign-symmetric); shell 10 starts at 169.
D4_SHELL10_START = 169
LATTICE_DIM = 4
# Inverse-normalization factor of H_64: (H_64 / 8)^2 = I, and 1/8 is exact in f32.
HADAMARD_NORM = np.float32(0.125)
# E4M3 codes 1..126 are the positive finite values, monotonically increasing.
E4M3_MAX_CODE = 126
E4M3_MAX = 448.0
E2M1_MAX = 6.0
# Initial group scale guess: rms(group) * D4S4_RMS_FACTOR. 0.8 minimizes MSE for
# a unit-variance Gaussian group against the 256-point D4 codebook.
D4S4_RMS_FACTOR = 0.8
# The largest initial guess maps to this E4M3 value so that a +3-code search
# window still stays below E4M3_MAX (288 -> 320 -> 352 -> 384).
D4S4_GUESS_CEILING = 288.0
DEFAULT_SCALE_SEARCH = 1
# L2-cache-friendly vectors per nearest-neighbour matmul batch (2048 * 256 * 4 B = 2 MiB).
NN_BATCH_VECTORS = 2048
QWEN4_35B_FP8_PLE_GIB = 19.1
COPY_STREAM_BLOCK = 1 << 22

PLE_WEIGHT_RE = re.compile(
    r"^(?P<prefix>.*\.ple\.ple_embedding\.ngram_embedding)(?:\.shard_(?P<shard>\d+))?\.weight$"
)
LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(?P<layer>\d+)\.")
SHARED_EXPERT_RE = re.compile(r"(?:^|\.)shared_experts?(?:\.|$)")

DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}


# ─────────────────────────────────────────────────────────────────────────────
# Codebook, scalar formats, transforms
# ─────────────────────────────────────────────────────────────────────────────


def build_d4_codebook() -> np.ndarray:
    """Return the deterministic 256x4 int8 D4 checkerboard codebook."""
    points = [p for p in itertools.product(range(-3, 4), repeat=LATTICE_DIM) if sum(p) % 2 == 0]
    points.sort(key=lambda p: (sum(c * c for c in p), *p))
    codebook = np.array(points[:CODEBOOK_ENTRIES], dtype=np.int8)
    # Shells up to norm 10 need |c| <= 3; make sure the enumeration box was big enough.
    assert int((codebook.astype(np.int32) ** 2).sum(axis=1).max()) == 10
    return codebook


D4_CODEBOOK = build_d4_codebook()
D4_CODEBOOK_F32 = D4_CODEBOOK.astype(np.float32)
D4_CODEBOOK_HALF_NORM = np.float32(0.5) * (D4_CODEBOOK_F32**2).sum(axis=1)


def codebook_sha256() -> str:
    return hashlib.sha256(D4_CODEBOOK.tobytes()).hexdigest()


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            val = (mant / 8.0) * (2.0**-6)
        elif exp == 15 and mant == 7:
            val = math.nan
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[b] = sign * val
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()
_FP8_POS_VALS = FP8_E4M3_LUT[: E4M3_MAX_CODE + 1]
_FP8_MIDS = 0.5 * (_FP8_POS_VALS[:-1] + _FP8_POS_VALS[1:])

E2M1_BOUNDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def f32_to_e4m3(arr: np.ndarray) -> np.ndarray:
    """Round float32 to E4M3FN bytes (round-to-nearest-even, saturating at 448)."""
    arr = np.asarray(arr, dtype=np.float32)
    sign = np.signbit(arr).astype(np.uint8) << 7
    mag = np.abs(arr)
    idx = np.searchsorted(_FP8_MIDS, mag, side="left").astype(np.uint8)
    clamped = np.minimum(idx, E4M3_MAX_CODE - 1)
    is_tie = (idx < E4M3_MAX_CODE) & (mag == _FP8_MIDS[clamped])
    idx = idx + (is_tie & ((idx & 1) == 1)).astype(np.uint8)
    return sign | np.minimum(idx, E4M3_MAX_CODE).astype(np.uint8)


def f32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Round finite float32 values to bfloat16 bit patterns (round-to-nearest-even)."""
    bits = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounding = ((bits >> 16) & 1) + 0x7FFF
    return ((bits + rounding) >> 16).astype(np.uint16)


def fwht64(x: np.ndarray) -> np.ndarray:
    """Unnormalized Walsh-Hadamard transform over the last axis (length 64).

    Butterfly order is fixed (strides 1, 2, ..., 32; ``lo, hi = lo + hi, lo - hi``)
    so float inputs round identically in Python, Rust and CUDA.
    """
    if x.shape[-1] != HADAMARD_BLOCK:
        raise ValueError(f"fwht64 expects a trailing axis of 64, got {x.shape}")
    out = np.array(x, copy=True)
    lead = out.shape[:-1]
    h = 1
    while h < HADAMARD_BLOCK:
        view = out.reshape(*lead, HADAMARD_BLOCK // (2 * h), 2, h)
        lo = view[..., 0, :].copy()
        hi = view[..., 1, :].copy()
        view[..., 0, :] = lo + hi
        view[..., 1, :] = lo - hi
        h *= 2
    return out


def padded_width(width: int, group: int = D4S4_GROUP) -> int:
    return -(-width // group) * group


def _pad_columns(x: np.ndarray, width_padded: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.shape[1] == width_padded:
        return x
    out = np.zeros((x.shape[0], width_padded), dtype=np.float32)
    out[:, : x.shape[1]] = x
    return out


def _rotate_groups(x_padded: np.ndarray, hadamard: int) -> np.ndarray:
    """Return [rows * groups, 64] groups, rotated by H_64 / 8 when requested."""
    groups = x_padded.reshape(-1, HADAMARD_BLOCK)
    if hadamard == HADAMARD_BLOCK:
        return fwht64(groups) * HADAMARD_NORM
    return groups


# ─────────────────────────────────────────────────────────────────────────────
# D4S4 quantization
# ─────────────────────────────────────────────────────────────────────────────


def _nearest_codewords(vectors: np.ndarray) -> np.ndarray:
    """Nearest codebook index for each row of ``vectors`` [n, 4] (Euclidean)."""
    out = np.empty(vectors.shape[0], dtype=np.uint8)
    for start in range(0, vectors.shape[0], NN_BATCH_VECTORS):
        batch = vectors[start : start + NN_BATCH_VECTORS]
        scores = batch @ D4_CODEBOOK_F32.T
        scores -= D4_CODEBOOK_HALF_NORM
        out[start : start + NN_BATCH_VECTORS] = np.argmax(scores, axis=1)
    return out


def d4s4_group_guess(x: np.ndarray, hadamard: int) -> np.ndarray:
    """Per-group initial scale guess (float32) used to derive the global scale."""
    groups = _rotate_groups(_pad_columns(x, padded_width(x.shape[1])), hadamard)
    rms = np.sqrt(np.mean(groups * groups, axis=1, dtype=np.float32))
    return (rms * np.float32(D4S4_RMS_FACTOR)).astype(np.float32)


def d4s4_global_scale(max_guess: float) -> float:
    if not math.isfinite(max_guess) or max_guess <= 0.0:
        return 1.0
    return float(np.float32(max_guess / D4S4_GUESS_CEILING))


def quantize_d4s4(
    x: np.ndarray,
    global_scale: float,
    hadamard: int,
    scale_search: int = DEFAULT_SCALE_SEARCH,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize rows ``x`` [rows, W] to D4S4 ``(codes [rows, Wp/4], scales [rows, Wp/64])``."""
    if x.ndim != 2:
        raise ValueError(f"expected [rows, width], got {x.shape}")
    rows, width = x.shape
    wp = padded_width(width)
    groups = _rotate_groups(_pad_columns(x, wp), hadamard)
    n_groups = groups.shape[0]
    g = np.float32(global_scale)

    rms = np.sqrt(np.mean(groups * groups, axis=1, dtype=np.float32))
    amax = np.abs(groups).max(axis=1) if n_groups else np.empty(0, dtype=np.float32)
    base_rms = f32_to_e4m3(rms * np.float32(D4S4_RMS_FACTOR) / g).astype(np.int32)
    base_amax = f32_to_e4m3(amax / (np.float32(3.0) * g)).astype(np.int32)
    vectors = groups.reshape(n_groups, D4S4_GROUP // LATTICE_DIM, LATTICE_DIM)

    best_err = np.full(n_groups, np.inf, dtype=np.float32)
    best_codes = np.zeros((n_groups, D4S4_GROUP // LATTICE_DIM), dtype=np.uint8)
    best_scale = np.zeros(n_groups, dtype=np.uint8)
    tested_bits = np.zeros((n_groups, 32), dtype=np.uint8)
    group_arange = np.arange(n_groups)

    def eval_candidates(cand_mag: np.ndarray, sign_bit: int, mask: np.ndarray) -> None:
        sc_all = np.clip(cand_mag, 1, E4M3_MAX_CODE).astype(np.uint8) | np.uint8(sign_bit)
        byte_idx = sc_all >> 3
        bit_mask = np.uint8(1) << (sc_all & np.uint8(7))
        active = mask & ((tested_bits[group_arange, byte_idx] & bit_mask) == 0)
        if not np.any(active):
            return
        act_idx = np.flatnonzero(active)
        sc = sc_all[act_idx]
        tested_bits[act_idx, sc >> 3] |= np.uint8(1) << (sc & np.uint8(7))
        s = FP8_E4M3_LUT[sc] * g
        inv_s = np.float32(1.0) / s
        normalized = (vectors[act_idx] * inv_s[:, None, None]).reshape(-1, LATTICE_DIM)
        idx = _nearest_codewords(normalized).reshape(act_idx.shape[0], -1)
        diff = D4_CODEBOOK_F32[idx] * s[:, None, None] - vectors[act_idx]
        err = (diff * diff).sum(axis=(1, 2))
        g_better = err < best_err[act_idx]
        if np.any(g_better):
            win = act_idx[g_better]
            best_err[win] = err[g_better]
            best_codes[win] = idx[g_better]
            best_scale[win] = sc[g_better]

    nonzero = rms > 0.0
    for delta in range(-scale_search, scale_search + 1):
        eval_candidates(base_rms + delta, 0, nonzero)
    eval_candidates(base_amax, 0, nonzero & (base_amax > base_rms + scale_search))

    # MMSE least-squares scale refinement: s* = dot(y, c) / dot(c, c) snapped to E4M3.
    act_ls = np.flatnonzero(nonzero)
    if act_ls.size:
        cb = D4_CODEBOOK_F32[best_codes[act_ls]]
        num = (vectors[act_ls] * cb).sum(axis=(1, 2))
        den = (cb * cb).sum(axis=(1, 2))
        s_ls = np.zeros(n_groups, dtype=np.float32)
        s_ls[act_ls] = np.abs(np.where(den > 0.0, num / den, 0.0))
        ls_mag = np.clip(f32_to_e4m3(s_ls / g).astype(np.int32), 1, E4M3_MAX_CODE)
        eval_candidates(ls_mag, 0, nonzero)
        if scale_search > 0:
            eval_candidates(ls_mag - 1, 0, nonzero)
            eval_candidates(ls_mag + 1, 0, nonzero)

    # Shells 0..8 (codes 0..168) are 100% sign-symmetric (-c is already in D4_CODEBOOK);
    # shell 10 (codes >= 169) keeps the first 87 of 192 lexicographic points, so testing
    # -s (0x80) on groups reaching shell 10 unlocks -D4_CODEBOOK at zero bit overhead.
    need_neg = nonzero & (
        (best_codes >= D4_SHELL10_START).any(axis=1)
        | (amax > FP8_E4M3_LUT[best_scale & 0x7F] * g * np.float32(2.8))
    )
    if np.any(need_neg):
        cur_mag = (best_scale & 0x7F).astype(np.int32)
        eval_candidates(cur_mag, 0x80, need_neg)
        if scale_search > 0:
            eval_candidates(cur_mag - 1, 0x80, need_neg)
            eval_candidates(cur_mag + 1, 0x80, need_neg)

    zero = ~nonzero
    best_codes[zero] = 0
    best_scale[zero] = 0
    codes = best_codes.reshape(rows, wp // LATTICE_DIM)
    scales = best_scale.reshape(rows, wp // D4S4_GROUP)
    return np.ascontiguousarray(codes), np.ascontiguousarray(scales)


def dequantize_d4s4(
    codes: np.ndarray, scales: np.ndarray, global_scale: float, width: int, hadamard: int
) -> np.ndarray:
    """Bit-exact D4S4 decode to float32 [rows, width] (see module docstring)."""
    rows = codes.shape[0]
    n_groups = scales.shape[1]
    coords = D4_CODEBOOK[codes].astype(np.int32).reshape(rows, n_groups, D4S4_GROUP)
    s = FP8_E4M3_LUT[scales] * np.float32(global_scale)
    if hadamard == HADAMARD_BLOCK:
        values = fwht64(coords).astype(np.float32) * (s * HADAMARD_NORM)[:, :, None]
    else:
        values = coords.astype(np.float32) * s[:, :, None]
    return values.reshape(rows, -1)[:, :width]


# ─────────────────────────────────────────────────────────────────────────────
# NVFP4 quantization
# ─────────────────────────────────────────────────────────────────────────────


def nvfp4_global_scale(amax: float) -> float:
    if not math.isfinite(amax) or amax <= 0.0:
        return 1.0
    return float(np.float32(amax / (E2M1_MAX * E4M3_MAX)))


def nvfp4_amax(x: np.ndarray, hadamard: int) -> float:
    wp = padded_width(x.shape[1], HADAMARD_BLOCK if hadamard else NVFP4_GROUP)
    groups = _rotate_groups(_pad_columns(x, wp), hadamard)
    return float(np.abs(groups).max()) if groups.size else 0.0


def quantize_nvfp4(x: np.ndarray, global_scale: float, hadamard: int) -> tuple[np.ndarray, np.ndarray]:
    """Quantize rows to group-16 NVFP4 ``(packed [rows, Wp/2], scales [rows, Wp/16])``."""
    rows, width = x.shape
    wp = padded_width(width, HADAMARD_BLOCK if hadamard else NVFP4_GROUP)
    flat = _rotate_groups(_pad_columns(x, wp), hadamard).reshape(rows, wp)
    g = np.float32(global_scale)
    grouped = flat.reshape(rows, wp // NVFP4_GROUP, NVFP4_GROUP)
    block_scale = np.abs(grouped).max(axis=-1) / (np.float32(E2M1_MAX) * g)
    block_scale_u8 = f32_to_e4m3(block_scale)
    block_scale_f32 = FP8_E4M3_LUT[block_scale_u8] * g
    safe = np.where(block_scale_f32 == 0, np.float32(1.0), block_scale_f32)
    scaled = (grouped / safe[:, :, None]).reshape(rows, wp)
    magnitude = np.abs(scaled)
    ordinal = np.searchsorted(E2M1_BOUNDS, magnitude, side="left").astype(np.uint8)
    odd_tie = (magnitude == E2M1_BOUNDS[1]) | (magnitude == E2M1_BOUNDS[3]) | (magnitude == E2M1_BOUNDS[5])
    code = ((scaled < 0).astype(np.uint8) << 3) + ordinal + odd_tie.astype(np.uint8)
    packed = (code[:, 1::2] << 4) | code[:, 0::2]
    return np.ascontiguousarray(packed, dtype=np.uint8), np.ascontiguousarray(block_scale_u8)


def dequantize_nvfp4(
    packed: np.ndarray, scales: np.ndarray, global_scale: float, width: int, hadamard: int
) -> np.ndarray:
    """Bit-exact NVFP4 decode to float32 [rows, width]."""
    rows = packed.shape[0]
    code = np.empty((rows, packed.shape[1] * 2), dtype=np.uint8)
    code[:, 0::2] = packed & 0x0F
    code[:, 1::2] = packed >> 4
    s = FP8_E4M3_LUT[scales] * np.float32(global_scale)
    values = (E2M1_VALUES[code].reshape(rows, scales.shape[1], NVFP4_GROUP) * s[:, :, None]).reshape(rows, -1)
    if hadamard == HADAMARD_BLOCK:
        values = (fwht64(values.reshape(-1, HADAMARD_BLOCK)) * HADAMARD_NORM).reshape(rows, -1)
    return values[:, :width]


# ─────────────────────────────────────────────────────────────────────────────
# Mode dispatch & protection policy
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModeSpec:
    name: str
    format_tag: str
    group: int
    cols_per_code_byte: int

    def padded(self, width: int, hadamard: int) -> int:
        return padded_width(width, HADAMARD_BLOCK if (hadamard or self.group == D4S4_GROUP) else self.group)

    def packed_bytes(self, rows: int, width: int, hadamard: int) -> int:
        wp = self.padded(width, hadamard)
        return rows * (wp // self.cols_per_code_byte + wp // self.group) + 4


MODES = {
    "d4s4": ModeSpec("d4s4", D4S4_FORMAT_TAG, D4S4_GROUP, LATTICE_DIM),
    "nvfp4": ModeSpec("nvfp4", NVFP4_FORMAT_TAG, NVFP4_GROUP, 2),
}


def parse_protect_layers(csv_spec: str | list[int] | tuple[int, ...] | set[int] | None) -> list[int]:
    """Parse ``--protect-layers`` CSV (e.g. ``'0,1,38,39'``) into sorted non-negative layer ids."""
    if csv_spec is None:
        return []
    if isinstance(csv_spec, (list, tuple, set)):
        layers = [int(x) for x in csv_spec]
    else:
        raw = str(csv_spec).strip()
        if not raw:
            return []
        layers = []
        for token in raw.split(","):
            part = token.strip()
            if not part:
                continue
            if not part.isdigit():
                raise ValueError(f"invalid layer index {part!r} in --protect-layers {csv_spec!r}")
            layers.append(int(part))
    if any(layer < 0 for layer in layers):
        raise ValueError(f"--protect-layers must be non-negative, got {layers!r}")
    return sorted(set(layers))


def is_protected_sensitive_tensor(
    name: str,
    protect_layers: set[int],
    protect_shared_expert: bool,
) -> bool:
    """Return True when ``name`` belongs to a protected MoE/decoder layer or shared expert.

    PLE ``ngram_embedding`` tables (which reside under ``layers.1.ple.ple_embedding``)
    are never treated as MoE/decoder layer weights so ``--protect-layers 0,1,38,39``
    protects layer-1 MoE/attention weights while still repacking the PLE table to D4S4.
    """
    if ".ple.ple_embedding.ngram_embedding" in name:
        return False
    if protect_shared_expert and SHARED_EXPERT_RE.search(name):
        return True
    if protect_layers:
        match = LAYER_INDEX_RE.search(name)
        if match and int(match.group("layer")) in protect_layers:
            return True
    return False


def chunk_reference_scale(mode: str, x: np.ndarray, hadamard: int) -> float:
    """Per-chunk statistic whose max over the tensor fixes the global scale."""
    if mode == "d4s4":
        guess = d4s4_group_guess(x, hadamard)
        return float(guess.max()) if guess.size else 0.0
    return nvfp4_amax(x, hadamard)


def global_scale_for(mode: str, reference: float) -> float:
    return d4s4_global_scale(reference) if mode == "d4s4" else nvfp4_global_scale(reference)


def quantize(mode: str, x: np.ndarray, global_scale: float, hadamard: int, scale_search: int) -> tuple[np.ndarray, np.ndarray]:
    if mode == "d4s4":
        return quantize_d4s4(x, global_scale, hadamard, scale_search)
    return quantize_nvfp4(x, global_scale, hadamard)


def dequantize(mode: str, codes: np.ndarray, scales: np.ndarray, global_scale: float, width: int, hadamard: int) -> np.ndarray:
    if mode == "d4s4":
        return dequantize_d4s4(codes, scales, global_scale, width, hadamard)
    return dequantize_nvfp4(codes, scales, global_scale, width, hadamard)


def projected_resident_gib(mode: str, fp8_gib: float = QWEN4_35B_FP8_PLE_GIB, width: int = 128) -> float:
    spec = MODES[mode]
    wp = spec.padded(width, 0)
    bits = 8.0 * (wp / spec.cols_per_code_byte + wp / spec.group) / width
    return fp8_gib * bits / 8.0


# ─────────────────────────────────────────────────────────────────────────────
# Safetensors I/O
# ─────────────────────────────────────────────────────────────────────────────


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"{path}: truncated safetensors header")
        header_len = struct.unpack("<Q", raw_len)[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def decode_rows(fd: int, data_base: int, info: dict[str, Any], start: int, end: int) -> np.ndarray:
    dtype = info["dtype"]
    shape = info["shape"]
    row_elems = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    elem = DTYPE_BYTES[dtype]
    begin = data_base + info["data_offsets"][0]
    buf = os.pread(fd, (end - start) * row_elems * elem, begin + start * row_elems * elem)
    sub_shape = (end - start, *shape[1:]) if len(shape) > 1 else (end - start,)
    if dtype == "F8_E4M3":
        return FP8_E4M3_LUT[np.frombuffer(buf, dtype=np.uint8).reshape(sub_shape)]
    if dtype == "BF16":
        u16 = np.frombuffer(buf, dtype=np.uint16).reshape(sub_shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(buf, dtype=np.float16).reshape(sub_shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(buf, dtype=np.float32).reshape(sub_shape).copy()
    raise TypeError(f"unsupported PLE source dtype {dtype}")


def format_safetensors_header(
    specs: list[tuple[str, str, list[int], int]], metadata: dict[str, str]
) -> tuple[bytes, dict[str, tuple[int, int]]]:
    header: dict[str, Any] = {"__metadata__": metadata}
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, dtype, shape, byte_len in specs:
        end = cursor + byte_len
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cursor, end]}
        offsets[name] = (cursor, end)
        cursor = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad so (8 + len(header_bytes)) is 64-byte aligned (also satisfies safetensors 8-byte rule).
    rem = (8 + len(header_bytes)) % 64
    if rem:
        header_bytes += b" " * (64 - rem)
    return struct.pack("<Q", len(header_bytes)) + header_bytes, offsets


def write_safetensors(
    destination: Path, entries: list[tuple[str, str, list[int], bytes]], metadata: dict[str, str]
) -> None:
    specs = [(name, dtype, shape, len(data)) for name, dtype, shape, data in entries]
    prefix_bytes, _ = format_safetensors_header(specs, metadata)
    tmp = destination.with_name(destination.name + ".partial")
    with tmp.open("wb") as f:
        f.write(prefix_bytes)
        for _, _, _, data in entries:
            f.write(data)
    os.replace(tmp, destination)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(COPY_STREAM_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# Source discovery & parallel worker helpers
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TensorRef:
    path: Path
    data_base: int
    info: dict[str, Any]


@dataclass(frozen=True)
class PleSource:
    name: str
    prefix: str
    shard: int | None
    weight: TensorRef
    scale: TensorRef | None
    scale_name: str | None

    @property
    def base_name(self) -> str:
        return self.name.removesuffix(".weight")

    @property
    def rows(self) -> int:
        return int(self.weight.info["shape"][0])

    @property
    def width(self) -> int:
        return int(self.weight.info["shape"][1])


def index_checkpoint(source: Path) -> dict[str, TensorRef]:
    files = sorted(source.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors files in {source}")
    index: dict[str, TensorRef] = {}
    for path in files:
        header, data_base = read_safetensors_header(path)
        for name, info in header.items():
            if name != "__metadata__":
                index[name] = TensorRef(path, data_base, info)
    return index


def discover_ple_sources(index: dict[str, TensorRef]) -> list[PleSource]:
    sources = []
    for name in sorted(index):
        match = PLE_WEIGHT_RE.match(name)
        if not match:
            continue
        ref = index[name]
        if len(ref.info["shape"]) != 2:
            raise ValueError(f"{name}: expected 2-D PLE table, got shape {ref.info['shape']}")
        if ref.info["dtype"] not in ("F8_E4M3", "BF16", "F16", "F32"):
            raise TypeError(f"{name}: unsupported PLE dtype {ref.info['dtype']} (already quantized?)")
        base = name.removesuffix(".weight")
        prefix = match["prefix"]
        scale = None
        scale_name = None
        if ref.info["dtype"] == "F8_E4M3":
            for candidate in (f"{base}.weight_scale", f"{base}.weight_scale_inv", f"{prefix}.weight_scale"):
                if candidate in index:
                    scale = index[candidate]
                    scale_name = candidate
                    break
        shard = int(match["shard"]) if match["shard"] is not None else None
        sources.append(PleSource(name, prefix, shard, ref, scale, scale_name))
    sources.sort(key=lambda s: (s.prefix, -1 if s.shard is None else s.shard))
    return sources


def _scale_multiplier(src: PleSource, start: int, end: int) -> np.ndarray | float:
    """FP8 dequant multiplier for rows [start, end): scalar or blockwise-128 grid."""
    if src.scale is None:
        return 1.0
    ref = src.scale
    shape = ref.info["shape"]
    with ref.path.open("rb") as f:
        if int(np.prod(shape)) == 1:
            value = float(decode_rows(f.fileno(), ref.data_base, {**ref.info, "shape": [1]}, 0, 1)[0])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{src.name}: invalid FP8 scale {value}")
            return value
        if len(shape) != 2 or shape[0] != -(-src.rows // 128) or shape[1] != -(-src.width // 128):
            raise ValueError(f"{src.name}: unsupported FP8 scale grid {shape} for {src.rows}x{src.width}")
        block_rows = decode_rows(f.fileno(), ref.data_base, ref.info, start // 128, -(-end // 128))
    expanded = np.repeat(np.repeat(block_rows, 128, axis=0), 128, axis=1)
    offset = start - (start // 128) * 128
    return expanded[offset : offset + (end - start), : src.width]


def iter_source_chunks(src: PleSource, chunk_rows: int) -> Iterator[tuple[int, np.ndarray]]:
    with src.weight.path.open("rb") as f:
        for start in range(0, src.rows, chunk_rows):
            end = min(src.rows, start + chunk_rows)
            x = decode_rows(f.fileno(), src.weight.data_base, src.weight.info, start, end)
            yield start, (x * _scale_multiplier(src, start, end)).astype(np.float32, copy=False)


def _worker_init() -> None:
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def _source_reference_worker(args: tuple[PleSource, str, int, int]) -> float:
    src, mode, hadamard, chunk_rows = args
    return max((chunk_reference_scale(mode, x, hadamard) for _, x in iter_source_chunks(src, chunk_rows)), default=0.0)


def _quantize_source_worker(
    args: tuple[PleSource, str, float, int, int, int]
) -> tuple[bytes, bytes]:
    src, mode, global_scale, hadamard, chunk_rows, scale_search = args
    spec = MODES[mode]
    wp = spec.padded(src.width, hadamard)
    codes = np.empty((src.rows, wp // spec.cols_per_code_byte), dtype=np.uint8)
    scales = np.empty((src.rows, wp // spec.group), dtype=np.uint8)
    for start, x in iter_source_chunks(src, chunk_rows):
        c, s = quantize(mode, x, global_scale, hadamard, scale_search)
        codes[start : start + x.shape[0]] = c
        scales[start : start + x.shape[0]] = s
    return codes.tobytes(), scales.tobytes()


# ─────────────────────────────────────────────────────────────────────────────
# Repack driver
# ─────────────────────────────────────────────────────────────────────────────


def is_sidecar_output(output: Path) -> bool:
    return output.name == MANIFEST_DIR


def resolve_manifest_dir(output: Path) -> Path:
    return output


def resolve_manifest_path(output: Path) -> Path:
    return output / (MANIFEST_NAME if is_sidecar_output(output) else CHECKPOINT_MANIFEST_NAME)


def _copy_file_atomic(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".partial")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _replace_with_symlink(target: Path | str, link_path: Path) -> None:
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    os.symlink(target, link_path)


def _sync_non_safetensors_assets(source: Path, output: Path, symlink_blobs: bool) -> None:
    skip_names = {
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
        CHECKPOINT_MANIFEST_NAME,
        MANIFEST_DIR,
    }
    for item in sorted(source.iterdir()):
        if item.name in skip_names or item.name.endswith(".safetensors") or item.name.startswith(".git"):
            continue
        dst = output / item.name
        if item.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            for sub in sorted(item.iterdir()):
                if sub.is_file():
                    _copy_file_atomic(sub, dst / sub.name)
        elif item.is_file():
            if symlink_blobs and item.stat().st_size > (64 << 20):
                _replace_with_symlink(item.resolve(), dst)
            else:
                _copy_file_atomic(item, dst)
    compat_tok = output / "tokenizer-compat" / "tokenizer.json"
    root_tok = output / "tokenizer.json"
    if compat_tok.is_file() and not (root_tok.exists() or root_tok.is_symlink()):
        _replace_with_symlink(Path("tokenizer-compat") / "tokenizer.json", root_tok)


def _copy_raw_tensor_stream(
    src_fd: int, src_offset: int, byte_len: int, dst_f: Any, hasher: Any
) -> None:
    remaining = byte_len
    pos = src_offset
    while remaining > 0:
        step = min(remaining, COPY_STREAM_BLOCK)
        chunk = os.pread(src_fd, step, pos)
        if not chunk:
            raise EOFError(f"unexpected EOF reading {step} bytes at offset {pos}")
        dst_f.write(chunk)
        hasher.update(chunk)
        pos += len(chunk)
        remaining -= len(chunk)


def _resolve_worker_count(workers: int, total_rows: int, n_sources: int) -> int:
    if workers > 0:
        return min(workers, max(1, n_sources))
    if total_rows < 65536 or n_sources <= 1:
        return 1
    return min(os.cpu_count() or 1, 16, n_sources)


def _repack_sidecar(
    sources: list[PleSource],
    out_dir: Path,
    mode: str,
    hadamard: int,
    chunk_rows: int,
    scale_search: int,
    protected_layers: list[int],
    protect_shared_expert: bool,
    preserved_tensors: list[str],
    workers: int,
    verbose: bool,
) -> dict[str, Any]:
    spec = MODES[mode]
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = []
    totals = {"logical_params": 0, "source_bytes": 0, "packed_bytes": 0}
    total_rows = sum(s.rows for s in sources)
    eff_workers = _resolve_worker_count(workers, total_rows, len(sources))

    if eff_workers > 1:
        with ProcessPoolExecutor(max_workers=eff_workers, initializer=_worker_init) as pool:
            refs = list(pool.map(_source_reference_worker, [(s, mode, hadamard, chunk_rows) for s in sources]))
    else:
        refs = [_source_reference_worker((s, mode, hadamard, chunk_rows)) for s in sources]

    prefix_max_ref: dict[str, float] = {}
    for src, ref_val in zip(sources, refs):
        prefix_max_ref[src.prefix] = max(prefix_max_ref.get(src.prefix, 0.0), ref_val)

    tasks = [
        (src, mode, global_scale_for(mode, prefix_max_ref[src.prefix]), hadamard, chunk_rows, scale_search)
        for src in sources
    ]

    def iter_quantized() -> Iterator[tuple[int, PleSource, float, bytes, bytes]]:
        if eff_workers > 1:
            with ProcessPoolExecutor(max_workers=eff_workers, initializer=_worker_init) as pool:
                for ordinal, (task, (c_bytes, s_bytes)) in enumerate(
                    zip(tasks, pool.map(_quantize_source_worker, tasks))
                ):
                    yield ordinal, task[0], task[2], c_bytes, s_bytes
        else:
            for ordinal, task in enumerate(tasks):
                c_bytes, s_bytes = _quantize_source_worker(task)
                yield ordinal, task[0], task[2], c_bytes, s_bytes

    for ordinal, src, global_scale, c_bytes, s_bytes in iter_quantized():
        width = src.width
        wp = spec.padded(width, hadamard)
        file_name = f"ple-{mode}-{ordinal:04d}.safetensors"
        path = out_dir / file_name
        write_safetensors(
            path,
            [
                ("codes", "U8", [src.rows, wp // spec.cols_per_code_byte], c_bytes),
                ("scales", "F8_E4M3", [src.rows, wp // spec.group], s_bytes),
                ("global_scale", "F32", [1], np.array([global_scale], dtype=np.float32).tobytes()),
            ],
            {"format": spec.format_tag, "source_name": src.name, "hadamard": str(hadamard)},
        )
        packed = len(c_bytes) + len(s_bytes) + 4
        source_bytes = src.rows * width * DTYPE_BYTES[src.weight.info["dtype"]]
        totals["logical_params"] += src.rows * width
        totals["source_bytes"] += source_bytes
        totals["packed_bytes"] += packed
        tensors.append(
            {
                "source_name": src.name,
                "shard": src.shard,
                "file": file_name,
                "rows": src.rows,
                "width": width,
                "padded_width": wp,
                "global_scale": global_scale,
                "source_dtype": src.weight.info["dtype"],
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
        if verbose:
            print(
                f"[{ordinal + 1}/{len(sources)}] {src.name} -> {file_name} ({src.rows}x{width}, global={global_scale:.6g})",
                flush=True,
            )

    params = totals["logical_params"]
    manifest = {
        "format": spec.format_tag,
        "mode": mode,
        "hadamard": hadamard,
        "group_size": spec.group,
        "codebook": {"lattice": "D4", "entries": CODEBOOK_ENTRIES, "sha256": codebook_sha256()}
        if mode == "d4s4"
        else None,
        "protection_policy": {
            "protected_layers": protected_layers,
            "protect_shared_expert": bool(protect_shared_expert),
            "preserved_higher_precision_tensors": len(preserved_tensors),
        },
        "tensors": tensors,
        "stats": {
            **totals,
            "bits_per_weight": 8.0 * totals["packed_bytes"] / params,
            "ratio_vs_fp8": params / totals["packed_bytes"],
            "ratio_vs_bf16": 2.0 * params / totals["packed_bytes"],
            "projected_qwen4_35b_resident_gib": projected_resident_gib(mode),
        },
    }
    manifest_path = out_dir / MANIFEST_NAME
    tmp = out_dir / (MANIFEST_NAME + ".partial")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, manifest_path)
    return manifest


def repack(
    source: Path,
    output: Path,
    mode: str = "d4s4",
    hadamard: int = HADAMARD_BLOCK,
    chunk_rows: int = 65536,
    scale_search: int = DEFAULT_SCALE_SEARCH,
    symlink_unchanged_shards: bool = True,
    protect_layers: str | list[int] | tuple[int, ...] | set[int] | None = None,
    protect_shared_expert: bool = False,
    workers: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Repack every PLE table in ``source`` into ``output`` and return the written manifest."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if hadamard not in (0, HADAMARD_BLOCK):
        raise ValueError(f"--hadamard must be 0 or 64, got {hadamard}")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if source.resolve() == output.resolve():
        raise ValueError("--output must be a distinct directory from --source")

    protected_layers = parse_protect_layers(protect_layers)
    protected_layer_set = set(protected_layers)

    index = index_checkpoint(source)
    sources = discover_ple_sources(index)
    if not sources:
        raise ValueError(f"no *.ple.ple_embedding.ngram_embedding[.shard_N].weight tensors in {source}")

    preserved_tensors = sorted(
        name
        for name, ref in index.items()
        if is_protected_sensitive_tensor(name, protected_layer_set, protect_shared_expert)
        and ref.info["dtype"] in ("BF16", "F16", "F32", "F8_E4M3", "F8_E5M2", "F8_E8M0")
    )

    if is_sidecar_output(output):
        return _repack_sidecar(
            sources=sources,
            out_dir=output,
            mode=mode,
            hadamard=hadamard,
            chunk_rows=chunk_rows,
            scale_search=scale_search,
            protected_layers=protected_layers,
            protect_shared_expert=protect_shared_expert,
            preserved_tensors=preserved_tensors,
            workers=workers,
            verbose=verbose,
        )

    spec = MODES[mode]
    output.mkdir(parents=True, exist_ok=True)
    _sync_non_safetensors_assets(source, output, symlink_unchanged_shards)

    ple_by_name = {s.name: s for s in sources}
    consumed_scales = {s.scale_name for s in sources if s.scale_name is not None}

    total_rows = sum(s.rows for s in sources)
    eff_workers = _resolve_worker_count(workers, total_rows, len(sources))
    if verbose:
        print(
            f"Scanning {len(sources)} PLE shard(s) ({total_rows:,} rows) with {eff_workers} worker(s)...",
            flush=True,
        )

    if eff_workers > 1:
        with ProcessPoolExecutor(max_workers=eff_workers, initializer=_worker_init) as pool:
            refs = list(pool.map(_source_reference_worker, [(s, mode, hadamard, chunk_rows) for s in sources]))
    else:
        refs = [_source_reference_worker((s, mode, hadamard, chunk_rows)) for s in sources]

    prefix_max_ref: dict[str, float] = {}
    for src, ref_val in zip(sources, refs):
        prefix_max_ref[src.prefix] = max(prefix_max_ref.get(src.prefix, 0.0), ref_val)
    prefix_global_scale = {prefix: global_scale_for(mode, r) for prefix, r in prefix_max_ref.items()}

    shard_files = sorted(source.glob("*.safetensors"))
    emitted_hadamard_prefixes: set[str] = set()
    weight_map: dict[str, str] = {}
    total_index_bytes = 0
    symlinked_shards: list[str] = []
    copied_shards: list[str] = []
    repacked_shards: list[str] = []
    tensor_entries: list[dict[str, Any]] = []
    totals = {"logical_params": 0, "source_bytes": 0, "packed_bytes": 0}
    completed_ple = 0

    for src_shard in shard_files:
        header, data_base = read_safetensors_header(src_shard)
        tensor_names = [k for k in header if k != "__metadata__"]
        shard_ple_sources = [ple_by_name[k] for k in tensor_names if k in ple_by_name]
        shard_ple_sources.sort(key=lambda s: (s.prefix, -1 if s.shard is None else s.shard))
        has_consumed_scale_only = any(k in consumed_scales for k in tensor_names)
        dst_shard = output / src_shard.name

        if not shard_ple_sources and not has_consumed_scale_only:
            if symlink_unchanged_shards:
                _replace_with_symlink(src_shard.resolve(), dst_shard)
                symlinked_shards.append(src_shard.name)
                action = "symlinked"
            else:
                _copy_file_atomic(src_shard, dst_shard)
                copied_shards.append(src_shard.name)
                action = "copied"
            for t_name in tensor_names:
                info = header[t_name]
                b0, b1 = info["data_offsets"]
                total_index_bytes += int(b1 - b0)
                weight_map[t_name] = src_shard.name
            if verbose:
                print(f"[shard] {src_shard.name}: {action} ({len(tensor_names)} unchanged tensors)", flush=True)
            continue

        repacked_shards.append(src_shard.name)
        kept_passthrough = [
            t_name for t_name in tensor_names if t_name not in ple_by_name and t_name not in consumed_scales
        ]
        out_specs: list[tuple[str, str, list[int], int]] = []
        for t_name in kept_passthrough:
            info = header[t_name]
            b0, b1 = info["data_offsets"]
            out_specs.append((t_name, info["dtype"], list(info["shape"]), int(b1 - b0)))

        hadamard_tensors_for_shard: list[tuple[str, bytes]] = []
        for ple_src in shard_ple_sources:
            wp = spec.padded(ple_src.width, hadamard)
            base = ple_src.base_name
            c_len = ple_src.rows * (wp // spec.cols_per_code_byte)
            s_len = ple_src.rows * (wp // spec.group)
            out_specs.append((f"{base}.{mode}_codes", "U8", [ple_src.rows, wp // spec.cols_per_code_byte], c_len))
            out_specs.append((f"{base}.{mode}_scales", "F8_E4M3", [ple_src.rows, wp // spec.group], s_len))
            out_specs.append((f"{base}.{mode}_global_scale", "F32", [1], 4))
            if ple_src.prefix not in emitted_hadamard_prefixes:
                emitted_hadamard_prefixes.add(ple_src.prefix)
                h_name = f"{ple_src.prefix}.{mode}_hadamard"
                out_specs.append((h_name, "I64", [1], 8))
                hadamard_tensors_for_shard.append((h_name, np.array([hadamard], dtype=np.int64).tobytes()))

        meta = dict(header.get("__metadata__") or {})
        meta["format"] = meta.get("format", "pt")
        meta["ple_format"] = spec.format_tag
        meta["ple_hadamard"] = str(hadamard)
        prefix_bytes, _ = format_safetensors_header(out_specs, meta)

        tmp_shard = dst_shard.with_name(dst_shard.name + ".partial")
        shard_hasher = hashlib.sha256()
        hadamard_payload_map = dict(hadamard_tensors_for_shard)

        shard_tasks = [
            (ple_src, mode, prefix_global_scale[ple_src.prefix], hadamard, chunk_rows, scale_search)
            for ple_src in shard_ple_sources
        ]
        shard_workers = _resolve_worker_count(
            workers, sum(s.rows for s in shard_ple_sources), len(shard_ple_sources)
        )

        with tmp_shard.open("wb") as out_f:
            out_f.write(prefix_bytes)
            shard_hasher.update(prefix_bytes)

            if kept_passthrough:
                with src_shard.open("rb") as src_f:
                    src_fd = src_f.fileno()
                    for t_name in kept_passthrough:
                        info = header[t_name]
                        b0, b1 = info["data_offsets"]
                        _copy_raw_tensor_stream(src_fd, data_base + int(b0), int(b1 - b0), out_f, shard_hasher)

            def iter_shard_quantized() -> Iterator[tuple[PleSource, float, bytes, bytes]]:
                if shard_workers > 1:
                    with ProcessPoolExecutor(max_workers=shard_workers, initializer=_worker_init) as pool:
                        for task, (c_bytes, s_bytes) in zip(
                            shard_tasks, pool.map(_quantize_source_worker, shard_tasks)
                        ):
                            yield task[0], task[2], c_bytes, s_bytes
                else:
                    for task in shard_tasks:
                        c_bytes, s_bytes = _quantize_source_worker(task)
                        yield task[0], task[2], c_bytes, s_bytes

            pending_shard_entries: list[dict[str, Any]] = []
            for ple_src, g_scale, c_bytes, s_bytes in iter_shard_quantized():
                completed_ple += 1
                wp = spec.padded(ple_src.width, hadamard)
                base = ple_src.base_name
                g_bytes = np.array([g_scale], dtype=np.float32).tobytes()
                for blob in (c_bytes, s_bytes, g_bytes):
                    out_f.write(blob)
                    shard_hasher.update(blob)
                h_key = f"{ple_src.prefix}.{mode}_hadamard"
                if h_key in hadamard_payload_map:
                    h_blob = hadamard_payload_map.pop(h_key)
                    out_f.write(h_blob)
                    shard_hasher.update(h_blob)

                packed = len(c_bytes) + len(s_bytes) + 4
                source_bytes = ple_src.rows * ple_src.width * DTYPE_BYTES[ple_src.weight.info["dtype"]]
                totals["logical_params"] += ple_src.rows * ple_src.width
                totals["source_bytes"] += source_bytes
                totals["packed_bytes"] += packed
                pending_shard_entries.append(
                    {
                        "source_name": ple_src.name,
                        "codes_name": f"{base}.{mode}_codes",
                        "scales_name": f"{base}.{mode}_scales",
                        "global_scale_name": f"{base}.{mode}_global_scale",
                        "shard": ple_src.shard,
                        "file": src_shard.name,
                        "rows": ple_src.rows,
                        "width": ple_src.width,
                        "padded_width": wp,
                        "global_scale": g_scale,
                        "source_dtype": ple_src.weight.info["dtype"],
                        "packed_bytes": packed,
                    }
                )
                if verbose:
                    print(
                        f"[{completed_ple}/{len(sources)}] {ple_src.name} -> {src_shard.name} "
                        f"({ple_src.rows}x{ple_src.width}, global={g_scale:.6g})",
                        flush=True,
                    )

        os.replace(tmp_shard, dst_shard)
        shard_size = dst_shard.stat().st_size
        shard_digest = shard_hasher.hexdigest()
        for entry in pending_shard_entries:
            entry["bytes"] = shard_size
            entry["sha256"] = shard_digest
            tensor_entries.append(entry)

        for t_name, _, _, byte_len in out_specs:
            weight_map[t_name] = src_shard.name
            total_index_bytes += byte_len

    index_payload = {
        "metadata": {
            "total_size": total_index_bytes,
            "ple_format": spec.format_tag,
            "ple_packed_bytes": totals["packed_bytes"],
        },
        "weight_map": dict(sorted(weight_map.items())),
    }
    tmp_idx = output / "model.safetensors.index.json.partial"
    tmp_idx.write_text(json.dumps(index_payload, indent=2) + "\n")
    os.replace(tmp_idx, output / "model.safetensors.index.json")

    tensor_entries.sort(key=lambda e: (e["source_name"].rsplit(".shard_", 1)[0], -1 if e["shard"] is None else e["shard"]))
    params = totals["logical_params"]
    manifest = {
        "format": spec.format_tag,
        "mode": mode,
        "hadamard": hadamard,
        "group_size": spec.group,
        "codebook": {"lattice": "D4", "entries": CODEBOOK_ENTRIES, "sha256": codebook_sha256()}
        if mode == "d4s4"
        else None,
        "backbone_shards": {
            "unchanged_policy": "symlink" if symlink_unchanged_shards else "copy",
            "symlinked": symlinked_shards,
            "copied": copied_shards,
            "repacked": repacked_shards,
        },
        "protection_policy": {
            "protected_layers": protected_layers,
            "protect_shared_expert": bool(protect_shared_expert),
            "preserved_higher_precision_tensors": len(preserved_tensors),
            "preserved_tensor_samples": preserved_tensors[:32],
        },
        "tensors": tensor_entries,
        "stats": {
            **totals,
            "bits_per_weight": 8.0 * totals["packed_bytes"] / params,
            "ratio_vs_fp8": params / totals["packed_bytes"],
            "ratio_vs_bf16": 2.0 * params / totals["packed_bytes"],
            "projected_qwen4_35b_resident_gib": projected_resident_gib(mode),
        },
    }
    manifest_path = resolve_manifest_path(output)
    tmp_manifest = output / (manifest_path.name + ".partial")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_manifest, manifest_path)
    return manifest


def load_packed(manifest_dir: Path, entry: dict[str, Any], verify: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    path = manifest_dir / entry["file"]
    if verify and sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{path}: SHA-256 mismatch")
    header, base = read_safetensors_header(path)
    codes_key = entry.get("codes_name", "codes")
    scales_key = entry.get("scales_name", "scales")
    global_key = entry.get("global_scale_name", "global_scale")

    with path.open("rb") as f:
        fd = f.fileno()

        def tensor(name: str, dtype: np.dtype) -> np.ndarray:
            info = header[name]
            b, e = info["data_offsets"]
            raw = os.pread(fd, int(e - b), base + int(b))
            return np.frombuffer(raw, dtype=dtype).reshape(info["shape"]).copy()

        return tensor(codes_key, np.uint8), tensor(scales_key, np.uint8), float(tensor(global_key, np.float32)[0])


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = (a.astype(np.float64) * b).sum(axis=1)
    den = np.linalg.norm(a.astype(np.float64), axis=1) * np.linalg.norm(b.astype(np.float64), axis=1)
    return num / np.maximum(den, 1e-30)


def sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    ref = ref.astype(np.float64)
    return float(10.0 * np.log10((ref**2).sum() / ((ref - test) ** 2).sum()))


def heavy_tailed_table(rows: int, width: int, seed: int) -> np.ndarray:
    """Synthetic PLE-like table: Student-t(3) values with per-row magnitude jitter."""
    rng = np.random.default_rng(seed)
    x = rng.standard_t(3.0, size=(rows, width)) * 0.02
    x *= np.exp(rng.normal(0.0, 0.35, size=(rows, 1)))
    return x.astype(np.float32)


def golden_decode_bf16(mode: str, hadamard: int) -> bytes:
    """Decode a fixed synthetic code/scale pattern; hashed to pin Python/Rust parity."""
    rows, width = 3, 160
    spec = MODES[mode]
    wp = spec.padded(width, hadamard)
    r = np.arange(rows, dtype=np.uint32)[:, None]
    codes = ((np.arange(wp // spec.cols_per_code_byte, dtype=np.uint32)[None, :] * 37 + r * 11 + 5) % 256).astype(
        np.uint8
    )
    scales = ((np.arange(wp // spec.group, dtype=np.uint32)[None, :] * 13 + r * 7 + 40) % 120 + 1).astype(np.uint8)
    values = dequantize(mode, codes, scales, 0.0123, width, hadamard)
    return f32_to_bf16_bits(values).astype("<u2").tobytes()


def write_synthetic_checkpoint(directory: Path, rows: int = 2048, width: int = 128) -> dict[str, np.ndarray]:
    """Write a Qwen4-style checkpoint with an unchanged backbone shard + a PLE shard."""
    prefix = "model.language_model.layers.2.ple.ple_embedding.ngram_embedding"
    x0 = heavy_tailed_table(rows, width, 40)
    x1 = heavy_tailed_table(rows, width, 41)
    fp8_scale = np.float32(np.abs(x0).max() / E4M3_MAX)
    q0 = f32_to_e4m3(x0 / fp8_scale)
    ref0 = FP8_E4M3_LUT[q0] * fp8_scale
    bf16 = f32_to_bf16_bits(x1)
    ref1 = (bf16.astype(np.uint32) << 16).view(np.float32)
    write_safetensors(
        directory / "model-00001-of-00002.safetensors",
        [
            (
                "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
                "BF16",
                [4, 4],
                np.ones(16, dtype=np.uint16).tobytes(),
            ),
            (
                "model.language_model.layers.2.ple.key_proj.weight",
                "BF16",
                [4, 4],
                np.zeros(16, dtype=np.uint16).tobytes(),
            ),
        ],
        {"format": "pt"},
    )
    write_safetensors(
        directory / "model-00002-of-00002.safetensors",
        [
            (f"{prefix}.shard_0.weight", "F8_E4M3", [rows, width], q0.tobytes()),
            (f"{prefix}.shard_0.weight_scale", "F32", [], np.array([fp8_scale], dtype=np.float32).tobytes()),
            (f"{prefix}.shard_1.weight", "BF16", [rows, width], bf16.tobytes()),
        ],
        {"format": "pt"},
    )
    (directory / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}) + "\n")
    return {f"{prefix}.shard_0.weight": ref0, f"{prefix}.shard_1.weight": ref1}


def self_test() -> dict[str, Any]:
    cb = D4_CODEBOOK.astype(np.int32)
    if cb.shape != (CODEBOOK_ENTRIES, LATTICE_DIM) or (cb.sum(axis=1) % 2).any():
        raise AssertionError("codebook is not a 256-point D4 subset")
    if len({tuple(row) for row in cb}) != CODEBOOK_ENTRIES:
        raise AssertionError("codebook entries are not unique")
    h = fwht64(np.eye(HADAMARD_BLOCK, dtype=np.float32)) * HADAMARD_NORM
    if not np.allclose(h @ h, np.eye(HADAMARD_BLOCK), atol=1e-6):
        raise AssertionError("H_64 / 8 is not an involution")

    report: dict[str, Any] = {"codebook_sha256": codebook_sha256()}
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        src = root / "src"
        src.mkdir()
        refs = write_synthetic_checkpoint(src)
        for mode, hadamard in (("d4s4", 64), ("d4s4", 0), ("nvfp4", 64)):
            out = root / f"out-{mode}-{hadamard}"
            manifest = repack(
                src,
                out,
                mode=mode,
                hadamard=hadamard,
                chunk_rows=700,
                protect_layers="0,1",
                protect_shared_expert=True,
                verbose=False,
            )
            mdir = resolve_manifest_dir(out)
            cos, sq = [], []
            for entry in manifest["tensors"]:
                codes, scales, g = load_packed(mdir, entry)
                restored = dequantize(mode, codes, scales, g, entry["width"], hadamard)
                ref = refs[entry["source_name"]]
                cos.append(float(cosine_rows(ref, restored).mean()))
                sq.append(sqnr_db(ref, restored))
            stats = manifest["stats"]
            key = f"{mode}-h{hadamard}"
            report[key] = {
                "cosine": min(cos),
                "sqnr_db": min(sq),
                "bits_per_weight": stats["bits_per_weight"],
                "ratio_vs_fp8": stats["ratio_vs_fp8"],
                "ratio_vs_bf16": stats["ratio_vs_bf16"],
                "projected_qwen4_35b_resident_gib": stats["projected_qwen4_35b_resident_gib"],
            }
            print(f"{key}: " + ", ".join(f"{k}={v:.4f}" for k, v in report[key].items()), flush=True)
    d4 = report["d4s4-h64"]
    if d4["cosine"] <= 0.94 or d4["ratio_vs_fp8"] <= 3.5 or d4["ratio_vs_bf16"] <= 7.0:
        raise AssertionError(f"D4S4+H64 below target: {d4}")
    if report["nvfp4-h64"]["cosine"] <= 0.98:
        raise AssertionError(f"NVFP4 below target: {report['nvfp4-h64']}")
    print(f"codebook sha256 {report['codebook_sha256']}", flush=True)
    print("self-test OK", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, help="Qwen4 checkpoint directory containing *.safetensors")
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination checkpoint directory (or OUTPUT/ple-d4s4 for standalone sidecar layout)",
    )
    parser.add_argument("--mode", choices=sorted(MODES), default="d4s4")
    parser.add_argument("--hadamard", type=int, choices=(0, HADAMARD_BLOCK), default=HADAMARD_BLOCK)
    parser.add_argument("--chunk-rows", type=int, default=65536)
    parser.add_argument(
        "--scale-search",
        type=int,
        default=DEFAULT_SCALE_SEARCH,
        help="E4M3 scale-code search radius (d4s4)",
    )
    backbone_group = parser.add_mutually_exclusive_group()
    backbone_group.add_argument(
        "--symlink-unchanged-shards",
        dest="symlink_unchanged_shards",
        action="store_true",
        help="Symlink safetensors shards with zero quantized PLE tensors (default)",
    )
    backbone_group.add_argument(
        "--copy-unchanged-shards",
        dest="symlink_unchanged_shards",
        action="store_false",
        help="Copy unchanged safetensors shards instead of symlinking them",
    )
    parser.set_defaults(symlink_unchanged_shards=True)
    parser.add_argument(
        "--protect-layers",
        type=str,
        default="",
        help="Comma-separated sensitive MoE/decoder layer indices to preserve in higher precision (e.g. 0,1,38,39)",
    )
    parser.add_argument(
        "--protect-shared-expert",
        action="store_true",
        help="Record and preserve higher-precision shared_expert weights in mixed checkpoints",
    )
    parser.add_argument("--workers", type=int, default=0, help="Parallel worker processes (0 = auto)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.source is None or args.output is None:
        parser.error("--source and --output are required unless --self-test is used")
    if not args.source.is_dir():
        parser.error(f"source directory does not exist: {args.source}")
    if args.scale_search < 0:
        parser.error("--scale-search must be >= 0")
    try:
        protected_layers = parse_protect_layers(args.protect_layers)
    except ValueError as exc:
        parser.error(str(exc))

    # Keep resolved source, but preserve output path without dereferencing non-existent leaf symlinks.
    manifest = repack(
        source=args.source.resolve(),
        output=args.output.expanduser().absolute(),
        mode=args.mode,
        hadamard=args.hadamard,
        chunk_rows=args.chunk_rows,
        scale_search=args.scale_search,
        symlink_unchanged_shards=args.symlink_unchanged_shards,
        protect_layers=protected_layers,
        protect_shared_expert=args.protect_shared_expert,
        workers=args.workers,
    )
    stats = manifest["stats"]
    manifest_path = resolve_manifest_path(args.output.expanduser().absolute())
    print(
        f"wrote {manifest_path}: {len(manifest['tensors'])} tensors, "
        f"{stats['bits_per_weight']:.3f} bpw, {stats['ratio_vs_fp8']:.2f}x vs FP8, {stats['ratio_vs_bf16']:.2f}x vs BF16",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
