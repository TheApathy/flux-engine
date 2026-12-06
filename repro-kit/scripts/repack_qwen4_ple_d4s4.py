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

Output
------
``<output>/ple-d4s4/manifest.json`` plus one safetensors shard per source PLE
tensor (``ple-<mode>-NNNN.safetensors``) holding ``codes`` (U8), ``scales``
(F8_E4M3) and ``global_scale`` (F32 [1]). Every shard's SHA-256 and byte size
are recorded in the manifest, which is written last (atomic rename).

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
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

D4S4_FORMAT_TAG = "qwen4-ple-d4s4-v1"
NVFP4_FORMAT_TAG = "qwen4-ple-nvfp4-v1"
MANIFEST_DIR = "ple-d4s4"
MANIFEST_NAME = "manifest.json"

D4S4_GROUP = 64
NVFP4_GROUP = 16
HADAMARD_BLOCK = 64
CODEBOOK_ENTRIES = 256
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
DEFAULT_SCALE_SEARCH = 3
# Vectors per nearest-neighbour matmul batch (256 MiB of f32 scores).
NN_BATCH_VECTORS = 1 << 18
QWEN4_35B_FP8_PLE_GIB = 19.1

PLE_WEIGHT_RE = re.compile(r"^(?P<prefix>.*\.ple\.ple_embedding\.ngram_embedding)(?:\.shard_(?P<shard>\d+))?\.weight$")

DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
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
    rms = np.sqrt(np.mean(groups.astype(np.float64) ** 2, axis=1))
    return (rms * D4S4_RMS_FACTOR).astype(np.float32)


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

    rms = np.sqrt(np.mean(groups.astype(np.float64) ** 2, axis=1)).astype(np.float32)
    amax = np.abs(groups).max(axis=1) if n_groups else np.empty(0, dtype=np.float32)
    base_rms = f32_to_e4m3(rms * np.float32(D4S4_RMS_FACTOR) / g).astype(np.int32)
    base_amax = f32_to_e4m3(amax / (np.float32(3.0) * g)).astype(np.int32)
    vectors = groups.reshape(n_groups, D4S4_GROUP // LATTICE_DIM, LATTICE_DIM)
    vec_f64 = vectors.astype(np.float64)

    best_err = np.full(n_groups, np.inf, dtype=np.float64)
    best_codes = np.zeros((n_groups, D4S4_GROUP // LATTICE_DIM), dtype=np.uint8)
    best_scale = np.zeros(n_groups, dtype=np.uint8)
    tested_bits = np.zeros((n_groups, 32), dtype=np.uint8)
    group_arange = np.arange(n_groups)

    # Shell 10 in D4_CODEBOOK keeps the first 87 of 192 lexicographic points (predominantly c0 <= 0),
    # so searching both +s (0x00) and -s (0x80) unlocks -D4_CODEBOOK at zero bit overhead.
    for sign_bit in (0, 0x80):
        sign_err = np.full(n_groups, np.inf, dtype=np.float64)
        sign_codes = np.zeros((n_groups, D4S4_GROUP // LATTICE_DIM), dtype=np.uint8)

        def eval_sign_mag(cand_mag: np.ndarray) -> None:
            sc_all = np.clip(cand_mag, 1, E4M3_MAX_CODE).astype(np.uint8) | np.uint8(sign_bit)
            byte_idx = sc_all >> 3
            bit_mask = np.uint8(1) << (sc_all & np.uint8(7))
            already = (tested_bits[group_arange, byte_idx] & bit_mask) != 0
            active = (rms > 0.0) & (~already)
            if not np.any(active):
                return
            act_idx = np.flatnonzero(active)
            sc = sc_all[act_idx]
            tested_bits[act_idx, sc >> 3] |= np.uint8(1) << (sc & np.uint8(7))
            s = FP8_E4M3_LUT[sc] * g
            normalized = (vectors[act_idx] / s[:, None, None]).reshape(-1, LATTICE_DIM)
            idx = _nearest_codewords(normalized).reshape(act_idx.shape[0], -1)
            recon = D4_CODEBOOK_F32[idx] * s[:, None, None]
            err = ((recon.astype(np.float64) - vec_f64[act_idx]) ** 2).sum(axis=(1, 2))
            s_better = err < sign_err[act_idx]
            if np.any(s_better):
                swin = act_idx[s_better]
                sign_err[swin] = err[s_better]
                sign_codes[swin] = idx[s_better]
            g_better = err < best_err[act_idx]
            if np.any(g_better):
                win = act_idx[g_better]
                best_err[win] = err[g_better]
                best_codes[win] = idx[g_better]
                best_scale[win] = sc[g_better]

        for delta in range(-scale_search, scale_search + 1):
            eval_sign_mag(base_rms + delta)
        eval_sign_mag(base_amax)
        eval_sign_mag(base_amax + 1)

        # Alternating MMSE least-squares refinement: s* = dot(y, c) / dot(c, c) snapped to E4M3.
        for _ in range(2):
            cb = D4_CODEBOOK_F32[sign_codes].astype(np.float64)
            num = (vec_f64 * cb).sum(axis=(1, 2))
            den = (cb**2).sum(axis=(1, 2))
            s_ls = np.abs(np.where(den > 0.0, num / den, 0.0)).astype(np.float32)
            ls_mag = np.clip(f32_to_e4m3(s_ls / g).astype(np.int32), 1, E4M3_MAX_CODE)
            eval_sign_mag(ls_mag - 1)
            eval_sign_mag(ls_mag)
            eval_sign_mag(ls_mag + 1)

    zero = rms == 0.0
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
# Mode dispatch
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


def write_safetensors(destination: Path, entries: list[tuple[str, str, list[int], bytes]], metadata: dict[str, str]) -> None:
    header: dict[str, Any] = {"__metadata__": metadata}
    offset = 0
    for name, dtype, shape, data in entries:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)
    tmp = destination.with_name(destination.name + ".partial")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, _, _, data in entries:
            f.write(data)
    os.replace(tmp, destination)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# Source discovery
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TensorRef:
    path: Path
    data_base: int
    info: dict[str, Any]


@dataclass(frozen=True)
class PleSource:
    name: str
    shard: int | None
    weight: TensorRef
    scale: TensorRef | None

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
        scale = None
        if ref.info["dtype"] == "F8_E4M3":
            for candidate in (f"{base}.weight_scale", f"{base}.weight_scale_inv", f"{match['prefix']}.weight_scale"):
                if candidate in index:
                    scale = index[candidate]
                    break
        shard = int(match["shard"]) if match["shard"] is not None else None
        sources.append(PleSource(name, shard, ref, scale))
    sources.sort(key=lambda s: (s.name.rsplit(".shard_", 1)[0], -1 if s.shard is None else s.shard))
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


# ─────────────────────────────────────────────────────────────────────────────
# Repack driver
# ─────────────────────────────────────────────────────────────────────────────


def resolve_manifest_dir(output: Path) -> Path:
    return output if output.name == MANIFEST_DIR else output / MANIFEST_DIR


def repack(
    source: Path,
    output: Path,
    mode: str = "d4s4",
    hadamard: int = HADAMARD_BLOCK,
    chunk_rows: int = 65536,
    scale_search: int = DEFAULT_SCALE_SEARCH,
    verbose: bool = True,
) -> dict[str, Any]:
    """Repack every PLE table in ``source`` and return the written manifest."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if hadamard not in (0, HADAMARD_BLOCK):
        raise ValueError(f"--hadamard must be 0 or 64, got {hadamard}")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    spec = MODES[mode]
    sources = discover_ple_sources(index_checkpoint(source))
    if not sources:
        raise ValueError(f"no *.ple.ple_embedding.ngram_embedding[.shard_N].weight tensors in {source}")
    out_dir = resolve_manifest_dir(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors = []
    totals = {"logical_params": 0, "source_bytes": 0, "packed_bytes": 0}
    for ordinal, src in enumerate(sources):
        width = src.width
        wp = spec.padded(width, hadamard)
        reference = max((chunk_reference_scale(mode, x, hadamard) for _, x in iter_source_chunks(src, chunk_rows)), default=0.0)
        global_scale = global_scale_for(mode, reference)
        codes = np.empty((src.rows, wp // spec.cols_per_code_byte), dtype=np.uint8)
        scales = np.empty((src.rows, wp // spec.group), dtype=np.uint8)
        for start, x in iter_source_chunks(src, chunk_rows):
            c, s = quantize(mode, x, global_scale, hadamard, scale_search)
            codes[start : start + x.shape[0]] = c
            scales[start : start + x.shape[0]] = s
        file_name = f"ple-{mode}-{ordinal:04d}.safetensors"
        path = out_dir / file_name
        write_safetensors(
            path,
            [
                ("codes", "U8", list(codes.shape), codes.tobytes()),
                ("scales", "F8_E4M3", list(scales.shape), scales.tobytes()),
                ("global_scale", "F32", [1], np.array([global_scale], dtype=np.float32).tobytes()),
            ],
            {"format": spec.format_tag, "source_name": src.name, "hadamard": str(hadamard)},
        )
        packed = codes.nbytes + scales.nbytes + 4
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
            print(f"[{ordinal + 1}/{len(sources)}] {src.name} -> {file_name} ({src.rows}x{width}, global={global_scale:.6g})", flush=True)

    params = totals["logical_params"]
    manifest = {
        "format": spec.format_tag,
        "mode": mode,
        "hadamard": hadamard,
        "group_size": spec.group,
        "codebook": {"lattice": "D4", "entries": CODEBOOK_ENTRIES, "sha256": codebook_sha256()} if mode == "d4s4" else None,
        "tensors": tensors,
        "stats": {
            **totals,
            "bits_per_weight": 8.0 * totals["packed_bytes"] / params,
            "ratio_vs_fp8": params / totals["packed_bytes"],
            "ratio_vs_bf16": 2.0 * params / totals["packed_bytes"],
            "projected_qwen4_35b_resident_gib": projected_resident_gib(mode),
        },
    }
    tmp = out_dir / (MANIFEST_NAME + ".partial")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out_dir / MANIFEST_NAME)
    return manifest


def load_packed(manifest_dir: Path, entry: dict[str, Any], verify: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    path = manifest_dir / entry["file"]
    if verify and sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{path}: SHA-256 mismatch")
    header, base = read_safetensors_header(path)
    raw = path.read_bytes()

    def tensor(name: str, dtype: np.dtype) -> np.ndarray:
        info = header[name]
        b, e = info["data_offsets"]
        return np.frombuffer(raw[base + b : base + e], dtype=dtype).reshape(info["shape"])

    return tensor("codes", np.uint8), tensor("scales", np.uint8), float(tensor("global_scale", np.float32)[0])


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
    codes = ((np.arange(wp // spec.cols_per_code_byte, dtype=np.uint32)[None, :] * 37 + r * 11 + 5) % 256).astype(np.uint8)
    scales = ((np.arange(wp // spec.group, dtype=np.uint32)[None, :] * 13 + r * 7 + 40) % 120 + 1).astype(np.uint8)
    values = dequantize(mode, codes, scales, 0.0123, width, hadamard)
    return f32_to_bf16_bits(values).astype("<u2").tobytes()


def write_synthetic_checkpoint(directory: Path, rows: int = 2048, width: int = 128) -> dict[str, np.ndarray]:
    """Write a 2-shard Qwen4-style checkpoint (FP8+scale shard, BF16 shard)."""
    prefix = "model.language_model.layers.2.ple.ple_embedding.ngram_embedding"
    x0 = heavy_tailed_table(rows, width, 40)
    x1 = heavy_tailed_table(rows, width, 41)
    fp8_scale = np.float32(np.abs(x0).max() / E4M3_MAX)
    q0 = f32_to_e4m3(x0 / fp8_scale)
    ref0 = FP8_E4M3_LUT[q0] * fp8_scale
    bf16 = f32_to_bf16_bits(x1)
    ref1 = (bf16.astype(np.uint32) << 16).view(np.float32)
    write_safetensors(
        directory / "model-00001-of-00001.safetensors",
        [
            (f"{prefix}.shard_0.weight", "F8_E4M3", [rows, width], q0.tobytes()),
            (f"{prefix}.shard_0.weight_scale", "F32", [], np.array([fp8_scale], dtype=np.float32).tobytes()),
            (f"{prefix}.shard_1.weight", "BF16", [rows, width], bf16.tobytes()),
            ("model.language_model.layers.2.ple.key_proj.weight", "BF16", [4, 4], np.zeros(16, dtype=np.uint16).tobytes()),
        ],
        {"format": "pt"},
    )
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
            manifest = repack(src, out, mode=mode, hadamard=hadamard, chunk_rows=700, verbose=False)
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
    parser.add_argument("--output", type=Path, help="Destination root (manifest goes to OUTPUT/ple-d4s4/)")
    parser.add_argument("--mode", choices=sorted(MODES), default="d4s4")
    parser.add_argument("--hadamard", type=int, choices=(0, HADAMARD_BLOCK), default=HADAMARD_BLOCK)
    parser.add_argument("--chunk-rows", type=int, default=65536)
    parser.add_argument("--scale-search", type=int, default=DEFAULT_SCALE_SEARCH, help="E4M3 scale-code search radius (d4s4)")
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
    manifest = repack(args.source.resolve(), args.output.resolve(), args.mode, args.hadamard, args.chunk_rows, args.scale_search)
    stats = manifest["stats"]
    print(
        f"wrote {resolve_manifest_dir(args.output) / MANIFEST_NAME}: {len(manifest['tensors'])} tensors, "
        f"{stats['bits_per_weight']:.3f} bpw, {stats['ratio_vs_fp8']:.2f}x vs FP8, {stats['ratio_vs_bf16']:.2f}x vs BF16",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
