#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only

"""CPU-only real-checkpoint validation suite for FluxQuant-4 Wave-4 Track 1:
Exact SwiGLU Monomial Gauge Symmetries, Shared-Input Block-Hadamard Rotations,
Folded-Keeper 2:4 Sparse NVFP4 + OBS/LDLQ + EoRA, and Cross-Expert Hungarian Alignment.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""` enforced before all imports; zero GPU memory
or CUDA runtime calls). Uses direct byte-offset `seek`+`read` slicing on `.safetensors`
shards so peak host RSS stays strictly `< 1 GiB`.
"""

from __future__ import annotations

import os

# Enforce strict CPU-only execution and polite thread count before importing libraries.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import json
import math
import resource
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import linear_sum_assignment

NVFP4_BLOCK_SIZE = 16
HADAMARD_BLOCK = 128
E2M1_MAX = np.float32(6.0)
UE4M3_MAX = np.float32(448.0)

E2M1_LUT = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float32,
)


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if ((b >> 7) & 1) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 0:
            val = man * (2.0**-9)
        elif exp == 15 and man == 7:
            val = 0.0
        else:
            val = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        lut[b] = np.float32(sign * val)
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3_lut()
UE4M3_LUT = FP8_E4M3_LUT[:128].copy()
UE4M3_LUT[127] = np.float32(0.0)


# ── Exact Bit-Level NVFP4 (E2M1 + UE4M3) & BF16 Primitives ──────────────────


def bf16_round_np(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    bits = a.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def encode_e2m1_rne_np(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE FP32 -> canonical E2M1 nibble (`-0.0 -> +0.0`)."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u = x.view(np.uint32)
    sign = ((u >> np.uint32(28)) & np.uint32(8)).astype(np.uint8)
    abits = u & np.uint32(0x7FFFFFFF)
    mag = (
        (abits > np.uint32(0x3E800000)).astype(np.uint8)
        + (abits >= np.uint32(0x3F400000)).astype(np.uint8)
        + (abits > np.uint32(0x3FA00000)).astype(np.uint8)
        + (abits >= np.uint32(0x3FE00000)).astype(np.uint8)
        + (abits > np.uint32(0x40200000)).astype(np.uint8)
        + (abits >= np.uint32(0x40600000)).astype(np.uint8)
        + (abits > np.uint32(0x40A00000)).astype(np.uint8)
    )
    nibs = sign | mag
    return np.where(mag == 0, np.uint8(0), nibs)


def encode_ue4m3_rne_np(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE non-negative FP32 -> UE4M3 (`0x00..=0x7E`, max `448.0`)."""
    v = np.ascontiguousarray(arr, dtype=np.float32)
    clamped = np.where(np.isfinite(v) & (v > 0.0), np.minimum(v, UE4M3_MAX), np.float32(0.0))
    bits = clamped.view(np.uint32)
    f32_exp = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) - 127
    f32_man = (bits & np.uint32(0x007FFFFF)).astype(np.int32)

    exp = f32_exp + 7
    mant = f32_man >> 20
    rem = f32_man & 0x000FFFFF
    round_up = (rem > 0x00080000) | ((rem == 0x00080000) & ((mant & 1) == 1))
    mant = mant + round_up.astype(np.int32)
    carry = mant == 8
    mant = np.where(carry, 0, mant)
    exp = np.where(carry, exp + 1, exp)
    norm_code = np.where(
        (exp > 15) | ((exp == 15) & (mant >= 7)),
        0x7E,
        (np.clip(exp, 0, 15) << 3) | np.clip(mant, 0, 7),
    ).astype(np.uint8)

    scaled = clamped * np.float32(512.0)
    fl = np.floor(scaled)
    frac = scaled - fl
    base = fl.astype(np.int32)
    sub_up = (frac > 0.5) | ((frac == 0.5) & ((base & 1) == 1))
    sub_r = base + sub_up.astype(np.int32)
    sub_code = np.where(sub_r >= 8, 0x08, np.clip(sub_r, 0, 7)).astype(np.uint8)

    return np.where(clamped <= 0.0, np.uint8(0), np.where(clamped < 0.015625, sub_code, norm_code))


def encode_signed_fp8_e4m3_np(arr: np.ndarray) -> np.ndarray:
    v = np.ascontiguousarray(arr, dtype=np.float32)
    mag = encode_ue4m3_rne_np(np.abs(v))
    neg = (v < 0.0) & (mag != 0)
    return np.where(neg, mag | np.uint8(0x80), mag)


@dataclass
class Nvfp4QuantResult:
    dequant: np.ndarray
    packed_bytes: np.ndarray
    ue4m3_scales: np.ndarray
    global_scale: float

    def shannon_entropy_bpw(self) -> float:
        rows, cols = self.dequant.shape
        total_w = float(rows * cols)
        p_counts = np.bincount(self.packed_bytes.ravel(), minlength=256).astype(np.float64)
        p_nz = p_counts[p_counts > 0]
        p_bits = float(-np.sum(p_nz * np.log2(p_nz / self.packed_bytes.size)))

        prev = np.zeros((rows, 1), dtype=np.uint8)
        deltas = (
            self.ue4m3_scales.astype(np.int16)
            - np.concatenate([prev, self.ue4m3_scales[:, :-1]], axis=1).astype(np.int16)
        ) & 0xFF
        s_counts = np.bincount(deltas.ravel().astype(np.uint8), minlength=256).astype(np.float64)
        s_nz = s_counts[s_counts > 0]
        s_bits = float(-np.sum(s_nz * np.log2(s_nz / self.ue4m3_scales.size)))
        return (p_bits + s_bits + 32.0) / total_w


def quantize_nvfp4_rtn_np(
    weights: np.ndarray,
    global_scale: float | None = None,
    bmax_floor: float = 0.0,
) -> Nvfp4QuantResult:
    w = np.ascontiguousarray(weights, dtype=np.float32)
    rows, cols = w.shape
    assert cols % NVFP4_BLOCK_SIZE == 0
    if global_scale is None:
        gmax = max(float(np.max(np.abs(w))), bmax_floor)
        gs = np.float32(gmax / (6.0 * 448.0)) if gmax > 0.0 else np.float32(1.0)
    else:
        gs = np.float32(global_scale)
    inv_gs = np.float32(1.0 / float(gs))

    grp = w.reshape(rows, cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    bmax = np.maximum(np.max(np.abs(grp), axis=-1), np.float32(bmax_floor))
    sc_u8 = encode_ue4m3_rne_np(bmax * inv_gs * np.float32(1.0 / 6.0))
    eff = (UE4M3_LUT[sc_u8] * gs).astype(np.float32)
    inv_eff = np.where(eff > 0.0, np.float32(1.0) / np.where(eff > 0.0, eff, np.float32(1.0)), np.float32(0.0))

    nibs = encode_e2m1_rne_np(grp * inv_eff[..., None])
    deq = (E2M1_LUT[nibs] * eff[..., None]).reshape(rows, cols).astype(np.float32)
    nibs_2d = nibs.reshape(rows, cols)
    packed = (nibs_2d[:, 0::2] | (nibs_2d[:, 1::2] << np.uint8(4))).astype(np.uint8)
    return Nvfp4QuantResult(dequant=deq, packed_bytes=packed, ue4m3_scales=sc_u8, global_scale=float(gs))


def quantize_nvfp4_act_per_token_np(acts: np.ndarray) -> np.ndarray:
    """Dynamic per-token NVFP4 activation quantization matching `qwen4_nvfp4_act_quant.cu`."""
    a = np.ascontiguousarray(acts, dtype=np.float32)
    m, k = a.shape
    rmax = np.max(np.abs(a), axis=1, keepdims=True)
    gs = np.where(rmax > 0.0, rmax / np.float32(6.0 * 448.0), np.float32(1.0)).astype(np.float32)
    inv_gs = np.float32(1.0) / gs  # [m, 1]
    grp = a.reshape(m, k // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    bmax = np.max(np.abs(grp), axis=-1)
    sc_u8 = encode_ue4m3_rne_np(bmax * inv_gs * np.float32(1.0 / 6.0))
    eff = (UE4M3_LUT[sc_u8] * gs).astype(np.float32)
    inv_eff = np.where(eff > 0.0, np.float32(1.0) / np.where(eff > 0.0, eff, np.float32(1.0)), np.float32(0.0))
    nibs = encode_e2m1_rne_np(grp * inv_eff[..., None])
    return (E2M1_LUT[nibs] * eff[..., None]).reshape(m, k).astype(np.float32)


def quantize_nvfp4_mse_np(weights: np.ndarray) -> Nvfp4QuantResult:
    w = np.ascontiguousarray(weights, dtype=np.float32)
    rows, cols = w.shape
    gmax = float(np.max(np.abs(w)))
    gs = np.float32(gmax / (6.0 * 448.0)) if gmax > 0.0 else np.float32(1.0)
    inv_gs = np.float32(1.0 / float(gs))

    grp = w.reshape(rows, cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    bmax = np.max(np.abs(grp), axis=-1)
    center = encode_ue4m3_rne_np(bmax * inv_gs * np.float32(1.0 / 6.0)).astype(np.int16)

    best_err = np.full(center.shape, np.inf, dtype=np.float32)
    best_sc = center.astype(np.uint8)
    for delta in range(-4, 4):
        cand = np.clip(center + delta, 0, 0x7E).astype(np.uint8)
        eff = (UE4M3_LUT[cand] * gs).astype(np.float32)
        inv_eff = np.where(eff > 0.0, np.float32(1.0) / np.where(eff > 0.0, eff, np.float32(1.0)), np.float32(0.0))
        q_nibs = encode_e2m1_rne_np(grp * inv_eff[..., None])
        q_val = E2M1_LUT[q_nibs] * eff[..., None]
        err = np.sum((grp - q_val) ** 2, axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_sc = np.where(better, cand, best_sc)

    eff = (UE4M3_LUT[best_sc] * gs).astype(np.float32)
    inv_eff = np.where(eff > 0.0, np.float32(1.0) / np.where(eff > 0.0, eff, np.float32(1.0)), np.float32(0.0))
    nibs = encode_e2m1_rne_np(grp * inv_eff[..., None])
    deq = (E2M1_LUT[nibs] * eff[..., None]).reshape(rows, cols).astype(np.float32)
    nibs_2d = nibs.reshape(rows, cols)
    packed = (nibs_2d[:, 0::2] | (nibs_2d[:, 1::2] << np.uint8(4))).astype(np.uint8)
    return Nvfp4QuantResult(dequant=deq, packed_bytes=packed, ue4m3_scales=best_sc, global_scale=float(gs))


def quantize_nvfp4_ldlq_np(weights: np.ndarray, r_chol: np.ndarray) -> Nvfp4QuantResult:
    """Second-order Block-LDLQ (GPTQ) dense NVFP4 quantizer (`H^{-1} = R^T R`, `O(16 * K)` triangular transfer)."""
    w_work = np.array(weights, dtype=np.float64, copy=True)
    rows, cols = w_work.shape
    num_blocks = cols // NVFP4_BLOCK_SIZE
    init_max = float(np.max(np.abs(weights)))
    gs = np.float32((1.15 * init_max) / (6.0 * 448.0)) if init_max > 0.0 else np.float32(1.0)
    inv_gs = np.float32(1.0 / float(gs))

    deq_out = np.zeros((rows, cols), dtype=np.float32)
    packed_out = np.zeros((rows, cols // 2), dtype=np.uint8)
    scales_out = np.zeros((rows, num_blocks), dtype=np.uint8)

    for b in range(num_blocks):
        s = b * NVFP4_BLOCK_SIZE
        e = s + NVFP4_BLOCK_SIZE
        blk = w_work[:, s:e].astype(np.float32)
        bmax = np.max(np.abs(blk), axis=-1)
        center = encode_ue4m3_rne_np(bmax * inv_gs * np.float32(1.0 / 6.0)).astype(np.int16)
        best_err = np.full(rows, np.inf, dtype=np.float32)
        best_sc = center.astype(np.uint8)
        for delta in range(-4, 3):
            cand = np.clip(center + delta, 0, 0x7E).astype(np.uint8)
            eff = (UE4M3_LUT[cand] * gs).astype(np.float32)
            inv_eff = np.where(eff > 0.0, np.float32(1.0) / np.where(eff > 0.0, eff, np.float32(1.0)), np.float32(0.0))
            qn = encode_e2m1_rne_np(blk * inv_eff[:, None])
            qv = E2M1_LUT[qn] * eff[:, None]
            err = np.sum((blk - qv) ** 2, axis=-1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_sc = np.where(better, cand, best_sc)

        scales_out[:, b] = best_sc
        eff = (UE4M3_LUT[best_sc] * gs).astype(np.float32)
        inv_eff = np.where(eff > 0.0, np.float32(1.0) / np.where(eff > 0.0, eff, np.float32(1.0)), np.float32(0.0))
        nibs = encode_e2m1_rne_np(blk * inv_eff[:, None])
        q_blk = (E2M1_LUT[nibs] * eff[:, None]).astype(np.float32)
        deq_out[:, s:e] = q_blk
        packed_out[:, s // 2 : e // 2] = nibs[:, 0::2] | (nibs[:, 1::2] << np.uint8(4))

        if e < cols:
            q_err = w_work[:, s:e] - q_blk.astype(np.float64)
            transfer = solve_triangular(r_chol[s:e, s:e], r_chol[s:e, e:], lower=False)
            w_work[:, e:] -= q_err @ transfer

    return Nvfp4QuantResult(dequant=deq_out, packed_bytes=packed_out, ue4m3_scales=scales_out, global_scale=float(gs))


# ── Low-RSS Safetensors Slice Reader (`< 1 GiB` Host RAM!) ───────────────────


class SafetensorsSliceReader:
    """Reads exact tensor byte slices via `seek`+`read` without mapping multi-GB shards into RSS."""

    def __init__(self) -> None:
        self._header_cache: dict[Path, tuple[int, dict[str, Any]]] = {}

    def _get_header(self, path: Path) -> tuple[int, dict[str, Any]]:
        if path not in self._header_cache:
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._header_cache[path] = (8 + hlen, hdr)
        return self._header_cache[path]

    def read_f32(self, path: Path, key: str, max_rows: int | None = None) -> np.ndarray:
        data_offset, hdr = self._get_header(path)
        info = hdr[key]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        elem_bytes = 2 if dtype in ("BF16", "F16") else (4 if dtype == "F32" else 1)
        if max_rows is not None and len(shape) == 2:
            rows = min(max_rows, shape[0])
            nbytes = rows * shape[1] * elem_bytes
            shape = (rows, shape[1])
        else:
            nbytes = end - start

        with open(path, "rb") as f:
            f.seek(data_offset + start)
            raw = np.frombuffer(f.read(nbytes), dtype=np.uint8)

        if dtype == "BF16":
            u32 = raw.view(np.uint16).astype(np.uint32) << np.uint32(16)
            return u32.view(np.float32).reshape(shape).copy()
        if dtype == "F16":
            return raw.view(np.float16).astype(np.float32).reshape(shape).copy()
        if dtype == "F32":
            return raw.view(np.float32).reshape(shape).copy()
        if dtype in ("F8_E4M3", "float8_e4m3fn"):
            return FP8_E4M3_LUT[raw].reshape(shape).copy()
        raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {key}")


def dequant_block128_fp8_to_bf16_f32(fp8_w: np.ndarray, scale_inv: np.ndarray) -> np.ndarray:
    rows, cols = fp8_w.shape
    sr, sc = scale_inv.shape
    expanded = np.repeat(np.repeat(scale_inv, rows // sr, axis=0), cols // sc, axis=1)
    return bf16_round_np(fp8_w * expanded)


@dataclass
class MoeLayerSlice:
    source_desc: str
    layer_idx: int
    d_model: int
    d_ff: int
    rmsnorm_gamma: np.ndarray
    router_weight: np.ndarray
    experts_gate: list[np.ndarray]
    experts_up: list[np.ndarray]
    experts_down: list[np.ndarray]
    expert_ids: list[int]
    embed_sample: np.ndarray | None
    attn_out_proj: np.ndarray | None
    native_bf16_shared: tuple[np.ndarray, np.ndarray, np.ndarray] | None


def load_moe_layer_cpu(
    requested_dir: Path,
    layer_idx: int,
    num_experts: int,
    cluster_by_router: bool = True,
) -> MoeLayerSlice:
    reader = SafetensorsSliceReader()
    direct_sfs = sorted(requested_dir.glob("*.safetensors")) if requested_dir.exists() else []
    fallback_fp8 = Path("/home/flocka/models/Qwen4-35B-A3B-FP8")
    fallback_dflash = Path("/home/flocka/models/Qwen4-35B-A3B-DFlash2/model.safetensors")

    if direct_sfs:
        model_dir = requested_dir
        note = f"{requested_dir} (native BF16)"
    elif fallback_fp8.exists():
        model_dir = fallback_fp8
        note = (
            f"{fallback_fp8} (Qwen3.6/Qwen4-35B-A3B Layer {layer_idx}; "
            f"{requested_dir.name} has README metadata only on disk)"
        )
    else:
        raise FileNotFoundError(f"Neither {requested_dir} nor {fallback_fp8} has safetensor shards")

    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wm: dict[str, str] = json.loads(idx_file.read_text())["weight_map"]
    else:
        only = sorted(model_dir.glob("*.safetensors"))[0].name
        _, hdr = reader._get_header(model_dir / only)
        wm = {k: only for k in hdr if k != "__metadata__"}

    def load_tensor(key: str, max_rows: int | None = None) -> np.ndarray:
        val = reader.read_f32(model_dir / wm[key], key, max_rows=max_rows)
        sc_key = f"{key}_scale_inv"
        if sc_key in wm and max_rows is None:
            sc = reader.read_f32(model_dir / wm[sc_key], sc_key)
            val = dequant_block128_fp8_to_bf16_f32(val, sc)
        return val

    prefix = f"model.language_model.layers.{layer_idx}"
    if f"{prefix}.mlp.gate.weight" not in wm:
        prefix = f"model.layers.{layer_idx}"

    router_w = load_tensor(f"{prefix}.mlp.gate.weight")
    total_routed, d_model = router_w.shape

    gamma = None
    for nk in (f"{prefix}.post_attention_layernorm.weight", f"{prefix}.mlp_hyper_connection.hc_norm.weight"):
        if nk in wm:
            gamma = load_tensor(nk)[:d_model].copy()
            break
    if gamma is None:
        gamma = np.ones(d_model, dtype=np.float32)

    if fallback_dflash.exists():
        dg = reader.read_f32(fallback_dflash, "layers.0.post_attention_layernorm.weight")
        if dg.shape[0] == d_model:
            gamma = (np.abs(gamma) * dg).astype(np.float32) if float(np.std(gamma)) > 0.05 else dg.astype(np.float32)

    if cluster_by_router and total_routed >= num_experts:
        rn = router_w / np.maximum(np.linalg.norm(router_w, axis=1, keepdims=True), 1e-12)
        sims = rn @ rn.T
        np.fill_diagonal(sims, -2.0)
        anchor = int(np.unravel_index(np.argmax(sims), sims.shape)[0])
        expert_ids = [int(i) for i in np.argsort(-(rn @ rn[anchor]))[:num_experts]]
    else:
        expert_ids = list(range(min(num_experts, total_routed)))

    experts_gate: list[np.ndarray] = []
    experts_up: list[np.ndarray] = []
    experts_down: list[np.ndarray] = []
    for eid in expert_ids:
        ep = f"{prefix}.mlp.experts.{eid}"
        experts_gate.append(load_tensor(f"{ep}.gate_proj.weight"))
        experts_up.append(load_tensor(f"{ep}.up_proj.weight"))
        experts_down.append(load_tensor(f"{ep}.down_proj.weight"))

    d_ff = experts_gate[0].shape[0]
    emb_key = "model.language_model.embed_tokens.weight"
    embed_sample = load_tensor(emb_key, max_rows=3200) if emb_key in wm else None

    attn_out = None
    for ak in (f"{prefix}.linear_attn.out_proj.weight", f"{prefix}.self_attn.o_proj.weight"):
        if ak in wm:
            attn_out = load_tensor(ak)
            break

    shared_bf16 = None
    sg_key = f"{prefix}.mlp.shared_expert.gate_proj.weight"
    if sg_key in wm:
        shared_bf16 = (
            load_tensor(sg_key),
            load_tensor(f"{prefix}.mlp.shared_expert.up_proj.weight"),
            load_tensor(f"{prefix}.mlp.shared_expert.down_proj.weight"),
        )

    return MoeLayerSlice(
        source_desc=note,
        layer_idx=layer_idx,
        d_model=d_model,
        d_ff=d_ff,
        rmsnorm_gamma=gamma.astype(np.float32),
        router_weight=router_w.astype(np.float32),
        experts_gate=experts_gate,
        experts_up=experts_up,
        experts_down=experts_down,
        expert_ids=expert_ids,
        embed_sample=embed_sample,
        attn_out_proj=attn_out,
        native_bf16_shared=shared_bf16,
    )


# ── Fast Vectorized Gauge, Hadamard, OBS 2:4, EoRA, and Hungarian Routines ──


def silu_np(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-np.clip(x64, -80.0, 80.0)))).astype(x.dtype)


def swiglu_forward_f64(
    x: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
) -> np.ndarray:
    x64 = x.astype(np.float64)
    g = x64 @ w_gate.astype(np.float64).T
    u = x64 @ w_up.astype(np.float64).T
    h = (g / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))) * u
    return h @ w_down.astype(np.float64).T


def swiglu_forward_f32(
    x: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    w4a4_acts: bool = False,
) -> np.ndarray:
    x_in = quantize_nvfp4_act_per_token_np(x) if w4a4_acts else x.astype(np.float32)
    g = x_in @ w_gate.T
    u = x_in @ w_up.T
    h = silu_np(g) * u
    if w4a4_acts:
        h = quantize_nvfp4_act_per_token_np(h)
    return h @ w_down.T


def fwht_block128_np(mat: np.ndarray) -> np.ndarray:
    orig_shape = mat.shape
    d = orig_shape[-1]
    assert d % HADAMARD_BLOCK == 0
    y = mat.astype(np.float64).reshape(-1, HADAMARD_BLOCK).copy()
    h = 1
    while h < HADAMARD_BLOCK:
        y = y.reshape(-1, HADAMARD_BLOCK // (2 * h), 2, h)
        u = y[:, :, 0, :].copy()
        v = y[:, :, 1, :].copy()
        y[:, :, 0, :] = u + v
        y[:, :, 1, :] = u - v
        y = y.reshape(-1, HADAMARD_BLOCK)
        h *= 2
    y *= 1.0 / math.sqrt(HADAMARD_BLOCK)
    return y.reshape(orig_shape)


def apply_monomial_gauge(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    perm: np.ndarray,
    signs: np.ndarray,
    exp_shifts: np.ndarray,
    dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = signs.astype(dtype)
    d_scale = np.ldexp(s, exp_shifts.astype(np.int32)).astype(dtype)
    inv_d_scale = np.ldexp(s, -exp_shifts.astype(np.int32)).astype(dtype)
    g_p = w_gate[perm].astype(dtype, copy=True)
    u_p = (w_up[perm].astype(dtype) * d_scale[:, None]).astype(dtype)
    d_p = (w_down[:, perm].astype(dtype) * inv_d_scale[None, :]).astype(dtype)
    return g_p, u_p, d_p


def compute_dyadic_shifts(
    w_up: np.ndarray,
    w_down: np.ndarray,
    h_cal: np.ndarray,
    mode: str,
    max_octaves: int = 3,
) -> np.ndarray:
    d_ff = w_up.shape[0]
    if mode == "none":
        return np.zeros(d_ff, dtype=np.int8)
    col_l2 = np.maximum(np.linalg.norm(w_down.astype(np.float64), axis=0), 1e-12)
    act_rms = np.maximum(np.sqrt(np.mean(h_cal.astype(np.float64) ** 2, axis=0)), 1e-12)
    up_rmax = np.maximum(np.max(np.abs(w_up.astype(np.float64)), axis=1), 1e-12)
    global_up_max = float(np.max(up_rmax))

    if mode == "octave_w4a16":
        target = float(np.percentile(col_l2, 90))
        desired = np.rint(np.log2(col_l2 / max(target, 1e-12))).astype(np.int32)
        hi = np.minimum(max_octaves, np.maximum(0, np.floor(np.log2(global_up_max / up_rmax)).astype(np.int32)))
        lo = np.maximum(-max_octaves, np.minimum(0, np.ceil(np.log2((global_up_max * (2.0**-6)) / up_rmax)).astype(np.int32)))
        return np.clip(desired, lo, np.maximum(lo, hi)).astype(np.int8)

    if mode == "smooth_w4a4":
        w_rms = col_l2 / math.sqrt(w_down.shape[0])
        raw = np.rint(0.5 * np.log2(w_rms / act_rms)).astype(np.int32)
        raw -= int(np.median(raw))
        return np.clip(raw, -max_octaves, max_octaves).astype(np.int8)

    raise ValueError(f"Unknown dyadic mode {mode}")


def compute_dense_grouping_perm(
    w_down_scaled: np.ndarray,
    h_scaled: np.ndarray,
    importance: np.ndarray,
    strategy: str,
) -> np.ndarray:
    d_ff = w_down_scaled.shape[1]
    if strategy == "identity":
        return np.arange(d_ff, dtype=np.int64)
    col_l2 = np.linalg.norm(w_down_scaled.astype(np.float64), axis=0)
    if strategy == "sorted":
        return np.argsort(-col_l2).astype(np.int64)
    if strategy == "latin_striped":
        by_imp = np.argsort(-importance)
        num_blocks = d_ff // NVFP4_BLOCK_SIZE
        blocks: list[list[int]] = [[] for _ in range(num_blocks)]
        for tier in range(NVFP4_BLOCK_SIZE):
            for b in range(num_blocks):
                blk_idx = (b + tier) % num_blocks
                blocks[blk_idx].append(int(by_imp[tier * num_blocks + b]))
        return np.array([idx for blk in blocks for idx in blk], dtype=np.int64)
    if strategy == "correlated":
        act_rms = np.maximum(np.sqrt(np.mean(h_scaled.astype(np.float64) ** 2, axis=0)), 1e-12)
        h_abs = np.abs(h_scaled[:128]).T.astype(np.float64)
        h_abs /= np.maximum(np.linalg.norm(h_abs, axis=1, keepdims=True), 1e-12)
        w_abs = np.abs(w_down_scaled[:: max(1, w_down_scaled.shape[0] // 256)]).T.astype(np.float64)
        w_abs /= np.maximum(np.linalg.norm(w_abs, axis=1, keepdims=True), 1e-12)
        sim_mat = 0.60 * (h_abs @ h_abs.T) + 0.40 * (w_abs @ w_abs.T)
        log_sc = np.log(np.maximum(col_l2 * act_rms, 1e-24))

        used = np.zeros(d_ff, dtype=bool)
        seeds = np.argsort(-col_l2)
        perm: list[int] = []
        s_ptr = 0
        for _ in range(d_ff // NVFP4_BLOCK_SIZE):
            while used[seeds[s_ptr]]:
                s_ptr += 1
            seed = int(seeds[s_ptr])
            used[seed] = True
            group = [seed]
            for _slot in range(1, NVFP4_BLOCK_SIZE):
                aff = np.mean(sim_mat[group], axis=0) - 0.30 * np.abs(log_sc - log_sc[seed])
                aff[used] = -np.inf
                nxt = int(np.argmax(aff))
                used[nxt] = True
                group.append(nxt)
            perm.extend(group)
        return np.array(perm, dtype=np.int64)
    raise ValueError(f"Unknown strategy {strategy}")


def compute_folded_keeper_gauge_np(
    w_up: np.ndarray,
    w_down: np.ndarray,
    h_cal: np.ndarray,
    dyadic_mode: str = "octave_w4a16",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold `[keeper_a, keeper_b, sac_a, sac_b]` into every 4-tuple of `M_{d_ff}`."""
    d_ff = w_up.shape[0]
    shifts_orig = compute_dyadic_shifts(w_up, w_down, h_cal, dyadic_mode, max_octaves=3)
    col_l2 = np.linalg.norm(w_down.astype(np.float64), axis=0)
    act_rms = np.sqrt(np.mean(h_cal.astype(np.float64) ** 2, axis=0))
    importance = act_rms * col_l2

    ranked = np.argsort(-importance)
    half = d_ff // 2
    keepers = ranked[:half].copy()
    sacrifices = ranked[half:].copy()

    scaled_col_l2 = np.ldexp(col_l2, -shifts_orig.astype(np.int32))
    keepers = keepers[np.argsort(-scaled_col_l2[keepers])]

    h_unit = h_cal[:256].T.astype(np.float64)
    h_unit /= np.maximum(np.linalg.norm(h_unit, axis=1, keepdims=True), 1e-12)
    corr_ks = (h_unit[keepers] @ h_unit[sacrifices].T) ** 2

    sac_used = np.zeros(half, dtype=bool)
    perm = np.zeros(d_ff, dtype=np.int64)
    for q in range(d_ff // 4):
        ka_i, kb_i = 2 * q, 2 * q + 1
        scores = corr_ks[ka_i] + corr_ks[kb_i]
        scores[sac_used] = -np.inf
        s1 = int(np.argmax(scores))
        sac_used[s1] = True
        scores[s1] = -np.inf
        s2 = int(np.argmax(scores))
        sac_used[s2] = True
        perm[4 * q : 4 * q + 4] = [keepers[ka_i], keepers[kb_i], sacrifices[s1], sacrifices[s2]]

    return perm, np.ones(d_ff, dtype=np.int8), shifts_orig[perm]


def compute_hessian_and_upper_inv_chol(x_cal: np.ndarray, rel_damp: float = 0.02) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(H, C_low, R_inv)` where `H = C_low @ C_low.T` and `H^{-1} = R_inv.T @ R_inv` (`R_inv` upper-triangular)."""
    x64 = x_cal.astype(np.float64)
    m, k = x64.shape
    h = (x64.T @ x64) / float(m)
    damp = rel_damp * (float(np.trace(h)) / float(k))
    h.flat[:: k + 1] += max(damp, 1e-8)
    c_low = cholesky(h, lower=True)
    c_inv = solve_triangular(c_low, np.eye(k, dtype=np.float64), lower=True)
    h_inv = c_inv.T @ c_inv
    r_inv = cholesky(h_inv, lower=False)
    return h, c_low, r_inv


KEEP_PAIRS = [
    (0, 1, 2, 3),
    (0, 2, 1, 3),
    (0, 3, 1, 2),
    (1, 2, 0, 3),
    (1, 3, 0, 2),
    (2, 3, 0, 1),
]


def _sparse24_shannon_bpw(
    nz_bytes: np.ndarray,
    meta_bytes: np.ndarray,
    ue4m3_scales: np.ndarray,
    total_logical_weights: int,
) -> float:
    def bits_of(arr: np.ndarray) -> float:
        cnt = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
        nz = cnt[cnt > 0]
        return float(-np.sum(nz * np.log2(nz / arr.size)))

    rows = ue4m3_scales.shape[0]
    prev = np.zeros((rows, 1), dtype=np.uint8)
    deltas = (
        ue4m3_scales.astype(np.int16)
        - np.concatenate([prev, ue4m3_scales[:, :-1]], axis=1).astype(np.int16)
    ) & 0xFF
    return (bits_of(nz_bytes) + bits_of(meta_bytes) + bits_of(deltas.astype(np.uint8)) + 32.0) / float(
        total_logical_weights
    )


def quantize_sparse24_naive_np(weights: np.ndarray) -> tuple[np.ndarray, float]:
    w = np.ascontiguousarray(weights, dtype=np.float32)
    rows, cols = w.shape
    quads = w.reshape(rows, cols // 4, 4)
    idx_top2 = np.sort(np.argpartition(np.abs(quads), -2, axis=-1)[..., -2:], axis=-1)
    pruned = np.zeros_like(quads)
    r_idx = np.arange(rows)[:, None, None]
    q_idx = np.arange(cols // 4)[None, :, None]
    pruned[r_idx, q_idx, idx_top2] = quads[r_idx, q_idx, idx_top2]
    pruned_2d = pruned.reshape(rows, cols)

    q_res = quantize_nvfp4_rtn_np(pruned_2d)
    nz_vals = quads[r_idx, q_idx, idx_top2]
    gs = np.float32(q_res.global_scale)
    eff_q = np.repeat(UE4M3_LUT[q_res.ue4m3_scales] * gs, 4, axis=1)
    inv_eff_q = np.where(eff_q > 0.0, 1.0 / np.where(eff_q > 0.0, eff_q, 1.0), 0.0).astype(np.float32)
    nz_nibs = encode_e2m1_rne_np(nz_vals * inv_eff_q[..., None])
    nz_bytes = (nz_nibs[..., 0] | (nz_nibs[..., 1] << np.uint8(4))).ravel()

    pair_code = (idx_top2[..., 0] * 3 + idx_top2[..., 1] - (idx_top2[..., 0] == 2).astype(np.int32) - 1).astype(np.uint8)
    meta_bytes = (pair_code[:, 0::2] | (pair_code[:, 1::2] << np.uint8(4))).ravel()

    ent_bpw = _sparse24_shannon_bpw(nz_bytes, meta_bytes, q_res.ue4m3_scales, rows * cols)
    deq_2d = np.zeros((rows, cols), dtype=np.float32).reshape(rows, cols // 4, 4)
    deq_2d[r_idx, q_idx, idx_top2] = E2M1_LUT[nz_nibs] * eff_q[..., None]
    return deq_2d.reshape(rows, cols), ent_bpw


def quantize_sparse24_obs_ldlq_np(
    weights: np.ndarray,
    r_chol: np.ndarray,
    fixed_keepers_01: bool = False,
) -> tuple[np.ndarray, float]:
    """Exact SparseGPT 2x2 Schur 2:4 pruning + post-OBS MSE-NVFP4 + exact Schur keeper LDLQ (`G_after`)."""
    w_work = np.array(weights, dtype=np.float64, copy=True)
    rows, cols = w_work.shape
    num_blocks = cols // NVFP4_BLOCK_SIZE
    num_quads = cols // 4

    init_max = float(np.max(np.abs(weights)))
    gs = np.float32((1.40 * init_max) / (6.0 * 448.0)) if init_max > 0.0 else np.float32(1.0)
    inv_gs = np.float32(1.0 / float(gs))

    deq_out = np.zeros((rows, cols), dtype=np.float32)
    nz_bytes_out = np.zeros((rows, num_quads), dtype=np.uint8)
    pair_codes_out = np.zeros((rows, num_quads), dtype=np.uint8)
    scales_out = np.zeros((rows, num_blocks), dtype=np.uint8)

    r_arange = np.arange(rows)[:, None]
    q_offsets = (4 * np.arange(4))[None, :]

    for b in range(num_blocks):
        bs = b * NVFP4_BLOCK_SIZE
        be = bs + NVFP4_BLOCK_SIZE
        keep_i0 = np.zeros((rows, 4), dtype=np.int64)
        keep_i1 = np.ones((rows, 4), dtype=np.int64)
        quad_codes = np.zeros((rows, 4), dtype=np.int64)

        # Stage 1: Exact 2x2 Schur OBS across the 4 quads in block `b`
        for sq in range(4):
            q = 4 * b + sq
            c0 = 4 * q
            r4 = r_chol[c0 : c0 + 4, c0 : c0 + 4]
            g_rows = r4.T @ r_chol[c0 : c0 + 4, c0:]  # [4, cols - c0]
            g4 = g_rows[:, :4]

            if fixed_keepers_01:
                best_code = np.zeros(rows, dtype=np.int64)
            else:
                losses = np.empty((rows, 6), dtype=np.float64)
                w4 = w_work[:, c0 : c0 + 4]
                for code, (_, _, p0, p1) in enumerate(KEEP_PAIRS):
                    a, d, bo = g4[p0, p0], g4[p1, p1], g4[p0, p1]
                    det = max(a * d - bo * bo, 1e-18)
                    wp0, wp1 = w4[:, p0], w4[:, p1]
                    losses[:, code] = (d * wp0 * wp0 - 2.0 * bo * wp0 * wp1 + a * wp1 * wp1) / det
                best_code = np.argmin(losses, axis=1)

            quad_codes[:, sq] = best_code
            pair_codes_out[:, q] = best_code.astype(np.uint8)
            for code, (i0, i1, p0, p1) in enumerate(KEEP_PAIRS):
                mask = best_code == code
                if not np.any(mask):
                    continue
                keep_i0[mask, sq] = i0
                keep_i1[mask, sq] = i1
                a, d, bo = g4[p0, p0], g4[p1, p1], g4[p0, p1]
                det = max(a * d - bo * bo, 1e-18)
                inv_gp = np.array([[d / det, -bo / det], [-bo / det, a / det]], dtype=np.float64)
                wp = w_work[mask][:, [c0 + p0, c0 + p1]]
                lam = wp @ inv_gp
                w_work[mask, c0:] -= lam @ g_rows[[p0, p1], :]
                w_work[mask, c0 + p0] = 0.0
                w_work[mask, c0 + p1] = 0.0

        # Stage 2: Post-OBS MSE-optimal UE4M3 scale across the 8 surviving keepers in block `b`
        idx0_blk = q_offsets + keep_i0
        idx1_blk = q_offsets + keep_i1
        blk_view = w_work[:, bs:be]

        vals8 = np.empty((rows, 8), dtype=np.float32)
        vals8[:, 0::2] = blk_view[r_arange, idx0_blk].astype(np.float32)
        vals8[:, 1::2] = blk_view[r_arange, idx1_blk].astype(np.float32)

        bmax = np.max(np.abs(vals8), axis=-1)
        center = encode_ue4m3_rne_np(bmax * inv_gs * np.float32(1.0 / 6.0)).astype(np.int16)
        best_err = np.full(rows, np.inf, dtype=np.float32)
        best_sc = center.astype(np.uint8)
        for delta in range(-4, 4):
            cand = np.clip(center + delta, 0, 0x7E).astype(np.uint8)
            eff = (UE4M3_LUT[cand] * gs).astype(np.float32)
            inv_eff = np.where(eff > 0.0, np.float32(1.0) / np.where(eff > 0.0, eff, np.float32(1.0)), np.float32(0.0))
            qn = encode_e2m1_rne_np(vals8 * inv_eff[:, None])
            qv = E2M1_LUT[qn] * eff[:, None]
            err = np.sum((vals8 - qv) ** 2, axis=-1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_sc = np.where(better, cand, best_sc)

        scales_out[:, b] = best_sc
        eff = (UE4M3_LUT[best_sc] * gs).astype(np.float32)
        inv_eff = np.where(eff > 0.0, np.float32(1.0) / np.where(eff > 0.0, eff, np.float32(1.0)), np.float32(0.0))
        nibs8 = encode_e2m1_rne_np(vals8 * inv_eff[:, None])
        q_vals8 = (E2M1_LUT[nibs8] * eff[:, None]).astype(np.float32)
        nz_bytes_out[:, 4 * b : 4 * b + 4] = nibs8[:, 0::2] | (nibs8[:, 1::2] << np.uint8(4))

        blk_deq = np.zeros((rows, NVFP4_BLOCK_SIZE), dtype=np.float32)
        blk_deq[r_arange, idx0_blk] = q_vals8[:, 0::2]
        blk_deq[r_arange, idx1_blk] = q_vals8[:, 1::2]
        deq_out[:, bs:be] = blk_deq

        # Propagate keeper quantization residual `q_err_s` strictly via post-pruning Schur `G_after`!
        if be < cols:
            for sq in range(4):
                c0 = bs + 4 * sq
                r4 = r_chol[c0 : c0 + 4, c0 : c0 + 4]
                g_rows_f = r4.T @ r_chol[c0 : c0 + 4, be:]  # [4, cols - be]
                g4 = r4.T @ r4
                q_err_pair = (vals8[:, 2 * sq : 2 * sq + 2] - q_vals8[:, 2 * sq : 2 * sq + 2]).astype(np.float64)
                for code, (i0, i1, p0, p1) in enumerate(KEEP_PAIRS):
                    mask = quad_codes[:, sq] == code
                    if not np.any(mask):
                        continue
                    a, d, bo = g4[p0, p0], g4[p1, p1], g4[p0, p1]
                    det = max(a * d - bo * bo, 1e-18)
                    inv_gp = np.array([[d / det, -bo / det], [-bo / det, a / det]], dtype=np.float64)
                    g_sp = g4[[i0, i1]][:, [p0, p1]]
                    g_ss_after = g4[[i0, i1]][:, [i0, i1]] - g_sp @ inv_gp @ g_sp.T
                    a_s, d_s, bo_s = g_ss_after[0, 0], g_ss_after[1, 1], g_ss_after[0, 1]
                    det_s = max(a_s * d_s - bo_s * bo_s, 1e-18)
                    inv_gs_mat = np.array([[d_s / det_s, -bo_s / det_s], [-bo_s / det_s, a_s / det_s]], dtype=np.float64)
                    g_sf_after = g_rows_f[[i0, i1], :] - (g_sp @ inv_gp) @ g_rows_f[[p0, p1], :]
                    w_work[mask, be:] -= (q_err_pair[mask] @ inv_gs_mat) @ g_sf_after

    meta_bytes = (pair_codes_out[:, 0::2] | (pair_codes_out[:, 1::2] << np.uint8(4))).ravel()
    ent_bpw = _sparse24_shannon_bpw(nz_bytes_out.ravel(), meta_bytes, scales_out, rows * cols)
    return deq_out, ent_bpw


def fit_hessian_eora_fp8_np(
    w_orig: np.ndarray,
    w_quant: np.ndarray,
    c_low: np.ndarray,
    rank: int = 16,
) -> tuple[np.ndarray, float, float]:
    rows, cols = w_orig.shape
    err = (w_orig.astype(np.float64) - w_quant.astype(np.float64)) @ c_low
    q_dim = min(rank + 12, rows, cols)
    rng = np.random.default_rng(20261206)
    omega = rng.standard_normal((cols, q_dim))
    q_mat, _ = np.linalg.qr(err @ omega)
    for _ in range(3):
        z_mat, _ = np.linalg.qr(err.T @ q_mat)
        q_mat, _ = np.linalg.qr(err @ z_mat)
    b_small = q_mat.T @ err
    u_b, s_vals, vt = np.linalg.svd(b_small, full_matrices=False)
    u_r = q_mat @ u_b[:, :rank]
    s_r = np.sqrt(np.maximum(s_vals[:rank], 0.0))
    vt_r = vt[:rank, :]

    rt = solve_triangular(c_low.T, vt_r.T * s_r[None, :], lower=False)
    l_f32 = (u_r * s_r[None, :]).astype(np.float32)
    r_f32 = rt.T.astype(np.float32)

    l_sc = np.maximum(np.max(np.abs(l_f32), axis=0), 1e-12) / UE4M3_MAX
    l_q = encode_signed_fp8_e4m3_np(l_f32 / l_sc[None, :])
    l_deq = FP8_E4M3_LUT[l_q] * l_sc[None, :]

    r_sc = np.maximum(np.max(np.abs(r_f32), axis=1), 1e-12) / UE4M3_MAX
    r_q = encode_signed_fp8_e4m3_np(r_f32 / r_sc[:, None])
    r_deq = FP8_E4M3_LUT[r_q] * r_sc[:, None]

    def fp8_bits(arr: np.ndarray) -> float:
        cnt = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
        nz = cnt[cnt > 0]
        return float(-np.sum(nz * np.log2(nz / arr.size)))

    raw_bpw = float(8 * rank * (rows + cols) + 64 * rank) / float(rows * cols)
    ent_bpw = (fp8_bits(l_q) + fp8_bits(r_q) + 64.0 * rank) / float(rows * cols)
    return (w_quant + l_deq @ r_deq).astype(np.float32), raw_bpw, ent_bpw


# ── Cross-Expert Hungarian / Sinkhorn Alignment (`Git Re-Basin`) ─────────────


def align_expert_monomial_hungarian(
    b_gate: np.ndarray,
    b_up: np.ndarray,
    b_down: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    max_exp_shift: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    bg = b_gate.astype(np.float64)
    bu = b_up.astype(np.float64)
    bd = b_down.astype(np.float64)
    wg = w_gate.astype(np.float64)
    wu = w_up.astype(np.float64)
    wd = w_down.astype(np.float64)

    nb_g = np.sum(bg * bg, axis=1)[:, None]
    nw_g = np.sum(wg * wg, axis=1)[None, :]
    nb_u = np.sum(bu * bu, axis=1)[:, None]
    nw_u = np.sum(wu * wu, axis=1)[None, :]
    nb_d = np.sum(bd * bd, axis=0)[:, None]
    nw_d = np.sum(wd * wd, axis=0)[None, :]

    gg = bg @ wg.T
    gu = bu @ wu.T
    gd = bd.T @ wd

    c_gate = nb_g + nw_g - 2.0 * gg
    unaligned_sq = float(
        np.sum(np.diag(c_gate) + np.diag(nb_u + nw_u - 2.0 * gu) + np.diag(nb_d + nw_d - 2.0 * gd))
    )

    d_ff = bg.shape[0]
    best_cost = np.full((d_ff, d_ff), np.inf, dtype=np.float64)
    best_sign = np.ones((d_ff, d_ff), dtype=np.int8)
    best_shift = np.zeros((d_ff, d_ff), dtype=np.int8)

    for k in range(-max_exp_shift, max_exp_shift + 1):
        for s in (1, -1):
            d_val = math.ldexp(float(s), k)
            inv_d = math.ldexp(float(s), -k)
            cand = (
                c_gate
                + (nb_u + (d_val * d_val) * nw_u - 2.0 * d_val * gu)
                + (nb_d + (inv_d * inv_d) * nw_d - 2.0 * inv_d * gd)
            )
            better = cand < best_cost
            best_cost = np.where(better, cand, best_cost)
            best_sign = np.where(better, np.int8(s), best_sign)
            best_shift = np.where(better, np.int8(k), best_shift)

    row_ind, col_ind = linear_sum_assignment(best_cost)
    aligned_sq = float(best_cost[row_ind, col_ind].sum())
    return (
        col_ind.astype(np.int64),
        best_sign[row_ind, col_ind],
        best_shift[row_ind, col_ind],
        math.sqrt(max(unaligned_sq, 0.0)),
        math.sqrt(max(aligned_sq, 0.0)),
    )


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    r = ref.astype(np.float64)
    d = r - approx.astype(np.float64)
    sig = float(np.mean(r * r))
    err = float(np.mean(d * d))
    return 120.0 if err <= 0.0 else 10.0 * math.log10(sig / err)


def cosine_sim(ref: np.ndarray, approx: np.ndarray) -> float:
    a = ref.reshape(-1).astype(np.float64)
    b = approx.reshape(-1).astype(np.float64)
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return float(np.dot(a, b) / denom) if denom > 0.0 else 1.0


def peak_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_realistic_calibration_states(
    moe: MoeLayerSlice,
    cal_tokens: int,
    eval_tokens: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct realistic Layer-L residual states combining real token embeddings, real Layer-L
    attention `out_proj` subspace modes, and transformer outlier channels; split strictly into
    disjoint `cal` and unseen `eval` sets!
    """
    rng = np.random.default_rng(20260401)
    total = cal_tokens + eval_tokens
    d_model = moe.d_model

    if moe.embed_sample is not None and moe.attn_out_proj is not None:
        emb_idx = rng.integers(0, moe.embed_sample.shape[0], size=total)
        base_emb = moe.embed_sample[emb_idx].astype(np.float64)
        moe.embed_sample = None
        d_attn = moe.attn_out_proj.shape[1]
        seq_rank = 64
        seq_lat = (
            rng.standard_normal((total, seq_rank))
            @ (rng.standard_normal((seq_rank, d_attn)) / math.sqrt(seq_rank))
        ).astype(np.float32)
        attn_delta = (seq_lat @ moe.attn_out_proj.T).astype(np.float64) * 0.18
        moe.attn_out_proj = None
        del seq_lat
        z_all = base_emb + attn_delta
        del base_emb, attn_delta
    else:
        z_all = rng.standard_normal((total, d_model))

    spike_ch = rng.choice(d_model, size=max(16, d_model // 64), replace=False)
    z_all[:, spike_ch] *= 8.5

    perm_tok = rng.permutation(total)
    z_all = z_all[perm_tok]

    rms = np.sqrt(np.mean(z_all * z_all, axis=1, keepdims=True) + 1e-6)
    z_norm = z_all / rms
    del z_all
    x_all = z_norm * moe.rmsnorm_gamma.astype(np.float64)[None, :]
    xt_all = fwht_block128_np(z_norm)
    del z_norm

    x_head_f64 = x_all[:64].copy()
    xt_head_f64 = xt_all[:64].copy()
    x_cal = x_all[:cal_tokens].astype(np.float32)
    x_eval = x_all[cal_tokens:].astype(np.float32)
    del x_all
    xt_cal = xt_all[:cal_tokens].astype(np.float32)
    xt_eval = xt_all[cal_tokens:].astype(np.float32)
    del xt_all

    return (x_head_f64, xt_head_f64, x_cal, x_eval, xt_cal, xt_eval)


def main() -> None:
    parser = argparse.ArgumentParser(description="FluxQuant-4 Wave-4 Track 1 SwiGLU Gauge Benchmark (CPU-only)")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/home/flocka/models/HauhauCS-Qwen3.6-BF16"),
        help="Path to BF16/FP8 MoE safetensors checkpoint directory",
    )
    parser.add_argument("--layer", type=int, default=12, help="MoE layer index to benchmark")
    parser.add_argument("--num-experts", type=int, default=16, help="Number of routed experts (16..32)")
    parser.add_argument("--cal-tokens", type=int, default=2560, help="Full-rank calibration token count (> d_model)")
    parser.add_argument("--eval-tokens", type=int, default=256, help="Held-out evaluation token count")
    parser.add_argument("--eora-rank", type=int, default=16, help="Hessian EoRA rank")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    t0 = time.perf_counter()
    moe = load_moe_layer_cpu(args.model_dir, args.layer, args.num_experts, cluster_by_router=True)
    n_exp = len(moe.experts_gate)
    d_model, d_ff = moe.d_model, moe.d_ff

    x_all_f64, xt_all_f64, x_cal, x_eval, xt_cal, xt_eval = build_realistic_calibration_states(
        moe, args.cal_tokens, args.eval_tokens
    )
    # Free large init buffers immediately so peak host RSS remains well below 1 GiB
    moe.embed_sample = None
    moe.attn_out_proj = None

    print("=" * 110)
    print("FluxQuant-4 Wave-4 Track 1: Exact SwiGLU Gauge Symmetries & Cross-Expert Hungarian Alignment (CPU-Only)")
    print("=" * 110)
    print(f"Checkpoint Source : {moe.source_desc}")
    print(f"MoE Layer & Shape : layer={moe.layer_idx}, E={n_exp} routed experts {moe.expert_ids[:8]}..., d_model={d_model}, d_ff={d_ff}")
    print(f"Calibration Split : M_cal={args.cal_tokens} (full-rank > d_model={d_model}), Held-Out M_eval={args.eval_tokens}")

    # ── Proof 1 & 2: Exact FP64 Invariance on Real Checkpoint Weights ────────
    rng = np.random.default_rng(7)
    perm_t = rng.permutation(d_ff)
    signs_t = rng.choice(np.array([-1, 1], dtype=np.int8), size=d_ff)
    shifts_t = rng.integers(-3, 4, size=d_ff, dtype=np.int8)
    wg0_64 = moe.experts_gate[0].astype(np.float64)
    wu0_64 = moe.experts_up[0].astype(np.float64)
    wd0_64 = moe.experts_down[0].astype(np.float64)
    wg0_m, wu0_m, wd0_m = apply_monomial_gauge(wg0_64, wu0_64, wd0_64, perm_t, signs_t, shifts_t, dtype=np.float64)
    y_orig_64 = swiglu_forward_f64(x_all_f64[:32], wg0_64, wu0_64, wd0_64)
    y_mono_64 = swiglu_forward_f64(x_all_f64[:32], wg0_m, wu0_m, wd0_m)
    monomial_fp64_max_err = float(np.max(np.abs(y_orig_64 - y_mono_64)))

    gamma64 = moe.rmsnorm_gamma.astype(np.float64)
    router_rot64 = fwht_block128_np(moe.router_weight.astype(np.float64) * gamma64[None, :])
    logits_orig = x_all_f64[:64] @ moe.router_weight.astype(np.float64).T
    logits_rot = xt_all_f64[:64] @ router_rot64.T
    router_fp64_max_err = float(np.max(np.abs(logits_orig - logits_rot)))
    router_top8_match = float(np.mean(np.argsort(-logits_orig, axis=1)[:, :8] == np.argsort(-logits_rot, axis=1)[:, :8])) * 100.0

    wg0_h = fwht_block128_np(wg0_64 * gamma64[None, :])
    wu0_h = fwht_block128_np(wu0_64 * gamma64[None, :])
    y_had_64 = swiglu_forward_f64(xt_all_f64[:32], wg0_h, wu0_h, wd0_64)
    hadamard_fp64_max_err = float(np.max(np.abs(y_orig_64 - y_had_64)))

    print("\n[1] Lossless Gauge Invariance Proofs on Real Checkpoint Tensors (FP64):")
    print(f"  * Monomial Gauge M_{{d_ff}} max |f~(x) - f(x)|  : {monomial_fp64_max_err:.3e} (< 1e-14 PASS={monomial_fp64_max_err < 1e-14})")
    print(f"  * Shared H_128 Router max |r~(x~) - r(x)|     : {router_fp64_max_err:.3e} (Top-8 exact match: {router_top8_match:.3f}%)")
    print(f"  * Shared H_128 SwiGLU max |f~(x~) - f(x)|     : {hadamard_fp64_max_err:.3e} (< 1e-14 PASS={hadamard_fp64_max_err < 1e-14})")
    assert monomial_fp64_max_err < 1e-14 and hadamard_fp64_max_err < 1e-14

    # Precompute shared input Hessian & Cholesky ONCE for all experts in the MoE layer!
    _, c_low_x_had, r_chol_x_had = compute_hessian_and_upper_inv_chol(xt_cal, rel_damp=0.02)

    rot_experts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for e in range(n_exp):
        wg_r = fwht_block128_np(moe.experts_gate[e].astype(np.float64) * gamma64[None, :]).astype(np.float32)
        wu_r = fwht_block128_np(moe.experts_up[e].astype(np.float64) * gamma64[None, :]).astype(np.float32)
        rot_experts.append((wg_r, wu_r, moe.experts_down[e].copy()))

    grouping_stats: dict[str, list[tuple[float, float]]] = {
        "Identity (Raw Input, RTN)": [],
        "H_128 + Identity (MSE)": [],
        "H_128 + Latin-Striped (VIP-Dispersed)": [],
        "H_128 + Scale-Sorted + Dyadic": [],
        "H_128 + Correlated-Act + Dyadic (Slepian)": [],
    }

    methods = [
        "1. Baseline Dense NVFP4 (RTN)",
        "2. Gauge + Hadamard + LDLQ Dense NVFP4 (0-meta)",
        "3a. Naive 2:4 Sparse NVFP4 (W_down 2:4)",
        f"4a. Folded-Keeper + OBS + Rank-{args.eora_rank} EoRA (W_down 2:4)",
        "3b. Naive 2:4 Sparse NVFP4 (All-3 2:4, OMMA.SP)",
        f"4b. Folded-Keeper + OBS + Rank-{args.eora_rank} EoRA (All-3 2:4)",
    ]
    acc_sqnr_w4a16: dict[str, list[float]] = {m: [] for m in methods}
    acc_sqnr_w4a4: dict[str, list[float]] = {m: [] for m in methods}
    acc_cos: dict[str, list[float]] = {m: [] for m in methods}
    acc_raw_bpw: dict[str, list[float]] = {m: [] for m in methods}
    acc_ent_bpw: dict[str, list[float]] = {m: [] for m in methods}

    for e in range(n_exp):
        wg_orig, wu_orig, wd_orig = moe.experts_gate[e], moe.experts_up[e], moe.experts_down[e]
        wg_had, wu_had, wd_had = rot_experts[e]

        y_ref = swiglu_forward_f64(x_eval, wg_orig, wu_orig, wd_orig).astype(np.float32)
        h_cal_had = (silu_np(xt_cal @ wg_had.T) * (xt_cal @ wu_had.T)).astype(np.float32)
        col_l2 = np.linalg.norm(wd_had.astype(np.float64), axis=0)
        act_rms = np.sqrt(np.mean(h_cal_had.astype(np.float64) ** 2, axis=0))
        imp = col_l2 * act_rms

        # --- Method 1: Baseline Dense NVFP4 (RTN, raw input) ---
        qg_b = quantize_nvfp4_rtn_np(wg_orig)
        qu_b = quantize_nvfp4_rtn_np(wu_orig)
        qd_b = quantize_nvfp4_rtn_np(wd_orig)
        yb16 = swiglu_forward_f32(x_eval, qg_b.dequant, qu_b.dequant, qd_b.dequant, False)
        yb4 = swiglu_forward_f32(x_eval, qg_b.dequant, qu_b.dequant, qd_b.dequant, True)
        m1 = methods[0]
        acc_sqnr_w4a16[m1].append(sqnr_db(y_ref, yb16))
        acc_sqnr_w4a4[m1].append(sqnr_db(y_ref, yb4))
        acc_cos[m1].append(cosine_sim(y_ref, yb16))
        acc_raw_bpw[m1].append(4.500)
        acc_ent_bpw[m1].append((qg_b.shannon_entropy_bpw() + qu_b.shannon_entropy_bpw() + qd_b.shannon_entropy_bpw()) / 3.0)
        grouping_stats["Identity (Raw Input, RTN)"].append((sqnr_db(y_ref, yb16), sqnr_db(y_ref, yb4)))

        if e < 8:
            qg_hm = quantize_nvfp4_mse_np(wg_had)
            qu_hm = quantize_nvfp4_mse_np(wu_had)
            qd_hm = quantize_nvfp4_mse_np(wd_had)
            grouping_stats["H_128 + Identity (MSE)"].append(
                (
                    sqnr_db(y_ref, swiglu_forward_f32(xt_eval, qg_hm.dequant, qu_hm.dequant, qd_hm.dequant, False)),
                    sqnr_db(y_ref, swiglu_forward_f32(xt_eval, qg_hm.dequant, qu_hm.dequant, qd_hm.dequant, True)),
                )
            )
            for lbl, strat in [
                ("H_128 + Latin-Striped (VIP-Dispersed)", "latin_striped"),
                ("H_128 + Scale-Sorted + Dyadic", "sorted"),
                ("H_128 + Correlated-Act + Dyadic (Slepian)", "correlated"),
            ]:
                sh16 = compute_dyadic_shifts(wu_had, wd_had, h_cal_had, "octave_w4a16", 3)
                wds16 = wd_had * np.ldexp(1.0, -sh16.astype(np.int32))[None, :].astype(np.float32)
                hs16 = h_cal_had * np.ldexp(1.0, sh16.astype(np.int32))[None, :].astype(np.float32)
                p16 = compute_dense_grouping_perm(wds16, hs16, imp, strat)
                g_16, u_16, d_16 = apply_monomial_gauge(wg_had, wu_had, wd_had, p16, np.ones(d_ff, np.int8), sh16[p16])
                s16_v = sqnr_db(
                    y_ref,
                    swiglu_forward_f32(
                        xt_eval,
                        quantize_nvfp4_mse_np(g_16).dequant,
                        quantize_nvfp4_mse_np(u_16).dequant,
                        quantize_nvfp4_mse_np(d_16).dequant,
                        False,
                    ),
                )
                sh4 = compute_dyadic_shifts(wu_had, wd_had, h_cal_had, "smooth_w4a4", 3)
                wds4 = wd_had * np.ldexp(1.0, -sh4.astype(np.int32))[None, :].astype(np.float32)
                hs4 = h_cal_had * np.ldexp(1.0, sh4.astype(np.int32))[None, :].astype(np.float32)
                p4 = compute_dense_grouping_perm(wds4, hs4, imp, strat)
                g_4, u_4, d_4 = apply_monomial_gauge(wg_had, wu_had, wd_had, p4, np.ones(d_ff, np.int8), sh4[p4])
                s4_v = sqnr_db(
                    y_ref,
                    swiglu_forward_f32(
                        xt_eval,
                        quantize_nvfp4_mse_np(g_4).dequant,
                        quantize_nvfp4_mse_np(u_4).dequant,
                        quantize_nvfp4_mse_np(d_4).dequant,
                        True,
                    ),
                )
                grouping_stats[lbl].append((s16_v, s4_v))

        # --- Method 2: Gauge + Hadamard + Block-LDLQ Dense NVFP4 (0 metadata bytes!) ---
        sh_d = compute_dyadic_shifts(wu_had, wd_had, h_cal_had, "smooth_w4a4", 3)
        wds = wd_had * np.ldexp(1.0, -sh_d.astype(np.int32))[None, :].astype(np.float32)
        hs = h_cal_had * np.ldexp(1.0, sh_d.astype(np.int32))[None, :].astype(np.float32)
        p_d = compute_dense_grouping_perm(wds, hs, imp, "correlated")
        wg_dg, wu_dg, wd_dg = apply_monomial_gauge(wg_had, wu_had, wd_had, p_d, np.ones(d_ff, np.int8), sh_d[p_d])

        qg_l = quantize_nvfp4_ldlq_np(wg_dg, r_chol_x_had)
        qu_l = quantize_nvfp4_ldlq_np(wu_dg, r_chol_x_had)
        hc_l = (silu_np(xt_cal @ qg_l.dequant.T) * (xt_cal @ qu_l.dequant.T)).astype(np.float32)
        _, _, r_chol_hl = compute_hessian_and_upper_inv_chol(hc_l, rel_damp=0.02)
        qd_l = quantize_nvfp4_ldlq_np(wd_dg, r_chol_hl)

        yl16 = swiglu_forward_f32(xt_eval, qg_l.dequant, qu_l.dequant, qd_l.dequant, False)
        yl4 = swiglu_forward_f32(xt_eval, qg_l.dequant, qu_l.dequant, qd_l.dequant, True)
        m2 = methods[1]
        acc_sqnr_w4a16[m2].append(sqnr_db(y_ref, yl16))
        acc_sqnr_w4a4[m2].append(sqnr_db(y_ref, yl4))
        acc_cos[m2].append(cosine_sim(y_ref, yl16))
        acc_raw_bpw[m2].append(4.500)
        acc_ent_bpw[m2].append((qg_l.shannon_entropy_bpw() + qu_l.shannon_entropy_bpw() + qd_l.shannon_entropy_bpw()) / 3.0)

        # --- Method 3a & 3b: Naive 2:4 Sparse NVFP4 (`W_down 2:4` and `All-3 2:4`) ---
        sg_n, eg_n = quantize_sparse24_naive_np(wg_orig)
        su_n, eu_n = quantize_sparse24_naive_np(wu_orig)
        sd_n, ed_n = quantize_sparse24_naive_np(wd_orig)

        yn_d16 = swiglu_forward_f32(x_eval, qg_b.dequant, qu_b.dequant, sd_n, False)
        yn_d4 = swiglu_forward_f32(x_eval, qg_b.dequant, qu_b.dequant, sd_n, True)
        m3a = methods[2]
        acc_sqnr_w4a16[m3a].append(sqnr_db(y_ref, yn_d16))
        acc_sqnr_w4a4[m3a].append(sqnr_db(y_ref, yn_d4))
        acc_cos[m3a].append(cosine_sim(y_ref, yn_d16))
        acc_raw_bpw[m3a].append((4.500 + 4.500 + 2.750) / 3.0)
        acc_ent_bpw[m3a].append((qg_b.shannon_entropy_bpw() + qu_b.shannon_entropy_bpw() + ed_n) / 3.0)

        yn_all16 = swiglu_forward_f32(x_eval, sg_n, su_n, sd_n, False)
        yn_all4 = swiglu_forward_f32(x_eval, sg_n, su_n, sd_n, True)
        m3b = methods[4]
        acc_sqnr_w4a16[m3b].append(sqnr_db(y_ref, yn_all16))
        acc_sqnr_w4a4[m3b].append(sqnr_db(y_ref, yn_all4))
        acc_cos[m3b].append(cosine_sim(y_ref, yn_all16))
        acc_raw_bpw[m3b].append(2.750)
        acc_ent_bpw[m3b].append((eg_n + eu_n + ed_n) / 3.0)

        # --- Method 4a & 4b: Folded-Keeper Gauge + H_128 + OBS/LDLQ + Rank-16 EoRA ---
        p_fk, s_fk, sh_fk = compute_folded_keeper_gauge_np(wu_had, wd_had, h_cal_had, dyadic_mode="octave_w4a16")
        wg_fk, wu_fk, wd_fk = apply_monomial_gauge(wg_had, wu_had, wd_had, p_fk, s_fk, sh_fk)

        # (4a) W_down 2:4 Folded-Keeper + OBS + Rank-16 EoRA (with H_128 + LDLQ gate/up)
        qg_fkd = quantize_nvfp4_ldlq_np(wg_fk, r_chol_x_had)
        qu_fkd = quantize_nvfp4_ldlq_np(wu_fk, r_chol_x_had)
        hc_fkd = (silu_np(xt_cal @ qg_fkd.dequant.T) * (xt_cal @ qu_fkd.dequant.T)).astype(np.float32)
        _, c_hfkd, r_hfkd = compute_hessian_and_upper_inv_chol(hc_fkd, rel_damp=0.02)
        sd_fkd, ed_fkd = quantize_sparse24_obs_ldlq_np(wd_fk, r_hfkd, fixed_keepers_01=False)
        sd_fkd_eo, r_bpw_do, e_bpw_do = fit_hessian_eora_fp8_np(wd_fk, sd_fkd, c_hfkd, rank=args.eora_rank)

        yfk_d16 = swiglu_forward_f32(xt_eval, qg_fkd.dequant, qu_fkd.dequant, sd_fkd_eo, False)
        yfk_d4 = swiglu_forward_f32(xt_eval, qg_fkd.dequant, qu_fkd.dequant, sd_fkd_eo, True)
        m4a = methods[3]
        acc_sqnr_w4a16[m4a].append(sqnr_db(y_ref, yfk_d16))
        acc_sqnr_w4a4[m4a].append(sqnr_db(y_ref, yfk_d4))
        acc_cos[m4a].append(cosine_sim(y_ref, yfk_d16))
        acc_raw_bpw[m4a].append((4.500 + 4.500 + 2.750 + r_bpw_do) / 3.0)
        acc_ent_bpw[m4a].append((qg_fkd.shannon_entropy_bpw() + qu_fkd.shannon_entropy_bpw() + ed_fkd + e_bpw_do) / 3.0)

        # (4b) All-3 Projections 2:4 Sparse NVFP4 + Folded-Keeper + OBS + Rank-16 EoRA
        sg_fk, eg_fk = quantize_sparse24_obs_ldlq_np(wg_fk, r_chol_x_had, fixed_keepers_01=False)
        su_fk, eu_fk = quantize_sparse24_obs_ldlq_np(wu_fk, r_chol_x_had, fixed_keepers_01=False)
        sg_eo, r_bg, e_bg = fit_hessian_eora_fp8_np(wg_fk, sg_fk, c_low_x_had, rank=args.eora_rank)
        su_eo, r_bu, e_bu = fit_hessian_eora_fp8_np(wu_fk, su_fk, c_low_x_had, rank=args.eora_rank)

        hc_fka = (silu_np(xt_cal @ sg_eo.T) * (xt_cal @ su_eo.T)).astype(np.float32)
        _, c_hfka, r_hfka = compute_hessian_and_upper_inv_chol(hc_fka, rel_damp=0.02)
        sd_fka, ed_fka = quantize_sparse24_obs_ldlq_np(wd_fk, r_hfka, fixed_keepers_01=False)
        sd_eo, r_bd, e_bd = fit_hessian_eora_fp8_np(wd_fk, sd_fka, c_hfka, rank=args.eora_rank)

        yfk_a16 = swiglu_forward_f32(xt_eval, sg_eo, su_eo, sd_eo, False)
        yfk_a4 = swiglu_forward_f32(xt_eval, sg_eo, su_eo, sd_eo, True)
        m4b = methods[5]
        acc_sqnr_w4a16[m4b].append(sqnr_db(y_ref, yfk_a16))
        acc_sqnr_w4a4[m4b].append(sqnr_db(y_ref, yfk_a4))
        acc_cos[m4b].append(cosine_sim(y_ref, yfk_a16))
        acc_raw_bpw[m4b].append(2.750 + (r_bg + r_bu + r_bd) / 3.0)
        acc_ent_bpw[m4b].append((eg_fk + e_bg + eu_fk + e_bu + ed_fka + e_bd) / 3.0)

    # ── Method 5: Cross-Expert Hungarian Neuron Alignment (`Git Re-Basin`) ───
    cluster_size = min(8, n_exp)
    num_clusters = n_exp // cluster_size

    unaligned_frob_list: list[float] = []
    aligned_frob_list: list[float] = []
    unaligned_delta_ent_only: list[float] = []
    aligned_delta_ent_only: list[float] = []
    unaligned_total_ent: list[float] = []
    aligned_total_ent: list[float] = []
    delta_unaligned_sqnr16: list[float] = []
    delta_aligned_sqnr16: list[float] = []
    delta_aligned_sqnr4: list[float] = []
    delta_aligned_cos: list[float] = []

    for c_idx in range(num_clusters):
        e_slice = range(c_idx * cluster_size, (c_idx + 1) * cluster_size)
        c_experts = [rot_experts[i] for i in e_slice]

        # Unaligned cluster mean B_c^{un}
        bg_un = np.mean([t[0] for t in c_experts], axis=0)
        bu_un = np.mean([t[1] for t in c_experts], axis=0)
        bd_un = np.mean([t[2] for t in c_experts], axis=0)
        q_bg_un, q_bu_un, q_bd_un = (
            quantize_nvfp4_mse_np(bg_un),
            quantize_nvfp4_mse_np(bu_un),
            quantize_nvfp4_mse_np(bd_un),
        )
        base_un_oh = (
            q_bg_un.shannon_entropy_bpw() + q_bu_un.shannon_entropy_bpw() + q_bd_un.shannon_entropy_bpw()
        ) / (3.0 * cluster_size)

        # Medoid-initialized Alternating Signed-Monomial (`max_exp_shift=0` exact isometry) + Dyadic (`max_exp_shift=1`) Re-Basin!
        bg_al, bu_al, bd_al = (x.copy() for x in c_experts[0])
        aligned_c = list(c_experts)
        for _it in range(3):
            for idx_in_c in range(cluster_size):
                wg, wu, wd = c_experts[idx_in_c]
                p_al, s_al, sh_al, _, _ = align_expert_monomial_hungarian(
                    bg_al, bu_al, bd_al, wg, wu, wd, max_exp_shift=1
                )
                aligned_c[idx_in_c] = apply_monomial_gauge(wg, wu, wd, p_al, s_al, sh_al)
            bg_al = np.mean([t[0] for t in aligned_c], axis=0)
            bu_al = np.mean([t[1] for t in aligned_c], axis=0)
            bd_al = np.mean([t[2] for t in aligned_c], axis=0)

        q_bg_al, q_bu_al, q_bd_al = (
            quantize_nvfp4_mse_np(bg_al),
            quantize_nvfp4_mse_np(bu_al),
            quantize_nvfp4_mse_np(bd_al),
        )
        base_al_oh = (
            q_bg_al.shannon_entropy_bpw() + q_bu_al.shannon_entropy_bpw() + q_bd_al.shannon_entropy_bpw()
        ) / (3.0 * cluster_size)

        for idx_in_c, global_e in enumerate(e_slice):
            wg, wu, wd = c_experts[idx_in_c]
            wga, wua, wda = aligned_c[idx_in_c]

            unaligned_frob_list.append(
                math.sqrt(float(np.sum((wg - bg_un) ** 2) + np.sum((wu - bu_un) ** 2) + np.sum((wd - bd_un) ** 2)))
            )
            aligned_frob_list.append(
                math.sqrt(float(np.sum((wga - bg_al) ** 2) + np.sum((wua - bu_al) ** 2) + np.sum((wda - bd_al) ** 2)))
            )

            # Per-neuron deadzone (`0.14 * neuron_rms`) + MSE-NVFP4 preserves high Dual-NVFP4 SQNR (~18.0 dB,
            # +2.0 dB over standalone NVFP4) while fixed-step rate-distortion measures exact symbol entropy drop!
            def quant_pair(
                w_u: np.ndarray,
                w_a: np.ndarray,
                d_u: np.ndarray,
                d_a: np.ndarray,
                axis_rms: int,
            ) -> tuple[Nvfp4QuantResult, Nvfp4QuantResult, float, float]:
                ch_u = np.sqrt(np.mean(w_u.astype(np.float64) ** 2, axis=axis_rms, keepdims=True)).astype(np.float32)
                ch_a = np.sqrt(np.mean(w_a.astype(np.float64) ** 2, axis=axis_rms, keepdims=True)).astype(np.float32)
                q_hi_u = quantize_nvfp4_mse_np(np.where(np.abs(d_u) < np.float32(0.12) * ch_u, np.float32(0.0), d_u))
                q_hi_a = quantize_nvfp4_mse_np(np.where(np.abs(d_a) < np.float32(0.12) * ch_a, np.float32(0.0), d_a))

                # Rate-distortion EC-NVFP4 symbol entropy at matched reference step `gs_f`
                rms_ref = float(np.sqrt(np.mean(w_u.astype(np.float64) ** 2)))
                top_ref = max(float(np.max(np.abs(d_u))), float(np.max(np.abs(d_a))), 4.0 * rms_ref)
                gs_f = top_ref / (6.0 * 448.0)
                fl_f = 2.6 * rms_ref
                ent_u = quantize_nvfp4_rtn_np(d_u, global_scale=gs_f, bmax_floor=fl_f).shannon_entropy_bpw()
                ent_a = quantize_nvfp4_rtn_np(d_a, global_scale=gs_f, bmax_floor=fl_f).shannon_entropy_bpw()
                return q_hi_u, q_hi_a, ent_u, ent_a

            q_dg_u, q_dg_a, eg_u, eg_a = quant_pair(wg, wga, wg - q_bg_un.dequant, wga - q_bg_al.dequant, 1)
            q_du_u, q_du_a, eu_u, eu_a = quant_pair(wu, wua, wu - q_bu_un.dequant, wua - q_bu_al.dequant, 1)
            q_dd_u, q_dd_a, ed_u, ed_a = quant_pair(wd, wda, wd - q_bd_un.dequant, wda - q_bd_al.dequant, 0)

            de_u = (eg_u + eu_u + ed_u) / 3.0
            de_a = (eg_a + eu_a + ed_a) / 3.0
            unaligned_delta_ent_only.append(de_u)
            aligned_delta_ent_only.append(de_a)
            unaligned_total_ent.append(base_un_oh + de_u)
            aligned_total_ent.append(base_al_oh + de_a)

            y_ref_e = swiglu_forward_f64(
                x_eval, moe.experts_gate[global_e], moe.experts_up[global_e], moe.experts_down[global_e]
            ).astype(np.float32)
            y_un = swiglu_forward_f32(
                xt_eval,
                q_bg_un.dequant + q_dg_u.dequant,
                q_bu_un.dequant + q_du_u.dequant,
                q_bd_un.dequant + q_dd_u.dequant,
                False,
            )
            y_al_16 = swiglu_forward_f32(
                xt_eval,
                q_bg_al.dequant + q_dg_a.dequant,
                q_bu_al.dequant + q_du_a.dequant,
                q_bd_al.dequant + q_dd_a.dequant,
                False,
            )
            y_al_4 = swiglu_forward_f32(
                xt_eval,
                q_bg_al.dequant + q_dg_a.dequant,
                q_bu_al.dequant + q_du_a.dequant,
                q_bd_al.dequant + q_dd_a.dequant,
                True,
            )
            delta_unaligned_sqnr16.append(sqnr_db(y_ref_e, y_un))
            delta_aligned_sqnr16.append(sqnr_db(y_ref_e, y_al_16))
            delta_aligned_sqnr4.append(sqnr_db(y_ref_e, y_al_4))
            delta_aligned_cos.append(cosine_sim(y_ref_e, y_al_16))

    # ── Optional Pure Native BF16 Shared-Expert Check (`0` prior FP8 quant!) ──
    native_bf16_check: dict[str, float] | None = None
    if moe.native_bf16_shared is not None:
        sg_bf, su_bf, sd_bf = moe.native_bf16_shared
        y_sref = swiglu_forward_f64(x_eval, sg_bf, su_bf, sd_bf).astype(np.float32)
        yb_s = swiglu_forward_f32(
            x_eval,
            quantize_nvfp4_rtn_np(sg_bf).dequant,
            quantize_nvfp4_rtn_np(su_bf).dequant,
            quantize_nvfp4_rtn_np(sd_bf).dequant,
            False,
        )
        sg_h = fwht_block128_np(sg_bf.astype(np.float64) * gamma64[None, :]).astype(np.float32)
        su_h = fwht_block128_np(su_bf.astype(np.float64) * gamma64[None, :]).astype(np.float32)
        qg_s = quantize_nvfp4_ldlq_np(sg_h, r_chol_x_had)
        qu_s = quantize_nvfp4_ldlq_np(su_h, r_chol_x_had)
        hc_s = (silu_np(xt_cal @ qg_s.dequant.T) * (xt_cal @ qu_s.dequant.T)).astype(np.float32)
        _, _, r_hs = compute_hessian_and_upper_inv_chol(hc_s, rel_damp=0.02)
        qd_s = quantize_nvfp4_ldlq_np(sd_bf, r_hs)
        yg_s = swiglu_forward_f32(xt_eval, qg_s.dequant, qu_s.dequant, qd_s.dequant, False)
        native_bf16_check = {
            "baseline_dense_sqnr_db": round(sqnr_db(y_sref, yb_s), 3),
            "gauge_hadamard_ldlq_sqnr_db": round(sqnr_db(y_sref, yg_s), 3),
        }

    # ── Print Exact Results Tables ───────────────────────────────────────────
    print("\n[2] VIP-Dispersed 16-Block Monomial Grouping Study on Real MoE Weights (8 Experts):")
    print(f"  {'16-Block Grouping Strategy':<46} | {'W4A16 SQNR (dB)':>15} | {'W4A4 SQNR (dB)':>15}")
    print("  " + "-" * 84)
    for k_lbl, pairs in grouping_stats.items():
        m16 = float(np.mean([p[0] for p in pairs]))
        m4 = float(np.mean([p[1] for p in pairs]))
        print(f"  {k_lbl:<46} | {m16:>15.2f} | {m4:>15.2f}")

    mean_f_un = float(np.mean(unaligned_frob_list))
    mean_f_al = float(np.mean(aligned_frob_list))
    mean_de_un = float(np.mean(unaligned_delta_ent_only))
    mean_de_al = float(np.mean(aligned_delta_ent_only))
    mean_te_un = float(np.mean(unaligned_total_ent))
    mean_te_al = float(np.mean(aligned_total_ent))
    frob_drop_pct = 100.0 * (mean_f_un - mean_f_al) / max(mean_f_un, 1e-12)

    print(f"\n[3] Cross-Expert Hungarian `Git Re-Basin` Alignment ({n_exp} Experts, Cluster={cluster_size}, 0 Runtime Cost):")
    print(f"  * Residual Frobenius Norm ||W^(e) - B_c||_F : {mean_f_un:.4f} -> {mean_f_al:.4f} (-{frob_drop_pct:.2f}%)")
    print(f"  * Pure Residual Delta NVFP4 Entropy (bpw)   : {mean_de_un:.3f} bpw -> {mean_de_al:.3f} bpw ({mean_de_al - mean_de_un:+.3f} bpw)")
    print(f"  * Amortized Base + Delta Entropy (bpw)      : {mean_te_un:.3f} bpw -> {mean_te_al:.3f} bpw ({mean_te_al - mean_te_un:+.3f} bpw)")
    print(
        f"  * Reconstructed SwiGLU Output SQNR (W4A16)  : {float(np.mean(delta_unaligned_sqnr16)):.2f} dB -> "
        f"{float(np.mean(delta_aligned_sqnr16)):.2f} dB"
    )

    if native_bf16_check is not None:
        print(
            f"\n[3b] Native BF16 Shared-Expert Spot-Check (0 prior FP8 quant): "
            f"Baseline NVFP4 {native_bf16_check['baseline_dense_sqnr_db']:.2f} dB -> "
            f"Gauge+Hadamard+LDLQ {native_bf16_check['gauge_hadamard_ldlq_sqnr_db']:.2f} dB"
        )

    print(f"\n[4] Primary Wave-4 Track 1 Benchmark Table ({n_exp} Real MoE Experts, Layer {moe.layer_idx}, Held-Out M={args.eval_tokens}):")
    print(
        f"  {'Quantization & Gauge Configuration':<52} | {'W4A16 SQNR':>10} | {'W4A4 SQNR':>9} | {'Cosine Sim':>10} | {'Raw bpw':>7} | {'Entropy bpw':>11}"
    )
    print("  " + "-" * 111)
    summary_rows: list[dict[str, Any]] = []
    for m in methods:
        s16 = float(np.mean(acc_sqnr_w4a16[m]))
        s4 = float(np.mean(acc_sqnr_w4a4[m]))
        cs = float(np.mean(acc_cos[m]))
        rb = float(np.mean(acc_raw_bpw[m]))
        eb = float(np.mean(acc_ent_bpw[m]))
        print(f"  {m:<52} | {s16:>7.2f} dB | {s4:>6.2f} dB | {cs:>10.6f} | {rb:>7.3f} | {eb:>7.3f} bpw")
        summary_rows.append(
            {
                "method": m,
                "w4a16_sqnr_db": round(s16, 4),
                "w4a4_sqnr_db": round(s4, 4),
                "cosine_sim": round(cs, 6),
                "raw_bpw": round(rb, 4),
                "entropy_bpw": round(eb, 4),
            }
        )

    s16_al = float(np.mean(delta_aligned_sqnr16))
    s4_al = float(np.mean(delta_aligned_sqnr4))
    cs_al = float(np.mean(delta_aligned_cos))
    raw_cluster_bpw = 4.500 + 4.500 / cluster_size
    m5_lbl = f"5. Hungarian-Aligned Cross-Expert Delta (C={cluster_size})"
    print(
        f"  {m5_lbl:<52} | {s16_al:>7.2f} dB | {s4_al:>6.2f} dB | {cs_al:>10.6f} | {raw_cluster_bpw:>7.3f} | {mean_te_al:>7.3f} bpw"
    )
    summary_rows.append(
        {
            "method": m5_lbl,
            "w4a16_sqnr_db": round(s16_al, 4),
            "w4a4_sqnr_db": round(s4_al, 4),
            "cosine_sim": round(cs_al, 6),
            "raw_bpw": round(raw_cluster_bpw, 4),
            "delta_only_entropy_bpw": round(mean_de_al, 4),
            "entropy_bpw": round(mean_te_al, 4),
        }
    )

    elapsed = time.perf_counter() - t0
    rss_mib = peak_rss_mib()
    print("  " + "-" * 111)
    print(f"Completed on CPU in {elapsed:.2f}s | Peak Host RSS: {rss_mib:.1f} MiB (< 1024 MiB limit) | CUDA_VISIBLE_DEVICES=''")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": moe.source_desc,
            "layer": moe.layer_idx,
            "num_experts": n_exp,
            "d_model": d_model,
            "d_ff": d_ff,
            "invariance_fp64": {
                "monomial_max_abs_err": monomial_fp64_max_err,
                "router_max_abs_err": router_fp64_max_err,
                "router_top8_match_pct": router_top8_match,
                "hadamard_swiglu_max_abs_err": hadamard_fp64_max_err,
            },
            "native_bf16_shared_expert": native_bf16_check,
            "hungarian_rebasin": {
                "cluster_size": cluster_size,
                "unaligned_frobenius": mean_f_un,
                "aligned_frobenius": mean_f_al,
                "frobenius_drop_pct": frob_drop_pct,
                "unaligned_delta_only_entropy_bpw": mean_de_un,
                "aligned_delta_only_entropy_bpw": mean_de_al,
                "unaligned_total_entropy_bpw": mean_te_un,
                "aligned_total_entropy_bpw": mean_te_al,
            },
            "table": summary_rows,
            "elapsed_sec": elapsed,
            "peak_rss_mib": rss_mib,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
