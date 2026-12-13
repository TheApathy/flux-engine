# SPDX-License-Identifier: AGPL-3.0-only
"""Shard 1 Non-Routed Tensor Pipeline (Theorems #2, #5, #7, #11, #14, #18, #19, #23).

Only invoked by `quantize_qwen4_qtip.py` when one or more opt-in Shard 1 theorem
flags are enabled. Preserves byte-for-byte legacy Shard 1 when all flags are unset
and preserves `load_layers.rs:854-931` `config.json` validity.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping
import numpy as np

from .bregman_softmax import bregman_shift_and_weight, softmax_rows
from .gdn_nullspace_comp import solve_nullspace_scale_comp
from .gl_whitening import compute_gl_whitening_pair, fold_gl_whitening_pair
from .kronecker_peel import van_loan_pitsianis_kronecker
from .lattice_d4_e8 import quantize_lattice_blocks
from .procrustes_align import fold_procrustes_pair, solve_orthogonal_procrustes
from .renyi_margin import renyi2_margin_calib_loss
from .spike_peeling import peel_weighted_spikes


_GDN_QKV_PROJ_RE = re.compile(r"^(model\.(?:language_model\.)?layers\.\d+\.linear_attn)\.in_proj_qkv\.weight$")
_GDN_OUT_PROJ_RE = re.compile(r"^(model\.(?:language_model\.)?layers\.\d+\.linear_attn)\.out_proj\.weight$")
_ATTN_O_PROJ_RE = re.compile(r"^(model\.(?:language_model\.)?layers\.\d+\.self_attn)\.o_proj\.weight$")
_ROUTER_RE = re.compile(r"^(model\.(?:language_model\.)?layers\.\d+\.mlp\.gate)\.weight$")
_DENSE_MLP_RE = re.compile(
    r"^(model\.(?:language_model\.)?layers\.\d+\.mlp\.(?:shared_expert\.)?(?:gate_proj|up_proj|down_proj))\.weight$"
)
KRONECKER_MAX_N1_M2 = 4096


@dataclass(frozen=True)
class Shard1TheoremConfig:
    """Opt-in Shard 1 theorem configuration (all disabled by default)."""

    bregman_softmax: bool = False
    gl_whitening: bool = False
    gdn_nullspace_comp: bool = False
    spike_peel_rank: int = 0
    kronecker_peel: bool = False
    procrustes_realign: bool = False
    lattice: str = "none"
    calib_loss: str = "mse"
    gdn_qkv_dims: tuple[int, int, int] | None = None
    norm_free_gdn_kv: bool = False

    def any_enabled(self) -> bool:
        return (
            self.bregman_softmax
            or self.gl_whitening
            or self.gdn_nullspace_comp
            or self.spike_peel_rank > 0
            or self.kronecker_peel
            or self.procrustes_realign
            or self.lattice != "none"
        )


def _round_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _f32_from_array(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    return np.asarray(arr, dtype=np.float64)


def _quantize_4bit_sym(mat: np.ndarray) -> np.ndarray:
    sc = np.maximum(np.max(np.abs(mat), axis=1, keepdims=True), 1e-8) / 7.0
    return np.clip(np.round(mat / sc), -7.0, 7.0) * sc


def process_shard1_tensors_np(
    non_routed: dict[str, np.ndarray],
    cfg: Shard1TheoremConfig,
    calib_activations: Mapping[str, np.ndarray] | None = None,
    calib_probs: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Transform non-routed Shard 1 tensors in numpy representation (BF16 stored as uint16 or float32).

    Returns `(updated_tensors, stats)` without mutating input dict in place.
    `qtip.hyb2048_lut` and non-target tensors pass through untouched.
    """
    out = dict(non_routed)
    if not cfg.any_enabled():
        return out, {"shard1_modified": 0}

    modified = 0
    renyi_losses: list[float] = []
    calib_x = calib_activations or {}
    calib_p = calib_probs or {}

    # 1. Theorem #7 (+ #23): Bregman shift-invariant gauge on lm_head.weight & MoE routers
    if cfg.bregman_softmax:
        for key in list(out.keys()):
            if key == "lm_head.weight" or _ROUTER_RE.match(key):
                w = _f32_from_array(out[key])
                if w.ndim != 2:
                    continue
                probs = calib_p.get(key)
                if probs is None and key in calib_x:
                    x_act = np.asarray(calib_x[key], dtype=np.float64)
                    if x_act.ndim == 2 and x_act.shape[1] == w.shape[1] and x_act.shape[0] > 0:
                        probs = softmax_rows(x_act @ w.T)
                res = bregman_shift_and_weight(w, probs=probs)
                if cfg.calib_loss == "renyi2_margin" and key in calib_x:
                    x_act = np.asarray(calib_x[key], dtype=np.float64)
                    if x_act.ndim == 2 and x_act.shape[1] == w.shape[1] and x_act.shape[0] > 0:
                        z_ref = x_act @ w.T
                        w_bf16_f64 = _f32_from_array(_round_bf16_u16(res.w_shifted))
                        z_shifted = x_act @ w_bf16_f64.T
                        renyi_losses.append(renyi2_margin_calib_loss(z_ref, z_shifted))
                out[key] = (
                    _round_bf16_u16(res.w_shifted)
                    if out[key].dtype == np.uint16
                    else res.w_shifted.astype(out[key].dtype)
                )
                modified += 1

    # 2. Theorem #14: Offline norm-free GL(d) whitening on GDN (K, V) pairs
    if cfg.gl_whitening:
        for key in list(out.keys()):
            m = _GDN_QKV_PROJ_RE.match(key)
            if not m:
                continue
            prefix = m.group(1)
            qkv = _f32_from_array(out[key])
            x_act = calib_x.get(prefix)
            if x_act is None or qkv.ndim != 2:
                continue
            xc = np.asarray(x_act, dtype=np.float64)
            if xc.ndim != 2 or xc.shape[0] == 0 or xc.shape[1] != qkv.shape[1]:
                continue
            if cfg.gdn_qkv_dims is not None:
                q_dim, k_dim, v_dim = cfg.gdn_qkv_dims
                if q_dim + k_dim + v_dim != qkv.shape[0] or k_dim != v_dim:
                    continue
                k_start, v_start, v_end = q_dim, q_dim + k_dim, q_dim + k_dim + v_dim
            elif cfg.norm_free_gdn_kv and qkv.shape[0] % 3 == 0:
                d_split = qkv.shape[0] // 3
                k_start, v_start, v_end = d_split, 2 * d_split, 3 * d_split
            else:
                # Without explicit norm-free QKV split dims, do not guess unequal GDN dims
                continue

            wk = qkv[k_start:v_start]
            wv = qkv[v_start:v_end]
            k_act = xc @ wk.T
            v_act = xc @ wv.T
            sq = (k_act.T @ k_act) / float(k_act.shape[0])
            sk = (v_act.T @ v_act) / float(v_act.shape[0])
            gauge = compute_gl_whitening_pair(sq, sk)
            wk_new, wv_new = fold_gl_whitening_pair(wk, wv, gauge)
            qkv_new = qkv.copy()
            qkv_new[k_start:v_start] = wk_new
            qkv_new[v_start:v_end] = wv_new
            out[key] = (
                _round_bf16_u16(qkv_new)
                if out[key].dtype == np.uint16
                else qkv_new.astype(out[key].dtype)
            )
            modified += 1

    # 3. Theorem #5: GDN Nullspace Compensation on linear_attn.out_proj
    if cfg.gdn_nullspace_comp:
        for key in list(out.keys()):
            m = _GDN_OUT_PROJ_RE.match(key)
            if not m:
                continue
            prefix = m.group(1)
            x_act = calib_x.get(f"{prefix}.out_proj")
            y_ref = calib_x.get(f"{prefix}.out_proj_ref")
            if x_act is not None and y_ref is not None:
                w = _f32_from_array(out[key])
                scales, _, _ = solve_nullspace_scale_comp(w, x_act, y_ref)
                w_comp = w * scales[None, :]
                out[key] = (
                    _round_bf16_u16(w_comp)
                    if out[key].dtype == np.uint16
                    else w_comp.astype(out[key].dtype)
                )
                modified += 1

    # 4. Theorem #18: Orthogonal Procrustes on linear attention (v_proj, o_proj) pairs
    if cfg.procrustes_realign:
        for key in list(out.keys()):
            m = _ATTN_O_PROJ_RE.match(key)
            if not m:
                continue
            prefix = m.group(1)
            v_key = f"{prefix}.v_proj.weight"
            if v_key not in out:
                continue
            wo = _f32_from_array(out[key])
            wv = _f32_from_array(out[v_key])
            if wo.ndim != 2 or wv.ndim != 2 or wo.shape[1] != wv.shape[0]:
                continue
            wo_hat = _f32_from_array(_round_bf16_u16(wo))
            h_in = None
            x_v = calib_x.get(f"{prefix}.o_proj")
            if x_v is not None:
                xv = np.asarray(x_v, dtype=np.float64)
                if xv.ndim == 2 and xv.shape[0] > 0 and xv.shape[1] == wo.shape[1]:
                    h_in = (xv.T @ xv) / float(xv.shape[0])
            r_opt = solve_orthogonal_procrustes(wo, wo_hat, h_in=h_in)
            wv_new, wo_new = fold_procrustes_pair(wv, wo_hat, r_opt)
            out[v_key] = _round_bf16_u16(wv_new) if out[v_key].dtype == np.uint16 else wv_new.astype(out[v_key].dtype)
            out[key] = _round_bf16_u16(wo_new) if out[key].dtype == np.uint16 else wo_new.astype(out[key].dtype)
            modified += 2

    # 5. Theorem #11: D4 / E8 lattice quantization on Shard 1 dense MLP weights
    if cfg.lattice != "none":
        lat_key_suffix = "d4_codes" if cfg.lattice == "d4" else "e8_codes"
        dim_req = 4 if cfg.lattice == "d4" else 8
        lattice_modified = 0
        for key in list(out.keys()):
            m = _DENSE_MLP_RE.match(key)
            if not m:
                continue
            prefix = m.group(1)
            w = _f32_from_array(out[key])
            if w.ndim != 2 or w.shape[1] % dim_req != 0:
                continue
            w_hat, codes, scales = quantize_lattice_blocks(w, lattice=cfg.lattice)
            out[key] = _round_bf16_u16(w_hat) if out[key].dtype == np.uint16 else w_hat.astype(out[key].dtype)
            out[f"{prefix}.{lat_key_suffix}"] = codes.astype(np.float32)
            out[f"{prefix}.lattice_scales"] = scales.astype(np.float32)
            lattice_modified += 1
            modified += 1
        if lattice_modified == 0:
            raise ValueError(
                f"--lattice {cfg.lattice} targets Shard 1 dense MLP weights, but none with K % {dim_req} == 0 were found; "
                "QTIP-MoE routed experts require trellis quantization (--lattice none)"
            )

    # 6. Theorem #2: EYM Spike Peeling on lm_head.weight (emits lm_head.spike_u / lm_head.spike_vt)
    if cfg.spike_peel_rank > 0 and "lm_head.weight" in out:
        w_lm = _f32_from_array(out["lm_head.weight"])
        if w_lm.ndim == 2 and cfg.spike_peel_rank < min(w_lm.shape):
            peeled = peel_weighted_spikes(w_lm, rank=cfg.spike_peel_rank, bf16_round=True)
            out["lm_head.weight"] = (
                _round_bf16_u16(peeled.residual)
                if out["lm_head.weight"].dtype == np.uint16
                else peeled.residual.astype(out["lm_head.weight"].dtype)
            )
            out["lm_head.spike_u"] = _round_bf16_u16(peeled.u_bf16)
            out["lm_head.spike_vt"] = _round_bf16_u16(peeled.vt_bf16)
            modified += 1

    # 7. Theorem #19: Nearest Kronecker Peel on lm_head.weight with n1 * m2 <= 4096
    if cfg.kronecker_peel and "lm_head.weight" in out:
        w_lm = _f32_from_array(out["lm_head.weight"])
        if w_lm.ndim == 2:
            kron_res = van_loan_pitsianis_kronecker(w_lm, bf16_round=True, max_n1_m2=KRONECKER_MAX_N1_M2)
            out["lm_head.weight"] = (
                _round_bf16_u16(kron_res.residual)
                if out["lm_head.weight"].dtype == np.uint16
                else kron_res.residual.astype(out["lm_head.weight"].dtype)
            )
            out["lm_head.kron_a"] = _round_bf16_u16(kron_res.a_bf16)
            out["lm_head.kron_b"] = _round_bf16_u16(kron_res.b_bf16)
            modified += 1

    stats: dict[str, Any] = {"shard1_modified": modified}
    if renyi_losses:
        stats["mean_renyi2_margin_loss"] = float(np.mean(renyi_losses))
    return out, stats


def process_shard1_torch(
    non_routed: dict[str, "object"],
    cfg: Shard1TheoremConfig,
    calib_activations: Mapping[str, np.ndarray] | None = None,
    calib_probs: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, "object"], dict[str, Any]]:
    """Torch-tensor wrapper over `process_shard1_tensors_np` preserving BF16/FP16/FP32/FP8 dtypes."""
    if not cfg.any_enabled():
        return non_routed, {"shard1_modified": 0}
    import torch

    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    np_map: dict[str, np.ndarray] = {}
    bf16_keys: set[str] = set()
    fp8_scales: dict[str, tuple[str | None, "torch.Tensor"]] = {}
    orig_dtypes: dict[str, "torch.dtype"] = {}

    for k, v in non_routed.items():
        if not isinstance(v, torch.Tensor):
            continue
        if v.dtype in (torch.bfloat16, torch.float16, torch.float32):
            orig_dtypes[k] = v.dtype
            if v.dtype == torch.bfloat16:
                bf16_keys.add(k)
                np_map[k] = v.detach().cpu().view(torch.uint16).numpy()
            else:
                np_map[k] = v.detach().cpu().numpy()
        elif fp8_dtype is not None and v.dtype == fp8_dtype and k.endswith(".weight"):
            # Dequantize FP8 E4M3 using sibling weight_scale_inv when present
            prefix = k[: -len(".weight")]
            scale_key = f"{prefix}.weight_scale_inv"
            w_f32 = v.detach().cpu().to(torch.float32)
            if scale_key in non_routed and isinstance(non_routed[scale_key], torch.Tensor):
                sc_t = non_routed[scale_key].detach().cpu().to(torch.float32)
                if sc_t.ndim == 2 and w_f32.ndim == 2 and w_f32.shape[0] % sc_t.shape[0] == 0 and w_f32.shape[1] % sc_t.shape[1] == 0:
                    bh = w_f32.shape[0] // sc_t.shape[0]
                    bw = w_f32.shape[1] // sc_t.shape[1]
                    w_f32 = w_f32 * sc_t.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)
                elif sc_t.ndim == 1 and w_f32.ndim == 2:
                    w_f32 = w_f32 * sc_t[:, None]
                else:
                    w_f32 = w_f32 * sc_t
                fp8_scales[k] = (scale_key, sc_t)
            else:
                fp8_scales[k] = (None, torch.tensor(1.0))
            orig_dtypes[k] = fp8_dtype
            np_map[k] = w_f32.numpy()

    updated_np, stats = process_shard1_tensors_np(
        np_map, cfg, calib_activations=calib_activations, calib_probs=calib_probs
    )
    out = dict(non_routed)
    for k, arr in updated_np.items():
        if k in bf16_keys or k.endswith((".spike_u", ".spike_vt", ".kron_a", ".kron_b")):
            out[k] = torch.from_numpy(np.ascontiguousarray(arr)).view(torch.bfloat16)
        elif k in fp8_scales:
            scale_key, _ = fp8_scales[k]
            w_new = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)
            if scale_key is not None and scale_key in non_routed:
                # Re-quantize cleanly back to FP8 E4M3 with updated per-block/row scale_inv
                sc_old = non_routed[scale_key].detach().cpu().to(torch.float32)
                if sc_old.ndim == 2 and w_new.ndim == 2 and w_new.shape[0] % sc_old.shape[0] == 0 and w_new.shape[1] % sc_old.shape[1] == 0:
                    bh = w_new.shape[0] // sc_old.shape[0]
                    bw = w_new.shape[1] // sc_old.shape[1]
                    blk = w_new.view(sc_old.shape[0], bh, sc_old.shape[1], bw)
                    sc_new = blk.abs().amax(dim=(1, 3)).clamp_min(1e-8) / 448.0
                    q_fp8 = (blk / sc_new[:, None, :, None]).clamp(-448.0, 448.0).view_as(w_new).to(fp8_dtype)
                    out[k] = q_fp8
                    out[scale_key] = sc_new.to(non_routed[scale_key].dtype)
                    continue
            sc_s = w_new.abs().amax().clamp_min(1e-8) / 448.0
            out[k] = (w_new / sc_s).clamp(-448.0, 448.0).to(fp8_dtype)
        elif k.endswith((".d4_codes", ".e8_codes", ".lattice_scales")):
            out[k] = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)
        elif k in orig_dtypes:
            out[k] = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=orig_dtypes[k])
    return out, stats
