# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #10: Shared-Centroid & Cross-Expert Residual MoE Decomposition."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SharedCentroidDecomposition:
    """W_e = W_centroid (BF16) + Delta_W_e across experts e = 0..E-1."""

    centroid: np.ndarray          # [...,] float32 rounded to BF16 precision
    residuals: np.ndarray         # [E, ...] float32 W_e - centroid
    raw_variance: float
    residual_variance: float


def _round_bf16_f32(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to raw uint16 BF16 storage (upper 16 bits of IEEE-754 f32)."""
    rounded = _round_bf16_f32(arr)
    return (rounded.view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 array back to float32."""
    u32 = np.asarray(arr_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def decompose_shared_centroid_moe(
    experts: np.ndarray,
    expert_weights: np.ndarray | None = None,
    bf16_round: bool = True,
) -> SharedCentroidDecomposition:
    """Compute cross-expert centroid W_bar and zero-mean residuals Delta_W_e = W_e - W_bar.

    Args:
        experts: [E, ...] tensor (e.g. [E, 2*I, H] for W13 or [E, H, I] for W2).
        expert_weights: optional [E] routing/Fisher weights (e.g. from Theorem #1/#4).
    """
    w = np.asarray(experts, dtype=np.float64)
    if w.ndim < 2 or w.shape[0] == 0:
        raise ValueError(f"experts must have leading expert dimension E >= 1, got {w.shape}")
    if expert_weights is None:
        centroid = np.mean(w, axis=0)
    else:
        ew = np.maximum(np.asarray(expert_weights, dtype=np.float64).reshape(-1), 0.0)
        if ew.shape[0] != w.shape[0] or np.sum(ew) <= 0.0:
            centroid = np.mean(w, axis=0)
        else:
            ew = ew / np.sum(ew)
            shape = (w.shape[0],) + (1,) * (w.ndim - 1)
            centroid = np.sum(w * ew.reshape(shape), axis=0)

    c_f32 = _round_bf16_f32(centroid) if bf16_round else centroid.astype(np.float32)
    residuals = (w.astype(np.float32) - c_f32[None, ...]).astype(np.float32)
    raw_var = float(np.var(w))
    res_var = float(np.var(residuals.astype(np.float64)))
    return SharedCentroidDecomposition(
        centroid=c_f32,
        residuals=residuals,
        raw_variance=raw_var,
        residual_variance=res_var,
    )


def pack_shared_centroid_tensors(
    layer_prefix: str,
    w13_centroid_f32: np.ndarray,
    w2_centroid_f32: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pack BF16 centroid tensors matching SPEC.md #10:
      - `{lp}.mlp.experts.qtip_w13_centroid` `[2*I, H]` (`uint16` BF16 bits)
      - `{lp}.mlp.experts.qtip_w2_centroid`  `[H, I]`   (`uint16` BF16 bits)
    """
    c13 = np.asarray(w13_centroid_f32, dtype=np.float32)
    c2 = np.asarray(w2_centroid_f32, dtype=np.float32)
    if c13.ndim != 2 or c2.ndim != 2:
        raise ValueError(f"centroids must be 2D, got {c13.shape} and {c2.shape}")
    return {
        f"{layer_prefix}.mlp.experts.qtip_w13_centroid": f32_to_bf16_u16(c13),
        f"{layer_prefix}.mlp.experts.qtip_w2_centroid": f32_to_bf16_u16(c2),
    }


def amortized_moe_forward_w13_w2(
    x: np.ndarray,
    w13_centroid: np.ndarray,
    w13_res_hat: np.ndarray,
    w2_centroid: np.ndarray,
    w2_res_hat: np.ndarray,
    expert_indices: np.ndarray,
    expert_probs: np.ndarray,
) -> np.ndarray:
    """Reference amortized evaluation matching SPEC.md #10:
      - Evaluate W13_centroid @ x once per token
      - Evaluate W2_centroid @ (sum_e p_e z_e) once per token!
    """
    x_f = np.asarray(x, dtype=np.float64)  # [M, H]
    m_tok, hidden = x_f.shape
    inter = w2_centroid.shape[1]
    base_13 = x_f @ w13_centroid.T  # [M, 2*I]
    z_weighted_sum = np.zeros((m_tok, inter), dtype=np.float64)
    out = np.zeros((m_tok, hidden), dtype=np.float64)
    top_k = expert_indices.shape[1]
    for m in range(m_tok):
        for k_i in range(top_k):
            e = int(expert_indices[m, k_i])
            p = float(expert_probs[m, k_i])
            h13 = base_13[m] + w13_res_hat[e] @ x_f[m]
            g, u = h13[:inter], h13[inter:]
            silu_g = g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))
            z_e = silu_g * u
            z_weighted_sum[m] += p * z_e
            out[m] += p * (w2_res_hat[e] @ z_e)
    out += z_weighted_sum @ w2_centroid.T
    return out
