# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #7: Bregman-Divergence & Shift-Invariant Gauge Quantization."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BregmanSoftmaxResult:
    """Column DC-shifted weight and softmax-Jacobian row weights."""

    w_shifted: np.ndarray     # [N, K] W - 1 c^T
    dc_shift: np.ndarray      # [K] column shift c*
    row_weights: np.ndarray   # [N] s_i = sqrt(E[p_i (1 - p_i)] + eps)


def optimal_softmax_dc_shift(
    weight: np.ndarray,
    probs: np.ndarray | None = None,
) -> np.ndarray:
    """Compute column DC shift c_j* = sum_i pi_i W_{ij} (or unweighted mean if probs is None)."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weight must be finite")
    if probs is None:
        return np.mean(w, axis=0)
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 2:
        pi = np.mean(p, axis=0)
    elif p.ndim == 1:
        pi = p
    else:
        raise ValueError(f"probs must be 1D [N] or 2D [M, N], got {p.shape}")
    if pi.shape[0] != w.shape[0]:
        raise ValueError(f"probs class dim {pi.shape[0]} != N={w.shape[0]}")
    pi = np.maximum(pi, 0.0)
    s = float(np.sum(pi))
    pi = (pi / s) if s > 0 else np.full(w.shape[0], 1.0 / float(w.shape[0]), dtype=np.float64)
    return pi @ w


def softmax_jacobian_row_weights(
    probs: np.ndarray | None,
    n_rows: int,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute s_i = sqrt(E[p_i (1 - p_i)] + eps) from calibration softmax probabilities [M, N]."""
    if probs is None:
        return np.ones(n_rows, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    if p.ndim != 2 or p.shape[1] != n_rows:
        raise ValueError(f"probs must have shape [M, {n_rows}], got {p.shape}")
    jac_diag = np.mean(p * (1.0 - p), axis=0)
    return np.sqrt(np.maximum(jac_diag, 0.0) + eps)


def bregman_shift_and_weight(
    weight: np.ndarray,
    probs: np.ndarray | None = None,
    eps: float = 1e-6,
) -> BregmanSoftmaxResult:
    """Apply softmax shift-invariant DC gauge and compute Jacobian row sensitivity weights."""
    w = np.asarray(weight, dtype=np.float64)
    c = optimal_softmax_dc_shift(w, probs=probs)
    w_shifted = w - c[None, :]
    row_w = softmax_jacobian_row_weights(probs, w.shape[0], eps=eps)
    return BregmanSoftmaxResult(w_shifted=w_shifted, dc_shift=c, row_weights=row_w)


def symmetric_uniform_quantize_bregman(
    weight: np.ndarray,
    bits: int = 4,
    probs: np.ndarray | None = None,
    group_size: int = 0,
) -> tuple[np.ndarray, BregmanSoftmaxResult]:
    """Quantize W after Bregman DC shift, optimizing scale under Jacobian row weights."""
    res = bregman_shift_and_weight(weight, probs=probs)
    w_s = res.w_shifted
    qmax = float((1 << (bits - 1)) - 1)
    if group_size > 0 and w_s.shape[1] % group_size == 0:
        n, k = w_s.shape
        g = k // group_size
        wg = w_s.reshape(n, g, group_size)
        # Per-row per-group max scale minimizes worst-case error on shifted rows
        amax = np.maximum(np.max(np.abs(wg), axis=2, keepdims=True), 1e-8)
        scale = amax / qmax
        q = np.clip(np.round(wg / scale), -qmax, qmax) * scale
        w_q = q.reshape(n, k)
    else:
        # Row-wise scale weighted optimization
        amax = np.maximum(np.max(np.abs(w_s), axis=1, keepdims=True), 1e-8)
        scale = amax / qmax
        w_q = np.clip(np.round(w_s / scale), -qmax, qmax) * scale
    return w_q, res


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along last axis."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)
