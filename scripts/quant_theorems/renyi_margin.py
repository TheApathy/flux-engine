# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #23: alpha-Renyi (alpha=2) & Top-k Margin-Weighted Calibration Loss."""

from __future__ import annotations

import numpy as np


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    m = np.max(z, axis=-1, keepdims=True)
    shifted = z - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def renyi2_divergence(
    ref_logits: np.ndarray,
    quant_logits: np.ndarray,
    top_k: int = 16,
    eps: float = 1e-8,
) -> float:
    """Compute alpha=2 Renyi (chi^2 log-ratio) divergence on top-k reference tokens:
      L_Renyi2(p || q) = mean_m log( sum_{v in V_topk} p_v^2 / (q_v + eps) ) - baseline_min
    where p, q are normalized over V_topk so L_Renyi2 >= 0 and equals 0 iff q == p on V_topk.
    """
    zr = np.asarray(ref_logits, dtype=np.float64)
    zq = np.asarray(quant_logits, dtype=np.float64)
    if zr.ndim == 1:
        zr = zr[None, :]
        zq = zq[None, :]
    if zr.ndim != 2 or zr.shape[0] == 0 or zr.shape[1] == 0:
        raise ValueError(f"logits must be non-empty, got {zr.shape}")
    if zr.shape != zq.shape:
        raise ValueError(f"logit shapes differ: {zr.shape} vs {zq.shape}")
    if not (np.all(np.isfinite(zr)) and np.all(np.isfinite(zq))):
        raise ValueError("ref_logits and quant_logits must be finite")

    k = min(top_k, zr.shape[1])
    top_idx = np.argpartition(-zr, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(zr.shape[0])[:, None]
    zr_top = zr[rows, top_idx]
    zq_top = zq[rows, top_idx]

    p_top = np.exp(_log_softmax(zr_top))
    q_top = np.exp(_log_softmax(zq_top))
    ratio_sum = np.sum((p_top * p_top) / (q_top + eps), axis=1)
    # Since sum(p_top)=1 and sum(q_top)=1, log(ratio_sum) >= 0 (clamped at 0 for eps>0)
    return float(np.mean(np.maximum(np.log(np.maximum(ratio_sum, 1e-12)), 0.0)))


def margin_weighted_loss(
    ref_logits: np.ndarray,
    quant_logits: np.ndarray,
    top_k: int = 16,
    tau_m: float = 1.0,
) -> float:
    """Top-k margin preservation loss (SPEC.md #23):
      L_margin = sum_{v in topk \\ {v1}} exp(-(z_v1 - z_v)/tau_m) * ((z_hat_v1 - z_hat_v) - (z_v1 - z_v))^2.
    """
    zr = np.asarray(ref_logits, dtype=np.float64)
    zq = np.asarray(quant_logits, dtype=np.float64)
    if zr.ndim == 1:
        zr = zr[None, :]
        zq = zq[None, :]
    if zr.ndim != 2 or zr.shape[0] == 0 or zr.shape[1] == 0:
        raise ValueError(f"logits must be non-empty, got {zr.shape}")
    if zr.shape != zq.shape:
        raise ValueError(f"logit shapes differ: {zr.shape} vs {zq.shape}")
    if not (np.all(np.isfinite(zr)) and np.all(np.isfinite(zq))):
        raise ValueError("ref_logits and quant_logits must be finite")

    k = min(top_k, zr.shape[1])
    # Top-k sorted descending so col 0 is v1
    part = np.argpartition(-zr, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(zr.shape[0])[:, None]
    vals = zr[rows, part]
    order = np.argsort(-vals, axis=1)
    top_idx = part[rows, order]

    z1_r = zr[np.arange(zr.shape[0]), top_idx[:, 0]][:, None]
    z1_q = zq[np.arange(zq.shape[0]), top_idx[:, 0]][:, None]
    margin_r = z1_r - zr[rows, top_idx[:, 1:]]
    margin_q = z1_q - zq[rows, top_idx[:, 1:]]
    weights = np.exp(-np.maximum(margin_r, 0.0) / max(tau_m, 1e-6))
    return float(np.mean(np.sum(weights * ((margin_q - margin_r) ** 2), axis=1)))


def renyi2_margin_calib_loss(
    ref_logits: np.ndarray,
    quant_logits: np.ndarray,
    top_k: int = 16,
    tau_m: float = 1.0,
    margin_weight: float = 1.0,
    eps: float = 1e-8,
) -> float:
    """Combined L_Renyi2 + margin_weight * L_margin calibration loss."""
    r2 = renyi2_divergence(ref_logits, quant_logits, top_k=top_k, eps=eps)
    mg = margin_weighted_loss(ref_logits, quant_logits, top_k=top_k, tau_m=tau_m)
    return r2 + margin_weight * mg


def renyi2_margin_grad_wrt_quant_logits(
    ref_logits: np.ndarray,
    quant_logits: np.ndarray,
    top_k: int = 16,
    tau_m: float = 1.0,
    margin_weight: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Exact analytical gradient dL / d(quant_logits) for verification & calibration fitting."""
    zr = np.asarray(ref_logits, dtype=np.float64)
    zq = np.asarray(quant_logits, dtype=np.float64)
    squeeze = zr.ndim == 1
    if squeeze:
        zr = zr[None, :]
        zq = zq[None, :]
    m_rows, vocab = zr.shape
    k = min(top_k, vocab)
    part = np.argpartition(-zr, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(m_rows)[:, None]
    order = np.argsort(-zr[rows, part], axis=1)
    top_idx = part[rows, order]

    zr_top = zr[rows, top_idx]
    zq_top = zq[rows, top_idx]
    p_top = np.exp(_log_softmax(zr_top))
    q_top = np.exp(_log_softmax(zq_top))

    # d(log sum p^2 / (q + eps)) / dq_j = -(p_j^2 / (q_j + eps)^2) / sum_v(...)
    inv_term = (p_top * p_top) / ((q_top + eps) ** 2)
    denom = np.sum((p_top * p_top) / (q_top + eps), axis=1, keepdims=True)
    dl_dq = -inv_term / np.maximum(denom, 1e-18)
    # Softmax Jacobian: dL/dz_j = q_j * (dl_dq_j - sum_v q_v dl_dq_v)
    dot_q = np.sum(q_top * dl_dq, axis=1, keepdims=True)
    grad_top = (q_top * (dl_dq - dot_q)) / float(m_rows)

    # Margin term gradient
    margin_r = zr_top[:, :1] - zr_top[:, 1:]
    margin_q = zq_top[:, :1] - zq_top[:, 1:]
    w_m = np.exp(-np.maximum(margin_r, 0.0) / max(tau_m, 1e-6))
    diff_m = (2.0 * margin_weight / float(m_rows)) * w_m * (margin_q - margin_r)
    grad_top[:, 0] += np.sum(diff_m, axis=1)
    grad_top[:, 1:] -= diff_m

    grad_full = np.zeros_like(zq)
    grad_full[rows, top_idx] = grad_top
    return grad_full[0] if squeeze else grad_full
