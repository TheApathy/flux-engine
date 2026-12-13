# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #16: SwiGLU Bilinear-Branch Exact Diagonal Gauge."""

from __future__ import annotations

import numpy as np


def compute_swiglu_diagonal_gauge(
    w_up: np.ndarray,
    w_down: np.ndarray,
    alpha: float = 0.5,
    d_min: float = 0.125,
    d_max: float = 8.0,
) -> np.ndarray:
    """Compute optimal intermediate diagonal gauge:
      D_j* = clip((||W_down[:, j]||_2 / ||W_up[j, :]||_2)^alpha, d_min, d_max)
    so W_up' = D W_up and W_down' = W_down D^{-1} balance branch norms with zero FLOPs.
    """
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    if wu.ndim != 2 or wd.ndim != 2 or wu.shape[0] != wd.shape[1]:
        raise ValueError(f"incompatible SwiGLU pair shapes: W_up={wu.shape}, W_down={wd.shape}")
    up_norms = np.maximum(np.linalg.norm(wu, axis=1), 1e-12)
    down_norms = np.maximum(np.linalg.norm(wd, axis=0), 1e-12)
    d = np.power(down_norms / up_norms, alpha)
    return np.clip(d, d_min, d_max)


def apply_swiglu_balance(
    w_up: np.ndarray,
    w_down: np.ndarray,
    d_gauge: np.ndarray | None = None,
    alpha: float = 0.5,
    d_min: float = 0.125,
    d_max: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (W_up', W_down', D) where W_up' = D W_up, W_down' = W_down D^{-1}.

    Since silu(W_gate x) * (W_up x) is linear in W_up, W_down (silu(W_gate x) * (D W_up x)) D^{-1}
    equals W_down (silu(W_gate x) * (W_up x)) identically!
    """
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    d = compute_swiglu_diagonal_gauge(wu, wd, alpha=alpha, d_min=d_min, d_max=d_max) if d_gauge is None else np.asarray(d_gauge, dtype=np.float64)
    return wu * d[:, None], wd / d[None, :], d
