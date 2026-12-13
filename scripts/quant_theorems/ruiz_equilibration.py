# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #6: Ruiz / Sinkhorn-Knopp Matrix Equilibration."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RuizEquilibrationResult:
    """Equilibrated matrix W_eq = diag(d_r) @ W @ diag(d_c) and diagonal gauges."""

    w_eq: np.ndarray  # [N, K]
    d_r: np.ndarray   # [N]
    d_c: np.ndarray   # [K]
    initial_row_col_ratio: float
    final_row_col_ratio: float


def dynamic_range_ratio(mat: np.ndarray, eps: float = 1e-12) -> float:
    """Measure l_inf row/col dynamic range ratio max(|row_inf|, |col_inf|) / min(...)."""
    a = np.abs(np.asarray(mat, dtype=np.float64))
    row_max = np.max(a, axis=1)
    col_max = np.max(a, axis=0)
    combined = np.concatenate([row_max, col_max])
    pos = combined[combined > eps]
    if pos.size == 0:
        return 1.0
    return float(np.max(pos) / np.min(pos))


def ruiz_equilibrate(
    weight: np.ndarray,
    iters: int = 12,
    eps: float = 1e-12,
) -> RuizEquilibrationResult:
    """Perform T-step alternating l_inf Ruiz equilibration: W_eq = D_r W D_c."""
    w = np.asarray(weight, dtype=np.float64).copy()
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"weight must be non-empty 2D, got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weight must be finite")
    n_rows, k_cols = w.shape
    init_ratio = dynamic_range_ratio(w, eps=eps)
    d_r = np.ones(n_rows, dtype=np.float64)
    d_c = np.ones(k_cols, dtype=np.float64)

    for _ in range(iters):
        r_inf = np.max(np.abs(w), axis=1)
        s_r = np.where(r_inf > eps, 1.0 / np.sqrt(r_inf + eps), 1.0)
        w *= s_r[:, None]
        d_r *= s_r

        c_inf = np.max(np.abs(w), axis=0)
        s_c = np.where(c_inf > eps, 1.0 / np.sqrt(c_inf + eps), 1.0)
        w *= s_c[None, :]
        d_c *= s_c

    final_ratio = dynamic_range_ratio(w, eps=eps)
    return RuizEquilibrationResult(
        w_eq=w,
        d_r=d_r,
        d_c=d_c,
        initial_row_col_ratio=init_ratio,
        final_row_col_ratio=final_ratio,
    )


def fold_ruiz_into_pair(
    w_upstream: np.ndarray,
    w_downstream: np.ndarray,
    d_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold column scaling D_c from downstream matrix W_down' = W_down D_c into W_up' = D_c^{-1} W_up.

    Preserves W_down @ W_up = (W_down D_c) @ (D_c^{-1} W_up) identically at zero runtime cost.
    """
    wu = np.asarray(w_upstream, dtype=np.float64)
    wd = np.asarray(w_downstream, dtype=np.float64)
    dc = np.asarray(d_c, dtype=np.float64).reshape(-1)
    if wu.shape[0] != dc.shape[0] or wd.shape[1] != dc.shape[0]:
        raise ValueError("incompatible dimensions for Ruiz pair folding")
    return wu / dc[:, None], wd * dc[None, :]
