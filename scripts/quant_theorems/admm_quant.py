# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #20: Global ADMM / Proximal-Splitting Discrete Quantization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class AdmmQuantResult:
    """Result of row-major [N, K] ADMM discrete quantization under metric H."""

    w_quant: np.ndarray     # [N, K] best quantized weight matrix
    row_scales: np.ndarray  # [N] per-row scales (if uniform fallback)
    h_mse_history: tuple[float, ...]
    best_h_mse: float


def h_weighted_mse(w_ref: np.ndarray, w_hat: np.ndarray, h_in: np.ndarray) -> float:
    """Compute tr((W_hat - W) H (W_hat - W)^T) on row-major [N, K] matrices."""
    diff = np.asarray(w_hat, dtype=np.float64) - np.asarray(w_ref, dtype=np.float64)
    h = np.asarray(h_in, dtype=np.float64)
    return float(np.sum((diff @ h) * diff))


def _default_sym_quantize(
    z_plus_u: np.ndarray,
    bits: int,
    row_scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    qmax = float((1 << (bits - 1)) - 1)
    if row_scales is None:
        scales = np.maximum(np.max(np.abs(z_plus_u), axis=1), 1e-8) / qmax
    else:
        scales = row_scales
    q = np.clip(np.round(z_plus_u / scales[:, None]), -qmax, qmax) * scales[:, None]
    return q, scales


def admm_quantize(
    weight: np.ndarray,
    h_in: np.ndarray,
    bits: int = 4,
    iters: int = 10,
    rho: float | None = None,
    prox_quant_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    fix_scales_from_init: bool = False,
) -> AdmmQuantResult:
    """Solve min_Q tr((Q - W) H (Q - W)^T) s.t. Q in Q_discrete via ADMM on [N, K].

    Updates (SPEC.md #20):
      1. Z^{k+1} = (W H + rho (Q^k - U^k)) (H + rho I)^{-1}
      2. Q^{k+1} = Pi_Q(Z^{k+1} + U^k)
      3. U^{k+1} = U^k + Z^{k+1} - Q^{k+1}
    """
    w = np.asarray(weight, dtype=np.float64)
    h = 0.5 * (np.asarray(h_in, dtype=np.float64) + np.asarray(h_in, dtype=np.float64).T)
    if bits < 2:
        raise ValueError(f"admm_quantize requires bits >= 2, got {bits}")
    if w.ndim != 2 or h.shape != (w.shape[1], w.shape[1]):
        raise ValueError(f"weight {w.shape} incompatible with H {h.shape}")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(h))):
        raise ValueError("weight and h_in must be finite")
    k_dim = w.shape[1]

    diag_mean = max(float(np.mean(np.diag(h))), 1e-8)
    rho_val = (0.5 * diag_mean) if rho is None else float(rho)
    rho_val = max(rho_val, 1e-8)

    # Precompute Cholesky factor L of (H + rho I)
    h_reg = h + rho_val * np.eye(k_dim, dtype=np.float64)
    l_chol = np.linalg.cholesky(h_reg)
    # Solve (H + rho I) X = B^T via Cholesky forward/back-substitution
    wh = w @ h

    qmax = float((1 << (bits - 1)) - 1)
    init_scales = np.maximum(np.max(np.abs(w), axis=1), 1e-8) / qmax
    fixed_scales = init_scales if fix_scales_from_init else None

    def project(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if prox_quant_fn is not None:
            return np.asarray(prox_quant_fn(mat), dtype=np.float64), init_scales
        return _default_sym_quantize(mat, bits=bits, row_scales=fixed_scales)

    q_cur, cur_scales = project(w)
    u_cur = np.zeros_like(w)

    best_q = q_cur.copy()
    best_scales = cur_scales.copy()
    best_mse = h_weighted_mse(w, q_cur, h)
    history: list[float] = [best_mse]

    for _ in range(max(iters, 0)):
        rhs = wh + rho_val * (q_cur - u_cur)
        # Solve L Y = rhs^T, then L^T Z^T = Y => Z = (solve(L^T, solve(L, rhs^T)))^T
        y_tmp = np.linalg.solve(l_chol, rhs.T)
        z_next = np.linalg.solve(l_chol.T, y_tmp).T

        q_next, next_scales = project(z_next + u_cur)
        u_next = u_cur + z_next - q_next

        mse = h_weighted_mse(w, q_next, h)
        history.append(mse)
        if mse < best_mse:
            best_mse = mse
            best_q = q_next.copy()
            best_scales = next_scales.copy()
        q_cur = q_next
        u_cur = u_next

    return AdmmQuantResult(
        w_quant=best_q,
        row_scales=best_scales,
        h_mse_history=tuple(history),
        best_h_mse=best_mse,
    )
