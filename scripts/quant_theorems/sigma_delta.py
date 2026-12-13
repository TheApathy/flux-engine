# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #13: Spectral Sigma-Delta Noise-Shaping Quantization Along K."""

from __future__ import annotations

import numpy as np


def fit_spectral_sigma_delta_coeffs(
    h_in: np.ndarray | None,
    order: int = 1,
) -> tuple[float, float]:
    """Compute stability-clamped noise-shaping coefficients (alpha1, alpha2) from H_in."""
    if order not in (0, 1, 2):
        raise ValueError(f"sigma_delta order must be 0, 1, or 2, got {order}")
    if order == 0:
        return 0.0, 0.0
    if h_in is None:
        return (0.75, 0.0) if order == 1 else (0.95, -0.35)

    h = np.asarray(h_in, dtype=np.float64)
    k = h.shape[0]
    if k < 3:
        return (0.5, 0.0) if order == 1 else (0.75, -0.25)

    # Estimate lag-1 and lag-2 normalized autocorrelation of H along K (for e^T H e suppression)
    d = np.maximum(np.diag(h), 1e-12)
    r1 = float(np.mean(np.diag(h, k=1) / np.sqrt(d[:-1] * d[1:])))
    if order == 1:
        # Transfer function 1 - alpha1 z^{-1}: optimal feedback alpha1 tracks lag-1 correlation
        alpha1 = float(np.clip(r1, -0.85, 0.85))
        if abs(alpha1) < 0.05:
            alpha1 = 0.65
        return alpha1, 0.0

    r2 = float(np.mean(np.diag(h, k=2) / np.sqrt(d[:-2] * d[2:])))
    # Solve 2x2 Yule-Walker with stability triangle clamping: |a2| < 1, a2 + a1 < 1, a2 - a1 < 1
    denom = max(1.0 - r1 * r1, 1e-4)
    a1 = (r1 * (1.0 - r2)) / denom
    a2 = (r2 - r1 * r1) / denom
    # Clamp into strictly stable Jury triangle with margin
    a2 = float(np.clip(a2, -0.75, 0.75))
    max_a1 = 0.90 * (1.0 - abs(a2))
    a1 = float(np.clip(a1, -max_a1, max_a1))
    return a1, a2


def sigma_delta_quantize(
    weight: np.ndarray,
    bits: int = 4,
    order: int = 1,
    h_in: np.ndarray | None = None,
    coeffs: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Row-wise Sigma-Delta noise-shaping along K for [N, K] weight matrix.

    Returns (w_hat [N, K], row_scales [N], max_abs_error_state).
    """
    if order not in (0, 1, 2):
        raise ValueError(f"sigma_delta order must be 0, 1, or 2, got {order}")
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weight must be finite")
    n_rows, k_cols = w.shape
    qmax = float((1 << (bits - 1)) - 1)
    row_scales = np.maximum(np.max(np.abs(w), axis=1), 1e-8) / qmax

    if order == 0:
        q = np.clip(np.round(w / row_scales[:, None]), -qmax, qmax) * row_scales[:, None]
        return q, row_scales, float(np.max(np.abs(w - q)))

    a1, a2 = fit_spectral_sigma_delta_coeffs(h_in, order=order) if coeffs is None else coeffs
    q_out = np.empty_like(w)
    e1 = np.zeros(n_rows, dtype=np.float64)
    e2 = np.zeros(n_rows, dtype=np.float64)
    max_err_state = 0.0

    for k in range(k_cols):
        u_k = w[:, k] + a1 * e1 + a2 * e2
        q_k = np.clip(np.round(u_k / row_scales), -qmax, qmax) * row_scales
        e_k = np.clip(u_k - q_k, -4.0 * row_scales, 4.0 * row_scales)
        q_out[:, k] = q_k
        max_err_state = max(max_err_state, float(np.max(np.abs(e_k))))
        e2 = e1
        e1 = e_k

    return q_out, row_scales, max_err_state
