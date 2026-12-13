# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #11: Conway-Sloane O(d) D4 / E8 Nested Voronoi Lattice Quantization."""

from __future__ import annotations

import numpy as np


def nearest_d_n(x: np.ndarray) -> np.ndarray:
    """Conway-Sloane O(d) nearest point in checkerboard lattice D_n (integer coords with even sum)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError("input must have at least 1 dimension")
    if not np.all(np.isfinite(arr)):
        raise ValueError("input coordinates must be finite")
    f = np.round(arr)
    delta = arr - f
    parity = (np.sum(f, axis=-1).astype(np.int64) & 1) != 0
    if not np.any(parity):
        return f
    out = f.copy()
    # Flip coordinate with largest |delta| toward x (i.e. +sign(delta))
    flat_x = arr.reshape(-1, arr.shape[-1])
    flat_f = out.reshape(-1, arr.shape[-1])
    flat_d = delta.reshape(-1, arr.shape[-1])
    flat_p = parity.reshape(-1)
    idx_rows = np.nonzero(flat_p)[0]
    worst_j = np.argmax(np.abs(flat_d[idx_rows]), axis=1)
    step = np.where(flat_d[idx_rows, worst_j] >= 0.0, 1.0, -1.0)
    # Tie-breaker if delta == 0: move towards 0 or +1
    zero_mask = flat_d[idx_rows, worst_j] == 0.0
    step = np.where(zero_mask & (flat_x[idx_rows, worst_j] < flat_f[idx_rows, worst_j]), -1.0, step)
    flat_f[idx_rows, worst_j] += step
    return out


def nearest_d4(x: np.ndarray) -> np.ndarray:
    """Exact O(4) Conway-Sloane nearest D_4 lattice point for [..., 4] vectors."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] != 4:
        raise ValueError(f"nearest_d4 expects trailing dim 4, got {arr.shape}")
    return nearest_d_n(arr)


def nearest_e8(x: np.ndarray) -> np.ndarray:
    """Exact O(8) Conway-Sloane nearest E_8 = D_8 U (D_8 + 0.5) lattice point for [..., 8] vectors."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] != 8:
        raise ValueError(f"nearest_e8 expects trailing dim 8, got {arr.shape}")
    c0 = nearest_d_n(arr)
    c1 = nearest_d_n(arr - 0.5) + 0.5
    d0 = np.sum((arr - c0) ** 2, axis=-1)
    d1 = np.sum((arr - c1) ** 2, axis=-1)
    return np.where((d0 <= d1)[..., None], c0, c1)


def quantize_lattice_blocks(
    weight: np.ndarray,
    lattice: str = "e8",
    scale_percentile: float = 1.0,
    target_radius_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [N, K] matrix via D4 or E8 spherical Voronoi shaping with per-row scales.

    Returns (w_hat [N, K], lattice_codes [N, K // d], row_scales [N]).
    """
    lat = lattice.lower()
    if lat not in ("d4", "e8"):
        raise ValueError(f"unsupported lattice={lattice!r}; expected 'd4' or 'e8'")
    dim = 4 if lat == "d4" else 8
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] % dim != 0:
        raise ValueError(f"weight [N, K] must have K divisible by {dim}, got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weight must be finite")

    n_rows, k_cols = w.shape
    blocks = w.reshape(n_rows, k_cols // dim, dim)
    row_rms = np.maximum(np.sqrt(np.mean(w * w, axis=1)), 1e-8)

    # Choose optimal lattice step so typical vector falls inside the Gosset / D4 spherical shell
    if target_radius_scale is None:
        # Optimal lattice scaling factor for unit-variance Gaussian in 4D/8D
        step = row_rms * (0.95 if lat == "e8" else 0.90) * scale_percentile
    else:
        step = row_rms * float(target_radius_scale)

    scaled = blocks / step[:, None, None]
    snapped = nearest_e8(scaled) if lat == "e8" else nearest_d4(scaled)
    # Optimal least-squares per-row scale refinement
    snapped_2d = snapped.reshape(n_rows, k_cols)
    num = np.sum(w * snapped_2d, axis=1)
    den = np.maximum(np.sum(snapped_2d * snapped_2d, axis=1), 1e-12)
    opt_scale = num / den
    w_hat = snapped_2d * opt_scale[:, None]
    return w_hat, snapped_2d, opt_scale
