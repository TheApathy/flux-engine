# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #15: Symmetric-Group (S_d) Channel Permutation Co-Clustering for Block-16 Scales."""

from __future__ import annotations

import numpy as np


def compute_block16_rms_permutation(
    weight: np.ndarray,
    block_size: int = 16,
    hessian_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Compute column permutation pi in S_K grouping equal-RMS channels into block_size blocks."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got {w.shape}")
    k_cols = w.shape[1]
    if k_cols % block_size != 0:
        raise ValueError(f"K={k_cols} must be divisible by block_size={block_size}")
    col_rms = np.sqrt(np.mean(w * w, axis=0))
    if hessian_diag is not None:
        hd = np.maximum(np.asarray(hessian_diag, dtype=np.float64).reshape(-1), 1e-12)
        if hd.shape[0] != k_cols:
            raise ValueError(f"hessian_diag length {hd.shape[0]} != K={k_cols}")
        col_rms = col_rms * np.sqrt(hd)
    return np.argsort(col_rms, kind="mergesort").astype(np.int64)


def block_max_rms_ratio(weight: np.ndarray, block_size: int = 16) -> float:
    """Measure average within-block (max / rms) dynamic range across 16-element blocks."""
    w = np.asarray(weight, dtype=np.float64)
    n, k = w.shape
    blk = w.reshape(n, k // block_size, block_size)
    blk_max = np.max(np.abs(blk), axis=2)
    blk_rms = np.maximum(np.sqrt(np.mean(blk * blk, axis=2)), 1e-12)
    return float(np.mean(blk_max / blk_rms))


def apply_channel_permutation_pair(
    w_upstream: np.ndarray,
    w_downstream: np.ndarray,
    perm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply residual-safe permutation gauge: W_up' = W_up[perm, :], W_down' = W_down[:, perm].

    Preserves W_down' @ W_up' == W_down @ W_up identically at zero runtime FLOPs.
    """
    wu = np.asarray(w_upstream, dtype=np.float64)
    wd = np.asarray(w_downstream, dtype=np.float64)
    p = np.asarray(perm, dtype=np.int64)
    if wu.shape[0] != p.shape[0] or wd.shape[1] != p.shape[0]:
        raise ValueError("incompatible shapes for channel permutation pair")
    return wu[p, :], wd[:, p]
