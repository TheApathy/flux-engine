# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #3: Stiefel-Manifold & Butterfly Orthogonal Gauges Beyond Hadamard."""

from __future__ import annotations

import math
import numpy as np


def sylvester_hadamard(block_size: int) -> np.ndarray:
    """Build normalized Sylvester Hadamard matrix of power-of-2 size."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be power of 2, got {block_size}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < block_size:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(block_size))


def kurtosis_objective(q_mat: np.ndarray, samples: np.ndarray) -> float:
    """Evaluate sum_i ||(Q x_i)||_4^4 for row-vectors in samples [M, d]."""
    y = samples @ q_mat.T
    y2 = y * y
    return float(np.sum(y2 * y2))


def cayley_stiefel_kurtosis_opt(
    samples: np.ndarray,
    init_q: np.ndarray | None = None,
    steps: int = 40,
    lr: float = 0.05,
) -> np.ndarray:
    """Minimize sum_i ||Q x_i||_4^4 over Q in O(d) via Cayley retraction."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"samples must be 2D [M, d], got {x.shape}")
    d = x.shape[1]
    if init_q is None:
        if (d & (d - 1)) == 0:
            q = sylvester_hadamard(d)
        else:
            # Deterministic orthogonal QR fallback for non-power-of-2 dimensions
            rng = np.random.default_rng(2026)
            q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    else:
        q = np.asarray(init_q, dtype=np.float64).copy()
    if q.shape != (d, d):
        raise ValueError(f"init_q must be ({d}, {d}), got {q.shape}")

    # Normalize sample scale so learning rate is invariant to input norm.
    rms = max(float(np.sqrt(np.mean(x * x))), 1e-8)
    xn = x / rms
    m = float(xn.shape[0])
    eye = np.eye(d, dtype=np.float64)
    cur_loss = kurtosis_objective(q, xn)

    for _ in range(steps):
        y = xn @ q.T  # [M, d]
        y3 = 4.0 * (y * y * y) / m
        grad = y3.T @ xn  # [d, d]
        skew = grad @ q.T - q @ grad.T
        skew_norm = float(np.linalg.norm(skew, ord="fro"))
        if skew_norm < 1e-10:
            break
        step_lr = min(lr, 0.5 / max(skew_norm, 1.0))
        # Backtracking line search along Cayley geodesic
        accepted = False
        for _ls in range(6):
            half_a = 0.5 * step_lr * skew
            q_cand = np.linalg.solve(eye + half_a, (eye - half_a) @ q)
            # Re-orthogonalize lightly against numerical drift
            u, _, vt = np.linalg.svd(q_cand)
            q_cand = u @ vt
            cand_loss = kurtosis_objective(q_cand, xn)
            if cand_loss <= cur_loss + 1e-12:
                q = q_cand
                cur_loss = cand_loss
                accepted = True
                break
            step_lr *= 0.5
        if not accepted:
            break
    return q


def butterfly_factor_matrix(thetas: np.ndarray) -> np.ndarray:
    """Build B x B orthogonal butterfly matrix from stage Givens angles [log2(B), B//2]."""
    ang = np.asarray(thetas, dtype=np.float64)
    if ang.ndim != 2:
        raise ValueError(f"thetas must be 2D [log2(B), B//2], got {ang.shape}")
    stages, half_b = ang.shape
    b = 1 << stages
    if half_b * 2 != b:
        raise ValueError(f"thetas shape {ang.shape} incompatible with power-of-2 B={b}")
    q = np.eye(b, dtype=np.float64)
    for s in range(stages):
        stride = 1 << s
        stage_mat = np.eye(b, dtype=np.float64)
        pair_idx = 0
        for base in range(0, b, 2 * stride):
            for offset in range(stride):
                i = base + offset
                j = i + stride
                th = ang[s, pair_idx]
                c = math.cos(th)
                sn = math.sin(th)
                stage_mat[i, i] = c
                stage_mat[i, j] = -sn
                stage_mat[j, i] = sn
                stage_mat[j, j] = c
                pair_idx += 1
        q = stage_mat @ q
    return q


def fit_butterfly_kurtosis_opt(
    samples: np.ndarray,
    steps: int = 25,
    lr: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit structured log2(B)-stage Givens butterfly angles minimizing fourth-moment kurtosis.

    Initialized near normalized Hadamard (theta = pi/4 with stage sign corrections).
    Returns (thetas, Q_matrix).
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"samples must be 2D [M, B], got {x.shape}")
    b = x.shape[1]
    if b <= 0 or (b & (b - 1)) != 0:
        raise ValueError(f"butterfly dimension B must be power of 2, got {b}")
    stages = int(round(math.log2(b)))
    rms = max(float(np.sqrt(np.mean(x * x))), 1e-8)
    xn = x / rms
    thetas = np.full((stages, b // 2), math.pi / 4.0, dtype=np.float64)
    q = butterfly_factor_matrix(thetas)
    best_loss = kurtosis_objective(q, xn)

    eps = 1e-4
    for _ in range(steps):
        grad = np.zeros_like(thetas)
        for s in range(stages):
            for p in range(b // 2):
                thetas[s, p] += eps
                lp = kurtosis_objective(butterfly_factor_matrix(thetas), xn)
                thetas[s, p] -= 2.0 * eps
                lm = kurtosis_objective(butterfly_factor_matrix(thetas), xn)
                thetas[s, p] += eps
                grad[s, p] = (lp - lm) / (2.0 * eps)
        gnorm = float(np.linalg.norm(grad))
        if gnorm < 1e-9:
            break
        step = min(lr, 0.25 / max(gnorm, 1.0))
        cand_thetas = thetas - step * grad
        cand_q = butterfly_factor_matrix(cand_thetas)
        cand_loss = kurtosis_objective(cand_q, xn)
        if cand_loss < best_loss:
            thetas = cand_thetas
            q = cand_q
            best_loss = cand_loss
        else:
            lr *= 0.5
    return thetas, q


def apply_block_ortho(weight: np.ndarray, q_block: np.ndarray) -> np.ndarray:
    """Right-multiply rows of W [N, K] in K // B blocks by Q^T."""
    w = np.asarray(weight, dtype=np.float64)
    q = np.asarray(q_block, dtype=np.float64)
    b = q.shape[0]
    if w.shape[1] % b != 0:
        raise ValueError(f"K={w.shape[1]} not divisible by block size {b}")
    n, k = w.shape
    return (w.reshape(n, k // b, b) @ q.T).reshape(n, k)


def fold_gauge_across_linear_pair(
    w_upstream: np.ndarray,
    w_downstream: np.ndarray,
    q_block: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold block-orthogonal Q across residual-internal pair (W_up/W_v, W_down/W_o).

    Since y = W_down (Q^T (Q x)), maps W_up' = Q W_up (output axis) and
    W_down' = W_down Q^T (input axis), preserving W_down @ W_up identically.
    Safe on Qwen4 mHC because residual streams outside the block are untouched.
    """
    wu = np.asarray(w_upstream, dtype=np.float64)
    wd = np.asarray(w_downstream, dtype=np.float64)
    q = np.asarray(q_block, dtype=np.float64)
    b = q.shape[0]
    if wu.shape[0] != wd.shape[1] or wu.shape[0] % b != 0:
        raise ValueError(f"incompatible pair shapes {wu.shape}, {wd.shape} for block B={b}")
    d_mid = wu.shape[0]
    k_in = wu.shape[1]
    n_out = wd.shape[0]
    wu_rot = (q @ wu.reshape(d_mid // b, b, k_in)).reshape(d_mid, k_in)
    wd_rot = (wd.reshape(n_out, d_mid // b, b) @ q.T).reshape(n_out, d_mid)
    return wu_rot, wd_rot
