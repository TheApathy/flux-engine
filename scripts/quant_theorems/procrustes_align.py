# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #18: Orthogonal Procrustes Post-Quantization Subspace Re-Alignment."""

from __future__ import annotations

import numpy as np


def _weighted_procrustes_obj(w: np.ndarray, wh: np.ndarray, r: np.ndarray, h: np.ndarray) -> float:
    diff = wh @ r - w
    return float(np.sum((diff @ h) * diff))


def solve_orthogonal_procrustes(
    w_ref: np.ndarray,
    w_hat: np.ndarray,
    h_in: np.ndarray | None = None,
    steps: int = 40,
) -> np.ndarray:
    """Solve R* = argmin_{R in O(K)} ||(W_hat R - W_ref) H_in^{1/2}||_F.

    For unweighted Procrustes (h_in is None), exact closed form is R* = U V^T
    where W_hat^T W_ref = U Sigma V^T.
    For weighted Procrustes (h_in is not None), minimizes the true quadratic
    tr((W_hat R - W_ref) H (W_hat R - W_ref)^T) over O(K) via Cayley-retraction
    Riemannian gradient descent with backtracking line search, guaranteeing
    err_after <= err_before.
    """
    w = np.asarray(w_ref, dtype=np.float64)
    wh = np.asarray(w_hat, dtype=np.float64)
    if w.shape != wh.shape or w.ndim != 2:
        raise ValueError(f"w_ref {w.shape} and w_hat {wh.shape} must match and be 2D")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(wh))):
        raise ValueError("w_ref and w_hat must be finite")

    k_dim = w.shape[1]
    u0, _, vt0 = np.linalg.svd(wh.T @ w, full_matrices=False)
    r0 = u0 @ vt0
    if h_in is None:
        return r0

    h = np.asarray(h_in, dtype=np.float64)
    if h.shape != (k_dim, k_dim) or not np.all(np.isfinite(h)):
        raise ValueError(f"h_in must be finite ({k_dim}, {k_dim}), got {h.shape}")
    h = 0.5 * (h + h.T)

    eye = np.eye(k_dim, dtype=np.float64)
    err_eye = _weighted_procrustes_obj(w, wh, eye, h)
    err_r0 = _weighted_procrustes_obj(w, wh, r0, h)
    r = r0 if err_r0 < err_eye else eye.copy()
    cur_err = min(err_eye, err_r0)

    wht_wh = wh.T @ wh
    wht_w = wh.T @ w
    h_scale = max(float(np.linalg.norm(wht_wh, ord="fro")) * max(float(np.linalg.norm(h, ord="fro")), 1.0), 1e-8)

    for _ in range(steps):
        # Euclidean gradient of tr((W_hat R - W) H (W_hat R - W)^T) wrt R:
        #   2 * W_hat^T (W_hat R - W) H
        grad = 2.0 * (wht_wh @ r - wht_w) @ h
        skew = grad @ r.T - r @ grad.T
        skew_norm = float(np.linalg.norm(skew, ord="fro"))
        if skew_norm < 1e-10 * h_scale:
            break
        lr = min(0.5 / max(skew_norm, 1.0), 1.0)
        accepted = False
        for _ls in range(12):
            half_a = 0.5 * lr * skew
            r_cand = np.linalg.solve(eye + half_a, (eye - half_a) @ r)
            uc, _, vtc = np.linalg.svd(r_cand, full_matrices=False)
            r_cand = uc @ vtc
            cand_err = _weighted_procrustes_obj(w, wh, r_cand, h)
            if cand_err <= cur_err - 1e-14 * max(cur_err, 1.0):
                r = r_cand
                cur_err = cand_err
                accepted = True
                break
            lr *= 0.5
        if not accepted:
            break
    return r


def fold_procrustes_pair(
    w_upstream: np.ndarray,
    w_downstream_hat: np.ndarray,
    r_ortho: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold orthogonal alignment R* into residual-internal pair:
      W_down' = W_down_hat R*,  W_up' = (R*)^T W_up  =>  W_down' W_up' == W_down_hat W_up.
    """
    wu = np.asarray(w_upstream, dtype=np.float64)
    wd = np.asarray(w_downstream_hat, dtype=np.float64)
    r = np.asarray(r_ortho, dtype=np.float64)
    return r.T @ wu, wd @ r
