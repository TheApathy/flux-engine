# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #21: Babai + Cyclic Coordinate Descent & Pairwise 2-Opt Lattice Polishing."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LatticePolishResult:
    """Polished integer-grid weight matrix Q = q_int * row_scales."""

    w_quant: np.ndarray     # [N, K]
    q_int: np.ndarray       # [N, K] integer codes
    row_scales: np.ndarray  # [N]
    initial_h_mse: float
    final_h_mse: float
    accepted_1opt: int
    accepted_2opt: int


def _h_mse(w_ref: np.ndarray, w_hat: np.ndarray, h_in: np.ndarray) -> float:
    diff = w_hat - w_ref
    return float(np.sum((diff @ h_in) * diff))


def babai_nearest_plane(
    weight: np.ndarray,
    h_in: np.ndarray,
    bits: int = 4,
    row_scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Babai nearest-plane backward pass along K using upper-triangular Cholesky of H."""
    w = np.asarray(weight, dtype=np.float64)
    h = 0.5 * (np.asarray(h_in, dtype=np.float64) + np.asarray(h_in, dtype=np.float64).T)
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(h))):
        raise ValueError("weight and h_in must be finite")
    n_rows, k_cols = w.shape
    diag_mean = max(float(np.mean(np.diag(h))), 1e-8)
    h_reg = h + (1e-6 * diag_mean) * np.eye(k_cols, dtype=np.float64)
    # H = R^T R with upper-triangular R (numpy cholesky returns lower L so R = L^T;
    # for backward order k=K-1..0, use reversed Cholesky or LDL^T: H = U D U^T with unit upper U).
    l_mat = np.linalg.cholesky(h_reg)
    d_vec = np.maximum(np.diag(l_mat) ** 2, 1e-12)
    # Normalize columns of L so L_unit has 1 on diag; H = L_unit D L_unit^T => forward pass k=0..K-1!
    # Or backward pass using reversed-order Cholesky! Let's do forward Babai k=0..K-1 with L_unit^T?
    # Note: (Q - W) L_unit D L_unit^T (Q - W)^T = ||(Q - W) L_unit D^{1/2}||_F^2.
    # Since L_unit is lower triangular, column k of (Q - W) L_unit only depends on columns >= k!
    l_unit = l_mat / np.diag(l_mat)[None, :]

    qmax = int((1 << (bits - 1)) - 1)
    scales = (
        np.maximum(np.max(np.abs(w), axis=1), 1e-8) / float(qmax)
        if row_scales is None
        else np.asarray(row_scales, dtype=np.float64).reshape(n_rows)
    )

    q_int = np.zeros((n_rows, k_cols), dtype=np.int64)
    err = np.zeros((n_rows, k_cols), dtype=np.float64)
    for k in range(k_cols - 1, -1, -1):
        # Compensate using future errors c > k weighted by l_unit[c, k]
        comp = err[:, k + 1 :] @ l_unit[k + 1 :, k] if k + 1 < k_cols else 0.0
        target = w[:, k] - comp
        qk = np.clip(np.round(target / scales), -qmax, qmax).astype(np.int64)
        q_int[:, k] = qk
        err[:, k] = qk.astype(np.float64) * scales - w[:, k]

    w_hat = q_int.astype(np.float64) * scales[:, None]
    return w_hat, q_int, scales


def polish_lattice_matrix(
    weight: np.ndarray,
    h_in: np.ndarray,
    bits: int = 4,
    q_init: np.ndarray | None = None,
    row_scales: np.ndarray | None = None,
    ccd_sweeps: int = 2,
    two_opt_top_k: int = 16,
) -> LatticePolishResult:
    """Babai init -> CCD 1-opt -> Pairwise 2-opt polishing minimizing tr((Q - W) H (Q - W)^T)."""
    w = np.asarray(weight, dtype=np.float64)
    h = 0.5 * (np.asarray(h_in, dtype=np.float64) + np.asarray(h_in, dtype=np.float64).T)
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(h))):
        raise ValueError("weight and h_in must be finite")
    n_rows, k_cols = w.shape
    qmax = int((1 << (bits - 1)) - 1)

    if q_init is None:
        w_hat, q_int, scales = babai_nearest_plane(w, h, bits=bits, row_scales=row_scales)
    else:
        scales = (
            np.maximum(np.max(np.abs(w), axis=1), 1e-8) / float(qmax)
            if row_scales is None
            else np.asarray(row_scales, dtype=np.float64).reshape(n_rows)
        )
        q_int = np.clip(np.round(np.asarray(q_init, dtype=np.float64) / scales[:, None]), -qmax, qmax).astype(np.int64)
        w_hat = q_int.astype(np.float64) * scales[:, None]

    init_mse = _h_mse(w, w_hat, h)
    # Gradient g = (Q - W) H in [N, K]
    g = (w_hat - w) @ h
    h_diag = np.diag(h)
    acc_1opt = 0
    acc_2opt = 0

    # 1-opt Cyclic Coordinate Descent
    for _ in range(ccd_sweeps):
        for col in range(k_cols):
            h_ii = float(h_diag[col])
            if h_ii <= 1e-18:
                continue
            for step_sign in (-1, 1):
                can_move = (q_int[:, col] < qmax) if step_sign > 0 else (q_int[:, col] > -qmax)
                delta = float(step_sign) * scales
                d_err = h_ii * (delta * delta) + 2.0 * g[:, col] * delta
                accept = can_move & (d_err < -1e-12)
                if np.any(accept):
                    rows = np.nonzero(accept)[0]
                    q_int[rows, col] += step_sign
                    d_acc = delta[rows]
                    w_hat[rows, col] += d_acc
                    g[rows, :] += d_acc[:, None] * h[col, :][None, :]
                    acc_1opt += int(rows.size)

    # 2-opt Pairwise (+1/-1) swaps on top-Fisher columns
    top_m = min(k_cols, max(2, int(two_opt_top_k)))
    top_cols = np.argsort(-h_diag)[:top_m]
    for a_idx in range(top_m):
        i = int(top_cols[a_idx])
        h_ii = float(h_diag[i])
        for b_idx in range(a_idx + 1, top_m):
            j = int(top_cols[b_idx])
            h_jj = float(h_diag[j])
            h_ij = float(h[i, j])
            if abs(h_ij) <= 1e-15:
                continue
            for si, sj in ((1, -1), (-1, 1), (1, 1), (-1, -1)):
                can_i = (q_int[:, i] < qmax) if si > 0 else (q_int[:, i] > -qmax)
                can_j = (q_int[:, j] < qmax) if sj > 0 else (q_int[:, j] > -qmax)
                di = float(si) * scales
                dj = float(sj) * scales
                d_err = (
                    h_ii * di * di
                    + h_jj * dj * dj
                    + 2.0 * h_ij * di * dj
                    + 2.0 * g[:, i] * di
                    + 2.0 * g[:, j] * dj
                )
                accept = can_i & can_j & (d_err < -1e-12)
                if np.any(accept):
                    rows = np.nonzero(accept)[0]
                    q_int[rows, i] += si
                    q_int[rows, j] += sj
                    di_r = di[rows]
                    dj_r = dj[rows]
                    w_hat[rows, i] += di_r
                    w_hat[rows, j] += dj_r
                    g[rows, :] += di_r[:, None] * h[i, :][None, :] + dj_r[:, None] * h[j, :][None, :]
                    acc_2opt += int(rows.size)

    final_mse = _h_mse(w, w_hat, h)
    return LatticePolishResult(
        w_quant=w_hat,
        q_int=q_int,
        row_scales=scales,
        initial_h_mse=init_mse,
        final_h_mse=final_mse,
        accepted_1opt=acc_1opt,
        accepted_2opt=acc_2opt,
    )
