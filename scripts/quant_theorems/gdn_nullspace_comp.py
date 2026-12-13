# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #5: Recurrent-State & Cross-Layer Nullspace Compensation for GDN/SSM."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GdnCompResult:
    """Nullspace scale compensation + slow-decay eigenmode calibration deltas."""

    col_scales: np.ndarray  # [K] diagonal scale applied to out_proj columns
    delta_a_log: np.ndarray  # [H_v] or scalar delta to A_log
    delta_dt_bias: np.ndarray  # [H_v] delta to dt_bias
    pre_mse: float
    post_mse: float
    pre_eigen_err: float
    post_eigen_err: float


def solve_nullspace_scale_comp(
    w_quant: np.ndarray,
    x_calib: np.ndarray,
    y_ref: np.ndarray,
    ridge: float = 1e-2,
    scale_clip: tuple[float, float] = (0.5, 2.0),
) -> tuple[np.ndarray, float, float]:
    """Solve argmin_s ||W_hat diag(s) X^T - Y_ref^T||_F^2 + ridge ||s - 1||_2^2.

    Args:
        w_quant: [N, K] frozen quantized projection matrix (e.g., GDN out_proj).
        x_calib: [M, K] calibration inputs entering w_quant.
        y_ref:   [M, N] teacher reference outputs.
    Returns:
        (scales [K], pre_mse, post_mse)
    """
    wq = np.asarray(w_quant, dtype=np.float64)
    x = np.asarray(x_calib, dtype=np.float64)
    yr = np.asarray(y_ref, dtype=np.float64)
    if wq.ndim != 2 or x.ndim != 2 or yr.ndim != 2:
        raise ValueError("w_quant, x_calib, y_ref must be 2D")
    if x.shape[0] == 0 or wq.shape[0] == 0 or wq.shape[1] == 0:
        raise ValueError("w_quant, x_calib, y_ref must be non-empty")
    if not (np.all(np.isfinite(wq)) and np.all(np.isfinite(x)) and np.all(np.isfinite(yr))):
        raise ValueError("w_quant, x_calib, y_ref must be finite")
    m_tok, k_dim = x.shape
    n_out = wq.shape[0]
    if wq.shape[1] != k_dim or yr.shape != (m_tok, n_out):
        raise ValueError(f"shape mismatch: wq={wq.shape}, x={x.shape}, yr={yr.shape}")

    y_pre = x @ wq.T
    pre_mse = float(np.mean((y_pre - yr) ** 2))

    # Normal matrix for diagonal s: A_{ab} = (W_q^T W_q)_{ab} * (X^T X)_{ab}
    wt_w = wq.T @ wq  # [K, K]
    xt_x = x.T @ x    # [K, K]
    gram = (wt_w * xt_x) / float(m_tok)
    rhs = np.sum((wq.T @ yr.T) * x.T, axis=1) / float(m_tok)

    diag_mean = max(float(np.mean(np.diag(gram))), 1e-8)
    lam = ridge * diag_mean
    a_mat = gram + lam * np.eye(k_dim, dtype=np.float64)
    b_vec = rhs + lam * np.ones(k_dim, dtype=np.float64)
    scales = np.linalg.solve(a_mat, b_vec)
    scales = np.clip(scales, scale_clip[0], scale_clip[1])

    y_post = (x * scales[None, :]) @ wq.T
    post_mse = float(np.mean((y_post - yr) ** 2))
    if post_mse > pre_mse:
        return np.ones(k_dim, dtype=np.float64), pre_mse, pre_mse
    return scales, pre_mse, post_mse


def gdn_decay_alpha(a_log: np.ndarray, dt_drive: np.ndarray, dt_bias: np.ndarray) -> np.ndarray:
    """Compute alpha_t = exp(-exp(A_log) * softplus(dt_drive + dt_bias))."""
    z = np.asarray(dt_drive, dtype=np.float64) + np.asarray(dt_bias, dtype=np.float64)
    # Numerically stable softplus
    sp = np.where(z > 20.0, z, np.log1p(np.exp(np.clip(z, -40.0, 20.0))))
    decay_rate = np.exp(np.clip(np.asarray(a_log, dtype=np.float64), -20.0, 10.0)) * sp
    return np.exp(-np.clip(decay_rate, 0.0, 50.0))


def fit_gdn_eigenmode_alignment(
    a_log_init: np.ndarray,
    dt_bias_init: np.ndarray,
    dt_drive_quant: np.ndarray,
    alpha_teacher: np.ndarray,
    steps: int = 30,
    lr: float = 0.05,
    ridge: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit (delta_a_log, delta_dt_bias) minimizing slow-decay eigenmode error ||alpha_hat - alpha_ref||^2."""
    a0 = np.asarray(a_log_init, dtype=np.float64).copy()
    b0 = np.asarray(dt_bias_init, dtype=np.float64).copy()
    drive = np.asarray(dt_drive_quant, dtype=np.float64)
    ref = np.asarray(alpha_teacher, dtype=np.float64)

    pre_err = float(np.mean((gdn_decay_alpha(a0, drive, b0) - ref) ** 2))
    da = np.zeros_like(a0)
    db = np.zeros_like(b0)
    best_err = pre_err
    best_da = da.copy()
    best_db = db.copy()

    for _ in range(steps):
        a_cur = a0 + da
        b_cur = b0 + db
        z = drive + b_cur
        sp = np.where(z > 20.0, z, np.log1p(np.exp(np.clip(z, -40.0, 20.0))))
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        exp_a = np.exp(np.clip(a_cur, -20.0, 10.0))
        alpha_hat = np.exp(-np.clip(exp_a * sp, 0.0, 50.0))
        diff = alpha_hat - ref
        # d(alpha)/d(a_log) = -alpha * exp(a_log) * sp
        # d(alpha)/d(dt_bias) = -alpha * exp(a_log) * sigmoid(z)
        g_a = 2.0 * np.mean(diff * (-alpha_hat * exp_a * sp), axis=0) + 2.0 * ridge * da
        g_b = 2.0 * np.mean(diff * (-alpha_hat * exp_a * sig), axis=0) + 2.0 * ridge * db
        da -= lr * g_a
        db -= lr * g_b
        err = float(np.mean((gdn_decay_alpha(a0 + da, drive, b0 + db) - ref) ** 2))
        if err < best_err:
            best_err = err
            best_da = da.copy()
            best_db = db.copy()
        else:
            lr *= 0.6

    return best_da, best_db, pre_err, best_err


def apply_gdn_compensation(
    out_proj_weight: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    x_out_calib: np.ndarray,
    y_out_ref: np.ndarray,
    dt_drive_quant: np.ndarray,
    alpha_teacher: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, GdnCompResult]:
    """Fold nullspace scale compensation into out_proj and eigenmode deltas into (A_log, dt_bias)."""
    scales, pre_mse, post_mse = solve_nullspace_scale_comp(out_proj_weight, x_out_calib, y_out_ref)
    da, db, pre_eig, post_eig = fit_gdn_eigenmode_alignment(a_log, dt_bias, dt_drive_quant, alpha_teacher)
    w_comp = np.asarray(out_proj_weight, dtype=np.float64) * scales[None, :]
    return (
        w_comp,
        np.asarray(a_log, dtype=np.float64) + da,
        np.asarray(dt_bias, dtype=np.float64) + db,
        GdnCompResult(
            col_scales=scales,
            delta_a_log=da,
            delta_dt_bias=db,
            pre_mse=pre_mse,
            post_mse=post_mse,
            pre_eigen_err=pre_eig,
            post_eigen_err=post_eig,
        ),
    )
