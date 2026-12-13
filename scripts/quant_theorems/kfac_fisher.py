# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #1: K-FAC Fisher Preconditioning (G_out ⊗ H_in) for Quantization."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class KfacFisherMetrics:
    """Block-diagonal / diagonal K-FAC Fisher factors for a linear layer W in [N, K]."""

    h_in: np.ndarray  # [K, K] damped input covariance
    g_out: np.ndarray  # [N] positive output sensitivity diagonal
    damping_in: float
    damping_out: float

    @property
    def h_in_sqrt(self) -> np.ndarray:
        vals, vecs = np.linalg.eigh(0.5 * (self.h_in + self.h_in.T))
        vals = np.maximum(vals, 1e-12)
        return (vecs * np.sqrt(vals)[None, :]) @ vecs.T

    @property
    def h_in_inv_sqrt(self) -> np.ndarray:
        vals, vecs = np.linalg.eigh(0.5 * (self.h_in + self.h_in.T))
        vals = np.maximum(vals, 1e-12)
        return (vecs * (1.0 / np.sqrt(vals))[None, :]) @ vecs.T

    @property
    def g_out_sqrt(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.g_out, 1e-12))

    @property
    def g_out_inv_sqrt(self) -> np.ndarray:
        return 1.0 / self.g_out_sqrt


def compute_kfac_fisher(
    activations: np.ndarray,
    output_grads: np.ndarray | None = None,
    damping_in: float = 1e-4,
    damping_out: float = 1e-4,
) -> KfacFisherMetrics:
    """Compute K-FAC factors H_in = X^T X / M + lambda_in I and G_out = diag(E[dL/dy^2])."""
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"activations must be non-empty 2D [M, K], got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("activations must be finite")
    m_tokens, k_dim = x.shape
    h_raw = (x.T @ x) / float(m_tokens)
    diag_mean = max(float(np.mean(np.diag(h_raw))), 1e-8)
    h_in = h_raw + (damping_in * diag_mean) * np.eye(k_dim, dtype=np.float64)

    if output_grads is None:
        raise ValueError("output_grads must be provided to estimate G_out")
    dy = np.asarray(output_grads, dtype=np.float64)
    if dy.ndim != 2 or dy.shape[0] != m_tokens:
        raise ValueError(f"output_grads must have shape [{m_tokens}, N], got {dy.shape}")
    g_raw = np.mean(dy * dy, axis=0)
    g_mean = max(float(np.mean(g_raw)), 1e-8)
    g_out = np.maximum(g_raw + damping_out * g_mean, 1e-12)
    return KfacFisherMetrics(
        h_in=h_in,
        g_out=g_out,
        damping_in=float(damping_in),
        damping_out=float(damping_out),
    )


def load_gout_sensitivity(gout_array: np.ndarray, n_rows: int, damping_out: float = 1e-4) -> np.ndarray:
    """Validate and damp a pre-captured per-output-channel sensitivity vector."""
    g = np.asarray(gout_array, dtype=np.float64).reshape(-1)
    if g.shape[0] != n_rows:
        raise ValueError(f"expected g_out length {n_rows}, got {g.shape[0]}")
    g_mean = max(float(np.mean(np.maximum(g, 0.0))), 1e-8)
    return np.maximum(g + damping_out * g_mean, 1e-12)


def kfac_weighted_mse(
    w_ref: np.ndarray,
    w_hat: np.ndarray,
    h_in: np.ndarray,
    g_out: np.ndarray,
) -> float:
    """Compute exact K-FAC Fisher MSE: tr(G_out (W_hat - W) H_in (W_hat - W)^T)."""
    diff = np.asarray(w_hat, dtype=np.float64) - np.asarray(w_ref, dtype=np.float64)
    h = np.asarray(h_in, dtype=np.float64)
    g = np.asarray(g_out, dtype=np.float64).reshape(-1)
    # Row i contributes g[i] * (diff[i] @ H @ diff[i]^T)
    dh = diff @ h
    row_quad = np.sum(dh * diff, axis=1)
    return float(np.sum(g * row_quad))


def kfac_optimal_tensor_scale(
    w_ref: np.ndarray,
    q_unit: np.ndarray,
    h_in: np.ndarray,
    g_out: np.ndarray,
) -> float:
    """Solve argmin_s tr(G_out (s * Q_unit - W) H_in (s * Q_unit - W)^T) analytically."""
    w = np.asarray(w_ref, dtype=np.float64)
    q = np.asarray(q_unit, dtype=np.float64)
    h = np.asarray(h_in, dtype=np.float64)
    g = np.asarray(g_out, dtype=np.float64).reshape(-1, 1)
    qh = q @ h
    num = float(np.sum(g * w * qh))
    den = float(np.sum(g * q * qh))
    if den <= 1e-18:
        return 1.0
    return num / den


def kfac_layer_curvature(h_in: np.ndarray, g_out: np.ndarray) -> float:
    """Scalar Fisher curvature tr(G_out) * tr(H_in) for reverse water-filling (#4)."""
    return float(np.sum(np.asarray(g_out, dtype=np.float64)) * np.trace(np.asarray(h_in, dtype=np.float64)))
