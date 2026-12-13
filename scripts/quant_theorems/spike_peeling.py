# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #2: Eckart-Young-Mirsky Weighted Spike Peeling W = Q(W - U V^T) + U V^T."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SpikePeelResult:
    """Decomposed low-rank BF16 outlier factors (U, V^T) and bounded residual R."""

    u_bf16: np.ndarray  # [N, r] float32-cast-from-bf16 or float16/uint16 representation
    vt_bf16: np.ndarray  # [r, K]
    residual: np.ndarray  # [N, K] float32 residual W - U @ V^T
    rank: int
    raw_kurtosis: float
    residual_kurtosis: float


def _round_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Round float32/float64 array to exact IEEE BF16 precision (returned as float32)."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even in BF16 (truncate low 16 mantissa bits with ties-to-even).
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def matrix_kurtosis(arr: np.ndarray) -> float:
    """Compute excess-free fourth-moment kurtosis E[x^4] / (E[x^2]^2 + eps)."""
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    m2 = float(np.mean(x * x))
    if m2 <= 1e-24:
        return 0.0
    m4 = float(np.mean((x * x) * (x * x)))
    return m4 / (m2 * m2)


def _sym_sqrt_and_inv_sqrt(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, 1e-12)
    sqrt_v = np.sqrt(vals)
    inv_sqrt_v = 1.0 / sqrt_v
    m_sqrt = (vecs * sqrt_v[None, :]) @ vecs.T
    m_inv_sqrt = (vecs * inv_sqrt_v[None, :]) @ vecs.T
    return m_sqrt, m_inv_sqrt


def peel_weighted_spikes(
    weight: np.ndarray,
    rank: int,
    h_in: np.ndarray | None = None,
    g_out: np.ndarray | None = None,
    bf16_round: bool = True,
) -> SpikePeelResult:
    """Peel top-r weighted singular subspace under (G_out^{1/2}, H_in^{1/2}).

    Forms W_tilde = G_out^{1/2} W H_in^{1/2}, takes rank-r SVD, maps back
    U = G_out^{-1/2} U_r Sigma_r^{1/2}, V^T = Sigma_r^{1/2} V_r^T H_in^{-1/2},
    and returns residual R = W - U V^T.
    """
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got {w.shape}")
    n_rows, k_cols = w.shape
    if rank <= 0 or rank > min(n_rows, k_cols):
        raise ValueError(f"rank must be in 1..={min(n_rows, k_cols)}, got {rank}")

    if g_out is not None:
        g_vec = np.maximum(np.asarray(g_out, dtype=np.float64).reshape(-1), 1e-12)
        if g_vec.shape[0] != n_rows:
            raise ValueError(f"g_out length {g_vec.shape[0]} != N={n_rows}")
        g_sqrt = np.sqrt(g_vec)
        g_inv_sqrt = 1.0 / g_sqrt
        w_tilde = g_sqrt[:, None] * w
    else:
        g_inv_sqrt = None
        w_tilde = w

    if h_in is not None:
        h = np.asarray(h_in, dtype=np.float64)
        if h.shape != (k_cols, k_cols):
            raise ValueError(f"h_in shape {h.shape} != ({k_cols}, {k_cols})")
        h_sqrt, h_inv_sqrt = _sym_sqrt_and_inv_sqrt(h)
        w_tilde = w_tilde @ h_sqrt
    else:
        h_inv_sqrt = None

    u_full, s_vals, vt_full = np.linalg.svd(w_tilde, full_matrices=False)
    u_r = u_full[:, :rank]
    s_r_sqrt = np.sqrt(np.maximum(s_vals[:rank], 0.0))
    vt_r = vt_full[:rank, :]

    u = u_r * s_r_sqrt[None, :]
    vt = s_r_sqrt[:, None] * vt_r

    if g_inv_sqrt is not None:
        u = g_inv_sqrt[:, None] * u
    if h_inv_sqrt is not None:
        vt = vt @ h_inv_sqrt

    if bf16_round:
        u = _round_bf16_f32(u).astype(np.float64)
        vt = _round_bf16_f32(vt).astype(np.float64)

    residual = (w - u @ vt).astype(np.float32)
    return SpikePeelResult(
        u_bf16=u.astype(np.float32),
        vt_bf16=vt.astype(np.float32),
        residual=residual,
        rank=rank,
        raw_kurtosis=matrix_kurtosis(w),
        residual_kurtosis=matrix_kurtosis(residual),
    )


def unpeel_reconstruct(q_residual: np.ndarray, u_bf16: np.ndarray, vt_bf16: np.ndarray) -> np.ndarray:
    """Reconstruct W_hat = Q(R) + U V^T."""
    return np.asarray(q_residual, dtype=np.float32) + (
        np.asarray(u_bf16, dtype=np.float32) @ np.asarray(vt_bf16, dtype=np.float32)
    )
