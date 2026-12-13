# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #14: Non-Orthogonal GL(d) Cross-Whitening Gauge for Attention & GDN."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GlWhiteningGauge:
    """Exact cross-whitening pair (M^T, M^{-1}) preserving q^T k identically."""

    m_transpose: np.ndarray  # [d, d] transforms q' = M^T q
    m_inv: np.ndarray        # [d, d] transforms k' = M^{-1} k
    sigma_equalized: np.ndarray  # [d] diagonal covariance eigenvalues Lambda


def _sym_sqrt_inv_sqrt(cov: np.ndarray, reg: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    sym = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(sym)
    floor = reg * max(float(np.mean(np.maximum(vals, 0.0))), 1.0)
    vals = np.maximum(vals, floor)
    s = np.sqrt(vals)
    inv_s = 1.0 / s
    return (vecs * s[None, :]) @ vecs.T, (vecs * inv_s[None, :]) @ vecs.T


def compute_gl_whitening_pair(
    sigma_q: np.ndarray,
    sigma_k: np.ndarray,
    reg: float = 1e-6,
) -> GlWhiteningGauge:
    """Exact SVD cross-whitening (SPEC.md #14):
      Sigma_Q^{1/2} Sigma_K^{1/2} = U Lambda V^T
      M^T  = Lambda^{1/2} U^T Sigma_Q^{-1/2}
      M^-1 = Lambda^{1/2} V^T Sigma_K^{-1/2}
    Guarantees (M^T q)^T (M^-1 k) == q^T k AND Cov(M^T q) == Cov(M^-1 k) == diag(Lambda)!
    """
    sq = np.asarray(sigma_q, dtype=np.float64)
    sk = np.asarray(sigma_k, dtype=np.float64)
    if sq.ndim != 2 or sq.shape[0] != sq.shape[1] or sk.shape != sq.shape:
        raise ValueError(f"sigma_q {sq.shape} and sigma_k {sk.shape} must be matching square matrices")
    if not (np.all(np.isfinite(sq)) and np.all(np.isfinite(sk))):
        raise ValueError("sigma_q and sigma_k must be finite")

    sq_half, sq_inv_half = _sym_sqrt_inv_sqrt(sq, reg=reg)
    sk_half, sk_inv_half = _sym_sqrt_inv_sqrt(sk, reg=reg)

    cross = sq_half @ sk_half
    u, lam, vt = np.linalg.svd(cross, full_matrices=False)
    lam = np.maximum(lam, 1e-12)
    lam_half = np.sqrt(lam)

    m_transpose = (lam_half[:, None] * u.T) @ sq_inv_half
    m_inv = (lam_half[:, None] * vt) @ sk_inv_half
    return GlWhiteningGauge(m_transpose=m_transpose, m_inv=m_inv, sigma_equalized=lam)


def fold_gl_whitening_pair(
    w_a: np.ndarray,
    w_b: np.ndarray,
    gauge: GlWhiteningGauge,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold GL(d) gauge offline into norm-free linear pair (W_a, W_b) whose outputs pair via inner product:
      W_a' = M^T W_a,  W_b' = M^{-1} W_b  =>  (W_a' x)^T (W_b' y) == (W_a x)^T (W_b y).
    """
    wa = np.asarray(w_a, dtype=np.float64)
    wb = np.asarray(w_b, dtype=np.float64)
    d = gauge.m_transpose.shape[0]
    if wa.shape[0] != d or wb.shape[0] != d:
        raise ValueError(f"leading dims {wa.shape[0]}, {wb.shape[0]} must equal d={d}")
    return gauge.m_transpose @ wa, gauge.m_inv @ wb
