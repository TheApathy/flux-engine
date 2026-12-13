# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #8: Ridge Leverage-Score Sampling & Analytical OAS Covariance Shrinkage."""

from __future__ import annotations

import numpy as np


def ridge_leverage_scores(
    activations: np.ndarray,
    ridge: float = 1e-2,
) -> np.ndarray:
    """Compute exact ridge leverage scores l_i = x_i^T (X^T X + lambda I)^{-1} x_i."""
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"activations must be non-empty 2D [N, p], got {x.shape}")
    n_tok, p_dim = x.shape
    xtx = x.T @ x
    diag_mean = max(float(np.mean(np.diag(xtx))), 1e-8)
    lam = ridge * diag_mean
    reg = xtx + lam * np.eye(p_dim, dtype=np.float64)
    # Solve reg @ z = x^T => z = (X^T X + lam I)^{-1} X^T
    z = np.linalg.solve(reg, x.T)
    scores = np.sum(x.T * z, axis=0)
    return np.maximum(scores, 1e-12)


def leverage_subsample(
    activations: np.ndarray,
    num_samples: int,
    ridge: float = 1e-2,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsample m tokens proportional to ridge leverage scores with 1/sqrt(m p_i) weights.

    Returns (weighted_x [m, p], indices [m], importance_weights [m]).
    Note: weighted_x.T @ weighted_x is an unbiased estimator of X.T @ X.
    """
    x = np.asarray(activations, dtype=np.float64)
    n_tok = x.shape[0]
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if num_samples >= n_tok:
        idx = np.arange(n_tok, dtype=np.int64)
        w = np.ones(n_tok, dtype=np.float64)
        return x.copy(), idx, w
    scores = ridge_leverage_scores(x, ridge=ridge)
    probs = scores / np.sum(scores)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_tok, size=num_samples, replace=True, p=probs)
    imp_w = 1.0 / np.sqrt(float(num_samples) * probs[idx])
    return x[idx] * imp_w[:, None], idx, imp_w


def oas_shrinkage_coefficient(sample_cov: np.ndarray, n_samples: int) -> float:
    """Chen et al. (2010) Oracle Approximating Shrinkage rho* for S in R^{p x p}."""
    s = np.asarray(sample_cov, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] != s.shape[1]:
        raise ValueError(f"sample_cov must be square [p, p], got {s.shape}")
    p = float(s.shape[0])
    n = float(max(n_samples, 1))
    tr_s = float(np.trace(s))
    tr_s2 = float(np.sum(s * s))
    denom = (n + 1.0 - 2.0 / p) * (tr_s2 - (tr_s * tr_s) / p)
    if denom <= 1e-18:
        return 1.0
    numerator = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
    return float(min(1.0, max(0.0, numerator / denom)))


def oas_shrinkage_covariance(
    activations: np.ndarray,
    prior_cov: np.ndarray | None = None,
    center: bool = False,
) -> tuple[np.ndarray, float]:
    """Compute OAS-shrunk covariance (1 - rho*) S + rho* F.

    If prior_cov is None, uses spherical target F = (tr(S) / p) I.
    Returns (Sigma_OAS, rho_star).
    """
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"activations must be non-empty 2D [n, p], got {x.shape}")
    n, p = x.shape
    xc = x - np.mean(x, axis=0, keepdims=True) if center else x
    s = (xc.T @ xc) / float(n)
    s = 0.5 * (s + s.T)
    rho = oas_shrinkage_coefficient(s, n)
    if prior_cov is None:
        mu = max(float(np.trace(s)) / float(p), 1e-8)
        f_prior = mu * np.eye(p, dtype=np.float64)
    else:
        f_prior = np.asarray(prior_cov, dtype=np.float64)
        if f_prior.shape != (p, p):
            raise ValueError(f"prior_cov shape {f_prior.shape} != ({p}, {p})")
    sigma = (1.0 - rho) * s + rho * f_prior
    # Ensure strict positive definiteness even for n == 1 with zero variance
    diag_floor = 1e-8 * max(float(np.mean(np.diag(sigma))), 1.0)
    sigma = sigma + diag_floor * np.eye(p, dtype=np.float64)
    return 0.5 * (sigma + sigma.T), rho


def regularize_hessian_oas(
    h_expert: np.ndarray | None,
    n_selected: int,
    h_layer_mean: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Blend cold MoE expert Hessian toward layer mean via analytical OAS shrinkage."""
    h_mean = np.asarray(h_layer_mean, dtype=np.float64)
    p = h_mean.shape[0]
    if h_expert is None or n_selected <= 0:
        diag_floor = 1e-8 * max(float(np.mean(np.diag(h_mean))), 1.0)
        return h_mean + diag_floor * np.eye(p, dtype=np.float64), 1.0
    s = 0.5 * (np.asarray(h_expert, dtype=np.float64) + np.asarray(h_expert, dtype=np.float64).T)
    rho = oas_shrinkage_coefficient(s, n_selected)
    h_shrunk = (1.0 - rho) * s + rho * h_mean
    diag_floor = 1e-8 * max(float(np.mean(np.diag(h_shrunk))), 1.0)
    h_shrunk = h_shrunk + diag_floor * np.eye(p, dtype=np.float64)
    return h_shrunk, rho
