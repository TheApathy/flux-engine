# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #22: Subtractive Dithering & Zero-Cost Cross-Layer Error Decorrelation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class CrossLayerDecorrResult:
    """Per-layer sign flips / seeds minimizing adjacent-layer error correlation."""

    signs: np.ndarray              # [L] +1 or -1 per layer
    pre_adjacent_corr: float
    post_adjacent_corr: float
    pre_cumulative_norm: float
    post_cumulative_norm: float


def splitmix64_dither(shape: tuple[int, ...], seed: int, step: np.ndarray | float) -> np.ndarray:
    """Generate deterministic SplitMix64 uniform [-0.5, 0.5) * step dither tensor."""
    n = int(np.prod(shape))
    idx = np.arange(n, dtype=np.uint64)
    z = np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    # Map top 53 bits to [0, 1)
    u01 = ((z >> np.uint64(11)).astype(np.float64)) / float(1 << 53)
    return (u01.reshape(shape) - 0.5) * step


def subtractive_dither_quantize(
    weight: np.ndarray,
    bits: int = 4,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Roberts' theorem subtractive dithered quantization: Q_dith(w) = Q(w + u) - u."""
    w = np.asarray(weight, dtype=np.float64)
    qmax = float((1 << (bits - 1)) - 1)
    scales = np.maximum(np.max(np.abs(w), axis=1), 1e-8) / qmax
    u = splitmix64_dither(w.shape, seed=seed, step=scales[:, None])
    q_noisy = np.clip(np.round((w + u) / scales[:, None]), -qmax, qmax) * scales[:, None]
    return q_noisy - u, scales


def cross_layer_error_decorrelate(
    layer_errors: Sequence[np.ndarray],
) -> CrossLayerDecorrResult:
    """Zero-runtime-cost cross-layer error decorrelation across layers l = 0..L-1.

    Given per-layer output error vectors/matrices dY_l = (W_hat_l - W_l) X_l,
    selects per-layer sign flip delta_l in {+1, -1} (representing offline
    Hadamard/gauge sign or rounding bias flip folded into layer weights)
    minimizing cumulative error norm ||sum_{k<=l} delta_k dY_k||_F^2 and
    adjacent inner product |<delta_l dY_l, delta_{l+1} dY_{l+1}>|.
    """
    n_layers = len(layer_errors)
    if n_layers == 0:
        raise ValueError("layer_errors cannot be empty")
    vecs = [np.asarray(e, dtype=np.float64).reshape(-1) for e in layer_errors]

    def metrics(sgn: np.ndarray) -> tuple[float, float]:
        adj = []
        for i in range(n_layers - 1):
            a = sgn[i] * vecs[i]
            b = sgn[i + 1] * vecs[i + 1]
            na = float(np.linalg.norm(a))
            nb = float(np.linalg.norm(b))
            if na > 1e-18 and nb > 1e-18:
                adj.append(float(np.dot(a, b)) / (na * nb))
            else:
                adj.append(0.0)
        total = np.zeros_like(vecs[0])
        for i, v in enumerate(vecs):
            total += sgn[i] * v
        return float(abs(np.mean(adj))) if adj else 0.0, float(np.linalg.norm(total))

    ones = np.ones(n_layers, dtype=np.float64)
    pre_corr, pre_norm = metrics(ones)

    # Greedy running-sum orthogonalization: pick delta_l in {+1, -1} opposing cumulative sum
    signs = np.ones(n_layers, dtype=np.float64)
    running = vecs[0].copy()
    for l_idx in range(1, n_layers):
        v = vecs[l_idx]
        # Choosing s in {+1, -1} to minimize ||running + s * v||^2 => s = -sign(dot(running, v))
        dot_run = float(np.dot(running, v))
        s = -1.0 if dot_run > 0.0 else 1.0
        signs[l_idx] = s
        running = running + s * v

    post_corr, post_norm = metrics(signs)
    return CrossLayerDecorrResult(
        signs=signs,
        pre_adjacent_corr=pre_corr,
        post_adjacent_corr=post_corr,
        pre_cumulative_norm=pre_norm,
        post_cumulative_norm=post_norm,
    )


def select_decorrelated_quant_seeds(
    weights: Sequence[np.ndarray],
    x_calib: np.ndarray,
    bits: int = 4,
    num_candidates: int = 16,
) -> tuple[list[int], float, float]:
    """Select per-layer deterministic dither/rounding seeds minimizing adjacent error correlation.

    Returns `(chosen_seeds, mean_abs_adj_corr, cumulative_error_norm)`.
    """
    n_layers = len(weights)
    if n_layers == 0:
        raise ValueError("weights cannot be empty")
    x = np.asarray(x_calib, dtype=np.float64)
    chosen_seeds: list[int] = []
    chosen_errs: list[np.ndarray] = []
    running = None

    for l_idx, w in enumerate(weights):
        w_arr = np.asarray(w, dtype=np.float64)
        best_seed = 1000 * l_idx
        best_score = float("inf")
        best_err = None
        for c in range(num_candidates):
            seed = 1000 * l_idx + c + 1
            q_w, _ = subtractive_dither_quantize(w_arr, bits=bits, seed=seed)
            dy = ((q_w - w_arr) @ x.T).reshape(-1)
            if l_idx == 0:
                score = float(np.linalg.norm(dy))
            else:
                prev = chosen_errs[-1]
                n_dy = max(float(np.linalg.norm(dy)), 1e-12)
                n_prev = max(float(np.linalg.norm(prev)), 1e-12)
                n_run = max(float(np.linalg.norm(running)), 1e-12)
                adj = abs(float(np.dot(dy, prev)) / (n_dy * n_prev))
                run_c = abs(float(np.dot(dy, running)) / (n_dy * n_run))
                score = adj + 0.5 * run_c
            if score < best_score:
                best_score = score
                best_seed = seed
                best_err = dy
        assert best_err is not None
        chosen_seeds.append(best_seed)
        chosen_errs.append(best_err)
        running = best_err.copy() if running is None else (running + best_err)

    adj_corrs = []
    for i in range(n_layers - 1):
        a, b = chosen_errs[i], chosen_errs[i + 1]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        adj_corrs.append(abs(float(np.dot(a, b)) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0)
    mean_abs_corr = float(np.mean(adj_corrs)) if adj_corrs else 0.0
    cum_norm = float(np.linalg.norm(running)) if running is not None else 0.0
    return chosen_seeds, mean_abs_corr, cum_norm
