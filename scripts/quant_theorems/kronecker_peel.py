# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #19: Nearest Kronecker Product Decomposition W = A (x) B + Q(R)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class KroneckerPeelResult:
    """Rank-1 Van Loan-Pitsianis Kronecker decomposition W ~ A (x) B + R."""

    a_bf16: np.ndarray    # [m1, n1]
    b_bf16: np.ndarray    # [m2, n2]
    residual: np.ndarray  # [m1*m2, n1*n2] float32 W - kron(A, B)
    raw_fro: float
    residual_fro: float


def _round_bf16_f32(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _balanced_factor_pair(n: int) -> tuple[int, int]:
    """Factor integer n into (n1, n2) near sqrt(n) for balanced Kronecker blocks."""
    r = int(math.isqrt(n))
    for d in range(r, 0, -1):
        if n % d == 0:
            return d, n // d
    return 1, n


def _constrained_factor_pair(m: int, n: int, max_n1_m2: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Choose factorizations m = m1 * m2, n = n1 * n2 minimizing |n1*m2 - sqrt(...)| subject to n1*m2 <= max_n1_m2."""
    m_divs = [d for d in range(1, int(math.isqrt(m)) + 1) if m % d == 0]
    m_divs += [m // d for d in reversed(m_divs) if d * d != m]
    n_divs = [d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0]
    n_divs += [n // d for d in reversed(n_divs) if d * d != n]

    best: tuple[int, int, int, int] | None = None
    best_score = -1.0
    for m2 in m_divs:
        m1 = m // m2
        for n1 in n_divs:
            n2 = n // n1
            if n1 * m2 <= max_n1_m2:
                # Prefer non-trivial (m1>1, n2>1) with larger n1*m2 and balanced aspect
                score = float(n1 * m2) - 0.01 * abs(m1 - n2)
                if m1 == 1 or n2 == 1:
                    score -= 1000.0
                if best is None or score > best_score:
                    best_score = score
                    best = (m1, n1, m2, n2)
    if best is None:
        raise ValueError(f"cannot factor ({m}, {n}) with n1*m2 <= {max_n1_m2}")
    return (best[0], best[1]), (best[2], best[3])


def van_loan_pitsianis_kronecker(
    weight: np.ndarray,
    a_shape: tuple[int, int] | None = None,
    bf16_round: bool = True,
    max_n1_m2: int | None = None,
) -> KroneckerPeelResult:
    """Compute nearest rank-1 Kronecker approximation W ~ A (x) B via Van Loan-Pitsianis SVD."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D, got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weight must be finite")
    m, n = w.shape
    if a_shape is None:
        if max_n1_m2 is not None:
            (m1, n1), (m2, n2) = _constrained_factor_pair(m, n, max_n1_m2)
        else:
            m1, m2 = _balanced_factor_pair(m)
            n1, n2 = _balanced_factor_pair(n)
    else:
        m1, n1 = a_shape
        if m % m1 != 0 or n % n1 != 0:
            raise ValueError(f"weight shape {w.shape} not divisible by a_shape={a_shape}")
        m2, n2 = m // m1, n // n1
        if max_n1_m2 is not None and n1 * m2 > max_n1_m2:
            raise ValueError(f"a_shape={a_shape} yields n1*m2={n1 * m2} > max_n1_m2={max_n1_m2}")

    # Rearrangement R(W) in [(m1*n1), (m2*n2)]
    w_blocks = w.reshape(m1, m2, n1, n2).transpose(0, 2, 1, 3).reshape(m1 * n1, m2 * n2)
    u, s, vt = np.linalg.svd(w_blocks, full_matrices=False)
    s_sqrt = math.sqrt(max(float(s[0]), 0.0))
    a = (u[:, 0] * s_sqrt).reshape(m1, n1)
    b = (vt[0, :] * s_sqrt).reshape(m2, n2)

    if bf16_round:
        a = _round_bf16_f32(a).astype(np.float64)
        b = _round_bf16_f32(b).astype(np.float64)

    approx = np.kron(a, b)
    res = (w - approx).astype(np.float32)
    return KroneckerPeelResult(
        a_bf16=a.astype(np.float32),
        b_bf16=b.astype(np.float32),
        residual=res,
        raw_fro=float(np.linalg.norm(w, ord="fro")),
        residual_fro=float(np.linalg.norm(res.astype(np.float64), ord="fro")),
    )


def kronecker_matvec(a_mat: np.ndarray, b_mat: np.ndarray, x_vec: np.ndarray) -> np.ndarray:
    """Compute (A (x) B) x = vec(B @ mat(x) @ A^T) matching SPEC.md #19."""
    a = np.asarray(a_mat, dtype=np.float64)
    b = np.asarray(b_mat, dtype=np.float64)
    x = np.asarray(x_vec, dtype=np.float64).reshape(-1)
    n1 = a.shape[1]
    n2 = b.shape[1]
    if x.shape[0] != n1 * n2:
        raise ValueError(f"x length {x.shape[0]} != n1*n2={n1 * n2}")
    # Note row-major vec(X) with X in [n1, n2]: kron(A, B) @ x = vec(A @ X @ B^T);
    # with column-major / transposed mat(x) in [n2, n1]: vec((B @ mat(x) @ A^T)^T) = vec(A @ X @ B^T).
    x_mat = x.reshape(n1, n2)
    return (a @ x_mat @ b.T).reshape(-1)
