# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #12: Bennett-Optimal Per-Layer Empirical Lloyd-Max Codebooks."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BennettCodebook:
    """Empirical Lloyd-Max codebook initialized via Bennett p(x)^{1/3} companding."""

    centroids: np.ndarray  # [16] float32 (zero-padded for 3-bit 8-entry)
    bits: int
    sqnr_db: float


def fit_bennett_lloyd_max_codebook(
    samples: np.ndarray,
    bits: int = 4,
    sample_weights: np.ndarray | None = None,
    iters: int = 30,
) -> BennettCodebook:
    """Fit 8-entry (bits=3) or 16-entry (bits=4) codebook initialized by Bennett density p(x)^{1/3}."""
    if bits not in (3, 4):
        raise ValueError(f"Bennett codebook supports bits in {{3, 4}}, got {bits}")
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size == 0:
        raise ValueError("samples cannot be empty")
    w = (
        np.ones_like(x)
        if sample_weights is None
        else np.maximum(np.asarray(sample_weights, dtype=np.float64).reshape(-1), 1e-12)
    )
    if w.shape != x.shape:
        raise ValueError(f"sample_weights shape {w.shape} != samples shape {x.shape}")

    n_levels = 1 << bits
    # Subsample deterministically if huge for fast histogram/Lloyd-Max
    if x.size > 262144:
        step = x.size // 262144
        x = x[::step]
        w = w[::step]

    # Bennett companding initialization: quantile spacing under empirical p(x)^{1/3}
    lo, hi = float(np.quantile(x, 0.0005)), float(np.quantile(x, 0.9995))
    if hi <= lo:
        lo, hi = float(np.min(x)), float(np.max(x)) + 1e-6
    n_bins = 512
    hist, edges = np.histogram(np.clip(x, lo, hi), bins=n_bins, range=(lo, hi), weights=w)
    centers = 0.5 * (edges[:-1] + edges[1:])
    comp = np.power(np.maximum(hist, 0.0) + 1e-12, 1.0 / 3.0)
    cdf = np.cumsum(comp)
    cdf = cdf / cdf[-1]
    targets = (np.arange(n_levels, dtype=np.float64) + 0.5) / float(n_levels)
    centroids = np.interp(targets, cdf, centers)

    # Weighted Lloyd-Max iterations
    for _ in range(iters):
        centroids.sort()
        mids = 0.5 * (centroids[:-1] + centroids[1:])
        assign = np.searchsorted(mids, x)
        num = np.bincount(assign, weights=w * x, minlength=n_levels)
        den = np.bincount(assign, weights=w, minlength=n_levels)
        updated = np.where(den > 0.0, num / np.maximum(den, 1e-12), centroids)
        if np.max(np.abs(updated - centroids)) < 1e-7:
            centroids = updated
            break
        centroids = updated

    centroids.sort()
    mids = 0.5 * (centroids[:-1] + centroids[1:])
    q = centroids[np.searchsorted(mids, x)]
    sig = float(np.mean(x * x))
    mse = max(float(np.mean((x - q) ** 2)), 1e-30)
    sqnr_db = 10.0 * np.log10(max(sig, 1e-30) / mse)

    padded = np.zeros(16, dtype=np.float32)
    padded[:n_levels] = centroids.astype(np.float32)
    return BennettCodebook(centroids=padded, bits=bits, sqnr_db=float(sqnr_db))


def pack_bennett_per_layer_lut(codebooks: list[BennettCodebook]) -> np.ndarray:
    """Pack per-layer codebooks into `qtip.bennett_per_layer_lut` (`[num_layers, 16]` IEEE FP16 uint16)."""
    if not codebooks:
        raise ValueError("codebooks list cannot be empty")
    f16_mat = np.stack([cb.centroids.astype(np.float16) for cb in codebooks], axis=0)
    return np.ascontiguousarray(f16_mat.view(np.uint16))


def quantize_with_bennett_codebook(x: np.ndarray, codebook: BennettCodebook) -> np.ndarray:
    """Scalar nearest-centroid quantization using the active entries of a BennettCodebook."""
    n_levels = 1 << codebook.bits
    c = codebook.centroids[:n_levels].astype(np.float64)
    mids = 0.5 * (c[:-1] + c[1:])
    arr = np.asarray(x, dtype=np.float64)
    idx = np.searchsorted(mids, arr)
    return c[idx].astype(np.float32)


def quantize_bennett_indices(x: np.ndarray, codebook: BennettCodebook) -> tuple[np.ndarray, np.ndarray]:
    """Return `(indices_u8, quantized_f32)` using exact FP16-rounded codebook centroids."""
    n_levels = 1 << codebook.bits
    c = codebook.centroids[:n_levels].astype(np.float16).astype(np.float64)
    # Handle edge case of duplicate centroids gracefully by sorting
    order = np.argsort(c, kind="mergesort")
    c_sorted = c[order]
    mids = 0.5 * (c_sorted[:-1] + c_sorted[1:])
    arr = np.asarray(x, dtype=np.float64)
    pos = np.searchsorted(mids, arr)
    idx = order[pos].astype(np.uint8)
    return idx, c[idx].astype(np.float32)


def pack_bennett_tiles(tiles: np.ndarray, codebook: BennettCodebook) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[N_tiles, 256]` (or `[N_tiles, 16, 16]`) tiles and pack into exact
    `qwen4_qtip_moe_ext.cu::store_row16_bennett_sW{3,4}` byte layout.

    Returns `(packed_u8 [N_tiles, tile_bytes], dequant_f32 [N_tiles, 256])`,
    where `tile_bytes = 96` (6 B/row) for 3-bit and `128` (8 B/row) for 4-bit.
    """
    arr = np.asarray(tiles, dtype=np.float64).reshape(-1, 16, 16)
    n_tiles = arr.shape[0]
    idx_3d, q_3d = quantize_bennett_indices(arr, codebook)
    idx_u32 = idx_3d.astype(np.uint32)

    if codebook.bits == 4:
        # 16 weights/row -> 8 bytes/row = two uint32 LE words (low nibble = even col, high = odd col)
        even = idx_u32[:, :, 0::2]
        odd = idx_u32[:, :, 1::2]
        packed = (even | (odd << np.uint32(4))).astype(np.uint8).reshape(n_tiles, 128)
    else:
        # bits == 3: 16 weights/row -> 6 bytes/row (lo24 = cols 0..7, hi24 = cols 8..15)
        lo24 = np.zeros((n_tiles, 16), dtype=np.uint32)
        hi24 = np.zeros((n_tiles, 16), dtype=np.uint32)
        for j in range(8):
            lo24 |= idx_u32[:, :, j] << np.uint32(3 * j)
            hi24 |= idx_u32[:, :, 8 + j] << np.uint32(3 * j)
        packed = np.empty((n_tiles, 16, 6), dtype=np.uint8)
        packed[:, :, 0] = (lo24 & np.uint32(0xFF)).astype(np.uint8)
        packed[:, :, 1] = ((lo24 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
        packed[:, :, 2] = ((lo24 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
        packed[:, :, 3] = (hi24 & np.uint32(0xFF)).astype(np.uint8)
        packed[:, :, 4] = ((hi24 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
        packed[:, :, 5] = ((hi24 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
        packed = packed.reshape(n_tiles, 96)

    return np.ascontiguousarray(packed), np.ascontiguousarray(q_3d.reshape(n_tiles, 256))


def unpack_bennett_tiles(packed_u8: np.ndarray, codebook: BennettCodebook) -> np.ndarray:
    """Reference CPU decoder matching `qwen4_qtip_moe_ext.cu::store_row16_bennett_sW{3,4}`."""
    n_levels = 1 << codebook.bits
    c = codebook.centroids[:n_levels].astype(np.float16).astype(np.float32)
    tile_bytes = 128 if codebook.bits == 4 else 96
    raw = np.asarray(packed_u8, dtype=np.uint8).reshape(-1, 16, tile_bytes // 16)
    n_tiles = raw.shape[0]
    idx = np.empty((n_tiles, 16, 16), dtype=np.int64)
    if codebook.bits == 4:
        idx[:, :, 0::2] = raw & np.uint8(0x0F)
        idx[:, :, 1::2] = (raw >> np.uint8(4)) & np.uint8(0x0F)
    else:
        lo24 = (
            raw[:, :, 0].astype(np.uint32)
            | (raw[:, :, 1].astype(np.uint32) << np.uint32(8))
            | (raw[:, :, 2].astype(np.uint32) << np.uint32(16))
        )
        hi24 = (
            raw[:, :, 3].astype(np.uint32)
            | (raw[:, :, 4].astype(np.uint32) << np.uint32(8))
            | (raw[:, :, 5].astype(np.uint32) << np.uint32(16))
        )
        for j in range(8):
            idx[:, :, j] = (lo24 >> np.uint32(3 * j)) & np.uint32(7)
            idx[:, :, 8 + j] = (hi24 >> np.uint32(3 * j)) & np.uint32(7)
    return c[idx].reshape(n_tiles, 256)
