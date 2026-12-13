# SPDX-License-Identifier: AGPL-3.0-only
"""Sub-2-Bit Cross-Expert Dictionary MoE (1.5–2.25 bpw) — PyTorch/GPU reference.

Decomposes a layer's ``E`` routed expert weight matrices ``W_e`` into:
  1. A shared layer-wide atomic dictionary of ``K`` bases ``B_k`` (BF16 or FP8),
  2. Per-expert projection coefficients ``C_{e,k}`` (FP16/BF16), and
  3. Ultra-low-bit per-block quantized residuals:
       - ``"ternary"``: 1.58-bit ``{-1, 0, +1}`` packed 5 trits/byte (1.60 bpw), or
       - ``"2bit"``: 2-bit symmetric ``{-3, -1, +1, +3}`` packed 4/byte (2.00 bpw).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch

ResidualMode = Literal["ternary", "2bit"]

_LEVELS_2BIT = (-3.0, -1.0, 1.0, 3.0)


@dataclass(frozen=True)
class DictMoeTorchLayer:
    """Compressed MoE layer holding shared dictionary bases and packed residuals."""

    num_experts: int
    expert_shape: tuple[int, ...]
    dim: int
    dict_size: int
    block_size: int
    residual_mode: ResidualMode
    dict_bits: int
    scale_bits: int
    bases: torch.Tensor              # [K, D] (stored precision simulated in bf16/fp32)
    coeffs: torch.Tensor             # [E, K] float16/bfloat16
    packed_residuals: torch.Tensor   # [E, bytes_per_expert] uint8
    scales: torch.Tensor             # [E, num_blocks] float16 (or fp8-simulated fp16)


def pack_ternary_5in8(trits: torch.Tensor) -> torch.Tensor:
    """Pack ternary trits in ``{-1, 0, +1}`` 5 per byte (1.60 bpw) along the last dim.

    Each trit ``t`` is mapped to ``d = t + 1 in {0, 1, 2}`` and encoded little-endian
    in base-3: ``code = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4 in [0, 242]``.
    """
    if trits.ndim == 0:
        raise ValueError("trits must have at least 1 dimension")
    orig_shape = trits.shape[:-1]
    length = trits.shape[-1]
    pad = (5 - (length % 5)) % 5
    flat = trits.reshape(-1, length).to(torch.int16).clamp(-1, 1)
    if pad > 0:
        flat = torch.cat(
            [flat, torch.zeros((flat.shape[0], pad), dtype=torch.int16, device=flat.device)],
            dim=1,
        )
    digits = (flat + 1).reshape(flat.shape[0], -1, 5)
    weights = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16, device=flat.device)
    packed = (digits * weights).sum(dim=-1).to(torch.uint8)
    return packed.reshape(*orig_shape, -1)


def unpack_ternary_5in8(packed: torch.Tensor, length: int) -> torch.Tensor:
    """Unpack ``length`` ternary trits in ``{-1, 0, +1}`` from base-3 packed uint8 bytes."""
    if packed.ndim == 0:
        raise ValueError("packed must have at least 1 dimension")
    orig_shape = packed.shape[:-1]
    flat = packed.reshape(-1, packed.shape[-1]).to(torch.int16)
    divisors = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16, device=flat.device)
    digits = (flat.unsqueeze(-1) // divisors) % 3
    trits = (digits.reshape(flat.shape[0], -1)[:, :length] - 1).to(torch.int8)
    return trits.reshape(*orig_shape, length)


def pack_2bit_4in8(codes: torch.Tensor) -> torch.Tensor:
    """Pack 2-bit indices in ``{0, 1, 2, 3}`` 4 per byte (2.00 bpw) along the last dim."""
    orig_shape = codes.shape[:-1]
    length = codes.shape[-1]
    pad = (4 - (length % 4)) % 4
    flat = codes.reshape(-1, length).to(torch.uint8) & 0x03
    if pad > 0:
        flat = torch.cat(
            [flat, torch.zeros((flat.shape[0], pad), dtype=torch.uint8, device=flat.device)],
            dim=1,
        )
    grouped = flat.reshape(flat.shape[0], -1, 4)
    packed = (
        grouped[..., 0]
        | (grouped[..., 1] << 2)
        | (grouped[..., 2] << 4)
        | (grouped[..., 3] << 6)
    )
    return packed.reshape(*orig_shape, -1)


def unpack_2bit_4in8(packed: torch.Tensor, length: int) -> torch.Tensor:
    """Unpack ``length`` 2-bit indices in ``{0, 1, 2, 3}`` from packed uint8 bytes."""
    orig_shape = packed.shape[:-1]
    flat = packed.reshape(-1, packed.shape[-1]).to(torch.uint8)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=flat.device)
    codes = ((flat.unsqueeze(-1) >> shifts) & 0x03).reshape(flat.shape[0], -1)[:, :length]
    return codes.reshape(*orig_shape, length)


def _simulate_basis_precision(bases: torch.Tensor, dict_bits: int) -> torch.Tensor:
    """Round dictionary bases to BF16 (16-bit) or per-row scaled FP8 e4m3fn (8-bit)."""
    if dict_bits >= 16:
        return bases.to(torch.bfloat16).to(torch.float32)
    if dict_bits == 8 and hasattr(torch, "float8_e4m3fn"):
        amax = bases.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / 448.0
        q = (bases / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.to(torch.float32) * scale
    # Fallback uniform symmetric quantization for arbitrary bit-width.
    qmax = float((1 << (dict_bits - 1)) - 1)
    amax = bases.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / qmax
    return (bases / scale).round().clamp(-qmax, qmax) * scale


def _simulate_scale_precision(scales: torch.Tensor, scale_bits: int) -> torch.Tensor:
    """Round per-block positive scales to FP16 (16-bit) or FP8 e4m3fn (8-bit)."""
    if scale_bits >= 16:
        return scales.to(torch.float16)
    if scale_bits == 8 and hasattr(torch, "float8_e4m3fn"):
        # Positive scales with per-expert macro scale (amortized < 0.0001 bpw).
        s_max = scales.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        macro = s_max / 448.0
        q = (scales / macro).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
        return (q.to(torch.float32) * macro).to(torch.float16)
    return scales.to(torch.float16)


def _quantize_blocks_ternary(
    residuals: torch.Tensor, block_size: int, iters: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE-optimal alternating ternary quantization ``{-1, 0, +1}`` per block."""
    batch, dim = residuals.shape
    num_blocks = math.ceil(dim / block_size)
    pad = num_blocks * block_size - dim
    if pad > 0:
        padded = torch.cat(
            [residuals, torch.zeros((batch, pad), dtype=residuals.dtype, device=residuals.device)],
            dim=1,
        )
    else:
        padded = residuals
    blocks = padded.reshape(batch, num_blocks, block_size)
    abs_b = blocks.abs()
    mean_abs = abs_b.mean(dim=-1, keepdim=True)
    thresh = 0.7 * mean_abs
    scale = mean_abs
    trits = torch.zeros_like(blocks, dtype=torch.int8)
    for _ in range(max(iters, 1)):
        mask = abs_b > thresh
        trits = torch.where(mask, torch.where(blocks >= 0, 1, -1), 0).to(torch.int8)
        cnt = mask.sum(dim=-1, keepdim=True).clamp_min(1)
        scale = (abs_b * mask).sum(dim=-1, keepdim=True) / cnt
        scale = torch.where(mask.any(dim=-1, keepdim=True), scale, torch.zeros_like(scale))
        thresh = 0.5 * scale
    trits_flat = trits.reshape(batch, -1)[:, :dim]
    return trits_flat, scale.squeeze(-1)


def _quantize_blocks_2bit(
    residuals: torch.Tensor, block_size: int, iters: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE-optimal alternating symmetric 2-bit quantization ``{-3, -1, +1, +3}`` per block."""
    batch, dim = residuals.shape
    num_blocks = math.ceil(dim / block_size)
    pad = num_blocks * block_size - dim
    if pad > 0:
        padded = torch.cat(
            [residuals, torch.zeros((batch, pad), dtype=residuals.dtype, device=residuals.device)],
            dim=1,
        )
    else:
        padded = residuals
    blocks = padded.reshape(batch, num_blocks, block_size)
    rms = blocks.pow(2).mean(dim=-1, keepdim=True).sqrt()
    scale = 0.4979 * rms
    levels = torch.tensor(_LEVELS_2BIT, dtype=blocks.dtype, device=blocks.device)
    codes = torch.ones_like(blocks, dtype=torch.uint8)
    for _ in range(max(iters, 1)):
        inv_s = 1.0 / scale.clamp_min(1e-12)
        s = blocks * inv_s
        codes = (
            (s >= -2.0).to(torch.uint8)
            + (s >= 0.0).to(torch.uint8)
            + (s >= 2.0).to(torch.uint8)
        )
        q = levels[codes.long()]
        num = (blocks * q).sum(dim=-1, keepdim=True)
        den = (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = torch.where(rms > 1e-12, (num / den).clamp_min(1e-12), torch.zeros_like(rms))
    codes_flat = codes.reshape(batch, -1)[:, :dim]
    return codes_flat, scale.squeeze(-1)


@torch.no_grad()
def fit_cross_expert_dictionary_torch(
    experts: torch.Tensor,
    dict_size: int = 4,
    block_size: int = 80,
    residual_mode: ResidualMode = "ternary",
    dict_bits: int = 16,
    scale_bits: int = 16,
    quant_iters: int = 4,
    chunk_size: int = 32,
) -> DictMoeTorchLayer:
    """Fit a Sub-2-Bit Cross-Expert Dictionary MoE layer on CPU or CUDA.

    Args:
        experts: Tensor of shape ``[E, ...]`` containing all ``E`` routed experts.
        dict_size: Number of shared layer-wide atomic bases ``K``.
        block_size: Number of residual weights sharing one per-block scale.
        residual_mode: ``"ternary"`` (5-in-8 = 1.60 bpw) or ``"2bit"`` (4-in-8 = 2.00 bpw).
        dict_bits: Storage bits per dictionary basis element (``16`` BF16 or ``8`` FP8).
        scale_bits: Storage bits per residual block scale (``16`` FP16 or ``8`` FP8).
        quant_iters: Alternating threshold/scale refinement iterations per block.
        chunk_size: Experts processed per batch during residual quantization.
    """
    if experts.ndim < 2 or experts.shape[0] == 0:
        raise ValueError(f"experts must have shape [E, ...], got {tuple(experts.shape)}")
    if block_size <= 0 or dict_bits <= 0 or scale_bits <= 0:
        raise ValueError("block_size, dict_bits, and scale_bits must be > 0")
    if residual_mode not in ("ternary", "2bit"):
        raise ValueError(f"unsupported residual_mode: {residual_mode}")

    num_experts = experts.shape[0]
    expert_shape = tuple(experts.shape[1:])
    dim = math.prod(expert_shape)
    device = experts.device
    w_flat = experts.reshape(num_experts, dim).to(torch.float32)

    k = min(max(dict_size, 0), num_experts)
    if k > 0:
        # Exact top-K SVD via tiny [E, E] Gram matrix G = W W^T.
        gram = (w_flat @ w_flat.T).to(torch.float64)
        eigvals, eigvecs = torch.linalg.eigh(gram)
        top_idx = torch.argsort(eigvals, descending=True)[:k]
        lam = eigvals[top_idx].clamp_min(0.0)
        sigma = lam.sqrt()
        u_k = eigvecs[:, top_idx]  # [E, K]
        inv_sigma = torch.where(sigma > 1e-12, 1.0 / sigma.clamp_min(1e-12), torch.zeros_like(sigma))
        bases_raw = (u_k * inv_sigma.unsqueeze(0)).T.to(torch.float32) @ w_flat  # [K, D]
        bases = _simulate_basis_precision(bases_raw, dict_bits)
        # Re-project onto stored-precision bases for exact residual minimization.
        bt_b = (bases @ bases.T).to(torch.float64)
        bt_b.diagonal().add_(1e-9)
        rhs = (bases @ w_flat.T).to(torch.float64)
        coeffs = torch.linalg.solve(bt_b, rhs).T.to(torch.float16)  # [E, K]
    else:
        bases = torch.empty((0, dim), dtype=torch.float32, device=device)
        coeffs = torch.empty((num_experts, 0), dtype=torch.float16, device=device)

    packed_chunks: list[torch.Tensor] = []
    scale_chunks: list[torch.Tensor] = []
    for e0 in range(0, num_experts, max(chunk_size, 1)):
        e1 = min(e0 + max(chunk_size, 1), num_experts)
        res = w_flat[e0:e1].clone()
        if k > 0:
            res.sub_(coeffs[e0:e1].to(torch.float32) @ bases)
        if residual_mode == "ternary":
            trits, sc = _quantize_blocks_ternary(res, block_size, quant_iters)
            packed_chunks.append(pack_ternary_5in8(trits))
        else:
            codes, sc = _quantize_blocks_2bit(res, block_size, quant_iters)
            packed_chunks.append(pack_2bit_4in8(codes))
        scale_chunks.append(_simulate_scale_precision(sc, scale_bits))

    return DictMoeTorchLayer(
        num_experts=num_experts,
        expert_shape=expert_shape,
        dim=dim,
        dict_size=k,
        block_size=block_size,
        residual_mode=residual_mode,
        dict_bits=dict_bits,
        scale_bits=scale_bits,
        bases=bases,
        coeffs=coeffs,
        packed_residuals=torch.cat(packed_chunks, dim=0),
        scales=torch.cat(scale_chunks, dim=0),
    )


@torch.no_grad()
def reconstruct_expert_torch(
    layer: DictMoeTorchLayer, expert_idx: int | None = None
) -> torch.Tensor:
    """Reconstruct one expert (``expert_idx: int``) or all experts (``expert_idx=None``)."""
    if expert_idx is not None:
        if not (0 <= expert_idx < layer.num_experts):
            raise IndexError(f"expert_idx {expert_idx} out of range for {layer.num_experts}")
        idx_slice = slice(expert_idx, expert_idx + 1)
    else:
        idx_slice = slice(0, layer.num_experts)

    packed = layer.packed_residuals[idx_slice]
    scales = layer.scales[idx_slice].to(torch.float32)
    batch = packed.shape[0]
    bs = layer.block_size
    num_blocks = scales.shape[1]

    if layer.residual_mode == "ternary":
        vals = unpack_ternary_5in8(packed, layer.dim).to(torch.float32)
    else:
        levels = torch.tensor(_LEVELS_2BIT, dtype=torch.float32, device=packed.device)
        vals = levels[unpack_2bit_4in8(packed, layer.dim).long()]

    expanded_scales = scales.unsqueeze(-1).expand(batch, num_blocks, bs).reshape(batch, -1)[:, :layer.dim]
    out = vals * expanded_scales
    if layer.dict_size > 0:
        out = out + layer.coeffs[idx_slice].to(torch.float32) @ layer.bases

    if expert_idx is not None:
        return out.reshape(layer.expert_shape)
    return out.reshape(layer.num_experts, *layer.expert_shape)


def effective_bpw(layer: DictMoeTorchLayer) -> float:
    """Compute amortized effective bits per weight across all ``E * D`` parameters."""
    total_w = float(layer.num_experts * layer.dim)
    res_bits = float(layer.packed_residuals.numel() * 8)
    scale_bits = float(layer.scales.numel() * layer.scale_bits)
    dict_bits = float(layer.dict_size * layer.dim * layer.dict_bits)
    coeff_bits = float(layer.num_experts * layer.dict_size * 16)
    return (res_bits + scale_bits + dict_bits + coeff_bits) / total_w


@torch.no_grad()
def sqnr_db_torch(reference: torch.Tensor, approx: torch.Tensor) -> float:
    """Signal-to-Quantization-Noise Ratio in dB."""
    ref = reference.to(torch.float64)
    err = ref - approx.to(torch.float64)
    sig = float(ref.pow(2).sum().item())
    nse = float(err.pow(2).sum().item())
    return 10.0 * math.log10(sig / max(nse, 1e-30))
