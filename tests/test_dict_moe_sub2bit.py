# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for Sub-2-Bit Cross-Expert Dictionary MoE (Breakthrough #3)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.quant_theorems.dict_moe_sub2bit import (
    effective_bpw,
    fit_cross_expert_dictionary_torch,
    pack_2bit_4in8,
    pack_ternary_5in8,
    reconstruct_expert_torch,
    sqnr_db_torch,
    unpack_2bit_4in8,
    unpack_ternary_5in8,
)


def test_pack_unpack_ternary_5in8_exhaustive_and_unaligned() -> None:
    # Exhaustively test all 3^5 = 243 combinations of 5 trits.
    combos = []
    for code in range(243):
        c = code
        row = []
        for _ in range(5):
            row.append((c % 3) - 1)
            c //= 3
        combos.append(row)
    trits = torch.tensor(combos, dtype=torch.int8)  # [243, 5]
    packed = pack_ternary_5in8(trits)
    assert packed.shape == (243, 1)
    assert packed.dtype == torch.uint8
    assert torch.equal(packed.squeeze(-1), torch.arange(243, dtype=torch.uint8))
    unpacked = unpack_ternary_5in8(packed, 5)
    assert torch.equal(unpacked, trits)

    # Non-multiple-of-5 length round-trip.
    gen = torch.Generator().manual_seed(42)
    rand_trits = torch.randint(-1, 2, (7, 127), generator=gen, dtype=torch.int8)
    p = pack_ternary_5in8(rand_trits)
    assert p.shape == (7, math.ceil(127 / 5))
    assert int(p.max().item()) <= 242
    assert torch.equal(unpack_ternary_5in8(p, 127), rand_trits)


def test_pack_unpack_2bit_4in8_round_trip() -> None:
    gen = torch.Generator().manual_seed(7)
    codes = torch.randint(0, 4, (5, 63), generator=gen, dtype=torch.uint8)
    packed = pack_2bit_4in8(codes)
    assert packed.shape == (5, math.ceil(63 / 4))
    assert torch.equal(unpack_2bit_4in8(packed, 63), codes)


def test_effective_bpw_math() -> None:
    # E=256, D=1200 (divisible by 5 and 120), K=3 BF16 bases, block_size=120 FP16 scales.
    experts = torch.zeros((256, 1200), dtype=torch.float32)
    layer = fit_cross_expert_dictionary_torch(
        experts,
        dict_size=3,
        block_size=120,
        residual_mode="ternary",
        dict_bits=16,
        scale_bits=16,
    )
    expected = (
        1.60                      # 5 trits/byte = 8/5 bpw
        + (16.0 / 120.0)          # FP16 per-block scales
        + (3.0 * 16.0 / 256.0)    # 3 BF16 shared bases amortized across 256 experts
        + (3.0 * 16.0 / 1200.0)   # FP16 per-expert coefficients
    )
    bpw = effective_bpw(layer)
    assert math.isclose(bpw, expected, rel_tol=1e-9)
    assert 1.75 <= bpw <= 2.0


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_dict_moe_sub2bit_beats_flat_2bit_sqnr(device: str) -> None:
    gen = torch.Generator(device="cpu").manual_seed(2026)
    num_experts, out_f, in_f, true_rank = 128, 32, 40, 4
    dim = out_f * in_f  # 1280 (multiple of 80 and 5)

    true_bases = torch.randn((true_rank, dim), generator=gen)
    true_coeffs = 0.85 * torch.randn((num_experts, true_rank), generator=gen)
    private_res = 0.65 * torch.randn((num_experts, dim), generator=gen)
    experts = (true_coeffs @ true_bases + private_res).reshape(num_experts, out_f, in_f).to(device)

    flat_2bit = fit_cross_expert_dictionary_torch(
        experts,
        dict_size=0,
        block_size=80,
        residual_mode="2bit",
        dict_bits=16,
        scale_bits=16,
    )
    flat_recon = reconstruct_expert_torch(flat_2bit)
    flat_sqnr = sqnr_db_torch(experts, flat_recon)
    flat_bpw = effective_bpw(flat_2bit)

    # K=4 FP8 bases (4*8/128 = 0.25 bpw) + block_size=160 FP16 scales (0.10) + 1.60 = 1.975 bpw.
    dict_sub2 = fit_cross_expert_dictionary_torch(
        experts,
        dict_size=4,
        block_size=160,
        residual_mode="ternary",
        dict_bits=8,
        scale_bits=16,
    )
    dict_recon = reconstruct_expert_torch(dict_sub2)
    dict_sqnr = sqnr_db_torch(experts, dict_recon)
    dict_bpw = effective_bpw(dict_sub2)

    # Check single-expert reconstruction matches full-layer slice.
    e0 = reconstruct_expert_torch(dict_sub2, expert_idx=0)
    assert torch.allclose(e0, dict_recon[0], atol=1e-6)

    assert 1.75 <= dict_bpw <= 2.0, f"expected dict_bpw in [1.75, 2.0], got {dict_bpw:.4f}"
    assert dict_bpw < flat_bpw, f"dict_bpw {dict_bpw:.4f} >= flat_bpw {flat_bpw:.4f}"
    assert dict_sqnr > flat_sqnr + 1.5, (
        f"dict SQNR ({dict_sqnr:.2f} dB) must strictly beat flat 2-bit ({flat_sqnr:.2f} dB)"
    )


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        fit_cross_expert_dictionary_torch(torch.zeros(10), dict_size=2)
    with pytest.raises(ValueError):
        fit_cross_expert_dictionary_torch(torch.zeros((4, 16)), block_size=0)
    layer = fit_cross_expert_dictionary_torch(torch.zeros((4, 20)), dict_size=1, block_size=10)
    with pytest.raises(IndexError):
        reconstruct_expert_torch(layer, expert_idx=4)
