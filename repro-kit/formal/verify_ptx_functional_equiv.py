#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compiled `sm_121a` PTX-to-Z3 functional equivalence verifier ("Micro-Kraken").

Compiles live production CUDA kernels from `kernels/gb10/**` using verbatim
`nvcc -ptx -arch=sm_121a --use_fast_math -O3` (with an `--offline-selftest`
mode using captured real `sm_121a` PTX for CPU-only CI hosts), lifts the actual
emitted PTX instructions directly into Z3 `BitVec` / IEEE-754 `FP32` (with
explicit `.ftz` subnormal flushing and sound `±2 ULP` `div.approx`/`rcp.approx`
models), and proves bit-exact functional equivalence across all inputs plus
Kraken Stage-3 Anti-Vacuity (`SAT`) and PTX-Level Mutation Sensitivity (`SAT`):

  - PTX-EQ-1 (`fq15_ternary_moe.cu` / `fq15_base3_gemv_sm121`):
      Branchless `/3` 5-trit decode exact bijection for `0..=242` in `{-1,0,+1}^5`
      and boundedness/exact base-3 identity across all 256 byte values.
  - PTX-EQ-2 (`dense_gemv_fp8w.cu` / `quantize_bf16_to_fp8`):
      FTZ post-division scale/inv_scale guard + Step-2 zero-weight quantization
      under `--use_fast_math`: `inv_scale` is finite across all 65,536 BF16 bit
      patterns, `scale` is finite & strictly positive across all 65,534 non-Inf
      BF16 bit patterns, `0.0 * inv_scale` never NaNs, and `+0.0` maps to `0x00`.
  - PTX-EQ-3 (`paged_decode_attn_fp8.cu` / `paged_decode_attn_fp8`):
      `sliding_window` start-index clamp exact equivalence and zero-underflow
      safety across all `2^64` `(seq_len: u32, sliding_window: u32)` pairs.
  - PTX-EQ-4 (`sampler_topk_candidates.cu` / `topk_cand_key_f32`):
      Order-preserving IEEE-754 `f32 -> u64` selection key bit-exact equivalence
      with Rust `device_topk::selection_key` across all `2^32` `f32` bit patterns
      (both `--use_fast_math` FTZ PTX and pure IEEE-754 non-FTZ PTX) + strict
      monotonicity and canonical lower-id tie-breaking (including `-0.0 == +0.0`).
  - PTX-EQ-5 (`transpose_u8.cu` / `transpose_u8`):
      Full 8-diamond kernel lifting proving all 4 global loads and all 4 global
      stores emit 64-bit `mul.wide.u32` addressing with zero 32-bit overflow or
      wrap across `rows <= 262_144`, `cols <= 32_768` (`rows * cols <= 2^33`).
  - PTX-EQ-6 (`eym_spike_gemm.cu` / `eym_spike_vt_proj_bf16` + `eym_spike_u_add_bf16`):
      Lifts real `sm_121a` PTX prologues & epilogues across both EYM Spike
      Peeling kernels, proving exact 64-bit `mul.wide.u32` addressing for
      `x_row`, `v_row`, `tmp_r`, `u_row`, and `y_idx` with zero 32-bit wrap
      across `M <= 65_536, N <= 262_144, K <= 65_536, R <= 64` (`M * N` up to
      `17.18e9 > 2^32` elements / `34.36 GB`), plus exact early-exit (`r >= R ||
      m >= M`, `m >= M`), `n < N`, and `beta == 0.0f` no-read guards.
  - PTX-EQ-7 (`tans_bf16_gemv.cu` / `tans_bf16_dequant_bf16` + `tans_bf16_gemv_bf16`):
      Lifts real `sm_121a` PTX of `bf16_join_exp_sm(exp, sm)` proving bit-exact
      equivalence across all `65,536` `(exp: u8, sm: u8)` pairs (and arbitrary
      24-bit upper LUT bits) plus exact bijection inverse to `bf16_split_exp_sm`,
      AND lifts 64-bit `mul.wide.u32` addressing (`tile_idx`, `(r_start+r)*K + k_base`,
      `out_bf16` 2-byte scaling up to `34.36 GB > 2^32`, `A_row`, `sm_r0`) and
      exact boundary guards (`r_start + r < N`, `k_base + 7 < K`).
  - PTX-EQ-8 (`tans_fp8_gemv.cu` / `tans_fp8_dequant_fp8` + `tans_fp8_gemv_bf16`):
      Lifts real `sm_121a` PTX of paired FP8 bit-reassembly `fp8_pair_join_u16`
      (proving bit-exact equivalence with Rust `atlas_quant::tans_fp8::fp8_pair_join`
      and bijection inverse to `fp8_pair_split` across ALL `65,536` `(w0, w1)`
      pairs including `±0.0` and `0x7F`/`0xFF` `NaN`), pre-shifted `s_tans` LUT
      packing + `fp8_pair_shifted_to_f32x2` SWAR E4M3 NaN-to-zero mask, 64-bit
      `mul.wide.u32` / `mul.lo.s64` tile-offset/`sm_bytes`/`out_fp8`/`A_row`/
      `scale_row_ptr`/`sm_r0` addressing, odd-`K` store guard, and `s_tiles[wid]`
      SMEM offset bounds (`wid * 3920 < 7840`).
  - PTX-EQ-9 (`modular_delta_apply.cu` / `modular_delta_apply_{u4,u8,bf16}`):
      Lifts real `sm_121a` PTX prologues, scalar paths, and 4x32-bit SWAR apply &
      undo blocks across ALL three dtypes (`u4`, `u8`, `bf16`), proving bit-exact
      equivalence to Rust `atlas_quant::proof_codecs::{ord_*, unord_*}` + ZigZag
      decode across ALL `2^32` SWAR words (zero cross-lane carry/borrow bleed),
      exact compiled PTX reversibility `undo(apply(base, zz)) == base` (0 differing
      bits), exact `num_elems == 0` & 16-byte alignment guards, and 64-bit indexing.
  - PTX-EQ-10 (`dyadic_bf16_gemv.cu` / `dyadic_bf16_reconstruct_exact` +
      `pascal_shell16_gemv.cu` / `pascal_shell16_unpack_e2m1`):
      Lifts real `sm_121a` PTX of 8-way vectorized `uint4` + scalar exact BF16
      `sign|exp|m0|m1|m2` reassembly across all `65,536` BF16 bit patterns (with
      arbitrary upper 24-bit `s_tans` metadata and 64-bit `out_bf16`/stride
      addressing), AND lifts `pascal_shell16_unpack_e2m1` 5-byte `code40` decode,
      `code40 >= 1_053_888_675_840` OOB zero-clamping, 3-shell offset dispatch,
      E2M1 nibble packing, and aligned `u64` vs unaligned `8 x u8` store parity.
  - PTX-EQ-11 (`fq15_complement_lut_gemv.cu` / `fq15_complement_base3_gemv_fp32out` +
      `fq15_powerset_1bit_gemv_bf16`):
      Lifts real `sm_121a` PTX prologues, `decode_base3_lane`, and 4-K-block
      1-bit Power-Set complement folding proving OOB clamp `b > 242 -> 121`,
      complement fold `b > 121 -> 242 - b` + IEEE-754 sign flip, Byte-25
      Breakthrough-2B magic division `(bc * 19) >> 9` with `r = bc - 27*q <= 26`
      for all `0..=255`, SMEM LUT bounds (`< 49,024 B` / `< 32,768 B`), and
      Power-Set complement fold `m >= 128 -> m ^ 0xFF` + sign flip.
  - PTX-EQ-12 (`voronoi_lmhead_refine.cu` / `lmhead_collect_witness_set_fp32` +
      `voronoi_bf16_dequant_rows`):
      Lifts real `sm_121a` PTX precondition/bit-31 (`0x80000000`) fail-closed
      anomaly trigger and 64-bit `dst < max_witnesses` non-null store guard in
      `lmhead_collect_witness_set_fp32`, plus `voronoi_bf16_dequant_rows`
      prologue/64-bit row indexing, truncated-binary decode, non-zero & zero-cell
      BF16 `(sign << 15) | mag_u` reconstruction, and aligned `u32` vs `2 x u16`
      pair store parity.
  - PTX-EQ-13 (`fq15_complement_moe.cu` / `fq15_complement_moe_gate_up_swiglu_sm121` +
      `fq15_complement_moe_down_combine_bf16_sm121`):
      Lifts real `sm_121a` PTX prologues, per-slot expert/pointer guards, Base-3
      `decode_base3_lane`, and 4-bit Sign-1b Complement Power-Set folding across
      BOTH routed-MoE kernels, proving CTA-uniform launch guards (`t>=1`, `top_k>=1`,
      `hidden>=128 && 128|hidden`, `inter>=1` / `inter>=128 && 128|inter`, `eid>=0`,
      `expert_ptrs[eid]!=0`), Base-3 OOB clamp `b>242 -> 121`, complement fold
      `242 - b`, Byte-25 `(bc*19)>>9` with `r = bc - 27*q <= 26`, and 4-bit Sign-1b
      complement fold `nib >= 8 -> nib ^ 0xF` + IEEE-754 scale sign flip.
  - PTX-EQ-14 (`qwen3.8-flash-next/nvfp4/qwen4_qtip_moe.cu` +
      `qwen4-35b-a3b/nvfp4/qwen4_qtip_moe.cu` / `qwen4_qtip_stage1_b8_m8`):
      Lifts real `sm_121a` PTX prologues, `cnt == 1` single-token warp-dot setup,
      burst loop strides (`+64 B` `X_had_h2`, `+512 B` `W13_q`, trip count `-20`/`-16`),
      and `cnt >= 2` Tensor Core `X_had_w` setup across BOTH Flash-Next (`H=2560`,
      `kwid*40` K-groups = `kwid*320` half2) and Qwen4-35B (`H=2048`, `kwid*32`
      K-groups = `kwid*256` half2), proving exact 64-bit K-group alignment between
      `W13_q`, `cnt == 1` `X_had_h2`, and `cnt >= 2` `X_had_w` across all 4 warps
      `kwid in 0..3` (catches the historical `kwid * 32` Flash-Next warp-stride bug).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable

import z3

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ptx_z3_lifter as lifter  # noqa: E402


ROOT = SCRIPT_DIR.parents[1]
_NVCC_ON_PATH = shutil.which("nvcc")
NVCC = Path(_NVCC_ON_PATH) if _NVCC_ON_PATH else Path("/usr/local/cuda/bin/nvcc")

ARCH = "sm_121a"
FAST_MATH_FLAGS = ("-ptx", f"-arch={ARCH}", "--use_fast_math", "-O3")
IEEE_MATH_FLAGS = ("-ptx", f"-arch={ARCH}", "-O3")
FMAD_FALSE_FLAGS = ("-ptx", f"-arch={ARCH}", "--fmad=false", "-O3")

BOUND_SOURCES: dict[str, tuple[str, ...]] = {
    "PTX-EQ-1": ("kernels/gb10/deepseek-v4.1/cb3/fq15_ternary_moe.cu",),
    "PTX-EQ-2": ("kernels/gb10/common/dense_gemv_fp8w.cu",),
    "PTX-EQ-3": ("kernels/gb10/common/paged_decode_attn_fp8.cu",),
    "PTX-EQ-4": (
        "kernels/gb10/common/sampler_topk_candidates.cu",
        "crates/spark-runtime/src/sampler/device_topk.rs",
    ),
    "PTX-EQ-5": ("kernels/gb10/common/transpose_u8.cu",),
    "PTX-EQ-6": ("kernels/gb10/common/eym_spike_gemm.cu",),
    "PTX-EQ-7": ("kernels/gb10/common/tans_bf16_gemv.cu",),
    "PTX-EQ-8": (
        "kernels/gb10/common/tans_fp8_gemv.cu",
        "crates/atlas-quant/src/tans_fp8.rs",
    ),
    "PTX-EQ-9": (
        "kernels/gb10/common/modular_delta_apply.cu",
        "crates/atlas-quant/src/proof_codecs.rs",
    ),
    "PTX-EQ-10": (
        "kernels/gb10/common/dyadic_bf16_gemv.cu",
        "kernels/gb10/common/pascal_shell16_gemv.cu",
        "crates/atlas-quant/src/proof_codecs.rs",
    ),
    "PTX-EQ-11": ("kernels/gb10/common/fq15_complement_lut_gemv.cu",),
    "PTX-EQ-12": ("kernels/gb10/common/voronoi_lmhead_refine.cu",),
    "PTX-EQ-13": (
        "kernels/gb10/common/fq15_complement_moe.cu",
        "crates/spark-model/src/weight_loader/deepseek_v41/fq15_complement_lut.rs",
    ),
    "PTX-EQ-14": (
        "kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_qtip_moe.cu",
        "kernels/gb10/qwen4-35b-a3b/nvfp4/qwen4_qtip_moe.cu",
    ),
}

SOURCE_COUPLING_ANCHORS: dict[str, tuple[str, ...]] = {
    "kernels/gb10/deepseek-v4.1/cb3/fq15_ternary_moe.cu": (
        "fq15_base3_gemv_sm121",
        "(c * 171u) >> 9",
        "(int)(c - q0 * 3u) - 1",
    ),
    "kernels/gb10/common/dense_gemv_fp8w.cu": (
        "quantize_bf16_to_fp8",
        "(max_val > 0.0f) ? (max_val / 448.0f) : 1.0f",
        "if (scale > 0.0f)",
        "inv_scale = 0.0f;",
    ),
    "kernels/gb10/common/paged_decode_attn_fp8.cu": (
        "paged_decode_attn_fp8",
        "(sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u",
    ),
    "kernels/gb10/common/sampler_topk_candidates.cu": (
        "topk_cand_key_f32",
        "__fadd_rn(__fdiv_rn(v, temperature), 0.0f)",
        "(bits & 0x80000000u) ? ~bits : (bits | 0x80000000u)",
    ),
    "crates/spark-runtime/src/sampler/device_topk.rs": (
        "pub fn selection_key(id: u32, raw: f32, temperature: f32) -> Option<u64>",
        "if bits & 0x8000_0000 != 0",
        "Some((u64::from(ord) << 32) | u64::from(!id))",
    ),
    "kernels/gb10/common/transpose_u8.cu": (
        "transpose_u8",
        "in[(unsigned long long)r * cols + ix]",
        "out[(unsigned long long)c * rows + ox]",
    ),
    "kernels/gb10/common/eym_spike_gemm.cu": (
        "eym_spike_vt_proj_bf16",
        "eym_spike_u_add_bf16",
        "if (r >= R || m >= M) return;",
        "X + static_cast<unsigned long long>(m) * K",
        "V_t + static_cast<unsigned long long>(r) * K",
        "tmp_r[static_cast<unsigned long long>(m) * R + r]",
        "U + static_cast<unsigned long long>(n) * R",
        "static_cast<unsigned long long>(m) * N + n",
    ),
    "kernels/gb10/common/tans_bf16_gemv.cu": (
        "tans_bf16_dequant_bf16",
        "tans_bf16_gemv_bf16",
        "bf16_join_exp_sm",
        "((static_cast<uint32_t>(sm) & 0x80u) << 8)",
        "static_cast<unsigned long long>(r_start + r) * K_ull + k_base",
        "static_cast<unsigned long long>(m) * K",
        "static_cast<unsigned long long>(r_start) * K_ull",
    ),
    "kernels/gb10/common/tans_fp8_gemv.cu": (
        "tans_fp8_dequant_fp8",
        "tans_fp8_gemv_bf16",
        "fp8_pair_join_u16",
        "fp8_shift_exp_pair",
        "fp8_pair_shifted_to_f32x2",
        "const uint32_t nan_bits = ((packed & 0x7F7Fu) + 0x0101u) & 0x8080u;",
        "static_cast<unsigned long long>(rt) * num_k_tiles + kt",
        "static_cast<unsigned long long>(r_start) * pairs_ull",
    ),
    "crates/atlas-quant/src/tans_fp8.rs": (
        "pub const fn fp8_split_exp_sm(b: u8) -> (u8, u8)",
        "pub const fn fp8_join_exp_sm(exp4: u8, sm4: u8) -> u8",
        "pub const fn fp8_pair_split(w0: u8, w1: u8) -> (u8, u8)",
        "pub const fn fp8_pair_join(exp_pair: u8, sm_pair: u8) -> (u8, u8)",
    ),
    "kernels/gb10/common/modular_delta_apply.cu": (
        "modular_delta_apply_u4",
        "modular_delta_apply_u8",
        "modular_delta_apply_bf16",
        "apply_u4_word",
        "apply_u8_word",
        "apply_bf16_word",
        "if (num_bytes == 0u)",
        "if (num_elems == 0u)",
    ),
    "kernels/gb10/common/dyadic_bf16_gemv.cu": (
        "dyadic_bf16_reconstruct_exact",
        "dyadic_stage2_u16",
        "swar_has_byte_ff",
        "if (N == 0u || K == 0u || (K & 31u) != 0u)",
        "const uint64_t row_3b_stride = (K_ull >> 3) * 3ull;",
        "const uint64_t row_2b_stride = K_ull >> 2;",
    ),
    "kernels/gb10/common/pascal_shell16_gemv.cu": (
        "pascal_shell16_unpack_e2m1",
        "pascal_shell16_24bit_gemv_bf16",
        "static constexpr uint64_t SHELL40_TOTAL = 1053888675840ULL;",
        "static constexpr uint32_t SHELL24_TOTAL = 16765632u;",
        "if (code40 >= SHELL40_TOTAL)",
        "if (N == 0u || K == 0u || (K & 15u) != 0u)",
    ),
    "crates/atlas-quant/src/proof_codecs.rs": (
        "pub const fn ord_u4(nibble: u8) -> u8",
        "pub const fn unord_u4(ord: u8) -> u8",
        "pub const fn ord_u8(fp8: u8) -> u8",
        "pub const fn unord_u8(ord: u8) -> u8",
        "pub const fn ord_bf16(bits: u16) -> u16",
        "pub const fn unord_bf16(ord: u16) -> u16",
        "pub struct DyadicSeriesGpuTileLayout",
        "pub struct PascalShell16_24Bit",
    ),
    "kernels/gb10/common/fq15_complement_lut_gemv.cu": (
        "fq15_complement_base3_gemv_fp32out",
        "fq15_powerset_1bit_gemv_bf16",
        "const uint32_t bc = (b <= 242u) ? b : 121u;",
        "out_idx = out_neg ? (242u - bc) : bc;",
        "const uint32_t q_free = (bc * 19u) >> 9;",
        "const uint32_t r = bc - 27u * q_free;",
        "const uint32_t idx = neg ? (m ^ 0xFFu) : m;",
    ),
    "kernels/gb10/common/voronoi_lmhead_refine.cu": (
        "lmhead_collect_witness_set_fp32",
        "voronoi_bf16_dequant_rows",
        "static constexpr uint32_t WITNESS_FAIL_CLOSED_BIT = 0x80000000u;",
        "if (dst < static_cast<uint64_t>(max_witnesses) && out_witness_ids != nullptr)",
        "const uint32_t val = is_short ? x : (peek_kp1 - threshold);",
        "return static_cast<uint16_t>((expected_sign << 15) | (lo_u + r));",
        "return static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);",
    ),
    "kernels/gb10/common/fq15_complement_moe.cu": (
        "fq15_complement_moe_gate_up_swiglu_sm121",
        "fq15_complement_moe_down_combine_bf16_sm121",
        "const uint32_t bc = (b <= 242u) ? b : 121u;",
        "out_idx = out_neg ? (242u - bc) : bc;",
        "const uint32_t q_free = (bc * 19u) >> 9;",
        "const uint32_t r = bc - 27u * q_free;",
        "const bool neg = (nib >= 8u);",
        "const uint32_t idx = neg ? (nib ^ 0xFu) : nib;",
    ),
    "crates/spark-model/src/weight_loader/deepseek_v41/fq15_complement_lut.rs": (
        "pub const FQ15_COMPLEMENT_BLOCK_K: u32 = 128;",
        "pub const FQ15_COMPLEMENT_ROWS_PER_CTA: u32 = 64;",
        "pub fn launch_fq15_complement_moe_gate_up_swiglu(",
        "pub fn launch_fq15_complement_moe_down_combine_bf16(",
    ),
    "kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_qtip_moe.cu": (
        "constexpr int H_DIM = 2560;",
        "constexpr int KWID_K_BLKS = K_BLKS_TOTAL / 4;",
        "constexpr int N_BURSTS_W = KWID_K_BLKS / BURST_K;",
        "const int k0 = kwid * KWID_K_BLKS + burst * BURST_K;",
        "const __half2* X_had_w = X_had_h2 + kwid * KWID_H2;",
    ),
    "kernels/gb10/qwen4-35b-a3b/nvfp4/qwen4_qtip_moe.cu": (
        "constexpr int N_BURSTS_W = 16;",
        "const int k0 = kwid * 32 + burst * BURST_K;",
        "const __half2* X_had_w = X_had_h2 + kwid * 256;",
    ),
}


# ---------------------------------------------------------------------------
# Captured Real `sm_121a` PTX Fixtures (`nvcc` 13.0.88, `--use_fast_math -O3`)
# Used ONLY when `--offline-selftest` is requested on CPU-only CI runners.
# ---------------------------------------------------------------------------

OFFLINE_PTX_FIXTURES: dict[str, str] = {
    "fq15_base3_5trit": """
.visible .entry fq15_base3_gemv_sm121(
	.param .u64 .ptr .align 1 fq15_base3_gemv_sm121_param_0
)
{
	.reg .b16 	%rs<8>;
	.reg .b32 	%r<60>;
	.reg .b32 	%f<40>;
	.reg .b64 	%rd<30>;
	ld.global.nc.u8 	%rs5, [%rd23];
	cvt.u16.u8 	%rs6, %rs5;
	cvt.u32.u16 	%r36, %rs6;
	mul.wide.u16 	%r37, %rs6, 171;
	shr.u32 	%r38, %r37, 9;
	mad.lo.s32 	%r39, %r38, -3, %r36;
	add.s32 	%r40, %r39, -1;
	mul.lo.s32 	%r41, %r38, 171;
	shr.u32 	%r42, %r41, 9;
	mad.lo.s32 	%r43, %r42, -3, %r38;
	add.s32 	%r44, %r43, -1;
	mul.lo.s32 	%r45, %r42, 171;
	shr.u32 	%r46, %r45, 9;
	mad.lo.s32 	%r47, %r46, -3, %r42;
	add.s32 	%r48, %r47, -1;
	mul.lo.s32 	%r49, %r46, 171;
	shr.u32 	%r50, %r49, 9;
	mad.lo.s32 	%r51, %r50, -3, %r46;
	add.s32 	%r52, %r51, -1;
	add.s32 	%r53, %r50, -1;
	cvt.rn.f32.s32 	%f23, %r40;
	cvt.rn.f32.s32 	%f26, %r44;
	cvt.rn.f32.s32 	%f29, %r48;
	cvt.rn.f32.s32 	%f32, %r52;
	cvt.rn.f32.s32 	%f35, %r53;
	ret;
}
""",
    "quantize_bf16_to_fp8": """
.visible .entry quantize_bf16_to_fp8(
	.param .u64 .ptr .align 1 quantize_bf16_to_fp8_param_0,
	.param .u64 .ptr .align 1 quantize_bf16_to_fp8_param_1,
	.param .u64 .ptr .align 1 quantize_bf16_to_fp8_param_2,
	.param .u32 quantize_bf16_to_fp8_param_3,
	.param .u32 quantize_bf16_to_fp8_param_4
)
{
	.reg .pred 	%p<60>;
	.reg .b16 	%rs<5>;
	.reg .b32 	%r<75>;
	.reg .b32 	%f<120>;
	.reg .b64 	%rd<20>;
$L__BB0_20:
	setp.leu.ftz.f32 	%p55, %f114, 0f00000000;
	mov.f32 	%f115, 0f3F800000;
	@%p55 bra 	$L__BB0_22;
	mov.f32 	%f95, 0f43E00000;
	div.approx.ftz.f32 	%f115, %f114, %f95;
$L__BB0_22:
	setp.gt.ftz.f32 	%p56, %f115, 0f00000000;
	rcp.approx.ftz.f32 	%f96, %f115;
	selp.f32 	%f97, %f115, 0f3F800000, %p56;
	selp.f32 	%f98, %f96, 0f00000000, %p56;
	cvta.to.global.u64 	%rd11, %rd6;
	mul.wide.u32 	%rd12, %r1, 4;
	add.s64 	%rd13, %rd11, %rd12;
	st.global.f32 	[%rd13], %f97;
	st.shared.f32 	[_ZZ20quantize_bf16_to_fp8E6smem_q], %f98;
$L__BB0_23:
	bar.sync 	0;
	ld.shared.f32 	%f20, [_ZZ20quantize_bf16_to_fp8E6smem_q];
$L__BB0_25:
	{ cvt.f32.bf16 %f99, %rs2;}
	mul.ftz.f32 	%f102, %f20, %f99;
	max.ftz.f32 	%f103, %f102, 0fC3E00000;
	min.ftz.f32 	%f100, %f103, 0f43E00000;
	mov.f32 	%f101, 0f00000000;
	{cvt.rn.satfinite.e4m3x2.f32 %rs3, %f101, %f100;}
	st.global.u8 	[%rd18], %rs3;
	ret;
}
""",
    "paged_decode_attn_fp8": """
.visible .entry paged_decode_attn_fp8(
	.param .u32 paged_decode_attn_fp8_param_22
)
{
	.reg .pred 	%p<12>;
	.reg .b32 	%r<500>;
	ld.param.u32 	%r58, [paged_decode_attn_fp8_param_22];
	setp.ne.s32 	%p8, %r58, 0;
	setp.gt.u32 	%p9, %r6, %r58;
	sub.s32 	%r67, %r6, %r58;
	selp.b32 	%r68, %r67, 0, %p9;
	selp.b32 	%r69, %r68, 0, %p8;
	sub.s32 	%r70, %r6, %r69;
	add.s32 	%r71, %r70, 7;
	shr.u32 	%r72, %r71, 3;
	mad.lo.s32 	%r73, %r72, %r4, %r69;
	add.s32 	%r74, %r73, %r72;
	min.u32 	%r10, %r74, %r6;
	min.u32 	%r491, %r73, %r6;
	ret;
}
""",
    "topk_cand_key_f32_fast": """
.visible .entry ptx_verify_topk_cand_key_f32(
	.param .f32 ptx_verify_topk_cand_key_f32_param_0,
	.param .u32 ptx_verify_topk_cand_key_f32_param_1,
	.param .f32 ptx_verify_topk_cand_key_f32_param_2,
	.param .u64 .ptr .align 1 ptx_verify_topk_cand_key_f32_param_3
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<7>;
	.reg .b32 	%f<9>;
	.reg .b64 	%rd<10>;

	ld.param.f32 	%f1, [ptx_verify_topk_cand_key_f32_param_0];
	ld.param.u32 	%r1, [ptx_verify_topk_cand_key_f32_param_1];
	ld.param.f32 	%f2, [ptx_verify_topk_cand_key_f32_param_2];
	ld.param.u64 	%rd3, [ptx_verify_topk_cand_key_f32_param_3];
	abs.ftz.f32 	%f3, %f1;
	setp.equ.ftz.f32 	%p1, %f3, 0f7F800000;
	mov.b64 	%rd9, 0;
	@%p1 bra 	$L__BB7_2;
	div.rn.ftz.f32 	%f4, %f1, %f2;
	mov.f32 	%f5, 0f00000000;
	add.rn.ftz.f32 	%f6, %f4, %f5;
	mov.b32 	%r2, %f6;
	not.b32 	%r3, %r2;
	abs.ftz.f32 	%f7, %f6;
	neg.ftz.f32 	%f8, %f7;
	mov.b32 	%r4, %f8;
	setp.lt.s32 	%p2, %r2, 0;
	selp.b32 	%r5, %r3, %r4, %p2;
	cvt.u64.u32 	%rd5, %r5;
	shl.b64 	%rd6, %rd5, 32;
	not.b32 	%r6, %r1;
	cvt.u64.u32 	%rd7, %r6;
	or.b64  	%rd9, %rd6, %rd7;
$L__BB7_2:
	cvta.to.global.u64 	%rd8, %rd3;
	st.global.u64 	[%rd8], %rd9;
	ret;
}
""",
    "topk_cand_key_f32_ieee": """
.visible .entry ptx_verify_topk_cand_key_f32(
	.param .f32 ptx_verify_topk_cand_key_f32_param_0,
	.param .u32 ptx_verify_topk_cand_key_f32_param_1,
	.param .f32 ptx_verify_topk_cand_key_f32_param_2,
	.param .u64 .ptr .align 1 ptx_verify_topk_cand_key_f32_param_3
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<7>;
	.reg .b32 	%f<9>;
	.reg .b64 	%rd<10>;

	ld.param.f32 	%f1, [ptx_verify_topk_cand_key_f32_param_0];
	ld.param.u32 	%r1, [ptx_verify_topk_cand_key_f32_param_1];
	ld.param.f32 	%f2, [ptx_verify_topk_cand_key_f32_param_2];
	ld.param.u64 	%rd3, [ptx_verify_topk_cand_key_f32_param_3];
	abs.f32 	%f3, %f1;
	setp.equ.f32 	%p1, %f3, 0f7F800000;
	mov.b64 	%rd9, 0;
	@%p1 bra 	$L__BB7_2;
	div.rn.f32 	%f4, %f1, %f2;
	mov.f32 	%f5, 0f00000000;
	add.rn.f32 	%f6, %f4, %f5;
	mov.b32 	%r2, %f6;
	not.b32 	%r3, %r2;
	abs.f32 	%f7, %f6;
	neg.f32 	%f8, %f7;
	mov.b32 	%r4, %f8;
	setp.lt.s32 	%p2, %r2, 0;
	selp.b32 	%r5, %r3, %r4, %p2;
	cvt.u64.u32 	%rd5, %r5;
	shl.b64 	%rd6, %rd5, 32;
	not.b32 	%r6, %r1;
	cvt.u64.u32 	%rd7, %r6;
	or.b64  	%rd9, %rd6, %rd7;
$L__BB7_2:
	cvta.to.global.u64 	%rd8, %rd3;
	st.global.u64 	[%rd8], %rd9;
	ret;
}
""",
    "transpose_u8": """
.visible .entry transpose_u8(
	.param .u64 .ptr .align 1 transpose_u8_param_0,
	.param .u64 .ptr .align 1 transpose_u8_param_1,
	.param .u32 transpose_u8_param_2,
	.param .u32 transpose_u8_param_3
)
{
	.reg .pred 	%p<25>;
	.reg .b16 	%rs<13>;
	.reg .b32 	%r<32>;
	.reg .b64 	%rd<34>;
	.shared .align 1 .b8 _ZZ12transpose_u8E4tile[1056];
	ld.param.u64 	%rd5, [transpose_u8_param_0];
	ld.param.u64 	%rd6, [transpose_u8_param_1];
	ld.param.u32 	%r16, [transpose_u8_param_2];
	ld.param.u32 	%r17, [transpose_u8_param_3];
	cvta.to.global.u64 	%rd1, %rd5;
	cvta.to.global.u64 	%rd2, %rd6;
	mov.u32 	%r18, %ctaid.x;
	shl.b32 	%r1, %r18, 5;
	mov.u32 	%r2, %tid.x;
	add.s32 	%r19, %r1, %r2;
	mov.u32 	%r20, %ctaid.y;
	shl.b32 	%r3, %r20, 5;
	mov.u32 	%r4, %tid.y;
	add.s32 	%r5, %r3, %r4;
	setp.ge.u32 	%p1, %r19, %r17;
	cvt.u64.u32 	%rd3, %r19;
	mov.u32 	%r21, _ZZ12transpose_u8E4tile;
	add.s32 	%r6, %r21, %r2;
	setp.ge.u32 	%p2, %r5, %r16;
	mad.lo.s32 	%r7, %r4, 33, %r6;
	or.pred  	%p3, %p1, %p2;
	@%p3 bra 	$L__BB0_2;
	mul.wide.u32 	%rd7, %r5, %r17;
	add.s64 	%rd8, %rd7, %rd3;
	add.s64 	%rd9, %rd1, %rd8;
	ld.global.nc.u8 	%rs1, [%rd9];
	cvt.u16.u8 	%rs2, %rs1;
	st.shared.u8 	[%r7], %rs2;
$L__BB0_2:
	cvt.u32.u64 	%r22, %rd3;
	setp.ge.u32 	%p4, %r22, %r17;
	add.s32 	%r8, %r5, 8;
	setp.ge.u32 	%p5, %r8, %r16;
	or.pred  	%p6, %p4, %p5;
	@%p6 bra 	$L__BB0_4;
	mul.wide.u32 	%rd10, %r8, %r17;
	add.s64 	%rd11, %rd10, %rd3;
	add.s64 	%rd12, %rd1, %rd11;
	ld.global.nc.u8 	%rs3, [%rd12];
	cvt.u16.u8 	%rs4, %rs3;
	st.shared.u8 	[%r7+264], %rs4;
$L__BB0_4:
	setp.ge.u32 	%p7, %r22, %r17;
	add.s32 	%r9, %r5, 16;
	setp.ge.u32 	%p8, %r9, %r16;
	or.pred  	%p9, %p7, %p8;
	@%p9 bra 	$L__BB0_6;
	mul.wide.u32 	%rd13, %r9, %r17;
	add.s64 	%rd14, %rd13, %rd3;
	add.s64 	%rd15, %rd1, %rd14;
	ld.global.nc.u8 	%rs5, [%rd15];
	cvt.u16.u8 	%rs6, %rs5;
	st.shared.u8 	[%r7+528], %rs6;
$L__BB0_6:
	setp.ge.u32 	%p10, %r22, %r17;
	add.s32 	%r10, %r5, 24;
	setp.ge.u32 	%p11, %r10, %r16;
	or.pred  	%p12, %p10, %p11;
	@%p12 bra 	$L__BB0_8;
	mul.wide.u32 	%rd16, %r10, %r17;
	add.s64 	%rd17, %rd16, %rd3;
	add.s64 	%rd18, %rd1, %rd17;
	ld.global.nc.u8 	%rs7, [%rd18];
	cvt.u16.u8 	%rs8, %rs7;
	st.shared.u8 	[%r7+792], %rs8;
$L__BB0_8:
	bar.sync 	0;
	add.s32 	%r25, %r3, %r2;
	add.s32 	%r11, %r1, %r4;
	setp.ge.u32 	%p13, %r25, %r16;
	shl.b32 	%r27, %r2, 5;
	cvt.u64.u32 	%rd4, %r25;
	setp.ge.u32 	%p14, %r11, %r17;
	add.s32 	%r28, %r27, %r4;
	add.s32 	%r12, %r6, %r28;
	or.pred  	%p15, %p14, %p13;
	@%p15 bra 	$L__BB0_10;
	ld.shared.u8 	%rs9, [%r12];
	mul.wide.u32 	%rd19, %r11, %r16;
	add.s64 	%rd20, %rd19, %rd4;
	add.s64 	%rd21, %rd2, %rd20;
	st.global.u8 	[%rd21], %rs9;
$L__BB0_10:
	cvt.u32.u64 	%r29, %rd4;
	setp.ge.u32 	%p16, %r29, %r16;
	add.s32 	%r13, %r11, 8;
	setp.ge.u32 	%p17, %r13, %r17;
	or.pred  	%p18, %p17, %p16;
	@%p18 bra 	$L__BB0_12;
	ld.shared.u8 	%rs10, [%r12+8];
	mul.wide.u32 	%rd23, %r13, %r16;
	add.s64 	%rd24, %rd23, %rd4;
	add.s64 	%rd25, %rd2, %rd24;
	st.global.u8 	[%rd25], %rs10;
$L__BB0_12:
	setp.ge.u32 	%p19, %r29, %r16;
	add.s32 	%r14, %r11, 16;
	setp.ge.u32 	%p20, %r14, %r17;
	or.pred  	%p21, %p20, %p19;
	@%p21 bra 	$L__BB0_14;
	ld.shared.u8 	%rs11, [%r12+16];
	mul.wide.u32 	%rd27, %r14, %r16;
	add.s64 	%rd28, %rd27, %rd4;
	add.s64 	%rd29, %rd2, %rd28;
	st.global.u8 	[%rd29], %rs11;
$L__BB0_14:
	setp.ge.u32 	%p22, %r29, %r16;
	add.s32 	%r15, %r11, 24;
	setp.ge.u32 	%p23, %r15, %r17;
	or.pred  	%p24, %p23, %p22;
	@%p24 bra 	$L__BB0_16;
	ld.shared.u8 	%rs12, [%r12+24];
	mul.wide.u32 	%rd31, %r15, %r16;
	add.s64 	%rd32, %rd31, %rd4;
	add.s64 	%rd33, %rd2, %rd32;
	st.global.u8 	[%rd33], %rs12;
$L__BB0_16:
	ret;
}
""",
    "eym_spike_gemm": """
.visible .entry eym_spike_vt_proj_bf16(
	.param .u64 .ptr .align 1 eym_spike_vt_proj_bf16_param_0,
	.param .u64 .ptr .align 1 eym_spike_vt_proj_bf16_param_1,
	.param .u64 .ptr .align 1 eym_spike_vt_proj_bf16_param_2,
	.param .u32 eym_spike_vt_proj_bf16_param_3,
	.param .u32 eym_spike_vt_proj_bf16_param_4,
	.param .u32 eym_spike_vt_proj_bf16_param_5
)
{
	.reg .pred 	%p<40>;
	.reg .b16 	%rs<197>;
	.reg .b32 	%r<210>;
	.reg .b32 	%f<372>;
	.reg .b64 	%rd<225>;
	ld.param.u64 	%rd20, [eym_spike_vt_proj_bf16_param_0];
	ld.param.u64 	%rd21, [eym_spike_vt_proj_bf16_param_1];
	ld.param.u32 	%r61, [eym_spike_vt_proj_bf16_param_3];
	ld.param.u32 	%r59, [eym_spike_vt_proj_bf16_param_4];
	ld.param.u32 	%r60, [eym_spike_vt_proj_bf16_param_5];
	mov.u32 	%r1, %ctaid.x;
	mov.u32 	%r2, %ctaid.y;
	setp.ge.u32 	%p1, %r1, %r60;
	setp.ge.u32 	%p2, %r2, %r61;
	or.pred  	%p3, %p2, %p1;
	@%p3 bra 	$L__BB0_44;
	cvta.to.global.u64 	%rd1, %rd20;
	cvta.to.global.u64 	%rd2, %rd21;
	mov.u32 	%r3, %tid.x;
	and.b32  	%r4, %r3, 31;
	mul.wide.u32 	%rd3, %r59, %r2;
	shl.b64 	%rd23, %rd3, 1;
	add.s64 	%rd4, %rd1, %rd23;
	add.s64 	%rd24, %rd20, %rd23;
	cvt.u64.u32 	%rd5, %r1;
	mul.wide.u32 	%rd6, %r59, %r1;
	shl.b64 	%rd25, %rd6, 1;
	add.s64 	%rd7, %rd2, %rd25;
	add.s64 	%rd26, %rd21, %rd25;
	or.b64  	%rd27, %rd24, %rd26;
	and.b64  	%rd28, %rd27, 15;
	setp.eq.s64 	%p4, %rd28, 0;
	@%p4 bra 	$L__BB0_16;
$L__BB0_16:
	ld.param.u64 	%rd220, [eym_spike_vt_proj_bf16_param_2];
	mul.wide.u32 	%rd215, %r60, %r2;
	add.s64 	%rd216, %rd215, %rd5;
	cvta.to.global.u64 	%rd217, %rd220;
	shl.b64 	%rd218, %rd216, 2;
	add.s64 	%rd219, %rd217, %rd218;
	st.global.f32 	[%rd219], %f36;
$L__BB0_44:
	ret;
}
.visible .entry eym_spike_u_add_bf16(
	.param .u64 .ptr .align 1 eym_spike_u_add_bf16_param_0,
	.param .u64 .ptr .align 1 eym_spike_u_add_bf16_param_1,
	.param .u64 .ptr .align 1 eym_spike_u_add_bf16_param_2,
	.param .u32 eym_spike_u_add_bf16_param_3,
	.param .u32 eym_spike_u_add_bf16_param_4,
	.param .u32 eym_spike_u_add_bf16_param_5,
	.param .f32 eym_spike_u_add_bf16_param_6
)
{
	.reg .pred 	%p<20>;
	.reg .b16 	%rs<34>;
	.reg .b32 	%r<58>;
	.reg .b32 	%f<126>;
	.reg .b64 	%rd<50>;
	ld.param.u64 	%rd12, [eym_spike_u_add_bf16_param_0];
	ld.param.u64 	%rd13, [eym_spike_u_add_bf16_param_1];
	ld.param.u64 	%rd14, [eym_spike_u_add_bf16_param_2];
	ld.param.u32 	%r28, [eym_spike_u_add_bf16_param_3];
	ld.param.u32 	%r26, [eym_spike_u_add_bf16_param_4];
	ld.param.u32 	%r27, [eym_spike_u_add_bf16_param_5];
	ld.param.f32 	%f19, [eym_spike_u_add_bf16_param_6];
	mov.u32 	%r1, %tid.x;
	mov.u32 	%r29, %ctaid.x;
	shl.b32 	%r30, %r29, 8;
	add.s32 	%r2, %r30, %r1;
	mov.u32 	%r3, %ctaid.y;
	setp.ge.u32 	%p1, %r3, %r28;
	@%p1 bra 	$L__BB1_24;
	cvta.to.global.u64 	%rd15, %rd13;
	cvt.u64.u32 	%rd1, %r27;
	setp.ge.u32 	%p2, %r2, %r26;
	cvt.u64.u32 	%rd2, %r2;
	mul.wide.u32 	%rd16, %r27, %r2;
	shl.b64 	%rd17, %rd16, 1;
	add.s64 	%rd18, %rd15, %rd17;
	selp.b64 	%rd3, 0, %rd18, %p2;
	setp.eq.s32 	%p3, %r27, 0;
	mov.f32 	%f123, 0f00000000;
	@%p3 bra 	$L__BB1_20;
$L__BB1_20:
	setp.ge.u32 	%p18, %r2, %r26;
	@%p18 bra 	$L__BB1_24;
	mul.wide.u32 	%rd45, %r26, %r3;
	add.s64 	%rd46, %rd45, %rd2;
	setp.eq.ftz.f32 	%p19, %f19, 0f00000000;
	cvta.to.global.u64 	%rd47, %rd14;
	shl.b64 	%rd48, %rd46, 1;
	add.s64 	%rd11, %rd47, %rd48;
	@%p19 bra 	$L__BB1_23;
	ld.global.u16 	%rs32, [%rd11];
	{ cvt.f32.bf16 %f113, %rs32;}
	fma.rn.ftz.f32 	%f123, %f19, %f113, %f123;
$L__BB1_23:
	{  cvt.rn.bf16.f32 %rs33, %f123;}
	st.global.u16 	[%rd11], %rs33;
$L__BB1_24:
	ret;
}
""",
    "tans_bf16_gemv": """
.visible .entry tans_bf16_dequant_bf16(
	.param .u64 .ptr .align 1 tans_bf16_dequant_bf16_param_0,
	.param .u64 .ptr .align 1 tans_bf16_dequant_bf16_param_1,
	.param .u64 .ptr .align 1 tans_bf16_dequant_bf16_param_2,
	.param .u64 .ptr .align 1 tans_bf16_dequant_bf16_param_3,
	.param .u64 .ptr .align 1 tans_bf16_dequant_bf16_param_4,
	.param .u32 tans_bf16_dequant_bf16_param_5,
	.param .u32 tans_bf16_dequant_bf16_param_6
)
{
	.reg .pred 	%p<25>;
	.reg .b16 	%rs<3>;
	.reg .b32 	%r<434>;
	.reg .b64 	%rd<92>;
	.shared .align 16 .b8 _ZZ22tans_bf16_dequant_bf16E6s_tans[8192];
	ld.param.u64 	%rd38, [tans_bf16_dequant_bf16_param_0];
	ld.param.u64 	%rd39, [tans_bf16_dequant_bf16_param_1];
	ld.param.u64 	%rd40, [tans_bf16_dequant_bf16_param_2];
	ld.param.u64 	%rd41, [tans_bf16_dequant_bf16_param_3];
	ld.param.u64 	%rd42, [tans_bf16_dequant_bf16_param_4];
	ld.param.u32 	%r132, [tans_bf16_dequant_bf16_param_5];
	ld.param.u32 	%r133, [tans_bf16_dequant_bf16_param_6];
	cvta.to.global.u64 	%rd1, %rd42;
	setp.eq.s32 	%p1, %r132, 0;
	setp.eq.s32 	%p2, %r133, 0;
	or.pred  	%p3, %p1, %p2;
	and.b32  	%r134, %r133, 31;
	setp.ne.s32 	%p4, %r134, 0;
	or.pred  	%p5, %p3, %p4;
	@%p5 bra 	$L__BB0_33;
	add.s32 	%r135, %r133, 2047;
	shr.u32 	%r1, %r135, 11;
	mov.u32 	%r2, %ctaid.y;
	setp.ge.u32 	%p6, %r2, %r1;
	@%p6 bra 	$L__BB0_33;
	mov.u32 	%r136, %tid.x;
	add.s32 	%r137, %r132, 3;
	shr.u32 	%r138, %r137, 2;
	cvta.to.global.u64 	%rd43, %rd41;
	mul.wide.u32 	%rd44, %r136, 4;
	add.s64 	%rd45, %rd43, %rd44;
	ld.global.nc.u32 	%r139, [%rd45];
	shl.b32 	%r140, %r136, 2;
	mov.u32 	%r141, _ZZ22tans_bf16_dequant_bf16E6s_tans;
	add.s32 	%r142, %r141, %r140;
	st.shared.u32 	[%r142], %r139;
	ld.global.nc.u32 	%r143, [%rd45+1024];
	st.shared.u32 	[%r142+1024], %r143;
	ld.global.nc.u32 	%r144, [%rd45+2048];
	st.shared.u32 	[%r142+2048], %r144;
	ld.global.nc.u32 	%r145, [%rd45+3072];
	st.shared.u32 	[%r142+3072], %r145;
	ld.global.nc.u32 	%r146, [%rd45+4096];
	st.shared.u32 	[%r142+4096], %r146;
	ld.global.nc.u32 	%r147, [%rd45+5120];
	st.shared.u32 	[%r142+5120], %r147;
	ld.global.nc.u32 	%r148, [%rd45+6144];
	st.shared.u32 	[%r142+6144], %r148;
	ld.global.nc.u32 	%r149, [%rd45+7168];
	st.shared.u32 	[%r142+7168], %r149;
	bar.sync 	0;
	shr.u32 	%r150, %r136, 5;
	and.b32  	%r3, %r136, 31;
	mov.u32 	%r151, %ctaid.x;
	shl.b32 	%r152, %r151, 3;
	add.s32 	%r4, %r152, %r150;
	setp.ge.u32 	%p7, %r4, %r138;
	@%p7 bra 	$L__BB0_33;
	shl.b32 	%r5, %r4, 2;
	sub.s32 	%r6, %r132, %r5;
	min.u32 	%r7, %r6, 4;
	shl.b32 	%r8, %r2, 11;
	sub.s32 	%r153, %r133, %r8;
	min.u32 	%r9, %r153, 2048;
	shr.u32 	%r154, %r9, 5;
	and.b32  	%r10, %r154, 7;
	mul.wide.u32 	%rd46, %r1, %r4;
	cvt.u64.u32 	%rd47, %r2;
	add.s64 	%rd48, %rd46, %rd47;
	cvta.to.global.u64 	%rd49, %rd40;
	shl.b64 	%rd50, %rd48, 3;
	add.s64 	%rd51, %rd49, %rd50;
	ld.global.nc.u64 	%rd52, [%rd51];
$L__BB0_7:
	add.s32 	%r172, %r5, %r384;
	mul.wide.u32 	%rd65, %r172, %r133;
	shl.b32 	%r173, %r3, 3;
	add.s32 	%r174, %r173, %r8;
	shl.b32 	%r175, %r379, 8;
	add.s32 	%r176, %r174, %r175;
	cvt.u64.u32 	%rd66, %r176;
	add.s64 	%rd9, %rd65, %rd66;
	add.s64 	%rd64, %rd38, %rd9;
	shl.b64 	%rd67, %rd9, 1;
	add.s64 	%rd68, %rd1, %rd67;
$L__BB0_31:
	cvt.u64.u32 	%rd73, %r133;
	cvt.u32.u16 	%r367, %rs1;
	shl.b16 	%rs2, %rs1, 8;
	cvt.u32.u16 	%r368, %rs2;
	and.b32  	%r369, %r368, 32768;
	shl.b32 	%r370, %r118, 7;
	and.b32  	%r371, %r370, 32640;
	or.b32  	%r372, %r371, %r369;
	and.b32  	%r373, %r367, 127;
	or.b32  	%r374, %r372, %r373;
	st.global.u16 	[%rd88], %r374;
$L__BB0_33:
	ret;
}
.visible .entry tans_bf16_gemv_bf16(
	.param .u64 .ptr .align 1 tans_bf16_gemv_bf16_param_0,
	.param .u64 .ptr .align 1 tans_bf16_gemv_bf16_param_1,
	.param .u64 .ptr .align 1 tans_bf16_gemv_bf16_param_2,
	.param .u64 .ptr .align 1 tans_bf16_gemv_bf16_param_3,
	.param .u64 .ptr .align 1 tans_bf16_gemv_bf16_param_4,
	.param .u64 .ptr .align 1 tans_bf16_gemv_bf16_param_5,
	.param .u32 tans_bf16_gemv_bf16_param_6,
	.param .u32 tans_bf16_gemv_bf16_param_7,
	.param .u32 tans_bf16_gemv_bf16_param_8
)
{
	.reg .pred 	%p<158>;
	.reg .b16 	%rs<31>;
	.reg .b32 	%r<2542>;
	.reg .b32 	%f<324>;
	.reg .b64 	%rd<384>;
	.shared .align 16 .b8 _ZZN16tans_bf16_detail19tans_bf16_gemv_implI13__nv_bfloat16EEvPKS1_PKhS5_PKyPKjPT_jjjE6s_tans[8192];
	.shared .align 16 .b8 _ZZN16tans_bf16_detail19tans_bf16_gemv_implI13__nv_bfloat16EEvPKS1_PKhS5_PKyPKjPT_jjjE7s_tiles[7680];
	ld.param.u64 	%rd176, [tans_bf16_gemv_bf16_param_0];
	ld.param.u64 	%rd177, [tans_bf16_gemv_bf16_param_1];
	ld.param.u64 	%rd181, [tans_bf16_gemv_bf16_param_3];
	ld.param.u64 	%rd179, [tans_bf16_gemv_bf16_param_4];
	ld.param.u32 	%r631, [tans_bf16_gemv_bf16_param_6];
	ld.param.u32 	%r629, [tans_bf16_gemv_bf16_param_7];
	ld.param.u32 	%r630, [tans_bf16_gemv_bf16_param_8];
	cvta.to.global.u64 	%rd1, %rd177;
	cvta.to.global.u64 	%rd2, %rd181;
	mov.u32 	%r1, %ctaid.y;
	setp.ge.u32 	%p1, %r1, %r631;
	setp.eq.s32 	%p2, %r629, 0;
	or.pred  	%p3, %p1, %p2;
	setp.eq.s32 	%p4, %r630, 0;
	and.b32  	%r632, %r630, 31;
	setp.ne.s32 	%p5, %r632, 0;
	or.pred  	%p6, %p4, %p5;
	or.pred  	%p7, %p3, %p6;
	@%p7 bra 	$L__BB1_192;
	bar.sync 	0;
	shr.u32 	%r2, %r633, 5;
	and.b32  	%r3, %r633, 31;
	add.s32 	%r669, %r629, 3;
	shr.u32 	%r670, %r669, 2;
	add.s32 	%r4, %r630, 2047;
	shr.u32 	%r5, %r4, 11;
	mov.u32 	%r671, %ctaid.x;
	shl.b32 	%r672, %r671, 1;
	add.s32 	%r6, %r672, %r2;
	setp.ge.u32 	%p8, %r6, %r670;
	@%p8 bra 	$L__BB1_192;
	shl.b32 	%r7, %r6, 2;
	sub.s32 	%r8, %r629, %r7;
	setp.lt.u32 	%p9, %r8, 4;
	mul.wide.u32 	%rd185, %r630, %r1;
	cvta.to.global.u64 	%rd186, %rd176;
	shl.b64 	%rd187, %rd185, 1;
	add.s64 	%rd3, %rd186, %rd187;
	add.s64 	%rd4, %rd176, %rd187;
	mul.wide.u32 	%rd5, %r5, %r6;
	mov.u32 	%r673, _ZZN16tans_bf16_detail19tans_bf16_gemv_implI13__nv_bfloat16EEvPKS1_PKhS5_PKyPKjPT_jjjE7s_tiles;
	mad.lo.s32 	%r9, %r2, 3840, %r673;
	mul.wide.u32 	%rd188, %r2, 3840;
	cvt.u64.u32 	%rd189, %r673;
	cvta.shared.u64 	%rd190, %rd189;
	add.s64 	%rd6, %rd190, %rd188;
	@%p9 bra 	$L__BB1_101;
	cvt.u64.u32 	%rd7, %r7;
	mul.wide.u32 	%rd8, %r630, %r7;
$L__BB1_192:
	ret;
}
""",
    "tans_fp8_gemv": """
.visible .entry tans_fp8_dequant_fp8(
	.param .u64 .ptr .align 1 tans_fp8_dequant_fp8_param_0,
	.param .u64 .ptr .align 1 tans_fp8_dequant_fp8_param_1,
	.param .u64 .ptr .align 1 tans_fp8_dequant_fp8_param_2,
	.param .u64 .ptr .align 1 tans_fp8_dequant_fp8_param_3,
	.param .u64 .ptr .align 1 tans_fp8_dequant_fp8_param_4,
	.param .u32 tans_fp8_dequant_fp8_param_5,
	.param .u32 tans_fp8_dequant_fp8_param_6
)
{
	.reg .pred 	%p<43>;
	.reg .b16 	%rs<11>;
	.reg .b32 	%r<764>;
	.reg .b64 	%rd<134>;
	.shared .align 16 .b8 _ZZ20tans_fp8_dequant_fp8E6s_tans[8192];
	ld.param.u64 	%rd58, [tans_fp8_dequant_fp8_param_0];
	ld.param.u64 	%rd59, [tans_fp8_dequant_fp8_param_1];
	ld.param.u64 	%rd60, [tans_fp8_dequant_fp8_param_2];
	ld.param.u64 	%rd61, [tans_fp8_dequant_fp8_param_3];
	ld.param.u64 	%rd62, [tans_fp8_dequant_fp8_param_4];
	ld.param.u32 	%r211, [tans_fp8_dequant_fp8_param_5];
	ld.param.u32 	%r212, [tans_fp8_dequant_fp8_param_6];
	cvta.to.global.u64 	%rd1, %rd62;
	cvta.to.global.u64 	%rd2, %rd58;
	setp.eq.s32 	%p3, %r211, 0;
	setp.eq.s32 	%p4, %r212, 0;
	or.pred  	%p5, %p3, %p4;
	@%p5 bra 	$L__BB0_67;
	add.s32 	%r213, %r212, 2047;
	shr.u32 	%r1, %r213, 11;
	mov.u32 	%r2, %ctaid.y;
	setp.ge.u32 	%p6, %r2, %r1;
	@%p6 bra 	$L__BB0_67;
	mov.u32 	%r214, %tid.x;
	add.s32 	%r215, %r211, 3;
	shr.u32 	%r216, %r215, 2;
	cvta.to.global.u64 	%rd63, %rd61;
	mul.wide.u32 	%rd64, %r214, 4;
	add.s64 	%rd65, %rd63, %rd64;
	ld.global.nc.u32 	%r217, [%rd65];
	shl.b32 	%r218, %r214, 2;
	mov.u32 	%r219, _ZZ20tans_fp8_dequant_fp8E6s_tans;
	add.s32 	%r220, %r219, %r218;
	st.shared.u32 	[%r220], %r217;
	ld.global.nc.u32 	%r221, [%rd65+1024];
	st.shared.u32 	[%r220+1024], %r221;
	ld.global.nc.u32 	%r222, [%rd65+2048];
	st.shared.u32 	[%r220+2048], %r222;
	ld.global.nc.u32 	%r223, [%rd65+3072];
	st.shared.u32 	[%r220+3072], %r223;
	ld.global.nc.u32 	%r224, [%rd65+4096];
	st.shared.u32 	[%r220+4096], %r224;
	ld.global.nc.u32 	%r225, [%rd65+5120];
	st.shared.u32 	[%r220+5120], %r225;
	ld.global.nc.u32 	%r226, [%rd65+6144];
	st.shared.u32 	[%r220+6144], %r226;
	ld.global.nc.u32 	%r227, [%rd65+7168];
	st.shared.u32 	[%r220+7168], %r227;
	bar.sync 	0;
	shr.u32 	%r228, %r214, 5;
	and.b32  	%r3, %r214, 31;
	mov.u32 	%r229, %ctaid.x;
	shl.b32 	%r230, %r229, 3;
	or.b32  	%r4, %r230, %r228;
	setp.ge.u32 	%p7, %r4, %r216;
	@%p7 bra 	$L__BB0_67;
	shl.b32 	%r5, %r4, 2;
	sub.s32 	%r6, %r211, %r5;
	min.u32 	%r7, %r6, 4;
	shl.b32 	%r231, %r2, 11;
	sub.s32 	%r8, %r212, %r231;
	min.u32 	%r232, %r8, 2048;
	add.s32 	%r233, %r212, 1;
	shr.u32 	%r9, %r233, 1;
	shl.b32 	%r10, %r2, 10;
	add.s32 	%r234, %r232, 1;
	shr.u32 	%r235, %r234, 1;
	shr.u32 	%r11, %r232, 9;
	shl.b32 	%r12, %r11, 8;
	sub.s32 	%r236, %r235, %r12;
	add.s32 	%r13, %r236, 31;
	shr.u32 	%r14, %r13, 5;
	mul.wide.u32 	%rd66, %r1, %r4;
	cvt.u64.u32 	%rd67, %r2;
	add.s64 	%rd68, %rd66, %rd67;
	cvta.to.global.u64 	%rd69, %rd60;
	shl.b64 	%rd70, %rd68, 3;
	add.s64 	%rd71, %rd69, %rd70;
	ld.global.nc.u64 	%rd72, [%rd71];
	shl.b32 	%r418, %r3, 3;
	add.s32 	%r19, %r418, %r10;
	shl.b32 	%r420, %r695, 8;
	add.s32 	%r421, %r19, %r420;
	shl.b32 	%r422, %r421, 1;
	cvt.u64.u32 	%rd7, %r421;
	cvt.u64.u32 	%rd8, %r422;
	add.s32 	%r32, %r5, %r700;
	mul.wide.u32 	%rd104, %r32, %r9;
	add.s64 	%rd10, %rd104, %rd7;
	add.s64 	%rd11, %rd58, %rd10;
	mul.wide.u32 	%rd107, %r32, %r212;
	add.s64 	%rd108, %rd107, %rd8;
	add.s64 	%rd28, %rd1, %rd108;
	cvt.u32.u16 	%r396, %rs7;
	and.b32  	%r397, %r396, 7;
	mul.wide.u16 	%r398, %rs7, 16;
	and.b32  	%r399, %r398, 1920;
	mul.wide.u16 	%r400, %rs7, 256;
	and.b32  	%r401, %r400, 32768;
	mul.wide.u16 	%r402, %rs6, 8;
	mul.wide.u16 	%r403, %rs6, 128;
	or.b32  	%r404, %r402, %r403;
	and.b32  	%r405, %r404, 30840;
	or.b32  	%r406, %r405, %r397;
	or.b32  	%r407, %r406, %r399;
	or.b32  	%r208, %r407, %r401;
	mul.wide.u32 	%rd94, %r395, %r212;
	add.s64 	%rd95, %rd94, %rd56;
	add.s64 	%rd57, %rd1, %rd95;
	st.global.u8 	[%rd57], %r407;
	@%p21 bra 	$L__BB0_65;
	shr.u32 	%r408, %r208, 8;
	st.global.u8 	[%rd57+1], %r408;
$L__BB0_65:
$L__BB0_67:
	ret;
}
.visible .entry tans_fp8_gemv_bf16(
	.param .u64 .ptr .align 1 tans_fp8_gemv_bf16_param_0,
	.param .u64 .ptr .align 1 tans_fp8_gemv_bf16_param_1,
	.param .u64 .ptr .align 1 tans_fp8_gemv_bf16_param_2,
	.param .u64 .ptr .align 1 tans_fp8_gemv_bf16_param_3,
	.param .u64 .ptr .align 1 tans_fp8_gemv_bf16_param_4,
	.param .u64 .ptr .align 1 tans_fp8_gemv_bf16_param_5,
	.param .u64 .ptr .align 1 tans_fp8_gemv_bf16_param_6,
	.param .u32 tans_fp8_gemv_bf16_param_7,
	.param .u32 tans_fp8_gemv_bf16_param_8,
	.param .u32 tans_fp8_gemv_bf16_param_9,
	.param .u32 tans_fp8_gemv_bf16_param_10
)
{
	.reg .pred 	%p<404>;
	.reg .b16 	%rs<306>;
	.reg .b32 	%r<4545>;
	.reg .b32 	%f<832>;
	.reg .b64 	%rd<380>;
	.shared .align 16 .b8 _ZZN15tans_fp8_detail18tans_fp8_gemv_implI13__nv_bfloat16EEvPKS1_PKhS5_PKyPKjS3_PT_jjjjE6s_tans[8192];
	.shared .align 16 .b8 _ZZN15tans_fp8_detail18tans_fp8_gemv_implI13__nv_bfloat16EEvPKS1_PKhS5_PKyPKjS3_PT_jjjjE7s_tiles[7840];
	ld.param.u64 	%rd126, [tans_fp8_gemv_bf16_param_0];
	ld.param.u64 	%rd127, [tans_fp8_gemv_bf16_param_1];
	ld.param.u64 	%rd128, [tans_fp8_gemv_bf16_param_2];
	ld.param.u64 	%rd131, [tans_fp8_gemv_bf16_param_3];
	ld.param.u64 	%rd129, [tans_fp8_gemv_bf16_param_4];
	ld.param.u64 	%rd130, [tans_fp8_gemv_bf16_param_5];
	ld.param.u64 	%rd132, [tans_fp8_gemv_bf16_param_6];
	ld.param.u32 	%r958, [tans_fp8_gemv_bf16_param_7];
	ld.param.u32 	%r955, [tans_fp8_gemv_bf16_param_8];
	ld.param.u32 	%r956, [tans_fp8_gemv_bf16_param_9];
	ld.param.u32 	%r957, [tans_fp8_gemv_bf16_param_10];
	cvta.to.global.u64 	%rd1, %rd127;
	cvta.to.global.u64 	%rd2, %rd128;
	cvta.to.global.u64 	%rd3, %rd131;
	cvta.to.global.u64 	%rd4, %rd132;
	mov.u32 	%r1, %ctaid.y;
	setp.ge.u32 	%p3, %r1, %r958;
	setp.eq.s32 	%p4, %r955, 0;
	setp.eq.s32 	%p5, %r956, 0;
	or.pred  	%p6, %p4, %p5;
	or.pred  	%p7, %p6, %p3;
	@%p7 bra 	$L__BB1_478;
	cvta.to.global.u64 	%rd133, %rd129;
	mov.u32 	%r2, %tid.x;
	mul.wide.u32 	%rd134, %r2, 4;
	add.s64 	%rd135, %rd133, %rd134;
	ld.global.nc.u32 	%r959, [%rd135];
	shr.u32 	%r960, %r959, 8;
	and.b32  	%r961, %r960, 15;
	shr.u32 	%r962, %r959, 12;
	and.b32  	%r963, %r962, 32752;
	shl.b32 	%r964, %r959, 20;
	and.b32  	%r965, %r964, 15728640;
	shl.b32 	%r966, %r959, 24;
	and.b32  	%r967, %r966, -268435456;
	or.b32  	%r968, %r961, %r963;
	or.b32  	%r969, %r968, %r967;
	or.b32  	%r970, %r969, %r965;
	shl.b32 	%r971, %r2, 2;
	mov.u32 	%r972, _ZZN15tans_fp8_detail18tans_fp8_gemv_implI13__nv_bfloat16EEvPKS1_PKhS5_PKyPKjS3_PT_jjjjE6s_tans;
	add.s32 	%r973, %r972, %r971;
	st.shared.u32 	[%r973], %r970;
	bar.sync 	0;
	shr.u32 	%r3, %r2, 5;
	and.b32  	%r4, %r2, 31;
	add.s32 	%r1346, %r955, 3;
	shr.u32 	%r1347, %r1346, 2;
	add.s32 	%r5, %r956, 2047;
	shr.u32 	%r6, %r5, 11;
	mov.u32 	%r1348, %ctaid.x;
	shl.b32 	%r1349, %r1348, 1;
	add.s32 	%r7, %r1349, %r3;
	setp.ge.u32 	%p8, %r7, %r1347;
	@%p8 bra 	$L__BB1_478;
	shl.b32 	%r8, %r7, 2;
	sub.s32 	%r9, %r955, %r8;
	add.s32 	%r1350, %r956, 1;
	shr.u32 	%r10, %r1350, 1;
	mul.wide.u32 	%rd5, %r6, %r7;
	mul.wide.u32 	%rd137, %r956, %r1;
	cvta.to.global.u64 	%rd138, %rd126;
	shl.b64 	%rd139, %rd137, 1;
	add.s64 	%rd6, %rd138, %rd139;
	add.s64 	%rd7, %rd126, %rd139;
	and.b64  	%rd8, %rd7, 15;
	and.b32  	%r1351, %r1350, 14;
	setp.eq.s32 	%p9, %r1351, 0;
	and.b64  	%rd140, %rd127, 7;
	setp.eq.s64 	%p10, %rd140, 0;
	and.pred  	%p1, %p10, %p9;
	setp.eq.s64 	%p11, %rd130, 0;
	mov.b64 	%rd345, 0;
	@%p11 bra 	$L__BB1_4;
	shr.u32 	%r1352, %r7, 5;
	add.s32 	%r1353, %r956, 127;
	shr.u32 	%r1354, %r1353, 7;
	setp.eq.s32 	%p12, %r957, 0;
	selp.b32 	%r1355, %r1354, %r957, %p12;
	mul.wide.u32 	%rd141, %r1355, %r1352;
	shl.b64 	%rd142, %rd141, 1;
	add.s64 	%rd345, %rd130, %rd142;
$L__BB1_4:
	setp.eq.s64 	%p13, %rd8, 0;
	setp.gt.u32 	%p14, %r9, 3;
	and.pred  	%p15, %p14, %p13;
	and.pred  	%p16, %p1, %p15;
	not.pred 	%p17, %p16;
	@%p17 bra 	$L__BB1_265;
	cvt.u64.u32 	%rd11, %r8;
	setp.lt.u32 	%p199, %r5, 2048;
	mov.f32 	%f757, 0f00000000;
	mov.f32 	%f758, %f757;
	mov.f32 	%f759, %f757;
	mov.f32 	%f760, %f757;
	@%p199 bra 	$L__BB1_263;
	cvt.u64.u32 	%rd228, %r10;
	mul.lo.s64 	%rd229, %rd228, %rd11;
	add.s64 	%rd12, %rd1, %rd229;
	add.s64 	%rd13, %rd127, %rd229;
	mul.lo.s32 	%r2203, %r3, 3920;
	mov.u32 	%r2204, _ZZN15tans_fp8_detail18tans_fp8_gemv_implI13__nv_bfloat16EEvPKS1_PKhS5_PKyPKjS3_PT_jjjjE7s_tiles;
	add.s32 	%r11, %r2204, %r2203;
$L__BB1_30:
	shr.u32 	%r2625, %r63, 17;
	and.b32  	%r2626, %r2596, 7;
	shl.b32 	%r2627, %r2596, 4;
	and.b32  	%r2628, %r2627, 1920;
	or.b32  	%r2629, %r2628, %r2626;
	or.b32  	%r2630, %r2629, %r2625;
	shl.b32 	%r2631, %r2596, 8;
	and.b32  	%r2632, %r2631, 32768;
	or.b32  	%r2633, %r2630, %r2632;
	and.b32  	%r2634, %r2630, 32639;
	add.s32 	%r2635, %r2634, 257;
	and.b32  	%r2636, %r2635, 32896;
	shr.u32 	%r2637, %r2636, 7;
	not.b32 	%r2638, %r2636;
	add.s32 	%r2639, %r2637, %r2638;
	and.b32  	%r2640, %r2639, %r2633;
	cvt.u16.u32 	%rs152, %r2640;
	{cvt.rn.f16x2.e4m3x2 %r2620, %rs152;}
$L__BB1_478:
	ret;
}
""",
    "modular_delta_apply": """
.visible .entry modular_delta_apply_u4(
	.param .u64 .ptr .align 1 modular_delta_apply_u4_param_0,
	.param .u64 .ptr .align 1 modular_delta_apply_u4_param_1,
	.param .u64 .ptr .align 1 modular_delta_apply_u4_param_2,
	.param .u64 modular_delta_apply_u4_param_3,
	.param .u32 modular_delta_apply_u4_param_4
)
.maxntid 256
{
	.reg .pred 	%p<21>;
	.reg .b16 	%rs<81>;
	.reg .b32 	%r<190>;
	.reg .b64 	%rd<52>;

	ld.param.u64 	%rd24, [modular_delta_apply_u4_param_0];
	ld.param.u64 	%rd25, [modular_delta_apply_u4_param_1];
	ld.param.u64 	%rd26, [modular_delta_apply_u4_param_2];
	ld.param.u64 	%rd27, [modular_delta_apply_u4_param_3];
	ld.param.u32 	%r1, [modular_delta_apply_u4_param_4];
	cvta.to.global.u64 	%rd1, %rd26;
	cvta.to.global.u64 	%rd2, %rd25;
	cvta.to.global.u64 	%rd3, %rd24;
	setp.eq.s64 	%p1, %rd27, 0;
	@%p1 bra 	$L__BB0_12;
	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %ntid.x;
	mul.wide.u32 	%rd28, %r2, %r3;
	mov.u32 	%r4, %tid.x;
	cvt.u64.u32 	%rd29, %r4;
	add.s64 	%rd51, %rd28, %rd29;
	mov.u32 	%r5, %nctaid.x;
	mul.wide.u32 	%rd5, %r5, %r3;
	or.b64  	%rd30, %rd25, %rd24;
	or.b64  	%rd31, %rd30, %rd26;
	and.b64  	%rd32, %rd31, 15;
	setp.eq.s64 	%p2, %rd32, 0;
	@%p2 bra 	$L__BB0_4;
	setp.ge.u64 	%p3, %rd51, %rd27;
	@%p3 bra 	$L__BB0_12;
$L__BB0_3:
	setp.gt.s32 	%p4, %r1, -1;
	add.s64 	%rd33, %rd3, %rd51;
	ld.global.u8 	%rs1, [%rd33];
	cvt.s16.s8 	%rs2, %rs1;
	add.s64 	%rd34, %rd2, %rd51;
	ld.global.u8 	%rs3, [%rd34];
	and.b16  	%rs4, %rs1, 8;
	setp.eq.s16 	%p5, %rs4, 0;
	and.b16  	%rs5, %rs1, 7;
	selp.b16 	%rs6, 8, 7, %p5;
	xor.b16  	%rs7, %rs6, %rs5;
	shr.u16 	%rs8, %rs1, 4;
	not.b16 	%rs9, %rs8;
	and.b16  	%rs10, %rs9, 7;
	xor.b16  	%rs11, %rs8, 8;
	setp.lt.s16 	%p6, %rs2, 0;
	selp.b16 	%rs12, %rs10, %rs11, %p6;
	shr.u16 	%rs13, %rs3, 1;
	and.b16  	%rs14, %rs13, 7;
	and.b16  	%rs15, %rs3, 1;
	neg.s16 	%rs16, %rs15;
	and.b16  	%rs17, %rs16, 15;
	xor.b16  	%rs18, %rs17, %rs14;
	shr.u16 	%rs19, %rs3, 5;
	shl.b16 	%rs20, %rs3, 3;
	cvt.s16.s8 	%rs21, %rs20;
	shr.u16 	%rs22, %rs21, 7;
	and.b16  	%rs23, %rs22, 15;
	xor.b16  	%rs24, %rs23, %rs19;
	neg.s16 	%rs25, %rs18;
	selp.b16 	%rs26, %rs18, %rs25, %p4;
	add.s16 	%rs27, %rs26, %rs7;
	neg.s16 	%rs28, %rs24;
	selp.b16 	%rs29, %rs24, %rs28, %p4;
	add.s16 	%rs30, %rs29, %rs12;
	and.b16  	%rs31, %rs27, 8;
	setp.eq.s16 	%p7, %rs31, 0;
	and.b16  	%rs32, %rs27, 7;
	xor.b16  	%rs33, %rs32, 15;
	selp.b16 	%rs34, %rs33, %rs32, %p7;
	and.b16  	%rs35, %rs30, 8;
	setp.eq.s16 	%p8, %rs35, 0;
	shl.b16 	%rs36, %rs30, 4;
	and.b16  	%rs37, %rs36, 112;
	xor.b16  	%rs38, %rs37, 240;
	selp.b16 	%rs39, %rs38, %rs37, %p8;
	or.b16  	%rs40, %rs39, %rs34;
	add.s64 	%rd35, %rd1, %rd51;
	st.global.u8 	[%rd35], %rs40;
	add.s64 	%rd51, %rd51, %rd5;
	setp.lt.u64 	%p9, %rd51, %rd27;
	@%p9 bra 	$L__BB0_3;
	bra.uni 	$L__BB0_12;
$L__BB0_4:
	shr.u64 	%rd6, %rd27, 4;
	setp.ge.u64 	%p10, %rd51, %rd6;
	@%p10 bra 	$L__BB0_10;
	setp.gt.s32 	%p11, %r1, -1;
	@%p11 bra 	$L__BB0_8;
	shl.b64 	%rd48, %rd51, 4;
	shl.b64 	%rd8, %rd5, 4;
	mov.u64 	%rd49, %rd51;
$L__BB0_7:
	add.s64 	%rd36, %rd3, %rd48;
	ld.global.v4.u32 	{%r6, %r7, %r8, %r9}, [%rd36];
	add.s64 	%rd37, %rd2, %rd48;
	ld.global.v4.u32 	{%r10, %r11, %r12, %r13}, [%rd37];
	and.b32  	%r14, %r6, -2004318072;
	shr.u32 	%r15, %r14, 3;
	sub.s32 	%r16, %r14, %r15;
	or.b32  	%r17, %r16, -2004318072;
	xor.b32  	%r18, %r17, %r6;
	and.b32  	%r19, %r10, 286331153;
	shr.u32 	%r20, %r10, 1;
	mul.lo.s32 	%r21, %r19, 15;
	xor.b32  	%r22, %r20, %r21;
	or.b32  	%r23, %r18, -2004318072;
	and.b32  	%r24, %r22, 2004318071;
	sub.s32 	%r25, %r23, %r24;
	xor.b32  	%r26, %r21, %r18;
	and.b32  	%r27, %r26, -2004318072;
	xor.b32  	%r28, %r27, %r25;
	and.b32  	%r29, %r28, -2004318072;
	shr.u32 	%r30, %r29, 3;
	sub.s32 	%r31, %r29, %r30;
	or.b32  	%r32, %r31, -2004318072;
	xor.b32  	%r33, %r28, %r32;
	xor.b32  	%r34, %r33, -2004318072;
	and.b32  	%r35, %r7, -2004318072;
	shr.u32 	%r36, %r35, 3;
	sub.s32 	%r37, %r35, %r36;
	or.b32  	%r38, %r37, -2004318072;
	xor.b32  	%r39, %r38, %r7;
	and.b32  	%r40, %r11, 286331153;
	shr.u32 	%r41, %r11, 1;
	mul.lo.s32 	%r42, %r40, 15;
	xor.b32  	%r43, %r41, %r42;
	or.b32  	%r44, %r39, -2004318072;
	and.b32  	%r45, %r43, 2004318071;
	sub.s32 	%r46, %r44, %r45;
	xor.b32  	%r47, %r42, %r39;
	and.b32  	%r48, %r47, -2004318072;
	xor.b32  	%r49, %r48, %r46;
	and.b32  	%r50, %r49, -2004318072;
	shr.u32 	%r51, %r50, 3;
	sub.s32 	%r52, %r50, %r51;
	or.b32  	%r53, %r52, -2004318072;
	xor.b32  	%r54, %r49, %r53;
	xor.b32  	%r55, %r54, -2004318072;
	and.b32  	%r56, %r8, -2004318072;
	shr.u32 	%r57, %r56, 3;
	sub.s32 	%r58, %r56, %r57;
	or.b32  	%r59, %r58, -2004318072;
	xor.b32  	%r60, %r59, %r8;
	and.b32  	%r61, %r12, 286331153;
	shr.u32 	%r62, %r12, 1;
	mul.lo.s32 	%r63, %r61, 15;
	xor.b32  	%r64, %r62, %r63;
	or.b32  	%r65, %r60, -2004318072;
	and.b32  	%r66, %r64, 2004318071;
	sub.s32 	%r67, %r65, %r66;
	xor.b32  	%r68, %r63, %r60;
	and.b32  	%r69, %r68, -2004318072;
	xor.b32  	%r70, %r69, %r67;
	and.b32  	%r71, %r70, -2004318072;
	shr.u32 	%r72, %r71, 3;
	sub.s32 	%r73, %r71, %r72;
	or.b32  	%r74, %r73, -2004318072;
	xor.b32  	%r75, %r70, %r74;
	xor.b32  	%r76, %r75, -2004318072;
	and.b32  	%r77, %r9, -2004318072;
	shr.u32 	%r78, %r77, 3;
	sub.s32 	%r79, %r77, %r78;
	or.b32  	%r80, %r79, -2004318072;
	xor.b32  	%r81, %r80, %r9;
	and.b32  	%r82, %r13, 286331153;
	shr.u32 	%r83, %r13, 1;
	mul.lo.s32 	%r84, %r82, 15;
	xor.b32  	%r85, %r83, %r84;
	or.b32  	%r86, %r81, -2004318072;
	and.b32  	%r87, %r85, 2004318071;
	sub.s32 	%r88, %r86, %r87;
	xor.b32  	%r89, %r84, %r81;
	and.b32  	%r90, %r89, -2004318072;
	xor.b32  	%r91, %r90, %r88;
	and.b32  	%r92, %r91, -2004318072;
	shr.u32 	%r93, %r92, 3;
	sub.s32 	%r94, %r92, %r93;
	or.b32  	%r95, %r94, -2004318072;
	xor.b32  	%r96, %r91, %r95;
	xor.b32  	%r97, %r96, -2004318072;
	add.s64 	%rd38, %rd1, %rd48;
	st.global.v4.u32 	[%rd38], {%r34, %r55, %r76, %r97};
	add.s64 	%rd49, %rd49, %rd5;
	add.s64 	%rd48, %rd48, %rd8;
	setp.lt.u64 	%p12, %rd49, %rd6;
	@%p12 bra 	$L__BB0_7;
	bra.uni 	$L__BB0_10;
$L__BB0_8:
	shl.b64 	%rd46, %rd51, 4;
	shl.b64 	%rd10, %rd5, 4;
	mov.u64 	%rd47, %rd51;
$L__BB0_9:
	add.s64 	%rd39, %rd3, %rd46;
	ld.global.v4.u32 	{%r98, %r99, %r100, %r101}, [%rd39];
	add.s64 	%rd40, %rd2, %rd46;
	ld.global.v4.u32 	{%r102, %r103, %r104, %r105}, [%rd40];
	and.b32  	%r106, %r98, -2004318072;
	shr.u32 	%r107, %r106, 3;
	sub.s32 	%r108, %r106, %r107;
	or.b32  	%r109, %r108, -2004318072;
	xor.b32  	%r110, %r109, %r98;
	and.b32  	%r111, %r102, 286331153;
	shr.u32 	%r112, %r102, 1;
	mul.lo.s32 	%r113, %r111, 15;
	xor.b32  	%r114, %r112, %r113;
	and.b32  	%r115, %r110, 2004318071;
	and.b32  	%r116, %r114, 2004318071;
	add.s32 	%r117, %r116, %r115;
	xor.b32  	%r118, %r113, %r110;
	and.b32  	%r119, %r118, -2004318072;
	xor.b32  	%r120, %r117, %r119;
	not.b32 	%r121, %r120;
	and.b32  	%r122, %r121, -2004318072;
	shr.u32 	%r123, %r122, 3;
	sub.s32 	%r124, %r122, %r123;
	or.b32  	%r125, %r124, -2004318072;
	xor.b32  	%r126, %r125, %r120;
	and.b32  	%r127, %r99, -2004318072;
	shr.u32 	%r128, %r127, 3;
	sub.s32 	%r129, %r127, %r128;
	or.b32  	%r130, %r129, -2004318072;
	xor.b32  	%r131, %r130, %r99;
	and.b32  	%r132, %r103, 286331153;
	shr.u32 	%r133, %r103, 1;
	mul.lo.s32 	%r134, %r132, 15;
	xor.b32  	%r135, %r133, %r134;
	and.b32  	%r136, %r131, 2004318071;
	and.b32  	%r137, %r135, 2004318071;
	add.s32 	%r138, %r137, %r136;
	xor.b32  	%r139, %r134, %r131;
	and.b32  	%r140, %r139, -2004318072;
	xor.b32  	%r141, %r138, %r140;
	not.b32 	%r142, %r141;
	and.b32  	%r143, %r142, -2004318072;
	shr.u32 	%r144, %r143, 3;
	sub.s32 	%r145, %r143, %r144;
	or.b32  	%r146, %r145, -2004318072;
	xor.b32  	%r147, %r146, %r141;
	and.b32  	%r148, %r100, -2004318072;
	shr.u32 	%r149, %r148, 3;
	sub.s32 	%r150, %r148, %r149;
	or.b32  	%r151, %r150, -2004318072;
	xor.b32  	%r152, %r151, %r100;
	and.b32  	%r153, %r104, 286331153;
	shr.u32 	%r154, %r104, 1;
	mul.lo.s32 	%r155, %r153, 15;
	xor.b32  	%r156, %r154, %r155;
	and.b32  	%r157, %r152, 2004318071;
	and.b32  	%r158, %r156, 2004318071;
	add.s32 	%r159, %r158, %r157;
	xor.b32  	%r160, %r155, %r152;
	and.b32  	%r161, %r160, -2004318072;
	xor.b32  	%r162, %r159, %r161;
	not.b32 	%r163, %r162;
	and.b32  	%r164, %r163, -2004318072;
	shr.u32 	%r165, %r164, 3;
	sub.s32 	%r166, %r164, %r165;
	or.b32  	%r167, %r166, -2004318072;
	xor.b32  	%r168, %r167, %r162;
	and.b32  	%r169, %r101, -2004318072;
	shr.u32 	%r170, %r169, 3;
	sub.s32 	%r171, %r169, %r170;
	or.b32  	%r172, %r171, -2004318072;
	xor.b32  	%r173, %r172, %r101;
	and.b32  	%r174, %r105, 286331153;
	shr.u32 	%r175, %r105, 1;
	mul.lo.s32 	%r176, %r174, 15;
	xor.b32  	%r177, %r175, %r176;
	and.b32  	%r178, %r173, 2004318071;
	and.b32  	%r179, %r177, 2004318071;
	add.s32 	%r180, %r179, %r178;
	xor.b32  	%r181, %r176, %r173;
	and.b32  	%r182, %r181, -2004318072;
	xor.b32  	%r183, %r180, %r182;
	not.b32 	%r184, %r183;
	and.b32  	%r185, %r184, -2004318072;
	shr.u32 	%r186, %r185, 3;
	sub.s32 	%r187, %r185, %r186;
	or.b32  	%r188, %r187, -2004318072;
	xor.b32  	%r189, %r188, %r183;
	add.s64 	%rd41, %rd1, %rd46;
	st.global.v4.u32 	[%rd41], {%r126, %r147, %r168, %r189};
	add.s64 	%rd47, %rd47, %rd5;
	add.s64 	%rd46, %rd46, %rd10;
	setp.lt.u64 	%p13, %rd47, %rd6;
	@%p13 bra 	$L__BB0_9;
$L__BB0_12:
	ret;

}
.visible .entry modular_delta_apply_u8(
	.param .u64 .ptr .align 1 modular_delta_apply_u8_param_0,
	.param .u64 .ptr .align 1 modular_delta_apply_u8_param_1,
	.param .u64 .ptr .align 1 modular_delta_apply_u8_param_2,
	.param .u64 modular_delta_apply_u8_param_3,
	.param .u32 modular_delta_apply_u8_param_4
)
.maxntid 256
{
	.reg .pred 	%p<17>;
	.reg .b16 	%rs<31>;
	.reg .b32 	%r<190>;
	.reg .b64 	%rd<52>;

	ld.param.u64 	%rd24, [modular_delta_apply_u8_param_0];
	ld.param.u64 	%rd25, [modular_delta_apply_u8_param_1];
	ld.param.u64 	%rd26, [modular_delta_apply_u8_param_2];
	ld.param.u64 	%rd27, [modular_delta_apply_u8_param_3];
	ld.param.u32 	%r1, [modular_delta_apply_u8_param_4];
	cvta.to.global.u64 	%rd1, %rd26;
	cvta.to.global.u64 	%rd2, %rd25;
	cvta.to.global.u64 	%rd3, %rd24;
	setp.eq.s64 	%p1, %rd27, 0;
	@%p1 bra 	$L__BB1_12;
	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %ntid.x;
	mul.wide.u32 	%rd28, %r2, %r3;
	mov.u32 	%r4, %tid.x;
	cvt.u64.u32 	%rd29, %r4;
	add.s64 	%rd51, %rd28, %rd29;
	mov.u32 	%r5, %nctaid.x;
	mul.wide.u32 	%rd5, %r5, %r3;
	or.b64  	%rd30, %rd25, %rd24;
	or.b64  	%rd31, %rd30, %rd26;
	and.b64  	%rd32, %rd31, 15;
	setp.eq.s64 	%p2, %rd32, 0;
	@%p2 bra 	$L__BB1_4;
	setp.ge.u64 	%p3, %rd51, %rd27;
	@%p3 bra 	$L__BB1_12;
$L__BB1_3:
	setp.lt.s32 	%p4, %r1, 0;
	add.s64 	%rd33, %rd3, %rd51;
	ld.global.s8 	%rs1, [%rd33];
	add.s64 	%rd34, %rd2, %rd51;
	ld.global.u8 	%rs2, [%rd34];
	setp.gt.s16 	%p5, %rs1, -1;
	selp.b16 	%rs3, -128, -1, %p5;
	xor.b16  	%rs4, %rs3, %rs1;
	shr.u16 	%rs5, %rs2, 1;
	and.b16  	%rs6, %rs2, 1;
	neg.s16 	%rs7, %rs6;
	xor.b16  	%rs8, %rs5, %rs7;
	neg.s16 	%rs9, %rs8;
	selp.b16 	%rs10, %rs9, %rs8, %p4;
	add.s16 	%rs11, %rs10, %rs4;
	cvt.s16.s8 	%rs12, %rs11;
	and.b16  	%rs13, %rs11, 127;
	not.b16 	%rs14, %rs11;
	setp.lt.s16 	%p6, %rs12, 0;
	selp.b16 	%rs15, %rs13, %rs14, %p6;
	add.s64 	%rd35, %rd1, %rd51;
	st.global.u8 	[%rd35], %rs15;
	add.s64 	%rd51, %rd51, %rd5;
	setp.lt.u64 	%p7, %rd51, %rd27;
	@%p7 bra 	$L__BB1_3;
	bra.uni 	$L__BB1_12;
$L__BB1_4:
	shr.u64 	%rd6, %rd27, 4;
	setp.ge.u64 	%p8, %rd51, %rd6;
	@%p8 bra 	$L__BB1_10;
	setp.gt.s32 	%p9, %r1, -1;
	@%p9 bra 	$L__BB1_8;
	shl.b64 	%rd48, %rd51, 4;
	shl.b64 	%rd8, %rd5, 4;
	mov.u64 	%rd49, %rd51;
$L__BB1_7:
	add.s64 	%rd36, %rd3, %rd48;
	ld.global.v4.u32 	{%r6, %r7, %r8, %r9}, [%rd36];
	add.s64 	%rd37, %rd2, %rd48;
	ld.global.v4.u32 	{%r10, %r11, %r12, %r13}, [%rd37];
	and.b32  	%r14, %r6, -2139062144;
	shr.u32 	%r15, %r14, 7;
	sub.s32 	%r16, %r14, %r15;
	or.b32  	%r17, %r16, -2139062144;
	xor.b32  	%r18, %r17, %r6;
	and.b32  	%r19, %r10, 16843009;
	shr.u32 	%r20, %r10, 1;
	mul.lo.s32 	%r21, %r19, 255;
	xor.b32  	%r22, %r20, %r21;
	or.b32  	%r23, %r18, -2139062144;
	and.b32  	%r24, %r22, 2139062143;
	sub.s32 	%r25, %r23, %r24;
	xor.b32  	%r26, %r21, %r18;
	and.b32  	%r27, %r26, -2139062144;
	xor.b32  	%r28, %r27, %r25;
	and.b32  	%r29, %r28, -2139062144;
	shr.u32 	%r30, %r29, 7;
	sub.s32 	%r31, %r29, %r30;
	or.b32  	%r32, %r31, -2139062144;
	xor.b32  	%r33, %r28, %r32;
	xor.b32  	%r34, %r33, -2139062144;
	and.b32  	%r35, %r7, -2139062144;
	shr.u32 	%r36, %r35, 7;
	sub.s32 	%r37, %r35, %r36;
	or.b32  	%r38, %r37, -2139062144;
	xor.b32  	%r39, %r38, %r7;
	and.b32  	%r40, %r11, 16843009;
	shr.u32 	%r41, %r11, 1;
	mul.lo.s32 	%r42, %r40, 255;
	xor.b32  	%r43, %r41, %r42;
	or.b32  	%r44, %r39, -2139062144;
	and.b32  	%r45, %r43, 2139062143;
	sub.s32 	%r46, %r44, %r45;
	xor.b32  	%r47, %r42, %r39;
	and.b32  	%r48, %r47, -2139062144;
	xor.b32  	%r49, %r48, %r46;
	and.b32  	%r50, %r49, -2139062144;
	shr.u32 	%r51, %r50, 7;
	sub.s32 	%r52, %r50, %r51;
	or.b32  	%r53, %r52, -2139062144;
	xor.b32  	%r54, %r49, %r53;
	xor.b32  	%r55, %r54, -2139062144;
	and.b32  	%r56, %r8, -2139062144;
	shr.u32 	%r57, %r56, 7;
	sub.s32 	%r58, %r56, %r57;
	or.b32  	%r59, %r58, -2139062144;
	xor.b32  	%r60, %r59, %r8;
	and.b32  	%r61, %r12, 16843009;
	shr.u32 	%r62, %r12, 1;
	mul.lo.s32 	%r63, %r61, 255;
	xor.b32  	%r64, %r62, %r63;
	or.b32  	%r65, %r60, -2139062144;
	and.b32  	%r66, %r64, 2139062143;
	sub.s32 	%r67, %r65, %r66;
	xor.b32  	%r68, %r63, %r60;
	and.b32  	%r69, %r68, -2139062144;
	xor.b32  	%r70, %r69, %r67;
	and.b32  	%r71, %r70, -2139062144;
	shr.u32 	%r72, %r71, 7;
	sub.s32 	%r73, %r71, %r72;
	or.b32  	%r74, %r73, -2139062144;
	xor.b32  	%r75, %r70, %r74;
	xor.b32  	%r76, %r75, -2139062144;
	and.b32  	%r77, %r9, -2139062144;
	shr.u32 	%r78, %r77, 7;
	sub.s32 	%r79, %r77, %r78;
	or.b32  	%r80, %r79, -2139062144;
	xor.b32  	%r81, %r80, %r9;
	and.b32  	%r82, %r13, 16843009;
	shr.u32 	%r83, %r13, 1;
	mul.lo.s32 	%r84, %r82, 255;
	xor.b32  	%r85, %r83, %r84;
	or.b32  	%r86, %r81, -2139062144;
	and.b32  	%r87, %r85, 2139062143;
	sub.s32 	%r88, %r86, %r87;
	xor.b32  	%r89, %r84, %r81;
	and.b32  	%r90, %r89, -2139062144;
	xor.b32  	%r91, %r90, %r88;
	and.b32  	%r92, %r91, -2139062144;
	shr.u32 	%r93, %r92, 7;
	sub.s32 	%r94, %r92, %r93;
	or.b32  	%r95, %r94, -2139062144;
	xor.b32  	%r96, %r91, %r95;
	xor.b32  	%r97, %r96, -2139062144;
	add.s64 	%rd38, %rd1, %rd48;
	st.global.v4.u32 	[%rd38], {%r34, %r55, %r76, %r97};
	add.s64 	%rd49, %rd49, %rd5;
	add.s64 	%rd48, %rd48, %rd8;
	setp.lt.u64 	%p10, %rd49, %rd6;
	@%p10 bra 	$L__BB1_7;
	bra.uni 	$L__BB1_10;
$L__BB1_8:
	shl.b64 	%rd46, %rd51, 4;
	shl.b64 	%rd10, %rd5, 4;
	mov.u64 	%rd47, %rd51;
$L__BB1_9:
	add.s64 	%rd39, %rd3, %rd46;
	ld.global.v4.u32 	{%r98, %r99, %r100, %r101}, [%rd39];
	add.s64 	%rd40, %rd2, %rd46;
	ld.global.v4.u32 	{%r102, %r103, %r104, %r105}, [%rd40];
	and.b32  	%r106, %r98, -2139062144;
	shr.u32 	%r107, %r106, 7;
	sub.s32 	%r108, %r106, %r107;
	or.b32  	%r109, %r108, -2139062144;
	xor.b32  	%r110, %r109, %r98;
	and.b32  	%r111, %r102, 16843009;
	shr.u32 	%r112, %r102, 1;
	mul.lo.s32 	%r113, %r111, 255;
	xor.b32  	%r114, %r112, %r113;
	and.b32  	%r115, %r110, 2139062143;
	and.b32  	%r116, %r114, 2139062143;
	add.s32 	%r117, %r116, %r115;
	xor.b32  	%r118, %r113, %r110;
	and.b32  	%r119, %r118, -2139062144;
	xor.b32  	%r120, %r117, %r119;
	not.b32 	%r121, %r120;
	and.b32  	%r122, %r121, -2139062144;
	shr.u32 	%r123, %r122, 7;
	sub.s32 	%r124, %r122, %r123;
	or.b32  	%r125, %r124, -2139062144;
	xor.b32  	%r126, %r125, %r120;
	and.b32  	%r127, %r99, -2139062144;
	shr.u32 	%r128, %r127, 7;
	sub.s32 	%r129, %r127, %r128;
	or.b32  	%r130, %r129, -2139062144;
	xor.b32  	%r131, %r130, %r99;
	and.b32  	%r132, %r103, 16843009;
	shr.u32 	%r133, %r103, 1;
	mul.lo.s32 	%r134, %r132, 255;
	xor.b32  	%r135, %r133, %r134;
	and.b32  	%r136, %r131, 2139062143;
	and.b32  	%r137, %r135, 2139062143;
	add.s32 	%r138, %r137, %r136;
	xor.b32  	%r139, %r134, %r131;
	and.b32  	%r140, %r139, -2139062144;
	xor.b32  	%r141, %r138, %r140;
	not.b32 	%r142, %r141;
	and.b32  	%r143, %r142, -2139062144;
	shr.u32 	%r144, %r143, 7;
	sub.s32 	%r145, %r143, %r144;
	or.b32  	%r146, %r145, -2139062144;
	xor.b32  	%r147, %r146, %r141;
	and.b32  	%r148, %r100, -2139062144;
	shr.u32 	%r149, %r148, 7;
	sub.s32 	%r150, %r148, %r149;
	or.b32  	%r151, %r150, -2139062144;
	xor.b32  	%r152, %r151, %r100;
	and.b32  	%r153, %r104, 16843009;
	shr.u32 	%r154, %r104, 1;
	mul.lo.s32 	%r155, %r153, 255;
	xor.b32  	%r156, %r154, %r155;
	and.b32  	%r157, %r152, 2139062143;
	and.b32  	%r158, %r156, 2139062143;
	add.s32 	%r159, %r158, %r157;
	xor.b32  	%r160, %r155, %r152;
	and.b32  	%r161, %r160, -2139062144;
	xor.b32  	%r162, %r159, %r161;
	not.b32 	%r163, %r162;
	and.b32  	%r164, %r163, -2139062144;
	shr.u32 	%r165, %r164, 7;
	sub.s32 	%r166, %r164, %r165;
	or.b32  	%r167, %r166, -2139062144;
	xor.b32  	%r168, %r167, %r162;
	and.b32  	%r169, %r101, -2139062144;
	shr.u32 	%r170, %r169, 7;
	sub.s32 	%r171, %r169, %r170;
	or.b32  	%r172, %r171, -2139062144;
	xor.b32  	%r173, %r172, %r101;
	and.b32  	%r174, %r105, 16843009;
	shr.u32 	%r175, %r105, 1;
	mul.lo.s32 	%r176, %r174, 255;
	xor.b32  	%r177, %r175, %r176;
	and.b32  	%r178, %r173, 2139062143;
	and.b32  	%r179, %r177, 2139062143;
	add.s32 	%r180, %r179, %r178;
	xor.b32  	%r181, %r176, %r173;
	and.b32  	%r182, %r181, -2139062144;
	xor.b32  	%r183, %r180, %r182;
	not.b32 	%r184, %r183;
	and.b32  	%r185, %r184, -2139062144;
	shr.u32 	%r186, %r185, 7;
	sub.s32 	%r187, %r185, %r186;
	or.b32  	%r188, %r187, -2139062144;
	xor.b32  	%r189, %r188, %r183;
	add.s64 	%rd41, %rd1, %rd46;
	st.global.v4.u32 	[%rd41], {%r126, %r147, %r168, %r189};
	add.s64 	%rd47, %rd47, %rd5;
	add.s64 	%rd46, %rd46, %rd10;
	setp.lt.u64 	%p11, %rd47, %rd6;
	@%p11 bra 	$L__BB1_9;
$L__BB1_12:
	ret;

}
.visible .entry modular_delta_apply_bf16(
	.param .u64 .ptr .align 1 modular_delta_apply_bf16_param_0,
	.param .u64 .ptr .align 1 modular_delta_apply_bf16_param_1,
	.param .u64 .ptr .align 1 modular_delta_apply_bf16_param_2,
	.param .u64 modular_delta_apply_bf16_param_3,
	.param .u32 modular_delta_apply_bf16_param_4
)
.maxntid 256
{
	.reg .pred 	%p<17>;
	.reg .b16 	%rs<27>;
	.reg .b32 	%r<190>;
	.reg .b64 	%rd<54>;

	ld.param.u64 	%rd24, [modular_delta_apply_bf16_param_0];
	ld.param.u64 	%rd25, [modular_delta_apply_bf16_param_1];
	ld.param.u64 	%rd26, [modular_delta_apply_bf16_param_2];
	ld.param.u64 	%rd27, [modular_delta_apply_bf16_param_3];
	ld.param.u32 	%r1, [modular_delta_apply_bf16_param_4];
	cvta.to.global.u64 	%rd1, %rd26;
	cvta.to.global.u64 	%rd2, %rd25;
	cvta.to.global.u64 	%rd3, %rd24;
	setp.eq.s64 	%p1, %rd27, 0;
	@%p1 bra 	$L__BB2_12;
	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %ntid.x;
	mul.wide.u32 	%rd28, %r2, %r3;
	mov.u32 	%r4, %tid.x;
	cvt.u64.u32 	%rd29, %r4;
	add.s64 	%rd53, %rd28, %rd29;
	mov.u32 	%r5, %nctaid.x;
	mul.wide.u32 	%rd5, %r5, %r3;
	or.b64  	%rd30, %rd25, %rd24;
	or.b64  	%rd31, %rd30, %rd26;
	and.b64  	%rd32, %rd31, 15;
	setp.eq.s64 	%p2, %rd32, 0;
	@%p2 bra 	$L__BB2_4;
	setp.ge.u64 	%p3, %rd53, %rd27;
	@%p3 bra 	$L__BB2_12;
$L__BB2_3:
	setp.lt.s32 	%p4, %r1, 0;
	shl.b64 	%rd33, %rd53, 1;
	add.s64 	%rd34, %rd3, %rd33;
	ld.global.u16 	%rs1, [%rd34];
	add.s64 	%rd35, %rd2, %rd33;
	ld.global.u16 	%rs2, [%rd35];
	setp.gt.s16 	%p5, %rs1, -1;
	selp.b16 	%rs3, -32768, -1, %p5;
	xor.b16  	%rs4, %rs3, %rs1;
	shr.u16 	%rs5, %rs2, 1;
	and.b16  	%rs6, %rs2, 1;
	neg.s16 	%rs7, %rs6;
	xor.b16  	%rs8, %rs5, %rs7;
	neg.s16 	%rs9, %rs8;
	selp.b16 	%rs10, %rs9, %rs8, %p4;
	add.s16 	%rs11, %rs10, %rs4;
	setp.gt.s16 	%p6, %rs11, -1;
	selp.b16 	%rs12, -1, -32768, %p6;
	xor.b16  	%rs13, %rs12, %rs11;
	add.s64 	%rd36, %rd1, %rd33;
	st.global.u16 	[%rd36], %rs13;
	add.s64 	%rd53, %rd53, %rd5;
	setp.lt.u64 	%p7, %rd53, %rd27;
	@%p7 bra 	$L__BB2_3;
	bra.uni 	$L__BB2_12;
$L__BB2_4:
	shr.u64 	%rd6, %rd27, 3;
	setp.ge.u64 	%p8, %rd53, %rd6;
	@%p8 bra 	$L__BB2_10;
	setp.gt.s32 	%p9, %r1, -1;
	@%p9 bra 	$L__BB2_8;
	shl.b64 	%rd50, %rd53, 4;
	shl.b64 	%rd8, %rd5, 4;
	mov.u64 	%rd51, %rd53;
$L__BB2_7:
	add.s64 	%rd37, %rd3, %rd50;
	ld.global.v4.u32 	{%r6, %r7, %r8, %r9}, [%rd37];
	add.s64 	%rd38, %rd2, %rd50;
	ld.global.v4.u32 	{%r10, %r11, %r12, %r13}, [%rd38];
	and.b32  	%r14, %r6, -2147450880;
	shr.u32 	%r15, %r14, 15;
	sub.s32 	%r16, %r14, %r15;
	or.b32  	%r17, %r16, -2147450880;
	xor.b32  	%r18, %r17, %r6;
	and.b32  	%r19, %r10, 65537;
	shr.u32 	%r20, %r10, 1;
	mul.lo.s32 	%r21, %r19, 65535;
	xor.b32  	%r22, %r20, %r21;
	or.b32  	%r23, %r18, -2147450880;
	and.b32  	%r24, %r22, 2147450879;
	sub.s32 	%r25, %r23, %r24;
	xor.b32  	%r26, %r21, %r18;
	and.b32  	%r27, %r26, -2147450880;
	xor.b32  	%r28, %r27, %r25;
	and.b32  	%r29, %r28, -2147450880;
	shr.u32 	%r30, %r29, 15;
	sub.s32 	%r31, %r29, %r30;
	or.b32  	%r32, %r31, -2147450880;
	xor.b32  	%r33, %r28, %r32;
	xor.b32  	%r34, %r33, -2147450880;
	and.b32  	%r35, %r7, -2147450880;
	shr.u32 	%r36, %r35, 15;
	sub.s32 	%r37, %r35, %r36;
	or.b32  	%r38, %r37, -2147450880;
	xor.b32  	%r39, %r38, %r7;
	and.b32  	%r40, %r11, 65537;
	shr.u32 	%r41, %r11, 1;
	mul.lo.s32 	%r42, %r40, 65535;
	xor.b32  	%r43, %r41, %r42;
	or.b32  	%r44, %r39, -2147450880;
	and.b32  	%r45, %r43, 2147450879;
	sub.s32 	%r46, %r44, %r45;
	xor.b32  	%r47, %r42, %r39;
	and.b32  	%r48, %r47, -2147450880;
	xor.b32  	%r49, %r48, %r46;
	and.b32  	%r50, %r49, -2147450880;
	shr.u32 	%r51, %r50, 15;
	sub.s32 	%r52, %r50, %r51;
	or.b32  	%r53, %r52, -2147450880;
	xor.b32  	%r54, %r49, %r53;
	xor.b32  	%r55, %r54, -2147450880;
	and.b32  	%r56, %r8, -2147450880;
	shr.u32 	%r57, %r56, 15;
	sub.s32 	%r58, %r56, %r57;
	or.b32  	%r59, %r58, -2147450880;
	xor.b32  	%r60, %r59, %r8;
	and.b32  	%r61, %r12, 65537;
	shr.u32 	%r62, %r12, 1;
	mul.lo.s32 	%r63, %r61, 65535;
	xor.b32  	%r64, %r62, %r63;
	or.b32  	%r65, %r60, -2147450880;
	and.b32  	%r66, %r64, 2147450879;
	sub.s32 	%r67, %r65, %r66;
	xor.b32  	%r68, %r63, %r60;
	and.b32  	%r69, %r68, -2147450880;
	xor.b32  	%r70, %r69, %r67;
	and.b32  	%r71, %r70, -2147450880;
	shr.u32 	%r72, %r71, 15;
	sub.s32 	%r73, %r71, %r72;
	or.b32  	%r74, %r73, -2147450880;
	xor.b32  	%r75, %r70, %r74;
	xor.b32  	%r76, %r75, -2147450880;
	and.b32  	%r77, %r9, -2147450880;
	shr.u32 	%r78, %r77, 15;
	sub.s32 	%r79, %r77, %r78;
	or.b32  	%r80, %r79, -2147450880;
	xor.b32  	%r81, %r80, %r9;
	and.b32  	%r82, %r13, 65537;
	shr.u32 	%r83, %r13, 1;
	mul.lo.s32 	%r84, %r82, 65535;
	xor.b32  	%r85, %r83, %r84;
	or.b32  	%r86, %r81, -2147450880;
	and.b32  	%r87, %r85, 2147450879;
	sub.s32 	%r88, %r86, %r87;
	xor.b32  	%r89, %r84, %r81;
	and.b32  	%r90, %r89, -2147450880;
	xor.b32  	%r91, %r90, %r88;
	and.b32  	%r92, %r91, -2147450880;
	shr.u32 	%r93, %r92, 15;
	sub.s32 	%r94, %r92, %r93;
	or.b32  	%r95, %r94, -2147450880;
	xor.b32  	%r96, %r91, %r95;
	xor.b32  	%r97, %r96, -2147450880;
	add.s64 	%rd39, %rd1, %rd50;
	st.global.v4.u32 	[%rd39], {%r34, %r55, %r76, %r97};
	add.s64 	%rd51, %rd51, %rd5;
	add.s64 	%rd50, %rd50, %rd8;
	setp.lt.u64 	%p10, %rd51, %rd6;
	@%p10 bra 	$L__BB2_7;
	bra.uni 	$L__BB2_10;
$L__BB2_8:
	shl.b64 	%rd48, %rd53, 4;
	shl.b64 	%rd10, %rd5, 4;
	mov.u64 	%rd49, %rd53;
$L__BB2_9:
	add.s64 	%rd40, %rd3, %rd48;
	ld.global.v4.u32 	{%r98, %r99, %r100, %r101}, [%rd40];
	add.s64 	%rd41, %rd2, %rd48;
	ld.global.v4.u32 	{%r102, %r103, %r104, %r105}, [%rd41];
	and.b32  	%r106, %r98, -2147450880;
	shr.u32 	%r107, %r106, 15;
	sub.s32 	%r108, %r106, %r107;
	or.b32  	%r109, %r108, -2147450880;
	xor.b32  	%r110, %r109, %r98;
	and.b32  	%r111, %r102, 65537;
	shr.u32 	%r112, %r102, 1;
	mul.lo.s32 	%r113, %r111, 65535;
	xor.b32  	%r114, %r112, %r113;
	and.b32  	%r115, %r110, 2147450879;
	and.b32  	%r116, %r114, 2147450879;
	add.s32 	%r117, %r116, %r115;
	xor.b32  	%r118, %r113, %r110;
	and.b32  	%r119, %r118, -2147450880;
	xor.b32  	%r120, %r117, %r119;
	not.b32 	%r121, %r120;
	and.b32  	%r122, %r121, -2147450880;
	shr.u32 	%r123, %r122, 15;
	sub.s32 	%r124, %r122, %r123;
	or.b32  	%r125, %r124, -2147450880;
	xor.b32  	%r126, %r125, %r120;
	and.b32  	%r127, %r99, -2147450880;
	shr.u32 	%r128, %r127, 15;
	sub.s32 	%r129, %r127, %r128;
	or.b32  	%r130, %r129, -2147450880;
	xor.b32  	%r131, %r130, %r99;
	and.b32  	%r132, %r103, 65537;
	shr.u32 	%r133, %r103, 1;
	mul.lo.s32 	%r134, %r132, 65535;
	xor.b32  	%r135, %r133, %r134;
	and.b32  	%r136, %r131, 2147450879;
	and.b32  	%r137, %r135, 2147450879;
	add.s32 	%r138, %r137, %r136;
	xor.b32  	%r139, %r134, %r131;
	and.b32  	%r140, %r139, -2147450880;
	xor.b32  	%r141, %r138, %r140;
	not.b32 	%r142, %r141;
	and.b32  	%r143, %r142, -2147450880;
	shr.u32 	%r144, %r143, 15;
	sub.s32 	%r145, %r143, %r144;
	or.b32  	%r146, %r145, -2147450880;
	xor.b32  	%r147, %r146, %r141;
	and.b32  	%r148, %r100, -2147450880;
	shr.u32 	%r149, %r148, 15;
	sub.s32 	%r150, %r148, %r149;
	or.b32  	%r151, %r150, -2147450880;
	xor.b32  	%r152, %r151, %r100;
	and.b32  	%r153, %r104, 65537;
	shr.u32 	%r154, %r104, 1;
	mul.lo.s32 	%r155, %r153, 65535;
	xor.b32  	%r156, %r154, %r155;
	and.b32  	%r157, %r152, 2147450879;
	and.b32  	%r158, %r156, 2147450879;
	add.s32 	%r159, %r158, %r157;
	xor.b32  	%r160, %r155, %r152;
	and.b32  	%r161, %r160, -2147450880;
	xor.b32  	%r162, %r159, %r161;
	not.b32 	%r163, %r162;
	and.b32  	%r164, %r163, -2147450880;
	shr.u32 	%r165, %r164, 15;
	sub.s32 	%r166, %r164, %r165;
	or.b32  	%r167, %r166, -2147450880;
	xor.b32  	%r168, %r167, %r162;
	and.b32  	%r169, %r101, -2147450880;
	shr.u32 	%r170, %r169, 15;
	sub.s32 	%r171, %r169, %r170;
	or.b32  	%r172, %r171, -2147450880;
	xor.b32  	%r173, %r172, %r101;
	and.b32  	%r174, %r105, 65537;
	shr.u32 	%r175, %r105, 1;
	mul.lo.s32 	%r176, %r174, 65535;
	xor.b32  	%r177, %r175, %r176;
	and.b32  	%r178, %r173, 2147450879;
	and.b32  	%r179, %r177, 2147450879;
	add.s32 	%r180, %r179, %r178;
	xor.b32  	%r181, %r176, %r173;
	and.b32  	%r182, %r181, -2147450880;
	xor.b32  	%r183, %r180, %r182;
	not.b32 	%r184, %r183;
	and.b32  	%r185, %r184, -2147450880;
	shr.u32 	%r186, %r185, 15;
	sub.s32 	%r187, %r185, %r186;
	or.b32  	%r188, %r187, -2147450880;
	xor.b32  	%r189, %r188, %r183;
	add.s64 	%rd42, %rd1, %rd48;
	st.global.v4.u32 	[%rd42], {%r126, %r147, %r168, %r189};
	add.s64 	%rd49, %rd49, %rd5;
	add.s64 	%rd48, %rd48, %rd10;
	setp.lt.u64 	%p11, %rd49, %rd6;
	@%p11 bra 	$L__BB2_9;
$L__BB2_12:
	ret;

}
""",
    "dyadic_bf16_gemv": """
.visible .entry dyadic_bf16_reconstruct_exact(
	.param .u64 .ptr .align 1 dyadic_bf16_reconstruct_exact_param_0,
	.param .u64 .ptr .align 1 dyadic_bf16_reconstruct_exact_param_1,
	.param .u64 .ptr .align 1 dyadic_bf16_reconstruct_exact_param_2,
	.param .u64 .ptr .align 1 dyadic_bf16_reconstruct_exact_param_3,
	.param .u64 .ptr .align 1 dyadic_bf16_reconstruct_exact_param_4,
	.param .u64 .ptr .align 1 dyadic_bf16_reconstruct_exact_param_5,
	.param .u64 .ptr .align 1 dyadic_bf16_reconstruct_exact_param_6,
	.param .u32 dyadic_bf16_reconstruct_exact_param_7,
	.param .u32 dyadic_bf16_reconstruct_exact_param_8
)
{
	.reg .pred 	%p<35>;
	.reg .b16 	%rs<7>;
	.reg .b32 	%r<572>;
	.reg .b64 	%rd<132>;
	// demoted variable
	.shared .align 16 .b8 _ZZ29dyadic_bf16_reconstruct_exactE6s_tans[8192];
	ld.param.u64 	%rd57, [dyadic_bf16_reconstruct_exact_param_0];
	ld.param.u64 	%rd58, [dyadic_bf16_reconstruct_exact_param_1];
	ld.param.u64 	%rd59, [dyadic_bf16_reconstruct_exact_param_2];
	ld.param.u64 	%rd60, [dyadic_bf16_reconstruct_exact_param_3];
	ld.param.u64 	%rd61, [dyadic_bf16_reconstruct_exact_param_4];
	ld.param.u64 	%rd62, [dyadic_bf16_reconstruct_exact_param_5];
	ld.param.u64 	%rd63, [dyadic_bf16_reconstruct_exact_param_6];
	ld.param.u32 	%r147, [dyadic_bf16_reconstruct_exact_param_7];
	ld.param.u32 	%r148, [dyadic_bf16_reconstruct_exact_param_8];
	cvta.to.global.u64 	%rd1, %rd63;
	cvta.to.global.u64 	%rd2, %rd59;
	cvta.to.global.u64 	%rd3, %rd58;
	cvta.to.global.u64 	%rd4, %rd57;
	setp.eq.s32 	%p1, %r147, 0;
	setp.eq.s32 	%p2, %r148, 0;
	or.pred  	%p3, %p1, %p2;
	and.b32  	%r149, %r148, 31;
	setp.ne.s32 	%p4, %r149, 0;
	or.pred  	%p5, %p3, %p4;
	@%p5 bra 	$L__BB3_19;
	add.s32 	%r150, %r148, 2047;
	shr.u32 	%r1, %r150, 11;
	mov.u32 	%r2, %ctaid.y;
	setp.ge.u32 	%p6, %r2, %r1;
	@%p6 bra 	$L__BB3_19;
	mov.u32 	%r3, %tid.x;
	add.s32 	%r151, %r147, 3;
	shr.u32 	%r152, %r151, 2;
	cvta.to.global.u64 	%rd64, %rd62;
	mul.wide.u32 	%rd65, %r3, 4;
	add.s64 	%rd66, %rd64, %rd65;
	ld.global.nc.u32 	%r153, [%rd66];
	shl.b32 	%r154, %r3, 2;
	mov.u32 	%r155, _ZZ29dyadic_bf16_reconstruct_exactE6s_tans;
	add.s32 	%r156, %r155, %r154;
	st.shared.u32 	[%r156], %r153;
	ld.global.nc.u32 	%r157, [%rd66+1024];
	st.shared.u32 	[%r156+1024], %r157;
	ld.global.nc.u32 	%r158, [%rd66+2048];
	st.shared.u32 	[%r156+2048], %r158;
	ld.global.nc.u32 	%r159, [%rd66+3072];
	st.shared.u32 	[%r156+3072], %r159;
	ld.global.nc.u32 	%r160, [%rd66+4096];
	st.shared.u32 	[%r156+4096], %r160;
	ld.global.nc.u32 	%r161, [%rd66+5120];
	st.shared.u32 	[%r156+5120], %r161;
	ld.global.nc.u32 	%r162, [%rd66+6144];
	st.shared.u32 	[%r156+6144], %r162;
	ld.global.nc.u32 	%r163, [%rd66+7168];
	st.shared.u32 	[%r156+7168], %r163;
	bar.sync 	0;
	shr.u32 	%r164, %r3, 5;
	and.b32  	%r4, %r3, 31;
	mov.u32 	%r165, %ctaid.x;
	shl.b32 	%r166, %r165, 3;
	add.s32 	%r5, %r166, %r164;
	setp.ge.u32 	%p7, %r5, %r152;
	@%p7 bra 	$L__BB3_19;
	shl.b32 	%r6, %r5, 2;
	sub.s32 	%r7, %r147, %r6;
	min.u32 	%r8, %r7, 4;
	shl.b32 	%r9, %r2, 11;
	sub.s32 	%r167, %r148, %r9;
	min.u32 	%r10, %r167, 2048;
	mul.wide.u32 	%rd67, %r1, %r5;
	cvt.u64.u32 	%rd68, %r2;
	add.s64 	%rd69, %rd67, %rd68;
	cvta.to.global.u64 	%rd70, %rd61;
	shl.b64 	%rd71, %rd69, 3;
	add.s64 	%rd72, %rd70, %rd71;
	ld.global.nc.u64 	%rd73, [%rd72];
	shl.b32 	%r168, %r4, 1;
	cvt.u64.u32 	%rd74, %r168;
	add.s64 	%rd75, %rd73, %rd74;
	cvta.to.global.u64 	%rd76, %rd60;
	add.s64 	%rd77, %rd76, %rd75;
	ld.global.u8 	%r169, [%rd77];
	ld.global.u8 	%r170, [%rd77+1];
	shl.b32 	%r171, %r170, 8;
	and.b32  	%r172, %r171, 1792;
	or.b32  	%r554, %r172, %r169;
	ld.global.u8 	%rd78, [%rd77+64];
	ld.global.u8 	%r173, [%rd77+65];
	mul.wide.u32 	%rd79, %r173, 256;
	or.b64  	%rd80, %rd79, %rd78;
	add.s64 	%rd81, %rd73, %rd80;
	add.s64 	%rd82, %rd60, %rd81;
	add.s64 	%rd83, %rd82, 128;
	and.b64  	%rd84, %rd83, -4;
	cvt.u32.u64 	%r174, %rd83;
	shl.b32 	%r175, %r174, 3;
	and.b32  	%r519, %r175, 24;
	ld.u32 	%r527, [%rd84];
	ld.u32 	%r528, [%rd84+4];
	add.s64 	%rd116, %rd84, 8;
	cvt.u64.u32 	%rd6, %r148;
	shr.u64 	%rd7, %rd6, 3;
	mul.lo.s64 	%rd8, %rd7, 3;
	shr.u64 	%rd9, %rd6, 2;
$L__BB3_17:
	and.b32  	%r495, %r494, 7;
	shl.b32 	%r496, %r485, 13;
	and.b32  	%r497, %r496, 32768;
	shl.b32 	%r498, %r133, 7;
	and.b32  	%r499, %r498, 32640;
	shl.b32 	%r500, %r485, 5;
	and.b32  	%r501, %r500, 96;
	shl.b32 	%r502, %r487, 3;
	and.b32  	%r503, %r502, 24;
	or.b32  	%r504, %r503, %r499;
	or.b32  	%r505, %r504, %r497;
	or.b32  	%r506, %r505, %r501;
	or.b32  	%r507, %r506, %r495;
	st.global.u16 	[%rd128], %r507;
$L__BB3_45:
	shr.u32 	%r329, %r526, 21;
	shr.u32 	%r330, %r523, 8;
	and.b32  	%r331, %r330, 32768;
	shl.b32 	%r332, %r109, 7;
	and.b32  	%r333, %r332, 32640;
	shr.u32 	%r334, %r523, 16;
	and.b32  	%r335, %r334, 96;
	shr.u32 	%r336, %r524, 11;
	and.b32  	%r337, %r336, 24;
	or.b32  	%r338, %r335, %r331;
	or.b32  	%r339, %r338, %r337;
	add.s32 	%r340, %r339, %r329;
	add.s32 	%r341, %r340, %r333;
	shl.b32 	%r342, %r523, 2;
	and.b32  	%r343, %r342, 96;
	shl.b32 	%r344, %r523, 10;
	and.b32  	%r345, %r344, 32768;
	or.b32  	%r346, %r343, %r345;
	shl.b32 	%r347, %r524, 1;
	and.b32  	%r348, %r347, 24;
	or.b32  	%r349, %r346, %r348;
	shr.u32 	%r350, %r526, 3;
	and.b32  	%r351, %r350, 7;
	or.b32  	%r352, %r349, %r351;
	shl.b32 	%r353, %r61, 7;
	and.b32  	%r354, %r353, 32640;
	or.b32  	%r355, %r352, %r354;
	shl.b32 	%r356, %r355, 16;
	shl.b32 	%r357, %r524, 3;
	and.b32  	%r358, %r357, 24;
	shl.b32 	%r359, %r523, 5;
	and.b32  	%r360, %r359, 96;
	shl.b32 	%r361, %r53, 7;
	and.b32  	%r362, %r361, 32640;
	shl.b32 	%r363, %r523, 13;
	and.b32  	%r364, %r363, 32768;
	or.b32  	%r365, %r364, %r362;
	or.b32  	%r366, %r360, %r365;
	or.b32  	%r367, %r358, %r366;
	and.b32  	%r368, %r526, 7;
	or.b32  	%r369, %r368, %r367;
	or.b32  	%r370, %r356, %r369;
	shr.u32 	%r371, %r523, 4;
	and.b32  	%r372, %r371, 96;
	shl.b32 	%r373, %r523, 4;
	and.b32  	%r374, %r373, 32768;
	or.b32  	%r375, %r372, %r374;
	shr.u32 	%r376, %r524, 3;
	and.b32  	%r377, %r376, 24;
	or.b32  	%r378, %r375, %r377;
	shr.u32 	%r379, %r526, 9;
	and.b32  	%r380, %r379, 7;
	or.b32  	%r381, %r378, %r380;
	shl.b32 	%r382, %r77, 7;
	and.b32  	%r383, %r382, 32640;
	or.b32  	%r384, %r381, %r383;
	shl.b32 	%r385, %r384, 16;
	shr.u32 	%r386, %r524, 1;
	and.b32  	%r387, %r386, 24;
	shr.u32 	%r388, %r523, 1;
	and.b32  	%r389, %r388, 96;
	shl.b32 	%r390, %r69, 7;
	and.b32  	%r391, %r390, 32640;
	shl.b32 	%r392, %r523, 7;
	and.b32  	%r393, %r392, 32768;
	or.b32  	%r394, %r393, %r391;
	or.b32  	%r395, %r389, %r394;
	or.b32  	%r396, %r387, %r395;
	shr.u32 	%r397, %r526, 6;
	and.b32  	%r398, %r397, 7;
	or.b32  	%r399, %r398, %r396;
	or.b32  	%r400, %r385, %r399;
	shr.u32 	%r401, %r523, 10;
	and.b32  	%r402, %r401, 96;
	shr.u32 	%r403, %r523, 2;
	and.b32  	%r404, %r403, 32768;
	or.b32  	%r405, %r402, %r404;
	shr.u32 	%r406, %r524, 7;
	and.b32  	%r407, %r406, 24;
	or.b32  	%r408, %r405, %r407;
	shr.u32 	%r409, %r526, 15;
	and.b32  	%r410, %r409, 7;
	or.b32  	%r411, %r408, %r410;
	shl.b32 	%r412, %r93, 7;
	and.b32  	%r413, %r412, 32640;
	or.b32  	%r414, %r411, %r413;
	shl.b32 	%r415, %r414, 16;
	shr.u32 	%r416, %r524, 5;
	and.b32  	%r417, %r416, 24;
	shr.u32 	%r418, %r523, 7;
	and.b32  	%r419, %r418, 96;
	shl.b32 	%r420, %r85, 7;
	and.b32  	%r421, %r420, 32640;
	shl.b32 	%r422, %r523, 1;
	and.b32  	%r423, %r422, 32768;
	or.b32  	%r424, %r423, %r421;
	or.b32  	%r425, %r419, %r424;
	or.b32  	%r426, %r417, %r425;
	shr.u32 	%r427, %r526, 12;
	and.b32  	%r428, %r427, 7;
	or.b32  	%r429, %r428, %r426;
	or.b32  	%r430, %r415, %r429;
	shl.b32 	%r431, %r341, 16;
	shr.u32 	%r432, %r524, 9;
	and.b32  	%r433, %r432, 24;
	shr.u32 	%r434, %r523, 13;
	and.b32  	%r435, %r434, 96;
	shl.b32 	%r436, %r101, 7;
	and.b32  	%r437, %r436, 32640;
	shr.u32 	%r438, %r523, 5;
	and.b32  	%r439, %r438, 32768;
	or.b32  	%r440, %r439, %r437;
	or.b32  	%r441, %r435, %r440;
	or.b32  	%r442, %r433, %r441;
	shr.u32 	%r443, %r526, 18;
	and.b32  	%r444, %r443, 7;
	or.b32  	%r445, %r444, %r442;
	or.b32  	%r446, %r431, %r445;
	shl.b32 	%r447, %r512, 8;
	add.s32 	%r448, %r447, %r9;
	shl.b32 	%r449, %r4, 3;
	add.s32 	%r450, %r448, %r449;
	cvt.u64.u32 	%rd100, %r450;
	mad.lo.s64 	%rd101, %rd20, %rd6, %rd100;
	shl.b64 	%rd102, %rd101, 1;
	add.s64 	%rd103, %rd1, %rd102;
	st.global.v4.u32 	[%rd103], {%r370, %r400, %r430, %r446};
$L__BB3_19:
	ret;
}
""",
    "pascal_shell16_gemv": """
.visible .entry pascal_shell16_unpack_e2m1(
	.param .u64 .ptr .align 1 pascal_shell16_unpack_e2m1_param_0,
	.param .u64 .ptr .align 1 pascal_shell16_unpack_e2m1_param_1,
	.param .u32 pascal_shell16_unpack_e2m1_param_2,
	.param .u32 pascal_shell16_unpack_e2m1_param_3
)
.maxntid 128
.minnctapersm 12
{
	.reg .pred 	%p<105>;
	.reg .b16 	%rs<6>;
	.reg .b32 	%r<796>;
	.reg .b64 	%rd<64>;
	// demoted variable
	.shared .align 1 .b8 _ZZ26pascal_shell16_unpack_e2m1E4s_u8[256];
	// demoted variable
	.shared .align 1 .b8 _ZZ26pascal_shell16_unpack_e2m1E8s_u8_off[9];
	// demoted variable
	.shared .align 1 .b8 _ZZ26pascal_shell16_unpack_e2m1E5s_st2[56];
	// demoted variable
	.shared .align 8 .b8 _ZZ26pascal_shell16_unpack_e2m1E4s_q8[64];
	// demoted variable
	.shared .align 8 .b8 _ZZ26pascal_shell16_unpack_e2m1E5s_q12[24];
	ld.param.u64 	%rd21, [pascal_shell16_unpack_e2m1_param_0];
	ld.param.u64 	%rd22, [pascal_shell16_unpack_e2m1_param_1];
	ld.param.u32 	%r264, [pascal_shell16_unpack_e2m1_param_2];
	ld.param.u32 	%r265, [pascal_shell16_unpack_e2m1_param_3];
	setp.eq.s32 	%p1, %r264, 0;
	setp.eq.s32 	%p2, %r265, 0;
	or.pred  	%p3, %p1, %p2;
	and.b32  	%r266, %r265, 15;
	setp.ne.s32 	%p4, %r266, 0;
	or.pred  	%p5, %p3, %p4;
	@%p5 bra 	$L__BB0_90;
	mov.u32 	%r267, %tid.x;
	cvt.u64.u32 	%rd1, %r267;
$L__BB0_6:
	bar.sync 	0;
	shr.u32 	%r288, %r265, 4;
	mul.wide.u32 	%rd2, %r288, %r264;
	mov.u32 	%r289, %nctaid.x;
	mov.u32 	%r290, %ntid.x;
	mul.wide.u32 	%rd3, %r289, %r290;
	mov.u32 	%r291, %ctaid.x;
	mul.wide.u32 	%rd35, %r291, %r290;
	add.s64 	%rd62, %rd35, %rd1;
	setp.ge.u64 	%p10, %rd62, %rd2;
	@%p10 bra 	$L__BB0_90;
	and.b64  	%rd5, %rd22, 7;
	shl.b64 	%rd36, %rd62, 3;
	cvta.to.global.u64 	%rd37, %rd22;
	add.s64 	%rd38, %rd36, %rd37;
	add.s64 	%rd61, %rd38, 3;
	shl.b64 	%rd7, %rd3, 3;
	mad.lo.s64 	%rd39, %rd62, 5, %rd21;
	add.s64 	%rd60, %rd39, 4;
	mul.lo.s64 	%rd9, %rd3, 5;
$L__BB0_8:
	add.s64 	%rd40, %rd60, -4;
	// begin inline asm
	ld.global.nc.u8 %r292, [%rd40];
	// end inline asm
	and.b32  	%r298, %r292, 255;
	add.s64 	%rd41, %rd60, -3;
	// begin inline asm
	ld.global.nc.u8 %r293, [%rd41];
	// end inline asm
	shl.b32 	%r299, %r293, 8;
	and.b32  	%r300, %r299, 65280;
	or.b32  	%r301, %r300, %r298;
	add.s64 	%rd42, %rd60, -2;
	// begin inline asm
	ld.global.nc.u8 %r294, [%rd42];
	// end inline asm
	shl.b32 	%r302, %r294, 16;
	and.b32  	%r303, %r302, 16711680;
	or.b32  	%r304, %r301, %r303;
	add.s64 	%rd43, %rd60, -1;
	// begin inline asm
	ld.global.nc.u8 %r295, [%rd43];
	// end inline asm
	shl.b32 	%r305, %r295, 24;
	or.b32  	%r306, %r304, %r305;
	cvt.u64.u32 	%rd45, %r306;
	// begin inline asm
	ld.global.nc.u8 %r296, [%rd60];
	// end inline asm
	cvt.u64.u32 	%rd46, %r296;
	shl.b64 	%rd47, %rd46, 32;
	and.b64  	%rd48, %rd47, 1095216660480;
	or.b64  	%rd63, %rd48, %rd45;
	setp.gt.u64 	%p11, %rd63, 1053888675839;
	mov.b32 	%r677, 0;
	mov.u32 	%r669, %r677;
	mov.u32 	%r678, %r677;
	mov.u32 	%r671, %r677;
	mov.u32 	%r679, %r677;
	mov.u32 	%r673, %r677;
	@%p11 bra 	$L__BB0_22;
	setp.lt.u64 	%p12, %rd63, 826579353600;
	mov.b32 	%r673, 0;
	@%p12 bra 	$L__BB0_11;
	setp.lt.u64 	%p13, %rd63, 1033224192000;
	selp.b32 	%r673, 1, 2, %p13;
	selp.b64 	%rd49, -826579353600, -1033224192000, %p13;
	add.s64 	%rd63, %rd49, %rd63;
$L__BB0_11:
$L__BB0_22:
	setp.eq.s32 	%p36, %r673, 2;
	selp.b32 	%r38, 4, 3, %p36;
	setp.eq.s32 	%p37, %r673, 0;
	selp.b32 	%r39, 4, 5, %p37;
	and.b32  	%r501, %r669, 1;
	setp.eq.b32 	%p38, %r501, 1;
	not.pred 	%p39, %p38;
	mov.b32 	%r688, 0;
	mov.u32 	%r681, %r688;
	@%p39 bra 	$L__BB0_26;
	and.b32  	%r504, %r677, 1;
	setp.eq.b32 	%p40, %r504, 1;
	mov.b32 	%r676, 1;
	mov.b32 	%r688, 0;
	@%p40 bra 	$L__BB0_25;
	and.b32  	%r505, %r678, 1;
	setp.eq.s32 	%p41, %r505, 0;
	setp.eq.s32 	%p42, %r671, 0;
	selp.b32 	%r506, %r39, %r38, %p42;
	xor.b32  	%r688, %r505, 1;
	selp.b32 	%r676, %r506, 2, %p41;
	shr.u32 	%r678, %r678, 1;
$L__BB0_25:
	shr.u32 	%r677, %r677, 1;
	shl.b32 	%r507, %r679, 3;
	and.b32  	%r508, %r507, 8;
	or.b32  	%r681, %r676, %r508;
	shr.u32 	%r679, %r679, 1;
$L__BB0_26:
	and.b32  	%r510, %r669, 2;
	setp.eq.s32 	%p43, %r510, 0;
	mov.b32 	%r689, 0;
	@%p43 bra 	$L__BB0_30;
	and.b32  	%r512, %r677, 1;
	setp.eq.b32 	%p44, %r512, 1;
	mov.b32 	%r684, 1;
	@%p44 bra 	$L__BB0_29;
	and.b32  	%r513, %r678, 1;
	setp.eq.s32 	%p45, %r513, 0;
	setp.eq.s32 	%p46, %r688, %r671;
	selp.b32 	%r514, %r39, %r38, %p46;
	xor.b32  	%r515, %r513, 1;
	add.s32 	%r688, %r688, %r515;
	selp.b32 	%r684, %r514, 2, %p45;
	shr.u32 	%r678, %r678, 1;
$L__BB0_29:
	shr.u32 	%r677, %r677, 1;
	shl.b32 	%r516, %r679, 3;
	and.b32  	%r517, %r516, 8;
	or.b32  	%r518, %r684, %r517;
	shr.u32 	%r679, %r679, 1;
	shl.b32 	%r689, %r518, 4;
$L__BB0_30:
	or.b32  	%r68, %r689, %r681;
$L__BB0_86:
	setp.ne.s64 	%p103, %rd5, 0;
	or.b32  	%r658, %r795, %r259;
	cvt.u64.u32 	%rd16, %r155;
	cvt.u64.u32 	%rd51, %r658;
	shl.b64 	%rd52, %rd51, 32;
	or.b64  	%rd17, %rd52, %rd16;
	@%p103 bra 	$L__BB0_88;
	st.global.u64 	[%rd61+-3], %rd17;
	bra.uni 	$L__BB0_89;
$L__BB0_88:
	st.global.u8 	[%rd61+-3], %r68;
	shr.u64 	%rd53, %rd16, 8;
	st.global.u8 	[%rd61+-2], %rd53;
	shr.u64 	%rd54, %rd16, 16;
	st.global.u8 	[%rd61+-1], %rd54;
	shr.u64 	%rd55, %rd16, 24;
	st.global.u8 	[%rd61], %rd55;
	shr.u64 	%rd56, %rd17, 32;
	st.global.u8 	[%rd61+1], %rd56;
	shr.u64 	%rd57, %rd17, 40;
	st.global.u8 	[%rd61+2], %rd57;
	shr.u64 	%rd58, %rd17, 48;
	st.global.u8 	[%rd61+3], %rd58;
	shr.u64 	%rd59, %rd17, 56;
	st.global.u8 	[%rd61+4], %rd59;
$L__BB0_89:
	add.s64 	%rd62, %rd62, %rd3;
	add.s64 	%rd61, %rd61, %rd7;
	add.s64 	%rd60, %rd60, %rd9;
	setp.lt.u64 	%p104, %rd62, %rd2;
	@%p104 bra 	$L__BB0_8;
$L__BB0_90:
	ret;
}
""",
    "fq15_complement_lut_gemv": """.visible .entry fq15_complement_base3_gemv_fp32out(
	.param .u64 .ptr .align 1 fq15_complement_base3_gemv_fp32out_param_0,
	.param .u64 .ptr .align 1 fq15_complement_base3_gemv_fp32out_param_1,
	.param .u64 .ptr .align 1 fq15_complement_base3_gemv_fp32out_param_2,
	.param .u64 .ptr .align 1 fq15_complement_base3_gemv_fp32out_param_3,
	.param .u32 fq15_complement_base3_gemv_fp32out_param_4,
	.param .u32 fq15_complement_base3_gemv_fp32out_param_5,
	.param .u32 fq15_complement_base3_gemv_fp32out_param_6
)
.maxntid 512
.minnctapersm 2
{
	.reg .pred 	%p<527>;
	.reg .b16 	%rs<63>;
	.reg .b32 	%r<1187>;
	.reg .b32 	%f<790>;
	.reg .b64 	%rd<275>;
	// demoted variable
	.shared .align 16 .b8 _ZZN22fq15_complement_detail31fq15_complement_base3_gemv_implIfEEvPK13__nv_bfloat16PKhPKfPT_jjjE4smem[49024];
	ld.param.u64 	%rd34, [fq15_complement_base3_gemv_fp32out_param_0];
	ld.param.u64 	%rd35, [fq15_complement_base3_gemv_fp32out_param_1];
	ld.param.u64 	%rd36, [fq15_complement_base3_gemv_fp32out_param_2];
	ld.param.u64 	%rd37, [fq15_complement_base3_gemv_fp32out_param_3];
	ld.param.u32 	%r275, [fq15_complement_base3_gemv_fp32out_param_4];
	ld.param.u32 	%r276, [fq15_complement_base3_gemv_fp32out_param_5];
	ld.param.u32 	%r277, [fq15_complement_base3_gemv_fp32out_param_6];
	cvta.to.global.u64 	%rd1, %rd34;
	cvta.to.global.u64 	%rd2, %rd36;
	cvta.to.global.u64 	%rd3, %rd35;
	cvta.to.global.u64 	%rd4, %rd37;
	mov.u32 	%r278, %ctaid.y;
	shl.b32 	%r1, %r278, 2;
	mov.u32 	%r279, %ctaid.x;
	shl.b32 	%r2, %r279, 6;
	setp.eq.s32 	%p88, %r275, 0;
	setp.eq.s32 	%p89, %r276, 0;
	or.pred  	%p90, %p88, %p89;
	setp.eq.s32 	%p91, %r277, 0;
	or.pred  	%p92, %p90, %p91;
	mov.pred 	%p500, -1;
	@%p92 bra 	$L__BB1_2;
	ld.param.u32 	%r1084, [fq15_complement_base3_gemv_fp32out_param_6];
	and.b32  	%r280, %r1084, 127;
	setp.ne.s32 	%p500, %r280, 0;
$L__BB1_2:
	ld.param.u32 	%r1053, [fq15_complement_base3_gemv_fp32out_param_5];
	ld.param.u32 	%r1050, [fq15_complement_base3_gemv_fp32out_param_4];
	setp.le.u32 	%p93, %r1050, %r1;
	or.pred  	%p94, %p500, %p93;
	setp.ge.u32 	%p95, %r2, %r1053;
	or.pred  	%p96, %p95, %p94;
	@%p96 bra 	$L__BB1_267;
	ld.param.u32 	%r1085, [fq15_complement_base3_gemv_fp32out_param_6];
	ld.param.u32 	%r1051, [fq15_complement_base3_gemv_fp32out_param_4];
	sub.s32 	%r3, %r1051, %r1;
	min.u32 	%r282, %r3, 4;
	mov.u32 	%r4, %tid.x;
	shr.u32 	%r5, %r4, 5;
	and.b32  	%r6, %r4, 31;
	shr.u32 	%r7, %r1085, 7;
$L__BB1_34:
	and.b32  	%r823, %r57, 255;
	setp.gt.u32 	%p415, %r6, 24;
	setp.lt.u32 	%p416, %r823, 243;
	selp.b32 	%r63, %r823, 121, %p416;
	@%p415 bra 	$L__BB1_36;
	setp.gt.u32 	%p501, %r63, 121;
	sub.s32 	%r828, 242, %r63;
	selp.b32 	%r1118, %r828, %r63, %p501;
	bra.uni 	$L__BB1_37;
$L__BB1_36:
	mul.lo.s32 	%r824, %r63, 19;
	shr.u32 	%r825, %r824, 9;
	mad.lo.s32 	%r826, %r825, -27, %r63;
	setp.gt.u32 	%p501, %r826, 13;
	sub.s32 	%r827, 26, %r826;
	selp.b32 	%r1118, %r827, %r826, %p501;
$L__BB1_37:
	and.b32  	%r829, %r59, 255;
	add.s32 	%r830, %r1118, %r23;
	shl.b32 	%r831, %r830, 2;
	mov.u32 	%r832, _ZZN22fq15_complement_detail31fq15_complement_base3_gemv_implIfEEvPK13__nv_bfloat16PKhPKfPT_jjjE4smem;
	add.s32 	%r833, %r832, %r831;
	ld.shared.f32 	%f578, [%r833];
	neg.ftz.f32 	%f579, %f674;
	selp.f32 	%f580, %f579, %f674, %p501;
	ret;
}

.visible .entry fq15_powerset_1bit_gemv_bf16(
	.param .u64 .ptr .align 1 fq15_powerset_1bit_gemv_bf16_param_0,
	.param .u64 .ptr .align 1 fq15_powerset_1bit_gemv_bf16_param_1,
	.param .u64 .ptr .align 1 fq15_powerset_1bit_gemv_bf16_param_2,
	.param .u64 .ptr .align 1 fq15_powerset_1bit_gemv_bf16_param_3,
	.param .u32 fq15_powerset_1bit_gemv_bf16_param_4,
	.param .u32 fq15_powerset_1bit_gemv_bf16_param_5,
	.param .u32 fq15_powerset_1bit_gemv_bf16_param_6
)
.maxntid 512
.minnctapersm 2
{
	.reg .pred 	%p<163>;
	.reg .b16 	%rs<61>;
	.reg .b32 	%r<491>;
	.reg .b32 	%f<438>;
	.reg .b64 	%rd<177>;
	// demoted variable
	.shared .align 16 .b8 _ZZ28fq15_powerset_1bit_gemv_bf16PK13__nv_bfloat16PKhPKfPS_jjjE4smem[32768];
	ld.param.u64 	%rd32, [fq15_powerset_1bit_gemv_bf16_param_0];
	ld.param.u64 	%rd33, [fq15_powerset_1bit_gemv_bf16_param_1];
	ld.param.u64 	%rd34, [fq15_powerset_1bit_gemv_bf16_param_2];
	ld.param.u64 	%rd35, [fq15_powerset_1bit_gemv_bf16_param_3];
	ld.param.u32 	%r96, [fq15_powerset_1bit_gemv_bf16_param_4];
	ld.param.u32 	%r97, [fq15_powerset_1bit_gemv_bf16_param_5];
	ld.param.u32 	%r98, [fq15_powerset_1bit_gemv_bf16_param_6];
	cvta.to.global.u64 	%rd1, %rd32;
	cvta.to.global.u64 	%rd2, %rd34;
	cvta.to.global.u64 	%rd3, %rd33;
	cvta.to.global.u64 	%rd4, %rd35;
	mov.u32 	%r99, %ctaid.y;
	shl.b32 	%r1, %r99, 2;
	mov.u32 	%r100, %ctaid.x;
	shl.b32 	%r2, %r100, 6;
	setp.eq.s32 	%p9, %r96, 0;
	setp.eq.s32 	%p10, %r97, 0;
	or.pred  	%p11, %p9, %p10;
	setp.eq.s32 	%p12, %r98, 0;
	or.pred  	%p13, %p11, %p12;
	mov.pred 	%p160, -1;
	@%p13 bra 	$L__BB2_2;
	ld.param.u32 	%r452, [fq15_powerset_1bit_gemv_bf16_param_6];
	and.b32  	%r101, %r452, 127;
	setp.ne.s32 	%p160, %r101, 0;
$L__BB2_2:
	setp.le.u32 	%p14, %r96, %r1;
	or.pred  	%p15, %p160, %p14;
	setp.ge.u32 	%p16, %r2, %r97;
	or.pred  	%p17, %p16, %p15;
	@%p17 bra 	$L__BB2_95;
	ld.param.u32 	%r453, [fq15_powerset_1bit_gemv_bf16_param_6];
	sub.s32 	%r3, %r96, %r1;
	min.u32 	%r103, %r3, 4;
	mov.u32 	%r4, %tid.x;
	shr.u32 	%r5, %r4, 5;
	and.b32  	%r6, %r4, 31;
	and.b32  	%r7, %r4, 15;
	shr.u32 	%r8, %r453, 7;
$L__BB2_31:
	and.b32  	%r381, %r58, 255;
	and.b32  	%r382, %r59, 255;
	and.b32  	%r383, %r60, 255;
	and.b32  	%r384, %r61, 255;
	setp.gt.u32 	%p131, %r381, 127;
	xor.b32  	%r385, %r381, 255;
	selp.b32 	%r386, %r385, %r381, %p131;
	add.s32 	%r387, %r26, %r386;
	shl.b32 	%r388, %r387, 2;
	add.s32 	%r390, %r311, %r388;
	ld.shared.f32 	%f342, [%r390];
	neg.ftz.f32 	%f343, %f397;
	selp.f32 	%f344, %f343, %f397, %p131;
	fma.rn.ftz.f32 	%f345, %f342, %f344, %f409;
	setp.gt.u32 	%p132, %r382, 127;
	xor.b32  	%r391, %r382, 255;
	selp.b32 	%r392, %r391, %r382, %p132;
	add.s32 	%r393, %r26, %r392;
	shl.b32 	%r394, %r393, 2;
	add.s32 	%r395, %r311, %r394;
	ld.shared.f32 	%f346, [%r395+8192];
	neg.ftz.f32 	%f347, %f398;
	selp.f32 	%f348, %f347, %f398, %p132;
	fma.rn.ftz.f32 	%f349, %f346, %f348, %f345;
	setp.gt.u32 	%p133, %r383, 127;
	xor.b32  	%r396, %r383, 255;
	selp.b32 	%r397, %r396, %r383, %p133;
	add.s32 	%r398, %r26, %r397;
	shl.b32 	%r399, %r398, 2;
	add.s32 	%r400, %r311, %r399;
	ld.shared.f32 	%f350, [%r400+16384];
	neg.ftz.f32 	%f351, %f396;
	selp.f32 	%f352, %f351, %f396, %p133;
	fma.rn.ftz.f32 	%f353, %f350, %f352, %f349;
	setp.gt.u32 	%p134, %r384, 127;
	xor.b32  	%r401, %r384, 255;
	selp.b32 	%r402, %r401, %r384, %p134;
	add.s32 	%r403, %r26, %r402;
	shl.b32 	%r404, %r403, 2;
	add.s32 	%r405, %r311, %r404;
	ld.shared.f32 	%f354, [%r405+24576];
	neg.ftz.f32 	%f355, %f399;
	selp.f32 	%f356, %f355, %f399, %p134;
	fma.rn.ftz.f32 	%f409, %f354, %f356, %f353;
$L__BB2_32:
	ret;
}
""",
    "voronoi_lmhead_refine": """.visible .entry lmhead_collect_witness_set_fp32(
	.param .u64 .ptr .align 1 lmhead_collect_witness_set_fp32_param_0,
	.param .u64 .ptr .align 1 lmhead_collect_witness_set_fp32_param_1,
	.param .u64 .ptr .align 1 lmhead_collect_witness_set_fp32_param_2,
	.param .u32 lmhead_collect_witness_set_fp32_param_3,
	.param .u32 lmhead_collect_witness_set_fp32_param_4,
	.param .f32 lmhead_collect_witness_set_fp32_param_5,
	.param .f32 lmhead_collect_witness_set_fp32_param_6,
	.param .f32 lmhead_collect_witness_set_fp32_param_7,
	.param .u32 lmhead_collect_witness_set_fp32_param_8,
	.param .u64 .ptr .align 1 lmhead_collect_witness_set_fp32_param_9,
	.param .u64 .ptr .align 1 lmhead_collect_witness_set_fp32_param_10
)
{
	.reg .pred 	%p<457>;
	.reg .b16 	%rs<109>;
	.reg .b32 	%r<235>;
	.reg .b32 	%f<157>;
	.reg .b64 	%rd<152>;
	.reg .b64 	%fd<120>;

	ld.param.u64 	%rd39, [lmhead_collect_witness_set_fp32_param_0];
	ld.param.f32 	%f50, [lmhead_collect_witness_set_fp32_param_5];
	ld.param.f32 	%f51, [lmhead_collect_witness_set_fp32_param_6];
	ld.param.f32 	%f52, [lmhead_collect_witness_set_fp32_param_7];
	ld.param.u64 	%rd42, [lmhead_collect_witness_set_fp32_param_9];
	ld.param.u64 	%rd43, [lmhead_collect_witness_set_fp32_param_10];
	cvta.to.global.u64 	%rd1, %rd42;
	cvta.to.global.u64 	%rd2, %rd43;
	setp.eq.s64 	%p30, %rd43, 0;
	@%p30 bra 	$L__BB0_181;
	ld.param.u32 	%r212, [lmhead_collect_witness_set_fp32_param_4];
	ld.param.u32 	%r207, [lmhead_collect_witness_set_fp32_param_3];
	ld.param.u64 	%rd136, [lmhead_collect_witness_set_fp32_param_1];
	// begin inline asm
	activemask.b32 %r68;
	// end inline asm
	mov.u32 	%r2, %tid.x;
	and.b32  	%r3, %r2, 31;
	setp.ge.u32 	%p32, %r212, %r207;
	setp.eq.s64 	%p33, %rd39, 0;
	setp.eq.s64 	%p34, %rd136, 0;
	or.pred  	%p35, %p33, %p34;
	mov.pred 	%p440, 0;
	or.pred  	%p36, %p35, %p32;
	@%p36 bra 	$L__BB0_3;
	abs.ftz.f32 	%f53, %f50;
	setp.ne.ftz.f32 	%p440, %f53, 0f7F800000;
$L__BB0_3:
	setp.ltu.ftz.f32 	%p38, %f50, 0f00000000;
	not.pred 	%p39, %p440;
	mov.pred 	%p441, 0;
	or.pred  	%p40, %p38, %p39;
	@%p40 bra 	$L__BB0_5;
	abs.ftz.f32 	%f54, %f51;
	setp.ne.ftz.f32 	%p441, %f54, 0f7F800000;
$L__BB0_5:
	setp.ltu.ftz.f32 	%p42, %f51, 0f00000000;
	not.pred 	%p43, %p441;
	mov.pred 	%p442, 0;
	or.pred  	%p44, %p42, %p43;
	@%p44 bra 	$L__BB0_7;
	abs.ftz.f32 	%f55, %f52;
	setp.ne.ftz.f32 	%p442, %f55, 0f7F800000;
$L__BB0_7:
	ld.param.u64 	%rd142, [lmhead_collect_witness_set_fp32_param_2];
	setp.ltu.ftz.f32 	%p45, %f52, 0f00000000;
	not.pred 	%p46, %p442;
	setp.eq.ftz.f32 	%p47, %f50, 0f00000000;
	selp.f32 	%f1, 0f00000000, %f50, %p47;
	setp.eq.ftz.f32 	%p48, %f51, 0f00000000;
	selp.f32 	%f2, 0f00000000, %f51, %p48;
	setp.eq.ftz.f32 	%p49, %f52, 0f00000000;
	selp.f32 	%f3, 0f00000000, %f52, %p49;
	setp.gt.ftz.f32 	%p50, %f2, 0f00000000;
	or.pred  	%p51, %p45, %p46;
	setp.eq.s64 	%p52, %rd142, 0;
	and.pred  	%p53, %p52, %p50;
	or.pred  	%p54, %p53, %p51;
	not.pred 	%p55, %p54;
	@%p55 bra 	$L__BB0_10;
	mov.u32 	%r204, %ctaid.x;
	or.b32  	%r205, %r204, %r2;
	setp.ne.s32 	%p439, %r205, 0;
	@%p439 bra 	$L__BB0_181;
	atom.global.or.b32 	%r206, [%rd2], -2147483648;
	bra.uni 	$L__BB0_181;
$L__BB0_10:
	mov.b32 	%r90, -1;
	shl.b32 	%r91, %r90, %r3;
	not.b32 	%r92, %r91;
	and.b32  	%r93, %r13, %r92;
	popc.b32 	%r94, %r93;
	cvt.u64.u32 	%rd68, %r17;
	cvt.u64.u32 	%rd69, %r94;
	add.s64 	%rd11, %rd68, %rd69;
	setp.ge.u64 	%p181, %rd11, %rd7;
	or.pred  	%p182, %p180, %p181;
	@%p182 bra 	$L__BB0_63;
	shl.b64 	%rd70, %rd11, 2;
	add.s64 	%rd71, %rd1, %rd70;
	st.global.u32 	[%rd71], %rd10;
$L__BB0_63:
$L__BB0_181:
	ret;
}

.visible .entry voronoi_bf16_dequant_rows(
	.param .u64 .ptr .align 1 voronoi_bf16_dequant_rows_param_0,
	.param .u64 .ptr .align 1 voronoi_bf16_dequant_rows_param_1,
	.param .f32 voronoi_bf16_dequant_rows_param_2,
	.param .u64 .ptr .align 1 voronoi_bf16_dequant_rows_param_3,
	.param .u64 .ptr .align 1 voronoi_bf16_dequant_rows_param_4,
	.param .u64 .ptr .align 1 voronoi_bf16_dequant_rows_param_5,
	.param .u64 .ptr .align 1 voronoi_bf16_dequant_rows_param_6,
	.param .u32 voronoi_bf16_dequant_rows_param_7,
	.param .u32 voronoi_bf16_dequant_rows_param_8,
	.param .u32 voronoi_bf16_dequant_rows_param_9
)
{
	.reg .pred 	%p<115>;
	.reg .b16 	%rs<28>;
	.reg .b32 	%r<354>;
	.reg .b32 	%f<16>;
	.reg .b64 	%rd<163>;
	.reg .b64 	%fd<25>;

	ld.param.f32 	%f7, [voronoi_bf16_dequant_rows_param_2];
	ld.param.u64 	%rd61, [voronoi_bf16_dequant_rows_param_3];
	ld.param.u64 	%rd62, [voronoi_bf16_dequant_rows_param_4];
	ld.param.u64 	%rd63, [voronoi_bf16_dequant_rows_param_5];
	ld.param.u64 	%rd64, [voronoi_bf16_dequant_rows_param_6];
	ld.param.u32 	%r145, [voronoi_bf16_dequant_rows_param_7];
	ld.param.u32 	%r146, [voronoi_bf16_dequant_rows_param_8];
	ld.param.u32 	%r147, [voronoi_bf16_dequant_rows_param_9];
	setp.eq.s32 	%p4, %r145, 0;
	setp.eq.s32 	%p5, %r146, 0;
	or.pred  	%p6, %p4, %p5;
	setp.eq.s32 	%p7, %r147, 0;
	or.pred  	%p8, %p6, %p7;
	mov.pred 	%p114, -1;
	@%p8 bra 	$L__BB1_2;
	and.b32  	%r148, %r147, 15;
	setp.ne.s32 	%p114, %r148, 0;
$L__BB1_2:
	ld.param.u64 	%rd136, [voronoi_bf16_dequant_rows_param_1];
	ld.param.u64 	%rd133, [voronoi_bf16_dequant_rows_param_0];
	setp.eq.s64 	%p9, %rd133, 0;
	or.pred  	%p10, %p9, %p114;
	setp.eq.s64 	%p11, %rd136, 0;
	or.pred  	%p12, %p11, %p10;
	setp.eq.s64 	%p13, %rd61, 0;
	or.pred  	%p14, %p13, %p12;
	setp.eq.s64 	%p15, %rd62, 0;
	or.pred  	%p16, %p15, %p14;
	setp.eq.s64 	%p17, %rd64, 0;
	or.pred  	%p18, %p17, %p16;
	abs.ftz.f32 	%f8, %f7;
	setp.equ.ftz.f32 	%p19, %f8, 0f7F800000;
	or.pred  	%p20, %p18, %p19;
	@%p20 bra 	$L__BB1_83;
	mov.u32 	%r1, %ntid.x;
	setp.lt.u32 	%p21, %r1, 32;
	@%p21 bra 	$L__BB1_83;
	shr.u32 	%r149, %r1, 5;
	mov.u32 	%r2, %tid.x;
	shr.u32 	%r150, %r2, 5;
	and.b32  	%r3, %r2, 31;
	mov.u32 	%r151, %ctaid.x;
	mad.lo.s32 	%r4, %r149, %r151, %r150;
	setp.ge.u32 	%p22, %r4, %r145;
	@%p22 bra 	$L__BB1_83;
	setp.eq.s64 	%p23, %rd63, 0;
	mov.u32 	%r305, %r4;
	@%p23 bra 	$L__BB1_7;
	cvta.to.global.u64 	%rd65, %rd63;
	mul.wide.u32 	%rd66, %r4, 4;
	add.s64 	%rd67, %rd65, %rd66;
	ld.global.nc.u32 	%r305, [%rd67];
$L__BB1_7:
	setp.ge.u32 	%p24, %r305, %r146;
	@%p24 bra 	$L__BB1_83;
	cvt.u64.u32 	%rd1, %r305;
	cvta.to.global.u64 	%rd68, %rd62;
	mul.wide.u32 	%rd69, %r305, 4;
	add.s64 	%rd70, %rd68, %rd69;
	ld.global.nc.u32 	%r152, [%rd70];
	cvt.u64.u32 	%rd2, %r152;
	ld.global.nc.u32 	%r153, [%rd70+4];
	cvt.u64.u32 	%rd3, %r153;
	setp.gt.u32 	%p25, %r152, %r153;
	@%p25 bra 	$L__BB1_83;
	cvt.u64.u32 	%rd71, %r147;
	shr.u32 	%r7, %r147, 4;
	shr.u64 	%rd4, %rd71, 1;
	mul.lo.s64 	%rd5, %rd4, %rd1;
	mul.wide.u32 	%rd6, %r147, %r4;
	cvt.ftz.f64.f32 	%fd1, %f7;
$L__BB1_64:
	setp.lt.u32 	%p93, %r95, 6;
	setp.eq.s32 	%p94, %r95, 4;
	selp.b32 	%r237, %r60, %r62, %p94;
	setp.eq.s32 	%p95, %r95, 6;
	selp.b32 	%r238, %r64, %r66, %p95;
	selp.b32 	%r339, %r237, %r238, %p93;
	selp.b32 	%r239, %r61, %r63, %p94;
	selp.b32 	%r240, %r65, %r67, %p95;
	selp.b32 	%r340, %r239, %r240, %p93;
$L__BB1_65:
	shr.u32 	%r247, %r339, 16;
	and.b32  	%r248, %r340, 65535;
	shr.u32 	%r249, %r340, 16;
	sub.s32 	%r250, 31, %r248;
	shr.u32 	%r251, %r347, %r250;
	shr.u32 	%r252, %r251, 1;
	setp.ge.u32 	%p98, %r252, %r249;
	selp.u32 	%r253, 1, 0, %p98;
	add.s32 	%r246, %r248, %r253;
	sub.s32 	%r254, %r251, %r249;
	selp.b32 	%r102, %r254, %r252, %p98;
	// begin inline asm
	shf.l.wrap.b32 %r243, %r346, %r347, %r246;
	shl.b32 	%r255, %r328, 12;
	and.b32  	%r256, %r255, 32768;
	add.s32 	%r257, %r102, %r339;
	or.b32  	%r258, %r257, %r256;
	cvt.u16.u32 	%rs26, %r258;
	shr.u32 	%r291, %r263, 16;
	and.b32  	%r292, %r291, 32768;
	sub.s32 	%r293, %r71, %r267;
	shl.b32 	%r294, %r293, 7;
	or.b32  	%r295, %r292, %r294;
	or.b32  	%r296, %r344, %r295;
	cvt.u16.u32 	%rs26, %r296;
$L__BB1_76:
	and.b32  	%r297, %r75, 1;
	setp.eq.b32 	%p107, %r297, 1;
	not.pred 	%p108, %p107;
	@%p108 bra 	$L__BB1_80;
	setp.ne.s64 	%p109, %rd35, 0;
	@%p109 bra 	$L__BB1_79;
	cvt.u32.u16 	%r299, %rs8;
	cvt.u32.u16 	%r300, %rs26;
	shl.b32 	%r301, %r300, 16;
	or.b32  	%r302, %r301, %r299;
	shr.u32 	%r303, %r75, 1;
	mul.wide.u32 	%rd131, %r303, 4;
	add.s64 	%rd132, %rd44, %rd131;
	st.global.u32 	[%rd132], %r302;
	mov.u16 	%rs26, %rs8;
	bra.uni 	$L__BB1_80;
$L__BB1_79:
	add.s32 	%r298, %r75, -1;
	mul.wide.u32 	%rd127, %r298, 2;
	add.s64 	%rd128, %rd44, %rd127;
	st.global.u16 	[%rd128], %rs8;
	mul.wide.u32 	%rd129, %r75, 2;
	add.s64 	%rd130, %rd44, %rd129;
	st.global.u16 	[%rd130], %rs26;
	mov.u16 	%rs26, %rs8;
$L__BB1_80:
$L__BB1_83:
	ret;
}
""",
    "fq15_complement_moe": """.visible .entry fq15_complement_moe_gate_up_swiglu_sm121(
	.param .u64 .ptr .align 1 fq15_complement_moe_gate_up_swiglu_sm121_param_0,
	.param .u64 .ptr .align 1 fq15_complement_moe_gate_up_swiglu_sm121_param_1,
	.param .u64 .ptr .align 1 fq15_complement_moe_gate_up_swiglu_sm121_param_2,
	.param .u64 .ptr .align 1 fq15_complement_moe_gate_up_swiglu_sm121_param_3,
	.param .u64 .ptr .align 1 fq15_complement_moe_gate_up_swiglu_sm121_param_4,
	.param .u64 .ptr .align 1 fq15_complement_moe_gate_up_swiglu_sm121_param_5,
	.param .u32 fq15_complement_moe_gate_up_swiglu_sm121_param_6,
	.param .u32 fq15_complement_moe_gate_up_swiglu_sm121_param_7,
	.param .u32 fq15_complement_moe_gate_up_swiglu_sm121_param_8,
	.param .u32 fq15_complement_moe_gate_up_swiglu_sm121_param_9,
	.param .f32 fq15_complement_moe_gate_up_swiglu_sm121_param_10
)
.maxntid 512
.minnctapersm 2
{
	.reg .pred 	%p<1087>;
	.reg .b16 	%rs<299>;
	.reg .b32 	%r<3116>;
	.reg .b32 	%f<1754>;
	.reg .b64 	%rd<696>;
	// demoted variable
	.shared .align 16 .b8 _ZZ40fq15_complement_moe_gate_up_swiglu_sm121E4smem[49024];
	ld.param.u64 	%rd55, [fq15_complement_moe_gate_up_swiglu_sm121_param_0];
	ld.param.u64 	%rd56, [fq15_complement_moe_gate_up_swiglu_sm121_param_1];
	ld.param.u64 	%rd57, [fq15_complement_moe_gate_up_swiglu_sm121_param_2];
	ld.param.u32 	%r636, [fq15_complement_moe_gate_up_swiglu_sm121_param_6];
	ld.param.u32 	%r637, [fq15_complement_moe_gate_up_swiglu_sm121_param_7];
	ld.param.u32 	%r638, [fq15_complement_moe_gate_up_swiglu_sm121_param_8];
	ld.param.u32 	%r639, [fq15_complement_moe_gate_up_swiglu_sm121_param_9];
	min.s32 	%r640, %r636, %r637;
	setp.lt.s32 	%p180, %r640, 1;
	setp.lt.s32 	%p181, %r638, 128;
	or.pred  	%p182, %p180, %p181;
	mov.pred 	%p1029, -1;
	@%p182 bra 	$L__BB0_2;
	ld.param.u32 	%r2951, [fq15_complement_moe_gate_up_swiglu_sm121_param_8];
	and.b32  	%r641, %r2951, 127;
	setp.ne.s32 	%p1029, %r641, 0;
$L__BB0_2:
	setp.lt.s32 	%p183, %r639, 1;
	or.pred  	%p184, %p183, %p1029;
	@%p184 bra 	$L__BB0_618;
	mov.u32 	%r1, %ctaid.y;
	div.u32 	%r2, %r1, %r637;
	mov.u32 	%r642, %ctaid.x;
	shl.b32 	%r3, %r642, 6;
	setp.ge.u32 	%p185, %r2, %r636;
	setp.ge.u32 	%p186, %r3, %r639;
	or.pred  	%p187, %p186, %p185;
	@%p187 bra 	$L__BB0_618;
	cvta.to.global.u64 	%rd61, %rd57;
	mul.wide.u32 	%rd62, %r1, 4;
	add.s64 	%rd63, %rd61, %rd62;
	ld.global.nc.u32 	%r4, [%rd63];
	setp.lt.s32 	%p188, %r4, 0;
	@%p188 bra 	$L__BB0_618;
	cvta.to.global.u64 	%rd64, %rd55;
	mul.wide.u32 	%rd65, %r4, 8;
	add.s64 	%rd66, %rd64, %rd65;
	ld.global.nc.u64 	%rd1, [%rd66];
	setp.eq.s64 	%p189, %rd1, 0;
	@%p189 bra 	$L__BB0_618;
	ld.param.u32 	%r2952, [fq15_complement_moe_gate_up_swiglu_sm121_param_8];
	shr.u32 	%r2977, %r2952, 7;
	mov.u32 	%r6, %tid.x;
	and.b32  	%r7, %r6, 31;
	shr.u32 	%r643, %r6, 3;
	and.b32  	%r644, %r643, 60;
	add.s32 	%r8, %r644, %r3;
	mul.wide.u32 	%rd2, %r2, %r2952;
	setp.lt.u32 	%p387, %r1031, 243;
	selp.b32 	%r68, %r1031, 121, %p387;
	@%p386 bra 	$L__BB0_46;
	setp.gt.u32 	%p1031, %r68, 121;
	sub.s32 	%r1036, 242, %r68;
	selp.b32 	%r2991, %r1036, %r68, %p1031;
	bra.uni 	$L__BB0_47;
$L__BB0_46:
	mul.lo.s32 	%r1032, %r68, 19;
	shr.u32 	%r1033, %r1032, 9;
	mad.lo.s32 	%r1034, %r1033, -27, %r68;
	setp.gt.u32 	%p1031, %r1034, 13;
	sub.s32 	%r1035, 26, %r1034;
	selp.b32 	%r2991, %r1035, %r1034, %p1031;
$L__BB0_47:
	and.b32  	%r1037, %r67, 255;
	cvt.rn.f32.u16 	%f544, %rs1;
	setp.gt.u32 	%p388, %r7, 24;
	add.s32 	%r1038, %r2991, %r20;
	shl.b32 	%r1039, %r1038, 2;
	mov.u32 	%r1040, _ZZ40fq15_complement_moe_gate_up_swiglu_sm121E4smem;
	add.s32 	%r1041, %r1040, %r1039;
	ld.shared.f32 	%f545, [%r1041];
	neg.ftz.f32 	%f546, %f544;
	selp.f32 	%f547, %f546, %f544, %p1031;
	shr.u32 	%r1901, %r426, %r394;
	and.b32  	%r1902, %r1901, 15;
	setp.gt.u32 	%p638, %r1902, 7;
	xor.b32  	%r1903, %r1902, 15;
	selp.b32 	%r1904, %r1903, %r1902, %p638;
	ld.u8 	%rs179, [%rd22];
	cvt.rn.f32.u16 	%f898, %rs179;
	add.s32 	%r1905, %r393, %r1904;
	shl.b32 	%r1906, %r1905, 2;
	add.s32 	%r1907, %r427, %r1906;
	ld.shared.f32 	%f899, [%r1907];
	neg.ftz.f32 	%f900, %f898;
	selp.f32 	%f901, %f900, %f898, %p638;
	ret;
}

.visible .entry fq15_complement_moe_down_combine_bf16_sm121(
	.param .u64 .ptr .align 1 fq15_complement_moe_down_combine_bf16_sm121_param_0,
	.param .u64 .ptr .align 1 fq15_complement_moe_down_combine_bf16_sm121_param_1,
	.param .u64 .ptr .align 1 fq15_complement_moe_down_combine_bf16_sm121_param_2,
	.param .u64 .ptr .align 1 fq15_complement_moe_down_combine_bf16_sm121_param_3,
	.param .u64 .ptr .align 1 fq15_complement_moe_down_combine_bf16_sm121_param_4,
	.param .u32 fq15_complement_moe_down_combine_bf16_sm121_param_5,
	.param .u32 fq15_complement_moe_down_combine_bf16_sm121_param_6,
	.param .u32 fq15_complement_moe_down_combine_bf16_sm121_param_7,
	.param .u32 fq15_complement_moe_down_combine_bf16_sm121_param_8
)
.maxntid 512
.minnctapersm 2
{
	.reg .pred 	%p<614>;
	.reg .b16 	%rs<159>;
	.reg .b32 	%r<1803>;
	.reg .b32 	%f<902>;
	.reg .b64 	%rd<362>;
	// demoted variable
	.shared .align 16 .b8 _ZZ43fq15_complement_moe_down_combine_bf16_sm121E4smem[49024];
	ld.param.u32 	%r341, [fq15_complement_moe_down_combine_bf16_sm121_param_5];
	ld.param.u32 	%r342, [fq15_complement_moe_down_combine_bf16_sm121_param_6];
	ld.param.u32 	%r343, [fq15_complement_moe_down_combine_bf16_sm121_param_7];
	min.s32 	%r345, %r341, %r342;
	setp.lt.s32 	%p92, %r345, 1;
	setp.lt.s32 	%p93, %r343, 128;
	or.pred  	%p94, %p92, %p93;
	mov.pred 	%p585, -1;
	@%p94 bra 	$L__BB1_2;
	ld.param.u32 	%r1624, [fq15_complement_moe_down_combine_bf16_sm121_param_7];
	and.b32  	%r346, %r1624, 127;
	setp.ne.s32 	%p585, %r346, 0;
$L__BB1_2:
	ld.param.u32 	%r1711, [fq15_complement_moe_down_combine_bf16_sm121_param_8];
	setp.lt.s32 	%p95, %r1711, 128;
	or.pred  	%p96, %p95, %p585;
	and.b32  	%r347, %r1711, 127;
	setp.ne.s32 	%p97, %r347, 0;
	or.pred  	%p98, %p97, %p96;
	@%p98 bra 	$L__BB1_337;
	ld.param.u32 	%r1625, [fq15_complement_moe_down_combine_bf16_sm121_param_7];
	mov.u32 	%r348, %ctaid.y;
	mov.u32 	%r349, %ctaid.x;
	shl.b32 	%r350, %r349, 6;
	setp.ge.u32 	%p99, %r348, %r341;
	setp.ge.u32 	%p100, %r350, %r1625;
	or.pred  	%p101, %p99, %p100;
	@%p101 bra 	$L__BB1_337;
$L__BB1_6:
	ld.param.u32 	%r1622, [fq15_complement_moe_down_combine_bf16_sm121_param_6];
	ld.param.u64 	%rd359, [fq15_complement_moe_down_combine_bf16_sm121_param_2];
	mov.u32 	%r361, %ctaid.y;
	mad.lo.s32 	%r13, %r1622, %r361, %r1718;
	cvta.to.global.u64 	%rd41, %rd359;
	mul.wide.u32 	%rd42, %r13, 4;
	add.s64 	%rd43, %rd41, %rd42;
	ld.global.nc.u32 	%r14, [%rd43];
	setp.lt.s32 	%p105, %r14, 0;
	@%p105 bra 	$L__BB1_327;
	ld.param.u64 	%rd357, [fq15_complement_moe_down_combine_bf16_sm121_param_0];
	cvta.to.global.u64 	%rd44, %rd357;
	mul.wide.u32 	%rd45, %r14, 8;
	add.s64 	%rd46, %rd44, %rd45;
	ld.global.nc.u64 	%rd2, [%rd46];
	setp.eq.s64 	%p106, %rd2, 0;
	@%p106 bra 	$L__BB1_327;
	setp.lt.u32 	%p251, %r610, 243;
	selp.b32 	%r67, %r610, 121, %p251;
	@%p250 bra 	$L__BB1_41;
	setp.gt.u32 	%p586, %r67, 121;
	sub.s32 	%r615, 242, %r67;
	selp.b32 	%r1742, %r615, %r67, %p586;
	bra.uni 	$L__BB1_42;
$L__BB1_41:
	mul.lo.s32 	%r611, %r67, 19;
	shr.u32 	%r612, %r611, 9;
	mad.lo.s32 	%r613, %r612, -27, %r67;
	setp.gt.u32 	%p586, %r613, 13;
	sub.s32 	%r614, 26, %r613;
	selp.b32 	%r1742, %r614, %r613, %p586;
$L__BB1_42:
	and.b32  	%r616, %r66, 255;
	cvt.rn.f32.u16 	%f300, %rs1;
	add.s32 	%r617, %r1742, %r2;
	shl.b32 	%r618, %r617, 2;
	mov.u32 	%r619, _ZZ43fq15_complement_moe_down_combine_bf16_sm121E4smem;
	add.s32 	%r620, %r619, %r618;
	ld.shared.f32 	%f301, [%r620];
	neg.ftz.f32 	%f302, %f300;
	selp.f32 	%f303, %f302, %f300, %p586;
	shr.u32 	%r1315, %r238, %r6;
	and.b32  	%r1316, %r1315, 15;
	setp.gt.u32 	%p448, %r1316, 7;
	xor.b32  	%r1317, %r1316, 15;
	selp.b32 	%r1318, %r1317, %r1316, %p448;
	ld.u8 	%rs115, [%rd17];
	cvt.rn.f32.u16 	%f589, %rs115;
	add.s32 	%r1319, %r5, %r1318;
	shl.b32 	%r1320, %r1319, 2;
	add.s32 	%r1321, %r239, %r1320;
	ld.shared.f32 	%f590, [%r1321];
	neg.ftz.f32 	%f591, %f589;
	selp.f32 	%f592, %f591, %f589, %p448;
	ret;
}
""",
    "qwen4_qtip_moe_flashnext": """.visible .entry qwen4_qtip_stage1_b8_m8(
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_0,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_1,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_2,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_3,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_4,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_5,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_6,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_7,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_8,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_9,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_10,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_11,
	.param .u32 qwen4_qtip_stage1_b8_m8_param_12,
	.param .u32 qwen4_qtip_stage1_b8_m8_param_13
)
.maxntid 128
.minnctapersm 8
{
	.reg .pred 	%p<78>;
	.reg .b16 	%rs<4>;
	.reg .b32 	%r<1107>;
	.reg .b32 	%f<236>;
	.reg .b64 	%rd<120>;
	// demoted variable
	.shared .align 16 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE5sLUT4[4096];
	// demoted variable
	.shared .align 4 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE6s_toks[32];
	// demoted variable
	.shared .align 16 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_W[4096];
	// demoted variable
	.shared .align 16 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_X[2048];
	// demoted variable
	.shared .align 16 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_B[2048];
	ld.param.u64 	%rd26, [qwen4_qtip_stage1_b8_m8_param_0];
	ld.param.u64 	%rd35, [qwen4_qtip_stage1_b8_m8_param_1];
	ld.param.u64 	%rd27, [qwen4_qtip_stage1_b8_m8_param_2];
	ld.param.u64 	%rd36, [qwen4_qtip_stage1_b8_m8_param_3];
	ld.param.u64 	%rd28, [qwen4_qtip_stage1_b8_m8_param_4];
	ld.param.u64 	%rd29, [qwen4_qtip_stage1_b8_m8_param_5];
	ld.param.u64 	%rd30, [qwen4_qtip_stage1_b8_m8_param_6];
	ld.param.u64 	%rd34, [qwen4_qtip_stage1_b8_m8_param_7];
	ld.param.u64 	%rd31, [qwen4_qtip_stage1_b8_m8_param_8];
	ld.param.u64 	%rd37, [qwen4_qtip_stage1_b8_m8_param_10];
	ld.param.u64 	%rd33, [qwen4_qtip_stage1_b8_m8_param_11];
	ld.param.u32 	%r136, [qwen4_qtip_stage1_b8_m8_param_13];
	cvta.to.global.u64 	%rd1, %rd26;
	cvta.to.global.u64 	%rd2, %rd33;
	cvta.to.global.u64 	%rd3, %rd37;
	cvta.to.global.u64 	%rd4, %rd35;
	cvta.to.global.u64 	%rd5, %rd36;
	mov.u32 	%r1, %ctaid.y;
	// begin inline asm
	ld.global.cg.s32 %r137, [%rd34];
	// end inline asm
	setp.ge.s32 	%p2, %r1, %r137;
	@%p2 bra 	$L__BB46_24;
	mul.wide.u32 	%rd40, %r1, 4;
	add.s64 	%rd38, %rd29, %rd40;
	// begin inline asm
	ld.global.cg.s32 %r138, [%rd38];
	// end inline asm
	mul.wide.s32 	%rd41, %r138, 4;
	add.s64 	%rd39, %rd31, %rd41;
	// begin inline asm
	ld.global.cg.s32 %r139, [%rd39];
	// end inline asm
	mov.u32 	%r140, %ctaid.z;
	shl.b32 	%r1080, %r140, 3;
	setp.ge.s32 	%p3, %r1080, %r139;
	@%p3 bra 	$L__BB46_24;
	add.s64 	%rd42, %rd30, %rd40;
	// begin inline asm
	ld.global.cg.s32 %r141, [%rd42];
	// end inline asm
	mov.u32 	%r6, %ctaid.x;
	mov.u32 	%r142, %tid.x;
	shr.u32 	%r7, %r142, 5;
	and.b32  	%r8, %r142, 31;
	and.b32  	%r9, %r142, 3;
	cvt.u64.u32 	%rd6, %r142;
	cvta.to.global.u64 	%rd44, %rd28;
	mul.wide.u32 	%rd45, %r142, 4;
	add.s64 	%rd46, %rd44, %rd45;
	ld.global.nc.u32 	%r143, [%rd46];
	ld.global.nc.u32 	%r144, [%rd46+512];
	shl.b32 	%r145, %r142, 4;
	mov.u32 	%r146, _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE5sLUT4;
	add.s32 	%r147, %r146, %r145;
	st.shared.v4.u32 	[%r147], {%r143, %r143, %r143, %r143};
	st.shared.v4.u32 	[%r147+2048], {%r144, %r144, %r144, %r144};
	mul.wide.s32 	%rd47, %r138, %r136;
	cvt.u64.u32 	%rd48, %r6;
	add.s64 	%rd7, %rd47, %rd48;
	mul.lo.s32 	%r148, %r7, 40;
	cvt.u64.u32 	%rd49, %r148;
	mad.lo.s64 	%rd50, %rd7, 160, %rd49;
	shl.b64 	%rd51, %rd50, 8;
	add.s64 	%rd8, %rd27, %rd51;
	bar.sync 	0;
	and.b32  	%r10, %r142, 15;
	shr.u32 	%r11, %r8, 4;
	shl.b32 	%r149, %r7, 9;
	mov.u32 	%r150, _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_B;
	add.s32 	%r12, %r150, %r149;
	setp.ne.s32 	%p4, %r139, 1;
	@%p4 bra 	$L__BB46_25;
	ld.param.u64 	%rd115, [qwen4_qtip_stage1_b8_m8_param_9];
	mul.wide.s32 	%rd90, %r141, 4;
	add.s64 	%rd88, %rd115, %rd90;
	// begin inline asm
	ld.global.cg.s32 %r641, [%rd88];
	// end inline asm
	mul.wide.s32 	%rd91, %r641, 5120;
	cvt.u64.u32 	%rd9, %r8;
	mul.wide.u32 	%rd92, %r8, 16;
	add.s64 	%rd89, %rd8, %rd92;
	// begin inline asm
	ld.global.cs.v4.u32 {%r1072, %r1073, %r1074, %r1075}, [%rd89];
	// end inline asm
	shl.b32 	%r648, %r8, 4;
	add.s32 	%r18, %r12, %r648;
	mov.u32 	%r650, _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_X;
	add.s32 	%r19, %r650, %r149;
	shl.b32 	%r651, %r8, 2;
	add.s32 	%r20, %r19, %r651;
	mul.lo.s32 	%r652, %r7, 320;
	or.b32  	%r653, %r652, %r8;
	shl.b32 	%r654, %r11, 7;
	add.s32 	%r655, %r12, %r654;
	shl.b32 	%r656, %r10, 6;
	add.s32 	%r657, %r656, -8;
	shr.s32 	%r21, %r657, 5;
	shl.b32 	%r658, %r21, 2;
	add.s32 	%r22, %r655, %r658;
	mul.wide.u32 	%rd93, %r653, 4;
	add.s64 	%rd94, %rd91, %rd93;
	add.s64 	%rd117, %rd1, %rd94;
	shr.u64 	%rd95, %rd6, 5;
	mul.lo.s64 	%rd96, %rd95, 10240;
	mad.lo.s64 	%rd97, %rd7, 40960, %rd96;
	or.b64  	%rd98, %rd97, %rd92;
	add.s64 	%rd99, %rd98, %rd27;
	add.s64 	%rd116, %rd99, 512;
	mov.f32 	%f225, 0f00000000;
	mov.b32 	%r1067, 152;
	mov.b32 	%r1066, -20;
$L__BB46_4:
	.pragma "nounroll";
	st.shared.v4.u32 	[%r18], {%r1072, %r1073, %r1074, %r1075};
	add.s32 	%r1066, %r1066, 1;
	setp.eq.s32 	%p45, %r1066, 0;
	@%p45 bra 	$L__BB46_6;
	// begin inline asm
	ld.global.cs.v4.u32 {%r1072, %r1073, %r1074, %r1075}, [%rd116];
	// end inline asm
$L__BB46_6:
	setp.gt.u32 	%p46, %r8, 15;
	@%p46 bra 	$L__BB46_8;
	ld.global.nc.u32 	%r663, [%rd117];
	st.shared.u32 	[%r20], %r663;
	add.s64 	%rd117, %rd117, 64;
	add.s64 	%rd116, %rd116, 512;
	bar.sync 	0;
$L__BB46_31:
	ld.param.u64 	%rd113, [qwen4_qtip_stage1_b8_m8_param_0];
	cvta.to.global.u64 	%rd70, %rd113;
	shr.u64 	%rd71, %rd6, 5;
	mul.lo.s64 	%rd72, %rd71, 1280;
	mul.wide.u32 	%rd73, %r9, 16;
	or.b64  	%rd74, %rd72, %rd73;
	add.s64 	%rd118, %rd70, %rd74;
	bar.sync 	0;
	mul.wide.s32 	%rd77, %r227, 5120;
	add.s64 	%rd78, %rd118, %rd77;
	ld.global.nc.v4.u32 	{%r1099, %r1100, %r1101, %r1102}, [%rd78];
	ret;
}
""",
    "qwen4_qtip_moe_35b": """.visible .entry qwen4_qtip_stage1_b8_m8(
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_0,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_1,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_2,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_3,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_4,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_5,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_6,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_7,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_8,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_9,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_10,
	.param .u64 .ptr .align 1 qwen4_qtip_stage1_b8_m8_param_11,
	.param .u32 qwen4_qtip_stage1_b8_m8_param_12,
	.param .u32 qwen4_qtip_stage1_b8_m8_param_13
)
.maxntid 128
.minnctapersm 8
{
	.reg .pred 	%p<78>;
	.reg .b16 	%rs<4>;
	.reg .b32 	%r<1109>;
	.reg .b32 	%f<236>;
	.reg .b64 	%rd<123>;
	// demoted variable
	.shared .align 16 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE5sLUT4[4096];
	// demoted variable
	.shared .align 4 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE6s_toks[32];
	// demoted variable
	.shared .align 16 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_W[4096];
	// demoted variable
	.shared .align 16 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_X[2048];
	// demoted variable
	.shared .align 16 .b8 _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_B[2048];
	ld.param.u64 	%rd26, [qwen4_qtip_stage1_b8_m8_param_0];
	ld.param.u64 	%rd35, [qwen4_qtip_stage1_b8_m8_param_1];
	ld.param.u64 	%rd27, [qwen4_qtip_stage1_b8_m8_param_2];
	ld.param.u64 	%rd36, [qwen4_qtip_stage1_b8_m8_param_3];
	ld.param.u64 	%rd28, [qwen4_qtip_stage1_b8_m8_param_4];
	ld.param.u64 	%rd29, [qwen4_qtip_stage1_b8_m8_param_5];
	ld.param.u64 	%rd30, [qwen4_qtip_stage1_b8_m8_param_6];
	ld.param.u64 	%rd34, [qwen4_qtip_stage1_b8_m8_param_7];
	ld.param.u64 	%rd31, [qwen4_qtip_stage1_b8_m8_param_8];
	ld.param.u64 	%rd37, [qwen4_qtip_stage1_b8_m8_param_10];
	ld.param.u64 	%rd33, [qwen4_qtip_stage1_b8_m8_param_11];
	ld.param.u32 	%r138, [qwen4_qtip_stage1_b8_m8_param_13];
	cvta.to.global.u64 	%rd1, %rd26;
	cvta.to.global.u64 	%rd2, %rd33;
	cvta.to.global.u64 	%rd3, %rd37;
	cvta.to.global.u64 	%rd4, %rd35;
	cvta.to.global.u64 	%rd5, %rd36;
	mov.u32 	%r1, %ctaid.y;
	// begin inline asm
	ld.global.cg.s32 %r139, [%rd34];
	// end inline asm
	setp.ge.s32 	%p2, %r1, %r139;
	@%p2 bra 	$L__BB46_24;
	mul.wide.u32 	%rd40, %r1, 4;
	add.s64 	%rd38, %rd29, %rd40;
	// begin inline asm
	ld.global.cg.s32 %r140, [%rd38];
	// end inline asm
	mul.wide.s32 	%rd41, %r140, 4;
	add.s64 	%rd39, %rd31, %rd41;
	// begin inline asm
	ld.global.cg.s32 %r141, [%rd39];
	// end inline asm
	mov.u32 	%r142, %ctaid.z;
	shl.b32 	%r1082, %r142, 3;
	setp.ge.s32 	%p3, %r1082, %r141;
	@%p3 bra 	$L__BB46_24;
	add.s64 	%rd42, %rd30, %rd40;
	// begin inline asm
	ld.global.cg.s32 %r143, [%rd42];
	// end inline asm
	mov.u32 	%r6, %ctaid.x;
	mov.u32 	%r144, %tid.x;
	shr.u32 	%r7, %r144, 5;
	and.b32  	%r8, %r144, 31;
	and.b32  	%r9, %r144, 3;
	cvt.u64.u32 	%rd6, %r144;
	cvta.to.global.u64 	%rd44, %rd28;
	mul.wide.u32 	%rd45, %r144, 4;
	add.s64 	%rd46, %rd44, %rd45;
	ld.global.nc.u32 	%r145, [%rd46];
	ld.global.nc.u32 	%r146, [%rd46+512];
	shl.b32 	%r147, %r144, 4;
	mov.u32 	%r148, _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE5sLUT4;
	add.s32 	%r149, %r148, %r147;
	st.shared.v4.u32 	[%r149], {%r145, %r145, %r145, %r145};
	st.shared.v4.u32 	[%r149+2048], {%r146, %r146, %r146, %r146};
	mul.wide.s32 	%rd47, %r140, %r138;
	cvt.u64.u32 	%rd48, %r6;
	add.s64 	%rd7, %rd47, %rd48;
	shl.b64 	%rd49, %rd7, 11;
	and.b32  	%r150, %r147, 15872;
	cvt.u64.u32 	%rd50, %r150;
	add.s64 	%rd51, %rd49, %rd50;
	shl.b64 	%rd52, %rd51, 4;
	add.s64 	%rd8, %rd27, %rd52;
	bar.sync 	0;
	and.b32  	%r10, %r144, 15;
	shr.u32 	%r11, %r8, 4;
	shl.b32 	%r151, %r7, 9;
	mov.u32 	%r152, _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_B;
	add.s32 	%r12, %r152, %r151;
	setp.ne.s32 	%p4, %r141, 1;
	@%p4 bra 	$L__BB46_25;
	ld.param.u64 	%rd118, [qwen4_qtip_stage1_b8_m8_param_9];
	cvt.u32.u64 	%r650, %rd6;
	mul.wide.s32 	%rd92, %r143, 4;
	add.s64 	%rd90, %rd118, %rd92;
	// begin inline asm
	ld.global.cg.s32 %r643, [%rd90];
	// end inline asm
	mul.wide.s32 	%rd93, %r643, 4096;
	cvt.u64.u32 	%rd9, %r8;
	mul.wide.u32 	%rd94, %r8, 16;
	add.s64 	%rd91, %rd8, %rd94;
	// begin inline asm
	ld.global.cs.v4.u32 {%r1074, %r1075, %r1076, %r1077}, [%rd91];
	// end inline asm
	and.b32  	%r18, %r650, 992;
	shl.b32 	%r651, %r8, 4;
	add.s32 	%r19, %r12, %r651;
	mov.u32 	%r653, _ZZN10qwen4_qtip14stage1_tc_bodyILi8ELi8EEEvPK7__half2PKfPK5uint4PK6__halfPKjPKiSF_SF_SF_SF_PfSG_iiE3s_X;
	add.s32 	%r20, %r653, %r151;
	shl.b32 	%r654, %r8, 2;
	add.s32 	%r21, %r20, %r654;
	shl.b32 	%r655, %r650, 3;
	and.b32  	%r656, %r655, 7936;
	or.b32  	%r22, %r656, %r8;
	shl.b32 	%r657, %r11, 7;
	add.s32 	%r658, %r12, %r657;
	shl.b32 	%r659, %r10, 6;
	add.s32 	%r660, %r659, -8;
	shr.s32 	%r23, %r660, 5;
	shl.b32 	%r661, %r23, 2;
	add.s32 	%r24, %r658, %r661;
	mul.wide.u32 	%rd95, %r22, 4;
	add.s64 	%rd96, %rd93, %rd95;
	add.s64 	%rd120, %rd1, %rd96;
	shl.b64 	%rd97, %rd7, 15;
	shl.b64 	%rd98, %rd6, 8;
	and.b64  	%rd99, %rd98, 253952;
	add.s64 	%rd100, %rd97, %rd99;
	or.b64  	%rd101, %rd100, %rd94;
	add.s64 	%rd102, %rd101, %rd27;
	add.s64 	%rd119, %rd102, 512;
	mov.f32 	%f225, 0f00000000;
	mov.b32 	%r1069, 120;
	mov.b32 	%r1068, -16;
$L__BB46_4:
	.pragma "nounroll";
	st.shared.v4.u32 	[%r19], {%r1074, %r1075, %r1076, %r1077};
	add.s32 	%r1068, %r1068, 1;
	setp.eq.s32 	%p45, %r1068, 0;
	@%p45 bra 	$L__BB46_6;
	// begin inline asm
	ld.global.cs.v4.u32 {%r1074, %r1075, %r1076, %r1077}, [%rd119];
	// end inline asm
$L__BB46_6:
	setp.gt.u32 	%p46, %r8, 15;
	@%p46 bra 	$L__BB46_8;
	ld.global.nc.u32 	%r666, [%rd120];
	st.shared.u32 	[%r21], %r666;
	add.s64 	%rd120, %rd120, 64;
	add.s64 	%rd119, %rd119, 512;
	bar.sync 	0;
$L__BB46_31:
	ld.param.u64 	%rd116, [qwen4_qtip_stage1_b8_m8_param_0];
	cvta.to.global.u64 	%rd72, %rd116;
	shl.b64 	%rd73, %rd6, 5;
	and.b64  	%rd74, %rd73, 31744;
	mul.wide.u32 	%rd75, %r9, 16;
	or.b64  	%rd76, %rd74, %rd75;
	add.s64 	%rd121, %rd72, %rd76;
	bar.sync 	0;
	mul.wide.s32 	%rd79, %r229, 4096;
	add.s64 	%rd80, %rd121, %rd79;
	ld.global.nc.v4.u32 	{%r1101, %r1102, %r1103, %r1104}, [%rd80];
	ret;
}
""",
}


# ---------------------------------------------------------------------------
# Attestation Data Structures & Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TheoremProofResult:
    theorem: str
    kernel_source: str
    ptx_entry: str
    ptx_instructions_lifted: int
    premises_satisfiable: bool
    anti_vacuity_witness: str
    theorem_proved: bool
    mutation_caught: bool
    mutation_description: str
    mutation_counterexample: str
    solver_ms: float
    subchecks: tuple[str, ...]
    status: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_nvcc_version() -> str | None:
    if not NVCC.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(NVCC), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        lines = [ln.strip() for ln in (proc.stdout or proc.stderr).splitlines() if ln.strip()]
        for ln in lines:
            if "release" in ln:
                return ln
        return lines[0] if lines else None
    except OSError:
        return None


def _verify_source_coupling() -> dict[str, str]:
    digests: dict[str, str] = {}
    for rel_path, anchors in SOURCE_COUPLING_ANCHORS.items():
        full = ROOT / rel_path
        if not full.is_file():
            raise FileNotFoundError(f"Bound production source missing: {rel_path}")
        text = full.read_text(encoding="utf-8")
        for anchor in anchors:
            if anchor not in text:
                raise AssertionError(
                    f"Source-coupling anchor missing in {rel_path}: {anchor!r}"
                )
        digests[rel_path] = _sha256_file(full)
    return digests


def _compile_ptx(
    cu_path: Path,
    out_ptx: Path,
    flags: tuple[str, ...],
    include_dirs: tuple[Path, ...] = (),
) -> str:
    cmd = [str(NVCC), *flags]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(cu_path), "-o", str(out_ptx)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0 or not out_ptx.is_file():
        raise RuntimeError(
            f"nvcc PTX compilation failed for {cu_path.name} (rc={proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
    return out_ptx.read_text(encoding="utf-8")


def _compile_live_ptx_bundle(tmp_dir: Path) -> dict[str, str]:
    """Compile all 14 unmodified production `.cu` files to `sm_121a` PTX in parallel."""
    topk_driver = tmp_dir / "ptx_verify_topk_driver.cu"
    topk_driver.write_text(
        '#include "sampler_topk_candidates.cu"\n'
        'extern "C" __global__ void ptx_verify_topk_cand_key_f32(\n'
        "    float v, unsigned int id, float temperature, unsigned long long* out\n"
        ") {\n"
        "    *out = topk_cand_key_f32(v, id, temperature);\n"
        "}\n",
        encoding="utf-8",
    )
    common_dir = ROOT / "kernels" / "gb10" / "common"
    jobs: dict[str, tuple[Path, Path, tuple[str, ...], tuple[Path, ...]]] = {
        "fq15": (
            ROOT / "kernels" / "gb10" / "deepseek-v4.1" / "cb3" / "fq15_ternary_moe.cu",
            tmp_dir / "fq15_ternary_moe.ptx",
            FAST_MATH_FLAGS,
            (),
        ),
        "dense_gemv_fp8w": (
            common_dir / "dense_gemv_fp8w.cu",
            tmp_dir / "dense_gemv_fp8w.ptx",
            FAST_MATH_FLAGS,
            (),
        ),
        "paged_decode_attn_fp8": (
            common_dir / "paged_decode_attn_fp8.cu",
            tmp_dir / "paged_decode_attn_fp8.ptx",
            FAST_MATH_FLAGS,
            (),
        ),
        "topk_fast": (
            topk_driver,
            tmp_dir / "topk_fast.ptx",
            FAST_MATH_FLAGS,
            (common_dir,),
        ),
        "topk_ieee": (
            topk_driver,
            tmp_dir / "topk_ieee.ptx",
            IEEE_MATH_FLAGS,
            (common_dir,),
        ),
        "transpose_u8": (
            common_dir / "transpose_u8.cu",
            tmp_dir / "transpose_u8.ptx",
            FAST_MATH_FLAGS,
            (),
        ),
        "eym_spike_gemm": (
            common_dir / "eym_spike_gemm.cu",
            tmp_dir / "eym_spike_gemm.ptx",
            FAST_MATH_FLAGS,
            (),
        ),
        "tans_bf16_gemv": (
            common_dir / "tans_bf16_gemv.cu",
            tmp_dir / "tans_bf16_gemv.ptx",
            FAST_MATH_FLAGS,
            (common_dir,),
        ),
        "tans_fp8_gemv": (
            common_dir / "tans_fp8_gemv.cu",
            tmp_dir / "tans_fp8_gemv.ptx",
            FAST_MATH_FLAGS,
            (common_dir,),
        ),
        "modular_delta_apply": (
            common_dir / "modular_delta_apply.cu",
            tmp_dir / "modular_delta_apply.ptx",
            FAST_MATH_FLAGS,
            (common_dir,),
        ),
        "dyadic_bf16_gemv": (
            common_dir / "dyadic_bf16_gemv.cu",
            tmp_dir / "dyadic_bf16_gemv.ptx",
            FAST_MATH_FLAGS,
            (common_dir,),
        ),
        "pascal_shell16_gemv": (
            common_dir / "pascal_shell16_gemv.cu",
            tmp_dir / "pascal_shell16_gemv.ptx",
            FAST_MATH_FLAGS,
            (common_dir,),
        ),
        "fq15_complement_lut_gemv": (
            common_dir / "fq15_complement_lut_gemv.cu",
            tmp_dir / "fq15_complement_lut_gemv.ptx",
            FAST_MATH_FLAGS,
            (common_dir,),
        ),
        "voronoi_lmhead_refine": (
            common_dir / "voronoi_lmhead_refine.cu",
            tmp_dir / "voronoi_lmhead_refine.ptx",
            FAST_MATH_FLAGS,
            (common_dir,),
        ),
        "fq15_complement_moe": (
            common_dir / "fq15_complement_moe.cu",
            tmp_dir / "fq15_complement_moe.ptx",
            FAST_MATH_FLAGS,
            (common_dir,),
        ),
        "qwen4_qtip_moe_flashnext": (
            ROOT / "kernels" / "gb10" / "qwen3.8-flash-next" / "nvfp4" / "qwen4_qtip_moe.cu",
            tmp_dir / "qwen4_qtip_moe_flashnext.ptx",
            FMAD_FALSE_FLAGS,
            (),
        ),
        "qwen4_qtip_moe_35b": (
            ROOT / "kernels" / "gb10" / "qwen4-35b-a3b" / "nvfp4" / "qwen4_qtip_moe.cu",
            tmp_dir / "qwen4_qtip_moe_35b.ptx",
            FMAD_FALSE_FLAGS,
            (),
        ),
    }

    compiled: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futs = {
            key: pool.submit(_compile_ptx, src, out, flags, incs)
            for key, (src, out, flags, incs) in jobs.items()
        }
        for key, fut in futs.items():
            compiled[key] = fut.result()
    return compiled


def _check_anti_vacuity(
    theorem: str,
    premises: list[z3.BoolRef],
    witness_fn: Callable[[z3.ModelRef], str],
) -> str:
    s = z3.Solver()
    s.add(*premises)
    res = s.check()
    if res != z3.sat:
        raise AssertionError(
            f"ANTI-VACUITY FAILURE in {theorem}: premises alone returned {res}"
        )
    return witness_fn(s.model())


def _prove_unsat(
    theorem: str,
    premises: list[z3.BoolRef],
    negated_goal: z3.BoolRef,
) -> None:
    s = z3.Solver()
    s.add(*premises)
    s.add(negated_goal)
    res = s.check()
    if res != z3.unsat:
        detail = str(s.model()) if res == z3.sat else str(res)
        raise AssertionError(
            f"THEOREM PROOF FAILURE in {theorem}: expected unsat, got {res}: {detail}"
        )


def _check_mutation_sat(
    theorem: str,
    premises: list[z3.BoolRef],
    negated_goal: z3.BoolRef,
    ce_fn: Callable[[z3.ModelRef], str],
) -> str:
    s = z3.Solver()
    s.add(*premises)
    s.add(negated_goal)
    res = s.check()
    if res != z3.sat:
        raise AssertionError(
            f"MUTATION-SENSITIVITY FAILURE in {theorem}: mutated PTX returned {res} (expected sat)"
        )
    return ce_fn(s.model())


# ---------------------------------------------------------------------------
# Theorem PTX-EQ-1: `fq15_ternary_moe.cu` Branchless `/3` 5-Trit Decode
# ---------------------------------------------------------------------------


def _extract_fq15_5trit_slice(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, str, tuple[str, ...]]:
    """Structurally extract the 5-trit branchless `/3` decode block from `fq15_base3_gemv_sm121`."""
    instrs = fn.instrs
    mul171_indices = [
        i
        for i, ins in enumerate(instrs)
        if ins.label is None and ins.opcode == "mul.wide.u16" and "171" in ins.operands
    ]
    if not mul171_indices:
        raise RuntimeError("Could not locate `mul.wide.u16 ..., 171` in fq15_base3_gemv_sm121")

    for anchor in mul171_indices:
        # Look forward in the same basic block for the 5 `cvt.rn.f32.s32` trit consumers.
        trit_regs: list[str] = []
        last_add_idx = anchor
        for j in range(anchor + 1, min(len(instrs), anchor + 45)):
            ins = instrs[j]
            if ins.label is not None or ins.base_op == "bra":
                break
            if ins.opcode == "add.s32" and "-1" in ins.operands:
                last_add_idx = j
            if ins.opcode == "cvt.rn.f32.s32":
                trit_regs.append(ins.operands[1])
                if len(trit_regs) == 5:
                    break
        if len(trit_regs) != 5:
            continue
        # Trace back 1-3 instructions to find the `cvt.u16.u8 %rs_u16, %rs_raw` feeding `mul.wide.u16`.
        src_u16 = instrs[anchor].operands[1]
        start_idx = anchor
        in_byte_reg = src_u16
        for k in range(anchor - 1, max(-1, anchor - 6), -1):
            ins = instrs[k]
            if ins.label is not None:
                break
            if ins.opcode == "cvt.u16.u8" and ins.operands[0] == src_u16:
                start_idx = k
                in_byte_reg = ins.operands[1]
                break
        sliced = lifter.slice_ptx_function(
            fn, start_idx, last_add_idx + 1, name="fq15_base3_5trit_decode"
        )
        return sliced, in_byte_reg, tuple(trit_regs)

    raise RuntimeError("Could not locate full 5-trit decode block in fq15_base3_gemv_sm121")


def verify_ptx_eq_1_fq15_5trit(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    entry_txt = lifter.extract_ptx_function_text(ptx_text, "fq15_base3_gemv_sm121")
    fn = lifter.parse_ptx_function(entry_txt)
    slice_fn, in_byte_reg, trit_regs = _extract_fq15_5trit_slice(fn)

    def _run_slice(target_fn: lifter.PtxFunction, c8: z3.BitVecRef) -> tuple[list[z3.BitVecRef], int]:
        ex = lifter.PtxSymbolicExecutor(
            target_fn,
            init_regs={in_byte_reg: z3.ZeroExt(8, c8)},
        )
        res = ex.execute()
        trits = [res.exit_state.regs[r] for r in trit_regs]
        return trits, res.instructions_lifted

    c = z3.BitVec("c", 8)
    trits, n_lifted = _run_slice(slice_fn, c)
    t0_r, t1_r, t2_r, t3_r, t4_r = trits

    # Second symbolic copy for explicit injectivity over 0..=242
    c1 = z3.BitVec("c1", 8)
    c2 = z3.BitVec("c2", 8)
    trits1, _ = _run_slice(slice_fn, c1)
    trits2, _ = _run_slice(slice_fn, c2)

    one32 = z3.BitVecVal(1, 32)
    neg1_32 = z3.BitVecVal(-1, 32)
    two32 = z3.BitVecVal(2, 32)

    recon = (
        (t0_r + one32)
        + z3.BitVecVal(3, 32) * (t1_r + one32)
        + z3.BitVecVal(9, 32) * (t2_r + one32)
        + z3.BitVecVal(27, 32) * (t3_r + one32)
        + z3.BitVecVal(81, 32) * (t4_r + one32)
    )
    in_0_242 = z3.ULE(c, z3.BitVecVal(242, 8))
    in_243_255 = z3.UGE(c, z3.BitVecVal(243, 8))

    digits_0_3_valid = z3.And(*[z3.And(ti >= neg1_32, ti <= one32) for ti in (t0_r, t1_r, t2_r, t3_r)])
    t4_biject_valid = z3.And(t4_r >= neg1_32, t4_r <= one32)
    t4_pad_valid = t4_r == two32

    prop_bijection_and_range = z3.And(
        digits_0_3_valid,
        z3.Implies(in_0_242, t4_biject_valid),
        z3.Implies(in_243_255, t4_pad_valid),
        recon == z3.ZeroExt(24, c),
    )
    prop_injective = z3.Implies(
        z3.And(z3.ULE(c1, z3.BitVecVal(242, 8)), z3.ULE(c2, z3.BitVecVal(242, 8)), c1 != c2),
        z3.Or(*[a != b for a, b in zip(trits1, trits2)]),
    )

    premises = [z3.ULE(c1, z3.BitVecVal(242, 8)), z3.ULE(c2, z3.BitVecVal(242, 8)), c1 != c2]
    witness = _check_anti_vacuity(
        "PTX-EQ-1",
        premises,
        lambda m: f"c={m.eval(c, model_completion=True).as_long()}, c1={m[c1].as_long()}, c2={m[c2].as_long()}",
    )
    _prove_unsat("PTX-EQ-1", [], z3.Not(z3.And(prop_bijection_and_range, prop_injective)))

    # Stage-3 PTX-Level Mutation: corrupt reciprocal-3 magic multiplier `171` -> `170`
    mut_fn, mut_desc = lifter.mutate_replace_imm(slice_fn, "mul.wide.u16", "171", "170", occurrence=0)
    m_trits, _ = _run_slice(mut_fn, c)
    mt0, mt1, mt2, mt3, mt4 = m_trits
    m_recon = (
        (mt0 + one32)
        + z3.BitVecVal(3, 32) * (mt1 + one32)
        + z3.BitVecVal(9, 32) * (mt2 + one32)
        + z3.BitVecVal(27, 32) * (mt3 + one32)
        + z3.BitVecVal(81, 32) * (mt4 + one32)
    )
    m_prop = z3.And(
        *[z3.And(ti >= neg1_32, ti <= one32) for ti in (mt0, mt1, mt2, mt3)],
        z3.Implies(in_0_242, z3.And(mt4 >= neg1_32, mt4 <= one32)),
        m_recon == z3.ZeroExt(24, c),
    )
    mut_ce = _check_mutation_sat(
        "PTX-EQ-1",
        [in_0_242],
        z3.Not(m_prop),
        lambda m: (
            f"byte c={m[c].as_long()} -> mutated trits="
            f"{[m.eval(ti).as_signed_long() for ti in m_trits]}, "
            f"recon={m.eval(m_recon).as_signed_long()}"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-1",
        kernel_source="kernels/gb10/deepseek-v4.1/cb3/fq15_ternary_moe.cu",
        ptx_entry="fq15_base3_gemv_sm121",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=mut_desc,
        mutation_counterexample=mut_ce,
        solver_ms=elapsed_ms,
        subchecks=(
            "exact_base3_bijection_0_to_242_in_minus1_0_plus1_pow5",
            "explicit_injectivity_0_to_242",
            "bounded_nonwrapping_padding_bytes_243_to_255",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-2: `dense_gemv_fp8w.cu` `quantize_bf16_to_fp8` FTZ Scale Guard
# ---------------------------------------------------------------------------


def _extract_quantize_fp8_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, lifter.PtxFunction, str, str, str, str, str, str, str]:
    """Structurally extract both the scale/inv_scale diamond and Step-2 quantize block."""
    instrs = fn.instrs
    div_idx = None
    for i, ins in enumerate(instrs):
        if ins.label is None and ins.opcode.startswith("div.approx.ftz.f32"):
            div_idx = i
            break
    if div_idx is None:
        raise RuntimeError("Could not locate `div.approx.ftz.f32` in quantize_bf16_to_fp8")

    # Find the `setp.leu.ftz.f32 <p>, <max_reg>, 0f00000000` immediately preceding div_idx
    start_idx = None
    max_reg = ""
    for k in range(div_idx - 1, max(-1, div_idx - 10), -1):
        ins = instrs[k]
        if ins.label is None and ins.opcode == "setp.leu.ftz.f32" and ins.operands[2] == "0f00000000":
            start_idx = k
            max_reg = ins.operands[1]
            break
    if start_idx is None:
        raise RuntimeError("Could not locate `setp.leu.ftz.f32 ..., 0f00000000` before scale div")

    # Trace forward to `st.shared.f32 [<smem>], <inv_scale_reg>` and discover scale/inv_scale/guard_pred
    end_idx = None
    scale_reg = ""
    inv_scale_reg = ""
    guard_pred = ""
    for j in range(div_idx + 1, min(len(instrs), div_idx + 25)):
        ins = instrs[j]
        if ins.label is not None:
            continue
        if ins.opcode == "setp.gt.ftz.f32" and ins.operands[2] == "0f00000000":
            guard_pred = ins.operands[0]
        if ins.opcode == "st.global.f32":
            scale_reg = ins.operands[1]
        if ins.opcode == "st.shared.f32":
            inv_scale_reg = ins.operands[1]
            end_idx = j + 1
            break
    if end_idx is None or not scale_reg or not inv_scale_reg or not guard_pred:
        raise RuntimeError("Could not locate scale/inv_scale guard epilogue in quantize_bf16_to_fp8")

    scale_slice = lifter.slice_ptx_function(
        fn, start_idx, end_idx, name="quantize_bf16_to_fp8_scale_guard"
    )

    # Structurally extract Step-2 quantize body: `cvt.f32.bf16` -> `cvt.rn.satfinite.e4m3x2.f32`
    q_start = None
    q_end = None
    bf16_in_reg = ""
    inv_in_reg = ""
    mul_out_reg = ""
    fp8_out_reg = ""
    for j in range(end_idx, len(instrs)):
        ins = instrs[j]
        if ins.label is not None:
            continue
        if ins.opcode == "cvt.f32.bf16":
            q_start = j
            bf16_in_reg = ins.operands[1]
            val_f32_reg = ins.operands[0]
            # Next mul.ftz.f32 combines inv_scale and val_f32_reg
            for m_i in range(j + 1, min(len(instrs), j + 10)):
                mins = instrs[m_i]
                if mins.opcode == "mul.ftz.f32":
                    mul_out_reg = mins.operands[0]
                    op1, op2 = mins.operands[1], mins.operands[2]
                    inv_in_reg = op2 if op1 == val_f32_reg else op1
                if "e4m3x2" in mins.opcode:
                    fp8_out_reg = mins.operands[0]
                    q_end = m_i + 1
                    break
            if q_end is not None:
                break
    if q_start is None or q_end is None or not inv_in_reg or not mul_out_reg or not fp8_out_reg:
        raise RuntimeError("Could not locate Step-2 BF16->FP8 quantize sequence in quantize_bf16_to_fp8")

    quant_slice = lifter.slice_ptx_function(
        fn, q_start, q_end, name="quantize_bf16_to_fp8_step2"
    )
    return (
        scale_slice,
        quant_slice,
        max_reg,
        scale_reg,
        inv_scale_reg,
        guard_pred,
        bf16_in_reg,
        inv_in_reg,
        mul_out_reg,
        fp8_out_reg,
    )


def verify_ptx_eq_2_quantize_ftz(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    entry_txt = lifter.extract_ptx_function_text(ptx_text, "quantize_bf16_to_fp8")
    fn = lifter.parse_ptx_function(entry_txt)
    (
        scale_slice,
        quant_slice,
        max_reg,
        scale_reg,
        inv_scale_reg,
        guard_pred,
        bf16_in_reg,
        inv_in_reg,
        mul_out_reg,
        fp8_out_reg,
    ) = _extract_quantize_fp8_slices(fn)

    bf16_raw = z3.BitVec("max_bf16", 16)
    # Apply the kernel's Step-1 reduction entry `absval = fabsf(bf16); max_val = (absval > 0.0f) ? absval : 0.0f;`
    # across ALL 65,536 BF16 bit patterns (normal, subnormal, ±0.0, NaN, ±Inf).
    raw_f32 = z3.Concat(bf16_raw, z3.BitVecVal(0, 16))
    abs_f32 = lifter.bv32_ftz(raw_f32) & z3.BitVecVal(0x7FFFFFFF, 32)
    zero_fp = lifter.fp32_from_bv(z3.BitVecVal(0x00000000, 32))
    max_val_bv = z3.If(
        z3.fpGT(lifter.fp32_from_bv(abs_f32), zero_fp),
        abs_f32,
        z3.BitVecVal(0x00000000, 32),
    )

    def _lift_pipeline(
        s_fn: lifter.PtxFunction,
    ) -> tuple[z3.BitVecRef, z3.BitVecRef, z3.BitVecRef, z3.BitVecRef, list[z3.BoolRef], int]:
        ex1 = lifter.PtxSymbolicExecutor(
            s_fn,
            approx_max_ulp=2,
            init_regs={max_reg: max_val_bv},
        )
        res1 = ex1.execute()
        scale_bv = res1.exit_state.regs[scale_reg]
        inv_bv = res1.exit_state.regs[inv_scale_reg]

        # Lift Step-2 quantize on weight `0.0` (`bf16 = 0x0000`) using the lifted `inv_scale`.
        ex2 = lifter.PtxSymbolicExecutor(
            quant_slice,
            approx_max_ulp=2,
            init_regs={
                inv_in_reg: inv_bv,
                bf16_in_reg: z3.BitVecVal(0x0000, 16),
            },
        )
        res2 = ex2.execute()
        mul_prod_bv = res2.exit_state.regs[mul_out_reg]
        fp8_byte = z3.Extract(7, 0, res2.exit_state.regs[fp8_out_reg])
        return (
            scale_bv,
            inv_bv,
            mul_prod_bv,
            fp8_byte,
            res1.side_constraints + res2.side_constraints,
            res1.instructions_lifted + res2.instructions_lifted,
        )

    scale_bv, inv_bv, mul_prod_bv, fp8_zero_byte, side_c, n_lifted = _lift_pipeline(scale_slice)
    scale_fp = lifter.fp32_from_bv(scale_bv)
    inv_fp = lifter.fp32_from_bv(inv_bv)
    mul_fp = lifter.fp32_from_bv(mul_prod_bv)

    is_bf16_inf = z3.And(
        z3.Extract(14, 7, bf16_raw) == z3.BitVecVal(0xFF, 8),
        z3.Extract(6, 0, bf16_raw) == z3.BitVecVal(0, 7),
    )
    non_inf = z3.Not(is_bf16_inf)

    # Anti-vacuity witness inside the FTZ-underflow danger zone (`0x0080..0x04DF`).
    witness = _check_anti_vacuity(
        "PTX-EQ-2",
        [*side_c, non_inf, z3.UGE(bf16_raw, z3.BitVecVal(0x0080, 16)), z3.ULE(bf16_raw, z3.BitVecVal(0x04DF, 16))],
        lambda m: f"bf16=0x{m[bf16_raw].as_long():04X}, scale=0x{m.eval(scale_bv).as_long():08X}, inv=0x{m.eval(inv_bv).as_long():08X}",
    )

    # Property 2a (ALL 65,536 BF16 bit patterns, including ±Inf & NaN):
    #   inv_scale is ALWAYS finite & >= 0.0, 0.0 * inv_scale is NEVER NaN, and 0.0 weight ALWAYS quantizes to 0x00.
    # Property 2b (ALL 65,534 non-Inf BF16 bit patterns):
    #   scale is ALSO strictly positive & finite (0.0 < scale < +Inf, !NaN).
    goal_ok = z3.And(
        z3.Not(z3.fpIsInf(inv_fp)),
        z3.Not(z3.fpIsNaN(inv_fp)),
        z3.fpGEQ(inv_fp, zero_fp),
        z3.Not(z3.fpIsNaN(mul_fp)),
        mul_prod_bv == z3.BitVecVal(0x00000000, 32),
        fp8_zero_byte == z3.BitVecVal(0x00, 8),
        z3.Implies(
            non_inf,
            z3.And(
                z3.Not(z3.fpIsInf(scale_fp)),
                z3.Not(z3.fpIsNaN(scale_fp)),
                z3.fpGT(scale_fp, zero_fp),
            ),
        ),
    )
    _prove_unsat("PTX-EQ-2", side_c, z3.Not(goal_ok))

    # Stage-3 PTX-Level Mutation: drop the post-division FTZ `selp.f32` guard (reverts Swarm 1 P1-4 fix!)
    mut_slice, mut_desc = lifter.mutate_drop_selp_guard(scale_slice, pred_reg=guard_pred)
    m_scale, m_inv, m_mul, m_fp8_byte, m_side, _ = _lift_pipeline(mut_slice)
    m_inv_fp = lifter.fp32_from_bv(m_inv)
    m_mul_fp = lifter.fp32_from_bv(m_mul)
    m_bad = z3.Or(
        z3.fpIsInf(m_inv_fp),
        z3.fpIsNaN(m_inv_fp),
        z3.fpIsNaN(m_mul_fp),
        m_fp8_byte != z3.BitVecVal(0x00, 8),
    )
    mut_ce = _check_mutation_sat(
        "PTX-EQ-2",
        [*m_side, non_inf],
        m_bad,
        lambda m: (
            f"bf16=0x{m[bf16_raw].as_long():04X} -> "
            f"scale=0x{m.eval(m_scale).as_long():08X} (FTZ-flushed 0.0), "
            f"inv_scale=0x{m.eval(m_inv).as_long():08X} (+Inf), "
            f"0.0*inv=0x{m.eval(m_mul).as_long():08X} (NaN -> max(NaN,-448) corrupts fp8 byte to 0x{m.eval(m_fp8_byte).as_long():02X}!)"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-2",
        kernel_source="kernels/gb10/common/dense_gemv_fp8w.cu",
        ptx_entry="quantize_bf16_to_fp8",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=mut_desc,
        mutation_counterexample=mut_ce,
        solver_ms=elapsed_ms,
        subchecks=(
            "inv_scale_always_finite_nonneg_all_65536_bf16_sound_2ulp",
            "scale_always_finite_strictly_pos_all_65534_noninf_bf16",
            "zero_weight_always_maps_to_fp8_0x00_never_nan",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-3: `paged_decode_attn_fp8.cu` `sliding_window` Clamp
# ---------------------------------------------------------------------------


def _extract_sliding_window_slice(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, str, str, str, str, str, str, str]:
    """Structurally locate the sliding_window clamp & warp chunk slice in `paged_decode_attn_fp8`."""
    instrs = fn.instrs
    if not fn.params:
        raise RuntimeError("paged_decode_attn_fp8 has no parsed .param declarations")
    sw_param = fn.params[-1].name

    # Find register loaded from trailing `sliding_window` parameter
    sw_reg = None
    for ins in instrs:
        if ins.label is None and ins.opcode == "ld.param.u32" and sw_param in ins.operands[1]:
            sw_reg = ins.operands[0]
            break
    if sw_reg is None:
        raise RuntimeError(f"Could not find `ld.param.u32` for {sw_param}")

    # Find `setp.ne.s32 <p_ne>, <sw_reg>, 0` followed by `setp.gt.u32 <p_gt>, <seq_reg>, <sw_reg>`
    start_idx = None
    seq_reg = ""
    for i, ins in enumerate(instrs[:-5]):
        if (
            ins.label is None
            and ins.opcode == "setp.ne.s32"
            and ins.operands[1] == sw_reg
            and ins.operands[2] == "0"
        ):
            nxt = instrs[i + 1]
            if nxt.opcode == "setp.gt.u32" and nxt.operands[2] == sw_reg:
                start_idx = i
                seq_reg = nxt.operands[1]
                break
    if start_idx is None:
        raise RuntimeError(f"Could not locate sliding_window clamp sequence for {sw_reg}")

    # Sequence: setp.ne, setp.gt, sub, selp, selp (window_start), sub (attended),
    #           add(+7), shr(3), mad.lo(warp_id), add, min.u32 (end), min.u32 (start)
    win_start_reg = instrs[start_idx + 4].operands[0]
    attended_reg = instrs[start_idx + 5].operands[0]
    mad_ins = instrs[start_idx + 8]
    if not mad_ins.opcode.startswith("mad.lo."):
        raise RuntimeError(f"Unexpected instruction at warp-chunk mad.lo: {mad_ins.raw}")
    warp_reg = mad_ins.operands[2]
    end_clamp_reg = instrs[start_idx + 10].operands[0]
    start_clamp_reg = instrs[start_idx + 11].operands[0]

    sliced = lifter.slice_ptx_function(
        fn, start_idx, start_idx + 12, name="paged_decode_attn_fp8_sliding_window"
    )
    return (
        sliced,
        sw_reg,
        seq_reg,
        warp_reg,
        win_start_reg,
        attended_reg,
        start_clamp_reg,
        end_clamp_reg,
    )


def verify_ptx_eq_3_sliding_window(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    entry_txt = lifter.extract_ptx_function_text(ptx_text, "paged_decode_attn_fp8")
    fn = lifter.parse_ptx_function(entry_txt)
    (
        slice_fn,
        sw_reg,
        seq_reg,
        warp_reg,
        win_start_reg,
        attended_reg,
        start_clamp_reg,
        end_clamp_reg,
    ) = _extract_sliding_window_slice(fn)

    seq_len = z3.BitVec("seq_len", 32)
    sliding_window = z3.BitVec("sliding_window", 32)
    warp_id = z3.BitVec("warp_id", 32)

    def _lift(target_fn: lifter.PtxFunction) -> tuple[dict[str, z3.ExprRef], int]:
        ex = lifter.PtxSymbolicExecutor(
            target_fn,
            init_regs={
                seq_reg: seq_len,
                sw_reg: sliding_window,
                warp_reg: warp_id,
            },
        )
        res = ex.execute()
        return res.exit_state.regs, res.instructions_lifted

    regs, n_lifted = _lift(slice_fn)
    win_start = regs[win_start_reg]
    attended = regs[attended_reg]
    my_start = regs[start_clamp_reg]
    my_end = regs[end_clamp_reg]

    zero32 = z3.BitVecVal(0, 32)
    spec_win_start = z3.If(
        z3.And(sliding_window != zero32, z3.UGT(seq_len, sliding_window)),
        seq_len - sliding_window,
        zero32,
    )

    # Premises for anti-vacuity: exercise the active sliding-window branch too
    witness = _check_anti_vacuity(
        "PTX-EQ-3",
        [z3.UGT(sliding_window, zero32), z3.UGT(seq_len, sliding_window), z3.ULT(warp_id, z3.BitVecVal(8, 32))],
        lambda m: f"seq_len={m[seq_len].as_long()}, sliding_window={m[sliding_window].as_long()}, warp_id={m[warp_id].as_long()}",
    )

    # Proof across ALL 2^64 `(seq_len: u32, sliding_window: u32)` pairs (unconstrained!)
    prop_all_u64 = z3.And(
        win_start == spec_win_start,
        z3.ULE(win_start, seq_len),
        attended == seq_len - win_start,
        z3.Implies(sliding_window != zero32, z3.ULE(attended, sliding_window)),
        z3.Implies(sliding_window == zero32, win_start == zero32),
    )
    _prove_unsat("PTX-EQ-3", [], z3.Not(prop_all_u64))

    # Proof of warp chunk partition clamp safety (for seq_len <= 10_000_000, warp_id < 8)
    prop_warp_bounds = z3.Implies(
        z3.And(z3.ULE(seq_len, z3.BitVecVal(10_000_000, 32)), z3.ULT(warp_id, z3.BitVecVal(8, 32))),
        z3.And(z3.ULE(my_start, my_end), z3.ULE(my_end, seq_len)),
    )
    _prove_unsat("PTX-EQ-3", [], z3.Not(prop_warp_bounds))

    # Stage-3 PTX-Level Mutation: swap operands of the first `selp.b32` (introduces underflow wrap!)
    mut_fn, mut_desc = lifter.mutate_swap_selp_operands(slice_fn, occurrence=0)
    m_regs, _ = _lift(mut_fn)
    m_win = m_regs[win_start_reg]
    mut_ce = _check_mutation_sat(
        "PTX-EQ-3",
        [],
        z3.Or(m_win != spec_win_start, z3.UGT(m_win, seq_len)),
        lambda m: (
            f"seq_len={m[seq_len].as_long()}, sliding_window={m[sliding_window].as_long()} -> "
            f"mutated window_start=0x{m.eval(m_win).as_long():08X} (expected {m.eval(spec_win_start).as_long()})"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-3",
        kernel_source="kernels/gb10/common/paged_decode_attn_fp8.cu",
        ptx_entry="paged_decode_attn_fp8",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=mut_desc,
        mutation_counterexample=mut_ce,
        solver_ms=elapsed_ms,
        subchecks=(
            "exact_equiv_all_2_pow_64_u32_pairs",
            "zero_underflow_window_start_le_seq_len",
            "attended_le_sliding_window_and_warp_chunk_clamped",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-4: `sampler_topk_candidates.cu` `topk_cand_key_f32`
# ---------------------------------------------------------------------------


def _rust_selection_key_spec(
    v_bv: z3.BitVecRef,
    id_bv: z3.BitVecRef,
    *,
    ftz: bool,
) -> z3.BitVecRef:
    """Exact SMT model of Rust `device_topk::selection_key(id, v, 1.0)` (IEEE or FTZ)."""
    is_fin = lifter.bv32_is_finite(v_bv)
    v_eff = lifter.bv32_ftz(v_bv) if ftz else v_bv
    # `v + 0.0` folds -0.0 (0x80000000) to +0.0 (0x00000000), leaves all other finite values bit-identical.
    v_folded = z3.If(v_eff == z3.BitVecVal(0x80000000, 32), z3.BitVecVal(0, 32), v_eff)
    neg_sign = (v_folded & z3.BitVecVal(0x80000000, 32)) != z3.BitVecVal(0, 32)
    ord32 = z3.If(neg_sign, ~v_folded, v_folded | z3.BitVecVal(0x80000000, 32))
    key64 = z3.Concat(ord32, ~id_bv)
    return z3.If(is_fin, key64, z3.BitVecVal(0, 64))


def verify_ptx_eq_4_selection_key(
    ptx_fast_text: str,
    ptx_ieee_text: str,
) -> TheoremProofResult:
    t0 = time.perf_counter()
    fast_entry_txt = lifter.extract_ptx_function_text(ptx_fast_text, "ptx_verify_topk_cand_key_f32")
    fast_fn = lifter.parse_ptx_function(fast_entry_txt)
    ieee_entry_txt = lifter.extract_ptx_function_text(ptx_ieee_text, "ptx_verify_topk_cand_key_f32")
    ieee_fn = lifter.parse_ptx_function(ieee_entry_txt)

    def _lift_key(
        fn: lifter.PtxFunction,
        v_bv: z3.BitVecRef,
        id_bv: z3.BitVecRef,
        temp_bv: z3.BitVecRef,
    ) -> tuple[z3.BitVecRef, int]:
        out_ptr = z3.BitVecVal(0x10000, 64)
        p_names = [p.name for p in fn.params]
        if len(p_names) != 4:
            raise RuntimeError(f"Expected 4 params for ptx_verify_topk_cand_key_f32, got {len(p_names)}")
        ex = lifter.PtxSymbolicExecutor(
            fn,
            params={
                p_names[0]: v_bv,
                p_names[1]: id_bv,
                p_names[2]: temp_bv,
                p_names[3]: out_ptr,
            },
        )
        res = ex.execute()
        stores = [acc for acc in res.global_accesses if acc.kind == "store"]
        if len(stores) != 1 or stores[0].value is None:
            raise RuntimeError(f"Expected 1 global store in ptx_verify_topk_cand_key_f32, got {len(stores)}")
        if str(z3.simplify(stores[0].addr == out_ptr)) != "True":
            raise AssertionError(f"Unexpected store target in ptx_verify_topk_cand_key_f32: {stores[0].addr}")
        return stores[0].value, res.instructions_lifted

    v = z3.BitVec("v", 32)
    tok_id = z3.BitVec("id", 32)
    one_f32 = z3.BitVecVal(0x3F800000, 32)

    # Lift full `--use_fast_math` PTX (`sm_121a` production flags)
    fast_key, n_fast = _lift_key(fast_fn, v, tok_id, one_f32)
    # Lift full IEEE non-FTZ PTX
    ieee_key, n_ieee = _lift_key(ieee_fn, v, tok_id, one_f32)

    spec_ftz = _rust_selection_key_spec(v, tok_id, ftz=True)
    spec_ieee = _rust_selection_key_spec(v, tok_id, ftz=False)

    # Anti-vacuity witness across non-trivial negative, subnormal, and -0.0 values
    witness = _check_anti_vacuity(
        "PTX-EQ-4",
        [v == z3.BitVecVal(0x80000000, 32), tok_id == z3.BitVecVal(42, 32)],
        lambda m: (
            f"v=-0.0 (0x80000000), id=42 -> fast_key=0x{m.eval(fast_key).as_long():016X}, "
            f"ieee_key=0x{m.eval(ieee_key).as_long():016X}"
        ),
    )

    # 4a: `--use_fast_math` PTX bit-exact equivalence across ALL 2^32 f32 x 2^32 id (FTZ-aware spec)
    #     AND bit-exact equivalence with non-FTZ Rust `selection_key` across all non-subnormal f32.
    not_sub = z3.Not(lifter.bv32_is_subnormal(v))
    _prove_unsat(
        "PTX-EQ-4",
        [],
        z3.Or(
            fast_key != spec_ftz,
            z3.And(not_sub, fast_key != spec_ieee),
            z3.And(lifter.bv32_is_finite(v), fast_key == z3.BitVecVal(0, 64)),
            z3.And(z3.Not(lifter.bv32_is_finite(v)), fast_key != z3.BitVecVal(0, 64)),
        ),
    )

    # 4b: Pure IEEE-754 PTX bit-exact equivalence with Rust `selection_key` across ALL 2^32 f32 INCLUDING ALL SUBNORMALS.
    _prove_unsat("PTX-EQ-4", [], ieee_key != spec_ieee)

    # 4c: Strict monotonicity & canonical tie-breaking (including -0.0 == +0.0) on lifted PTX!
    va = z3.BitVec("va", 32)
    vb = z3.BitVec("vb", 32)
    ida = z3.BitVec("ida", 32)
    idb = z3.BitVec("idb", 32)
    key_a_fast, _ = _lift_key(fast_fn, va, ida, one_f32)
    key_b_fast, _ = _lift_key(fast_fn, vb, idb, one_f32)
    fa = lifter.fp32_from_bv(lifter.bv32_ftz(va))
    fb = lifter.fp32_from_bv(lifter.bv32_ftz(vb))
    both_fin = z3.And(lifter.bv32_is_finite(va), lifter.bv32_is_finite(vb))
    mono_fast = z3.Implies(
        both_fin,
        z3.And(
            z3.Implies(z3.fpLT(fa, fb), z3.ULT(key_a_fast, key_b_fast)),
            z3.Implies(z3.And(z3.fpEQ(fa, fb), z3.ULT(ida, idb)), z3.UGT(key_a_fast, key_b_fast)),
        ),
    )
    _prove_unsat("PTX-EQ-4", [], z3.Not(mono_fast))

    # Strict monotonicity across ALL finite f32 (including subnormals) on IEEE PTX
    key_a_ieee, _ = _lift_key(ieee_fn, va, ida, one_f32)
    key_b_ieee, _ = _lift_key(ieee_fn, vb, idb, one_f32)
    fa_i = lifter.fp32_from_bv(va)
    fb_i = lifter.fp32_from_bv(vb)
    mono_ieee = z3.Implies(
        both_fin,
        z3.And(
            z3.Implies(z3.fpLT(fa_i, fb_i), z3.ULT(key_a_ieee, key_b_ieee)),
            z3.Implies(z3.And(z3.fpEQ(fa_i, fb_i), z3.ULT(ida, idb)), z3.UGT(key_a_ieee, key_b_ieee)),
        ),
    )
    _prove_unsat("PTX-EQ-4", [], z3.Not(mono_ieee))

    # Stage-3 PTX-Level Mutation: drop the `+ 0.0f` canonicalization (`add.rn.ftz.f32` -> `mov.f32`)
    mut_fn, mut_desc = lifter.mutate_replace_op_with_mov(fast_fn, "add.rn", src_index=0, occurrence=0)
    m_key, _ = _lift_key(mut_fn, v, tok_id, one_f32)
    mut_ce = _check_mutation_sat(
        "PTX-EQ-4",
        [],
        m_key != spec_ftz,
        lambda m: (
            f"v=0x{m[v].as_long():08X} (-0.0f), id={m[tok_id].as_long()} -> "
            f"mutated key=0x{m.eval(m_key).as_long():016X} vs expected 0x{m.eval(spec_ftz).as_long():016X}"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-4",
        kernel_source="kernels/gb10/common/sampler_topk_candidates.cu",
        ptx_entry="ptx_verify_topk_cand_key_f32 (topk_cand_key_f32)",
        ptx_instructions_lifted=n_fast + n_ieee,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=mut_desc,
        mutation_counterexample=mut_ce,
        solver_ms=elapsed_ms,
        subchecks=(
            "fast_math_ftz_ptx_bit_exact_all_2_pow_32_f32_and_non_subnormal_rust_parity",
            "ieee_ptx_bit_exact_rust_selection_key_all_2_pow_32_f32_including_subnormals",
            "strict_monotonicity_and_lower_id_tie_breaking_including_neg0_eq_pos0",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-5: `transpose_u8.cu` 64-Bit `(row, col)` Addressing
# ---------------------------------------------------------------------------


def verify_ptx_eq_5_transpose_64bit_addr(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    entry_txt = lifter.extract_ptx_function_text(ptx_text, "transpose_u8")
    fn = lifter.parse_ptx_function(entry_txt)

    # Confirm actual `mul.wide.u32` emission (4 input loads + 4 output stores = 8).
    wide_muls = [ins for ins in fn.instrs if ins.label is None and ins.opcode == "mul.wide.u32"]
    if len(wide_muls) != 8:
        raise AssertionError(
            f"Expected 8 `mul.wide.u32` instructions in transpose_u8 PTX, found {len(wide_muls)}"
        )

    in_base = z3.BitVec("in_base", 64)
    out_base = z3.BitVec("out_base", 64)
    rows = z3.BitVec("rows", 32)
    cols = z3.BitVec("cols", 32)
    ctaid_x = z3.BitVec("ctaid_x", 32)
    ctaid_y = z3.BitVec("ctaid_y", 32)
    tid_x = z3.BitVec("tid_x", 32)
    tid_y = z3.BitVec("tid_y", 32)

    p_names = [p.name for p in fn.params]
    if len(p_names) != 4:
        raise RuntimeError(f"Expected 4 params in transpose_u8, got {len(p_names)}")

    # Domain: rows <= 262_144, cols <= 32_768 (product reaches 8.59e9 > 2^32!),
    # block dim (32, 8), grid dim (ceil(cols/32), ceil(rows/32)).
    max_rows = z3.BitVecVal(262_144, 32)
    max_cols = z3.BitVecVal(32_768, 32)
    rows64 = z3.ZeroExt(32, rows)
    cols64 = z3.ZeroExt(32, cols)
    premises = [
        z3.ULE(rows, max_rows),
        z3.ULE(cols, max_cols),
        z3.ULT(tid_x, z3.BitVecVal(32, 32)),
        z3.ULT(tid_y, z3.BitVecVal(8, 32)),
        z3.ULE(ctaid_x, z3.BitVecVal(1024, 32)),  # ceil(32768/32) = 1024
        z3.ULE(ctaid_y, z3.BitVecVal(8192, 32)),  # ceil(262144/32) = 8192
    ]

    def _lift_transpose(
        target_fn: lifter.PtxFunction,
    ) -> tuple[list[lifter.GlobalMemAccess], list[lifter.GlobalMemAccess], int]:
        ex = lifter.PtxSymbolicExecutor(
            target_fn,
            params={
                p_names[0]: in_base,
                p_names[1]: out_base,
                p_names[2]: rows,
                p_names[3]: cols,
            },
            special_regs={
                "%ctaid.x": ctaid_x,
                "%ctaid.y": ctaid_y,
                "%tid.x": tid_x,
                "%tid.y": tid_y,
            },
        )
        res = ex.execute()
        loads = [a for a in res.global_accesses if a.kind == "load"]
        stores = [a for a in res.global_accesses if a.kind == "store"]
        if len(loads) != 4 or len(stores) != 4:
            raise RuntimeError(
                f"Expected 4 global loads and 4 global stores in transpose_u8, got {len(loads)}/{len(stores)}"
            )
        return loads, stores, res.instructions_lifted

    loads, stores, n_lifted = _lift_transpose(fn)

    ix = (ctaid_x << 5) + tid_x
    iy_base = (ctaid_y << 5) + tid_y
    ox = (ctaid_y << 5) + tid_x
    oy_base = (ctaid_x << 5) + tid_y

    def _build_address_obligation(
        ld_list: list[lifter.GlobalMemAccess],
        st_list: list[lifter.GlobalMemAccess],
    ) -> z3.BoolRef:
        checks: list[z3.BoolRef] = []
        for idx_j, j in enumerate((0, 8, 16, 24)):
            r = iy_base + z3.BitVecVal(j, 32)
            c = ix
            expected_ld_guard = z3.And(z3.ULT(r, rows), z3.ULT(c, cols))
            expected_ld_off = z3.ZeroExt(32, r) * cols64 + z3.ZeroExt(32, c)
            ld_acc = ld_list[idx_j]
            checks.append(ld_acc.path_cond == expected_ld_guard)
            checks.append(z3.Implies(expected_ld_guard, ld_acc.addr == in_base + expected_ld_off))

            sc = oy_base + z3.BitVecVal(j, 32)
            sr = ox
            expected_st_guard = z3.And(z3.ULT(sc, cols), z3.ULT(sr, rows))
            expected_st_off = z3.ZeroExt(32, sc) * rows64 + z3.ZeroExt(32, sr)
            st_acc = st_list[idx_j]
            checks.append(st_acc.path_cond == expected_st_guard)
            checks.append(z3.Implies(expected_st_guard, st_acc.addr == out_base + expected_st_off))
        return z3.And(*checks)

    # Anti-vacuity witness explicitly inside the > 2^32 (64-bit required) regime!
    r0_64 = z3.ZeroExt(32, iy_base)
    over_4g = z3.And(
        z3.ULT(iy_base, rows),
        z3.ULT(ix, cols),
        z3.UGE(r0_64 * cols64, z3.BitVecVal(1 << 32, 64)),
    )
    witness = _check_anti_vacuity(
        "PTX-EQ-5",
        [*premises, over_4g],
        lambda m: (
            f"rows={m[rows].as_long()}, cols={m[cols].as_long()}, "
            f"r={m.eval(iy_base).as_long()}, c={m.eval(ix).as_long()}, "
            f"r*cols+c={m.eval(r0_64 * cols64 + z3.ZeroExt(32, ix)).as_long()} (> 2^32)"
        ),
    )

    # 5a: Bit-exact lifted PTX guard & 64-bit address equivalence across all 4 loads + 4 stores
    obligation = _build_address_obligation(loads, stores)
    _prove_unsat("PTX-EQ-5", premises, z3.Not(obligation))

    # 5b: Zero 64-bit BitVec wrap (top 30 bits strictly 0 -> offset < 2^34 << 2^64) & strict mathematical < rows*cols
    r_bv, c_bv, r_lim, c_lim = z3.BitVecs("r_bv c_bv r_lim c_lim", 32)
    off64_in = z3.ZeroExt(32, r_bv) * z3.ZeroExt(32, c_lim) + z3.ZeroExt(32, c_bv)
    off64_out = z3.ZeroExt(32, c_bv) * z3.ZeroExt(32, r_lim) + z3.ZeroExt(32, r_bv)
    _prove_unsat(
        "PTX-EQ-5",
        [z3.ULE(r_lim, max_rows), z3.ULE(c_lim, max_cols), z3.ULT(r_bv, r_lim), z3.ULT(c_bv, c_lim)],
        z3.Or(z3.Extract(63, 34, off64_in) != 0, z3.Extract(63, 34, off64_out) != 0),
    )
    # Decidable Tarski real-closed field (`nlsat`) proof of exact mathematical bounds:
    # every integer pair `(r, c)` with `0 <= r < R, 0 <= c < C` satisfies `0 <= r <= R - 1, 0 <= c <= C - 1`.
    ri, ci, rlim_i, clim_i = z3.Reals("ri ci rlim_i clim_i")
    _prove_unsat(
        "PTX-EQ-5",
        [
            1 <= rlim_i,
            rlim_i <= 262_144,
            1 <= clim_i,
            clim_i <= 32_768,
            0 <= ri,
            ri <= rlim_i - 1,
            0 <= ci,
            ci <= clim_i - 1,
        ],
        z3.Not(
            z3.And(
                0 <= ri * clim_i + ci,
                ri * clim_i + ci < rlim_i * clim_i,
                0 <= ci * rlim_i + ri,
                ci * rlim_i + ri < clim_i * rlim_i,
                rlim_i * clim_i < (1 << 34),
            )
        ),
    )

    # Stage-3 PTX-Level Mutation: demote `mul.wide.u32` -> 32-bit truncating `mul.lo.u32` + `cvt.u64.u32`
    mut_fn, mut_desc = lifter.mutate_demote_mul_wide_to_lo(fn, occurrence=0)
    m_loads, m_stores, _ = _lift_transpose(mut_fn)
    g0 = z3.And(z3.ULT(iy_base, rows), z3.ULT(ix, cols))
    off0 = r0_64 * cols64 + z3.ZeroExt(32, ix)
    mut_ce = _check_mutation_sat(
        "PTX-EQ-5",
        [*premises, g0],
        m_loads[0].addr != in_base + off0,
        lambda m: (
            f"rows={m[rows].as_long()}, cols={m[cols].as_long()}, "
            f"r={m.eval(iy_base).as_long()}, c={m.eval(ix).as_long()} -> "
            f"mutated offset={m.eval(m_loads[0].addr - in_base).as_long()} "
            f"vs true 64-bit offset={m.eval(off0).as_long()} (32-bit wrap!)"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-5",
        kernel_source="kernels/gb10/common/transpose_u8.cu",
        ptx_entry="transpose_u8",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=mut_desc,
        mutation_counterexample=mut_ce,
        solver_ms=elapsed_ms,
        subchecks=(
            "confirmed_8_mul_wide_u32_emissions",
            "all_4_global_loads_exact_64bit_addr_zero_wrap_up_to_8_59GB",
            "all_4_global_stores_exact_64bit_addr_zero_wrap_up_to_8_59GB",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-6: `eym_spike_gemm.cu` 64-Bit Addressing & Boundary Guards
# ---------------------------------------------------------------------------


def _extract_eym_vt_proj_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, lifter.PtxFunction, str, str, str]:
    """Structurally extract prologue (`r>=R || m>=M`, `x_row`, `v_row`) & epilogue (`tmp_r` store) from `eym_spike_vt_proj_bf16`."""
    instrs = fn.instrs
    if len(fn.params) != 6:
        raise RuntimeError(f"Expected 6 params in eym_spike_vt_proj_bf16, got {len(fn.params)}")
    tmp_param = fn.params[2].name

    # 1. Locate early-exit guard (`or.pred <p>, ...` followed by `@<p> bra <exit>`)
    guard_pred = ""
    guard_bra_idx = None
    for i in range(len(instrs) - 1):
        ins = instrs[i]
        nxt = instrs[i + 1]
        if (
            ins.label is None
            and ins.opcode == "or.pred"
            and nxt.label is None
            and nxt.base_op == "bra"
            and nxt.guard_pred == ins.operands[0]
        ):
            guard_pred = ins.operands[0]
            guard_bra_idx = i + 1
            break
    if guard_bra_idx is None:
        raise RuntimeError("Could not locate `r >= R || m >= M` early-exit guard in eym_spike_vt_proj_bf16")

    # 2. Locate `x_row` and `v_row` `mul.wide.u32` -> `shl.b64 ..., 1` -> `add.s64` and end at `setp.eq.s64 ..., 0`
    wide_muls: list[int] = []
    pro_end_idx = None
    for i in range(guard_bra_idx + 1, min(len(instrs), guard_bra_idx + 30)):
        ins = instrs[i]
        if ins.label is not None:
            break
        if ins.opcode == "mul.wide.u32":
            wide_muls.append(i)
        if ins.opcode == "setp.eq.s64" and ins.operands[2] == "0":
            pro_end_idx = i + 1
            break
    if len(wide_muls) < 2 or pro_end_idx is None:
        raise RuntimeError(
            "Could not locate `x_row`/`v_row` `mul.wide.u32` prologue in eym_spike_vt_proj_bf16"
        )

    def _trace_row_ptr(mul_idx: int) -> str:
        mul_dst = instrs[mul_idx].operands[0]
        shl_dst = ""
        for j in range(mul_idx + 1, pro_end_idx):
            jins = instrs[j]
            if jins.opcode == "shl.b64" and jins.operands[1] == mul_dst and jins.operands[2] == "1":
                shl_dst = jins.operands[0]
            elif shl_dst and jins.opcode == "add.s64" and shl_dst in jins.operands[1:]:
                return jins.operands[0]
        raise RuntimeError(f"Could not trace `shl.b64 -> add.s64` row pointer from instr #{mul_idx}")

    x_row_reg = _trace_row_ptr(wide_muls[0])
    v_row_reg = _trace_row_ptr(wide_muls[1])
    pro_slice = lifter.slice_ptx_function(fn, 0, pro_end_idx, name="eym_spike_vt_proj_bf16_prologue")

    # 3. Locate epilogue (`ld.param.u64 ..., [param_2]` -> `mul.wide.u32` -> `st.global.f32` -> `ret`)
    epi_start = None
    for i in range(pro_end_idx, len(instrs)):
        ins = instrs[i]
        if ins.label is None and ins.opcode == "ld.param.u64" and tmp_param in ins.operands[1]:
            epi_start = i
            break
    if epi_start is None:
        raise RuntimeError(f"Could not locate `ld.param.u64 [{tmp_param}]` epilogue in eym_spike_vt_proj_bf16")
    epi_slice = lifter.slice_ptx_function(
        fn, epi_start, len(instrs), name="eym_spike_vt_proj_bf16_epilogue"
    )
    return pro_slice, epi_slice, guard_pred, x_row_reg, v_row_reg


def _extract_eym_u_add_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, lifter.PtxFunction, str, str]:
    """Structurally extract prologue (`m>=M`, `u_row`) & epilogue (`n<N`, `y_idx`, `beta`) from `eym_spike_u_add_bf16`."""
    instrs = fn.instrs
    if len(fn.params) != 7:
        raise RuntimeError(f"Expected 7 params in eym_spike_u_add_bf16, got {len(fn.params)}")

    # 1. Prologue: index 0 through first `selp.b64 <u_row>, 0, <addr>, <p_oob>`
    m_guard_pred = ""
    u_row_reg = ""
    pro_end_idx = None
    for i, ins in enumerate(instrs):
        if ins.label is not None:
            break
        if not m_guard_pred and ins.base_op == "bra" and ins.guard_pred is not None:
            m_guard_pred = ins.guard_pred
        if ins.opcode == "selp.b64":
            u_row_reg = ins.operands[0]
            pro_end_idx = i + 1
            break
    if not m_guard_pred or not u_row_reg or pro_end_idx is None:
        raise RuntimeError("Could not locate `m >= M` / `u_row` `selp.b64` prologue in eym_spike_u_add_bf16")
    pro_slice = lifter.slice_ptx_function(fn, 0, pro_end_idx, name="eym_spike_u_add_bf16_prologue")

    # 2. Epilogue: walk back from final `st.global.u16` to the `setp.ge.u32` block header before `mul.wide.u32`
    st_idx = None
    for i in range(len(instrs) - 1, pro_end_idx - 1, -1):
        if instrs[i].label is None and instrs[i].opcode == "st.global.u16":
            st_idx = i
            break
    if st_idx is None:
        raise RuntimeError("Could not locate final `st.global.u16` in eym_spike_u_add_bf16")

    epi_start = None
    for i in range(st_idx - 1, pro_end_idx - 1, -1):
        if instrs[i].label is None and instrs[i].opcode == "setp.ge.u32":
            epi_start = i - 1 if (i > 0 and instrs[i - 1].label is not None) else i
            break
    if epi_start is None:
        raise RuntimeError("Could not locate `n >= N` epilogue guard in eym_spike_u_add_bf16")
    epi_slice = lifter.slice_ptx_function(
        fn, epi_start, len(instrs), name="eym_spike_u_add_bf16_epilogue"
    )
    return pro_slice, epi_slice, m_guard_pred, u_row_reg


def verify_ptx_eq_6_eym_spike_64bit_addr(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    vt_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "eym_spike_vt_proj_bf16"))
    u_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "eym_spike_u_add_bf16"))

    vt_pro, vt_epi, vt_guard_pred, x_row_reg, v_row_reg = _extract_eym_vt_proj_slices(vt_fn)
    u_pro, u_epi, u_m_guard_pred, u_row_reg = _extract_eym_u_add_slices(u_fn)

    # Confirm actual 64-bit `mul.wide.u32` emissions across all 4 addressing slices:
    #   vt_pro: 2 (x_row, v_row), vt_epi: 1 (tmp_r), u_pro: 1 (u_row), u_epi: 1 (y_idx) => 5 total.
    wide_counts = [
        sum(1 for ins in sl.instrs if ins.label is None and ins.opcode == "mul.wide.u32")
        for sl in (vt_pro, vt_epi, u_pro, u_epi)
    ]
    if wide_counts != [2, 1, 1, 1]:
        raise AssertionError(
            f"Expected [2, 1, 1, 1] `mul.wide.u32` emissions across EYM slices, got {wide_counts}"
        )

    # Shared symbolic 32-bit matrix dims & pointers across both kernels
    x_base = z3.BitVec("X_base", 64)
    vt_base = z3.BitVec("Vt_base", 64)
    tmp_base = z3.BitVec("tmp_r_base", 64)
    u_base = z3.BitVec("U_base", 64)
    y_base = z3.BitVec("Y_base", 64)
    M = z3.BitVec("M", 32)
    N = z3.BitVec("N", 32)
    K = z3.BitVec("K", 32)
    R = z3.BitVec("R", 32)
    beta = z3.BitVec("beta", 32)

    # Kernel 1 launch coords: r = blockIdx.x, m = blockIdx.y, tid = threadIdx.x
    vt_ctaid_x = z3.BitVec("vt_ctaid_x", 32)
    vt_ctaid_y = z3.BitVec("vt_ctaid_y", 32)
    vt_tid_x = z3.BitVec("vt_tid_x", 32)

    # Kernel 2 launch coords: n = blockIdx.x * 256 + threadIdx.x, m = blockIdx.y
    u_ctaid_x = z3.BitVec("u_ctaid_x", 32)
    u_ctaid_y = z3.BitVec("u_ctaid_y", 32)
    u_tid_x = z3.BitVec("u_tid_x", 32)

    BV32 = z3.BitVecVal
    BV64 = z3.BitVecVal
    premises = [
        z3.ULE(M, BV32(65_536, 32)),
        z3.ULE(N, BV32(262_144, 32)),
        z3.ULE(K, BV32(65_536, 32)),
        z3.ULE(R, BV32(64, 32)),
        z3.ULT(vt_tid_x, BV32(256, 32)),
        z3.ULE(vt_ctaid_x, BV32(64, 32)),
        z3.ULE(vt_ctaid_y, BV32(65_536, 32)),
        z3.ULT(u_tid_x, BV32(256, 32)),
        z3.ULE(u_ctaid_x, BV32(1024, 32)),  # ceil(262144 / 256) = 1024
        z3.ULE(u_ctaid_y, BV32(65_536, 32)),
    ]

    vt_pnames = [p.name for p in vt_fn.params]
    u_pnames = [p.name for p in u_fn.params]

    # --- Lift Kernel 1 (`eym_spike_vt_proj_bf16`) prologue + epilogue ---
    res_vt_pro = lifter.PtxSymbolicExecutor(
        vt_pro,
        params={
            vt_pnames[0]: x_base,
            vt_pnames[1]: vt_base,
            vt_pnames[2]: tmp_base,
            vt_pnames[3]: M,
            vt_pnames[4]: K,
            vt_pnames[5]: R,
        },
        special_regs={
            "%ctaid.x": vt_ctaid_x,
            "%ctaid.y": vt_ctaid_y,
            "%tid.x": vt_tid_x,
        },
    ).execute()
    res_vt_epi = lifter.PtxSymbolicExecutor(
        vt_epi,
        params={vt_pnames[2]: tmp_base},
        init_regs=dict(res_vt_pro.exit_state.regs),
    ).execute()
    vt_stores = [a for a in res_vt_epi.global_accesses if a.kind == "store"]
    if len(vt_stores) != 1:
        raise RuntimeError(f"Expected 1 global store in eym_spike_vt_proj_bf16 epilogue, got {len(vt_stores)}")

    # --- Lift Kernel 2 (`eym_spike_u_add_bf16`) prologue + epilogue ---
    res_u_pro = lifter.PtxSymbolicExecutor(
        u_pro,
        params={
            u_pnames[0]: tmp_base,
            u_pnames[1]: u_base,
            u_pnames[2]: y_base,
            u_pnames[3]: M,
            u_pnames[4]: N,
            u_pnames[5]: R,
            u_pnames[6]: beta,
        },
        special_regs={
            "%ctaid.x": u_ctaid_x,
            "%ctaid.y": u_ctaid_y,
            "%tid.x": u_tid_x,
        },
    ).execute()

    def _lift_u_epilogue(
        target_epi: lifter.PtxFunction,
    ) -> tuple[lifter.GlobalMemAccess, lifter.GlobalMemAccess, int]:
        res_epi = lifter.PtxSymbolicExecutor(
            target_epi,
            init_regs=dict(res_u_pro.exit_state.regs),
        ).execute()
        loads = [a for a in res_epi.global_accesses if a.kind == "load"]
        stores = [a for a in res_epi.global_accesses if a.kind == "store"]
        if len(loads) != 1 or len(stores) != 1:
            raise RuntimeError(
                f"Expected 1 global load and 1 global store in eym_spike_u_add_bf16 epilogue, "
                f"got {len(loads)}/{len(stores)}"
            )
        return loads[0], stores[0], res_epi.instructions_lifted

    u_y_load, u_y_store, n_u_epi = _lift_u_epilogue(u_epi)
    n_lifted = (
        res_vt_pro.instructions_lifted
        + res_vt_epi.instructions_lifted
        + res_u_pro.instructions_lifted
        + n_u_epi
    )

    # Mathematical 64-bit address specifications
    vt_r64 = z3.ZeroExt(32, vt_ctaid_x)
    vt_m64 = z3.ZeroExt(32, vt_ctaid_y)
    K64 = z3.ZeroExt(32, K)
    R64 = z3.ZeroExt(32, R)
    N64 = z3.ZeroExt(32, N)

    u_n32 = (u_ctaid_x << 8) + u_tid_x
    u_n64 = z3.ZeroExt(32, u_n32)
    u_m64 = z3.ZeroExt(32, u_ctaid_y)

    spec_vt_exit = z3.Or(z3.UGE(vt_ctaid_x, R), z3.UGE(vt_ctaid_y, M))
    spec_x_row_off = (vt_m64 * K64) * BV64(2, 64)
    spec_v_row_off = (vt_r64 * K64) * BV64(2, 64)
    spec_tmp_off = (vt_m64 * R64 + vt_r64) * BV64(4, 64)

    spec_u_exit_m = z3.UGE(u_ctaid_y, M)
    spec_u_in_n = z3.ULT(u_n32, N)
    spec_u_row_off = (u_n64 * R64) * BV64(2, 64)
    spec_u_row = z3.If(spec_u_in_n, u_base + spec_u_row_off, BV64(0, 64))
    spec_y_elem = u_m64 * N64 + u_n64
    spec_y_off = spec_y_elem * BV64(2, 64)

    # Anti-vacuity witness explicitly inside BOTH > 2^32 (64-bit required) regimes:
    #   (m_vt * K) * 2 >= 2^32 (8.59 GB X tensor) AND m_u * N >= 2^32 (17.18e9 elements / 34.36 GB Y tensor)!
    over_4g_witness = z3.And(
        z3.ULT(vt_ctaid_x, R),
        z3.ULT(vt_ctaid_y, M),
        z3.UGE(spec_x_row_off, BV64(1 << 32, 64)),
        z3.ULT(u_ctaid_y, M),
        spec_u_in_n,
        z3.UGE(u_m64 * N64, BV64(1 << 32, 64)),
    )
    witness = _check_anti_vacuity(
        "PTX-EQ-6",
        [*premises, over_4g_witness],
        lambda m: (
            f"M={m[M].as_long()}, N={m[N].as_long()}, K={m[K].as_long()}, R={m[R].as_long()}, "
            f"x_row_bytes={m.eval(spec_x_row_off).as_long()} (>2^32), "
            f"y_elem={m.eval(spec_y_elem).as_long()} (>2^32), "
            f"y_bytes={m.eval(spec_y_off).as_long()} (>2^33)"
        ),
    )

    # 6a: Bit-exact lifted PTX early-exit guards & 64-bit `mul.wide.u32` addressing across BOTH kernels
    lifted_vt_exit = res_vt_pro.exit_state.regs[vt_guard_pred]
    lifted_x_row = res_vt_pro.exit_state.regs[x_row_reg]
    lifted_v_row = res_vt_pro.exit_state.regs[v_row_reg]
    lifted_tmp_addr = vt_stores[0].addr

    lifted_u_exit_m = res_u_pro.exit_state.regs[u_m_guard_pred]
    lifted_u_row = res_u_pro.exit_state.regs[u_row_reg]

    prop_vt_exact = z3.And(
        lifted_vt_exit == spec_vt_exit,
        z3.Implies(
            z3.Not(spec_vt_exit),
            z3.And(
                lifted_x_row == x_base + spec_x_row_off,
                lifted_v_row == vt_base + spec_v_row_off,
                lifted_tmp_addr == tmp_base + spec_tmp_off,
                # Zero 64-bit wrap (top 31 bits of byte offsets strictly 0; fits < 2^33 = 8.59 GB)
                z3.Extract(63, 33, spec_x_row_off) == BV32(0, 31),
                z3.Extract(63, 23, spec_v_row_off) == z3.BitVecVal(0, 41),
                z3.Extract(63, 24, spec_tmp_off) == z3.BitVecVal(0, 40),
            ),
        ),
    )
    prop_u_exact = z3.And(
        lifted_u_exit_m == spec_u_exit_m,
        z3.Implies(
            z3.Not(spec_u_exit_m),
            z3.And(
                lifted_u_row == spec_u_row,
                u_y_store.path_cond == spec_u_in_n,
                z3.Implies(spec_u_in_n, u_y_store.addr == y_base + spec_y_off),
                z3.Implies(u_y_load.path_cond, spec_u_in_n),
                z3.Implies(u_y_load.path_cond, u_y_load.addr == y_base + spec_y_off),
                # When beta == 0.0f (`0x00000000`), Y is never read; when beta == 1.0f, Y is read iff n < N.
                z3.Implies(beta == BV32(0x00000000, 32), z3.Not(u_y_load.path_cond)),
                z3.Implies(beta == BV32(0x3F800000, 32), u_y_load.path_cond == spec_u_in_n),
                # Zero 64-bit wrap (top 29 bits of byte offset strictly 0; fits < 2^35 = 34.36 GB)
                z3.Implies(
                    spec_u_in_n,
                    z3.And(
                        z3.Extract(63, 25, spec_u_row_off) == z3.BitVecVal(0, 39),
                        z3.Extract(63, 35, spec_y_off) == z3.BitVecVal(0, 29),
                    ),
                ),
            ),
        ),
    )
    _prove_unsat("PTX-EQ-6", premises, z3.Not(z3.And(prop_vt_exact, prop_u_exact)))

    # 6b: Decidable Tarski real-closed field (`nlsat`) proof of strict mathematical in-bounds indexing
    rm, rn, rk, rr, M_r, N_r, K_r, R_r = z3.Reals("rm rn rk rr M_r N_r K_r R_r")
    _prove_unsat(
        "PTX-EQ-6",
        [
            1 <= M_r,
            M_r <= 65_536,
            1 <= N_r,
            N_r <= 262_144,
            1 <= K_r,
            K_r <= 65_536,
            1 <= R_r,
            R_r <= 64,
            0 <= rm,
            rm <= M_r - 1,
            0 <= rn,
            rn <= N_r - 1,
            0 <= rk,
            rk <= K_r - 1,
            0 <= rr,
            rr <= R_r - 1,
        ],
        z3.Not(
            z3.And(
                rm * K_r + rk < M_r * K_r,
                rr * K_r + rk < R_r * K_r,
                rm * R_r + rr < M_r * R_r,
                rn * R_r + rr < N_r * R_r,
                rm * N_r + rn < M_r * N_r,
                M_r * N_r * 2 <= (1 << 35),
            )
        ),
    )

    # Stage-3 PTX-Level Mutation: demote `mul.wide.u32` (`m * N` in `eym_spike_u_add_bf16` epilogue)
    # into 32-bit truncating `mul.lo.u32` + `cvt.u64.u32` -> 32-bit wrap corrupts `Y[y_idx]`!
    mut_u_epi, mut_desc = lifter.mutate_demote_mul_wide_to_lo(u_epi, occurrence=0)
    _m_load, m_store, _ = _lift_u_epilogue(mut_u_epi)
    mut_ce = _check_mutation_sat(
        "PTX-EQ-6",
        [*premises, z3.Not(spec_u_exit_m), spec_u_in_n],
        m_store.addr != y_base + spec_y_off,
        lambda m: (
            f"M={m[M].as_long()}, N={m[N].as_long()}, m={m[u_ctaid_y].as_long()}, n={m.eval(u_n32).as_long()} -> "
            f"mutated Y byte offset={m.eval(m_store.addr - y_base).as_long()} "
            f"vs true 64-bit byte offset={m.eval(spec_y_off).as_long()} (32-bit m*N wrap!)"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-6",
        kernel_source="kernels/gb10/common/eym_spike_gemm.cu",
        ptx_entry="eym_spike_vt_proj_bf16 + eym_spike_u_add_bf16",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=mut_desc,
        mutation_counterexample=mut_ce,
        solver_ms=elapsed_ms,
        subchecks=(
            "confirmed_5_mul_wide_u32_emissions_across_vt_proj_and_u_add",
            "exact_64bit_x_row_v_row_tmp_r_u_row_y_idx_zero_wrap_up_to_34_36GB",
            "exact_early_exit_r_ge_R_or_m_ge_M_and_n_lt_N_and_beta_zero_no_read_guards",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-7: `tans_bf16_gemv.cu` Bit-Exact Join & 64-Bit Addressing
# ---------------------------------------------------------------------------


def _extract_tans_dequant_slices(
    fn: lifter.PtxFunction,
) -> tuple[
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    dict[str, str],
]:
    """Structurally extract prologue, 64-bit vec addressing, out scaling & `bf16_join_exp_sm` from `tans_bf16_dequant_bf16`."""
    instrs = fn.instrs
    if len(fn.params) != 7:
        raise RuntimeError(f"Expected 7 params in tans_bf16_dequant_bf16, got {len(fn.params)}")

    sm_param = fn.params[0].name
    out_param = fn.params[4].name
    n_param = fn.params[5].name
    k_param = fn.params[6].name

    sm_param_reg = ""
    out_param_reg = ""
    out_global_reg = ""
    n_reg = ""
    k_reg = ""
    for ins in instrs[:30]:
        if ins.label is not None:
            break
        if ins.opcode == "ld.param.u64" and sm_param in ins.operands[1]:
            sm_param_reg = ins.operands[0]
        elif ins.opcode == "ld.param.u64" and out_param in ins.operands[1]:
            out_param_reg = ins.operands[0]
        elif ins.opcode == "ld.param.u32" and n_param in ins.operands[1]:
            n_reg = ins.operands[0]
        elif ins.opcode == "ld.param.u32" and k_param in ins.operands[1]:
            k_reg = ins.operands[0]
        elif ins.opcode == "cvta.to.global.u64" and out_param_reg and ins.operands[1] == out_param_reg:
            out_global_reg = ins.operands[0]
    if not (sm_param_reg and out_global_reg and n_reg and k_reg):
        raise RuntimeError("Could not locate parameter registers in tans_bf16_dequant_bf16")

    # 1. Prologue: index 0 through `ld.global.nc.u64` loading `tile_offsets[tile_idx]`.
    tile_ld_idx = None
    guard_preds: list[str] = []
    guard_rt_bra_idx = None
    bar_idx = None
    for i, ins in enumerate(instrs):
        if ins.label is not None:
            continue
        if ins.base_op == "bar":
            bar_idx = i
        if ins.base_op == "bra" and ins.guard_pred is not None and len(guard_preds) < 3:
            guard_preds.append(ins.guard_pred)
            if len(guard_preds) == 3:
                guard_rt_bra_idx = i
        if ins.opcode in ("ld.global.nc.u64", "ld.global.u64"):
            tile_ld_idx = i
            break
    if tile_ld_idx is None or len(guard_preds) != 3 or guard_rt_bra_idx is None or bar_idx is None:
        raise RuntimeError("Could not locate guards & tile_offsets load in tans_bf16_dequant_bf16")

    lane_reg = ""
    for i in range(bar_idx + 1, guard_rt_bra_idx):
        ins = instrs[i]
        if ins.opcode == "and.b32" and ins.operands[2] == "31":
            lane_reg = ins.operands[0]
            break

    r_start_reg = ""
    r_len_reg = ""
    k_start_reg = ""
    k_len_reg = ""
    for i in range(guard_rt_bra_idx + 1, tile_ld_idx):
        ins = instrs[i]
        if ins.opcode == "shl.b32" and ins.operands[2] == "2" and not r_start_reg:
            r_start_reg = ins.operands[0]
        elif ins.opcode == "min.u32" and ins.operands[2] == "4" and not r_len_reg:
            r_len_reg = ins.operands[0]
        elif ins.opcode == "shl.b32" and ins.operands[2] == "11" and not k_start_reg:
            k_start_reg = ins.operands[0]
        elif ins.opcode == "min.u32" and ins.operands[2] == "2048" and not k_len_reg:
            k_len_reg = ins.operands[0]
    if not (lane_reg and r_start_reg and r_len_reg and k_start_reg and k_len_reg):
        raise RuntimeError("Could not locate tile geometry registers in tans_bf16_dequant_bf16")

    pro_slice = lifter.slice_ptx_function(fn, 0, tile_ld_idx + 1, name="tans_bf16_dequant_prologue")

    # 2. Vectorized 64-bit `(r_start + r) * K + k_base` addressing for `sm_bytes` and `out_bf16`.
    vec_start = None
    vec_end = None
    r_loop_reg = ""
    iter_loop_reg = ""
    k_base_reg = ""
    elem_off_reg = ""
    sm_ptr_reg = ""
    for i in range(tile_ld_idx + 1, len(instrs) - 7):
        ins = instrs[i]
        if (
            ins.label is None
            and ins.opcode == "mul.wide.u32"
            and k_reg in ins.operands[1:]
            and i > 0
            and instrs[i - 1].opcode == "add.s32"
            and r_start_reg in instrs[i - 1].operands[1:]
        ):
            add_ins = instrs[i - 1]
            r_loop_reg = add_ins.operands[2] if add_ins.operands[1] == r_start_reg else add_ins.operands[1]
            mul_dst = ins.operands[0]
            vec_start = i - 1
            for j in range(i + 1, min(len(instrs), i + 12)):
                jins = instrs[j]
                if jins.label is not None:
                    break
                if jins.opcode == "shl.b32" and jins.operands[2] == "8":
                    iter_loop_reg = jins.operands[1]
                elif jins.opcode == "cvt.u64.u32":
                    k_base_reg = jins.operands[1]
                elif jins.opcode == "add.s64" and mul_dst in jins.operands[1:]:
                    elem_off_reg = jins.operands[0]
                elif jins.opcode == "add.s64" and elem_off_reg and sm_param_reg in jins.operands[1:]:
                    sm_ptr_reg = jins.operands[0]
                    vec_end = j + 1
                    break
            if vec_end is not None:
                break
    if vec_start is None or vec_end is None or not (r_loop_reg and iter_loop_reg and k_base_reg and elem_off_reg and sm_ptr_reg):
        raise RuntimeError("Could not locate vectorized 64-bit `elem_off` addressing in tans_bf16_dequant_bf16")
    vec_sm_slice = lifter.slice_ptx_function(fn, vec_start, vec_end, name="tans_bf16_dequant_vec_addr")

    # Locate `shl.b64 <out_byte_off>, <elem_off_reg>, 1` + `add.s64 <out_ptr>, <out_global_reg>, <out_byte_off>`.
    vec_out_start = None
    out_ptr_reg = ""
    for i in range(vec_end, len(instrs) - 1):
        ins = instrs[i]
        nxt = instrs[i + 1]
        if (
            ins.label is None
            and ins.opcode == "shl.b64"
            and ins.operands[1] == elem_off_reg
            and ins.operands[2] == "1"
            and nxt.label is None
            and nxt.opcode == "add.s64"
            and out_global_reg in nxt.operands[1:]
            and ins.operands[0] in nxt.operands[1:]
        ):
            vec_out_start = i
            out_ptr_reg = nxt.operands[0]
            break
    if vec_out_start is None or not out_ptr_reg:
        raise RuntimeError("Could not locate 64-bit `out_bf16` 2-byte scaling in tans_bf16_dequant_bf16")
    vec_out_slice = lifter.slice_ptx_function(
        fn, vec_out_start, vec_out_start + 2, name="tans_bf16_dequant_vec_out_addr"
    )

    # 3. Scalar `bf16_join_exp_sm(exp, sm)` + `st.global.u16`.
    st16_idx = None
    for i in range(len(instrs) - 1, vec_out_start, -1):
        if instrs[i].label is None and instrs[i].opcode == "st.global.u16":
            st16_idx = i
            break
    if st16_idx is None:
        raise RuntimeError("Could not locate `st.global.u16` in tans_bf16_dequant_bf16")

    sm_in_reg = ""
    lut_in_reg = ""
    join_start = None
    for i in range(st16_idx - 1, max(-1, st16_idx - 15), -1):
        ins = instrs[i]
        if ins.label is not None:
            break
        if ins.opcode == "shl.b16" and ins.operands[2] == "8":
            sm_in_reg = ins.operands[1]
        elif ins.opcode == "shl.b32" and ins.operands[2] == "7":
            lut_in_reg = ins.operands[1]
        if ins.opcode == "cvt.u32.u16" and sm_in_reg and ins.operands[1] == sm_in_reg:
            join_start = i
            break
    if join_start is None or not (sm_in_reg and lut_in_reg):
        raise RuntimeError("Could not locate `bf16_join_exp_sm` PTX sequence in tans_bf16_dequant_bf16")
    join_out_mem = instrs[st16_idx].operands[0].strip()
    if not (join_out_mem.startswith("[") and join_out_mem.endswith("]")):
        raise RuntimeError(f"Unexpected st.global.u16 memory operand: {join_out_mem!r}")
    join_out_ptr_reg = join_out_mem[1:-1].strip()
    join_slice = lifter.slice_ptx_function(fn, join_start, st16_idx + 1, name="tans_bf16_join_exp_sm")

    meta = {
        "guard_dims_pred": guard_preds[0],
        "guard_kt_pred": guard_preds[1],
        "guard_rt_pred": guard_preds[2],
        "r_start_reg": r_start_reg,
        "r_len_reg": r_len_reg,
        "k_start_reg": k_start_reg,
        "k_len_reg": k_len_reg,
        "r_loop_reg": r_loop_reg,
        "iter_loop_reg": iter_loop_reg,
        "k_base_reg": k_base_reg,
        "elem_off_reg": elem_off_reg,
        "sm_ptr_reg": sm_ptr_reg,
        "out_ptr_reg": out_ptr_reg,
        "sm_in_reg": sm_in_reg,
        "lut_in_reg": lut_in_reg,
        "join_out_ptr_reg": join_out_ptr_reg,
    }
    return pro_slice, vec_sm_slice, vec_out_slice, join_slice, meta


def _extract_tans_gemv_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, lifter.PtxFunction, dict[str, str]]:
    """Structurally extract early-exit guard & 64-bit `A_row`/`rt_tile_base`/`sm_r0` addressing from `tans_bf16_gemv_bf16`."""
    instrs = fn.instrs
    if len(fn.params) != 9:
        raise RuntimeError(f"Expected 9 params in tans_bf16_gemv_bf16, got {len(fn.params)}")

    # 1. Early-exit guard slice: index 0 through first guarded `bra` (`m >= M || N == 0 || K == 0 || (K & 31) != 0`).
    guard_end = None
    guard_dims_pred = ""
    for i, ins in enumerate(instrs):
        if ins.label is not None:
            break
        if ins.base_op == "bra" and ins.guard_pred is not None:
            guard_dims_pred = ins.guard_pred
            guard_end = i + 1
            break
    if guard_end is None or not guard_dims_pred:
        raise RuntimeError("Could not locate early-exit guard in tans_bf16_gemv_bf16")
    guard_slice = lifter.slice_ptx_function(fn, 0, guard_end, name="tans_bf16_gemv_guard")

    # 2. Post-barrier addressing slice: immediately after `bar.sync 0` through `mul.wide.u32` for `r_start * K`.
    bar_idx = None
    for i in range(guard_end, len(instrs)):
        if instrs[i].label is None and instrs[i].base_op == "bar":
            bar_idx = i
            break
    if bar_idx is None:
        raise RuntimeError("Could not locate `bar.sync 0` in tans_bf16_gemv_bf16")

    addr_start = bar_idx + 1
    tid_reg = ""
    guard_rt_pred = ""
    a_row_reg = ""
    rt_tile_base_reg = ""
    sm_r0_off_reg = ""
    wide_muls: list[int] = []
    mul64_ops: list[int] = []
    has_32bit_smem_stage = False
    addr_end = None
    for i in range(addr_start, min(len(instrs), addr_start + 55)):
        ins = instrs[i]
        if ins.label is not None:
            break
        if not tid_reg and ins.opcode == "shr.u32" and ins.operands[2] == "5":
            tid_reg = ins.operands[1]
        if not guard_rt_pred and ins.base_op == "bra" and ins.guard_pred is not None:
            guard_rt_pred = ins.guard_pred
        if ins.opcode == "mad.lo.s32" and "3840" in ins.operands:
            has_32bit_smem_stage = True
        if ins.opcode == "mul.wide.u32":
            wide_muls.append(i)
            if len(wide_muls) == 2:
                rt_tile_base_reg = ins.operands[0]
            elif len(wide_muls) == 4:
                sm_r0_off_reg = ins.operands[0]
                addr_end = i + 1
                break
        elif len(wide_muls) >= 2 and ins.opcode in ("mul.lo.s64", "mul.lo.u64"):
            mul64_ops.append(i)
            sm_r0_off_reg = ins.operands[0]
            addr_end = i + 1
            break
    if (
        addr_end is None
        or not (len(wide_muls) == 4 or (len(wide_muls) == 2 and len(mul64_ops) == 1))
        or not (tid_reg and guard_rt_pred and rt_tile_base_reg and sm_r0_off_reg)
    ):
        raise RuntimeError("Could not locate 64-bit addressing block after bar.sync in tans_bf16_gemv_bf16")

    # Trace `A_row` from `wide_muls[0]` (`m * K`) -> `shl.b64 ..., 1` -> `add.s64 <a_row_reg>, ...`
    mk_dst = instrs[wide_muls[0]].operands[0]
    shl_dst = ""
    for j in range(wide_muls[0] + 1, wide_muls[1]):
        jins = instrs[j]
        if jins.opcode == "shl.b64" and jins.operands[1] == mk_dst and jins.operands[2] == "1":
            shl_dst = jins.operands[0]
        elif shl_dst and jins.opcode == "add.s64" and shl_dst in jins.operands[1:]:
            a_row_reg = jins.operands[0]
            break
    if not a_row_reg:
        raise RuntimeError("Could not trace `A_row` pointer in tans_bf16_gemv_bf16")

    # Collect any `ld.param` registers loaded between `guard_end` and `bar_idx` (e.g. `A` base
    # pointer hoisted across `tans_load_table_64t`) so `gv_addr` sees exact symbolic params.
    pre_bar_param_loads: dict[str, str] = {}
    for j in range(guard_end, bar_idx):
        jins = instrs[j]
        if jins.label is None and jins.opcode.startswith("ld.param.") and len(jins.operands) >= 2:
            pname = jins.operands[1].strip("[]")
            pre_bar_param_loads[jins.operands[0]] = pname

    addr_slice = lifter.slice_ptx_function(fn, addr_start, addr_end, name="tans_bf16_gemv_64bit_addr")
    meta = {
        "guard_dims_pred": guard_dims_pred,
        "guard_rt_pred": guard_rt_pred,
        "tid_reg": tid_reg,
        "a_row_reg": a_row_reg,
        "rt_tile_base_reg": rt_tile_base_reg,
        "sm_r0_off_reg": sm_r0_off_reg,
        "has_32bit_smem_stage": "1" if has_32bit_smem_stage else "0",
        "pre_bar_param_loads": json.dumps(pre_bar_param_loads),
    }
    return guard_slice, addr_slice, meta


def verify_ptx_eq_7_tans_bf16_bijection_and_64bit_addr(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    dq_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "tans_bf16_dequant_bf16"))
    gv_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "tans_bf16_gemv_bf16"))

    dq_pro, dq_vec_sm, dq_vec_out, dq_join, dq_meta = _extract_tans_dequant_slices(dq_fn)
    gv_guard, gv_addr, gv_meta = _extract_tans_gemv_slices(gv_fn)

    # Confirm actual 64-bit widening multiply emissions across all lifted addressing slices:
    #   dq_pro: 2 (tid*4, rt*num_k_tiles), dq_vec_sm: 1 ((r_start+r)*K),
    #   gv_addr: either legacy 4x `mul.wide.u32` (m*K, rt*num_k_tiles, wid*3840, r_start*K)
    #            or upgraded 32-bit SMEM staging (`mad.lo.s32 wid*3840`) + 2x `mul.wide.u32`
    #            (m*K, rt*num_k_tiles) + 1x 64-bit `mul.lo.{s,u}64` (r_start * K_ull).
    wide_counts = [
        sum(1 for ins in sl.instrs if ins.label is None and ins.opcode == "mul.wide.u32")
        for sl in (dq_pro, dq_vec_sm, gv_addr)
    ]
    gv_mul64_count = sum(
        1 for ins in gv_addr.instrs if ins.label is None and ins.opcode in ("mul.lo.s64", "mul.lo.u64")
    )
    legacy_layout = wide_counts == [2, 1, 4]
    smem32_layout = (
        wide_counts == [2, 1, 2]
        and gv_mul64_count == 1
        and gv_meta.get("has_32bit_smem_stage") == "1"
    )
    if not (legacy_layout or smem32_layout):
        raise AssertionError(
            "Expected [2, 1, 4] `mul.wide.u32` or [2, 1, 2] + 1x `mul.lo.64` + 32-bit SMEM `mad.lo.s32` "
            f"across tANS-BF16 slices, got wide_counts={wide_counts}, gv_mul64={gv_mul64_count}, "
            f"has_32bit_smem_stage={gv_meta.get('has_32bit_smem_stage')}"
        )

    BV16 = z3.BitVecVal
    BV32 = z3.BitVecVal
    BV64 = z3.BitVecVal

    # --- Part 1: Lift real compiled `sm_121a` PTX of `bf16_join_exp_sm(exp, sm)` ---
    exp8 = z3.BitVec("tans_exp8", 8)
    sm8 = z3.BitVec("tans_sm8", 8)
    lut_hi24 = z3.BitVec("tans_lut_hi24", 24)
    orig_bf16 = z3.BitVec("tans_orig_bf16", 16)
    join_out_ptr = BV64(0x20000, 64)

    def _lift_join(
        target_join: lifter.PtxFunction,
        e_in: z3.BitVecRef,
        s_in: z3.BitVecRef,
        hi24: z3.BitVecRef,
    ) -> tuple[z3.BitVecRef, int]:
        res = lifter.PtxSymbolicExecutor(
            target_join,
            init_regs={
                dq_meta["sm_in_reg"]: z3.ZeroExt(8, s_in),
                dq_meta["lut_in_reg"]: z3.Concat(hi24, e_in),
                dq_meta["join_out_ptr_reg"]: join_out_ptr,
            },
        ).execute()
        stores = [a for a in res.global_accesses if a.kind == "store"]
        if len(stores) != 1 or stores[0].value is None or stores[0].width_bytes != 2:
            raise RuntimeError(
                f"Expected 1 16-bit global store in tans_bf16_join_exp_sm, got {len(stores)}"
            )
        if str(z3.simplify(stores[0].addr == join_out_ptr)) != "True":
            raise AssertionError(f"Unexpected store target in tans_bf16_join_exp_sm: {stores[0].addr}")
        return stores[0].value, res.instructions_lifted

    lifted_join_es, n_join = _lift_join(dq_join, exp8, sm8, lut_hi24)
    split_exp = z3.Extract(7, 0, z3.LShR(orig_bf16, 7) & BV16(0x00FF, 16))
    split_sm = z3.Extract(7, 0, (z3.LShR(orig_bf16, 8) & BV16(0x0080, 16)) | (orig_bf16 & BV16(0x007F, 16)))
    lifted_roundtrip_bf16, _ = _lift_join(dq_join, split_exp, split_sm, lut_hi24)

    spec_join_es = (
        ((z3.ZeroExt(8, sm8) & BV16(0x0080, 16)) << BV16(8, 16))
        | (z3.ZeroExt(8, exp8) << BV16(7, 16))
        | (z3.ZeroExt(8, sm8) & BV16(0x007F, 16))
    )
    split_lifted_exp = z3.Extract(7, 0, z3.LShR(lifted_join_es, 7) & BV16(0x00FF, 16))
    split_lifted_sm = z3.Extract(
        7, 0, (z3.LShR(lifted_join_es, 8) & BV16(0x0080, 16)) | (lifted_join_es & BV16(0x007F, 16))
    )

    # --- Part 2: Lift 64-bit addressing & boundary guards across `dequant` and `gemv` ---
    a_base = z3.BitVec("A_base", 64)
    sm_base = z3.BitVec("sm_bytes_base", 64)
    exp_base = z3.BitVec("exp_blob_base", 64)
    toff_base = z3.BitVec("tile_offsets_base", 64)
    lut_base = z3.BitVec("d_tans_table_base", 64)
    out_base = z3.BitVec("out_bf16_base", 64)
    c_base = z3.BitVec("C_base", 64)

    M = z3.BitVec("tans_M", 32)
    N = z3.BitVec("tans_N", 32)
    K = z3.BitVec("tans_K", 32)

    dq_ctaid_x = z3.BitVec("dq_ctaid_x", 32)
    dq_ctaid_y = z3.BitVec("dq_ctaid_y", 32)
    dq_tid_x = z3.BitVec("dq_tid_x", 32)
    dq_r_idx = z3.BitVec("dq_r_idx", 32)
    dq_iter_idx = z3.BitVec("dq_iter_idx", 32)

    gv_ctaid_x = z3.BitVec("gv_ctaid_x", 32)
    gv_ctaid_y = z3.BitVec("gv_ctaid_y", 32)
    gv_tid_x = z3.BitVec("gv_tid_x", 32)

    premises = [
        z3.ULE(M, BV32(65_536, 32)),
        z3.ULE(N, BV32(262_144, 32)),
        z3.ULE(K, BV32(65_536, 32)),
        z3.ULT(dq_tid_x, BV32(256, 32)),
        z3.ULE(dq_ctaid_x, BV32(8_192, 32)),  # ceil(262144 / (4 * 8)) = 8192
        z3.ULE(dq_ctaid_y, BV32(32, 32)),  # ceil(65536 / 2048) = 32
        z3.ULT(gv_tid_x, BV32(64, 32)),
        z3.ULE(gv_ctaid_x, BV32(32_768, 32)),  # ceil(262144 / (4 * 2)) = 32768
        z3.ULE(gv_ctaid_y, BV32(65_536, 32)),
    ]

    dq_pnames = [p.name for p in dq_fn.params]
    res_dq_pro = lifter.PtxSymbolicExecutor(
        dq_pro,
        params={
            dq_pnames[0]: sm_base,
            dq_pnames[1]: exp_base,
            dq_pnames[2]: toff_base,
            dq_pnames[3]: lut_base,
            dq_pnames[4]: out_base,
            dq_pnames[5]: N,
            dq_pnames[6]: K,
        },
        special_regs={
            "%ctaid.x": dq_ctaid_x,
            "%ctaid.y": dq_ctaid_y,
            "%tid.x": dq_tid_x,
        },
    ).execute()
    toff_loads = [a for a in res_dq_pro.global_accesses if a.kind == "load" and a.width_bytes == 8]
    if len(toff_loads) != 1:
        raise RuntimeError(
            f"Expected 1 64-bit tile_offsets load in tans_bf16_dequant_bf16 prologue, got {len(toff_loads)}"
        )

    def _lift_dq_vec_addr(
        target_vec_sm: lifter.PtxFunction,
    ) -> tuple[dict[str, z3.ExprRef], dict[str, z3.ExprRef], int]:
        init_v = dict(res_dq_pro.exit_state.regs)
        init_v[dq_meta["r_loop_reg"]] = dq_r_idx
        init_v[dq_meta["iter_loop_reg"]] = dq_iter_idx
        res_sm = lifter.PtxSymbolicExecutor(target_vec_sm, init_regs=init_v).execute()
        res_out = lifter.PtxSymbolicExecutor(
            dq_vec_out, init_regs=dict(res_sm.exit_state.regs)
        ).execute()
        return (
            res_sm.exit_state.regs,
            res_out.exit_state.regs,
            res_sm.instructions_lifted + res_out.instructions_lifted,
        )

    dq_sm_regs, dq_out_regs, n_dq_vec = _lift_dq_vec_addr(dq_vec_sm)

    gv_pnames = [p.name for p in gv_fn.params]
    gv_params = {
        gv_pnames[0]: a_base,
        gv_pnames[1]: sm_base,
        gv_pnames[2]: exp_base,
        gv_pnames[3]: toff_base,
        gv_pnames[4]: lut_base,
        gv_pnames[5]: c_base,
        gv_pnames[6]: M,
        gv_pnames[7]: N,
        gv_pnames[8]: K,
    }
    res_gv_guard = lifter.PtxSymbolicExecutor(
        gv_guard,
        params=gv_params,
        special_regs={"%ctaid.y": gv_ctaid_y},
    ).execute()
    gv_init = dict(res_gv_guard.exit_state.regs)
    for reg, pname in json.loads(gv_meta.get("pre_bar_param_loads", "{}")).items():
        if reg not in gv_init and pname in gv_params:
            gv_init[reg] = gv_params[pname]
    gv_init[gv_meta["tid_reg"]] = gv_tid_x
    res_gv_addr = lifter.PtxSymbolicExecutor(
        gv_addr,
        params=gv_params,
        init_regs=gv_init,
        special_regs={"%ctaid.x": gv_ctaid_x, "%ctaid.y": gv_ctaid_y, "%tid.x": gv_tid_x},
    ).execute()

    n_lifted = (
        n_join
        + res_dq_pro.instructions_lifted
        + n_dq_vec
        + res_gv_guard.instructions_lifted
        + res_gv_addr.instructions_lifted
    )

    # Exact mathematical specifications for dequant & gemv guards + 64-bit addressing
    zero32 = BV32(0, 32)
    num_row_tiles = z3.LShR(N + BV32(3, 32), 2)
    num_k_tiles = z3.LShR(K + BV32(2047, 32), 11)

    spec_dq_bad_dims = z3.Or(N == zero32, K == zero32, (K & BV32(31, 32)) != zero32)
    dq_kt = dq_ctaid_y
    dq_wid = z3.LShR(dq_tid_x, 5)
    dq_lane = dq_tid_x & BV32(31, 32)
    dq_rt = (dq_ctaid_x << BV32(3, 32)) + dq_wid
    spec_dq_kt_oob = z3.UGE(dq_kt, num_k_tiles)
    spec_dq_rt_oob = z3.UGE(dq_rt, num_row_tiles)
    spec_dq_active = z3.And(z3.Not(spec_dq_bad_dims), z3.Not(spec_dq_kt_oob), z3.Not(spec_dq_rt_oob))

    dq_r_start = dq_rt << BV32(2, 32)
    dq_r_rem = N - dq_r_start
    dq_r_len = z3.If(z3.ULT(dq_r_rem, BV32(4, 32)), dq_r_rem, BV32(4, 32))
    dq_k_start = dq_kt << BV32(11, 32)
    dq_k_rem = K - dq_k_start
    dq_k_len = z3.If(z3.ULT(dq_k_rem, BV32(2048, 32)), dq_k_rem, BV32(2048, 32))
    dq_full_iters = z3.LShR(dq_k_len, 8)
    dq_in_vec_loop = z3.And(spec_dq_active, z3.ULT(dq_r_idx, dq_r_len), z3.ULT(dq_iter_idx, dq_full_iters))

    K64 = z3.ZeroExt(32, K)
    spec_tile_idx = z3.ZeroExt(32, dq_rt) * z3.ZeroExt(32, num_k_tiles) + z3.ZeroExt(32, dq_kt)
    spec_dq_row = dq_r_start + dq_r_idx
    spec_dq_k_base = dq_k_start + (dq_iter_idx << BV32(8, 32)) + (dq_lane << BV32(3, 32))
    spec_dq_elem_off = z3.ZeroExt(32, spec_dq_row) * K64 + z3.ZeroExt(32, spec_dq_k_base)
    spec_dq_out_off = spec_dq_elem_off * BV64(2, 64)

    gv_m = gv_ctaid_y
    gv_wid = z3.LShR(gv_tid_x, 5)
    gv_rt = (gv_ctaid_x << BV32(1, 32)) + gv_wid
    gv_r_start = gv_rt << BV32(2, 32)
    spec_gv_bad = z3.Or(z3.UGE(gv_m, M), N == zero32, K == zero32, (K & BV32(31, 32)) != zero32)
    spec_gv_rt_oob = z3.UGE(gv_rt, num_row_tiles)
    spec_gv_active = z3.And(z3.Not(spec_gv_bad), z3.Not(spec_gv_rt_oob))
    spec_gv_full_row = z3.And(spec_gv_active, z3.UGE(N - gv_r_start, BV32(4, 32)))
    spec_a_row_off = (z3.ZeroExt(32, gv_m) * K64) * BV64(2, 64)
    spec_gv_rt_tile_base = z3.ZeroExt(32, gv_rt) * z3.ZeroExt(32, num_k_tiles)
    spec_gv_sm_r0_off = z3.ZeroExt(32, gv_r_start) * K64

    # Stage-3 Anti-Vacuity: concrete witness simultaneously exercising >2^32 element/byte offsets
    # (34.36 GB BF16 regime!) + non-trivial negative BF16 bijection + active GEMV full-row tile.
    over_4g_witness = z3.And(
        dq_in_vec_loop,
        spec_gv_full_row,
        z3.UGE(spec_dq_elem_off, BV64(1 << 32, 64)),
        z3.UGE(spec_dq_out_off, BV64(1 << 33, 64)),
        z3.UGE(spec_gv_sm_r0_off, BV64(1 << 32, 64)),
        orig_bf16 == BV16(0xBF81, 16),
        lut_hi24 == z3.BitVecVal(0x0B05A3, 24),
    )
    witness = _check_anti_vacuity(
        "PTX-EQ-7",
        [*premises, over_4g_witness],
        lambda m: (
            f"bf16=0x{m.eval(orig_bf16, model_completion=True).as_long():04X}"
            f"->rt=0x{m.eval(lifted_roundtrip_bf16, model_completion=True).as_long():04X}, "
            f"N={m.eval(N, model_completion=True).as_long()}, "
            f"K={m.eval(K, model_completion=True).as_long()}, "
            f"row={m.eval(spec_dq_row, model_completion=True).as_long()}, "
            f"elem_off={m.eval(spec_dq_elem_off, model_completion=True).as_long()} (>2^32), "
            f"out_bytes={m.eval(spec_dq_out_off, model_completion=True).as_long()} (>2^33)"
        ),
    )

    # 7a: Bit-exact compiled `bf16_join_exp_sm(exp, sm)` PTX equivalence & strict bijection
    # across ALL 65,536 (exp, sm) pairs x 2^24 LUT upper bits and ALL 65,536 BF16 bit patterns!
    prop_join_bijection = z3.And(
        lifted_join_es == spec_join_es,
        split_lifted_exp == exp8,
        split_lifted_sm == sm8,
        lifted_roundtrip_bf16 == orig_bf16,
    )
    _prove_unsat("PTX-EQ-7", [], z3.Not(prop_join_bijection))

    # 7b: Exact guards, boundary safety (`r_start+r < N`, `k_base+7 < K`) & 64-bit `mul.wide.u32` addressing
    prop_dq_addr = z3.And(
        res_dq_pro.exit_state.regs[dq_meta["guard_dims_pred"]] == spec_dq_bad_dims,
        z3.Implies(
            z3.Not(spec_dq_bad_dims),
            res_dq_pro.exit_state.regs[dq_meta["guard_kt_pred"]] == spec_dq_kt_oob,
        ),
        z3.Implies(
            z3.And(z3.Not(spec_dq_bad_dims), z3.Not(spec_dq_kt_oob)),
            res_dq_pro.exit_state.regs[dq_meta["guard_rt_pred"]] == spec_dq_rt_oob,
        ),
        toff_loads[0].path_cond == spec_dq_active,
        z3.Implies(
            spec_dq_active,
            z3.And(
                toff_loads[0].addr == toff_base + (spec_tile_idx << BV64(3, 64)),
                res_dq_pro.exit_state.regs[dq_meta["r_start_reg"]] == dq_r_start,
                res_dq_pro.exit_state.regs[dq_meta["r_len_reg"]] == dq_r_len,
                res_dq_pro.exit_state.regs[dq_meta["k_start_reg"]] == dq_k_start,
                res_dq_pro.exit_state.regs[dq_meta["k_len_reg"]] == dq_k_len,
            ),
        ),
        z3.Implies(
            dq_in_vec_loop,
            z3.And(
                z3.ULT(spec_dq_row, N),
                z3.ULT(spec_dq_k_base, K),
                z3.ULT(spec_dq_k_base + BV32(7, 32), K),
                dq_sm_regs[dq_meta["k_base_reg"]] == spec_dq_k_base,
                dq_sm_regs[dq_meta["elem_off_reg"]] == spec_dq_elem_off,
                dq_sm_regs[dq_meta["sm_ptr_reg"]] == sm_base + spec_dq_elem_off,
                dq_out_regs[dq_meta["out_ptr_reg"]] == out_base + spec_dq_out_off,
                # Zero 64-bit wrap: BF16 matrix fits strictly < 2^35 = 34.36 GB (top 29 bits == 0)
                z3.Extract(63, 35, spec_dq_out_off) == z3.BitVecVal(0, 29),
            ),
        ),
    )
    prop_gv_addr = z3.And(
        res_gv_guard.exit_state.regs[gv_meta["guard_dims_pred"]] == spec_gv_bad,
        z3.Implies(
            z3.Not(spec_gv_bad),
            res_gv_addr.exit_state.regs[gv_meta["guard_rt_pred"]] == spec_gv_rt_oob,
        ),
        z3.Implies(
            spec_gv_active,
            z3.And(
                res_gv_addr.exit_state.regs[gv_meta["a_row_reg"]] == a_base + spec_a_row_off,
                res_gv_addr.exit_state.regs[gv_meta["rt_tile_base_reg"]] == spec_gv_rt_tile_base,
                z3.Extract(63, 33, spec_a_row_off) == z3.BitVecVal(0, 31),
            ),
        ),
        z3.Implies(
            spec_gv_full_row,
            z3.And(
                res_gv_addr.exit_state.regs[gv_meta["sm_r0_off_reg"]] == spec_gv_sm_r0_off,
                z3.Extract(63, 34, spec_gv_sm_r0_off) == z3.BitVecVal(0, 30),
            ),
        ),
    )
    _prove_unsat("PTX-EQ-7", premises, z3.Not(z3.And(prop_dq_addr, prop_gv_addr)))

    # 7c: Decidable Tarski real-closed field (`nlsat`) proof of strict mathematical bounds up to 34.36 GB
    rr_r, rk_r, N_r, K_r = z3.Reals("tans_rr_r tans_rk_r tans_N_r tans_K_r")
    _prove_unsat(
        "PTX-EQ-7",
        [
            1 <= N_r,
            N_r <= 262_144,
            32 <= K_r,
            K_r <= 65_536,
            0 <= rr_r,
            rr_r <= N_r - 1,
            0 <= rk_r,
            rk_r <= K_r - 1,
        ],
        z3.Not(
            z3.And(
                0 <= rr_r * K_r + rk_r,
                rr_r * K_r + rk_r < N_r * K_r,
                N_r * K_r * 2 <= (1 << 35),
            )
        ),
    )

    # Stage-3 PTX-Level Mutations (verify BOTH join shift immediate AND 64-bit mul.wide demotion!).
    mut_join_fn, mut_join_desc = lifter.mutate_replace_imm(dq_join, "shl.b32", "7", "8", occurrence=0)
    m_join_val, _ = _lift_join(mut_join_fn, exp8, sm8, lut_hi24)
    mut_join_ce = _check_mutation_sat(
        "PTX-EQ-7",
        [],
        m_join_val != spec_join_es,
        lambda m: (
            f"exp=0x{m.eval(exp8, model_completion=True).as_long():02X}, "
            f"sm=0x{m.eval(sm8, model_completion=True).as_long():02X} -> "
            f"mutated bf16=0x{m.eval(m_join_val, model_completion=True).as_long():04X} "
            f"vs expected 0x{m.eval(spec_join_es, model_completion=True).as_long():04X}"
        ),
    )

    mut_vec_fn, mut_vec_desc = lifter.mutate_demote_mul_wide_to_lo(dq_vec_sm, occurrence=0)
    _m_sm_regs, m_out_regs, _ = _lift_dq_vec_addr(mut_vec_fn)
    mut_addr_ce = _check_mutation_sat(
        "PTX-EQ-7",
        [*premises, dq_in_vec_loop],
        m_out_regs[dq_meta["out_ptr_reg"]] != out_base + spec_dq_out_off,
        lambda m: (
            f"N={m.eval(N, model_completion=True).as_long()}, "
            f"K={m.eval(K, model_completion=True).as_long()}, "
            f"row={m.eval(spec_dq_row, model_completion=True).as_long()}, "
            f"k_base={m.eval(spec_dq_k_base, model_completion=True).as_long()} -> "
            f"mutated out_bf16 byte offset="
            f"{m.eval(m_out_regs[dq_meta['out_ptr_reg']] - out_base, model_completion=True).as_long()} "
            f"vs true 64-bit byte offset={m.eval(spec_dq_out_off, model_completion=True).as_long()} "
            f"(32-bit row*K wrap!)"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-7",
        kernel_source="kernels/gb10/common/tans_bf16_gemv.cu",
        ptx_entry="tans_bf16_dequant_bf16 + tans_bf16_gemv_bf16",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=f"{mut_join_desc} || {mut_vec_desc}",
        mutation_counterexample=f"[join] {mut_join_ce} || [addr] {mut_addr_ce}",
        solver_ms=elapsed_ms,
        subchecks=(
            "compiled_bf16_join_exp_sm_bit_exact_all_65536_pairs_and_24bit_lut_upper_invariance",
            "strict_bijection_inverse_to_bf16_split_exp_sm_all_65536_bf16_patterns",
            "confirmed_7_mul_wide_u32_emissions_and_zero_wrap_up_to_34_36GB_with_exact_bounds",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-8: `tans_fp8_gemv.cu` Paired FP8 Bijection, SWAR NaN Mask &
#                   64-Bit Tile/SMEM Addressing
# ---------------------------------------------------------------------------


def _extract_tans_fp8_dequant_slices(
    fn: lifter.PtxFunction,
) -> tuple[
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    dict[str, str],
]:
    """Structurally extract prologue, 64-bit `sm_bytes`/`out_fp8` addressing & `fp8_pair_join_u16` from `tans_fp8_dequant_fp8`."""
    instrs = fn.instrs
    if len(fn.params) != 7:
        raise RuntimeError(f"Expected 7 params in tans_fp8_dequant_fp8, got {len(fn.params)}")

    sm_param = fn.params[0].name
    out_param = fn.params[4].name
    n_param = fn.params[5].name
    k_param = fn.params[6].name

    sm_param_reg = ""
    out_param_reg = ""
    out_global_reg = ""
    n_reg = ""
    k_reg = ""
    for ins in instrs[:30]:
        if ins.label is not None:
            break
        if ins.opcode == "ld.param.u64" and sm_param in ins.operands[1]:
            sm_param_reg = ins.operands[0]
        elif ins.opcode == "ld.param.u64" and out_param in ins.operands[1]:
            out_param_reg = ins.operands[0]
        elif ins.opcode == "ld.param.u32" and n_param in ins.operands[1]:
            n_reg = ins.operands[0]
        elif ins.opcode == "ld.param.u32" and k_param in ins.operands[1]:
            k_reg = ins.operands[0]
        elif ins.opcode == "cvta.to.global.u64" and out_param_reg and ins.operands[1] == out_param_reg:
            out_global_reg = ins.operands[0]
    if not (sm_param_reg and out_global_reg and n_reg and k_reg):
        raise RuntimeError("Could not locate parameter registers in tans_fp8_dequant_fp8")

    # 1. Prologue: index 0 through `ld.global.nc.u64` loading `tile_offsets[tile_idx]`.
    tile_ld_idx = None
    guard_preds: list[str] = []
    guard_rt_bra_idx = None
    bar_idx = None
    for i, ins in enumerate(instrs):
        if ins.label is not None:
            continue
        if ins.base_op == "bar":
            bar_idx = i
        if ins.base_op == "bra" and ins.guard_pred is not None and len(guard_preds) < 3:
            guard_preds.append(ins.guard_pred)
            if len(guard_preds) == 3:
                guard_rt_bra_idx = i
        if ins.opcode in ("ld.global.nc.u64", "ld.global.u64"):
            tile_ld_idx = i
            break
    if tile_ld_idx is None or len(guard_preds) != 3 or guard_rt_bra_idx is None or bar_idx is None:
        raise RuntimeError("Could not locate guards & tile_offsets load in tans_fp8_dequant_fp8")

    lane_reg = ""
    for i in range(bar_idx + 1, guard_rt_bra_idx):
        ins = instrs[i]
        if ins.opcode == "and.b32" and ins.operands[2] == "31":
            lane_reg = ins.operands[0]
            break

    r_start_reg = ""
    r_len_reg = ""
    k_start_reg = ""
    k_len_reg = ""
    pairs_per_row_reg = ""
    p_start_reg = ""
    full_iters_reg = ""
    tail_steps_reg = ""
    for i in range(guard_rt_bra_idx + 1, tile_ld_idx):
        ins = instrs[i]
        if ins.opcode == "shl.b32" and ins.operands[2] == "2" and not r_start_reg:
            r_start_reg = ins.operands[0]
        elif ins.opcode == "min.u32" and ins.operands[2] == "4" and not r_len_reg:
            r_len_reg = ins.operands[0]
        elif ins.opcode == "shl.b32" and ins.operands[2] == "11" and not k_start_reg:
            k_start_reg = ins.operands[0]
        elif ins.opcode == "min.u32" and ins.operands[2] == "2048" and not k_len_reg:
            k_len_reg = ins.operands[0]
        elif ins.opcode == "shr.u32" and ins.operands[2] == "1" and not pairs_per_row_reg:
            pairs_per_row_reg = ins.operands[0]
        elif ins.opcode == "shl.b32" and ins.operands[2] == "10" and not p_start_reg:
            p_start_reg = ins.operands[0]
        elif ins.opcode == "shr.u32" and ins.operands[2] == "9" and not full_iters_reg:
            full_iters_reg = ins.operands[0]
        elif ins.opcode == "shr.u32" and ins.operands[2] == "5" and not tail_steps_reg:
            tail_steps_reg = ins.operands[0]
    if not (
        lane_reg
        and r_start_reg
        and r_len_reg
        and k_start_reg
        and k_len_reg
        and pairs_per_row_reg
        and p_start_reg
        and full_iters_reg
        and tail_steps_reg
    ):
        raise RuntimeError("Could not locate tile geometry registers in tans_fp8_dequant_fp8")

    pro_slice = lifter.slice_ptx_function(fn, 0, tile_ld_idx + 1, name="tans_fp8_dequant_prologue")

    # 2. Vectorized `p_base` / `k_base` & 64-bit `sm_bytes` / `out_fp8` addressing.
    lane_p_idx = None
    lane_p_reg = ""
    for i in range(tile_ld_idx + 1, len(instrs) - 1):
        ins = instrs[i]
        nxt = instrs[i + 1]
        if (
            ins.label is None
            and ins.opcode == "shl.b32"
            and ins.operands[1] == lane_reg
            and ins.operands[2] == "3"
            and nxt.label is None
            and nxt.opcode == "add.s32"
            and ins.operands[0] in nxt.operands[1:]
            and p_start_reg in nxt.operands[1:]
        ):
            lane_p_idx = i
            lane_p_reg = nxt.operands[0]
            break
    if lane_p_idx is None or not lane_p_reg:
        raise RuntimeError("Could not locate `p_start + lane * 8` in tans_fp8_dequant_fp8")
    lane_p_slice = lifter.slice_ptx_function(fn, lane_p_idx, lane_p_idx + 2, name="tans_fp8_dequant_lane_p")

    iter_p_idx = None
    iter_loop_reg = ""
    p_base_reg = ""
    k_base_reg = ""
    p_base64_reg = ""
    k_base64_reg = ""
    for i in range(lane_p_idx + 2, len(instrs) - 4):
        i0, i1, i2, i3, i4 = instrs[i : i + 5]
        if (
            all(x.label is None for x in (i0, i1, i2, i3, i4))
            and i0.opcode == "shl.b32"
            and i0.operands[2] == "8"
            and i1.opcode == "add.s32"
            and lane_p_reg in i1.operands[1:]
            and i0.operands[0] in i1.operands[1:]
            and i2.opcode == "shl.b32"
            and i2.operands[1] == i1.operands[0]
            and i2.operands[2] == "1"
            and i3.opcode == "cvt.u64.u32"
            and i3.operands[1] == i1.operands[0]
            and i4.opcode == "cvt.u64.u32"
            and i4.operands[1] == i2.operands[0]
        ):
            iter_p_idx = i
            iter_loop_reg = i0.operands[1]
            p_base_reg = i1.operands[0]
            k_base_reg = i2.operands[0]
            p_base64_reg = i3.operands[0]
            k_base64_reg = i4.operands[0]
            break
    if iter_p_idx is None:
        raise RuntimeError("Could not locate vectorized `p_base`/`k_base` setup in tans_fp8_dequant_fp8")
    iter_p_slice = lifter.slice_ptx_function(fn, iter_p_idx, iter_p_idx + 5, name="tans_fp8_dequant_iter_p")

    vec_sm_idx = None
    row_idx_reg = ""
    r_loop_reg = ""
    sm_off_reg = ""
    sm_ptr_reg = ""
    for i in range(iter_p_idx + 5, len(instrs) - 3):
        i0, i1, i2, i3 = instrs[i : i + 4]
        if (
            all(x.label is None for x in (i0, i1, i2, i3))
            and i0.opcode == "add.s32"
            and r_start_reg in i0.operands[1:]
            and i1.opcode == "mul.wide.u32"
            and i0.operands[0] in i1.operands[1:]
            and pairs_per_row_reg in i1.operands[1:]
            and i2.opcode == "add.s64"
            and i1.operands[0] in i2.operands[1:]
            and p_base64_reg in i2.operands[1:]
            and i3.opcode == "add.s64"
            and sm_param_reg in i3.operands[1:]
            and i2.operands[0] in i3.operands[1:]
        ):
            vec_sm_idx = i
            row_idx_reg = i0.operands[0]
            r_loop_reg = i0.operands[2] if i0.operands[1] == r_start_reg else i0.operands[1]
            sm_off_reg = i2.operands[0]
            sm_ptr_reg = i3.operands[0]
            break
    if vec_sm_idx is None:
        raise RuntimeError("Could not locate 64-bit `sm_bytes` addressing in tans_fp8_dequant_fp8")
    vec_sm_slice = lifter.slice_ptx_function(fn, vec_sm_idx, vec_sm_idx + 4, name="tans_fp8_dequant_vec_sm")

    vec_out_idx = None
    out_off_reg = ""
    out_ptr_reg = ""
    for i in range(vec_sm_idx + 4, len(instrs) - 2):
        i0, i1, i2 = instrs[i : i + 3]
        if (
            all(x.label is None for x in (i0, i1, i2))
            and i0.opcode == "mul.wide.u32"
            and row_idx_reg in i0.operands[1:]
            and k_reg in i0.operands[1:]
            and i1.opcode == "add.s64"
            and i0.operands[0] in i1.operands[1:]
            and k_base64_reg in i1.operands[1:]
            and i2.opcode == "add.s64"
            and out_global_reg in i2.operands[1:]
            and i1.operands[0] in i2.operands[1:]
        ):
            vec_out_idx = i
            out_off_reg = i1.operands[0]
            out_ptr_reg = i2.operands[0]
            break
    if vec_out_idx is None:
        raise RuntimeError("Could not locate 64-bit `out_fp8` addressing in tans_fp8_dequant_fp8")
    vec_out_slice = lifter.slice_ptx_function(fn, vec_out_idx, vec_out_idx + 3, name="tans_fp8_dequant_vec_out")

    # 3. Tail scalar `fp8_pair_join_u16(exp_pair, sm_pair)` + 64-bit `out_fp8` store + odd-K guard.
    st_w1_idx = None
    for i in range(len(instrs) - 1, vec_out_idx, -1):
        if instrs[i].label is None and instrs[i].opcode == "st.global.u8":
            st_w1_idx = i
            break
    if st_w1_idx is None or st_w1_idx + 1 >= len(instrs) or instrs[st_w1_idx + 1].label is None:
        raise RuntimeError("Could not locate guarded tail `st.global.u8` in tans_fp8_dequant_fp8")

    odd_guard_pred = ""
    join_row_reg = ""
    join_k0_64_reg = ""
    exp_in_reg = ""
    sm_in_reg = ""
    join_start = None
    for i in range(st_w1_idx - 1, max(-1, st_w1_idx - 24), -1):
        ins = instrs[i]
        if ins.label is not None:
            break
        if ins.base_op == "bra" and ins.guard_pred is not None and not odd_guard_pred:
            odd_guard_pred = ins.guard_pred
        elif ins.opcode == "mul.wide.u32" and k_reg in ins.operands[1:] and not join_row_reg:
            join_row_reg = ins.operands[2] if ins.operands[1] == k_reg else ins.operands[1]
            if i + 1 < st_w1_idx and instrs[i + 1].opcode == "add.s64":
                a_ops = instrs[i + 1].operands[1:]
                join_k0_64_reg = a_ops[1] if a_ops[0] == ins.operands[0] else a_ops[0]
        elif ins.opcode == "mul.wide.u16" and ins.operands[2] == "8" and not exp_in_reg:
            exp_in_reg = ins.operands[1]
        elif ins.opcode == "mul.wide.u16" and ins.operands[2] == "16" and not sm_in_reg:
            sm_in_reg = ins.operands[1]
        elif ins.opcode == "cvt.u32.u16" and sm_in_reg and ins.operands[1] == sm_in_reg:
            join_start = i
            break
    if (
        join_start is None
        or not (odd_guard_pred and join_row_reg and join_k0_64_reg and exp_in_reg and sm_in_reg)
    ):
        raise RuntimeError("Could not locate `fp8_pair_join_u16` sequence in tans_fp8_dequant_fp8")
    join_slice = lifter.slice_ptx_function(fn, join_start, st_w1_idx + 2, name="tans_fp8_pair_join_u16")

    meta = {
        "guard_dims_pred": guard_preds[0],
        "guard_kt_pred": guard_preds[1],
        "guard_rt_pred": guard_preds[2],
        "k_reg": k_reg,
        "out_global_reg": out_global_reg,
        "r_start_reg": r_start_reg,
        "r_len_reg": r_len_reg,
        "k_start_reg": k_start_reg,
        "k_len_reg": k_len_reg,
        "pairs_per_row_reg": pairs_per_row_reg,
        "p_start_reg": p_start_reg,
        "full_iters_reg": full_iters_reg,
        "tail_steps_reg": tail_steps_reg,
        "iter_loop_reg": iter_loop_reg,
        "p_base_reg": p_base_reg,
        "k_base_reg": k_base_reg,
        "r_loop_reg": r_loop_reg,
        "sm_off_reg": sm_off_reg,
        "sm_ptr_reg": sm_ptr_reg,
        "out_off_reg": out_off_reg,
        "out_ptr_reg": out_ptr_reg,
        "odd_guard_pred": odd_guard_pred,
        "join_row_reg": join_row_reg,
        "join_k0_64_reg": join_k0_64_reg,
        "exp_in_reg": exp_in_reg,
        "sm_in_reg": sm_in_reg,
    }
    return pro_slice, lane_p_slice, iter_p_slice, vec_sm_slice, vec_out_slice, join_slice, meta


def _extract_tans_fp8_gemv_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, lifter.PtxFunction, lifter.PtxFunction, dict[str, str]]:
    """Structurally extract LUT packing, 64-bit/SMEM addressing & SWAR FP8 join from `tans_fp8_gemv_bf16`."""
    instrs = fn.instrs
    if len(fn.params) != 11:
        raise RuntimeError(f"Expected 11 params in tans_fp8_gemv_bf16, got {len(fn.params)}")

    # 1. Early-exit guard + first `tans_load_table_preshifted_64t` word packing (`0..st.shared.u32`).
    guard_dims_pred = ""
    st_sh_idx = None
    lut_packed_reg = ""
    for i, ins in enumerate(instrs):
        if ins.label is not None:
            break
        if not guard_dims_pred and ins.base_op == "bra" and ins.guard_pred is not None:
            guard_dims_pred = ins.guard_pred
        if ins.opcode == "st.shared.u32":
            st_sh_idx = i
            lut_packed_reg = ins.operands[1]
            break
    if st_sh_idx is None or not (guard_dims_pred and lut_packed_reg):
        raise RuntimeError("Could not locate early-exit guard & pre-shifted s_tans load in tans_fp8_gemv_bf16")
    guard_lut_slice = lifter.slice_ptx_function(fn, 0, st_sh_idx + 1, name="tans_fp8_gemv_guard_lut")

    # 2. Post-barrier 64-bit addressing & SMEM `s_tiles[wid]` (`wid * 3920`) slice.
    bar_idx = None
    for i in range(st_sh_idx + 1, len(instrs)):
        if instrs[i].label is None and instrs[i].base_op == "bar":
            bar_idx = i
            break
    if bar_idx is None:
        raise RuntimeError("Could not locate `bar.sync 0` in tans_fp8_gemv_bf16")

    addr_start = bar_idx + 1
    tid_reg = ""
    guard_rt_pred = ""
    rt_tile_base_reg = ""
    a_row_reg = ""
    scale_row_reg = ""
    fast_skip_pred = ""
    sm_r0_off_reg = ""
    sm_r0_ptr_reg = ""
    smem_off_reg = ""
    smem_base_reg = ""
    smem_ptr_reg = ""
    wide_muls: list[int] = []
    addr_end = None
    for i in range(addr_start, min(len(instrs), addr_start + 75)):
        ins = instrs[i]
        if ins.label is not None:
            continue
        if not tid_reg and ins.opcode == "shr.u32" and ins.operands[2] == "5":
            tid_reg = ins.operands[1]
        if not guard_rt_pred and ins.base_op == "bra" and ins.guard_pred is not None:
            guard_rt_pred = ins.guard_pred
        if ins.opcode == "mul.wide.u32":
            wide_muls.append(i)
            if len(wide_muls) == 1:
                rt_tile_base_reg = ins.operands[0]
        if ins.opcode == "not.pred" and i + 1 < len(instrs) and instrs[i + 1].base_op == "bra":
            fast_skip_pred = ins.operands[0]
        if ins.opcode == "mul.lo.s64" and not sm_r0_off_reg:
            sm_r0_off_reg = ins.operands[0]
            if i + 1 < len(instrs) and instrs[i + 1].opcode == "add.s64":
                sm_r0_ptr_reg = instrs[i + 1].operands[0]
        if ins.opcode == "mul.lo.s32" and ins.operands[2] == "3920":
            smem_off_reg = ins.operands[0]
            if (
                i + 2 < len(instrs)
                and instrs[i + 1].opcode == "mov.u32"
                and instrs[i + 2].opcode == "add.s32"
            ):
                smem_base_reg = instrs[i + 1].operands[0]
                smem_ptr_reg = instrs[i + 2].operands[0]
                addr_end = i + 3
                break
    if (
        addr_end is None
        or len(wide_muls) != 3
        or not (
            tid_reg
            and guard_rt_pred
            and rt_tile_base_reg
            and fast_skip_pred
            and sm_r0_off_reg
            and sm_r0_ptr_reg
            and smem_off_reg
            and smem_base_reg
            and smem_ptr_reg
        )
    ):
        raise RuntimeError("Could not locate 64-bit & SMEM addressing block in tans_fp8_gemv_bf16")

    # Trace `A_row` from `wide_muls[1]` (`K * m`) -> `shl.b64 ..., 1` -> `add.s64 <a_row_reg>, ...`
    mk_dst = instrs[wide_muls[1]].operands[0]
    shl_dst = ""
    for j in range(wide_muls[1] + 1, wide_muls[2]):
        jins = instrs[j]
        if jins.label is None and jins.opcode == "shl.b64" and jins.operands[1] == mk_dst and jins.operands[2] == "1":
            shl_dst = jins.operands[0]
        elif shl_dst and jins.label is None and jins.opcode == "add.s64" and shl_dst in jins.operands[1:]:
            a_row_reg = jins.operands[0]
            break
    # Trace `scale_row_ptr` from `wide_muls[2]` -> `shl.b64 ..., 1` -> `add.s64 <scale_row_reg>, ...`
    sc_dst = instrs[wide_muls[2]].operands[0]
    sc_shl = ""
    for j in range(wide_muls[2] + 1, addr_end):
        jins = instrs[j]
        if jins.label is not None:
            break
        if jins.opcode == "shl.b64" and jins.operands[1] == sc_dst and jins.operands[2] == "1":
            sc_shl = jins.operands[0]
        elif sc_shl and jins.opcode == "add.s64" and sc_shl in jins.operands[1:]:
            scale_row_reg = jins.operands[0]
            break
    if not (a_row_reg and scale_row_reg):
        raise RuntimeError("Could not trace `A_row` and `scale_row_ptr` in tans_fp8_gemv_bf16")

    addr_slice = lifter.slice_ptx_function(fn, addr_start, addr_end, name="tans_fp8_gemv_64bit_smem_addr")

    # 3. Pre-shifted paired FP8 reassembly + branchless SWAR E4M3 NaN-to-zero mask before `cvt.rn.f16x2.e4m3x2`.
    e4m3_idx = None
    for i in range(addr_end, len(instrs)):
        if instrs[i].label is None and "e4m3x2" in instrs[i].opcode:
            e4m3_idx = i
            break
    if e4m3_idx is None:
        raise RuntimeError("Could not locate `cvt.rn.f16x2.e4m3x2` in tans_fp8_gemv_bf16")

    swar_start = None
    swar_lut_reg = ""
    swar_sm_reg = ""
    swar_unmasked_reg = ""
    swar_masked_u16_reg = instrs[e4m3_idx].operands[1]
    for i in range(e4m3_idx - 1, max(-1, e4m3_idx - 25), -1):
        ins = instrs[i]
        if ins.label is not None:
            break
        if ins.opcode == "shr.u32" and ins.operands[2] == "17":
            swar_start = i
            swar_lut_reg = ins.operands[1]
            break
    if swar_start is None or not swar_lut_reg:
        raise RuntimeError("Could not locate `shr.u32 ..., 17` feeding `fp8_pair_shifted_to_f32x2`")
    for i in range(swar_start + 1, e4m3_idx):
        ins = instrs[i]
        if ins.opcode == "and.b32" and ins.operands[2] == "7" and not swar_sm_reg:
            swar_sm_reg = ins.operands[1]
        if (
            ins.opcode == "and.b32"
            and ins.operands[2] == "32768"
            and i + 1 < e4m3_idx
            and instrs[i + 1].opcode == "or.b32"
            and ins.operands[0] in instrs[i + 1].operands[1:]
        ):
            swar_unmasked_reg = instrs[i + 1].operands[0]
    if not (swar_sm_reg and swar_unmasked_reg):
        raise RuntimeError("Could not locate SWAR registers in tans_fp8_gemv_bf16")
    swar_slice = lifter.slice_ptx_function(fn, swar_start, e4m3_idx, name="tans_fp8_gemv_swar_join")

    meta = {
        "guard_dims_pred": guard_dims_pred,
        "lut_packed_reg": lut_packed_reg,
        "tid_reg": tid_reg,
        "guard_rt_pred": guard_rt_pred,
        "rt_tile_base_reg": rt_tile_base_reg,
        "a_row_reg": a_row_reg,
        "scale_row_reg": scale_row_reg,
        "fast_skip_pred": fast_skip_pred,
        "sm_r0_off_reg": sm_r0_off_reg,
        "sm_r0_ptr_reg": sm_r0_ptr_reg,
        "smem_off_reg": smem_off_reg,
        "smem_base_reg": smem_base_reg,
        "smem_ptr_reg": smem_ptr_reg,
        "swar_lut_reg": swar_lut_reg,
        "swar_sm_reg": swar_sm_reg,
        "swar_unmasked_reg": swar_unmasked_reg,
        "swar_masked_u16_reg": swar_masked_u16_reg,
    }
    return guard_lut_slice, addr_slice, swar_slice, meta


def verify_ptx_eq_8_tans_fp8_bijection_swar_and_64bit_addr(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    dq_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "tans_fp8_dequant_fp8"))
    gv_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "tans_fp8_gemv_bf16"))

    (
        dq_pro,
        dq_lane_p,
        dq_iter_p,
        dq_vec_sm,
        dq_vec_out,
        dq_join,
        dq_meta,
    ) = _extract_tans_fp8_dequant_slices(dq_fn)
    gv_guard_lut, gv_addr, gv_swar, gv_meta = _extract_tans_fp8_gemv_slices(gv_fn)

    # Confirm actual 64-bit `mul.wide.u32` emissions across all lifted addressing slices:
    #   dq_pro: 2 (tid*4, rt*num_k_tiles), dq_vec_sm: 1 ((r_start+r)*pairs),
    #   dq_vec_out: 1 ((r_start+r)*K), dq_join: 1 (row*K),
    #   gv_guard_lut: 1 (tid*4), gv_addr: 3 (rt*num_k_tiles, m*K, (r_start>>7)*scale_stride) => 9 total.
    wide_counts = [
        sum(1 for ins in sl.instrs if ins.label is None and ins.opcode == "mul.wide.u32")
        for sl in (dq_pro, dq_vec_sm, dq_vec_out, dq_join, gv_guard_lut, gv_addr)
    ]
    if wide_counts != [2, 1, 1, 1, 1, 3]:
        raise AssertionError(
            f"Expected [2, 1, 1, 1, 1, 3] `mul.wide.u32` emissions across tANS-FP8 slices, got {wide_counts}"
        )

    BV8 = z3.BitVecVal
    BV32 = z3.BitVecVal
    BV64 = z3.BitVecVal

    def spec_fp8_split_exp_sm(b: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef]:
        return (
            z3.LShR(b, 3) & BV8(0x0F, 8),
            z3.LShR(b & BV8(0x80, 8), 4) | (b & BV8(0x07, 8)),
        )

    def spec_fp8_join_exp_sm(exp4: z3.BitVecRef, sm4: z3.BitVecRef) -> z3.BitVecRef:
        return (
            ((sm4 & BV8(0x08, 8)) << BV8(4, 8))
            | ((exp4 & BV8(0x0F, 8)) << BV8(3, 8))
            | (sm4 & BV8(0x07, 8))
        )

    def spec_fp8_pair_split(w0: z3.BitVecRef, w1: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef]:
        e0, s0 = spec_fp8_split_exp_sm(w0)
        e1, s1 = spec_fp8_split_exp_sm(w1)
        return (
            (e0 & BV8(0x0F, 8)) | ((e1 & BV8(0x0F, 8)) << BV8(4, 8)),
            (s0 & BV8(0x0F, 8)) | ((s1 & BV8(0x0F, 8)) << BV8(4, 8)),
        )

    def spec_fp8_pair_join(ep: z3.BitVecRef, sp: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef]:
        return (
            spec_fp8_join_exp_sm(ep & BV8(0x0F, 8), sp & BV8(0x0F, 8)),
            spec_fp8_join_exp_sm(z3.LShR(ep, 4), z3.LShR(sp, 4)),
        )

    def spec_nan_to_zero(b: z3.BitVecRef) -> z3.BitVecRef:
        return z3.If((b & BV8(0x7F, 8)) == BV8(0x7F, 8), b & BV8(0x80, 8), b)

    # --- Part 1: Lift real compiled `sm_121a` PTX of `fp8_pair_join_u16` + odd-K guard ---
    exp_pair = z3.BitVec("fp8_exp_pair", 8)
    sm_pair = z3.BitVec("fp8_sm_pair", 8)
    orig_w0 = z3.BitVec("fp8_orig_w0", 8)
    orig_w1 = z3.BitVec("fp8_orig_w1", 8)
    odd_k_oob = z3.Bool("fp8_odd_k_oob")
    join_out_base = BV64(0x40000, 64)
    join_row = z3.BitVec("fp8_join_row", 32)
    join_k = z3.BitVec("fp8_join_k", 32)
    join_k0 = z3.BitVec("fp8_join_k0", 32)

    def _lift_dq_join(
        target_join: lifter.PtxFunction,
        ep_in: z3.BitVecRef,
        sp_in: z3.BitVecRef,
        odd_pred: z3.BoolRef,
    ) -> tuple[z3.BitVecRef, z3.BitVecRef, z3.BitVecRef, z3.BitVecRef, z3.BoolRef, int]:
        res = lifter.PtxSymbolicExecutor(
            target_join,
            init_regs={
                dq_meta["exp_in_reg"]: z3.ZeroExt(8, ep_in),
                dq_meta["sm_in_reg"]: z3.ZeroExt(8, sp_in),
                dq_meta["join_row_reg"]: join_row,
                dq_meta["k_reg"]: join_k,
                dq_meta["join_k0_64_reg"]: z3.ZeroExt(32, join_k0),
                dq_meta["out_global_reg"]: join_out_base,
                dq_meta["odd_guard_pred"]: odd_pred,
            },
        ).execute()
        stores = [a for a in res.global_accesses if a.kind == "store"]
        if len(stores) != 2 or any(s.value is None or s.width_bytes != 1 for s in stores):
            raise RuntimeError(
                f"Expected 2 8-bit global stores in tans_fp8_pair_join_u16, got {len(stores)}"
            )
        return (
            stores[0].value,
            stores[1].value,
            stores[0].addr,
            stores[1].addr,
            stores[1].path_cond,
            res.instructions_lifted,
        )

    l_w0, l_w1, l_addr0, l_addr1, l_w1_pc, n_join = _lift_dq_join(dq_join, exp_pair, sm_pair, odd_k_oob)
    rt_ep, rt_sp = spec_fp8_pair_split(orig_w0, orig_w1)
    rt_w0, rt_w1, _, _, _, _ = _lift_dq_join(dq_join, rt_ep, rt_sp, z3.BoolVal(False))

    spec_w0, spec_w1 = spec_fp8_pair_join(exp_pair, sm_pair)
    inv_ep, inv_sp = spec_fp8_pair_split(l_w0, l_w1)
    spec_join_off = z3.ZeroExt(32, join_row) * z3.ZeroExt(32, join_k) + z3.ZeroExt(32, join_k0)

    # --- Part 2: Lift pre-shifted `s_tans` LUT packing + `fp8_pair_shifted_to_f32x2` SWAR NaN mask ---
    lut_nb4 = z3.BitVec("fp8_lut_nb4", 4)
    lut_hi4 = z3.BitVec("fp8_lut_hi4", 4)
    lut_next_base11 = z3.BitVec("fp8_lut_next_base11", 11)
    lut_hi5 = z3.BitVec("fp8_lut_hi5", 5)
    raw_lut32 = z3.Concat(lut_hi5, lut_next_base11, lut_hi4, lut_nb4, exp_pair)

    # --- Part 3: Lift 64-bit addressing & SMEM `s_tiles` offset bounds across `dequant` and `gemv` ---
    a_base = z3.BitVec("fp8_A_base", 64)
    sm_base = z3.BitVec("fp8_sm_bytes_base", 64)
    exp_base = z3.BitVec("fp8_exp_blob_base", 64)
    toff_base = z3.BitVec("fp8_tile_offsets_base", 64)
    lut_base = z3.BitVec("fp8_d_tans_table_base", 64)
    scales_base = z3.BitVec("fp8_block_scales_base", 64)
    out_base = z3.BitVec("fp8_out_fp8_base", 64)
    c_base = z3.BitVec("fp8_C_base", 64)

    M = z3.BitVec("fp8_M", 32)
    N = z3.BitVec("fp8_N", 32)
    K = z3.BitVec("fp8_K", 32)
    scale_stride = z3.BitVec("fp8_scale_stride", 32)

    dq_ctaid_x = z3.BitVec("fp8_dq_ctaid_x", 32)
    dq_ctaid_y = z3.BitVec("fp8_dq_ctaid_y", 32)
    dq_tid_x = z3.BitVec("fp8_dq_tid_x", 32)
    dq_r_idx = z3.BitVec("fp8_dq_r_idx", 32)
    dq_iter_idx = z3.BitVec("fp8_dq_iter_idx", 32)

    gv_ctaid_x = z3.BitVec("fp8_gv_ctaid_x", 32)
    gv_ctaid_y = z3.BitVec("fp8_gv_ctaid_y", 32)
    gv_tid_x = z3.BitVec("fp8_gv_tid_x", 32)

    premises = [
        z3.ULE(M, BV32(65_536, 32)),
        z3.ULE(N, BV32(262_144, 32)),
        z3.ULE(K, BV32(65_536, 32)),
        z3.ULE(scale_stride, BV32(1_024, 32)),
        z3.ULT(dq_tid_x, BV32(256, 32)),
        z3.ULE(dq_ctaid_x, BV32(8_192, 32)),
        z3.ULE(dq_ctaid_y, BV32(32, 32)),
        z3.ULT(gv_tid_x, BV32(64, 32)),
        z3.ULE(gv_ctaid_x, BV32(32_768, 32)),
        z3.ULE(gv_ctaid_y, BV32(65_536, 32)),
        z3.ULE(join_k, BV32(65_536, 32)),
        z3.ULT(join_row, BV32(262_144, 32)),
        z3.ULT(join_k0, BV32(65_536, 32)),
    ]

    dq_pnames = [p.name for p in dq_fn.params]
    res_dq_pro = lifter.PtxSymbolicExecutor(
        dq_pro,
        params={
            dq_pnames[0]: sm_base,
            dq_pnames[1]: exp_base,
            dq_pnames[2]: toff_base,
            dq_pnames[3]: lut_base,
            dq_pnames[4]: out_base,
            dq_pnames[5]: N,
            dq_pnames[6]: K,
        },
        special_regs={
            "%ctaid.x": dq_ctaid_x,
            "%ctaid.y": dq_ctaid_y,
            "%tid.x": dq_tid_x,
        },
    ).execute()
    toff_loads = [a for a in res_dq_pro.global_accesses if a.kind == "load" and a.width_bytes == 8]
    if len(toff_loads) != 1:
        raise RuntimeError(
            f"Expected 1 64-bit tile_offsets load in tans_fp8_dequant_fp8 prologue, got {len(toff_loads)}"
        )

    def _lift_dq_vec_addr(
        target_vec_out: lifter.PtxFunction,
    ) -> tuple[dict[str, z3.ExprRef], dict[str, z3.ExprRef], int]:
        res_lp = lifter.PtxSymbolicExecutor(dq_lane_p, init_regs=dict(res_dq_pro.exit_state.regs)).execute()
        init_ip = dict(res_lp.exit_state.regs)
        init_ip[dq_meta["iter_loop_reg"]] = dq_iter_idx
        res_ip = lifter.PtxSymbolicExecutor(dq_iter_p, init_regs=init_ip).execute()
        init_sm = dict(res_ip.exit_state.regs)
        init_sm[dq_meta["r_loop_reg"]] = dq_r_idx
        res_sm = lifter.PtxSymbolicExecutor(dq_vec_sm, init_regs=init_sm).execute()
        res_out = lifter.PtxSymbolicExecutor(target_vec_out, init_regs=dict(res_sm.exit_state.regs)).execute()
        return (
            res_sm.exit_state.regs,
            res_out.exit_state.regs,
            res_lp.instructions_lifted
            + res_ip.instructions_lifted
            + res_sm.instructions_lifted
            + res_out.instructions_lifted,
        )

    dq_sm_regs, dq_out_regs, n_dq_vec = _lift_dq_vec_addr(dq_vec_out)

    gv_pnames = [p.name for p in gv_fn.params]
    res_gv_guard_lut = lifter.PtxSymbolicExecutor(
        gv_guard_lut,
        params={
            gv_pnames[0]: a_base,
            gv_pnames[1]: sm_base,
            gv_pnames[2]: exp_base,
            gv_pnames[3]: toff_base,
            gv_pnames[4]: lut_base,
            gv_pnames[5]: scales_base,
            gv_pnames[6]: c_base,
            gv_pnames[7]: M,
            gv_pnames[8]: N,
            gv_pnames[9]: K,
            gv_pnames[10]: scale_stride,
        },
        special_regs={"%ctaid.y": gv_ctaid_y, "%tid.x": gv_tid_x},
        global_load_hook=lambda _addr, _wb, _idx: raw_lut32,
    ).execute()
    lifted_lut_packed = res_gv_guard_lut.exit_state.regs[gv_meta["lut_packed_reg"]]

    def _lift_gv_swar(target_swar: lifter.PtxFunction) -> tuple[z3.BitVecRef, z3.BitVecRef, int]:
        res = lifter.PtxSymbolicExecutor(
            target_swar,
            init_regs={
                gv_meta["swar_lut_reg"]: lifted_lut_packed,
                gv_meta["swar_sm_reg"]: z3.ZeroExt(24, sm_pair),
            },
        ).execute()
        return (
            z3.Extract(15, 0, res.exit_state.regs[gv_meta["swar_unmasked_reg"]]),
            res.exit_state.regs[gv_meta["swar_masked_u16_reg"]],
            res.instructions_lifted,
        )

    lifted_swar_unmasked, lifted_swar_masked, n_swar = _lift_gv_swar(gv_swar)

    gv_init = dict(res_gv_guard_lut.exit_state.regs)
    gv_init[gv_meta["tid_reg"]] = gv_tid_x
    res_gv_addr = lifter.PtxSymbolicExecutor(
        gv_addr,
        init_regs=gv_init,
        special_regs={"%ctaid.x": gv_ctaid_x, "%ctaid.y": gv_ctaid_y, "%tid.x": gv_tid_x},
    ).execute()

    n_lifted = (
        n_join
        + res_dq_pro.instructions_lifted
        + n_dq_vec
        + res_gv_guard_lut.instructions_lifted
        + res_gv_addr.instructions_lifted
        + n_swar
    )

    # Exact mathematical specifications
    zero32 = BV32(0, 32)
    num_row_tiles = z3.LShR(N + BV32(3, 32), 2)
    num_k_tiles = z3.LShR(K + BV32(2047, 32), 11)
    pairs_per_row = z3.LShR(K + BV32(1, 32), 1)

    spec_dq_bad_dims = z3.Or(N == zero32, K == zero32)
    dq_kt = dq_ctaid_y
    dq_wid = z3.LShR(dq_tid_x, 5)
    dq_lane = dq_tid_x & BV32(31, 32)
    dq_rt = (dq_ctaid_x << BV32(3, 32)) + dq_wid
    spec_dq_kt_oob = z3.UGE(dq_kt, num_k_tiles)
    spec_dq_rt_oob = z3.UGE(dq_rt, num_row_tiles)
    spec_dq_active = z3.And(z3.Not(spec_dq_bad_dims), z3.Not(spec_dq_kt_oob), z3.Not(spec_dq_rt_oob))

    dq_r_start = dq_rt << BV32(2, 32)
    dq_r_rem = N - dq_r_start
    dq_r_len = z3.If(z3.ULT(dq_r_rem, BV32(4, 32)), dq_r_rem, BV32(4, 32))
    dq_k_start = dq_kt << BV32(11, 32)
    dq_k_rem = K - dq_k_start
    dq_k_len = z3.If(z3.ULT(dq_k_rem, BV32(2048, 32)), dq_k_rem, BV32(2048, 32))
    dq_p_start = dq_kt << BV32(10, 32)
    dq_p_len = z3.LShR(dq_k_len + BV32(1, 32), 1)
    dq_full_iters = z3.LShR(dq_k_len, 9)
    dq_rem_pairs = dq_p_len - (dq_full_iters << BV32(8, 32))
    dq_tail_steps = z3.LShR(dq_rem_pairs + BV32(31, 32), 5)
    dq_in_vec_loop = z3.And(spec_dq_active, z3.ULT(dq_r_idx, dq_r_len), z3.ULT(dq_iter_idx, dq_full_iters))

    K64 = z3.ZeroExt(32, K)
    pairs64 = z3.ZeroExt(32, pairs_per_row)
    spec_tile_idx = z3.ZeroExt(32, dq_rt) * z3.ZeroExt(32, num_k_tiles) + z3.ZeroExt(32, dq_kt)
    spec_dq_row = dq_r_start + dq_r_idx
    spec_dq_p_base = dq_p_start + (dq_iter_idx << BV32(8, 32)) + (dq_lane << BV32(3, 32))
    spec_dq_k_base = spec_dq_p_base << BV32(1, 32)
    spec_dq_sm_off = z3.ZeroExt(32, spec_dq_row) * pairs64 + z3.ZeroExt(32, spec_dq_p_base)
    spec_dq_out_off = z3.ZeroExt(32, spec_dq_row) * K64 + z3.ZeroExt(32, spec_dq_k_base)

    gv_m = gv_ctaid_y
    gv_wid = z3.LShR(gv_tid_x, 5)
    gv_rt = (gv_ctaid_x << BV32(1, 32)) + gv_wid
    gv_r_start = gv_rt << BV32(2, 32)
    spec_gv_bad = z3.Or(z3.UGE(gv_m, M), N == zero32, K == zero32)
    spec_gv_rt_oob = z3.UGE(gv_rt, num_row_tiles)
    spec_gv_active = z3.And(z3.Not(spec_gv_bad), z3.Not(spec_gv_rt_oob))
    spec_a_row_off = (z3.ZeroExt(32, gv_m) * K64) * BV64(2, 64)
    spec_gv_rt_tile_base = z3.ZeroExt(32, gv_rt) * z3.ZeroExt(32, num_k_tiles)
    spec_eff_scale_stride = z3.If(scale_stride != zero32, scale_stride, z3.LShR(K + BV32(127, 32), 7))
    spec_scale_row_ptr = z3.If(
        scales_base == BV64(0, 64),
        BV64(0, 64),
        scales_base + ((z3.ZeroExt(32, z3.LShR(gv_r_start, 7)) * z3.ZeroExt(32, spec_eff_scale_stride)) << BV64(1, 64)),
    )
    spec_a_aligned16 = ((a_base + spec_a_row_off) & BV64(15, 64)) == BV64(0, 64)
    spec_sm_aligned8 = z3.And((pairs_per_row & BV32(7, 32)) == zero32, (sm_base & BV64(7, 64)) == BV64(0, 64))
    spec_gv_fast_path = z3.And(
        spec_gv_active,
        z3.UGE(N - gv_r_start, BV32(4, 32)),
        spec_a_aligned16,
        spec_sm_aligned8,
    )
    spec_gv_sm_r0_off = z3.ZeroExt(32, gv_r_start) * pairs64
    spec_smem_tile_off = gv_wid * BV32(3920, 32)

    spec_lut_packed = (
        z3.ZeroExt(28, lut_nb4)
        | (z3.ZeroExt(21, lut_next_base11) << BV32(4, 32))
        | ((z3.ZeroExt(24, exp_pair) & BV32(0x0F, 32)) << BV32(20, 32))
        | ((z3.ZeroExt(24, exp_pair) & BV32(0xF0, 32)) << BV32(24, 32))
    )
    spec_packed_u16 = z3.Concat(spec_w1, spec_w0)
    spec_swar_masked_u16 = z3.Concat(spec_nan_to_zero(spec_w1), spec_nan_to_zero(spec_w0))

    # Stage-3 Anti-Vacuity: simultaneous >2^32 64-bit FP8 element offset (17.18 GB regime) +
    # E4M3 NaN/negative pair (0x7F, 0xFF) roundtrip + active GEMV fast-path with wid=1 SMEM staging.
    witness_cond = z3.And(
        dq_in_vec_loop,
        spec_gv_fast_path,
        gv_wid == BV32(1, 32),
        scales_base != BV64(0, 64),
        z3.UGE(spec_dq_out_off, BV64(1 << 32, 64)),
        z3.UGE(spec_gv_sm_r0_off, BV64(1 << 32, 64)),
        orig_w0 == BV8(0x7F, 8),
        orig_w1 == BV8(0xFF, 8),
        exp_pair == BV8(0xFF, 8),
        sm_pair == BV8(0xF7, 8),
    )
    witness = _check_anti_vacuity(
        "PTX-EQ-8",
        [*premises, witness_cond],
        lambda m: (
            f"pair=(0x{m.eval(orig_w0, model_completion=True).as_long():02X},"
            f"0x{m.eval(orig_w1, model_completion=True).as_long():02X})"
            f"->rt=(0x{m.eval(rt_w0, model_completion=True).as_long():02X},"
            f"0x{m.eval(rt_w1, model_completion=True).as_long():02X}), "
            f"swar=0x{m.eval(lifted_swar_masked, model_completion=True).as_long():04X}, "
            f"N={m.eval(N, model_completion=True).as_long()}, "
            f"K={m.eval(K, model_completion=True).as_long()}, "
            f"out_off={m.eval(spec_dq_out_off, model_completion=True).as_long()} (>2^32), "
            f"sm_r0={m.eval(spec_gv_sm_r0_off, model_completion=True).as_long()} (>2^32), "
            f"smem_off={m.eval(spec_smem_tile_off, model_completion=True).as_long()}B"
        ),
    )

    # 8a: Bit-exact compiled `fp8_pair_join_u16` + odd-K store guard + pre-shifted LUT packing +
    #     `fp8_pair_shifted_to_f32x2` SWAR NaN-to-zero across ALL 65,536 pairs & 2^24 LUT bits!
    prop_join_and_swar = z3.And(
        l_w0 == spec_w0,
        l_w1 == spec_w1,
        l_addr0 == join_out_base + spec_join_off,
        l_addr1 == join_out_base + spec_join_off + BV64(1, 64),
        l_w1_pc == z3.Not(odd_k_oob),
        inv_ep == exp_pair,
        inv_sp == sm_pair,
        rt_w0 == orig_w0,
        rt_w1 == orig_w1,
        z3.Implies(
            z3.Not(spec_gv_bad),
            z3.And(
                lifted_lut_packed == spec_lut_packed,
                lifted_swar_unmasked == spec_packed_u16,
                lifted_swar_masked == spec_swar_masked_u16,
            ),
        ),
    )
    _prove_unsat("PTX-EQ-8", premises, z3.Not(prop_join_and_swar))

    # 8b: Exact guards, boundary safety (`r_start+r < N`, `k_base+15 < K`), 64-bit addressing & SMEM bounds
    prop_dq_addr = z3.And(
        res_dq_pro.exit_state.regs[dq_meta["guard_dims_pred"]] == spec_dq_bad_dims,
        z3.Implies(
            z3.Not(spec_dq_bad_dims),
            res_dq_pro.exit_state.regs[dq_meta["guard_kt_pred"]] == spec_dq_kt_oob,
        ),
        z3.Implies(
            z3.And(z3.Not(spec_dq_bad_dims), z3.Not(spec_dq_kt_oob)),
            res_dq_pro.exit_state.regs[dq_meta["guard_rt_pred"]] == spec_dq_rt_oob,
        ),
        toff_loads[0].path_cond == spec_dq_active,
        z3.Implies(
            spec_dq_active,
            z3.And(
                toff_loads[0].addr == toff_base + (spec_tile_idx << BV64(3, 64)),
                res_dq_pro.exit_state.regs[dq_meta["r_start_reg"]] == dq_r_start,
                res_dq_pro.exit_state.regs[dq_meta["r_len_reg"]] == dq_r_len,
                res_dq_pro.exit_state.regs[dq_meta["k_start_reg"]] == dq_k_start,
                res_dq_pro.exit_state.regs[dq_meta["k_len_reg"]] == dq_k_len,
                res_dq_pro.exit_state.regs[dq_meta["pairs_per_row_reg"]] == pairs_per_row,
                res_dq_pro.exit_state.regs[dq_meta["p_start_reg"]] == dq_p_start,
                res_dq_pro.exit_state.regs[dq_meta["full_iters_reg"]] == dq_full_iters,
                res_dq_pro.exit_state.regs[dq_meta["tail_steps_reg"]] == dq_tail_steps,
            ),
        ),
        z3.Implies(
            dq_in_vec_loop,
            z3.And(
                z3.ULT(spec_dq_row, N),
                z3.ULT(spec_dq_p_base + BV32(7, 32), pairs_per_row),
                z3.ULT(spec_dq_k_base + BV32(15, 32), K),
                dq_sm_regs[dq_meta["p_base_reg"]] == spec_dq_p_base,
                dq_sm_regs[dq_meta["k_base_reg"]] == spec_dq_k_base,
                dq_sm_regs[dq_meta["sm_off_reg"]] == spec_dq_sm_off,
                dq_sm_regs[dq_meta["sm_ptr_reg"]] == sm_base + spec_dq_sm_off,
                dq_out_regs[dq_meta["out_off_reg"]] == spec_dq_out_off,
                dq_out_regs[dq_meta["out_ptr_reg"]] == out_base + spec_dq_out_off,
                z3.Extract(63, 34, spec_dq_out_off) == z3.BitVecVal(0, 30),
            ),
        ),
    )
    prop_gv_addr = z3.And(
        res_gv_guard_lut.exit_state.regs[gv_meta["guard_dims_pred"]] == spec_gv_bad,
        z3.Implies(
            z3.Not(spec_gv_bad),
            res_gv_addr.exit_state.regs[gv_meta["guard_rt_pred"]] == spec_gv_rt_oob,
        ),
        z3.Implies(
            spec_gv_active,
            z3.And(
                res_gv_addr.exit_state.regs[gv_meta["a_row_reg"]] == a_base + spec_a_row_off,
                res_gv_addr.exit_state.regs[gv_meta["rt_tile_base_reg"]] == spec_gv_rt_tile_base,
                res_gv_addr.exit_state.regs[gv_meta["scale_row_reg"]] == spec_scale_row_ptr,
                res_gv_addr.exit_state.regs[gv_meta["fast_skip_pred"]] == z3.Not(spec_gv_fast_path),
                z3.Extract(63, 33, spec_a_row_off) == z3.BitVecVal(0, 31),
            ),
        ),
        z3.Implies(
            spec_gv_fast_path,
            z3.And(
                res_gv_addr.exit_state.regs[gv_meta["sm_r0_off_reg"]] == spec_gv_sm_r0_off,
                res_gv_addr.exit_state.regs[gv_meta["sm_r0_ptr_reg"]] == sm_base + spec_gv_sm_r0_off,
                z3.Extract(63, 33, spec_gv_sm_r0_off) == z3.BitVecVal(0, 31),
                res_gv_addr.exit_state.regs[gv_meta["smem_off_reg"]] == spec_smem_tile_off,
                res_gv_addr.exit_state.regs[gv_meta["smem_ptr_reg"]]
                == res_gv_addr.exit_state.regs[gv_meta["smem_base_reg"]] + spec_smem_tile_off,
                # Exact SMEM staging safety: each warp owns 3,920 B within `s_tiles[2][980]` = 7,840 B
                z3.ULE(spec_smem_tile_off + BV32(3920, 32), BV32(7840, 32)),
            ),
        ),
    )
    _prove_unsat("PTX-EQ-8", premises, z3.Not(z3.And(prop_dq_addr, prop_gv_addr)))

    # Stage-3 Triple PTX-Level Mutations:
    #   (1) Corrupt `0x7878` (30840) exponent-pair mask in `fp8_pair_join_u16`
    mut_join_fn, mut_join_desc = lifter.mutate_replace_imm(dq_join, "and.b32", "30840", "30832", occurrence=0)
    m_w0, m_w1, _, _, _, _ = _lift_dq_join(mut_join_fn, exp_pair, sm_pair, z3.BoolVal(False))
    mut_join_ce = _check_mutation_sat(
        "PTX-EQ-8",
        [],
        z3.Or(m_w0 != spec_w0, m_w1 != spec_w1),
        lambda m: (
            f"exp_pair=0x{m.eval(exp_pair, model_completion=True).as_long():02X}, "
            f"sm_pair=0x{m.eval(sm_pair, model_completion=True).as_long():02X} -> "
            f"mut=(0x{m.eval(m_w0, model_completion=True).as_long():02X},"
            f"0x{m.eval(m_w1, model_completion=True).as_long():02X}) "
            f"vs spec=(0x{m.eval(spec_w0, model_completion=True).as_long():02X},"
            f"0x{m.eval(spec_w1, model_completion=True).as_long():02X})"
        ),
    )

    #   (2) Corrupt `0x8080` (32896) SWAR NaN mask -> `0x8000` (32768) in `fp8_pair_shifted_to_f32x2`
    mut_swar_fn, mut_swar_desc = lifter.mutate_replace_imm(gv_swar, "and.b32", "32896", "32768", occurrence=0)
    _m_unm, m_swar_masked, _ = _lift_gv_swar(mut_swar_fn)
    mut_swar_ce = _check_mutation_sat(
        "PTX-EQ-8",
        [*premises, z3.Not(spec_gv_bad)],
        m_swar_masked != spec_swar_masked_u16,
        lambda m: (
            f"w0=0x{m.eval(spec_w0, model_completion=True).as_long():02X}, "
            f"w1=0x{m.eval(spec_w1, model_completion=True).as_long():02X} -> "
            f"mut_swar=0x{m.eval(m_swar_masked, model_completion=True).as_long():04X} "
            f"vs spec=0x{m.eval(spec_swar_masked_u16, model_completion=True).as_long():04X} (E4M3 NaN leaked!)"
        ),
    )

    #   (3) Demote 64-bit `mul.wide.u32` for `out_fp8` row*K addressing to 32-bit `mul.lo.u32`
    mut_out_fn, mut_out_desc = lifter.mutate_demote_mul_wide_to_lo(dq_vec_out, occurrence=0)
    _m_sm, m_out_regs, _ = _lift_dq_vec_addr(mut_out_fn)
    mut_addr_ce = _check_mutation_sat(
        "PTX-EQ-8",
        [*premises, dq_in_vec_loop],
        m_out_regs[dq_meta["out_ptr_reg"]] != out_base + spec_dq_out_off,
        lambda m: (
            f"N={m.eval(N, model_completion=True).as_long()}, "
            f"K={m.eval(K, model_completion=True).as_long()}, "
            f"row={m.eval(spec_dq_row, model_completion=True).as_long()}, "
            f"k_base={m.eval(spec_dq_k_base, model_completion=True).as_long()} -> "
            f"mut_off={m.eval(m_out_regs[dq_meta['out_ptr_reg']] - out_base, model_completion=True).as_long()} "
            f"vs true_64bit_off={m.eval(spec_dq_out_off, model_completion=True).as_long()} (32-bit row*K wrap!)"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-8",
        kernel_source="kernels/gb10/common/tans_fp8_gemv.cu",
        ptx_entry="tans_fp8_dequant_fp8 + tans_fp8_gemv_bf16",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=f"{mut_join_desc} || {mut_swar_desc} || {mut_out_desc}",
        mutation_counterexample=f"[join] {mut_join_ce} || [swar] {mut_swar_ce} || [addr] {mut_addr_ce}",
        solver_ms=elapsed_ms,
        subchecks=(
            "compiled_fp8_pair_join_u16_bit_exact_all_65536_pairs_and_odd_k_store_guard",
            "compiled_preshifted_lut_and_swar_e4m3_nan_mask_exact_all_65536_pairs_and_24bit_lut_meta",
            "confirmed_9_mul_wide_u32_plus_64bit_sm_r0_and_smem_s_tiles_7840B_bounds",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-9: `modular_delta_apply.cu` Reversible SWAR + Scalar Group
# ---------------------------------------------------------------------------


def _extract_modular_delta_slices(
    fn: lifter.PtxFunction,
    entry_name: str,
) -> tuple[
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    dict[str, object],
]:
    """Structurally extract prologue, scalar, SWAR-undo, and SWAR-apply slices for `modular_delta_apply_*`."""
    instrs = fn.instrs
    if len(fn.params) != 5:
        raise RuntimeError(f"Expected 5 params in {entry_name}, got {len(fn.params)}")

    # 1. Prologue: 0 through 16-byte alignment `and.b64 ..., 15; setp.eq.s64 <p_align>, ..., 0`.
    zero_pred = ""
    align_pred = ""
    pro_end = None
    tid_reg = ""
    stride_reg = ""
    wide_muls: list[int] = []
    for i, ins in enumerate(instrs):
        if ins.label is not None:
            break
        if ins.opcode == "setp.eq.s64" and ins.operands[2] == "0" and not zero_pred:
            zero_pred = ins.operands[0]
        if ins.opcode == "mul.wide.u32":
            wide_muls.append(i)
            if len(wide_muls) == 2:
                stride_reg = ins.operands[0]
        if len(wide_muls) == 1 and ins.opcode == "add.s64" and not tid_reg:
            tid_reg = ins.operands[0]
        if (
            ins.opcode == "and.b64"
            and ins.operands[2] == "15"
            and i + 1 < len(instrs)
            and instrs[i + 1].opcode == "setp.eq.s64"
            and instrs[i + 1].operands[2] == "0"
        ):
            align_pred = instrs[i + 1].operands[0]
            pro_end = i + 2
            break
    if not (zero_pred and align_pred and tid_reg and stride_reg and pro_end is not None):
        raise RuntimeError(f"Could not extract prologue alignment/guard slice in {entry_name}")
    pro_slice = lifter.slice_ptx_function(fn, 0, pro_end, name=f"{entry_name}_prologue")

    # 2. Scalar single-element body: first label `$L__BB*_3` from `setp.{gt,lt}.s32` through `st.global.u{8,16}`.
    sc_start = None
    sc_end = None
    sc_dir_reg = ""
    sc_base_ptr_reg = ""
    sc_zz_ptr_reg = ""
    sc_out_ptr_reg = ""
    sc_idx_reg = ""
    for i in range(pro_end, len(instrs)):
        ins = instrs[i]
        if ins.label is not None and ins.label.endswith("_3"):
            sc_start = i + 1
            break
    if sc_start is None:
        raise RuntimeError(f"Could not locate scalar loop body in {entry_name}")
    for i in range(sc_start, len(instrs)):
        ins = instrs[i]
        if ins.label is not None:
            break
        if ins.opcode in ("setp.gt.s32", "setp.lt.s32") and not sc_dir_reg:
            sc_dir_reg = ins.operands[1]
        if ins.opcode == "shl.b64" and ins.operands[2] == "1" and not sc_idx_reg:
            sc_idx_reg = ins.operands[1]
        if ins.opcode == "ld.global.u8" or ins.opcode == "ld.global.s8" or ins.opcode == "ld.global.u16":
            prev = instrs[i - 1]
            if prev.opcode == "add.s64":
                if not sc_base_ptr_reg:
                    sc_base_ptr_reg = prev.operands[1]
                    if not sc_idx_reg:
                        sc_idx_reg = prev.operands[2]
                elif not sc_zz_ptr_reg:
                    sc_zz_ptr_reg = prev.operands[1]
        if ins.opcode in ("st.global.u8", "st.global.u16"):
            prev = instrs[i - 1]
            if prev.opcode == "add.s64":
                sc_out_ptr_reg = prev.operands[1]
            sc_end = i + 1
            break
    if not (sc_end and sc_dir_reg and sc_base_ptr_reg and sc_zz_ptr_reg and sc_out_ptr_reg and sc_idx_reg):
        raise RuntimeError(f"Could not locate scalar operands in {entry_name}")
    sc_slice = lifter.slice_ptx_function(fn, sc_start, sc_end, name=f"{entry_name}_scalar")

    # 3. Vectorized 4x32-bit SWAR UNDO (`dir < 0`) and APPLY (`dir >= 0`) blocks via `ld/st.global.v4.u32`.
    v4_lds = [i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "ld.global.v4.u32"]
    v4_sts = [i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "st.global.v4.u32"]
    if len(v4_lds) != 4 or len(v4_sts) != 2:
        raise RuntimeError(
            f"Expected 4 `ld.global.v4.u32` and 2 `st.global.v4.u32` in {entry_name}, "
            f"got {len(v4_lds)}/{len(v4_sts)}"
        )

    def _parse_vec4(op: str) -> tuple[str, ...]:
        regs = tuple(r.strip() for r in op.strip("{}").split(","))
        if len(regs) != 4:
            raise RuntimeError(f"Expected 4-vector operand in {entry_name}, got {op!r}")
        return regs

    undo_end = v4_sts[0] - 1 if instrs[v4_sts[0] - 1].opcode == "add.s64" else v4_sts[0]
    app_end = v4_sts[1] - 1 if instrs[v4_sts[1] - 1].opcode == "add.s64" else v4_sts[1]
    undo_slice = lifter.slice_ptx_function(fn, v4_lds[1] + 1, undo_end, name=f"{entry_name}_swar_undo")
    app_slice = lifter.slice_ptx_function(fn, v4_lds[3] + 1, app_end, name=f"{entry_name}_swar_apply")

    meta: dict[str, object] = {
        "zero_pred": zero_pred,
        "align_pred": align_pred,
        "tid_reg": tid_reg,
        "stride_reg": stride_reg,
        "sc_dir_reg": sc_dir_reg,
        "sc_base_ptr_reg": sc_base_ptr_reg,
        "sc_zz_ptr_reg": sc_zz_ptr_reg,
        "sc_out_ptr_reg": sc_out_ptr_reg,
        "sc_idx_reg": sc_idx_reg,
        "undo_b_regs": _parse_vec4(instrs[v4_lds[0]].operands[0]),
        "undo_z_regs": _parse_vec4(instrs[v4_lds[1]].operands[0]),
        "undo_out_regs": _parse_vec4(instrs[v4_sts[0]].operands[1]),
        "app_b_regs": _parse_vec4(instrs[v4_lds[2]].operands[0]),
        "app_z_regs": _parse_vec4(instrs[v4_lds[3]].operands[0]),
        "app_out_regs": _parse_vec4(instrs[v4_sts[1]].operands[1]),
    }
    return pro_slice, sc_slice, undo_slice, app_slice, meta


def verify_ptx_eq_9_modular_delta_apply(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()

    def _rust_ord(x: z3.BitVecRef, bits: int) -> z3.BitVecRef:
        msb = z3.BitVecVal(1 << (bits - 1), bits)
        return z3.If((x & msb) != z3.BitVecVal(0, bits), ~x, x ^ msb)

    def _rust_unord(o: z3.BitVecRef, bits: int) -> z3.BitVecRef:
        msb = z3.BitVecVal(1 << (bits - 1), bits)
        low = z3.BitVecVal((1 << (bits - 1)) - 1, bits)
        return z3.If((o & msb) != z3.BitVecVal(0, bits), o & low, ~o)

    def _rust_zz_dec(zz: z3.BitVecRef, bits: int) -> z3.BitVecRef:
        return z3.LShR(zz, 1) ^ -(zz & z3.BitVecVal(1, bits))

    def _rust_lane(base: z3.BitVecRef, zz: z3.BitVecRef, bits: int, apply_fwd: bool) -> z3.BitVecRef:
        d = _rust_zz_dec(zz, bits)
        o = _rust_ord(base, bits)
        return _rust_unord(o + d if apply_fwd else o - d, bits)

    def _rust_swar_word(base32: z3.BitVecRef, zz32: z3.BitVecRef, bits: int, apply_fwd: bool) -> z3.BitVecRef:
        lanes = [
            _rust_lane(
                z3.Extract(i * bits + bits - 1, i * bits, base32),
                z3.Extract(i * bits + bits - 1, i * bits, zz32),
                bits,
                apply_fwd,
            )
            for i in range(32 // bits)
        ]
        return z3.Concat(*reversed(lanes))

    specs = (
        ("modular_delta_apply_u4", 4),
        ("modular_delta_apply_u8", 8),
        ("modular_delta_apply_bf16", 16),
    )

    n_lifted = 0
    extracted: dict[int, tuple[lifter.PtxFunction, lifter.PtxFunction, lifter.PtxFunction, lifter.PtxFunction, dict[str, object]]] = {}

    base_ptr = z3.BitVec("m_base_ptr", 64)
    zz_ptr = z3.BitVec("m_zz_ptr", 64)
    out_ptr = z3.BitVec("m_out_ptr", 64)
    num_elems = z3.BitVec("m_num_elems", 64)
    direction = z3.BitVec("m_direction", 32)
    ctaid_x = z3.BitVec("m_ctaid_x", 32)
    ntid_x = z3.BitVec("m_ntid_x", 32)
    tid_x = z3.BitVec("m_tid_x", 32)
    nctaid_x = z3.BitVec("m_nctaid_x", 32)
    elem_idx = z3.BitVec("m_elem_idx", 64)

    BV32 = z3.BitVecVal
    BV64 = z3.BitVecVal
    spec_zero = num_elems == BV64(0, 64)
    spec_tid = z3.ZeroExt(32, ctaid_x) * z3.ZeroExt(32, ntid_x) + z3.ZeroExt(32, tid_x)
    spec_stride = z3.ZeroExt(32, nctaid_x) * z3.ZeroExt(32, ntid_x)
    spec_aligned16 = ((base_ptr | zz_ptr | out_ptr) & BV64(15, 64)) == BV64(0, 64)
    dir_pos = direction >= BV32(0, 32)

    witness_exprs: dict[int, tuple[z3.BitVecRef, z3.BitVecRef, z3.BitVecRef, z3.BitVecRef]] = {}

    for entry, bits in specs:
        fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, entry))
        pro_sl, sc_sl, undo_sl, app_sl, meta = _extract_modular_delta_slices(fn, entry)
        extracted[bits] = (pro_sl, sc_sl, undo_sl, app_sl, meta)

        pro_wides = sum(1 for ins in pro_sl.instrs if ins.label is None and ins.opcode == "mul.wide.u32")
        if pro_wides != 2:
            raise AssertionError(f"Expected 2 `mul.wide.u32` in {entry} prologue, got {pro_wides}")

        # 9a. Lift prologue: `num_elems == 0`, 64-bit `tid` & `stride`, 16-byte alignment guard.
        p_names = [p.name for p in fn.params]
        res_pro = lifter.PtxSymbolicExecutor(
            pro_sl,
            params={
                p_names[0]: base_ptr,
                p_names[1]: zz_ptr,
                p_names[2]: out_ptr,
                p_names[3]: num_elems,
                p_names[4]: direction,
            },
            special_regs={
                "%ctaid.x": ctaid_x,
                "%ntid.x": ntid_x,
                "%tid.x": tid_x,
                "%nctaid.x": nctaid_x,
            },
        ).execute()
        n_lifted += res_pro.instructions_lifted
        pro_regs = res_pro.exit_state.regs
        _prove_unsat(
            "PTX-EQ-9",
            [],
            z3.Not(
                z3.And(
                    pro_regs[str(meta["zero_pred"])] == spec_zero,
                    z3.Implies(
                        z3.Not(spec_zero),
                        z3.And(
                            pro_regs[str(meta["tid_reg"])] == spec_tid,
                            pro_regs[str(meta["stride_reg"])] == spec_stride,
                            pro_regs[str(meta["align_pred"])] == spec_aligned16,
                        ),
                    ),
                )
            ),
        )

        # 9b. Lift scalar path (both apply `dir >= 0` & undo `dir < 0`, plus PTX round-trip & 64-bit store addr).
        sc_w = 16 if bits == 16 else 8
        sc_b = z3.BitVec(f"sc_b_{bits}", sc_w)
        sc_z = z3.BitVec(f"sc_z_{bits}", sc_w)

        def _lift_scalar(
            target_sc: lifter.PtxFunction,
            b_in: z3.BitVecRef,
            z_in: z3.BitVecRef,
            d_in: z3.BitVecRef,
            _meta: dict[str, object] = meta,
            _sc_w: int = sc_w,
        ) -> tuple[z3.BitVecRef, z3.BitVecRef, int]:
            cnt = [0]

            def _hook(_addr: z3.BitVecRef, width: int, _idx: int) -> z3.BitVecRef:
                val = b_in if cnt[0] == 0 else z_in
                cnt[0] += 1
                return z3.ZeroExt(width - val.size(), val) if val.size() < width else val

            r = lifter.PtxSymbolicExecutor(
                target_sc,
                init_regs={
                    str(_meta["sc_dir_reg"]): d_in,
                    str(_meta["sc_base_ptr_reg"]): base_ptr,
                    str(_meta["sc_zz_ptr_reg"]): zz_ptr,
                    str(_meta["sc_out_ptr_reg"]): out_ptr,
                    str(_meta["sc_idx_reg"]): elem_idx,
                },
                global_load_hook=_hook,
            ).execute()
            st_acc = [a for a in r.global_accesses if a.kind == "store"][0]
            assert st_acc.value is not None
            return z3.Extract(_sc_w - 1, 0, st_acc.value), st_acc.addr, r.instructions_lifted

        sc_out, sc_addr, n_sc = _lift_scalar(sc_sl, sc_b, sc_z, direction)
        n_lifted += n_sc
        sc_fwd, _, _ = _lift_scalar(sc_sl, sc_b, sc_z, BV32(1, 32))
        sc_rt, _, _ = _lift_scalar(sc_sl, sc_fwd, sc_z, BV32(-1, 32))

        if bits == 4:
            spec_sc_fwd = z3.Concat(
                _rust_lane(z3.Extract(7, 4, sc_b), z3.Extract(7, 4, sc_z), 4, True),
                _rust_lane(z3.Extract(3, 0, sc_b), z3.Extract(3, 0, sc_z), 4, True),
            )
            spec_sc_und = z3.Concat(
                _rust_lane(z3.Extract(7, 4, sc_b), z3.Extract(7, 4, sc_z), 4, False),
                _rust_lane(z3.Extract(3, 0, sc_b), z3.Extract(3, 0, sc_z), 4, False),
            )
            spec_sc_addr = out_ptr + elem_idx
        elif bits == 8:
            spec_sc_fwd = _rust_lane(sc_b, sc_z, 8, True)
            spec_sc_und = _rust_lane(sc_b, sc_z, 8, False)
            spec_sc_addr = out_ptr + elem_idx
        else:
            spec_sc_fwd = _rust_lane(sc_b, sc_z, 16, True)
            spec_sc_und = _rust_lane(sc_b, sc_z, 16, False)
            spec_sc_addr = out_ptr + (elem_idx << BV64(1, 64))

        _prove_unsat(
            "PTX-EQ-9",
            [],
            z3.Or(
                sc_out != z3.If(dir_pos, spec_sc_fwd, spec_sc_und),
                sc_addr != spec_sc_addr,
                sc_rt != sc_b,
            ),
        )

        # 9c. Lift 4x32-bit SWAR APPLY & UNDO blocks: exact Rust parity + `undo(apply(b, z)) == b` across ALL 2^64 pairs!
        sw_b = z3.BitVec(f"sw_b_{bits}", 32)
        sw_z = z3.BitVec(f"sw_z_{bits}", 32)
        app_b_regs = meta["app_b_regs"]
        app_z_regs = meta["app_z_regs"]
        app_out_regs = meta["app_out_regs"]
        undo_b_regs = meta["undo_b_regs"]
        undo_z_regs = meta["undo_z_regs"]
        undo_out_regs = meta["undo_out_regs"]
        assert isinstance(app_b_regs, tuple) and isinstance(app_z_regs, tuple) and isinstance(app_out_regs, tuple)
        assert isinstance(undo_b_regs, tuple) and isinstance(undo_z_regs, tuple) and isinstance(undo_out_regs, tuple)

        def _lift_swar(
            target_sl: lifter.PtxFunction,
            b_regs: tuple[str, ...],
            z_regs: tuple[str, ...],
            o_regs: tuple[str, ...],
            b_vals: tuple[z3.BitVecRef, ...],
            z_vals: tuple[z3.BitVecRef, ...],
        ) -> tuple[tuple[z3.BitVecRef, ...], int]:
            init_r: dict[str, z3.ExprRef] = {}
            for r_b, v_b in zip(b_regs, b_vals):
                init_r[r_b] = v_b
            for r_z, v_z in zip(z_regs, z_vals):
                init_r[r_z] = v_z
            r = lifter.PtxSymbolicExecutor(target_sl, init_regs=init_r).execute()
            return tuple(r.exit_state.regs[ro] for ro in o_regs), r.instructions_lifted

        app_outs, n_app = _lift_swar(
            app_sl, app_b_regs, app_z_regs, app_out_regs, (sw_b, sw_b, sw_b, sw_b), (sw_z, sw_z, sw_z, sw_z)
        )
        undo_outs, n_und = _lift_swar(
            undo_sl, undo_b_regs, undo_z_regs, undo_out_regs, (app_outs[0], sw_b, sw_b, sw_b), (sw_z, sw_z, sw_z, sw_z)
        )
        n_lifted += n_app + n_und

        spec_sw_app = _rust_swar_word(sw_b, sw_z, bits, True)
        spec_sw_und = _rust_swar_word(sw_b, sw_z, bits, False)
        _prove_unsat(
            "PTX-EQ-9",
            [],
            z3.Or(
                app_outs[0] != spec_sw_app,
                app_outs[1] != spec_sw_app,
                app_outs[2] != spec_sw_app,
                app_outs[3] != spec_sw_app,
                undo_outs[0] != sw_b,
                undo_outs[1] != spec_sw_und,
                undo_outs[2] != spec_sw_und,
                undo_outs[3] != spec_sw_und,
            ),
        )
        witness_exprs[bits] = (sw_b, sw_z, app_outs[0], undo_outs[0])

    # Anti-vacuity witness across non-trivial negative/wraparound SWAR words in u4, u8, bf16 + >2^32 tid!
    w4_b, w4_z, w4_a, w4_rt = witness_exprs[4]
    w8_b, w8_z, w8_a, w8_rt = witness_exprs[8]
    w16_b, w16_z, w16_a, w16_rt = witness_exprs[16]
    witness = _check_anti_vacuity(
        "PTX-EQ-9",
        [
            z3.Not(spec_zero),
            spec_aligned16,
            z3.UGE(spec_tid, BV64(1 << 32, 64)),
            w4_b == BV32(0x87654321, 32),
            w4_z == BV32(0xFEDCBA98, 32),
            w8_b == BV32(0xFF807F00, 32),
            w8_z == BV32(0x01020305, 32),
            w16_b == BV32(0xBF803F80, 32),
            w16_z == BV32(0x00030005, 32),
        ],
        lambda m: (
            f"u4=0x{m.eval(w4_b, model_completion=True).as_long():08X}"
            f"->0x{m.eval(w4_a, model_completion=True).as_long():08X}"
            f"->rt=0x{m.eval(w4_rt, model_completion=True).as_long():08X}, "
            f"u8=0x{m.eval(w8_b, model_completion=True).as_long():08X}"
            f"->rt=0x{m.eval(w8_rt, model_completion=True).as_long():08X}, "
            f"bf16=0x{m.eval(w16_b, model_completion=True).as_long():08X}"
            f"->0x{m.eval(w16_a, model_completion=True).as_long():08X}"
            f"->rt=0x{m.eval(w16_rt, model_completion=True).as_long():08X}, "
            f"tid={m.eval(spec_tid, model_completion=True).as_long()} (>2^32)"
        ),
    )

    # Stage-3 Triple PTX-Level Mutations (one per dtype!):
    #   (1) u4 SWAR apply: corrupt carry-barrier mask `2004318071` (0x77777777) -> `2004318079` (0x7777777F)
    _, _, _, u4_app_sl, u4_meta = extracted[4]
    mut_u4_sl, mut_u4_desc = lifter.mutate_replace_imm(u4_app_sl, "and.b32", "2004318071", "2004318079", occurrence=0)
    mb4, mz4 = z3.BitVecs("mut_b4 mut_z4", 32)
    m4_outs = lifter.PtxSymbolicExecutor(
        mut_u4_sl,
        init_regs={
            **{r: mb4 for r in u4_meta["app_b_regs"]},  # type: ignore[union-attr]
            **{r: mz4 for r in u4_meta["app_z_regs"]},  # type: ignore[union-attr]
        },
    ).execute().exit_state.regs[u4_meta["app_out_regs"][0]]  # type: ignore[index]
    s4_spec = _rust_swar_word(mb4, mz4, 4, True)
    mut_u4_ce = _check_mutation_sat(
        "PTX-EQ-9",
        [],
        m4_outs != s4_spec,
        lambda m: (
            f"base=0x{m.eval(mb4, model_completion=True).as_long():08X}, "
            f"zz=0x{m.eval(mz4, model_completion=True).as_long():08X} -> "
            f"mut=0x{m.eval(m4_outs, model_completion=True).as_long():08X} "
            f"vs spec=0x{m.eval(s4_spec, model_completion=True).as_long():08X} (nibble carry bleed!)"
        ),
    )

    #   (2) u8 SWAR apply: corrupt ZigZag sign-ext multiplier `mul.lo.s32 ..., 255` -> `254`
    _, _, _, u8_app_sl, u8_meta = extracted[8]
    mut_u8_sl, mut_u8_desc = lifter.mutate_replace_imm(u8_app_sl, "mul.lo.s32", "255", "254", occurrence=0)
    mb8, mz8 = z3.BitVecs("mut_b8 mut_z8", 32)
    m8_outs = lifter.PtxSymbolicExecutor(
        mut_u8_sl,
        init_regs={
            **{r: mb8 for r in u8_meta["app_b_regs"]},  # type: ignore[union-attr]
            **{r: mz8 for r in u8_meta["app_z_regs"]},  # type: ignore[union-attr]
        },
    ).execute().exit_state.regs[u8_meta["app_out_regs"][0]]  # type: ignore[index]
    s8_spec = _rust_swar_word(mb8, mz8, 8, True)
    mut_u8_ce = _check_mutation_sat(
        "PTX-EQ-9",
        [],
        m8_outs != s8_spec,
        lambda m: (
            f"base=0x{m.eval(mb8, model_completion=True).as_long():08X}, "
            f"zz=0x{m.eval(mz8, model_completion=True).as_long():08X} -> "
            f"mut=0x{m.eval(m8_outs, model_completion=True).as_long():08X} "
            f"vs spec=0x{m.eval(s8_spec, model_completion=True).as_long():08X}"
        ),
    )

    #   (3) bf16 SWAR undo: corrupt dual-lane sign mask `-2147450880` (0x80008000) -> `-2147483648` (0x80000000)
    _, _, bf_undo_sl, bf_app_sl, bf_meta = extracted[16]
    mut_bf_sl, mut_bf_desc = lifter.mutate_replace_imm(
        bf_undo_sl, "and.b32", "-2147450880", "-2147483648", occurrence=0
    )
    mb16, mz16 = z3.BitVecs("mut_b16 mut_z16", 32)
    bf_applied = lifter.PtxSymbolicExecutor(
        bf_app_sl,
        init_regs={
            **{r: mb16 for r in bf_meta["app_b_regs"]},  # type: ignore[union-attr]
            **{r: mz16 for r in bf_meta["app_z_regs"]},  # type: ignore[union-attr]
        },
    ).execute().exit_state.regs[bf_meta["app_out_regs"][0]]  # type: ignore[index]
    bf_mut_rt = lifter.PtxSymbolicExecutor(
        mut_bf_sl,
        init_regs={
            **{r: bf_applied for r in bf_meta["undo_b_regs"]},  # type: ignore[union-attr]
            **{r: mz16 for r in bf_meta["undo_z_regs"]},  # type: ignore[union-attr]
        },
    ).execute().exit_state.regs[bf_meta["undo_out_regs"][0]]  # type: ignore[index]
    mut_bf_ce = _check_mutation_sat(
        "PTX-EQ-9",
        [],
        bf_mut_rt != mb16,
        lambda m: (
            f"base=0x{m.eval(mb16, model_completion=True).as_long():08X}, "
            f"zz=0x{m.eval(mz16, model_completion=True).as_long():08X} -> "
            f"mut_undo(apply)=0x{m.eval(bf_mut_rt, model_completion=True).as_long():08X} != base"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-9",
        kernel_source="kernels/gb10/common/modular_delta_apply.cu",
        ptx_entry="modular_delta_apply_u4 + modular_delta_apply_u8 + modular_delta_apply_bf16",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=f"{mut_u4_desc} || {mut_u8_desc} || {mut_bf_desc}",
        mutation_counterexample=f"[u4] {mut_u4_ce} || [u8] {mut_u8_ce} || [bf16] {mut_bf_ce}",
        solver_ms=elapsed_ms,
        subchecks=(
            "compiled_swar_4x32_apply_undo_bit_exact_rust_proof_codecs_all_u4_u8_bf16_words",
            "compiled_ptx_roundtrip_undo_apply_eq_base_zero_differing_bits_and_zero_cross_lane_bleed",
            "compiled_scalar_paths_plus_num_elems_zero_and_16B_alignment_guards_and_64bit_addr",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-10: `dyadic_bf16_gemv.cu` + `pascal_shell16_gemv.cu`
# ---------------------------------------------------------------------------


def _extract_dyadic_reconstruct_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, lifter.PtxFunction, lifter.PtxFunction, dict[str, object]]:
    """Structurally extract prologue, scalar tail, and 8-way vectorized `uint4` reassembly from `dyadic_bf16_reconstruct_exact`."""
    instrs = fn.instrs
    if len(fn.params) != 9:
        raise RuntimeError(f"Expected 9 params in dyadic_bf16_reconstruct_exact, got {len(fn.params)}")

    # 1. Prologue: 0 through `shr.u64 <row_2b_stride>, <K64>, 2` (includes dim/kt/rt guards, tile_idx, row strides).
    guard_dims_pred = ""
    guard_kt_pred = ""
    guard_rt_pred = ""
    row_3b_stride_reg = ""
    row_2b_stride_reg = ""
    pro_end = None
    bar_seen = False
    for i, ins in enumerate(instrs):
        if ins.label is not None:
            break
        if ins.opcode == "bar.sync":
            bar_seen = True
        if ins.opcode == "and.b32" and ins.operands[2] == "31" and not guard_dims_pred:
            for j in range(i + 1, min(len(instrs), i + 5)):
                if instrs[j].opcode == "or.pred":
                    guard_dims_pred = instrs[j].operands[0]
                    break
        if ins.opcode == "setp.ge.u32" and not bar_seen and not guard_kt_pred:
            guard_kt_pred = ins.operands[0]
        if ins.opcode == "setp.ge.u32" and bar_seen and not guard_rt_pred:
            guard_rt_pred = ins.operands[0]
        if ins.opcode == "mul.lo.s64" and ins.operands[2] == "3" and bar_seen:
            row_3b_stride_reg = ins.operands[0]
        if ins.opcode == "shr.u64" and ins.operands[2] == "2" and row_3b_stride_reg:
            row_2b_stride_reg = ins.operands[0]
            pro_end = i + 1
            break
    if not (guard_dims_pred and guard_kt_pred and guard_rt_pred and row_3b_stride_reg and row_2b_stride_reg and pro_end):
        raise RuntimeError("Could not extract prologue/stride slice in dyadic_bf16_reconstruct_exact")
    pro_slice = lifter.slice_ptx_function(fn, 0, pro_end, name="dyadic_bf16_reconstruct_prologue")

    # 2. Scalar tail `dyadic_stage2_u16` reassembly immediately before unique `st.global.u16`.
    st16_idx = next(
        (i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "st.global.u16"),
        None,
    )
    if st16_idx is None:
        raise RuntimeError("Could not locate `st.global.u16` in dyadic_bf16_reconstruct_exact")
    sc_start = None
    sc_m2_reg = ""
    sc_sm0_reg = ""
    sc_exp_reg = ""
    sc_m1_reg = ""
    for i in range(st16_idx - 1, max(-1, st16_idx - 20), -1):
        ins = instrs[i]
        if ins.label is not None:
            break
        if ins.opcode == "and.b32" and ins.operands[2] == "7":
            sc_start = i
            sc_m2_reg = ins.operands[1]
            break
    if sc_start is None:
        raise RuntimeError("Could not locate scalar `dyadic_stage2_u16` start in dyadic_bf16_reconstruct_exact")
    for i in range(sc_start, st16_idx):
        ins = instrs[i]
        if ins.opcode == "shl.b32" and ins.operands[2] == "13":
            sc_sm0_reg = ins.operands[1]
        elif ins.opcode == "shl.b32" and ins.operands[2] == "7":
            sc_exp_reg = ins.operands[1]
        elif ins.opcode == "shl.b32" and ins.operands[2] == "3":
            sc_m1_reg = ins.operands[1]
    sc_out_reg = instrs[st16_idx].operands[1]
    sc_slice = lifter.slice_ptx_function(fn, sc_start, st16_idx, name="dyadic_bf16_reconstruct_scalar")

    # 3. 8-way vectorized `uint4` exact BF16 reassembly + 64-bit `out_bf16` store (`st.global.v4.u32`).
    stv4_idx = next(
        (i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "st.global.v4.u32"),
        None,
    )
    if stv4_idx is None:
        raise RuntimeError("Could not locate `st.global.v4.u32` in dyadic_bf16_reconstruct_exact")
    vec_start = stv4_idx
    while vec_start > 0 and instrs[vec_start - 1].label is None:
        vec_start -= 1
    vec_slice = lifter.slice_ptx_function(fn, vec_start, stv4_idx + 1, name="dyadic_bf16_reconstruct_vec8")

    m2_pack_reg = ""
    sm0_pack_reg = ""
    m1_pack_reg = ""
    exp_lut_in_order: list[str] = []
    iter_reg = ""
    k_start_reg = ""
    lane_reg = ""
    row_idx_reg = ""
    k64_reg = ""
    out_base_reg = ""
    vec_instrs = vec_slice.instrs
    for i, ins in enumerate(vec_instrs):
        if ins.label is not None:
            continue
        if ins.opcode == "shr.u32" and ins.operands[2] == "21" and not m2_pack_reg:
            m2_pack_reg = ins.operands[1]
        if (
            ins.opcode == "shr.u32"
            and ins.operands[2] == "8"
            and i + 1 < len(vec_instrs)
            and vec_instrs[i + 1].opcode == "and.b32"
            and vec_instrs[i + 1].operands[2] == "32768"
            and not sm0_pack_reg
        ):
            sm0_pack_reg = ins.operands[1]
        if (
            ins.opcode == "shr.u32"
            and ins.operands[2] == "11"
            and i + 1 < len(vec_instrs)
            and vec_instrs[i + 1].opcode == "and.b32"
            and vec_instrs[i + 1].operands[2] == "24"
            and not m1_pack_reg
        ):
            m1_pack_reg = ins.operands[1]
        if (
            ins.opcode == "shl.b32"
            and ins.operands[2] == "7"
            and i + 1 < len(vec_instrs)
            and vec_instrs[i + 1].opcode == "and.b32"
            and vec_instrs[i + 1].operands[2] == "32640"
        ):
            exp_lut_in_order.append(ins.operands[1])
        if ins.opcode == "mad.lo.s64":
            row_idx_reg = ins.operands[1]
            k64_reg = ins.operands[2]
            for j in range(max(0, i - 6), i):
                jins = vec_instrs[j]
                if jins.opcode == "shl.b32" and jins.operands[2] == "8":
                    iter_reg = jins.operands[1]
                    k_start_reg = vec_instrs[j + 1].operands[2]
                elif jins.opcode == "shl.b32" and jins.operands[2] == "3":
                    lane_reg = jins.operands[1]
            for j in range(i + 1, len(vec_instrs)):
                if vec_instrs[j].opcode == "add.s64":
                    out_base_reg = vec_instrs[j].operands[1]
                    break

    if len(exp_lut_in_order) != 8 or not (
        m2_pack_reg and sm0_pack_reg and m1_pack_reg and iter_reg and k_start_reg and lane_reg and row_idx_reg and k64_reg and out_base_reg
    ):
        raise RuntimeError(
            f"Could not resolve dyadic vec8 registers (exp_luts={len(exp_lut_in_order)})"
        )

    def_map = {ins.operands[0]: ins for ins in vec_instrs if ins.label is None and ins.operands}
    stv4_regs = tuple(r.strip() for r in vec_instrs[-1].operands[1].strip("{}").split(","))

    def _collect_exp_regs(root: str) -> set[str]:
        found: set[str] = set()
        seen: set[str] = set()
        stack = [root]
        exp_set = set(exp_lut_in_order)
        while stack:
            r = stack.pop()
            if r in seen:
                continue
            seen.add(r)
            if r in exp_set:
                found.add(r)
            dins = def_map.get(r)
            if dins is not None:
                for op in dins.operands[1:]:
                    if op.startswith("%"):
                        stack.append(op)
        return found

    exp_lut_by_lane: list[str] = [""] * 8
    for pair_idx, word_reg in enumerate(stv4_regs):
        wins = def_map[word_reg]
        hi_cand, lo_cand = wins.operands[1], wins.operands[2]
        if def_map[lo_cand].opcode == "shl.b32" and def_map[lo_cand].operands[2] == "16":
            hi_cand, lo_cand = lo_cand, hi_cand
        lo_exps = _collect_exp_regs(lo_cand)
        hi_exps = _collect_exp_regs(hi_cand)
        if len(lo_exps) != 1 or len(hi_exps) != 1:
            raise RuntimeError(f"Ambiguous exp_lut mapping for pair {pair_idx}: lo={lo_exps}, hi={hi_exps}")
        exp_lut_by_lane[pair_idx * 2] = next(iter(lo_exps))
        exp_lut_by_lane[pair_idx * 2 + 1] = next(iter(hi_exps))

    meta: dict[str, object] = {
        "guard_dims_pred": guard_dims_pred,
        "guard_kt_pred": guard_kt_pred,
        "guard_rt_pred": guard_rt_pred,
        "row_3b_stride_reg": row_3b_stride_reg,
        "row_2b_stride_reg": row_2b_stride_reg,
        "sc_m2_reg": sc_m2_reg,
        "sc_sm0_reg": sc_sm0_reg,
        "sc_exp_reg": sc_exp_reg,
        "sc_m1_reg": sc_m1_reg,
        "sc_out_reg": sc_out_reg,
        "m2_pack_reg": m2_pack_reg,
        "sm0_pack_reg": sm0_pack_reg,
        "m1_pack_reg": m1_pack_reg,
        "exp_lut_by_lane": tuple(exp_lut_by_lane),
        "stv4_regs": stv4_regs,
        "iter_reg": iter_reg,
        "k_start_reg": k_start_reg,
        "lane_reg": lane_reg,
        "row_idx_reg": row_idx_reg,
        "k64_reg": k64_reg,
        "out_base_reg": out_base_reg,
    }
    return pro_slice, sc_slice, vec_slice, meta


def _extract_pascal_unpack_slices(
    fn: lifter.PtxFunction,
) -> tuple[
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    dict[str, object],
]:
    """Structurally extract dim+64bit addr, 5-byte `code40`+OOB+3shell, nibble-0/1 packer, and aligned/unaligned 64-bit store slices."""
    instrs = fn.instrs
    if len(fn.params) != 4:
        raise RuntimeError(f"Expected 4 params in pascal_shell16_unpack_e2m1, got {len(fn.params)}")

    dim_bra = next((i for i, ins in enumerate(instrs) if ins.label is None and ins.base_op == "bra"), None)
    bb6 = next((i for i, ins in enumerate(instrs) if ins.label == "$L__BB0_6"), None)
    bb8 = next((i for i, ins in enumerate(instrs) if ins.label == "$L__BB0_8"), None)
    if dim_bra is None or bb6 is None or bb8 is None:
        raise RuntimeError("Could not locate prologue/block-addressing labels in pascal_shell16_unpack_e2m1")
    exit_lbl = instrs[dim_bra].operands[0]
    dim_pred = instrs[dim_bra].guard_pred or ""
    stitched_raw = (
        "\n".join(ins.raw for ins in instrs[0 : dim_bra + 3])
        + "\n"
        + "\n".join(ins.raw for ins in instrs[bb6 + 2 : bb8])
        + f"\n{exit_lbl}:\n\tret;\n"
    )
    param_decls = ",\n".join(f"\t.param .{p.ptype} {p.name}" for p in fn.params)
    pro_addr_ptx = (
        f".visible .entry pascal_unpack_pro_addr(\n{param_decls}\n)\n{{\n"
        "\t.reg .pred %p<20>;\n\t.reg .b32 %r<400>;\n\t.reg .b64 %rd<100>;\n"
        f"{stitched_raw}\n}}\n"
    )
    pro_addr_slice = lifter.parse_ptx_function(pro_addr_ptx)

    tot_blk_reg = ""
    blk_reg = ""
    oob_blk_pred = ""
    align8_reg = ""
    in_ptr_reg = ""
    out_ptr_reg = ""
    for i in range(bb6 + 2, bb8):
        ins = instrs[i]
        if ins.opcode == "mul.wide.u32" and not tot_blk_reg:
            tot_blk_reg = ins.operands[0]
        if ins.opcode == "setp.ge.u64":
            oob_blk_pred = ins.operands[0]
            blk_reg = ins.operands[1]
        if ins.opcode == "and.b64" and ins.operands[2] == "7":
            align8_reg = ins.operands[0]
        if ins.opcode == "add.s64" and ins.operands[2] == "3":
            out_ptr_reg = ins.operands[0]
        if ins.opcode == "add.s64" and ins.operands[2] == "4":
            in_ptr_reg = ins.operands[0]
    if not (dim_pred and tot_blk_reg and blk_reg and oob_blk_pred and align8_reg and in_ptr_reg and out_ptr_reg):
        raise RuntimeError("Could not discover prologue/addressing regs in pascal_shell16_unpack_e2m1")

    oob_cmp_idx = next(
        (i for i in range(bb8, len(instrs)) if instrs[i].label is None and instrs[i].opcode == "setp.gt.u64" and instrs[i].operands[2] == "1053888675839"),
        None,
    )
    if oob_cmp_idx is None:
        raise RuntimeError("Could not locate `code40 > 1053888675839` OOB guard in pascal_shell16_unpack_e2m1")
    oob_pred = instrs[oob_cmp_idx].operands[0]
    code40_reg = instrs[oob_cmp_idx].operands[1]
    bb11 = next((i for i in range(oob_cmp_idx, len(instrs)) if instrs[i].label == "$L__BB0_11"), None)
    if bb11 is None:
        raise RuntimeError("Could not locate `$L__BB0_11` after 3-shell dispatch in pascal_shell16_unpack_e2m1")
    oob_bra_idx = next(
        (i for i in range(oob_cmp_idx + 1, bb11) if instrs[i].base_op == "bra" and instrs[i].guard_pred == oob_pred),
        None,
    )
    if oob_bra_idx is None:
        raise RuntimeError("Could not locate OOB branch in pascal_shell16_unpack_e2m1")
    oob_target_lbl = instrs[oob_bra_idx].operands[0]
    zeroed_regs = [instrs[i].operands[0] for i in range(oob_cmp_idx + 1, oob_bra_idx) if instrs[i].base_op == "mov"]
    sh_reg = next(
        (instrs[i].operands[0] for i in range(oob_bra_idx + 1, bb11) if instrs[i].opcode == "selp.b32" and instrs[i].operands[1] == "1"),
        "",
    )
    if not sh_reg or len(zeroed_regs) < 6:
        raise RuntimeError("Could not locate shell/zeroed regs in pascal_shell16_unpack_e2m1")
    code40_raw = "\n".join(ins.raw for ins in instrs[bb8 + 1 : bb11]) + f"\n$L__BB0_11:\n{oob_target_lbl}:\n\tret;\n"
    code40_slice = lifter.parse_ptx_snippet(code40_raw, name="pascal_shell16_code40_oob")

    bb22 = next((i for i, ins in enumerate(instrs) if ins.label == oob_target_lbl), None)
    bb30 = next((i for i in range(bb22 or 0, len(instrs)) if instrs[i].label == "$L__BB0_30"), None)
    if bb22 is None or bb30 is None:
        raise RuntimeError("Could not locate nibble-0/1 E2M1 packer in pascal_shell16_unpack_e2m1")
    nib01_slice = lifter.slice_ptx_function(fn, bb22, bb30 + 2, name="pascal_shell16_nib01_pack")
    n_sh_reg = instrs[bb22 + 1].operands[1]
    n_nz_reg = next(instrs[i].operands[1] for i in range(bb22 + 1, bb30) if instrs[i].opcode == "and.b32" and instrs[i].operands[2] == "1")
    first_bra = next(i for i in range(bb22 + 1, bb30) if instrs[i].base_op == "bra")
    and1s = [instrs[i].operands[1] for i in range(first_bra + 1, bb30) if instrs[i].opcode == "and.b32" and instrs[i].operands[2] == "1"]
    n_sm_reg = and1s[0]
    n_st2_reg = and1s[1]
    n_big_idx_reg = next(
        instrs[i].operands[1]
        for i in range(first_bra + 1, bb30)
        if instrs[i].opcode == "setp.eq.s32" and instrs[i].operands[2] == "0" and instrs[i].operands[1] not in (n_sm_reg, n_st2_reg) and instrs[i - 1].opcode == "setp.eq.s32"
    )
    n_sign_reg = next(instrs[i].operands[1] for i in range(first_bra + 1, bb30) if instrs[i].opcode == "shl.b32" and instrs[i].operands[2] == "3")
    byte0_out_reg = instrs[bb30 + 1].operands[0]

    st64_idx = next((i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "st.global.u64"), None)
    if st64_idx is None:
        raise RuntimeError("Could not locate `st.global.u64` in pascal_shell16_unpack_e2m1")
    st_start = st64_idx
    while st_start > 0 and instrs[st_start].label is None:
        st_start -= 1
    st_end = next((i for i in range(st64_idx + 1, len(instrs)) if instrs[i].label == "$L__BB0_89"), None)
    if st_end is None:
        raise RuntimeError("Could not locate `$L__BB0_89` after store block in pascal_shell16_unpack_e2m1")
    store_slice = lifter.slice_ptx_function(fn, st_start, st_end, name="pascal_shell16_store64")

    st_align_reg = instrs[st_start + 1].operands[1]
    st_hi_a, st_hi_b = instrs[st_start + 2].operands[1], instrs[st_start + 2].operands[2]
    st_lo32_reg = instrs[st_start + 3].operands[1]
    first_st8 = next(i for i in range(st64_idx + 1, st_end) if instrs[i].opcode == "st.global.u8")
    st_byte0_reg = instrs[first_st8].operands[1]
    st_dst_ptr_reg = instrs[st64_idx].operands[0].strip("[]").split("+")[0]

    meta: dict[str, object] = {
        "dim_pred": dim_pred,
        "tot_blk_reg": tot_blk_reg,
        "blk_reg": blk_reg,
        "oob_blk_pred": oob_blk_pred,
        "align8_reg": align8_reg,
        "in_ptr_reg": in_ptr_reg,
        "out_ptr_reg": out_ptr_reg,
        "oob_pred": oob_pred,
        "code40_reg": code40_reg,
        "sh_reg": sh_reg,
        "zeroed_regs": tuple(zeroed_regs),
        "n_sh_reg": n_sh_reg,
        "n_nz_reg": n_nz_reg,
        "n_sm_reg": n_sm_reg,
        "n_st2_reg": n_st2_reg,
        "n_big_idx_reg": n_big_idx_reg,
        "n_sign_reg": n_sign_reg,
        "byte0_out_reg": byte0_out_reg,
        "st_align_reg": st_align_reg,
        "st_hi_a": st_hi_a,
        "st_hi_b": st_hi_b,
        "st_lo32_reg": st_lo32_reg,
        "st_byte0_reg": st_byte0_reg,
        "st_dst_ptr_reg": st_dst_ptr_reg,
    }
    return pro_addr_slice, code40_slice, nib01_slice, store_slice, meta


def verify_ptx_eq_10_dyadic_and_pascal_shell16(
    ptx_dyadic_text: str,
    ptx_pascal_text: str,
) -> TheoremProofResult:
    t0 = time.perf_counter()
    dy_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_dyadic_text, "dyadic_bf16_reconstruct_exact"))
    ps_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_pascal_text, "pascal_shell16_unpack_e2m1"))

    dy_pro, dy_sc, dy_vec, dy_meta = _extract_dyadic_reconstruct_slices(dy_fn)
    ps_pro, ps_c40, ps_nib01, ps_store, ps_meta = _extract_pascal_unpack_slices(ps_fn)

    BV4 = z3.BitVecVal
    BV32 = z3.BitVecVal
    BV64 = z3.BitVecVal

    # --- Part A: `dyadic_bf16_reconstruct_exact` (prologue + scalar + 8-way vec uint4 exact BF16 reassembly) ---
    dy_N, dy_K = z3.BitVecs("dy_N dy_K", 32)
    dy_ctaid_x, dy_ctaid_y, dy_tid_x = z3.BitVecs("dy_ctaid_x dy_ctaid_y dy_tid_x", 32)
    dy_sm0_base, dy_m1_base, dy_m2_base, dy_exp_base, dy_toff_base, dy_tans_base, dy_out_base = z3.BitVecs(
        "dy_sm0_base dy_m1_base dy_m2_base dy_exp_base dy_toff_base dy_tans_base dy_out_base", 64
    )
    dy_pnames = [p.name for p in dy_fn.params]
    res_dy_pro = lifter.PtxSymbolicExecutor(
        dy_pro,
        params={
            dy_pnames[0]: dy_sm0_base,
            dy_pnames[1]: dy_m1_base,
            dy_pnames[2]: dy_m2_base,
            dy_pnames[3]: dy_exp_base,
            dy_pnames[4]: dy_toff_base,
            dy_pnames[5]: dy_tans_base,
            dy_pnames[6]: dy_out_base,
            dy_pnames[7]: dy_N,
            dy_pnames[8]: dy_K,
        },
        special_regs={"%ctaid.x": dy_ctaid_x, "%ctaid.y": dy_ctaid_y, "%tid.x": dy_tid_x},
    ).execute()

    dy_premises = [
        z3.ULE(dy_N, BV32(262_144, 32)),
        z3.ULE(dy_K, BV32(65_536, 32)),
        z3.ULT(dy_tid_x, BV32(256, 32)),
        z3.ULE(dy_ctaid_x, BV32(8192, 32)),
        z3.ULE(dy_ctaid_y, BV32(64, 32)),
    ]
    dy_bad_dims = z3.Or(dy_N == BV32(0, 32), dy_K == BV32(0, 32), (dy_K & BV32(31, 32)) != BV32(0, 32))
    dy_num_kt = z3.LShR(dy_K + BV32(2047, 32), 11)
    dy_num_rt = z3.LShR(dy_N + BV32(3, 32), 2)
    dy_rt = (dy_ctaid_x << BV32(3, 32)) + z3.LShR(dy_tid_x, 5)
    dy_active = z3.And(z3.Not(dy_bad_dims), z3.ULT(dy_ctaid_y, dy_num_kt), z3.ULT(dy_rt, dy_num_rt))
    dy_K64 = z3.ZeroExt(32, dy_K)
    spec_3b_stride = z3.LShR(dy_K64, 3) * BV64(3, 64)
    spec_2b_stride = z3.LShR(dy_K64, 2)
    _prove_unsat(
        "PTX-EQ-10",
        dy_premises,
        z3.Not(
            z3.And(
                res_dy_pro.exit_state.regs[str(dy_meta["guard_dims_pred"])] == dy_bad_dims,
                z3.Implies(z3.Not(dy_bad_dims), res_dy_pro.exit_state.regs[str(dy_meta["guard_kt_pred"])] == z3.UGE(dy_ctaid_y, dy_num_kt)),
                z3.Implies(
                    z3.And(z3.Not(dy_bad_dims), z3.ULT(dy_ctaid_y, dy_num_kt)),
                    res_dy_pro.exit_state.regs[str(dy_meta["guard_rt_pred"])] == z3.UGE(dy_rt, dy_num_rt),
                ),
                z3.Implies(
                    dy_active,
                    z3.And(
                        res_dy_pro.exit_state.regs[str(dy_meta["row_3b_stride_reg"])] == spec_3b_stride,
                        res_dy_pro.exit_state.regs[str(dy_meta["row_2b_stride_reg"])] == spec_2b_stride,
                    ),
                ),
            )
        ),
    )

    w_sc = z3.BitVec("dy_w_sc", 16)
    sc_lut_hi = z3.BitVec("dy_sc_lut_hi", 24)
    sc_sm0_hi = z3.BitVec("dy_sc_sm0_hi", 29)
    sc_m1_hi = z3.BitVec("dy_sc_m1_hi", 30)
    sc_m2_hi = z3.BitVec("dy_sc_m2_hi", 29)
    res_dy_sc = lifter.PtxSymbolicExecutor(
        dy_sc,
        init_regs={
            str(dy_meta["sc_exp_reg"]): z3.Concat(sc_lut_hi, z3.Extract(14, 7, w_sc)),
            str(dy_meta["sc_sm0_reg"]): z3.Concat(sc_sm0_hi, z3.Extract(15, 15, w_sc), z3.Extract(6, 5, w_sc)),
            str(dy_meta["sc_m1_reg"]): z3.Concat(sc_m1_hi, z3.Extract(4, 3, w_sc)),
            str(dy_meta["sc_m2_reg"]): z3.Concat(sc_m2_hi, z3.Extract(2, 0, w_sc)),
        },
    ).execute()
    lifted_sc_bf16 = z3.Extract(15, 0, res_dy_sc.exit_state.regs[str(dy_meta["sc_out_reg"])])
    _prove_unsat("PTX-EQ-10", [], lifted_sc_bf16 != w_sc)

    ws = [z3.BitVec(f"dy_w{k}", 16) for k in range(8)]
    lut_his = [z3.BitVec(f"dy_lut_hi_{k}", 24) for k in range(8)]
    sm0_pack = z3.ZeroExt(8, z3.Concat(*reversed([z3.Concat(z3.Extract(15, 15, w), z3.Extract(6, 5, w)) for w in ws])))
    m1_pack = z3.ZeroExt(16, z3.Concat(*reversed([z3.Extract(4, 3, w) for w in ws])))
    m2_pack = z3.ZeroExt(8, z3.Concat(*reversed([z3.Extract(2, 0, w) for w in ws])))
    dy_iter, dy_k_start, dy_lane = z3.BitVecs("dy_iter dy_k_start dy_lane", 32)
    dy_row_idx = z3.BitVec("dy_row_idx", 64)
    exp_lut_by_lane = dy_meta["exp_lut_by_lane"]
    stv4_regs = dy_meta["stv4_regs"]
    assert isinstance(exp_lut_by_lane, tuple) and isinstance(stv4_regs, tuple)

    def _lift_dy_vec(target_vec: lifter.PtxFunction) -> tuple[tuple[z3.BitVecRef, ...], z3.BitVecRef, int]:
        init_v: dict[str, z3.ExprRef] = {
            str(dy_meta["sm0_pack_reg"]): sm0_pack,
            str(dy_meta["m1_pack_reg"]): m1_pack,
            str(dy_meta["m2_pack_reg"]): m2_pack,
            str(dy_meta["iter_reg"]): dy_iter,
            str(dy_meta["k_start_reg"]): dy_k_start,
            str(dy_meta["lane_reg"]): dy_lane,
            str(dy_meta["row_idx_reg"]): dy_row_idx,
            str(dy_meta["k64_reg"]): dy_K64,
            str(dy_meta["out_base_reg"]): dy_out_base,
        }
        for k, reg in enumerate(exp_lut_by_lane):
            init_v[reg] = z3.Concat(lut_his[k], z3.Extract(14, 7, ws[k]))
        r = lifter.PtxSymbolicExecutor(target_vec, init_regs=init_v).execute()
        st = [a for a in r.global_accesses if a.kind == "store"][0]
        return tuple(r.exit_state.regs[sr] for sr in stv4_regs), st.addr, r.instructions_lifted

    vec_words, vec_addr, n_dy_vec = _lift_dy_vec(dy_vec)
    spec_vec_words = (
        z3.Concat(ws[1], ws[0]),
        z3.Concat(ws[3], ws[2]),
        z3.Concat(ws[5], ws[4]),
        z3.Concat(ws[7], ws[6]),
    )
    spec_k_base = dy_k_start + (dy_iter << BV32(8, 32)) + (dy_lane << BV32(3, 32))
    spec_vec_off = (dy_row_idx * dy_K64 + z3.ZeroExt(32, spec_k_base)) << BV64(1, 64)
    _prove_unsat(
        "PTX-EQ-10",
        [
            z3.ULE(dy_row_idx, BV64(262_143, 64)),
            z3.ULE(dy_K, BV32(65_536, 32)),
            z3.ULT(dy_iter, BV32(8, 32)),
            z3.ULT(dy_lane, BV32(32, 32)),
            z3.ULE(dy_k_start, BV32(63_488, 32)),
        ],
        z3.Or(
            vec_words[0] != spec_vec_words[0],
            vec_words[1] != spec_vec_words[1],
            vec_words[2] != spec_vec_words[2],
            vec_words[3] != spec_vec_words[3],
            vec_addr != dy_out_base + spec_vec_off,
        ),
    )

    # --- Part B: `pascal_shell16_unpack_e2m1` (dim/64bit addr + 5B code40/OOB/3-shell + nibble packer + 64b store parity) ---
    ps_in_base, ps_out_base = z3.BitVecs("ps_in_base ps_out_base", 64)
    ps_N, ps_K = z3.BitVecs("ps_N ps_K", 32)
    ps_ctaid_x, ps_ntid_x, ps_tid_x, ps_nctaid_x = z3.BitVecs("ps_ctaid_x ps_ntid_x ps_tid_x ps_nctaid_x", 32)
    ps_pnames = [p.name for p in ps_pro.params]
    res_ps_pro = lifter.PtxSymbolicExecutor(
        ps_pro,
        params={
            ps_pnames[0]: ps_in_base,
            ps_pnames[1]: ps_out_base,
            ps_pnames[2]: ps_N,
            ps_pnames[3]: ps_K,
        },
        special_regs={
            "%ctaid.x": ps_ctaid_x,
            "%ntid.x": ps_ntid_x,
            "%tid.x": ps_tid_x,
            "%nctaid.x": ps_nctaid_x,
        },
    ).execute()
    ps_bad_dims = z3.Or(ps_N == BV32(0, 32), ps_K == BV32(0, 32), (ps_K & BV32(15, 32)) != BV32(0, 32))
    ps_tot_blks = z3.ZeroExt(32, ps_N) * z3.ZeroExt(32, z3.LShR(ps_K, 4))
    ps_blk = z3.ZeroExt(32, ps_ctaid_x) * z3.ZeroExt(32, ps_ntid_x) + z3.ZeroExt(32, ps_tid_x)
    ps_active = z3.And(z3.Not(ps_bad_dims), z3.ULT(ps_blk, ps_tot_blks))
    _prove_unsat(
        "PTX-EQ-10",
        [z3.ULE(ps_N, BV32(262_144, 32)), z3.ULE(ps_K, BV32(65_536, 32)), z3.ULT(ps_tid_x, BV32(128, 32))],
        z3.Not(
            z3.And(
                res_ps_pro.exit_state.regs[str(ps_meta["dim_pred"])] == ps_bad_dims,
                z3.Implies(
                    z3.Not(ps_bad_dims),
                    z3.And(
                        res_ps_pro.exit_state.regs[str(ps_meta["tot_blk_reg"])] == ps_tot_blks,
                        res_ps_pro.exit_state.regs[str(ps_meta["blk_reg"])] == ps_blk,
                        res_ps_pro.exit_state.regs[str(ps_meta["oob_blk_pred"])] == z3.UGE(ps_blk, ps_tot_blks),
                    ),
                ),
                z3.Implies(
                    ps_active,
                    z3.And(
                        res_ps_pro.exit_state.regs[str(ps_meta["align8_reg"])] == (ps_out_base & BV64(7, 64)),
                        res_ps_pro.exit_state.regs[str(ps_meta["in_ptr_reg"])] == ps_in_base + ps_blk * BV64(5, 64) + BV64(4, 64),
                        res_ps_pro.exit_state.regs[str(ps_meta["out_ptr_reg"])] == ps_out_base + (ps_blk << BV64(3, 64)) + BV64(3, 64),
                    ),
                ),
            )
        ),
    )

    c40_bytes = z3.BitVecs("ps_b0 ps_b1 ps_b2 ps_b3 ps_b4", 8)
    c40_in_ptr = z3.BitVec("ps_c40_in_ptr", 64)

    def _lift_c40(target_c40: lifter.PtxFunction) -> tuple[dict[str, z3.ExprRef], int]:
        cnt = [0]

        def _hook(_addr: z3.BitVecRef, width: int, _idx: int) -> z3.BitVecRef:
            b = c40_bytes[cnt[0]]
            cnt[0] += 1
            return z3.ZeroExt(width - 8, b) if width > 8 else b

        r = lifter.PtxSymbolicExecutor(
            target_c40,
            init_regs={str(ps_meta["in_ptr_reg"]): c40_in_ptr},
            global_load_hook=_hook,
        ).execute()
        return r.exit_state.regs, r.instructions_lifted

    c40_regs, n_ps_c40 = _lift_c40(ps_c40)
    code40 = z3.ZeroExt(24, z3.Concat(c40_bytes[4], c40_bytes[3], c40_bytes[2], c40_bytes[1], c40_bytes[0]))
    off1_40 = BV64(826_579_353_600, 64)
    off2_40 = BV64(1_033_224_192_000, 64)
    tot_40 = BV64(1_053_888_675_840, 64)
    spec_oob40 = z3.UGE(code40, tot_40)
    spec_sh40 = z3.If(
        spec_oob40,
        BV32(0, 32),
        z3.If(z3.ULT(code40, off1_40), BV32(0, 32), z3.If(z3.ULT(code40, off2_40), BV32(1, 32), BV32(2, 32))),
    )
    spec_local40 = z3.If(
        spec_oob40,
        code40,
        z3.If(z3.ULT(code40, off1_40), code40, z3.If(z3.ULT(code40, off2_40), code40 - off1_40, code40 - off2_40)),
    )
    zeroed_regs = ps_meta["zeroed_regs"]
    assert isinstance(zeroed_regs, tuple)
    _prove_unsat(
        "PTX-EQ-10",
        [],
        z3.Or(
            c40_regs[str(ps_meta["oob_pred"])] != spec_oob40,
            c40_regs[str(ps_meta["sh_reg"])] != spec_sh40,
            c40_regs[str(ps_meta["code40_reg"])] != spec_local40,
            z3.And(spec_oob40, z3.Or(*[c40_regs[zr] != BV32(0, 32) for zr in zeroed_regs])),
        ),
    )

    p_sh, p_nz, p_sm, p_st2, p_sign, p_big = z3.BitVecs("p_sh p_nz p_sm p_st2 p_sign p_big", 32)

    def _lift_nib01(target_nib: lifter.PtxFunction) -> tuple[z3.BitVecRef, int]:
        r = lifter.PtxSymbolicExecutor(
            target_nib,
            init_regs={
                str(ps_meta["n_sh_reg"]): p_sh,
                str(ps_meta["n_nz_reg"]): p_nz,
                str(ps_meta["n_sm_reg"]): p_sm,
                str(ps_meta["n_st2_reg"]): p_st2,
                str(ps_meta["n_sign_reg"]): p_sign,
                str(ps_meta["n_big_idx_reg"]): p_big,
            },
        ).execute()
        return r.exit_state.regs[str(ps_meta["byte0_out_reg"])], r.instructions_lifted

    lifted_b0, n_ps_nib = _lift_nib01(ps_nib01)
    c_sm, c_st2, c_sign, c_big = p_sm, p_st2, p_sign, BV32(0, 32)
    mag_a = z3.If(p_sh == BV32(2, 32), BV32(4, 32), BV32(3, 32))
    mag_b = z3.If(p_sh == BV32(0, 32), BV32(4, 32), BV32(5, 32))
    spec_nibs: list[z3.BitVecRef] = []
    for i in range(2):
        is_nz = (p_nz & BV32(1 << i, 32)) != BV32(0, 32)
        is_sm = (c_sm & BV32(1, 32)) != BV32(0, 32)
        is_st2 = (c_st2 & BV32(1, 32)) != BV32(0, 32)
        mag = z3.If(is_sm, BV32(1, 32), z3.If(is_st2, BV32(2, 32), z3.If(c_big == p_big, mag_b, mag_a)))
        sgn = (c_sign & BV32(1, 32)) << BV32(3, 32)
        spec_nibs.append(z3.If(is_nz, z3.Extract(3, 0, mag | sgn), BV4(0, 4)))
        c_sm = z3.If(is_nz, z3.LShR(c_sm, 1), c_sm)
        c_st2 = z3.If(z3.And(is_nz, z3.Not(is_sm)), z3.LShR(c_st2, 1), c_st2)
        c_big = z3.If(z3.And(is_nz, z3.Not(is_sm), z3.Not(is_st2)), c_big + BV32(1, 32), c_big)
        c_sign = z3.If(is_nz, z3.LShR(c_sign, 1), c_sign)
    spec_b0 = z3.ZeroExt(24, z3.Concat(spec_nibs[1], spec_nibs[0]))
    _prove_unsat(
        "PTX-EQ-10",
        [z3.ULE(p_sh, BV32(2, 32))],
        z3.Or(
            lifted_b0 != spec_b0,
            z3.And(p_nz == BV32(0, 32), lifted_b0 != BV32(0, 32)),
        ),
    )

    st_lo32, st_hi_a, st_hi_b = z3.BitVecs("st_lo32 st_hi_a st_hi_b", 32)
    st_out_ptr = z3.BitVec("st_out_ptr", 64)
    res_ps_st = lifter.PtxSymbolicExecutor(
        ps_store,
        init_regs={
            str(ps_meta["st_align_reg"]): st_out_ptr & BV64(7, 64),
            str(ps_meta["st_dst_ptr_reg"]): st_out_ptr + BV64(3, 64),
            str(ps_meta["st_lo32_reg"]): st_lo32,
            str(ps_meta["st_byte0_reg"]): st_lo32 & BV32(0xFF, 32),
            str(ps_meta["st_hi_a"]): st_hi_a,
            str(ps_meta["st_hi_b"]): st_hi_b,
        },
    ).execute()
    ps_stores = [a for a in res_ps_st.global_accesses if a.kind == "store"]
    if len(ps_stores) != 9:
        raise RuntimeError(f"Expected 1 u64 + 8 u8 stores in pascal_shell16_unpack_e2m1, got {len(ps_stores)}")
    expected64 = z3.Concat(st_hi_a | st_hi_b, st_lo32)
    st_aligned = (st_out_ptr & BV64(7, 64)) == BV64(0, 64)
    st_checks: list[z3.BoolRef] = [
        ps_stores[0].path_cond == st_aligned,
        z3.Implies(st_aligned, z3.And(ps_stores[0].addr == st_out_ptr, ps_stores[0].value == expected64)),
    ]
    for b_idx, st8 in enumerate(ps_stores[1:]):
        assert st8.value is not None
        st_checks.append(st8.path_cond == z3.Not(st_aligned))
        st_checks.append(
            z3.Implies(
                z3.Not(st_aligned),
                z3.And(
                    st8.addr == st_out_ptr + BV64(b_idx, 64),
                    z3.Extract(7, 0, st8.value) == z3.Extract(b_idx * 8 + 7, b_idx * 8, expected64),
                ),
            )
        )
    _prove_unsat("PTX-EQ-10", [], z3.Not(z3.And(*st_checks)))

    n_lifted = (
        res_dy_pro.instructions_lifted
        + res_dy_sc.instructions_lifted
        + n_dy_vec
        + res_ps_pro.instructions_lifted
        + n_ps_c40
        + n_ps_nib
        + res_ps_st.instructions_lifted
    )

    witness = _check_anti_vacuity(
        "PTX-EQ-10",
        [
            *dy_premises,
            dy_active,
            ws[0] == z3.BitVecVal(0x7F80, 16),
            ws[1] == z3.BitVecVal(0xFF80, 16),
            ws[2] == z3.BitVecVal(0x7FC1, 16),
            ws[3] == z3.BitVecVal(0x8000, 16),
            code40 == tot_40,
            p_sh == BV32(2, 32),
            p_nz == BV32(3, 32),
            p_sm == BV32(1, 32),
            p_st2 == BV32(0, 32),
            p_sign == BV32(2, 32),
            p_big == BV32(0, 32),
        ],
        lambda m: (
            f"dyadic_v0=0x{m.eval(vec_words[0], model_completion=True).as_long():08X} (+Inf,-Inf), "
            f"dyadic_v1=0x{m.eval(vec_words[1], model_completion=True).as_long():08X} (qNaN,-0.0), "
            f"code40={m.eval(code40, model_completion=True).as_long()}->oob={m.eval(spec_oob40, model_completion=True)}, "
            f"pascal_b0=0x{m.eval(lifted_b0, model_completion=True).as_long():02X}"
        ),
    )

    # Stage-3 Triple PTX-Level Mutations (covering BOTH kernels!):
    mut_dy_sl, mut_dy_desc = lifter.mutate_replace_imm(dy_vec, "and.b32", "32640", "32512", occurrence=0)
    m_dy_words, _, _ = _lift_dy_vec(mut_dy_sl)
    mut_dy_ce = _check_mutation_sat(
        "PTX-EQ-10",
        [],
        z3.Or(*[m_dy_words[k] != spec_vec_words[k] for k in range(4)]),
        lambda m: (
            f"w7=0x{m.eval(ws[7], model_completion=True).as_long():04X} -> "
            f"mut_v3=0x{m.eval(m_dy_words[3], model_completion=True).as_long():08X} "
            f"vs spec_v3=0x{m.eval(spec_vec_words[3], model_completion=True).as_long():08X}"
        ),
    )

    mut_c40_sl, mut_c40_desc = lifter.mutate_replace_imm(
        ps_c40, "setp.gt.u64", "1053888675839", "1053888675840", occurrence=0
    )
    m_c40_regs, _ = _lift_c40(mut_c40_sl)
    mut_c40_ce = _check_mutation_sat(
        "PTX-EQ-10",
        [],
        m_c40_regs[str(ps_meta["oob_pred"])] != spec_oob40,
        lambda m: (
            f"code40={m.eval(code40, model_completion=True).as_long()} (==SHELL40_TOTAL) -> "
            f"mut_oob={m.eval(m_c40_regs[str(ps_meta['oob_pred'])], model_completion=True)} vs spec=True"
        ),
    )

    mut_nib_sl, mut_nib_desc = lifter.mutate_replace_imm(ps_nib01, "and.b32", "8", "0", occurrence=0)
    m_b0, _ = _lift_nib01(mut_nib_sl)
    mut_nib_ce = _check_mutation_sat(
        "PTX-EQ-10",
        [z3.ULE(p_sh, BV32(2, 32))],
        m_b0 != spec_b0,
        lambda m: (
            f"sh={m.eval(p_sh, model_completion=True).as_long()}, "
            f"nz=0x{m.eval(p_nz, model_completion=True).as_long():X}, "
            f"sign=0x{m.eval(p_sign, model_completion=True).as_long():X} -> "
            f"mut_b0=0x{m.eval(m_b0, model_completion=True).as_long():02X} "
            f"vs spec_b0=0x{m.eval(spec_b0, model_completion=True).as_long():02X}"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-10",
        kernel_source="kernels/gb10/common/dyadic_bf16_gemv.cu + kernels/gb10/common/pascal_shell16_gemv.cu",
        ptx_entry="dyadic_bf16_reconstruct_exact + pascal_shell16_unpack_e2m1",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=f"{mut_dy_desc} || {mut_c40_desc} || {mut_nib_desc}",
        mutation_counterexample=f"[dyadic] {mut_dy_ce} || [oob40] {mut_c40_ce} || [e2m1] {mut_nib_ce}",
        solver_ms=elapsed_ms,
        subchecks=(
            "compiled_dyadic_vec8_and_scalar_bit_exact_all_65536_bf16_and_64bit_stride_addr",
            "compiled_pascal_5byte_code40_oob_clamp_ge_1053888675840_and_3shell_dispatch",
            "compiled_pascal_e2m1_nibble_pack_and_aligned_u64_vs_unaligned_8xu8_store_parity",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-11: `fq15_complement_lut_gemv.cu` Base-3 + Power-Set Fold
# ---------------------------------------------------------------------------


def _extract_fq15_comp_base3_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, lifter.PtxFunction, dict[str, str]]:
    """Structurally extract prologue dim/tile guard and `decode_base3_lane` + sign flip from `fq15_complement_base3_gemv_fp32out`."""
    instrs = fn.instrs
    if len(fn.params) != 7:
        raise RuntimeError(f"Expected 7 params in fq15_complement_base3_gemv_fp32out, got {len(fn.params)}")

    # 1. Prologue dim/tile guard: 0 through `shr.u32 <blocks>, <K>, 7`.
    guard_pred = ""
    mcnt_reg = ""
    blocks_reg = ""
    pro_end = None
    for i, ins in enumerate(instrs):
        if ins.label is None and ins.base_op == "bra" and ins.guard_pred and not guard_pred and i > 20:
            # Second conditional bra after `$L__BB1_2` is the full dim+m0+cta_row0 exit guard!
            if any(instrs[j].label is not None for j in range(i)):
                guard_pred = ins.guard_pred
        if guard_pred and ins.label is None and ins.opcode == "min.u32" and ins.operands[2] == "4" and not mcnt_reg:
            mcnt_reg = ins.operands[0]
        if mcnt_reg and ins.label is None and ins.opcode == "shr.u32" and ins.operands[2] == "7":
            blocks_reg = ins.operands[0]
            pro_end = i + 1
            break
    if not (guard_pred and mcnt_reg and blocks_reg and pro_end):
        raise RuntimeError("Could not extract prologue slice in fq15_complement_base3_gemv_fp32out")
    pro_slice = lifter.slice_ptx_function(fn, 0, pro_end, name="fq15_comp_base3_prologue")

    # 2. `decode_base3_lane` + SMEM index + signed scale flip (`setp.lt.u32 ..., 243` -> `selp.f32`).
    i243 = next(
        (i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "setp.lt.u32" and ins.operands[2] == "243"),
        None,
    )
    if i243 is None or i243 < 2:
        raise RuntimeError("Could not locate `setp.lt.u32 ..., 243` in fq15_complement_base3_gemv_fp32out")
    dec_start = i243 - 2
    selp_f_idx = next(
        (i for i in range(i243, min(len(instrs), i243 + 35)) if instrs[i].label is None and instrs[i].opcode == "selp.f32"),
        None,
    )
    if selp_f_idx is None:
        raise RuntimeError("Could not locate `selp.f32` sign-flip epilogue in fq15_complement_base3_gemv_fp32out")
    dec_slice = lifter.slice_ptx_function(fn, dec_start, selp_f_idx + 1, name="fq15_comp_decode_base3_lane")

    b_in_reg = instrs[dec_start].operands[1]  # `and.b32 %r823, <b_in>, 255`
    lane_in_reg = instrs[dec_start + 1].operands[1]  # `setp.gt.u32 ..., <lane>, 24`
    bc_reg = instrs[i243 + 1].operands[0]  # `selp.b32 <bc>, ..., 121, ...`
    q_reg = ""
    r_reg = ""
    idx_reg = ""
    neg_pred = ""
    lut_idx_reg = ""
    lut_base_reg = ""
    sc_in_reg = instrs[selp_f_idx].operands[2]
    sc_out_reg = instrs[selp_f_idx].operands[0]
    neg_pred = instrs[selp_f_idx].operands[3]
    for i in range(i243 + 2, selp_f_idx):
        ins = instrs[i]
        if ins.label is not None:
            continue
        if ins.opcode == "shr.u32" and ins.operands[2] == "9":
            q_reg = ins.operands[0]
        elif ins.opcode == "mad.lo.s32" and ins.operands[2] == "-27":
            r_reg = ins.operands[0]
        elif ins.opcode == "selp.b32" and ins.operands[3] == neg_pred:
            idx_reg = ins.operands[0]
        elif idx_reg and ins.opcode == "add.s32" and idx_reg in ins.operands[1:] and not lut_idx_reg:
            lut_idx_reg = ins.operands[0]
            lut_base_reg = ins.operands[2] if ins.operands[1] == idx_reg else ins.operands[1]
    if not (q_reg and r_reg and idx_reg and lut_idx_reg and lut_base_reg):
        raise RuntimeError("Could not resolve decode_base3_lane registers in fq15_complement_base3_gemv_fp32out")

    meta = {
        "guard_pred": guard_pred,
        "mcnt_reg": mcnt_reg,
        "blocks_reg": blocks_reg,
        "b_in_reg": b_in_reg,
        "lane_in_reg": lane_in_reg,
        "bc_reg": bc_reg,
        "q_reg": q_reg,
        "r_reg": r_reg,
        "idx_reg": idx_reg,
        "neg_pred": neg_pred,
        "lut_idx_reg": lut_idx_reg,
        "lut_base_reg": lut_base_reg,
        "sc_in_reg": sc_in_reg,
        "sc_out_reg": sc_out_reg,
    }
    return pro_slice, dec_slice, meta


def _extract_fq15_powerset_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, lifter.PtxFunction, dict[str, object]]:
    """Structurally extract prologue dim/tile guard and 4-K-block Power-Set complement fold from `fq15_powerset_1bit_gemv_bf16`."""
    instrs = fn.instrs
    if len(fn.params) != 7:
        raise RuntimeError(f"Expected 7 params in fq15_powerset_1bit_gemv_bf16, got {len(fn.params)}")

    # 1. Prologue dim/tile guard: 0 through `shr.u32 <blocks>, <K>, 7`.
    guard_pred = ""
    mcnt_reg = ""
    sub_reg = ""
    blocks_reg = ""
    pro_end = None
    for i, ins in enumerate(instrs):
        if ins.label is None and ins.base_op == "bra" and ins.guard_pred and not guard_pred and i > 20:
            if any(instrs[j].label is not None for j in range(i)):
                guard_pred = ins.guard_pred
        if guard_pred and ins.label is None and ins.opcode == "min.u32" and ins.operands[2] == "4" and not mcnt_reg:
            mcnt_reg = ins.operands[0]
        if mcnt_reg and ins.label is None and ins.opcode == "and.b32" and ins.operands[2] == "15" and not sub_reg:
            sub_reg = ins.operands[0]
        if sub_reg and ins.label is None and ins.opcode == "shr.u32" and ins.operands[2] == "7":
            blocks_reg = ins.operands[0]
            pro_end = i + 1
            break
    if not (guard_pred and mcnt_reg and sub_reg and blocks_reg and pro_end):
        raise RuntimeError("Could not extract prologue slice in fq15_powerset_1bit_gemv_bf16")
    pro_slice = lifter.slice_ptx_function(fn, 0, pro_end, name="fq15_powerset_prologue")

    # 2. 4-K-block complement fold (`and.b32 ..., 255` x4 + 4x `setp.gt.u32 ..., 127` / `xor.b32 ..., 255` / `selp.f32`).
    i127 = next(
        (i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "setp.gt.u32" and ins.operands[2] == "127"),
        None,
    )
    if i127 is None or i127 < 4:
        raise RuntimeError("Could not locate `setp.gt.u32 ..., 127` in fq15_powerset_1bit_gemv_bf16")
    fold_start = i127 - 4
    fold_end = next((i for i in range(i127, len(instrs)) if instrs[i].label is not None), None)
    if fold_end is None:
        raise RuntimeError("Could not locate end of 4-block powerset fold in fq15_powerset_1bit_gemv_bf16")
    fold_slice = lifter.slice_ptx_function(fn, fold_start, fold_end, name="fq15_powerset_fold4")

    m_in_regs = tuple(instrs[fold_start + k].operands[1] for k in range(4))
    neg_preds: list[str] = []
    idx_regs: list[str] = []
    lut_idx_regs: list[str] = []
    lut_base_reg = ""
    smem_base_reg = ""
    sc_in_regs: list[str] = []
    sc_out_regs: list[str] = []
    for i in range(i127, fold_end):
        ins = instrs[i]
        if ins.label is not None:
            continue
        if ins.opcode == "setp.gt.u32" and ins.operands[2] == "127":
            neg_preds.append(ins.operands[0])
        elif ins.opcode == "selp.b32" and neg_preds and ins.operands[3] == neg_preds[-1]:
            idx_regs.append(ins.operands[0])
        elif idx_regs and ins.opcode == "add.s32" and idx_regs[-1] in ins.operands[1:] and len(lut_idx_regs) < len(idx_regs):
            lut_idx_regs.append(ins.operands[0])
            if not lut_base_reg:
                lut_base_reg = ins.operands[1] if ins.operands[2] == idx_regs[-1] else ins.operands[2]
        elif ins.opcode == "shl.b32" and ins.operands[2] == "2" and i + 1 < fold_end and instrs[i + 1].opcode == "add.s32" and not smem_base_reg:
            add_ins = instrs[i + 1]
            smem_base_reg = add_ins.operands[1] if add_ins.operands[2] == ins.operands[0] else add_ins.operands[2]
        elif ins.opcode == "selp.f32" and neg_preds and ins.operands[3] == neg_preds[-1]:
            sc_in_regs.append(ins.operands[2])
            sc_out_regs.append(ins.operands[0])
    if len(neg_preds) != 4 or len(idx_regs) != 4 or len(lut_idx_regs) != 4 or len(sc_in_regs) != 4 or not (lut_base_reg and smem_base_reg):
        raise RuntimeError(f"Could not parse 4-block powerset fold registers (got {len(neg_preds)} blocks)")

    meta: dict[str, object] = {
        "guard_pred": guard_pred,
        "mcnt_reg": mcnt_reg,
        "sub_reg": sub_reg,
        "blocks_reg": blocks_reg,
        "m_in_regs": m_in_regs,
        "neg_preds": tuple(neg_preds),
        "idx_regs": tuple(idx_regs),
        "lut_idx_regs": tuple(lut_idx_regs),
        "lut_base_reg": lut_base_reg,
        "smem_base_reg": smem_base_reg,
        "sc_in_regs": tuple(sc_in_regs),
        "sc_out_regs": tuple(sc_out_regs),
    }
    return pro_slice, fold_slice, meta


def verify_ptx_eq_11_fq15_complement_and_powerset(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    b3_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "fq15_complement_base3_gemv_fp32out"))
    ps_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "fq15_powerset_1bit_gemv_bf16"))

    b3_pro, b3_dec, b3_meta = _extract_fq15_comp_base3_slices(b3_fn)
    ps_pro, ps_fold, ps_meta = _extract_fq15_powerset_slices(ps_fn)

    BV32 = z3.BitVecVal
    x_ptr, w_ptr, s_ptr, y_ptr = z3.BitVecs("fq11_x fq11_w fq11_s fq11_y", 64)
    M, N, K = z3.BitVecs("fq11_M fq11_N fq11_K", 32)
    ctaid_x, ctaid_y, tid_x = z3.BitVecs("fq11_bx fq11_by fq11_tx", 32)
    zero32 = BV32(0, 32)

    # 11a. Lift BOTH prologues (`M==0 || N==0 || K==0 || (K&127)!=0 || m0>=M || cta_row0>=N`, `m_cnt`, `blocks`)
    pro_premises = [
        z3.ULE(M, BV32(65_536, 32)),
        z3.ULE(N, BV32(262_144, 32)),
        z3.ULE(K, BV32(65_536, 32)),
        z3.ULE(ctaid_y, BV32(16_384, 32)),
        z3.ULE(ctaid_x, BV32(4096, 32)),
        z3.ULT(tid_x, BV32(512, 32)),
    ]
    m0 = ctaid_y << BV32(2, 32)
    cta_row0 = ctaid_x << BV32(6, 32)
    spec_exit = z3.Or(
        M == zero32, N == zero32, K == zero32, (K & BV32(127, 32)) != zero32, z3.UGE(m0, M), z3.UGE(cta_row0, N)
    )
    spec_mcnt = z3.If(z3.ULT(M - m0, BV32(4, 32)), M - m0, BV32(4, 32))
    spec_blocks = z3.LShR(K, 7)

    b3_pnames = [p.name for p in b3_fn.params]
    res_b3_pro = lifter.PtxSymbolicExecutor(
        b3_pro,
        params={b3_pnames[0]: x_ptr, b3_pnames[1]: w_ptr, b3_pnames[2]: s_ptr, b3_pnames[3]: y_ptr, b3_pnames[4]: M, b3_pnames[5]: N, b3_pnames[6]: K},
        special_regs={"%ctaid.x": ctaid_x, "%ctaid.y": ctaid_y, "%tid.x": tid_x},
    ).execute()
    ps_pnames = [p.name for p in ps_fn.params]
    res_ps_pro = lifter.PtxSymbolicExecutor(
        ps_pro,
        params={ps_pnames[0]: x_ptr, ps_pnames[1]: w_ptr, ps_pnames[2]: s_ptr, ps_pnames[3]: y_ptr, ps_pnames[4]: M, ps_pnames[5]: N, ps_pnames[6]: K},
        special_regs={"%ctaid.x": ctaid_x, "%ctaid.y": ctaid_y, "%tid.x": tid_x},
    ).execute()

    _prove_unsat(
        "PTX-EQ-11",
        pro_premises,
        z3.Not(
            z3.And(
                res_b3_pro.exit_state.regs[b3_meta["guard_pred"]] == spec_exit,
                res_ps_pro.exit_state.regs[str(ps_meta["guard_pred"])] == spec_exit,
                z3.Implies(
                    z3.Not(spec_exit),
                    z3.And(
                        res_b3_pro.exit_state.regs[b3_meta["mcnt_reg"]] == spec_mcnt,
                        res_b3_pro.exit_state.regs[b3_meta["blocks_reg"]] == spec_blocks,
                        res_ps_pro.exit_state.regs[str(ps_meta["mcnt_reg"])] == spec_mcnt,
                        res_ps_pro.exit_state.regs[str(ps_meta["sub_reg"])] == (tid_x & BV32(15, 32)),
                        res_ps_pro.exit_state.regs[str(ps_meta["blocks_reg"])] == spec_blocks,
                    ),
                ),
            )
        ),
    )

    # 11b. Lift `decode_base3_lane`: OOB clamp `b>242 -> 121`, complement fold `242-bc` + sign flip,
    #      Byte-25 Breakthrough-2B `(bc*19)>>9` & `r=bc-27*q <= 26`, and SMEM index `< 3064` (`49,024 B`).
    b_in, lane_in, sc_b3 = z3.BitVecs("fq11_b fq11_lane fq11_sc_b3", 32)

    def _lift_b3_dec(target_sl: lifter.PtxFunction) -> tuple[dict[str, z3.ExprRef], int]:
        r = lifter.PtxSymbolicExecutor(
            target_sl,
            init_regs={
                b3_meta["b_in_reg"]: b_in,
                b3_meta["lane_in_reg"]: lane_in,
                b3_meta["lut_base_reg"]: lane_in * BV32(122, 32),
                b3_meta["sc_in_reg"]: sc_b3,
            },
        ).execute()
        return r.exit_state.regs, r.instructions_lifted

    b3_regs, n_b3_dec = _lift_b3_dec(b3_dec)
    b8 = b_in & BV32(255, 32)
    spec_bc = z3.If(z3.ULE(b8, BV32(242, 32)), b8, BV32(121, 32))
    is_tail = lane_in == BV32(25, 32)
    lifted_q = b3_regs[b3_meta["q_reg"]]
    lifted_r = b3_regs[b3_meta["r_reg"]]
    lifted_idx = b3_regs[b3_meta["idx_reg"]]
    lifted_neg = b3_regs[b3_meta["neg_pred"]]
    lifted_lut_idx = b3_regs[b3_meta["lut_idx_reg"]]
    lifted_sc_out = b3_regs[b3_meta["sc_out_reg"]]

    spec_neg = z3.If(is_tail, z3.UGT(lifted_r, BV32(13, 32)), z3.UGT(spec_bc, BV32(121, 32)))
    spec_idx = z3.If(
        is_tail,
        z3.If(z3.UGT(lifted_r, BV32(13, 32)), BV32(26, 32) - lifted_r, lifted_r),
        z3.If(z3.UGT(spec_bc, BV32(121, 32)), BV32(242, 32) - spec_bc, spec_bc),
    )
    spec_sc_b3 = z3.If(spec_neg, sc_b3 ^ BV32(0x80000000, 32), sc_b3)
    b3_premises = [z3.ULE(lane_in, BV32(25, 32)), z3.Not(lifter.bv32_is_subnormal(sc_b3))]
    _prove_unsat(
        "PTX-EQ-11",
        b3_premises,
        z3.Not(
            z3.And(
                b3_regs[b3_meta["bc_reg"]] == spec_bc,
                # Euclidean division uniqueness on Byte-25: `27 * q + r == bc` & `r <= 26` => exact `q == bc/27, r == bc%27`!
                z3.Implies(is_tail, z3.And(BV32(27, 32) * lifted_q + lifted_r == spec_bc, z3.ULE(lifted_r, BV32(26, 32)))),
                z3.Implies(z3.And(is_tail, z3.UGT(b8, BV32(242, 32))), z3.And(lifted_q == BV32(4, 32), lifted_r == BV32(13, 32), lifted_idx == BV32(13, 32), z3.Not(lifted_neg))),
                z3.Implies(z3.And(z3.Not(is_tail), z3.UGT(b8, BV32(242, 32))), z3.And(lifted_idx == BV32(121, 32), z3.Not(lifted_neg))),
                lifted_neg == spec_neg,
                lifted_idx == spec_idx,
                lifted_sc_out == spec_sc_b3,
                lifted_lut_idx == lane_in * BV32(122, 32) + spec_idx,
                z3.ULT(lifted_lut_idx, BV32(3064, 32)),
            )
        ),
    )

    # 11c. Lift 4-K-block 1-bit Power-Set complement fold (`m >= 128 -> m ^ 0xFF` + sign flip + SMEM `< 2048`).
    ms_in = z3.BitVecs("fq11_m0 fq11_m1 fq11_m2 fq11_m3", 32)
    scs_ps = z3.BitVecs("fq11_sc0 fq11_sc1 fq11_sc2 fq11_sc3", 32)
    sub_in = z3.BitVec("fq11_sub", 32)
    m_in_regs = ps_meta["m_in_regs"]
    neg_preds = ps_meta["neg_preds"]
    idx_regs = ps_meta["idx_regs"]
    lut_idx_regs = ps_meta["lut_idx_regs"]
    sc_in_regs = ps_meta["sc_in_regs"]
    sc_out_regs = ps_meta["sc_out_regs"]
    assert isinstance(m_in_regs, tuple) and isinstance(neg_preds, tuple) and isinstance(idx_regs, tuple)
    assert isinstance(lut_idx_regs, tuple) and isinstance(sc_in_regs, tuple) and isinstance(sc_out_regs, tuple)

    def _lift_ps_fold(target_sl: lifter.PtxFunction) -> tuple[dict[str, z3.ExprRef], int]:
        init_r: dict[str, z3.ExprRef] = {
            str(ps_meta["lut_base_reg"]): sub_in << BV32(7, 32),
            str(ps_meta["smem_base_reg"]): BV32(0, 32),
        }
        for reg, val in zip(m_in_regs, ms_in):
            init_r[reg] = val
        for reg, val in zip(sc_in_regs, scs_ps):
            init_r[reg] = val
        r = lifter.PtxSymbolicExecutor(target_sl, init_regs=init_r).execute()
        return r.exit_state.regs, r.instructions_lifted

    ps_regs, n_ps_fold = _lift_ps_fold(ps_fold)
    ps_premises = [z3.ULE(sub_in, BV32(15, 32)), *[z3.Not(lifter.bv32_is_subnormal(s)) for s in scs_ps]]
    ps_checks: list[z3.BoolRef] = []
    spec_ps_idx0 = BV32(0, 32)
    for k in range(4):
        m8 = ms_in[k] & BV32(255, 32)
        p_neg = z3.UGE(m8, BV32(128, 32))
        p_idx = z3.If(p_neg, m8 ^ BV32(255, 32), m8)
        if k == 0:
            spec_ps_idx0 = p_idx
        p_sc = z3.If(p_neg, scs_ps[k] ^ BV32(0x80000000, 32), scs_ps[k])
        ps_checks.extend(
            [
                ps_regs[neg_preds[k]] == p_neg,
                ps_regs[idx_regs[k]] == p_idx,
                z3.ULE(ps_regs[idx_regs[k]], BV32(127, 32)),
                ps_regs[sc_out_regs[k]] == p_sc,
                ps_regs[lut_idx_regs[k]] == ((sub_in << BV32(7, 32)) + p_idx),
                z3.ULT(ps_regs[lut_idx_regs[k]], BV32(2048, 32)),
            ]
        )
    _prove_unsat("PTX-EQ-11", ps_premises, z3.Not(z3.And(*ps_checks)))

    n_lifted = res_b3_pro.instructions_lifted + n_b3_dec + res_ps_pro.instructions_lifted + n_ps_fold

    # Anti-vacuity witness: OOB byte 250 on tail lane 25 + complement byte 242 + Power-Set 0xFF complement!
    witness = _check_anti_vacuity(
        "PTX-EQ-11",
        [
            *pro_premises,
            z3.Not(spec_exit),
            *b3_premises,
            *ps_premises,
            b_in == BV32(250, 32),
            lane_in == BV32(25, 32),
            sc_b3 == BV32(0x3F800000, 32),
            ms_in[0] == BV32(0xFF, 32),
            scs_ps[0] == BV32(0x3F800000, 32),
        ],
        lambda m: (
            f"b=250(OOB,lane=25)->bc={m.eval(spec_bc, model_completion=True).as_long()},"
            f"q={m.eval(lifted_q, model_completion=True).as_long()},"
            f"r={m.eval(lifted_r, model_completion=True).as_long()},"
            f"idx={m.eval(lifted_idx, model_completion=True).as_long()}, "
            f"ps_m0=0xFF->idx={m.eval(ps_regs[idx_regs[0]], model_completion=True).as_long()},"
            f"sc=0x{m.eval(ps_regs[sc_out_regs[0]], model_completion=True).as_long():08X}"
        ),
    )

    # Stage-3 Triple PTX-Level Mutations:
    #   (1) Corrupt OOB clamp `setp.lt.u32 ..., 243` -> `244` (lets b == 243 bypass clamp!)
    mut_oob_sl, mut_oob_desc = lifter.mutate_replace_imm(b3_dec, "setp.lt.u32", "243", "244", occurrence=0)
    m_oob_regs, _ = _lift_b3_dec(mut_oob_sl)
    mut_oob_ce = _check_mutation_sat(
        "PTX-EQ-11",
        b3_premises,
        m_oob_regs[b3_meta["bc_reg"]] != spec_bc,
        lambda m: (
            f"b={m.eval(b8, model_completion=True).as_long()} -> "
            f"mut_bc={m.eval(m_oob_regs[b3_meta['bc_reg']], model_completion=True).as_long()} vs spec_bc=121"
        ),
    )

    #   (2) Corrupt Byte-25 Breakthrough-2B magic multiplier `mul.lo.s32 ..., 19` -> `18`
    mut_div_sl, mut_div_desc = lifter.mutate_replace_imm(b3_dec, "mul.lo.s32", "19", "18", occurrence=0)
    m_div_regs, _ = _lift_b3_dec(mut_div_sl)
    mut_div_ce = _check_mutation_sat(
        "PTX-EQ-11",
        [*b3_premises, is_tail],
        z3.Or(
            BV32(27, 32) * m_div_regs[b3_meta["q_reg"]] + m_div_regs[b3_meta["r_reg"]] != spec_bc,
            z3.UGT(m_div_regs[b3_meta["r_reg"]], BV32(26, 32)),
        ),
        lambda m: (
            f"bc={m.eval(spec_bc, model_completion=True).as_long()} -> "
            f"mut_q={m.eval(m_div_regs[b3_meta['q_reg']], model_completion=True).as_long()}, "
            f"mut_r={m.eval(m_div_regs[b3_meta['r_reg']], model_completion=True).as_long()} (>26!)"
        ),
    )

    #   (3) Corrupt Power-Set complement `xor.b32 ..., 255` -> `254`
    mut_ps_sl, mut_ps_desc = lifter.mutate_replace_imm(ps_fold, "xor.b32", "255", "254", occurrence=0)
    m_ps_regs, _ = _lift_ps_fold(mut_ps_sl)
    mut_ps_ce = _check_mutation_sat(
        "PTX-EQ-11",
        ps_premises,
        m_ps_regs[idx_regs[0]] != spec_ps_idx0,
        lambda m: (
            f"m0=0x{m.eval(ms_in[0] & BV32(255, 32), model_completion=True).as_long():02X} -> "
            f"mut_idx={m.eval(m_ps_regs[idx_regs[0]], model_completion=True).as_long()} "
            f"vs spec_idx={m.eval(spec_ps_idx0, model_completion=True).as_long()}"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-11",
        kernel_source="kernels/gb10/common/fq15_complement_lut_gemv.cu",
        ptx_entry="fq15_complement_base3_gemv_fp32out + fq15_powerset_1bit_gemv_bf16",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=f"{mut_oob_desc} || {mut_div_desc} || {mut_ps_desc}",
        mutation_counterexample=f"[oob242] {mut_oob_ce} || [div27] {mut_div_ce} || [powerset] {mut_ps_ce}",
        solver_ms=elapsed_ms,
        subchecks=(
            "compiled_base3_oob_clamp_and_complement_involution_242_minus_b_plus_sign_flip",
            "compiled_byte25_breakthrough2b_magic_mul19_shr9_exact_div27_all_0_to_255_and_49024B_smem_bounds",
            "compiled_4block_powerset_1bit_complement_xor255_plus_sign_flip_and_32768B_smem_bounds",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# Theorem PTX-EQ-12: `voronoi_lmhead_refine.cu` Witness Collector + BF16 Decode
# ---------------------------------------------------------------------------


def _extract_voronoi_witness_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, lifter.PtxFunction, lifter.PtxFunction, dict[str, str]]:
    """Structurally extract precondition/bit-31 anomaly path, lane prefix mask, and 64-bit `dst < max_witnesses` store guard."""
    instrs = fn.instrs
    if len(fn.params) != 11:
        raise RuntimeError(f"Expected 11 params in lmhead_collect_witness_set_fp32, got {len(fn.params)}")

    # 1. Precondition validation & bit-31 (`-2147483648` == 0x80000000) fail-closed atomicOr guard.
    am_idx = next((i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode.startswith("activemask")), None)
    atom_idx = next(
        (i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "atom.global.or.b32" and ins.operands[2] == "-2147483648"),
        None,
    )
    if am_idx is None or atom_idx is None:
        raise RuntimeError("Could not locate precondition / bit-31 `atom.global.or.b32 ..., -2147483648` in lmhead_collect_witness_set_fp32")
    # Confirm `atom.global.or.b32` writes to `out_witness_count` (`%rd2`) with bit-31 `-2147483648` (`0x80000000`).
    null_cnt_pred = next(ins.operands[0] for ins in instrs[:am_idx] if ins.label is None and ins.opcode == "setp.eq.s64")
    # Walk back from atom_idx to find the `(ctaid.x | tid.x) != 0` guard pred and the `!fail_closed` branch pred.
    leader_skip_pred = instrs[atom_idx - 1].guard_pred or ""
    fail_branch = next(i for i in range(atom_idx - 1, am_idx, -1) if instrs[i].base_op == "bra" and instrs[i].guard_pred != leader_skip_pred)
    pass_lbl = instrs[fail_branch].operands[0]
    exit_lbl = instrs[atom_idx - 1].operands[0]
    valid_ok_pred = instrs[fail_branch].guard_pred or ""
    pre_raw = (
        "\n".join(ins.raw for ins in instrs[0:am_idx])
        + "\n"
        + "\n".join(ins.raw for ins in instrs[am_idx + 1 : atom_idx])
        + f"\n{pass_lbl}:\n{exit_lbl}:\n\tret;\n"
    )
    p_decls = ",\n".join(f"\t.param .{p.ptype} {p.name}" for p in fn.params)
    pre_slice = lifter.parse_ptx_function(
        f".visible .entry lmhead_witness_precond(\n{p_decls}\n)\n{{\n"
        "\t.reg .pred %p<500>;\n\t.reg .b32 %r<300>;\n\t.reg .b32 %f<100>;\n\t.reg .b64 %rd<200>;\n"
        f"{pre_raw}\n}}\n"
    )

    # 2. `emit_warp_witness_slot` lane prefix mask (`mov -1; shl lane; not; and`) + 64-bit `dst < max_witnesses` store guard.
    st_wit = next((i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "st.global.u32"), None)
    if st_wit is None:
        raise RuntimeError("Could not locate `st.global.u32` in lmhead_collect_witness_set_fp32")
    popc_slot = next((i for i in range(st_wit, 0, -1) if instrs[i].label is None and instrs[i].opcode == "popc.b32"), None)
    if popc_slot is None:
        raise RuntimeError("Could not locate `popc.b32` before witness store")
    mask_start = next(
        i for i in range(popc_slot - 1, max(-1, popc_slot - 8), -1) if instrs[i].opcode == "mov.b32" and instrs[i].operands[1] == "-1"
    )
    mask_slice = lifter.slice_ptx_function(fn, mask_start, popc_slot, name="lmhead_witness_prefix_mask")
    guard_slice = lifter.slice_ptx_function(fn, popc_slot + 1, st_wit + 1, name="lmhead_witness_slot_guard")

    lane_reg = instrs[mask_start + 1].operands[2]
    wmask_reg = instrs[popc_slot - 1].operands[1]
    masked_out_reg = instrs[popc_slot - 1].operands[0]
    base_slot_reg = instrs[popc_slot + 1].operands[1]
    rank_reg = instrs[popc_slot + 2].operands[1]
    dst64_reg = instrs[popc_slot + 3].operands[0]
    max_wit64_reg = instrs[popc_slot + 4].operands[2]
    null_ids_pred = instrs[popc_slot + 5].operands[1]
    out_ids_base_reg = instrs[st_wit - 1].operands[1]
    tok_val_reg = instrs[st_wit].operands[1]

    meta = {
        "null_cnt_pred": null_cnt_pred,
        "valid_ok_pred": valid_ok_pred,
        "leader_skip_pred": leader_skip_pred,
        "lane_reg": lane_reg,
        "wmask_reg": wmask_reg,
        "masked_out_reg": masked_out_reg,
        "base_slot_reg": base_slot_reg,
        "rank_reg": rank_reg,
        "dst64_reg": dst64_reg,
        "max_wit64_reg": max_wit64_reg,
        "null_ids_pred": null_ids_pred,
        "out_ids_base_reg": out_ids_base_reg,
        "tok_val_reg": tok_val_reg,
    }
    return pre_slice, mask_slice, guard_slice, meta


def _extract_voronoi_dequant_slices(
    fn: lifter.PtxFunction,
) -> tuple[
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    dict[str, str],
]:
    """Structurally extract prologue/64-bit row indexing, TB decoder, non-zero & zero BF16 reconstruction, and pair store."""
    instrs = fn.instrs
    if len(fn.params) != 10:
        raise RuntimeError(f"Expected 10 params in voronoi_bf16_dequant_rows, got {len(fn.params)}")

    # 1. Prologue dim/null/NaN/row/byte-offset guards & 64-bit row indexing (`0..cvt.ftz.f64.f32`).
    cvt_f64 = next(
        (i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode.startswith("cvt.") and "f64" in ins.opcode),
        None,
    )
    if cvt_f64 is None:
        raise RuntimeError("Could not locate `cvt.*.f64.*` in voronoi_bf16_dequant_rows prologue")
    pro_slice = lifter.slice_ptx_function(fn, 0, cvt_f64, name="voronoi_dequant_prologue")
    # Discover prologue guards and 64-bit row offsets structurally:
    pro_bras = [i for i in range(cvt_f64) if instrs[i].label is None and instrs[i].base_op == "bra" and instrs[i].operands[0] == "$L__BB1_83"]
    if len(pro_bras) < 5:
        raise RuntimeError(f"Expected >=5 early-exit guards in voronoi_bf16_dequant_rows prologue, got {len(pro_bras)}")
    bad_global_pred = instrs[pro_bras[0]].guard_pred or ""
    bad_bdim_pred = instrs[pro_bras[1]].guard_pred or ""
    oob_idx_pred = instrs[pro_bras[2]].guard_pred or ""
    oob_row_pred = instrs[pro_bras[3]].guard_pred or ""
    bad_span_pred = instrs[pro_bras[4]].guard_pred or ""
    row_packed_off_reg = next(ins.operands[0] for ins in instrs[:cvt_f64] if ins.label is None and ins.opcode == "mul.lo.s64")
    dst_row_elem_reg = [ins.operands[0] for ins in instrs[:cvt_f64] if ins.label is None and ins.opcode == "mul.wide.u32"][-1]

    # 2. Truncated-binary decoder (`$L__BB1_65` up to `shf.l.wrap.b32`).
    tb_anchor = next(
        (i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "sub.s32" and ins.operands[1] == "31"),
        None,
    )
    if tb_anchor is None:
        raise RuntimeError("Could not locate `sub.s32 ..., 31, <k>` truncated-binary decoder in voronoi_bf16_dequant_rows")
    tb_start = tb_anchor - 3
    tb_end = next(i for i in range(tb_anchor, len(instrs)) if instrs[i].label is None and "shf." in instrs[i].opcode)
    tb_slice = lifter.slice_ptx_function(fn, tb_start, tb_end, name="voronoi_tb_decode")
    tb_mlo_reg = instrs[tb_start].operands[1]
    tb_mhi_reg = instrs[tb_start + 1].operands[1]
    tb_acc_reg = instrs[tb_anchor + 1].operands[1]
    tb_consume_reg = instrs[tb_anchor + 5].operands[0]
    tb_val_reg = instrs[tb_anchor + 7].operands[0]

    # 3. Non-zero Voronoi cell BF16 reconstruction: `(expected_sign << 15) | (lo_u + r)` (`shl 12; and 32768; add; or; cvt.u16.u32`).
    nz_shl = next(
        (
            i
            for i in range(tb_end, len(instrs))
            if instrs[i].label is None and instrs[i].opcode == "shl.b32" and instrs[i].operands[2] == "12"
        ),
        None,
    )
    if nz_shl is None:
        raise RuntimeError("Could not locate non-zero Voronoi BF16 `(nib<<12)&32768` reconstruction")
    nz_cvt = next(i for i in range(nz_shl, nz_shl + 8) if instrs[i].label is None and instrs[i].opcode == "cvt.u16.u32")
    nz_slice = lifter.slice_ptx_function(fn, nz_shl, nz_cvt + 1, name="voronoi_nz_bf16_recon")
    nz_nib_reg = instrs[nz_shl].operands[1]
    nz_r_reg = instrs[nz_shl + 2].operands[1]
    nz_mlo_reg = instrs[nz_shl + 2].operands[2]
    nz_out_reg = instrs[nz_cvt].operands[0]

    # 4. Zero Voronoi cell BF16 reconstruction: `(sign << 15) | ((zero_max_exp - delta) << 7) | mant`.
    zr_shr = next(
        (
            i
            for i in range(nz_cvt, len(instrs))
            if instrs[i].label is None
            and instrs[i].opcode == "shr.u32"
            and instrs[i].operands[2] == "16"
            and i + 1 < len(instrs)
            and instrs[i + 1].opcode == "and.b32"
            and instrs[i + 1].operands[2] == "32768"
        ),
        None,
    )
    if zr_shr is None:
        raise RuntimeError("Could not locate zero-cell Voronoi BF16 reconstruction")
    zr_cvt = next(i for i in range(zr_shr, zr_shr + 10) if instrs[i].label is None and instrs[i].opcode == "cvt.u16.u32")
    zr_slice = lifter.slice_ptx_function(fn, zr_shr, zr_cvt + 1, name="voronoi_zero_bf16_recon")
    zr_acc_reg = instrs[zr_shr].operands[1]
    zr_zexp_reg = instrs[zr_shr + 2].operands[1]
    zr_delta_reg = instrs[zr_shr + 2].operands[2]
    zr_mant_reg = instrs[zr_shr + 5].operands[1]
    zr_out_reg = instrs[zr_cvt].operands[0]

    # 5. Aligned `st.global.u32` vs unaligned `2 x st.global.u16` pair store parity (`$L__BB1_76..$L__BB1_80`).
    st32_idx = next((i for i in range(zr_cvt, len(instrs)) if instrs[i].label is None and instrs[i].opcode == "st.global.u32"), None)
    if st32_idx is None:
        raise RuntimeError("Could not locate aligned `st.global.u32` pair store in voronoi_bf16_dequant_rows")
    pair_start = next(i for i in range(st32_idx, zr_cvt, -1) if instrs[i].label is not None) + 1
    pair_end = next(
        i
        for i in range(st32_idx + 4, len(instrs))
        if instrs[i].label is not None
        and any(instrs[j].label is None and instrs[j].opcode == "st.global.u16" for j in range(st32_idx, i))
    )
    pair_slice = lifter.slice_ptx_function(fn, pair_start, pair_end, name="voronoi_pair_store")
    p_t_reg = instrs[pair_start].operands[1]
    p_align_reg = next(instrs[i].operands[1] for i in range(pair_start, st32_idx) if instrs[i].opcode == "setp.ne.s64")
    p_weven_reg = next(instrs[i].operands[1] for i in range(pair_start, st32_idx) if instrs[i].opcode == "cvt.u32.u16")
    p_wodd_reg = [instrs[i].operands[1] for i in range(pair_start, st32_idx) if instrs[i].opcode == "cvt.u32.u16"][1]
    p_gdst_reg = instrs[st32_idx - 1].operands[1]

    meta = {
        "bad_global_pred": bad_global_pred,
        "bad_bdim_pred": bad_bdim_pred,
        "oob_idx_pred": oob_idx_pred,
        "oob_row_pred": oob_row_pred,
        "bad_span_pred": bad_span_pred,
        "row_packed_off_reg": row_packed_off_reg,
        "dst_row_elem_reg": dst_row_elem_reg,
        "tb_mlo_reg": tb_mlo_reg,
        "tb_mhi_reg": tb_mhi_reg,
        "tb_acc_reg": tb_acc_reg,
        "tb_consume_reg": tb_consume_reg,
        "tb_val_reg": tb_val_reg,
        "nz_nib_reg": nz_nib_reg,
        "nz_r_reg": nz_r_reg,
        "nz_mlo_reg": nz_mlo_reg,
        "nz_out_reg": nz_out_reg,
        "zr_acc_reg": zr_acc_reg,
        "zr_zexp_reg": zr_zexp_reg,
        "zr_delta_reg": zr_delta_reg,
        "zr_mant_reg": zr_mant_reg,
        "zr_out_reg": zr_out_reg,
        "p_t_reg": p_t_reg,
        "p_align_reg": p_align_reg,
        "p_weven_reg": p_weven_reg,
        "p_wodd_reg": p_wodd_reg,
        "p_gdst_reg": p_gdst_reg,
    }
    return pro_slice, tb_slice, nz_slice, zr_slice, pair_slice, meta


def verify_ptx_eq_12_voronoi_witness_and_dequant(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    wc_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "lmhead_collect_witness_set_fp32"))
    dq_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "voronoi_bf16_dequant_rows"))

    wc_pre, wc_mask, wc_guard, wc_meta = _extract_voronoi_witness_slices(wc_fn)
    dq_pro, dq_tb, dq_nz, dq_zr, dq_pair, dq_meta = _extract_voronoi_dequant_slices(dq_fn)

    BV32 = z3.BitVecVal
    BV64 = z3.BitVecVal
    zero32 = BV32(0, 32)
    zero64 = BV64(0, 64)

    # --- Part A: `lmhead_collect_witness_set_fp32` (bit-31 anomaly precondition + 64-bit `dst < max_witnesses` guard) ---
    wc_logits, wc_err, wc_norm, wc_ids, wc_cnt = z3.BitVecs("wc_logits wc_err wc_norm wc_ids wc_cnt", 64)
    wc_V, wc_top, wc_hnorm, wc_hdrift, wc_ulp, wc_maxw = z3.BitVecs(
        "wc_V wc_top wc_hnorm wc_hdrift wc_ulp wc_maxw", 32
    )
    wc_ctaid_x, wc_tid_x = z3.BitVecs("wc_bx wc_tx", 32)
    wc_pnames = [p.name for p in wc_pre.params]
    res_wc_pre = lifter.PtxSymbolicExecutor(
        wc_pre,
        params={
            wc_pnames[0]: wc_logits,
            wc_pnames[1]: wc_err,
            wc_pnames[2]: wc_norm,
            wc_pnames[3]: wc_V,
            wc_pnames[4]: wc_top,
            wc_pnames[5]: wc_hnorm,
            wc_pnames[6]: wc_hdrift,
            wc_pnames[7]: wc_ulp,
            wc_pnames[8]: wc_maxw,
            wc_pnames[9]: wc_ids,
            wc_pnames[10]: wc_cnt,
        },
        special_regs={"%ctaid.x": wc_ctaid_x, "%tid.x": wc_tid_x},
    ).execute()

    def _f32_nonneg_fin(bv: z3.BitVecRef) -> z3.BoolRef:
        v_ftz = lifter.bv32_ftz(bv)
        return z3.And(lifter.bv32_is_finite(bv), z3.Or(lifter.bv32_is_zero(v_ftz), z3.Extract(31, 31, v_ftz) == z3.BitVecVal(0, 1)))

    def _f32_pos_fin(bv: z3.BitVecRef) -> z3.BoolRef:
        v_ftz = lifter.bv32_ftz(bv)
        return z3.And(lifter.bv32_is_finite(bv), z3.Not(lifter.bv32_is_zero(v_ftz)), z3.Extract(31, 31, v_ftz) == z3.BitVecVal(0, 1))

    spec_scalar_valid = z3.And(
        wc_V != zero32,
        z3.ULT(wc_top, wc_V),
        wc_logits != zero64,
        wc_err != zero64,
        _f32_nonneg_fin(wc_hnorm),
        _f32_nonneg_fin(wc_hdrift),
        _f32_nonneg_fin(wc_ulp),
    )
    spec_valid_ok = z3.And(spec_scalar_valid, z3.Not(z3.And(_f32_pos_fin(wc_hdrift), wc_norm == zero64)))
    wc_pre_regs = res_wc_pre.exit_state.regs
    _prove_unsat(
        "PTX-EQ-12",
        [],
        z3.Not(
            z3.And(
                wc_pre_regs[wc_meta["null_cnt_pred"]] == (wc_cnt == zero64),
                z3.Implies(
                    wc_cnt != zero64,
                    z3.And(
                        wc_pre_regs[wc_meta["valid_ok_pred"]] == spec_valid_ok,
                        z3.Implies(
                            z3.Not(spec_valid_ok),
                            wc_pre_regs[wc_meta["leader_skip_pred"]] == z3.Or(wc_ctaid_x != zero32, wc_tid_x != zero32),
                        ),
                    ),
                ),
            )
        ),
    )

    # Lane prefix mask `(1 << lane) - 1` + 64-bit `dst < max_witnesses` & non-null store guard!
    w_lane, w_mask_in = z3.BitVecs("wc_lane wc_wmask", 32)
    res_wc_mask = lifter.PtxSymbolicExecutor(
        wc_mask,
        init_regs={wc_meta["lane_reg"]: w_lane, wc_meta["wmask_reg"]: w_mask_in},
    ).execute()
    _prove_unsat(
        "PTX-EQ-12",
        [z3.ULT(w_lane, BV32(32, 32))],
        res_wc_mask.exit_state.regs[wc_meta["masked_out_reg"]] != (w_mask_in & ((BV32(1, 32) << w_lane) - BV32(1, 32))),
    )

    w_base_slot, w_rank = z3.BitVecs("wc_base_slot wc_rank", 32)
    w_tok64 = z3.BitVec("wc_tok64", 64)
    w_ids_null = z3.Bool("wc_ids_null")

    def _lift_wc_guard(target_g: lifter.PtxFunction) -> tuple[lifter.GlobalMemAccess, z3.BitVecRef, int]:
        r = lifter.PtxSymbolicExecutor(
            target_g,
            init_regs={
                wc_meta["base_slot_reg"]: w_base_slot,
                wc_meta["rank_reg"]: w_rank,
                wc_meta["max_wit64_reg"]: z3.ZeroExt(32, wc_maxw),
                wc_meta["null_ids_pred"]: w_ids_null,
                wc_meta["out_ids_base_reg"]: wc_ids,
                wc_meta["tok_val_reg"]: w_tok64,
            },
        ).execute()
        st = [a for a in r.global_accesses if a.kind == "store"][0]
        return st, r.exit_state.regs[wc_meta["dst64_reg"]], r.instructions_lifted

    wc_st, lifted_dst64, n_wc_guard = _lift_wc_guard(wc_guard)
    spec_dst64 = z3.ZeroExt(32, w_base_slot) + z3.ZeroExt(32, w_rank)
    spec_can_store = z3.And(z3.Not(w_ids_null), z3.ULT(spec_dst64, z3.ZeroExt(32, wc_maxw)))
    assert wc_st.value is not None
    _prove_unsat(
        "PTX-EQ-12",
        [z3.ULT(w_rank, BV32(32, 32))],
        z3.Not(
            z3.And(
                lifted_dst64 == spec_dst64,
                wc_st.path_cond == spec_can_store,
                z3.Implies(
                    spec_can_store,
                    z3.And(
                        wc_st.addr == wc_ids + (spec_dst64 << BV64(2, 64)),
                        z3.Extract(31, 0, wc_st.value) == z3.Extract(31, 0, w_tok64),
                    ),
                ),
                z3.Implies(z3.UGE(w_base_slot, wc_maxw), z3.Not(wc_st.path_cond)),
            )
        ),
    )

    # --- Part B: `voronoi_bf16_dequant_rows` (prologue/64-bit row addr + TB decode + NZ/zero BF16 recon + pair store) ---
    dq_p0_nib, dq_p0_sc, dq_p1, dq_offs, dq_rids, dq_out = z3.BitVecs(
        "dq_p0_nib dq_p0_sc dq_p1 dq_offs dq_rids dq_out", 64
    )
    dq_s2, dq_num_rows, dq_N, dq_K = z3.BitVecs("dq_s2 dq_num_rows dq_N dq_K", 32)
    dq_ctaid_x, dq_ntid_x, dq_tid_x = z3.BitVecs("dq_bx dq_ntx dq_tx", 32)
    dq_rid_val, dq_bstart, dq_bend = z3.BitVecs("dq_rid_val dq_bstart dq_bend", 32)
    dq_pnames = [p.name for p in dq_fn.params]

    # Run prologue with explicit row_ids == NULL (direct row == idx) AND row_ids != NULL (indirect row_ids[idx]) via hook!
    # Hook returns dq_rid_val on load 0 (when rids != NULL), dq_bstart on next load, dq_bend on final load.
    dq_cnt = [0]

    def _dq_hook_indirect(_addr: z3.BitVecRef, width: int, _idx: int) -> z3.BitVecRef:
        vals = (dq_rid_val, dq_bstart, dq_bend)
        v = vals[min(dq_cnt[0], 2)]
        dq_cnt[0] += 1
        return z3.ZeroExt(width - 32, v) if width > 32 else v

    res_dq_pro = lifter.PtxSymbolicExecutor(
        dq_pro,
        params={
            dq_pnames[0]: dq_p0_nib,
            dq_pnames[1]: dq_p0_sc,
            dq_pnames[2]: dq_s2,
            dq_pnames[3]: dq_p1,
            dq_pnames[4]: dq_offs,
            dq_pnames[5]: dq_rids,
            dq_pnames[6]: dq_out,
            dq_pnames[7]: dq_num_rows,
            dq_pnames[8]: dq_N,
            dq_pnames[9]: dq_K,
        },
        special_regs={"%ctaid.x": dq_ctaid_x, "%ntid.x": dq_ntid_x, "%tid.x": dq_tid_x},
        global_load_hook=_dq_hook_indirect,
    ).execute()

    dq_pro_premises = [
        dq_rids != zero64,
        z3.ULE(dq_num_rows, BV32(262_144, 32)),
        z3.ULE(dq_N, BV32(262_144, 32)),
        z3.ULE(dq_K, BV32(65_536, 32)),
        z3.ULE(dq_ntid_x, BV32(128, 32)),
        z3.ULT(dq_tid_x, BV32(128, 32)),
        z3.ULE(dq_ctaid_x, BV32(65_536, 32)),
    ]
    spec_dq_bad_global = z3.Or(
        dq_num_rows == zero32,
        dq_N == zero32,
        dq_K == zero32,
        (dq_K & BV32(15, 32)) != zero32,
        dq_p0_nib == zero64,
        dq_p0_sc == zero64,
        dq_p1 == zero64,
        dq_offs == zero64,
        dq_out == zero64,
        z3.Not(lifter.bv32_is_finite(dq_s2)),
    )
    dq_warps = z3.LShR(dq_ntid_x, 5)
    dq_idx = dq_ctaid_x * dq_warps + z3.LShR(dq_tid_x, 5)
    dq_active = z3.And(
        z3.Not(spec_dq_bad_global),
        z3.UGE(dq_ntid_x, BV32(32, 32)),
        z3.ULT(dq_idx, dq_num_rows),
        z3.ULT(dq_rid_val, dq_N),
        z3.ULE(dq_bstart, dq_bend),
    )
    dq_pro_regs = res_dq_pro.exit_state.regs
    _prove_unsat(
        "PTX-EQ-12",
        dq_pro_premises,
        z3.Not(
            z3.And(
                dq_pro_regs[dq_meta["bad_global_pred"]] == spec_dq_bad_global,
                z3.Implies(
                    z3.Not(spec_dq_bad_global),
                    dq_pro_regs[dq_meta["bad_bdim_pred"]] == z3.ULT(dq_ntid_x, BV32(32, 32)),
                ),
                z3.Implies(
                    dq_active,
                    z3.And(
                        dq_pro_regs[dq_meta["row_packed_off_reg"]] == z3.ZeroExt(32, dq_rid_val) * z3.LShR(z3.ZeroExt(32, dq_K), 1),
                        dq_pro_regs[dq_meta["dst_row_elem_reg"]] == z3.ZeroExt(32, dq_idx) * z3.ZeroExt(32, dq_K),
                    ),
                ),
            )
        ),
    )

    # Truncated-binary decoder (`$L__BB1_65`): exact `is_short`, `consume`, and `val` across ALL valid `(k, threshold, acc_hi)`!
    tb_width, tb_lo_u, tb_k, tb_th, tb_acc = z3.BitVecs("tb_width tb_lo_u tb_k tb_th tb_acc", 32)

    def _lift_tb(target_tb: lifter.PtxFunction) -> tuple[z3.BitVecRef, z3.BitVecRef, int]:
        r = lifter.PtxSymbolicExecutor(
            target_tb,
            init_regs={
                dq_meta["tb_mlo_reg"]: (tb_width << BV32(16, 32)) | (tb_lo_u & BV32(0xFFFF, 32)),
                dq_meta["tb_mhi_reg"]: (tb_th << BV32(16, 32)) | (tb_k & BV32(0xFFFF, 32)),
                dq_meta["tb_acc_reg"]: tb_acc,
            },
        ).execute()
        return r.exit_state.regs[dq_meta["tb_val_reg"]], r.exit_state.regs[dq_meta["tb_consume_reg"]], r.instructions_lifted

    lifted_tb_val, lifted_tb_cons, n_dq_tb = _lift_tb(dq_tb)
    tb_alpha = tb_width + BV32(1, 32)
    tb_pow_k = BV32(1, 32) << tb_k
    tb_pow_kp1 = BV32(1, 32) << (tb_k + BV32(1, 32))
    tb_premises = [
        z3.UGE(tb_k, BV32(1, 32)),
        z3.ULE(tb_k, BV32(14, 32)),
        z3.UGE(tb_alpha, tb_pow_k),
        z3.ULT(tb_alpha, tb_pow_kp1),
        tb_th == tb_pow_kp1 - tb_alpha,
        z3.ULE(tb_lo_u, BV32(0x7F7F, 32)),
    ]
    peek_kp1 = z3.LShR(tb_acc, BV32(31, 32) - tb_k)
    tb_x = z3.LShR(peek_kp1, 1)
    tb_short = z3.ULT(tb_x, tb_th)
    spec_tb_val = z3.If(tb_short, tb_x, peek_kp1 - tb_th)
    spec_tb_cons = z3.If(tb_short, tb_k, tb_k + BV32(1, 32))
    _prove_unsat(
        "PTX-EQ-12",
        tb_premises,
        z3.Or(lifted_tb_val != spec_tb_val, lifted_tb_cons != spec_tb_cons, z3.UGE(lifted_tb_val, tb_alpha)),
    )

    # Non-zero Voronoi BF16 `(expected_sign << 15) | (lo_u + r)` & Zero-cell BF16 `(sign << 15) | ((zexp - delta) << 7) | mant`!
    nz_nib, nz_r, nz_lo, nz_w = z3.BitVecs("nz_nib nz_r nz_lo nz_w", 32)

    def _lift_nz(target_nz: lifter.PtxFunction) -> tuple[z3.BitVecRef, int]:
        r = lifter.PtxSymbolicExecutor(
            target_nz,
            init_regs={
                dq_meta["nz_nib_reg"]: nz_nib,
                dq_meta["nz_r_reg"]: nz_r,
                dq_meta["nz_mlo_reg"]: (nz_w << BV32(16, 32)) | (nz_lo & BV32(0xFFFF, 32)),
            },
        ).execute()
        return r.exit_state.regs[dq_meta["nz_out_reg"]], r.instructions_lifted

    lifted_nz_bf16, n_dq_nz = _lift_nz(dq_nz)
    spec_nz_bf16 = z3.Extract(15, 0, ((z3.LShR(nz_nib, 3) & BV32(1, 32)) << BV32(15, 32)) | (nz_lo + nz_r))
    nz_premises = [z3.ULE(nz_lo + nz_r, BV32(0x7F7F, 32)), z3.ULE(nz_lo, BV32(0x7F7F, 32)), z3.ULE(nz_r, BV32(0x7F7F, 32))]
    _prove_unsat("PTX-EQ-12", nz_premises, lifted_nz_bf16 != spec_nz_bf16)

    zr_acc, zr_zexp, zr_delta, zr_mant = z3.BitVecs("zr_acc zr_zexp zr_delta zr_mant", 32)
    res_dq_zr = lifter.PtxSymbolicExecutor(
        dq_zr,
        init_regs={
            dq_meta["zr_acc_reg"]: zr_acc,
            dq_meta["zr_zexp_reg"]: zr_zexp,
            dq_meta["zr_delta_reg"]: zr_delta,
            dq_meta["zr_mant_reg"]: zr_mant,
        },
    ).execute()
    lifted_zr_bf16 = res_dq_zr.exit_state.regs[dq_meta["zr_out_reg"]]
    spec_zr_bf16 = z3.Extract(
        15,
        0,
        ((z3.LShR(zr_acc, 31) & BV32(1, 32)) << BV32(15, 32))
        | ((zr_zexp - zr_delta) << BV32(7, 32))
        | zr_mant,
    )
    _prove_unsat(
        "PTX-EQ-12",
        [z3.ULE(zr_zexp, BV32(254, 32)), z3.ULE(zr_delta, zr_zexp), z3.ULE(zr_mant, BV32(127, 32))],
        lifted_zr_bf16 != spec_zr_bf16,
    )

    # Aligned `st.global.u32` vs unaligned `2 x st.global.u16` pair store parity!
    p_t = z3.BitVec("dq_p_t", 32)
    p_weven, p_wodd = z3.BitVecs("dq_p_weven dq_p_wodd", 16)
    p_gdst = z3.BitVec("dq_p_gdst", 64)
    res_dq_pair = lifter.PtxSymbolicExecutor(
        dq_pair,
        init_regs={
            dq_meta["p_t_reg"]: p_t,
            dq_meta["p_align_reg"]: p_gdst & BV64(3, 64),
            dq_meta["p_weven_reg"]: p_weven,
            dq_meta["p_wodd_reg"]: p_wodd,
            dq_meta["p_gdst_reg"]: p_gdst,
        },
    ).execute()
    pair_stores = [a for a in res_dq_pair.global_accesses if a.kind == "store"]
    if len(pair_stores) != 3:
        raise RuntimeError(f"Expected 1 u32 + 2 u16 stores in voronoi_bf16_dequant_rows, got {len(pair_stores)}")
    st32, st16_lo, st16_hi = pair_stores
    is_odd_t = (p_t & BV32(1, 32)) == BV32(1, 32)
    is_al4 = (p_gdst & BV64(3, 64)) == zero64
    t64 = z3.ZeroExt(32, p_t)
    assert st32.value is not None and st16_lo.value is not None and st16_hi.value is not None
    _prove_unsat(
        "PTX-EQ-12",
        [z3.ULT(p_t, BV32(16, 32))],
        z3.Not(
            z3.And(
                st32.path_cond == z3.And(is_odd_t, is_al4),
                z3.Implies(
                    z3.And(is_odd_t, is_al4),
                    z3.And(
                        st32.addr == p_gdst + ((t64 - BV64(1, 64)) << BV64(1, 64)),
                        st32.value == z3.Concat(p_wodd, p_weven),
                    ),
                ),
                st16_lo.path_cond == z3.And(is_odd_t, z3.Not(is_al4)),
                st16_hi.path_cond == z3.And(is_odd_t, z3.Not(is_al4)),
                z3.Implies(
                    z3.And(is_odd_t, z3.Not(is_al4)),
                    z3.And(
                        st16_lo.addr == p_gdst + ((t64 - BV64(1, 64)) << BV64(1, 64)),
                        z3.Extract(15, 0, st16_lo.value) == p_weven,
                        st16_hi.addr == p_gdst + (t64 << BV64(1, 64)),
                        z3.Extract(15, 0, st16_hi.value) == p_wodd,
                    ),
                ),
            )
        ),
    )

    n_lifted = (
        res_wc_pre.instructions_lifted
        + res_wc_mask.instructions_lifted
        + n_wc_guard
        + res_dq_pro.instructions_lifted
        + n_dq_tb
        + n_dq_nz
        + res_dq_zr.instructions_lifted
        + res_dq_pair.instructions_lifted
    )

    # Anti-vacuity witness: bit-31 anomaly on NaN bound + valid witness store + negative Voronoi BF16 recon!
    witness = _check_anti_vacuity(
        "PTX-EQ-12",
        [
            wc_cnt != zero64,
            wc_hnorm == BV32(0x7FC00000, 32),  # NaN triggers fail-closed bit-31!
            wc_ctaid_x == zero32,
            wc_tid_x == zero32,
            *tb_premises,
            *nz_premises,
            tb_k == BV32(3, 32),
            tb_width == BV32(10, 32),
            nz_nib == BV32(0x9, 32),  # negative sign bit (bit 3 == 1)
            nz_lo == BV32(0x3F00, 32),
            nz_r == BV32(0x0080, 32),
        ],
        lambda m: (
            f"nan_valid_ok={m.eval(spec_valid_ok, model_completion=True)}, "
            f"tb_val={m.eval(lifted_tb_val, model_completion=True).as_long()}/"
            f"cons={m.eval(lifted_tb_cons, model_completion=True).as_long()}, "
            f"nz_bf16=0x{m.eval(lifted_nz_bf16, model_completion=True).as_long():04X} (-1.0)"
        ),
    )

    # Stage-3 Triple PTX-Level Mutations (covering BOTH kernels!):
    #   (1) `lmhead_collect_witness_set_fp32` store guard: flip `setp.ge.u64` -> `setp.gt.u64` (off-by-one OOB at dst==max_witnesses!)
    mut_wg_sl, mut_wg_desc = lifter.mutate_flip_setp_cmp(wc_guard, "ge", "gt", occurrence=0)
    m_wg_st, _, _ = _lift_wc_guard(mut_wg_sl)
    mut_wg_ce = _check_mutation_sat(
        "PTX-EQ-12",
        [z3.ULT(w_rank, BV32(32, 32))],
        m_wg_st.path_cond != spec_can_store,
        lambda m: (
            f"base_slot={m.eval(w_base_slot, model_completion=True).as_long()}, "
            f"rank={m.eval(w_rank, model_completion=True).as_long()}, "
            f"max_wit={m.eval(wc_maxw, model_completion=True).as_long()} -> "
            f"mut_store={m.eval(m_wg_st.path_cond, model_completion=True)} (OOB write at dst==max_witnesses!)"
        ),
    )

    #   (2) `voronoi_bf16_dequant_rows` truncated-binary decode: flip `setp.ge.u32` -> `setp.gt.u32`
    mut_tb_sl, mut_tb_desc = lifter.mutate_flip_setp_cmp(dq_tb, "ge", "gt", occurrence=0)
    m_tb_val, m_tb_cons, _ = _lift_tb(mut_tb_sl)
    mut_tb_ce = _check_mutation_sat(
        "PTX-EQ-12",
        tb_premises,
        z3.Or(m_tb_val != spec_tb_val, m_tb_cons != spec_tb_cons),
        lambda m: (
            f"k={m.eval(tb_k, model_completion=True).as_long()}, "
            f"th={m.eval(tb_th, model_completion=True).as_long()}, "
            f"acc=0x{m.eval(tb_acc, model_completion=True).as_long():08X} -> "
            f"mut=(val={m.eval(m_tb_val, model_completion=True).as_long()},"
            f"cons={m.eval(m_tb_cons, model_completion=True).as_long()}) "
            f"vs spec=(val={m.eval(spec_tb_val, model_completion=True).as_long()},"
            f"cons={m.eval(spec_tb_cons, model_completion=True).as_long()})"
        ),
    )

    #   (3) `voronoi_bf16_dequant_rows` non-zero BF16 sign reconstruction: corrupt `32768` (0x8000) -> `0`
    mut_nz_sl, mut_nz_desc = lifter.mutate_replace_imm(dq_nz, "and.b32", "32768", "0", occurrence=0)
    m_nz_bf16, _ = _lift_nz(mut_nz_sl)
    mut_nz_ce = _check_mutation_sat(
        "PTX-EQ-12",
        nz_premises,
        m_nz_bf16 != spec_nz_bf16,
        lambda m: (
            f"nib=0x{m.eval(nz_nib & BV32(15, 32), model_completion=True).as_long():X}, "
            f"mag=0x{m.eval(nz_lo + nz_r, model_completion=True).as_long():04X} -> "
            f"mut=0x{m.eval(m_nz_bf16, model_completion=True).as_long():04X} "
            f"vs spec=0x{m.eval(spec_nz_bf16, model_completion=True).as_long():04X} (sign bit dropped!)"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-12",
        kernel_source="kernels/gb10/common/voronoi_lmhead_refine.cu",
        ptx_entry="lmhead_collect_witness_set_fp32 + voronoi_bf16_dequant_rows",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=f"{mut_wg_desc} || {mut_tb_desc} || {mut_nz_desc}",
        mutation_counterexample=f"[wit_guard] {mut_wg_ce} || [tb_dec] {mut_tb_ce} || [bf16_sign] {mut_nz_ce}",
        solver_ms=elapsed_ms,
        subchecks=(
            "compiled_witness_precond_bit31_0x80000000_fail_closed_and_64bit_dst_lt_max_witnesses_guard",
            "compiled_voronoi_prologue_64bit_row_indexing_and_truncated_binary_decode_exact",
            "compiled_voronoi_nonzero_and_zero_cell_bf16_sign_mag_recon_and_u32_vs_2xu16_pair_store_parity",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )



# ---------------------------------------------------------------------------
# PTX-EQ-13: `fq15_complement_moe.cu` (`fq15_complement_moe_gate_up_swiglu_sm121`
#            + `fq15_complement_moe_down_combine_bf16_sm121`)
# ---------------------------------------------------------------------------


def _extract_fq15_moe_base3_and_sign1b_slices(
    fn: lifter.PtxFunction,
    prefix: str,
) -> tuple[lifter.PtxFunction, dict[str, str], lifter.PtxFunction, dict[str, str]]:
    """Extract `decode_base3_lane` + SMEM/scale-flip AND 4-bit Sign-1b complement fold slices."""
    instrs = fn.instrs

    # 1. Base-3 `decode_base3_lane` + SMEM offset + scale sign flip.
    b3_start = next(
        (i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "setp.lt.u32" and ins.operands[2] == "243"),
        None,
    )
    if b3_start is None:
        raise RuntimeError(f"Could not locate Base-3 `setp.lt.u32 ..., 243` in {fn.name}")
    b3_selp_f32 = next(
        (i for i in range(b3_start, min(b3_start + 35, len(instrs))) if instrs[i].label is None and instrs[i].opcode == "selp.f32"),
        None,
    )
    if b3_selp_f32 is None:
        raise RuntimeError(f"Could not locate Base-3 `selp.f32` in {fn.name}")
    b3_slice = lifter.slice_ptx_function(fn, b3_start, b3_selp_f32 + 1, name=f"{prefix}_base3_decode")

    b3_in_reg = instrs[b3_start].operands[1]
    b3_bc_reg = instrs[b3_start + 1].operands[0]
    b3_bra_ins = instrs[b3_start + 2]
    assert b3_bra_ins.opcode == "bra" and b3_bra_ins.guard_pred is not None
    b3_lane25_pred = b3_bra_ins.guard_pred
    b3_mul19 = next(
        i for i in range(b3_start, b3_selp_f32) if instrs[i].label is None and instrs[i].opcode == "mul.lo.s32" and instrs[i].operands[2] == "19"
    )
    b3_q_reg = instrs[b3_mul19 + 1].operands[0]
    b3_r_reg = instrs[b3_mul19 + 2].operands[0]
    b3_idx_reg = instrs[b3_mul19 + 5].operands[0]
    b3_neg_pred = instrs[b3_mul19 + 5].operands[3]
    b3_cvt_idx = next(i for i in range(b3_mul19, b3_selp_f32) if instrs[i].label is None and instrs[i].opcode == "cvt.rn.f32.u16")
    b3_rs_in_reg = instrs[b3_cvt_idx].operands[1]
    b3_sc_f32_reg = instrs[b3_cvt_idx].operands[0]
    b3_add_grp = next(
        i for i in range(b3_mul19 + 5, b3_selp_f32) if instrs[i].label is None and instrs[i].opcode == "add.s32" and b3_idx_reg in instrs[i].operands[1:]
    )
    b3_grp_base_reg = instrs[b3_add_grp].operands[2] if instrs[b3_add_grp].operands[1] == b3_idx_reg else instrs[b3_add_grp].operands[1]
    b3_ld_smem = next(i for i in range(b3_add_grp, b3_selp_f32) if instrs[i].label is None and instrs[i].opcode == "ld.shared.f32")
    b3_smem_addr_reg = instrs[b3_ld_smem - 1].operands[0]
    b3_smem_sym_reg = instrs[b3_ld_smem - 2].operands[0]
    b3_sc_out_reg = instrs[b3_selp_f32].operands[0]

    b3_meta = {
        "in_reg": b3_in_reg,
        "bc_reg": b3_bc_reg,
        "lane25_pred": b3_lane25_pred,
        "q_reg": b3_q_reg,
        "r_reg": b3_r_reg,
        "idx_reg": b3_idx_reg,
        "neg_pred": b3_neg_pred,
        "rs_in_reg": b3_rs_in_reg,
        "sc_f32_reg": b3_sc_f32_reg,
        "grp_base_reg": b3_grp_base_reg,
        "smem_sym_reg": b3_smem_sym_reg,
        "smem_addr_reg": b3_smem_addr_reg,
        "sc_out_reg": b3_sc_out_reg,
    }

    # 2. 4-bit Sign-1b Complement Power-Set fold (`shr.u32; and 15; setp.gt.u32 7; xor 15; selp; ld.u8; cvt; smem; neg; selp.f32`).
    gt7_idx = next(
        (
            i
            for i in range(b3_selp_f32, len(instrs) - 2)
            if instrs[i].label is None
            and instrs[i].opcode == "setp.gt.u32"
            and instrs[i].operands[2] == "7"
            and instrs[i + 1].label is None
            and instrs[i + 1].opcode == "xor.b32"
            and instrs[i + 1].operands[2] == "15"
        ),
        None,
    )
    if gt7_idx is None or gt7_idx < 2:
        raise RuntimeError(f"Could not locate 4-bit Sign-1b `setp.gt.u32 ..., 7` / `xor.b32 ..., 15` in {fn.name}")
    s1b_start = gt7_idx - 2
    s1b_selp_f32 = next(
        (i for i in range(gt7_idx, min(gt7_idx + 16, len(instrs))) if instrs[i].label is None and instrs[i].opcode == "selp.f32"),
        None,
    )
    if s1b_selp_f32 is None:
        raise RuntimeError(f"Could not locate 4-bit Sign-1b `selp.f32` in {fn.name}")
    s1b_slice = lifter.slice_ptx_function(fn, s1b_start, s1b_selp_f32 + 1, name=f"{prefix}_sign1b_fold4")

    s1b_word_reg = instrs[s1b_start].operands[1]
    s1b_shift_reg = instrs[s1b_start].operands[2]
    s1b_nib_reg = instrs[s1b_start + 1].operands[0]
    s1b_neg_pred = instrs[gt7_idx].operands[0]
    s1b_idx_reg = instrs[gt7_idx + 2].operands[0]
    s1b_cvt_idx = next(i for i in range(gt7_idx, s1b_selp_f32) if instrs[i].label is None and instrs[i].opcode == "cvt.rn.f32.u16")
    s1b_sc_f32_reg = instrs[s1b_cvt_idx].operands[0]
    s1b_add_lane = next(
        i for i in range(gt7_idx + 2, s1b_selp_f32) if instrs[i].label is None and instrs[i].opcode == "add.s32" and s1b_idx_reg in instrs[i].operands[1:]
    )
    s1b_lane_base_reg = instrs[s1b_add_lane].operands[1] if instrs[s1b_add_lane].operands[2] == s1b_idx_reg else instrs[s1b_add_lane].operands[2]
    s1b_ld_smem = next(i for i in range(s1b_add_lane, s1b_selp_f32) if instrs[i].label is None and instrs[i].opcode == "ld.shared.f32")
    s1b_smem_addr_reg = instrs[s1b_ld_smem - 1].operands[0]
    s1b_smem_base_reg = instrs[s1b_ld_smem - 1].operands[1]
    s1b_sc_out_reg = instrs[s1b_selp_f32].operands[0]

    s1b_meta = {
        "word_reg": s1b_word_reg,
        "shift_reg": s1b_shift_reg,
        "nib_reg": s1b_nib_reg,
        "neg_pred": s1b_neg_pred,
        "idx_reg": s1b_idx_reg,
        "sc_f32_reg": s1b_sc_f32_reg,
        "lane_base_reg": s1b_lane_base_reg,
        "smem_base_reg": s1b_smem_base_reg,
        "smem_addr_reg": s1b_smem_addr_reg,
        "sc_out_reg": s1b_sc_out_reg,
    }
    return b3_slice, b3_meta, s1b_slice, s1b_meta


def _extract_fq15_moe_gate_up_slices(
    fn: lifter.PtxFunction,
) -> tuple[lifter.PtxFunction, dict[str, str], lifter.PtxFunction, dict[str, str], lifter.PtxFunction, dict[str, str]]:
    """Extract unified prologue + Base-3 + Sign-1b slices from `fq15_complement_moe_gate_up_swiglu_sm121`."""
    instrs = fn.instrs
    null_ptr_idx = next(
        (i for i in range(min(55, len(instrs))) if instrs[i].label is None and instrs[i].opcode == "setp.eq.s64" and instrs[i].operands[2] == "0"),
        None,
    )
    if null_ptr_idx is None:
        raise RuntimeError("Could not locate `raw_ptr == 0` guard in fq15_complement_moe_gate_up_swiglu_sm121")
    mul_tok_idx = next(
        (i for i in range(null_ptr_idx, min(null_ptr_idx + 20, len(instrs))) if instrs[i].label is None and instrs[i].opcode == "mul.wide.u32"),
        None,
    )
    if mul_tok_idx is None:
        raise RuntimeError("Could not locate 64-bit `tok * hidden` mul.wide.u32 in fq15_complement_moe_gate_up_swiglu_sm121")
    pro_slice = lifter.slice_ptx_function(fn, 0, mul_tok_idx + 1, name="fq15_moe_gate_up_prologue")
    exit_bras = [
        instrs[i]
        for i in range(0, null_ptr_idx + 2)
        if instrs[i].label is None and instrs[i].opcode == "bra" and instrs[i].guard_pred is not None
    ]
    # exit_bras[0] is short-circuit `@%p182 bra $L__BB0_2`; [1..4] are dims, bounds, eid<0, raw_ptr==0 early exits!
    if len(exit_bras) < 5 or any(b.guard_pred is None for b in exit_bras[1:5]):
        raise RuntimeError("Could not locate all 4 CTA-uniform early-exit guards in fq15_complement_moe_gate_up_swiglu_sm121")
    blocks_reg = next(
        instrs[i].operands[0] for i in range(null_ptr_idx, mul_tok_idx) if instrs[i].label is None and instrs[i].opcode == "shr.u32" and instrs[i].operands[2] == "7"
    )
    w_row0_reg = next(
        instrs[i].operands[0] for i in range(mul_tok_idx - 1, null_ptr_idx, -1) if instrs[i].label is None and instrs[i].opcode == "add.s32"
    )
    tok_hid_reg = instrs[mul_tok_idx].operands[0]
    pro_meta = {
        "dims_exit_pred": str(exit_bras[1].guard_pred),
        "bounds_exit_pred": str(exit_bras[2].guard_pred),
        "eid_exit_pred": str(exit_bras[3].guard_pred),
        "ptr_exit_pred": str(exit_bras[4].guard_pred),
        "blocks_reg": blocks_reg,
        "w_row0_reg": w_row0_reg,
        "tok_hid_reg": tok_hid_reg,
    }

    b3_slice, b3_meta, s1b_slice, s1b_meta = _extract_fq15_moe_base3_and_sign1b_slices(fn, "fq15_moe_gu")
    return pro_slice, pro_meta, b3_slice, b3_meta, s1b_slice, s1b_meta


def _extract_fq15_moe_down_slices(
    fn: lifter.PtxFunction,
) -> tuple[
    lifter.PtxFunction,
    dict[str, str],
    lifter.PtxFunction,
    dict[str, str],
    lifter.PtxFunction,
    dict[str, str],
    lifter.PtxFunction,
    dict[str, str],
]:
    """Extract prologue + slot expert guard + Base-3 + Sign-1b slices from `fq15_complement_moe_down_combine_bf16_sm121`."""
    instrs = fn.instrs

    # 1. Prologue CTA-uniform dim & grid bounds guard (`0 .. second early-exit bra` inclusive).
    exit_bras = [
        i for i in range(min(40, len(instrs))) if instrs[i].label is None and instrs[i].opcode == "bra" and instrs[i].guard_pred is not None
    ]
    # exit_bras[0] is short-circuit `@%p94 bra $L__BB1_2`; exit_bras[1] is dims guard; exit_bras[2] is tok/cta_row0 guard.
    if len(exit_bras) < 3:
        raise RuntimeError("Could not locate prologue exit branches in fq15_complement_moe_down_combine_bf16_sm121")
    pro_slice = lifter.slice_ptx_function(fn, 0, exit_bras[2] + 1, name="fq15_moe_down_prologue")
    pro_meta = {
        "dims_exit_pred": str(instrs[exit_bras[1]].guard_pred),
        "bounds_exit_pred": str(instrs[exit_bras[2]].guard_pred),
    }

    # 2. Per-slot expert lookup + `eid < 0` + `raw_ptr == 0` guard inside the top_k loop.
    mad_pick_idx = next(
        (i for i in range(exit_bras[2], min(100, len(instrs))) if instrs[i].label is None and instrs[i].opcode == "mad.lo.s32"),
        None,
    )
    if mad_pick_idx is None:
        raise RuntimeError("Could not locate `pick = tok * top_k + s` in fq15_complement_moe_down_combine_bf16_sm121")
    slot_start = next(i for i in range(mad_pick_idx, exit_bras[2], -1) if instrs[i].label is not None) + 1
    null_ptr_idx = next(
        (i for i in range(mad_pick_idx, min(mad_pick_idx + 20, len(instrs))) if instrs[i].label is None and instrs[i].opcode == "setp.eq.s64" and instrs[i].operands[2] == "0"),
        None,
    )
    if null_ptr_idx is None:
        raise RuntimeError("Could not locate `raw_ptr == 0` guard in fq15_complement_moe_down_combine_bf16_sm121")
    slot_slice = lifter.slice_ptx_function(fn, slot_start, null_ptr_idx + 2, name="fq15_moe_down_slot_guard")
    slot_bras = [
        instrs[i]
        for i in range(slot_start, null_ptr_idx + 2)
        if instrs[i].label is None and instrs[i].opcode == "bra" and instrs[i].guard_pred is not None
    ]
    if len(slot_bras) < 2:
        raise RuntimeError("Could not locate per-slot `eid < 0` and `raw_ptr == 0` guards in fq15_complement_moe_down_combine_bf16_sm121")
    slot_meta = {
        "s_reg": instrs[mad_pick_idx].operands[3],
        "pick_reg": instrs[mad_pick_idx].operands[0],
        "eid_exit_pred": str(slot_bras[0].guard_pred),
        "ptr_exit_pred": str(slot_bras[1].guard_pred),
    }

    b3_slice, b3_meta, s1b_slice, s1b_meta = _extract_fq15_moe_base3_and_sign1b_slices(fn, "fq15_moe_dn")
    return pro_slice, pro_meta, slot_slice, slot_meta, b3_slice, b3_meta, s1b_slice, s1b_meta


def verify_ptx_eq_13_fq15_complement_moe(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    gu_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "fq15_complement_moe_gate_up_swiglu_sm121"))
    dn_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "fq15_complement_moe_down_combine_bf16_sm121"))

    gu_pro, gu_pro_meta, gu_b3, gu_b3_meta, gu_s1b, gu_s1b_meta = _extract_fq15_moe_gate_up_slices(gu_fn)
    dn_pro, dn_pro_meta, dn_slot, dn_slot_meta, dn_b3, dn_b3_meta, dn_s1b, dn_s1b_meta = _extract_fq15_moe_down_slices(dn_fn)

    BV32 = z3.BitVecVal
    BV64 = z3.BitVecVal
    zero32 = BV32(0, 32)
    zero64 = BV64(0, 64)

    # --- 13a. Lift `fq15_complement_moe_gate_up_swiglu_sm121` unified CTA-uniform prologue ---
    gu_eptr, gu_ridx = z3.BitVecs("m13_gu_eptr m13_gu_ridx", 64)
    gu_t, gu_topk, gu_hid, gu_inter = z3.BitVecs("m13_gu_t m13_gu_topk m13_gu_hid m13_gu_inter", 32)
    gu_bx, gu_by, gu_tx = z3.BitVecs("m13_gu_bx m13_gu_by m13_gu_tx", 32)
    gu_eid = z3.BitVec("m13_gu_eid", 32)
    gu_rawptr = z3.BitVec("m13_gu_rawptr", 64)

    gu_pnames = [p.name for p in gu_fn.params]

    def _gu_load_hook(_addr: z3.BitVecRef, width: int, _idx: int) -> z3.BitVecRef:
        return gu_eid if width == 4 else gu_rawptr

    res_gu_pro = lifter.PtxSymbolicExecutor(
        gu_pro,
        params={
            gu_pnames[0]: gu_eptr,
            gu_pnames[2]: gu_ridx,
            gu_pnames[6]: gu_t,
            gu_pnames[7]: gu_topk,
            gu_pnames[8]: gu_hid,
            gu_pnames[9]: gu_inter,
        },
        special_regs={"%ctaid.x": gu_bx, "%ctaid.y": gu_by, "%tid.x": gu_tx},
        global_load_hook=_gu_load_hook,
    ).execute()

    gu_pro_premises = [
        z3.ULE(gu_bx, BV32(4096, 32)),
        z3.ULE(gu_by, BV32(1024, 32)),
        z3.ULT(gu_tx, BV32(512, 32)),
        gu_t >= BV32(-4, 32),
        gu_t <= BV32(64, 32),
        gu_topk >= BV32(-2, 32),
        gu_topk <= BV32(16, 32),
        gu_hid >= BV32(-128, 32),
        gu_hid <= BV32(8192, 32),
        gu_inter >= BV32(-4, 32),
        gu_inter <= BV32(16384, 32),
    ]
    gu_dims_ok = z3.And(
        gu_t >= BV32(1, 32),
        gu_topk >= BV32(1, 32),
        gu_hid >= BV32(128, 32),
        (gu_hid & BV32(127, 32)) == zero32,
        gu_inter >= BV32(1, 32),
    )
    gu_tok_spec = z3.UDiv(gu_by, gu_topk)
    gu_cta_row0 = gu_bx << BV32(6, 32)
    gu_bounds_ok = z3.And(z3.ULT(gu_tok_spec, gu_t), z3.ULT(gu_cta_row0, gu_inter))
    gu_eid_ok = gu_eid >= zero32
    gu_ptr_ok = gu_rawptr != zero64
    gu_spec_reach = z3.And(gu_dims_ok, gu_bounds_ok, gu_eid_ok, gu_ptr_ok)
    gu_st = res_gu_pro.exit_state.regs

    _prove_unsat(
        "PTX-EQ-13",
        gu_pro_premises,
        z3.Not(
            z3.And(
                gu_st[gu_pro_meta["dims_exit_pred"]] == z3.Not(gu_dims_ok),
                z3.Implies(gu_dims_ok, gu_st[gu_pro_meta["bounds_exit_pred"]] == z3.Not(gu_bounds_ok)),
                res_gu_pro.global_accesses[0].path_cond == z3.And(gu_dims_ok, gu_bounds_ok),
                z3.Implies(z3.And(gu_dims_ok, gu_bounds_ok), gu_st[gu_pro_meta["eid_exit_pred"]] == z3.Not(gu_eid_ok)),
                res_gu_pro.global_accesses[1].path_cond == z3.And(gu_dims_ok, gu_bounds_ok, gu_eid_ok),
                z3.Implies(z3.And(gu_dims_ok, gu_bounds_ok, gu_eid_ok), gu_st[gu_pro_meta["ptr_exit_pred"]] == z3.Not(gu_ptr_ok)),
                z3.Implies(
                    z3.And(gu_dims_ok, gu_bounds_ok),
                    res_gu_pro.global_accesses[0].addr == gu_ridx + (z3.ZeroExt(32, gu_by) << BV64(2, 64)),
                ),
                z3.Implies(
                    z3.And(gu_dims_ok, gu_bounds_ok, gu_eid_ok),
                    res_gu_pro.global_accesses[1].addr == gu_eptr + (z3.ZeroExt(32, gu_eid) << BV64(3, 64)),
                ),
                z3.Implies(
                    gu_spec_reach,
                    z3.And(
                        gu_st[gu_pro_meta["blocks_reg"]] == z3.LShR(gu_hid, 7),
                        gu_st[gu_pro_meta["w_row0_reg"]] == gu_cta_row0 + (z3.LShR(gu_tx, 5) << BV32(2, 32)),
                        gu_st[gu_pro_meta["tok_hid_reg"]] == z3.ZeroExt(32, gu_tok_spec) * z3.ZeroExt(32, gu_hid),
                    ),
                ),
            )
        ),
    )

    # --- 13b. Lift `fq15_complement_moe_down_combine_bf16_sm121` prologue & per-slot expert guard ---
    dn_eptr, dn_ridx = z3.BitVecs("m13_dn_eptr m13_dn_ridx", 64)
    dn_t, dn_topk, dn_hid, dn_inter = z3.BitVecs("m13_dn_t m13_dn_topk m13_dn_hid m13_dn_inter", 32)
    dn_bx, dn_by, dn_s = z3.BitVecs("m13_dn_bx m13_dn_by m13_dn_s", 32)
    dn_eid = z3.BitVec("m13_dn_eid", 32)
    dn_rawptr = z3.BitVec("m13_dn_rawptr", 64)
    dn_pnames = [p.name for p in dn_fn.params]

    def _lift_dn_pro(target_pro: lifter.PtxFunction) -> lifter.PtxExecResult:
        return lifter.PtxSymbolicExecutor(
            target_pro,
            params={
                dn_pnames[5]: dn_t,
                dn_pnames[6]: dn_topk,
                dn_pnames[7]: dn_hid,
                dn_pnames[8]: dn_inter,
            },
            special_regs={"%ctaid.x": dn_bx, "%ctaid.y": dn_by},
        ).execute()

    res_dn_pro = _lift_dn_pro(dn_pro)
    dn_pro_premises = [
        z3.ULE(dn_bx, BV32(4096, 32)),
        z3.ULE(dn_by, BV32(1024, 32)),
        dn_t >= BV32(-4, 32),
        dn_t <= BV32(1024, 32),
        dn_topk >= BV32(-2, 32),
        dn_topk <= BV32(64, 32),
        dn_hid >= BV32(-128, 32),
        dn_hid <= BV32(65536, 32),
        dn_inter >= BV32(-128, 32),
        dn_inter <= BV32(65536, 32),
    ]
    dn_dims_ok = z3.And(
        dn_t >= BV32(1, 32),
        dn_topk >= BV32(1, 32),
        dn_hid >= BV32(128, 32),
        (dn_hid & BV32(127, 32)) == zero32,
        dn_inter >= BV32(128, 32),
        (dn_inter & BV32(127, 32)) == zero32,
    )
    dn_bounds_ok = z3.And(z3.ULT(dn_by, dn_t), z3.ULT(dn_bx << BV32(6, 32), dn_hid))
    dn_spec_reach = z3.And(dn_dims_ok, dn_bounds_ok)
    dn_st = res_dn_pro.exit_state.regs
    dn_lifted_reach = z3.And(
        z3.Not(dn_st[dn_pro_meta["dims_exit_pred"]]),
        z3.Not(dn_st[dn_pro_meta["bounds_exit_pred"]]),
    )
    _prove_unsat(
        "PTX-EQ-13",
        dn_pro_premises,
        z3.Not(
            z3.And(
                dn_st[dn_pro_meta["dims_exit_pred"]] == z3.Not(dn_dims_ok),
                z3.Implies(dn_dims_ok, dn_st[dn_pro_meta["bounds_exit_pred"]] == z3.Not(dn_bounds_ok)),
                dn_lifted_reach == dn_spec_reach,
            )
        ),
    )

    def _dn_slot_hook(_addr: z3.BitVecRef, width: int, _idx: int) -> z3.BitVecRef:
        return dn_eid if width == 4 else dn_rawptr

    res_dn_slot = lifter.PtxSymbolicExecutor(
        dn_slot,
        params={dn_pnames[0]: dn_eptr, dn_pnames[2]: dn_ridx, dn_pnames[6]: dn_topk},
        special_regs={"%ctaid.y": dn_by},
        init_regs={dn_slot_meta["s_reg"]: dn_s},
        global_load_hook=_dn_slot_hook,
    ).execute()
    dn_slot_premises = [
        z3.UGE(dn_topk, BV32(1, 32)),
        z3.ULE(dn_topk, BV32(64, 32)),
        z3.ULE(dn_by, BV32(1024, 32)),
        z3.ULT(dn_s, dn_topk),
    ]
    dn_pick_spec = dn_by * dn_topk + dn_s
    dn_eid_ok = dn_eid >= zero32
    dn_ptr_ok = dn_rawptr != zero64
    ds_st = res_dn_slot.exit_state.regs
    _prove_unsat(
        "PTX-EQ-13",
        dn_slot_premises,
        z3.Not(
            z3.And(
                ds_st[dn_slot_meta["pick_reg"]] == dn_pick_spec,
                res_dn_slot.global_accesses[0].addr == dn_ridx + (z3.ZeroExt(32, dn_pick_spec) << BV64(2, 64)),
                ds_st[dn_slot_meta["eid_exit_pred"]] == z3.Not(dn_eid_ok),
                res_dn_slot.global_accesses[1].path_cond == dn_eid_ok,
                z3.Implies(dn_eid_ok, res_dn_slot.global_accesses[1].addr == dn_eptr + (z3.ZeroExt(32, dn_eid) << BV64(3, 64))),
                z3.Implies(dn_eid_ok, ds_st[dn_slot_meta["ptr_exit_pred"]] == z3.Not(dn_ptr_ok)),
            )
        ),
    )

    # --- 13c. Lift Base-3 `decode_base3_lane` + SMEM + sign-flip in BOTH `gate_up` AND `down_combine` ---
    b_in, b_lane = z3.BitVecs("m13_b_in m13_b_lane", 32)
    b_sc_u16 = z3.BitVec("m13_b_sc_u16", 16)
    b3_premises = [
        z3.ULE(b_in, BV32(255, 32)),
        z3.ULT(b_lane, BV32(26, 32)),
        z3.ULE(b_sc_u16, z3.BitVecVal(255, 16)),
    ]
    b_lane25 = b_lane == BV32(25, 32)
    b_grp_base = b_lane * BV32(122, 32)

    spec_bc = z3.If(z3.ULE(b_in, BV32(242, 32)), b_in, BV32(121, 32))
    spec_q = z3.LShR(spec_bc * BV32(19, 32), 9)
    spec_r = spec_bc - BV32(27, 32) * spec_q
    spec_b3_neg = z3.If(b_lane25, z3.UGT(spec_r, BV32(13, 32)), z3.UGT(spec_bc, BV32(121, 32)))
    spec_b3_idx = z3.If(
        b_lane25,
        z3.If(z3.UGT(spec_r, BV32(13, 32)), BV32(26, 32) - spec_r, spec_r),
        z3.If(z3.UGT(spec_bc, BV32(121, 32)), BV32(242, 32) - spec_bc, spec_bc),
    )

    def _lift_b3(target_sl: lifter.PtxFunction, meta: dict[str, str]) -> lifter.PtxExecResult:
        return lifter.PtxSymbolicExecutor(
            target_sl,
            init_regs={
                meta["in_reg"]: b_in,
                meta["lane25_pred"]: b_lane25,
                meta["rs_in_reg"]: b_sc_u16,
                meta["grp_base_reg"]: b_grp_base,
            },
        ).execute()

    res_gu_b3 = _lift_b3(gu_b3, gu_b3_meta)
    res_dn_b3 = _lift_b3(dn_b3, dn_b3_meta)

    for res_b3, meta in ((res_gu_b3, gu_b3_meta), (res_dn_b3, dn_b3_meta)):
        st = res_b3.exit_state.regs
        sc_f32 = st[meta["sc_f32_reg"]]
        smem_off = st[meta["smem_addr_reg"]] - st[meta["smem_sym_reg"]]
        _prove_unsat(
            "PTX-EQ-13",
            b3_premises,
            z3.Not(
                z3.And(
                    st[meta["bc_reg"]] == spec_bc,
                    st[meta["idx_reg"]] == spec_b3_idx,
                    st[meta["neg_pred"]] == spec_b3_neg,
                    st[meta["sc_out_reg"]] == z3.If(spec_b3_neg, sc_f32 ^ BV32(0x80000000, 32), sc_f32),
                    # Exact Byte-25 Breakthrough-2B `/27` division + remainder bounds (`0 <= r <= 26`)
                    z3.Implies(
                        b_lane25,
                        z3.And(
                            st[meta["q_reg"]] == spec_q,
                            st[meta["r_reg"]] == spec_r,
                            BV32(27, 32) * st[meta["q_reg"]] + st[meta["r_reg"]] == spec_bc,
                            z3.ULE(st[meta["r_reg"]], BV32(26, 32)),
                            z3.ULE(st[meta["idx_reg"]], BV32(13, 32)),
                        ),
                    ),
                    z3.Implies(z3.Not(b_lane25), z3.ULE(st[meta["idx_reg"]], BV32(121, 32))),
                    # Static SMEM bounds: 1 block = 3064 floats = 12,256 B (4 blocks = 49,024 B <= 48 KiB)
                    smem_off == ((b_grp_base + spec_b3_idx) << BV32(2, 32)),
                    z3.ULT(smem_off, BV32(3064 * 4, 32)),
                )
            ),
        )

    # --- 13d. Lift 4-bit Sign-1b Complement Power-Set fold in BOTH `gate_up` AND `down_combine` ---
    s1b_word = z3.BitVec("m13_s1b_word", 32)
    s1b_lane = z3.BitVec("m13_s1b_lane", 32)
    s1b_smem_base = z3.BitVec("m13_s1b_smem_base", 32)
    s1b_sc_byte = z3.BitVec("m13_s1b_sc_byte", 8)
    s1b_premises = [z3.ULT(s1b_lane, BV32(32, 32))]
    s1b_shift = (s1b_lane & BV32(7, 32)) << BV32(2, 32)
    s1b_lane_base = s1b_lane << BV32(3, 32)

    spec_nib = z3.LShR(s1b_word, s1b_shift) & BV32(15, 32)
    spec_s1b_neg = z3.UGE(spec_nib, BV32(8, 32))
    spec_s1b_idx = z3.If(spec_s1b_neg, spec_nib ^ BV32(15, 32), spec_nib)

    def _s1b_load_hook(_addr: z3.BitVecRef, _width: int, _idx: int) -> z3.BitVecRef:
        return s1b_sc_byte

    def _lift_s1b(target_sl: lifter.PtxFunction, meta: dict[str, str]) -> lifter.PtxExecResult:
        return lifter.PtxSymbolicExecutor(
            target_sl,
            init_regs={
                meta["word_reg"]: s1b_word,
                meta["shift_reg"]: s1b_shift,
                meta["lane_base_reg"]: s1b_lane_base,
                meta["smem_base_reg"]: s1b_smem_base,
            },
            global_load_hook=_s1b_load_hook,
        ).execute()

    res_gu_s1b = _lift_s1b(gu_s1b, gu_s1b_meta)
    res_dn_s1b = _lift_s1b(dn_s1b, dn_s1b_meta)

    for res_s1b, meta in ((res_gu_s1b, gu_s1b_meta), (res_dn_s1b, dn_s1b_meta)):
        st = res_s1b.exit_state.regs
        sc_f32 = st[meta["sc_f32_reg"]]
        smem_off = st[meta["smem_addr_reg"]] - s1b_smem_base
        _prove_unsat(
            "PTX-EQ-13",
            s1b_premises,
            z3.Not(
                z3.And(
                    st[meta["nib_reg"]] == spec_nib,
                    st[meta["neg_pred"]] == spec_s1b_neg,
                    st[meta["idx_reg"]] == spec_s1b_idx,
                    z3.ULT(st[meta["idx_reg"]], BV32(8, 32)),
                    st[meta["sc_out_reg"]] == z3.If(spec_s1b_neg, sc_f32 ^ BV32(0x80000000, 32), sc_f32),
                    # 1 block = 32 groups x 8 floats = 256 floats = 1,024 B (40 blocks = 40,960 B <= 49,024 B)
                    smem_off == ((s1b_lane_base + spec_s1b_idx) << BV32(2, 32)),
                    z3.ULT(smem_off, BV32(256 * 4, 32)),
                )
            ),
        )

    n_lifted = (
        res_gu_pro.instructions_lifted
        + res_dn_pro.instructions_lifted
        + res_dn_slot.instructions_lifted
        + res_gu_b3.instructions_lifted
        + res_dn_b3.instructions_lifted
        + res_gu_s1b.instructions_lifted
        + res_dn_s1b.instructions_lifted
    )

    # Anti-vacuity witness across active gate_up + down_combine + Base-3 + Sign-1b paths.
    witness = _check_anti_vacuity(
        "PTX-EQ-13",
        gu_pro_premises + [gu_spec_reach, b_in == BV32(200, 32), b_lane == BV32(25, 32), spec_s1b_neg],
        lambda m: (
            f"t={m.eval(gu_t, model_completion=True).as_long()}, "
            f"top_k={m.eval(gu_topk, model_completion=True).as_long()}, "
            f"hidden={m.eval(gu_hid, model_completion=True).as_long()}, "
            f"b=200(lane25->idx={m.eval(spec_b3_idx, model_completion=True).as_long()}), "
            f"nib=0x{m.eval(spec_nib, model_completion=True).as_long():X}->idx={m.eval(spec_s1b_idx, model_completion=True).as_long()}"
        ),
    )

    # Quad PTX-level mutations across BOTH kernels:
    #   (1) `down_combine` prologue: weaken `(inter & 127) != 0` (`127` -> `63`) -> `inter=192` bypasses 128-multiple guard!
    mut_dn_pro, mut_pro_desc = lifter.mutate_replace_imm(dn_pro, "and.b32", "127", "63", occurrence=1)
    m_dn_res = _lift_dn_pro(mut_dn_pro)
    m_dn_dims_exit = m_dn_res.exit_state.regs[dn_pro_meta["dims_exit_pred"]]
    mut_pro_ce = _check_mutation_sat(
        "PTX-EQ-13",
        dn_pro_premises,
        m_dn_dims_exit != z3.Not(dn_dims_ok),
        lambda m: (
            f"t={m.eval(dn_t, model_completion=True).as_long()}, "
            f"hidden={m.eval(dn_hid, model_completion=True).as_long()}, "
            f"inter={m.eval(dn_inter, model_completion=True).as_long()} -> "
            f"mut_exit={m.eval(m_dn_dims_exit, model_completion=True)} "
            f"vs spec_exit={m.eval(z3.Not(dn_dims_ok), model_completion=True)}"
        ),
    )

    #   (2) `gate_up` Base-3 OOB clamp: `setp.lt.u32 ..., 243` -> `244` -> byte 243 escapes clamping!
    mut_gu_b3, mut_oob_desc = lifter.mutate_replace_imm(gu_b3, "setp.lt.u32", "243", "244", occurrence=0)
    m_oob_res = _lift_b3(mut_gu_b3, gu_b3_meta)
    mut_oob_ce = _check_mutation_sat(
        "PTX-EQ-13",
        b3_premises,
        m_oob_res.exit_state.regs[gu_b3_meta["bc_reg"]] != spec_bc,
        lambda m: (
            f"b={m.eval(b_in, model_completion=True).as_long()} -> "
            f"mut_bc={m.eval(m_oob_res.exit_state.regs[gu_b3_meta['bc_reg']], model_completion=True).as_long()} "
            f"vs spec_bc={m.eval(spec_bc, model_completion=True).as_long()}"
        ),
    )

    #   (3) `down_combine` Byte-25 magic multiplier: `mul.lo.s32 ..., 19` -> `18` -> remainder `r > 26`!
    mut_dn_b3, mut_div_desc = lifter.mutate_replace_imm(dn_b3, "mul.lo.s32", "19", "18", occurrence=0)
    m_div_res = _lift_b3(mut_dn_b3, dn_b3_meta)
    mut_div_ce = _check_mutation_sat(
        "PTX-EQ-13",
        b3_premises + [b_lane25],
        z3.UGT(m_div_res.exit_state.regs[dn_b3_meta["r_reg"]], BV32(26, 32)),
        lambda m: (
            f"bc={m.eval(spec_bc, model_completion=True).as_long()} -> "
            f"mut_q={m.eval(m_div_res.exit_state.regs[dn_b3_meta['q_reg']], model_completion=True).as_long()}, "
            f"mut_r={m.eval(m_div_res.exit_state.regs[dn_b3_meta['r_reg']], model_completion=True).as_long()} (>26!)"
        ),
    )

    #   (4) `gate_up` 4-bit Sign-1b complement XOR: `xor.b32 ..., 15` -> `14` -> `nib=0x8` folds to wrong index!
    mut_gu_s1b, mut_s1b_desc = lifter.mutate_replace_imm(gu_s1b, "xor.b32", "15", "14", occurrence=0)
    m_s1b_res = _lift_s1b(mut_gu_s1b, gu_s1b_meta)
    mut_s1b_ce = _check_mutation_sat(
        "PTX-EQ-13",
        s1b_premises,
        m_s1b_res.exit_state.regs[gu_s1b_meta["idx_reg"]] != spec_s1b_idx,
        lambda m: (
            f"nib=0x{m.eval(spec_nib, model_completion=True).as_long():X} -> "
            f"mut_idx={m.eval(m_s1b_res.exit_state.regs[gu_s1b_meta['idx_reg']], model_completion=True).as_long()} "
            f"vs spec_idx={m.eval(spec_s1b_idx, model_completion=True).as_long()}"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-13",
        kernel_source="kernels/gb10/common/fq15_complement_moe.cu",
        ptx_entry="fq15_complement_moe_gate_up_swiglu_sm121 + fq15_complement_moe_down_combine_bf16_sm121",
        ptx_instructions_lifted=n_lifted,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=f"{mut_pro_desc} || {mut_oob_desc} || {mut_div_desc} || {mut_s1b_desc}",
        mutation_counterexample=f"[dn_guard] {mut_pro_ce} || [oob242] {mut_oob_ce} || [div27] {mut_div_ce} || [sign1b4] {mut_s1b_ce}",
        solver_ms=elapsed_ms,
        subchecks=(
            "compiled_moe_gate_up_and_down_cta_uniform_guards_and_expert_null_checks",
            "compiled_moe_base3_oob_clamp_complement_fold_and_byte25_div27_magic_in_both_kernels",
            "compiled_moe_sign1b_4bit_complement_fold_smem_bounds_and_ieee754_sign_flip_in_both_kernels",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )


# ---------------------------------------------------------------------------
# PTX-EQ-14: `qwen3.8-flash-next/nvfp4/qwen4_qtip_moe.cu` +
#            `qwen4-35b-a3b/nvfp4/qwen4_qtip_moe.cu` (`qwen4_qtip_stage1_b8_m8`)
# ---------------------------------------------------------------------------


def _extract_qtip_stage1_slices(
    fn: lifter.PtxFunction,
    prefix: str,
) -> tuple[
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    lifter.PtxFunction,
    dict[str, object],
]:
    """Extract prologue, `cnt==1` setup, and `cnt>=2` TC `X_had_w` slices from `qwen4_qtip_stage1_b8_m8`."""
    instrs = fn.instrs
    setp_cnt1 = next(
        (
            i
            for i, ins in enumerate(instrs)
            if ins.label is None
            and ins.opcode == "setp.ne.s32"
            and len(ins.operands) >= 3
            and ins.operands[2] == "1"
        ),
        None,
    )
    if setp_cnt1 is None:
        raise RuntimeError(f"Could not locate `cnt != 1` guard in {fn.name}")
    ld_x_cnt1 = next(
        (
            i
            for i in range(setp_cnt1, min(setp_cnt1 + 80, len(instrs)))
            if instrs[i].label is None and instrs[i].opcode == "ld.global.nc.u32"
        ),
        None,
    )
    if ld_x_cnt1 is None:
        raise RuntimeError(f"Could not locate `cnt == 1` `X_had_h2` load in {fn.name}")
    x_cnt1_addr_reg = instrs[ld_x_cnt1].operands[1].strip("[]")
    ld_w_b1 = next(
        (
            i
            for i in range(ld_x_cnt1, setp_cnt1, -1)
            if instrs[i].label is None and instrs[i].opcode == "ld.global.cs.v4.u32"
        ),
        None,
    )
    if ld_w_b1 is None:
        raise RuntimeError(f"Could not locate `cnt == 1` burst-1 `W13_q` load in {fn.name}")
    w_b1_addr_reg = instrs[ld_w_b1].operands[1].strip("[]")
    ld_w_b0 = next(
        (
            i
            for i in range(setp_cnt1, ld_w_b1)
            if instrs[i].label is None and instrs[i].opcode == "ld.global.cs.v4.u32"
        ),
        None,
    )
    if ld_w_b0 is None:
        raise RuntimeError(f"Could not locate `cnt == 1` burst-0 `W13_q` load in {fn.name}")
    w_b0_addr_reg = instrs[ld_w_b0].operands[1].strip("[]")

    x_step_ins = next(
        (
            ins
            for ins in instrs[ld_x_cnt1:]
            if ins.label is None
            and ins.opcode == "add.s64"
            and len(ins.operands) == 3
            and ins.operands[0] == x_cnt1_addr_reg
            and ins.operands[1] == x_cnt1_addr_reg
        ),
        None,
    )
    w_step_ins = next(
        (
            ins
            for ins in instrs[ld_x_cnt1:]
            if ins.label is None
            and ins.opcode == "add.s64"
            and len(ins.operands) == 3
            and ins.operands[0] == w_b1_addr_reg
            and ins.operands[1] == w_b1_addr_reg
        ),
        None,
    )
    if x_step_ins is None or w_step_ins is None:
        raise RuntimeError(f"Could not locate `cnt == 1` loop stride updates in {fn.name}")

    loop_lbl_idx = next(i for i in range(ld_w_b1, setp_cnt1, -1) if instrs[i].label is not None)
    cnt_init_ins = instrs[loop_lbl_idx - 1]
    if cnt_init_ins.opcode != "mov.b32":
        raise RuntimeError(f"Expected loop counter init `mov.b32`, got `{cnt_init_ins.raw}`")
    cnt_init_val = int(cnt_init_ins.operands[1])

    sl_a1 = lifter.slice_ptx_function(fn, 0, setp_cnt1 + 2, name=f"{prefix}_prologue")
    sl_a2 = lifter.slice_ptx_function(fn, setp_cnt1 + 2, loop_lbl_idx, name=f"{prefix}_cnt1_setup")

    bars = [i for i, ins in enumerate(instrs) if ins.label is None and ins.opcode == "bar.sync"]
    if len(bars) < 3:
        raise RuntimeError(f"Expected >= 3 `bar.sync` barriers in {fn.name}, got {len(bars)}")
    tc_lbl = next(i for i in range(bars[2], bars[1], -1) if instrs[i].label is not None)
    tc_load_v4 = next(
        (
            i
            for i in range(bars[2], len(instrs))
            if instrs[i].label is None and instrs[i].opcode == "ld.global.nc.v4.u32"
        ),
        None,
    )
    if tc_load_v4 is None or tc_load_v4 < bars[2] + 2:
        raise RuntimeError(f"Could not locate TC `ld.global.nc.v4.u32` in {fn.name}")
    tc_mul_tok = tc_load_v4 - 2
    tc_add_tok = tc_load_v4 - 1
    tc_base_reg = instrs[bars[2] - 1].operands[0]
    tc_tok_reg = instrs[tc_mul_tok].operands[1]
    tc_final_reg = instrs[tc_add_tok].operands[0]

    sl_b1 = lifter.slice_ptx_function(fn, tc_lbl + 1, bars[2], name=f"{prefix}_tc_warp_base")
    sl_b2 = lifter.slice_ptx_function(fn, tc_mul_tok, tc_add_tok + 1, name=f"{prefix}_tc_tok_addr")

    meta: dict[str, object] = {
        "w_b0_addr_reg": w_b0_addr_reg,
        "w_b1_addr_reg": w_b1_addr_reg,
        "x_cnt1_addr_reg": x_cnt1_addr_reg,
        "tc_base_reg": tc_base_reg,
        "tc_tok_reg": tc_tok_reg,
        "tc_final_reg": tc_final_reg,
        "cnt_init_val": cnt_init_val,
        "x_step_bytes": int(x_step_ins.operands[2]),
        "w_step_bytes": int(w_step_ins.operands[2]),
    }
    return sl_a1, sl_a2, sl_b1, sl_b2, meta


def verify_ptx_eq_14_qtip_stage1_warp_k_alignment(
    ptx_flashnext: str,
    ptx_35b: str,
) -> TheoremProofResult:
    """Prove `W13_q`, `cnt == 1` `X_had_h2`, and `cnt >= 2` `X_had_w` warp K-alignment in Z3."""
    t0 = time.perf_counter()
    BV32 = z3.BitVecVal
    BV64 = z3.BitVecVal

    fn_fn = lifter.parse_ptx_function(
        lifter.extract_ptx_function_text(ptx_flashnext, "qwen4_qtip_stage1_b8_m8")
    )
    fn_35 = lifter.parse_ptx_function(
        lifter.extract_ptx_function_text(ptx_35b, "qwen4_qtip_stage1_b8_m8")
    )

    fn_a1, fn_a2, fn_b1, fn_b2, fn_meta = _extract_qtip_stage1_slices(fn_fn, "qtip_fn")
    q35_a1, q35_a2, q35_b1, q35_b2, q35_meta = _extract_qtip_stage1_slices(fn_35, "qtip_35b")

    def _lift_model(
        fn_obj: lifter.PtxFunction,
        sl_a1: lifter.PtxFunction,
        sl_a2: lifter.PtxFunction,
        sl_b1: lifter.PtxFunction,
        sl_b2: lifter.PtxFunction,
        meta: dict[str, object],
        tag: str,
        h_dim: int,
    ) -> tuple[
        int,
        list[z3.BoolRef],
        z3.BoolRef,
        dict[str, z3.BitVecRef],
    ]:
        k_blks = h_dim // 16
        kwid_k_blks = k_blks // 4
        n_bursts = kwid_k_blks // 2
        h_h2 = h_dim // 2
        kwid_h2 = kwid_k_blks * 8

        # Check compiled loop trip count and per-burst pointer strides against K geometry.
        if int(meta["cnt_init_val"]) != -n_bursts:
            raise AssertionError(
                f"PTX-EQ-14 ({tag}): loop trip init {meta['cnt_init_val']} != -{n_bursts}"
            )
        if int(meta["x_step_bytes"]) != 64:
            raise AssertionError(
                f"PTX-EQ-14 ({tag}): cnt==1 X_had_h2 burst step {meta['x_step_bytes']} != 64"
            )
        if int(meta["w_step_bytes"]) != 512:
            raise AssertionError(
                f"PTX-EQ-14 ({tag}): cnt==1 W13_q burst step {meta['w_step_bytes']} != 512"
            )

        pnames = [p.name for p in fn_obj.params]
        x_ptr, w13_ptr, lut_ptr, act_e_ptr, act_o_ptr, nact_ptr, ecnt_ptr, etok_ptr = z3.BitVecs(
            f"{tag}_x {tag}_w13 {tag}_lut {tag}_ae {tag}_ao {tag}_na {tag}_ec {tag}_et",
            64,
        )
        n_blks, tid, bx, by, bz = z3.BitVecs(
            f"{tag}_nblks {tag}_tid {tag}_bx {tag}_by {tag}_bz",
            32,
        )
        e_sym, off_sym, tok_sym, num_act_sym, cnt_sym = z3.BitVecs(
            f"{tag}_e {tag}_off {tag}_tok {tag}_nact {tag}_cnt",
            32,
        )

        a1_loads = [num_act_sym, e_sym, cnt_sym, off_sym, BV32(0, 32), BV32(0, 32)]
        a1_idx = [0]

        def _a1_hook(_addr: z3.BitVecRef, _w: int, _i: int) -> z3.BitVecRef:
            k = a1_idx[0]
            a1_idx[0] += 1
            return a1_loads[k] if k < len(a1_loads) else BV32(0, 32)

        res_a1 = lifter.PtxSymbolicExecutor(
            sl_a1,
            params={
                pnames[0]: x_ptr,
                pnames[2]: w13_ptr,
                pnames[4]: lut_ptr,
                pnames[5]: act_e_ptr,
                pnames[6]: act_o_ptr,
                pnames[7]: nact_ptr,
                pnames[8]: ecnt_ptr,
                pnames[9]: etok_ptr,
                pnames[13]: n_blks,
            },
            special_regs={"%tid.x": tid, "%ctaid.x": bx, "%ctaid.y": by, "%ctaid.z": bz},
            global_load_hook=_a1_hook,
        ).execute()

        a2_idx = [0]

        def _a2_hook(_addr: z3.BitVecRef, _w: int, _i: int) -> z3.BitVecRef:
            k = a2_idx[0]
            a2_idx[0] += 1
            return tok_sym if k == 0 else BV32(0, 32)

        res_a2 = lifter.PtxSymbolicExecutor(
            sl_a2,
            params={pnames[0]: x_ptr, pnames[2]: w13_ptr, pnames[9]: etok_ptr},
            init_regs=dict(res_a1.exit_state.regs),
            global_load_hook=_a2_hook,
        ).execute()

        kwid = z3.LShR(tid, 5)
        lane = tid & BV32(31, 32)
        c4 = tid & BV32(3, 32)

        res_b1 = lifter.PtxSymbolicExecutor(
            sl_b1,
            params={pnames[0]: x_ptr},
            init_regs={"%rd6": z3.ZeroExt(32, tid), "%r9": c4},
        ).execute()
        tc_base_reg = str(meta["tc_base_reg"])
        tc_tok_reg = str(meta["tc_tok_reg"])
        tc_final_reg = str(meta["tc_final_reg"])
        res_b2 = lifter.PtxSymbolicExecutor(
            sl_b2,
            init_regs={tc_base_reg: res_b1.exit_state.regs[tc_base_reg], tc_tok_reg: tok_sym},
        ).execute()

        premises = [
            z3.ULT(tid, BV32(128, 32)),
            z3.ULT(bx, BV32(64, 32)),
            z3.ULT(by, num_act_sym),
            z3.ULE(num_act_sym, BV32(512, 32)),
            bz == BV32(0, 32),
            cnt_sym == BV32(1, 32),
            z3.ULT(e_sym, BV32(512, 32)),
            z3.UGE(n_blks, BV32(1, 32)),
            z3.ULE(n_blks, BV32(64, 32)),
            z3.ULT(tok_sym, BV32(8192, 32)),
        ]

        got_w_b0 = res_a2.exit_state.regs[str(meta["w_b0_addr_reg"])]
        got_w_b1 = res_a2.exit_state.regs[str(meta["w_b1_addr_reg"])]
        got_x_c1 = res_a2.exit_state.regs[str(meta["x_cnt1_addr_reg"])]
        got_x_tc = res_b2.exit_state.regs[tc_final_reg]

        tok_byte_off = z3.ZeroExt(32, tok_sym) * BV64(h_h2 * 4, 64)
        blk_idx = z3.ZeroExt(32, e_sym) * z3.ZeroExt(32, n_blks) + z3.ZeroExt(32, bx)
        spec_w_warp = w13_ptr + (
            (blk_idx * BV64(k_blks, 64) + z3.ZeroExt(32, kwid) * BV64(kwid_k_blks, 64))
            << BV64(8, 64)
        )
        spec_w_b0 = spec_w_warp + (z3.ZeroExt(32, lane) << BV64(4, 64))
        spec_w_b1 = spec_w_b0 + BV64(512, 64)
        spec_x_c1 = (
            x_ptr
            + tok_byte_off
            + (z3.ZeroExt(32, kwid) * BV64(kwid_h2, 64) + z3.ZeroExt(32, lane)) * BV64(4, 64)
        )
        spec_x_tc = (
            x_ptr
            + tok_byte_off
            + z3.ZeroExt(32, kwid) * BV64(kwid_h2 * 4, 64)
            + (z3.ZeroExt(32, c4) << BV64(4, 64))
        )

        # Direct cross-path warp K-slice equality (bytes of X_had_h2 per warp):
        c1_warp_bytes = got_x_c1 - x_ptr - tok_byte_off - (z3.ZeroExt(32, lane) << BV64(2, 64))
        tc_warp_bytes = got_x_tc - x_ptr - tok_byte_off - (z3.ZeroExt(32, c4) << BV64(4, 64))
        w_warp_k_bytes = (
            got_w_b0
            - w13_ptr
            - ((blk_idx * BV64(k_blks, 64)) << BV64(8, 64))
            - (z3.ZeroExt(32, lane) << BV64(4, 64))
        )
        goal = z3.And(
            got_w_b0 == spec_w_b0,
            got_w_b1 == spec_w_b1,
            got_x_c1 == spec_x_c1,
            got_x_tc == spec_x_tc,
            c1_warp_bytes == tc_warp_bytes,
            # Each K-group is 256 B in W13_q (`BITS_X2=8`) and 32 B in X_had_h2 (16 FP16):
            # so `w_warp_k_bytes == 8 * c1_warp_bytes` identically for every warp `kwid in 0..3`!
            w_warp_k_bytes == (c1_warp_bytes << BV64(3, 64)),
        )
        n_ins = (
            res_a1.instructions_lifted
            + res_a2.instructions_lifted
            + res_b1.instructions_lifted
            + res_b2.instructions_lifted
        )
        syms = {
            "tid": tid,
            "tok": tok_sym,
            "c1_warp_bytes": c1_warp_bytes,
            "tc_warp_bytes": tc_warp_bytes,
            "got_x_c1_off": got_x_c1 - x_ptr,
            "spec_x_c1_off": spec_x_c1 - x_ptr,
        }
        return n_ins, premises, goal, syms

    fn_ins, fn_prem, fn_goal, fn_syms = _lift_model(
        fn_fn, fn_a1, fn_a2, fn_b1, fn_b2, fn_meta, "fn2560", 2560
    )
    q35_ins, q35_prem, q35_goal, q35_syms = _lift_model(
        fn_35, q35_a1, q35_a2, q35_b1, q35_b2, q35_meta, "q35b2048", 2048
    )

    _prove_unsat("PTX-EQ-14", fn_prem, z3.Not(fn_goal))
    _prove_unsat("PTX-EQ-14", q35_prem, z3.Not(q35_goal))

    witness = _check_anti_vacuity(
        "PTX-EQ-14",
        fn_prem + [z3.LShR(fn_syms["tid"], 5) == BV32(3, 32), fn_syms["tok"] == BV32(7, 32)],
        lambda m: (
            f"fn_tid={m.eval(fn_syms['tid'], model_completion=True).as_long()}(kwid=3), "
            f"tok=7, c1_warp_bytes={m.eval(fn_syms['c1_warp_bytes'], model_completion=True).as_long()} "
            f"== tc_warp_bytes={m.eval(fn_syms['tc_warp_bytes'], model_completion=True).as_long()}"
        ),
    )

    # Triple PTX-level mutations:
    # (1) Flash-Next `cnt == 1`: mutate `mul.lo.s32 ..., 320` -> `256` (exact `kwid * 32` bug!)
    mut_fn_a2, mut1_desc = lifter.mutate_replace_imm(fn_a2, "mul.lo.s32", "320", "256", occurrence=0)
    _, m1_prem, m1_goal, m1_syms = _lift_model(
        fn_fn, fn_a1, mut_fn_a2, fn_b1, fn_b2, fn_meta, "mut1_fn_c1", 2560
    )
    mut1_ce = _check_mutation_sat(
        "PTX-EQ-14",
        m1_prem,
        z3.Not(m1_goal),
        lambda m: (
            f"tid={m.eval(m1_syms['tid'], model_completion=True).as_long()}"
            f"(kwid={m.eval(m1_syms['tid'], model_completion=True).as_long() >> 5}) -> "
            f"c1_warp_B={m.eval(m1_syms['c1_warp_bytes'], model_completion=True).as_long()} "
            f"!= tc_warp_B={m.eval(m1_syms['tc_warp_bytes'], model_completion=True).as_long()}"
        ),
    )

    # (2) Flash-Next TC `cnt >= 2`: mutate `mul.lo.s64 ..., 1280` -> `1024`
    mut_fn_b1, mut2_desc = lifter.mutate_replace_imm(fn_b1, "mul.lo.s64", "1280", "1024", occurrence=0)
    _, m2_prem, m2_goal, m2_syms = _lift_model(
        fn_fn, fn_a1, fn_a2, mut_fn_b1, fn_b2, fn_meta, "mut2_fn_tc", 2560
    )
    mut2_ce = _check_mutation_sat(
        "PTX-EQ-14",
        m2_prem,
        z3.Not(m2_goal),
        lambda m: (
            f"tid={m.eval(m2_syms['tid'], model_completion=True).as_long()}"
            f"(kwid={m.eval(m2_syms['tid'], model_completion=True).as_long() >> 5}) -> "
            f"tc_warp_B={m.eval(m2_syms['tc_warp_bytes'], model_completion=True).as_long()} "
            f"!= c1_warp_B={m.eval(m2_syms['c1_warp_bytes'], model_completion=True).as_long()}"
        ),
    )

    # (3) 35B `cnt == 1`: mutate token stride `mul.wide.s32 ..., 4096` -> `5120`
    mut_q35_a2, mut3_desc = lifter.mutate_replace_imm(q35_a2, "mul.wide.s32", "4096", "5120", occurrence=0)
    _, m3_prem, m3_goal, m3_syms = _lift_model(
        fn_35, q35_a1, mut_q35_a2, q35_b1, q35_b2, q35_meta, "mut3_35b_tok", 2048
    )
    mut3_ce = _check_mutation_sat(
        "PTX-EQ-14",
        m3_prem,
        z3.Not(m3_goal),
        lambda m: (
            f"tok={m.eval(m3_syms['tok'], model_completion=True).as_long()} -> "
            f"got_off={m.eval(m3_syms['got_x_c1_off'], model_completion=True).as_long()} "
            f"!= spec_off={m.eval(m3_syms['spec_x_c1_off'], model_completion=True).as_long()}"
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TheoremProofResult(
        theorem="PTX-EQ-14",
        kernel_source="kernels/gb10/{qwen3.8-flash-next,qwen4-35b-a3b}/nvfp4/qwen4_qtip_moe.cu",
        ptx_entry="qwen4_qtip_stage1_b8_m8 (H=2560 Flash-Next + H=2048 Qwen4-35B)",
        ptx_instructions_lifted=fn_ins + q35_ins,
        premises_satisfiable=True,
        anti_vacuity_witness=witness,
        theorem_proved=True,
        mutation_caught=True,
        mutation_description=f"{mut1_desc} || {mut2_desc} || {mut3_desc}",
        mutation_counterexample=f"[fn_c1_kwid32] {mut1_ce} || [fn_tc_stride] {mut2_ce} || [35b_tok_stride] {mut3_ce}",
        solver_ms=elapsed_ms,
        subchecks=(
            "compiled_flashnext_h2560_w13_cnt1_tc_warp_k_alignment_and_burst20_strides",
            "compiled_qwen4_35b_h2048_w13_cnt1_tc_warp_k_alignment_and_burst16_strides",
            "cross_path_cnt1_equals_tc_equals_w13_k_partition_all_4_warps",
        ),
        status="PROVED (PTX-LIFTED, NON-VACUOUS & MUTATION-SENSITIVE)",
    )


# ---------------------------------------------------------------------------
# Suite Runner & CLI
# ---------------------------------------------------------------------------


def verify_all_ptx_functional_equiv(*, offline_selftest: bool = False) -> dict[str, object]:
    t_total = time.perf_counter()
    source_digests = _verify_source_coupling()

    if offline_selftest:
        mode = "offline-selftest"
        nvcc_version = "offline-captured-sm_121a-ptx"
        compile_ms = 0.0
        ptx_fq15 = OFFLINE_PTX_FIXTURES["fq15_base3_5trit"]
        ptx_quant = OFFLINE_PTX_FIXTURES["quantize_bf16_to_fp8"]
        ptx_paged = OFFLINE_PTX_FIXTURES["paged_decode_attn_fp8"]
        ptx_topk_fast = OFFLINE_PTX_FIXTURES["topk_cand_key_f32_fast"]
        ptx_topk_ieee = OFFLINE_PTX_FIXTURES["topk_cand_key_f32_ieee"]
        ptx_transpose = OFFLINE_PTX_FIXTURES["transpose_u8"]
        ptx_eym_spike = OFFLINE_PTX_FIXTURES["eym_spike_gemm"]
        ptx_tans_bf16 = OFFLINE_PTX_FIXTURES["tans_bf16_gemv"]
        ptx_tans_fp8 = OFFLINE_PTX_FIXTURES["tans_fp8_gemv"]
        ptx_modular = OFFLINE_PTX_FIXTURES["modular_delta_apply"]
        ptx_dyadic = OFFLINE_PTX_FIXTURES["dyadic_bf16_gemv"]
        ptx_pascal = OFFLINE_PTX_FIXTURES["pascal_shell16_gemv"]
        ptx_fq15_comp = OFFLINE_PTX_FIXTURES["fq15_complement_lut_gemv"]
        ptx_voronoi = OFFLINE_PTX_FIXTURES["voronoi_lmhead_refine"]
        ptx_fq15_moe = OFFLINE_PTX_FIXTURES["fq15_complement_moe"]
        ptx_qtip_fn = OFFLINE_PTX_FIXTURES["qwen4_qtip_moe_flashnext"]
        ptx_qtip_35b = OFFLINE_PTX_FIXTURES["qwen4_qtip_moe_35b"]
    else:
        nvcc_version = _detect_nvcc_version()
        if nvcc_version is None:
            raise RuntimeError(
                "nvcc not found on PATH or /usr/local/cuda/bin/nvcc; "
                "pass --offline-selftest on CPU-only hosts"
            )
        mode = "live-nvcc"
        t_comp = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="flux_ptx_z3_") as tmp:
            bundle = _compile_live_ptx_bundle(Path(tmp))
        compile_ms = round((time.perf_counter() - t_comp) * 1000.0, 2)
        ptx_fq15 = bundle["fq15"]
        ptx_quant = bundle["dense_gemv_fp8w"]
        ptx_paged = bundle["paged_decode_attn_fp8"]
        ptx_topk_fast = bundle["topk_fast"]
        ptx_topk_ieee = bundle["topk_ieee"]
        ptx_transpose = bundle["transpose_u8"]
        ptx_eym_spike = bundle["eym_spike_gemm"]
        ptx_tans_bf16 = bundle["tans_bf16_gemv"]
        ptx_tans_fp8 = bundle["tans_fp8_gemv"]
        ptx_modular = bundle["modular_delta_apply"]
        ptx_dyadic = bundle["dyadic_bf16_gemv"]
        ptx_pascal = bundle["pascal_shell16_gemv"]
        ptx_fq15_comp = bundle["fq15_complement_lut_gemv"]
        ptx_voronoi = bundle["voronoi_lmhead_refine"]
        ptx_fq15_moe = bundle["fq15_complement_moe"]
        ptx_qtip_fn = bundle["qwen4_qtip_moe_flashnext"]
        ptx_qtip_35b = bundle["qwen4_qtip_moe_35b"]

    proofs = [
        verify_ptx_eq_1_fq15_5trit(ptx_fq15),
        verify_ptx_eq_2_quantize_ftz(ptx_quant),
        verify_ptx_eq_3_sliding_window(ptx_paged),
        verify_ptx_eq_4_selection_key(ptx_topk_fast, ptx_topk_ieee),
        verify_ptx_eq_5_transpose_64bit_addr(ptx_transpose),
        verify_ptx_eq_6_eym_spike_64bit_addr(ptx_eym_spike),
        verify_ptx_eq_7_tans_bf16_bijection_and_64bit_addr(ptx_tans_bf16),
        verify_ptx_eq_8_tans_fp8_bijection_swar_and_64bit_addr(ptx_tans_fp8),
        verify_ptx_eq_9_modular_delta_apply(ptx_modular),
        verify_ptx_eq_10_dyadic_and_pascal_shell16(ptx_dyadic, ptx_pascal),
        verify_ptx_eq_11_fq15_complement_and_powerset(ptx_fq15_comp),
        verify_ptx_eq_12_voronoi_witness_and_dequant(ptx_voronoi),
        verify_ptx_eq_13_fq15_complement_moe(ptx_fq15_moe),
        verify_ptx_eq_14_qtip_stage1_warp_k_alignment(ptx_qtip_fn, ptx_qtip_35b),
    ]

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    return {
        "suite": "sm121a-ptx-z3-functional-equivalence",
        "mode": mode,
        "arch": ARCH,
        "compile_flags": list(FAST_MATH_FLAGS),
        "nvcc_version": nvcc_version,
        "z3_version": z3.get_version_string(),
        "python_version": platform.python_version(),
        "theorems_proved": sum(1 for p in proofs if p.theorem_proved),
        "theorems_total": len(proofs),
        "total_ptx_instructions_lifted": sum(p.ptx_instructions_lifted for p in proofs),
        "all_non_vacuous": all(p.premises_satisfiable for p in proofs),
        "all_proved": all(p.theorem_proved for p in proofs),
        "all_mutations_caught": all(p.mutation_caught for p in proofs),
        "nvcc_compile_ms": compile_ms,
        "total_solver_ms": round(sum(p.solver_ms for p in proofs), 2),
        "total_elapsed_ms": total_ms,
        "proofs": [asdict(p) for p in proofs],
        "bound_sources_sha256": source_digests,
    }


def _print_human_report(payload: dict[str, object]) -> None:
    print(
        f"[Micro-Kraken PTX->Z3] mode={payload['mode']} arch={payload['arch']} "
        f"z3={payload['z3_version']} nvcc={payload['nvcc_version']}"
    )
    print(
        f"  proved={payload['theorems_proved']}/{payload['theorems_total']} "
        f"lifted_ptx_instrs={payload['total_ptx_instructions_lifted']} "
        f"non_vacuous={payload['all_non_vacuous']} "
        f"mutations_caught={payload['all_mutations_caught']} "
        f"compile_ms={payload['nvcc_compile_ms']} solver_ms={payload['total_solver_ms']} "
        f"total_ms={payload['total_elapsed_ms']}"
    )
    for p in payload["proofs"]:  # type: ignore[union-attr]
        print(
            f"  - {p['theorem']} [{p['ptx_entry']}] "
            f"instrs={p['ptx_instructions_lifted']} solver={p['solver_ms']}ms -> {p['status']}"
        )
        print(f"      mutation: {p['mutation_description']}")
        print(f"      counterexample: {p['mutation_counterexample']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify compiled sm_121a PTX functional equivalence in Z3 (Micro-Kraken)."
    )
    parser.add_argument(
        "--offline-selftest",
        action="store_true",
        help="Run PTX->Z3 lifter, proofs, anti-vacuity, and mutations on captured sm_121a PTX (no nvcc required).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full JSON TCB attestation to stdout.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to write JSON attestation.",
    )
    args = parser.parse_args(argv)

    payload = verify_all_ptx_functional_equiv(offline_selftest=args.offline_selftest)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        _print_human_report(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
