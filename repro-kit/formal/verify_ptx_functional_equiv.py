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
    """Compile all 8 unmodified production `.cu` files to `sm_121a` PTX in parallel."""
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
    addr_end = None
    for i in range(addr_start, min(len(instrs), addr_start + 45)):
        ins = instrs[i]
        if ins.label is not None:
            break
        if not tid_reg and ins.opcode == "shr.u32" and ins.operands[2] == "5":
            tid_reg = ins.operands[1]
        if not guard_rt_pred and ins.base_op == "bra" and ins.guard_pred is not None:
            guard_rt_pred = ins.guard_pred
        if ins.opcode == "mul.wide.u32":
            wide_muls.append(i)
            if len(wide_muls) == 2:
                rt_tile_base_reg = ins.operands[0]
            elif len(wide_muls) == 4:
                sm_r0_off_reg = ins.operands[0]
                addr_end = i + 1
                break
    if addr_end is None or len(wide_muls) != 4 or not (tid_reg and guard_rt_pred and rt_tile_base_reg and sm_r0_off_reg):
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

    addr_slice = lifter.slice_ptx_function(fn, addr_start, addr_end, name="tans_bf16_gemv_64bit_addr")
    meta = {
        "guard_dims_pred": guard_dims_pred,
        "guard_rt_pred": guard_rt_pred,
        "tid_reg": tid_reg,
        "a_row_reg": a_row_reg,
        "rt_tile_base_reg": rt_tile_base_reg,
        "sm_r0_off_reg": sm_r0_off_reg,
    }
    return guard_slice, addr_slice, meta


def verify_ptx_eq_7_tans_bf16_bijection_and_64bit_addr(ptx_text: str) -> TheoremProofResult:
    t0 = time.perf_counter()
    dq_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "tans_bf16_dequant_bf16"))
    gv_fn = lifter.parse_ptx_function(lifter.extract_ptx_function_text(ptx_text, "tans_bf16_gemv_bf16"))

    dq_pro, dq_vec_sm, dq_vec_out, dq_join, dq_meta = _extract_tans_dequant_slices(dq_fn)
    gv_guard, gv_addr, gv_meta = _extract_tans_gemv_slices(gv_fn)

    # Confirm actual 64-bit `mul.wide.u32` emissions across all lifted addressing slices:
    #   dq_pro: 2 (tid*4, rt*num_k_tiles), dq_vec_sm: 1 ((r_start+r)*K),
    #   gv_addr: 4 (m*K, rt*num_k_tiles, wid*3840, r_start*K) => 7 total.
    wide_counts = [
        sum(1 for ins in sl.instrs if ins.label is None and ins.opcode == "mul.wide.u32")
        for sl in (dq_pro, dq_vec_sm, gv_addr)
    ]
    if wide_counts != [2, 1, 4]:
        raise AssertionError(
            f"Expected [2, 1, 4] `mul.wide.u32` emissions across tANS-BF16 slices, got {wide_counts}"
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
    res_gv_guard = lifter.PtxSymbolicExecutor(
        gv_guard,
        params={
            gv_pnames[0]: a_base,
            gv_pnames[1]: sm_base,
            gv_pnames[2]: exp_base,
            gv_pnames[3]: toff_base,
            gv_pnames[4]: lut_base,
            gv_pnames[5]: c_base,
            gv_pnames[6]: M,
            gv_pnames[7]: N,
            gv_pnames[8]: K,
        },
        special_regs={"%ctaid.y": gv_ctaid_y},
    ).execute()
    gv_init = dict(res_gv_guard.exit_state.regs)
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

    proofs = [
        verify_ptx_eq_1_fq15_5trit(ptx_fq15),
        verify_ptx_eq_2_quantize_ftz(ptx_quant),
        verify_ptx_eq_3_sliding_window(ptx_paged),
        verify_ptx_eq_4_selection_key(ptx_topk_fast, ptx_topk_ieee),
        verify_ptx_eq_5_transpose_64bit_addr(ptx_transpose),
        verify_ptx_eq_6_eym_spike_64bit_addr(ptx_eym_spike),
        verify_ptx_eq_7_tans_bf16_bijection_and_64bit_addr(ptx_tans_bf16),
        verify_ptx_eq_8_tans_fp8_bijection_swar_and_64bit_addr(ptx_tans_fp8),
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
