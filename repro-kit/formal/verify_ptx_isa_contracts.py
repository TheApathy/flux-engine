#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ISA/PTX & SASS binary-level + Multi-Target CUDA<->Rust ABI formal verifier for GB10 (`sm_121a`).

Inspired by Kraken / Theorem's compiled-ISA verification methodology: instead of
trusting high-level `.cu` C++ source or preprocessor macros, this verifier:

1. **Offline Multi-Target CUDA<->Rust ABI Parity Gate** (runs on EVERY host,
   including CPU-only CI runners when `nvcc` is absent):
   - Verifies `gemma-4-26b-a4b/nvfp4/moe_shared_expert_fused_batch3.cu` matches
     `common/moe_shared_expert_fused_batch3.cu` (`22`/`17` params + trailing
     `num_tokens` + `shared_out != nullptr` null-safety guard).
   - Verifies EVERY `paged_decode_attn_{fp8,nvfp4,turbo2,turbo3,turbo4,turbo8}`
     definition across `kernels/gb10/**` includes trailing `sliding_window`
     (and all `paged_decode_attn_fp8` definitions share exact 23-parameter ABI).
   - Verifies `crates/atlas-spark-bench/benches/{moe,norm,attention}.rs` launch
     argument counts (and `moe_w4a16_grouped_gemm`'s 128-thread block dim) match
     their target CUDA `__global__` signatures.

2. **Compiled `sm_121a` PTX + Disassembled SASS ISA Binary Contracts** (parallel
   compilation with verbatim production `nvcc` + `ptxas` flags read from each
   target's `KERNEL.toml`, matching `crates/atlas-kernels/build_target.rs` and
   `build.rs`, with unique path-hashed artifacts so colliding stems never clobber):
   - Zero half-rate plain E4M3 `mma.sync` across EVERY entry in upgraded FP8
     Tensor-Core modules, and per-entry positive presence of full-rate
     block-scaled `kind::mxf8f6f4...ue8m0` MMAs in each required target entry.
   - Zero `.local` stack frames and zero register spills across all zero-spill
     critical kernels, plus strict per-entry stack/spill ceilings on explicitly
     bounded-stack kernels.
   - Hardware shared-memory ceiling (`<= 101,376` bytes = 99 KiB on GB10 `sm_121a`)
     across every compiled entry point.
   - Per-entry positive emission of L2 cache-line discard instructions
     (`discard.global.L2` in `sm_121a` PTX AND `CCTL.E.RML2` in disassembled
     `sm_121a` SASS) on every explicitly named L2-discarding entry point
     (never whole-TU false passes).
   - Zero illegal odd 64-bit uniform descriptor registers (`desc[UR<odd>]`)
     across EVERY disassembled `sm_121a` SASS function.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib


ROOT = Path(__file__).resolve().parents[2]
_NVCC_ON_PATH = shutil.which("nvcc")
NVCC = Path(_NVCC_ON_PATH) if _NVCC_ON_PATH else Path("/usr/local/cuda/bin/nvcc")
_PTXAS_ON_PATH = shutil.which("ptxas")
PTXAS = Path(_PTXAS_ON_PATH) if _PTXAS_ON_PATH else (NVCC.parent / "ptxas")
_CUOBJDUMP_ON_PATH = shutil.which("cuobjdump")
CUOBJDUMP = Path(_CUOBJDUMP_ON_PATH) if _CUOBJDUMP_ON_PATH else (NVCC.parent / "cuobjdump")

# GB10 (`sm_121a`) maximum per-block shared memory limit (99 KiB).
MAX_SMEM_BYTES = 101_376
IEEE_MATH_SENTINEL = "--atlas-ieee-math"


@dataclass(frozen=True)
class KernelContract:
    """Compiled `sm_121a` PTX + SASS contract for one CUDA translation unit."""

    rel_path: str
    blockscaled_mma_entries: tuple[str, ...] = ()
    forbid_plain_fp8_mma: bool = False
    require_zero_spills: bool = True
    # Optional per-entry ceilings `(max_stack, max_spill_stores, max_spill_loads)`
    # for TUs where specific entries intentionally use local stack or a known
    # bounded register spill under verbatim production `--use_fast_math -Xptxas -O3`.
    # Every entry NOT listed in this map MUST still have (0, 0, 0).
    entry_spill_ceilings: tuple[tuple[str, int, int, int], ...] = ()
    l2_discard_entries: tuple[str, ...] = ()
    required_ptx_entries: tuple[str, ...] = ()
    # Minimum per-entry `bar.warp.sync` counts (e.g. >= 2 enforcing WAR pre-copy +
    # RAW post-copy warp barriers around SMEM staging loops under sm_121a ITS).
    min_warp_barriers_entries: tuple[tuple[str, int], ...] = ()


CRITICAL_KERNELS: tuple[KernelContract, ...] = (
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_qsa_prefill_attn_fp8.cu",
        blockscaled_mma_entries=(
            "qwen4_qsa_prefill_attn_fp8_qkpv_e4m3_pipe",
            "qwen4_qsa_prefill_attn_fp8_qkpv_e4m3_pipe_2cta",
        ),
        forbid_plain_fp8_mma=True,
        required_ptx_entries=(
            "qwen4_qsa_prefill_attn_fp8_qkpv_e4m3_pipe",
            "qwen4_qsa_prefill_attn_fp8_qkpv_e4m3_pipe_2cta",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/w3a16_gemm.cu",
        blockscaled_mma_entries=("w3a16_gemm_t_m32_n64",),
        forbid_plain_fp8_mma=True,
        required_ptx_entries=("w3a16_gemm_t_m32_n64",),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/sampler_topk_candidates.cu",
        required_ptx_entries=(
            "topk_candidates_bf16",
            "target_rejection_verify_rows_bf16",
            "target_gumbel_verify_rows_bf16",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/dflash2_selector.cu",
        required_ptx_entries=("dflash2_selector_walk_ngram_batched",),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/dcoco_selector.cu",
        required_ptx_entries=(
            "dcoco_proj_fuse_bf16",
            "dcoco_pair_mlp_bf16",
            "dcoco_walk_and_export_q",
        ),
    ),
    KernelContract(rel_path="kernels/gb10/common/dspine_bridge.cu"),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_moe_compact_t_k32_v28.cu",
        l2_discard_entries=(
            "qwen4_shared_w4a8_gemm_k32_v28_2stage",
            "qwen4_shared_w4a8_gemm_k32_v28_discard",
            "qwen4_shared_w4a8_gemm_k32_v28_2stage_gated",
            "qwen4_mxfp8_quant_rows_v16q4_gate",
        ),
        required_ptx_entries=(
            "qwen4_shared_w4a8_gemm_k32_v28_2stage",
            "qwen4_shared_w4a8_gemm_k32_v28_discard",
            "qwen4_moe_compact_t_gemm_gateup_k32_v28_m16_ts4e",
            "qwen4_moe_compact_t_gemm_k32_v28q_m16_ts4e",
            "qwen4_moe_compact_t_gemm_gateup_k32_v30_2cta",
            "qwen4_moe_compact_t_gemm_k32_v30q_2cta",
            "qwen4_moe_compact_t_gemm_gateup_k32_v30_2cta_ts4e",
            "qwen4_moe_compact_t_gemm_k32_v30q_2cta_ts4e",
            "qwen4_moe_compact_t_gemm_gateup_k32_v31_ws",
            "qwen4_moe_compact_t_gemm_k32_v31_ws",
            "qwen4_moe_compact_t_gemm_k32_v31q_ws",
            "qwen4_moe_compact_t_gemm_gateup_k32_v31_ws_ts4e",
            "qwen4_moe_compact_t_gemm_k32_v31_ws_ts4e",
            "qwen4_moe_compact_t_gemm_k32_v31q_ws_ts4e",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_shared_w4a8_2stage.cu",
        blockscaled_mma_entries=("qwen4_shared_w4a8_gateup_k32_v28_2stage",),
        forbid_plain_fp8_mma=True,
        required_ptx_entries=("qwen4_shared_w4a8_gateup_k32_v28_2stage",),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_attn_prep_fused_fp8.cu",
        required_ptx_entries=(
            "qwen4_attn_prep_fused_fp8_kv_only",
            "qwen4_attn_prep_fused_fp8_kv_only_k8",
            "qwen4_attn_prep_fused_fp8_q_only",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_moe_compact_t_plan_k32_v8.cu"
    ),
    KernelContract(rel_path="kernels/gb10/common/quantize_bf16_to_nvfp4.cu"),
    KernelContract(
        rel_path="kernels/gb10/common/paged_decode_attn_fp8.cu",
        required_ptx_entries=("paged_decode_attn_fp8",),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/paged_decode_attn_nvfp4.cu",
        required_ptx_entries=("paged_decode_attn_nvfp4",),
    ),
    KernelContract(rel_path="kernels/gb10/common/paged_decode_attn_kgamma_nvfp4.cu"),
    KernelContract(
        rel_path="kernels/gb10/common/paged_decode_attn_bitfp4_sm120.cu",
        required_ptx_entries=(
            "paged_decode_attn_bitfp4_sm120",
            "paged_decode_attn_bitfp4_razer_sm120",
            "paged_decode_attn_bitfp4_kgamma_sm120",
            "paged_decode_attn_bitfp4_kgamma_razer_sm120",
            "paged_decode_attn_bitfp4_reduce",
            "reshape_and_cache_bitfp4_k_block16",
            "promote_block16_bitfp4_v_transposed",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/prefill_paged_bitfp4_sm120.cu",
        required_ptx_entries=(
            "prefill_paged_bitfp4_sm120",
            "prefill_paged_bitfp4_razer_sm120",
            "prefill_paged_bitfp4_batched_sm120",
            "prefill_paged_bitfp4_batched_razer_sm120",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/paged_decode_attn_turbo2.cu",
        required_ptx_entries=("paged_decode_attn_turbo2",),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/paged_decode_attn_turbo3.cu",
        required_ptx_entries=("paged_decode_attn_turbo3",),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/paged_decode_attn_turbo4.cu",
        required_ptx_entries=("paged_decode_attn_turbo4",),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/paged_decode_attn_turbo8.cu",
        required_ptx_entries=("paged_decode_attn_turbo8",),
    ),
    KernelContract(rel_path="kernels/gb10/common/paged_decode_attn_fp8k_turbo4v.cu"),
    KernelContract(
        rel_path="kernels/gb10/common/qwen4_hyper.cu",
        required_ptx_entries=(
            "qwen4_ple_fuse_verify_rows_ragged",
            "qwen4_hc_inject_group_norm_v2",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_gdn_norm_fp8.cu",
        l2_discard_entries=(
            "qwen4_gdn_norm_fp8_bf16_v2",
            "qwen4_gdn_norm_fp8_bf16_v2_strip",
            "qwen4_gdn_norm_fp8_f16_v2",
            "qwen4_gdn_norm_fp8_f16_v2_strip",
        ),
        required_ptx_entries=(
            "qwen4_gdn_norm_fp8_bf16_v2",
            "qwen4_gdn_norm_fp8_bf16_v2_strip",
            "qwen4_gdn_norm_fp8_f16_v2",
            "qwen4_gdn_norm_fp8_f16_v2_strip",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_hc_combine_gemm.cu",
        l2_discard_entries=(
            "qwen4_hc_inject_upmix_ws_l2h_gatepre",
            "qwen4_hc_inject_upmix_ws_l2h_gatepre_amax",
            "qwen4_hc_combine_moe_upmix_mx_gatepre",
            "qwen4_hc_combine_moe_upmix_mx_gatepre_amax",
            "qwen4_hc_inject_upmix_bm64_w4",
            "qwen4_hc_inject_upmix_bm64_w4_amax",
            "qwen4_hc_inject_upmix_bm64_w4_mxfp8_gate",
            "qwen4_hc_inject_upmix_bm64_w4_mxfp8_gate_amax",
            "qwen4_hc_combine_inject_upmix_bm64_w4_mx_gatepre",
            "qwen4_hc_combine_inject_upmix_bm64_w4_mx_gatepre_amax",
            "qwen4_hc_inject_gemm_ws_l2h_gatepre_w4",
            "qwen4_hc_combine_moe_gemm_gatepre_w4",
            "qwen4_hc_combine_moe_gemm_mx_gatepre_w4",
        ),
        required_ptx_entries=(
            "qwen4_hc_inject_upmix_ws_gatepre",
            "qwen4_hc_inject_upmix_ws_gatepre_amax",
            "qwen4_hc_inject_upmix_ws_l2h_gatepre",
            "qwen4_hc_inject_upmix_ws_l2h_gatepre_amax",
            "qwen4_hc_combine_moe_upmix_mx_gatepre",
            "qwen4_hc_combine_moe_upmix_mx_gatepre_amax",
            "qwen4_hc_inject_upmix_bm64_w4",
            "qwen4_hc_inject_upmix_bm64_w4_amax",
            "qwen4_hc_inject_upmix_bm64_w4_mxfp8_gate",
            "qwen4_hc_inject_upmix_bm64_w4_mxfp8_gate_amax",
            "qwen4_hc_combine_inject_upmix_bm64_w4_mx_gatepre",
            "qwen4_hc_combine_inject_upmix_bm64_w4_mx_gatepre_amax",
            "qwen4_hc_inject_gemm_ws_gatepre_w4",
            "qwen4_hc_inject_gemm_ws_l2h_gatepre_w4",
            "qwen4_hc_combine_moe_gemm_gatepre_w4",
            "qwen4_hc_combine_moe_gemm_mx_gatepre_w4",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_hc_upmix_roof.cu",
        l2_discard_entries=(
            "qwen4_hc_discard_l2_ranges",
            "qwen4_hc_upmix_fp8_act_from_bf16",
        ),
        required_ptx_entries=(
            "qwen4_hc_discard_l2_ranges",
            "qwen4_hc_upmix_roof_t128_r4_mxfp8_gate",
            "qwen4_hc_upmix_roof_t128_r4_mxfp8_gate_amax",
            "qwen4_hc_upmix_fp8_act_from_bf16",
            "qwen4_hc_upmix_roof_t128_stream_mxfp8_gate",
            "qwen4_hc_upmix_roof_t128_stream_mxfp8_gate_amax",
            "qwen4_hc_upmix_roof_t128_r4_stream_mxfp8_gate",
            "qwen4_hc_upmix_roof_t128_r4_stream_mxfp8_gate_amax",
            "qwen4_hc_upmix_roof_t128_w4_stream_mxfp8_gate",
            "qwen4_hc_upmix_roof_t128_w4_stream_mxfp8_gate_amax",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/w4a16_gemm.cu",
        forbid_plain_fp8_mma=True,
        required_ptx_entries=(
            "w4a16_gemm_coalesced_m32",
            "w4a16_gemm_coalesced_m64",
            "w4a16_gemm_coalesced_m128",
            "w4a16_gemm_coalesced_v2_n64_m64",
            "w4a16_gemm_coalesced_v2_n32_sk2_m64",
            "w4a16_gemm_coalesced_v2_n64_m80",
            "w4a16_gemm_coalesced_v2_n32_sk2_m80",
            "w4a16_gemm_coalesced_n8_sk8_m32_dual_silu_div",
            "w4a16_gemm_coalesced_n32_sk4_m16_dual_silu_div",
            "w4a16_gemm_coalesced_n16_sk4_m16_dual_silu_div_v2",
            "w4a16_shared_gateup_silu_t_n16_sk4_m16",
            "w4a16_shared_gateup_silu_t_n16_sk4_m32",
            "w4a16_shared_gateup_silu_t_n16_sk2_m32",
            "w4a16_shared_gateup_silu_t_n16_sk2_m64",
            "w4a16_shared_down_t_n32_m16",
            "w4a16_shared_down_t_n32_m32",
            "w4a16_shared_down_t_n32_m64",
            "w4a16_shared_down_t_n32_m80",
            "w4a16_shared_down_t_n32_m128",
            "qwen4_hc_upmix_coalesced_m80",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_gdn_fi_glue.cu",
        l2_discard_entries=(
            "qwen4_conv1d_l2norm_bf16_prefill_v4_strip",
            "qwen4_conv1d_l2norm_f16_prefill_v4_strip",
        ),
        required_ptx_entries=(
            "qwen4_conv1d_l2norm_f16_prefill_v3_strip",
            "qwen4_conv1d_l2norm_f16_prefill_v4_strip",
            "qwen4_conv1d_l2norm_bf16_prefill_v4_strip",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/autoematic_fp6_gemm.cu",
        required_ptx_entries=(
            "autoematic_fp6_gemm_sm120",
            "autoematic_fp6_gemv_batch",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/dual_plane_nvfp4.cu",
        required_ptx_entries=(
            "repack_bf16_to_dual_plane_nvfp4",
            "repack_fp8_blockscaled_to_dual_plane_nvfp4",
            "dual_plane_nvfp4_verify_gemm_sm120",
            "dual_plane_nvfp4_verify_gemv_batch",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/rms_norm_nvfp4_sm120.cu",
        required_ptx_entries=(
            "rms_norm_nvfp4_sm120",
            "rms_norm_residual_nvfp4_sm120",
            "silu_mul_nvfp4_sm120",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/lm_head_nvfp4_argmax_sm120.cu",
        required_ptx_entries=(
            "lm_head_nvfp4_argmax_partial_sm120",
            "lm_head_argmax_reduce_sm120",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/gdn_correction_replay_sm120.cu",
        required_ptx_entries=(
            "gdn_verify_record_1d_sm120",
            "gdn_commit_replay_1d_sm120",
            "gdn_zero_tail_rows_sm120",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/tensor_fp8_quant_sm120.cu",
        required_ptx_entries=(
            "tensor_fp8_absmax_bf16_sm120",
            "bf16_to_tensor_fp8_sm120",
            "rms_norm_tensor_fp8_sm120",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/exact_spec_accept_sm120.cu",
        required_ptx_entries=(
            "exact_spec_accept_sparse_sm120",
            "exact_spec_prefix_reduce_sm120",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/w4a4_decode_roofline_sm120.cu",
        required_ptx_entries=(
            "w4a4_gemm_m16_sk3_sm120",
            "reduce_w4a4_sk3_bf16_sm120",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/lm_head_int8_block32_argmax_sm120.cu",
        required_ptx_entries=(
            "lm_head_int8_block32_gemm_sm120",
            "lm_head_int8_block32_argmax_stage1_sm120",
            "lm_head_int8_block32_argmax_stage2_sm120",
            "quantize_bf16_to_int8_block32_sm120",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/eym_spike_gemm.cu",
        required_ptx_entries=(
            "eym_spike_vt_proj_bf16",
            "eym_spike_u_add_bf16",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/butterfly_rot_bf16.cu",
        required_ptx_entries=(
            "butterfly_rot_bf16_forward",
            "butterfly_rot_bf16_inverse",
            "stiefel_block_rot_bf16",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/d4_e8_lattice_gemm.cu",
        required_ptx_entries=(
            "d4_lattice_gemm_bf16",
            "d4_nibble_lattice_gemm_bf16",
            "e8_lattice_gemm_bf16",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/bennett_lut_gemv.cu",
        required_ptx_entries=(
            "bennett_lut4_gemv_bf16",
            "bennett_lut3_gemv_bf16",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/subspace_kv_proj.cu",
        required_ptx_entries=(
            "subspace_kv_project_bf16",
            "subspace_kv_oja_update_bf16",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/paged_decode_attn_subspace_turbo.cu",
        required_ptx_entries=(
            "paged_decode_attn_subspace_turbo_128",
            "paged_decode_attn_subspace_turbo_256",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/kronecker_peel_gemm.cu",
        required_ptx_entries=(
            "kronecker_peel_stage1_bf16",
            "kronecker_peel_stage2_add_bf16",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/tq_plus_innerq_apply.cu",
        required_ptx_entries=(
            "tq_plus_innerq_apply_q_ptrs",
            "tq_plus_innerq_apply_k_ptrs",
            "tq_plus_innerq_gl_apply_q_ptrs",
            "tq_plus_innerq_gl_apply_k_ptrs",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/deepseek-v4.1/cb3/native_fp4_moe.cu",
        required_ptx_entries=(
            "dsv41_native_gate_up_gemm",
            "dsv41_native_down_gemm",
            "dsv41_native_gate_up_gemm_m32",
            "dsv41_native_down_gemm_m32",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen4-35b-a3b/nvfp4/qwen4_qtip_moe_ext.cu",
        required_ptx_entries=(
            "qwen4_qtip_stage1_varrate_m8",
            "qwen4_qtip_stage1_varrate_m16",
            "qwen4_qtip_stage2_varrate_m8",
            "qwen4_qtip_stage2_varrate_m16",
            "qwen4_qtip_stage1_tans_b4_m8",
            "qwen4_qtip_stage2_tans_b4_m8",
            "qwen4_qtip_centroid_w13_bf16",
            "qwen4_qtip_centroid_w2_zsum_f32",
            "qwen4_qtip_centroid_w2_add_bf16",
            "qwen4_qtip_stage1_centroid_b6_m8",
            "qwen4_qtip_stage1_bennett_b3_m8",
            "qwen4_qtip_stage2_bennett_b4_m16",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_qtip_moe_ext.cu",
        required_ptx_entries=(
            "qwen4_qtip_stage1_varrate_m8",
            "qwen4_qtip_stage1_varrate_m16",
            "qwen4_qtip_stage2_varrate_m8",
            "qwen4_qtip_stage2_varrate_m16",
            "qwen4_qtip_stage1_tans_b4_m8",
            "qwen4_qtip_stage2_tans_b4_m8",
            "qwen4_qtip_centroid_w13_bf16",
            "qwen4_qtip_centroid_w2_zsum_f32",
            "qwen4_qtip_centroid_w2_add_bf16",
            "qwen4_qtip_stage1_centroid_b6_m8",
            "qwen4_qtip_stage1_bennett_b3_m8",
            "qwen4_qtip_stage2_bennett_b4_m16",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen4-35b-a3b/nvfp4/qwen4_lm_head_1bit.cu",
        required_ptx_entries=(
            "qwen4_lm_head_1bit_tc_top32_m8",
            "qwen4_lm_head_merge_top128_k",
            "qwen4_lm_head_merge_top128_margin_k",
            "qwen4_lm_head_bf16_refine_k",
            "qwen4_lm_head_bf16_refine_masked_k",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_lm_head_1bit.cu",
        required_ptx_entries=(
            "qwen4_lm_head_1bit_tc_top32_m8",
            "qwen4_lm_head_merge_top128_k",
            "qwen4_lm_head_merge_top128_margin_k",
            "qwen4_lm_head_bf16_refine_k",
            "qwen4_lm_head_bf16_refine_masked_k",
        ),
    ),
    # Muse Glimmer 1.5 30B NVFP4 sm_121a kernels
    KernelContract(rel_path="kernels/gb10/muse-glimmer-1.5-30b/nvfp4/logit_softcap.cu"),
    KernelContract(rel_path="kernels/gb10/muse-glimmer-1.5-30b/nvfp4/muse_glimmer_ops.cu"),
    KernelContract(rel_path="kernels/gb10/muse-glimmer-1.5-30b/nvfp4/w4a16_gemm.cu"),
    # DeepSeek-V4.1 QTIP-APEX / DSpark sm_121a decode kernels
    KernelContract(rel_path="kernels/gb10/deepseek-v4.1/cb3/dspark_decode.cu"),
    KernelContract(rel_path="kernels/gb10/deepseek-v4.1/cb3/dsv41_decode.cu"),
    # Newly fixed critical sm_121a kernels (full-repo Kraken verification campaign):
    # - `vision_encoder_qwen.cuh` (unconditional warp-reduce zero-padding)
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-flash-next/nvfp4/vision_encoder.cu",
        required_ptx_entries=("vision_layer_norm", "vision_attention_rope"),
    ),
    # - `attn_res_gate.cu` (non-warp-multiple SMEM OOB fix)
    KernelContract(
        rel_path="kernels/gb10/common/attn_res_gate.cu",
        require_zero_spills=False,
        entry_spill_ceilings=(("atlas_attn_res_read_bf16", 8, 8, 8),),
        required_ptx_entries=(
            "atlas_attn_res_read_bf16",
            "atlas_attn_res_read_f32",
            "atlas_attn_res_message_gate_bf16",
            "atlas_attn_res_message_gate_f32",
        ),
    ),
    # - `moe_shared_expert_fused_batch3.cu` common + Gemma-4 override (22/17 params + shared_out guard)
    KernelContract(
        rel_path="kernels/gb10/common/moe_shared_expert_fused_batch3.cu",
        require_zero_spills=False,
        entry_spill_ceilings=(
            ("moe_expert_gate_up_shared_dedup_r8", 64, 0, 0),
            ("moe_expert_gate_up_shared_dedup_r16", 128, 0, 0),
            ("moe_expert_silu_down_shared_dedup_r8", 64, 0, 0),
            ("moe_expert_silu_down_shared_dedup_r16", 128, 0, 0),
            ("moe_expert_silu_down_shared_dedup_act_r8_o1", 64, 0, 0),
            ("moe_expert_silu_down_shared_dedup_act_r8_o2", 64, 0, 0),
            ("moe_expert_silu_down_shared_dedup_act_r8_o4", 64, 0, 0),
            ("moe_expert_silu_down_shared_dedup_act_r16_o1", 128, 0, 0),
        ),
        required_ptx_entries=(
            "moe_expert_gate_up_shared_batch3",
            "moe_expert_silu_down_shared_batch3",
            "moe_weighted_sum_blend_batch3",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/gemma-4-26b-a4b/nvfp4/moe_shared_expert_fused_batch3.cu",
        required_ptx_entries=(
            "moe_expert_gate_up_shared_batch3",
            "moe_expert_silu_down_shared_batch3",
            "moe_weighted_sum_blend_batch3",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/moe_topk_sigmoid.cu",
        required_ptx_entries=("moe_topk_sigmoid",),
    ),
    # - `dense_gemv_fp8w.cu` (FTZ scale-underflow NaN fix under `--use_fast_math`)
    KernelContract(
        rel_path="kernels/gb10/common/dense_gemv_fp8w.cu",
        required_ptx_entries=("quantize_bf16_to_fp8",),
    ),
    # - `mla_absorbed.cu` (64-bit token indexing fix)
    KernelContract(
        rel_path="kernels/gb10/mistral-small-4/nvfp4/mla_absorbed.cu",
        required_ptx_entries=(
            "mla_q_rope_extract_batched",
            "mla_q_rope_writeback_batched",
            "mla_q_final_assemble_batched",
        ),
    ),
    # - `transpose_u8.cu` (64-bit byte-matrix indexing fix)
    KernelContract(
        rel_path="kernels/gb10/common/transpose_u8.cu",
        required_ptx_entries=("transpose_u8", "transpose_u8_padded"),
    ),
    # - `deepseek_vision.cu` (all-`-Inf` softmax NaN + 64-bit unfold indexing fix, IEEE math)
    KernelContract(
        rel_path="kernels/gb10/deepseek-v4.1/cb3/deepseek_vision.cu",
        required_ptx_entries=(
            "deepseek_vision_softmax",
            "deepseek_vision_swiglu",
            "deepseek_vision_unfold",
        ),
    ),
    # - `glm53_kda.cu` (odd-tail restore + alignment fix, IEEE math)
    KernelContract(
        rel_path="kernels/gb10/glm5.3-flash/iq3/glm53_kda.cu",
        required_ptx_entries=("atlas_glm53_kda_restore_bf16_to_f32",),
    ),
    # Breakthrough 5 zero-spill & full-rate block-scaled MXFP8 MMA contracts:
    KernelContract(
        rel_path="kernels/gb10/common/gated_delta_rule_persistent.cu",
        required_ptx_entries=(
            "gated_delta_rule_prefill_persistent_wy4",
            "gated_delta_rule_prefill_persistent_wy4_batched",
            "gated_delta_rule_prefill_persistent",
            "gated_delta_rule_prefill_persistent_regtile",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/qwen3.8-27b/nvfp4/gated_delta_rule.cu",
        required_ptx_entries=(
            "gated_delta_rule_prefill",
            "gated_delta_rule_prefill_split4",
            "gated_delta_rule_prefill_split4_batched",
            "gated_delta_rule_decode_f32",
        ),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/qwen4_gdn_chunk_tc_fp8.cu",
        blockscaled_mma_entries=("qwen4_gdn_chunk_tc_fp8_e4m3",),
        forbid_plain_fp8_mma=True,
        required_ptx_entries=("qwen4_gdn_chunk_tc_fp8_e4m3",),
    ),
    KernelContract(
        rel_path="kernels/gb10/common/qwen4_qsa_prefill_select.cu",
        forbid_plain_fp8_mma=True,
        required_ptx_entries=(
            "qwen4_qsa_prefill_score_gmax_fp8_bf16_iq8_v2",
        ),
    ),
    # Lossless unquantized GPU tANS-BF16 ("DFloat11-tANS") dequant + fused GEMV kernels:
    KernelContract(
        rel_path="kernels/gb10/common/tans_bf16_gemv.cu",
        require_zero_spills=True,
        required_ptx_entries=(
            "tans_bf16_dequant_bf16",
            "tans_bf16_gemv_bf16",
            "tans_bf16_gemv_fp32out",
            "tans_bf16_gemv_bf16_mtile4",
            "tans_bf16_gemv_dual_bf16",
            "tans_bf16_gemv_silu_input_bf16",
        ),
        min_warp_barriers_entries=(
            ("tans_bf16_gemv_bf16", 4),
            ("tans_bf16_gemv_fp32out", 4),
            ("tans_bf16_gemv_bf16_mtile4", 8),
            ("tans_bf16_gemv_dual_bf16", 16),
            ("tans_bf16_gemv_silu_input_bf16", 8),
        ),
    ),
    # Lossless unquantized GPU tANS-FP8 ("DFloat6-tANS") dequant + fused GEMV kernels:
    KernelContract(
        rel_path="kernels/gb10/common/tans_fp8_gemv.cu",
        require_zero_spills=True,
        required_ptx_entries=(
            "tans_fp8_dequant_fp8",
            "tans_fp8_gemv_bf16",
            "tans_fp8_gemv_fp32out",
        ),
        min_warp_barriers_entries=(
            ("tans_fp8_gemv_bf16", 2),
            ("tans_fp8_gemv_fp32out", 2),
        ),
    ),
    # Wave 3A Book-of-Proof zero-spill kernels:
    # - 40-bit (2.50 bpw) & 24-bit (1.5625 bpw) E2M1-exact PascalShell16 unpack + fused GEMV
    KernelContract(
        rel_path="kernels/gb10/common/pascal_shell16_gemv.cu",
        require_zero_spills=True,
        required_ptx_entries=(
            "pascal_shell16_unpack_e2m1",
            "pascal_shell16_gemv_bf16",
            "pascal_shell16_gemv_fp32out",
            "pascal_shell16_24bit_gemv_bf16",
        ),
    ),
    # - Reversible SWAR modular variant-delta hot-swap kernels (`u4`/`u8`/`bf16`)
    KernelContract(
        rel_path="kernels/gb10/common/modular_delta_apply.cu",
        require_zero_spills=True,
        required_ptx_entries=(
            "modular_delta_apply_u4",
            "modular_delta_apply_u8",
            "modular_delta_apply_bf16",
        ),
    ),
    # - 3-stage Anytime-BF16 Dyadic Series GEMV + exact bit-lossless reconstruction
    KernelContract(
        rel_path="kernels/gb10/common/dyadic_bf16_gemv.cu",
        require_zero_spills=True,
        required_ptx_entries=(
            "dyadic_bf16_stage0_gemv_fp32",
            "dyadic_bf16_stage1_refine_fp32",
            "dyadic_bf16_stage2_exact_fp32",
            "dyadic_bf16_reconstruct_exact",
        ),
        min_warp_barriers_entries=(("dyadic_bf16_stage0_gemv_fp32", 8),),
    ),
    # Wave 4A Book-of-Proof zero-spill kernels:
    # - FQ15 Complement-Quotient Subset-Tree LUT + Inclusion-Exclusion Power-Set LUT GEMV (49,024 B smem)
    KernelContract(
        rel_path="kernels/gb10/common/fq15_complement_lut_gemv.cu",
        require_zero_spills=True,
        required_ptx_entries=(
            "fq15_complement_base3_gemv_bf16",
            "fq15_complement_base3_gemv_fp32out",
            "fq15_powerset_1bit_gemv_bf16",
        ),
    ),
    # - 0-SMEM Voronoi LM-Head witness collector + selective-row exact BF16 decode & fused GEMV
    KernelContract(
        rel_path="kernels/gb10/common/voronoi_lmhead_refine.cu",
        require_zero_spills=True,
        required_ptx_entries=(
            "lmhead_collect_witness_set_fp32",
            "voronoi_bf16_dequant_rows",
            "voronoi_bf16_decode_rows_gemv_fp32",
            "lmhead_compute_hidden_seg_l2_upper_bf16",
            "lmhead_collect_witness_set_segmented_soa_fp32",
        ),
    ),
    # Wave 5D Book-of-Proof zero-spill kernel:
    # - Routed-MoE FQ15 Complement-Quotient Subset-Tree LUT + 4-bit Sign-1b Power-Set LUT (49,024 B static SMEM)
    KernelContract(
        rel_path="kernels/gb10/common/fq15_complement_moe.cu",
        require_zero_spills=True,
        required_ptx_entries=(
            "fq15_complement_moe_gate_up_swiglu_sm121",
            "fq15_complement_moe_down_combine_bf16_sm121",
        ),
    ),
)

PLAIN_FP8_MMA_RE = re.compile(
    r"mma\.sync\.aligned\.(?:kind::f8f6f4\.)?m16n8k32\.row\.col\.f32\.e4m3\.e4m3\.f32\b"
)
BLOCKSCALED_FP8_MMA_RE = re.compile(
    r"mma\.sync\.aligned\.kind::mxf8f6f4\.block_scale\.scale_vec::1X\.m16n8k32\.row\.col\.f32\.e4m3\.e4m3\.f32\.ue8m0\b"
)
DISCARD_L2_PTX_RE = re.compile(
    r"^\s*(?:@!?%p\d+\s+)?discard\.global\.L2\b",
    re.MULTILINE,
)
WARP_BARRIER_PTX_RE = re.compile(r"\bbar\.warp\.sync\b")
CCTL_RML2_SASS_RE = re.compile(r"\bCCTL\.E\.RML2\b")
ODD_DESC_UR_SASS_RE = re.compile(r"\bdesc\[UR\d*[13579]\]")
PTXAS_ENTRY_RE = re.compile(r"Compiling entry function '([^']+)'")
SPILL_LINE_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
SMEM_BYTES_RE = re.compile(r"(\d+)\s+bytes\s+smem")
PTX_ENTRY_HEADER_RE = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_$]+)\s*\(")
SASS_FUNCTION_HEADER_RE = re.compile(r"^\s*Function\s*:\s*([A-Za-z0-9_$]+)\s*$")


@dataclass(frozen=True)
class KernelIsaProof:
    kernel: str
    entries_checked: int
    blockscaled_fp8_mmas: int
    l2_discard_ptx_ops: int
    cctl_rml2_sass_ops: int
    max_stack_bytes: int
    max_spill_stores: int
    max_spill_loads: int
    max_smem_bytes: int
    odd_desc_ur_ops: int
    compile_flags: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class AbiParityReport:
    moe_batch3_checks: int
    paged_decode_definitions_checked: int
    paged_decode_variants_covered: tuple[str, ...]
    bench_launch_checks: int
    status: str


# ── Offline Multi-Target CUDA<->Rust ABI Parity Gate ───────────────────────


def _strip_c_comments(source: str) -> str:
    """Strip C/C++ `//` line comments and `/* ... */` block comments."""
    out: list[str] = []
    i = 0
    n = len(source)
    in_str = False
    quote = ""
    while i < n:
        ch = source[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == quote:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            nl = source.find("\n", i + 2)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            end = source.find("*/", i + 2)
            if end == -1:
                break
            out.append(" ")
            i = end + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _expand_simple_default_macros(source: str) -> str:
    """Expand `#ifndef NAME / #define NAME VALUE / #endif` defaults used in kernel headers."""
    macros: dict[str, str] = {}
    for m in re.finditer(
        r"^\s*#define\s+([A-Z][A-Z0-9_]+)(?:[ \t]+([^\n\\]*))?$",
        source,
        re.MULTILINE,
    ):
        name = m.group(1)
        val = (m.group(2) or "").strip()
        # Keep the first simple default definition (e.g. ATLAS_PREFILL_64_KERNEL_NAME).
        if name not in macros and "(" not in val and "\\" not in val:
            macros[name] = val

    expanded = source
    for key in ("ATLAS_PREFILL_64_KERNEL_NAME", "ATLAS_PREFILL_64_EXTRA_ARGS"):
        if key in macros:
            expanded = re.sub(rf"\b{re.escape(key)}\b", macros[key], expanded)
    return expanded


def _extract_balanced_parens(text: str, open_idx: int) -> str:
    """Extract substring inside matching `(...)` starting at `open_idx`."""
    assert text[open_idx] == "("
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
    raise AssertionError("Unbalanced parentheses while parsing CUDA signature")


def _parse_cuda_global_signatures(path: Path) -> dict[str, list[str]]:
    """Parse all `extern \"C\" __global__ ... void <name>(...)` parameter lists from a `.cu`/`.cuh` file."""
    cleaned = _expand_simple_default_macros(_strip_c_comments(path.read_text(encoding="utf-8", errors="replace")))
    sigs: dict[str, list[str]] = {}
    pattern = re.compile(
        r'extern\s+"C"\s+__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(',
        re.MULTILINE,
    )
    for m in pattern.finditer(cleaned):
        name = m.group(1)
        open_idx = m.end() - 1
        body = _extract_balanced_parens(cleaned, open_idx).strip()
        if not body or body == "void":
            params: list[str] = []
        else:
            params = [p.strip() for p in body.split(",") if p.strip()]
        sigs[name] = params
    return sigs


def _param_ident(param_decl: str) -> str:
    """Extract parameter identifier from a C/CUDA parameter declaration (ignoring default `= ...`)."""
    no_default = param_decl.split("=", 1)[0].strip()
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", no_default)
    return tokens[-1] if tokens else ""


def _parse_rust_bench_launch(bench_path: Path, fn_name: str) -> tuple[int, str]:
    """Extract `(param_count, fn_body)` for the `params: Vec<*mut c_void> = vec![...]` in `fn_name`."""
    cleaned = _strip_c_comments(bench_path.read_text(encoding="utf-8"))
    fn_match = re.search(rf"\bfn\s+{re.escape(fn_name)}\b", cleaned)
    if not fn_match:
        raise AssertionError(f"Benchmark function `{fn_name}` not found in {bench_path}")
    brace_start = cleaned.find("{", fn_match.end())
    if brace_start == -1:
        raise AssertionError(f"Missing body for `{fn_name}` in {bench_path}")
    depth = 0
    fn_end = -1
    for i in range(brace_start, len(cleaned)):
        if cleaned[i] == "{":
            depth += 1
        elif cleaned[i] == "}":
            depth -= 1
            if depth == 0:
                fn_end = i + 1
                break
    if fn_end == -1:
        raise AssertionError(f"Unbalanced braces for `{fn_name}` in {bench_path}")
    body = cleaned[brace_start:fn_end]

    vec_match = re.search(r"params\s*:\s*Vec<\*mut\s+c_void>\s*=\s*vec!\[", body)
    if not vec_match:
        raise AssertionError(f"Could not find `params: Vec<*mut c_void> = vec![...]` in {bench_path}::{fn_name}")
    bracket_start = vec_match.end() - 1
    bdepth = 0
    vec_end = -1
    for i in range(bracket_start, len(body)):
        if body[i] == "[":
            bdepth += 1
        elif body[i] == "]":
            bdepth -= 1
            if bdepth == 0:
                vec_end = i
                break
    if vec_end == -1:
        raise AssertionError(f"Unbalanced brackets in `vec![...]` in {bench_path}::{fn_name}")
    inner = body[bracket_start + 1 : vec_end]
    args = [item.strip() for item in inner.split(",") if item.strip()]
    return len(args), body


def verify_abi_parity() -> AbiParityReport:
    """Offline Multi-Target CUDA<->Rust ABI Parity Gate (CPU-only safe, zero nvcc needed)."""
    # 1. `gemma-4-26b-a4b/nvfp4/moe_shared_expert_fused_batch3.cu` vs `common/...`
    common_b3 = ROOT / "kernels/gb10/common/moe_shared_expert_fused_batch3.cu"
    gemma_b3 = ROOT / "kernels/gb10/gemma-4-26b-a4b/nvfp4/moe_shared_expert_fused_batch3.cu"
    common_sigs = _parse_cuda_global_signatures(common_b3)
    gemma_sigs = _parse_cuda_global_signatures(gemma_b3)

    expected_b3 = (
        ("moe_expert_gate_up_shared_batch3", 22, "num_tokens"),
        ("moe_expert_silu_down_shared_batch3", 17, "num_tokens"),
    )
    moe_checks = 0
    for kname, expected_arity, expected_last in expected_b3:
        for label, sigs in (("common", common_sigs), ("gemma-4-26b-a4b", gemma_sigs)):
            if kname not in sigs:
                raise AssertionError(f"ABI gate: `{kname}` missing from {label} moe_shared_expert_fused_batch3.cu")
            params = sigs[kname]
            if len(params) != expected_arity:
                raise AssertionError(
                    f"ABI gate: {label} `{kname}` has {len(params)} params, expected {expected_arity}"
                )
            last_name = _param_ident(params[-1])
            if last_name != expected_last:
                raise AssertionError(
                    f"ABI gate: {label} `{kname}` trailing param is `{last_name}`, expected `{expected_last}`"
                )
            moe_checks += 1

    # Both files must guard `shared_out != nullptr` before dereferencing shared expert output.
    for label, path in (("common", common_b3), ("gemma-4-26b-a4b", gemma_b3)):
        text = _strip_c_comments(path.read_text(encoding="utf-8"))
        if "shared_out != nullptr" not in text:
            raise AssertionError(
                f"ABI gate: {label} moe_shared_expert_fused_batch3.cu missing `shared_out != nullptr` null guard"
            )
        moe_checks += 1

    # 2. ALL `paged_decode_attn_{fp8,nvfp4,turbo2,turbo3,turbo4,turbo8}` across `kernels/gb10/**`
    target_paged_names = {
        "paged_decode_attn_fp8",
        "paged_decode_attn_nvfp4",
        "paged_decode_attn_turbo2",
        "paged_decode_attn_turbo3",
        "paged_decode_attn_turbo4",
        "paged_decode_attn_turbo8",
    }
    found_variants: set[str] = set()
    paged_defs_checked = 0
    for path in sorted((ROOT / "kernels/gb10").rglob("*")):
        if not path.is_file() or path.suffix not in (".cu", ".cuh"):
            continue
        sigs = _parse_cuda_global_signatures(path)
        for kname, params in sigs.items():
            if kname not in target_paged_names:
                continue
            rel = path.relative_to(ROOT)
            if not params:
                raise AssertionError(f"ABI gate: {rel}:{kname} has empty parameter list")
            last_name = _param_ident(params[-1])
            if last_name != "sliding_window":
                raise AssertionError(
                    f"ABI gate: {rel}:{kname} missing trailing `sliding_window` parameter (last=`{last_name}`)"
                )
            if kname == "paged_decode_attn_fp8" and len(params) != 23:
                raise AssertionError(
                    f"ABI gate: {rel}:{kname} has {len(params)} params, expected 23 (with tree+sliding_window ABI)"
                )
            found_variants.add(kname)
            paged_defs_checked += 1

    missing_variants = sorted(target_paged_names - found_variants)
    if missing_variants:
        raise AssertionError(f"ABI gate: missing paged_decode_attn variants in kernels/gb10: {missing_variants}")
    if paged_defs_checked < 13:
        raise AssertionError(
            f"ABI gate: expected >= 13 paged_decode_attn definitions across kernels/gb10, found {paged_defs_checked}"
        )

    # 3. `crates/atlas-spark-bench/benches/{moe,norm,attention}.rs` vs target CUDA kernels
    bench_contracts = (
        (
            "crates/atlas-spark-bench/benches/norm.rs",
            "bench_rms_norm",
            "kernels/gb10/common/rms_norm.cu",
            "rms_norm",
            5,
        ),
        (
            "crates/atlas-spark-bench/benches/norm.rs",
            "bench_gated_rms_norm",
            "kernels/gb10/common/rms_norm.cu",
            "gated_rms_norm",
            8,
        ),
        (
            "crates/atlas-spark-bench/benches/norm.rs",
            "bench_residual_add_rms_norm",
            "kernels/gb10/common/rms_norm.cu",
            "residual_add_rms_norm",
            7,
        ),
        (
            "crates/atlas-spark-bench/benches/attention.rs",
            "bench_paged_decode",
            "kernels/gb10/common/paged_decode_attn_fp8.cu",
            "paged_decode_attn_fp8",
            23,
        ),
        (
            "crates/atlas-spark-bench/benches/attention.rs",
            "bench_prefill_attn_64",
            "kernels/gb10/common/inferspark_prefill.cu",
            "inferspark_prefill_64",
            13,
        ),
        (
            "crates/atlas-spark-bench/benches/moe.rs",
            "bench_moe_w4a16_grouped",
            "kernels/gb10/common/moe_w4a16_grouped_gemm.cu",
            "moe_w4a16_grouped_gemm",
            9,
        ),
    )
    cuda_sig_cache: dict[str, dict[str, list[str]]] = {}
    bench_checks = 0
    for bench_rel, fn_name, cu_rel, kernel_name, expected_arity in bench_contracts:
        if cu_rel not in cuda_sig_cache:
            cuda_sig_cache[cu_rel] = _parse_cuda_global_signatures(ROOT / cu_rel)
        cu_sigs = cuda_sig_cache[cu_rel]
        if kernel_name not in cu_sigs:
            raise AssertionError(f"ABI gate: CUDA kernel `{kernel_name}` not found in {cu_rel}")
        cuda_arity = len(cu_sigs[kernel_name])
        if cuda_arity != expected_arity:
            raise AssertionError(
                f"ABI gate: CUDA `{cu_rel}:{kernel_name}` has {cuda_arity} params, expected {expected_arity}"
            )
        rust_arity, fn_body = _parse_rust_bench_launch(ROOT / bench_rel, fn_name)
        if rust_arity != cuda_arity:
            raise AssertionError(
                f"ABI gate: `{bench_rel}::{fn_name}` passes {rust_arity} args to `{kernel_name}`, "
                f"which expects {cuda_arity} params in `{cu_rel}`"
            )
        # Also guard Swarm 1 P0-3: `moe_w4a16_grouped_gemm` requires blockDim.x == 128.
        if kernel_name == "moe_w4a16_grouped_gemm":
            if not re.search(r"let\s+block\s*=\s*\(\s*128\s*,\s*1\s*,\s*1\s*\)\s*;", fn_body):
                raise AssertionError(
                    f"ABI gate: `{bench_rel}::{fn_name}` must launch `moe_w4a16_grouped_gemm` with block = (128, 1, 1)"
                )
        bench_checks += 1

    return AbiParityReport(
        moe_batch3_checks=moe_checks,
        paged_decode_definitions_checked=paged_defs_checked,
        paged_decode_variants_covered=tuple(sorted(found_variants)),
        bench_launch_checks=bench_checks,
        status="PROVED (offline CUDA<->Rust ABI parity)",
    )


# ── Production Flag Discovery & Per-Entry PTX/SASS Scoped Parsers ──────────


def _resolve_production_nvcc_flags(src: Path) -> tuple[list[str], list[str], list[str]]:
    """Mirror `crates/atlas-kernels/build_target.rs` + `build.rs` flags verbatim from `KERNEL.toml`.

    Returns `(nvcc_flags, ptxas_extra_flags, include_flags)`.
    """
    toml_path = src.parent / "KERNEL.toml"
    if not toml_path.is_file():
        toml_path = ROOT / "kernels/gb10/common/KERNEL.toml"

    raw_extra: list[str] = []
    if toml_path.is_file():
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        raw_extra = [str(f) for f in data.get("build", {}).get("extra_nvcc_flags", [])]

    ieee = IEEE_MATH_SENTINEL in raw_extra
    filtered = [f for f in raw_extra if f != IEEE_MATH_SENTINEL]

    nvcc_flags = ["-O3"]
    if not ieee:
        nvcc_flags.append("--use_fast_math")
    nvcc_flags.extend(["-Xptxas", "-O3"])
    nvcc_flags.extend(filtered)

    # Extract any explicit `-Xptxas` / `--ptxas-options` flags forwarded to `ptxas`.
    ptxas_extra: list[str] = []
    i = 0
    while i < len(filtered):
        tok = filtered[i]
        if tok == "-Xptxas" and i + 1 < len(filtered):
            ptxas_extra.extend(part for part in filtered[i + 1].split(",") if part)
            i += 2
            continue
        if tok.startswith("--ptxas-options="):
            ptxas_extra.extend(part for part in tok.split("=", 1)[1].split(",") if part)
        i += 1

    common_dir = ROOT / "kernels/gb10/common"
    inc_dirs = [src.parent]
    if src.parent.resolve() != common_dir.resolve():
        inc_dirs.append(common_dir)
    include_flags = [f"-I{d}" for d in inc_dirs]
    return nvcc_flags, ptxas_extra, include_flags


def _split_ptx_entries(ptx_text: str) -> dict[str, str]:
    """Split compiled PTX into `{entry_name: body}` by balancing `{ ... }` per `.visible .entry`."""
    entries: dict[str, str] = {}
    n = len(ptx_text)
    for m in PTX_ENTRY_HEADER_RE.finditer(ptx_text):
        name = m.group(1)
        brace = ptx_text.find("{", m.end())
        if brace == -1:
            continue
        depth = 0
        i = brace
        while i < n:
            ch = ptx_text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    entries[name] = ptx_text[brace : i + 1]
                    break
            i += 1
    return entries


def _split_sass_functions(sass_text: str) -> dict[str, str]:
    """Split `cuobjdump --dump-sass` output into `{function_name: sass_body}`."""
    funcs: dict[str, str] = {}
    cur_name: str | None = None
    cur_lines: list[str] = []
    for line in sass_text.splitlines():
        m = SASS_FUNCTION_HEADER_RE.match(line)
        if m:
            if cur_name is not None:
                funcs[cur_name] = "\n".join(cur_lines)
            cur_name = m.group(1)
            cur_lines = [line]
        elif cur_name is not None:
            cur_lines.append(line)
    if cur_name is not None:
        funcs[cur_name] = "\n".join(cur_lines)
    return funcs


def _parse_ptxas_entry_stats(stderr: str) -> dict[str, tuple[int, int, int, int]]:
    """Parse `ptxas -v` stderr into `{entry_name: (stack, spill_stores, spill_loads, smem_bytes)}`."""
    stats: dict[str, tuple[int, int, int, int]] = {}
    cur_entry: str | None = None
    cur_spill: tuple[int, int, int] | None = None
    cur_smem = 0

    def _flush() -> None:
        nonlocal cur_entry, cur_spill, cur_smem
        if cur_entry is not None and cur_spill is not None:
            stats[cur_entry] = (cur_spill[0], cur_spill[1], cur_spill[2], cur_smem)
        cur_entry = None
        cur_spill = None
        cur_smem = 0

    for line in stderr.splitlines():
        em = PTXAS_ENTRY_RE.search(line)
        if em:
            _flush()
            cur_entry = em.group(1)
            continue
        if cur_entry is None:
            continue
        sm = SPILL_LINE_RE.search(line)
        if sm:
            cur_spill = (int(sm.group(1)), int(sm.group(2)), int(sm.group(3)))
            continue
        mm = SMEM_BYTES_RE.search(line)
        if mm:
            cur_smem = max(cur_smem, int(mm.group(1)))
    _flush()
    return stats


def _verify_single_kernel(contract: KernelContract, tmpdir: Path) -> KernelIsaProof:
    rel = contract.rel_path
    src = ROOT / rel
    if not src.is_file():
        raise AssertionError(f"Kernel source missing: {rel}")

    rel_hash = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12]
    ptx_out = tmpdir / f"{rel_hash}_{src.stem}.ptx"
    cubin_out = tmpdir / f"{rel_hash}_{src.stem}.cubin"

    nvcc_flags, ptxas_extra, include_flags = _resolve_production_nvcc_flags(src)

    # 1. Emit sm_121a PTX using verbatim production flags (`build_target.rs`)
    ptx_cmd = [
        str(NVCC),
        "--ptx",
        "-arch=sm_121a",
        *nvcc_flags,
        *include_flags,
        str(src),
        "-o",
        str(ptx_out),
    ]
    proc_ptx = subprocess.run(ptx_cmd, capture_output=True, text=True, check=False)
    if proc_ptx.returncode != 0:
        raise AssertionError(f"PTX compile failed for {rel}:\n{proc_ptx.stderr}")
    ptx_text = ptx_out.read_text(encoding="utf-8")
    ptx_entries = _split_ptx_entries(ptx_text)
    if not ptx_entries:
        raise AssertionError(f"{rel}: compiled sm_121a PTX contains zero `.visible .entry` functions!")

    # Verify required entrypoints exist
    for entry_name in contract.required_ptx_entries:
        if entry_name not in ptx_entries:
            raise AssertionError(f"{rel}: required entrypoint `{entry_name}` missing from compiled sm_121a PTX!")

    # Scoped per-entry MMA checks (zero whole-TU false passes)
    total_bs_mma = 0
    if contract.forbid_plain_fp8_mma:
        for fn_name, body in ptx_entries.items():
            plain_hits = len(PLAIN_FP8_MMA_RE.findall(body))
            if plain_hits != 0:
                raise AssertionError(
                    f"{rel}:{fn_name}: found {plain_hits} forbidden half-rate plain FP8 MMA instructions in PTX!"
                )
    for fn_name in contract.blockscaled_mma_entries:
        if fn_name not in ptx_entries:
            raise AssertionError(f"{rel}: block-scaled MMA target `{fn_name}` missing from PTX!")
        hits = len(BLOCKSCALED_FP8_MMA_RE.findall(ptx_entries[fn_name]))
        if hits == 0:
            raise AssertionError(
                f"{rel}:{fn_name}: expected >0 block-scaled kind::mxf8f6f4 FP8 MMA instructions in PTX, found 0!"
            )
        total_bs_mma += hits

    # Scoped per-entry PTX L2 discard checks
    total_l2_ptx = 0
    for fn_name in contract.l2_discard_entries:
        if fn_name not in ptx_entries:
            raise AssertionError(f"{rel}: L2-discard target `{fn_name}` missing from PTX!")
        hits = len(DISCARD_L2_PTX_RE.findall(ptx_entries[fn_name]))
        if hits == 0:
            raise AssertionError(
                f"{rel}:{fn_name}: expected >0 discard.global.L2 instructions in PTX, found 0!"
            )
        total_l2_ptx += hits

    # Scoped per-entry PTX warp-barrier checks (WAR + RAW barrier pairs under sm_121a ITS)
    for fn_name, min_barriers in contract.min_warp_barriers_entries:
        if fn_name not in ptx_entries:
            raise AssertionError(f"{rel}: warp-barrier target `{fn_name}` missing from PTX!")
        hits = len(WARP_BARRIER_PTX_RE.findall(ptx_entries[fn_name]))
        if hits < min_barriers:
            raise AssertionError(
                f"{rel}:{fn_name}: expected >={min_barriers} bar.warp.sync instructions in PTX "
                f"(WAR+RAW SMEM staging barriers), found {hits}!"
            )

    # 2. Assemble sm_121a CUBIN via `ptxas -arch=sm_121a -O3 -v` (verbatim `build.rs` pipeline)
    ptxas_cmd = [
        str(PTXAS),
        "-arch=sm_121a",
        "-O3",
        "-v",
        *ptxas_extra,
        str(ptx_out),
        "-o",
        str(cubin_out),
    ]
    proc_cubin = subprocess.run(ptxas_cmd, capture_output=True, text=True, check=False)
    if proc_cubin.returncode != 0:
        raise AssertionError(f"ptxas sm_121a assembly failed for {rel}:\n{proc_cubin.stderr}")

    entry_stats = _parse_ptxas_entry_stats(proc_cubin.stderr)
    if not entry_stats:
        raise AssertionError(f"{rel}: ptxas -v emitted no entry function stats:\n{proc_cubin.stderr}")

    ceilings = {name: (st, sp_st, sp_ld) for name, st, sp_st, sp_ld in contract.entry_spill_ceilings}
    for fn_name, (stack_b, spill_st, spill_ld, smem_b) in entry_stats.items():
        if smem_b > MAX_SMEM_BYTES:
            raise AssertionError(
                f"{rel}:{fn_name}: static SMEM {smem_b} B exceeds sm_121a hardware ceiling {MAX_SMEM_BYTES} B!"
            )
        if contract.require_zero_spills:
            lim_stack, lim_st, lim_ld = 0, 0, 0
        else:
            lim_stack, lim_st, lim_ld = ceilings.get(fn_name, (0, 0, 0))
        if stack_b > lim_stack or spill_st > lim_st or spill_ld > lim_ld:
            raise AssertionError(
                f"{rel}:{fn_name}: sm_121a stack/spill limit exceeded "
                f"(got stack={stack_b}, stores={spill_st}, loads={spill_ld}; "
                f"limit=({lim_stack}, {lim_st}, {lim_ld}))\n{proc_cubin.stderr}"
            )

    max_stack = max(s[0] for s in entry_stats.values())
    max_stores = max(s[1] for s in entry_stats.values())
    max_loads = max(s[2] for s in entry_stats.values())
    max_smem = max(s[3] for s in entry_stats.values())

    # 3. Disassemble sm_121a SASS via `cuobjdump --dump-sass` and scope per function
    proc_sass = subprocess.run(
        [str(CUOBJDUMP), "--dump-sass", str(cubin_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_sass.returncode != 0:
        raise AssertionError(f"cuobjdump --dump-sass failed for {rel}:\n{proc_sass.stderr}")
    sass_funcs = _split_sass_functions(proc_sass.stdout)
    if not sass_funcs:
        raise AssertionError(f"{rel}: cuobjdump --dump-sass emitted zero functions!")

    total_odd_desc = 0
    for fn_name, sass_body in sass_funcs.items():
        odd_hits = ODD_DESC_UR_SASS_RE.findall(sass_body)
        if odd_hits:
            total_odd_desc += len(odd_hits)
            raise AssertionError(
                f"{rel}:{fn_name}: found {len(odd_hits)} illegal odd desc[UR] SASS instructions "
                f"(sm_121a ptxas LDGSTS/desc bug, sample={odd_hits[:4]})!"
            )

    total_l2_sass = 0
    for fn_name in contract.l2_discard_entries:
        if fn_name not in sass_funcs:
            raise AssertionError(f"{rel}: L2-discard target `{fn_name}` missing from disassembled SASS!")
        hits = len(CCTL_RML2_SASS_RE.findall(sass_funcs[fn_name]))
        if hits == 0:
            raise AssertionError(
                f"{rel}:{fn_name}: expected >0 CCTL.E.RML2 instructions in sm_121a SASS, found 0!"
            )
        total_l2_sass += hits

    return KernelIsaProof(
        kernel=rel,
        entries_checked=len(entry_stats),
        blockscaled_fp8_mmas=total_bs_mma,
        l2_discard_ptx_ops=total_l2_ptx,
        cctl_rml2_sass_ops=total_l2_sass,
        max_stack_bytes=max_stack,
        max_spill_stores=max_stores,
        max_spill_loads=max_loads,
        max_smem_bytes=max_smem,
        odd_desc_ur_ops=total_odd_desc,
        compile_flags=tuple(nvcc_flags),
        status=(
            "PROVED (sm_121a PTX+SASS, zero-spill)"
            if contract.require_zero_spills
            else "PROVED (sm_121a PTX+SASS, bounded-stack)"
        ),
    )


def verify_all_ptx_isa(
    *,
    include_bounded_stack: bool = False,
    max_workers: int | None = None,
) -> list[KernelIsaProof]:
    """Verify offline CUDA<->Rust ABI parity and ALL `sm_121a` PTX+SASS contracts in parallel.

    Compiles and enforces every kernel in `CRITICAL_KERNELS` (both strictly
    zero-spill kernels and bounded-stack kernels). When `include_bounded_stack`
    is `False` (the default for legacy callers asserting `max_stack_bytes == 0`
    on every returned proof), returns only the strictly zero-spill proofs after
    still enforcing all bounded-stack, SMEM, odd-`desc[UR]`, and ABI contracts.
    """
    verify_abi_parity()

    if not NVCC.is_file():
        raise RuntimeError(f"nvcc not found at {NVCC}")
    if not PTXAS.is_file():
        raise RuntimeError(f"ptxas not found at {PTXAS}")
    if not CUOBJDUMP.is_file():
        raise RuntimeError(f"cuobjdump not found at {CUOBJDUMP}")

    workers = max_workers or max(1, min(os.cpu_count() or 4, 16))
    with tempfile.TemporaryDirectory(prefix="atlas-ptx-isa-") as tmp:
        tmpdir = Path(tmp)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                (contract, pool.submit(_verify_single_kernel, contract, tmpdir))
                for contract in CRITICAL_KERNELS
            ]
            all_proofs: list[tuple[KernelContract, KernelIsaProof]] = [
                (contract, fut.result()) for contract, fut in futures
            ]

    if include_bounded_stack:
        return [proof for _, proof in all_proofs]
    return [proof for contract, proof in all_proofs if contract.require_zero_spills]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify offline CUDA<->Rust ABI parity and compiled sm_121a PTX/SASS ISA contracts."
    )
    parser.add_argument(
        "--abi-only",
        action="store_true",
        help="Run only the offline Multi-Target CUDA<->Rust ABI Parity Gate (no nvcc required).",
    )
    parser.add_argument(
        "--require-nvcc",
        action="store_true",
        help="Fail instead of reporting skipped PTX/SASS compilation if nvcc is absent.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Parallel nvcc/ptxas worker count (default: min(nproc, 16)).",
    )
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    abi_report = verify_abi_parity()

    if args.abi_only or (not NVCC.is_file() and not args.require_nvcc):
        print(
            json.dumps(
                {
                    "abi_parity": asdict(abi_report),
                    "ptx_sass_skipped": True,
                    "skip_reason": "--abi-only requested" if args.abi_only else f"nvcc absent at {NVCC}",
                    "kernels_verified": 0,
                    "entries_verified": 0,
                    "elapsed_secs": round(time.monotonic() - t0, 2),
                },
                indent=2,
            )
        )
        return 0

    proofs = verify_all_ptx_isa(include_bounded_stack=True, max_workers=args.jobs)
    elapsed = round(time.monotonic() - t0, 2)
    print(
        json.dumps(
            {
                "abi_parity": asdict(abi_report),
                "ptx_sass_skipped": False,
                "kernels_verified": len(proofs),
                "zero_spill_kernels_verified": sum(
                    1
                    for p in proofs
                    if p.max_stack_bytes == 0 and p.max_spill_stores == 0 and p.max_spill_loads == 0
                ),
                "entries_verified": sum(p.entries_checked for p in proofs),
                "max_smem_bytes_observed": max(p.max_smem_bytes for p in proofs),
                "total_odd_desc_ur_ops": sum(p.odd_desc_ur_ops for p in proofs),
                "elapsed_secs": elapsed,
                "proofs": [asdict(p) for p in proofs],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
