#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Convert a Qwen4-35B-A3B FP8/BF16 HuggingFace checkpoint into a standalone native
safetensors QTIP Hadamard-64 checkpoint (`4.0 bpw` / `bits_x2=8` or `5.0 bpw` / `bits_x2=10`).

The emitted directory is a drop-in HuggingFace safetensors checkpoint containing:
  - All non-routed weights copied unchanged (BF16 embeddings, QSA, GDN, mHC, PLE, router,
    shared expert, LM-head, MTP).
  - `qtip.hyb2048_lut`: 1,024-byte EM-fitted 256-entry `float16x2` HYB-2048 codebook.
  - Per-layer `{lp}.mlp.experts.qtip_{w13,w2}_{q,rs}` tensors auto-detected by `flux-engine`
    with zero sidecar environment variables required.

Supports optional Block-16 LDLQ Hessian error diffusion (`--calib-dir` captured via
`ATLAS_DUMP_MOE_CALIB_DIR`, default `--damp 0.50`).
"""

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROUTED_EXPERT_RE = re.compile(r"^model\.(?:language_model\.)?layers\.\d+\.mlp\.experts\.\d+\.")

CUDA_ENCODER_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <float.h>

__device__ __forceinline__ uint32_t qtip_hash16(uint32_t s) {
    uint32_t h = (s & 0xFFFFu) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0xC2B2AE35u;
    return h;
}

__device__ __forceinline__ float2 qtip_decode_f2_fast(
    uint32_t win, const float2* __restrict__ sLUT_f2
) {
    uint32_t h = qtip_hash16(win);
    float2 v = sLUT_f2[(h >> 23) & 0xFFu];
    uint32_t vx = __float_as_uint(v.x);
    uint32_t vy = __float_as_uint(v.y);
    uint32_t swp = (h & 0x00400000u);
    uint32_t lo_u = swp ? vy : vx;
    uint32_t hi_u = swp ? vx : vy;
    lo_u ^= ((h & 0x00008000u) << 16);
    hi_u ^= (h & 0x80000000u);
    return make_float2(__uint_as_float(lo_u), __uint_as_float(hi_u));
}

template <int K_PER_WARP>
__global__ void __launch_bounds__(256, 4) qtip_b8_beam_kernel(
    const float* __restrict__ tiles_in,
    const float2* __restrict__ d_lut_f2,
    const float* __restrict__ col_weights_group,
    int tiles_per_group,
    uint8_t* __restrict__ bytes_out,
    float* __restrict__ tiles_dec_out,
    int num_tiles
) {
    constexpr int BEAM = 8 * K_PER_WARP;
    int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float2 sLUT[256];
    __shared__ float sX[256];
    __shared__ float sColW[16];
    __shared__ uint8_t sBeamState[2][BEAM];
    __shared__ float sBeamCost[2][BEAM];
    __shared__ uint8_t sHistState[128][BEAM];
    __shared__ uint8_t sHistPrev[128][BEAM];

    sLUT[tid] = d_lut_f2[tid];
    sX[tid] = tiles_in[(size_t)tile_idx * 256 + tid];
    if (tid < 16) {
        sColW[tid] = (col_weights_group != nullptr)
            ? col_weights_group[(size_t)(tile_idx / tiles_per_group) * 16 + tid]
            : 1.0f;
    }
    __syncthreads();

    auto warp_select_k = [&](int t, int dst_buf, float my_cost, uint8_t my_prev) {
        float c_local = my_cost;
        #pragma unroll
        for (int r = 0; r < K_PER_WARP; ++r) {
            float v = c_local;
            int idx = tid;
            uint32_t pv = my_prev;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int oi = __shfl_xor_sync(0xffffffffu, idx, off);
                uint32_t op = __shfl_xor_sync(0xffffffffu, pv, off);
                if (ov < v) { v = ov; idx = oi; pv = op; }
            }
            if (lane == 0) {
                int slot = wid * K_PER_WARP + r;
                sBeamState[dst_buf][slot] = (uint8_t)idx;
                sBeamCost[dst_buf][slot] = v;
                sHistState[t][slot] = (uint8_t)idx;
                sHistPrev[t][slot] = (uint8_t)pv;
            }
            if (tid == idx) c_local = FLT_MAX;
        }
        __syncthreads();
    };

    {
        float2 v0 = qtip_decode_f2_fast((uint32_t)tid << 8, sLUT);
        float d0 = v0.x - sX[0], d1 = v0.y - sX[1];
        warp_select_k(0, 0, sColW[0] * d0 * d0 + sColW[1] * d1 * d1, 0);
    }

    uint32_t hi_b = (uint32_t)tid << 8;
    for (int t = 1; t < 128; ++t) {
        int src_buf = (t - 1) & 1;
        int dst_buf = t & 1;
        float tx0 = sX[2 * t], tx1 = sX[2 * t + 1];
        int j2 = (t & 7) << 1;
        float w0 = sColW[j2], w1 = sColW[j2 + 1];
        float c_ref = sBeamCost[src_buf][0];
        float best_c = FLT_MAX;
        int best_k = 0;
        #pragma unroll
        for (int k = 0; k < BEAM; ++k) {
            uint32_t s = sBeamState[src_buf][k];
            float pc = sBeamCost[src_buf][k] - c_ref;
            float2 v = qtip_decode_f2_fast(hi_b | s, sLUT);
            float d0 = v.x - tx0, d1 = v.y - tx1;
            float c = pc + w0 * d0 * d0 + w1 * d1 * d1;
            if (c < best_c) { best_c = c; best_k = k; }
        }
        warp_select_k(t, dst_buf, best_c, (uint8_t)best_k);
    }

    if (tid == 0) {
        int final_buf = 127 & 1;
        int best_k = 0;
        float best_c = sBeamCost[final_buf][0];
        for (int k = 1; k < BEAM; ++k) {
            if (sBeamCost[final_buf][k] < best_c) { best_c = sBeamCost[final_buf][k]; best_k = k; }
        }
        uint8_t* out = bytes_out + (size_t)tile_idx * 128;
        int k = best_k;
        for (int t = 127; t >= 0; --t) {
            out[t] = sHistState[t][k];
            k = sHistPrev[t][k];
        }
    }

    if (tiles_dec_out != nullptr) {
        __syncthreads();
        if (tid < 128) {
            const uint8_t* out = bytes_out + (size_t)tile_idx * 128;
            uint32_t prev = (tid > 0) ? (uint32_t)out[tid - 1] : 0u;
            uint32_t cur  = (uint32_t)out[tid];
            float2 v = qtip_decode_f2_fast((cur << 8) | prev, sLUT);
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid]     = v.x;
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid + 1] = v.y;
        }
    }
}

template <int K_PER_WARP>
__global__ void __launch_bounds__(256, 2) qtip_b10_beam_kernel(
    const float* __restrict__ tiles_in,
    const float2* __restrict__ d_lut_f2,
    const float* __restrict__ col_weights_group,
    int tiles_per_group,
    uint8_t* __restrict__ bytes_out,
    float* __restrict__ tiles_dec_out,
    int num_tiles
) {
    constexpr int BEAM = 8 * K_PER_WARP;
    int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ns = tid >> 2;
    int sub = tid & 3;

    __shared__ float2 sLUT[256];
    __shared__ float sX[256];
    __shared__ float sColW[16];
    __shared__ uint8_t sBeamState[2][BEAM];
    __shared__ float sBeamCost[2][BEAM];
    __shared__ uint16_t sHistSym[128][BEAM];
    __shared__ uint8_t sHistPrev[128][BEAM];

    sLUT[tid] = d_lut_f2[tid];
    sX[tid] = tiles_in[(size_t)tile_idx * 256 + tid];
    if (tid < 16) {
        sColW[tid] = (col_weights_group != nullptr)
            ? col_weights_group[(size_t)(tile_idx / tiles_per_group) * 16 + tid]
            : 1.0f;
    }
    __syncthreads();

    auto commit_step = [&](int t, int dst_buf, float best_c, uint32_t best_sym, uint32_t best_k) {
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            float oc = __shfl_xor_sync(0xffffffffu, best_c, off);
            uint32_t os = __shfl_xor_sync(0xffffffffu, best_sym, off);
            uint32_t ok = __shfl_xor_sync(0xffffffffu, best_k, off);
            if (oc < best_c) { best_c = oc; best_sym = os; best_k = ok; }
        }
        if constexpr (K_PER_WARP == 8) {
            if (sub == 0) {
                sBeamState[dst_buf][ns] = (uint8_t)ns;
                sBeamCost[dst_buf][ns] = best_c;
                sHistSym[t][ns] = (uint16_t)best_sym;
                sHistPrev[t][ns] = (uint8_t)best_k;
            }
        } else {
            float c_local = (sub == 0) ? best_c : FLT_MAX;
            uint32_t s_local = best_sym;
            uint32_t k_local = best_k;
            int ns_local = ns;
            #pragma unroll
            for (int r = 0; r < K_PER_WARP; ++r) {
                float v = c_local;
                int st = ns_local;
                uint32_t sym = s_local;
                uint32_t pk = k_local;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, v, off);
                    int ost = __shfl_xor_sync(0xffffffffu, st, off);
                    uint32_t osym = __shfl_xor_sync(0xffffffffu, sym, off);
                    uint32_t opk = __shfl_xor_sync(0xffffffffu, pk, off);
                    if (ov < v) { v = ov; st = ost; sym = osym; pk = opk; }
                }
                if (lane == 0) {
                    int slot = wid * K_PER_WARP + r;
                    sBeamState[dst_buf][slot] = (uint8_t)st;
                    sBeamCost[dst_buf][slot] = v;
                    sHistSym[t][slot] = (uint16_t)sym;
                    sHistPrev[t][slot] = (uint8_t)pk;
                }
                if (sub == 0 && ns == st) c_local = FLT_MAX;
            }
        }
        __syncthreads();
    };

    uint32_t base_sym = ((uint32_t)ns << 4) | ((uint32_t)sub << 2);
    {
        float best_c = FLT_MAX;
        uint32_t best_sym = base_sym;
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            uint32_t sym = base_sym + j;
            float2 v0 = qtip_decode_f2_fast(sym << 6, sLUT);
            float d0 = v0.x - sX[0], d1 = v0.y - sX[1];
            float c = sColW[0] * d0 * d0 + sColW[1] * d1 * d1;
            if (c < best_c) { best_c = c; best_sym = sym; }
        }
        commit_step(0, 0, best_c, best_sym, 0u);
    }

    for (int t = 1; t < 128; ++t) {
        int src_buf = (t - 1) & 1;
        int dst_buf = t & 1;
        float tx0 = sX[2 * t], tx1 = sX[2 * t + 1];
        int j2 = (t & 7) << 1;
        float w0 = sColW[j2], w1 = sColW[j2 + 1];
        float c_ref = sBeamCost[src_buf][0];
        float best_c = FLT_MAX;
        uint32_t best_sym = base_sym;
        uint32_t best_k = 0u;
        for (int k = 0; k < BEAM; ++k) {
            uint32_t prev6 = sBeamState[src_buf][k];
            float pc = sBeamCost[src_buf][k] - c_ref;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                uint32_t sym = base_sym + j;
                float2 v = qtip_decode_f2_fast((sym << 6) | prev6, sLUT);
                float d0 = v.x - tx0, d1 = v.y - tx1;
                float c = pc + w0 * d0 * d0 + w1 * d1 * d1;
                if (c < best_c) { best_c = c; best_sym = sym; best_k = (uint32_t)k; }
            }
        }
        commit_step(t, dst_buf, best_c, best_sym, best_k);
    }

    if (tid == 0) {
        int final_buf = 127 & 1;
        int best_k = 0;
        float best_c = sBeamCost[final_buf][0];
        for (int k = 1; k < BEAM; ++k) {
            if (sBeamCost[final_buf][k] < best_c) { best_c = sBeamCost[final_buf][k]; best_k = k; }
        }
        uint16_t syms[128];
        int k = best_k;
        for (int t = 127; t >= 0; --t) {
            syms[t] = sHistSym[t][k];
            k = sHistPrev[t][k];
        }
        uint8_t* out = bytes_out + (size_t)tile_idx * 160;
        for (int g = 0; g < 32; ++g) {
            uint32_t s0 = syms[4 * g + 0];
            uint32_t s1 = syms[4 * g + 1];
            uint32_t s2 = syms[4 * g + 2];
            uint32_t s3 = syms[4 * g + 3];
            out[5 * g + 0] = (uint8_t)(s0 & 0xFFu);
            out[5 * g + 1] = (uint8_t)((s0 >> 8) | ((s1 & 0x3Fu) << 2));
            out[5 * g + 2] = (uint8_t)((s1 >> 6) | ((s2 & 0x0Fu) << 4));
            out[5 * g + 3] = (uint8_t)((s2 >> 4) | ((s3 & 0x03u) << 6));
            out[5 * g + 4] = (uint8_t)(s3 >> 2);
        }
    }

    if (tiles_dec_out != nullptr) {
        __syncthreads();
        if (tid < 128) {
            const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
                bytes_out + (size_t)tile_idx * 160
            );
            int start_bit = (tid + 1) * 10 - 16;
            int widx = start_bit >> 5;
            int bsh = start_bit & 31;
            uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
            uint32_t w1 = (widx + 1 < 40) ? tile_u32[widx + 1] : 0u;
            uint32_t win = __funnelshift_r(w0, w1, bsh) & 0xFFFFu;
            float2 v = qtip_decode_f2_fast(win, sLUT);
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid]     = v.x;
            tiles_dec_out[(size_t)tile_idx * 256 + 2 * tid + 1] = v.y;
        }
    }
}

extern "C" int encode_qtip_weighted(
    int bits_x2,
    const float* d_tiles_in,
    const float2* d_lut_f2,
    const float* d_col_weights_group,
    int tiles_per_group,
    uint8_t* d_bytes_out,
    float* d_tiles_dec_out,
    int num_tiles,
    int beam,
    cudaStream_t stream
) {
    if (num_tiles <= 0) return 0;
    if (bits_x2 == 8) {
        switch (beam) {
            case 8:  qtip_b8_beam_kernel<1><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
            case 16: qtip_b8_beam_kernel<2><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
            case 24: qtip_b8_beam_kernel<3><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
            case 32: qtip_b8_beam_kernel<4><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
            default: return -1;
        }
        return (int)cudaGetLastError();
    }
    if (bits_x2 == 10) {
        switch (beam) {
            case 8:  qtip_b10_beam_kernel<1><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
            case 16: qtip_b10_beam_kernel<2><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
            case 32: qtip_b10_beam_kernel<4><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
            case 64: qtip_b10_beam_kernel<8><<<num_tiles, 256, 0, stream>>>(d_tiles_in, d_lut_f2, d_col_weights_group, tiles_per_group, d_bytes_out, d_tiles_dec_out, num_tiles); break;
            default: return -1;
        }
        return (int)cudaGetLastError();
    }
    return -2;
}
"""


def compile_encoder(arch: str) -> ctypes.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    key = hashlib.sha256((CUDA_ENCODER_SRC + arch).encode()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "flux_qtip_encoder_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libqtip_enc_{arch}_{key}.so"
    if not so_path.exists():
        cu_path = cache_dir / f"qtip_enc_{key}.cu"
        cu_path.write_text(CUDA_ENCODER_SRC)
        cmd = [nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC", f"-arch={arch}", "-o", str(so_path), str(cu_path)]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.encode_qtip_weighted.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.encode_qtip_weighted.restype = ctypes.c_int
    return lib


def build_hadamard64() -> torch.Tensor:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return torch.from_numpy((h / 8.0).astype(np.float32)).cuda().contiguous()


def cholesky_block16_ldl(h_f64: torch.Tensor):
    l_mat = torch.linalg.cholesky(h_f64)
    k = l_mat.shape[-1]
    m_mat = torch.zeros_like(l_mat)
    d_vec = torch.empty(l_mat.shape[:-1], dtype=torch.float64, device=l_mat.device)
    for cb in range(k // 16):
        c0, c1 = cb * 16, (cb + 1) * 16
        l_cc = l_mat[..., c0:c1, c0:c1]
        d_vec[..., c0:c1] = torch.sum(l_cc * l_cc, dim=-1)
        if c1 < k:
            l_gt = l_mat[..., c1:, c0:c1]
            m_blk = torch.linalg.solve_triangular(
                l_cc.transpose(-1, -2), l_gt.transpose(-1, -2), upper=True
            ).transpose(-1, -2)
            m_mat[..., c1:, c0:c1] = m_blk
    return m_mat.to(torch.float32).contiguous(), d_vec.to(torch.float32).contiguous()


def fit_hyb2048_lut(lib, bits_x2: int, tiles: torch.Tensor, iters: int = 12, beam: int = 16) -> torch.Tensor:
    m_tiles = tiles.shape[0]
    tile_bytes = 128 if bits_x2 == 8 else 160
    s_all = np.arange(65536, dtype=np.uint32)
    h_all = (s_all * np.uint32(0x9E3779B1)) + np.uint32(0x85EBCA6B)
    h_all ^= h_all >> np.uint32(16)
    h_all = h_all * np.uint32(0xC2B2AE35)
    lut_idx_t = torch.from_numpy(((h_all >> 23) & 0xFF).astype(np.int64)).cuda()
    swp_t = torch.from_numpy((h_all & 0x00400000) != 0).cuda()
    sgn_lo_t = torch.from_numpy(np.where((h_all & 0x00008000) != 0, -1.0, 1.0).astype(np.float32)).cuda()
    sgn_hi_t = torch.from_numpy(np.where((h_all & 0x80000000) != 0, -1.0, 1.0).astype(np.float32)).cuda()

    rng = np.random.default_rng(2026)
    g = np.abs(rng.standard_normal((256, 2), dtype=np.float32))
    g.sort(axis=1)
    lut_f2 = torch.from_numpy(g * 1.15).cuda().contiguous()
    out_b = torch.empty((m_tiles, tile_bytes), device="cuda", dtype=torch.uint8)
    dec = torch.empty((m_tiles, 256), device="cuda", dtype=torch.float32)

    best_sqnr, best_lut = -1.0, lut_f2.clone()
    for it in range(iters):
        lut_rt = lut_f2.to(torch.float16).to(torch.float32).contiguous()
        rc = lib.encode_qtip_weighted(
            bits_x2, tiles.data_ptr(), lut_rt.data_ptr(), 0, m_tiles,
            out_b.data_ptr(), dec.data_ptr(), m_tiles, beam, 0,
        )
        assert rc == 0, f"EM LUT fit encode failed rc={rc}"
        torch.cuda.synchronize()
        mse = (tiles - dec).pow(2).mean().item()
        sqnr = 10.0 * np.log10(tiles.pow(2).mean().item() / max(mse, 1e-30))
        if sqnr > best_sqnr:
            best_sqnr, best_lut = sqnr, lut_rt.clone()
        if bits_x2 == 8:
            b = out_b.to(torch.int32)
            prev = torch.zeros_like(b)
            prev[:, 1:] = b[:, :-1]
            wins = ((b << 8) | prev).reshape(-1)
        else:
            b = out_b.view(m_tiles, 32, 5).to(torch.int32)
            s0 = b[..., 0] | ((b[..., 1] & 0x03) << 8)
            s1 = (b[..., 1] >> 2) | ((b[..., 2] & 0x0F) << 6)
            s2 = (b[..., 2] >> 4) | ((b[..., 3] & 0x3F) << 4)
            s3 = (b[..., 3] >> 6) | (b[..., 4] << 2)
            syms = torch.stack([s0, s1, s2, s3], dim=-1).view(m_tiles, 128)
            prev6 = torch.zeros_like(syms)
            prev6[:, 1:] = syms[:, :-1] >> 4
            wins = ((syms << 6) | prev6).reshape(-1)
        li, sw, sl, sh = lut_idx_t[wins], swp_t[wins], sgn_lo_t[wins], sgn_hi_t[wins]
        t2 = tiles.view(-1, 2)
        x_obs = torch.where(sw, t2[:, 1] * sh, t2[:, 0] * sl)
        y_obs = torch.where(sw, t2[:, 0] * sl, t2[:, 1] * sh)
        sx = torch.zeros(256, device="cuda", dtype=torch.float64)
        sy = torch.zeros(256, device="cuda", dtype=torch.float64)
        cnt = torch.zeros(256, device="cuda", dtype=torch.float64)
        sx.index_add_(0, li, x_obs.to(torch.float64))
        sy.index_add_(0, li, y_obs.to(torch.float64))
        cnt.index_add_(0, li, torch.ones_like(x_obs, dtype=torch.float64))
        mask = cnt > 0
        lut_f2 = torch.stack([
            torch.where(mask, (sx / cnt.clamp_min(1.0)).to(torch.float32), lut_f2[:, 0]),
            torch.where(mask, (sy / cnt.clamp_min(1.0)).to(torch.float32), lut_f2[:, 1]),
        ], dim=-1).contiguous()
    print(f"Fitted HYB-2048 LUT (bits_x2={bits_x2}): {best_sqnr:.3f} dB over {m_tiles:,} tiles", flush=True)
    return best_lut


def main():
    ap = argparse.ArgumentParser(description="Quantize Qwen4-35B-A3B routed MoE to native safetensors QTIP.")
    ap.add_argument("--src", type=Path, required=True, help="Source Qwen4-35B-A3B FP8/BF16 HF directory")
    ap.add_argument("--out", type=Path, required=True, help="Output standalone native QTIP HF directory")
    ap.add_argument("--bits", type=float, choices=[4.0, 5.0], default=4.0, help="Target bits/weight (4.0 or 5.0)")
    ap.add_argument("--beam", type=int, default=16, help="Viterbi beam width (b=8: 8/16/24/32; b=10: 8/16/32/64)")
    ap.add_argument("--calib-dir", type=Path, default=None, help="Optional ATLAS_DUMP_MOE_CALIB_DIR for Block-16 LDLQ")
    ap.add_argument("--damp", type=float, default=0.50, help="LDLQ Hessian diagonal damping fraction (default: 0.50)")
    ap.add_argument("--lut", type=Path, default=None, help="Optional pre-fitted 1024-byte HYB-2048 LUT file")
    ap.add_argument("--arch", type=str, default="sm_121a", help="CUDA nvcc target arch (default: sm_121a)")
    ap.add_argument("--in-place-qtip", action="store_true", help="Reuse existing non-routed shard 1 in --out and only rewrite QTIP shards + config.json")
    ap.add_argument("--max-layers", type=int, default=0, help="Optional layer cap for quick verification (0 = all layers)")
    args = ap.parse_args()

    bits_x2 = int(round(args.bits * 2))
    tile_bytes = 128 if bits_x2 == 8 else 160
    t0 = time.perf_counter()

    lib = compile_encoder(args.arch)
    h64 = build_hadamard64()

    cfg = json.loads((args.src / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg["num_hidden_layers"])
    num_experts = int(text_cfg["num_experts"])
    hidden = int(text_cfg["hidden_size"])
    inter = int(text_cfg["moe_intermediate_size"])
    top_k = int(text_cfg.get("num_experts_per_tok", 8))

    src_wm = json.loads((args.src / "model.safetensors.index.json").read_text())["weight_map"]
    layer_prefix = (
        "model.language_model.layers"
        if "model.language_model.layers.0.mlp.experts.0.gate_proj.weight" in src_wm
        else "model.layers"
    )

    shard_cache = {}
    def get_shard(shard_name):
        if shard_name not in shard_cache:
            if len(shard_cache) >= 8:
                shard_cache.clear()
            shard_cache[shard_name] = safe_open(str(args.src / shard_name), framework="pt", device="cuda")
        return shard_cache[shard_name]

    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device="cuda",
    )

    def load_dequant_gpu(prefix: str) -> torch.Tensor:
        w_key = prefix + ".weight"
        s_inv_key = prefix + ".weight_scale_inv"
        s_nv_key = prefix + ".weight_scale"
        s2_nv_key = prefix + ".weight_scale_2"
        raw_w = get_shard(src_wm[w_key]).get_tensor(w_key)
        if raw_w.dtype == torch.uint8 and s_nv_key in src_wm:
            # ModelOpt NVFP4: [N, K/2] uint8 packed E2M1 + [N, K/16] FP8 scale + scalar scale2
            lo = e2m1_lut[(raw_w & 0x0F).to(torch.int64)]
            hi = e2m1_lut[((raw_w >> 4) & 0x0F).to(torch.int64)]
            w = torch.stack([lo, hi], dim=-1).reshape(raw_w.shape[0], raw_w.shape[1] * 2)
            sc = get_shard(src_wm[s_nv_key]).get_tensor(s_nv_key).to(torch.float32)
            w = w * sc.repeat_interleave(16, dim=1)
            if s2_nv_key in src_wm:
                s2 = get_shard(src_wm[s2_nv_key]).get_tensor(s2_nv_key).to(torch.float32)
                w = w * s2
            return w
        w = raw_w.to(torch.float32)
        if s_inv_key in src_wm:
            s = get_shard(src_wm[s_inv_key]).get_tensor(s_inv_key).to(torch.float32)
            if s.ndim == 2:
                bh, bw = w.shape[0] // s.shape[0], w.shape[1] // s.shape[1]
                w = w * s.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)
            elif s.ndim == 1:
                w = w * s[:, None]
            else:
                w = w * s
        return w

    # Prepare LUT
    if args.lut is not None:
        lut_bytes = args.lut.read_bytes()
        assert len(lut_bytes) == 1024
        lut_u32 = np.frombuffer(lut_bytes, dtype=np.uint32).copy()
        lo = (lut_u32 & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
        hi = (lut_u32 >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
        d_lut_f2 = torch.from_numpy(np.stack([lo, hi], axis=-1).astype(np.float32)).cuda().contiguous()
    else:
        sample_tiles = []
        for l_idx in [0, num_layers // 3, (2 * num_layers) // 3, num_layers - 1]:
            for e in [0, num_experts // 4, num_experts // 2, (3 * num_experts) // 4]:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    w = load_dequant_gpu(f"{layer_prefix}.{l_idx}.mlp.experts.{e}.{proj}")
                    n_r, k_c = w.shape
                    wh = (w.view(n_r, k_c // 64, 64) @ h64.T).view(n_r, k_c)
                    wn = wh / wh.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                    sample_tiles.append(wn.view(n_r // 16, 16, k_c // 16, 16).permute(0, 2, 1, 3).reshape(-1, 256)[::4])
        d_lut_f2 = fit_hyb2048_lut(lib, bits_x2, torch.cat(sample_tiles, dim=0).contiguous(), beam=min(args.beam, 16))
        lut_bytes = d_lut_f2.cpu().numpy().astype(np.float16).tobytes()

    if args.max_layers > 0:
        num_layers = min(num_layers, args.max_layers)

    layers_per_shard = 8
    n_qtip_shards = (num_layers + layers_per_shard - 1) // layers_per_shard
    total_shards = 1 + n_qtip_shards
    new_wm, total_size = {}, 0
    s1_name = f"model-00001-of-{total_shards:05d}.safetensors"

    if args.in_place_qtip and (args.out / s1_name).exists() and (args.out / "model.safetensors.index.json").exists():
        old_idx = json.loads((args.out / "model.safetensors.index.json").read_text())
        with safe_open(str(args.out / s1_name), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                new_wm[k] = s1_name
                total_size += t.numel() * t.element_size()
        print(f"Reusing existing non-routed shard {s1_name} ({len(new_wm)} tensors)", flush=True)
    else:
        if args.out.exists():
            shutil.rmtree(args.out)
        args.out.mkdir(parents=True, exist_ok=True)
        for item in args.src.iterdir():
            if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
                continue
            dst = args.out / item.name
            if item.is_dir():
                shutil.copytree(item, dst)
            else:
                shutil.copy2(item, dst)

        # Shard 1: non-routed weights + qtip.hyb2048_lut
        shard_to_keys = {}
        for k, sname in src_wm.items():
            if not ROUTED_EXPERT_RE.match(k):
                shard_to_keys.setdefault(sname, []).append(k)
        non_routed = {"qtip.hyb2048_lut": torch.from_numpy(np.frombuffer(lut_bytes, dtype=np.uint8).copy())}
        for sname, keys in sorted(shard_to_keys.items()):
            with safe_open(str(args.src / sname), framework="pt", device="cpu") as sf:
                for k in keys:
                    non_routed[k] = sf.get_tensor(k)
        save_file(non_routed, str(args.out / s1_name))
        for k, t in non_routed.items():
            new_wm[k] = s1_name
            total_size += t.numel() * t.element_size()
        del non_routed

    cfg["quantization_config"] = {
        "quant_method": "qtip",
        "bits": args.bits,
        "bits_x2": bits_x2,
        "hadamard_size": 64,
        "lut_mode": "hyb2048",
        "ldlq": args.calib_dir is not None,
        "ldlq_damp": args.damp if args.calib_dir is not None else 0.0,
        "non_routed_dtype": "bfloat16",
    }
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    n_blks_i, k_blks_h = inter // 16, hidden // 16
    h_blks_32, g_down = hidden // 32, inter // 16
    chunk_e = 32

    for s_idx in range(n_qtip_shards):
        l_start = s_idx * layers_per_shard
        l_end = min(l_start + layers_per_shard, num_layers)
        s_name = f"model-{s_idx + 2:05d}-of-{total_shards:05d}.safetensors"
        tensors = {}
        for l_idx in range(l_start, l_end):
            lt0 = time.perf_counter()
            lp = f"{layer_prefix}.{l_idx}"

            h13_f32 = l_tilde13 = d13 = x_had = router_w = None
            if args.calib_dir is not None:
                raw = np.fromfile(args.calib_dir / f"layer-{l_idx:02d}.bf16", dtype=np.uint16)
                x_in = torch.from_numpy(raw.reshape(-1, hidden)).view(torch.bfloat16).to(device="cuda", dtype=torch.float32)
                x_had = (x_in.view(-1, hidden // 64, 64) @ h64).view(-1, hidden)
                h_raw = (x_had.T @ x_had).to(torch.float64) / x_had.shape[0]
                diag_mean = torch.diagonal(h_raw).mean().clamp_min(1e-8)
                h_damp = h_raw + (args.damp * diag_mean) * torch.eye(hidden, dtype=torch.float64, device="cuda")
                l_tilde13, d13 = cholesky_block16_ldl(h_damp)
                h13_f32 = h_damp.to(torch.float32)
                router_w = get_shard(src_wm[f"{lp}.mlp.gate.weight"]).get_tensor(f"{lp}.mlp.gate.weight").to(torch.float32)
                probs = torch.softmax(x_in @ router_w.T, dim=-1)
                top_idx = torch.topk(probs, k=top_k, dim=-1).indices

            w13_q_list, w13_rs_list, w2_q_list, w2_rs_list = [], [], [], []
            for e0 in range(0, num_experts, chunk_e):
                e1 = min(e0 + chunk_e, num_experts)
                b_sz = e1 - e0
                wg = torch.stack([load_dequant_gpu(f"{lp}.mlp.experts.{e}.gate_proj") for e in range(e0, e1)], dim=0)
                wu = torch.stack([load_dequant_gpu(f"{lp}.mlp.experts.{e}.up_proj") for e in range(e0, e1)], dim=0)
                w13 = torch.stack([wg, wu], dim=1)
                w13_had = (w13.view(b_sz, 2, inter, hidden // 64, 64) @ h64).view(b_sz * 2 * inter, hidden)
                rs0 = w13_had.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
                w13_norm = w13_had / rs0

                if l_tilde13 is not None:
                    r_tot = w13_had.shape[0]
                    n_cb = r_tot // 16
                    w_hat_n = torch.empty_like(w13_norm)
                    e_n = torch.empty_like(w13_norm)
                    q_all = torch.empty((n_cb, k_blks_h, tile_bytes), dtype=torch.uint8, device="cuda")
                    ob = torch.empty((n_cb, tile_bytes), dtype=torch.uint8, device="cuda")
                    od = torch.empty((n_cb, 256), dtype=torch.float32, device="cuda")
                    for cb in range(k_blks_h - 1, -1, -1):
                        c0, c1 = cb * 16, (cb + 1) * 16
                        tgt = w13_norm[:, c0:c1] - (e_n[:, c1:] @ l_tilde13[c1:, c0:c1] if cb < k_blks_h - 1 else 0)
                        rc = lib.encode_qtip_weighted(bits_x2, tgt.contiguous().view(n_cb, 256).data_ptr(), d_lut_f2.data_ptr(), d13[c0:c1].contiguous().data_ptr(), n_cb, ob.data_ptr(), od.data_ptr(), n_cb, args.beam, 0)
                        assert rc == 0
                        q_all[:, cb, :] = ob
                        q_blk = od.view(r_tot, 16)
                        w_hat_n[:, c0:c1] = q_blk
                        e_n[:, c0:c1] = q_blk - w13_norm[:, c0:c1]
                    wh_h = w_hat_n @ h13_f32
                    rs_f16 = (torch.sum(w13_had * wh_h, dim=1) / torch.sum(w_hat_n * wh_h, dim=1).clamp_min(1e-12)).to(torch.float16)
                    q13 = q_all.view(b_sz, 2, n_blks_i, k_blks_h, tile_bytes).permute(0, 2, 3, 1, 4).contiguous().cpu()
                else:
                    tiles = w13_norm.view(b_sz, 2, n_blks_i, 16, k_blks_h, 16).permute(0, 1, 2, 4, 3, 5).contiguous().view(-1, 256)
                    n_t = tiles.shape[0]
                    ob = torch.empty((n_t, tile_bytes), dtype=torch.uint8, device="cuda")
                    od = torch.empty((n_t, 256), dtype=torch.float32, device="cuda")
                    rc = lib.encode_qtip_weighted(bits_x2, tiles.data_ptr(), d_lut_f2.data_ptr(), 0, n_t, ob.data_ptr(), od.data_ptr(), n_t, args.beam, 0)
                    assert rc == 0
                    w_hat_n = od.view(b_sz, 2, n_blks_i, k_blks_h, 16, 16).permute(0, 1, 2, 4, 3, 5).reshape(b_sz * 2 * inter, hidden)
                    rs_f16 = (torch.sum(w13_had * w_hat_n, dim=1) / torch.sum(w_hat_n * w_hat_n, dim=1).clamp_min(1e-12)).to(torch.float16)
                    q13 = ob.view(b_sz, 2, n_blks_i, k_blks_h, tile_bytes).permute(0, 2, 3, 1, 4).contiguous().cpu()

                rs_2 = rs_f16.view(b_sz, 2, n_blks_i, 16)
                w13_q_list.append(q13)
                w13_rs_list.append(torch.cat([rs_2[:, 0], rs_2[:, 1]], dim=2).contiguous().cpu())
                w13_rec_had = (w_hat_n * rs_f16.to(torch.float32).unsqueeze(1)).view(b_sz, 2, inter, hidden)
                del wg, wu, w13

                wd = torch.stack([load_dequant_gpu(f"{lp}.mlp.experts.{e}.down_proj") for e in range(e0, e1)], dim=0)
                w2_had = (wd.view(b_sz, hidden, inter // 64, 64) @ h64).view(b_sz, hidden, inter)
                rs2_0 = w2_had.pow(2).mean(dim=2, keepdim=True).sqrt().clamp_min(1e-8)
                w2_norm = w2_had / rs2_0
                if l_tilde13 is not None and x_had is not None:
                    # Per-expert Hadamard-space Hessian H2_e from quantized W13_hat + SiLU
                    h2_list = []
                    h2_sum = torch.zeros((inter, inter), dtype=torch.float64, device="cuda")
                    h2_cnt = 0
                    for bi in range(b_sz):
                        e_id = e0 + bi
                        mask = (top_idx == e_id).any(dim=-1)
                        n_sel = int(mask.sum().item())
                        if n_sel >= 16:
                            xe_h = x_had[mask]
                            g_act = xe_h @ w13_rec_had[bi, 0].T
                            u_act = xe_h @ w13_rec_had[bi, 1].T
                            z_act = F.silu(g_act) * u_act
                            z_had = (z_act.view(n_sel, inter // 64, 64) @ h64).view(n_sel, inter)
                            he = (z_had.T @ z_had).to(torch.float64) / n_sel
                            h2_list.append((he, n_sel))
                            h2_sum += he
                            h2_cnt += 1
                        else:
                            h2_list.append((None, 0))
                    h2_mean = (h2_sum / max(h2_cnt, 1)) if h2_cnt > 0 else torch.eye(inter, dtype=torch.float64, device="cuda")
                    eye_i = torch.eye(inter, dtype=torch.float64, device="cuda")
                    h2_batch = []
                    for he, n_sel in h2_list:
                        if he is not None:
                            alpha = min(1.0, n_sel / 256.0)
                            hm = alpha * he + (1.0 - alpha) * h2_mean
                        else:
                            hm = h2_mean
                        dm = torch.diagonal(hm).mean().clamp_min(1e-8)
                        h2_batch.append(hm + (args.damp * dm) * eye_i)
                    h2_all = torch.stack(h2_batch, dim=0)
                    lt2, d2 = cholesky_block16_ldl(h2_all)
                    h2_f32 = h2_all.to(torch.float32)
                    tiles_per_e = hidden // 16
                    n_cb2 = b_sz * tiles_per_e
                    w2_hat_n = torch.empty_like(w2_norm)
                    e2_n = torch.empty_like(w2_norm)
                    q2_all = torch.empty((b_sz, tiles_per_e, g_down, tile_bytes), dtype=torch.uint8, device="cuda")
                    ob2 = torch.empty((n_cb2, tile_bytes), dtype=torch.uint8, device="cuda")
                    od2 = torch.empty((n_cb2, 256), dtype=torch.float32, device="cuda")
                    for cb in range(g_down - 1, -1, -1):
                        c0, c1 = cb * 16, (cb + 1) * 16
                        tgt = w2_norm[:, :, c0:c1] - (torch.bmm(e2_n[:, :, c1:], lt2[:, c1:, c0:c1]) if cb < g_down - 1 else 0)
                        rc = lib.encode_qtip_weighted(bits_x2, tgt.contiguous().view(n_cb2, 256).data_ptr(), d_lut_f2.data_ptr(), d2[:, c0:c1].contiguous().data_ptr(), tiles_per_e, ob2.data_ptr(), od2.data_ptr(), n_cb2, args.beam, 0)
                        assert rc == 0
                        q2_all[:, :, cb, :] = ob2.view(b_sz, tiles_per_e, tile_bytes)
                        q_blk = od2.view(b_sz, hidden, 16)
                        w2_hat_n[:, :, c0:c1] = q_blk
                        e2_n[:, :, c0:c1] = q_blk - w2_norm[:, :, c0:c1]
                    w2_h = torch.bmm(w2_hat_n, h2_f32)
                    rs2_f16 = (torch.sum(w2_had * w2_h, dim=2) / torch.sum(w2_hat_n * w2_h, dim=2).clamp_min(1e-12)).to(torch.float16)
                    q2 = q2_all.view(b_sz, h_blks_32, 2, g_down, tile_bytes).permute(0, 1, 3, 2, 4).contiguous().cpu()
                else:
                    tiles2 = w2_norm.view(b_sz, h_blks_32, 2, 16, g_down, 16).permute(0, 1, 2, 4, 3, 5).contiguous().view(-1, 256)
                    n_t2 = tiles2.shape[0]
                    ob2 = torch.empty((n_t2, tile_bytes), dtype=torch.uint8, device="cuda")
                    od2 = torch.empty((n_t2, 256), dtype=torch.float32, device="cuda")
                    rc = lib.encode_qtip_weighted(bits_x2, tiles2.data_ptr(), d_lut_f2.data_ptr(), 0, n_t2, ob2.data_ptr(), od2.data_ptr(), n_t2, args.beam, 0)
                    assert rc == 0
                    w2_hat_n = od2.view(b_sz, h_blks_32, 2, g_down, 16, 16).permute(0, 1, 2, 4, 3, 5).reshape(b_sz, hidden, inter)
                    rs2_f16 = (torch.sum(w2_had * w2_hat_n, dim=2) / torch.sum(w2_hat_n * w2_hat_n, dim=2).clamp_min(1e-12)).to(torch.float16)
                    q2 = ob2.view(b_sz, h_blks_32, 2, g_down, tile_bytes).permute(0, 1, 3, 2, 4).contiguous().cpu()
                w2_q_list.append(q2)
                w2_rs_list.append(rs2_f16.contiguous().cpu())
                del wd, w13_rec_had

            torch.cuda.synchronize()
            tensors[f"{lp}.mlp.experts.qtip_w13_q"] = torch.cat(w13_q_list, dim=0).reshape(-1)
            tensors[f"{lp}.mlp.experts.qtip_w13_rs"] = torch.cat(w13_rs_list, dim=0).view(torch.uint8).reshape(-1)
            tensors[f"{lp}.mlp.experts.qtip_w2_q"] = torch.cat(w2_q_list, dim=0).reshape(-1)
            tensors[f"{lp}.mlp.experts.qtip_w2_rs"] = torch.cat(w2_rs_list, dim=0).view(torch.uint8).reshape(-1)
            print(f"  L{l_idx:02d}/{num_layers - 1}: {time.perf_counter() - lt0:.1f}s", flush=True)

        save_file(tensors, str(args.out / s_name))
        for k, t in tensors.items():
            new_wm[k] = s_name
            total_size += t.numel() * t.element_size()
        del tensors

    (args.out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_wm}, indent=2) + "\n"
    )
    print(f"Done in {(time.perf_counter() - t0) / 60.0:.2f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
