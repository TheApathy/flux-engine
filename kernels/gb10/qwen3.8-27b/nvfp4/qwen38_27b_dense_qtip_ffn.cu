// SPDX-License-Identifier: AGPL-3.0-only

// Dense Hadamard-64 QTIP (L=16, V=2, HYB-2048 LUT4) FFN kernels for Qwen3.8-27B
// (`H=5120`, `I=17408`, `bits_x2 in {4, 5, 6, 7}` = 2.0..3.5 bpw).
//
// Decode/verify-only sidecar (`ATLAS_DENSE_FFN_QTIP_DECODE_ONLY=1`): cuts FFN
// weight bandwidth ~25% vs NVFP4 while keeping full-precision NVFP4/cuBLASLt
// weights resident for prefill.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr int QTIP_DENSE_HAD = 64;

__device__ __forceinline__ void qtip_dense_had64_warp(float& a, float& b, int lane) {
    float t0 = a + b;
    float t1 = a - b;
    a = t0;
    b = t1;
    #pragma unroll
    for (int o = 1; o <= 16; o <<= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, a, o);
        a = (lane & o) ? (oa - a) : (a + oa);
        float ob = __shfl_xor_sync(0xffffffffu, b, o);
        b = (lane & o) ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

__device__ __forceinline__ uint32_t qtip_dense_hash16(uint32_t s) {
    uint32_t h = (s & 0xFFFFu) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0xC2B2AE35u;
    return h;
}

__device__ __forceinline__ __half2 qtip_dense_decode_hyb2048_h2(
    uint32_t win,
    const uint32_t* __restrict__ sLUT
) {
    uint32_t h = qtip_dense_hash16(win);
    uint32_t w = sLUT[(h >> 23) & 0xFFu];
    uint32_t w_swp = __byte_perm(w, w, 0x1032u);
    w = (h & 0x00400000u) ? w_swp : w;
    w ^= (h & 0x80008000u);
    union {
        uint32_t raw;
        __half2 h2;
    } u;
    u.raw = w;
    return u.h2;
}

// Pre-rotate BF16 activations `[M, K]` along blocks of 64 via Sylvester Hadamard-64,
// normalize each row into FP16 range, and emit `__half2` `[M, K/2]` + `X_sc[M]`.
// Grid: `(M)`, Block: `(256)` (8 warps cooperatively process `K / 64` blocks).
extern "C" __global__ void qwen38_dense_qtip_had64_prerot_bf16(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had_h2,
    float* __restrict__ X_sc,
    int M,
    int K
) {
    int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_had = K / QTIP_DENSE_HAD;

    __shared__ float s_warp_amax[8];
    const __nv_bfloat16* row = X + static_cast<size_t>(m) * K;
    float local_amax = 0.0f;

    // Pass 1: find row amax after Hadamard-64 rotation.
    for (int blk = warp; blk < n_had; blk += 8) {
        int base = blk * QTIP_DENSE_HAD;
        float a = __bfloat162float(row[base + lane]);
        float b = __bfloat162float(row[base + 32 + lane]);
        qtip_dense_had64_warp(a, b, lane);
        local_amax = fmaxf(local_amax, fmaxf(fabsf(a), fabsf(b)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, o));
    }
    if (lane == 0) {
        s_warp_amax[warp] = local_amax;
    }
    __syncthreads();

    float row_amax = 0.0f;
    if (tid < 8) {
        row_amax = s_warp_amax[tid];
    }
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, 4));
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, 2));
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, 1));
    if (tid == 0) {
        s_warp_amax[0] = row_amax;
    }
    __syncthreads();

    float amax = s_warp_amax[0];
    float scale = (amax > 0.0f) ? (amax / 16384.0f) : 1.0f;
    float inv_scale = (amax > 0.0f) ? (16384.0f / amax) : 0.0f;
    if (tid == 0) {
        X_sc[m] = scale;
    }

    // Pass 2: rotate and write normalized `__half2` pairs.
    __half2* dst = X_had_h2 + static_cast<size_t>(m) * (K / 2);
    for (int blk = warp; blk < n_had; blk += 8) {
        int base = blk * QTIP_DENSE_HAD;
        float a = __bfloat162float(row[base + lane]);
        float b = __bfloat162float(row[base + 32 + lane]);
        qtip_dense_had64_warp(a, b, lane);
        float a_s = a * inv_scale;
        float b_s = b * inv_scale;
        // Pack adjacent elements (2*i, 2*i+1) using warp shuffle.
        float a_peer = __shfl_xor_sync(0xffffffffu, a_s, 1);
        float b_peer = __shfl_xor_sync(0xffffffffu, b_s, 1);
        if ((lane & 1) == 0) {
            dst[(base + lane) >> 1] = __floats2half2_rn(a_s, a_peer);
            dst[(base + 32 + lane) >> 1] = __floats2half2_rn(b_s, b_peer);
        }
    }
}

template <int BITS_X2>
__device__ __forceinline__ float qtip_dense_dot_tile16(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const __half2* __restrict__ x_h2_blk,
    const uint32_t* __restrict__ sLUT
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;
    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 == 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int bit_off = p * BITS_X2;
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if constexpr (BITS_X2 == 7) {
            win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
        } else {
            win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
        }
        __half2 w_h2 = qtip_dense_decode_hyb2048_h2(win, sLUT);
        __half2 x_h2 = x_h2_blk[p];
        float2 wf = __half22float2(w_h2);
        float2 xf = __half22float2(x_h2);
        acc += wf.x * xf.x + wf.y * xf.y;
    }
    return acc;
}

// Stage 1: fused Gate + Up + SiLU projection `[M, H] -> [M, I]` (BF16).
// Layout: `W13_q` has `[2 * (I / 16), H / 16, BITS_X2]` uint4 (gate tiles first, then up tiles).
// `W13_rs` has `[2 * I]` __half (`[0..I)` gate row scales, `[I..2*I)` up row scales).
// Grid: `(I / 16, M)`, Block: `(256)` (8 warps; lane 0..15 handle 16 output rows, warps split K tiles).
template <int BITS_X2>
__device__ void qwen38_dense_qtip_stage1_impl(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W13_q,
    const __half* __restrict__ W13_rs,
    const uint32_t* __restrict__ d_lut256,
    __nv_bfloat16* __restrict__ inter_out,
    int M,
    int H,
    int I
) {
    __shared__ uint32_t sLUT[256];
    __shared__ float s_gate[8][16];
    __shared__ float s_up[8][16];

    int tid = threadIdx.x;
    if (tid < 256) {
        sLUT[tid] = d_lut256[tid];
    }
    __syncthreads();

    int n_tile = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M || n_tile * 16 >= I) {
        return;
    }
    int warp = tid >> 5;
    int lane = tid & 31;
    int k_tiles = H / 16;
    constexpr int U4_PER_TILE = BITS_X2;
    size_t gate_tile_base = static_cast<size_t>(n_tile) * k_tiles * U4_PER_TILE;
    size_t up_tile_base = static_cast<size_t>((I / 16) + n_tile) * k_tiles * U4_PER_TILE;

    const __half2* x_row = X_had_h2 + static_cast<size_t>(m) * (H / 2);
    int r = lane & 15;
    int is_up = lane >> 4;
    float acc = 0.0f;

    for (int kt = warp; kt < k_tiles; kt += 8) {
        size_t base = (is_up ? up_tile_base : gate_tile_base) + static_cast<size_t>(kt) * U4_PER_TILE;
        const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(W13_q + base);
        acc += qtip_dense_dot_tile16<BITS_X2>(tile_u32, r, x_row + kt * 8, sLUT);
    }

    if (is_up == 0) {
        s_gate[warp][r] = acc;
    } else {
        s_up[warp][r] = acc;
    }
    __syncthreads();

    if (tid < 16) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            g_sum += s_gate[w][tid];
            u_sum += s_up[w][tid];
        }
        int out_col = n_tile * 16 + tid;
        float x_scale = X_sc[m];
        float g_val = g_sum * x_scale * __half2float(W13_rs[out_col]);
        float u_val = u_sum * x_scale * __half2float(W13_rs[I + out_col]);
        float silu_g = g_val / (1.0f + __expf(-g_val));
        inter_out[static_cast<size_t>(m) * I + out_col] = __float2bfloat16(silu_g * u_val);
    }
}

// Stage 2: Down projection `[M, I] -> [M, H]` (BF16).
// Layout: `W2_q` has `[H / 16, I / 16, BITS_X2]` uint4; `W2_rs` has `[H]` __half.
// Grid: `(H / 16, M)`, Block: `(256)` (16 warps/half-warps split I tiles).
template <int BITS_X2>
__device__ void qwen38_dense_qtip_stage2_impl(
    const __half2* __restrict__ inter_had_h2,
    const float* __restrict__ inter_sc,
    const uint4* __restrict__ W2_q,
    const __half* __restrict__ W2_rs,
    const uint32_t* __restrict__ d_lut256,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int H,
    int I
) {
    __shared__ uint32_t sLUT[256];
    __shared__ float s_acc[16][16];

    int tid = threadIdx.x;
    if (tid < 256) {
        sLUT[tid] = d_lut256[tid];
    }
    __syncthreads();

    int n_tile = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M || n_tile * 16 >= H) {
        return;
    }
    int group = tid >> 4; // 0..15 (16 workers across K tiles)
    int r = tid & 15;     // 0..15 (output row inside tile)
    int k_tiles = I / 16;
    constexpr int U4_PER_TILE = BITS_X2;
    size_t row_tile_base = static_cast<size_t>(n_tile) * k_tiles * U4_PER_TILE;
    const __half2* x_row = inter_had_h2 + static_cast<size_t>(m) * (I / 2);

    float acc = 0.0f;
    for (int kt = group; kt < k_tiles; kt += 16) {
        const uint32_t* tile_u32 =
            reinterpret_cast<const uint32_t*>(W2_q + row_tile_base + static_cast<size_t>(kt) * U4_PER_TILE);
        acc += qtip_dense_dot_tile16<BITS_X2>(tile_u32, r, x_row + kt * 8, sLUT);
    }
    s_acc[group][r] = acc;
    __syncthreads();

    if (tid < 16) {
        float sum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            sum += s_acc[g][tid];
        }
        int out_col = n_tile * 16 + tid;
        float val = sum * inter_sc[m] * __half2float(W2_rs[out_col]);
        out_bf16[static_cast<size_t>(m) * H + out_col] = __float2bfloat16(val);
    }
}

#define DEFINE_DENSE_QTIP_KERNELS(BX2)                                                        \
    extern "C" __global__ void qwen38_dense_qtip_stage1_b##BX2(                               \
        const __half2* __restrict__ X_had_h2,                                                 \
        const float* __restrict__ X_sc,                                                       \
        const uint4* __restrict__ W13_q,                                                      \
        const __half* __restrict__ W13_rs,                                                    \
        const uint32_t* __restrict__ d_lut256,                                                \
        __nv_bfloat16* __restrict__ inter_out,                                                \
        int M,                                                                                \
        int H,                                                                                \
        int I                                                                                 \
    ) {                                                                                       \
        qwen38_dense_qtip_stage1_impl<BX2>(                                                   \
            X_had_h2, X_sc, W13_q, W13_rs, d_lut256, inter_out, M, H, I                       \
        );                                                                                    \
    }                                                                                         \
    extern "C" __global__ void qwen38_dense_qtip_stage2_b##BX2(                               \
        const __half2* __restrict__ inter_had_h2,                                             \
        const float* __restrict__ inter_sc,                                                   \
        const uint4* __restrict__ W2_q,                                                       \
        const __half* __restrict__ W2_rs,                                                     \
        const uint32_t* __restrict__ d_lut256,                                                \
        __nv_bfloat16* __restrict__ out_bf16,                                                 \
        int M,                                                                                \
        int H,                                                                                \
        int I                                                                                 \
    ) {                                                                                       \
        qwen38_dense_qtip_stage2_impl<BX2>(                                                   \
            inter_had_h2, inter_sc, W2_q, W2_rs, d_lut256, out_bf16, M, H, I                  \
        );                                                                                    \
    }

DEFINE_DENSE_QTIP_KERNELS(4)
DEFINE_DENSE_QTIP_KERNELS(5)
DEFINE_DENSE_QTIP_KERNELS(6)
DEFINE_DENSE_QTIP_KERNELS(7)
