#include <cuda_fp16.h>
#include <cuda_bf16.h>
// SPDX-License-Identifier: AGPL-3.0-only
//
// Blackwell sm_121a Fixed-Rate Hadamard-128 FQ15 Sub-2-Bit MoE Kernels
// (`dsv41-fq15-k384`: 0% pruning, 100%-UMA single-Spark serving of DeepSeek-V4.1-Flash).
//
// Kernels:
//   1. `fq15_fwht128_f32_sm121`   — 128-point normalized FWHT on input vector `x` (1 warp/block)
//   2. `fq15_base3_gemv_sm121`    — 1.6875 bpw Base-3 packed ternary GEMV (26B/128w + u8 scale)
//   3. `fq15_sign1b_gemv_sm121`   — 1.0625 bpw 1-bit Hadamard-128 sign GEMV (16B/128w + u8 scale)
//
// Design invariants:
//   - Zero Huffman branching, fixed stride per row, coalesced byte/u32 loads
//   - Register-only inner loop, 0 local memory spills, shared-memory `x_rot` reuse across 8 warps

#include <cuda_runtime.h>
#include <stdint.h>

// Exact branchless division by 3 for c in 0..=242: q = (c * 171) >> 9 (since 171/512 = 0.333984375).

// ---------------------------------------------------------------------------
// 1. 128-point normalized FWHT on `x` (`K` multiple of 128).
//    Grid: (K / 128, 1, 1), Block: (32, 1, 1) — 4 elements per lane, zero SMEM!
// ---------------------------------------------------------------------------
extern "C" __global__ void fq15_fwht128_f32_sm121(
    const float* __restrict__ x_in,
    float* __restrict__ x_out,
    int K)
{
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const int base = blk * 128;
    if (base >= K) return;

    // Load 4 contiguous elements per lane (128 elements per warp)
    float v0 = x_in[base + lane * 4 + 0];
    float v1 = x_in[base + lane * 4 + 1];
    float v2 = x_in[base + lane * 4 + 2];
    float v3 = x_in[base + lane * 4 + 3];

    // Stages 1 & 2 (strides 1, 2): purely in-register
    float a0 = v0 + v1; float a1 = v0 - v1;
    float a2 = v2 + v3; float a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;

    // Stages 3..7 (strides 4, 8, 16, 32, 64 across lanes 0..31 via xor shuffle)
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        const bool upper = (lane & delta) != 0;
        float p0 = __shfl_xor_sync(mask, v0, delta);
        float p1 = __shfl_xor_sync(mask, v1, delta);
        float p2 = __shfl_xor_sync(mask, v2, delta);
        float p3 = __shfl_xor_sync(mask, v3, delta);
        v0 = upper ? (p0 - v0) : (v0 + p0);
        v1 = upper ? (p1 - v1) : (v1 + p1);
        v2 = upper ? (p2 - v2) : (v2 + p2);
        v3 = upper ? (p3 - v3) : (v3 + p3);
    }

    const float inv_sqrt128 = 0.08838834764831845f;
    x_out[base + lane * 4 + 0] = v0 * inv_sqrt128;
    x_out[base + lane * 4 + 1] = v1 * inv_sqrt128;
    x_out[base + lane * 4 + 2] = v2 * inv_sqrt128;
    x_out[base + lane * 4 + 3] = v3 * inv_sqrt128;
}

// ---------------------------------------------------------------------------
// 2. Base-3 Packed Ternary GEMV (`1.6875 bpw` total: 26B/128w + u8 block scale + f32 row scale)
//    Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1) — 8 warps/CTA, 1 warp/row.
//    Dynamic SMEM: K * sizeof(float) (20 KB for K=5120, 9.2 KB for K=2304).
// ---------------------------------------------------------------------------
extern "C" __global__ void fq15_base3_gemv_sm121(
    const uint8_t* __restrict__ packed,       // [N, (K/128) * 26]
    const uint8_t* __restrict__ block_scales, // [N, K/128]
    const float*   __restrict__ row_scales,   // [N]
    const float*   __restrict__ x_rot,        // [K]
    float*         __restrict__ y_out,        // [N]
    int N,
    int K)
{
    extern __shared__ float s_x[];
    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) {
        s_x[i] = x_rot[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int blocks = K >> 7; // K / 128
    const size_t row_byte_off = (size_t)row * (size_t)blocks * 26u;
    const size_t row_sc_off   = (size_t)row * (size_t)blocks;
    const uint8_t* p_row = packed + row_byte_off;
    const uint8_t* s_row = block_scales + row_sc_off;
    const float row_sc = row_scales[row] * (1.0f / 255.0f);

    float acc = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const float sc = row_sc * (float)s_row[b];
        const int x_base = b << 7;
        float dot = 0.0f;
        if (lane < 25) {
            unsigned int c = (unsigned int)p_row[b * 26 + lane];
            const int xb = x_base + lane * 5;
            // Exact branchless division by 3 for c in 0..242: q = (c * 171) >> 9
            unsigned int q0 = (c * 171u) >> 9; int t0 = (int)(c - q0 * 3u) - 1; c = q0;
            unsigned int q1 = (c * 171u) >> 9; int t1 = (int)(c - q1 * 3u) - 1; c = q1;
            unsigned int q2 = (c * 171u) >> 9; int t2 = (int)(c - q2 * 3u) - 1; c = q2;
            unsigned int q3 = (c * 171u) >> 9; int t3 = (int)(c - q3 * 3u) - 1;
            int t4 = (int)q3 - 1;
            dot = fmaf((float)t0, s_x[xb + 0], dot);
            dot = fmaf((float)t1, s_x[xb + 1], dot);
            dot = fmaf((float)t2, s_x[xb + 2], dot);
            dot = fmaf((float)t3, s_x[xb + 3], dot);
            dot = fmaf((float)t4, s_x[xb + 4], dot);
        } else if (lane == 25) {
            unsigned int c = (unsigned int)p_row[b * 26 + 25];
            const int xb = x_base + 125;
            unsigned int q0 = (c * 171u) >> 9; int t0 = (int)(c - q0 * 3u) - 1; c = q0;
            unsigned int q1 = (c * 171u) >> 9; int t1 = (int)(c - q1 * 3u) - 1; c = q1;
            unsigned int q2 = (c * 171u) >> 9; int t2 = (int)(c - q2 * 3u) - 1;
            dot = fmaf((float)t0, s_x[xb + 0], dot);
            dot = fmaf((float)t1, s_x[xb + 1], dot);
            dot = fmaf((float)t2, s_x[xb + 2], dot);
        }
        acc = fmaf(dot, sc, acc);
    }

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(mask, acc, off);
    }
    if (lane == 0) {
        y_out[row] = acc;
    }
}

// ---------------------------------------------------------------------------
// 3. 1-Bit Hadamard-128 Sign GEMV (`1.0625 bpw` total: 16B/128w + u8 block scale + f32 row scale)
//    Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1) — 8 warps/CTA, 1 warp/row, 100% lane util.
//    Dynamic SMEM: K * sizeof(float).
// ---------------------------------------------------------------------------
extern "C" __global__ void fq15_sign1b_gemv_sm121(
    const uint32_t* __restrict__ packed_u32,   // [N, (K/128) * 4]
    const uint8_t*  __restrict__ block_scales, // [N, K/128]
    const float*    __restrict__ row_scales,   // [N]
    const float*    __restrict__ x_rot,        // [K]
    float*          __restrict__ y_out,        // [N]
    int N,
    int K)
{
    extern __shared__ float s_x[];
    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) {
        s_x[i] = x_rot[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int blocks = K >> 7; // K / 128
    const uint32_t* p_row = packed_u32 + (size_t)row * (size_t)blocks * 4u;
    const uint8_t*  s_row = block_scales + (size_t)row * (size_t)blocks;
    const float row_sc = row_scales[row] * (1.0f / 255.0f);

    const int word_in_blk = lane >> 3;       // 0..3
    const int shift       = (lane & 7) << 2; // 0, 4, 8, ..., 28

    float acc = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const float sc = row_sc * (float)s_row[b];
        const uint32_t w = p_row[b * 4 + word_in_blk];
        const uint32_t nib = (w >> shift) & 0xFu;
        const int xb = (b << 7) + (lane << 2);

        float dot = 0.0f;
        dot = fmaf((nib & 1u) ? 1.0f : -1.0f, s_x[xb + 0], dot);
        dot = fmaf((nib & 2u) ? 1.0f : -1.0f, s_x[xb + 1], dot);
        dot = fmaf((nib & 4u) ? 1.0f : -1.0f, s_x[xb + 2], dot);
        dot = fmaf((nib & 8u) ? 1.0f : -1.0f, s_x[xb + 3], dot);
        acc = fmaf(dot, sc, acc);
    }

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(mask, acc, off);
    }
    if (lane == 0) {
        y_out[row] = acc;
    }
}

// Kept as a no-op C ABI hook for backwards compatibility (reciprocal-3 ALU decode needs no LUT).
extern "C" int fq15_init_trit_lut(void) {
    return 0;
}

// ===========================================================================
// Production 4-Launch Fused MoE Kernels for `Dsv41Model` (`Fq15RoutedMoe`)
// Expert byte layout per expert `eid` at `expert_ptrs[eid]`:
//   [w1_packed | w1_bscales | w1_rscales | w3_packed | w3_bscales | w3_rscales | w2_packed | w2_bscales | w2_rscales]
// ===========================================================================

__device__ __forceinline__ float fq15_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ uint16_t fq15_f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float fq15_dot_base3_row(
    const uint8_t* __restrict__ p_row,
    const uint8_t* __restrict__ s_row,
    float row_sc_div255,
    const float* __restrict__ s_x,
    int blocks,
    int lane)
{
    float acc = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const float sc = row_sc_div255 * (float)s_row[b];
        const int x_base = b << 7;
        float dot = 0.0f;
        if (lane < 25) {
            unsigned int c = (unsigned int)p_row[b * 26 + lane];
            const int xb = x_base + lane * 5;
            unsigned int q0 = (c * 171u) >> 9; int t0 = (int)(c - q0 * 3u) - 1; c = q0;
            unsigned int q1 = (c * 171u) >> 9; int t1 = (int)(c - q1 * 3u) - 1; c = q1;
            unsigned int q2 = (c * 171u) >> 9; int t2 = (int)(c - q2 * 3u) - 1; c = q2;
            unsigned int q3 = (c * 171u) >> 9; int t3 = (int)(c - q3 * 3u) - 1;
            int t4 = (int)q3 - 1;
            dot = fmaf((float)t0, s_x[xb + 0], dot);
            dot = fmaf((float)t1, s_x[xb + 1], dot);
            dot = fmaf((float)t2, s_x[xb + 2], dot);
            dot = fmaf((float)t3, s_x[xb + 3], dot);
            dot = fmaf((float)t4, s_x[xb + 4], dot);
        } else if (lane == 25) {
            unsigned int c = (unsigned int)p_row[b * 26 + 25];
            const int xb = x_base + 125;
            unsigned int q0 = (c * 171u) >> 9; int t0 = (int)(c - q0 * 3u) - 1; c = q0;
            unsigned int q1 = (c * 171u) >> 9; int t1 = (int)(c - q1 * 3u) - 1; c = q1;
            unsigned int q2 = (c * 171u) >> 9; int t2 = (int)(c - q2 * 3u) - 1;
            dot = fmaf((float)t0, s_x[xb + 0], dot);
            dot = fmaf((float)t1, s_x[xb + 1], dot);
            dot = fmaf((float)t2, s_x[xb + 2], dot);
        }
        acc = fmaf(dot, sc, acc);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(mask, acc, off);
    }
    return acc;
}

__device__ __forceinline__ float fq15_dot_sign1b_row(
    const uint8_t* __restrict__ p_row_u8,
    const uint8_t* __restrict__ s_row,
    float row_sc_div255,
    const float* __restrict__ s_x,
    int blocks,
    int lane)
{
    const int byte_in_blk = lane >> 1;      // 0..15
    const int shift       = (lane & 1) << 2; // 0 or 4
    float acc = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const float sc = row_sc_div255 * (float)s_row[b];
        const uint32_t nib = ((uint32_t)p_row_u8[b * 16 + byte_in_blk] >> shift) & 0xFu;
        const int xb = (b << 7) + (lane << 2);
        float dot = 0.0f;
        dot = fmaf((nib & 1u) ? 1.0f : -1.0f, s_x[xb + 0], dot);
        dot = fmaf((nib & 2u) ? 1.0f : -1.0f, s_x[xb + 1], dot);
        dot = fmaf((nib & 4u) ? 1.0f : -1.0f, s_x[xb + 2], dot);
        dot = fmaf((nib & 8u) ? 1.0f : -1.0f, s_x[xb + 3], dot);
        acc = fmaf(dot, sc, acc);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(mask, acc, off);
    }
    return acc;
}

// Batched BF16 -> F32 FWHT-128: Grid (K/128, t, 1), Block (32, 1, 1)
extern "C" __global__ void fq15_fwht128_bf16_batched_sm121(
    const uint16_t* __restrict__ x_bf16,
    float*          __restrict__ x_out,
    int t,
    int K)
{
    const int tok = blockIdx.y;
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const size_t base = (size_t)tok * (size_t)K + (size_t)blk * 128u;
    if (tok >= t || blk * 128 >= K) return;

    float v0 = fq15_bf16_to_f32(x_bf16[base + lane * 4 + 0]);
    float v1 = fq15_bf16_to_f32(x_bf16[base + lane * 4 + 1]);
    float v2 = fq15_bf16_to_f32(x_bf16[base + lane * 4 + 2]);
    float v3 = fq15_bf16_to_f32(x_bf16[base + lane * 4 + 3]);

    float a0 = v0 + v1; float a1 = v0 - v1;
    float a2 = v2 + v3; float a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        const bool upper = (lane & delta) != 0;
        float p0 = __shfl_xor_sync(mask, v0, delta);
        float p1 = __shfl_xor_sync(mask, v1, delta);
        float p2 = __shfl_xor_sync(mask, v2, delta);
        float p3 = __shfl_xor_sync(mask, v3, delta);
        v0 = upper ? (p0 - v0) : (v0 + p0);
        v1 = upper ? (p1 - v1) : (v1 + p1);
        v2 = upper ? (p2 - v2) : (v2 + p2);
        v3 = upper ? (p3 - v3) : (v3 + p3);
    }
    const float inv_sqrt128 = 0.08838834764831845f;
    x_out[base + lane * 4 + 0] = v0 * inv_sqrt128;
    x_out[base + lane * 4 + 1] = v1 * inv_sqrt128;
    x_out[base + lane * 4 + 2] = v2 * inv_sqrt128;
    x_out[base + lane * 4 + 3] = v3 * inv_sqrt128;
}

// Batched F32 in-place FWHT-128: Grid (K/128, rows, 1), Block (32, 1, 1)
extern "C" __global__ void fq15_fwht128_f32_batched_sm121(
    float* __restrict__ x,
    int rows,
    int K)
{
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const size_t base = (size_t)row * (size_t)K + (size_t)blk * 128u;
    if (row >= rows || blk * 128 >= K) return;

    float v0 = x[base + lane * 4 + 0];
    float v1 = x[base + lane * 4 + 1];
    float v2 = x[base + lane * 4 + 2];
    float v3 = x[base + lane * 4 + 3];

    float a0 = v0 + v1; float a1 = v0 - v1;
    float a2 = v2 + v3; float a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        const bool upper = (lane & delta) != 0;
        float p0 = __shfl_xor_sync(mask, v0, delta);
        float p1 = __shfl_xor_sync(mask, v1, delta);
        float p2 = __shfl_xor_sync(mask, v2, delta);
        float p3 = __shfl_xor_sync(mask, v3, delta);
        v0 = upper ? (p0 - v0) : (v0 + p0);
        v1 = upper ? (p1 - v1) : (v1 + p1);
        v2 = upper ? (p2 - v2) : (v2 + p2);
        v3 = upper ? (p3 - v3) : (v3 + p3);
    }
    const float inv_sqrt128 = 0.08838834764831845f;
    x[base + lane * 4 + 0] = v0 * inv_sqrt128;
    x[base + lane * 4 + 1] = v1 * inv_sqrt128;
    x[base + lane * 4 + 2] = v2 * inv_sqrt128;
    x[base + lane * 4 + 3] = v3 * inv_sqrt128;
}

// Fused Gate + Up + SwiGLU_10 across all `t * top_k` picks:
// Grid: (ceil(INTER/8), t * top_k, 1), Block: (256, 1, 1), SMEM: HIDDEN * 4 bytes (20 KB).
extern "C" __global__ void fq15_gate_up_swiglu_sm121(
    const uint64_t* __restrict__ expert_ptrs,    // [384] device byte pointers
    const uint8_t*  __restrict__ expert_is_b3,   // [384] 1=Base3, 0=Sign1b
    const int32_t*  __restrict__ route_idx,      // [t * top_k]
    const float*    __restrict__ route_w,        // [t * top_k]
    const float*    __restrict__ x_rot,          // [t, HIDDEN]
    float*          __restrict__ h_out,          // [t * top_k, INTER]
    int t,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit)
{
    const int pick = blockIdx.y;
    const int tok = pick / top_k;
    if (tok >= t) return;

    extern __shared__ float s_x[];
    const int tid = threadIdx.x;
    const float* x_tok = x_rot + (size_t)tok * (size_t)hidden;
    for (int i = tid; i < hidden; i += blockDim.x) {
        s_x[i] = x_tok[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= inter) return;

    const int eid = route_idx[pick];
    const float rw = route_w[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const bool is_b3 = expert_is_b3[eid] != 0;

    const int blocks = hidden >> 7;
    const size_t b_per_blk = is_b3 ? 26u : 16u;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * b_per_blk;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t rsc_bytes  = (size_t)inter * 4u;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + rsc_bytes;

    const uint8_t* w1_p = base;
    const uint8_t* w1_s = w1_p + pack_bytes;
    const float*   w1_r = (const float*)(w1_s + bsc_bytes);

    const uint8_t* w3_p = base + mat_bytes;
    const uint8_t* w3_s = w3_p + pack_bytes;
    const float*   w3_r = (const float*)(w3_s + bsc_bytes);

    const size_t row_p_off = (size_t)row * (size_t)blocks * b_per_blk;
    const size_t row_s_off = (size_t)row * (size_t)blocks;

    float g_val, u_val;
    if (is_b3) {
        g_val = fq15_dot_base3_row(w1_p + row_p_off, w1_s + row_s_off, w1_r[row] * (1.0f / 255.0f), s_x, blocks, lane);
        u_val = fq15_dot_base3_row(w3_p + row_p_off, w3_s + row_s_off, w3_r[row] * (1.0f / 255.0f), s_x, blocks, lane);
    } else {
        g_val = fq15_dot_sign1b_row(w1_p + row_p_off, w1_s + row_s_off, w1_r[row] * (1.0f / 255.0f), s_x, blocks, lane);
        u_val = fq15_dot_sign1b_row(w3_p + row_p_off, w3_s + row_s_off, w3_r[row] * (1.0f / 255.0f), s_x, blocks, lane);
    }

    if (lane == 0) {
        float g = fminf(g_val, swiglu_limit);
        float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
        float sig = 1.0f / (1.0f + expf(-g));
        float h = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((g * sig) * u) * rw));
        h_out[(size_t)pick * (size_t)inter + (size_t)row] = h;
    }
}

// Fused Down Projection + Top-K Combine directly into BF16 output:
// Grid: (ceil(HIDDEN/8), t, 1), Block: (256, 1, 1), SMEM: INTER * 4 bytes (9.2 KB).
extern "C" __global__ void fq15_down_combine_bf16_sm121(
    const uint64_t* __restrict__ expert_ptrs,   // [384]
    const uint8_t*  __restrict__ expert_is_b3,  // [384]
    const int32_t*  __restrict__ route_idx,     // [t * top_k]
    const float*    __restrict__ h_rot,         // [t * top_k, INTER]
    uint16_t*       __restrict__ out_bf16,      // [t, HIDDEN]
    int t,
    int top_k,
    int hidden,
    int inter)
{
    const int tok = blockIdx.y;
    if (tok >= t) return;

    extern __shared__ float s_h[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;

    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    float total = 0.0f;

    for (int s = 0; s < top_k; ++s) {
        const int pick = tok * top_k + s;
        const float* h_src = h_rot + (size_t)pick * (size_t)inter;
        for (int i = tid; i < inter; i += blockDim.x) {
            s_h[i] = h_src[i];
        }
        __syncthreads();

        if (row < hidden) {
            const int eid = route_idx[pick];
            const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
            const bool is_b3 = expert_is_b3[eid] != 0;
            const size_t b_per_blk = is_b3 ? 26u : 16u;

            // Offset past w1 and w3 (each [inter, hidden]) to w2 ([hidden, inter])
            const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * (b_per_blk + 1u) + 4u);
            const uint8_t* w2_p = base + 2u * w13_mat;
            const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * b_per_blk;
            const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;
            const uint8_t* w2_s = w2_p + w2_pack_bytes;
            const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

            const size_t row_p_off = (size_t)row * (size_t)i_blocks * b_per_blk;
            const size_t row_s_off = (size_t)row * (size_t)i_blocks;

            float d_val;
            if (is_b3) {
                d_val = fq15_dot_base3_row(w2_p + row_p_off, w2_s + row_s_off, w2_r[row] * (1.0f / 255.0f), s_h, i_blocks, lane);
            } else {
                d_val = fq15_dot_sign1b_row(w2_p + row_p_off, w2_s + row_s_off, w2_r[row] * (1.0f / 255.0f), s_h, i_blocks, lane);
            }
            if (lane == 0) {
                total += fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d_val));
            }
        }
        __syncthreads();
    }

    if (row < hidden && lane == 0) {
        out_bf16[(size_t)tok * (size_t)hidden + (size_t)row] = fq15_f32_to_bf16_rn(total);
    }
}



// ===========================================================================
// Gosset E8-11 (2048-point 8D lattice, 11 bits / 8 weights = 22 B / 128w, 1.446 bpw)
// Fused Production Kernels for `Dsv41Model` (`dsv41-e811-k384`, 91.52 GiB 40L 0%-pruning)
// ===========================================================================

__device__ __forceinline__ float fq15_dot_e8_11_row(
    const int8_t*  __restrict__ s_cb,
    const uint8_t* __restrict__ p_row,
    const uint8_t* __restrict__ s_row,
    float row_sc_half_div255,
    const float*   __restrict__ s_x,
    int blocks,
    int lane)
{
    const int blk_off    = lane >> 4;        // 0 or 1
    const int idx_in_blk = lane & 15;        // 0..15 (8 weights each)
    const int bit_pos    = idx_in_blk * 11;  // 0, 11, ..., 165
    const int byte_off   = bit_pos >> 3;     // 0..20
    const int bit_shift  = bit_pos & 7;      // 0..7

    float acc = 0.0f;
    for (int b = blk_off; b < blocks; b += 2) {
        const float sc = row_sc_half_div255 * (float)s_row[b];
        const uint8_t* pb = p_row + (size_t)b * 22u + byte_off;
        uint32_t raw = (uint32_t)pb[0] | ((uint32_t)pb[1] << 8);
        if (byte_off + 2 < 22) {
            raw |= ((uint32_t)pb[2] << 16);
        }
        const uint32_t code = (raw >> bit_shift) & 0x7FFu;
        const char4 c0 = *(const char4*)(s_cb + code * 8u);
        const char4 c1 = *(const char4*)(s_cb + code * 8u + 4u);
        const int xb = (b << 7) + (idx_in_blk << 3);

        float dot = 0.0f;
        dot = fmaf((float)c0.x, s_x[xb + 0], dot);
        dot = fmaf((float)c0.y, s_x[xb + 1], dot);
        dot = fmaf((float)c0.z, s_x[xb + 2], dot);
        dot = fmaf((float)c0.w, s_x[xb + 3], dot);
        dot = fmaf((float)c1.x, s_x[xb + 4], dot);
        dot = fmaf((float)c1.y, s_x[xb + 5], dot);
        dot = fmaf((float)c1.z, s_x[xb + 6], dot);
        dot = fmaf((float)c1.w, s_x[xb + 7], dot);
        acc = fmaf(dot, sc, acc);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(mask, acc, off);
    }
    return acc;
}

// Fused E8-11 Gate + Up + SwiGLU_10:
// Grid: (ceil(INTER/8), t * top_k, 1), Block: (256, 1, 1), SMEM: 16384 + HIDDEN * 4 (36,864 B <= 48 KB).
extern "C" __global__ void fq15_e8_11_gate_up_swiglu_sm121(
    const int8_t*   __restrict__ codebook_2x,  // [2048, 8] int8
    const uint64_t* __restrict__ expert_ptrs,  // [384] or [t*top_k] if staged_mode=1
    const int32_t*  __restrict__ route_idx,    // [t * top_k]
    const float*    __restrict__ route_w,      // [t * top_k]
    const float*    __restrict__ x_rot,        // [t, HIDDEN]
    float*          __restrict__ h_out,        // [t * top_k, INTER]
    int t,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit,
    int staged_mode)
{
    const int pick = blockIdx.y;
    const int tok = pick / top_k;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_raw[];
    int8_t* s_cb = (int8_t*)smem_raw;
    float*  s_x  = (float*)(smem_raw + 16384);

    const int tid = threadIdx.x;
    const uint4* cb_src = (const uint4*)codebook_2x;
    uint4*       cb_dst = (uint4*)s_cb;
    for (int i = tid; i < 1024; i += 256) {
        cb_dst[i] = cb_src[i];
    }
    const float* x_tok = x_rot + (size_t)tok * (size_t)hidden;
    for (int i = tid; i < hidden; i += 256) {
        s_x[i] = x_tok[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= inter) return;

    const int ptr_idx = staged_mode ? pick : route_idx[pick];
    const float rw = route_w[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];

    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * 22u;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t rsc_bytes  = (size_t)inter * 4u;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + rsc_bytes;

    const uint8_t* w1_p = base;
    const uint8_t* w1_s = w1_p + pack_bytes;
    const float*   w1_r = (const float*)(w1_s + bsc_bytes);

    const uint8_t* w3_p = base + mat_bytes;
    const uint8_t* w3_s = w3_p + pack_bytes;
    const float*   w3_r = (const float*)(w3_s + bsc_bytes);

    const size_t row_p_off = (size_t)row * (size_t)blocks * 22u;
    const size_t row_s_off = (size_t)row * (size_t)blocks;

    float g_val = fq15_dot_e8_11_row(s_cb, w1_p + row_p_off, w1_s + row_s_off, w1_r[row] * (0.5f / 255.0f), s_x, blocks, lane);
    float u_val = fq15_dot_e8_11_row(s_cb, w3_p + row_p_off, w3_s + row_s_off, w3_r[row] * (0.5f / 255.0f), s_x, blocks, lane);

    if (lane == 0) {
        float g = fminf(g_val, swiglu_limit);
        float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
        float sig = 1.0f / (1.0f + expf(-g));
        float h = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((g * sig) * u) * rw));
        h_out[(size_t)pick * (size_t)inter + (size_t)row] = h;
    }
}

// Fused E8-11 Down Projection + Top-K Combine directly into BF16 output:
// Grid: (ceil(HIDDEN/8), t, 1), Block: (256, 1, 1), SMEM: 16384 + INTER * 4 (25,600 B <= 48 KB).
extern "C" __global__ void fq15_e8_11_down_combine_bf16_sm121(
    const int8_t*   __restrict__ codebook_2x,  // [2048, 8] int8
    const uint64_t* __restrict__ expert_ptrs,  // [384] or [t*top_k] if staged_mode=1
    const int32_t*  __restrict__ route_idx,    // [t * top_k]
    const float*    __restrict__ h_rot,        // [t * top_k, INTER]
    uint16_t*       __restrict__ out_bf16,     // [t, HIDDEN]
    int t,
    int top_k,
    int hidden,
    int inter,
    int staged_mode)
{
    const int tok = blockIdx.y;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_raw[];
    int8_t* s_cb = (int8_t*)smem_raw;
    float*  s_h  = (float*)(smem_raw + 16384);

    const int tid = threadIdx.x;
    const uint4* cb_src = (const uint4*)codebook_2x;
    uint4*       cb_dst = (uint4*)s_cb;
    for (int i = tid; i < 1024; i += 256) {
        cb_dst[i] = cb_src[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * 23u + 4u);
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * 22u;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;

    float total = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int pick = tok * top_k + s;
        const float* h_src = h_rot + (size_t)pick * (size_t)inter;
        for (int i = tid; i < inter; i += 256) {
            s_h[i] = h_src[i];
        }
        __syncthreads();

        if (row < hidden) {
            const int ptr_idx = staged_mode ? pick : route_idx[pick];
            const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
            const uint8_t* w2_p = base + 2u * w13_mat;
            const uint8_t* w2_s = w2_p + w2_pack_bytes;
            const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

            const size_t row_p_off = (size_t)row * (size_t)i_blocks * 22u;
            const size_t row_s_off = (size_t)row * (size_t)i_blocks;
            float d_val = fq15_dot_e8_11_row(s_cb, w2_p + row_p_off, w2_s + row_s_off, w2_r[row] * (0.5f / 255.0f), s_h, i_blocks, lane);
            if (lane == 0) {
                total += fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d_val));
            }
        }
        __syncthreads();
    }

    if (row < hidden && lane == 0) {
        out_bf16[(size_t)tok * (size_t)hidden + (size_t)row] = fq15_f32_to_bf16_rn(total);
    }
}



// ===========================================================================
// DeepSeek-V4.1 NVFP4 Dense Spine Kernels (`ATLAS_DSV41_NVFP4_SPINE=1`)
// Quantizes block-32x32 FP8_E4M3 + UE8M0 weights to block-16 NVFP4 (E2M1 + u8 scale + f32 row scale)
// for ~2x faster decode GEMV (`dsv41_nvfp4_gemv_m1_sm121` / `dsv41_nvfp4_gemv_rows_sm121`).
// ===========================================================================

__device__ __forceinline__ float dsv41_fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 7u;
    float val;
    if (e == 0u) {
        val = ldexpf((float)m, -9);
    } else if (e == 15u && m == 7u) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    }
    return s ? -val : val;
}

__device__ __forceinline__ uint8_t dsv41_f32_to_e2m1_nib(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t code;
    if      (a < 0.25f) code = 0u; // 0.0
    else if (a < 0.75f) code = 1u; // 0.5
    else if (a < 1.25f) code = 2u; // 1.0
    else if (a < 1.75f) code = 3u; // 1.5
    else if (a < 2.50f) code = 4u; // 2.0
    else if (a < 3.50f) code = 5u; // 3.0
    else if (a < 5.00f) code = 6u; // 4.0
    else                code = 7u; // 6.0
    return sign | code;
}

__device__ __forceinline__ float dsv41_e2m1_nib_to_f32(uint32_t nib) {
    static const float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 15u];
}

// Quantize [N, K] FP8_E4M3 + [ceil(N/32), ceil(K/32)] UE8M0 -> NVFP4 (block-16):
//   out_e2m1:  [N, K/2] uint8
//   out_bscale:[N, K/16] uint8
//   out_rscale:[N] float
// Grid: (N, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_quant_fp8_to_nvfp4_sm121(
    const uint8_t* __restrict__ fp8_w,
    const uint8_t* __restrict__ e8m0_s,
    uint8_t*       __restrict__ out_e2m1,
    uint8_t*       __restrict__ out_bscale,
    float*         __restrict__ out_rscale,
    int N,
    int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int g16 = K >> 4;
    const int s_cols = (K + 31) >> 5;
    const uint8_t* w_row = fp8_w + (size_t)row * (size_t)K;
    const uint8_t* s_row = e8m0_s + (size_t)(row >> 5) * (size_t)s_cols;

    // Pass 1: find row max block-16 amax
    float local_max = 0.0f;
    for (int g = tid; g < g16; g += blockDim.x) {
        const float sc32 = __uint_as_float(((uint32_t)s_row[g >> 1]) << 23);
        const int base = g << 4;
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = fabsf(dsv41_fp8_e4m3_to_f32(w_row[base + j]) * sc32);
            bmax = fmaxf(bmax, v);
        }
        local_max = fmaxf(local_max, bmax);
    }

    __shared__ float s_red[4];
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(mask, local_max, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = local_max;
    __syncthreads();
    float row_amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    float row_sc = fmaxf(row_amax / 6.0f, 1e-8f);
    if (tid == 0) out_rscale[row] = row_sc;

    // Pass 2: quantize each 16-element group to E2M1 + u8 scale with 4-point MSE clip grid
    // ({0.80, 0.86, 0.92, 1.00} of block amax; minimizes ||w_b - w_hat_b(c)||_2^2 with zero extra bytes/FLOPs).
    constexpr float CLIP_GRID[4] = {0.80f, 0.86f, 0.92f, 1.00f};
    uint8_t* p_row = out_e2m1 + (size_t)row * (size_t)(K >> 1);
    uint8_t* bs_row = out_bscale + (size_t)row * (size_t)g16;
    for (int g = tid; g < g16; g += blockDim.x) {
        const float sc32 = __uint_as_float(((uint32_t)s_row[g >> 1]) << 23);
        const int base = g << 4;
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            vals[j] = dsv41_fp8_e4m3_to_f32(w_row[base + j]) * sc32;
            bmax = fmaxf(bmax, fabsf(vals[j]));
        }
        uint8_t qsc = (uint8_t)fminf(fmaxf(rintf(((bmax / 6.0f) / row_sc) * 255.0f), 0.0f), 255.0f);
        if (bmax > 0.0f) {
            float best_mse = 1e38f;
            uint8_t prev_qsc = 0u;
            bool have_prev = false;
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const float cand_bsc = (bmax * CLIP_GRID[ci]) / 6.0f;
                const uint8_t cand_qsc =
                    (uint8_t)fminf(fmaxf(rintf((cand_bsc / row_sc) * 255.0f), 0.0f), 255.0f);
                if (have_prev && cand_qsc == prev_qsc) continue;
                have_prev = true;
                prev_qsc = cand_qsc;
                const float cand_eff = row_sc * ((float)cand_qsc * (1.0f / 255.0f));
                const float cand_inv = (cand_eff > 1e-12f) ? (1.0f / cand_eff) : 0.0f;
                float mse = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t nib = dsv41_f32_to_e2m1_nib(vals[j] * cand_inv);
                    const float err = vals[j] - dsv41_e2m1_nib_to_f32(nib) * cand_eff;
                    mse = fmaf(err, err, mse);
                }
                if (mse <= best_mse) {
                    best_mse = mse;
                    qsc = cand_qsc;
                }
            }
        }
        bs_row[g] = qsc;
        float eff_sc = row_sc * ((float)qsc * (1.0f / 255.0f));
        float inv_sc = (eff_sc > 1e-12f) ? (1.0f / eff_sc) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = dsv41_f32_to_e2m1_nib(vals[2 * j] * inv_sc);
            uint8_t hi = dsv41_f32_to_e2m1_nib(vals[2 * j + 1] * inv_sc);
            p_row[(g << 3) + j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

// ---------------------------------------------------------------------------
// Fast Blackwell sm_121f helpers for NVFP4 GEMV / Split-K Tensor Core / Dequant
// ---------------------------------------------------------------------------

__device__ __forceinline__ void dsv41_decode_e2m1x8_f16x2(
    uint32_t p, __half2& h0, __half2& h1, __half2& h2, __half2& h3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r0, r1, r2, r3;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(p));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
#else
    h0 = __floats2half2_rn(dsv41_e2m1_nib_to_f32(p & 15u), dsv41_e2m1_nib_to_f32((p >> 4) & 15u));
    h1 = __floats2half2_rn(dsv41_e2m1_nib_to_f32((p >> 8) & 15u), dsv41_e2m1_nib_to_f32((p >> 12) & 15u));
    h2 = __floats2half2_rn(dsv41_e2m1_nib_to_f32((p >> 16) & 15u), dsv41_e2m1_nib_to_f32((p >> 20) & 15u));
    h3 = __floats2half2_rn(dsv41_e2m1_nib_to_f32((p >> 24) & 15u), dsv41_e2m1_nib_to_f32((p >> 28) & 15u));
#endif
}

__device__ __forceinline__ float dsv41_dot8_f16_bf16(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3, uint4 xv)
{
    const float2 w0 = __half22float2(h0);
    const float2 w1 = __half22float2(h1);
    const float2 w2 = __half22float2(h2);
    const float2 w3 = __half22float2(h3);
    float d = 0.0f;
    d = fmaf(w0.x, __uint_as_float((xv.x & 0xFFFFu) << 16), d);
    d = fmaf(w0.y, __uint_as_float(xv.x & 0xFFFF0000u), d);
    d = fmaf(w1.x, __uint_as_float((xv.y & 0xFFFFu) << 16), d);
    d = fmaf(w1.y, __uint_as_float(xv.y & 0xFFFF0000u), d);
    d = fmaf(w2.x, __uint_as_float((xv.z & 0xFFFFu) << 16), d);
    d = fmaf(w2.y, __uint_as_float(xv.z & 0xFFFF0000u), d);
    d = fmaf(w3.x, __uint_as_float((xv.w & 0xFFFFu) << 16), d);
    d = fmaf(w3.y, __uint_as_float(xv.w & 0xFFFF0000u), d);
    return d;
}

// Pure-ALU exact 4-nibble E2M1 -> 2x BF16x2 (0-ULP; all 16 E2M1 values are exact in BF16).
__device__ __forceinline__ void dsv41_e2m1x4_to_bf16x2x2(
    uint32_t p16, uint32_t& bf0, uint32_t& bf1)
{
    static constexpr uint32_t HI0 = 0x3f3f3f00u, HI1 = 0x40404040u;
    static constexpr uint32_t LO0 = 0xc0800000u, LO1 = 0xc0804000u;
    const uint32_t sel = p16 & 0x7777u;
    uint32_t hi, lo;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(HI0), "r"(HI1), "r"(sel));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(LO0), "r"(LO1), "r"(sel));
    const uint32_t s0 = ((p16 & 0x0008u) << 12) | ((p16 & 0x0080u) << 24);
    const uint32_t s1 = ((p16 & 0x0800u) <<  4) | ((p16 & 0x8000u) << 16);
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(bf0) : "r"(lo), "r"(hi));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(bf1) : "r"(lo), "r"(hi));
    bf0 |= s0;
    bf1 |= s1;
}

__device__ __forceinline__ uint16_t dsv41_swiglu_bf16_rn(float g, float u, float limit) {
    // Round gate and up to bf16 first to match unfused w1->bf16 + w3->bf16 + dsv41_swiglu exactly.
    g = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(g));
    u = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(u));
    if (limit > 0.0f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
    }
    return fq15_f32_to_bf16_rn((g / (1.0f + expf(-g))) * u);
}

// Fast 4-warp M=1 NVFP4 GEMV using 128-bit weight loads (`uint4` = 32 weights = 2 blocks) +
// native Blackwell `cvt.rn.f16x2.e2m1x2` (~241 GB/s cold DRAM on GB10).
// Requires `K % 32 == 0`.
// Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_nvfp4_gemv_m1_sm121(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w_e2m1,
    const uint8_t*  __restrict__ w_bscale,
    const float*    __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16,
    int N,
    int K,
    int n_per_group,
    int x_group_stride)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int grp = (n_per_group > 0 && n_per_group < N) ? (row / n_per_group) : 0;
    const size_t x_grp_off = (size_t)grp * (size_t)x_group_stride;

    const int g32 = K >> 5;
    const uint4*    p_row128 = (const uint4*)(w_e2m1 + (size_t)row * (size_t)(K >> 1));
    const uint16_t* bs_row16 = (const uint16_t*)(w_bscale + (size_t)row * (size_t)(K >> 4));
    const float     row_sc   = w_rscale[row] * (1.0f / 255.0f);
    const uint4*    x_row128 = (const uint4*)(x_bf16 + x_grp_off);

    float acc = 0.0f;
    for (int g = lane; g < g32; g += 32) {
        const uint4 p16 = p_row128[g];
        const uint16_t bs2 = bs_row16[g];
        const float sc0 = row_sc * (float)(bs2 & 0xFFu);
        const float sc1 = row_sc * (float)(bs2 >> 8);
        __half2 h0, h1, h2, h3;
        dsv41_decode_e2m1x8_f16x2(p16.x, h0, h1, h2, h3);
        float d0 = dsv41_dot8_f16_bf16(h0, h1, h2, h3, x_row128[4 * g + 0]);
        dsv41_decode_e2m1x8_f16x2(p16.y, h0, h1, h2, h3);
        d0 += dsv41_dot8_f16_bf16(h0, h1, h2, h3, x_row128[4 * g + 1]);
        acc = fmaf(d0, sc0, acc);

        dsv41_decode_e2m1x8_f16x2(p16.z, h0, h1, h2, h3);
        float d1 = dsv41_dot8_f16_bf16(h0, h1, h2, h3, x_row128[4 * g + 2]);
        dsv41_decode_e2m1x8_f16x2(p16.w, h0, h1, h2, h3);
        d1 += dsv41_dot8_f16_bf16(h0, h1, h2, h3, x_row128[4 * g + 3]);
        acc = fmaf(d1, sc1, acc);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    if (lane == 0) out_bf16[row] = fq15_f32_to_bf16_rn(acc);
}

// Split-K-in-CTA Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) NVFP4 GEMM
// for M in 2..=32 (DSpark verify, C=2..8 decode, and batched C=2..6 DSpark verify up to k=5).
// Exact FP32 per-16-block scaling after each k=16 MMA (99.95% bit-exact to scalar FP32 GEMV,
// 2.0-2.1x faster at M=12..16; reads weights ONCE across all rows for M=17..=32). Supports
// grouped `wo_a` (`n_per_group` must be a multiple of 8).
// Requires `K % 128 == 0`, `ldx % 2 == 0`, `x_group_stride % 2 == 0`.
template <int WARPS_K, int M_CAP>
__device__ __forceinline__ void dsv41_nvfp4_tc_splitk_impl(
    const uint16_t* __restrict__ x_bf16,
    int ldx,
    const uint8_t*  __restrict__ w_e2m1,
    const uint8_t*  __restrict__ w_bscale,
    const float*    __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16,
    int ldo,
    int N,
    int K,
    int M,
    int n_per_group,
    int x_group_stride)
{
    const int wk     = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int n_base = blockIdx.x * 8;
    if (n_base >= N) return;

    const int x_grp = (n_per_group > 0 && n_per_group < N) ? (n_base / n_per_group) : 0;
    const size_t x_grp_off = (size_t)x_grp * (size_t)x_group_stride;

    const int grp = lane >> 2;
    const int qid = lane & 3;
    const int row_n = n_base + grp;
    const bool valid_n = (row_n < N);

    const uint4*    w_ptr  = valid_n ? (const uint4*)(w_e2m1 + (size_t)row_n * (size_t)(K >> 1)) : nullptr;
    const uint64_t* bs_ptr = valid_n ? (const uint64_t*)(w_bscale + (size_t)row_n * (size_t)(K >> 4)) : nullptr;

    const uint32_t* x_r0 = (grp < M)
        ? (const uint32_t*)(x_bf16 + (size_t)grp * (size_t)ldx + x_grp_off) : nullptr;
    const uint32_t* x_r1 = (M_CAP > 8 && (grp + 8 < M))
        ? (const uint32_t*)(x_bf16 + (size_t)(grp + 8) * (size_t)ldx + x_grp_off) : nullptr;
    const uint32_t* x_r2 = (M_CAP > 16 && (grp + 16 < M))
        ? (const uint32_t*)(x_bf16 + (size_t)(grp + 16) * (size_t)ldx + x_grp_off) : nullptr;
    const uint32_t* x_r3 = (M_CAP > 16 && (grp + 24 < M))
        ? (const uint32_t*)(x_bf16 + (size_t)(grp + 24) * (size_t)ldx + x_grp_off) : nullptr;

    const int src_lane0 = (qid * 2) * 4;
    const int src_lane1 = (qid * 2 + 1) * 4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const int n_chunks = K >> 7;

    for (int ch = wk; ch < n_chunks; ch += WARPS_K) {
        const uint4 w16 = valid_n ? __ldg(&w_ptr[ch * 4 + qid]) : make_uint4(0, 0, 0, 0);
        const uint64_t my_bs8 = valid_n ? __ldg(&bs_ptr[ch]) : 0ull;

        const uint32_t bs_lo0 = __shfl_sync(0xffffffffu, (uint32_t)(my_bs8 & 0xffffffffull), src_lane0);
        const uint32_t bs_hi0 = __shfl_sync(0xffffffffu, (uint32_t)(my_bs8 >> 32), src_lane0);
        const uint32_t bs_lo1 = __shfl_sync(0xffffffffu, (uint32_t)(my_bs8 & 0xffffffffull), src_lane1);
        const uint32_t bs_hi1 = __shfl_sync(0xffffffffu, (uint32_t)(my_bs8 >> 32), src_lane1);

        const int x_ch = ch << 6;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int src_q = s >> 1;
            const uint32_t p_lo = __shfl_sync(0xffffffffu, (s & 1) ? w16.z : w16.x, src_q, 4);
            const uint32_t p_hi = __shfl_sync(0xffffffffu, (s & 1) ? w16.w : w16.y, src_q, 4);

            const uint32_t byte_lo = (p_lo >> (qid * 8)) & 0xFFu;
            const uint32_t byte_hi = (p_hi >> (qid * 8)) & 0xFFu;
            uint32_t b0, b1;
            dsv41_e2m1x4_to_bf16x2x2(byte_lo | (byte_hi << 8), b0, b1);

            const int xc = x_ch + s * 8 + qid;
            const uint32_t a0 = x_r0 ? __ldg(&x_r0[xc]) : 0u;
            const uint32_t a2 = x_r0 ? __ldg(&x_r0[xc + 4]) : 0u;
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (M_CAP > 8) {
                a1 = x_r1 ? __ldg(&x_r1[xc]) : 0u;
                a3 = x_r1 ? __ldg(&x_r1[xc + 4]) : 0u;
            }

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

            const float sc0 = (float)(((s < 4 ? bs_lo0 : bs_hi0) >> ((s & 3) * 8)) & 0xFFu);
            const float sc1 = (float)(((s < 4 ? bs_lo1 : bs_hi1) >> ((s & 3) * 8)) & 0xFFu);
            acc0 = fmaf(d0, sc0, acc0);
            acc1 = fmaf(d1, sc1, acc1);
            if constexpr (M_CAP > 8) {
                acc2 = fmaf(d2, sc0, acc2);
                acc3 = fmaf(d3, sc1, acc3);
            }
            if constexpr (M_CAP > 16) {
                const uint32_t a4 = x_r2 ? __ldg(&x_r2[xc]) : 0u;
                const uint32_t a6 = x_r2 ? __ldg(&x_r2[xc + 4]) : 0u;
                const uint32_t a5 = x_r3 ? __ldg(&x_r3[xc]) : 0u;
                const uint32_t a7 = x_r3 ? __ldg(&x_r3[xc + 4]) : 0u;
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
                    : "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(b0), "r"(b1));
                acc4 = fmaf(e0, sc0, acc4);
                acc5 = fmaf(e1, sc1, acc5);
                acc6 = fmaf(e2, sc0, acc6);
                acc7 = fmaf(e3, sc1, acc7);
            }
        }
    }

    constexpr int SMEM_SLOTS = (M_CAP > 16) ? 8 : 4;
    __shared__ float smem[WARPS_K][32][SMEM_SLOTS];
    smem[wk][lane][0] = acc0;
    smem[wk][lane][1] = acc1;
    if constexpr (M_CAP > 8) {
        smem[wk][lane][2] = acc2;
        smem[wk][lane][3] = acc3;
    }
    if constexpr (M_CAP > 16) {
        smem[wk][lane][4] = acc4;
        smem[wk][lane][5] = acc5;
        smem[wk][lane][6] = acc6;
        smem[wk][lane][7] = acc7;
    }
    __syncthreads();

    if (wk == 0) {
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            acc0 += smem[w][lane][0];
            acc1 += smem[w][lane][1];
            if constexpr (M_CAP > 8) {
                acc2 += smem[w][lane][2];
                acc3 += smem[w][lane][3];
            }
            if constexpr (M_CAP > 16) {
                acc4 += smem[w][lane][4];
                acc5 += smem[w][lane][5];
                acc6 += smem[w][lane][6];
                acc7 += smem[w][lane][7];
            }
        }
        const int col0 = n_base + qid * 2;
        const int col1 = col0 + 1;
        const float rsc0 = (col0 < N) ? (w_rscale[col0] * (1.0f / 255.0f)) : 0.0f;
        const float rsc1 = (col1 < N) ? (w_rscale[col1] * (1.0f / 255.0f)) : 0.0f;
        if (grp < M) {
            if (col0 < N) out_bf16[(size_t)grp * (size_t)ldo + (size_t)col0] = fq15_f32_to_bf16_rn(acc0 * rsc0);
            if (col1 < N) out_bf16[(size_t)grp * (size_t)ldo + (size_t)col1] = fq15_f32_to_bf16_rn(acc1 * rsc1);
        }
        if constexpr (M_CAP > 8) {
            if (grp + 8 < M) {
                if (col0 < N) out_bf16[(size_t)(grp + 8) * (size_t)ldo + (size_t)col0] = fq15_f32_to_bf16_rn(acc2 * rsc0);
                if (col1 < N) out_bf16[(size_t)(grp + 8) * (size_t)ldo + (size_t)col1] = fq15_f32_to_bf16_rn(acc3 * rsc1);
            }
        }
        if constexpr (M_CAP > 16) {
            if (grp + 16 < M) {
                if (col0 < N) out_bf16[(size_t)(grp + 16) * (size_t)ldo + (size_t)col0] = fq15_f32_to_bf16_rn(acc4 * rsc0);
                if (col1 < N) out_bf16[(size_t)(grp + 16) * (size_t)ldo + (size_t)col1] = fq15_f32_to_bf16_rn(acc5 * rsc1);
            }
            if (grp + 24 < M) {
                if (col0 < N) out_bf16[(size_t)(grp + 24) * (size_t)ldo + (size_t)col0] = fq15_f32_to_bf16_rn(acc6 * rsc0);
                if (col1 < N) out_bf16[(size_t)(grp + 24) * (size_t)ldo + (size_t)col1] = fq15_f32_to_bf16_rn(acc7 * rsc1);
            }
        }
    }
}

// Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_nvfp4_tc_m8_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_e2m1,
    const uint8_t*  __restrict__ w_bscale,
    const float*    __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, int n_per_group, int x_group_stride)
{
    dsv41_nvfp4_tc_splitk_impl<8, 8>(
        x_bf16, ldx, w_e2m1, w_bscale, w_rscale, out_bf16, ldo, N, K, M, n_per_group, x_group_stride);
}

// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_nvfp4_tc_m16_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_e2m1,
    const uint8_t*  __restrict__ w_bscale,
    const float*    __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, int n_per_group, int x_group_stride)
{
    dsv41_nvfp4_tc_splitk_impl<4, 16>(
        x_bf16, ldx, w_e2m1, w_bscale, w_rscale, out_bf16, ldo, N, K, M, n_per_group, x_group_stride);
}

// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_nvfp4_tc_m32_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_e2m1,
    const uint8_t*  __restrict__ w_bscale,
    const float*    __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, int n_per_group, int x_group_stride)
{
    dsv41_nvfp4_tc_splitk_impl<4, 32>(
        x_bf16, ldx, w_e2m1, w_bscale, w_rscale, out_bf16, ldo, N, K, M, n_per_group, x_group_stride);
}

// High-reuse N_CTA=32 (4 warps x N=8, zero split-K, SMEM-cached x) NVFP4 TC GEMM for M <= 64.
// Cuts L2 activation traffic 4x vs N_CTA=8 split-K and eliminates final split-K reduction.
// Requires K % 128 == 0, ldx % 8 == 0, x_group_stride % 8 == 0, and (n_per_group == N || n_per_group % 32 == 0).
template <int M_CAP>
__device__ __forceinline__ void dsv41_nvfp4_tc_n32_impl(
    const uint16_t* __restrict__ x_bf16,
    int ldx,
    const uint8_t*  __restrict__ w_e2m1,
    const uint8_t*  __restrict__ w_bscale,
    const float*    __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16,
    int ldo,
    int N,
    int K,
    int M,
    int n_per_group,
    int x_group_stride)
{
    static_assert(M_CAP == 16 || M_CAP == 32 || M_CAP == 64, "M_CAP must be 16, 32, or 64");
    constexpr int MT = M_CAP / 16;
    constexpr int X_STRIDE = 136; // 128 bf16 + 8 pad (16-byte aligned, bank-conflict-free)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cta_n0 = blockIdx.x * 32;
    if (cta_n0 >= N) return;

    const int n_base = cta_n0 + warp * 8;
    const int grp = lane >> 2;
    const int qid = lane & 3;
    const int row_n = n_base + grp;
    const bool valid_n = (row_n < N);

    const int cta_grp = (n_per_group > 0 && n_per_group < N) ? (cta_n0 / n_per_group) : 0;
    const size_t x_grp_off = (size_t)cta_grp * (size_t)x_group_stride;

    const uint4*    w_ptr  = valid_n ? (const uint4*)(w_e2m1 + (size_t)row_n * (size_t)(K >> 1)) : nullptr;
    const uint64_t* bs_ptr = valid_n ? (const uint64_t*)(w_bscale + (size_t)row_n * (size_t)(K >> 4)) : nullptr;

    const int src_lane0 = (qid * 2) * 4;
    const int src_lane1 = (qid * 2 + 1) * 4;

    __shared__ __align__(16) uint16_t sx[M_CAP][X_STRIDE];

    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    const int r0 = tid >> 4;
    const int c8 = tid & 15;
    const int n_chunks = K >> 7;
    for (int ch = 0; ch < n_chunks; ++ch) {
        #pragma unroll
        for (int rb = 0; rb < M_CAP; rb += 8) {
            const int r = rb + r0;
            const uint4 v = (r < M)
                ? __ldg((const uint4*)(x_bf16 + (size_t)r * (size_t)ldx + x_grp_off + (size_t)(ch << 7) + (size_t)(c8 << 3)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(&sx[r][c8 << 3]) = v;
        }
        __syncthreads();

        const uint4 w16 = valid_n ? __ldg(&w_ptr[ch * 4 + qid]) : make_uint4(0u, 0u, 0u, 0u);
        const uint64_t my_bs8 = valid_n ? __ldg(&bs_ptr[ch]) : 0ull;

        const uint32_t bs_lo0 = __shfl_sync(0xffffffffu, (uint32_t)(my_bs8 & 0xffffffffull), src_lane0);
        const uint32_t bs_hi0 = __shfl_sync(0xffffffffu, (uint32_t)(my_bs8 >> 32), src_lane0);
        const uint32_t bs_lo1 = __shfl_sync(0xffffffffu, (uint32_t)(my_bs8 & 0xffffffffull), src_lane1);
        const uint32_t bs_hi1 = __shfl_sync(0xffffffffu, (uint32_t)(my_bs8 >> 32), src_lane1);

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int src_q = s >> 1;
            const uint32_t p_lo = __shfl_sync(0xffffffffu, (s & 1) ? w16.z : w16.x, src_q, 4);
            const uint32_t p_hi = __shfl_sync(0xffffffffu, (s & 1) ? w16.w : w16.y, src_q, 4);
            const uint32_t byte_lo = (p_lo >> (qid * 8)) & 0xFFu;
            const uint32_t byte_hi = (p_hi >> (qid * 8)) & 0xFFu;
            uint32_t b0, b1;
            dsv41_e2m1x4_to_bf16x2x2(byte_lo | (byte_hi << 8), b0, b1);

            const float sc0 = (float)(((s < 4 ? bs_lo0 : bs_hi0) >> ((s & 3) * 8)) & 0xFFu);
            const float sc1 = (float)(((s < 4 ? bs_lo1 : bs_hi1) >> ((s & 3) * 8)) & 0xFFu);

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t* sr0 = (const uint32_t*)(&sx[mt * 16 + grp][s * 16]);
                const uint32_t* sr1 = (const uint32_t*)(&sx[mt * 16 + grp + 8][s * 16]);
                const uint32_t a0 = sr0[qid];
                const uint32_t a2 = sr0[qid + 4];
                const uint32_t a1 = sr1[qid];
                const uint32_t a3 = sr1[qid + 4];
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                acc[mt][0] = fmaf(d0, sc0, acc[mt][0]);
                acc[mt][1] = fmaf(d1, sc1, acc[mt][1]);
                acc[mt][2] = fmaf(d2, sc0, acc[mt][2]);
                acc[mt][3] = fmaf(d3, sc1, acc[mt][3]);
            }
        }
        __syncthreads();
    }

    const int col0 = n_base + qid * 2;
    const int col1 = col0 + 1;
    const float rsc0 = (col0 < N) ? (w_rscale[col0] * (1.0f / 255.0f)) : 0.0f;
    const float rsc1 = (col1 < N) ? (w_rscale[col1] * (1.0f / 255.0f)) : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m0 = mt * 16 + grp;
        if (m0 < M) {
            if (col0 < N) out_bf16[(size_t)m0 * (size_t)ldo + (size_t)col0] = fq15_f32_to_bf16_rn(acc[mt][0] * rsc0);
            if (col1 < N) out_bf16[(size_t)m0 * (size_t)ldo + (size_t)col1] = fq15_f32_to_bf16_rn(acc[mt][1] * rsc1);
        }
        if (m0 + 8 < M) {
            if (col0 < N) out_bf16[(size_t)(m0 + 8) * (size_t)ldo + (size_t)col0] = fq15_f32_to_bf16_rn(acc[mt][2] * rsc0);
            if (col1 < N) out_bf16[(size_t)(m0 + 8) * (size_t)ldo + (size_t)col1] = fq15_f32_to_bf16_rn(acc[mt][3] * rsc1);
        }
    }
}

// Grid: (ceil(N / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_nvfp4_tc_n32_m16_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_e2m1, const uint8_t* __restrict__ w_bscale, const float* __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, int n_per_group, int x_group_stride)
{
    dsv41_nvfp4_tc_n32_impl<16>(
        x_bf16, ldx, w_e2m1, w_bscale, w_rscale, out_bf16, ldo, N, K, M, n_per_group, x_group_stride);
}

// Grid: (ceil(N / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_nvfp4_tc_n32_m32_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_e2m1, const uint8_t* __restrict__ w_bscale, const float* __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, int n_per_group, int x_group_stride)
{
    dsv41_nvfp4_tc_n32_impl<32>(
        x_bf16, ldx, w_e2m1, w_bscale, w_rscale, out_bf16, ldo, N, K, M, n_per_group, x_group_stride);
}

// Grid: (ceil(N / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 2) dsv41_nvfp4_tc_n32_m64_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_e2m1, const uint8_t* __restrict__ w_bscale, const float* __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, int n_per_group, int x_group_stride)
{
    dsv41_nvfp4_tc_n32_impl<64>(
        x_bf16, ldx, w_e2m1, w_bscale, w_rscale, out_bf16, ldo, N, K, M, n_per_group, x_group_stride);
}

// Fused NVFP4 shared expert gate (w1) + up (w3) + SwiGLU(limit) for M=1.
// Reads x once and eliminates s.gate/s.up traffic + 40 separate swiglu launches.
// Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_nvfp4_shared_swiglu_m1_sm121(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w1_e2m1,
    const uint8_t*  __restrict__ w1_bscale,
    const float*    __restrict__ w1_rscale,
    const uint8_t*  __restrict__ w3_e2m1,
    const uint8_t*  __restrict__ w3_bscale,
    const float*    __restrict__ w3_rscale,
    uint16_t*       __restrict__ out_bf16,
    int N,
    int K,
    float limit)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int g32 = K >> 5;
    const size_t p_off = (size_t)row * (size_t)(K >> 1);
    const size_t s_off = (size_t)row * (size_t)(K >> 4);
    const uint4*    p1_128 = (const uint4*)(w1_e2m1 + p_off);
    const uint16_t* s1_16  = (const uint16_t*)(w1_bscale + s_off);
    const float     r1_sc  = w1_rscale[row] * (1.0f / 255.0f);
    const uint4*    p3_128 = (const uint4*)(w3_e2m1 + p_off);
    const uint16_t* s3_16  = (const uint16_t*)(w3_bscale + s_off);
    const float     r3_sc  = w3_rscale[row] * (1.0f / 255.0f);
    const uint4*    x_128  = (const uint4*)x_bf16;

    float a1 = 0.0f, a3 = 0.0f;
    for (int g = lane; g < g32; g += 32) {
        const uint4 x0 = x_128[4 * g + 0];
        const uint4 x1 = x_128[4 * g + 1];
        const uint4 x2 = x_128[4 * g + 2];
        const uint4 x3 = x_128[4 * g + 3];
        __half2 h0, h1, h2, h3;

        const uint4 q1 = p1_128[g];
        const uint16_t bs1 = s1_16[g];
        dsv41_decode_e2m1x8_f16x2(q1.x, h0, h1, h2, h3);
        float d = dsv41_dot8_f16_bf16(h0, h1, h2, h3, x0);
        dsv41_decode_e2m1x8_f16x2(q1.y, h0, h1, h2, h3);
        d += dsv41_dot8_f16_bf16(h0, h1, h2, h3, x1);
        a1 = fmaf(d, r1_sc * (float)(bs1 & 0xFFu), a1);
        dsv41_decode_e2m1x8_f16x2(q1.z, h0, h1, h2, h3);
        d = dsv41_dot8_f16_bf16(h0, h1, h2, h3, x2);
        dsv41_decode_e2m1x8_f16x2(q1.w, h0, h1, h2, h3);
        d += dsv41_dot8_f16_bf16(h0, h1, h2, h3, x3);
        a1 = fmaf(d, r1_sc * (float)(bs1 >> 8), a1);

        const uint4 q3 = p3_128[g];
        const uint16_t bs3 = s3_16[g];
        dsv41_decode_e2m1x8_f16x2(q3.x, h0, h1, h2, h3);
        d = dsv41_dot8_f16_bf16(h0, h1, h2, h3, x0);
        dsv41_decode_e2m1x8_f16x2(q3.y, h0, h1, h2, h3);
        d += dsv41_dot8_f16_bf16(h0, h1, h2, h3, x1);
        a3 = fmaf(d, r3_sc * (float)(bs3 & 0xFFu), a3);
        dsv41_decode_e2m1x8_f16x2(q3.z, h0, h1, h2, h3);
        d = dsv41_dot8_f16_bf16(h0, h1, h2, h3, x2);
        dsv41_decode_e2m1x8_f16x2(q3.w, h0, h1, h2, h3);
        d += dsv41_dot8_f16_bf16(h0, h1, h2, h3, x3);
        a3 = fmaf(d, r3_sc * (float)(bs3 >> 8), a3);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a1 += __shfl_down_sync(mask, a1, off);
        a3 += __shfl_down_sync(mask, a3, off);
    }
    if (lane == 0) out_bf16[row] = dsv41_swiglu_bf16_rn(a1, a3, limit);
}

// Fused NVFP4 shared expert gate (w1) + up (w3) + SwiGLU(limit) Split-K CTA Tensor Core for M=2..=32.
template <int WARPS_K, int M_CAP>
__device__ __forceinline__ void dsv41_nvfp4_shared_swiglu_tc_impl(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w1_e2m1, const uint8_t* __restrict__ w1_bscale, const float* __restrict__ w1_rscale,
    const uint8_t*  __restrict__ w3_e2m1, const uint8_t* __restrict__ w3_bscale, const float* __restrict__ w3_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, float limit)
{
    const int wk     = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int n_base = blockIdx.x * 8;
    if (n_base >= N) return;

    const int grp = lane >> 2;
    const int qid = lane & 3;
    const int row_n = n_base + grp;
    const bool valid_n = (row_n < N);

    const size_t p_off = (size_t)row_n * (size_t)(K >> 1);
    const size_t s_off = (size_t)row_n * (size_t)(K >> 4);
    const uint4*    w1_ptr = valid_n ? (const uint4*)(w1_e2m1 + p_off) : nullptr;
    const uint64_t* b1_ptr = valid_n ? (const uint64_t*)(w1_bscale + s_off) : nullptr;
    const uint4*    w3_ptr = valid_n ? (const uint4*)(w3_e2m1 + p_off) : nullptr;
    const uint64_t* b3_ptr = valid_n ? (const uint64_t*)(w3_bscale + s_off) : nullptr;

    const uint32_t* x_r0 = (grp < M) ? (const uint32_t*)(x_bf16 + (size_t)grp * (size_t)ldx) : nullptr;
    const uint32_t* x_r1 = (M_CAP > 8 && (grp + 8 < M))
        ? (const uint32_t*)(x_bf16 + (size_t)(grp + 8) * (size_t)ldx) : nullptr;
    const uint32_t* x_r2 = (M_CAP > 16 && (grp + 16 < M))
        ? (const uint32_t*)(x_bf16 + (size_t)(grp + 16) * (size_t)ldx) : nullptr;
    const uint32_t* x_r3 = (M_CAP > 16 && (grp + 24 < M))
        ? (const uint32_t*)(x_bf16 + (size_t)(grp + 24) * (size_t)ldx) : nullptr;

    const int src_lane0 = (qid * 2) * 4;
    const int src_lane1 = (qid * 2 + 1) * 4;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    const int n_chunks = K >> 7;

    for (int ch = wk; ch < n_chunks; ch += WARPS_K) {
        const uint4 w1_16 = valid_n ? __ldg(&w1_ptr[ch * 4 + qid]) : make_uint4(0, 0, 0, 0);
        const uint64_t b1_8 = valid_n ? __ldg(&b1_ptr[ch]) : 0ull;
        const uint4 w3_16 = valid_n ? __ldg(&w3_ptr[ch * 4 + qid]) : make_uint4(0, 0, 0, 0);
        const uint64_t b3_8 = valid_n ? __ldg(&b3_ptr[ch]) : 0ull;

        const uint32_t b1_lo0 = __shfl_sync(0xffffffffu, (uint32_t)b1_8, src_lane0);
        const uint32_t b1_hi0 = __shfl_sync(0xffffffffu, (uint32_t)(b1_8 >> 32), src_lane0);
        const uint32_t b1_lo1 = __shfl_sync(0xffffffffu, (uint32_t)b1_8, src_lane1);
        const uint32_t b1_hi1 = __shfl_sync(0xffffffffu, (uint32_t)(b1_8 >> 32), src_lane1);

        const uint32_t b3_lo0 = __shfl_sync(0xffffffffu, (uint32_t)b3_8, src_lane0);
        const uint32_t b3_hi0 = __shfl_sync(0xffffffffu, (uint32_t)(b3_8 >> 32), src_lane0);
        const uint32_t b3_lo1 = __shfl_sync(0xffffffffu, (uint32_t)b3_8, src_lane1);
        const uint32_t b3_hi1 = __shfl_sync(0xffffffffu, (uint32_t)(b3_8 >> 32), src_lane1);

        const int x_ch = ch << 6;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int src_q = s >> 1;
            const int xc = x_ch + s * 8 + qid;
            const uint32_t a0 = x_r0 ? __ldg(&x_r0[xc]) : 0u;
            const uint32_t a2 = x_r0 ? __ldg(&x_r0[xc + 4]) : 0u;
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (M_CAP > 8) {
                a1 = x_r1 ? __ldg(&x_r1[xc]) : 0u;
                a3 = x_r1 ? __ldg(&x_r1[xc + 4]) : 0u;
            }
            uint32_t a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
            if constexpr (M_CAP > 16) {
                a4 = x_r2 ? __ldg(&x_r2[xc]) : 0u;
                a6 = x_r2 ? __ldg(&x_r2[xc + 4]) : 0u;
                a5 = x_r3 ? __ldg(&x_r3[xc]) : 0u;
                a7 = x_r3 ? __ldg(&x_r3[xc + 4]) : 0u;
            }
            {
                const uint32_t p_lo = __shfl_sync(0xffffffffu, (s & 1) ? w1_16.z : w1_16.x, src_q, 4);
                const uint32_t p_hi = __shfl_sync(0xffffffffu, (s & 1) ? w1_16.w : w1_16.y, src_q, 4);
                uint32_t b0, b1;
                dsv41_e2m1x4_to_bf16x2x2(
                    ((p_lo >> (qid * 8)) & 0xFFu) | (((p_hi >> (qid * 8)) & 0xFFu) << 8), b0, b1);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                const float sc0 = (float)(((s < 4 ? b1_lo0 : b1_hi0) >> ((s & 3) * 8)) & 0xFFu);
                const float sc1 = (float)(((s < 4 ? b1_lo1 : b1_hi1) >> ((s & 3) * 8)) & 0xFFu);
                g0 = fmaf(d0, sc0, g0); g1 = fmaf(d1, sc1, g1);
                if constexpr (M_CAP > 8) { g2 = fmaf(d2, sc0, g2); g3 = fmaf(d3, sc1, g3); }
                if constexpr (M_CAP > 16) {
                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
                        : "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(b0), "r"(b1));
                    g4 = fmaf(e0, sc0, g4); g5 = fmaf(e1, sc1, g5);
                    g6 = fmaf(e2, sc0, g6); g7 = fmaf(e3, sc1, g7);
                }
            }
            {
                const uint32_t p_lo = __shfl_sync(0xffffffffu, (s & 1) ? w3_16.z : w3_16.x, src_q, 4);
                const uint32_t p_hi = __shfl_sync(0xffffffffu, (s & 1) ? w3_16.w : w3_16.y, src_q, 4);
                uint32_t b0, b1;
                dsv41_e2m1x4_to_bf16x2x2(
                    ((p_lo >> (qid * 8)) & 0xFFu) | (((p_hi >> (qid * 8)) & 0xFFu) << 8), b0, b1);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                const float sc0 = (float)(((s < 4 ? b3_lo0 : b3_hi0) >> ((s & 3) * 8)) & 0xFFu);
                const float sc1 = (float)(((s < 4 ? b3_lo1 : b3_hi1) >> ((s & 3) * 8)) & 0xFFu);
                u0 = fmaf(d0, sc0, u0); u1 = fmaf(d1, sc1, u1);
                if constexpr (M_CAP > 8) { u2 = fmaf(d2, sc0, u2); u3 = fmaf(d3, sc1, u3); }
                if constexpr (M_CAP > 16) {
                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
                        : "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(b0), "r"(b1));
                    u4 = fmaf(e0, sc0, u4); u5 = fmaf(e1, sc1, u5);
                    u6 = fmaf(e2, sc0, u6); u7 = fmaf(e3, sc1, u7);
                }
            }
        }
    }

    constexpr int SMEM_SLOTS = (M_CAP > 16) ? 16 : 8;
    __shared__ float smem[WARPS_K][32][SMEM_SLOTS];
    smem[wk][lane][0] = g0; smem[wk][lane][1] = g1;
    smem[wk][lane][4] = u0; smem[wk][lane][5] = u1;
    if constexpr (M_CAP > 8) {
        smem[wk][lane][2] = g2; smem[wk][lane][3] = g3;
        smem[wk][lane][6] = u2; smem[wk][lane][7] = u3;
    }
    if constexpr (M_CAP > 16) {
        smem[wk][lane][8]  = g4; smem[wk][lane][9]  = g5;
        smem[wk][lane][10] = g6; smem[wk][lane][11] = g7;
        smem[wk][lane][12] = u4; smem[wk][lane][13] = u5;
        smem[wk][lane][14] = u6; smem[wk][lane][15] = u7;
    }
    __syncthreads();

    if (wk == 0) {
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            g0 += smem[w][lane][0]; g1 += smem[w][lane][1];
            u0 += smem[w][lane][4]; u1 += smem[w][lane][5];
            if constexpr (M_CAP > 8) {
                g2 += smem[w][lane][2]; g3 += smem[w][lane][3];
                u2 += smem[w][lane][6]; u3 += smem[w][lane][7];
            }
            if constexpr (M_CAP > 16) {
                g4 += smem[w][lane][8];  g5 += smem[w][lane][9];
                g6 += smem[w][lane][10]; g7 += smem[w][lane][11];
                u4 += smem[w][lane][12]; u5 += smem[w][lane][13];
                u6 += smem[w][lane][14]; u7 += smem[w][lane][15];
            }
        }
        const int col0 = n_base + qid * 2;
        const int col1 = col0 + 1;
        const float r1_0 = (col0 < N) ? (w1_rscale[col0] * (1.0f / 255.0f)) : 0.0f;
        const float r1_1 = (col1 < N) ? (w1_rscale[col1] * (1.0f / 255.0f)) : 0.0f;
        const float r3_0 = (col0 < N) ? (w3_rscale[col0] * (1.0f / 255.0f)) : 0.0f;
        const float r3_1 = (col1 < N) ? (w3_rscale[col1] * (1.0f / 255.0f)) : 0.0f;
        if (grp < M) {
            if (col0 < N) out_bf16[(size_t)grp * (size_t)ldo + (size_t)col0] = dsv41_swiglu_bf16_rn(g0 * r1_0, u0 * r3_0, limit);
            if (col1 < N) out_bf16[(size_t)grp * (size_t)ldo + (size_t)col1] = dsv41_swiglu_bf16_rn(g1 * r1_1, u1 * r3_1, limit);
        }
        if constexpr (M_CAP > 8) {
            if (grp + 8 < M) {
                if (col0 < N) out_bf16[(size_t)(grp + 8) * (size_t)ldo + (size_t)col0] = dsv41_swiglu_bf16_rn(g2 * r1_0, u2 * r3_0, limit);
                if (col1 < N) out_bf16[(size_t)(grp + 8) * (size_t)ldo + (size_t)col1] = dsv41_swiglu_bf16_rn(g3 * r1_1, u3 * r3_1, limit);
            }
        }
        if constexpr (M_CAP > 16) {
            if (grp + 16 < M) {
                if (col0 < N) out_bf16[(size_t)(grp + 16) * (size_t)ldo + (size_t)col0] = dsv41_swiglu_bf16_rn(g4 * r1_0, u4 * r3_0, limit);
                if (col1 < N) out_bf16[(size_t)(grp + 16) * (size_t)ldo + (size_t)col1] = dsv41_swiglu_bf16_rn(g5 * r1_1, u5 * r3_1, limit);
            }
            if (grp + 24 < M) {
                if (col0 < N) out_bf16[(size_t)(grp + 24) * (size_t)ldo + (size_t)col0] = dsv41_swiglu_bf16_rn(g6 * r1_0, u6 * r3_0, limit);
                if (col1 < N) out_bf16[(size_t)(grp + 24) * (size_t)ldo + (size_t)col1] = dsv41_swiglu_bf16_rn(g7 * r1_1, u7 * r3_1, limit);
            }
        }
    }
}

// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_nvfp4_shared_swiglu_tc_m8_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w1_e2m1, const uint8_t* __restrict__ w1_bscale, const float* __restrict__ w1_rscale,
    const uint8_t*  __restrict__ w3_e2m1, const uint8_t* __restrict__ w3_bscale, const float* __restrict__ w3_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, float limit)
{
    dsv41_nvfp4_shared_swiglu_tc_impl<4, 8>(
        x_bf16, ldx, w1_e2m1, w1_bscale, w1_rscale, w3_e2m1, w3_bscale, w3_rscale, out_bf16, ldo, N, K, M, limit);
}

// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_nvfp4_shared_swiglu_tc_m16_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w1_e2m1, const uint8_t* __restrict__ w1_bscale, const float* __restrict__ w1_rscale,
    const uint8_t*  __restrict__ w3_e2m1, const uint8_t* __restrict__ w3_bscale, const float* __restrict__ w3_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, float limit)
{
    dsv41_nvfp4_shared_swiglu_tc_impl<4, 16>(
        x_bf16, ldx, w1_e2m1, w1_bscale, w1_rscale, w3_e2m1, w3_bscale, w3_rscale, out_bf16, ldo, N, K, M, limit);
}

// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_nvfp4_shared_swiglu_tc_m32_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w1_e2m1, const uint8_t* __restrict__ w1_bscale, const float* __restrict__ w1_rscale,
    const uint8_t*  __restrict__ w3_e2m1, const uint8_t* __restrict__ w3_bscale, const float* __restrict__ w3_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, float limit)
{
    dsv41_nvfp4_shared_swiglu_tc_impl<4, 32>(
        x_bf16, ldx, w1_e2m1, w1_bscale, w1_rscale, w3_e2m1, w3_bscale, w3_rscale, out_bf16, ldo, N, K, M, limit);
}

// High-reuse N_CTA=32 (4 warps x N=8, zero split-K, SMEM-cached x) fused shared SwiGLU for M <= 64.
// Requires K % 128 == 0, ldx % 8 == 0.
template <int M_CAP>
__device__ __forceinline__ void dsv41_nvfp4_shared_swiglu_tc_n32_impl(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w1_e2m1, const uint8_t* __restrict__ w1_bscale, const float* __restrict__ w1_rscale,
    const uint8_t*  __restrict__ w3_e2m1, const uint8_t* __restrict__ w3_bscale, const float* __restrict__ w3_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, float limit)
{
    static_assert(M_CAP == 16 || M_CAP == 32 || M_CAP == 64, "M_CAP must be 16, 32, or 64");
    constexpr int MT = M_CAP / 16;
    constexpr int X_STRIDE = 136;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cta_n0 = blockIdx.x * 32;
    if (cta_n0 >= N) return;

    const int n_base = cta_n0 + warp * 8;
    const int grp = lane >> 2;
    const int qid = lane & 3;
    const int row_n = n_base + grp;
    const bool valid_n = (row_n < N);

    const size_t p_off = (size_t)row_n * (size_t)(K >> 1);
    const size_t s_off = (size_t)row_n * (size_t)(K >> 4);
    const uint4*    w1_ptr = valid_n ? (const uint4*)(w1_e2m1 + p_off) : nullptr;
    const uint64_t* b1_ptr = valid_n ? (const uint64_t*)(w1_bscale + s_off) : nullptr;
    const uint4*    w3_ptr = valid_n ? (const uint4*)(w3_e2m1 + p_off) : nullptr;
    const uint64_t* b3_ptr = valid_n ? (const uint64_t*)(w3_bscale + s_off) : nullptr;

    const int src_lane0 = (qid * 2) * 4;
    const int src_lane1 = (qid * 2 + 1) * 4;

    __shared__ __align__(16) uint16_t sx[M_CAP][X_STRIDE];

    float g[MT][4], u[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        g[mt][0] = 0.0f; g[mt][1] = 0.0f; g[mt][2] = 0.0f; g[mt][3] = 0.0f;
        u[mt][0] = 0.0f; u[mt][1] = 0.0f; u[mt][2] = 0.0f; u[mt][3] = 0.0f;
    }

    const int r0 = tid >> 4;
    const int c8 = tid & 15;
    const int n_chunks = K >> 7;
    for (int ch = 0; ch < n_chunks; ++ch) {
        #pragma unroll
        for (int rb = 0; rb < M_CAP; rb += 8) {
            const int r = rb + r0;
            const uint4 v = (r < M)
                ? __ldg((const uint4*)(x_bf16 + (size_t)r * (size_t)ldx + (size_t)(ch << 7) + (size_t)(c8 << 3)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(&sx[r][c8 << 3]) = v;
        }
        __syncthreads();

        const uint4 w1_16 = valid_n ? __ldg(&w1_ptr[ch * 4 + qid]) : make_uint4(0u, 0u, 0u, 0u);
        const uint64_t b1_8 = valid_n ? __ldg(&b1_ptr[ch]) : 0ull;
        const uint4 w3_16 = valid_n ? __ldg(&w3_ptr[ch * 4 + qid]) : make_uint4(0u, 0u, 0u, 0u);
        const uint64_t b3_8 = valid_n ? __ldg(&b3_ptr[ch]) : 0ull;

        const uint32_t b1_lo0 = __shfl_sync(0xffffffffu, (uint32_t)b1_8, src_lane0);
        const uint32_t b1_hi0 = __shfl_sync(0xffffffffu, (uint32_t)(b1_8 >> 32), src_lane0);
        const uint32_t b1_lo1 = __shfl_sync(0xffffffffu, (uint32_t)b1_8, src_lane1);
        const uint32_t b1_hi1 = __shfl_sync(0xffffffffu, (uint32_t)(b1_8 >> 32), src_lane1);

        const uint32_t b3_lo0 = __shfl_sync(0xffffffffu, (uint32_t)b3_8, src_lane0);
        const uint32_t b3_hi0 = __shfl_sync(0xffffffffu, (uint32_t)(b3_8 >> 32), src_lane0);
        const uint32_t b3_lo1 = __shfl_sync(0xffffffffu, (uint32_t)b3_8, src_lane1);
        const uint32_t b3_hi1 = __shfl_sync(0xffffffffu, (uint32_t)(b3_8 >> 32), src_lane1);

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int src_q = s >> 1;
            const uint32_t p1_lo = __shfl_sync(0xffffffffu, (s & 1) ? w1_16.z : w1_16.x, src_q, 4);
            const uint32_t p1_hi = __shfl_sync(0xffffffffu, (s & 1) ? w1_16.w : w1_16.y, src_q, 4);
            uint32_t b10, b11;
            dsv41_e2m1x4_to_bf16x2x2(
                ((p1_lo >> (qid * 8)) & 0xFFu) | (((p1_hi >> (qid * 8)) & 0xFFu) << 8), b10, b11);
            const float sc10 = (float)(((s < 4 ? b1_lo0 : b1_hi0) >> ((s & 3) * 8)) & 0xFFu);
            const float sc11 = (float)(((s < 4 ? b1_lo1 : b1_hi1) >> ((s & 3) * 8)) & 0xFFu);

            const uint32_t p3_lo = __shfl_sync(0xffffffffu, (s & 1) ? w3_16.z : w3_16.x, src_q, 4);
            const uint32_t p3_hi = __shfl_sync(0xffffffffu, (s & 1) ? w3_16.w : w3_16.y, src_q, 4);
            uint32_t b30, b31;
            dsv41_e2m1x4_to_bf16x2x2(
                ((p3_lo >> (qid * 8)) & 0xFFu) | (((p3_hi >> (qid * 8)) & 0xFFu) << 8), b30, b31);
            const float sc30 = (float)(((s < 4 ? b3_lo0 : b3_hi0) >> ((s & 3) * 8)) & 0xFFu);
            const float sc31 = (float)(((s < 4 ? b3_lo1 : b3_hi1) >> ((s & 3) * 8)) & 0xFFu);

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t* sr0 = (const uint32_t*)(&sx[mt * 16 + grp][s * 16]);
                const uint32_t* sr1 = (const uint32_t*)(&sx[mt * 16 + grp + 8][s * 16]);
                const uint32_t a0 = sr0[qid];
                const uint32_t a2 = sr0[qid + 4];
                const uint32_t a1 = sr1[qid];
                const uint32_t a3 = sr1[qid + 4];
                {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
                    g[mt][0] = fmaf(d0, sc10, g[mt][0]);
                    g[mt][1] = fmaf(d1, sc11, g[mt][1]);
                    g[mt][2] = fmaf(d2, sc10, g[mt][2]);
                    g[mt][3] = fmaf(d3, sc11, g[mt][3]);
                }
                {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b30), "r"(b31));
                    u[mt][0] = fmaf(d0, sc30, u[mt][0]);
                    u[mt][1] = fmaf(d1, sc31, u[mt][1]);
                    u[mt][2] = fmaf(d2, sc30, u[mt][2]);
                    u[mt][3] = fmaf(d3, sc31, u[mt][3]);
                }
            }
        }
        __syncthreads();
    }

    const int col0 = n_base + qid * 2;
    const int col1 = col0 + 1;
    const float r1_0 = (col0 < N) ? (w1_rscale[col0] * (1.0f / 255.0f)) : 0.0f;
    const float r1_1 = (col1 < N) ? (w1_rscale[col1] * (1.0f / 255.0f)) : 0.0f;
    const float r3_0 = (col0 < N) ? (w3_rscale[col0] * (1.0f / 255.0f)) : 0.0f;
    const float r3_1 = (col1 < N) ? (w3_rscale[col1] * (1.0f / 255.0f)) : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m0 = mt * 16 + grp;
        if (m0 < M) {
            if (col0 < N) out_bf16[(size_t)m0 * (size_t)ldo + (size_t)col0] = dsv41_swiglu_bf16_rn(g[mt][0] * r1_0, u[mt][0] * r3_0, limit);
            if (col1 < N) out_bf16[(size_t)m0 * (size_t)ldo + (size_t)col1] = dsv41_swiglu_bf16_rn(g[mt][1] * r1_1, u[mt][1] * r3_1, limit);
        }
        if (m0 + 8 < M) {
            if (col0 < N) out_bf16[(size_t)(m0 + 8) * (size_t)ldo + (size_t)col0] = dsv41_swiglu_bf16_rn(g[mt][2] * r1_0, u[mt][2] * r3_0, limit);
            if (col1 < N) out_bf16[(size_t)(m0 + 8) * (size_t)ldo + (size_t)col1] = dsv41_swiglu_bf16_rn(g[mt][3] * r1_1, u[mt][3] * r3_1, limit);
        }
    }
}

// Grid: (ceil(N / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_nvfp4_shared_swiglu_tc_n32_m16_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w1_e2m1, const uint8_t* __restrict__ w1_bscale, const float* __restrict__ w1_rscale,
    const uint8_t*  __restrict__ w3_e2m1, const uint8_t* __restrict__ w3_bscale, const float* __restrict__ w3_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, float limit)
{
    dsv41_nvfp4_shared_swiglu_tc_n32_impl<16>(
        x_bf16, ldx, w1_e2m1, w1_bscale, w1_rscale, w3_e2m1, w3_bscale, w3_rscale, out_bf16, ldo, N, K, M, limit);
}

// Grid: (ceil(N / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 3) dsv41_nvfp4_shared_swiglu_tc_n32_m32_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w1_e2m1, const uint8_t* __restrict__ w1_bscale, const float* __restrict__ w1_rscale,
    const uint8_t*  __restrict__ w3_e2m1, const uint8_t* __restrict__ w3_bscale, const float* __restrict__ w3_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, float limit)
{
    dsv41_nvfp4_shared_swiglu_tc_n32_impl<32>(
        x_bf16, ldx, w1_e2m1, w1_bscale, w1_rscale, w3_e2m1, w3_bscale, w3_rscale, out_bf16, ldo, N, K, M, limit);
}

// Grid: (ceil(N / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 2) dsv41_nvfp4_shared_swiglu_tc_n32_m64_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w1_e2m1, const uint8_t* __restrict__ w1_bscale, const float* __restrict__ w1_rscale,
    const uint8_t*  __restrict__ w3_e2m1, const uint8_t* __restrict__ w3_bscale, const float* __restrict__ w3_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M, float limit)
{
    dsv41_nvfp4_shared_swiglu_tc_n32_impl<64>(
        x_bf16, ldx, w1_e2m1, w1_bscale, w1_rscale, w3_e2m1, w3_bscale, w3_rscale, out_bf16, ldo, N, K, M, limit);
}

// Zero-SMEM, 8-warp coalesced NVFP4 GEMV fallback for arbitrary M=1..8 shapes.
// Loads each 16-weight block ONCE (64-bit load) and activation row in 2x 128-bit loads,
// reusing decoded weights across all M rows in registers!
// Supports grouped activation slices (`n_per_group`, `x_group_stride`) identically to `dsv41_fp8_gemv_m8`.
// Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_nvfp4_gemv_rows_sm121(
    const uint16_t* __restrict__ x_bf16,     // [M, ldx]
    int ldx,
    const uint8_t*  __restrict__ w_e2m1,     // [N, K/2]
    const uint8_t*  __restrict__ w_bscale,   // [N, K/16]
    const float*    __restrict__ w_rscale,   // [N]
    uint16_t*       __restrict__ out_bf16,   // [M, ldo]
    int ldo,
    int N,
    int K,
    int M,
    int n_per_group,
    int x_group_stride)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int grp = (n_per_group > 0 && n_per_group < N) ? (row / n_per_group) : 0;
    const size_t x_grp_off = (size_t)grp * (size_t)x_group_stride;

    const int g16 = K >> 4;
    const uint64_t* p_row64 = (const uint64_t*)(w_e2m1 + (size_t)row * (size_t)(K >> 1));
    const uint8_t*  bs_row  = w_bscale + (size_t)row * (size_t)g16;
    const float     row_sc  = w_rscale[row] * (1.0f / 255.0f);

    const unsigned mask = 0xffffffffu;
    if (M == 1) {
        const uint4* x_row128 = (const uint4*)(x_bf16 + x_grp_off);
        float acc = 0.0f;
        for (int g = lane; g < g16; g += 32) {
            const float sc = row_sc * (float)bs_row[g];
            const uint64_t packed8 = p_row64[g];
            const uint4 xv0 = x_row128[2 * g];
            const uint4 xv1 = x_row128[2 * g + 1];
            const uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t pair = (uint32_t)((packed8 >> (j * 8)) & 0xFFu);
                float x_lo = __uint_as_float((xw[j] & 0xFFFFu) << 16);
                float x_hi = __uint_as_float(xw[j] & 0xFFFF0000u);
                dot = fmaf(dsv41_e2m1_nib_to_f32(pair & 0xFu), x_lo, dot);
                dot = fmaf(dsv41_e2m1_nib_to_f32(pair >> 4), x_hi, dot);
            }
            acc = fmaf(dot, sc, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
        if (lane == 0) out_bf16[row] = fq15_f32_to_bf16_rn(acc);
        return;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = lane; g < g16; g += 32) {
        const float sc = row_sc * (float)bs_row[g];
        const uint64_t packed8 = p_row64[g];
        float w16[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            w16[j] = dsv41_e2m1_nib_to_f32((uint32_t)((packed8 >> (j * 4)) & 0xFu)) * sc;
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) break;
            const uint4* x_row128 = (const uint4*)(x_bf16 + (size_t)m * (size_t)ldx + x_grp_off);
            const uint4 xv0 = x_row128[2 * g];
            const uint4 xv1 = x_row128[2 * g + 1];
            const uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x_lo = __uint_as_float((xw[j] & 0xFFFFu) << 16);
                float x_hi = __uint_as_float(xw[j] & 0xFFFF0000u);
                dot = fmaf(w16[2 * j], x_lo, dot);
                dot = fmaf(w16[2 * j + 1], x_hi, dot);
            }
            acc[m] += dot;
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) {
            out_bf16[(size_t)m * (size_t)ldo + (size_t)row] = fq15_f32_to_bf16_rn(v);
        }
    }
}

// Vectorized dequantization of block-16 NVFP4 [N, K] -> BF16 [N, K] for prefill/replay.
// Each thread processes ONE 16-weight block (`uint2` read + `cvt.rn.f16x2.e2m1x2` + 2x `uint4` BF16 stores).
// Grid: (ceil(N * (K / 16) / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_dequant_nvfp4_to_bf16_sm121(
    const uint8_t* __restrict__ w_e2m1,     // [N, K/2]
    const uint8_t* __restrict__ w_bscale,   // [N, K/16]
    const float*   __restrict__ w_rscale,   // [N]
    uint16_t*      __restrict__ out_bf16,   // [N, K]
    int N,
    int K)
{
    const int g16 = K >> 4;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)N * (size_t)g16;
    if (idx >= total) return;

    const int row = (int)(idx / (size_t)g16);
    const float sc = w_rscale[row] * (1.0f / 255.0f) * (float)w_bscale[idx];
    const uint2 p8 = ((const uint2*)w_e2m1)[idx];

    auto scale8 = [&](uint32_t p4) -> uint4 {
        __half2 h0, h1, h2, h3;
        dsv41_decode_e2m1x8_f16x2(p4, h0, h1, h2, h3);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        float2 f2 = __half22float2(h2);
        float2 f3 = __half22float2(h3);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
        return make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2),
            *reinterpret_cast<const uint32_t*>(&b3));
    };

    uint4* dst = (uint4*)out_bf16 + idx * 2;
    dst[0] = scale8(p8.x);
    dst[1] = scale8(p8.y);
}

// PTX ISA: cvt.rn.satfinite.e4m3x2.f32 d, a, b packs b into [7:0] and a into [15:8].
__device__ __forceinline__ uint16_t fq15_f32x2_to_e4m3x2_rn(float lo, float hi) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
                 : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

// Exact 128x4 scale swizzle matching cuBLASLt OCP MXFP8 (`dsv41_fwd.cu::dsv41_swizzle_128x4_offset`).
__device__ __forceinline__ size_t dsv41_mxfp8_swizzle_128x4_offset(
    uint32_t outer_idx,
    uint32_t k_blk,
    uint32_t k_blocks)
{
    const size_t k_tiles = (static_cast<size_t>(k_blocks) + 3u) >> 2;
    const size_t tile_row = static_cast<size_t>(outer_idx) >> 7;
    const size_t tile_k = static_cast<size_t>(k_blk) >> 2;
    const size_t r = static_cast<size_t>(outer_idx) & 127u;
    const size_t g = static_cast<size_t>(k_blk) & 3u;
    const size_t tile_idx = tile_row * k_tiles + tile_k;
    return tile_idx * 512u + (r & 31u) * 16u + (r >> 5) * 4u + g;
}

// Direct NVFP4 (block-16 E2M1 + u8 bscale + f32 rscale) -> OCP MXFP8 (block-32 E4M3 + 128x4 UE8M0).
// Eliminates the intermediate BF16 dequantization round-trip for dense prefill projections.
// Supports contiguous row slices `[row_off, row_off + n_rows)` so grouped `wo_a` and capped linears
// convert directly into `[n_rows, K]` MXFP8 buffers. Requires `K % 128 == 0` and `w_e2m1` 4B-aligned.
// Grid: (ceil(K / 256), ceil(n_rows / 4), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6)
void dsv41_nvfp4_to_mxfp8_128x4_sm121(
    const uint8_t* __restrict__ w_e2m1,          // [N_total, K / 2]
    const uint8_t* __restrict__ w_bscale,        // [N_total, K / 16]
    const float*   __restrict__ w_rscale,        // [N_total]
    uint8_t*       __restrict__ out_e4m3,        // [n_rows, K]
    uint8_t*       __restrict__ out_scale_128x4, // 128x4 swizzled UE8M0 for [n_rows, K / 32]
    int row_off,
    int n_rows,
    int K)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t out_row = blockIdx.y * 4u + warp_id;
    if (out_row >= static_cast<uint32_t>(n_rows)) return;

    const uint32_t col = blockIdx.x * 256u + lane_id * 8u;
    const bool in_k = (col < static_cast<uint32_t>(K));
    const size_t src_row = static_cast<size_t>(row_off) + static_cast<size_t>(out_row);

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    if (in_k) {
        const uint32_t p4 = *reinterpret_cast<const uint32_t*>(
            w_e2m1 + src_row * static_cast<size_t>(K >> 1) + static_cast<size_t>(col >> 1)
        );
        const uint8_t bs = w_bscale[src_row * static_cast<size_t>(K >> 4) + static_cast<size_t>(col >> 4)];
        const float sc = w_rscale[src_row] * (1.0f / 255.0f) * static_cast<float>(bs);
        __half2 h0, h1, h2, h3;
        dsv41_decode_e2m1x8_f16x2(p4, h0, h1, h2, h3);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        v0 = f0.x * sc; v1 = f0.y * sc;
        v2 = f1.x * sc; v3 = f1.y * sc;
        v4 = f2.x * sc; v5 = f2.y * sc;
        v6 = f3.x * sc; v7 = f3.y * sc;
    }

    // 4 lanes x 8 weights = 1 OCP MXFP8 block-32 (= 2 adjacent NVFP4 block-16s).
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
        fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))
    );
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    if (!in_k) return;

    const float req = amax * (1.0f / 448.0f);
    uint8_t s_byte;
    float inv_s;
    if (req <= 0.0f) {
        s_byte = 127u;
        inv_s = 0.0f;
    } else {
        const uint32_t bits = __float_as_uint(req);
        uint32_t exp = (bits >> 23) + (((bits & 0x007FFFFFu) != 0u) ? 1u : 0u);
        if (exp < 1u) exp = 1u;
        if (exp > 254u) exp = 254u;
        s_byte = static_cast<uint8_t>(exp);
        inv_s = (exp < 254u) ? __uint_as_float((254u - exp) << 23)
                             : (1.0f / __uint_as_float(254u << 23));
    }

    const uint16_t e01 = fq15_f32x2_to_e4m3x2_rn(v0 * inv_s, v1 * inv_s);
    const uint16_t e23 = fq15_f32x2_to_e4m3x2_rn(v2 * inv_s, v3 * inv_s);
    const uint16_t e45 = fq15_f32x2_to_e4m3x2_rn(v4 * inv_s, v5 * inv_s);
    const uint16_t e67 = fq15_f32x2_to_e4m3x2_rn(v6 * inv_s, v7 * inv_s);
    const uint2 packed8 = make_uint2(
        static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16),
        static_cast<uint32_t>(e45) | (static_cast<uint32_t>(e67) << 16)
    );
    *reinterpret_cast<uint2*>(
        out_e4m3 + static_cast<size_t>(out_row) * static_cast<size_t>(K) + col
    ) = packed8;

    if ((lane_id & 3u) == 0u) {
        const uint32_t g32 = col >> 5;
        const uint32_t k_blocks = static_cast<uint32_t>(K) >> 5;
        out_scale_128x4[dsv41_mxfp8_swizzle_128x4_offset(out_row, g32, k_blocks)] = s_byte;
    }
}

// ===========================================================================
// Gosset E8-12 Lattice Routed MoE Kernels (`dsv41-e812-k384`, 1.571 bpw)
// 4096 codewords (32 KB SMEM), 12 bits per 8D vector = 24 bytes per 128-weight block
// (2 vectors packed into 3 bytes: c0 = b0 | ((b1 & 0xF) << 8), c1 = (b1 >> 4) | (b2 << 4)).
// ===========================================================================

__device__ __forceinline__ float fq15_dot_e8_12_row_f32(
    const int8_t* __restrict__ s_cb,       // [4096, 8] int8 in SMEM
    const uint8_t* __restrict__ p_row,     // [blocks * 24]
    const uint8_t* __restrict__ s_row,     // [blocks]
    float row_sc_half,                     // row_scale * (0.5f / 255.0f)
    const float* __restrict__ s_x,         // [K] float in SMEM
    int blocks,
    int lane)
{
    float acc = 0.0f;
    for (int blk = lane; blk < blocks; blk += 32) {
        const float bsc = row_sc_half * (float)s_row[blk];
        const uint8_t* bp = p_row + (size_t)blk * 24u;
        const float* xb = s_x + (blk << 7);
        float bdot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t b0 = (uint32_t)bp[3 * p];
            const uint32_t b1 = (uint32_t)bp[3 * p + 1];
            const uint32_t b2 = (uint32_t)bp[3 * p + 2];
            const uint32_t c0 = b0 | ((b1 & 0xFu) << 8);
            const uint32_t c1 = (b1 >> 4) | (b2 << 4);
            const int8_t* cw0 = s_cb + (c0 << 3);
            const int8_t* cw1 = s_cb + (c1 << 3);
            const float* x0 = xb + (p << 4);
            const float* x1 = x0 + 8;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                bdot = fmaf((float)cw0[d], x0[d], bdot);
                bdot = fmaf((float)cw1[d], x1[d], bdot);
            }
        }
        acc = fmaf(bdot, bsc, acc);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    return acc;
}

__device__ __forceinline__ float fq15_dot_e8_12_row_bf16(
    const int8_t* __restrict__ s_cb,       // [4096, 8] int8 in SMEM
    const uint8_t* __restrict__ p_row,     // [blocks * 24]
    const uint8_t* __restrict__ s_row,     // [blocks]
    float row_sc_half,                     // row_scale * (0.5f / 255.0f)
    const uint16_t* __restrict__ s_x,      // [K] bf16 in SMEM (keeps SMEM <= 42 KB!)
    int blocks,
    int lane)
{
    float acc = 0.0f;
    for (int blk = lane; blk < blocks; blk += 32) {
        const float bsc = row_sc_half * (float)s_row[blk];
        const uint8_t* bp = p_row + (size_t)blk * 24u;
        const uint16_t* xb = s_x + (blk << 7);
        float bdot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t b0 = (uint32_t)bp[3 * p];
            const uint32_t b1 = (uint32_t)bp[3 * p + 1];
            const uint32_t b2 = (uint32_t)bp[3 * p + 2];
            const uint32_t c0 = b0 | ((b1 & 0xFu) << 8);
            const uint32_t c1 = (b1 >> 4) | (b2 << 4);
            const int8_t* cw0 = s_cb + (c0 << 3);
            const int8_t* cw1 = s_cb + (c1 << 3);
            const uint16_t* x0 = xb + (p << 4);
            const uint16_t* x1 = x0 + 8;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                bdot = fmaf((float)cw0[d], fq15_bf16_to_f32(x0[d]), bdot);
                bdot = fmaf((float)cw1[d], fq15_bf16_to_f32(x1[d]), bdot);
            }
        }
        acc = fmaf(bdot, bsc, acc);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    return acc;
}

// Fused E8-12 Gate+Up+SwiGLU:
// Grid: (ceil(INTER/8), t * top_k, 1), Block: (256, 1, 1), SMEM: 32768 + HIDDEN * 2 (43,008 B <= 48 KB).
extern "C" __global__ void fq15_e8_12_gate_up_swiglu_sm121(
    const int8_t*   __restrict__ codebook_2x,  // [4096, 8] int8
    const uint64_t* __restrict__ expert_ptrs,  // [384] or [t*top_k] if staged_mode=1
    const int32_t*  __restrict__ route_idx,    // [t * top_k]
    const float*    __restrict__ route_w,      // [t * top_k]
    const float*    __restrict__ x_rot,        // [t, HIDDEN]
    float*          __restrict__ h_out,        // [t * top_k, INTER]
    int t,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit,
    int staged_mode)
{
    const int pick = blockIdx.y;
    const int tok  = pick / top_k;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_raw[];
    int8_t*   s_cb = (int8_t*)smem_raw;
    uint16_t* s_x  = (uint16_t*)(smem_raw + 32768);

    const int tid = threadIdx.x;
    const uint4* cb_src = (const uint4*)codebook_2x;
    uint4*       cb_dst = (uint4*)s_cb;
    for (int i = tid; i < 2048; i += 256) {
        cb_dst[i] = cb_src[i];
    }
    const float* x_tok = x_rot + (size_t)tok * (size_t)hidden;
    for (int i = tid; i < hidden; i += 256) {
        s_x[i] = fq15_f32_to_bf16_rn(x_tok[i]);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= inter) return;

    const int ptr_idx = staged_mode ? pick : route_idx[pick];
    const float rw = route_w[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];

    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * 24u;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t rsc_bytes  = (size_t)inter * 4u;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + rsc_bytes;

    const uint8_t* w1_p = base;
    const uint8_t* w1_s = w1_p + pack_bytes;
    const float*   w1_r = (const float*)(w1_s + bsc_bytes);

    const uint8_t* w3_p = base + mat_bytes;
    const uint8_t* w3_s = w3_p + pack_bytes;
    const float*   w3_r = (const float*)(w3_s + bsc_bytes);

    const size_t row_p_off = (size_t)row * (size_t)blocks * 24u;
    const size_t row_s_off = (size_t)row * (size_t)blocks;

    float g_val = fq15_dot_e8_12_row_bf16(s_cb, w1_p + row_p_off, w1_s + row_s_off, w1_r[row] * (0.5f / 255.0f), s_x, blocks, lane);
    float u_val = fq15_dot_e8_12_row_bf16(s_cb, w3_p + row_p_off, w3_s + row_s_off, w3_r[row] * (0.5f / 255.0f), s_x, blocks, lane);

    if (lane == 0) {
        float g = fminf(g_val, swiglu_limit);
        float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
        float sig = 1.0f / (1.0f + expf(-g));
        float h = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((g * sig) * u) * rw));
        h_out[(size_t)pick * (size_t)inter + (size_t)row] = h;
    }
}

// Fused E8-12 Down Projection + Top-K Combine directly into BF16 output:
// Grid: (ceil(HIDDEN/8), t, 1), Block: (256, 1, 1), SMEM: 32768 + INTER * 4 (41,984 B <= 48 KB).
extern "C" __global__ void fq15_e8_12_down_combine_bf16_sm121(
    const int8_t*   __restrict__ codebook_2x,  // [4096, 8] int8
    const uint64_t* __restrict__ expert_ptrs,  // [384] or [t*top_k] if staged_mode=1
    const int32_t*  __restrict__ route_idx,    // [t * top_k]
    const float*    __restrict__ h_rot,        // [t * top_k, INTER]
    uint16_t*       __restrict__ out_bf16,     // [t, HIDDEN]
    int t,
    int top_k,
    int hidden,
    int inter,
    int staged_mode)
{
    const int tok = blockIdx.y;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_raw[];
    int8_t* s_cb = (int8_t*)smem_raw;
    float*  s_h  = (float*)(smem_raw + 32768);

    const int tid = threadIdx.x;
    const uint4* cb_src = (const uint4*)codebook_2x;
    uint4*       cb_dst = (uint4*)s_cb;
    for (int i = tid; i < 2048; i += 256) {
        cb_dst[i] = cb_src[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * 25u + 4u);
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * 24u;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;

    float total = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int pick = tok * top_k + s;
        const float* h_src = h_rot + (size_t)pick * (size_t)inter;
        for (int i = tid; i < inter; i += 256) {
            s_h[i] = h_src[i];
        }
        __syncthreads();

        if (row < hidden) {
            const int ptr_idx = staged_mode ? pick : route_idx[pick];
            const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
            const uint8_t* w2_p = base + 2u * w13_mat;
            const uint8_t* w2_s = w2_p + w2_pack_bytes;
            const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

            const size_t row_p_off = (size_t)row * (size_t)i_blocks * 24u;
            const size_t row_s_off = (size_t)row * (size_t)i_blocks;
            float d_val = fq15_dot_e8_12_row_f32(s_cb, w2_p + row_p_off, w2_s + row_s_off, w2_r[row] * (0.5f / 255.0f), s_h, i_blocks, lane);
            if (lane == 0) {
                total += fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d_val));
            }
        }
        __syncthreads();
    }

    if (row < hidden && lane == 0) {
        out_bf16[(size_t)tok * (size_t)hidden + (size_t)row] = fq15_f32_to_bf16_rn(total);
    }
}


// ===========================================================================
// 2-Bit Optimal Gaussian Lloyd-Max (`Q2`, 2.071 bpw) Routed MoE Kernels
// 4 levels {-1.5104176, -0.4527800, +0.4527800, +1.5104176} in registers (0 B codebook SMEM!).
// 32 bytes packed (4 weights/byte, 2 bits each) + 1 byte u8 block scale per 128 weights + f32 row scale.
// Used for asymmetric (K_gu, K_down) mixed-bit `dsv41-e8m-k384` (e.g. L0-3 and w2 down_proj).
// ===========================================================================

__device__ __forceinline__ float fq15_q2_level(uint32_t code) {
    // 0 -> -1.5104176, 1 -> -0.4527800, 2 -> +0.4527800, 3 -> +1.5104176
    static const float LUT[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
    return LUT[code & 3u];
}

__device__ __forceinline__ float fq15_dot_q2_row_f32(
    const uint8_t* __restrict__ p_row,     // [blocks * 32]
    const uint8_t* __restrict__ s_row,     // [blocks]
    float row_sc_inv255,                   // row_scale / 255.0f
    const float* __restrict__ s_x,         // [K] float in SMEM
    int blocks,
    int lane)
{
    float acc = 0.0f;
    for (int blk = lane; blk < blocks; blk += 32) {
        const float bsc = row_sc_inv255 * (float)s_row[blk];
        const uint32_t* bp32 = (const uint32_t*)(p_row + (size_t)blk * 32u);
        const float* xb = s_x + (blk << 7);
        float bdot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t word = bp32[w]; // 16 weights in 1 coalesced 32-bit load!
            const float* xw = xb + (w << 4);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                bdot = fmaf(fq15_q2_level((word >> (j * 2)) & 3u), xw[j], bdot);
            }
        }
        acc = fmaf(bdot, bsc, acc);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    return acc;
}

// Fused Q2 Gate+Up+SwiGLU (0 B codebook SMEM -> only HIDDEN*4 = 20 KB SMEM!):
// Grid: (ceil(INTER/8), t * top_k, 1), Block: (256, 1, 1), SMEM: HIDDEN * 4.
extern "C" __global__ void fq15_q2_gate_up_swiglu_sm121(
    const uint64_t* __restrict__ expert_ptrs,  // [384] or [t*top_k] if staged_mode=1
    const int32_t*  __restrict__ route_idx,    // [t * top_k]
    const float*    __restrict__ route_w,      // [t * top_k]
    const float*    __restrict__ x_rot,        // [t, HIDDEN]
    float*          __restrict__ h_out,        // [t * top_k, INTER]
    int t,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit,
    int staged_mode)
{
    const int pick = blockIdx.y;
    const int tok  = pick / top_k;
    if (tok >= t) return;

    extern __shared__ float s_x[];
    const int tid = threadIdx.x;
    const float* x_tok = x_rot + (size_t)tok * (size_t)hidden;
    for (int i = tid; i < hidden; i += 256) s_x[i] = x_tok[i];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= inter) return;

    const int ptr_idx = staged_mode ? pick : route_idx[pick];
    const float rw = route_w[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];

    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * 32u;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t rsc_bytes  = (size_t)inter * 4u;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + rsc_bytes;

    const uint8_t* w1_p = base;
    const uint8_t* w1_s = w1_p + pack_bytes;
    const float*   w1_r = (const float*)(w1_s + bsc_bytes);

    const uint8_t* w3_p = base + mat_bytes;
    const uint8_t* w3_s = w3_p + pack_bytes;
    const float*   w3_r = (const float*)(w3_s + bsc_bytes);

    const size_t row_p_off = (size_t)row * (size_t)blocks * 32u;
    const size_t row_s_off = (size_t)row * (size_t)blocks;

    float g_val = fq15_dot_q2_row_f32(w1_p + row_p_off, w1_s + row_s_off, w1_r[row] * (1.0f / 255.0f), s_x, blocks, lane);
    float u_val = fq15_dot_q2_row_f32(w3_p + row_p_off, w3_s + row_s_off, w3_r[row] * (1.0f / 255.0f), s_x, blocks, lane);

    if (lane == 0) {
        float g = fminf(g_val, swiglu_limit);
        float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
        float sig = 1.0f / (1.0f + expf(-g));
        float h = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((g * sig) * u) * rw));
        h_out[(size_t)pick * (size_t)inter + (size_t)row] = h;
    }
}

// Fused Q2 Down Projection + Top-K Combine directly into BF16 output.
// Takes explicit `w2_byte_offset` so `w1/w3` can use any bitrate (E8-11, E8-12, or Q2) independently!
// Grid: (ceil(HIDDEN/8), t, 1), Block: (256, 1, 1), SMEM: INTER * 4 (9.2 KB).
extern "C" __global__ void fq15_q2_down_combine_bf16_sm121(
    const uint64_t* __restrict__ expert_ptrs,  // [384] or [t*top_k] if staged_mode=1
    const int32_t*  __restrict__ route_idx,    // [t * top_k]
    const float*    __restrict__ h_rot,        // [t * top_k, INTER]
    uint16_t*       __restrict__ out_bf16,     // [t, HIDDEN]
    int t,
    int top_k,
    int hidden,
    int inter,
    uint64_t w2_byte_offset,
    int staged_mode)
{
    const int tok = blockIdx.y;
    if (tok >= t) return;

    extern __shared__ float s_h[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const int i_blocks = inter >> 7;
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * 32u;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;

    float total = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int pick = tok * top_k + s;
        const float* h_src = h_rot + (size_t)pick * (size_t)inter;
        for (int i = tid; i < inter; i += 256) s_h[i] = h_src[i];
        __syncthreads();

        if (row < hidden) {
            const int ptr_idx = staged_mode ? pick : route_idx[pick];
            const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
            const uint8_t* w2_p = base + (size_t)w2_byte_offset;
            const uint8_t* w2_s = w2_p + w2_pack_bytes;
            const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

            const size_t row_p_off = (size_t)row * (size_t)i_blocks * 32u;
            const size_t row_s_off = (size_t)row * (size_t)i_blocks;
            float d_val = fq15_dot_q2_row_f32(w2_p + row_p_off, w2_s + row_s_off, w2_r[row] * (1.0f / 255.0f), s_h, i_blocks, lane);
            if (lane == 0) {
                total += fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d_val));
            }
        }
        __syncthreads();
    }

    if (row < hidden && lane == 0) {
        out_bf16[(size_t)tok * (size_t)hidden + (size_t)row] = fq15_f32_to_bf16_rn(total);
    }
}

// Asymmetric E8-12 Down Projection with explicit `w2_byte_offset` (so w1/w3 can be E8-11 while w2 is E8-12!).
// Grid: (ceil(HIDDEN/8), t, 1), Block: (256, 1, 1), SMEM: 32768 + INTER * 4 (41,984 B <= 48 KB).
extern "C" __global__ void fq15_e8_12_down_combine_off_bf16_sm121(
    const int8_t*   __restrict__ codebook_2x,  // [4096, 8] int8
    const uint64_t* __restrict__ expert_ptrs,  // [384] or [t*top_k] if staged_mode=1
    const int32_t*  __restrict__ route_idx,    // [t * top_k]
    const float*    __restrict__ h_rot,        // [t * top_k, INTER]
    uint16_t*       __restrict__ out_bf16,     // [t, HIDDEN]
    int t,
    int top_k,
    int hidden,
    int inter,
    uint64_t w2_byte_offset,
    int staged_mode)
{
    const int tok = blockIdx.y;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_raw[];
    int8_t* s_cb = (int8_t*)smem_raw;
    float*  s_h  = (float*)(smem_raw + 32768);

    const int tid = threadIdx.x;
    const uint4* cb_src = (const uint4*)codebook_2x;
    uint4*       cb_dst = (uint4*)s_cb;
    for (int i = tid; i < 2048; i += 256) cb_dst[i] = cb_src[i];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const int i_blocks = inter >> 7;
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * 24u;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;

    float total = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int pick = tok * top_k + s;
        const float* h_src = h_rot + (size_t)pick * (size_t)inter;
        for (int i = tid; i < inter; i += 256) s_h[i] = h_src[i];
        __syncthreads();

        if (row < hidden) {
            const int ptr_idx = staged_mode ? pick : route_idx[pick];
            const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
            const uint8_t* w2_p = base + (size_t)w2_byte_offset;
            const uint8_t* w2_s = w2_p + w2_pack_bytes;
            const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

            const size_t row_p_off = (size_t)row * (size_t)i_blocks * 24u;
            const size_t row_s_off = (size_t)row * (size_t)i_blocks;
            float d_val = fq15_dot_e8_12_row_f32(s_cb, w2_p + row_p_off, w2_s + row_s_off, w2_r[row] * (0.5f / 255.0f), s_h, i_blocks, lane);
            if (lane == 0) {
                total += fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d_val));
            }
        }
        __syncthreads();
    }

    if (row < hidden && lane == 0) {
        out_bf16[(size_t)tok * (size_t)hidden + (size_t)row] = fq15_f32_to_bf16_rn(total);
    }
}

// ===========================================================================
// Breakthrough #3a: Per-Row FP8_E4M3 LM Head (`ATLAS_DSV41_FP8_HEAD=1`)
// Quantizes [129280, 5120] BF16 (1.32 GiB) -> FP8_E4M3 (662 MiB) + f32 row scales.
// Zero-SMEM single-pass weight reuse across M=1..8 rows (2x faster LM head, -662 MiB UMA).
// ===========================================================================

__device__ __forceinline__ uint8_t dsv41_f32_to_fp8_e4m3_rn(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t sign = (bits >> 24) & 0x80u;
    float a = fabsf(x);
    if (a >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (a < 0.0009765625f) return (uint8_t)sign; // < 2^-10 -> rounds to 0
    if (a < 0.015625f) {
        // Subnormal: e=0, val = m * 2^-9
        uint32_t m = (uint32_t)rintf(a * 512.0f);
        if (m >= 8u) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | m);
    }
    uint32_t abits = bits & 0x7FFFFFFFu;
    int exp = (int)((abits >> 23) & 0xFFu) - 127 + 7; // E4M3 bias = 7
    uint32_t mant = abits & 0x7FFFFFu;
    // Round-to-nearest-even to 3 mantissa bits (shift right 20)
    uint32_t lsb = (mant >> 20) & 1u;
    uint32_t r = mant + 0x7FFFFu + lsb;
    if (r & 0x800000u) {
        r = 0u;
        exp += 1;
    }
    uint32_t m3 = (r >> 20) & 7u;
    if (exp >= 15) {
        if (exp > 15 || m3 == 7u) return (uint8_t)(sign | 0x7Eu); // max finite 448.0
    }
    return (uint8_t)(sign | ((uint32_t)exp << 3) | m3);
}

// Grid: (N, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_quant_bf16_to_fp8_row_sm121(
    const uint16_t* __restrict__ w_bf16,    // [N, K]
    uint8_t*        __restrict__ out_fp8,   // [N, K]
    float*          __restrict__ out_rscale,// [N]
    int N,
    int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint16_t* src = w_bf16 + (size_t)row * (size_t)K;

    float lmax = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        lmax = fmaxf(lmax, fabsf(fq15_bf16_to_f32(src[c])));
    }
    __shared__ float s_red[8];
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(mask, lmax, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float rm = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) rm = fmaxf(rm, s_red[i]);
        s_red[0] = fmaxf(rm / 448.0f, 1e-8f);
        out_rscale[row] = s_red[0];
    }
    __syncthreads();

    const float inv_sc = 1.0f / s_red[0];
    uint8_t* dst = out_fp8 + (size_t)row * (size_t)K;
    for (int c = tid; c < K; c += blockDim.x) {
        dst[c] = dsv41_f32_to_fp8_e4m3_rn(fq15_bf16_to_f32(src[c]) * inv_sc);
    }
}

// Zero-SMEM, 8-warp coalesced per-row FP8 LM-head GEMV for M=1..8 (main decode + DSpark draft/verify).
// Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_fp8_head_gemv_rows_sm121(
    const uint16_t* __restrict__ x_bf16,    // [M, ldx]
    int ldx,
    const uint8_t*  __restrict__ w_fp8,     // [N, K]
    const float*    __restrict__ w_rscale,  // [N]
    uint16_t*       __restrict__ out_bf16,  // [M, ldo]
    int ldo,
    int N,
    int K,
    int M)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int g16 = K >> 4;
    const uint4* w_row128 = (const uint4*)(w_fp8 + (size_t)row * (size_t)K);
    const float rsc = w_rscale[row];
    const unsigned mask = 0xffffffffu;

    if (M == 1) {
        const uint4* x_row128 = (const uint4*)x_bf16;
        float acc = 0.0f;
        for (int g = lane; g < g16; g += 32) {
            const uint4 wv = w_row128[g];
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint4 xv0 = x_row128[2 * g];
            const uint4 xv1 = x_row128[2 * g + 1];
            const uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t wb = ww[q];
                uint32_t x0 = xw[2 * q];
                uint32_t x1 = xw[2 * q + 1];
                acc = fmaf(dsv41_fp8_e4m3_to_f32((uint8_t)(wb & 0xFFu)),         __uint_as_float((x0 & 0xFFFFu) << 16), acc);
                acc = fmaf(dsv41_fp8_e4m3_to_f32((uint8_t)((wb >> 8) & 0xFFu)),  __uint_as_float(x0 & 0xFFFF0000u), acc);
                acc = fmaf(dsv41_fp8_e4m3_to_f32((uint8_t)((wb >> 16) & 0xFFu)), __uint_as_float((x1 & 0xFFFFu) << 16), acc);
                acc = fmaf(dsv41_fp8_e4m3_to_f32((uint8_t)(wb >> 24)),           __uint_as_float(x1 & 0xFFFF0000u), acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
        if (lane == 0) out_bf16[row] = fq15_f32_to_bf16_rn(acc * rsc);
        return;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = lane; g < g16; g += 32) {
        const uint4 wv = w_row128[g];
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[16];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t wb = ww[q];
            wf[4 * q + 0] = dsv41_fp8_e4m3_to_f32((uint8_t)(wb & 0xFFu));
            wf[4 * q + 1] = dsv41_fp8_e4m3_to_f32((uint8_t)((wb >> 8) & 0xFFu));
            wf[4 * q + 2] = dsv41_fp8_e4m3_to_f32((uint8_t)((wb >> 16) & 0xFFu));
            wf[4 * q + 3] = dsv41_fp8_e4m3_to_f32((uint8_t)(wb >> 24));
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) break;
            const uint4* x_row128 = (const uint4*)(x_bf16 + (size_t)m * (size_t)ldx);
            const uint4 xv0 = x_row128[2 * g];
            const uint4 xv1 = x_row128[2 * g + 1];
            const uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(wf[2 * j],     __uint_as_float((xw[j] & 0xFFFFu) << 16), dot);
                dot = fmaf(wf[2 * j + 1], __uint_as_float(xw[j] & 0xFFFF0000u), dot);
            }
            acc[m] += dot;
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) out_bf16[(size_t)m * (size_t)ldo + (size_t)row] = fq15_f32_to_bf16_rn(v * rsc);
    }
}

__device__ __forceinline__ uint32_t dsv41_fp8x2_to_bf16x2(uint16_t p16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t f16x2;
    asm("{ .reg .b16 hs; mov.b16 hs, %1; cvt.rn.f16x2.e4m3x2 %0, hs; }" : "=r"(f16x2) : "h"(p16));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&f16x2));
    const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&bf);
#else
    const __nv_bfloat162 bf = __floats2bfloat162_rn(
        dsv41_fp8_e4m3_to_f32((uint8_t)(p16 & 0xFFu)),
        dsv41_fp8_e4m3_to_f32((uint8_t)(p16 >> 8)));
    return *reinterpret_cast<const uint32_t*>(&bf);
#endif
}

// Split-K CTA Tensor Core FP8 LM-head GEMM for M in 8..=32 (single weight pass for batched verify!).
// Requires `K % 64 == 0`, `ldx % 2 == 0`.
template <int M_CAP>
__device__ __forceinline__ void dsv41_fp8_head_tc_impl(
    const uint16_t* __restrict__ x_bf16,    // [M, ldx]
    int ldx,
    const uint8_t*  __restrict__ w_fp8,     // [N, K]
    const float*    __restrict__ w_rscale,  // [N]
    uint16_t*       __restrict__ out_bf16,  // [M, ldo]
    int ldo,
    int N,
    int K,
    int M)
{
    constexpr int WARPS_K = 4;
    const int wk     = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int n_base = blockIdx.x * 8;
    if (n_base >= N) return;

    const int grp = lane >> 2;
    const int qid = lane & 3;
    const int row_n = n_base + grp;
    const bool vn = (row_n < N);

    const uint4* w_ptr = vn ? (const uint4*)(w_fp8 + (size_t)row_n * (size_t)K) : nullptr;
    const uint32_t* x_r0 = (grp < M) ? (const uint32_t*)(x_bf16 + (size_t)grp * (size_t)ldx) : nullptr;
    const uint32_t* x_r1 = (grp + 8 < M) ? (const uint32_t*)(x_bf16 + (size_t)(grp + 8) * (size_t)ldx) : nullptr;
    const uint32_t* x_r2 = (M_CAP > 16 && (grp + 16 < M))
        ? (const uint32_t*)(x_bf16 + (size_t)(grp + 16) * (size_t)ldx) : nullptr;
    const uint32_t* x_r3 = (M_CAP > 16 && (grp + 24 < M))
        ? (const uint32_t*)(x_bf16 + (size_t)(grp + 24) * (size_t)ldx) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    const int n_chunks = K >> 6;
    for (int ch = wk; ch < n_chunks; ch += WARPS_K) {
        const uint4 w16 = vn ? __ldg(&w_ptr[ch * 4 + qid]) : make_uint4(0, 0, 0, 0);
        const int x_ch = ch << 5;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t w0 = __shfl_sync(0xffffffffu, w16.x, s, 4);
            const uint32_t w1 = __shfl_sync(0xffffffffu, w16.y, s, 4);
            const uint32_t w2 = __shfl_sync(0xffffffffu, w16.z, s, 4);
            const uint32_t w3 = __shfl_sync(0xffffffffu, w16.w, s, 4);
            const uint16_t lo16 = (qid < 2)
                ? (uint16_t)((w0 >> (qid * 16)) & 0xFFFFu)
                : (uint16_t)((w1 >> ((qid - 2) * 16)) & 0xFFFFu);
            const uint16_t hi16 = (qid < 2)
                ? (uint16_t)((w2 >> (qid * 16)) & 0xFFFFu)
                : (uint16_t)((w3 >> ((qid - 2) * 16)) & 0xFFFFu);
            const uint32_t b0 = dsv41_fp8x2_to_bf16x2(lo16);
            const uint32_t b1 = dsv41_fp8x2_to_bf16x2(hi16);
            const int xc = x_ch + s * 8 + qid;
            const uint32_t a0 = x_r0 ? __ldg(&x_r0[xc]) : 0u;
            const uint32_t a2 = x_r0 ? __ldg(&x_r0[xc + 4]) : 0u;
            const uint32_t a1 = x_r1 ? __ldg(&x_r1[xc]) : 0u;
            const uint32_t a3 = x_r1 ? __ldg(&x_r1[xc + 4]) : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            if constexpr (M_CAP > 16) {
                const uint32_t a4 = x_r2 ? __ldg(&x_r2[xc]) : 0u;
                const uint32_t a6 = x_r2 ? __ldg(&x_r2[xc + 4]) : 0u;
                const uint32_t a5 = x_r3 ? __ldg(&x_r3[xc]) : 0u;
                const uint32_t a7 = x_r3 ? __ldg(&x_r3[xc + 4]) : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
                    : "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(b0), "r"(b1));
            }
        }
    }

    constexpr int SMEM_SLOTS = (M_CAP > 16) ? 8 : 4;
    __shared__ float smem[WARPS_K][32][SMEM_SLOTS];
    smem[wk][lane][0] = d0;
    smem[wk][lane][1] = d1;
    smem[wk][lane][2] = d2;
    smem[wk][lane][3] = d3;
    if constexpr (M_CAP > 16) {
        smem[wk][lane][4] = d4;
        smem[wk][lane][5] = d5;
        smem[wk][lane][6] = d6;
        smem[wk][lane][7] = d7;
    }
    __syncthreads();

    if (wk == 0) {
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            d0 += smem[w][lane][0];
            d1 += smem[w][lane][1];
            d2 += smem[w][lane][2];
            d3 += smem[w][lane][3];
            if constexpr (M_CAP > 16) {
                d4 += smem[w][lane][4];
                d5 += smem[w][lane][5];
                d6 += smem[w][lane][6];
                d7 += smem[w][lane][7];
            }
        }
        const int c0 = n_base + qid * 2;
        const int c1 = c0 + 1;
        const float rs0 = (c0 < N) ? w_rscale[c0] : 0.0f;
        const float rs1 = (c1 < N) ? w_rscale[c1] : 0.0f;
        if (grp < M) {
            if (c0 < N) out_bf16[(size_t)grp * (size_t)ldo + (size_t)c0] = fq15_f32_to_bf16_rn(d0 * rs0);
            if (c1 < N) out_bf16[(size_t)grp * (size_t)ldo + (size_t)c1] = fq15_f32_to_bf16_rn(d1 * rs1);
        }
        if (grp + 8 < M) {
            if (c0 < N) out_bf16[(size_t)(grp + 8) * (size_t)ldo + (size_t)c0] = fq15_f32_to_bf16_rn(d2 * rs0);
            if (c1 < N) out_bf16[(size_t)(grp + 8) * (size_t)ldo + (size_t)c1] = fq15_f32_to_bf16_rn(d3 * rs1);
        }
        if constexpr (M_CAP > 16) {
            if (grp + 16 < M) {
                if (c0 < N) out_bf16[(size_t)(grp + 16) * (size_t)ldo + (size_t)c0] = fq15_f32_to_bf16_rn(d4 * rs0);
                if (c1 < N) out_bf16[(size_t)(grp + 16) * (size_t)ldo + (size_t)c1] = fq15_f32_to_bf16_rn(d5 * rs1);
            }
            if (grp + 24 < M) {
                if (c0 < N) out_bf16[(size_t)(grp + 24) * (size_t)ldo + (size_t)c0] = fq15_f32_to_bf16_rn(d6 * rs0);
                if (c1 < N) out_bf16[(size_t)(grp + 24) * (size_t)ldo + (size_t)c1] = fq15_f32_to_bf16_rn(d7 * rs1);
            }
        }
    }
}

// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_fp8_head_tc_m16_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_fp8, const float* __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M)
{
    dsv41_fp8_head_tc_impl<16>(x_bf16, ldx, w_fp8, w_rscale, out_bf16, ldo, N, K, M);
}

// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_fp8_head_tc_m32_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_fp8, const float* __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M)
{
    dsv41_fp8_head_tc_impl<32>(x_bf16, ldx, w_fp8, w_rscale, out_bf16, ldo, N, K, M);
}

// High-reuse N_CTA=32 (4 warps x N=8, zero split-K, SMEM-cached x) FP8 LM-head TC for M <= 64.
// Reads the 662 MiB FP8 head strictly ONCE across up to 64 batched verify rows.
// Requires K % 64 == 0, ldx % 8 == 0.
template <int M_CAP>
__device__ __forceinline__ void dsv41_fp8_head_tc_n32_impl(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_fp8, const float* __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M)
{
    static_assert(M_CAP == 16 || M_CAP == 32 || M_CAP == 64, "M_CAP must be 16, 32, or 64");
    constexpr int MT = M_CAP / 16;
    constexpr int X_STRIDE = 72; // 64 bf16 + 8 pad (16-byte aligned, bank-conflict-free)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cta_n0 = blockIdx.x * 32;
    if (cta_n0 >= N) return;

    const int n_base = cta_n0 + warp * 8;
    const int grp = lane >> 2;
    const int qid = lane & 3;
    const int row_n = n_base + grp;
    const bool vn = (row_n < N);
    const uint4* w_ptr = vn ? (const uint4*)(w_fp8 + (size_t)row_n * (size_t)K) : nullptr;

    __shared__ __align__(16) uint16_t sx[M_CAP][X_STRIDE];

    float d[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const int r0 = tid >> 3;
    const int c8 = tid & 7;
    const int n_chunks = K >> 6;
    for (int ch = 0; ch < n_chunks; ++ch) {
        #pragma unroll
        for (int rb = 0; rb < M_CAP; rb += 16) {
            const int r = rb + r0;
            const uint4 v = (r < M)
                ? __ldg((const uint4*)(x_bf16 + (size_t)r * (size_t)ldx + (size_t)(ch << 6) + (size_t)(c8 << 3)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(&sx[r][c8 << 3]) = v;
        }
        __syncthreads();

        const uint4 w16 = vn ? __ldg(&w_ptr[ch * 4 + qid]) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t w0 = __shfl_sync(0xffffffffu, w16.x, s, 4);
            const uint32_t w1 = __shfl_sync(0xffffffffu, w16.y, s, 4);
            const uint32_t w2 = __shfl_sync(0xffffffffu, w16.z, s, 4);
            const uint32_t w3 = __shfl_sync(0xffffffffu, w16.w, s, 4);
            const uint16_t lo16 = (qid < 2)
                ? (uint16_t)((w0 >> (qid * 16)) & 0xFFFFu)
                : (uint16_t)((w1 >> ((qid - 2) * 16)) & 0xFFFFu);
            const uint16_t hi16 = (qid < 2)
                ? (uint16_t)((w2 >> (qid * 16)) & 0xFFFFu)
                : (uint16_t)((w3 >> ((qid - 2) * 16)) & 0xFFFFu);
            const uint32_t b0 = dsv41_fp8x2_to_bf16x2(lo16);
            const uint32_t b1 = dsv41_fp8x2_to_bf16x2(hi16);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t* sr0 = (const uint32_t*)(&sx[mt * 16 + grp][s * 16]);
                const uint32_t* sr1 = (const uint32_t*)(&sx[mt * 16 + grp + 8][s * 16]);
                const uint32_t a0 = sr0[qid];
                const uint32_t a2 = sr0[qid + 4];
                const uint32_t a1 = sr1[qid];
                const uint32_t a3 = sr1[qid + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[mt][0]), "+f"(d[mt][1]), "+f"(d[mt][2]), "+f"(d[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const int c0 = n_base + qid * 2;
    const int c1 = c0 + 1;
    const float rs0 = (c0 < N) ? w_rscale[c0] : 0.0f;
    const float rs1 = (c1 < N) ? w_rscale[c1] : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m0 = mt * 16 + grp;
        if (m0 < M) {
            if (c0 < N) out_bf16[(size_t)m0 * (size_t)ldo + (size_t)c0] = fq15_f32_to_bf16_rn(d[mt][0] * rs0);
            if (c1 < N) out_bf16[(size_t)m0 * (size_t)ldo + (size_t)c1] = fq15_f32_to_bf16_rn(d[mt][1] * rs1);
        }
        if (m0 + 8 < M) {
            if (c0 < N) out_bf16[(size_t)(m0 + 8) * (size_t)ldo + (size_t)c0] = fq15_f32_to_bf16_rn(d[mt][2] * rs0);
            if (c1 < N) out_bf16[(size_t)(m0 + 8) * (size_t)ldo + (size_t)c1] = fq15_f32_to_bf16_rn(d[mt][3] * rs1);
        }
    }
}

// Grid: (ceil(N / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp8_head_tc_n32_m16_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_fp8, const float* __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M)
{
    dsv41_fp8_head_tc_n32_impl<16>(x_bf16, ldx, w_fp8, w_rscale, out_bf16, ldo, N, K, M);
}

// Grid: (ceil(N / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp8_head_tc_n32_m32_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_fp8, const float* __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M)
{
    dsv41_fp8_head_tc_n32_impl<32>(x_bf16, ldx, w_fp8, w_rscale, out_bf16, ldo, N, K, M);
}

// Grid: (ceil(N / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 3) dsv41_fp8_head_tc_n32_m64_sm121(
    const uint16_t* __restrict__ x_bf16, int ldx,
    const uint8_t*  __restrict__ w_fp8, const float* __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16, int ldo,
    int N, int K, int M)
{
    dsv41_fp8_head_tc_n32_impl<64>(x_bf16, ldx, w_fp8, w_rscale, out_bf16, ldo, N, K, M);
}

// ===========================================================================
// Breakthrough #3b: Block-32 Q2 DSpark MTP Experts (`ATLAS_DSV41_MTP_Q2=1`)
// Compresses 7.22 GB native FP4 MTP experts -> 3.82 GB Block-32 Q2 (-3.40 GB UMA, ~1.8x faster).
// ===========================================================================

// Quantize [N, K] native FP4 (packed [N, K/2] + UE8M0 [N, K/32]) -> Block-32 Q2:
//   out_q2:  [N, K/4] uint8 (4 weights/byte, 2 bits/weight)
//   out_bsc: [N, K/32] uint8
//   out_rsc: [N] float
// Grid: (N, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void dsv41_quant_fp4_to_q2_b32_sm121(
    const uint8_t* __restrict__ fp4_w,
    const uint8_t* __restrict__ e8m0_s,
    uint8_t*       __restrict__ out_q2,
    uint8_t*       __restrict__ out_bsc,
    float*         __restrict__ out_rsc,
    int N,
    int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int g32 = K >> 5;
    const uint8_t* w_row = fp4_w + (size_t)row * (size_t)(K >> 1);
    const uint8_t* s_row = e8m0_s + (size_t)row * (size_t)g32;

    // Pass 1: compute L2-optimal alpha* per 32-group and row_max
    float local_max = 0.0f;
    for (int g = tid; g < g32; g += blockDim.x) {
        const float sc32 = __uint_as_float(((uint32_t)s_row[g]) << 23);
        float vals[32];
        float sum2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t b = w_row[(g << 4) + j];
            float v0 = dsv41_e2m1_nib_to_f32(b & 0xFu) * sc32;
            float v1 = dsv41_e2m1_nib_to_f32(b >> 4) * sc32;
            vals[2 * j] = v0;
            vals[2 * j + 1] = v1;
            sum2 = fmaf(v0, v0, fmaf(v1, v1, sum2));
        }
        float rms = fmaxf(sqrtf(sum2 * (1.0f / 32.0f)), 1e-8f);
        float inv_rms = 1.0f / rms;
        float num = 0.0f, den = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float xn = vals[j] * inv_rms;
            uint32_t c = (xn >= -0.9815988f) + (xn >= 0.0f) + (xn >= 0.9815988f);
            float q = fq15_q2_level(c);
            num = fmaf(vals[j], q, num);
            den = fmaf(q, q, den);
        }
        float alpha = (den > 1e-8f) ? fmaxf(num / den, 0.0f) : 0.0f;
        local_max = fmaxf(local_max, alpha);
    }
    __shared__ float s_red[4];
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(mask, local_max, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = local_max;
    __syncthreads();
    float row_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    row_max = fmaxf(row_max, 1e-8f);
    if (tid == 0) out_rsc[row] = row_max;

    // Pass 2: pack 32 weights -> 8 bytes (2 bits/weight) + u8 block scale
    uint8_t* dst_q2 = out_q2 + (size_t)row * (size_t)(K >> 2);
    uint8_t* dst_bs = out_bsc + (size_t)row * (size_t)g32;
    for (int g = tid; g < g32; g += blockDim.x) {
        const float sc32 = __uint_as_float(((uint32_t)s_row[g]) << 23);
        float vals[32];
        float sum2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t b = w_row[(g << 4) + j];
            float v0 = dsv41_e2m1_nib_to_f32(b & 0xFu) * sc32;
            float v1 = dsv41_e2m1_nib_to_f32(b >> 4) * sc32;
            vals[2 * j] = v0;
            vals[2 * j + 1] = v1;
            sum2 = fmaf(v0, v0, fmaf(v1, v1, sum2));
        }
        float rms = fmaxf(sqrtf(sum2 * (1.0f / 32.0f)), 1e-8f);
        float inv_rms = 1.0f / rms;
        float num = 0.0f, den = 0.0f;
        uint8_t codes[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float xn = vals[j] * inv_rms;
            uint32_t c = (xn >= -0.9815988f) + (xn >= 0.0f) + (xn >= 0.9815988f);
            codes[j] = (uint8_t)c;
            float q = fq15_q2_level(c);
            num = fmaf(vals[j], q, num);
            den = fmaf(q, q, den);
        }
        float alpha = (den > 1e-8f) ? fmaxf(num / den, 0.0f) : 0.0f;
        dst_bs[g] = (uint8_t)fminf(fmaxf(rintf((alpha / row_max) * 255.0f), 0.0f), 255.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst_q2[(g << 3) + j] = (uint8_t)(
                codes[4 * j] | (codes[4 * j + 1] << 2) | (codes[4 * j + 2] << 4) | (codes[4 * j + 3] << 6)
            );
        }
    }
}

template <int K>
__device__ __forceinline__ void mtp_q2_row_r8(
    const uint8_t* __restrict__ q2_row,
    const uint8_t* __restrict__ bs_row,
    float row_sc_inv255,
    const uint16_t* const* xr,
    int nr,
    float* acc)
{
    constexpr int G = K / 32;
    const int lane = threadIdx.x & 31;
    const uint2* q2_64 = (const uint2*)q2_row;
    for (int g = lane; g < G; g += 32) {
        const float sc = row_sc_inv255 * (float)bs_row[g];
        const uint2 pv = q2_64[g]; // 8 bytes = 32 Q2 weights in 1 64-bit load!
        float wf[32];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            wf[j]      = fq15_q2_level((pv.x >> (2 * j)) & 3u) * sc;
            wf[16 + j] = fq15_q2_level((pv.y >> (2 * j)) & 3u) * sc;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r >= nr) break;
            const uint4* xv = (const uint4*)(xr[r] + (g << 5));
            float dot = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 v = xv[q];
                const uint32_t uw[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dot = fmaf(wf[8 * q + 2 * j],     __uint_as_float((uw[j] & 0xFFFFu) << 16), dot);
                    dot = fmaf(wf[8 * q + 2 * j + 1], __uint_as_float(uw[j] & 0xFFFF0000u), dot);
                }
            }
            acc[r] += dot;
        }
    }
}

// ptrs9 layout per expert e (u64[128][9]): {w1_q2, w1_bs, w1_rs, w3_q2, w3_bs, w3_rs, w2_q2, w2_bs, w2_rs}.
// Grid: (2304 / 8, max_groups, 1), Block: (256, 1, 1).
extern "C" __global__ void dsv41_mtp_q2_gateup_r8_sm121(
    const uint64_t* __restrict__ ptrs9,
    const uint16_t* __restrict__ y_bf16,
    const int32_t*  __restrict__ groups,
    const float*    __restrict__ row_w,
    uint16_t*       __restrict__ h_bf16,
    float limit)
{
    constexpr int K = 5120, N = 2304, GI = 10, MTP_K = 3;
    const int g = blockIdx.y;
    if (g >= groups[0]) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int32_t* G = groups + 1 + g * GI;
    const uint64_t e = (uint64_t)G[0];
    const int nr = (G[1] < 8) ? G[1] : 8;
    const uint16_t* xr[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) xr[r] = y_bf16 + (size_t)(G[2 + (r < nr ? r : 0)] / MTP_K) * K;

    float ag[8] = {0}, au[8] = {0};
    const uint64_t* P = ptrs9 + e * 9u;
    const float r1 = ((const float*)(uintptr_t)P[2])[n] * (1.0f / 255.0f);
    const float r3 = ((const float*)(uintptr_t)P[5])[n] * (1.0f / 255.0f);
    mtp_q2_row_r8<K>((const uint8_t*)(uintptr_t)P[0] + (size_t)n * (K / 4), (const uint8_t*)(uintptr_t)P[1] + (size_t)n * (K / 32), r1, xr, nr, ag);
    mtp_q2_row_r8<K>((const uint8_t*)(uintptr_t)P[3] + (size_t)n * (K / 4), (const uint8_t*)(uintptr_t)P[4] + (size_t)n * (K / 32), r3, xr, nr, au);

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= nr) break;
        float gs = ag[r], us = au[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gs += __shfl_down_sync(mask, gs, off);
            us += __shfl_down_sync(mask, us, off);
        }
        if (lane == 0) {
            int row = G[2 + r];
            float gv = fminf(gs, limit);
            float uv = fminf(fmaxf(us, -limit), limit);
            float sig = 1.0f / (1.0f + expf(-gv));
            h_bf16[(size_t)row * N + n] = fq15_f32_to_bf16_rn(gv * sig * uv * row_w[row]);
        }
    }
}

// Grid: (5120 / 8, max_groups, 1), Block: (256, 1, 1).
extern "C" __global__ void dsv41_mtp_q2_down_r8_sm121(
    const uint64_t* __restrict__ ptrs9,
    const uint16_t* __restrict__ h_bf16,
    const int32_t*  __restrict__ groups,
    float*          __restrict__ down_f32)
{
    constexpr int K = 2304, N = 5120, GI = 10;
    const int g = blockIdx.y;
    if (g >= groups[0]) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int32_t* G = groups + 1 + g * GI;
    const uint64_t e = (uint64_t)G[0];
    const int nr = (G[1] < 8) ? G[1] : 8;
    const uint16_t* xr[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) xr[r] = h_bf16 + (size_t)G[2 + (r < nr ? r : 0)] * K;

    float acc[8] = {0};
    const uint64_t* P = ptrs9 + e * 9u;
    const float r2 = ((const float*)(uintptr_t)P[8])[n] * (1.0f / 255.0f);
    mtp_q2_row_r8<K>((const uint8_t*)(uintptr_t)P[6] + (size_t)n * (K / 4), (const uint8_t*)(uintptr_t)P[7] + (size_t)n * (K / 32), r2, xr, nr, acc);

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= nr) break;
        float v = acc[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) down_f32[(size_t)G[2 + r] * N + n] = v;
    }
}

// ===========================================================================
// Breakthrough #4: Zero-Sync GPU Expert-Deduplicated Grouping for M=1..8 Verify
// Groups `t * top_k` picks (t <= 8, top_k = 6 -> <= 48 picks) by expert_id purely on GPU.
// Layout of `groups` (i32[1 + 48 * 10]):
//   groups[0] = num_unique
//   for g in 0..num_unique: G = groups + 1 + g*10: G[0] = eid, G[1] = count (<=8), G[2..2+count] = pick idx
// ===========================================================================

// Grid: (1, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void fq15_dedup_route_sm121(
    const int32_t* __restrict__ route_idx, // [t * top_k]
    int32_t*       __restrict__ groups,    // [1 + max_picks * 10]
    int n_picks)
{
    if (threadIdx.x != 0) return;
    constexpr int GI = 10;
    int n_uniq = 0;
    for (int p = 0; p < n_picks; ++p) {
        int eid = route_idx[p];
        int g = 0;
        while (g < n_uniq && groups[1 + g * GI] != eid) ++g;
        int32_t* G = groups + 1 + g * GI;
        if (g == n_uniq) {
            G[0] = eid;
            G[1] = 0;
            ++n_uniq;
        }
        int c = G[1];
        if (c < 8) {
            G[2 + c] = p;
            G[1] = c + 1;
        }
    }
    groups[0] = n_uniq;
}

// Expert-deduplicated Gosset E8-12 Gate+Up+SwiGLU for M=2..8 DSpark verify!
// Loads each unique expert's w1/w3 ONCE from DRAM and serves up to 8 picks sharing that expert.
// Grid: (ceil(INTER/8), n_picks, 1), Block: (256, 1, 1), SMEM: 32768 B (codebook only; x_rot read via L1/L2!).
extern "C" __global__ void fq15_e8_12_gate_up_dedup_sm121(
    const int8_t*   __restrict__ codebook_2x,  // [4096, 8] int8
    const uint64_t* __restrict__ expert_ptrs,  // [384]
    const int32_t*  __restrict__ groups,       // [1 + max_picks * 10]
    const float*    __restrict__ route_w,      // [t * top_k]
    const float*    __restrict__ x_rot,        // [t, HIDDEN]
    float*          __restrict__ h_out,        // [t * top_k, INTER]
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit)
{
    constexpr int GI = 10;
    const int g = blockIdx.y;
    if (g >= groups[0]) return;

    extern __shared__ int8_t s_cb[];
    const int tid = threadIdx.x;
    const uint4* cb_src = (const uint4*)codebook_2x;
    uint4*       cb_dst = (uint4*)s_cb;
    for (int i = tid; i < 2048; i += 256) cb_dst[i] = cb_src[i];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= inter) return;

    const int32_t* G = groups + 1 + g * GI;
    const int eid = G[0];
    const int nr  = (G[1] < 8) ? G[1] : 8;
    const float* xr[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) xr[r] = x_rot + (size_t)(G[2 + (r < nr ? r : 0)] / top_k) * (size_t)hidden;

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * 24u;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t rsc_bytes  = (size_t)inter * 4u;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + rsc_bytes;

    const uint8_t* w1_p = base + (size_t)row * (size_t)blocks * 24u;
    const uint8_t* w1_s = base + pack_bytes + (size_t)row * (size_t)blocks;
    const float    r1   = ((const float*)(base + pack_bytes + bsc_bytes))[row] * (0.5f / 255.0f);

    const uint8_t* w3_base = base + mat_bytes;
    const uint8_t* w3_p = w3_base + (size_t)row * (size_t)blocks * 24u;
    const uint8_t* w3_s = w3_base + pack_bytes + (size_t)row * (size_t)blocks;
    const float    r3   = ((const float*)(w3_base + pack_bytes + bsc_bytes))[row] * (0.5f / 255.0f);

    float ag[8] = {0}, au[8] = {0};
    for (int blk = lane; blk < blocks; blk += 32) {
        const float bsc1 = r1 * (float)w1_s[blk];
        const uint8_t* bp1 = w1_p + (size_t)blk * 24u;
        const float bsc3 = r3 * (float)w3_s[blk];
        const uint8_t* bp3 = w3_p + (size_t)blk * 24u;
        const int xoff = blk << 7;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t a0 = bp1[3*p], a1 = bp1[3*p+1], a2 = bp1[3*p+2];
            const int8_t* g0 = s_cb + ((a0 | ((a1 & 0xFu) << 8)) << 3);
            const int8_t* g1 = s_cb + (((a1 >> 4) | (a2 << 4)) << 3);
            const uint32_t u0 = bp3[3*p], u1 = bp3[3*p+1], u2 = bp3[3*p+2];
            const int8_t* k0 = s_cb + ((u0 | ((u1 & 0xFu) << 8)) << 3);
            const int8_t* k1 = s_cb + (((u1 >> 4) | (u2 << 4)) << 3);
            const int po = xoff + (p << 4);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= nr) break;
                const float* x0 = xr[r] + po;
                const float* x1 = x0 + 8;
                float dg = 0.0f, du = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    float xv0 = x0[d], xv1 = x1[d];
                    dg = fmaf((float)g0[d], xv0, fmaf((float)g1[d], xv1, dg));
                    du = fmaf((float)k0[d], xv0, fmaf((float)k1[d], xv1, du));
                }
                ag[r] = fmaf(dg, bsc1, ag[r]);
                au[r] = fmaf(du, bsc3, au[r]);
            }
        }
    }

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= nr) break;
        float gv = ag[r], uv = au[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gv += __shfl_down_sync(mask, gv, off);
            uv += __shfl_down_sync(mask, uv, off);
        }
        if (lane == 0) {
            int pick = G[2 + r];
            float g_c = fminf(gv, swiglu_limit);
            float u_c = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            float sig = 1.0f / (1.0f + expf(-g_c));
            h_out[(size_t)pick * (size_t)inter + (size_t)row] =
                fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((g_c * sig) * u_c) * route_w[pick]));
        }
    }
}

// ===========================================================================
// Breakthrough #2: Native QTIP HYB-2048 L=12 Trellis MoE (`dsv41-qtip12-k384`)
// 1.571 bpw (exact 24 B/128w + 1 B u8 scale = 99.43 GiB 40L), ONLY 1 KB SMEM LUT!
// Continuous row-wide 3-bit trellis (s_t = (s_{t-1} >> 3) | (u_t << 9)):
//   - blk==0 starts at s=0; blk>0 loads initial 12-bit state from bp[-2..0] -> 100% parallel across lanes!
//   - 8.64 dB data-free (+0.95 dB over E8-12!), 98% of infinite-dim Shannon limit.
// ===========================================================================

__device__ __forceinline__ float2 fq15_qtip_hyb2048_decode(uint32_t st12, const float2* __restrict__ s_lut256) {
    uint32_t h = (st12 & 0xFFFu) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0xC2B2AE35u;
    float2 v = s_lut256[(h >> 23) & 0xFFu];
    float a = (h & 0x00400000u) ? v.y : v.x;
    float b = (h & 0x00400000u) ? v.x : v.y;
    a = __uint_as_float(__float_as_uint(a) ^ ((h & 0x8000u) << 16));
    b = __uint_as_float(__float_as_uint(b) ^ (h & 0x80000000u));
    return make_float2(a, b);
}

__device__ __forceinline__ float fq15_dot_qtip_l12_row(
    const float2*  __restrict__ s_lut256, // [256] float2 in SMEM (2 KB!)
    const uint8_t* __restrict__ p_row,    // [blocks * 24]
    const uint8_t* __restrict__ s_row,    // [blocks]
    float row_sc_inv255,
    const float*   __restrict__ s_x,      // [K] float in SMEM
    int blocks,
    int lane)
{
    float acc = 0.0f;
    for (int blk = lane; blk < blocks; blk += 32) {
        const float bsc = row_sc_inv255 * (float)s_row[blk];
        const uint8_t* bp = p_row + (size_t)blk * 24u;
        uint32_t st = (blk > 0) ? ((((uint32_t)bp[-2]) >> 4) | (((uint32_t)bp[-1]) << 4)) : 0u;
        const float* xb = s_x + (blk << 7);
        float bdot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t bits24 = (uint32_t)bp[3 * g] | ((uint32_t)bp[3 * g + 1] << 8) | ((uint32_t)bp[3 * g + 2] << 16);
            const float* xg = xb + (g << 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = (bits24 >> (3 * j)) & 7u;
                st = (st >> 3) | (u << 9);
                float2 w2 = fq15_qtip_hyb2048_decode(st, s_lut256);
                bdot = fmaf(w2.x, xg[2 * j], fmaf(w2.y, xg[2 * j + 1], bdot));
            }
        }
        acc = fmaf(bdot, bsc, acc);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    return acc;
}

// Helper: unpack lut256 (half2[256] in global) -> float2[256] in SMEM (2 KB)
__device__ __forceinline__ void fq15_load_qtip_lut_f2(const uint32_t* __restrict__ lut256, float2* s_lut, int tid) {
    uint32_t packed = lut256[tid];
    s_lut[tid] = make_float2(
        __half2float(__ushort_as_half((uint16_t)(packed & 0xFFFFu))),
        __half2float(__ushort_as_half((uint16_t)(packed >> 16)))
    );
}

// QTIP HYB-2048 L=12 Gate+Up+SwiGLU (`2 KB` float2 LUT + `20 KB` f32 s_x = `22 KB` SMEM!)
// Grid: (ceil(INTER/8), t * top_k, 1), Block: (256, 1, 1), SMEM: 2048 + HIDDEN * 4.
extern "C" __global__ void fq15_qtip_l12_gate_up_swiglu_sm121(
    const uint32_t* __restrict__ lut256,       // [256] half2
    const uint64_t* __restrict__ expert_ptrs,  // [384] or [t*top_k] if staged_mode=1
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int t,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit,
    int staged_mode)
{
    const int pick = blockIdx.y;
    const int tok  = pick / top_k;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_raw[];
    float2* s_lut = (float2*)smem_raw;
    float*  s_x   = (float*)(smem_raw + 2048);

    const int tid = threadIdx.x;
    fq15_load_qtip_lut_f2(lut256, s_lut, tid);
    const float* x_tok = x_rot + (size_t)tok * (size_t)hidden;
    for (int i = tid; i < hidden; i += 256) s_x[i] = x_tok[i];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= inter) return;

    const int ptr_idx = staged_mode ? pick : route_idx[pick];
    const float rw = route_w[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];

    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * 24u;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t rsc_bytes  = (size_t)inter * 4u;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + rsc_bytes;

    const uint8_t* w1_p = base;
    const uint8_t* w1_s = w1_p + pack_bytes;
    const float*   w1_r = (const float*)(w1_s + bsc_bytes);

    const uint8_t* w3_p = base + mat_bytes;
    const uint8_t* w3_s = w3_p + pack_bytes;
    const float*   w3_r = (const float*)(w3_s + bsc_bytes);

    const size_t row_p_off = (size_t)row * (size_t)blocks * 24u;
    const size_t row_s_off = (size_t)row * (size_t)blocks;

    float g_val = fq15_dot_qtip_l12_row(s_lut, w1_p + row_p_off, w1_s + row_s_off, w1_r[row] * (1.0f / 255.0f), s_x, blocks, lane);
    float u_val = fq15_dot_qtip_l12_row(s_lut, w3_p + row_p_off, w3_s + row_s_off, w3_r[row] * (1.0f / 255.0f), s_x, blocks, lane);

    if (lane == 0) {
        float g = fminf(g_val, swiglu_limit);
        float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
        float sig = 1.0f / (1.0f + expf(-g));
        h_out[(size_t)pick * (size_t)inter + (size_t)row] =
            fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((g * sig) * u) * rw));
    }
}

__device__ __forceinline__ void fq15_dot_qtip_l12_pair_bf16smem(
    const float2*   __restrict__ s_lut,
    const uint8_t*  __restrict__ p_row,
    const uint8_t*  __restrict__ s_row,
    float row_sc_inv255,
    const uint16_t* __restrict__ s_x0,
    const uint16_t* __restrict__ s_x1,
    int blocks,
    int lane,
    float& acc0,
    float& acc1)
{
    for (int blk = lane; blk < blocks; blk += 32) {
        const float bsc = row_sc_inv255 * (float)s_row[blk];
        const uint8_t* bp = p_row + (size_t)blk * 24u;
        uint32_t st = (blk > 0) ? ((((uint32_t)bp[-2]) >> 4) | (((uint32_t)bp[-1]) << 4)) : 0u;
        const int xoff = blk << 7;
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t bits24 = (uint32_t)bp[3 * g] | ((uint32_t)bp[3 * g + 1] << 8) | ((uint32_t)bp[3 * g + 2] << 16);
            const uint32_t* p0 = (const uint32_t*)(s_x0 + xoff + (g << 4));
            const uint32_t* p1 = (const uint32_t*)(s_x1 + xoff + (g << 4));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = (st >> 3) | (((bits24 >> (3 * j)) & 7u) << 9);
                float2 w2 = fq15_qtip_hyb2048_decode(st, s_lut);
                uint32_t u0 = p0[j];
                uint32_t u1 = p1[j];
                d0 = fmaf(w2.x, __uint_as_float((u0 & 0xFFFFu) << 16), fmaf(w2.y, __uint_as_float(u0 & 0xFFFF0000u), d0));
                d1 = fmaf(w2.x, __uint_as_float((u1 & 0xFFFFu) << 16), fmaf(w2.y, __uint_as_float(u1 & 0xFFFF0000u), d1));
            }
        }
        acc0 = fmaf(d0, bsc, acc0);
        acc1 = fmaf(d1, bsc, acc1);
    }
}

__device__ __forceinline__ float fq15_dot_qtip_l12_single_bf16smem(
    const float2*   __restrict__ s_lut,
    const uint8_t*  __restrict__ p_row,
    const uint8_t*  __restrict__ s_row,
    float row_sc_inv255,
    const uint16_t* __restrict__ s_x0,
    int blocks,
    int lane)
{
    float acc0 = 0.0f;
    for (int blk = lane; blk < blocks; blk += 32) {
        const float bsc = row_sc_inv255 * (float)s_row[blk];
        const uint8_t* bp = p_row + (size_t)blk * 24u;
        uint32_t st = (blk > 0) ? ((((uint32_t)bp[-2]) >> 4) | (((uint32_t)bp[-1]) << 4)) : 0u;
        const int xoff = blk << 7;
        float d0 = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t bits24 = (uint32_t)bp[3 * g] | ((uint32_t)bp[3 * g + 1] << 8) | ((uint32_t)bp[3 * g + 2] << 16);
            const uint32_t* p0 = (const uint32_t*)(s_x0 + xoff + (g << 4));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = (st >> 3) | (((bits24 >> (3 * j)) & 7u) << 9);
                float2 w2 = fq15_qtip_hyb2048_decode(st, s_lut);
                uint32_t u0 = p0[j];
                d0 = fmaf(w2.x, __uint_as_float((u0 & 0xFFFFu) << 16), fmaf(w2.y, __uint_as_float(u0 & 0xFFFF0000u), d0));
            }
        }
        acc0 = fmaf(d0, bsc, acc0);
    }
    return acc0;
}

// High-occupancy (22 KB SMEM -> 2 blocks/SM, 0 inner branches!) expert-deduplicated QTIP L=12 Gate+Up+SwiGLU.
// Processes shared tokens in pairs (2x BF16 = 20 KB + 2 KB LUT = 22 KB SMEM <= 24 KB!).
// Grid: (ceil(INTER/8), n_picks, 1), Block: (256, 1, 1), SMEM: 2048 + 2 * HIDDEN * 2 (22,528 B).
extern "C" __global__ void fq15_qtip_l12_gate_up_dedup_sm121(
    const uint32_t* __restrict__ lut256,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ groups,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit)
{
    constexpr int GI = 10;
    const int g = blockIdx.y;
    if (g >= groups[0]) return;

    extern __shared__ uint8_t smem_raw[];
    float2*   s_lut = (float2*)smem_raw;
    uint16_t* s_x   = (uint16_t*)(smem_raw + 2048);

    const int tid = threadIdx.x;
    fq15_load_qtip_lut_f2(lut256, s_lut, tid);

    const int32_t* G = groups + 1 + g * GI;
    const int eid = G[0];
    const int nr_total = (G[1] < 8) ? G[1] : 8;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * 24u;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t rsc_bytes  = (size_t)inter * 4u;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + rsc_bytes;

    for (int base_r = 0; base_r < nr_total; base_r += 2) {
        const int nr = ((nr_total - base_r) < 2) ? (nr_total - base_r) : 2;
        for (int r = 0; r < nr; ++r) {
            const int tok = G[2 + base_r + r] / top_k;
            const float* src = x_rot + (size_t)tok * (size_t)hidden;
            uint16_t* dst = s_x + (size_t)r * (size_t)hidden;
            for (int i = tid; i < hidden; i += 256) dst[i] = fq15_f32_to_bf16_rn(src[i]);
        }
        __syncthreads();

        if (row < inter) {
            const uint8_t* w1_p = base + (size_t)row * (size_t)blocks * 24u;
            const uint8_t* w1_s = base + pack_bytes + (size_t)row * (size_t)blocks;
            const float    r1   = ((const float*)(base + pack_bytes + bsc_bytes))[row] * (1.0f / 255.0f);
            const uint8_t* w3_base = base + mat_bytes;
            const uint8_t* w3_p = w3_base + (size_t)row * (size_t)blocks * 24u;
            const uint8_t* w3_s = w3_base + pack_bytes + (size_t)row * (size_t)blocks;
            const float    r3   = ((const float*)(w3_base + pack_bytes + bsc_bytes))[row] * (1.0f / 255.0f);
            const unsigned mask = 0xffffffffu;

            if (nr == 2) {
                float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                fq15_dot_qtip_l12_pair_bf16smem(s_lut, w1_p, w1_s, r1, s_x, s_x + hidden, blocks, lane, g0, g1);
                fq15_dot_qtip_l12_pair_bf16smem(s_lut, w3_p, w3_s, r3, s_x, s_x + hidden, blocks, lane, u0, u1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    g0 += __shfl_down_sync(mask, g0, off); g1 += __shfl_down_sync(mask, g1, off);
                    u0 += __shfl_down_sync(mask, u0, off); u1 += __shfl_down_sync(mask, u1, off);
                }
                if (lane == 0) {
                    int p0 = G[2 + base_r], p1 = G[2 + base_r + 1];
                    float gc0 = fminf(g0, swiglu_limit), uc0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                    float gc1 = fminf(g1, swiglu_limit), uc1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
                    h_out[(size_t)p0 * (size_t)inter + (size_t)row] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((gc0 / (1.0f + expf(-gc0))) * uc0) * route_w[p0]));
                    h_out[(size_t)p1 * (size_t)inter + (size_t)row] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((gc1 / (1.0f + expf(-gc1))) * uc1) * route_w[p1]));
                }
            } else {
                float g0 = fq15_dot_qtip_l12_single_bf16smem(s_lut, w1_p, w1_s, r1, s_x, blocks, lane);
                float u0 = fq15_dot_qtip_l12_single_bf16smem(s_lut, w3_p, w3_s, r3, s_x, blocks, lane);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    g0 += __shfl_down_sync(mask, g0, off);
                    u0 += __shfl_down_sync(mask, u0, off);
                }
                if (lane == 0) {
                    int p0 = G[2 + base_r];
                    float gc0 = fminf(g0, swiglu_limit), uc0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                    h_out[(size_t)p0 * (size_t)inter + (size_t)row] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((gc0 / (1.0f + expf(-gc0))) * uc0) * route_w[p0]));
                }
            }
        }
        __syncthreads();
    }
}

// QTIP HYB-2048 L=12 Down Projection + Top-K Combine directly into BF16 (`11.2 KB` SMEM!)
// Grid: (ceil(HIDDEN/8), t, 1), Block: (256, 1, 1), SMEM: 2048 + INTER * 4.
extern "C" __global__ void fq15_qtip_l12_down_combine_bf16_sm121(
    const uint32_t* __restrict__ lut256,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ h_rot,
    uint16_t*       __restrict__ out_bf16,
    int t,
    int top_k,
    int hidden,
    int inter,
    int staged_mode)
{
    const int tok = blockIdx.y;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_raw[];
    float2* s_lut = (float2*)smem_raw;
    float*  s_h   = (float*)(smem_raw + 2048);

    const int tid = threadIdx.x;
    fq15_load_qtip_lut_f2(lut256, s_lut, tid);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * 25u + 4u);
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * 24u;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;

    float total = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int pick = tok * top_k + s;
        const float* h_src = h_rot + (size_t)pick * (size_t)inter;
        for (int i = tid; i < inter; i += 256) s_h[i] = h_src[i];
        __syncthreads();

        if (row < hidden) {
            const int ptr_idx = staged_mode ? pick : route_idx[pick];
            const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
            const uint8_t* w2_p = base + 2u * w13_mat;
            const uint8_t* w2_s = w2_p + w2_pack_bytes;
            const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

            const size_t row_p_off = (size_t)row * (size_t)i_blocks * 24u;
            const size_t row_s_off = (size_t)row * (size_t)i_blocks;
            float d_val = fq15_dot_qtip_l12_row(s_lut, w2_p + row_p_off, w2_s + row_s_off, w2_r[row] * (1.0f / 255.0f), s_h, i_blocks, lane);
            if (lane == 0) {
                total += fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d_val));
            }
        }
        __syncthreads();
    }

    if (row < hidden && lane == 0) {
        out_bf16[(size_t)tok * (size_t)hidden + (size_t)row] = fq15_f32_to_bf16_rn(total);
    }
}

// ===========================================================================
// Breakthrough #5: QTIP HYB-2048 L=12 V2/V3 Turbo Suite (`LUT4096` + sm_121a TC)
//
// Precomputes a 16 KB direct `half2[4096]` LUT once at load time directly from
// `lut256` (zero format change, bit-exact to `fq15_qtip_hyb2048_decode`):
//   1. `t == 1` (and NVMe-staged): 16-lane half-warp 100%-utilization decode
//      (`5120 = 160x32`, `2304 = 144x16`, BF16 SMEM `s_x` + `cvt.rn.bf16x2.f32`).
//      Measured L2-cold GB10 40L MoE: 27.98 ms -> 11.72 ms (2.39x, 142.4 GB/s).
//   2. `2 <= t <= 768` (DSpark verify + short/med prefill): Zero-sync `BM=16`
//      `mma.sync.aligned.m16n8k16` Tensor-Core Grouped GEMM (`37.7 KB` SMEM).
//      Measured L2-cold GB10 40L MoE: M=6 DSpark 149.8 ms -> 53.41 ms (2.80x);
//      T=512 prefill 13,821 ms -> 1,190 ms (11.6x).
//   3. `t > 768` (long prefill): `BM=64, BK=64` Parallel Dual-B (`w1+w3` in
//      parallel; `BN=128` down) Tensor-Core Grouped GEMM (`43.8 KB` <= 48 KB).
//      Measured L2-cold GB10 40L MoE: T=2048 1,715 ms (1,194 tok/s, 32x);
//      T=4096 2,569 ms (1,594 tok/s, 43x).
// ===========================================================================

__device__ __forceinline__ uint32_t fq15_f32x2_to_bf16x2_rn(float a, float b) {
    uint32_t out;
    // PTX cvt.rn.bf16x2.f32 d, src_hi, src_lo -> d[15:0]=a, d[31:16]=b
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float2 fq15_u32_f16x2_to_f32x2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

// Grid: (16, 1, 1), Block: (256, 1, 1). Precomputes 16 KB `half2[4096]` LUT from 1 KB `lut256`.
extern "C" __global__ void fq15_qtip_build_lut4096_f16x2_sm121(
    const uint32_t* __restrict__ lut256,
    uint32_t*       __restrict__ lut4096)
{
    __shared__ float2 s_lut[256];
    const int tid = threadIdx.x;
    if (tid < 256) fq15_load_qtip_lut_f2(lut256, s_lut, tid);
    __syncthreads();
    for (int st = blockIdx.x * blockDim.x + tid; st < 4096; st += gridDim.x * blockDim.x) {
        float2 v = fq15_qtip_hyb2048_decode((uint32_t)st, s_lut);
        __half2 h2 = __float22half2_rn(v);
        lut4096[st] = *reinterpret_cast<const uint32_t*>(&h2);
    }
}

// Deterministic top-K reduction: down_picks[t * top_k, hidden] f32 -> out_bf16[t, hidden] bf16.
// Grid: (ceil(HIDDEN/256), t, 1), Block: (256, 1, 1).
extern "C" __global__ void fq15_sum_down_f32_to_bf16_sm121(
    const float* __restrict__ down_picks,
    uint16_t*    __restrict__ out_bf16,
    int t,
    int top_k,
    int hidden)
{
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= t || col >= hidden) return;
    float sum = 0.0f;
    const int base = tok * top_k;
    for (int s = 0; s < top_k; ++s) {
        sum += down_picks[(size_t)(base + s) * (size_t)hidden + (size_t)col];
    }
    out_bf16[(size_t)tok * (size_t)hidden + (size_t)col] = fq15_f32_to_bf16_rn(sum);
}

__device__ __forceinline__ float fq15_qtip_v2_dot_sub32(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ p_row,
    const uint8_t*  __restrict__ s_row,
    float row_sc_inv255,
    const uint32_t* __restrict__ s_x2,
    int n_sub32,
    int hlane)
{
    float acc = 0.0f;
    for (int sb = hlane; sb < n_sub32; sb += 16) {
        const float bsc = row_sc_inv255 * (float)s_row[sb >> 2];
        const uint8_t* bp = p_row + (size_t)sb * 6u;
        uint32_t st = (sb > 0) ? ((uint32_t)(*(const uint16_t*)(bp - 2)) >> 4) : 0u;
        const uint16_t h0 = *(const uint16_t*)(bp + 0);
        const uint16_t h1 = *(const uint16_t*)(bp + 2);
        const uint16_t h2 = *(const uint16_t*)(bp + 4);
        const uint32_t b24_0 = (uint32_t)h0 | (((uint32_t)h1 & 0xFFu) << 16);
        const uint32_t b24_1 = ((uint32_t)h1 >> 8) | ((uint32_t)h2 << 8);
        const uint32_t* xp = s_x2 + (sb << 4);
        float d = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            st = ((st >> 3) | (((b24_0 >> (3 * j)) & 7u) << 9)) & 0xFFFu;
            float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
            uint32_t x2 = xp[j];
            d = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), d));
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            st = ((st >> 3) | (((b24_1 >> (3 * j)) & 7u) << 9)) & 0xFFFu;
            float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
            uint32_t x2 = xp[8 + j];
            d = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), d));
        }
        acc = fmaf(d, bsc, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    return acc;
}

__device__ __forceinline__ float fq15_qtip_v2_dot_sub16(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ p_row,
    const uint8_t*  __restrict__ s_row,
    float row_sc_inv255,
    const uint32_t* __restrict__ s_x2,
    int n_sub16,
    int hlane)
{
    float acc = 0.0f;
    for (int sb = hlane; sb < n_sub16; sb += 16) {
        const float bsc = row_sc_inv255 * (float)s_row[sb >> 3];
        const uint8_t* bp = p_row + (size_t)sb * 3u;
        uint32_t st = (sb > 0) ? ((((uint32_t)bp[-2]) >> 4) | (((uint32_t)bp[-1]) << 4)) : 0u;
        const uint32_t b24 = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8) | ((uint32_t)bp[2] << 16);
        const uint32_t* xp = s_x2 + (sb << 3);
        float d = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            st = ((st >> 3) | (((b24 >> (3 * j)) & 7u) << 9)) & 0xFFFu;
            float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
            uint32_t x2 = xp[j];
            d = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), d));
        }
        acc = fmaf(d, bsc, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    return acc;
}

// Grid: (ceil(INTER/16), t * top_k, 1), Block: (256, 1, 1), SMEM: 16384 + HIDDEN * 2 (26,624 B -> 3 CTAs/SM).
extern "C" __global__ void fq15_qtip_l12_gate_up_v2_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int t,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit,
    int staged_mode)
{
    const int pick = blockIdx.y;
    const int tok = pick / top_k;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_wf[];
    uint32_t* s_lut = (uint32_t*)smem_wf;
    uint32_t* s_x2  = (uint32_t*)(smem_wf + 16384);
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    const float2* x_f2 = (const float2*)(x_rot + (size_t)tok * (size_t)hidden);
    for (int i = tid; i < (hidden >> 1); i += 256) {
        float2 v = x_f2[i];
        s_x2[i] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;
    if (row >= inter) return;

    const int ptr_idx = staged_mode ? pick : route_idx[pick];
    const float rw = route_w[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * 24u;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + (size_t)inter * 4u;

    const uint8_t* w1_p = base + (size_t)row * (size_t)blocks * 24u;
    const uint8_t* w1_s = base + pack_bytes + (size_t)row * (size_t)blocks;
    const float    r1   = ((const float*)(base + pack_bytes + bsc_bytes))[row] * (1.0f / 255.0f);
    const uint8_t* w3_b = base + mat_bytes;
    const uint8_t* w3_p = w3_b + (size_t)row * (size_t)blocks * 24u;
    const uint8_t* w3_s = w3_b + pack_bytes + (size_t)row * (size_t)blocks;
    const float    r3   = ((const float*)(w3_b + pack_bytes + bsc_bytes))[row] * (1.0f / 255.0f);

    float g_val = fq15_qtip_v2_dot_sub32(s_lut, w1_p, w1_s, r1, s_x2, hidden >> 5, hlane);
    float u_val = fq15_qtip_v2_dot_sub32(s_lut, w3_p, w3_s, r3, s_x2, hidden >> 5, hlane);

    if (hlane == 0) {
        float g = fminf(g_val, swiglu_limit);
        float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
        float v = ((g / (1.0f + expf(-g))) * u) * rw;
        h_out[(size_t)pick * (size_t)inter + (size_t)row] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
    }
}

// Grid: (ceil(HIDDEN/16), t, 1), Block: (256, 1, 1), SMEM: 16384 + INTER * 2 (20,992 B -> 4 CTAs/SM).
extern "C" __global__ void fq15_qtip_l12_down_combine_v2_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ h_rot,
    uint16_t*       __restrict__ out_bf16,
    int t,
    int top_k,
    int hidden,
    int inter,
    int staged_mode)
{
    const int tok = blockIdx.y;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_wf[];
    uint32_t* s_lut = (uint32_t*)smem_wf;
    uint32_t* s_h2  = (uint32_t*)(smem_wf + 16384);
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;
    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * 25u + 4u);
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * 24u;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;

    float total = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int pick = tok * top_k + s;
        const float2* h_f2 = (const float2*)(h_rot + (size_t)pick * (size_t)inter);
        for (int i = tid; i < (inter >> 1); i += 256) {
            float2 v = h_f2[i];
            s_h2[i] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < hidden) {
            const int ptr_idx = staged_mode ? pick : route_idx[pick];
            const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
            const uint8_t* w2_p = base + 2u * w13_mat + (size_t)row * (size_t)i_blocks * 24u;
            const uint8_t* w2_s = base + 2u * w13_mat + w2_pack_bytes + (size_t)row * (size_t)i_blocks;
            const float    r2   = ((const float*)(base + 2u * w13_mat + w2_pack_bytes + w2_bsc_bytes))[row] * (1.0f / 255.0f);
            float d = fq15_qtip_v2_dot_sub16(s_lut, w2_p, w2_s, r2, s_h2, inter >> 4, hlane);
            if (hlane == 0) total += fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d));
        }
        __syncthreads();
    }
    if (row < hidden && hlane == 0) {
        out_bf16[(size_t)tok * (size_t)hidden + (size_t)row] = fq15_f32_to_bf16_rn(total);
    }
}

__device__ __forceinline__ void fq15_build_tc_tiles_impl(
    const int32_t* __restrict__ route_idx,
    int32_t*       __restrict__ sorted_picks,
    int32_t*       __restrict__ tile_meta,
    int n_picks,
    int bm)
{
    const int tid = threadIdx.x;
    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_off[384];
    __shared__ int32_t s_cur[384];
    __shared__ int32_t s_toff[384];

    s_cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < n_picks; p += 384) {
        int eid = route_idx[p];
        if (eid >= 0 && eid < 384) atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc_p = 0, acc_t = 0;
        for (int e = 0; e < 384; ++e) {
            int c = s_cnt[e];
            s_off[e] = acc_p; s_cur[e] = acc_p; s_toff[e] = acc_t;
            acc_p += c;
            acc_t += (c + bm - 1) / bm;
        }
        tile_meta[0] = acc_t;
    }
    __syncthreads();
    for (int p = tid; p < n_picks; p += 384) {
        int eid = route_idx[p];
        if (eid >= 0 && eid < 384) sorted_picks[atomicAdd(&s_cur[eid], 1)] = p;
    }
    __syncthreads();
    int c = s_cnt[tid], base_p = s_off[tid], base_t = s_toff[tid];
    int nt = (c + bm - 1) / bm;
    for (int k = 0; k < nt; ++k) {
        int rem = c - k * bm;
        int32_t* dst = tile_meta + 1 + ((base_t + k) << 2);
        dst[0] = tid;
        dst[1] = base_p + k * bm;
        dst[2] = (rem < bm) ? rem : bm;
        dst[3] = 0;
    }
}

// Grid: (1, 1, 1), Block: (384, 1, 1). Zero-sync GPU tile builders for BM=16 and BM=64.
extern "C" __global__ void fq15_build_tc_tiles_bm16_sm121(
    const int32_t* __restrict__ route_idx,
    int32_t*       __restrict__ sorted_picks,
    int32_t*       __restrict__ tile_meta,
    int n_picks)
{
    fq15_build_tc_tiles_impl(route_idx, sorted_picks, tile_meta, n_picks, 16);
}

extern "C" __global__ void fq15_build_tc_tiles_bm64_sm121(
    const int32_t* __restrict__ route_idx,
    int32_t*       __restrict__ sorted_picks,
    int32_t*       __restrict__ tile_meta,
    int n_picks)
{
    fq15_build_tc_tiles_impl(route_idx, sorted_picks, tile_meta, n_picks, 64);
}

__device__ __forceinline__ void fq15_qtip_decode_tile64x128_lut4096(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ w_p,
    const uint8_t*  __restrict__ w_s,
    const float*    __restrict__ w_r,
    uint16_t*                    s_B, // [64 * 136] bf16
    int n_base, int N, int blk, int blocks, int tid)
{
    const int r_loc = tid >> 2;
    const int sub   = tid & 3;
    const int gn    = n_base + r_loc;
    uint16_t* dst   = s_B + r_loc * 136 + (sub << 5);
    if (gn >= N) {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        ((uint4*)dst)[0] = z; ((uint4*)dst)[1] = z;
        ((uint4*)dst)[2] = z; ((uint4*)dst)[3] = z;
        return;
    }
    const uint8_t* p_row = w_p + (size_t)gn * (size_t)blocks * 24u;
    const float bsc = (w_r[gn] * (1.0f / 255.0f)) * (float)w_s[(size_t)gn * (size_t)blocks + (size_t)blk];
    const uint8_t* bp_g = p_row + (size_t)blk * 24u + (size_t)(sub * 6);
    uint32_t st = (blk > 0 || sub > 0) ? ((uint32_t)(*(const uint16_t*)(bp_g - 2)) >> 4) : 0u;
    const uint16_t h0 = *(const uint16_t*)(bp_g + 0);
    const uint16_t h1 = *(const uint16_t*)(bp_g + 2);
    const uint16_t h2 = *(const uint16_t*)(bp_g + 4);
    const uint32_t b24[2] = {
        (uint32_t)h0 | (((uint32_t)h1 & 0xFFu) << 16),
        ((uint32_t)h1 >> 8) | ((uint32_t)h2 << 8)
    };
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t bits24 = b24[g];
        uint32_t packed[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            st = ((st >> 3) | (((bits24 >> (3 * j)) & 7u) << 9)) & 0xFFFu;
            float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
            packed[j] = fq15_f32x2_to_bf16x2_rn(w2.x * bsc, w2.y * bsc);
        }
        ((uint4*)(dst + g * 16))[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        ((uint4*)(dst + g * 16))[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    }
}

__device__ __forceinline__ void fq15_mma_k128_tile(
    const uint16_t* s_A,
    const uint16_t* s_B,
    int bn_off,
    int group_id,
    int tid_in_group,
    float (&d)[4])
{
    const uint16_t* a_r0 = s_A + group_id * 136;
    const uint16_t* a_r1 = s_A + (group_id + 8) * 136;
    const uint16_t* b_r  = s_B + (bn_off + group_id) * 136;
    #pragma unroll
    for (int k_sub = 0; k_sub < 128; k_sub += 16) {
        const int k0 = k_sub + (tid_in_group << 1);
        const int k1 = k0 + 8;
        const uint32_t a0 = *(const uint32_t*)(a_r0 + k0);
        const uint32_t a1 = *(const uint32_t*)(a_r1 + k0);
        const uint32_t a2 = *(const uint32_t*)(a_r0 + k1);
        const uint32_t a3 = *(const uint32_t*)(a_r1 + k1);
        const uint32_t b0 = *(const uint32_t*)(b_r + k0);
        const uint32_t b1 = *(const uint32_t*)(b_r + k1);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3])
        );
    }
}

// Grid: (ceil(INTER/64), max_tiles, 1), Block: (256, 1, 1), SMEM: 16384 + (16 + 64) * 136 * 2 (38,144 B).
extern "C" __global__ void fq15_qtip_l12_tc16_gate_up_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_wf[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_wf;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A = (uint16_t*)(smem_wf + 16384);
    uint16_t* s_B = s_A + 16 * 136;

    __shared__ int32_t s_picks[16], s_toks[16];
    __shared__ float   s_rw[16];
    if (tid < 16) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p; s_toks[tid] = p / top_k; s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1; s_toks[tid] = -1; s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * 24u;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + (size_t)inter * 4u;
    const uint8_t* w1_p = base, *w1_s = w1_p + pack_bytes;
    const float*   w1_r = (const float*)(w1_s + bsc_bytes);
    const uint8_t* w3_p = base + mat_bytes, *w3_s = w3_p + pack_bytes;
    const float*   w3_r = (const float*)(w3_s + bsc_bytes);

    const int n_base = blockIdx.x * 64;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int bn_off = warp << 3;

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = 0; blk < blocks; ++blk) {
        const int a_row = tid >> 4;
        const int a_col = (tid & 15) << 3;
        const int tok = s_toks[a_row];
        uint4* a_dst = (uint4*)(s_A + a_row * 136 + a_col);
        if (tok >= 0) {
            const float4* src4 = (const float4*)(x_rot + (size_t)tok * (size_t)hidden + (size_t)(blk << 7) + (size_t)a_col);
            float4 v0 = src4[0], v1 = src4[1];
            *a_dst = make_uint4(
                fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
        } else {
            *a_dst = make_uint4(0u, 0u, 0u, 0u);
        }

        fq15_qtip_decode_tile64x128_lut4096(s_lut, w1_p, w1_s, w1_r, s_B, n_base, inter, blk, blocks, tid);
        __syncthreads();
        fq15_mma_k128_tile(s_A, s_B, bn_off, group_id, tid_in_group, ag);
        __syncthreads();

        fq15_qtip_decode_tile64x128_lut4096(s_lut, w3_p, w3_s, w3_r, s_B, n_base, inter, blk, blocks, tid);
        __syncthreads();
        fq15_mma_k128_tile(s_A, s_B, bn_off, group_id, tid_in_group, au);
        __syncthreads();
    }

    const int r0 = group_id, r1 = group_id + 8;
    const int c0 = n_base + bn_off + (tid_in_group << 1);
    auto emit = [&](int r, int c, float g_val, float u_val) {
        if (r < m_cnt && c < inter) {
            float g = fminf(g_val, swiglu_limit);
            float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
            float v = ((g / (1.0f + expf(-g))) * u) * s_rw[r];
            h_out[(size_t)s_picks[r] * (size_t)inter + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    emit(r0, c0,     ag[0], au[0]);
    emit(r0, c0 + 1, ag[1], au[1]);
    emit(r1, c0,     ag[2], au[2]);
    emit(r1, c0 + 1, ag[3], au[3]);
}

// Grid: (ceil(HIDDEN/64), max_tiles, 1), Block: (256, 1, 1), SMEM: 16384 + (16 + 64) * 136 * 2 (38,144 B).
extern "C" __global__ void fq15_qtip_l12_tc16_down_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden,
    int inter)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_wf[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_wf;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A = (uint16_t*)(smem_wf + 16384);
    uint16_t* s_B = s_A + 16 * 136;

    __shared__ int32_t s_picks[16];
    if (tid < 16) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * 25u + 4u);
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * 24u;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;
    const uint8_t* w2_p = base + 2u * w13_mat;
    const uint8_t* w2_s = w2_p + w2_pack_bytes;
    const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

    const int n_base = blockIdx.x * 64;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int bn_off = warp << 3;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = 0; blk < i_blocks; ++blk) {
        const int a_row = tid >> 4;
        const int a_col = (tid & 15) << 3;
        const int pick = s_picks[a_row];
        uint4* a_dst = (uint4*)(s_A + a_row * 136 + a_col);
        if (pick >= 0) {
            const float4* src4 = (const float4*)(h_rot + (size_t)pick * (size_t)inter + (size_t)(blk << 7) + (size_t)a_col);
            float4 v0 = src4[0], v1 = src4[1];
            *a_dst = make_uint4(
                fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
        } else {
            *a_dst = make_uint4(0u, 0u, 0u, 0u);
        }

        fq15_qtip_decode_tile64x128_lut4096(s_lut, w2_p, w2_s, w2_r, s_B, n_base, hidden, blk, i_blocks, tid);
        __syncthreads();
        fq15_mma_k128_tile(s_A, s_B, bn_off, group_id, tid_in_group, acc);
        __syncthreads();
    }

    const int r0 = group_id, r1 = group_id + 8;
    const int c0 = n_base + bn_off + (tid_in_group << 1);
    auto emit = [&](int r, int c, float v) {
        if (r < m_cnt && c < hidden) {
            down_picks[(size_t)s_picks[r] * (size_t)hidden + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    emit(r0, c0,     acc[0]);
    emit(r0, c0 + 1, acc[1]);
    emit(r1, c0,     acc[2]);
    emit(r1, c0 + 1, acc[3]);
}

__device__ __forceinline__ void fq15_qtip_decode_tile64x64_128t_lut4096(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ w_p,
    const uint8_t*  __restrict__ w_s,
    const float*    __restrict__ w_r,
    uint16_t*                    s_B, // [64 * 72] bf16
    int n_base, int N, int k64, int blocks, int tid128)
{
    const int r_loc = tid128 >> 1;
    const int sub   = tid128 & 1;
    const int gn    = n_base + r_loc;
    uint16_t* dst   = s_B + r_loc * 72 + (sub << 5);
    if (gn >= N) {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        ((uint4*)dst)[0] = z; ((uint4*)dst)[1] = z; ((uint4*)dst)[2] = z; ((uint4*)dst)[3] = z;
        return;
    }
    const int blk = k64 >> 1;
    const int sb_in_row = (k64 << 1) + sub;
    const float bsc = (w_r[gn] * (1.0f / 255.0f)) * (float)w_s[(size_t)gn * (size_t)blocks + (size_t)blk];
    const uint8_t* bp = w_p + (size_t)gn * (size_t)blocks * 24u + (size_t)sb_in_row * 6u;
    uint32_t st = (sb_in_row > 0) ? ((uint32_t)(*(const uint16_t*)(bp - 2)) >> 4) : 0u;
    const uint16_t h0 = *(const uint16_t*)(bp + 0);
    const uint16_t h1 = *(const uint16_t*)(bp + 2);
    const uint16_t h2 = *(const uint16_t*)(bp + 4);
    const uint32_t b24[2] = {
        (uint32_t)h0 | (((uint32_t)h1 & 0xFFu) << 16),
        ((uint32_t)h1 >> 8) | ((uint32_t)h2 << 8)
    };
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t bits = b24[g];
        uint32_t pk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            st = ((st >> 3) | (((bits >> (3 * j)) & 7u) << 9)) & 0xFFFu;
            float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
            pk[j] = fq15_f32x2_to_bf16x2_rn(w2.x * bsc, w2.y * bsc);
        }
        ((uint4*)(dst + g * 16))[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        ((uint4*)(dst + g * 16))[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
    }
}

__device__ __forceinline__ void fq15_mma_k64_tile(
    const uint16_t* s_A,
    const uint16_t* s_B,
    int bn_off,
    int group_id,
    int tid_in_group,
    float (&d)[4])
{
    const uint16_t* a_r0 = s_A + group_id * 72;
    const uint16_t* a_r1 = s_A + (group_id + 8) * 72;
    const uint16_t* b_r  = s_B + (bn_off + group_id) * 72;
    #pragma unroll
    for (int k_sub = 0; k_sub < 64; k_sub += 16) {
        const int k0 = k_sub + (tid_in_group << 1);
        const int k1 = k0 + 8;
        const uint32_t a0 = *(const uint32_t*)(a_r0 + k0);
        const uint32_t a1 = *(const uint32_t*)(a_r1 + k0);
        const uint32_t a2 = *(const uint32_t*)(a_r0 + k1);
        const uint32_t a3 = *(const uint32_t*)(a_r1 + k1);
        const uint32_t b0 = *(const uint32_t*)(b_r + k0);
        const uint32_t b1 = *(const uint32_t*)(b_r + k1);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3])
        );
    }
}

// Grid: (ceil(INTER/64), max_tiles, 1), Block: (256, 1, 1), SMEM: 16384 + (64 + 128) * 72 * 2 (44,032 B <= 48 KB).
extern "C" __global__ void fq15_qtip_l12_tc64_gate_up_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_wf[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_wf;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A  = (uint16_t*)(smem_wf + 16384);
    uint16_t* s_B0 = s_A  + 64 * 72;
    uint16_t* s_B1 = s_B0 + 64 * 72;

    __shared__ int32_t s_picks[64], s_toks[64];
    __shared__ float   s_rw[64];
    if (tid < 64) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p; s_toks[tid] = p / top_k; s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1; s_toks[tid] = -1; s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int blocks = hidden >> 7;
    const int n_k64 = hidden >> 6;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * 24u;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + (size_t)inter * 4u;
    const uint8_t* w1_p = base, *w1_s = w1_p + pack_bytes;
    const float*   w1_r = (const float*)(w1_s + bsc_bytes);
    const uint8_t* w3_p = base + mat_bytes, *w3_s = w3_p + pack_bytes;
    const float*   w3_r = (const float*)(w3_s + bsc_bytes);

    const int n_base = blockIdx.x * 64;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int m_warp_base = (warp >> 2) * 32;
    const int n_warp_base = (warp & 3) << 4;

    float ag[2][2][4] = {};
    float au[2][2][4] = {};

    for (int k64 = 0; k64 < n_k64; ++k64) {
        #pragma unroll
        for (int r_step = 0; r_step < 64; r_step += 32) {
            const int a_row = r_step + (tid >> 3);
            const int a_col = (tid & 7) << 3;
            const int tok = s_toks[a_row];
            uint4* a_dst = (uint4*)(s_A + a_row * 72 + a_col);
            if (tok >= 0) {
                const float4* src4a = (const float4*)(x_rot + (size_t)tok * (size_t)hidden + (size_t)(k64 << 6) + (size_t)a_col);
                float4 v0 = src4a[0], v1 = src4a[1];
                *a_dst = make_uint4(
                    fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                    fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
            } else {
                *a_dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 128) {
            fq15_qtip_decode_tile64x64_128t_lut4096(s_lut, w1_p, w1_s, w1_r, s_B0, n_base, inter, k64, blocks, tid);
        } else {
            fq15_qtip_decode_tile64x64_128t_lut4096(s_lut, w3_p, w3_s, w3_r, s_B1, n_base, inter, k64, blocks, tid - 128);
        }
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B0, n_warp_base + ni * 8, group_id, tid_in_group, ag[mi][ni]);
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B1, n_warp_base + ni * 8, group_id, tid_in_group, au[mi][ni]);
            }
        __syncthreads();
    }

    auto emit = [&](int r, int c, float g_val, float u_val) {
        if (r < m_cnt && c < inter) {
            float g = fminf(g_val, swiglu_limit);
            float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
            float v = ((g / (1.0f + expf(-g))) * u) * s_rw[r];
            h_out[(size_t)s_picks[r] * (size_t)inter + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_warp_base + mi * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n_base + n_warp_base + ni * 8 + (tid_in_group << 1);
            emit(r0, c0,     ag[mi][ni][0], au[mi][ni][0]);
            emit(r0, c0 + 1, ag[mi][ni][1], au[mi][ni][1]);
            emit(r1, c0,     ag[mi][ni][2], au[mi][ni][2]);
            emit(r1, c0 + 1, ag[mi][ni][3], au[mi][ni][3]);
        }
    }
}

// Grid: (ceil(HIDDEN/128), max_tiles, 1), Block: (256, 1, 1), SMEM: 16384 + (64 + 128) * 72 * 2 (44,032 B <= 48 KB).
extern "C" __global__ void fq15_qtip_l12_tc64_down_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden,
    int inter)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_wf[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_wf;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A  = (uint16_t*)(smem_wf + 16384);
    uint16_t* s_B0 = s_A  + 64 * 72;
    uint16_t* s_B1 = s_B0 + 64 * 72;

    __shared__ int32_t s_picks[64];
    if (tid < 64) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    const int n_k64 = inter >> 6;
    const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * 25u + 4u);
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * 24u;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;
    const uint8_t* w2_p = base + 2u * w13_mat;
    const uint8_t* w2_s = w2_p + w2_pack_bytes;
    const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

    const int n_base = blockIdx.x * 128;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int m_warp_base = (warp >> 2) * 32;
    const int n_warp_base = (warp & 3) << 4;

    float acc0[2][2][4] = {};
    float acc1[2][2][4] = {};

    for (int k64 = 0; k64 < n_k64; ++k64) {
        #pragma unroll
        for (int r_step = 0; r_step < 64; r_step += 32) {
            const int a_row = r_step + (tid >> 3);
            const int a_col = (tid & 7) << 3;
            const int pick = s_picks[a_row];
            uint4* a_dst = (uint4*)(s_A + a_row * 72 + a_col);
            if (pick >= 0) {
                const float4* src4a = (const float4*)(h_rot + (size_t)pick * (size_t)inter + (size_t)(k64 << 6) + (size_t)a_col);
                float4 v0 = src4a[0], v1 = src4a[1];
                *a_dst = make_uint4(
                    fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                    fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
            } else {
                *a_dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 128) {
            fq15_qtip_decode_tile64x64_128t_lut4096(s_lut, w2_p, w2_s, w2_r, s_B0, n_base,      hidden, k64, i_blocks, tid);
        } else {
            fq15_qtip_decode_tile64x64_128t_lut4096(s_lut, w2_p, w2_s, w2_r, s_B1, n_base + 64, hidden, k64, i_blocks, tid - 128);
        }
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B0, n_warp_base + ni * 8, group_id, tid_in_group, acc0[mi][ni]);
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B1, n_warp_base + ni * 8, group_id, tid_in_group, acc1[mi][ni]);
            }
        __syncthreads();
    }

    auto emit = [&](int r, int c, float v) {
        if (r < m_cnt && c < hidden) {
            down_picks[(size_t)s_picks[r] * (size_t)hidden + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_warp_base + mi * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n_base + n_warp_base + ni * 8 + (tid_in_group << 1);
            emit(r0, c0,      acc0[mi][ni][0]); emit(r0, c0 + 1,  acc0[mi][ni][1]);
            emit(r1, c0,      acc0[mi][ni][2]); emit(r1, c0 + 1,  acc0[mi][ni][3]);
            emit(r0, c0 + 64, acc1[mi][ni][0]); emit(r0, c0 + 65, acc1[mi][ni][1]);
            emit(r1, c0 + 64, acc1[mi][ni][2]); emit(r1, c0 + 65, acc1[mi][ni][3]);
        }
    }
}

// ===========================================================================
// Breakthrough #6: Variable-Rate Water-Filled QTIP-L12 (`dsv41-qtipwf-k384`)
// Exact 2-bit/pair (`1.071 bpw`, 16 B/128w) and 4-bit/pair (`2.071 bpw`, 32 B/128w)
// V2/V3 kernels sharing the EXACT same 16 KB `LUT4096` (`half2[4096]`), tile builders,
// and top-K sum reduction as 3-bit `QTIP-L12`!
//   - B=2: 16 B/blk (4 B/sub32, 2 B/sub16), 100% aligned u32/u16 loads, 5.61 dB
//   - B=4: 32 B/blk (8 B/sub32, 4 B/sub16), 100% aligned u32 loads, 11.27 dB (+3.01 dB SwiGLU!)
// ===========================================================================

template<int BITS>
__device__ __forceinline__ float fq15_qtip_wf_dot_sub32(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ p_row,
    const uint8_t*  __restrict__ s_row,
    float row_sc_inv255,
    const uint32_t* __restrict__ s_x2,
    int n_sub32,
    int hlane)
{
    const uint32_t* p32 = (const uint32_t*)p_row;
    float acc = 0.0f;
    for (int sb = hlane; sb < n_sub32; sb += 16) {
        const float bsc = row_sc_inv255 * (float)s_row[sb >> 2];
        const uint32_t* xp = s_x2 + (sb << 4);
        float d = 0.0f;
        if constexpr (BITS == 2) {
            uint32_t st = (sb > 0) ? (p32[sb - 1] >> 20) : 0u;
            const uint32_t w32 = p32[sb];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                st = ((st >> 2) | (((w32 >> (2 * j)) & 3u) << 10)) & 0xFFFu;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
                uint32_t x2 = xp[j];
                d = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                    fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), d));
            }
        } else {
            uint32_t st = (sb > 0) ? (p32[2 * sb - 1] >> 20) : 0u;
            const uint32_t w0 = p32[2 * sb];
            const uint32_t w1 = p32[2 * sb + 1];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = ((st >> 4) | (((w0 >> (4 * j)) & 15u) << 8)) & 0xFFFu;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
                uint32_t x2 = xp[j];
                d = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                    fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), d));
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = ((st >> 4) | (((w1 >> (4 * j)) & 15u) << 8)) & 0xFFFu;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
                uint32_t x2 = xp[8 + j];
                d = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                    fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), d));
            }
        }
        acc = fmaf(d, bsc, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    return acc;
}

template<int BITS>
__device__ __forceinline__ float fq15_qtip_wf_dot_sub16(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ p_row,
    const uint8_t*  __restrict__ s_row,
    float row_sc_inv255,
    const uint32_t* __restrict__ s_x2,
    int n_sub16,
    int hlane)
{
    float acc = 0.0f;
    for (int sb = hlane; sb < n_sub16; sb += 16) {
        const float bsc = row_sc_inv255 * (float)s_row[sb >> 3];
        const uint32_t* xp = s_x2 + (sb << 3);
        float d = 0.0f;
        if constexpr (BITS == 2) {
            const uint16_t* p16 = (const uint16_t*)p_row;
            uint32_t st = (sb > 0) ? ((uint32_t)p16[sb - 1] >> 4) : 0u;
            const uint32_t w16 = (uint32_t)p16[sb];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = ((st >> 2) | (((w16 >> (2 * j)) & 3u) << 10)) & 0xFFFu;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
                uint32_t x2 = xp[j];
                d = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                    fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), d));
            }
        } else {
            const uint32_t* p32 = (const uint32_t*)p_row;
            uint32_t st = (sb > 0) ? (p32[sb - 1] >> 20) : 0u;
            const uint32_t w32 = p32[sb];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = ((st >> 4) | (((w32 >> (4 * j)) & 15u) << 8)) & 0xFFFu;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
                uint32_t x2 = xp[j];
                d = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                    fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), d));
            }
        }
        acc = fmaf(d, bsc, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    return acc;
}

template<int BITS>
__device__ __forceinline__ void fq15_qtip_wf_decode_sub32_to_bf16(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ w_p,
    const uint8_t*  __restrict__ w_s,
    const float*    __restrict__ w_r,
    uint16_t*                    dst,
    int gn, int N, int sb_in_row, int blocks)
{
    constexpr size_t BLK_PACK = (BITS == 2) ? 16u : 32u;
    if (gn >= N) {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        ((uint4*)dst)[0] = z; ((uint4*)dst)[1] = z;
        ((uint4*)dst)[2] = z; ((uint4*)dst)[3] = z;
        return;
    }
    const int blk = sb_in_row >> 2;
    const float bsc = (w_r[gn] * (1.0f / 255.0f)) * (float)w_s[(size_t)gn * (size_t)blocks + (size_t)blk];
    const uint32_t* p32 = (const uint32_t*)(w_p + (size_t)gn * (size_t)blocks * BLK_PACK);
    uint32_t pk[16];
    if constexpr (BITS == 2) {
        uint32_t st = (sb_in_row > 0) ? (p32[sb_in_row - 1] >> 20) : 0u;
        const uint32_t w32 = p32[sb_in_row];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            st = ((st >> 2) | (((w32 >> (2 * j)) & 3u) << 10)) & 0xFFFu;
            float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
            pk[j] = fq15_f32x2_to_bf16x2_rn(w2.x * bsc, w2.y * bsc);
        }
    } else {
        uint32_t st = (sb_in_row > 0) ? (p32[2 * sb_in_row - 1] >> 20) : 0u;
        const uint32_t w0 = p32[2 * sb_in_row];
        const uint32_t w1 = p32[2 * sb_in_row + 1];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            st = ((st >> 4) | (((w0 >> (4 * j)) & 15u) << 8)) & 0xFFFu;
            float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
            pk[j] = fq15_f32x2_to_bf16x2_rn(w2.x * bsc, w2.y * bsc);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            st = ((st >> 4) | (((w1 >> (4 * j)) & 15u) << 8)) & 0xFFFu;
            float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st]);
            pk[8 + j] = fq15_f32x2_to_bf16x2_rn(w2.x * bsc, w2.y * bsc);
        }
    }
    ((uint4*)dst)[0] = make_uint4(pk[0],  pk[1],  pk[2],  pk[3]);
    ((uint4*)dst)[1] = make_uint4(pk[4],  pk[5],  pk[6],  pk[7]);
    ((uint4*)dst)[2] = make_uint4(pk[8],  pk[9],  pk[10], pk[11]);
    ((uint4*)dst)[3] = make_uint4(pk[12], pk[13], pk[14], pk[15]);
}

template<int BITS>
__device__ __forceinline__ void fq15_qtip_wf_gate_up_v2_impl(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int t, int top_k, int hidden, int inter, float swiglu_limit, int staged_mode)
{
    constexpr size_t BLK_PACK = (BITS == 2) ? 16u : 32u;
    const int pick = blockIdx.y;
    const int tok = pick / top_k;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_wf_t[];
    uint32_t* s_lut = (uint32_t*)smem_wf_t;
    uint32_t* s_x2  = (uint32_t*)(smem_wf_t + 16384);
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    const float2* x_f2 = (const float2*)(x_rot + (size_t)tok * (size_t)hidden);
    for (int i = tid; i < (hidden >> 1); i += 256) {
        float2 v = x_f2[i];
        s_x2[i] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;
    if (row >= inter) return;

    const int ptr_idx = staged_mode ? pick : route_idx[pick];
    const float rw = route_w[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * BLK_PACK;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + (size_t)inter * 4u;

    const uint8_t* w1_p = base + (size_t)row * (size_t)blocks * BLK_PACK;
    const uint8_t* w1_s = base + pack_bytes + (size_t)row * (size_t)blocks;
    const float    r1   = ((const float*)(base + pack_bytes + bsc_bytes))[row] * (1.0f / 255.0f);
    const uint8_t* w3_b = base + mat_bytes;
    const uint8_t* w3_p = w3_b + (size_t)row * (size_t)blocks * BLK_PACK;
    const uint8_t* w3_s = w3_b + pack_bytes + (size_t)row * (size_t)blocks;
    const float    r3   = ((const float*)(w3_b + pack_bytes + bsc_bytes))[row] * (1.0f / 255.0f);

    float g_val = fq15_qtip_wf_dot_sub32<BITS>(s_lut, w1_p, w1_s, r1, s_x2, hidden >> 5, hlane);
    float u_val = fq15_qtip_wf_dot_sub32<BITS>(s_lut, w3_p, w3_s, r3, s_x2, hidden >> 5, hlane);

    if (hlane == 0) {
        float g = fminf(g_val, swiglu_limit);
        float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
        float v = ((g / (1.0f + expf(-g))) * u) * rw;
        h_out[(size_t)pick * (size_t)inter + (size_t)row] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
    }
}

template<int BITS>
__device__ __forceinline__ void fq15_qtip_wf_down_combine_v2_impl(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ h_rot,
    uint16_t*       __restrict__ out_bf16,
    int t, int top_k, int hidden, int inter, int staged_mode)
{
    constexpr size_t BLK_PACK = (BITS == 2) ? 16u : 32u;
    constexpr size_t BLK_TOT  = BLK_PACK + 1u;
    const int tok = blockIdx.y;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_wf_t[];
    uint32_t* s_lut = (uint32_t*)smem_wf_t;
    uint32_t* s_h2  = (uint32_t*)(smem_wf_t + 16384);
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;
    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * BLK_TOT + 4u);
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * BLK_PACK;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;

    float total = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int pick = tok * top_k + s;
        const float2* h_f2 = (const float2*)(h_rot + (size_t)pick * (size_t)inter);
        for (int i = tid; i < (inter >> 1); i += 256) {
            float2 v = h_f2[i];
            s_h2[i] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < hidden) {
            const int ptr_idx = staged_mode ? pick : route_idx[pick];
            const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
            const uint8_t* w2_p = base + 2u * w13_mat + (size_t)row * (size_t)i_blocks * BLK_PACK;
            const uint8_t* w2_s = base + 2u * w13_mat + w2_pack_bytes + (size_t)row * (size_t)i_blocks;
            const float    r2   = ((const float*)(base + 2u * w13_mat + w2_pack_bytes + w2_bsc_bytes))[row] * (1.0f / 255.0f);
            float d = fq15_qtip_wf_dot_sub16<BITS>(s_lut, w2_p, w2_s, r2, s_h2, inter >> 4, hlane);
            if (hlane == 0) total += fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d));
        }
        __syncthreads();
    }
    if (row < hidden && hlane == 0) {
        out_bf16[(size_t)tok * (size_t)hidden + (size_t)row] = fq15_f32_to_bf16_rn(total);
    }
}

template<int BITS>
__device__ __forceinline__ void fq15_qtip_wf_tc16_gate_up_impl(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    constexpr size_t BLK_PACK = (BITS == 2) ? 16u : 32u;
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_wf_t[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_wf_t;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A = (uint16_t*)(smem_wf_t + 16384);
    uint16_t* s_B = s_A + 16 * 136;

    __shared__ int32_t s_picks[16], s_toks[16];
    __shared__ float   s_rw[16];
    if (tid < 16) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p; s_toks[tid] = p / top_k; s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1; s_toks[tid] = -1; s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * BLK_PACK;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + (size_t)inter * 4u;
    const uint8_t* w1_p = base, *w1_s = w1_p + pack_bytes;
    const float*   w1_r = (const float*)(w1_s + bsc_bytes);
    const uint8_t* w3_p = base + mat_bytes, *w3_s = w3_p + pack_bytes;
    const float*   w3_r = (const float*)(w3_s + bsc_bytes);

    const int n_base = blockIdx.x * 64;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int bn_off = warp << 3;
    const int r_loc = tid >> 2;
    const int sub   = tid & 3;

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = 0; blk < blocks; ++blk) {
        const int a_row = tid >> 4;
        const int a_col = (tid & 15) << 3;
        const int tok = s_toks[a_row];
        uint4* a_dst = (uint4*)(s_A + a_row * 136 + a_col);
        if (tok >= 0) {
            const float4* src4 = (const float4*)(x_rot + (size_t)tok * (size_t)hidden + (size_t)(blk << 7) + (size_t)a_col);
            float4 v0 = src4[0], v1 = src4[1];
            *a_dst = make_uint4(
                fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
        } else {
            *a_dst = make_uint4(0u, 0u, 0u, 0u);
        }

        fq15_qtip_wf_decode_sub32_to_bf16<BITS>(s_lut, w1_p, w1_s, w1_r, s_B + r_loc * 136 + (sub << 5), n_base + r_loc, inter, (blk << 2) + sub, blocks);
        __syncthreads();
        fq15_mma_k128_tile(s_A, s_B, bn_off, group_id, tid_in_group, ag);
        __syncthreads();

        fq15_qtip_wf_decode_sub32_to_bf16<BITS>(s_lut, w3_p, w3_s, w3_r, s_B + r_loc * 136 + (sub << 5), n_base + r_loc, inter, (blk << 2) + sub, blocks);
        __syncthreads();
        fq15_mma_k128_tile(s_A, s_B, bn_off, group_id, tid_in_group, au);
        __syncthreads();
    }

    const int r0 = group_id, r1 = group_id + 8;
    const int c0 = n_base + bn_off + (tid_in_group << 1);
    auto emit = [&](int r, int c, float g_val, float u_val) {
        if (r < m_cnt && c < inter) {
            float g = fminf(g_val, swiglu_limit);
            float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
            float v = ((g / (1.0f + expf(-g))) * u) * s_rw[r];
            h_out[(size_t)s_picks[r] * (size_t)inter + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    emit(r0, c0, ag[0], au[0]); emit(r0, c0 + 1, ag[1], au[1]);
    emit(r1, c0, ag[2], au[2]); emit(r1, c0 + 1, ag[3], au[3]);
}

template<int BITS>
__device__ __forceinline__ void fq15_qtip_wf_tc16_down_impl(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden, int inter)
{
    constexpr size_t BLK_PACK = (BITS == 2) ? 16u : 32u;
    constexpr size_t BLK_TOT  = BLK_PACK + 1u;
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_wf_t[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_wf_t;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A = (uint16_t*)(smem_wf_t + 16384);
    uint16_t* s_B = s_A + 16 * 136;

    __shared__ int32_t s_picks[16];
    if (tid < 16) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * BLK_TOT + 4u);
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * BLK_PACK;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;
    const uint8_t* w2_p = base + 2u * w13_mat;
    const uint8_t* w2_s = w2_p + w2_pack_bytes;
    const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

    const int n_base = blockIdx.x * 64;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int bn_off = warp << 3;
    const int r_loc = tid >> 2;
    const int sub   = tid & 3;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = 0; blk < i_blocks; ++blk) {
        const int a_row = tid >> 4;
        const int a_col = (tid & 15) << 3;
        const int pick = s_picks[a_row];
        uint4* a_dst = (uint4*)(s_A + a_row * 136 + a_col);
        if (pick >= 0) {
            const float4* src4 = (const float4*)(h_rot + (size_t)pick * (size_t)inter + (size_t)(blk << 7) + (size_t)a_col);
            float4 v0 = src4[0], v1 = src4[1];
            *a_dst = make_uint4(
                fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
        } else {
            *a_dst = make_uint4(0u, 0u, 0u, 0u);
        }

        fq15_qtip_wf_decode_sub32_to_bf16<BITS>(s_lut, w2_p, w2_s, w2_r, s_B + r_loc * 136 + (sub << 5), n_base + r_loc, hidden, (blk << 2) + sub, i_blocks);
        __syncthreads();
        fq15_mma_k128_tile(s_A, s_B, bn_off, group_id, tid_in_group, acc);
        __syncthreads();
    }

    const int r0 = group_id, r1 = group_id + 8;
    const int c0 = n_base + bn_off + (tid_in_group << 1);
    auto emit = [&](int r, int c, float v) {
        if (r < m_cnt && c < hidden) {
            down_picks[(size_t)s_picks[r] * (size_t)hidden + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    emit(r0, c0, acc[0]); emit(r0, c0 + 1, acc[1]);
    emit(r1, c0, acc[2]); emit(r1, c0 + 1, acc[3]);
}

template<int BITS>
__device__ __forceinline__ void fq15_qtip_wf_tc64_gate_up_impl(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    constexpr size_t BLK_PACK = (BITS == 2) ? 16u : 32u;
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_wf_t[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_wf_t;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A  = (uint16_t*)(smem_wf_t + 16384);
    uint16_t* s_B0 = s_A  + 64 * 72;
    uint16_t* s_B1 = s_B0 + 64 * 72;

    __shared__ int32_t s_picks[64], s_toks[64];
    __shared__ float   s_rw[64];
    if (tid < 64) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p; s_toks[tid] = p / top_k; s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1; s_toks[tid] = -1; s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int blocks = hidden >> 7;
    const int n_k64 = hidden >> 6;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * BLK_PACK;
    const size_t bsc_bytes  = (size_t)inter * (size_t)blocks;
    const size_t mat_bytes  = pack_bytes + bsc_bytes + (size_t)inter * 4u;
    const uint8_t* w1_p = base, *w1_s = w1_p + pack_bytes;
    const float*   w1_r = (const float*)(w1_s + bsc_bytes);
    const uint8_t* w3_p = base + mat_bytes, *w3_s = w3_p + pack_bytes;
    const float*   w3_r = (const float*)(w3_s + bsc_bytes);

    const int n_base = blockIdx.x * 64;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int m_warp_base = (warp >> 2) * 32;
    const int n_warp_base = (warp & 3) << 4;
    const int t128 = tid & 127;
    const int r_loc = t128 >> 1;
    const int sub   = t128 & 1;

    float ag[2][2][4] = {};
    float au[2][2][4] = {};

    for (int k64 = 0; k64 < n_k64; ++k64) {
        #pragma unroll
        for (int r_step = 0; r_step < 64; r_step += 32) {
            const int a_row = r_step + (tid >> 3);
            const int a_col = (tid & 7) << 3;
            const int tok = s_toks[a_row];
            uint4* a_dst = (uint4*)(s_A + a_row * 72 + a_col);
            if (tok >= 0) {
                const float4* src4a = (const float4*)(x_rot + (size_t)tok * (size_t)hidden + (size_t)(k64 << 6) + (size_t)a_col);
                float4 v0 = src4a[0], v1 = src4a[1];
                *a_dst = make_uint4(
                    fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                    fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
            } else {
                *a_dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 128) {
            fq15_qtip_wf_decode_sub32_to_bf16<BITS>(s_lut, w1_p, w1_s, w1_r, s_B0 + r_loc * 72 + (sub << 5), n_base + r_loc, inter, (k64 << 1) + sub, blocks);
        } else {
            fq15_qtip_wf_decode_sub32_to_bf16<BITS>(s_lut, w3_p, w3_s, w3_r, s_B1 + r_loc * 72 + (sub << 5), n_base + r_loc, inter, (k64 << 1) + sub, blocks);
        }
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B0, n_warp_base + ni * 8, group_id, tid_in_group, ag[mi][ni]);
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B1, n_warp_base + ni * 8, group_id, tid_in_group, au[mi][ni]);
            }
        __syncthreads();
    }

    auto emit = [&](int r, int c, float g_val, float u_val) {
        if (r < m_cnt && c < inter) {
            float g = fminf(g_val, swiglu_limit);
            float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
            float v = ((g / (1.0f + expf(-g))) * u) * s_rw[r];
            h_out[(size_t)s_picks[r] * (size_t)inter + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_warp_base + mi * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n_base + n_warp_base + ni * 8 + (tid_in_group << 1);
            emit(r0, c0, ag[mi][ni][0], au[mi][ni][0]); emit(r0, c0 + 1, ag[mi][ni][1], au[mi][ni][1]);
            emit(r1, c0, ag[mi][ni][2], au[mi][ni][2]); emit(r1, c0 + 1, ag[mi][ni][3], au[mi][ni][3]);
        }
    }
}

template<int BITS>
__device__ __forceinline__ void fq15_qtip_wf_tc64_down_impl(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden, int inter)
{
    constexpr size_t BLK_PACK = (BITS == 2) ? 16u : 32u;
    constexpr size_t BLK_TOT  = BLK_PACK + 1u;
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_wf_t[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_wf_t;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A  = (uint16_t*)(smem_wf_t + 16384);
    uint16_t* s_B0 = s_A  + 64 * 72;
    uint16_t* s_B1 = s_B0 + 64 * 72;

    __shared__ int32_t s_picks[64];
    if (tid < 64) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const int h_blocks = hidden >> 7;
    const int i_blocks = inter >> 7;
    const int n_k64 = inter >> 6;
    const size_t w13_mat = (size_t)inter * ((size_t)h_blocks * BLK_TOT + 4u);
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * BLK_PACK;
    const size_t w2_bsc_bytes  = (size_t)hidden * (size_t)i_blocks;
    const uint8_t* w2_p = base + 2u * w13_mat;
    const uint8_t* w2_s = w2_p + w2_pack_bytes;
    const float*   w2_r = (const float*)(w2_s + w2_bsc_bytes);

    const int n_base = blockIdx.x * 128;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int m_warp_base = (warp >> 2) * 32;
    const int n_warp_base = (warp & 3) << 4;
    const int t128 = tid & 127;
    const int r_loc = t128 >> 1;
    const int sub   = t128 & 1;

    float acc0[2][2][4] = {};
    float acc1[2][2][4] = {};

    for (int k64 = 0; k64 < n_k64; ++k64) {
        #pragma unroll
        for (int r_step = 0; r_step < 64; r_step += 32) {
            const int a_row = r_step + (tid >> 3);
            const int a_col = (tid & 7) << 3;
            const int pick = s_picks[a_row];
            uint4* a_dst = (uint4*)(s_A + a_row * 72 + a_col);
            if (pick >= 0) {
                const float4* src4a = (const float4*)(h_rot + (size_t)pick * (size_t)inter + (size_t)(k64 << 6) + (size_t)a_col);
                float4 v0 = src4a[0], v1 = src4a[1];
                *a_dst = make_uint4(
                    fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                    fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
            } else {
                *a_dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 128) {
            fq15_qtip_wf_decode_sub32_to_bf16<BITS>(s_lut, w2_p, w2_s, w2_r, s_B0 + r_loc * 72 + (sub << 5), n_base + r_loc,      hidden, (k64 << 1) + sub, i_blocks);
        } else {
            fq15_qtip_wf_decode_sub32_to_bf16<BITS>(s_lut, w2_p, w2_s, w2_r, s_B1 + r_loc * 72 + (sub << 5), n_base + 64 + r_loc, hidden, (k64 << 1) + sub, i_blocks);
        }
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B0, n_warp_base + ni * 8, group_id, tid_in_group, acc0[mi][ni]);
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B1, n_warp_base + ni * 8, group_id, tid_in_group, acc1[mi][ni]);
            }
        __syncthreads();
    }

    auto emit = [&](int r, int c, float v) {
        if (r < m_cnt && c < hidden) {
            down_picks[(size_t)s_picks[r] * (size_t)hidden + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_warp_base + mi * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n_base + n_warp_base + ni * 8 + (tid_in_group << 1);
            emit(r0, c0,      acc0[mi][ni][0]); emit(r0, c0 + 1,  acc0[mi][ni][1]);
            emit(r1, c0,      acc0[mi][ni][2]); emit(r1, c0 + 1,  acc0[mi][ni][3]);
            emit(r0, c0 + 64, acc1[mi][ni][0]); emit(r0, c0 + 65, acc1[mi][ni][1]);
            emit(r1, c0 + 64, acc1[mi][ni][2]); emit(r1, c0 + 65, acc1[mi][ni][3]);
        }
    }
}

extern "C" __global__ void fq15_qtip_b2_gate_up_v2_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ route_idx, const float* __restrict__ route_w,
    const float* __restrict__ x_rot, float* __restrict__ h_out,
    int t, int top_k, int hidden, int inter, float swiglu_limit, int staged_mode)
{ fq15_qtip_wf_gate_up_v2_impl<2>(lut4096, expert_ptrs, route_idx, route_w, x_rot, h_out, t, top_k, hidden, inter, swiglu_limit, staged_mode); }

extern "C" __global__ void fq15_qtip_b2_down_combine_v2_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ route_idx, const float* __restrict__ h_rot,
    uint16_t* __restrict__ out_bf16, int t, int top_k, int hidden, int inter, int staged_mode)
{ fq15_qtip_wf_down_combine_v2_impl<2>(lut4096, expert_ptrs, route_idx, h_rot, out_bf16, t, top_k, hidden, inter, staged_mode); }

extern "C" __global__ void fq15_qtip_b2_tc16_gate_up_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ sorted_picks, const int32_t* __restrict__ tile_meta,
    const float* __restrict__ route_w, const float* __restrict__ x_rot, float* __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{ fq15_qtip_wf_tc16_gate_up_impl<2>(lut4096, expert_ptrs, sorted_picks, tile_meta, route_w, x_rot, h_out, top_k, hidden, inter, swiglu_limit); }

extern "C" __global__ void fq15_qtip_b2_tc16_down_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ sorted_picks, const int32_t* __restrict__ tile_meta,
    const float* __restrict__ h_rot, float* __restrict__ down_picks, int hidden, int inter)
{ fq15_qtip_wf_tc16_down_impl<2>(lut4096, expert_ptrs, sorted_picks, tile_meta, h_rot, down_picks, hidden, inter); }

extern "C" __global__ void fq15_qtip_b2_tc64_gate_up_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ sorted_picks, const int32_t* __restrict__ tile_meta,
    const float* __restrict__ route_w, const float* __restrict__ x_rot, float* __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{ fq15_qtip_wf_tc64_gate_up_impl<2>(lut4096, expert_ptrs, sorted_picks, tile_meta, route_w, x_rot, h_out, top_k, hidden, inter, swiglu_limit); }

extern "C" __global__ void fq15_qtip_b2_tc64_down_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ sorted_picks, const int32_t* __restrict__ tile_meta,
    const float* __restrict__ h_rot, float* __restrict__ down_picks, int hidden, int inter)
{ fq15_qtip_wf_tc64_down_impl<2>(lut4096, expert_ptrs, sorted_picks, tile_meta, h_rot, down_picks, hidden, inter); }

extern "C" __global__ void fq15_qtip_b4_gate_up_v2_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ route_idx, const float* __restrict__ route_w,
    const float* __restrict__ x_rot, float* __restrict__ h_out,
    int t, int top_k, int hidden, int inter, float swiglu_limit, int staged_mode)
{ fq15_qtip_wf_gate_up_v2_impl<4>(lut4096, expert_ptrs, route_idx, route_w, x_rot, h_out, t, top_k, hidden, inter, swiglu_limit, staged_mode); }

extern "C" __global__ void fq15_qtip_b4_down_combine_v2_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ route_idx, const float* __restrict__ h_rot,
    uint16_t* __restrict__ out_bf16, int t, int top_k, int hidden, int inter, int staged_mode)
{ fq15_qtip_wf_down_combine_v2_impl<4>(lut4096, expert_ptrs, route_idx, h_rot, out_bf16, t, top_k, hidden, inter, staged_mode); }

extern "C" __global__ void fq15_qtip_b4_tc16_gate_up_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ sorted_picks, const int32_t* __restrict__ tile_meta,
    const float* __restrict__ route_w, const float* __restrict__ x_rot, float* __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{ fq15_qtip_wf_tc16_gate_up_impl<4>(lut4096, expert_ptrs, sorted_picks, tile_meta, route_w, x_rot, h_out, top_k, hidden, inter, swiglu_limit); }

extern "C" __global__ void fq15_qtip_b4_tc16_down_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ sorted_picks, const int32_t* __restrict__ tile_meta,
    const float* __restrict__ h_rot, float* __restrict__ down_picks, int hidden, int inter)
{ fq15_qtip_wf_tc16_down_impl<4>(lut4096, expert_ptrs, sorted_picks, tile_meta, h_rot, down_picks, hidden, inter); }

extern "C" __global__ void fq15_qtip_b4_tc64_gate_up_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ sorted_picks, const int32_t* __restrict__ tile_meta,
    const float* __restrict__ route_w, const float* __restrict__ x_rot, float* __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{ fq15_qtip_wf_tc64_gate_up_impl<4>(lut4096, expert_ptrs, sorted_picks, tile_meta, route_w, x_rot, h_out, top_k, hidden, inter, swiglu_limit); }

extern "C" __global__ void fq15_qtip_b4_tc64_down_sm121(
    const uint32_t* __restrict__ lut4096, const uint64_t* __restrict__ expert_ptrs,
    const int32_t* __restrict__ sorted_picks, const int32_t* __restrict__ tile_meta,
    const float* __restrict__ h_rot, float* __restrict__ down_picks, int hidden, int inter)
{ fq15_qtip_wf_tc64_down_impl<4>(lut4096, expert_ptrs, sorted_picks, tile_meta, h_rot, down_picks, hidden, inter); }

// ===========================================================================
// Breakthrough #3c: Per-Row FP8_E4M3 Embedding Table (`ATLAS_DSV41_FP8_EMBED=1`)
// Compresses 1.26 GiB BF16 embed.weight -> 631 MiB FP8 (-631 MiB UMA, 0.000 ms).
// Reuses `dsv41_quant_bf16_to_fp8_row_sm121` at load time!
// Grid: (ceil(HIDDEN/256), t, 1), Block: (256, 1, 1).
// ===========================================================================
extern "C" __global__ void dsv41_embed_fp8_gather_sm121(
    const uint32_t* __restrict__ ids,
    const uint8_t*  __restrict__ w_fp8,
    const float*    __restrict__ w_rscale,
    uint16_t*       __restrict__ out_bf16,
    int t,
    int hidden)
{
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= t || col >= hidden) return;
    const uint32_t id = ids[tok];
    const float sc = w_rscale[id];
    const float v = dsv41_fp8_e4m3_to_f32(w_fp8[(size_t)id * (size_t)hidden + (size_t)col]) * sc;
    out_bf16[(size_t)tok * (size_t)hidden + (size_t)col] = fq15_f32_to_bf16_rn(v);
}

// ===========================================================================
// Breakthrough #7: QTIP-L12-APEX (`dsv41-qtip-apex-k384`)
//
// Unified per-expert variable-rate (B in {2, 3, 4, 5, 6, 7} bits/pair)
// ROW-ONLY (zero block-scale) trellis MoE engine + V2-Verify (M=2..16)
// + Fused Sign+FWHT1024 / Sign+FWHT256 + GPU Gram/Hessian transpose helpers.
//
// Matrix byte layout (ROW-ONLY, 16-byte aligned for HIDDEN=5120, INTER=2304):
//   [pack: N * (K/128) * (8 * B) bytes | rscale_f32: N * 4 bytes]
// Expert metadata (`const uint2* expert_meta`):
//   meta.x = b_gu | (b_dn << 8) | (flags << 16)
//   meta.y = w2_off (exact byte offset of w2 from expert base = 2 * mat_gu(b_gu))
// ===========================================================================

// ---------------------------------------------------------------------------
// 7A. Fused Sign + Normalized 1024-point FWHT (BF16 -> F32)
//     Computes H1024 @ (x * suh) where H1024 = H_2^{\otimes 10} / 32,
//     suh[j] = (bit j == 1) ? -1.0f : +1.0f (all +1 if suh_bits == nullptr).
//     Grid: (hidden / 1024, t, 1), Block: (256, 1, 1), SMEM: 4 KB static.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void fq15_fwht1024_bf16_to_f32_sm121(
    const uint16_t* __restrict__ in_bf16,
    float*          __restrict__ out_f32,
    const uint32_t* __restrict__ suh_bits,
    int t,
    int hidden)
{
    const int blk = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int col_base = blk << 10;
    if (tok >= t || col_base >= hidden) return;

    __shared__ float s[1024];
    const size_t row_base = (size_t)tok * (size_t)hidden + (size_t)col_base;
    const int idx0 = tid << 2;

    float v0 = fq15_bf16_to_f32(in_bf16[row_base + (size_t)idx0 + 0u]);
    float v1 = fq15_bf16_to_f32(in_bf16[row_base + (size_t)idx0 + 1u]);
    float v2 = fq15_bf16_to_f32(in_bf16[row_base + (size_t)idx0 + 2u]);
    float v3 = fq15_bf16_to_f32(in_bf16[row_base + (size_t)idx0 + 3u]);

    if (suh_bits != nullptr) {
        const uint32_t word = suh_bits[(col_base + idx0) >> 5];
        const uint32_t sh = (uint32_t)((tid & 7) << 2);
        if ((word >> (sh + 0u)) & 1u) v0 = -v0;
        if ((word >> (sh + 1u)) & 1u) v1 = -v1;
        if ((word >> (sh + 2u)) & 1u) v2 = -v2;
        if ((word >> (sh + 3u)) & 1u) v3 = -v3;
    }

    // Stages 0..1 (strides 1, 2) in registers
    float a0 = v0 + v1; float a1 = v0 - v1;
    float a2 = v2 + v3; float a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;

    // Stages 2..6 (strides 4, 8, 16, 32, 64) across 32-lane warp via xor shuffle
    const int lane = tid & 31;
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        const bool upper = (lane & delta) != 0;
        float p0 = __shfl_xor_sync(mask, v0, delta);
        float p1 = __shfl_xor_sync(mask, v1, delta);
        float p2 = __shfl_xor_sync(mask, v2, delta);
        float p3 = __shfl_xor_sync(mask, v3, delta);
        v0 = upper ? (p0 - v0) : (v0 + p0);
        v1 = upper ? (p1 - v1) : (v1 + p1);
        v2 = upper ? (p2 - v2) : (v2 + p2);
        v3 = upper ? (p3 - v3) : (v3 + p3);
    }

    ((float4*)s)[tid] = make_float4(v0, v1, v2, v3);
    __syncthreads();

    // Stage 7 (stride 128): 512 pairs across 256 threads
    {
        const int p0 = tid;
        const int i0a = ((p0 & ~127) << 1) | (p0 & 127);
        float x = s[i0a], y = s[i0a + 128];
        s[i0a] = x + y; s[i0a + 128] = x - y;

        const int p1 = tid + 256;
        const int i0b = ((p1 & ~127) << 1) | (p1 & 127);
        x = s[i0b]; y = s[i0b + 128];
        s[i0b] = x + y; s[i0b + 128] = x - y;
    }
    __syncthreads();

    // Stage 8 (stride 256)
    {
        float x = s[tid], y = s[tid + 256];
        s[tid] = x + y; s[tid + 256] = x - y;

        x = s[tid + 512]; y = s[tid + 768];
        s[tid + 512] = x + y; s[tid + 768] = x - y;
    }
    __syncthreads();

    // Stage 9 (stride 512) + exact 1/32 normalization, coalesced global stores
    const float inv32 = 0.03125f;
    {
        float x = s[tid], y = s[tid + 512];
        out_f32[row_base + (size_t)tid]         = (x + y) * inv32;
        out_f32[row_base + (size_t)(tid + 512)] = (x - y) * inv32;

        x = s[tid + 256]; y = s[tid + 768];
        out_f32[row_base + (size_t)(tid + 256)] = (x + y) * inv32;
        out_f32[row_base + (size_t)(tid + 768)] = (x - y) * inv32;
    }
}

// ---------------------------------------------------------------------------
// 7B. Fused Sign + Normalized 256-point FWHT (F32 in-place)
//     Computes H256 @ (x * svh) where H256 = H_2^{\otimes 8} / 16.
//     Grid: (inter / 256, n_rows, 1), Block: (128, 1, 1), SMEM: 1 KB static.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 8) void fq15_fwht256_f32_batched_sm121(
    float*          __restrict__ buf,
    const uint32_t* __restrict__ svh_bits,
    int n_rows,
    int inter)
{
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int col_base = blk << 8;
    if (row >= n_rows || col_base >= inter) return;

    __shared__ float s[256];
    const size_t row_base = (size_t)row * (size_t)inter + (size_t)col_base;
    const int idx0 = tid << 1;

    float v0 = buf[row_base + (size_t)idx0 + 0u];
    float v1 = buf[row_base + (size_t)idx0 + 1u];

    if (svh_bits != nullptr) {
        const int j0 = col_base + idx0;
        const uint32_t word = svh_bits[j0 >> 5];
        const uint32_t sh = (uint32_t)(j0 & 31);
        if ((word >> sh) & 1u) v0 = -v0;
        if ((word >> (sh + 1u)) & 1u) v1 = -v1;
    }

    // Stage 0 (stride 1) in registers
    {
        float a = v0 + v1;
        float b = v0 - v1;
        v0 = a; v1 = b;
    }

    // Stages 1..5 (strides 2, 4, 8, 16, 32) across 32-lane warp
    const int lane = tid & 31;
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        const bool upper = (lane & delta) != 0;
        float p0 = __shfl_xor_sync(mask, v0, delta);
        float p1 = __shfl_xor_sync(mask, v1, delta);
        v0 = upper ? (p0 - v0) : (v0 + p0);
        v1 = upper ? (p1 - v1) : (v1 + p1);
    }

    ((float2*)s)[tid] = make_float2(v0, v1);
    __syncthreads();

    // Stage 6 (stride 64): 128 pairs across 128 threads
    {
        const int i0 = ((tid & ~63) << 1) | (tid & 63);
        float x = s[i0], y = s[i0 + 64];
        s[i0] = x + y; s[i0 + 64] = x - y;
    }
    __syncthreads();

    // Stage 7 (stride 128) + exact 1/16 normalization, coalesced global stores
    const float inv16 = 0.0625f;
    {
        float x = s[tid], y = s[tid + 128];
        buf[row_base + (size_t)tid]         = (x + y) * inv16;
        buf[row_base + (size_t)(tid + 128)] = (x - y) * inv16;
    }
}

// ---------------------------------------------------------------------------
// 7C. Tiny Tiled Transpose & Row-Energy Helpers (for 40L GPU Hessian collector)
//     Grid: (ceil(cols/16), ceil(rows/16), 1), Block: (16, 16, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void dsv41_transpose_bf16_sm121(
    const uint16_t* __restrict__ src,
    uint16_t*       __restrict__ dst,
    int rows,
    int cols)
{
    __shared__ uint16_t tile[16][17];
    const int c = blockIdx.x * 16 + threadIdx.x;
    const int r = blockIdx.y * 16 + threadIdx.y;
    if (r < rows && c < cols) {
        tile[threadIdx.y][threadIdx.x] = src[(size_t)r * (size_t)cols + (size_t)c];
    }
    __syncthreads();
    const int out_r = blockIdx.x * 16 + threadIdx.y;
    const int out_c = blockIdx.y * 16 + threadIdx.x;
    if (out_r < cols && out_c < rows) {
        dst[(size_t)out_r * (size_t)rows + (size_t)out_c] = tile[threadIdx.x][threadIdx.y];
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void dsv41_transpose_f32_to_bf16_sm121(
    const float* __restrict__ src,
    uint16_t*    __restrict__ dst,
    int rows,
    int cols)
{
    __shared__ uint16_t tile[16][17];
    const int c = blockIdx.x * 16 + threadIdx.x;
    const int r = blockIdx.y * 16 + threadIdx.y;
    if (r < rows && c < cols) {
        tile[threadIdx.y][threadIdx.x] = fq15_f32_to_bf16_rn(src[(size_t)r * (size_t)cols + (size_t)c]);
    }
    __syncthreads();
    const int out_r = blockIdx.x * 16 + threadIdx.y;
    const int out_c = blockIdx.y * 16 + threadIdx.x;
    if (out_r < cols && out_c < rows) {
        dst[(size_t)out_r * (size_t)rows + (size_t)out_c] = tile[threadIdx.x][threadIdx.y];
    }
}

// Per-row L2 norm squared: out_sq[r] = sum_{c=0..cols-1} src[r, c]^2.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dsv41_row_l2_sq_f32_sm121(
    const float* __restrict__ src,
    float*       __restrict__ out_sq,
    int rows,
    int cols)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* rp = src + (size_t)row * (size_t)cols;
    float acc = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        float v = rp[c];
        acc = fmaf(v, v, acc);
    }
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    __shared__ float s_warp[8];
    if ((tid & 31) == 0) s_warp[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        out_sq[row] = tot;
    }
}

// ---------------------------------------------------------------------------
// 7D. Unified QTIP-L12-APEX Stateless Bitstream Loaders (B in {1, 2, 3, 4, 5, 6, 7})
//     sub32 = 32 weights (16 pairs) = 2*B bytes -> 4 groups of 4 pairs (g0..g3)
//     sub16 = 16 weights ( 8 pairs) = 1*B bytes -> 2 groups of 4 pairs (g0..g1)
//     `st_hi` holds the previous 12-bit trellis state in bits [20..32).
//     Each step: st_hi = __funnelshift_r(st_hi, g, B); g >>= B; st12 = st_hi >> 20.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fq15_qtip_apex_load_sub32(
    const uint8_t* __restrict__ p_row,
    int sb,
    int bits,
    uint32_t& st_hi,
    uint32_t& g0,
    uint32_t& g1,
    uint32_t& g2,
    uint32_t& g3)
{
    switch (bits) {
        case 1: {
            const uint16_t* p16 = (const uint16_t*)p_row;
            st_hi = (sb > 0) ? ((uint32_t)p16[sb - 1] << 16) : 0u;
            const uint32_t h0 = (uint32_t)p16[sb];
            g0 = h0;
            g1 = h0 >> 4;
            g2 = h0 >> 8;
            g3 = h0 >> 12;
            break;
        }
        case 2: {
            const uint32_t* p32 = (const uint32_t*)p_row;
            st_hi = (sb > 0) ? p32[sb - 1] : 0u;
            const uint32_t w0 = p32[sb];
            g0 = w0;
            g1 = w0 >> 8;
            g2 = w0 >> 16;
            g3 = w0 >> 24;
            break;
        }
        case 3: {
            const uint8_t* bp = p_row + (size_t)sb * 6u;
            st_hi = (sb > 0) ? ((uint32_t)(*(const uint16_t*)(bp - 2)) << 16) : 0u;
            const uint32_t h0 = (uint32_t)(*(const uint16_t*)(bp + 0));
            const uint32_t h1 = (uint32_t)(*(const uint16_t*)(bp + 2));
            const uint32_t h2 = (uint32_t)(*(const uint16_t*)(bp + 4));
            g0 = h0;
            g1 = (h0 >> 12) | (h1 << 4);
            g2 = (h1 >> 8) | (h2 << 8);
            g3 = h2 >> 4;
            break;
        }
        case 4: {
            const uint32_t* p32 = (const uint32_t*)p_row;
            st_hi = (sb > 0) ? p32[2 * sb - 1] : 0u;
            const uint32_t w0 = p32[2 * sb + 0];
            const uint32_t w1 = p32[2 * sb + 1];
            g0 = w0;
            g1 = w0 >> 16;
            g2 = w1;
            g3 = w1 >> 16;
            break;
        }
        case 5: {
            const uint8_t* bp = p_row + (size_t)sb * 10u;
            st_hi = (sb > 0) ? ((uint32_t)(*(const uint16_t*)(bp - 2)) << 16) : 0u;
            const uint32_t h0 = (uint32_t)(*(const uint16_t*)(bp + 0));
            const uint32_t h1 = (uint32_t)(*(const uint16_t*)(bp + 2));
            const uint32_t h2 = (uint32_t)(*(const uint16_t*)(bp + 4));
            const uint32_t h3 = (uint32_t)(*(const uint16_t*)(bp + 6));
            const uint32_t h4 = (uint32_t)(*(const uint16_t*)(bp + 8));
            g0 = h0 | (h1 << 16);
            g1 = (h1 >> 4) | (h2 << 12);
            g2 = (h2 >> 8) | (h3 << 8);
            g3 = (h3 >> 12) | (h4 << 4);
            break;
        }
        case 6: {
            const uint32_t* p32 = (const uint32_t*)p_row;
            st_hi = (sb > 0) ? p32[3 * sb - 1] : 0u;
            const uint32_t w0 = p32[3 * sb + 0];
            const uint32_t w1 = p32[3 * sb + 1];
            const uint32_t w2 = p32[3 * sb + 2];
            g0 = w0;
            g1 = (w0 >> 24) | (w1 << 8);
            g2 = (w1 >> 16) | (w2 << 16);
            g3 = w2 >> 8;
            break;
        }
        default: { // bits == 7
            const uint8_t* bp = p_row + (size_t)sb * 14u;
            st_hi = (sb > 0) ? ((uint32_t)(*(const uint16_t*)(bp - 2)) << 16) : 0u;
            const uint32_t h0 = (uint32_t)(*(const uint16_t*)(bp + 0));
            const uint32_t h1 = (uint32_t)(*(const uint16_t*)(bp + 2));
            const uint32_t h2 = (uint32_t)(*(const uint16_t*)(bp + 4));
            const uint32_t h3 = (uint32_t)(*(const uint16_t*)(bp + 6));
            const uint32_t h4 = (uint32_t)(*(const uint16_t*)(bp + 8));
            const uint32_t h5 = (uint32_t)(*(const uint16_t*)(bp + 10));
            const uint32_t h6 = (uint32_t)(*(const uint16_t*)(bp + 12));
            g0 = h0 | (h1 << 16);
            g1 = (h1 >> 12) | (h2 << 4) | (h3 << 20);
            g2 = (h3 >> 8) | (h4 << 8) | (h5 << 24);
            g3 = (h5 >> 4) | (h6 << 12);
            break;
        }
    }
}

__device__ __forceinline__ void fq15_qtip_apex_load_sub16(
    const uint8_t* __restrict__ p_row,
    int sb,
    int bits,
    uint32_t& st_hi,
    uint32_t& g0,
    uint32_t& g1)
{
    switch (bits) {
        case 1: {
            const uint8_t* bp = p_row + (size_t)sb;
            if (sb == 0) {
                st_hi = 0u;
            } else if (sb == 1) {
                st_hi = (uint32_t)bp[-1] << 24;
            } else {
                st_hi = ((uint32_t)bp[-2] << 16) | ((uint32_t)bp[-1] << 24);
            }
            const uint32_t b8 = (uint32_t)bp[0];
            g0 = b8;
            g1 = b8 >> 4;
            break;
        }
        case 2: {
            const uint16_t* p16 = (const uint16_t*)p_row;
            st_hi = (sb > 0) ? ((uint32_t)p16[sb - 1] << 16) : 0u;
            const uint32_t h0 = (uint32_t)p16[sb];
            g0 = h0;
            g1 = h0 >> 8;
            break;
        }
        case 3: {
            const uint8_t* bp = p_row + (size_t)sb * 3u;
            st_hi = (sb > 0) ? (((uint32_t)bp[-2] << 16) | ((uint32_t)bp[-1] << 24)) : 0u;
            const uint32_t b24 = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8) | ((uint32_t)bp[2] << 16);
            g0 = b24;
            g1 = b24 >> 12;
            break;
        }
        case 4: {
            const uint32_t* p32 = (const uint32_t*)p_row;
            st_hi = (sb > 0) ? p32[sb - 1] : 0u;
            const uint32_t w0 = p32[sb];
            g0 = w0;
            g1 = w0 >> 16;
            break;
        }
        case 5: {
            const uint8_t* bp = p_row + (size_t)sb * 5u;
            st_hi = (sb > 0) ? (((uint32_t)bp[-2] << 16) | ((uint32_t)bp[-1] << 24)) : 0u;
            const uint32_t lo = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8) | ((uint32_t)bp[2] << 16);
            const uint32_t hi = (uint32_t)bp[3] | ((uint32_t)bp[4] << 8);
            g0 = lo;
            g1 = (lo >> 20) | (hi << 4);
            break;
        }
        case 6: {
            const uint16_t* p16 = (const uint16_t*)p_row;
            st_hi = (sb > 0) ? ((uint32_t)p16[3 * sb - 1] << 16) : 0u;
            const uint32_t h0 = (uint32_t)p16[3 * sb + 0];
            const uint32_t h1 = (uint32_t)p16[3 * sb + 1];
            const uint32_t h2 = (uint32_t)p16[3 * sb + 2];
            g0 = h0 | (h1 << 16);
            g1 = (h1 >> 8) | (h2 << 8);
            break;
        }
        default: { // bits == 7
            const uint8_t* bp = p_row + (size_t)sb * 7u;
            st_hi = (sb > 0) ? (((uint32_t)bp[-2] << 16) | ((uint32_t)bp[-1] << 24)) : 0u;
            const uint32_t lo = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8)
                              | ((uint32_t)bp[2] << 16) | ((uint32_t)bp[3] << 24);
            const uint32_t hi = (uint32_t)bp[4] | ((uint32_t)bp[5] << 8) | ((uint32_t)bp[6] << 16);
            g0 = lo;
            g1 = (lo >> 28) | (hi << 4);
            break;
        }
    }
}

__device__ __forceinline__ float fq15_qtip_apex_dot_sub32(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ p_row,
    float row_sc,
    const uint32_t* __restrict__ s_x2,
    int n_sub32,
    int hlane,
    int bits)
{
    float acc = 0.0f;
    for (int sb = hlane; sb < n_sub32; sb += 16) {
        const uint32_t* xp = s_x2 + (sb << 4);
        uint32_t st_hi, g0, g1, g2, g3;
        fq15_qtip_apex_load_sub32(p_row, sb, bits, st_hi, g0, g1, g2, g3);
        const uint32_t gs[4] = {g0, g1, g2, g3};
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t gv = gs[grp];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st_hi = __funnelshift_r(st_hi, gv, (unsigned int)bits);
                gv >>= bits;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st_hi >> 20]);
                uint32_t x2 = xp[(grp << 2) + j];
                acc = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                      fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), acc));
            }
        }
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    return acc * row_sc;
}

__device__ __forceinline__ float fq15_qtip_apex_dot_sub16(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ p_row,
    float row_sc,
    const uint32_t* __restrict__ s_x2,
    int n_sub16,
    int hlane,
    int bits)
{
    float acc = 0.0f;
    for (int sb = hlane; sb < n_sub16; sb += 16) {
        const uint32_t* xp = s_x2 + (sb << 3);
        uint32_t st_hi, g0, g1;
        fq15_qtip_apex_load_sub16(p_row, sb, bits, st_hi, g0, g1);
        const uint32_t gs[2] = {g0, g1};
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint32_t gv = gs[grp];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st_hi = __funnelshift_r(st_hi, gv, (unsigned int)bits);
                gv >>= bits;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st_hi >> 20]);
                uint32_t x2 = xp[(grp << 2) + j];
                acc = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                      fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), acc));
            }
        }
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    return acc * row_sc;
}

// Decode 1 sub16 (8 pairs) into 8 half2 (`uint32_t`) registers for V2-Verify weight reuse.
__device__ __forceinline__ void fq15_qtip_apex_decode_sub16_h2(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ p_row,
    int sb,
    int bits,
    uint32_t (&wp)[8])
{
    uint32_t st_hi, g0, g1;
    fq15_qtip_apex_load_sub16(p_row, sb, bits, st_hi, g0, g1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        st_hi = __funnelshift_r(st_hi, g0, (unsigned int)bits);
        g0 >>= bits;
        wp[j] = s_lut[st_hi >> 20];
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        st_hi = __funnelshift_r(st_hi, g1, (unsigned int)bits);
        g1 >>= bits;
        wp[4 + j] = s_lut[st_hi >> 20];
    }
}

__device__ __forceinline__ float fq15_qtip_apex_acc8_h2_str16(
    const uint32_t (&wp)[8],
    const uint32_t* __restrict__ xp_col,
    float acc)
{
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 w2 = fq15_u32_f16x2_to_f32x2(wp[j]);
        uint32_t x2 = xp_col[j << 4];
        acc = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
              fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), acc));
    }
    return acc;
}

// Streaming sub32 decoder to BF16 SMEM (4 x uint4 stores, 0 register array -> 0 stack spills).
__device__ __forceinline__ void fq15_qtip_apex_decode_sub32_to_bf16(
    const uint32_t* __restrict__ s_lut,
    const uint8_t*  __restrict__ w_p,
    const float*    __restrict__ w_r,
    uint16_t*                    dst,
    int gn, int N, int sb_in_row, int blocks, int bits)
{
    uint4* dst4 = (uint4*)dst;
    if (gn >= N) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
        return;
    }
    const float rsc = w_r[gn];
    const uint8_t* p_row = w_p + (size_t)gn * (size_t)blocks * (size_t)(8 * bits);
    uint32_t st_hi, g0, g1, g2, g3;
    fq15_qtip_apex_load_sub32(p_row, sb_in_row, bits, st_hi, g0, g1, g2, g3);
    const uint32_t gs[4] = {g0, g1, g2, g3};
    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        uint32_t gv = gs[grp];
        st_hi = __funnelshift_r(st_hi, gv, (unsigned int)bits); gv >>= bits;
        float2 w0 = fq15_u32_f16x2_to_f32x2(s_lut[st_hi >> 20]);
        uint32_t p0 = fq15_f32x2_to_bf16x2_rn(w0.x * rsc, w0.y * rsc);

        st_hi = __funnelshift_r(st_hi, gv, (unsigned int)bits); gv >>= bits;
        float2 w1 = fq15_u32_f16x2_to_f32x2(s_lut[st_hi >> 20]);
        uint32_t p1 = fq15_f32x2_to_bf16x2_rn(w1.x * rsc, w1.y * rsc);

        st_hi = __funnelshift_r(st_hi, gv, (unsigned int)bits); gv >>= bits;
        float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st_hi >> 20]);
        uint32_t p2 = fq15_f32x2_to_bf16x2_rn(w2.x * rsc, w2.y * rsc);

        st_hi = __funnelshift_r(st_hi, gv, (unsigned int)bits);
        float2 w3 = fq15_u32_f16x2_to_f32x2(s_lut[st_hi >> 20]);
        uint32_t p3 = fq15_f32x2_to_bf16x2_rn(w3.x * rsc, w3.y * rsc);

        dst4[grp] = make_uint4(p0, p1, p2, p3);
    }
}

// Bank-conflict-free swizzle for 16-lane half-warp SMEM access (`c = sb*16 + j`):
// places `hlane = (c >> 4) & 15` in the low 4 bits so 16 threads read 16 distinct banks.
__device__ __forceinline__ int fq15_qtip_swiz16(int c) {
    return (c & ~255) | ((c & 15) << 4) | ((c >> 4) & 15);
}

__device__ __forceinline__ float fq15_qtip_apex_dot_sub32_ldg_swiz(
    const uint32_t* __restrict__ lut4096,
    const uint8_t*  __restrict__ p_row,
    float row_sc,
    const uint32_t* __restrict__ s_x2,
    int n_sub32,
    int hlane,
    int bits)
{
    float acc = 0.0f;
    for (int sb = hlane; sb < n_sub32; sb += 16) {
        const uint32_t* xp = s_x2 + ((sb & ~15) << 4) + hlane;
        uint32_t st_hi, g0, g1, g2, g3;
        fq15_qtip_apex_load_sub32(p_row, sb, bits, st_hi, g0, g1, g2, g3);
        const uint32_t gs[4] = {g0, g1, g2, g3};
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t gv = gs[grp];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st_hi = __funnelshift_r(st_hi, gv, (unsigned int)bits);
                gv >>= bits;
                float2 w2 = fq15_u32_f16x2_to_f32x2(__ldg(&lut4096[st_hi >> 20]));
                uint32_t x2 = xp[((grp << 2) + j) << 4];
                acc = fmaf(w2.x, __uint_as_float((x2 & 0xFFFFu) << 16),
                      fmaf(w2.y, __uint_as_float(x2 & 0xFFFF0000u), acc));
            }
        }
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    return acc * row_sc;
}

// ---------------------------------------------------------------------------
// 7E. Regime 1 (M=1 Decode): APEX V2 Gate+Up & Down+Combine
//     Uses L1/RO-cached `__ldg(lut4096)` (zero 16 KB SMEM copy) + `fq15_qtip_swiz16`
//     (zero SMEM bank conflicts) + `sub32` coalesced loads (~239 GB/s on GB10!).
//     - gate_up_v2:      SMEM = padded(hidden/2)*4 = 10,240 B -> 6 CTAs/SM
//     - down_combine_v2: SMEM = padded(inter/2)*4  =  5,120 B -> 6 CTAs/SM
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void fq15_qtip_apex_gate_up_v2_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int t,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit,
    int staged_mode)
{
    const int pick = blockIdx.y;
    const int tok = pick / top_k;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_apex[];
    uint32_t* s_x2 = (uint32_t*)smem_apex;
    const int tid = threadIdx.x;
    const int half_h = hidden >> 1;
    const float2* x_f2 = (const float2*)(x_rot + (size_t)tok * (size_t)hidden);
    for (int i = tid; i < half_h; i += 256) {
        float2 v = x_f2[i];
        s_x2[fq15_qtip_swiz16(i)] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;
    if (row >= inter) return;

    const int ptr_idx = staged_mode ? pick : route_idx[pick];
    const float rw = route_w[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
    const uint2 meta = expert_meta[ptr_idx];
    const int b_gu = (int)(meta.x & 0xFFu);

    const int blocks = hidden >> 7;
    const size_t row_stride = (size_t)blocks * (size_t)(8 * b_gu);
    const size_t pack_bytes = (size_t)inter * row_stride;
    const size_t mat_bytes  = pack_bytes + (size_t)inter * 4u;

    const uint8_t* w1_p = base + (size_t)row * row_stride;
    const float    r1   = ((const float*)(base + pack_bytes))[row];
    const uint8_t* w3_b = base + mat_bytes;
    const uint8_t* w3_p = w3_b + (size_t)row * row_stride;
    const float    r3   = ((const float*)(w3_b + pack_bytes))[row];

    float g_val = fq15_qtip_apex_dot_sub32_ldg_swiz(lut4096, w1_p, r1, s_x2, hidden >> 5, hlane, b_gu);
    float u_val = fq15_qtip_apex_dot_sub32_ldg_swiz(lut4096, w3_p, r3, s_x2, hidden >> 5, hlane, b_gu);

    if (hlane == 0) {
        float g = fminf(g_val, swiglu_limit);
        float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
        float v = ((g / (1.0f + expf(-g))) * u) * rw;
        h_out[(size_t)pick * (size_t)inter + (size_t)row] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void fq15_qtip_apex_down_combine_v2_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ h_rot,
    uint16_t*       __restrict__ out_bf16,
    int t,
    int top_k,
    int hidden,
    int inter,
    int staged_mode)
{
    const int tok = blockIdx.y;
    if (tok >= t) return;

    extern __shared__ uint8_t smem_apex[];
    uint32_t* s_h2 = (uint32_t*)smem_apex;
    const int tid = threadIdx.x;
    const int half_i = inter >> 1;

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;
    const int i_blocks = inter >> 7;
    const int n_sub32 = inter >> 5;

    float total = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int pick = tok * top_k + s;
        const float2* h_f2 = (const float2*)(h_rot + (size_t)pick * (size_t)inter);
        for (int i = tid; i < half_i; i += 256) {
            float2 v = h_f2[i];
            s_h2[fq15_qtip_swiz16(i)] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < hidden) {
            const int ptr_idx = staged_mode ? pick : route_idx[pick];
            const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
            const uint2 meta = expert_meta[ptr_idx];
            const int b_dn = (int)((meta.x >> 8) & 0xFFu);
            const uint8_t* w2_b = base + (size_t)meta.y;
            const size_t row_stride = (size_t)i_blocks * (size_t)(8 * b_dn);
            const size_t w2_pack_bytes = (size_t)hidden * row_stride;
            const uint8_t* w2_p = w2_b + (size_t)row * row_stride;
            const float    r2   = ((const float*)(w2_b + w2_pack_bytes))[row];
            float d = fq15_qtip_apex_dot_sub32_ldg_swiz(lut4096, w2_p, r2, s_h2, n_sub32, hlane, b_dn);
            if (hlane == 0) total += fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d));
        }
        __syncthreads();
    }
    if (row < hidden && hlane == 0) {
        out_bf16[(size_t)tok * (size_t)hidden + (size_t)row] = fq15_f32_to_bf16_rn(total);
    }
}

// ---------------------------------------------------------------------------
// 7F. Regime 2 (M=2..16 DSpark Verify & Batched Decode): Zero-Spill APEX V2-Verify
//     - Zero 16 KB `s_lut` SMEM copy (reads `lut4096` via L1/RO `__ldg`).
//     - Zero local-memory stack frame (pure scalar registers in strips of <= 4 tokens).
//     - Zero SMEM bank conflicts (`fq15_qtip_swiz16`) + coalesced `sub32` bitstream loads.
//     - Fast paths for `m_cnt == 1` (1 barrier!) and `m_cnt == 2` (1 barrier!) on `gate_up`,
//       and full padded `inter` in 1 barrier for all `m_cnt <= 4` on `down`!
//     - Dynamic SMEM: 20,480 B (4 CTAs/SM).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void fq15_qtip_apex_gate_up_v2_verify_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];
    // Ultra-hot tiles (`m_cnt >= 5`) run on single-pass `tc16_verify` so weights are read ONCE.
    if (m_cnt > 4) return;

    extern __shared__ uint8_t smem_apex[];
    uint32_t* s_x2 = (uint32_t*)smem_apex; // 20,480 B
    __shared__ int32_t s_picks[16], s_toks[16];
    __shared__ float   s_rw[16];
    const int tid = threadIdx.x;
    if (tid < 16) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p;
            s_toks[tid] = p / top_k;
            s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1;
            s_toks[tid] = -1;
            s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_gu = (int)(meta.x & 0xFFu);
    const int blocks = hidden >> 7;
    const size_t row_stride = (size_t)blocks * (size_t)(8 * b_gu);
    const size_t pack_bytes = (size_t)inter * row_stride;
    const size_t mat_bytes  = pack_bytes + (size_t)inter * 4u;

    const uint8_t* w1_p = base + (size_t)row * row_stride;
    const uint8_t* w3_b = base + mat_bytes;
    const uint8_t* w3_p = w3_b + (size_t)row * row_stride;
    const float r1 = (row < inter) ? ((const float*)(base + pack_bytes))[row] : 0.0f;
    const float r3 = (row < inter) ? ((const float*)(w3_b + pack_bytes))[row] : 0.0f;
    const int n_sub32 = hidden >> 5;
    const int half_h = hidden >> 1;
    const int half_h_pad = (half_h + 255) & ~255;

    // Fast path m_cnt == 1 (1 barrier, 10 KB swizzled SMEM)
    if (m_cnt == 1 && half_h_pad <= 5120) {
        const float2* x_f2 = (const float2*)(x_rot + (size_t)s_toks[0] * (size_t)hidden);
        for (int i = tid; i < half_h; i += 256) {
            float2 v = x_f2[i];
            s_x2[fq15_qtip_swiz16(i)] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < inter) {
            float g_val = fq15_qtip_apex_dot_sub32_ldg_swiz(lut4096, w1_p, r1, s_x2, n_sub32, hlane, b_gu);
            float u_val = fq15_qtip_apex_dot_sub32_ldg_swiz(lut4096, w3_p, r3, s_x2, n_sub32, hlane, b_gu);
            if (hlane == 0) {
                float g = fminf(g_val, swiglu_limit);
                float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
                float v = ((g / (1.0f + expf(-g))) * u) * s_rw[0];
                h_out[(size_t)s_picks[0] * (size_t)inter + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
            }
        }
        return;
    }

    // Fast path m_cnt == 2 (1 barrier, 20 KB swizzled SMEM)
    if (m_cnt == 2 && 2 * half_h_pad <= 5120) {
        const float2* x0 = (const float2*)(x_rot + (size_t)s_toks[0] * (size_t)hidden);
        const float2* x1 = (const float2*)(x_rot + (size_t)s_toks[1] * (size_t)hidden);
        for (int i = tid; i < half_h; i += 256) {
            int sw = fq15_qtip_swiz16(i);
            float2 v0 = x0[i];
            float2 v1 = x1[i];
            s_x2[sw] = fq15_f32x2_to_bf16x2_rn(v0.x, v0.y);
            s_x2[half_h_pad + sw] = fq15_f32x2_to_bf16x2_rn(v1.x, v1.y);
        }
        __syncthreads();
        if (row < inter) {
            auto dot2 = [&](const uint8_t* wp, float& a0, float& a1) {
                a0 = 0.0f; a1 = 0.0f;
                for (int sb = hlane; sb < n_sub32; sb += 16) {
                    const uint32_t* xp0 = s_x2 + ((sb & ~15) << 4) + hlane;
                    const uint32_t* xp1 = xp0 + half_h_pad;
                    uint32_t st_hi, g0, g1, g2, g3;
                    fq15_qtip_apex_load_sub32(wp, sb, b_gu, st_hi, g0, g1, g2, g3);
                    const uint32_t gs[4] = {g0, g1, g2, g3};
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        uint32_t gv = gs[grp];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            st_hi = __funnelshift_r(st_hi, gv, (unsigned int)b_gu);
                            gv >>= b_gu;
                            float2 w2 = fq15_u32_f16x2_to_f32x2(__ldg(&lut4096[st_hi >> 20]));
                            int off = ((grp << 2) + j) << 4;
                            uint32_t xv0 = xp0[off];
                            uint32_t xv1 = xp1[off];
                            a0 = fmaf(w2.x, __uint_as_float((xv0 & 0xFFFFu) << 16),
                                 fmaf(w2.y, __uint_as_float(xv0 & 0xFFFF0000u), a0));
                            a1 = fmaf(w2.x, __uint_as_float((xv1 & 0xFFFFu) << 16),
                                 fmaf(w2.y, __uint_as_float(xv1 & 0xFFFF0000u), a1));
                        }
                    }
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    a0 += __shfl_down_sync(0xffffffffu, a0, off, 16);
                    a1 += __shfl_down_sync(0xffffffffu, a1, off, 16);
                }
            };
            float g0, g1, u0, u1;
            dot2(w1_p, g0, g1);
            dot2(w3_p, u0, u1);
            if (hlane == 0) {
                float gv0 = fminf(g0 * r1, swiglu_limit);
                float uv0 = fminf(fmaxf(u0 * r3, -swiglu_limit), swiglu_limit);
                h_out[(size_t)s_picks[0] * (size_t)inter + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((gv0 / (1.0f + expf(-gv0))) * uv0) * s_rw[0]));
                float gv1 = fminf(g1 * r1, swiglu_limit);
                float uv1 = fminf(fmaxf(u1 * r3, -swiglu_limit), swiglu_limit);
                h_out[(size_t)s_picks[1] * (size_t)inter + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((gv1 / (1.0f + expf(-gv1))) * uv1) * s_rw[1]));
            }
        }
        return;
    }

    // General m_cnt >= 3: strip-mine by 4 tokens with fused w1+w3 inside ONE K-tile pass
    // (halves x_rot DRAM reads and __syncthreads() barriers, 8 scalar accumulators -> 0 spills!).
    const int n_tiles_k = (hidden + 1023) >> 10;
    for (int m0 = 0; m0 < m_cnt; m0 += 4) {
        const int mb = (m_cnt - m0 > 4) ? 4 : (m_cnt - m0);
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (int kt = 0; kt < n_tiles_k; ++kt) {
            const int k_base = kt << 10;
            const int total_pairs = mb << 9;
            for (int idx = tid; idx < total_pairs; idx += 256) {
                const int m = idx >> 9;
                const int c = idx & 511;
                const int kc = k_base + (c << 1);
                uint32_t xv = 0u;
                if (kc < hidden) {
                    const float2 v = *(const float2*)(x_rot + (size_t)s_toks[m0 + m] * (size_t)hidden + (size_t)kc);
                    xv = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
                }
                s_x2[(m << 9) + fq15_qtip_swiz16(c)] = xv;
            }
            __syncthreads();
            if (row < inter) {
                auto accum_mat = [&](const uint8_t* wp, float& a0, float& a1, float& a2, float& a3) {
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int sb = (kt << 5) + (sub << 4) + hlane;
                        if (sb >= n_sub32) break;
                        const uint32_t* xp0 = s_x2 + (sub << 8) + hlane;
                        uint32_t st_hi, q0, q1, q2, q3;
                        fq15_qtip_apex_load_sub32(wp, sb, b_gu, st_hi, q0, q1, q2, q3);
                        const uint32_t qs[4] = {q0, q1, q2, q3};
                        #pragma unroll
                        for (int grp = 0; grp < 4; ++grp) {
                            uint32_t gv = qs[grp];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                st_hi = __funnelshift_r(st_hi, gv, (unsigned int)b_gu);
                                gv >>= b_gu;
                                float2 w2 = fq15_u32_f16x2_to_f32x2(__ldg(&lut4096[st_hi >> 20]));
                                int off = ((grp << 2) + j) << 4;
                                uint32_t xv0 = xp0[off];
                                a0 = fmaf(w2.x, __uint_as_float((xv0 & 0xFFFFu) << 16),
                                     fmaf(w2.y, __uint_as_float(xv0 & 0xFFFF0000u), a0));
                                if (mb >= 2) {
                                    uint32_t xv1 = xp0[512 + off];
                                    a1 = fmaf(w2.x, __uint_as_float((xv1 & 0xFFFFu) << 16),
                                         fmaf(w2.y, __uint_as_float(xv1 & 0xFFFF0000u), a1));
                                }
                                if (mb >= 3) {
                                    uint32_t xv2 = xp0[1024 + off];
                                    a2 = fmaf(w2.x, __uint_as_float((xv2 & 0xFFFFu) << 16),
                                         fmaf(w2.y, __uint_as_float(xv2 & 0xFFFF0000u), a2));
                                }
                                if (mb == 4) {
                                    uint32_t xv3 = xp0[1536 + off];
                                    a3 = fmaf(w2.x, __uint_as_float((xv3 & 0xFFFFu) << 16),
                                         fmaf(w2.y, __uint_as_float(xv3 & 0xFFFF0000u), a3));
                                }
                            }
                        }
                    }
                };
                accum_mat(w1_p, g0, g1, g2, g3);
                accum_mat(w3_p, u0, u1, u2, u3);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            g0 += __shfl_down_sync(0xffffffffu, g0, off, 16);
            g1 += __shfl_down_sync(0xffffffffu, g1, off, 16);
            g2 += __shfl_down_sync(0xffffffffu, g2, off, 16);
            g3 += __shfl_down_sync(0xffffffffu, g3, off, 16);
            u0 += __shfl_down_sync(0xffffffffu, u0, off, 16);
            u1 += __shfl_down_sync(0xffffffffu, u1, off, 16);
            u2 += __shfl_down_sync(0xffffffffu, u2, off, 16);
            u3 += __shfl_down_sync(0xffffffffu, u3, off, 16);
        }
        if (hlane == 0 && row < inter) {
            auto write_out = [&](int loc, float gv_raw, float uv_raw) {
                float g = fminf(gv_raw * r1, swiglu_limit);
                float u = fminf(fmaxf(uv_raw * r3, -swiglu_limit), swiglu_limit);
                float v = ((g / (1.0f + expf(-g))) * u) * s_rw[m0 + loc];
                h_out[(size_t)s_picks[m0 + loc] * (size_t)inter + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
            };
            write_out(0, g0, u0);
            if (mb >= 2) write_out(1, g1, u1);
            if (mb >= 3) write_out(2, g2, u2);
            if (mb == 4) write_out(3, g3, u3);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void fq15_qtip_apex_down_v2_verify_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden,
    int inter)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];
    if (m_cnt > 4) return;

    extern __shared__ uint8_t smem_apex[];
    uint32_t* s_h2 = (uint32_t*)smem_apex; // 20,480 B (4 * 1280 * 4 B!)
    __shared__ int32_t s_picks[16];
    const int tid = threadIdx.x;
    if (tid < 16) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_dn = (int)((meta.x >> 8) & 0xFFu);
    const uint8_t* w2_b = base + (size_t)meta.y;

    const int i_blocks = inter >> 7;
    const size_t row_stride = (size_t)i_blocks * (size_t)(8 * b_dn);
    const size_t w2_pack_bytes = (size_t)hidden * row_stride;
    const uint8_t* w2_p = w2_b + (size_t)row * row_stride;
    const float r2 = (row < hidden) ? ((const float*)(w2_b + w2_pack_bytes))[row] : 0.0f;

    const int n_sub32 = inter >> 5;
    const int half_i = inter >> 1;
    const int half_i_pad = (half_i + 255) & ~255; // 1280 for inter=2304 (5,120 B/tok)

    // Fast path m_cnt == 1 (1 barrier, 5 KB swizzled SMEM)
    if (m_cnt == 1 && half_i_pad <= 5120) {
        const float2* h_f2 = (const float2*)(h_rot + (size_t)s_picks[0] * (size_t)inter);
        for (int i = tid; i < half_i; i += 256) {
            float2 v = h_f2[i];
            s_h2[fq15_qtip_swiz16(i)] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < hidden) {
            float d = fq15_qtip_apex_dot_sub32_ldg_swiz(lut4096, w2_p, r2, s_h2, n_sub32, hlane, b_dn);
            if (hlane == 0) {
                down_picks[(size_t)s_picks[0] * (size_t)hidden + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d));
            }
        }
        return;
    }

    // Strip-mine by 4 tokens: for inter=2304, ALL 4 tokens' full padded `inter` (20,480 B)
    // fit in SMEM at once -> ONE single barrier per strip of 4 tokens, zero K-tiling, 0 spills!
    for (int m0 = 0; m0 < m_cnt; m0 += 4) {
        const int mb = (m_cnt - m0 > 4) ? 4 : (m_cnt - m0);
        for (int m = 0; m < mb; ++m) {
            const float2* hf = (const float2*)(h_rot + (size_t)s_picks[m0 + m] * (size_t)inter);
            uint32_t* dst = s_h2 + m * half_i_pad;
            for (int i = tid; i < half_i; i += 256) {
                float2 v = hf[i];
                dst[fq15_qtip_swiz16(i)] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
            }
        }
        __syncthreads();
        if (row < hidden) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int sb = hlane; sb < n_sub32; sb += 16) {
                const uint32_t* xp0 = s_h2 + ((sb & ~15) << 4) + hlane;
                uint32_t st_hi, g0, g1, g2, g3;
                fq15_qtip_apex_load_sub32(w2_p, sb, b_dn, st_hi, g0, g1, g2, g3);
                const uint32_t gs[4] = {g0, g1, g2, g3};
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t gv = gs[grp];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        st_hi = __funnelshift_r(st_hi, gv, (unsigned int)b_dn);
                        gv >>= b_dn;
                        float2 w2 = fq15_u32_f16x2_to_f32x2(__ldg(&lut4096[st_hi >> 20]));
                        int off = ((grp << 2) + j) << 4;
                        uint32_t xv0 = xp0[off];
                        a0 = fmaf(w2.x, __uint_as_float((xv0 & 0xFFFFu) << 16),
                             fmaf(w2.y, __uint_as_float(xv0 & 0xFFFF0000u), a0));
                        if (mb >= 2) {
                            uint32_t xv1 = xp0[half_i_pad + off];
                            a1 = fmaf(w2.x, __uint_as_float((xv1 & 0xFFFFu) << 16),
                                 fmaf(w2.y, __uint_as_float(xv1 & 0xFFFF0000u), a1));
                        }
                        if (mb >= 3) {
                            uint32_t xv2 = xp0[2 * half_i_pad + off];
                            a2 = fmaf(w2.x, __uint_as_float((xv2 & 0xFFFFu) << 16),
                                 fmaf(w2.y, __uint_as_float(xv2 & 0xFFFF0000u), a2));
                        }
                        if (mb == 4) {
                            uint32_t xv3 = xp0[3 * half_i_pad + off];
                            a3 = fmaf(w2.x, __uint_as_float((xv3 & 0xFFFFu) << 16),
                                 fmaf(w2.y, __uint_as_float(xv3 & 0xFFFF0000u), a3));
                        }
                    }
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, off, 16);
                a1 += __shfl_down_sync(0xffffffffu, a1, off, 16);
                a2 += __shfl_down_sync(0xffffffffu, a2, off, 16);
                a3 += __shfl_down_sync(0xffffffffu, a3, off, 16);
            }
            if (hlane == 0) {
                down_picks[(size_t)s_picks[m0 + 0] * (size_t)hidden + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(a0 * r2));
                if (mb >= 2) {
                    down_picks[(size_t)s_picks[m0 + 1] * (size_t)hidden + (size_t)row] =
                        fq15_bf16_to_f32(fq15_f32_to_bf16_rn(a1 * r2));
                }
                if (mb >= 3) {
                    down_picks[(size_t)s_picks[m0 + 2] * (size_t)hidden + (size_t)row] =
                        fq15_bf16_to_f32(fq15_f32_to_bf16_rn(a2 * r2));
                }
                if (mb == 4) {
                    down_picks[(size_t)s_picks[m0 + 3] * (size_t)hidden + (size_t)row] =
                        fq15_bf16_to_f32(fq15_f32_to_bf16_rn(a3 * r2));
                }
            }
        }
        if (m0 + 4 < m_cnt) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 7F-2. Specialized `m_cnt <= 2` Fast-Path APEX V2-Small (`<= 48 regs`, 5-6 CTAs/SM)
//       Paired with `tc16_verify` (`m_cnt >= 3`) so EVERY expert (`m_cnt = 1..16`)
//       reads its weights STRICTLY ONCE from DRAM with 0 spills!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void fq15_qtip_apex_gate_up_v2_small_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int m_cnt = tm[2];
    if (m_cnt > 2) return;
    const int eid = tm[0], p_beg = tm[1];

    extern __shared__ uint8_t smem_apex[];
    uint32_t* s_x2 = (uint32_t*)smem_apex; // 20,480 B
    __shared__ int32_t s_picks[2], s_toks[2];
    __shared__ float   s_rw[2];
    const int tid = threadIdx.x;
    if (tid < m_cnt) {
        int p = sorted_picks[p_beg + tid];
        s_picks[tid] = p;
        s_toks[tid]  = p / top_k;
        s_rw[tid]    = route_w[p];
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_gu = (int)(meta.x & 0xFFu);
    const int blocks = hidden >> 7;
    const size_t row_stride = (size_t)blocks * (size_t)(8 * b_gu);
    const size_t pack_bytes = (size_t)inter * row_stride;
    const size_t mat_bytes  = pack_bytes + (size_t)inter * 4u;

    const uint8_t* w1_p = base + (size_t)row * row_stride;
    const uint8_t* w3_b = base + mat_bytes;
    const uint8_t* w3_p = w3_b + (size_t)row * row_stride;
    const float r1 = (row < inter) ? ((const float*)(base + pack_bytes))[row] : 0.0f;
    const float r3 = (row < inter) ? ((const float*)(w3_b + pack_bytes))[row] : 0.0f;
    const int n_sub32 = hidden >> 5;
    const int half_h = hidden >> 1;
    const int half_h_pad = (half_h + 255) & ~255;

    if (m_cnt == 1) {
        const float2* x_f2 = (const float2*)(x_rot + (size_t)s_toks[0] * (size_t)hidden);
        for (int i = tid; i < half_h; i += 256) {
            float2 v = x_f2[i];
            s_x2[fq15_qtip_swiz16(i)] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < inter) {
            float g_val = fq15_qtip_apex_dot_sub32_ldg_swiz(lut4096, w1_p, r1, s_x2, n_sub32, hlane, b_gu);
            float u_val = fq15_qtip_apex_dot_sub32_ldg_swiz(lut4096, w3_p, r3, s_x2, n_sub32, hlane, b_gu);
            if (hlane == 0) {
                float g = fminf(g_val, swiglu_limit);
                float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
                float v = ((g / (1.0f + expf(-g))) * u) * s_rw[0];
                h_out[(size_t)s_picks[0] * (size_t)inter + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
            }
        }
        return;
    }

    const float2* x0 = (const float2*)(x_rot + (size_t)s_toks[0] * (size_t)hidden);
    const float2* x1 = (const float2*)(x_rot + (size_t)s_toks[1] * (size_t)hidden);
    for (int i = tid; i < half_h; i += 256) {
        int sw = fq15_qtip_swiz16(i);
        float2 v0 = x0[i], v1 = x1[i];
        s_x2[sw] = fq15_f32x2_to_bf16x2_rn(v0.x, v0.y);
        s_x2[half_h_pad + sw] = fq15_f32x2_to_bf16x2_rn(v1.x, v1.y);
    }
    __syncthreads();
    if (row < inter) {
        auto dot2 = [&](const uint8_t* wp, float& a0, float& a1) {
            a0 = 0.0f; a1 = 0.0f;
            for (int sb = hlane; sb < n_sub32; sb += 16) {
                const uint32_t* xp0 = s_x2 + ((sb & ~15) << 4) + hlane;
                const uint32_t* xp1 = xp0 + half_h_pad;
                uint32_t st_hi, g0, g1, g2, g3;
                fq15_qtip_apex_load_sub32(wp, sb, b_gu, st_hi, g0, g1, g2, g3);
                const uint32_t gs[4] = {g0, g1, g2, g3};
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t gv = gs[grp];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        st_hi = __funnelshift_r(st_hi, gv, (unsigned int)b_gu);
                        gv >>= b_gu;
                        float2 w2 = fq15_u32_f16x2_to_f32x2(__ldg(&lut4096[st_hi >> 20]));
                        int off = ((grp << 2) + j) << 4;
                        uint32_t xv0 = xp0[off], xv1 = xp1[off];
                        a0 = fmaf(w2.x, __uint_as_float((xv0 & 0xFFFFu) << 16),
                             fmaf(w2.y, __uint_as_float(xv0 & 0xFFFF0000u), a0));
                        a1 = fmaf(w2.x, __uint_as_float((xv1 & 0xFFFFu) << 16),
                             fmaf(w2.y, __uint_as_float(xv1 & 0xFFFF0000u), a1));
                    }
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, off, 16);
                a1 += __shfl_down_sync(0xffffffffu, a1, off, 16);
            }
        };
        float g0, g1, u0, u1;
        dot2(w1_p, g0, g1);
        dot2(w3_p, u0, u1);
        if (hlane == 0) {
            float gv0 = fminf(g0 * r1, swiglu_limit);
            float uv0 = fminf(fmaxf(u0 * r3, -swiglu_limit), swiglu_limit);
            h_out[(size_t)s_picks[0] * (size_t)inter + (size_t)row] =
                fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((gv0 / (1.0f + expf(-gv0))) * uv0) * s_rw[0]));
            float gv1 = fminf(g1 * r1, swiglu_limit);
            float uv1 = fminf(fmaxf(u1 * r3, -swiglu_limit), swiglu_limit);
            h_out[(size_t)s_picks[1] * (size_t)inter + (size_t)row] =
                fq15_bf16_to_f32(fq15_f32_to_bf16_rn(((gv1 / (1.0f + expf(-gv1))) * uv1) * s_rw[1]));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void fq15_qtip_apex_down_v2_small_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden,
    int inter)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int m_cnt = tm[2];
    if (m_cnt > 2) return;
    const int eid = tm[0], p_beg = tm[1];

    extern __shared__ uint8_t smem_apex[];
    uint32_t* s_h2 = (uint32_t*)smem_apex;
    __shared__ int32_t s_picks[2];
    const int tid = threadIdx.x;
    if (tid < m_cnt) s_picks[tid] = sorted_picks[p_beg + tid];
    __syncthreads();

    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 16 + hw;

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_dn = (int)((meta.x >> 8) & 0xFFu);
    const uint8_t* w2_b = base + (size_t)meta.y;

    const int i_blocks = inter >> 7;
    const size_t row_stride = (size_t)i_blocks * (size_t)(8 * b_dn);
    const size_t w2_pack_bytes = (size_t)hidden * row_stride;
    const uint8_t* w2_p = w2_b + (size_t)row * row_stride;
    const float r2 = (row < hidden) ? ((const float*)(w2_b + w2_pack_bytes))[row] : 0.0f;

    const int n_sub32 = inter >> 5;
    const int half_i = inter >> 1;
    const int half_i_pad = (half_i + 255) & ~255;

    if (m_cnt == 1) {
        const float2* h_f2 = (const float2*)(h_rot + (size_t)s_picks[0] * (size_t)inter);
        for (int i = tid; i < half_i; i += 256) {
            float2 v = h_f2[i];
            s_h2[fq15_qtip_swiz16(i)] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < hidden) {
            float d = fq15_qtip_apex_dot_sub32_ldg_swiz(lut4096, w2_p, r2, s_h2, n_sub32, hlane, b_dn);
            if (hlane == 0) {
                down_picks[(size_t)s_picks[0] * (size_t)hidden + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(d));
            }
        }
        return;
    }

    const float2* h0 = (const float2*)(h_rot + (size_t)s_picks[0] * (size_t)inter);
    const float2* h1 = (const float2*)(h_rot + (size_t)s_picks[1] * (size_t)inter);
    for (int i = tid; i < half_i; i += 256) {
        int sw = fq15_qtip_swiz16(i);
        float2 v0 = h0[i], v1 = h1[i];
        s_h2[sw] = fq15_f32x2_to_bf16x2_rn(v0.x, v0.y);
        s_h2[half_i_pad + sw] = fq15_f32x2_to_bf16x2_rn(v1.x, v1.y);
    }
    __syncthreads();
    if (row < hidden) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int sb = hlane; sb < n_sub32; sb += 16) {
            const uint32_t* xp0 = s_h2 + ((sb & ~15) << 4) + hlane;
            const uint32_t* xp1 = xp0 + half_i_pad;
            uint32_t st_hi, g0, g1, g2, g3;
            fq15_qtip_apex_load_sub32(w2_p, sb, b_dn, st_hi, g0, g1, g2, g3);
            const uint32_t gs[4] = {g0, g1, g2, g3};
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                uint32_t gv = gs[grp];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    st_hi = __funnelshift_r(st_hi, gv, (unsigned int)b_dn);
                    gv >>= b_dn;
                    float2 w2 = fq15_u32_f16x2_to_f32x2(__ldg(&lut4096[st_hi >> 20]));
                    int off = ((grp << 2) + j) << 4;
                    uint32_t xv0 = xp0[off], xv1 = xp1[off];
                    a0 = fmaf(w2.x, __uint_as_float((xv0 & 0xFFFFu) << 16),
                         fmaf(w2.y, __uint_as_float(xv0 & 0xFFFF0000u), a0));
                    a1 = fmaf(w2.x, __uint_as_float((xv1 & 0xFFFFu) << 16),
                         fmaf(w2.y, __uint_as_float(xv1 & 0xFFFF0000u), a1));
                }
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, off, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, off, 16);
        }
        if (hlane == 0) {
            down_picks[(size_t)s_picks[0] * (size_t)hidden + (size_t)row] =
                fq15_bf16_to_f32(fq15_f32_to_bf16_rn(a0 * r2));
            down_picks[(size_t)s_picks[1] * (size_t)hidden + (size_t)row] =
                fq15_bf16_to_f32(fq15_f32_to_bf16_rn(a1 * r2));
        }
    }
}

// Zero-s_lut LDG sub32 decoder directly to BF16 SMEM (drops 16 KB s_lut copy -> 4 CTAs/SM for TC16
// and 3 CTAs/SM for TC64!).
__device__ __forceinline__ void fq15_qtip_apex_decode_sub32_ldg_to_bf16(
    const uint32_t* __restrict__ lut4096,
    const uint8_t*  __restrict__ p_mat,
    const float*    __restrict__ rscale,
    uint16_t*       __restrict__ dst_bf16,
    int row, int n_rows, int sb, int blocks, int bits)
{
    uint4* dst4 = (uint4*)dst_bf16;
    if (row >= n_rows) {
        dst4[0] = make_uint4(0u, 0u, 0u, 0u);
        dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        dst4[2] = make_uint4(0u, 0u, 0u, 0u);
        dst4[3] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const size_t row_stride = (size_t)blocks * (size_t)(8 * bits);
    const uint8_t* p_row = p_mat + (size_t)row * row_stride;
    const float r = rscale[row];
    uint32_t st_hi, g0, g1, g2, g3;
    fq15_qtip_apex_load_sub32(p_row, sb, bits, st_hi, g0, g1, g2, g3);
    const uint32_t gs[4] = {g0, g1, g2, g3};
    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        uint32_t gv = gs[grp];
        uint32_t out_u[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            st_hi = __funnelshift_r(st_hi, gv, (unsigned int)bits);
            gv >>= bits;
            float2 w2 = fq15_u32_f16x2_to_f32x2(__ldg(&lut4096[st_hi >> 20]));
            out_u[j] = fq15_f32x2_to_bf16x2_rn(w2.x * r, w2.y * r);
        }
        dst4[grp] = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
    }
}

// ---------------------------------------------------------------------------
// 7G. Regime 2B (m_cnt >= 5 verify, zero-s_lut 21.7 KB -> 4 CTAs/SM) &
//     Regime 3 (M=17..768 prefill, 16 KB s_lut 38.1 KB -> zero L1 contention)
// ---------------------------------------------------------------------------
template <int MIN_M, bool USE_SLUT>
__device__ __forceinline__ void fq15_qtip_apex_tc16_gate_up_impl(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int m_cnt = tm[2];
    if constexpr (MIN_M > 0) {
        if (m_cnt < MIN_M) return;
    }
    const int eid = tm[0], p_beg = tm[1];

    extern __shared__ uint8_t smem_apex_tc16[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = nullptr;
    uint16_t* s_A = nullptr;
    if constexpr (USE_SLUT) {
        s_lut = (uint32_t*)smem_apex_tc16;
        for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
        s_A = (uint16_t*)(smem_apex_tc16 + 16384);
    } else {
        s_A = (uint16_t*)smem_apex_tc16;        // 16 * 136 * 2 = 4,352 B
    }
    uint16_t* s_B = s_A + 16 * 136;             // 64 * 136 * 2 = 17,408 B

    __shared__ int32_t s_picks[16], s_toks[16];
    __shared__ float   s_rw[16];
    if (tid < 16) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p; s_toks[tid] = p / top_k; s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1; s_toks[tid] = -1; s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_gu = (int)(meta.x & 0xFFu);
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * (size_t)(8 * b_gu);
    const size_t mat_bytes  = pack_bytes + (size_t)inter * 4u;
    const uint8_t* w1_p = base;
    const float*   w1_r = (const float*)(w1_p + pack_bytes);
    const uint8_t* w3_p = base + mat_bytes;
    const float*   w3_r = (const float*)(w3_p + pack_bytes);

    const int n_base = blockIdx.x * 64;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int bn_off = warp << 3;
    const int r_loc = tid >> 2;
    const int sub   = tid & 3;

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = 0; blk < blocks; ++blk) {
        const int a_row = tid >> 4;
        const int a_col = (tid & 15) << 3;
        const int tok = s_toks[a_row];
        uint4* a_dst = (uint4*)(s_A + a_row * 136 + a_col);
        if (tok >= 0) {
            const float4* src4 = (const float4*)(x_rot + (size_t)tok * (size_t)hidden + (size_t)(blk << 7) + (size_t)a_col);
            float4 v0 = src4[0], v1 = src4[1];
            *a_dst = make_uint4(
                fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
        } else {
            *a_dst = make_uint4(0u, 0u, 0u, 0u);
        }

        if constexpr (USE_SLUT) {
            fq15_qtip_apex_decode_sub32_to_bf16(s_lut, w1_p, w1_r, s_B + r_loc * 136 + (sub << 5), n_base + r_loc, inter, (blk << 2) + sub, blocks, b_gu);
        } else {
            fq15_qtip_apex_decode_sub32_ldg_to_bf16(lut4096, w1_p, w1_r, s_B + r_loc * 136 + (sub << 5), n_base + r_loc, inter, (blk << 2) + sub, blocks, b_gu);
        }
        __syncthreads();
        fq15_mma_k128_tile(s_A, s_B, bn_off, group_id, tid_in_group, ag);
        __syncthreads();

        if constexpr (USE_SLUT) {
            fq15_qtip_apex_decode_sub32_to_bf16(s_lut, w3_p, w3_r, s_B + r_loc * 136 + (sub << 5), n_base + r_loc, inter, (blk << 2) + sub, blocks, b_gu);
        } else {
            fq15_qtip_apex_decode_sub32_ldg_to_bf16(lut4096, w3_p, w3_r, s_B + r_loc * 136 + (sub << 5), n_base + r_loc, inter, (blk << 2) + sub, blocks, b_gu);
        }
        __syncthreads();
        fq15_mma_k128_tile(s_A, s_B, bn_off, group_id, tid_in_group, au);
        __syncthreads();
    }

    const int r0 = group_id, r1 = group_id + 8;
    const int c0 = n_base + bn_off + (tid_in_group << 1);
    auto emit = [&](int r, int c, float g_val, float u_val) {
        if (r < m_cnt && c < inter) {
            float g = fminf(g_val, swiglu_limit);
            float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
            float v = ((g / (1.0f + expf(-g))) * u) * s_rw[r];
            h_out[(size_t)s_picks[r] * (size_t)inter + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    emit(r0, c0, ag[0], au[0]); emit(r0, c0 + 1, ag[1], au[1]);
    emit(r1, c0, ag[2], au[2]); emit(r1, c0 + 1, ag[3], au[3]);
}

template <int MIN_M, bool USE_SLUT>
__device__ __forceinline__ void fq15_qtip_apex_tc16_down_impl(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden,
    int inter)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int m_cnt = tm[2];
    if constexpr (MIN_M > 0) {
        if (m_cnt < MIN_M) return;
    }
    const int eid = tm[0], p_beg = tm[1];

    extern __shared__ uint8_t smem_apex_tc16[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = nullptr;
    uint16_t* s_A = nullptr;
    if constexpr (USE_SLUT) {
        s_lut = (uint32_t*)smem_apex_tc16;
        for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
        s_A = (uint16_t*)(smem_apex_tc16 + 16384);
    } else {
        s_A = (uint16_t*)smem_apex_tc16;
    }
    uint16_t* s_B = s_A + 16 * 136;

    __shared__ int32_t s_picks[16];
    if (tid < 16) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_dn = (int)((meta.x >> 8) & 0xFFu);
    const int i_blocks = inter >> 7;
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * (size_t)(8 * b_dn);
    const uint8_t* w2_p = base + (size_t)meta.y;
    const float*   w2_r = (const float*)(w2_p + w2_pack_bytes);

    const int n_base = blockIdx.x * 64;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int bn_off = warp << 3;
    const int r_loc = tid >> 2;
    const int sub   = tid & 3;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = 0; blk < i_blocks; ++blk) {
        const int a_row = tid >> 4;
        const int a_col = (tid & 15) << 3;
        const int pick = s_picks[a_row];
        uint4* a_dst = (uint4*)(s_A + a_row * 136 + a_col);
        if (pick >= 0) {
            const float4* src4 = (const float4*)(h_rot + (size_t)pick * (size_t)inter + (size_t)(blk << 7) + (size_t)a_col);
            float4 v0 = src4[0], v1 = src4[1];
            *a_dst = make_uint4(
                fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
        } else {
            *a_dst = make_uint4(0u, 0u, 0u, 0u);
        }

        if constexpr (USE_SLUT) {
            fq15_qtip_apex_decode_sub32_to_bf16(s_lut, w2_p, w2_r, s_B + r_loc * 136 + (sub << 5), n_base + r_loc, hidden, (blk << 2) + sub, i_blocks, b_dn);
        } else {
            fq15_qtip_apex_decode_sub32_ldg_to_bf16(lut4096, w2_p, w2_r, s_B + r_loc * 136 + (sub << 5), n_base + r_loc, hidden, (blk << 2) + sub, i_blocks, b_dn);
        }
        __syncthreads();
        fq15_mma_k128_tile(s_A, s_B, bn_off, group_id, tid_in_group, acc);
        __syncthreads();
    }

    const int r0 = group_id, r1 = group_id + 8;
    const int c0 = n_base + bn_off + (tid_in_group << 1);
    auto emit = [&](int r, int c, float v) {
        if (r < m_cnt && c < hidden) {
            down_picks[(size_t)s_picks[r] * (size_t)hidden + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    emit(r0, c0, acc[0]); emit(r0, c0 + 1, acc[1]);
    emit(r1, c0, acc[2]); emit(r1, c0 + 1, acc[3]);
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex_tc16_gate_up_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    fq15_qtip_apex_tc16_gate_up_impl<0, true>(lut4096, expert_ptrs, expert_meta, sorted_picks, tile_meta, route_w, x_rot, h_out, top_k, hidden, inter, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex_tc16_down_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden, int inter)
{
    fq15_qtip_apex_tc16_down_impl<0, true>(lut4096, expert_ptrs, expert_meta, sorted_picks, tile_meta, h_rot, down_picks, hidden, inter);
}

extern "C" __global__ __launch_bounds__(256, 4) void fq15_qtip_apex_tc16_verify_gate_up_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    fq15_qtip_apex_tc16_gate_up_impl<5, false>(lut4096, expert_ptrs, expert_meta, sorted_picks, tile_meta, route_w, x_rot, h_out, top_k, hidden, inter, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(256, 4) void fq15_qtip_apex_tc16_verify_down_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden, int inter)
{
    fq15_qtip_apex_tc16_down_impl<5, false>(lut4096, expert_ptrs, expert_meta, sorted_picks, tile_meta, h_rot, down_picks, hidden, inter);
}

// ---------------------------------------------------------------------------
// 7H. Regime 4 (M > 768 Long Prefill): APEX TC64 Dual-B Tensor-Core (44.0 KB SMEM)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex_tc64_gate_up_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_apex[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_apex;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A  = (uint16_t*)(smem_apex + 16384);
    uint16_t* s_B0 = s_A  + 64 * 72;
    uint16_t* s_B1 = s_B0 + 64 * 72;

    __shared__ int32_t s_picks[64], s_toks[64];
    __shared__ float   s_rw[64];
    if (tid < 64) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p; s_toks[tid] = p / top_k; s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1; s_toks[tid] = -1; s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_gu = (int)(meta.x & 0xFFu);
    const int blocks = hidden >> 7;
    const int n_k64 = hidden >> 6;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * (size_t)(8 * b_gu);
    const size_t mat_bytes  = pack_bytes + (size_t)inter * 4u;
    const uint8_t* w1_p = base;
    const float*   w1_r = (const float*)(w1_p + pack_bytes);
    const uint8_t* w3_p = base + mat_bytes;
    const float*   w3_r = (const float*)(w3_p + pack_bytes);

    const int n_base = blockIdx.x * 64;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int m_warp_base = (warp >> 2) * 32;
    const int n_warp_base = (warp & 3) << 4;
    const int t128 = tid & 127;
    const int r_loc = t128 >> 1;
    const int sub   = t128 & 1;

    float ag[2][2][4] = {};
    float au[2][2][4] = {};

    for (int k64 = 0; k64 < n_k64; ++k64) {
        #pragma unroll
        for (int r_step = 0; r_step < 64; r_step += 32) {
            const int a_row = r_step + (tid >> 3);
            const int a_col = (tid & 7) << 3;
            const int tok = s_toks[a_row];
            uint4* a_dst = (uint4*)(s_A + a_row * 72 + a_col);
            if (tok >= 0) {
                const float4* src4a = (const float4*)(x_rot + (size_t)tok * (size_t)hidden + (size_t)(k64 << 6) + (size_t)a_col);
                float4 v0 = src4a[0], v1 = src4a[1];
                *a_dst = make_uint4(
                    fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                    fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
            } else {
                *a_dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 128) {
            fq15_qtip_apex_decode_sub32_to_bf16(s_lut, w1_p, w1_r, s_B0 + r_loc * 72 + (sub << 5), n_base + r_loc, inter, (k64 << 1) + sub, blocks, b_gu);
        } else {
            fq15_qtip_apex_decode_sub32_to_bf16(s_lut, w3_p, w3_r, s_B1 + r_loc * 72 + (sub << 5), n_base + r_loc, inter, (k64 << 1) + sub, blocks, b_gu);
        }
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B0, n_warp_base + ni * 8, group_id, tid_in_group, ag[mi][ni]);
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B1, n_warp_base + ni * 8, group_id, tid_in_group, au[mi][ni]);
            }
        __syncthreads();
    }

    auto emit = [&](int r, int c, float g_val, float u_val) {
        if (r < m_cnt && c < inter) {
            float g = fminf(g_val, swiglu_limit);
            float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
            float v = ((g / (1.0f + expf(-g))) * u) * s_rw[r];
            h_out[(size_t)s_picks[r] * (size_t)inter + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_warp_base + mi * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n_base + n_warp_base + ni * 8 + (tid_in_group << 1);
            emit(r0, c0,     ag[mi][ni][0], au[mi][ni][0]);
            emit(r0, c0 + 1, ag[mi][ni][1], au[mi][ni][1]);
            emit(r1, c0,     ag[mi][ni][2], au[mi][ni][2]);
            emit(r1, c0 + 1, ag[mi][ni][3], au[mi][ni][3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex_tc64_down_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden,
    int inter)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_apex[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_apex;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint16_t* s_A  = (uint16_t*)(smem_apex + 16384);
    uint16_t* s_B0 = s_A  + 64 * 72;
    uint16_t* s_B1 = s_B0 + 64 * 72;

    __shared__ int32_t s_picks[64];
    if (tid < 64) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_dn = (int)((meta.x >> 8) & 0xFFu);
    const int i_blocks = inter >> 7;
    const int n_k64 = inter >> 6;
    const size_t w2_pack_bytes = (size_t)hidden * (size_t)i_blocks * (size_t)(8 * b_dn);
    const uint8_t* w2_p = base + (size_t)meta.y;
    const float*   w2_r = (const float*)(w2_p + w2_pack_bytes);

    const int n_base = blockIdx.x * 128;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int m_warp_base = (warp >> 2) * 32;
    const int n_warp_base = (warp & 3) << 4;
    const int t128 = tid & 127;
    const int r_loc = t128 >> 1;
    const int sub   = t128 & 1;

    float acc0[2][2][4] = {};
    float acc1[2][2][4] = {};

    for (int k64 = 0; k64 < n_k64; ++k64) {
        #pragma unroll
        for (int r_step = 0; r_step < 64; r_step += 32) {
            const int a_row = r_step + (tid >> 3);
            const int a_col = (tid & 7) << 3;
            const int pick = s_picks[a_row];
            uint4* a_dst = (uint4*)(s_A + a_row * 72 + a_col);
            if (pick >= 0) {
                const float4* src4a = (const float4*)(h_rot + (size_t)pick * (size_t)inter + (size_t)(k64 << 6) + (size_t)a_col);
                float4 v0 = src4a[0], v1 = src4a[1];
                *a_dst = make_uint4(
                    fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                    fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
            } else {
                *a_dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 128) {
            fq15_qtip_apex_decode_sub32_to_bf16(s_lut, w2_p, w2_r, s_B0 + r_loc * 72 + (sub << 5), n_base + r_loc,      hidden, (k64 << 1) + sub, i_blocks, b_dn);
        } else {
            fq15_qtip_apex_decode_sub32_to_bf16(s_lut, w2_p, w2_r, s_B1 + r_loc * 72 + (sub << 5), n_base + 64 + r_loc, hidden, (k64 << 1) + sub, i_blocks, b_dn);
        }
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B0, n_warp_base + ni * 8, group_id, tid_in_group, acc0[mi][ni]);
                fq15_mma_k64_tile(s_A + (m_warp_base + mi * 16) * 72, s_B1, n_warp_base + ni * 8, group_id, tid_in_group, acc1[mi][ni]);
            }
        __syncthreads();
    }

    auto emit = [&](int r, int c, float v) {
        if (r < m_cnt && c < hidden) {
            down_picks[(size_t)s_picks[r] * (size_t)hidden + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_warp_base + mi * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n_base + n_warp_base + ni * 8 + (tid_in_group << 1);
            emit(r0, c0,      acc0[mi][ni][0]); emit(r0, c0 + 1,  acc0[mi][ni][1]);
            emit(r1, c0,      acc0[mi][ni][2]); emit(r1, c0 + 1,  acc0[mi][ni][3]);
            emit(r0, c0 + 64, acc1[mi][ni][0]); emit(r0, c0 + 65, acc1[mi][ni][1]);
            emit(r1, c0 + 64, acc1[mi][ni][2]); emit(r1, c0 + 65, acc1[mi][ni][3]);
        }
    }
}

// ===========================================================================
// 8. QTIPA002 Coalesced uint2-Plane Kernels (B in {2..7}, 0% pruning)
//    Matrix [N, K] layout: uint2[N/32][K/128][B][32] + float rscale[N].
//    Every warp reads 32 contiguous rows = 256 B LDG.64 (227-231 GB/s on GB10).
//    `st_hi` carries in a register across blk = 0..blocks-1 (zero boundary re-reads).
// ===========================================================================
__device__ __forceinline__ void fq15_a2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    uint32_t s = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void fq15_a2_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    uint32_t s = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
}

__device__ __forceinline__ void fq15_a2_mma_m16n8k16_bf16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, float (&c)[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Grid: (16, 1, 1), Block: (256, 1, 1). Precomputes 16 KB `bf16x2[4096]` LUT from 1 KB `lut256`.
extern "C" __global__ void fq15_qtip_build_lut4096_bf16x2_sm121(
    const uint32_t* __restrict__ lut256,
    uint32_t*       __restrict__ lut4096_bf16)
{
    __shared__ float2 s_lut[256];
    const int tid = threadIdx.x;
    if (tid < 256) fq15_load_qtip_lut_f2(lut256, s_lut, tid);
    __syncthreads();
    for (int st = blockIdx.x * blockDim.x + tid; st < 4096; st += gridDim.x * blockDim.x) {
        float2 v = fq15_qtip_hyb2048_decode((uint32_t)st, s_lut);
        lut4096_bf16[st] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
    }
}

// Grid: (16, 1, 1), Block: (256, 1, 1). Converts a direct 16 KB `f16x2[4096]` LUT to `bf16x2[4096]`.
extern "C" __global__ void fq15_qtip_convert_lut4096_f16_to_bf16x2_sm121(
    const uint32_t* __restrict__ lut4096_f16,
    uint32_t*       __restrict__ lut4096_bf16)
{
    for (int st = blockIdx.x * blockDim.x + threadIdx.x; st < 4096; st += gridDim.x * blockDim.x) {
        float2 v = fq15_u32_f16x2_to_f32x2(lut4096_f16[st]);
        lut4096_bf16[st] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
    }
}

template <int B>
__device__ __forceinline__ void fq15_apex2_load_blk_words(
    const uint2* __restrict__ wv2,
    int t32, int lane, int blk, int blocks,
    uint32_t* ws)
{
    const uint2* pb = wv2 + (((size_t)t32 * (size_t)blocks + (size_t)blk) * (size_t)B) * 32u + lane;
    #pragma unroll
    for (int p = 0; p < B; ++p) {
        uint2 v = pb[(size_t)p * 32u];
        ws[2 * p + 0] = v.x;
        ws[2 * p + 1] = v.y;
    }
}

__device__ __forceinline__ void fq15_apex2_load_blk_dyn(
    int bits,
    const uint2* __restrict__ wv2,
    int t32, int lane, int blk, int blocks,
    uint32_t* ws)
{
    switch (bits) {
        case 1: fq15_apex2_load_blk_words<1>(wv2, t32, lane, blk, blocks, ws); break;
        case 2: fq15_apex2_load_blk_words<2>(wv2, t32, lane, blk, blocks, ws); break;
        case 3: fq15_apex2_load_blk_words<3>(wv2, t32, lane, blk, blocks, ws); break;
        case 4: fq15_apex2_load_blk_words<4>(wv2, t32, lane, blk, blocks, ws); break;
        case 5: fq15_apex2_load_blk_words<5>(wv2, t32, lane, blk, blocks, ws); break;
        case 6: fq15_apex2_load_blk_words<6>(wv2, t32, lane, blk, blocks, ws); break;
        default: fq15_apex2_load_blk_words<7>(wv2, t32, lane, blk, blocks, ws); break;
    }
}

template <int B>
__device__ __forceinline__ void fq15_apex2_decode_q32_bf16(
    const uint32_t* __restrict__ s_lut_bf16,
    const uint32_t* ws,
    int q,
    uint32_t& st,
    uint16_t* dst32)
{
    uint4* d4 = (uint4*)dst32;
    if constexpr (B == 1) {
        uint32_t gv = ws[q >> 1] >> ((q & 1) << 4);
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t o[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st = __funnelshift_r(st, gv, 1u); gv >>= 1;
                o[j] = s_lut_bf16[st >> 20];
            }
            d4[grp] = make_uint4(o[0], o[1], o[2], o[3]);
        }
    } else if constexpr (B == 2) {
        uint32_t gv = ws[q];
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t o[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st = __funnelshift_r(st, gv, 2u); gv >>= 2;
                o[j] = s_lut_bf16[st >> 20];
            }
            d4[grp] = make_uint4(o[0], o[1], o[2], o[3]);
        }
    } else if constexpr (B == 3) {
        uint32_t g2[2];
        if (q == 0)      { g2[0] = ws[0];                          g2[1] = (ws[0] >> 24) | (ws[1] << 8); }
        else if (q == 1) { g2[0] = (ws[1] >> 16) | (ws[2] << 16);  g2[1] = ws[2] >> 8; }
        else if (q == 2) { g2[0] = ws[3];                          g2[1] = (ws[3] >> 24) | (ws[4] << 8); }
        else             { g2[0] = (ws[4] >> 16) | (ws[5] << 16);  g2[1] = ws[5] >> 8; }
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t gv = g2[w];
            uint32_t o0[4], o1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { st = __funnelshift_r(st, gv, 3u); gv >>= 3; o0[j] = s_lut_bf16[st >> 20]; }
            #pragma unroll
            for (int j = 0; j < 4; ++j) { st = __funnelshift_r(st, gv, 3u); gv >>= 3; o1[j] = s_lut_bf16[st >> 20]; }
            d4[w * 2 + 0] = make_uint4(o0[0], o0[1], o0[2], o0[3]);
            d4[w * 2 + 1] = make_uint4(o1[0], o1[1], o1[2], o1[3]);
        }
    } else if constexpr (B == 4) {
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t gv = ws[q * 2 + w];
            uint32_t o0[4], o1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { st = __funnelshift_r(st, gv, 4u); gv >>= 4; o0[j] = s_lut_bf16[st >> 20]; }
            #pragma unroll
            for (int j = 0; j < 4; ++j) { st = __funnelshift_r(st, gv, 4u); gv >>= 4; o1[j] = s_lut_bf16[st >> 20]; }
            d4[w * 2 + 0] = make_uint4(o0[0], o0[1], o0[2], o0[3]);
            d4[w * 2 + 1] = make_uint4(o1[0], o1[1], o1[2], o1[3]);
        }
    } else {
        const int pair0 = q << 4;
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t o[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int bit_pos = (pair0 + (grp << 2) + j) * B;
                const int wi = bit_pos >> 5;
                const int sh = bit_pos & 31;
                uint32_t code = ws[wi] >> sh;
                if (sh > 32 - B) code |= ws[wi + 1] << (32 - sh);
                st = __funnelshift_r(st, code, (unsigned int)B);
                o[j] = s_lut_bf16[st >> 20];
            }
            d4[grp] = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
}

__device__ __forceinline__ void fq15_apex2_decode_q32_bf16_dyn(
    int bits,
    const uint32_t* __restrict__ s_lut_bf16,
    const uint32_t* ws,
    int q,
    uint32_t& st,
    uint16_t* dst32)
{
    switch (bits) {
        case 1: fq15_apex2_decode_q32_bf16<1>(s_lut_bf16, ws, q, st, dst32); break;
        case 2: fq15_apex2_decode_q32_bf16<2>(s_lut_bf16, ws, q, st, dst32); break;
        case 3: fq15_apex2_decode_q32_bf16<3>(s_lut_bf16, ws, q, st, dst32); break;
        case 4: fq15_apex2_decode_q32_bf16<4>(s_lut_bf16, ws, q, st, dst32); break;
        case 5: fq15_apex2_decode_q32_bf16<5>(s_lut_bf16, ws, q, st, dst32); break;
        case 6: fq15_apex2_decode_q32_bf16<6>(s_lut_bf16, ws, q, st, dst32); break;
        default: fq15_apex2_decode_q32_bf16<7>(s_lut_bf16, ws, q, st, dst32); break;
    }
}

template <int B>
__device__ __forceinline__ void fq15_apex2_dot_blk_f32(
    const uint32_t* __restrict__ s_lut,
    const uint2* __restrict__ wv2,
    int t32, int lane, int blk, int blocks,
    uint32_t& st,
    const uint32_t* __restrict__ s_x2,
    float& acc)
{
    uint32_t ws[2 * B];
    fq15_apex2_load_blk_words<B>(wv2, t32, lane, blk, blocks, ws);
    if constexpr (B == 1) {
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t gv = ws[w];
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                st = __funnelshift_r(st, gv, 1u); gv >>= 1;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st >> 20]);
                uint32_t xv = s_x2[(w << 5) + j];
                acc = fmaf(w2.x, __uint_as_float((xv & 0xFFFFu) << 16),
                      fmaf(w2.y, __uint_as_float(xv & 0xFFFF0000u), acc));
            }
        }
    } else if constexpr (B == 2) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t gv = ws[w];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                st = __funnelshift_r(st, gv, 2u); gv >>= 2;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st >> 20]);
                uint32_t xv = s_x2[(w << 4) + j];
                acc = fmaf(w2.x, __uint_as_float((xv & 0xFFFFu) << 16),
                      fmaf(w2.y, __uint_as_float(xv & 0xFFFF0000u), acc));
            }
        }
    } else if constexpr (B == 3) {
        uint32_t g8[8] = {
            ws[0], (ws[0] >> 24) | (ws[1] << 8), (ws[1] >> 16) | (ws[2] << 16), ws[2] >> 8,
            ws[3], (ws[3] >> 24) | (ws[4] << 8), (ws[4] >> 16) | (ws[5] << 16), ws[5] >> 8,
        };
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t gv = g8[w];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = __funnelshift_r(st, gv, 3u); gv >>= 3;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st >> 20]);
                uint32_t xv = s_x2[(w << 3) + j];
                acc = fmaf(w2.x, __uint_as_float((xv & 0xFFFFu) << 16),
                      fmaf(w2.y, __uint_as_float(xv & 0xFFFF0000u), acc));
            }
        }
    } else if constexpr (B == 4) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t gv = ws[w];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = __funnelshift_r(st, gv, 4u); gv >>= 4;
                float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st >> 20]);
                uint32_t xv = s_x2[(w << 3) + j];
                acc = fmaf(w2.x, __uint_as_float((xv & 0xFFFFu) << 16),
                      fmaf(w2.y, __uint_as_float(xv & 0xFFFF0000u), acc));
            }
        }
    } else {
        #pragma unroll 1
        for (int k = 0; k < 64; ++k) {
            const int bit_pos = k * B;
            const int wi = bit_pos >> 5;
            const int sh = bit_pos & 31;
            uint32_t code = ws[wi] >> sh;
            if (sh > 32 - B) code |= ws[wi + 1] << (32 - sh);
            st = __funnelshift_r(st, code, (unsigned int)B);
            float2 w2 = fq15_u32_f16x2_to_f32x2(s_lut[st >> 20]);
            uint32_t xv = s_x2[k];
            acc = fmaf(w2.x, __uint_as_float((xv & 0xFFFFu) << 16),
                  fmaf(w2.y, __uint_as_float(xv & 0xFFFF0000u), acc));
        }
    }
}

__device__ __forceinline__ void fq15_apex2_dot_blk_f32_dyn(
    int bits, const uint32_t* __restrict__ s_lut, const uint2* __restrict__ wv2,
    int t32, int lane, int blk, int blocks, uint32_t& st,
    const uint32_t* __restrict__ s_x2, float& acc)
{
    switch (bits) {
        case 1: fq15_apex2_dot_blk_f32<1>(s_lut, wv2, t32, lane, blk, blocks, st, s_x2, acc); break;
        case 2: fq15_apex2_dot_blk_f32<2>(s_lut, wv2, t32, lane, blk, blocks, st, s_x2, acc); break;
        case 3: fq15_apex2_dot_blk_f32<3>(s_lut, wv2, t32, lane, blk, blocks, st, s_x2, acc); break;
        case 4: fq15_apex2_dot_blk_f32<4>(s_lut, wv2, t32, lane, blk, blocks, st, s_x2, acc); break;
        case 5: fq15_apex2_dot_blk_f32<5>(s_lut, wv2, t32, lane, blk, blocks, st, s_x2, acc); break;
        case 6: fq15_apex2_dot_blk_f32<6>(s_lut, wv2, t32, lane, blk, blocks, st, s_x2, acc); break;
        default: fq15_apex2_dot_blk_f32<7>(s_lut, wv2, t32, lane, blk, blocks, st, s_x2, acc); break;
    }
}

__device__ __forceinline__ void fq15_a2_mma_k32_tile(
    const uint16_t* s_A, const uint16_t* s_B, int bn_off, int gid, int tig, float (&acc)[4])
{
    int lane = (gid << 2) | tig;
    int a_r = lane & 15, a_c = (lane >> 4) << 3;
    int b_r = lane & 7,  b_c = (lane >> 3) << 3;
    #pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        fq15_a2_ldmatrix_x4(a0, a1, a2, a3, s_A + a_r * 40 + kk + a_c);
        fq15_a2_ldmatrix_x2(b0, b1, s_B + (bn_off + b_r) * 40 + kk + b_c);
        fq15_a2_mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, acc);
    }
}

// 8A. Regime 1 (M=1 decode): 128 thr = 128 rows/CTA -> 18*6 = 108 CTAs gate_up, 40*6 = 240 CTAs down.
extern "C" __global__ __launch_bounds__(128, 4) void fq15_qtip_apex2_gate_up_d1_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int t, int top_k, int hidden, int inter, float swiglu_limit, int staged_mode)
{
    const int pick = blockIdx.y;
    const int tok = pick / top_k;
    if (tok >= t) return;
    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_a2;
    for (int i = tid; i < 1024; i += 128) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint32_t* s_x2 = (uint32_t*)(smem_a2 + 16384);

    const int ptr_idx = staged_mode ? pick : route_idx[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
    const uint2 meta = expert_meta[ptr_idx];
    const int b_gu = (int)(meta.x & 0xFFu);
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * (size_t)(8 * b_gu);
    const size_t mat_bytes = pack_bytes + (size_t)inter * 4u;
    const uint2* w1 = (const uint2*)base;
    const float* w1_r = (const float*)(base + pack_bytes);
    const uint2* w3 = (const uint2*)(base + mat_bytes);
    const float* w3_r = (const float*)(base + mat_bytes + pack_bytes);

    const int row = blockIdx.x * 128 + tid;
    const int t32 = row >> 5;
    const int lane = tid & 31;
    const float* x_tok = x_rot + (size_t)tok * (size_t)hidden;
    float ag = 0.0f, au = 0.0f;
    uint32_t st1 = 0u, st3 = 0u;

    for (int blk = 0; blk < blocks; ++blk) {
        if (tid < 64) {
            float2 v = *(const float2*)(x_tok + (size_t)(blk << 7) + (size_t)(tid << 1));
            s_x2[tid] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < inter) {
            fq15_apex2_dot_blk_f32_dyn(b_gu, s_lut, w1, t32, lane, blk, blocks, st1, s_x2, ag);
            fq15_apex2_dot_blk_f32_dyn(b_gu, s_lut, w3, t32, lane, blk, blocks, st3, s_x2, au);
        }
        __syncthreads();
    }
    if (row < inter) {
        float g = fminf(ag * w1_r[row], swiglu_limit);
        float u = fminf(fmaxf(au * w3_r[row], -swiglu_limit), swiglu_limit);
        float v = ((g / (1.0f + expf(-g))) * u) * route_w[pick];
        h_out[(size_t)pick * (size_t)inter + (size_t)row] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void fq15_qtip_apex2_down_picks_d1_sm121(
    const uint32_t* __restrict__ lut4096,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ route_idx,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int t, int top_k, int hidden, int inter, int staged_mode)
{
    const int pick = blockIdx.y;
    const int tok = pick / top_k;
    if (tok >= t) return;
    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_a2;
    for (int i = tid; i < 1024; i += 128) ((uint4*)s_lut)[i] = ((const uint4*)lut4096)[i];
    uint32_t* s_h2 = (uint32_t*)(smem_a2 + 16384);

    const int ptr_idx = staged_mode ? pick : route_idx[pick];
    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[ptr_idx];
    const uint2 meta = expert_meta[ptr_idx];
    const int b_dn = (int)((meta.x >> 8) & 0xFFu);
    const int i_blocks = inter >> 7;
    const size_t pack_bytes = (size_t)hidden * (size_t)i_blocks * (size_t)(8 * b_dn);
    const uint8_t* w2_b = base + (size_t)meta.y;
    const uint2* w2 = (const uint2*)w2_b;
    const float* w2_r = (const float*)(w2_b + pack_bytes);

    const int row = blockIdx.x * 128 + tid;
    const int t32 = row >> 5;
    const int lane = tid & 31;
    const float* h_p = h_rot + (size_t)pick * (size_t)inter;
    float acc = 0.0f;
    uint32_t st = 0u;

    for (int blk = 0; blk < i_blocks; ++blk) {
        if (tid < 64) {
            float2 v = *(const float2*)(h_p + (size_t)(blk << 7) + (size_t)(tid << 1));
            s_h2[tid] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < hidden) {
            fq15_apex2_dot_blk_f32_dyn(b_dn, s_lut, w2, t32, lane, blk, i_blocks, st, s_h2, acc);
        }
        __syncthreads();
    }
    if (row < hidden) {
        down_picks[(size_t)pick * (size_t)hidden + (size_t)row] =
            fq15_bf16_to_f32(fq15_f32_to_bf16_rn(acc * w2_r[row]));
    }
}

// 8B. Regime 2A (m_cnt in [1..=4], M=2..16 verify & batched decode):
//     Coalesced uint2-plane + s_lut f16x2 + BF16 s_x2 + F32 accum (zero FP16 overflow, 0 spills).
template <int B, int M_ACC>
__device__ __forceinline__ void fq15_apex2_dot_blk_f32m(
    const uint32_t* __restrict__ s_lut_f16,
    const uint2* __restrict__ wv2,
    int t32, int lane, int blk, int blocks,
    uint32_t& st,
    const uint32_t* __restrict__ s_x2_bf16,
    float (&af)[M_ACC])
{
    uint32_t ws[2 * B];
    fq15_apex2_load_blk_words<B>(wv2, t32, lane, blk, blocks, ws);
    auto step = [&](uint32_t lu, int k) {
        float2 w = fq15_u32_f16x2_to_f32x2(lu);
        #pragma unroll
        for (int m = 0; m < M_ACC; ++m) {
            uint32_t xv = s_x2_bf16[m * 64 + k];
            af[m] = fmaf(w.x, __uint_as_float((xv & 0xFFFFu) << 16),
                    fmaf(w.y, __uint_as_float(xv & 0xFFFF0000u), af[m]));
        }
    };
    if constexpr (B == 1) {
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t gv = ws[w];
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                st = __funnelshift_r(st, gv, 1u); gv >>= 1;
                step(s_lut_f16[st >> 20], (w << 5) + j);
            }
        }
    } else if constexpr (B == 2) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t gv = ws[w];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                st = __funnelshift_r(st, gv, 2u); gv >>= 2;
                step(s_lut_f16[st >> 20], (w << 4) + j);
            }
        }
    } else if constexpr (B == 3) {
        uint32_t g8[8] = {
            ws[0], (ws[0] >> 24) | (ws[1] << 8), (ws[1] >> 16) | (ws[2] << 16), ws[2] >> 8,
            ws[3], (ws[3] >> 24) | (ws[4] << 8), (ws[4] >> 16) | (ws[5] << 16), ws[5] >> 8,
        };
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t gv = g8[w];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = __funnelshift_r(st, gv, 3u); gv >>= 3;
                step(s_lut_f16[st >> 20], (w << 3) + j);
            }
        }
    } else if constexpr (B == 4) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t gv = ws[w];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                st = __funnelshift_r(st, gv, 4u); gv >>= 4;
                step(s_lut_f16[st >> 20], (w << 3) + j);
            }
        }
    } else {
        #pragma unroll 1
        for (int k = 0; k < 64; ++k) {
            const int bit_pos = k * B;
            const int wi = bit_pos >> 5;
            const int sh = bit_pos & 31;
            uint32_t code = ws[wi] >> sh;
            if (sh > 32 - B) code |= ws[wi + 1] << (32 - sh);
            st = __funnelshift_r(st, code, (unsigned int)B);
            step(s_lut_f16[st >> 20], k);
        }
    }
}

template <int M_ACC>
__device__ __forceinline__ void fq15_apex2_dot_blk_f32m_dyn(
    int bits, const uint32_t* __restrict__ s_lut_f16, const uint2* __restrict__ wv2,
    int t32, int lane, int blk, int blocks, uint32_t& st,
    const uint32_t* __restrict__ s_x2_bf16, float (&af)[M_ACC])
{
    switch (bits) {
        case 1: fq15_apex2_dot_blk_f32m<1, M_ACC>(s_lut_f16, wv2, t32, lane, blk, blocks, st, s_x2_bf16, af); break;
        case 2: fq15_apex2_dot_blk_f32m<2, M_ACC>(s_lut_f16, wv2, t32, lane, blk, blocks, st, s_x2_bf16, af); break;
        case 3: fq15_apex2_dot_blk_f32m<3, M_ACC>(s_lut_f16, wv2, t32, lane, blk, blocks, st, s_x2_bf16, af); break;
        case 4: fq15_apex2_dot_blk_f32m<4, M_ACC>(s_lut_f16, wv2, t32, lane, blk, blocks, st, s_x2_bf16, af); break;
        case 5: fq15_apex2_dot_blk_f32m<5, M_ACC>(s_lut_f16, wv2, t32, lane, blk, blocks, st, s_x2_bf16, af); break;
        case 6: fq15_apex2_dot_blk_f32m<6, M_ACC>(s_lut_f16, wv2, t32, lane, blk, blocks, st, s_x2_bf16, af); break;
        default: fq15_apex2_dot_blk_f32m<7, M_ACC>(s_lut_f16, wv2, t32, lane, blk, blocks, st, s_x2_bf16, af); break;
    }
}

template <int MIN_M, int M_CAP>
__device__ __forceinline__ void fq15_qtip_apex2_gate_up_var_impl(
    const uint32_t* __restrict__ lut4096_f16,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int m_cnt = tm[2];
    if (m_cnt < MIN_M || m_cnt > M_CAP) return;
    const int eid = tm[0], p_beg = tm[1];

    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_a2;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096_f16)[i];
    uint32_t* s_x2 = (uint32_t*)(smem_a2 + 16384);

    __shared__ int32_t s_picks[M_CAP], s_toks[M_CAP];
    __shared__ float   s_rw[M_CAP];
    if (tid < M_CAP) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p; s_toks[tid] = p / top_k; s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1; s_toks[tid] = 0; s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int bits = (int)(meta.x & 0xFFu);
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * (size_t)(8 * bits);
    const size_t mat_bytes = pack_bytes + (size_t)inter * 4u;
    const uint2* w1 = (const uint2*)base;
    const float* w1_r = (const float*)(base + pack_bytes);
    const uint2* w3 = (const uint2*)(base + mat_bytes);
    const float* w3_r = (const float*)(base + mat_bytes + pack_bytes);

    const int row = blockIdx.x * 256 + tid;
    const int t32 = row >> 5;
    const int lane = tid & 31;
    float ag[M_CAP] = {};
    float au[M_CAP] = {};
    uint32_t st1 = 0u, st3 = 0u;
    const int n_pairs = m_cnt << 6;

    for (int blk = 0; blk < blocks; ++blk) {
        for (int idx = tid; idx < n_pairs; idx += 256) {
            int m = idx >> 6, k = idx & 63;
            float2 v = *(const float2*)(x_rot + (size_t)s_toks[m] * (size_t)hidden + (size_t)(blk << 7) + (size_t)(k << 1));
            s_x2[idx] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < inter) {
            if (bits == 1) {
                fq15_apex2_dot_blk_f32m<1, M_CAP>(s_lut, w1, t32, lane, blk, blocks, st1, s_x2, ag);
                fq15_apex2_dot_blk_f32m<1, M_CAP>(s_lut, w3, t32, lane, blk, blocks, st3, s_x2, au);
            } else if (bits == 2) {
                fq15_apex2_dot_blk_f32m<2, M_CAP>(s_lut, w1, t32, lane, blk, blocks, st1, s_x2, ag);
                fq15_apex2_dot_blk_f32m<2, M_CAP>(s_lut, w3, t32, lane, blk, blocks, st3, s_x2, au);
            } else if (bits == 3) {
                fq15_apex2_dot_blk_f32m<3, M_CAP>(s_lut, w1, t32, lane, blk, blocks, st1, s_x2, ag);
                fq15_apex2_dot_blk_f32m<3, M_CAP>(s_lut, w3, t32, lane, blk, blocks, st3, s_x2, au);
            } else if (bits == 4) {
                fq15_apex2_dot_blk_f32m<4, M_CAP>(s_lut, w1, t32, lane, blk, blocks, st1, s_x2, ag);
                fq15_apex2_dot_blk_f32m<4, M_CAP>(s_lut, w3, t32, lane, blk, blocks, st3, s_x2, au);
            } else {
                fq15_apex2_dot_blk_f32m_dyn<M_CAP>(bits, s_lut, w1, t32, lane, blk, blocks, st1, s_x2, ag);
                fq15_apex2_dot_blk_f32m_dyn<M_CAP>(bits, s_lut, w3, t32, lane, blk, blocks, st3, s_x2, au);
            }
        }
        __syncthreads();
    }
    if (row < inter) {
        const float r1 = w1_r[row], r3 = w3_r[row];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < m_cnt) {
                float g = fminf(ag[m] * r1, swiglu_limit);
                float u = fminf(fmaxf(au[m] * r3, -swiglu_limit), swiglu_limit);
                float v = ((g / (1.0f + expf(-g))) * u) * s_rw[m];
                h_out[(size_t)s_picks[m] * (size_t)inter + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
            }
        }
    }
}

template <int MIN_M, int M_CAP>
__device__ __forceinline__ void fq15_qtip_apex2_down_var_impl(
    const uint32_t* __restrict__ lut4096_f16,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden, int inter)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int m_cnt = tm[2];
    if (m_cnt < MIN_M || m_cnt > M_CAP) return;
    const int eid = tm[0], p_beg = tm[1];

    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_a2;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096_f16)[i];
    uint32_t* s_h2 = (uint32_t*)(smem_a2 + 16384);

    __shared__ int32_t s_picks[M_CAP];
    if (tid < M_CAP) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_dn = (int)((meta.x >> 8) & 0xFFu);
    const int i_blocks = inter >> 7;
    const size_t pack_bytes = (size_t)hidden * (size_t)i_blocks * (size_t)(8 * b_dn);
    const uint8_t* w2_b = base + (size_t)meta.y;
    const uint2* w2 = (const uint2*)w2_b;
    const float* w2_r = (const float*)(w2_b + pack_bytes);

    const int row = blockIdx.x * 256 + tid;
    const int t32 = row >> 5;
    const int lane = tid & 31;
    float acc[M_CAP] = {};
    uint32_t st = 0u;
    const int n_pairs = m_cnt << 6;

    for (int blk = 0; blk < i_blocks; ++blk) {
        for (int idx = tid; idx < n_pairs; idx += 256) {
            int m = idx >> 6, k = idx & 63;
            float2 v = *(const float2*)(h_rot + (size_t)s_picks[m] * (size_t)inter + (size_t)(blk << 7) + (size_t)(k << 1));
            s_h2[idx] = fq15_f32x2_to_bf16x2_rn(v.x, v.y);
        }
        __syncthreads();
        if (row < hidden) {
            fq15_apex2_dot_blk_f32m_dyn<M_CAP>(b_dn, s_lut, w2, t32, lane, blk, i_blocks, st, s_h2, acc);
        }
        __syncthreads();
    }
    if (row < hidden) {
        const float r2 = w2_r[row];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < m_cnt) {
                down_picks[(size_t)s_picks[m] * (size_t)hidden + (size_t)row] =
                    fq15_bf16_to_f32(fq15_f32_to_bf16_rn(acc[m] * r2));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex2_gate_up_d4_sm121(
    const uint32_t* __restrict__ lut4096_f16, const uint64_t* __restrict__ expert_ptrs,
    const uint2* __restrict__ expert_meta, const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ tile_meta, const float* __restrict__ route_w,
    const float* __restrict__ x_rot, float* __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    fq15_qtip_apex2_gate_up_var_impl<1, 4>(lut4096_f16, expert_ptrs, expert_meta, sorted_picks, tile_meta, route_w, x_rot, h_out, top_k, hidden, inter, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex2_down_d4_sm121(
    const uint32_t* __restrict__ lut4096_f16, const uint64_t* __restrict__ expert_ptrs,
    const uint2* __restrict__ expert_meta, const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ tile_meta, const float* __restrict__ h_rot,
    float* __restrict__ down_picks, int hidden, int inter)
{
    fq15_qtip_apex2_down_var_impl<1, 4>(lut4096_f16, expert_ptrs, expert_meta, sorted_picks, tile_meta, h_rot, down_picks, hidden, inter);
}

// 8C. Regime 2B (m_cnt >= 5 verify) & Regime 3 (M=17..768 prefill):
//     QTIPA002 TC16 BN=128 BK=32 (38,144 B SMEM -> 2 CTAs/SM, ALL 256 thr decode).
template <int MIN_M>
__device__ __forceinline__ void fq15_qtip_apex2_tc16_k32_gate_up_impl(
    const uint32_t* __restrict__ lut4096_bf16,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int m_cnt = tm[2];
    if constexpr (MIN_M > 0) {
        if (m_cnt < MIN_M) return;
    }
    const int eid = tm[0], p_beg = tm[1];

    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_a2;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096_bf16)[i];
    uint16_t* s_A  = (uint16_t*)(smem_a2 + 16384);
    uint16_t* s_B0 = s_A + 16 * 40;
    uint16_t* s_B1 = s_B0 + 128 * 40;

    __shared__ int32_t s_picks[16], s_toks[16];
    __shared__ float   s_rw[16];
    if (tid < 16) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p; s_toks[tid] = p / top_k; s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1; s_toks[tid] = -1; s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_gu = (int)(meta.x & 0xFFu);
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * (size_t)(8 * b_gu);
    const size_t mat_bytes = pack_bytes + (size_t)inter * 4u;
    const uint2* w_v2 = (const uint2*)((tid < 128) ? base : (base + mat_bytes));
    const float* w1_r = (const float*)(base + pack_bytes);
    const float* w3_r = (const float*)(base + mat_bytes + pack_bytes);

    const int n_base = blockIdx.x * 128;
    const int r_sub = tid & 127;
    const int t32 = (n_base + r_sub) >> 5;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int bn_off = warp << 4;
    uint32_t st = 0u;
    float ag0[4] = {}, ag1[4] = {}, au0[4] = {}, au1[4] = {};

    for (int blk = 0; blk < blocks; ++blk) {
        uint32_t ws[14];
        if (n_base + r_sub < inter) fq15_apex2_load_blk_dyn(b_gu, w_v2, t32, lane, blk, blocks, ws);
        uint16_t* dst = ((tid < 128) ? s_B0 : s_B1) + r_sub * 40;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (tid < 64) {
                int a_row = tid >> 2, a_col = (tid & 3) << 3;
                int tok = s_toks[a_row];
                uint4* ad = (uint4*)(s_A + a_row * 40 + a_col);
                if (tok >= 0) {
                    const float4* s4 = (const float4*)(x_rot + (size_t)tok * (size_t)hidden + (size_t)(blk << 7) + (size_t)(q << 5) + (size_t)a_col);
                    float4 v0 = s4[0], v1 = s4[1];
                    *ad = make_uint4(
                        fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                        fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
                } else *ad = make_uint4(0u, 0u, 0u, 0u);
            }
            if (n_base + r_sub < inter) {
                fq15_apex2_decode_q32_bf16_dyn(b_gu, s_lut, ws, q, st, dst);
            } else {
                uint4* d4 = (uint4*)dst;
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
            }
            __syncthreads();
            fq15_a2_mma_k32_tile(s_A, s_B0, bn_off,     gid, tig, ag0);
            fq15_a2_mma_k32_tile(s_A, s_B0, bn_off + 8, gid, tig, ag1);
            fq15_a2_mma_k32_tile(s_A, s_B1, bn_off,     gid, tig, au0);
            fq15_a2_mma_k32_tile(s_A, s_B1, bn_off + 8, gid, tig, au1);
            __syncthreads();
        }
    }
    const int r0 = gid, r1 = gid + 8, c0 = n_base + bn_off + (tig << 1);
    auto emit = [&](int r, int c, float g_raw, float u_raw) {
        if (r < m_cnt && c < inter) {
            float g = fminf(g_raw * w1_r[c], swiglu_limit);
            float u = fminf(fmaxf(u_raw * w3_r[c], -swiglu_limit), swiglu_limit);
            float v = ((g / (1.0f + expf(-g))) * u) * s_rw[r];
            h_out[(size_t)s_picks[r] * (size_t)inter + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    emit(r0, c0,     ag0[0], au0[0]); emit(r0, c0 + 1, ag0[1], au0[1]);
    emit(r1, c0,     ag0[2], au0[2]); emit(r1, c0 + 1, ag0[3], au0[3]);
    emit(r0, c0 + 8, ag1[0], au1[0]); emit(r0, c0 + 9, ag1[1], au1[1]);
    emit(r1, c0 + 8, ag1[2], au1[2]); emit(r1, c0 + 9, ag1[3], au1[3]);
}

template <int MIN_M>
__device__ __forceinline__ void fq15_qtip_apex2_tc16_k32_down_impl(
    const uint32_t* __restrict__ lut4096_bf16,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden, int inter)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int m_cnt = tm[2];
    if constexpr (MIN_M > 0) {
        if (m_cnt < MIN_M) return;
    }
    const int eid = tm[0], p_beg = tm[1];

    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_a2;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096_bf16)[i];
    uint16_t* s_A  = (uint16_t*)(smem_a2 + 16384);
    uint16_t* s_B0 = s_A + 16 * 40;
    uint16_t* s_B1 = s_B0 + 64 * 40;

    __shared__ int32_t s_picks[16];
    if (tid < 16) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_dn = (int)((meta.x >> 8) & 0xFFu);
    const int i_blocks = inter >> 7;
    const size_t pack_bytes = (size_t)hidden * (size_t)i_blocks * (size_t)(8 * b_dn);
    const uint8_t* w2_b = base + (size_t)meta.y;
    const uint2* w2 = (const uint2*)w2_b;
    const float* w2_r = (const float*)(w2_b + pack_bytes);

    const int n_base = blockIdx.x * 128;
    const int r_sub = tid & 63;
    const int t32 = (n_base + tid) >> 5;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int bn_off = warp << 4;
    uint32_t st = 0u;
    float acc0[4] = {}, acc1[4] = {};

    for (int blk = 0; blk < i_blocks; ++blk) {
        uint32_t ws[14];
        if (tid < 128 && n_base + tid < hidden) fq15_apex2_load_blk_dyn(b_dn, w2, t32, lane, blk, i_blocks, ws);
        uint16_t* dst = ((tid < 64) ? s_B0 : s_B1) + r_sub * 40;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (tid < 64) {
                int a_row = tid >> 2, a_col = (tid & 3) << 3;
                int pick = s_picks[a_row];
                uint4* ad = (uint4*)(s_A + a_row * 40 + a_col);
                if (pick >= 0) {
                    const float4* s4 = (const float4*)(h_rot + (size_t)pick * (size_t)inter + (size_t)(blk << 7) + (size_t)(q << 5) + (size_t)a_col);
                    float4 v0 = s4[0], v1 = s4[1];
                    *ad = make_uint4(
                        fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                        fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
                } else *ad = make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < 128) {
                if (n_base + tid < hidden) {
                    fq15_apex2_decode_q32_bf16_dyn(b_dn, s_lut, ws, q, st, dst);
                } else {
                    uint4* d4 = (uint4*)dst;
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
                }
            }
            __syncthreads();
            const uint16_t* s_B = (bn_off < 64) ? s_B0 : s_B1;
            const int bo = bn_off & 63;
            fq15_a2_mma_k32_tile(s_A, s_B, bo,     gid, tig, acc0);
            fq15_a2_mma_k32_tile(s_A, s_B, bo + 8, gid, tig, acc1);
            __syncthreads();
        }
    }
    const int r0 = gid, r1 = gid + 8, c0 = n_base + bn_off + (tig << 1);
    auto emit = [&](int r, int c, float v) {
        if (r < m_cnt && c < hidden) {
            down_picks[(size_t)s_picks[r] * (size_t)hidden + (size_t)c] =
                fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v * w2_r[c]));
        }
    };
    emit(r0, c0,     acc0[0]); emit(r0, c0 + 1, acc0[1]);
    emit(r1, c0,     acc0[2]); emit(r1, c0 + 1, acc0[3]);
    emit(r0, c0 + 8, acc1[0]); emit(r0, c0 + 9, acc1[1]);
    emit(r1, c0 + 8, acc1[2]); emit(r1, c0 + 9, acc1[3]);
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex2_tc16_verify_gate_up_sm121(
    const uint32_t* __restrict__ lut4096_bf16, const uint64_t* __restrict__ expert_ptrs,
    const uint2* __restrict__ expert_meta, const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ tile_meta, const float* __restrict__ route_w,
    const float* __restrict__ x_rot, float* __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    fq15_qtip_apex2_tc16_k32_gate_up_impl<5>(lut4096_bf16, expert_ptrs, expert_meta, sorted_picks, tile_meta, route_w, x_rot, h_out, top_k, hidden, inter, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex2_tc16_verify_down_sm121(
    const uint32_t* __restrict__ lut4096_bf16, const uint64_t* __restrict__ expert_ptrs,
    const uint2* __restrict__ expert_meta, const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ tile_meta, const float* __restrict__ h_rot,
    float* __restrict__ down_picks, int hidden, int inter)
{
    fq15_qtip_apex2_tc16_k32_down_impl<5>(lut4096_bf16, expert_ptrs, expert_meta, sorted_picks, tile_meta, h_rot, down_picks, hidden, inter);
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex2_tc16_gate_up_sm121(
    const uint32_t* __restrict__ lut4096_bf16, const uint64_t* __restrict__ expert_ptrs,
    const uint2* __restrict__ expert_meta, const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ tile_meta, const float* __restrict__ route_w,
    const float* __restrict__ x_rot, float* __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    fq15_qtip_apex2_tc16_k32_gate_up_impl<0>(lut4096_bf16, expert_ptrs, expert_meta, sorted_picks, tile_meta, route_w, x_rot, h_out, top_k, hidden, inter, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex2_tc16_down_sm121(
    const uint32_t* __restrict__ lut4096_bf16, const uint64_t* __restrict__ expert_ptrs,
    const uint2* __restrict__ expert_meta, const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ tile_meta, const float* __restrict__ h_rot,
    float* __restrict__ down_picks, int hidden, int inter)
{
    fq15_qtip_apex2_tc16_k32_down_impl<0>(lut4096_bf16, expert_ptrs, expert_meta, sorted_picks, tile_meta, h_rot, down_picks, hidden, inter);
}

// 8D. Regime 4 (M > 768 long prefill): QTIPA002 TC64 BN=128 BK=32 (41,984 B SMEM -> 2 CTAs/SM).
extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex2_tc64_gate_up_sm121(
    const uint32_t* __restrict__ lut4096_bf16,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const float*    __restrict__ x_rot,
    float*          __restrict__ h_out,
    int top_k, int hidden, int inter, float swiglu_limit)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_a2;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096_bf16)[i];
    uint16_t* s_A  = (uint16_t*)(smem_a2 + 16384);
    uint16_t* s_B0 = s_A + 64 * 40;
    uint16_t* s_B1 = s_B0 + 128 * 40;

    __shared__ int32_t s_picks[64], s_toks[64];
    __shared__ float   s_rw[64];
    if (tid < 64) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            s_picks[tid] = p; s_toks[tid] = p / top_k; s_rw[tid] = route_w[p];
        } else {
            s_picks[tid] = -1; s_toks[tid] = -1; s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_gu = (int)(meta.x & 0xFFu);
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * (size_t)(8 * b_gu);
    const size_t mat_bytes = pack_bytes + (size_t)inter * 4u;
    const uint2* w_v2 = (const uint2*)((tid < 128) ? base : (base + mat_bytes));
    const float* w1_r = (const float*)(base + pack_bytes);
    const float* w3_r = (const float*)(base + mat_bytes + pack_bytes);

    const int n_base = blockIdx.x * 128;
    const int r_sub = tid & 127;
    const int t32 = (n_base + r_sub) >> 5;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int m_wb = (warp >> 1) * 16;
    const int n_wb = (warp & 1) * 64;
    uint32_t st = 0u;
    float ag[4][4] = {}, au[4][4] = {}, ag_hi[4][4] = {}, au_hi[4][4] = {};

    for (int blk = 0; blk < blocks; ++blk) {
        uint32_t ws[14];
        if (n_base + r_sub < inter) fq15_apex2_load_blk_dyn(b_gu, w_v2, t32, lane, blk, blocks, ws);
        uint16_t* dst = ((tid < 128) ? s_B0 : s_B1) + r_sub * 40;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int a_row = tid >> 2, a_col = (tid & 3) << 3;
            int tok = s_toks[a_row];
            uint4* ad = (uint4*)(s_A + a_row * 40 + a_col);
            if (tok >= 0) {
                const float4* s4 = (const float4*)(x_rot + (size_t)tok * (size_t)hidden + (size_t)(blk << 7) + (size_t)(q << 5) + (size_t)a_col);
                float4 v0 = s4[0], v1 = s4[1];
                *ad = make_uint4(
                    fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                    fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
            } else *ad = make_uint4(0u, 0u, 0u, 0u);
            if (n_base + r_sub < inter) {
                fq15_apex2_decode_q32_bf16_dyn(b_gu, s_lut, ws, q, st, dst);
            } else {
                uint4* d4 = (uint4*)dst;
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
            }
            __syncthreads();
            int a_r = lane & 15, a_c = (lane >> 4) << 3;
            int b_r = lane & 7,  b_c = (lane >> 3) << 3;
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                fq15_a2_ldmatrix_x4(a0, a1, a2, a3, s_A + (m_wb + a_r) * 40 + kk + a_c);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    fq15_a2_ldmatrix_x2(b0, b1, s_B0 + (n_wb + ni * 8 + b_r) * 40 + kk + b_c);
                    fq15_a2_mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, ag[ni]);
                    fq15_a2_ldmatrix_x2(b0, b1, s_B1 + (n_wb + ni * 8 + b_r) * 40 + kk + b_c);
                    fq15_a2_mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, au[ni]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    fq15_a2_ldmatrix_x2(b0, b1, s_B0 + (n_wb + 32 + ni * 8 + b_r) * 40 + kk + b_c);
                    fq15_a2_mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, ag_hi[ni]);
                    fq15_a2_ldmatrix_x2(b0, b1, s_B1 + (n_wb + 32 + ni * 8 + b_r) * 40 + kk + b_c);
                    fq15_a2_mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, au_hi[ni]);
                }
            }
            __syncthreads();
        }
    }
    auto emit = [&](int r, int c, float g_raw, float u_raw) {
        if (r < m_cnt && c < inter) {
            float g = fminf(g_raw * w1_r[c], swiglu_limit);
            float u = fminf(fmaxf(u_raw * w3_r[c], -swiglu_limit), swiglu_limit);
            float v = ((g / (1.0f + expf(-g))) * u) * s_rw[r];
            h_out[(size_t)s_picks[r] * (size_t)inter + (size_t)c] = fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v));
        }
    };
    const int r0 = m_wb + gid, r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = n_base + n_wb + ni * 8 + (tig << 1);
        emit(r0, c0,      ag[ni][0],    au[ni][0]);    emit(r0, c0 + 1,  ag[ni][1],    au[ni][1]);
        emit(r1, c0,      ag[ni][2],    au[ni][2]);    emit(r1, c0 + 1,  ag[ni][3],    au[ni][3]);
        emit(r0, c0 + 32, ag_hi[ni][0], au_hi[ni][0]); emit(r0, c0 + 33, ag_hi[ni][1], au_hi[ni][1]);
        emit(r1, c0 + 32, ag_hi[ni][2], au_hi[ni][2]); emit(r1, c0 + 33, ag_hi[ni][3], au_hi[ni][3]);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex2_tc64_down_sm121(
    const uint32_t* __restrict__ lut4096_bf16,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ h_rot,
    float*          __restrict__ down_picks,
    int hidden, int inter)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint32_t* s_lut = (uint32_t*)smem_a2;
    for (int i = tid; i < 1024; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096_bf16)[i];
    uint16_t* s_A  = (uint16_t*)(smem_a2 + 16384);
    uint16_t* s_B0 = s_A + 64 * 40;
    uint16_t* s_B1 = s_B0 + 64 * 40;

    __shared__ int32_t s_picks[64];
    if (tid < 64) s_picks[tid] = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_dn = (int)((meta.x >> 8) & 0xFFu);
    const int i_blocks = inter >> 7;
    const size_t pack_bytes = (size_t)hidden * (size_t)i_blocks * (size_t)(8 * b_dn);
    const uint8_t* w2_b = base + (size_t)meta.y;
    const uint2* w2 = (const uint2*)w2_b;
    const float* w2_r = (const float*)(w2_b + pack_bytes);

    const int n_base = blockIdx.x * 128;
    const int r_sub = tid & 63;
    const int t32 = (n_base + tid) >> 5;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int m_wb = (warp >> 1) * 16;
    const int n_wb = (warp & 1) * 64;
    uint32_t st = 0u;
    float acc[8][4] = {};

    for (int blk = 0; blk < i_blocks; ++blk) {
        uint32_t ws[14];
        if (tid < 128 && n_base + tid < hidden) fq15_apex2_load_blk_dyn(b_dn, w2, t32, lane, blk, i_blocks, ws);
        uint16_t* dst = ((tid < 64) ? s_B0 : s_B1) + r_sub * 40;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int a_row = tid >> 2, a_col = (tid & 3) << 3;
            int pick = s_picks[a_row];
            uint4* ad = (uint4*)(s_A + a_row * 40 + a_col);
            if (pick >= 0) {
                const float4* s4 = (const float4*)(h_rot + (size_t)pick * (size_t)inter + (size_t)(blk << 7) + (size_t)(q << 5) + (size_t)a_col);
                float4 v0 = s4[0], v1 = s4[1];
                *ad = make_uint4(
                    fq15_f32x2_to_bf16x2_rn(v0.x, v0.y), fq15_f32x2_to_bf16x2_rn(v0.z, v0.w),
                    fq15_f32x2_to_bf16x2_rn(v1.x, v1.y), fq15_f32x2_to_bf16x2_rn(v1.z, v1.w));
            } else *ad = make_uint4(0u, 0u, 0u, 0u);
            if (tid < 128) {
                if (n_base + tid < hidden) {
                    fq15_apex2_decode_q32_bf16_dyn(b_dn, s_lut, ws, q, st, dst);
                } else {
                    uint4* d4 = (uint4*)dst;
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
                }
            }
            __syncthreads();
            int a_r = lane & 15, a_c = (lane >> 4) << 3;
            int b_r = lane & 7,  b_c = (lane >> 3) << 3;
            const uint16_t* s_B = (n_wb == 0) ? s_B0 : s_B1;
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                fq15_a2_ldmatrix_x4(a0, a1, a2, a3, s_A + (m_wb + a_r) * 40 + kk + a_c);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    fq15_a2_ldmatrix_x2(b0, b1, s_B + (ni * 8 + b_r) * 40 + kk + b_c);
                    fq15_a2_mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, acc[ni]);
                }
            }
            __syncthreads();
        }
    }
    auto emit = [&](int r, int c, float v) {
        if (r < m_cnt && c < hidden) {
            down_picks[(size_t)s_picks[r] * (size_t)hidden + (size_t)c] =
                fq15_bf16_to_f32(fq15_f32_to_bf16_rn(v * w2_r[c]));
        }
    };
    const int r0 = m_wb + gid, r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = n_base + n_wb + ni * 8 + (tig << 1);
        emit(r0, c0,     acc[ni][0]); emit(r0, c0 + 1, acc[ni][1]);
        emit(r1, c0,     acc[ni][2]); emit(r1, c0 + 1, acc[ni][3]);
    }
}

// ===========================================================================
// 8E. Regime 4-FP8 (M > 768 long prefill): QTIPA002 E4M3 TC64 BK=64 STR=80
//     Uses SM121 `mma.sync.m16n8k32.f32.e4m3.e4m3.f32` (2x Tensor Core peak vs
//     BF16), 8 KiB `lut4096_e4m3`, warp-level empty-row skip (`m_wb < m_cnt`),
//     and BF16 outputs (`h_out` / `down_picks`) to halve activation bandwidth.
// ===========================================================================

__device__ __forceinline__ void fq15_a2_mma_m16n8k32_e4m3(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, float (&c)[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Grid: (1, 1, 1), Block: (256, 1, 1). Builds 8 KiB `e4m3x2[4096]` LUT and writes
// `inv_scale[0] = max(|lut256|) / 224.0f` (2x margin below E4M3 max 448).
extern "C" __global__ void fq15_qtip_build_lut4096_e4m3x2_sm121(
    const uint32_t* __restrict__ lut256,
    uint16_t*       __restrict__ lut4096_e4m3,
    float*          __restrict__ inv_scale_out)
{
    __shared__ float2 s_lut[256];
    __shared__ float  s_max[256];
    const int tid = threadIdx.x;
    fq15_load_qtip_lut_f2(lut256, s_lut, tid);
    float2 lv = s_lut[tid];
    s_max[tid] = fmaxf(fabsf(lv.x), fabsf(lv.y));
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
        __syncthreads();
    }
    const float wmax = fmaxf(s_max[0], 1e-6f);
    const float w_scale = 224.0f / wmax;
    if (tid == 0) inv_scale_out[0] = wmax / 224.0f;
    for (int st = tid; st < 4096; st += 256) {
        float2 v = fq15_qtip_hyb2048_decode((uint32_t)st, s_lut);
        lut4096_e4m3[st] = fq15_f32x2_to_e4m3x2_rn(v.x * w_scale, v.y * w_scale);
    }
}

// Grid: (1, 1, 1), Block: (256, 1, 1). Converts a direct 16 KiB `f16x2[4096]` LUT to `e4m3x2[4096]`
// and writes `inv_scale_out[0] = max(|lut4096|) / 224.0f` (2x margin below E4M3 max 448).
extern "C" __global__ void fq15_qtip_convert_lut4096_f16_to_e4m3x2_sm121(
    const uint32_t* __restrict__ lut4096_f16,
    uint16_t*       __restrict__ lut4096_e4m3,
    float*          __restrict__ inv_scale_out)
{
    __shared__ float s_max[256];
    const int tid = threadIdx.x;
    float local_max = 0.0f;
    for (int st = tid; st < 4096; st += 256) {
        float2 v = fq15_u32_f16x2_to_f32x2(lut4096_f16[st]);
        local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    s_max[tid] = local_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
        __syncthreads();
    }
    const float wmax = fmaxf(s_max[0], 1e-6f);
    const float w_scale = 224.0f / wmax;
    if (tid == 0) inv_scale_out[0] = wmax / 224.0f;
    for (int st = tid; st < 4096; st += 256) {
        float2 v = fq15_u32_f16x2_to_f32x2(lut4096_f16[st]);
        lut4096_e4m3[st] = fq15_f32x2_to_e4m3x2_rn(v.x * w_scale, v.y * w_scale);
    }
}

// Grid: (rows, 1, 1), Block: (256, 1, 1). Per-row F32 -> E4M3 + F32 scale.
extern "C" __global__ __launch_bounds__(256, 4) void fq15_quant_f32_to_e4m3_rows_sm121(
    const float* __restrict__ x_f32,
    uint8_t*     __restrict__ out_e4m3,
    float*       __restrict__ out_scale,
    int rows,
    int K)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* src = x_f32 + (size_t)row * (size_t)K;
    uint16_t* dst2 = (uint16_t*)(out_e4m3 + (size_t)row * (size_t)K);
    const int pairs = K >> 1;

    float amax = 0.0f;
    for (int i = tid; i < pairs; i += 256) {
        float2 v = ((const float2*)src)[i];
        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    __shared__ float s_red[8];
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
        s_red[0] = (m > 0.0f) ? (m / 224.0f) : 1.0f;
        out_scale[row] = s_red[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_red[0];
    for (int i = tid; i < pairs; i += 256) {
        float2 v = ((const float2*)src)[i];
        dst2[i] = fq15_f32x2_to_e4m3x2_rn(v.x * inv_sc, v.y * inv_sc);
    }
}

// Grid: (rows, 1, 1), Block: (256, 1, 1).
// Fused BF16 -> sign(suh) -> FWHT-1024 -> E4M3 + F32 scale, eliminating the FP32 `x_rot_dev`
// round-trip during `tc64_fp8` prefill. Exact same sign/FWHT/scale math as
// `fq15_fwht1024_bf16_to_f32_sm121` + `fq15_quant_f32_to_e4m3_rows_sm121`.
// Requires hidden % 1024 == 0, hidden <= 8192, and in_bf16 8B-aligned.
extern "C" __global__ __launch_bounds__(256, 4) void fq15_fwht1024_bf16_to_e4m3_rows_sm121(
    const uint16_t* __restrict__ in_bf16,
    const uint32_t* __restrict__ suh_bits,
    uint8_t*        __restrict__ out_e4m3,
    float*          __restrict__ out_scale,
    int rows,
    int hidden)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int n_blk = hidden >> 10; // 5 for hidden=5120 (<= 8)
    const size_t row_off = (size_t)row * (size_t)hidden;
    __shared__ float s[2][1024];
    __shared__ float s_red[8];

    float r0[8], r1[8], r2[8], r3[8];
    float amax = 0.0f;
    const float inv32 = 0.03125f;
    const unsigned mask = 0xffffffffu;

    for (int blk = 0; blk < n_blk; ++blk) {
        float* sb = s[blk & 1];
        const int col_base = blk << 10;
        const int idx0 = tid << 2;
        const uint2 raw = *reinterpret_cast<const uint2*>(
            in_bf16 + row_off + (size_t)(col_base + idx0)
        );
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f01 = __bfloat1622float2(b2[0]);
        const float2 f23 = __bfloat1622float2(b2[1]);
        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;

        if (suh_bits != nullptr) {
            const uint32_t word = suh_bits[(col_base + idx0) >> 5];
            const uint32_t sh = (uint32_t)((tid & 7) << 2);
            if ((word >> (sh + 0u)) & 1u) v0 = -v0;
            if ((word >> (sh + 1u)) & 1u) v1 = -v1;
            if ((word >> (sh + 2u)) & 1u) v2 = -v2;
            if ((word >> (sh + 3u)) & 1u) v3 = -v3;
        }

        // Stages 0..1 (strides 1, 2) in registers
        float a0 = v0 + v1; float a1 = v0 - v1;
        float a2 = v2 + v3; float a3 = v2 - v3;
        v0 = a0 + a2; v1 = a1 + a3;
        v2 = a0 - a2; v3 = a1 - a3;

        // Stages 2..6 (strides 4..64) across 32-lane warp via xor shuffle
        #pragma unroll
        for (int delta = 1; delta <= 16; delta <<= 1) {
            const bool upper = (lane & delta) != 0;
            float p0 = __shfl_xor_sync(mask, v0, delta);
            float p1 = __shfl_xor_sync(mask, v1, delta);
            float p2 = __shfl_xor_sync(mask, v2, delta);
            float p3 = __shfl_xor_sync(mask, v3, delta);
            v0 = upper ? (p0 - v0) : (v0 + p0);
            v1 = upper ? (p1 - v1) : (v1 + p1);
            v2 = upper ? (p2 - v2) : (v2 + p2);
            v3 = upper ? (p3 - v3) : (v3 + p3);
        }

        ((float4*)sb)[tid] = make_float4(v0, v1, v2, v3);
        __syncthreads();

        // Stage 7 (stride 128)
        {
            const int p0 = tid;
            const int i0a = ((p0 & ~127) << 1) | (p0 & 127);
            float x = sb[i0a], y = sb[i0a + 128];
            sb[i0a] = x + y; sb[i0a + 128] = x - y;

            const int p1 = tid + 256;
            const int i0b = ((p1 & ~127) << 1) | (p1 & 127);
            x = sb[i0b]; y = sb[i0b + 128];
            sb[i0b] = x + y; sb[i0b + 128] = x - y;
        }
        __syncthreads();

        // Stage 8 (stride 256)
        {
            float x = sb[tid], y = sb[tid + 256];
            sb[tid] = x + y; sb[tid + 256] = x - y;

            x = sb[tid + 512]; y = sb[tid + 768];
            sb[tid + 512] = x + y; sb[tid + 768] = x - y;
        }
        __syncthreads();

        // Stage 9 (stride 512) + 1/32 normalization, kept in registers
        {
            float x0 = sb[tid], y0 = sb[tid + 512];
            float o0 = (x0 + y0) * inv32; // +0..255
            float o2 = (x0 - y0) * inv32; // +512..767

            float x1 = sb[tid + 256], y1 = sb[tid + 768];
            float o1 = (x1 + y1) * inv32; // +256..511
            float o3 = (x1 - y1) * inv32; // +768..1023

            r0[blk] = o0;
            r1[blk] = o1;
            r2[blk] = o2;
            r3[blk] = o3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
        }
    }

    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    if (lane == 0) s_red[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
        s_red[0] = (m > 0.0f) ? (m / 224.0f) : 1.0f;
        out_scale[row] = s_red[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_red[0];

    for (int blk = 0; blk < n_blk; ++blk) {
        uint8_t* sb8 = reinterpret_cast<uint8_t*>(s[blk & 1]);
        const uint16_t e01 = fq15_f32x2_to_e4m3x2_rn(r0[blk] * inv_sc, r1[blk] * inv_sc);
        const uint16_t e23 = fq15_f32x2_to_e4m3x2_rn(r2[blk] * inv_sc, r3[blk] * inv_sc);
        sb8[tid]       = static_cast<uint8_t>(e01 & 0xFFu);
        sb8[tid + 256] = static_cast<uint8_t>(e01 >> 8);
        sb8[tid + 512] = static_cast<uint8_t>(e23 & 0xFFu);
        sb8[tid + 768] = static_cast<uint8_t>(e23 >> 8);
        __syncthreads();
        const size_t base = row_off + (size_t)(blk << 10);
        reinterpret_cast<uint32_t*>(out_e4m3 + base)[tid] =
            reinterpret_cast<const uint32_t*>(sb8)[tid];
    }
}

// Grid: (n_rows, 1, 1), Block: (128, 1, 1). Fused BF16 -> sign(svh) -> FWHT-256 -> E4M3 + F32 scale.
// Double-buffered SMEM removes the trailing per-block barrier; vectorized bf16x2 loads and
// warp-packed coalesced uint32_t E4M3 stores maximize bandwidth across 1M+ CTAs/chunk.
// Requires inter % 256 == 0 and inter <= 4096 (16 blocks x 2 floats in registers per thread).
extern "C" __global__ __launch_bounds__(128, 4) void fq15_fwht256_bf16_to_e4m3_rows_sm121(
    const uint16_t* __restrict__ h_bf16,
    const uint32_t* __restrict__ svh_bits,
    uint8_t*        __restrict__ out_e4m3,
    float*          __restrict__ out_scale,
    int n_rows,
    int inter)
{
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int n_blk = inter >> 8; // 9 for inter=2304
    const size_t row_off = (size_t)row * (size_t)inter;
    __shared__ float s[2][256];
    __shared__ float s_red[4];

    float r0[16], r1[16];
    float amax = 0.0f;
    const float inv16 = 0.0625f;
    const unsigned mask = 0xffffffffu;

    for (int blk = 0; blk < n_blk; ++blk) {
        float* sb = s[blk & 1];
        const int col_base = blk << 8;
        const int idx0 = tid << 1;
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(
            h_bf16 + row_off + (size_t)(col_base + idx0)
        );
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
        float v0 = f01.x, v1 = f01.y;
        if (svh_bits != nullptr) {
            const int j0 = col_base + idx0;
            const uint32_t word = svh_bits[j0 >> 5];
            const uint32_t sh = (uint32_t)(j0 & 31);
            if ((word >> sh) & 1u) v0 = -v0;
            if ((word >> (sh + 1u)) & 1u) v1 = -v1;
        }
        { float a = v0 + v1; float b = v0 - v1; v0 = a; v1 = b; }
        #pragma unroll
        for (int delta = 1; delta <= 16; delta <<= 1) {
            const bool upper = (lane & delta) != 0;
            float p0 = __shfl_xor_sync(mask, v0, delta);
            float p1 = __shfl_xor_sync(mask, v1, delta);
            v0 = upper ? (p0 - v0) : (v0 + p0);
            v1 = upper ? (p1 - v1) : (v1 + p1);
        }
        ((float2*)sb)[tid] = make_float2(v0, v1);
        __syncthreads();
        {
            const int i0 = ((tid & ~63) << 1) | (tid & 63);
            float x = sb[i0], y = sb[i0 + 64];
            sb[i0] = x + y; sb[i0 + 64] = x - y;
        }
        __syncthreads();
        float x = sb[tid], y = sb[tid + 128];
        float o0 = (x + y) * inv16;
        float o1 = (x - y) * inv16;
        r0[blk] = o0;
        r1[blk] = o1;
        amax = fmaxf(amax, fmaxf(fabsf(o0), fabsf(o1)));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    if (lane == 0) s_red[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        s_red[0] = (m > 0.0f) ? (m / 224.0f) : 1.0f;
        out_scale[row] = s_red[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_red[0];
    for (int blk = 0; blk < n_blk; ++blk) {
        const size_t base = row_off + (size_t)(blk << 8);
        const uint16_t e01 = fq15_f32x2_to_e4m3x2_rn(r0[blk] * inv_sc, r1[blk] * inv_sc);
        const uint32_t b0 = static_cast<uint32_t>(e01 & 0xFFu);
        const uint32_t b1 = static_cast<uint32_t>(e01 >> 8);
        const uint32_t p0 = b0
            | (__shfl_down_sync(mask, b0, 1) << 8)
            | (__shfl_down_sync(mask, b0, 2) << 16)
            | (__shfl_down_sync(mask, b0, 3) << 24);
        const uint32_t p1 = b1
            | (__shfl_down_sync(mask, b1, 1) << 8)
            | (__shfl_down_sync(mask, b1, 2) << 16)
            | (__shfl_down_sync(mask, b1, 3) << 24);
        if ((lane & 3) == 0) {
            *reinterpret_cast<uint32_t*>(out_e4m3 + base + (size_t)tid) = p0;
            *reinterpret_cast<uint32_t*>(out_e4m3 + base + (size_t)(tid + 128)) = p1;
        }
    }
}

// Deterministic top-K reduction: down_picks[t * top_k, hidden] bf16 -> out_bf16[t, hidden] bf16.
// When hidden % 8 == 0 and both pointers are 16B-aligned: vectorized uint4 (8 BF16s/thread),
// Grid: (ceil((hidden/8)/256), t, 1), Block: (256, 1, 1).
// Fallback otherwise: scalar 1 BF16/thread, Grid: (ceil(hidden/256), t, 1), Block: (256, 1, 1).
extern "C" __global__ void fq15_sum_down_bf16_sm121(
    const uint16_t* __restrict__ down_picks,
    uint16_t*       __restrict__ out_bf16,
    int t,
    int top_k,
    int hidden)
{
    const int tok = blockIdx.y;
    if (tok >= t) return;
    const int base = tok * top_k;
    if ((hidden & 7) == 0
        && ((((uintptr_t)down_picks | (uintptr_t)out_bf16) & 15u) == 0u)) {
        const int hidden8 = hidden >> 3;
        const int col8 = blockIdx.x * blockDim.x + threadIdx.x;
        if (col8 >= hidden8) return;
        const uint4* src8 = reinterpret_cast<const uint4*>(down_picks);
        uint4* dst8 = reinterpret_cast<uint4*>(out_bf16);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            const uint4 v = src8[(size_t)(base + s) * (size_t)hidden8 + (size_t)col8];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            const float2 f2 = __bfloat1622float2(b2[2]);
            const float2 f3 = __bfloat1622float2(b2[3]);
            s0 += f0.x; s1 += f0.y;
            s2 += f1.x; s3 += f1.y;
            s4 += f2.x; s5 += f2.y;
            s6 += f3.x; s7 += f3.y;
        }
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(s0, s1);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(s2, s3);
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(s4, s5);
        const __nv_bfloat162 o3 = __floats2bfloat162_rn(s6, s7);
        dst8[(size_t)tok * (size_t)hidden8 + (size_t)col8] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));
        return;
    }
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float sum = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        sum += fq15_bf16_to_f32(down_picks[(size_t)(base + s) * (size_t)hidden + (size_t)col]);
    }
    out_bf16[(size_t)tok * (size_t)hidden + (size_t)col] = fq15_f32_to_bf16_rn(sum);
}

template <int B>
__device__ __forceinline__ void fq15_apex2_decode_q32_e4m3_fast(
    const uint16_t* __restrict__ s_lut,
    const uint32_t* ws,
    int q,
    uint32_t& st,
    uint32_t* d2)
{
    if constexpr (B == 1) {
        uint32_t gv = ws[q >> 1] >> ((q & 1) << 4);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            st = __funnelshift_r(st, gv, 1u); gv >>= 1; uint32_t lo = s_lut[st >> 20];
            st = __funnelshift_r(st, gv, 1u); gv >>= 1; uint32_t hi = s_lut[st >> 20];
            d2[g] = lo | (hi << 16);
        }
    } else if constexpr (B == 2) {
        uint32_t gv = ws[q];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            st = __funnelshift_r(st, gv, 2u); gv >>= 2; uint32_t lo = s_lut[st >> 20];
            st = __funnelshift_r(st, gv, 2u); gv >>= 2; uint32_t hi = s_lut[st >> 20];
            d2[g] = lo | (hi << 16);
        }
    } else if constexpr (B == 3) {
        uint32_t g2[2];
        if (q == 0)      { g2[0] = ws[0];                          g2[1] = (ws[0] >> 24) | (ws[1] << 8); }
        else if (q == 1) { g2[0] = (ws[1] >> 16) | (ws[2] << 16);  g2[1] = ws[2] >> 8; }
        else if (q == 2) { g2[0] = ws[3];                          g2[1] = (ws[3] >> 24) | (ws[4] << 8); }
        else             { g2[0] = (ws[4] >> 16) | (ws[5] << 16);  g2[1] = ws[5] >> 8; }
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t gv = g2[w];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                st = __funnelshift_r(st, gv, 3u); gv >>= 3; uint32_t lo = s_lut[st >> 20];
                st = __funnelshift_r(st, gv, 3u); gv >>= 3; uint32_t hi = s_lut[st >> 20];
                d2[w * 4 + g] = lo | (hi << 16);
            }
        }
    } else if constexpr (B == 4) {
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t gv = ws[q * 2 + w];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                st = __funnelshift_r(st, gv, 4u); gv >>= 4; uint32_t lo = s_lut[st >> 20];
                st = __funnelshift_r(st, gv, 4u); gv >>= 4; uint32_t hi = s_lut[st >> 20];
                d2[w * 4 + g] = lo | (hi << 16);
            }
        }
    } else {
        const int pair0 = q << 4;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int bp0 = (pair0 + g * 2) * B, wi0 = bp0 >> 5, sh0 = bp0 & 31;
            uint32_t c0 = ws[wi0] >> sh0; if (sh0 > 32 - B) c0 |= ws[wi0 + 1] << (32 - sh0);
            st = __funnelshift_r(st, c0, (unsigned)B); uint32_t lo = s_lut[st >> 20];
            const int bp1 = (pair0 + g * 2 + 1) * B, wi1 = bp1 >> 5, sh1 = bp1 & 31;
            uint32_t c1 = ws[wi1] >> sh1; if (sh1 > 32 - B) c1 |= ws[wi1 + 1] << (32 - sh1);
            st = __funnelshift_r(st, c1, (unsigned)B); uint32_t hi = s_lut[st >> 20];
            d2[g] = lo | (hi << 16);
        }
    }
}

__device__ __forceinline__ void fq15_apex2_decode_q32_e4m3_dyn(
    int bits,
    const uint16_t* __restrict__ s_lut,
    const uint32_t* ws,
    int q,
    uint32_t& st,
    uint32_t* d2)
{
    switch (bits) {
        case 1: fq15_apex2_decode_q32_e4m3_fast<1>(s_lut, ws, q, st, d2); break;
        case 2: fq15_apex2_decode_q32_e4m3_fast<2>(s_lut, ws, q, st, d2); break;
        case 3: fq15_apex2_decode_q32_e4m3_fast<3>(s_lut, ws, q, st, d2); break;
        case 4: fq15_apex2_decode_q32_e4m3_fast<4>(s_lut, ws, q, st, d2); break;
        case 5: fq15_apex2_decode_q32_e4m3_fast<5>(s_lut, ws, q, st, d2); break;
        case 6: fq15_apex2_decode_q32_e4m3_fast<6>(s_lut, ws, q, st, d2); break;
        default: fq15_apex2_decode_q32_e4m3_fast<7>(s_lut, ws, q, st, d2); break;
    }
}

// SMEM = 8192 + (64 + 256) * 80 = 33,792 B (2 CTAs/SM, 0 spills, 126 regs).
extern "C" __global__ __launch_bounds__(256, 2) void fq15_qtip_apex2_tc64_fp8_gate_up_sm121(
    const uint16_t* __restrict__ lut4096_e4m3,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const float*    __restrict__ route_w,
    const uint8_t*  __restrict__ x_fp8,
    const float*    __restrict__ x_scale,
    uint16_t*       __restrict__ h_out_bf16,
    int top_k, int hidden, int inter, float swiglu_limit, float w_lut_inv_scale)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint16_t* s_lut = (uint16_t*)smem_a2;
    for (int i = tid; i < 512; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096_e4m3)[i];
    constexpr int STR = 80;
    uint8_t* s_A  = smem_a2 + 8192;
    uint8_t* s_B0 = s_A + 64 * STR;
    uint8_t* s_B1 = s_B0 + 128 * STR;

    __shared__ int32_t s_picks[64], s_toks[64];
    __shared__ float   s_rw[64], s_xs[64];
    if (tid < 64) {
        if (tid < m_cnt) {
            int p = sorted_picks[p_beg + tid];
            int tok = p / top_k;
            s_picks[tid] = p;
            s_toks[tid] = tok;
            s_rw[tid] = route_w[p];
            s_xs[tid] = x_scale[tok] * w_lut_inv_scale;
        } else {
            s_picks[tid] = -1; s_toks[tid] = -1; s_rw[tid] = 0.0f; s_xs[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_gu = (int)(meta.x & 0xFFu);
    const int blocks = hidden >> 7;
    const size_t pack_bytes = (size_t)inter * (size_t)blocks * (size_t)(8 * b_gu);
    const size_t mat_bytes = pack_bytes + (size_t)inter * 4u;
    const uint2* w_v2 = (const uint2*)((tid < 128) ? base : (base + mat_bytes));
    const float* w1_r = (const float*)(base + pack_bytes);
    const float* w3_r = (const float*)(base + mat_bytes + pack_bytes);

    const int n_base = blockIdx.x * 128;
    const int r_sub = tid & 127;
    const int t32 = (n_base + r_sub) >> 5;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int m_wb = (warp >> 1) * 16;
    const int n_wb = (warp & 1) * 64;
    const bool warp_active = (m_wb < m_cnt);
    uint32_t st = 0u;
    float ag[4][4] = {}, au[4][4] = {}, ag_hi[4][4] = {}, au_hi[4][4] = {};

    for (int blk = 0; blk < blocks; ++blk) {
        uint32_t ws[14];
        if (n_base + r_sub < inter) fq15_apex2_load_blk_dyn(b_gu, w_v2, t32, lane, blk, blocks, ws);
        uint32_t* dst = (uint32_t*)(((tid < 128) ? s_B0 : s_B1) + r_sub * STR);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a_row = tid >> 2, a_col = (tid & 3) << 4;
            int tok = s_toks[a_row];
            *(uint4*)(s_A + a_row * STR + a_col) = (tok >= 0)
                ? *(const uint4*)(x_fp8 + (size_t)tok * (size_t)hidden + (size_t)(blk << 7) + (size_t)(s << 6) + (size_t)a_col)
                : make_uint4(0u, 0u, 0u, 0u);
            if (n_base + r_sub < inter) {
                fq15_apex2_decode_q32_e4m3_dyn(b_gu, s_lut, ws, s * 2 + 0, st, dst);
                fq15_apex2_decode_q32_e4m3_dyn(b_gu, s_lut, ws, s * 2 + 1, st, dst + 8);
            } else {
                uint4* d4 = (uint4*)dst;
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
            }
            __syncthreads();
            if (warp_active) {
                int a_r = lane & 15, a_c = (lane >> 4) << 4;
                int b_r = lane & 7, b_c = ((lane >> 3) & 1) << 4;
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 32) {
                    uint32_t a0, a1, a2, a3;
                    uint32_t a_ptr = (uint32_t)__cvta_generic_to_shared(s_A + (m_wb + a_r) * STR + kk + a_c);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_ptr));
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        uint32_t b0, b1;
                        uint32_t bp0 = (uint32_t)__cvta_generic_to_shared(s_B0 + (n_wb + ni * 8 + b_r) * STR + kk + b_c);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bp0));
                        fq15_a2_mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, ag[ni]);
                        uint32_t bp1 = (uint32_t)__cvta_generic_to_shared(s_B1 + (n_wb + ni * 8 + b_r) * STR + kk + b_c);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bp1));
                        fq15_a2_mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, au[ni]);
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        uint32_t b0, b1;
                        uint32_t bp0 = (uint32_t)__cvta_generic_to_shared(s_B0 + (n_wb + 32 + ni * 8 + b_r) * STR + kk + b_c);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bp0));
                        fq15_a2_mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, ag_hi[ni]);
                        uint32_t bp1 = (uint32_t)__cvta_generic_to_shared(s_B1 + (n_wb + 32 + ni * 8 + b_r) * STR + kk + b_c);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bp1));
                        fq15_a2_mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, au_hi[ni]);
                    }
                }
            }
            __syncthreads();
        }
    }
    if (!warp_active) return;
    auto emit = [&](int r, int c, float g_raw, float u_raw) {
        if (r < m_cnt && c < inter) {
            float sc = s_xs[r];
            float g = fminf(g_raw * sc * w1_r[c], swiglu_limit);
            float u = fminf(fmaxf(u_raw * sc * w3_r[c], -swiglu_limit), swiglu_limit);
            float v = ((g / (1.0f + expf(-g))) * u) * s_rw[r];
            h_out_bf16[(size_t)s_picks[r] * (size_t)inter + (size_t)c] = fq15_f32_to_bf16_rn(v);
        }
    };
    const int r0 = m_wb + gid, r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = n_base + n_wb + ni * 8 + (tig << 1);
        emit(r0, c0,      ag[ni][0],    au[ni][0]);    emit(r0, c0 + 1,  ag[ni][1],    au[ni][1]);
        emit(r1, c0,      ag[ni][2],    au[ni][2]);    emit(r1, c0 + 1,  ag[ni][3],    au[ni][3]);
        emit(r0, c0 + 32, ag_hi[ni][0], au_hi[ni][0]); emit(r0, c0 + 33, ag_hi[ni][1], au_hi[ni][1]);
        emit(r1, c0 + 32, ag_hi[ni][2], au_hi[ni][2]); emit(r1, c0 + 33, ag_hi[ni][3], au_hi[ni][3]);
    }
}

// SMEM = 8192 + (64 + 128) * 80 = 23,552 B (3 CTAs/SM, 0 spills, 78 regs).
extern "C" __global__ __launch_bounds__(256, 3) void fq15_qtip_apex2_tc64_fp8_down_sm121(
    const uint16_t* __restrict__ lut4096_e4m3,
    const uint64_t* __restrict__ expert_ptrs,
    const uint2*    __restrict__ expert_meta,
    const int32_t*  __restrict__ sorted_picks,
    const int32_t*  __restrict__ tile_meta,
    const uint8_t*  __restrict__ h_fp8,
    const float*    __restrict__ h_scale,
    uint16_t*       __restrict__ down_picks_bf16,
    int hidden, int inter, float w_lut_inv_scale)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= tile_meta[0]) return;
    const int32_t* tm = tile_meta + 1 + (tile_id << 2);
    const int eid = tm[0], p_beg = tm[1], m_cnt = tm[2];

    extern __shared__ uint8_t smem_a2[];
    const int tid = threadIdx.x;
    uint16_t* s_lut = (uint16_t*)smem_a2;
    for (int i = tid; i < 512; i += 256) ((uint4*)s_lut)[i] = ((const uint4*)lut4096_e4m3)[i];
    constexpr int STR = 80;
    uint8_t* s_A  = smem_a2 + 8192;
    uint8_t* s_B0 = s_A + 64 * STR;
    uint8_t* s_B1 = s_B0 + 64 * STR;

    __shared__ int32_t s_picks[64];
    __shared__ float   s_hs[64];
    if (tid < 64) {
        int p = (tid < m_cnt) ? sorted_picks[p_beg + tid] : -1;
        s_picks[tid] = p;
        s_hs[tid] = (p >= 0) ? (h_scale[p] * w_lut_inv_scale) : 0.0f;
    }
    __syncthreads();

    const uint8_t* base = (const uint8_t*)(uintptr_t)expert_ptrs[eid];
    const uint2 meta = expert_meta[eid];
    const int b_dn = (int)((meta.x >> 8) & 0xFFu);
    const int i_blocks = inter >> 7;
    const size_t pack_bytes = (size_t)hidden * (size_t)i_blocks * (size_t)(8 * b_dn);
    const uint8_t* w2_b = base + (size_t)meta.y;
    const uint2* w2 = (const uint2*)w2_b;
    const float* w2_r = (const float*)(w2_b + pack_bytes);

    const int n_base = blockIdx.x * 128;
    const int r_sub = tid & 63;
    const int t32 = (n_base + tid) >> 5;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int m_wb = (warp >> 1) * 16;
    const int n_wb = (warp & 1) * 64;
    const bool warp_active = (m_wb < m_cnt);
    uint32_t st = 0u;
    float acc[8][4] = {};

    for (int blk = 0; blk < i_blocks; ++blk) {
        uint32_t ws[14];
        if (tid < 128 && n_base + tid < hidden) fq15_apex2_load_blk_dyn(b_dn, w2, t32, lane, blk, i_blocks, ws);
        uint32_t* dst = (uint32_t*)(((tid < 64) ? s_B0 : s_B1) + r_sub * STR);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a_row = tid >> 2, a_col = (tid & 3) << 4;
            int pick = s_picks[a_row];
            *(uint4*)(s_A + a_row * STR + a_col) = (pick >= 0)
                ? *(const uint4*)(h_fp8 + (size_t)pick * (size_t)inter + (size_t)(blk << 7) + (size_t)(s << 6) + (size_t)a_col)
                : make_uint4(0u, 0u, 0u, 0u);
            if (tid < 128) {
                if (n_base + tid < hidden) {
                    fq15_apex2_decode_q32_e4m3_dyn(b_dn, s_lut, ws, s * 2 + 0, st, dst);
                    fq15_apex2_decode_q32_e4m3_dyn(b_dn, s_lut, ws, s * 2 + 1, st, dst + 8);
                } else {
                    uint4* d4 = (uint4*)dst;
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
                }
            }
            __syncthreads();
            if (warp_active) {
                int a_r = lane & 15, a_c = (lane >> 4) << 4;
                int b_r = lane & 7, b_c = ((lane >> 3) & 1) << 4;
                const uint8_t* s_B = (n_wb == 0) ? s_B0 : s_B1;
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 32) {
                    uint32_t a0, a1, a2, a3;
                    uint32_t a_ptr = (uint32_t)__cvta_generic_to_shared(s_A + (m_wb + a_r) * STR + kk + a_c);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_ptr));
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        uint32_t b0, b1;
                        uint32_t bp = (uint32_t)__cvta_generic_to_shared(s_B + (ni * 8 + b_r) * STR + kk + b_c);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bp));
                        fq15_a2_mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, acc[ni]);
                    }
                }
            }
            __syncthreads();
        }
    }
    if (!warp_active) return;
    const int r0 = m_wb + gid, r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = n_base + n_wb + ni * 8 + (tig << 1);
        if (c0 < hidden) {
            if (r0 < m_cnt) down_picks_bf16[(size_t)s_picks[r0] * (size_t)hidden + (size_t)c0] =
                fq15_f32_to_bf16_rn(acc[ni][0] * s_hs[r0] * w2_r[c0]);
            if (r0 < m_cnt && c0 + 1 < hidden) down_picks_bf16[(size_t)s_picks[r0] * (size_t)hidden + (size_t)(c0 + 1)] =
                fq15_f32_to_bf16_rn(acc[ni][1] * s_hs[r0] * w2_r[c0 + 1]);
            if (r1 < m_cnt) down_picks_bf16[(size_t)s_picks[r1] * (size_t)hidden + (size_t)c0] =
                fq15_f32_to_bf16_rn(acc[ni][2] * s_hs[r1] * w2_r[c0]);
            if (r1 < m_cnt && c0 + 1 < hidden) down_picks_bf16[(size_t)s_picks[r1] * (size_t)hidden + (size_t)(c0 + 1)] =
                fq15_f32_to_bf16_rn(acc[ni][3] * s_hs[r1] * w2_r[c0 + 1]);
        }
    }
}
