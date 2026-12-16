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

    // Pass 2: quantize each 16-element group to E2M1 + u8 scale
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
        float bsc = bmax / 6.0f;
        uint8_t qsc = (uint8_t)fminf(fmaxf(rintf((bsc / row_sc) * 255.0f), 0.0f), 255.0f);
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

// Zero-SMEM, 8-warp coalesced NVFP4 GEMV for M=1..8 decode & DSpark verify.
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

// Dequantize block-16 NVFP4 [N, K] -> BF16 [N, K] for prefill when the source FP8 spine
// has been reclaimed (`ATLAS_DSV41_NVFP4_SPINE=1`).
// Grid: (ceil(K / 256), N, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_dequant_nvfp4_to_bf16_sm121(
    const uint8_t* __restrict__ w_e2m1,     // [N, K/2]
    const uint8_t* __restrict__ w_bscale,   // [N, K/16]
    const float*   __restrict__ w_rscale,   // [N]
    uint16_t*      __restrict__ out_bf16,   // [N, K]
    int N,
    int K)
{
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= K) return;
    const int g16 = K >> 4;
    const int g = col >> 4;
    const float sc = w_rscale[row] * (1.0f / 255.0f) * (float)w_bscale[(size_t)row * (size_t)g16 + (size_t)g];
    const uint8_t byte_val = w_e2m1[(size_t)row * (size_t)(K >> 1) + (size_t)(col >> 1)];
    const uint32_t nib = (col & 1) ? ((uint32_t)byte_val >> 4) : ((uint32_t)byte_val & 0xFu);
    out_bf16[(size_t)row * (size_t)K + (size_t)col] = fq15_f32_to_bf16_rn(dsv41_e2m1_nib_to_f32(nib) * sc);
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
