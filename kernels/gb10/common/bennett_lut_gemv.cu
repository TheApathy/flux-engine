// SPDX-License-Identifier: AGPL-3.0-only
//
// Bennett-Optimal Per-Layer Empirical Lloyd-Max LUT GEMV Kernels (Theorem #12):
//   - Loads 16-entry FP16 codebook into exact 32-byte `__shared__ __half sCodebook[16]`.
//   - Supports 4-bit (16-entry) and 3-bit (8-entry, slots 0..7) packed weights.
// Self-contained sm_121a kernels with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace bennett_detail {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

} // namespace bennett_detail

// 4-bit Bennett LUT GEMV/GEMM with 32-byte `__shared__ __half sCodebook[16]`.
//   X           : [M, K] BF16
//   W_q4        : [N, K / 8] uint32_t (8 x 4-bit nibbles per uint32_t, LSB first)
//   W_scales    : [N, K / group_size] __half (group_size % 8 == 0)
//   lut16_fp16  : [16] __half per-layer Bennett codebook (32 bytes)
//   Y           : [M, N] BF16
// Grid: (N, M, 1)  Block: (128, 1, 1)
extern "C" __global__ void bennett_lut4_gemv_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ W_q4,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ lut16_fp16,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int group_size
) {
    const unsigned int n = blockIdx.x;
    const unsigned int m = blockIdx.y;
    if (n >= N || m >= M || group_size < 8u || (group_size & 7u) != 0u ||
        K == 0u || (K & 7u) != 0u || (K % group_size) != 0u) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __half sCodebook[16];
    if (tid < 16u) {
        sCodebook[tid] = lut16_fp16[tid];
    }
    __syncthreads();

    const unsigned int k8 = K >> 3;
    const unsigned int grp8 = group_size >> 3;
    const unsigned int num_groups = K / group_size;

    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(m) * K;
    const uint32_t* w_row = W_q4 + static_cast<unsigned long long>(n) * k8;
    const __half* s_row = W_scales + static_cast<unsigned long long>(n) * num_groups;

    float acc = 0.0f;
    for (unsigned int i = tid; i < k8; i += 128u) {
        const uint32_t pk = w_row[i];
        const float sc = __half2float(s_row[i / grp8]);
        const unsigned int k0 = i << 3;
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k0);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float gdot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xb[j]);
            const uint32_t q0 = (pk >> (8 * j)) & 0xFu;
            const uint32_t q1 = (pk >> (8 * j + 4)) & 0xFu;
            gdot = fmaf(xf.x, __half2float(sCodebook[q0]), gdot);
            gdot = fmaf(xf.y, __half2float(sCodebook[q1]), gdot);
        }
        acc = fmaf(sc, gdot, acc);
    }

    acc = bennett_detail::warp_sum(acc);
    __shared__ float s_red[4];
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        Y[static_cast<unsigned long long>(m) * N + n] = __float2bfloat16_rn(total);
    }
}

// 3-bit Bennett LUT GEMV/GEMM with 32-byte `__shared__ __half sCodebook[16]` (uses slots 0..7).
//   X           : [M, K] BF16
//   W_q3        : [N, K * 3 / 8] uint8_t (8 x 3-bit indices packed into 3 bytes, LSB first)
//   W_scales    : [N, K / group_size] __half (group_size % 8 == 0)
//   lut16_fp16  : [16] __half per-layer Bennett codebook (32 bytes)
//   Y           : [M, N] BF16
// Grid: (N, M, 1)  Block: (128, 1, 1)
extern "C" __global__ void bennett_lut3_gemv_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q3,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ lut16_fp16,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int group_size
) {
    const unsigned int n = blockIdx.x;
    const unsigned int m = blockIdx.y;
    if (n >= N || m >= M || group_size < 8u || (group_size & 7u) != 0u ||
        K == 0u || (K & 7u) != 0u || (K % group_size) != 0u) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __half sCodebook[16];
    if (tid < 16u) {
        sCodebook[tid] = lut16_fp16[tid];
    }
    __syncthreads();

    const unsigned int k8 = K >> 3;
    const unsigned int grp8 = group_size >> 3;
    const unsigned int num_groups = K / group_size;
    const unsigned int row_bytes = (K * 3u) >> 3;

    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(m) * K;
    const uint8_t* w_row = W_q3 + static_cast<unsigned long long>(n) * row_bytes;
    const __half* s_row = W_scales + static_cast<unsigned long long>(n) * num_groups;

    float acc = 0.0f;
    for (unsigned int i = tid; i < k8; i += 128u) {
        const uint8_t* p = w_row + i * 3u;
        const uint32_t bits24 = static_cast<uint32_t>(p[0]) |
                                (static_cast<uint32_t>(p[1]) << 8) |
                                (static_cast<uint32_t>(p[2]) << 16);
        const float sc = __half2float(s_row[i / grp8]);
        const unsigned int k0 = i << 3;
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k0);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float gdot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xb[j]);
            const uint32_t q0 = (bits24 >> (6 * j)) & 7u;
            const uint32_t q1 = (bits24 >> (6 * j + 3)) & 7u;
            gdot = fmaf(xf.x, __half2float(sCodebook[q0]), gdot);
            gdot = fmaf(xf.y, __half2float(sCodebook[q1]), gdot);
        }
        acc = fmaf(sc, gdot, acc);
    }

    acc = bennett_detail::warp_sum(acc);
    __shared__ float s_red[4];
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        Y[static_cast<unsigned long long>(m) * N + n] = __float2bfloat16_rn(total);
    }
}
