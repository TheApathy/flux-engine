// SPDX-License-Identifier: AGPL-3.0-only
//
// D_4 / E_8 Nested Voronoi Lattice Quantization GEMV/GEMM Kernels (Theorem #11):
//   - D_4 (4D checkerboard): vectorized `uint32_t` loads (4 x int8 coordinates or
//     8 x 4-bit signed nibbles per load).
//   - E_8 = D_8 U (D_8 + 1/2 * 1_8): vectorized `uint64_t` loads (8 x int8 doubled
//     coordinates 2*v_i per load, scaled by 0.5 * group_scale).
// Self-contained sm_121a kernels with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace d4_e8_detail {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float s8_from_u32(uint32_t w, int byte_idx) {
    const int shift = 24 - byte_idx * 8;
    return static_cast<float>(static_cast<int32_t>(w << shift) >> 24);
}

__device__ __forceinline__ float s4_from_u32(uint32_t w, int nib_idx) {
    const int shift = 28 - nib_idx * 4;
    return static_cast<float>(static_cast<int32_t>(w << shift) >> 28);
}

} // namespace d4_e8_detail

// D_4 8-bit coordinate lattice GEMM/GEMV (vectorized `uint32_t` loads of 4 x int8 D4 coords).
//   X          : [M, K] BF16
//   W_d4_u32   : [N, K / 4] uint32_t (4 signed int8 coordinates per uint32_t)
//   W_scales   : [N, K / group_size] __half (group_size must be a multiple of 4, >= 4)
//   Y          : [M, N] BF16
// Grid: (N, M, 1)  Block: (128, 1, 1)
extern "C" __global__ void d4_lattice_gemm_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ W_d4_u32,
    const __half* __restrict__ W_scales,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int group_size
) {
    const unsigned int n = blockIdx.x;
    const unsigned int m = blockIdx.y;
    if (n >= N || m >= M || group_size < 4u || (group_size & 3u) != 0u ||
        K == 0u || (K & 3u) != 0u || (K % group_size) != 0u) return;

    const unsigned int tid = threadIdx.x; // 0..127 (4 warps)
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    const unsigned int k4 = K >> 2;
    const unsigned int grp4 = group_size >> 2;
    const unsigned int num_groups = K / group_size;

    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(m) * K;
    const uint32_t* w_row = W_d4_u32 + static_cast<unsigned long long>(n) * k4;
    const __half* s_row = W_scales + static_cast<unsigned long long>(n) * num_groups;

    float acc = 0.0f;
    for (unsigned int i = tid; i < k4; i += 128u) {
        const uint32_t pk = w_row[i];
        const float sc = __half2float(s_row[i / grp4]);
        const unsigned int k0 = i << 2;
        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_row + k0));
        const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_row + k0 + 2u));
        float gdot = x01.x * d4_e8_detail::s8_from_u32(pk, 0);
        gdot = fmaf(x01.y, d4_e8_detail::s8_from_u32(pk, 1), gdot);
        gdot = fmaf(x23.x, d4_e8_detail::s8_from_u32(pk, 2), gdot);
        gdot = fmaf(x23.y, d4_e8_detail::s8_from_u32(pk, 3), gdot);
        acc = fmaf(sc, gdot, acc);
    }

    acc = d4_e8_detail::warp_sum(acc);
    __shared__ float s_red[4];
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        Y[static_cast<unsigned long long>(m) * N + n] = __float2bfloat16_rn(total);
    }
}

// D_4 4-bit nibble-packed lattice GEMM/GEMV (vectorized `uint32_t` loads of 8 x int4 D4 coords).
//   X          : [M, K] BF16
//   W_d4_u32   : [N, K / 8] uint32_t (2 x D4 blocks = 8 signed 4-bit nibbles per uint32_t)
//   W_scales   : [N, K / group_size] __half (group_size must be a multiple of 8, >= 8)
//   Y          : [M, N] BF16
// Grid: (N, M, 1)  Block: (128, 1, 1)
extern "C" __global__ void d4_nibble_lattice_gemm_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ W_d4_u32,
    const __half* __restrict__ W_scales,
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

    const unsigned int k8 = K >> 3;
    const unsigned int grp8 = group_size >> 3;
    const unsigned int num_groups = K / group_size;

    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(m) * K;
    const uint32_t* w_row = W_d4_u32 + static_cast<unsigned long long>(n) * k8;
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
            gdot = fmaf(xf.x, d4_e8_detail::s4_from_u32(pk, 2 * j), gdot);
            gdot = fmaf(xf.y, d4_e8_detail::s4_from_u32(pk, 2 * j + 1), gdot);
        }
        acc = fmaf(sc, gdot, acc);
    }

    acc = d4_e8_detail::warp_sum(acc);
    __shared__ float s_red[4];
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        Y[static_cast<unsigned long long>(m) * N + n] = __float2bfloat16_rn(total);
    }
}

// E_8 Gosset lattice GEMM/GEMV (vectorized `uint64_t` loads of 8 x int8 doubled coords 2*v_i).
//   X          : [M, K] BF16
//   W_e8_u64   : [N, K / 8] uint64_t (8 x signed int8 doubled coords per uint64_t)
//   W_scales   : [N, K / group_size] __half (group_size must be a multiple of 8, >= 8)
//   Y          : [M, N] BF16
// Grid: (N, M, 1)  Block: (128, 1, 1)
extern "C" __global__ void e8_lattice_gemm_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint64_t* __restrict__ W_e8_u64,
    const __half* __restrict__ W_scales,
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

    const unsigned int k8 = K >> 3;
    const unsigned int grp8 = group_size >> 3;
    const unsigned int num_groups = K / group_size;

    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(m) * K;
    const uint64_t* w_row = W_e8_u64 + static_cast<unsigned long long>(n) * k8;
    const __half* s_row = W_scales + static_cast<unsigned long long>(n) * num_groups;

    float acc = 0.0f;
    for (unsigned int i = tid; i < k8; i += 128u) {
        const uint64_t pk64 = w_row[i];
        const uint32_t lo = static_cast<uint32_t>(pk64 & 0xFFFFFFFFull);
        const uint32_t hi = static_cast<uint32_t>(pk64 >> 32);
        const float sc = 0.5f * __half2float(s_row[i / grp8]);
        const unsigned int k0 = i << 3;
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k0);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(xb[0]);
        const float2 f1 = __bfloat1622float2(xb[1]);
        const float2 f2 = __bfloat1622float2(xb[2]);
        const float2 f3 = __bfloat1622float2(xb[3]);
        float gdot = f0.x * d4_e8_detail::s8_from_u32(lo, 0);
        gdot = fmaf(f0.y, d4_e8_detail::s8_from_u32(lo, 1), gdot);
        gdot = fmaf(f1.x, d4_e8_detail::s8_from_u32(lo, 2), gdot);
        gdot = fmaf(f1.y, d4_e8_detail::s8_from_u32(lo, 3), gdot);
        gdot = fmaf(f2.x, d4_e8_detail::s8_from_u32(hi, 0), gdot);
        gdot = fmaf(f2.y, d4_e8_detail::s8_from_u32(hi, 1), gdot);
        gdot = fmaf(f3.x, d4_e8_detail::s8_from_u32(hi, 2), gdot);
        gdot = fmaf(f3.y, d4_e8_detail::s8_from_u32(hi, 3), gdot);
        acc = fmaf(sc, gdot, acc);
    }

    acc = d4_e8_detail::warp_sum(acc);
    __shared__ float s_red[4];
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        Y[static_cast<unsigned long long>(m) * N + n] = __float2bfloat16_rn(total);
    }
}
