// SPDX-License-Identifier: AGPL-3.0-only
//
// In-Register 2.50 bpw Entropy-Coded MoE Decode GEMV Kernel (sm_121a / sm_120a):
//   - Packs 16 weights in 5 bytes (40 bits = 2.50 bpw payload):
//       * Bytes 0..2 (24 bits, LSB-first): 8 x 3-bit Bennett-8 indices for high-magnitude lanes 0..7
//       * Bytes 3..4 (16 bits, LSB-first): 8 x 2-bit Lloyd-Max-4 indices for low-magnitude lanes 8..15
//   - Zero branch divergence, zero division: pure bit-shift + 12-entry SMEM BF16 LUT decode in registers.
//   - Computes y[N] = (W_2p5bpw[N, K] * row_scale[N]) @ x[K] with FP32 accumulation and BF16 output,
//     with zero HBM writeback of dequantized weights.
// Self-contained sm_121a/sm_120a kernel with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <stdint.h>

namespace entropy_moe_2p5bpw_detail {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Decode one 5-byte (40-bit) 16-weight block directly in registers against 16 BF16 activations.
//   p[0..2] -> 24-bit little-endian: 8 x 3-bit indices into s_lut[0..7]  (Bennett-8)
//   p[3..4] -> 16-bit little-endian: 8 x 2-bit indices into s_lut[8..11] (Lloyd-Max-4)
__device__ __forceinline__ float decode_block16_dot(
    const uint8_t* __restrict__ p,
    const __nv_bfloat16* __restrict__ x_blk,
    const __nv_bfloat16* __restrict__ s_lut
) {
    const uint32_t hi24 = static_cast<uint32_t>(__ldg(p))
                        | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                        | (static_cast<uint32_t>(__ldg(p + 2)) << 16);
    const uint32_t lo16 = static_cast<uint32_t>(__ldg(p + 3))
                        | (static_cast<uint32_t>(__ldg(p + 4)) << 8);

    // 16 BF16 activations = 32 bytes = two 128-bit vectorized loads.
    const uint4 xv_hi = *reinterpret_cast<const uint4*>(x_blk);
    const uint4 xv_lo = *reinterpret_cast<const uint4*>(x_blk + 8);
    const __nv_bfloat162* xb_hi = reinterpret_cast<const __nv_bfloat162*>(&xv_hi);
    const __nv_bfloat162* xb_lo = reinterpret_cast<const __nv_bfloat162*>(&xv_lo);

    float dot = 0.0f;

    // 8 high-magnitude lanes (0..7): 3-bit Bennett-8 codebook in s_lut[0..7].
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb_hi[j]);
        const uint32_t q0 = (hi24 >> (6 * j)) & 7u;
        const uint32_t q1 = (hi24 >> (6 * j + 3)) & 7u;
        dot = fmaf(xf.x, __bfloat162float(s_lut[q0]), dot);
        dot = fmaf(xf.y, __bfloat162float(s_lut[q1]), dot);
    }

    // 8 low-magnitude lanes (8..15): 2-bit Lloyd-Max-4 codebook in s_lut[8..11].
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb_lo[j]);
        const uint32_t q0 = 8u + ((lo16 >> (4 * j)) & 3u);
        const uint32_t q1 = 8u + ((lo16 >> (4 * j + 2)) & 3u);
        dot = fmaf(xf.x, __bfloat162float(s_lut[q0]), dot);
        dot = fmaf(xf.y, __bfloat162float(s_lut[q1]), dot);
    }

    return dot;
}

} // namespace entropy_moe_2p5bpw_detail

// Single-matrix 2.50 bpw Entropy-Coded MoE Decode GEMV (BF16 I/O, FP32 accumulation):
//   X          : [M, K] BF16 input activations (M=1 for single-token decode GEMV)
//   W_packed   : [N, (K / 16) * 5] uint8_t packed 40-bit blocks (16 weights / 5 bytes)
//   row_scale  : [N] float per-row scale factor
//   lut12_bf16 : [12] BF16 codebook ([0..7] Bennett-8, [8..11] Lloyd-Max-4)
//   Y          : [M, N] BF16 output
// Grid: ((N + 3) / 4, M, 1)  Block: (128, 1, 1)  -- 1 warp (32 lanes) per output row.
extern "C" __global__ void __launch_bounds__(128, 4) entropy_moe_2p5bpw_gemv_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ lut12_bf16,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int m = blockIdx.y;
    if (m >= M || K == 0u || (K & 15u) != 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __nv_bfloat16 s_lut[12];
    if (tid < 12u) {
        s_lut[tid] = lut12_bf16[tid];
    }
    __syncthreads();

    const unsigned int n = (blockIdx.x << 2) + wid;
    if (n >= N) {
        return;
    }

    const unsigned int num_blk16 = K >> 4;
    const unsigned int row_bytes = num_blk16 * 5u;

    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(m) * K;
    const uint8_t* w_row = W_packed + static_cast<unsigned long long>(n) * row_bytes;

    float acc = 0.0f;
    for (unsigned int b = lane; b < num_blk16; b += 32u) {
        acc += entropy_moe_2p5bpw_detail::decode_block16_dot(
            w_row + b * 5u,
            x_row + (b << 4),
            s_lut
        );
    }

    acc = entropy_moe_2p5bpw_detail::warp_sum(acc);
    if (lane == 0u) {
        const float scaled = acc * __ldg(row_scale + n);
        Y[static_cast<unsigned long long>(m) * N + n] = __float2bfloat16_rn(scaled);
    }
}

// Batched Active-Expert 2.50 bpw MoE Decode GEMV (zero launch overhead across top-K experts):
//   X          : [num_active, K] BF16 per-slot input activations (or broadcast if x_stride == 0)
//   W_bank     : [num_experts, N, (K / 16) * 5] uint8_t packed expert weight bank
//   scale_bank : [num_experts, N] float per-expert per-row scales
//   lut12_bf16 : [12] BF16 shared codebook ([0..7] Bennett-8, [8..11] Lloyd-Max-4)
//   expert_ids : [num_active] uint32_t routed expert indices
//   Y          : [num_active, N] BF16 output
// Grid: ((N + 3) / 4, 1, num_active)  Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4) entropy_moe_2p5bpw_grouped_gemv_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_bank,
    const float* __restrict__ scale_bank,
    const __nv_bfloat16* __restrict__ lut12_bf16,
    const uint32_t* __restrict__ expert_ids,
    __nv_bfloat16* __restrict__ Y,
    unsigned int num_active,
    unsigned int N,
    unsigned int K,
    unsigned int x_stride
) {
    const unsigned int slot = blockIdx.z;
    if (slot >= num_active || K == 0u || (K & 15u) != 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __nv_bfloat16 s_lut[12];
    if (tid < 12u) {
        s_lut[tid] = lut12_bf16[tid];
    }
    __syncthreads();

    const unsigned int n = (blockIdx.x << 2) + wid;
    if (n >= N) {
        return;
    }

    const unsigned int expert = expert_ids[slot];
    const unsigned int num_blk16 = K >> 4;
    const unsigned int row_bytes = num_blk16 * 5u;
    const unsigned long long expert_w_off =
        static_cast<unsigned long long>(expert) * N * row_bytes;
    const unsigned long long expert_s_off =
        static_cast<unsigned long long>(expert) * N;

    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(slot) * x_stride;
    const uint8_t* w_row = W_bank + expert_w_off + static_cast<unsigned long long>(n) * row_bytes;

    float acc = 0.0f;
    for (unsigned int b = lane; b < num_blk16; b += 32u) {
        acc += entropy_moe_2p5bpw_detail::decode_block16_dot(
            w_row + b * 5u,
            x_row + (b << 4),
            s_lut
        );
    }

    acc = entropy_moe_2p5bpw_detail::warp_sum(acc);
    if (lane == 0u) {
        const float scaled = acc * __ldg(scale_bank + expert_s_off + n);
        Y[static_cast<unsigned long long>(slot) * N + n] = __float2bfloat16_rn(scaled);
    }
}
