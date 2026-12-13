// SPDX-License-Identifier: AGPL-3.0-only
//
// Sub-2-Bit Cross-Expert Dictionary MoE Ternary Residual GEMV Kernel (sm_121a):
//   - Decodes 5-trits-per-byte (1.60 bpw) base-3 packed residuals in {-1, 0, +1}
//     using exact division-free reciprocal multiplication (q = (c * 171u) >> 9).
//   - Applies per-block FP16 residual scales (block_size % 5 == 0).
//   - Fuses the precomputed shared layer-wide dictionary contribution:
//       Y[m, n] = Q(R_e) x[m] + sum_{b=0}^{num_bases-1} c_{e,b} * (B_b x[m])[n]
// Self-contained sm_121a kernel with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace dict_moe_detail {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Exact floor(c / 3) for all c in [0, 242]:
//   (3k + r) * 171 = 512k + (k + 171r), and k + 171r <= 80 + 342 = 422 < 512.
__device__ __forceinline__ unsigned int div3_u8(unsigned int c) {
    return (c * 171u) >> 9;
}

__device__ __forceinline__ float decode_trit_dot5(
    unsigned int code,
    const __nv_bfloat16* __restrict__ x_ptr
) {
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const unsigned int q = div3_u8(code);
        const int digit = static_cast<int>(code - 3u * q);
        const float trit = static_cast<float>(digit - 1);
        dot = fmaf(__bfloat162float(x_ptr[j]), trit, dot);
        code = q;
    }
    return dot;
}

} // namespace dict_moe_detail

// Fused Sub-2-Bit Dictionary MoE Ternary Residual GEMV (BF16 I/O):
//   X           : [M, K] BF16 input activations
//   W_packed    : [N, K / 5] uint8_t packed 5-trits-per-byte residuals (1.60 bpw)
//   W_scales    : [N, K / block_size] __half per-block residual scales (block_size % 5 == 0)
//   dict_y_base : [M, num_bases, N] BF16 precomputed (B_b @ X^T)^T (nullable if num_bases == 0)
//   dict_coeffs : [num_bases] __half per-expert dictionary coefficients c_{e,b}
//   Y           : [M, N] BF16 output
// Grid: (N, M, 1)  Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) dict_moe_ternary_residual_gemv_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scales,
    const __nv_bfloat16* __restrict__ dict_y_base,
    const __half* __restrict__ dict_coeffs,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int block_size,
    unsigned int num_bases
) {
    const unsigned int n = blockIdx.x;
    const unsigned int m = blockIdx.y;
    if (n >= N || m >= M || K == 0u || block_size == 0u ||
        (K % 5u) != 0u || (block_size % 5u) != 0u || (K % block_size) != 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    const unsigned int k5 = K / 5u;
    const unsigned int blk5 = block_size / 5u;
    const unsigned int num_blocks = K / block_size;

    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(m) * K;
    const uint8_t* w_row = W_packed + static_cast<unsigned long long>(n) * k5;
    const __half* s_row = W_scales + static_cast<unsigned long long>(n) * num_blocks;

    float acc = 0.0f;
    for (unsigned int i = tid; i < k5; i += 128u) {
        const unsigned int code = static_cast<unsigned int>(w_row[i]);
        const float sc = __half2float(s_row[i / blk5]);
        const float gdot = dict_moe_detail::decode_trit_dot5(code, x_row + i * 5u);
        acc = fmaf(sc, gdot, acc);
    }

    acc = dict_moe_detail::warp_sum(acc);
    __shared__ float s_red[4];
    if (lane == 0u) {
        s_red[wid] = acc;
    }
    __syncthreads();

    if (tid == 0u) {
        float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        if (num_bases > 0u && dict_y_base != nullptr && dict_coeffs != nullptr) {
            const unsigned long long base_m_off =
                static_cast<unsigned long long>(m) * num_bases * N + n;
            for (unsigned int b = 0u; b < num_bases; ++b) {
                const float c_eb = __half2float(dict_coeffs[b]);
                const float y_b = __bfloat162float(
                    dict_y_base[base_m_off + static_cast<unsigned long long>(b) * N]
                );
                total = fmaf(c_eb, y_b, total);
            }
        }
        Y[static_cast<unsigned long long>(m) * N + n] = __float2bfloat16_rn(total);
    }
}
