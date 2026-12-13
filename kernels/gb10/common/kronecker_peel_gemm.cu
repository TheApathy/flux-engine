// SPDX-License-Identifier: AGPL-3.0-only
//
// Nearest Kronecker Product Decomposition GEMM Kernels (Theorem #19):
//   W ~= A \otimes B + Q(R), where A is [m1, n1] BF16, B is [m2, n2] BF16,
//   X is [M, n1 * n2] BF16, and Y is [M, m1 * m2] BF16.
//   Evaluates y = beta * y + vec(B * mat(x) * A^T) in two bandwidth-optimal stages:
//     1. `kronecker_peel_stage1_bf16`: tmp_t[m, j1, i2] = sum_{j2} B[i2, j2] * X[m, j1 * n2 + j2]
//     2. `kronecker_peel_stage2_add_bf16`: Y[m, i1 * m2 + i2] = beta * Y[...] + sum_{j1} A[i1, j1] * tmp_t[m, j1, i2]
// Self-contained sm_121a kernels with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <stdint.h>

namespace kronecker_detail {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

} // namespace kronecker_detail

// Stage 1: Compute tmp_t[M, n1, m2] = sum_{j2} X[M, j1, j2] * B[i2, j2].
//   X     : [M, n1 * n2] BF16
//   B     : [m2, n2] BF16
//   tmp_t : [M, n1 * m2] float32
// Grid: (n1 * m2, M, 1)  Block: (128, 1, 1)
extern "C" __global__ void kronecker_peel_stage1_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ tmp_t,
    unsigned int M,
    unsigned int n1,
    unsigned int m2,
    unsigned int n2
) {
    const unsigned int idx = blockIdx.x;
    const unsigned int m = blockIdx.y;
    const unsigned int total_t = n1 * m2;
    if (m >= M || idx >= total_t) return;

    const unsigned int j1 = idx / m2;
    const unsigned int i2 = idx % m2;
    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    const __nv_bfloat16* x_slice = X + static_cast<unsigned long long>(m) * (n1 * n2) +
                                   static_cast<unsigned long long>(j1) * n2;
    const __nv_bfloat16* b_row = B + static_cast<unsigned long long>(i2) * n2;

    float acc = 0.0f;
    for (unsigned int j2 = tid; j2 < n2; j2 += 128u) {
        acc = fmaf(__bfloat162float(x_slice[j2]), __bfloat162float(b_row[j2]), acc);
    }
    acc = kronecker_detail::warp_sum(acc);

    __shared__ float s_red[4];
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();

    if (tid == 0u) {
        tmp_t[static_cast<unsigned long long>(m) * total_t + idx] =
            s_red[0] + s_red[1] + s_red[2] + s_red[3];
    }
}

// Stage 2: Accumulate Y[M, m1 * m2] = beta * Y[M, m1 * m2] + sum_{j1} A[i1, j1] * tmp_t[M, j1, i2].
//   tmp_t : [M, n1 * m2] float32
//   A     : [m1, n1] BF16
//   Y     : [M, m1 * m2] BF16
// Grid: (((m1 * m2) + 255) / 256, M, 1)  Block: (256, 1, 1)
extern "C" __global__ void kronecker_peel_stage2_add_bf16(
    const float* __restrict__ tmp_t,
    const __nv_bfloat16* __restrict__ A,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int m1,
    unsigned int n1,
    unsigned int m2,
    float beta
) {
    const unsigned int out_idx = blockIdx.x * 256u + threadIdx.x;
    const unsigned int m = blockIdx.y;
    const unsigned int N = m1 * m2;
    if (m >= M || out_idx >= N) return;

    const unsigned int i1 = out_idx / m2;
    const unsigned int i2 = out_idx % m2;

    const float* t_base = tmp_t + static_cast<unsigned long long>(m) * (n1 * m2) + i2;
    const __nv_bfloat16* a_row = A + static_cast<unsigned long long>(i1) * n1;

    float acc = 0.0f;
    for (unsigned int j1 = 0u; j1 < n1; ++j1) {
        acc = fmaf(__bfloat162float(a_row[j1]), t_base[static_cast<unsigned long long>(j1) * m2], acc);
    }

    const unsigned long long y_idx = static_cast<unsigned long long>(m) * N + out_idx;
    if (beta != 0.0f) {
        acc = fmaf(beta, __bfloat162float(Y[y_idx]), acc);
    }
    Y[y_idx] = __float2bfloat16_rn(acc);
}
