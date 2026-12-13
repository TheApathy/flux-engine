// SPDX-License-Identifier: AGPL-3.0-only
//
// Eckart-Young-Mirsky (EYM) Spike Peeling GEMM/GEMV Kernels (Theorem #2):
//   y = Q(R) x + U (V^T x)
// where U is [N, R] BF16, V^T is [R, K] BF16, X is [M, K] BF16, and Y is [M, N] BF16.
// Self-contained sm_121a kernels with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <stdint.h>

// Stage 1: Compute tmp_r[M, R] = X[M, K] @ V_t^T[K, R] in FP32.
//   X   : [M, K] BF16 row-major
//   V_t : [R, K] BF16 row-major
//   tmp : [M, R] float32 row-major
// Grid: (R, M, 1)  Block: (256, 1, 1)
extern "C" __global__ void eym_spike_vt_proj_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ V_t,
    float* __restrict__ tmp_r,
    unsigned int M,
    unsigned int K,
    unsigned int R
) {
    const unsigned int r = blockIdx.x;
    const unsigned int m = blockIdx.y;
    if (r >= R || m >= M) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(m) * K;
    const __nv_bfloat16* v_row = V_t + static_cast<unsigned long long>(r) * K;

    float acc = 0.0f;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(v_row) & 15u) == 0u);
    if (aligned16) {
        const unsigned int k8 = K >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        const uint4* v4 = reinterpret_cast<const uint4*>(v_row);
        for (unsigned int i = tid; i < k8; i += 256u) {
            const uint4 xv = x4[i];
            const uint4 vv = v4[i];
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xb[j]);
                const float2 vf = __bfloat1622float2(vb[j]);
                acc = fmaf(xf.x, vf.x, fmaf(xf.y, vf.y, acc));
            }
        }
        const unsigned int rem_start = k8 << 3;
        for (unsigned int k = rem_start + tid; k < K; k += 256u) {
            acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(v_row[k]), acc);
        }
    } else {
        for (unsigned int k = tid; k < K; k += 256u) {
            acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(v_row[k]), acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    __shared__ float s_red[8];
    if (lane == 0u) {
        s_red[wid] = acc;
    }
    __syncthreads();

    if (wid == 0u) {
        float val = (lane < 8u) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xffffffffu, val, off);
        }
        if (lane == 0u) {
            tmp_r[static_cast<unsigned long long>(m) * R + r] = val;
        }
    }
}

// Stage 2: Accumulate Y[M, N] = beta * Y[M, N] + tmp_r[M, R] @ U^T[R, N].
//   tmp_r : [M, R] float32 row-major
//   U     : [N, R] BF16 row-major
//   Y     : [M, N] BF16 row-major (in/out; when beta == 0.0f, Y is not read)
// Grid: ((N + 255) / 256, M, 1)  Block: (256, 1, 1)
extern "C" __global__ void eym_spike_u_add_bf16(
    const float* __restrict__ tmp_r,
    const __nv_bfloat16* __restrict__ U,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int R,
    float beta
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int n = blockIdx.x * 256u + tid;
    const unsigned int m = blockIdx.y;
    if (m >= M) return;

    __shared__ float s_tmp[64];
    const float* t_row = tmp_r + static_cast<unsigned long long>(m) * R;
    const __nv_bfloat16* u_row = (n < N) ? (U + static_cast<unsigned long long>(n) * R) : nullptr;

    float acc = 0.0f;
    for (unsigned int r0 = 0u; r0 < R; r0 += 64u) {
        const unsigned int chunk = ((R - r0) < 64u) ? (R - r0) : 64u;
        if (tid < chunk) {
            s_tmp[tid] = t_row[r0 + tid];
        }
        __syncthreads();
        if (n < N) {
            for (unsigned int j = 0u; j < chunk; ++j) {
                acc = fmaf(s_tmp[j], __bfloat162float(u_row[r0 + j]), acc);
            }
        }
        __syncthreads();
    }

    if (n < N) {
        const unsigned long long y_idx = static_cast<unsigned long long>(m) * N + n;
        if (beta != 0.0f) {
            acc = fmaf(beta, __bfloat162float(Y[y_idx]), acc);
        }
        Y[y_idx] = __float2bfloat16_rn(acc);
    }
}
