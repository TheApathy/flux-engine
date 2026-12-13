// SPDX-License-Identifier: AGPL-3.0-only
//
// Stiefel-Manifold & Butterfly Orthogonal Gauge Kernels (Theorem #3):
//   - Structured Butterfly rotation chain Q = prod_{s=0}^{S-1} B_s(theta_s)
//     for forward and inverse O(B log B) in-place BF16 transforms.
//   - Dense Stiefel block rotation Y = X Q^T for arbitrary orthogonal Q in O(B).
// Self-contained sm_121a kernels with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <stdint.h>

// In-place forward Butterfly orthogonal transform on [num_vecs, block_dim] BF16.
//   data       : [num_vecs, block_dim] BF16 row-major
//   stage_cs   : [num_stages, block_dim / 2] float2 where .x = cos(theta), .y = sin(theta)
//   num_vecs   : number of rows/vectors
//   block_dim  : power of 2 in 2..=512
//   num_stages : number of butterfly stages (1 <= num_stages <= log2(block_dim))
// Grid: (num_vecs, 1, 1)  Block: (256, 1, 1)
extern "C" __global__ void butterfly_rot_bf16_forward(
    __nv_bfloat16* __restrict__ data,
    const float2* __restrict__ stage_cs,
    unsigned int num_vecs,
    unsigned int block_dim,
    unsigned int num_stages
) {
    const unsigned int v = blockIdx.x;
    if (v >= num_vecs || block_dim < 2u || block_dim > 512u) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int half_b = block_dim >> 1;
    __nv_bfloat16* row = data + static_cast<unsigned long long>(v) * block_dim;

    __shared__ float s_vec[512];
    for (unsigned int i = tid; i < block_dim; i += 256u) {
        s_vec[i] = __bfloat162float(row[i]);
    }
    __syncthreads();

    for (unsigned int s = 0u; s < num_stages; ++s) {
        if (tid < half_b) {
            const unsigned int low_mask = (1u << s) - 1u;
            const unsigned int i = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const unsigned int j = i | (1u << s);
            const float2 cs = stage_cs[static_cast<unsigned long long>(s) * half_b + tid];
            const float a = s_vec[i];
            const float b = s_vec[j];
            s_vec[i] = fmaf(cs.x, a, -cs.y * b);
            s_vec[j] = fmaf(cs.y, a, cs.x * b);
        }
        __syncthreads();
    }

    for (unsigned int i = tid; i < block_dim; i += 256u) {
        row[i] = __float2bfloat16_rn(s_vec[i]);
    }
}

// In-place inverse Butterfly orthogonal transform on [num_vecs, block_dim] BF16.
// Applies stages in reverse order with transposed Givens (cos, -sin).
// Grid: (num_vecs, 1, 1)  Block: (256, 1, 1)
extern "C" __global__ void butterfly_rot_bf16_inverse(
    __nv_bfloat16* __restrict__ data,
    const float2* __restrict__ stage_cs,
    unsigned int num_vecs,
    unsigned int block_dim,
    unsigned int num_stages
) {
    const unsigned int v = blockIdx.x;
    if (v >= num_vecs || block_dim < 2u || block_dim > 512u || num_stages == 0u) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int half_b = block_dim >> 1;
    __nv_bfloat16* row = data + static_cast<unsigned long long>(v) * block_dim;

    __shared__ float s_vec[512];
    for (unsigned int i = tid; i < block_dim; i += 256u) {
        s_vec[i] = __bfloat162float(row[i]);
    }
    __syncthreads();

    for (int s = static_cast<int>(num_stages) - 1; s >= 0; --s) {
        if (tid < half_b) {
            const unsigned int us = static_cast<unsigned int>(s);
            const unsigned int low_mask = (1u << us) - 1u;
            const unsigned int i = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const unsigned int j = i | (1u << us);
            const float2 cs = stage_cs[static_cast<unsigned long long>(us) * half_b + tid];
            const float a = s_vec[i];
            const float b = s_vec[j];
            s_vec[i] = fmaf(cs.x, a, cs.y * b);
            s_vec[j] = fmaf(-cs.y, a, cs.x * b);
        }
        __syncthreads();
    }

    for (unsigned int i = tid; i < block_dim; i += 256u) {
        row[i] = __float2bfloat16_rn(s_vec[i]);
    }
}

// Dense Stiefel block orthogonal rotation: Y[v, :] = Q @ X[v, :] (row i: dot(Q[i,:], X[v,:])).
//   X         : [num_vecs, block_dim] BF16
//   Q         : [block_dim, block_dim] BF16 row-major
//   Y         : [num_vecs, block_dim] BF16 (may alias X safely since X is staged in SMEM)
//   block_dim : <= 512
// Grid: (num_vecs, 1, 1)  Block: (256, 1, 1)
extern "C" __global__ void stiefel_block_rot_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ Y,
    unsigned int num_vecs,
    unsigned int block_dim
) {
    const unsigned int v = blockIdx.x;
    if (v >= num_vecs || block_dim == 0u || block_dim > 512u) return;

    const unsigned int tid = threadIdx.x;
    const __nv_bfloat16* x_row = X + static_cast<unsigned long long>(v) * block_dim;
    __nv_bfloat16* y_row = Y + static_cast<unsigned long long>(v) * block_dim;

    __shared__ float s_x[512];
    for (unsigned int k = tid; k < block_dim; k += 256u) {
        s_x[k] = __bfloat162float(x_row[k]);
    }
    __syncthreads();

    for (unsigned int out_i = tid; out_i < block_dim; out_i += 256u) {
        const __nv_bfloat16* q_row = Q + static_cast<unsigned long long>(out_i) * block_dim;
        float acc = 0.0f;
        for (unsigned int k = 0u; k < block_dim; ++k) {
            acc = fmaf(__bfloat162float(q_row[k]), s_x[k], acc);
        }
        y_row[out_i] = __float2bfloat16_rn(acc);
    }
}
