// SPDX-License-Identifier: AGPL-3.0-only

// Atlas tree-aware Gated Delta Rule — DDTree M8A kernel (on-chip H + DFS persistence).
//
// Verifies up to T = num_tokens spec tokens whose state-load dependency
// follows a tree topology, not the linear chain assumed by gdn_wy{2,3,17}.
// Each token i loads its INPUT state H_in from h_state (when parent_ids[i]
// == -1) or h_state_inter[parent_ids[i]] (an earlier token's OUTPUT state),
// then writes its own OUTPUT state to h_state_inter[i] for descendants.
//
// Optimization (GB10 / sm_121a):
//   For the standard GDN head shape (k_dim == 128, v_dim <= 128, blockDim.x == 128),
//   each CTA stages the 64 KiB [k_dim, v_dim] FP32 state H on-chip across
//   40 per-thread FP32 registers (`h_reg[0..39]`) + 88 shared-memory rows
//   (`s_H[88 * 128]` = 45,056 B, within the 48 KiB static smem cap and allowing
//   2 CTAs/SM inside GB10's 100 KiB/SM smem budget with 0 register spills):
//     1. Single-pass H load: PASS 1 loads H_in once into `(h_reg, s_H)` and
//        PASS 2 updates it in-place without re-reading H_in from global memory.
//     2. DFS chain persistence: whenever `t > 0 && parent_ids[t] == (int)(t - 1)`
//        (true on ~75-100% of DFS tree edges), H_{t-1} is already live on-chip
//        in `(h_reg, s_H)`, skipping the H_in DRAM read completely.
//   Preserves exact ascending j = 0, 4, ..., 124 FP32 FMA accumulation order.
//
// Grid: (num_v_heads, batch, 1)   Block: (128, 1, 1)

#include <cuda_bf16.h>
#include "gdn_reduce.cuh"
#define BLOCK_SIZE 128
#define GDN_TREE_REG_K 40u
#define GDN_TREE_SMEM_K (128u - GDN_TREE_REG_K)

extern "C" __global__ void gated_delta_rule_tree(
    float* __restrict__ h_state,                // [batch, vh, k_dim, v_dim] — read-only here, NOT updated
    const __nv_bfloat16* __restrict__ query,    // [batch * T, qk_stride] strided per-token
    const __nv_bfloat16* __restrict__ key,      // same layout as query
    const __nv_bfloat16* __restrict__ value,    // [batch * T, v_stride]
    const float* __restrict__ gate,             // [batch * T, gb_stride]
    const float* __restrict__ beta,             // [batch * T, gb_stride]
    const int* __restrict__ parent_ids,         // [T] — i32, -1 for root, else < i
    __nv_bfloat16* __restrict__ output,         // [batch * T, num_v_heads, v_dim]
    // Intermediates pool: [T, batch, vh, k_dim, v_dim] FP32 (matches wy17).
    // Per-token slot at  h_state_inter + t * inter_stride_floats + (b*nv+vh)*hv.
    // Per-(b,vh) base at h_state_inter + (b*nv+vh)*hv.
    float* __restrict__ h_state_inter,
    unsigned int inter_stride_floats,           // stride between token slots (floats)
    unsigned int num_tokens,                    // T
    unsigned int batch_size,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gb_stride
) {
    const unsigned int vh = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size || num_tokens == 0) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int hr = num_v_heads / num_k_heads;
    const unsigned int kh = vh / hr;
    const unsigned int hv = k_dim * v_dim;
    const unsigned int vh_off = (b * num_v_heads + vh) * hv;

    // h_state base for this (b, vh). h_state stays as the immutable pre-tree
    // starting state — caller commits the chosen accepted slot post-verify
    // by copying from h_state_inter[<chosen index>] back to h_state.
    const float* H_root = h_state + vh_off;

    // On-chip state tile (88 * 128 * 4B = 45,056 B) + per-token k, q (1,024 B) = 46,080 B.
    __shared__ float s_H[GDN_TREE_SMEM_K * BLOCK_SIZE];
    __shared__ float sk[BLOCK_SIZE], sq[BLOCK_SIZE];

    if (k_dim == 128u && v_dim <= 128u && blockDim.x == BLOCK_SIZE) {
        float h_reg[GDN_TREE_REG_K];
        const float inv_sqrt_k = rsqrtf((float)k_dim);
        int cur_parent = __ldg(&parent_ids[0]);

        for (unsigned int t = 0; t < num_tokens; ++t) {
            const unsigned int bt = b * num_tokens + t;
            const __nv_bfloat16* qt = query + bt * qk_stride + kh * 128u;
            const __nv_bfloat16* kt = key   + bt * qk_stride + kh * 128u;
            const __nv_bfloat16* vt = value + bt * v_stride  + vh * v_dim;
            const float gt  = fminf(fmaxf(__ldg(&gate[bt * gb_stride + vh]), 0.0f), 1.0f);
            const float btt = __ldg(&beta[bt * gb_stride + vh]);

            const int parent = cur_parent;
            const int next_parent = (t + 1u < num_tokens) ? __ldg(&parent_ids[t + 1u]) : -2;
            cur_parent = next_parent;

            sk[tid] = (float)__ldg(&kt[tid]);
            sq[tid] = (float)__ldg(&qt[tid]);
            __syncthreads();

            if (tid < v_dim) {
                const float vi = (float)__ldg(&vt[tid]);
                float* H_out = h_state_inter + t * inter_stride_floats + vh_off;
                const bool reuse_onchip = (t > 0u) && (parent == (int)(t - 1u));
                const bool keep_for_next = (next_parent == (int)t);

                float hk = 0.0f;
                if (!reuse_onchip) {
                    const float* H_in = (parent < 0)
                        ? H_root
                        : (h_state_inter + ((unsigned int)parent) * inter_stride_floats + vh_off);

                    #pragma unroll
                    for (unsigned int j = 0; j < GDN_TREE_REG_K; j += 4) {
                        float h0 = __ldg(&H_in[(j + 0) * v_dim + tid]);
                        float h1 = __ldg(&H_in[(j + 1) * v_dim + tid]);
                        float h2 = __ldg(&H_in[(j + 2) * v_dim + tid]);
                        float h3 = __ldg(&H_in[(j + 3) * v_dim + tid]);
                        h_reg[j + 0] = h0;
                        h_reg[j + 1] = h1;
                        h_reg[j + 2] = h2;
                        h_reg[j + 3] = h3;
                        hk += h0 * sk[j] + h1 * sk[j + 1] + h2 * sk[j + 2] + h3 * sk[j + 3];
                    }

                    #pragma unroll 4
                    for (unsigned int j = GDN_TREE_REG_K; j < 128u; j += 4) {
                        float h0 = __ldg(&H_in[(j + 0) * v_dim + tid]);
                        float h1 = __ldg(&H_in[(j + 1) * v_dim + tid]);
                        float h2 = __ldg(&H_in[(j + 2) * v_dim + tid]);
                        float h3 = __ldg(&H_in[(j + 3) * v_dim + tid]);
                        const unsigned int sj = (j - GDN_TREE_REG_K) * BLOCK_SIZE + tid;
                        s_H[sj + 0 * BLOCK_SIZE] = h0;
                        s_H[sj + 1 * BLOCK_SIZE] = h1;
                        s_H[sj + 2 * BLOCK_SIZE] = h2;
                        s_H[sj + 3 * BLOCK_SIZE] = h3;
                        hk += h0 * sk[j] + h1 * sk[j + 1] + h2 * sk[j + 2] + h3 * sk[j + 3];
                    }
                } else {
                    #pragma unroll
                    for (unsigned int j = 0; j < GDN_TREE_REG_K; j += 4) {
                        float h0 = h_reg[j + 0];
                        float h1 = h_reg[j + 1];
                        float h2 = h_reg[j + 2];
                        float h3 = h_reg[j + 3];
                        hk += h0 * sk[j] + h1 * sk[j + 1] + h2 * sk[j + 2] + h3 * sk[j + 3];
                    }

                    #pragma unroll 4
                    for (unsigned int j = GDN_TREE_REG_K; j < 128u; j += 4) {
                        const unsigned int sj = (j - GDN_TREE_REG_K) * BLOCK_SIZE + tid;
                        float h0 = s_H[sj + 0 * BLOCK_SIZE];
                        float h1 = s_H[sj + 1 * BLOCK_SIZE];
                        float h2 = s_H[sj + 2 * BLOCK_SIZE];
                        float h3 = s_H[sj + 3 * BLOCK_SIZE];
                        hk += h0 * sk[j] + h1 * sk[j + 1] + h2 * sk[j + 2] + h3 * sk[j + 3];
                    }
                }

                const float v_new = (vi - gt * hk) * btt;
                float qd = 0.0f;

                #pragma unroll
                for (unsigned int j = 0; j < GDN_TREE_REG_K; j += 4) {
                    float h0 = gt * h_reg[j + 0] + sk[j    ] * v_new;
                    float h1 = gt * h_reg[j + 1] + sk[j + 1] * v_new;
                    float h2 = gt * h_reg[j + 2] + sk[j + 2] * v_new;
                    float h3 = gt * h_reg[j + 3] + sk[j + 3] * v_new;

                    h_reg[j + 0] = h0;
                    h_reg[j + 1] = h1;
                    h_reg[j + 2] = h2;
                    h_reg[j + 3] = h3;

                    H_out[(j + 0) * v_dim + tid] = h0;
                    H_out[(j + 1) * v_dim + tid] = h1;
                    H_out[(j + 2) * v_dim + tid] = h2;
                    H_out[(j + 3) * v_dim + tid] = h3;

                    qd += h0 * sq[j]   + h1 * sq[j + 1]
                        + h2 * sq[j + 2] + h3 * sq[j + 3];
                }

                #pragma unroll 4
                for (unsigned int j = GDN_TREE_REG_K; j < 128u; j += 4) {
                    const unsigned int sj = (j - GDN_TREE_REG_K) * BLOCK_SIZE + tid;
                    float h0 = gt * s_H[sj + 0 * BLOCK_SIZE] + sk[j    ] * v_new;
                    float h1 = gt * s_H[sj + 1 * BLOCK_SIZE] + sk[j + 1] * v_new;
                    float h2 = gt * s_H[sj + 2 * BLOCK_SIZE] + sk[j + 2] * v_new;
                    float h3 = gt * s_H[sj + 3 * BLOCK_SIZE] + sk[j + 3] * v_new;

                    if (keep_for_next) {
                        s_H[sj + 0 * BLOCK_SIZE] = h0;
                        s_H[sj + 1 * BLOCK_SIZE] = h1;
                        s_H[sj + 2 * BLOCK_SIZE] = h2;
                        s_H[sj + 3 * BLOCK_SIZE] = h3;
                    }

                    H_out[(j + 0) * v_dim + tid] = h0;
                    H_out[(j + 1) * v_dim + tid] = h1;
                    H_out[(j + 2) * v_dim + tid] = h2;
                    H_out[(j + 3) * v_dim + tid] = h3;

                    qd += h0 * sq[j]   + h1 * sq[j + 1]
                        + h2 * sq[j + 2] + h3 * sq[j + 3];
                }

                output[bt * num_v_heads * v_dim + vh * v_dim + tid] =
                    __float2bfloat16(qd * inv_sqrt_k);
            }
            if (t + 1u < num_tokens) {
                __syncthreads();
            }
        }
        return;
    }

    // General fallback for non-128 shapes (e.g. k_dim=64, v_dim=64).
    for (unsigned int t = 0; t < num_tokens; ++t) {
        const unsigned int bt = b * num_tokens + t;
        const __nv_bfloat16* qt = query + bt * qk_stride + kh * k_dim;
        const __nv_bfloat16* kt = key   + bt * qk_stride + kh * k_dim;
        const __nv_bfloat16* vt = value + bt * v_stride  + vh * v_dim;
        const float gt  = fminf(fmaxf(__ldg(&gate[bt * gb_stride + vh]), 0.0f), 1.0f);
        const float btt = __ldg(&beta[bt * gb_stride + vh]);

        const int parent = __ldg(&parent_ids[t]);
        const float* H_in = (parent < 0)
            ? H_root
            : (h_state_inter + ((unsigned int)parent) * inter_stride_floats + vh_off);
        float* H_out = h_state_inter + t * inter_stride_floats + vh_off;

        if (k_dim <= BLOCK_SIZE) {
            for (unsigned int i = tid; i < k_dim; i += blockDim.x) {
                sk[i] = (float)__ldg(&kt[i]);
                sq[i] = (float)__ldg(&qt[i]);
            }
            __syncthreads();

            for (unsigned int col = tid; col < v_dim; col += blockDim.x) {
                const float vi = (float)__ldg(&vt[col]);
                float hk = 0.0f;
                unsigned int j = 0;
                for (; j + 3 < k_dim; j += 4) {
                    float h0 = __ldg(&H_in[(j + 0) * v_dim + col]);
                    float h1 = __ldg(&H_in[(j + 1) * v_dim + col]);
                    float h2 = __ldg(&H_in[(j + 2) * v_dim + col]);
                    float h3 = __ldg(&H_in[(j + 3) * v_dim + col]);
                    hk += h0 * sk[j] + h1 * sk[j + 1] + h2 * sk[j + 2] + h3 * sk[j + 3];
                }
                for (; j < k_dim; ++j) {
                    hk += __ldg(&H_in[j * v_dim + col]) * sk[j];
                }

                const float v_new = (vi - gt * hk) * btt;
                float qd = 0.0f;
                j = 0;
                for (; j + 3 < k_dim; j += 4) {
                    float h0 = gt * __ldg(&H_in[(j + 0) * v_dim + col]) + sk[j    ] * v_new;
                    float h1 = gt * __ldg(&H_in[(j + 1) * v_dim + col]) + sk[j + 1] * v_new;
                    float h2 = gt * __ldg(&H_in[(j + 2) * v_dim + col]) + sk[j + 2] * v_new;
                    float h3 = gt * __ldg(&H_in[(j + 3) * v_dim + col]) + sk[j + 3] * v_new;

                    H_out[(j + 0) * v_dim + col] = h0;
                    H_out[(j + 1) * v_dim + col] = h1;
                    H_out[(j + 2) * v_dim + col] = h2;
                    H_out[(j + 3) * v_dim + col] = h3;

                    qd += h0 * sq[j]   + h1 * sq[j + 1]
                        + h2 * sq[j + 2] + h3 * sq[j + 3];
                }
                for (; j < k_dim; ++j) {
                    float h0 = gt * __ldg(&H_in[j * v_dim + col]) + sk[j] * v_new;
                    H_out[j * v_dim + col] = h0;
                    qd += h0 * sq[j];
                }

                output[bt * num_v_heads * v_dim + vh * v_dim + col] =
                    __float2bfloat16(qd * rsqrtf((float)k_dim));
            }
            __syncthreads();
        } else {
            for (unsigned int col = tid; col < v_dim; col += blockDim.x) {
                const float vi = (float)__ldg(&vt[col]);
                float hk = 0.0f;
                for (unsigned int j = 0; j < k_dim; ++j) {
                    hk += __ldg(&H_in[j * v_dim + col]) * (float)__ldg(&kt[j]);
                }
                const float v_new = (vi - gt * hk) * btt;
                float qd = 0.0f;
                for (unsigned int j = 0; j < k_dim; ++j) {
                    float h0 = gt * __ldg(&H_in[j * v_dim + col]) + (float)__ldg(&kt[j]) * v_new;
                    H_out[j * v_dim + col] = h0;
                    qd += h0 * (float)__ldg(&qt[j]);
                }
                output[bt * num_v_heads * v_dim + vh * v_dim + col] =
                    __float2bfloat16(qd * rsqrtf((float)k_dim));
            }
        }
    }
}
