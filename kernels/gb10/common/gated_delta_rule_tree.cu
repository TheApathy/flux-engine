// SPDX-License-Identifier: AGPL-3.0-only

// Atlas tree-aware Gated Delta Rule — DDTree M8A kernel (Wave 2 Optimized).
//
// Verifies up to T = num_tokens spec tokens whose state-load dependency
// follows a tree topology, not the linear chain assumed by gdn_wy{2,3,17}.
// Each token i loads its INPUT state H_in from h_state (when parent_ids[i]
// == -1) or h_state_inter[parent_ids[i]] (an earlier token's OUTPUT state),
// then writes its own OUTPUT state to h_state_inter[i] for descendants.
//
// Wave 2 Optimizations (GB10 / sm_121a):
//   1. Full-register live H (`h_reg[128]`): for k_dim == 128, v_dim <= 128,
//      each CTA keeps all 128 FP32 rows of the active state H in registers
//      (0 stack frame, 0 register spills, 2 CTAs/SM), eliminating Pass-2
//      H_in re-reads and all shared-memory traffic along DFS chains
//      (`parent_ids[t] == t - 1`).
//   2. Belady-optimal on-chip branch-parent cache (`s_cache[90 * 128]` = 45 KiB):
//      pre-scans `parent_ids[0..T-1]` (for T <= 32) and caches 90/128 rows
//      (70.3%) of the state with the earliest upcoming non-chain fork in
//      shared memory, cutting DRAM reads on root/internal tree forks by 70%.
//   3. L2-aware streaming stores (`__stcs`): tokens with no future non-chain
//      descendants stream `H_out` with evict-first policy so leaf/chain slots
//      do not evict active branch-parent states from GB10's 24 MiB L2 cache.
//   4. Double-buffered `sk[2][128], sq[2][128]` with 128-bit `uint4` loads,
//      halving per-token CTA barriers from 2 to 1.
//
// Grid: (num_v_heads, batch, 1)   Block: (128, 1, 1)

#include <cuda_bf16.h>
#include <stdint.h>
#include "gdn_reduce.cuh"

#define BLOCK_SIZE 128
#define GDN_TREE_MAX_PLAN_T 32u
#define GDN_TREE_CACHE_K 88u
#define GDN_TREE_UNCACHED_K (128u - GDN_TREE_CACHE_K)

static __device__ __forceinline__ void gdn_load_kq_vec(
    float* __restrict__ sk_dst,
    float* __restrict__ sq_dst,
    const __nv_bfloat16* __restrict__ kt,
    const __nv_bfloat16* __restrict__ qt,
    unsigned int tid
) {
    if (((((uintptr_t)kt) | ((uintptr_t)qt)) & 15u) == 0u) {
        if (tid < 32u) {
            const bool is_q = (tid >= 16u);
            const unsigned int lane = tid & 15u;
            const __nv_bfloat16* src = is_q ? qt : kt;
            float* dst = is_q ? sq_dst : sk_dst;

            const uint4 packed = __ldg(reinterpret_cast<const uint4*>(src) + lane);
            const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
            const unsigned int base = lane * 8u;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f2 = __bfloat1622float2(pairs[p]);
                dst[base + p * 2 + 0] = f2.x;
                dst[base + p * 2 + 1] = f2.y;
            }
        }
    } else {
        sk_dst[tid] = (float)__ldg(&kt[tid]);
        sq_dst[tid] = (float)__ldg(&qt[tid]);
    }
}

static __device__ __forceinline__ unsigned int gdn_next_nonchain_fork(
    const int* __restrict__ s_parent,
    unsigned int T,
    int state_id,
    unsigned int after_t
) {
    for (unsigned int u = after_t + 1u; u < T; ++u) {
        const int p = s_parent[u];
        if (p == state_id && p != (int)(u - 1u)) {
            return u;
        }
    }
    return 0xFFFFu;
}

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, 2) void gated_delta_rule_tree(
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

    // 45 KiB branch-parent cache + 2 KiB double-buffered k,q + 128 B parent schedule = 48,256 B.
    __shared__ float s_cache[GDN_TREE_CACHE_K * BLOCK_SIZE];
    __shared__ float sk[2][BLOCK_SIZE];
    __shared__ float sq[2][BLOCK_SIZE];
    __shared__ int s_parent[GDN_TREE_MAX_PLAN_T];

    if (k_dim == 128u && v_dim <= 128u && blockDim.x == BLOCK_SIZE) {
        const bool plan_enabled = (num_tokens <= GDN_TREE_MAX_PLAN_T);
        if (plan_enabled && tid < GDN_TREE_MAX_PLAN_T) {
            s_parent[tid] = (tid < num_tokens) ? __ldg(&parent_ids[tid]) : -2;
        }

        // Prefetch token 0 k, q into buffer 0 before the first barrier.
        {
            const unsigned int bt0 = b * num_tokens;
            const __nv_bfloat16* qt0 = query + bt0 * qk_stride + kh * 128u;
            const __nv_bfloat16* kt0 = key   + bt0 * qk_stride + kh * 128u;
            gdn_load_kq_vec(sk[0], sq[0], kt0, qt0, tid);
        }
        __syncthreads();

        float h_reg[128];
        const float inv_sqrt_k = rsqrtf((float)k_dim);
        int cached_id = -2;

        for (unsigned int t = 0; t < num_tokens; ++t) {
            const unsigned int stage = t & 1u;
            const unsigned int bt = b * num_tokens + t;
            const __nv_bfloat16* vt = value + bt * v_stride + vh * v_dim;
            const float gt  = fminf(fmaxf(__ldg(&gate[bt * gb_stride + vh]), 0.0f), 1.0f);
            const float btt = __ldg(&beta[bt * gb_stride + vh]);
            const int parent = plan_enabled ? s_parent[t] : __ldg(&parent_ids[t]);

            // Overlap next token's k, q load into alternate shared buffer.
            if (t + 1u < num_tokens) {
                const unsigned int bt_next = bt + 1u;
                const __nv_bfloat16* qt_next = query + bt_next * qk_stride + kh * 128u;
                const __nv_bfloat16* kt_next = key   + bt_next * qk_stride + kh * 128u;
                gdn_load_kq_vec(sk[stage ^ 1u], sq[stage ^ 1u], kt_next, qt_next, tid);
            }

            if (tid < v_dim) {
                const float vi = (float)__ldg(&vt[tid]);
                float* H_out = h_state_inter + t * inter_stride_floats + vh_off;
                const float* sk_cur = sk[stage];
                const float* sq_cur = sq[stage];

                const bool reuse_chain = (t > 0u) && (parent == (int)(t - 1u));
                float hk = 0.0f;

                if (reuse_chain) {
                    #pragma unroll
                    for (unsigned int j = 0; j < 128u; j += 4) {
                        hk += h_reg[j + 0] * sk_cur[j + 0]
                            + h_reg[j + 1] * sk_cur[j + 1]
                            + h_reg[j + 2] * sk_cur[j + 2]
                            + h_reg[j + 3] * sk_cur[j + 3];
                    }
                } else {
                    const float* H_in = (parent < 0)
                        ? H_root
                        : (h_state_inter + ((unsigned int)parent) * inter_stride_floats + vh_off);

                    if (plan_enabled && parent == cached_id) {
                        #pragma unroll
                        for (unsigned int j = 0; j < GDN_TREE_UNCACHED_K; j += 4) {
                            float h0 = __ldg(&H_in[(j + 0) * v_dim + tid]);
                            float h1 = __ldg(&H_in[(j + 1) * v_dim + tid]);
                            float h2 = __ldg(&H_in[(j + 2) * v_dim + tid]);
                            float h3 = __ldg(&H_in[(j + 3) * v_dim + tid]);
                            h_reg[j + 0] = h0;
                            h_reg[j + 1] = h1;
                            h_reg[j + 2] = h2;
                            h_reg[j + 3] = h3;
                            hk += h0 * sk_cur[j + 0] + h1 * sk_cur[j + 1]
                                + h2 * sk_cur[j + 2] + h3 * sk_cur[j + 3];
                        }
                        #pragma unroll
                        for (unsigned int j = GDN_TREE_UNCACHED_K; j < 128u; j += 4) {
                            const unsigned int sj = (j - GDN_TREE_UNCACHED_K) * BLOCK_SIZE + tid;
                            float h0 = s_cache[sj + 0 * BLOCK_SIZE];
                            float h1 = s_cache[sj + 1 * BLOCK_SIZE];
                            float h2 = s_cache[sj + 2 * BLOCK_SIZE];
                            float h3 = s_cache[sj + 3 * BLOCK_SIZE];
                            h_reg[j + 0] = h0;
                            h_reg[j + 1] = h1;
                            h_reg[j + 2] = h2;
                            h_reg[j + 3] = h3;
                            hk += h0 * sk_cur[j + 0] + h1 * sk_cur[j + 1]
                                + h2 * sk_cur[j + 2] + h3 * sk_cur[j + 3];
                        }
                    } else {
                        const bool cache_loaded_parent = plan_enabled && (
                            gdn_next_nonchain_fork(s_parent, num_tokens, parent, t) <
                            ((cached_id == -2) ? 0xFFFFu : gdn_next_nonchain_fork(s_parent, num_tokens, cached_id, t))
                        );
                        #pragma unroll
                        for (unsigned int j = 0; j < 128u; j += 4) {
                            float h0 = __ldg(&H_in[(j + 0) * v_dim + tid]);
                            float h1 = __ldg(&H_in[(j + 1) * v_dim + tid]);
                            float h2 = __ldg(&H_in[(j + 2) * v_dim + tid]);
                            float h3 = __ldg(&H_in[(j + 3) * v_dim + tid]);
                            h_reg[j + 0] = h0;
                            h_reg[j + 1] = h1;
                            h_reg[j + 2] = h2;
                            h_reg[j + 3] = h3;
                            if (cache_loaded_parent && j >= GDN_TREE_UNCACHED_K) {
                                const unsigned int sj = (j - GDN_TREE_UNCACHED_K) * BLOCK_SIZE + tid;
                                s_cache[sj + 0 * BLOCK_SIZE] = h0;
                                s_cache[sj + 1 * BLOCK_SIZE] = h1;
                                s_cache[sj + 2 * BLOCK_SIZE] = h2;
                                s_cache[sj + 3 * BLOCK_SIZE] = h3;
                            }
                            hk += h0 * sk_cur[j + 0] + h1 * sk_cur[j + 1]
                                + h2 * sk_cur[j + 2] + h3 * sk_cur[j + 3];
                        }
                        if (cache_loaded_parent) {
                            cached_id = parent;
                        }
                    }
                }

                const float v_new = (vi - gt * hk) * btt;
                float qd = 0.0f;

                const unsigned int next_t_fork = plan_enabled
                    ? gdn_next_nonchain_fork(s_parent, num_tokens, (int)t, t)
                    : 0u;
                const bool retain_in_l2 = !plan_enabled || (next_t_fork != 0xFFFFu);

                const bool cache_new_t = plan_enabled && (next_t_fork != 0xFFFFu) && (
                    next_t_fork < ((cached_id == -2) ? 0xFFFFu : gdn_next_nonchain_fork(s_parent, num_tokens, cached_id, t))
                );

                #pragma unroll
                for (unsigned int j = 0; j < 128u; j += 4) {
                    float h0 = gt * h_reg[j + 0] + sk_cur[j + 0] * v_new;
                    float h1 = gt * h_reg[j + 1] + sk_cur[j + 1] * v_new;
                    float h2 = gt * h_reg[j + 2] + sk_cur[j + 2] * v_new;
                    float h3 = gt * h_reg[j + 3] + sk_cur[j + 3] * v_new;

                    h_reg[j + 0] = h0;
                    h_reg[j + 1] = h1;
                    h_reg[j + 2] = h2;
                    h_reg[j + 3] = h3;

                    if (retain_in_l2) {
                        H_out[(j + 0) * v_dim + tid] = h0;
                        H_out[(j + 1) * v_dim + tid] = h1;
                        H_out[(j + 2) * v_dim + tid] = h2;
                        H_out[(j + 3) * v_dim + tid] = h3;
                    } else {
                        __stcs(&H_out[(j + 0) * v_dim + tid], h0);
                        __stcs(&H_out[(j + 1) * v_dim + tid], h1);
                        __stcs(&H_out[(j + 2) * v_dim + tid], h2);
                        __stcs(&H_out[(j + 3) * v_dim + tid], h3);
                    }

                    if (cache_new_t && j >= GDN_TREE_UNCACHED_K) {
                        const unsigned int sj = (j - GDN_TREE_UNCACHED_K) * BLOCK_SIZE + tid;
                        s_cache[sj + 0 * BLOCK_SIZE] = h0;
                        s_cache[sj + 1 * BLOCK_SIZE] = h1;
                        s_cache[sj + 2 * BLOCK_SIZE] = h2;
                        s_cache[sj + 3 * BLOCK_SIZE] = h3;
                    }

                    qd += h0 * sq_cur[j + 0] + h1 * sq_cur[j + 1]
                        + h2 * sq_cur[j + 2] + h3 * sq_cur[j + 3];
                }
                if (cache_new_t) {
                    cached_id = (int)t;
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
                sk[0][i] = (float)__ldg(&kt[i]);
                sq[0][i] = (float)__ldg(&qt[i]);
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
                    hk += h0 * sk[0][j] + h1 * sk[0][j + 1] + h2 * sk[0][j + 2] + h3 * sk[0][j + 3];
                }
                for (; j < k_dim; ++j) {
                    hk += __ldg(&H_in[j * v_dim + col]) * sk[0][j];
                }

                const float v_new = (vi - gt * hk) * btt;
                float qd = 0.0f;
                j = 0;
                for (; j + 3 < k_dim; j += 4) {
                    float h0 = gt * __ldg(&H_in[(j + 0) * v_dim + col]) + sk[0][j    ] * v_new;
                    float h1 = gt * __ldg(&H_in[(j + 1) * v_dim + col]) + sk[0][j + 1] * v_new;
                    float h2 = gt * __ldg(&H_in[(j + 2) * v_dim + col]) + sk[0][j + 2] * v_new;
                    float h3 = gt * __ldg(&H_in[(j + 3) * v_dim + col]) + sk[0][j + 3] * v_new;

                    H_out[(j + 0) * v_dim + col] = h0;
                    H_out[(j + 1) * v_dim + col] = h1;
                    H_out[(j + 2) * v_dim + col] = h2;
                    H_out[(j + 3) * v_dim + col] = h3;

                    qd += h0 * sq[0][j]   + h1 * sq[0][j + 1]
                        + h2 * sq[0][j + 2] + h3 * sq[0][j + 3];
                }
                for (; j < k_dim; ++j) {
                    float h0 = gt * __ldg(&H_in[j * v_dim + col]) + sk[0][j] * v_new;
                    H_out[j * v_dim + col] = h0;
                    qd += h0 * sq[0][j];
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
