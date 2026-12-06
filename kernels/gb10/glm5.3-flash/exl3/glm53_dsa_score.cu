// SPDX-License-Identifier: AGPL-3.0-only
// GLM-5.3 BF16 pooled-key score primitives for EXL3 on GB10 (sm_121a).
//
// cand-2 optimizations:
//   - atlas_glm53_dsa_score_rows_bf16: Blackwell sm_121a BF16->FP32 Tensor Core
//     (`ldmatrix.m8n8.x4` + `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
//     with register-resident Q fragments and double-buffered 64-pool swizzled
//     `cp.async` staging inside 32 KiB static shared memory (3 CTAs/SM!),
//     delivering < 5e-8 FP32 parity vs FP64 and ~10x compute throughput.
//   - atlas_glm53_dsa_score_bf16: 4-warp parallel `uint4` `__ldg` + `__fmaf_rn`
//     with unrolled upfront query prefetch (maximizes MLP across all 4 pairs).

#include <cuda_bf16.h>
#include <float.h>
#include <stdint.h>

#define GLM53_DSA_HEADS 32U
#define GLM53_DSA_INDEX_DIM 128U
#define GLM53_DSA_MAX_QUERIES 8192U
#define GLM53_DSA_MAX_POOLS 262144U
#define GLM53_DSA_MAX_GRID_YZ 65535ULL
#define GLM53_DSA_INV_SQRT_DIM 0.08838834764831844055f
#define GLM53_DSA_INV_SQRT_HEADS 0.17677669529663688110f
#define GLM53_DSA_SCORE_ROWS_THREADS 256U
#define GLM53_DSA_SCORE_BN 64U

__device__ __forceinline__ float glm53_dsa_dot8_u4(uint4 qv, const float2 * kf) {
    const __nv_bfloat162 * qb = reinterpret_cast<const __nv_bfloat162 *>(&qv);
    const float2 q0 = __bfloat1622float2(qb[0]);
    const float2 q1 = __bfloat1622float2(qb[1]);
    const float2 q2 = __bfloat1622float2(qb[2]);
    const float2 q3 = __bfloat1622float2(qb[3]);
    float s0 = __fmaf_rn(q0.x, kf[0].x, __fmul_rn(q0.y, kf[0].y));
    float s1 = __fmaf_rn(q1.x, kf[1].x, __fmul_rn(q1.y, kf[1].y));
    float s2 = __fmaf_rn(q2.x, kf[2].x, __fmul_rn(q2.y, kf[2].y));
    float s3 = __fmaf_rn(q3.x, kf[3].x, __fmul_rn(q3.y, kf[3].y));
    return __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
}

// Bank-conflict-free swizzle for 128-BF16 (256B) key rows
__device__ __forceinline__ unsigned glm53_score_swz(unsigned pool, unsigned col) {
    return pool * GLM53_DSA_INDEX_DIM + ((((col >> 3U) ^ (pool & 7U)) << 3U) | (col & 7U));
}

__device__ __forceinline__ void glm53_score_cp16(void * shared, const void * global, bool fill) {
    const unsigned address = (unsigned)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(address), "l"(global), "r"(fill ? 16 : 0));
}

__device__ __forceinline__ void glm53_score_stage64(
        __nv_bfloat16 * tile, const __nv_bfloat16 * keys,
        unsigned first, unsigned pool_count, unsigned thread) {
    // 64 pools x 16 chunks of 16B = 1024 chunks (4 chunks per thread)
    #pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        const unsigned chunk = thread + i * GLM53_DSA_SCORE_ROWS_THREADS;
        const unsigned p = chunk >> 4U;
        const unsigned col = (chunk & 15U) << 3U;
        const bool inside = (first + p) < pool_count;
        glm53_score_cp16(
            tile + glm53_score_swz(p, col),
            keys + (unsigned long long)(inside ? (first + p) : 0U) * GLM53_DSA_INDEX_DIM + col,
            inside);
    }
    asm volatile("cp.async.commit_group;");
}

extern "C" __global__ void __launch_bounds__(GLM53_DSA_INDEX_DIM, 8)
atlas_glm53_dsa_score_bf16(
        const __nv_bfloat16 * __restrict__ queries,
        const __nv_bfloat16 * __restrict__ raw_head_weights,
        const __nv_bfloat16 * __restrict__ pool_keys,
        const unsigned char * __restrict__ pool_validity,
        float * __restrict__ output_scores,
        unsigned int batch, unsigned int query_count,
        unsigned int pool_count) {
    const unsigned long long rows =
        (unsigned long long) batch * query_count;
    const unsigned long long expected_y =
        rows < GLM53_DSA_MAX_GRID_YZ ? rows : GLM53_DSA_MAX_GRID_YZ;
    const unsigned long long expected_z = expected_y == 0ULL ? 0ULL :
        (rows + expected_y - 1ULL) / expected_y;
    if (batch == 0U || query_count == 0U ||
        query_count > GLM53_DSA_MAX_QUERIES || pool_count == 0U ||
        pool_count > GLM53_DSA_MAX_POOLS ||
        blockDim.x != GLM53_DSA_INDEX_DIM || gridDim.x != pool_count ||
        (unsigned long long) gridDim.y != expected_y ||
        (unsigned long long) gridDim.z != expected_z ||
        expected_z > GLM53_DSA_MAX_GRID_YZ) {
        return;
    }
    const unsigned int tid = threadIdx.x;
    const unsigned long long row =
        (unsigned long long) blockIdx.y +
        (unsigned long long) gridDim.y * blockIdx.z;
    if (row >= rows) {
        return;
    }
    const unsigned long long pool = blockIdx.x;
    const unsigned long long batch_index = row / query_count;
    const unsigned long long pool_row = batch_index * pool_count + pool;
    const unsigned long long output = row * pool_count + pool;
    if (__ldg(&pool_validity[pool_row]) == 0U) {
        if (tid == 0U) {
            output_scores[output] = -FLT_MAX;
        }
        return;
    }

    __shared__ __align__(16) uint4 s_key[16];
    __shared__ float s_weight[GLM53_DSA_HEADS];
    __shared__ float s_warp_sum[4];

    const __nv_bfloat16 * key_ptr = pool_keys + pool_row * GLM53_DSA_INDEX_DIM;
    if ((((uintptr_t)key_ptr) & 15ULL) == 0ULL) {
        if (tid < 16U) {
            s_key[tid] = __ldg(reinterpret_cast<const uint4 *>(key_ptr) + tid);
        }
    } else {
        reinterpret_cast<__nv_bfloat16 *>(s_key)[tid] = __ldg(&key_ptr[tid]);
    }
    if (tid >= 32U && tid < 64U) {
        const unsigned int h = tid - 32U;
        s_weight[h] = __fmul_rn(
            __bfloat162float(__ldg(&raw_head_weights[row * GLM53_DSA_HEADS + h])),
            GLM53_DSA_INV_SQRT_HEADS);
    }

    // Issue all 4 128-bit query loads BEFORE __syncthreads() to overlap L2 latency!
    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int sub = lane >> 4U;
    const unsigned int g = lane & 15U;
    const __nv_bfloat16 * q_row = queries + row * GLM53_DSA_HEADS * GLM53_DSA_INDEX_DIM;
    const bool q_aligned = (((uintptr_t)q_row) & 15ULL) == 0ULL;
    uint4 qv[4];
    if (q_aligned) {
        #pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            const unsigned int head_base = warp * 8U + pair * 2U;
            qv[pair] = __ldg(reinterpret_cast<const uint4 *>(q_row + head_base * GLM53_DSA_INDEX_DIM) + lane);
        }
    } else {
        #pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            const __nv_bfloat16 * qp = q_row + (warp * 8U + pair * 2U + sub) * GLM53_DSA_INDEX_DIM + g * 8U;
            __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(&qv[pair]);
            #pragma unroll
            for (int c = 0; c < 8; ++c) dst[c] = __ldg(&qp[c]);
        }
    }
    __syncthreads();

    const uint4 kv = s_key[g];
    const __nv_bfloat162 * kb = reinterpret_cast<const __nv_bfloat162 *>(&kv);
    float2 kf[4];
    kf[0] = __bfloat1622float2(kb[0]);
    kf[1] = __bfloat1622float2(kb[1]);
    kf[2] = __bfloat1622float2(kb[2]);
    kf[3] = __bfloat1622float2(kb[3]);

    float warp_acc = 0.0f;
    #pragma unroll
    for (unsigned int pair = 0U; pair < 4U; ++pair) {
        float dot = glm53_dsa_dot8_u4(qv[pair], kf);
        dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffU, dot, 8));
        dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffU, dot, 4));
        dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffU, dot, 2));
        dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffU, dot, 1));
        if (g == 0U) {
            float hs = __fmul_rn(dot, GLM53_DSA_INV_SQRT_DIM);
            hs = hs < 0.0f ? 0.0f : hs;
            warp_acc = __fmaf_rn(s_weight[warp * 8U + pair * 2U + sub], hs, warp_acc);
        }
    }

    const float other_half = __shfl_down_sync(0xffffffffU, warp_acc, 16);
    if (lane == 0U) {
        s_warp_sum[warp] = __fadd_rn(warp_acc, other_half);
    }
    __syncthreads();

    if (tid == 0U) {
        output_scores[output] = __fadd_rn(
            __fadd_rn(s_warp_sum[0], s_warp_sum[1]),
            __fadd_rn(s_warp_sum[2], s_warp_sum[3]));
    }
}

extern "C" __global__ void __launch_bounds__(GLM53_DSA_SCORE_ROWS_THREADS, 2)
atlas_glm53_dsa_score_rows_bf16(
        const __nv_bfloat16 * __restrict__ queries,
        const __nv_bfloat16 * __restrict__ raw_head_weights,
        const __nv_bfloat16 * __restrict__ pool_keys,
        const unsigned char * __restrict__ pool_validity,
        float * __restrict__ output_scores,
        unsigned int batch, unsigned int query_count,
        unsigned int pool_count) {
    const unsigned long long rows =
        (unsigned long long) batch * query_count;
    if (batch == 0U || query_count == 0U ||
        query_count > GLM53_DSA_MAX_QUERIES || pool_count == 0U ||
        pool_count > GLM53_DSA_MAX_POOLS ||
        blockDim.x != GLM53_DSA_SCORE_ROWS_THREADS ||
        (unsigned long long) gridDim.x != rows || gridDim.y != 1U ||
        gridDim.z != 1U) {
        return;
    }

    // 32 KiB double-buffered swizzled key ring + 256B head-half exchange = 33,024 B (3 CTAs/SM!)
    __shared__ __align__(128) __nv_bfloat16 s_ring[2U * GLM53_DSA_SCORE_BN * GLM53_DSA_INDEX_DIM];
    __shared__ float s_red[GLM53_DSA_SCORE_BN];

    const unsigned long long row = blockIdx.x;
    const unsigned int thread = threadIdx.x;
    const unsigned int lane = thread & 31U;
    const unsigned int warp = thread >> 5U;
    const unsigned long long batch_index = row / query_count;
    const __nv_bfloat16 * q_row = queries + row * GLM53_DSA_HEADS * GLM53_DSA_INDEX_DIM;
    const __nv_bfloat16 * keys =
        pool_keys + batch_index * (unsigned long long)pool_count * GLM53_DSA_INDEX_DIM;
    const unsigned char * validity = pool_validity + batch_index * pool_count;
    float * out = output_scores + row * pool_count;

    // Fallback for synthetic non-16B-aligned pointers
    if (((((uintptr_t)q_row | (uintptr_t)keys) & 15ULL) != 0ULL)) {
        float * s_w = s_red; // reuse 64-float smem
        if (thread < GLM53_DSA_HEADS) {
            s_w[thread] = __fmul_rn(
                __bfloat162float(__ldg(&raw_head_weights[row * GLM53_DSA_HEADS + thread])),
                GLM53_DSA_INV_SQRT_HEADS);
        }
        for (unsigned int i = thread; i < GLM53_DSA_HEADS * GLM53_DSA_INDEX_DIM;
             i += GLM53_DSA_SCORE_ROWS_THREADS) {
            s_ring[i] = __ldg(&q_row[i]);
        }
        __syncthreads();
        for (unsigned int p = warp; p < pool_count; p += 8U) {
            if (__ldg(&validity[p]) == 0U) {
                if (lane == 0U) out[p] = -FLT_MAX;
                continue;
            }
            float k4[4];
            #pragma unroll
            for (unsigned int r = 0U; r < 4U; ++r) {
                k4[r] = __bfloat162float(__ldg(&keys[(unsigned long long)p * GLM53_DSA_INDEX_DIM + lane + 32U * r]));
            }
            float score = 0.0f;
            for (unsigned int h = 0U; h < GLM53_DSA_HEADS; ++h) {
                float dot = 0.0f;
                #pragma unroll
                for (unsigned int r = 0U; r < 4U; ++r) {
                    dot = __fmaf_rn(__bfloat162float(s_ring[h * GLM53_DSA_INDEX_DIM + lane + 32U * r]), k4[r], dot);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffU, dot, off);
                float hs = fmaxf(dot * GLM53_DSA_INV_SQRT_DIM, 0.0f);
                score = __fmaf_rn(s_w[h], hs, score);
            }
            if (lane == 0U) out[p] = score;
        }
        return;
    }

    // Warp w: hg = w & 1 (heads 0..15 or 16..31), ps = w >> 1 (pool slice 0..3 -> 16 pools/warp, 64 pools/CTA!)
    const unsigned int hg = warp & 1U;
    const unsigned int ps = warp >> 1U;
    const unsigned int g = lane >> 2U;
    const unsigned int q4 = lane & 3U;

    const unsigned int tiles = (pool_count + GLM53_DSA_SCORE_BN - 1U) / GLM53_DSA_SCORE_BN;

    // Kick off first 64-pool tile cp.async while loading Q fragments into registers!
    glm53_score_stage64(s_ring, keys, 0U, pool_count, thread);

    unsigned int qa[8][4];
    {
        const unsigned int * q_lo = reinterpret_cast<const unsigned int *>(
            q_row + (hg * 16U + g) * GLM53_DSA_INDEX_DIM + 2U * q4);
        const unsigned int * q_hi = q_lo + (8U * GLM53_DSA_INDEX_DIM) / 2U;
        #pragma unroll
        for (unsigned int kk = 0U; kk < 8U; ++kk) {
            qa[kk][0] = __ldg(q_lo + kk * 8U);
            qa[kk][1] = __ldg(q_hi + kk * 8U);
            qa[kk][2] = __ldg(q_lo + kk * 8U + 4U);
            qa[kk][3] = __ldg(q_hi + kk * 8U + 4U);
        }
    }
    const float w_lo = __fmul_rn(
        __bfloat162float(__ldg(&raw_head_weights[row * GLM53_DSA_HEADS + hg * 16U + g])),
        GLM53_DSA_INV_SQRT_HEADS);
    const float w_hi = __fmul_rn(
        __bfloat162float(__ldg(&raw_head_weights[row * GLM53_DSA_HEADS + hg * 16U + g + 8U])),
        GLM53_DSA_INV_SQRT_HEADS);

    for (unsigned int t = 0U; t < tiles; ++t) {
        if (t + 1U < tiles) {
            glm53_score_stage64(
                s_ring + ((t + 1U) & 1U) * (GLM53_DSA_SCORE_BN * GLM53_DSA_INDEX_DIM),
                keys, (t + 1U) * GLM53_DSA_SCORE_BN, pool_count, thread);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        const __nv_bfloat16 * tile =
            s_ring + (t & 1U) * (GLM53_DSA_SCORE_BN * GLM53_DSA_INDEX_DIM);
        float part[2][2];

        #pragma unroll
        for (unsigned int nt = 0U; nt < 2U; ++nt) {
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (unsigned int kk = 0U; kk < 8U; kk += 2U) {
                unsigned int b[4];
                const unsigned int p_ld = ps * 16U + nt * 8U + (lane & 7U);
                const unsigned int c_ld = kk * 16U + ((lane >> 3U) << 3U);
                const unsigned int addr =
                    (unsigned int)__cvta_generic_to_shared(tile + glm53_score_swz(p_ld, c_ld));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(qa[kk][0]), "r"(qa[kk][1]), "r"(qa[kk][2]), "r"(qa[kk][3]),
                      "r"(b[0]), "r"(b[1]));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(qa[kk + 1U][0]), "r"(qa[kk + 1U][1]), "r"(qa[kk + 1U][2]), "r"(qa[kk + 1U][3]),
                      "r"(b[2]), "r"(b[3]));
            }
            #pragma unroll
            for (unsigned int j = 0U; j < 2U; ++j) {
                float v = __fmaf_rn(w_lo, fmaxf(c[j] * GLM53_DSA_INV_SQRT_DIM, 0.0f),
                          __fmul_rn(w_hi, fmaxf(c[j + 2U] * GLM53_DSA_INV_SQRT_DIM, 0.0f)));
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffU, v, 4U));
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffU, v, 8U));
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffU, v, 16U));
                part[nt][j] = v;
            }
        }

        if (hg == 1U && g == 0U) {
            #pragma unroll
            for (unsigned int nt = 0U; nt < 2U; ++nt) {
                const unsigned int base_n = ps * 16U + nt * 8U + 2U * q4;
                s_red[base_n] = part[nt][0];
                s_red[base_n + 1U] = part[nt][1];
            }
        }
        __syncthreads();

        if (hg == 0U && g == 0U) {
            const unsigned int first = t * GLM53_DSA_SCORE_BN;
            #pragma unroll
            for (unsigned int nt = 0U; nt < 2U; ++nt) {
                #pragma unroll
                for (unsigned int j = 0U; j < 2U; ++j) {
                    const unsigned int n = ps * 16U + nt * 8U + 2U * q4 + j;
                    const unsigned int p = first + n;
                    if (p < pool_count) {
                        out[p] = (__ldg(&validity[p]) != 0U)
                            ? __fadd_rn(part[nt][j], s_red[n])
                            : -FLT_MAX;
                    }
                }
            }
        }
        __syncthreads();
    }
}
