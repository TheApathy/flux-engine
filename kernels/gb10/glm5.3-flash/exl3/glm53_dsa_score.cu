// SPDX-License-Identifier: AGPL-3.0-only
// GLM-5.3 BF16 pooled-key score primitives for EXL3 on GB10 (sm_121a).
//
// cand-1 optimizations:
//   - atlas_glm53_dsa_score_bf16: 4-warp parallel head scoring with single
//     128-bit uint4 (__ldg) pool_key & weight staging + uint4 (__ldg) query
//     loads + half-warp shuffle reductions (288 barriers -> 2 barriers,
//     32x redundant pool_key reloads -> 1x).
//   - atlas_glm53_dsa_score_rows_bf16: compact 8 KiB uint4 BF16 shared query
//     cache, 128-bit uint4 (__ldg) pool_key loads scoring 2 pools per warp
//     simultaneously via half-warp LDS.128 broadcast and independent 16-head
//     half-warp reduce-scatter (17 shuffles/pool vs 63 in baseline).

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

template <unsigned int N>
__device__ __forceinline__ void glm53_dsa_scatter_halfwarp(float * values, unsigned int g) {
    const bool upper = (g & N) != 0U;
    #pragma unroll
    for (unsigned int i = 0U; i < N; ++i) {
        const float send = upper ? values[i] : values[N + i];
        const float kept = upper ? values[N + i] : values[i];
        values[i] = __fadd_rn(kept, __shfl_xor_sync(0xffffffffU, send, N));
    }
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
    __syncthreads();

    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int sub = lane >> 4U;
    const unsigned int g = lane & 15U;

    const uint4 kv = s_key[g];
    const __nv_bfloat162 * kb = reinterpret_cast<const __nv_bfloat162 *>(&kv);
    float2 kf[4];
    kf[0] = __bfloat1622float2(kb[0]);
    kf[1] = __bfloat1622float2(kb[1]);
    kf[2] = __bfloat1622float2(kb[2]);
    kf[3] = __bfloat1622float2(kb[3]);

    const __nv_bfloat16 * q_row = queries + row * GLM53_DSA_HEADS * GLM53_DSA_INDEX_DIM;
    const bool q_aligned = (((uintptr_t)q_row) & 15ULL) == 0ULL;
    float warp_acc = 0.0f;

    #pragma unroll
    for (unsigned int pair = 0U; pair < 4U; ++pair) {
        const unsigned int head_base = warp * 8U + pair * 2U;
        uint4 qv;
        if (q_aligned) {
            qv = __ldg(reinterpret_cast<const uint4 *>(q_row + head_base * GLM53_DSA_INDEX_DIM) + lane);
        } else {
            const __nv_bfloat16 * qp = q_row + (head_base + sub) * GLM53_DSA_INDEX_DIM + g * 8U;
            __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(&qv);
            #pragma unroll
            for (int c = 0; c < 8; ++c) dst[c] = __ldg(&qp[c]);
        }
        float dot = glm53_dsa_dot8_u4(qv, kf);
        dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffU, dot, 8));
        dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffU, dot, 4));
        dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffU, dot, 2));
        dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffU, dot, 1));
        if (g == 0U) {
            float hs = __fmul_rn(dot, GLM53_DSA_INV_SQRT_DIM);
            hs = hs < 0.0f ? 0.0f : hs;
            warp_acc = __fmaf_rn(s_weight[head_base + sub], hs, warp_acc);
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

extern "C" __global__ void __launch_bounds__(GLM53_DSA_SCORE_ROWS_THREADS, 4)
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

    __shared__ __align__(16) uint4 s_query[GLM53_DSA_HEADS * 16U]; // 8 KiB
    __shared__ float s_weight[GLM53_DSA_HEADS];

    const unsigned long long row = blockIdx.x;
    const unsigned int thread = threadIdx.x;
    const unsigned int lane = thread & 31U;
    const unsigned int warp = thread >> 5U;
    const unsigned int warps = GLM53_DSA_SCORE_ROWS_THREADS / 32U;

    const __nv_bfloat16 * q_row = queries + row * GLM53_DSA_HEADS * GLM53_DSA_INDEX_DIM;
    if ((((uintptr_t)q_row) & 15ULL) == 0ULL) {
        s_query[thread] = __ldg(reinterpret_cast<const uint4 *>(q_row) + thread);
        s_query[thread + 256U] = __ldg(reinterpret_cast<const uint4 *>(q_row) + thread + 256U);
    } else {
        __nv_bfloat16 * sq = reinterpret_cast<__nv_bfloat16 *>(s_query);
        for (unsigned int i = thread; i < GLM53_DSA_HEADS * GLM53_DSA_INDEX_DIM;
             i += GLM53_DSA_SCORE_ROWS_THREADS) {
            sq[i] = __ldg(&q_row[i]);
        }
    }
    if (thread < GLM53_DSA_HEADS) {
        s_weight[thread] = __fmul_rn(
            __bfloat162float(__ldg(&raw_head_weights[row * GLM53_DSA_HEADS + thread])),
            GLM53_DSA_INV_SQRT_HEADS);
    }
    __syncthreads();

    const unsigned int sub = lane >> 4U; // 0 or 1: 2 pools per warp!
    const unsigned int g = lane & 15U;   // 0..15
    const float w_lo = s_weight[g];
    const float w_hi = s_weight[16U + g];
    const unsigned long long batch_index = row / query_count;
    const __nv_bfloat16 * batch_keys =
        pool_keys + batch_index * (unsigned long long)pool_count * GLM53_DSA_INDEX_DIM;
    const bool k_aligned = (((uintptr_t)batch_keys) & 15ULL) == 0ULL;

    for (unsigned int pool_base = warp * 2U; pool_base < pool_count; pool_base += warps * 2U) {
        const unsigned int my_pool = pool_base + sub;
        const bool in_bounds = my_pool < pool_count;
        const bool valid = in_bounds &&
            (__ldg(&pool_validity[batch_index * pool_count + my_pool]) != 0U);

        if (in_bounds && !valid && g == 0U) {
            output_scores[row * pool_count + my_pool] = -FLT_MAX;
        }
        if (__all_sync(0xffffffffU, !valid)) {
            continue;
        }

        float2 kf[4];
        if (valid) {
            uint4 kv;
            const __nv_bfloat16 * kp = batch_keys + (unsigned long long)my_pool * GLM53_DSA_INDEX_DIM;
            if (k_aligned) {
                kv = __ldg(reinterpret_cast<const uint4 *>(kp) + g);
            } else {
                __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(&kv);
                #pragma unroll
                for (int c = 0; c < 8; ++c) dst[c] = __ldg(&kp[g * 8U + c]);
            }
            const __nv_bfloat162 * kb = reinterpret_cast<const __nv_bfloat162 *>(&kv);
            kf[0] = __bfloat1622float2(kb[0]);
            kf[1] = __bfloat1622float2(kb[1]);
            kf[2] = __bfloat1622float2(kb[2]);
            kf[3] = __bfloat1622float2(kb[3]);
        } else {
            kf[0] = make_float2(0.0f, 0.0f);
            kf[1] = make_float2(0.0f, 0.0f);
            kf[2] = make_float2(0.0f, 0.0f);
            kf[3] = make_float2(0.0f, 0.0f);
        }

        float vals[16];
        #pragma unroll
        for (unsigned int h = 0U; h < 16U; ++h) {
            vals[h] = glm53_dsa_dot8_u4(s_query[h * 16U + g], kf);
        }
        glm53_dsa_scatter_halfwarp<8U>(vals, g);
        glm53_dsa_scatter_halfwarp<4U>(vals, g);
        glm53_dsa_scatter_halfwarp<2U>(vals, g);
        glm53_dsa_scatter_halfwarp<1U>(vals, g);
        float hs0 = __fmul_rn(vals[0], GLM53_DSA_INV_SQRT_DIM);
        hs0 = hs0 < 0.0f ? 0.0f : hs0;
        float lane_term = __fmul_rn(w_lo, hs0);

        #pragma unroll
        for (unsigned int h = 0U; h < 16U; ++h) {
            vals[h] = glm53_dsa_dot8_u4(s_query[(16U + h) * 16U + g], kf);
        }
        glm53_dsa_scatter_halfwarp<8U>(vals, g);
        glm53_dsa_scatter_halfwarp<4U>(vals, g);
        glm53_dsa_scatter_halfwarp<2U>(vals, g);
        glm53_dsa_scatter_halfwarp<1U>(vals, g);
        float hs1 = __fmul_rn(vals[0], GLM53_DSA_INV_SQRT_DIM);
        hs1 = hs1 < 0.0f ? 0.0f : hs1;
        lane_term = __fmaf_rn(w_hi, hs1, lane_term);

        lane_term = __fadd_rn(lane_term, __shfl_xor_sync(0xffffffffU, lane_term, 8));
        lane_term = __fadd_rn(lane_term, __shfl_xor_sync(0xffffffffU, lane_term, 4));
        lane_term = __fadd_rn(lane_term, __shfl_xor_sync(0xffffffffU, lane_term, 2));
        lane_term = __fadd_rn(lane_term, __shfl_xor_sync(0xffffffffU, lane_term, 1));
        if (valid && g == 0U) {
            output_scores[row * pool_count + my_pool] = lane_term;
        }
    }
}
