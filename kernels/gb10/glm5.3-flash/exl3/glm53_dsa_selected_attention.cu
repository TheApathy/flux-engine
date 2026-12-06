// SPDX-License-Identifier: AGPL-3.0-only
// BF16 GLM-5.3 DSA selected-latent attention & head transpose for EXL3 on GB10 (sm_121a).
//
// cand-1 optimizations:
//   - atlas_glm53_dsa_transpose_heads_bf16: 128-bit uint4 (__ldg / STG.E.128)
//     vectorized transfers + shift/mask index decode (eliminates 64-bit integer
//     divides and 8x scalar load/store traffic).
//   - atlas_glm53_dsa_selected_attention_bf16: warp-shuffle bitonic sort for
//     stride <= 16 + parallel warp-prefix dedupe, register-resident query,
//     8-warp parallel uint4 (__ldg) scoring (20,480 barriers -> 1 barrier),
//     256-thread parallel softmax, and 4-way uint4 (__ldg) V accumulation.
//   - atlas_glm53_dsa_selected_attention_rows_bf16: warp-shuffle bitonic sort,
//     compact __nv_bfloat162 packed query registers (123 regs -> ~70 regs),
//     LDS.128 key reads, parallel 16-warp softmax denominator reduction
//     (replaces 2,048-step 8-thread serial bottleneck), and parallel 8x64
//     LDS.128 V tile accumulation with uint4 output stores.

#include <cuda_bf16.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#define GLM53_DSA_HEADS 64U
#define GLM53_DSA_LATENT 512U
#define GLM53_DSA_SELECTED 2051U
#define GLM53_DSA_SORT_WIDTH 4096U
#define GLM53_DSA_MAX_QUERIES 8192U
#define GLM53_DSA_MAX_POSITIONS 1048576U
#define GLM53_DSA_THREADS 256U
#define GLM53_DSA_MAX_GRID_YZ 65535ULL
#define GLM53_DSA_INVALID 0xffffffffU
#define GLM53_DSA_INV_SQRT_QK 0.0625f

__device__ __forceinline__ float glm53_attn_dot8_u4(uint4 qv, uint4 kv) {
    const __nv_bfloat162 * qb = reinterpret_cast<const __nv_bfloat162 *>(&qv);
    const __nv_bfloat162 * kb = reinterpret_cast<const __nv_bfloat162 *>(&kv);
    const float2 q0 = __bfloat1622float2(qb[0]);
    const float2 q1 = __bfloat1622float2(qb[1]);
    const float2 q2 = __bfloat1622float2(qb[2]);
    const float2 q3 = __bfloat1622float2(qb[3]);
    const float2 k0 = __bfloat1622float2(kb[0]);
    const float2 k1 = __bfloat1622float2(kb[1]);
    const float2 k2 = __bfloat1622float2(kb[2]);
    const float2 k3 = __bfloat1622float2(kb[3]);
    float s0 = __fmaf_rn(q0.x, k0.x, __fmul_rn(q0.y, k0.y));
    float s1 = __fmaf_rn(q1.x, k1.x, __fmul_rn(q1.y, k1.y));
    float s2 = __fmaf_rn(q2.x, k2.x, __fmul_rn(q2.y, k2.y));
    float s3 = __fmaf_rn(q3.x, k3.x, __fmul_rn(q3.y, k3.y));
    return __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
}

extern "C" __global__ void __launch_bounds__(GLM53_DSA_THREADS, 6)
atlas_glm53_dsa_transpose_heads_bf16(
        const __nv_bfloat16 * __restrict__ input,
        __nv_bfloat16 * __restrict__ output,
        unsigned int rows, unsigned int width,
        unsigned int to_head_major) {
    if (input == nullptr || output == nullptr || rows == 0U ||
        rows > GLM53_DSA_MAX_QUERIES ||
        (width != 256U && width != 512U) || to_head_major > 1U) return;

    // Caller launches ceil(elements / 256) CTAs of 256 threads. Each CTA owns
    // 256 BF16 elements = 32 uint4s (512 bytes), so warp 0 (threadIdx.x < 32)
    // of EVERY CTA performs 100% coalesced 128-bit uint4 transfers with zero
    // integer divisions and 100% overlapped CTA retirement!
    const bool aligned16 = ((((uintptr_t)input | (uintptr_t)output) & 15ULL) == 0ULL);
    if (aligned16) {
        if (threadIdx.x >= 32U) return;
        const unsigned int col_shift = (width == 512U) ? 6U : 5U;
        const unsigned int col_mask = (1U << col_shift) - 1U;
        const unsigned int total_vecs = (rows * GLM53_DSA_HEADS) << col_shift;
        unsigned int vec_idx = blockIdx.x * 32U + threadIdx.x;
        const unsigned int stride = gridDim.x * 32U;
        const uint4 * in4 = reinterpret_cast<const uint4 *>(input);
        uint4 * out4 = reinterpret_cast<uint4 *>(output);
        for (; vec_idx < total_vecs; vec_idx += stride) {
            const unsigned int col_vec = vec_idx & col_mask;
            const unsigned int pair = vec_idx >> col_shift;
            const unsigned int row = pair >> 6U;
            const unsigned int head = pair & 63U;
            const unsigned int head_major = ((head * rows + row) << col_shift) | col_vec;
            if (to_head_major != 0U) {
                out4[head_major] = __ldg(&in4[vec_idx]);
            } else {
                out4[vec_idx] = __ldg(&in4[head_major]);
            }
        }
        return;
    }

    const unsigned long long values =
        (unsigned long long)rows * GLM53_DSA_HEADS * width;
    unsigned long long index =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * blockDim.x;
    for (; index < values; index += stride) {
        const unsigned long long column = index % width;
        const unsigned long long pair = index / width;
        const unsigned long long row = pair / GLM53_DSA_HEADS;
        const unsigned long long head = pair % GLM53_DSA_HEADS;
        const unsigned long long head_major =
            (head * rows + row) * width + column;
        if (to_head_major != 0U) output[head_major] = __ldg(&input[index]);
        else output[index] = __ldg(&input[head_major]);
    }
}

extern "C" __global__ void __launch_bounds__(GLM53_DSA_THREADS, 2)
atlas_glm53_dsa_selected_attention_bf16(
        const __nv_bfloat16 * __restrict__ absorbed_query,
        const __nv_bfloat16 * __restrict__ latent_cache,
        const int * __restrict__ selected_indices,
        const unsigned int * __restrict__ sequence_lengths,
        const unsigned int * __restrict__ query_positions,
        const unsigned char * __restrict__ query_validity,
        __nv_bfloat16 * __restrict__ output_weighted_latent,
        unsigned int batch, unsigned int query_count,
        unsigned int kv_capacity) {
    const unsigned long long rows =
        (unsigned long long)batch * query_count;
    const unsigned long long expected_y =
        rows < GLM53_DSA_MAX_GRID_YZ ? rows : GLM53_DSA_MAX_GRID_YZ;
    const unsigned long long expected_z = expected_y == 0ULL ? 0ULL :
        (rows + expected_y - 1ULL) / expected_y;
    if (absorbed_query == nullptr || latent_cache == nullptr ||
        selected_indices == nullptr || sequence_lengths == nullptr ||
        query_positions == nullptr || query_validity == nullptr ||
        output_weighted_latent == nullptr || batch == 0U ||
        query_count == 0U || query_count > GLM53_DSA_MAX_QUERIES ||
        kv_capacity == 0U || kv_capacity > GLM53_DSA_MAX_POSITIONS ||
        blockDim.x != GLM53_DSA_THREADS || gridDim.x != GLM53_DSA_HEADS ||
        (unsigned long long)gridDim.y != expected_y ||
        (unsigned long long)gridDim.z != expected_z ||
        expected_z > GLM53_DSA_MAX_GRID_YZ) {
        return;
    }

    const unsigned long long row =
        (unsigned long long)blockIdx.y +
        (unsigned long long)gridDim.y * blockIdx.z;
    if (row >= rows) {
        return;
    }
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31U;
    const unsigned int warp = tid >> 5U;
    const unsigned int head = blockIdx.x;
    const unsigned long long output_base =
        (row * GLM53_DSA_HEADS + head) * GLM53_DSA_LATENT;

    const unsigned long long batch_index = row / query_count;
    const unsigned int sequence_length =
        (__ldg(&query_validity[row]) != 0U) ? __ldg(&sequence_lengths[batch_index]) : 0U;
    const unsigned int query_position =
        (sequence_length != 0U) ? __ldg(&query_positions[row]) : 0U;
    if (sequence_length == 0U || sequence_length > kv_capacity ||
        query_position >= sequence_length) {
        output_weighted_latent[output_base + tid] = __float2bfloat16_rn(0.0f);
        output_weighted_latent[output_base + tid + GLM53_DSA_THREADS] = __float2bfloat16_rn(0.0f);
        return;
    }

    __shared__ __align__(16) unsigned int s_sort[GLM53_DSA_SORT_WIDTH]; // 16 KiB (also V-reduce scratch)
    __shared__ unsigned int s_ordered[GLM53_DSA_SELECTED + 5U];         // 8.2 KiB
    __shared__ float s_logits[GLM53_DSA_SELECTED + 5U];                 // 8.2 KiB
    __shared__ float s_warp_red[8];
    __shared__ unsigned int s_warp_cnt[8];
    __shared__ unsigned int s_unique_count;

    for (unsigned int slot = tid; slot < GLM53_DSA_SORT_WIDTH; slot += GLM53_DSA_THREADS) {
        unsigned int admitted = GLM53_DSA_INVALID;
        if (slot < GLM53_DSA_SELECTED) {
            const int raw = __ldg(&selected_indices[row * GLM53_DSA_SELECTED + slot]);
            if (raw >= 0) {
                const unsigned int candidate = (unsigned int)raw;
                if (candidate < sequence_length &&
                    candidate <= query_position &&
                    candidate < kv_capacity) {
                    admitted = candidate;
                }
            }
        }
        s_sort[slot] = admitted;
    }
    __syncthreads();

    // 4096-wide ascending bitonic sort with warp-shuffle stages for stride <= 16
    for (unsigned int width = 2U; width <= GLM53_DSA_SORT_WIDTH; width <<= 1U) {
        unsigned int stride = width >> 1U;
        for (; stride >= 32U; stride >>= 1U) {
            for (unsigned int left = tid; left < GLM53_DSA_SORT_WIDTH; left += GLM53_DSA_THREADS) {
                const unsigned int right = left ^ stride;
                if (right > left) {
                    const bool ascending = (left & width) == 0U;
                    const unsigned int a = s_sort[left];
                    const unsigned int b = s_sort[right];
                    if (ascending ? (a > b) : (a < b)) {
                        s_sort[left] = b;
                        s_sort[right] = a;
                    }
                }
            }
            __syncthreads();
        }
        if (stride != 0U) {
            #pragma unroll
            for (unsigned int blk = 0U; blk < GLM53_DSA_SORT_WIDTH; blk += GLM53_DSA_THREADS) {
                const unsigned int idx = blk + tid;
                unsigned int v = s_sort[idx];
                const bool asc = (idx & width) == 0U;
                for (unsigned int s = stride; s != 0U; s >>= 1U) {
                    const bool upper = (lane & s) != 0U;
                    const unsigned int p = __shfl_xor_sync(0xffffffffU, v, (int)s);
                    if (asc ? (upper ? (v < p) : (v > p))
                            : (upper ? (v > p) : (v < p))) {
                        v = p;
                    }
                }
                s_sort[idx] = v;
            }
            __syncthreads();
        }
    }

    // Parallel warp-prefix deduplication (16 elements per thread across 256 threads)
    {
        unsigned int vals[16];
        unsigned short keep_mask = 0U;
        unsigned int local = 0U;
        const unsigned int base = tid * 16U;
        unsigned int prev = (base > 0U) ? s_sort[base - 1U] : GLM53_DSA_INVALID;
        #pragma unroll
        for (unsigned int e = 0U; e < 16U; ++e) {
            const unsigned int v = s_sort[base + e];
            vals[e] = v;
            const bool k = (v != GLM53_DSA_INVALID) && (base + e == 0U || v != prev);
            if (k) {
                keep_mask |= (unsigned short)(1U << e);
                ++local;
            }
            prev = v;
        }
        unsigned int incl = local;
        #pragma unroll
        for (unsigned int off = 1U; off < 32U; off <<= 1U) {
            const unsigned int o = __shfl_up_sync(0xffffffffU, incl, off);
            if (lane >= off) incl += o;
        }
        if (lane == 31U) s_warp_cnt[warp] = incl;
        __syncthreads();
        unsigned int out_pos = incl - local;
        #pragma unroll
        for (unsigned int w = 0U; w < 8U; ++w) {
            if (w < warp) out_pos += s_warp_cnt[w];
        }
        #pragma unroll
        for (unsigned int e = 0U; e < 16U; ++e) {
            if ((keep_mask & (1U << e)) != 0U) {
                s_ordered[out_pos++] = vals[e];
            }
        }
        if (tid == GLM53_DSA_THREADS - 1U) {
            s_unique_count = out_pos;
        }
    }
    __syncthreads();

    const unsigned int count = s_unique_count;
    if (count == 0U) {
        output_weighted_latent[output_base + tid] = __float2bfloat16_rn(0.0f);
        output_weighted_latent[output_base + tid + GLM53_DSA_THREADS] = __float2bfloat16_rn(0.0f);
        return;
    }

    const __nv_bfloat16 * q_ptr = absorbed_query + output_base;
    const __nv_bfloat16 * cache_base =
        latent_cache + batch_index * (unsigned long long)kv_capacity * GLM53_DSA_LATENT;
    const bool vec_aligned =
        ((((uintptr_t)q_ptr | (uintptr_t)cache_base | (uintptr_t)(output_weighted_latent + output_base)) & 15ULL) == 0ULL);

    // 8-warp parallel scoring: each warp holds all 512 BF16 query elements in 2 uint4s/lane!
    {
        uint4 q0, q1;
        if (vec_aligned) {
            const uint4 * q4 = reinterpret_cast<const uint4 *>(q_ptr);
            q0 = __ldg(&q4[lane]);
            q1 = __ldg(&q4[lane + 32U]);
        } else {
            __nv_bfloat16 * d0 = reinterpret_cast<__nv_bfloat16 *>(&q0);
            __nv_bfloat16 * d1 = reinterpret_cast<__nv_bfloat16 *>(&q1);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                d0[c] = __ldg(&q_ptr[lane * 8U + c]);
                d1[c] = __ldg(&q_ptr[256U + lane * 8U + c]);
            }
        }
        for (unsigned int item = warp; item < count; item += 8U) {
            const __nv_bfloat16 * kp =
                cache_base + (unsigned long long)s_ordered[item] * GLM53_DSA_LATENT;
            uint4 k0, k1;
            if (vec_aligned) {
                const uint4 * k4 = reinterpret_cast<const uint4 *>(kp);
                k0 = __ldg(&k4[lane]);
                k1 = __ldg(&k4[lane + 32U]);
            } else {
                __nv_bfloat16 * d0 = reinterpret_cast<__nv_bfloat16 *>(&k0);
                __nv_bfloat16 * d1 = reinterpret_cast<__nv_bfloat16 *>(&k1);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    d0[c] = __ldg(&kp[lane * 8U + c]);
                    d1[c] = __ldg(&kp[256U + lane * 8U + c]);
                }
            }
            float dot = __fadd_rn(glm53_attn_dot8_u4(q0, k0), glm53_attn_dot8_u4(q1, k1));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffU, dot, off));
            }
            if (lane == 0U) {
                s_logits[item] = __fmul_rn(dot, GLM53_DSA_INV_SQRT_QK);
            }
        }
    }
    __syncthreads();

    // 256-thread parallel softmax (exact bf16 probability quantization)
    float local_max = -FLT_MAX;
    for (unsigned int i = tid; i < count; i += GLM53_DSA_THREADS) {
        local_max = fmaxf(local_max, s_logits[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffU, local_max, off));
    }
    if (lane == 0U) s_warp_red[warp] = local_max;
    __syncthreads();
    if (warp == 0U) {
        float m = (lane < 8U) ? s_warp_red[lane] : -FLT_MAX;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, 1));
        if (lane == 0U) s_warp_red[0] = m;
    }
    __syncthreads();
    const float max_logit = s_warp_red[0];

    float local_sum = 0.0f;
    for (unsigned int i = tid; i < count; i += GLM53_DSA_THREADS) {
        const float e = expf(__fsub_rn(s_logits[i], max_logit));
        s_logits[i] = e;
        local_sum = __fadd_rn(local_sum, e);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum = __fadd_rn(local_sum, __shfl_xor_sync(0xffffffffU, local_sum, off));
    }
    if (lane == 0U) s_warp_red[warp] = local_sum;
    __syncthreads();
    if (warp == 0U) {
        float s = (lane < 8U) ? s_warp_red[lane] : 0.0f;
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffU, s, 4));
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffU, s, 2));
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffU, s, 1));
        if (lane == 0U) s_warp_red[0] = s;
    }
    __syncthreads();
    const float denom = s_warp_red[0];

    for (unsigned int i = tid; i < count; i += GLM53_DSA_THREADS) {
        s_logits[i] = __bfloat162float(__float2bfloat16_rn(s_logits[i] / denom));
    }
    __syncthreads();

    // 4-group x 64-thread 128-bit uint4 (__ldg) weighted V accumulation
    const unsigned int col_vec = tid & 63U; // 64 * 8 = 512 BF16 columns
    const unsigned int grp = tid >> 6U;     // 0..3
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int item = grp; item < count; item += 4U) {
        const float p = s_logits[item];
        const __nv_bfloat16 * vp =
            cache_base + (unsigned long long)s_ordered[item] * GLM53_DSA_LATENT + col_vec * 8U;
        uint4 vv;
        if (vec_aligned) {
            vv = __ldg(reinterpret_cast<const uint4 *>(vp));
        } else {
            __nv_bfloat16 * dv = reinterpret_cast<__nv_bfloat16 *>(&vv);
            #pragma unroll
            for (int c = 0; c < 8; ++c) dv[c] = __ldg(&vp[c]);
        }
        const __nv_bfloat162 * vb = reinterpret_cast<const __nv_bfloat162 *>(&vv);
        const float2 v0 = __bfloat1622float2(vb[0]);
        const float2 v1 = __bfloat1622float2(vb[1]);
        const float2 v2 = __bfloat1622float2(vb[2]);
        const float2 v3 = __bfloat1622float2(vb[3]);
        acc[0] = __fmaf_rn(p, v0.x, acc[0]);
        acc[1] = __fmaf_rn(p, v0.y, acc[1]);
        acc[2] = __fmaf_rn(p, v1.x, acc[2]);
        acc[3] = __fmaf_rn(p, v1.y, acc[3]);
        acc[4] = __fmaf_rn(p, v2.x, acc[4]);
        acc[5] = __fmaf_rn(p, v2.y, acc[5]);
        acc[6] = __fmaf_rn(p, v3.x, acc[6]);
        acc[7] = __fmaf_rn(p, v3.y, acc[7]);
    }

    // Reuse 16 KiB s_sort as float[4][512] (8 KiB) to combine the 4 item-groups!
    float * s_vred = reinterpret_cast<float *>(s_sort);
    if (grp > 0U) {
        float4 * dst4 = reinterpret_cast<float4 *>(s_vred + (grp - 1U) * GLM53_DSA_LATENT + col_vec * 8U);
        dst4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        dst4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    __syncthreads();

    if (grp == 0U) {
        #pragma unroll
        for (unsigned int g_other = 0U; g_other < 3U; ++g_other) {
            const float4 * src4 =
                reinterpret_cast<const float4 *>(s_vred + g_other * GLM53_DSA_LATENT + col_vec * 8U);
            const float4 a0 = src4[0];
            const float4 a1 = src4[1];
            acc[0] = __fadd_rn(acc[0], a0.x);
            acc[1] = __fadd_rn(acc[1], a0.y);
            acc[2] = __fadd_rn(acc[2], a0.z);
            acc[3] = __fadd_rn(acc[3], a0.w);
            acc[4] = __fadd_rn(acc[4], a1.x);
            acc[5] = __fadd_rn(acc[5], a1.y);
            acc[6] = __fadd_rn(acc[6], a1.z);
            acc[7] = __fadd_rn(acc[7], a1.w);
        }
        uint4 out_u4;
        __nv_bfloat162 * ob = reinterpret_cast<__nv_bfloat162 *>(&out_u4);
        ob[0] = __floats2bfloat162_rn(acc[0], acc[1]);
        ob[1] = __floats2bfloat162_rn(acc[2], acc[3]);
        ob[2] = __floats2bfloat162_rn(acc[4], acc[5]);
        ob[3] = __floats2bfloat162_rn(acc[6], acc[7]);
        __nv_bfloat16 * out_ptr = output_weighted_latent + output_base + col_vec * 8U;
        if (vec_aligned) {
            *reinterpret_cast<uint4 *>(out_ptr) = out_u4;
        } else {
            const __nv_bfloat16 * os = reinterpret_cast<const __nv_bfloat16 *>(&out_u4);
            #pragma unroll
            for (int c = 0; c < 8; ++c) out_ptr[c] = os[c];
        }
    }
}

// ============================================================================
// Row-shared selected-latent attention (ATLAS_GLM53_DSA_SELECTED_ROWS=1)
// cand-1: __fmaf_rn fused multiply-add (2x FP32 throughput under --fmad=false),
//         warp-shuffle bitonic sort, uint4 packed Q registers, parallel 16-warp
//         softmax reductions, and exact BF16 probability quantization.
// ============================================================================
#define GLM53_DSA_ROWS_THREADS 512U
#define GLM53_DSA_ROWS_GROUP 8U
#define GLM53_DSA_ROWS_TILE 8U
#define GLM53_DSA_ROWS_SCORE_BYTES (GLM53_DSA_SELECTED * GLM53_DSA_ROWS_GROUP * 4U)
#define GLM53_DSA_ROWS_ORDER_BYTES 8224U
#define GLM53_DSA_ROWS_TILE_BYTES (GLM53_DSA_ROWS_TILE * GLM53_DSA_LATENT * 2U)
#define GLM53_DSA_ROWS_SCRATCH_BYTES \
    (2U * GLM53_DSA_ROWS_TILE_BYTES > GLM53_DSA_SORT_WIDTH * 4U ? \
     2U * GLM53_DSA_ROWS_TILE_BYTES : GLM53_DSA_SORT_WIDTH * 4U)
#define GLM53_DSA_ROWS_SHARED \
    (GLM53_DSA_ROWS_SCORE_BYTES + GLM53_DSA_ROWS_ORDER_BYTES + GLM53_DSA_ROWS_SCRATCH_BYTES)

__device__ __forceinline__ void glm53_dsa_rows_cp16(void * shared, const void * global) {
    const unsigned address = (unsigned)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(global));
}

__device__ __forceinline__ void glm53_dsa_rows_stage8(
        __nv_bfloat16 * tile, const __nv_bfloat16 * cache,
        const unsigned int * ordered, unsigned int first, unsigned int n,
        unsigned int thread) {
    const unsigned int total = n << 6U; // n * 64 chunks (<= 512)
    if (thread < total) {
        const unsigned int item = thread >> 6U;
        const unsigned int column = (thread & 63U) << 3U;
        glm53_dsa_rows_cp16(
            tile + item * GLM53_DSA_LATENT + column,
            cache + (unsigned long long)ordered[first + item] * GLM53_DSA_LATENT + column);
    }
    asm volatile("cp.async.commit_group;");
}

extern "C" __global__ void __launch_bounds__(GLM53_DSA_ROWS_THREADS, 1)
atlas_glm53_dsa_selected_attention_rows_bf16(
        const __nv_bfloat16 * __restrict__ absorbed_query,
        const __nv_bfloat16 * __restrict__ latent_cache,
        const int * __restrict__ selected_indices,
        const unsigned int * __restrict__ sequence_lengths,
        const unsigned int * __restrict__ query_positions,
        const unsigned char * __restrict__ query_validity,
        __nv_bfloat16 * __restrict__ output_weighted_latent,
        unsigned int batch, unsigned int query_count,
        unsigned int kv_capacity) {
    const unsigned long long rows =
        (unsigned long long)batch * query_count;
    if (absorbed_query == nullptr || latent_cache == nullptr ||
        selected_indices == nullptr || sequence_lengths == nullptr ||
        query_positions == nullptr || query_validity == nullptr ||
        output_weighted_latent == nullptr || batch == 0U ||
        query_count == 0U || query_count > GLM53_DSA_MAX_QUERIES ||
        kv_capacity == 0U || kv_capacity > GLM53_DSA_MAX_POSITIONS ||
        blockDim.x != GLM53_DSA_ROWS_THREADS ||
        (unsigned long long)gridDim.x != rows || gridDim.y != 1U ||
        gridDim.z != 1U) {
        return;
    }

    extern __shared__ __align__(16) unsigned char rows_shared[];
    float * scores = reinterpret_cast<float *>(rows_shared);
    unsigned int * ordered =
        reinterpret_cast<unsigned int *>(rows_shared + GLM53_DSA_ROWS_SCORE_BYTES);
    unsigned int * network = reinterpret_cast<unsigned int *>(
        rows_shared + GLM53_DSA_ROWS_SCORE_BYTES + GLM53_DSA_ROWS_ORDER_BYTES);
    __nv_bfloat16 * tiles = reinterpret_cast<__nv_bfloat16 *>(network);

    __shared__ float denominators[GLM53_DSA_ROWS_GROUP];
    __shared__ float s_half_sums[16];
    __shared__ unsigned int unique_count;

    const unsigned long long row = blockIdx.x;
    const unsigned int thread = threadIdx.x;
    const unsigned int lane = thread & 31U;
    const unsigned int warp = thread >> 5U;
    const unsigned long long row_base = row * GLM53_DSA_HEADS * GLM53_DSA_LATENT;

    const unsigned long long batch_index = row / query_count;
    const unsigned int sequence_length =
        (__ldg(&query_validity[row]) != 0U) ? __ldg(&sequence_lengths[batch_index]) : 0U;
    const unsigned int query_position =
        (sequence_length != 0U) ? __ldg(&query_positions[row]) : 0U;
    if (sequence_length == 0U || sequence_length > kv_capacity ||
        query_position >= sequence_length) {
        for (unsigned int i = thread; i < GLM53_DSA_HEADS * GLM53_DSA_LATENT;
             i += GLM53_DSA_ROWS_THREADS) {
            output_weighted_latent[row_base + i] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    for (unsigned int slot = thread; slot < GLM53_DSA_SORT_WIDTH;
         slot += GLM53_DSA_ROWS_THREADS) {
        unsigned int admitted = GLM53_DSA_INVALID;
        if (slot < GLM53_DSA_SELECTED) {
            const int raw = __ldg(&selected_indices[row * GLM53_DSA_SELECTED + slot]);
            if (raw >= 0) {
                const unsigned int candidate = (unsigned int)raw;
                if (candidate < sequence_length &&
                    candidate <= query_position &&
                    candidate < kv_capacity) {
                    admitted = candidate;
                }
            }
        }
        network[slot] = admitted;
    }
    __syncthreads();

    for (unsigned int width = 2U; width <= GLM53_DSA_SORT_WIDTH; width <<= 1U) {
        unsigned int stride = width >> 1U;
        for (; stride >= 32U; stride >>= 1U) {
            for (unsigned int left = thread; left < GLM53_DSA_SORT_WIDTH;
                 left += GLM53_DSA_ROWS_THREADS) {
                const unsigned int right = left ^ stride;
                if (right > left) {
                    const bool ascending = (left & width) == 0U;
                    const unsigned int a = network[left];
                    const unsigned int b = network[right];
                    if (ascending ? (a > b) : (a < b)) {
                        network[left] = b;
                        network[right] = a;
                    }
                }
            }
            __syncthreads();
        }
        if (stride != 0U) {
            #pragma unroll
            for (unsigned int blk = 0U; blk < GLM53_DSA_SORT_WIDTH; blk += GLM53_DSA_ROWS_THREADS) {
                const unsigned int idx = blk + thread;
                unsigned int v = network[idx];
                const bool asc = (idx & width) == 0U;
                for (unsigned int s = stride; s != 0U; s >>= 1U) {
                    const bool upper = (lane & s) != 0U;
                    const unsigned int p = __shfl_xor_sync(0xffffffffU, v, (int)s);
                    if (asc ? (upper ? (v < p) : (v > p))
                            : (upper ? (v > p) : (v < p))) {
                        v = p;
                    }
                }
                network[idx] = v;
            }
            __syncthreads();
        }
    }

    {
        __shared__ unsigned int warp_counts[GLM53_DSA_ROWS_THREADS / 32U];
        const unsigned int per_thread = GLM53_DSA_SORT_WIDTH / GLM53_DSA_ROWS_THREADS;
        unsigned int keep[per_thread];
        unsigned int value[per_thread];
        unsigned int local = 0U;
        #pragma unroll
        for (unsigned int e = 0U; e < per_thread; ++e) {
            const unsigned int slot = thread * per_thread + e;
            value[e] = network[slot];
            keep[e] = value[e] != GLM53_DSA_INVALID &&
                (slot == 0U || network[slot - 1U] != value[e]) ? 1U : 0U;
            local += keep[e];
        }
        unsigned int inclusive = local;
        #pragma unroll
        for (unsigned int offset = 1U; offset < 32U; offset <<= 1U) {
            const unsigned int other = __shfl_up_sync(0xffffffffU, inclusive, offset);
            if (lane >= offset) inclusive += other;
        }
        if (lane == 31U) warp_counts[warp] = inclusive;
        __syncthreads();
        unsigned int before = inclusive - local;
        for (unsigned int w = 0U; w < warp; ++w) before += warp_counts[w];
        #pragma unroll
        for (unsigned int e = 0U; e < per_thread; ++e) {
            if (keep[e] != 0U) ordered[before++] = value[e];
        }
        if (thread == GLM53_DSA_ROWS_THREADS - 1U) unique_count = before;
    }
    __syncthreads();

    const unsigned int count = unique_count;
    if (count == 0U) {
        for (unsigned int i = thread; i < GLM53_DSA_HEADS * GLM53_DSA_LATENT;
             i += GLM53_DSA_ROWS_THREADS) {
            output_weighted_latent[row_base + i] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    const __nv_bfloat16 * cache =
        latent_cache + batch_index * (unsigned long long)kv_capacity * GLM53_DSA_LATENT;
    const unsigned int tile_count = (count + GLM53_DSA_ROWS_TILE - 1U) / GLM53_DSA_ROWS_TILE;
    const bool q_aligned = (((uintptr_t)(absorbed_query + row_base)) & 15ULL) == 0ULL;
    const bool upper16 = (lane & 16U) != 0U;
    const bool upper8 = (lane & 8U) != 0U;

    for (unsigned int group = 0U; group < GLM53_DSA_HEADS; group += GLM53_DSA_ROWS_GROUP) {
        {
            const unsigned int quad = warp & 1U;
            const unsigned int slot = warp >> 1U;
            uint4 q_u4[4][2];
            #pragma unroll
            for (unsigned int h = 0U; h < 4U; ++h) {
                const __nv_bfloat16 * q_ptr = absorbed_query + row_base +
                    (unsigned long long)(group + quad * 4U + h) * GLM53_DSA_LATENT;
                if (q_aligned) {
                    const uint4 * q4 = reinterpret_cast<const uint4 *>(q_ptr);
                    q_u4[h][0] = __ldg(&q4[lane]);
                    q_u4[h][1] = __ldg(&q4[lane + 32U]);
                } else {
                    __nv_bfloat16 * d0 = reinterpret_cast<__nv_bfloat16 *>(&q_u4[h][0]);
                    __nv_bfloat16 * d1 = reinterpret_cast<__nv_bfloat16 *>(&q_u4[h][1]);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        d0[c] = __ldg(&q_ptr[lane * 8U + c]);
                        d1[c] = __ldg(&q_ptr[256U + lane * 8U + c]);
                    }
                }
            }
            glm53_dsa_rows_stage8(tiles, cache, ordered, 0U,
                                  min(count, GLM53_DSA_ROWS_TILE), thread);
            for (unsigned int t = 0U; t < tile_count; ++t) {
                const unsigned int first = t * GLM53_DSA_ROWS_TILE;
                const unsigned int n = min(count - first, GLM53_DSA_ROWS_TILE);
                if (t + 1U < tile_count) {
                    const unsigned int next = first + GLM53_DSA_ROWS_TILE;
                    glm53_dsa_rows_stage8(
                        tiles + ((t + 1U) & 1U) * GLM53_DSA_ROWS_TILE * GLM53_DSA_LATENT,
                        cache, ordered, next, min(count - next, GLM53_DSA_ROWS_TILE),
                        thread);
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
                __syncthreads();
                if (slot < n) {
                    const uint4 * k4 = reinterpret_cast<const uint4 *>(
                        tiles + (t & 1U) * GLM53_DSA_ROWS_TILE * GLM53_DSA_LATENT +
                        slot * GLM53_DSA_LATENT);
                    const uint4 k0 = k4[lane];
                    const uint4 k1 = k4[lane + 32U];
                    float v[4];
                    #pragma unroll
                    for (unsigned int h = 0U; h < 4U; ++h) {
                        v[h] = __fadd_rn(glm53_attn_dot8_u4(q_u4[h][0], k0),
                                         glm53_attn_dot8_u4(q_u4[h][1], k1));
                    }
                    const float send0 = upper16 ? v[0] : v[2];
                    const float send1 = upper16 ? v[1] : v[3];
                    const float got0 = __shfl_xor_sync(0xffffffffU, send0, 16U);
                    const float got1 = __shfl_xor_sync(0xffffffffU, send1, 16U);
                    const float w0 = __fadd_rn(upper16 ? v[2] : v[0], got0);
                    const float w1 = __fadd_rn(upper16 ? v[3] : v[1], got1);
                    const float got = __shfl_xor_sync(0xffffffffU, upper8 ? w0 : w1, 8U);
                    float x = __fadd_rn(upper8 ? w1 : w0, got);
                    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffU, x, 4U));
                    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffU, x, 2U));
                    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffU, x, 1U));
                    if ((lane & 7U) == 0U) {
                        scores[(first + slot) * GLM53_DSA_ROWS_GROUP + quad * 4U + (lane >> 3U)] =
                            __fmul_rn(x, GLM53_DSA_INV_SQRT_QK);
                    }
                }
                __syncthreads();
            }
        }

        // Parallel 16-warp max
        {
            const unsigned int h = warp >> 1U;
            const unsigned int sub = warp & 1U;
            float maximum = -FLT_MAX;
            for (unsigned int item = sub * 32U + lane; item < count; item += 64U) {
                maximum = fmaxf(maximum, scores[item * GLM53_DSA_ROWS_GROUP + h]);
            }
            #pragma unroll
            for (unsigned int offset = 16U; offset != 0U; offset >>= 1U) {
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, offset));
            }
            if (lane == 0U) s_half_sums[warp] = maximum;
        }
        __syncthreads();
        if (thread < GLM53_DSA_ROWS_GROUP) {
            denominators[thread] = fmaxf(s_half_sums[thread * 2U], s_half_sums[thread * 2U + 1U]);
        }
        __syncthreads();

        glm53_dsa_rows_stage8(tiles, cache, ordered, 0U,
                              min(count, GLM53_DSA_ROWS_TILE), thread);
        for (unsigned int index = thread; index < GLM53_DSA_ROWS_GROUP * count;
             index += GLM53_DSA_ROWS_THREADS) {
            scores[index] = expf(__fsub_rn(scores[index], denominators[index & 7U]));
        }
        __syncthreads();

        // Parallel 16-warp denominator reduction
        {
            const unsigned int h = warp >> 1U;
            const unsigned int sub = warp & 1U;
            float s = 0.0f;
            for (unsigned int item = sub * 32U + lane; item < count; item += 64U) {
                s = __fadd_rn(s, scores[item * GLM53_DSA_ROWS_GROUP + h]);
            }
            #pragma unroll
            for (unsigned int offset = 16U; offset != 0U; offset >>= 1U) {
                s = __fadd_rn(s, __shfl_xor_sync(0xffffffffU, s, offset));
            }
            if (lane == 0U) s_half_sums[warp] = s;
        }
        __syncthreads();
        if (thread < GLM53_DSA_ROWS_GROUP) {
            denominators[thread] = __fadd_rn(s_half_sums[thread * 2U], s_half_sums[thread * 2U + 1U]);
        }
        __syncthreads();

        for (unsigned int index = thread; index < GLM53_DSA_ROWS_GROUP * count;
             index += GLM53_DSA_ROWS_THREADS) {
            scores[index] = __bfloat162float(__float2bfloat16_rn(
                scores[index] / denominators[index & 7U]));
        }

        // FMA-accelerated V accumulation (8 registers per thread, unrolled tile!)
        {
            float sums[GLM53_DSA_ROWS_GROUP];
            #pragma unroll
            for (unsigned int h = 0U; h < GLM53_DSA_ROWS_GROUP; ++h) sums[h] = 0.0f;

            for (unsigned int t = 0U; t < tile_count; ++t) {
                const unsigned int first = t * GLM53_DSA_ROWS_TILE;
                const unsigned int n = min(count - first, GLM53_DSA_ROWS_TILE);
                if (t + 1U < tile_count) {
                    const unsigned int next = first + GLM53_DSA_ROWS_TILE;
                    glm53_dsa_rows_stage8(
                        tiles + ((t + 1U) & 1U) * GLM53_DSA_ROWS_TILE * GLM53_DSA_LATENT,
                        cache, ordered, next, min(count - next, GLM53_DSA_ROWS_TILE),
                        thread);
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
                __syncthreads();

                const __nv_bfloat16 * cur_tile =
                    tiles + (t & 1U) * GLM53_DSA_ROWS_TILE * GLM53_DSA_LATENT;
                if (n == GLM53_DSA_ROWS_TILE) {
                    #pragma unroll
                    for (unsigned int local = 0U; local < GLM53_DSA_ROWS_TILE; ++local) {
                        const float val = __bfloat162float(cur_tile[local * GLM53_DSA_LATENT + thread]);
                        const float * p = scores + (first + local) * GLM53_DSA_ROWS_GROUP;
                        const float4 p0 = *reinterpret_cast<const float4 *>(p);
                        const float4 p1 = *reinterpret_cast<const float4 *>(p + 4U);
                        sums[0] = __fmaf_rn(p0.x, val, sums[0]);
                        sums[1] = __fmaf_rn(p0.y, val, sums[1]);
                        sums[2] = __fmaf_rn(p0.z, val, sums[2]);
                        sums[3] = __fmaf_rn(p0.w, val, sums[3]);
                        sums[4] = __fmaf_rn(p1.x, val, sums[4]);
                        sums[5] = __fmaf_rn(p1.y, val, sums[5]);
                        sums[6] = __fmaf_rn(p1.z, val, sums[6]);
                        sums[7] = __fmaf_rn(p1.w, val, sums[7]);
                    }
                } else {
                    for (unsigned int local = 0U; local < n; ++local) {
                        const float val = __bfloat162float(cur_tile[local * GLM53_DSA_LATENT + thread]);
                        const float * p = scores + (first + local) * GLM53_DSA_ROWS_GROUP;
                        const float4 p0 = *reinterpret_cast<const float4 *>(p);
                        const float4 p1 = *reinterpret_cast<const float4 *>(p + 4U);
                        sums[0] = __fmaf_rn(p0.x, val, sums[0]);
                        sums[1] = __fmaf_rn(p0.y, val, sums[1]);
                        sums[2] = __fmaf_rn(p0.z, val, sums[2]);
                        sums[3] = __fmaf_rn(p0.w, val, sums[3]);
                        sums[4] = __fmaf_rn(p1.x, val, sums[4]);
                        sums[5] = __fmaf_rn(p1.y, val, sums[5]);
                        sums[6] = __fmaf_rn(p1.z, val, sums[6]);
                        sums[7] = __fmaf_rn(p1.w, val, sums[7]);
                    }
                }
                __syncthreads();
            }

            #pragma unroll
            for (unsigned int h = 0U; h < GLM53_DSA_ROWS_GROUP; ++h) {
                output_weighted_latent[row_base +
                    (unsigned long long)(group + h) * GLM53_DSA_LATENT + thread] =
                    __float2bfloat16_rn(sums[h]);
            }
        }
    }
}

// Dense causal prefix kernel (unchanged signature/contract for <= 2051 prefix)
#define LOAD_KV_TILE_512(cache, bt, smem_ptr, kv_s, kv_l, kvh, t, stride) \
    do { \
        (void)(bt); \
        (void)(kvh); \
        const unsigned int _cpr = HDIM_512 / 8U; \
        for (unsigned int _i = (t); _i < TILE_CHUNKS_512; _i += (stride)) { \
            const unsigned int _row = _i / _cpr; \
            const unsigned int _col = (_i % _cpr) * 8U; \
            const unsigned int _pos = (kv_s) + _row; \
            if (_pos < (kv_l)) { \
                const void* _gm = (const void*)((cache) + \
                    (unsigned long long)_pos * HDIM_512 + _col); \
                atlas_cp16(&(smem_ptr)[_row * HDIM_512 + _col], _gm); \
            } else { \
                *((uint4*)&(smem_ptr)[_row * HDIM_512 + _col]) = \
                    make_uint4(0U, 0U, 0U, 0U); \
            } \
        } \
    } while (0)

#define KERNEL_NAME atlas_glm53_dsa_dense_causal_bf16
#define K_CACHE_TYPE const __nv_bfloat16* __restrict__
#define V_CACHE_TYPE const __nv_bfloat16* __restrict__
#define KERNEL_EXTRA_PARAMS , const float inv_sqrt_d
#define KERNEL_PREAMBLE /* contiguous one-KV-head latent cache */

#ifndef GLM53_ATLAS_CP16_DEFINED
#define GLM53_ATLAS_CP16_DEFINED
__device__ __forceinline__ void atlas_cp16(void* smem_dst, const void* gmem_src) {
    unsigned _s = __cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(_s), "l"(gmem_src));
}
#endif
#include "../../common/prefill_paged_compute_512.cuh"
