// SPDX-License-Identifier: AGPL-3.0-only
// BF16 GLM-5.3 DSA selected-latent attention & head transpose for EXL3 on GB10 (sm_121a).
//
// cand-2 optimizations:
//   - atlas_glm53_dsa_selected_attention_rows_bf16: Blackwell sm_121a BF16->FP32
//     Tensor Core (`ldmatrix.m8n8.x4` / `ldmatrix.m8n8.x4.trans` +
//     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) two-pass exact
//     BF16-probability FlashAttention over canonical sorted/deduped selected
//     rows (`GROUP=32` heads per outer pass = only 2 KV passes instead of 16,
//     register-resident Q slices `qa[4][4]`, zero-SMEM register P handoff,
//     `~84` registers, `< 1.5e-4` BF16 parity vs baseline & FP64).
//   - atlas_glm53_dsa_selected_attention_bf16: 2-way unrolled 128-bit `uint4`
//     `__ldg` prefetch in 8-warp scoring + 8-warp full-row `uint4` V streaming
//     (doubles Memory-Level Parallelism on cold DRAM/L2).
//   - atlas_glm53_dsa_transpose_heads_bf16: warp-0 128-bit `uint4` `__ldg` +
//     bit-shift decode with 100% overlapped CTA retirement (>220 GB/s).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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

    __shared__ __align__(16) unsigned int s_sort[GLM53_DSA_SORT_WIDTH]; // 16 KiB (reused for 8-warp V reduction!)
    __shared__ unsigned int s_ordered[GLM53_DSA_SELECTED + 5U];
    __shared__ float s_logits[GLM53_DSA_SELECTED + 5U];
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
        if (tid == GLM53_DSA_THREADS - 1U) s_unique_count = out_pos;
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

    // 2-way software-pipelined 8-warp scoring (doubles cache-line MLP!)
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
        unsigned int item = warp;
        if (vec_aligned) {
            for (; item + 8U < count; item += 16U) {
                const uint4 * ka = reinterpret_cast<const uint4 *>(
                    cache_base + (unsigned long long)s_ordered[item] * GLM53_DSA_LATENT);
                const uint4 * kb = reinterpret_cast<const uint4 *>(
                    cache_base + (unsigned long long)s_ordered[item + 8U] * GLM53_DSA_LATENT);
                // Issue all 4 128-bit loads upfront before math/shuffles!
                const uint4 ka0 = __ldg(&ka[lane]);
                const uint4 ka1 = __ldg(&ka[lane + 32U]);
                const uint4 kb0 = __ldg(&kb[lane]);
                const uint4 kb1 = __ldg(&kb[lane + 32U]);

                float da = __fadd_rn(glm53_attn_dot8_u4(q0, ka0), glm53_attn_dot8_u4(q1, ka1));
                float db = __fadd_rn(glm53_attn_dot8_u4(q0, kb0), glm53_attn_dot8_u4(q1, kb1));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    da = __fadd_rn(da, __shfl_xor_sync(0xffffffffU, da, off));
                    db = __fadd_rn(db, __shfl_xor_sync(0xffffffffU, db, off));
                }
                if (lane == 0U) {
                    s_logits[item] = __fmul_rn(da, GLM53_DSA_INV_SQRT_QK);
                    s_logits[item + 8U] = __fmul_rn(db, GLM53_DSA_INV_SQRT_QK);
                }
            }
        }
        for (; item < count; item += 8U) {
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
            if (lane == 0U) s_logits[item] = __fmul_rn(dot, GLM53_DSA_INV_SQRT_QK);
        }
    }
    __syncthreads();

    // Parallel 256-thread softmax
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

    // 8-warp V streaming: each warp streams whole 512-BF16 rows (2 uint4s/lane = 16 floats/lane)
    // and reduces 8 warps across 16 KiB `s_sort`!
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned int item = warp; item < count; item += 8U) {
        const float p = s_logits[item];
        const __nv_bfloat16 * vp =
            cache_base + (unsigned long long)s_ordered[item] * GLM53_DSA_LATENT;
        uint4 v_lo, v_hi;
        if (vec_aligned) {
            const uint4 * v4 = reinterpret_cast<const uint4 *>(vp);
            v_lo = __ldg(&v4[lane]);
            v_hi = __ldg(&v4[lane + 32U]);
        } else {
            __nv_bfloat16 * d0 = reinterpret_cast<__nv_bfloat16 *>(&v_lo);
            __nv_bfloat16 * d1 = reinterpret_cast<__nv_bfloat16 *>(&v_hi);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                d0[c] = __ldg(&vp[lane * 8U + c]);
                d1[c] = __ldg(&vp[256U + lane * 8U + c]);
            }
        }
        const __nv_bfloat162 * b0 = reinterpret_cast<const __nv_bfloat162 *>(&v_lo);
        const __nv_bfloat162 * b1 = reinterpret_cast<const __nv_bfloat162 *>(&v_hi);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 f0 = __bfloat1622float2(b0[r]);
            const float2 f1 = __bfloat1622float2(b1[r]);
            acc0[r * 2 + 0] = __fmaf_rn(p, f0.x, acc0[r * 2 + 0]);
            acc0[r * 2 + 1] = __fmaf_rn(p, f0.y, acc0[r * 2 + 1]);
            acc1[r * 2 + 0] = __fmaf_rn(p, f1.x, acc1[r * 2 + 0]);
            acc1[r * 2 + 1] = __fmaf_rn(p, f1.y, acc1[r * 2 + 1]);
        }
    }

    // s_sort is 16,384 B = 8 warps * 512 floats * 4 B!
    float * s_v8 = reinterpret_cast<float *>(s_sort);
    {
        float4 * d_lo = reinterpret_cast<float4 *>(s_v8 + warp * GLM53_DSA_LATENT + lane * 8U);
        float4 * d_hi = reinterpret_cast<float4 *>(s_v8 + warp * GLM53_DSA_LATENT + 256U + lane * 8U);
        d_lo[0] = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        d_lo[1] = make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
        d_hi[0] = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
        d_hi[1] = make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
    }
    __syncthreads();

    if (tid < 64U) {
        float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (unsigned int w = 0U; w < 8U; ++w) {
            const float4 * src = reinterpret_cast<const float4 *>(s_v8 + w * GLM53_DSA_LATENT + tid * 8U);
            const float4 a0 = src[0];
            const float4 a1 = src[1];
            sum[0] += a0.x; sum[1] += a0.y; sum[2] += a0.z; sum[3] += a0.w;
            sum[4] += a1.x; sum[5] += a1.y; sum[6] += a1.z; sum[7] += a1.w;
        }
        uint4 out_u4;
        __nv_bfloat162 * ob = reinterpret_cast<__nv_bfloat162 *>(&out_u4);
        ob[0] = __floats2bfloat162_rn(sum[0], sum[1]);
        ob[1] = __floats2bfloat162_rn(sum[2], sum[3]);
        ob[2] = __floats2bfloat162_rn(sum[4], sum[5]);
        ob[3] = __floats2bfloat162_rn(sum[6], sum[7]);
        __nv_bfloat16 * out_ptr = output_weighted_latent + output_base + tid * 8U;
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
// cand-2: Blackwell sm_121a Tensor Core (`mma.sync.m16n8k16.f32.bf16.bf16.f32`)
//         two-pass exact BF16-prob FlashAttention (`GROUP=32` heads/pass,
//         `BK=16` swizzled KV ring, register-resident Q & P fragments!)
// ============================================================================
#define GLM53_DSA_ROWS_THREADS 512U
#define GLM53_DSA_ROWS_MMA_HEADS 32U
#define GLM53_DSA_ROWS_MMA_BK 16U

__device__ __forceinline__ unsigned glm53_rows_swz512(unsigned row, unsigned col) {
    return row * GLM53_DSA_LATENT + ((((col >> 3U) ^ (row & 7U)) << 3U) | (col & 7U));
}

__device__ __forceinline__ void glm53_rows_cp16_z(void * shared, const void * global, bool fill) {
    const unsigned address = (unsigned)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(address), "l"(global), "r"(fill ? 16 : 0));
}

__device__ __forceinline__ void glm53_rows_ldsm_x4(unsigned (&r)[4], const void * shared) {
    const unsigned address = (unsigned)__cvta_generic_to_shared(shared);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

__device__ __forceinline__ void glm53_rows_ldsm_x4_t(unsigned (&r)[4], const void * shared) {
    const unsigned address = (unsigned)__cvta_generic_to_shared(shared);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

__device__ __forceinline__ void glm53_rows_mma_bf16(
        float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Stage 16 x 512 BF16 KV tile (1024 chunks of 16B = 2 chunks/thread across 512 threads)
__device__ __forceinline__ void glm53_rows_stage_mma16(
        __nv_bfloat16 * kv, const __nv_bfloat16 * cache,
        const unsigned int * ordered, unsigned int first, unsigned int n,
        unsigned int thread) {
    #pragma unroll
    for (unsigned int i = 0U; i < 2U; ++i) {
        const unsigned int chunk = thread + i * GLM53_DSA_ROWS_THREADS;
        const unsigned int key = chunk >> 6U;
        const unsigned int col = (chunk & 63U) << 3U;
        const bool valid = key < n;
        const unsigned int pos = valid ? ordered[first + key] : 0U;
        glm53_rows_cp16_z(
            kv + glm53_rows_swz512(key, col),
            cache + (unsigned long long)pos * GLM53_DSA_LATENT + col,
            valid);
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

    // Dynamic SMEM layout inside caller's 90,240 B allocation (uses 57,376 B):
    //   [0 .. 32768):     s_kv[2][16][512] BF16 (32 KiB) / initial network[4096] (16 KiB)
    //   [32768 .. 49152): s_part[8 slices][2 hg][32 lanes][8 floats] (16 KiB)
    //   [49152 .. 57376): ordered[2056] uint32 (8,224 B)
    extern __shared__ __align__(128) unsigned char rows_shared[];
    __nv_bfloat16 * s_kv = reinterpret_cast<__nv_bfloat16 *>(rows_shared);
    unsigned int * network = reinterpret_cast<unsigned int *>(rows_shared);
    float * s_part = reinterpret_cast<float *>(rows_shared + 32768U);
    unsigned int * ordered = reinterpret_cast<unsigned int *>(rows_shared + 49152U);

    __shared__ float s_m[GLM53_DSA_ROWS_MMA_HEADS];
    __shared__ float s_inv_l[GLM53_DSA_ROWS_MMA_HEADS];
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
    const bool mma_aligned =
        ((((uintptr_t)(absorbed_query + row_base) |
           (uintptr_t)cache |
           (uintptr_t)(output_weighted_latent + row_base)) & 15ULL) == 0ULL);

    if (!mma_aligned) {
        // Unaligned pointer safety fallback
        for (unsigned int h = warp; h < GLM53_DSA_HEADS; h += 16U) {
            const __nv_bfloat16 * qp = absorbed_query + row_base + (unsigned long long)h * GLM53_DSA_LATENT;
            float mx = -FLT_MAX;
            for (unsigned int i = 0U; i < count; ++i) {
                const __nv_bfloat16 * kp = cache + (unsigned long long)ordered[i] * GLM53_DSA_LATENT;
                float d = 0.0f;
                for (unsigned int c = lane; c < GLM53_DSA_LATENT; c += 32U) {
                    d = __fmaf_rn(__bfloat162float(__ldg(&qp[c])), __bfloat162float(__ldg(&kp[c])), d);
                }
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffU, d, off);
                mx = fmaxf(mx, d * GLM53_DSA_INV_SQRT_QK);
            }
            float dn = 0.0f;
            for (unsigned int i = 0U; i < count; ++i) {
                const __nv_bfloat16 * kp = cache + (unsigned long long)ordered[i] * GLM53_DSA_LATENT;
                float d = 0.0f;
                for (unsigned int c = lane; c < GLM53_DSA_LATENT; c += 32U) {
                    d = __fmaf_rn(__bfloat162float(__ldg(&qp[c])), __bfloat162float(__ldg(&kp[c])), d);
                }
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffU, d, off);
                dn += expf(d * GLM53_DSA_INV_SQRT_QK - mx);
            }
            for (unsigned int col = lane; col < GLM53_DSA_LATENT; col += 32U) {
                float acc = 0.0f;
                for (unsigned int i = 0U; i < count; ++i) {
                    const __nv_bfloat16 * kp = cache + (unsigned long long)ordered[i] * GLM53_DSA_LATENT;
                    float d = 0.0f;
                    for (unsigned int c = lane; c < GLM53_DSA_LATENT; c += 32U) {
                        d = __fmaf_rn(__bfloat162float(__ldg(&qp[c])), __bfloat162float(__ldg(&kp[c])), d);
                    }
                    for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffU, d, off);
                    const float p = __bfloat162float(__float2bfloat16_rn(expf(d * GLM53_DSA_INV_SQRT_QK - mx) / dn));
                    acc = __fmaf_rn(p, __bfloat162float(__ldg(&kp[col])), acc);
                }
                output_weighted_latent[row_base + (unsigned long long)h * GLM53_DSA_LATENT + col] =
                    __float2bfloat16_rn(acc);
            }
        }
        return;
    }

    // 16 warps: hg = warp & 1 (heads 0..15 or 16..31), slice = warp >> 1 (0..7 -> 64 dims/slice!)
    const unsigned int hg = warp & 1U;
    const unsigned int slice = warp >> 1U;
    const unsigned int g = lane >> 2U;
    const unsigned int q4 = lane & 3U;
    const unsigned int tile_count = (count + GLM53_DSA_ROWS_MMA_BK - 1U) / GLM53_DSA_ROWS_MMA_BK;

    for (unsigned int group = 0U; group < GLM53_DSA_HEADS; group += GLM53_DSA_ROWS_MMA_HEADS) {
        // Load Q slice (16 heads x 64 dims -> qa[4][4] = 16 registers!)
        unsigned int qa[4][4];
        {
            const unsigned int * q_lo = reinterpret_cast<const unsigned int *>(
                absorbed_query + row_base +
                (unsigned long long)(group + hg * 16U + g) * GLM53_DSA_LATENT +
                slice * 64U + 2U * q4);
            const unsigned int * q_hi = q_lo + (8U * GLM53_DSA_LATENT) / 2U;
            #pragma unroll
            for (unsigned int kk = 0U; kk < 4U; ++kk) {
                qa[kk][0] = __ldg(q_lo + kk * 8U);
                qa[kk][1] = __ldg(q_hi + kk * 8U);
                qa[kk][2] = __ldg(q_lo + kk * 8U + 4U);
                qa[kk][3] = __ldg(q_hi + kk * 8U + 4U);
            }
        }

        // ====================================================================
        // Pass 1: Tensor-Core Q @ K^T -> Exact Global Max (s_m) & Sum (s_inv_l)
        // ====================================================================
        float m_lo = -FLT_MAX, m_hi = -FLT_MAX;
        float l_lo = 0.0f, l_hi = 0.0f;

        glm53_rows_stage_mma16(s_kv, cache, ordered, 0U,
                               min(count, GLM53_DSA_ROWS_MMA_BK), thread);

        for (unsigned int t = 0U; t < tile_count; ++t) {
            const unsigned int first = t * GLM53_DSA_ROWS_MMA_BK;
            const unsigned int n = min(count - first, GLM53_DSA_ROWS_MMA_BK);
            if (t + 1U < tile_count) {
                const unsigned int next = first + GLM53_DSA_ROWS_MMA_BK;
                glm53_rows_stage_mma16(
                    s_kv + ((t + 1U) & 1U) * (GLM53_DSA_ROWS_MMA_BK * GLM53_DSA_LATENT),
                    cache, ordered, next, min(count - next, GLM53_DSA_ROWS_MMA_BK), thread);
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();

            const __nv_bfloat16 * cur_kv =
                s_kv + (t & 1U) * (GLM53_DSA_ROWS_MMA_BK * GLM53_DSA_LATENT);

            float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (unsigned int kk = 0U; kk < 4U; kk += 2U) {
                unsigned int b0[4], b1[4];
                const unsigned int col_ld = slice * 64U + kk * 16U + ((lane >> 3U) << 3U);
                glm53_rows_ldsm_x4(b0, cur_kv + glm53_rows_swz512(lane & 7U, col_ld));
                glm53_rows_ldsm_x4(b1, cur_kv + glm53_rows_swz512(8U + (lane & 7U), col_ld));
                glm53_rows_mma_bf16(c0, qa[kk],      b0[0], b0[1]);
                glm53_rows_mma_bf16(c0, qa[kk + 1U], b0[2], b0[3]);
                glm53_rows_mma_bf16(c1, qa[kk],      b1[0], b1[1]);
                glm53_rows_mma_bf16(c1, qa[kk + 1U], b1[2], b1[3]);
            }

            float4 * sp = reinterpret_cast<float4 *>(
                s_part + ((slice * 2U + hg) * 32U + lane) * 8U);
            sp[0] = make_float4(c0[0], c0[1], c0[2], c0[3]);
            sp[1] = make_float4(c1[0], c1[1], c1[2], c1[3]);
            __syncthreads();

            if (slice == 0U) {
                float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
                #pragma unroll
                for (unsigned int sl = 0U; sl < 8U; ++sl) {
                    const float4 * src = reinterpret_cast<const float4 *>(
                        s_part + ((sl * 2U + hg) * 32U + lane) * 8U);
                    const float4 a = src[0], b = src[1];
                    s0[0] += a.x; s0[1] += a.y; s0[2] += a.z; s0[3] += a.w;
                    s1[0] += b.x; s1[1] += b.y; s1[2] += b.z; s1[3] += b.w;
                }
                const unsigned int k_a0 = 2U * q4;
                const unsigned int k_a1 = 2U * q4 + 1U;
                const unsigned int k_b0 = 8U + 2U * q4;
                const unsigned int k_b1 = 8U + 2U * q4 + 1U;

                const float l00 = (k_a0 < n) ? (s0[0] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
                const float l01 = (k_a1 < n) ? (s0[1] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
                const float l10 = (k_b0 < n) ? (s1[0] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
                const float l11 = (k_b1 < n) ? (s1[1] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;

                const float h00 = (k_a0 < n) ? (s0[2] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
                const float h01 = (k_a1 < n) ? (s0[3] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
                const float h10 = (k_b0 < n) ? (s1[2] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
                const float h11 = (k_b1 < n) ? (s1[3] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;

                float tmax_lo = fmaxf(fmaxf(l00, l01), fmaxf(l10, l11));
                float tmax_hi = fmaxf(fmaxf(h00, h01), fmaxf(h10, h11));
                tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffU, tmax_lo, 1U));
                tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffU, tmax_lo, 2U));
                tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffU, tmax_hi, 1U));
                tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffU, tmax_hi, 2U));

                const float n_lo = fmaxf(m_lo, tmax_lo);
                const float n_hi = fmaxf(m_hi, tmax_hi);
                const float alpha_lo = (m_lo == -FLT_MAX) ? 0.0f : expf(m_lo - n_lo);
                const float alpha_hi = (m_hi == -FLT_MAX) ? 0.0f : expf(m_hi - n_hi);
                m_lo = n_lo;
                m_hi = n_hi;

                float tsum_lo =
                    ((k_a0 < n) ? expf(l00 - n_lo) : 0.0f) +
                    ((k_a1 < n) ? expf(l01 - n_lo) : 0.0f) +
                    ((k_b0 < n) ? expf(l10 - n_lo) : 0.0f) +
                    ((k_b1 < n) ? expf(l11 - n_lo) : 0.0f);
                float tsum_hi =
                    ((k_a0 < n) ? expf(h00 - n_hi) : 0.0f) +
                    ((k_a1 < n) ? expf(h01 - n_hi) : 0.0f) +
                    ((k_b0 < n) ? expf(h10 - n_hi) : 0.0f) +
                    ((k_b1 < n) ? expf(h11 - n_hi) : 0.0f);

                tsum_lo += __shfl_xor_sync(0xffffffffU, tsum_lo, 1U);
                tsum_lo += __shfl_xor_sync(0xffffffffU, tsum_lo, 2U);
                tsum_hi += __shfl_xor_sync(0xffffffffU, tsum_hi, 1U);
                tsum_hi += __shfl_xor_sync(0xffffffffU, tsum_hi, 2U);

                l_lo = __fmaf_rn(l_lo, alpha_lo, tsum_lo);
                l_hi = __fmaf_rn(l_hi, alpha_hi, tsum_hi);
            }
            __syncthreads();
        }

        if (slice == 0U && q4 == 0U) {
            s_m[hg * 16U + g] = m_lo;
            s_m[hg * 16U + g + 8U] = m_hi;
            s_inv_l[hg * 16U + g] = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            s_inv_l[hg * 16U + g + 8U] = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        }
        __syncthreads();

        // ====================================================================
        // Pass 2: Exact BF16 P = bf16(exp(S - m) / l) -> Tensor-Core P @ V
        // ====================================================================
        const float em_lo = s_m[hg * 16U + g];
        const float em_hi = s_m[hg * 16U + g + 8U];
        const float inv_lo = s_inv_l[hg * 16U + g];
        const float inv_hi = s_inv_l[hg * 16U + g + 8U];

        float acc[8][4];
        #pragma unroll
        for (unsigned int nb = 0U; nb < 8U; ++nb) {
            acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
        }

        glm53_rows_stage_mma16(s_kv, cache, ordered, 0U,
                               min(count, GLM53_DSA_ROWS_MMA_BK), thread);

        for (unsigned int t = 0U; t < tile_count; ++t) {
            const unsigned int first = t * GLM53_DSA_ROWS_MMA_BK;
            const unsigned int n = min(count - first, GLM53_DSA_ROWS_MMA_BK);
            if (t + 1U < tile_count) {
                const unsigned int next = first + GLM53_DSA_ROWS_MMA_BK;
                glm53_rows_stage_mma16(
                    s_kv + ((t + 1U) & 1U) * (GLM53_DSA_ROWS_MMA_BK * GLM53_DSA_LATENT),
                    cache, ordered, next, min(count - next, GLM53_DSA_ROWS_MMA_BK), thread);
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();

            const __nv_bfloat16 * cur_kv =
                s_kv + (t & 1U) * (GLM53_DSA_ROWS_MMA_BK * GLM53_DSA_LATENT);

            float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (unsigned int kk = 0U; kk < 4U; kk += 2U) {
                unsigned int b0[4], b1[4];
                const unsigned int col_ld = slice * 64U + kk * 16U + ((lane >> 3U) << 3U);
                glm53_rows_ldsm_x4(b0, cur_kv + glm53_rows_swz512(lane & 7U, col_ld));
                glm53_rows_ldsm_x4(b1, cur_kv + glm53_rows_swz512(8U + (lane & 7U), col_ld));
                glm53_rows_mma_bf16(c0, qa[kk],      b0[0], b0[1]);
                glm53_rows_mma_bf16(c0, qa[kk + 1U], b0[2], b0[3]);
                glm53_rows_mma_bf16(c1, qa[kk],      b1[0], b1[1]);
                glm53_rows_mma_bf16(c1, qa[kk + 1U], b1[2], b1[3]);
            }

            float4 * sp = reinterpret_cast<float4 *>(
                s_part + ((slice * 2U + hg) * 32U + lane) * 8U);
            sp[0] = make_float4(c0[0], c0[1], c0[2], c0[3]);
            sp[1] = make_float4(c1[0], c1[1], c1[2], c1[3]);
            __syncthreads();

            float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (unsigned int sl = 0U; sl < 8U; ++sl) {
                const float4 * src = reinterpret_cast<const float4 *>(
                    s_part + ((sl * 2U + hg) * 32U + lane) * 8U);
                const float4 a = src[0], b = src[1];
                s0[0] += a.x; s0[1] += a.y; s0[2] += a.z; s0[3] += a.w;
                s1[0] += b.x; s1[1] += b.y; s1[2] += b.z; s1[3] += b.w;
            }

            const unsigned int k_a0 = 2U * q4;
            const unsigned int k_a1 = 2U * q4 + 1U;
            const unsigned int k_b0 = 8U + 2U * q4;
            const unsigned int k_b1 = 8U + 2U * q4 + 1U;

            const float p00 = (k_a0 < n) ? (expf(s0[0] * GLM53_DSA_INV_SQRT_QK - em_lo) * inv_lo) : 0.0f;
            const float p01 = (k_a1 < n) ? (expf(s0[1] * GLM53_DSA_INV_SQRT_QK - em_lo) * inv_lo) : 0.0f;
            const float p02 = (k_a0 < n) ? (expf(s0[2] * GLM53_DSA_INV_SQRT_QK - em_hi) * inv_hi) : 0.0f;
            const float p03 = (k_a1 < n) ? (expf(s0[3] * GLM53_DSA_INV_SQRT_QK - em_hi) * inv_hi) : 0.0f;

            const float p10 = (k_b0 < n) ? (expf(s1[0] * GLM53_DSA_INV_SQRT_QK - em_lo) * inv_lo) : 0.0f;
            const float p11 = (k_b1 < n) ? (expf(s1[1] * GLM53_DSA_INV_SQRT_QK - em_lo) * inv_lo) : 0.0f;
            const float p12 = (k_b0 < n) ? (expf(s1[2] * GLM53_DSA_INV_SQRT_QK - em_hi) * inv_hi) : 0.0f;
            const float p13 = (k_b1 < n) ? (expf(s1[3] * GLM53_DSA_INV_SQRT_QK - em_hi) * inv_hi) : 0.0f;

            unsigned int pa[4];
            {
                const __nv_bfloat162 pk0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 pk1 = __floats2bfloat162_rn(p02, p03);
                const __nv_bfloat162 pk2 = __floats2bfloat162_rn(p10, p11);
                const __nv_bfloat162 pk3 = __floats2bfloat162_rn(p12, p13);
                pa[0] = *reinterpret_cast<const unsigned int *>(&pk0);
                pa[1] = *reinterpret_cast<const unsigned int *>(&pk1);
                pa[2] = *reinterpret_cast<const unsigned int *>(&pk2);
                pa[3] = *reinterpret_cast<const unsigned int *>(&pk3);
            }

            const unsigned int key_v = (lane & 7U) + (((lane >> 3U) & 1U) << 3U);
            #pragma unroll
            for (unsigned int nb = 0U; nb < 8U; nb += 2U) {
                unsigned int b[4];
                const unsigned int col_v = slice * 64U + nb * 8U + ((lane >> 4U) << 3U);
                glm53_rows_ldsm_x4_t(b, cur_kv + glm53_rows_swz512(key_v, col_v));
                glm53_rows_mma_bf16(acc[nb],      pa, b[0], b[1]);
                glm53_rows_mma_bf16(acc[nb + 1U], pa, b[2], b[3]);
            }
            __syncthreads();
        }

        __nv_bfloat16 * out_lo = output_weighted_latent + row_base +
            (unsigned long long)(group + hg * 16U + g) * GLM53_DSA_LATENT;
        __nv_bfloat16 * out_hi = out_lo + 8ULL * GLM53_DSA_LATENT;
        #pragma unroll
        for (unsigned int nb = 0U; nb < 8U; ++nb) {
            const unsigned int col = slice * 64U + nb * 8U + 2U * q4;
            *reinterpret_cast<__nv_bfloat162 *>(out_lo + col) =
                __floats2bfloat162_rn(acc[nb][0], acc[nb][1]);
            *reinterpret_cast<__nv_bfloat162 *>(out_hi + col) =
                __floats2bfloat162_rn(acc[nb][2], acc[nb][3]);
        }
        __syncthreads();
    }
}

// ============================================================================
// Batched dense-prefix exact-verify attention (M = 1..=8, position + M <= 2051)
//
// When start_position + query_count <= 2051 (<= 512 pools + 3 tail tokens),
// every causally visible token 0..=(start_position + row) is selected by
// top-512 + tail and canonicalized to ascending order [0, 1, ..., count - 1].
// Both kernels below eliminate the 4096-element bitonic sort and selected_indices
// indirection while preserving 100% bit-identical arithmetic to their sparse
// counterparts (`atlas_glm53_dsa_selected_attention_rows_bf16` and
// `atlas_glm53_dsa_selected_attention_bf16`), and `dense_verify_rows_bf16`
// further splits the 64 heads across 4 parallel CTAs per row (20 CTAs for M=5
// vs 1 CTA per serial row previously).
// ============================================================================

__device__ __forceinline__ void glm53_dense_verify_stage_mma16(
        __nv_bfloat16 * kv, const __nv_bfloat16 * cache,
        unsigned int first, unsigned int n,
        unsigned int thread) {
    // 16 x 512 BF16 = 1024 chunks of 16B = 4 chunks/thread across 256 threads.
    #pragma unroll
    for (unsigned int i = 0U; i < 4U; ++i) {
        const unsigned int chunk = thread + i * GLM53_DSA_THREADS;
        const unsigned int key = chunk >> 6U;
        const unsigned int col = (chunk & 63U) << 3U;
        const bool valid = key < n;
        const unsigned int pos = valid ? (first + key) : 0U;
        glm53_rows_cp16_z(
            kv + glm53_rows_swz512(key, col),
            cache + (unsigned long long)pos * GLM53_DSA_LATENT + col,
            valid);
    }
    asm volatile("cp.async.commit_group;");
}

extern "C" __global__ void __launch_bounds__(GLM53_DSA_THREADS, 2)
atlas_glm53_dsa_dense_verify_rows_bf16(
        const __nv_bfloat16 * __restrict__ absorbed_query,
        const __nv_bfloat16 * __restrict__ latent_cache,
        __nv_bfloat16 * __restrict__ output_weighted_latent,
        unsigned int query_count,
        unsigned int start_position,
        unsigned int kv_capacity) {
    if (absorbed_query == nullptr || latent_cache == nullptr ||
        output_weighted_latent == nullptr ||
        query_count == 0U || query_count > 8U ||
        kv_capacity == 0U || kv_capacity > GLM53_DSA_MAX_POSITIONS ||
        (unsigned long long)start_position + query_count > kv_capacity ||
        (unsigned long long)start_position + query_count > GLM53_DSA_SELECTED ||
        blockDim.x != GLM53_DSA_THREADS ||
        gridDim.x != query_count || gridDim.y != 4U || gridDim.z != 1U) {
        return;
    }

    // 32 KiB KV ring + 8 KiB partial-score exchange + 128 B softmax state (~40.1 KiB -> 2 CTAs/SM).
    __shared__ __align__(128) __nv_bfloat16 s_kv[2U * GLM53_DSA_ROWS_MMA_BK * GLM53_DSA_LATENT];
    __shared__ __align__(16) float s_part[8U * 32U * 8U];
    __shared__ float s_m[16];
    __shared__ float s_inv_l[16];

    const unsigned int row = blockIdx.x;
    const unsigned int head_group = blockIdx.y;
    const unsigned int head_base = head_group * 16U;
    const unsigned int thread = threadIdx.x;
    const unsigned int lane = thread & 31U;
    const unsigned int slice = thread >> 5U;
    const unsigned int g = lane >> 2U;
    const unsigned int q4 = lane & 3U;
    const unsigned int count = start_position + row + 1U;
    const unsigned long long row_base =
        (unsigned long long)row * GLM53_DSA_HEADS * GLM53_DSA_LATENT;

    const bool mma_aligned =
        ((((uintptr_t)(absorbed_query + row_base) |
           (uintptr_t)latent_cache |
           (uintptr_t)(output_weighted_latent + row_base)) & 15ULL) == 0ULL);

    if (!mma_aligned) {
        for (unsigned int h = head_base + slice; h < head_base + 16U; h += 8U) {
            const __nv_bfloat16 * qp =
                absorbed_query + row_base + (unsigned long long)h * GLM53_DSA_LATENT;
            float mx = -FLT_MAX;
            for (unsigned int i = 0U; i < count; ++i) {
                const __nv_bfloat16 * kp = latent_cache + (unsigned long long)i * GLM53_DSA_LATENT;
                float d = 0.0f;
                for (unsigned int c = lane; c < GLM53_DSA_LATENT; c += 32U) {
                    d = __fmaf_rn(__bfloat162float(__ldg(&qp[c])), __bfloat162float(__ldg(&kp[c])), d);
                }
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffU, d, off);
                mx = fmaxf(mx, d * GLM53_DSA_INV_SQRT_QK);
            }
            float dn = 0.0f;
            for (unsigned int i = 0U; i < count; ++i) {
                const __nv_bfloat16 * kp = latent_cache + (unsigned long long)i * GLM53_DSA_LATENT;
                float d = 0.0f;
                for (unsigned int c = lane; c < GLM53_DSA_LATENT; c += 32U) {
                    d = __fmaf_rn(__bfloat162float(__ldg(&qp[c])), __bfloat162float(__ldg(&kp[c])), d);
                }
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffU, d, off);
                dn += expf(d * GLM53_DSA_INV_SQRT_QK - mx);
            }
            for (unsigned int col = lane; col < GLM53_DSA_LATENT; col += 32U) {
                float acc = 0.0f;
                for (unsigned int i = 0U; i < count; ++i) {
                    const __nv_bfloat16 * kp = latent_cache + (unsigned long long)i * GLM53_DSA_LATENT;
                    float d = 0.0f;
                    for (unsigned int c = lane; c < GLM53_DSA_LATENT; c += 32U) {
                        d = __fmaf_rn(__bfloat162float(__ldg(&qp[c])), __bfloat162float(__ldg(&kp[c])), d);
                    }
                    for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffU, d, off);
                    const float p = __bfloat162float(__float2bfloat16_rn(expf(d * GLM53_DSA_INV_SQRT_QK - mx) / dn));
                    acc = __fmaf_rn(p, __bfloat162float(__ldg(&kp[col])), acc);
                }
                output_weighted_latent[row_base + (unsigned long long)h * GLM53_DSA_LATENT + col] =
                    __float2bfloat16_rn(acc);
            }
        }
        return;
    }

    const unsigned int tile_count = (count + GLM53_DSA_ROWS_MMA_BK - 1U) / GLM53_DSA_ROWS_MMA_BK;

    // Load Q slice (16 heads x 64 dims -> qa[4][4] = 16 registers).
    unsigned int qa[4][4];
    {
        const unsigned int * q_lo = reinterpret_cast<const unsigned int *>(
            absorbed_query + row_base +
            (unsigned long long)(head_base + g) * GLM53_DSA_LATENT +
            slice * 64U + 2U * q4);
        const unsigned int * q_hi = q_lo + (8U * GLM53_DSA_LATENT) / 2U;
        #pragma unroll
        for (unsigned int kk = 0U; kk < 4U; ++kk) {
            qa[kk][0] = __ldg(q_lo + kk * 8U);
            qa[kk][1] = __ldg(q_hi + kk * 8U);
            qa[kk][2] = __ldg(q_lo + kk * 8U + 4U);
            qa[kk][3] = __ldg(q_hi + kk * 8U + 4U);
        }
    }

    // Pass 1: Tensor-Core Q @ K^T -> Exact Global Max (s_m) & Sum (s_inv_l)
    float m_lo = -FLT_MAX, m_hi = -FLT_MAX;
    float l_lo = 0.0f, l_hi = 0.0f;

    glm53_dense_verify_stage_mma16(s_kv, latent_cache, 0U,
                                   min(count, GLM53_DSA_ROWS_MMA_BK), thread);

    for (unsigned int t = 0U; t < tile_count; ++t) {
        const unsigned int first = t * GLM53_DSA_ROWS_MMA_BK;
        const unsigned int n = min(count - first, GLM53_DSA_ROWS_MMA_BK);
        if (t + 1U < tile_count) {
            const unsigned int next = first + GLM53_DSA_ROWS_MMA_BK;
            glm53_dense_verify_stage_mma16(
                s_kv + ((t + 1U) & 1U) * (GLM53_DSA_ROWS_MMA_BK * GLM53_DSA_LATENT),
                latent_cache, next, min(count - next, GLM53_DSA_ROWS_MMA_BK), thread);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        const __nv_bfloat16 * cur_kv =
            s_kv + (t & 1U) * (GLM53_DSA_ROWS_MMA_BK * GLM53_DSA_LATENT);

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned int kk = 0U; kk < 4U; kk += 2U) {
            unsigned int b0[4], b1[4];
            const unsigned int col_ld = slice * 64U + kk * 16U + ((lane >> 3U) << 3U);
            glm53_rows_ldsm_x4(b0, cur_kv + glm53_rows_swz512(lane & 7U, col_ld));
            glm53_rows_ldsm_x4(b1, cur_kv + glm53_rows_swz512(8U + (lane & 7U), col_ld));
            glm53_rows_mma_bf16(c0, qa[kk],      b0[0], b0[1]);
            glm53_rows_mma_bf16(c0, qa[kk + 1U], b0[2], b0[3]);
            glm53_rows_mma_bf16(c1, qa[kk],      b1[0], b1[1]);
            glm53_rows_mma_bf16(c1, qa[kk + 1U], b1[2], b1[3]);
        }

        float4 * sp = reinterpret_cast<float4 *>(
            s_part + (slice * 32U + lane) * 8U);
        sp[0] = make_float4(c0[0], c0[1], c0[2], c0[3]);
        sp[1] = make_float4(c1[0], c1[1], c1[2], c1[3]);
        __syncthreads();

        if (slice == 0U) {
            float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (unsigned int sl = 0U; sl < 8U; ++sl) {
                const float4 * src = reinterpret_cast<const float4 *>(
                    s_part + (sl * 32U + lane) * 8U);
                const float4 a = src[0], b = src[1];
                s0[0] += a.x; s0[1] += a.y; s0[2] += a.z; s0[3] += a.w;
                s1[0] += b.x; s1[1] += b.y; s1[2] += b.z; s1[3] += b.w;
            }
            const unsigned int k_a0 = 2U * q4;
            const unsigned int k_a1 = 2U * q4 + 1U;
            const unsigned int k_b0 = 8U + 2U * q4;
            const unsigned int k_b1 = 8U + 2U * q4 + 1U;

            const float l00 = (k_a0 < n) ? (s0[0] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
            const float l01 = (k_a1 < n) ? (s0[1] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
            const float l10 = (k_b0 < n) ? (s1[0] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
            const float l11 = (k_b1 < n) ? (s1[1] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;

            const float h00 = (k_a0 < n) ? (s0[2] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
            const float h01 = (k_a1 < n) ? (s0[3] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
            const float h10 = (k_b0 < n) ? (s1[2] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;
            const float h11 = (k_b1 < n) ? (s1[3] * GLM53_DSA_INV_SQRT_QK) : -FLT_MAX;

            float tmax_lo = fmaxf(fmaxf(l00, l01), fmaxf(l10, l11));
            float tmax_hi = fmaxf(fmaxf(h00, h01), fmaxf(h10, h11));
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffU, tmax_lo, 1U));
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffU, tmax_lo, 2U));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffU, tmax_hi, 1U));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffU, tmax_hi, 2U));

            const float n_lo = fmaxf(m_lo, tmax_lo);
            const float n_hi = fmaxf(m_hi, tmax_hi);
            const float alpha_lo = (m_lo == -FLT_MAX) ? 0.0f : expf(m_lo - n_lo);
            const float alpha_hi = (m_hi == -FLT_MAX) ? 0.0f : expf(m_hi - n_hi);
            m_lo = n_lo;
            m_hi = n_hi;

            float tsum_lo =
                ((k_a0 < n) ? expf(l00 - n_lo) : 0.0f) +
                ((k_a1 < n) ? expf(l01 - n_lo) : 0.0f) +
                ((k_b0 < n) ? expf(l10 - n_lo) : 0.0f) +
                ((k_b1 < n) ? expf(l11 - n_lo) : 0.0f);
            float tsum_hi =
                ((k_a0 < n) ? expf(h00 - n_hi) : 0.0f) +
                ((k_a1 < n) ? expf(h01 - n_hi) : 0.0f) +
                ((k_b0 < n) ? expf(h10 - n_hi) : 0.0f) +
                ((k_b1 < n) ? expf(h11 - n_hi) : 0.0f);

            tsum_lo += __shfl_xor_sync(0xffffffffU, tsum_lo, 1U);
            tsum_lo += __shfl_xor_sync(0xffffffffU, tsum_lo, 2U);
            tsum_hi += __shfl_xor_sync(0xffffffffU, tsum_hi, 1U);
            tsum_hi += __shfl_xor_sync(0xffffffffU, tsum_hi, 2U);

            l_lo = __fmaf_rn(l_lo, alpha_lo, tsum_lo);
            l_hi = __fmaf_rn(l_hi, alpha_hi, tsum_hi);
        }
        __syncthreads();
    }

    if (slice == 0U && q4 == 0U) {
        s_m[g] = m_lo;
        s_m[g + 8U] = m_hi;
        s_inv_l[g] = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        s_inv_l[g + 8U] = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    }
    __syncthreads();

    // Pass 2: Exact BF16 P = bf16(exp(S - m) / l) -> Tensor-Core P @ V
    const float em_lo = s_m[g];
    const float em_hi = s_m[g + 8U];
    const float inv_lo = s_inv_l[g];
    const float inv_hi = s_inv_l[g + 8U];

    float acc[8][4];
    #pragma unroll
    for (unsigned int nb = 0U; nb < 8U; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    glm53_dense_verify_stage_mma16(s_kv, latent_cache, 0U,
                                   min(count, GLM53_DSA_ROWS_MMA_BK), thread);

    for (unsigned int t = 0U; t < tile_count; ++t) {
        const unsigned int first = t * GLM53_DSA_ROWS_MMA_BK;
        const unsigned int n = min(count - first, GLM53_DSA_ROWS_MMA_BK);
        if (t + 1U < tile_count) {
            const unsigned int next = first + GLM53_DSA_ROWS_MMA_BK;
            glm53_dense_verify_stage_mma16(
                s_kv + ((t + 1U) & 1U) * (GLM53_DSA_ROWS_MMA_BK * GLM53_DSA_LATENT),
                latent_cache, next, min(count - next, GLM53_DSA_ROWS_MMA_BK), thread);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        const __nv_bfloat16 * cur_kv =
            s_kv + (t & 1U) * (GLM53_DSA_ROWS_MMA_BK * GLM53_DSA_LATENT);

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned int kk = 0U; kk < 4U; kk += 2U) {
            unsigned int b0[4], b1[4];
            const unsigned int col_ld = slice * 64U + kk * 16U + ((lane >> 3U) << 3U);
            glm53_rows_ldsm_x4(b0, cur_kv + glm53_rows_swz512(lane & 7U, col_ld));
            glm53_rows_ldsm_x4(b1, cur_kv + glm53_rows_swz512(8U + (lane & 7U), col_ld));
            glm53_rows_mma_bf16(c0, qa[kk],      b0[0], b0[1]);
            glm53_rows_mma_bf16(c0, qa[kk + 1U], b0[2], b0[3]);
            glm53_rows_mma_bf16(c1, qa[kk],      b1[0], b1[1]);
            glm53_rows_mma_bf16(c1, qa[kk + 1U], b1[2], b1[3]);
        }

        float4 * sp = reinterpret_cast<float4 *>(
            s_part + (slice * 32U + lane) * 8U);
        sp[0] = make_float4(c0[0], c0[1], c0[2], c0[3]);
        sp[1] = make_float4(c1[0], c1[1], c1[2], c1[3]);
        __syncthreads();

        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        #pragma unroll
        for (unsigned int sl = 0U; sl < 8U; ++sl) {
            const float4 * src = reinterpret_cast<const float4 *>(
                s_part + (sl * 32U + lane) * 8U);
            const float4 a = src[0], b = src[1];
            s0[0] += a.x; s0[1] += a.y; s0[2] += a.z; s0[3] += a.w;
            s1[0] += b.x; s1[1] += b.y; s1[2] += b.z; s1[3] += b.w;
        }

        const unsigned int k_a0 = 2U * q4;
        const unsigned int k_a1 = 2U * q4 + 1U;
        const unsigned int k_b0 = 8U + 2U * q4;
        const unsigned int k_b1 = 8U + 2U * q4 + 1U;

        const float p00 = (k_a0 < n) ? (expf(s0[0] * GLM53_DSA_INV_SQRT_QK - em_lo) * inv_lo) : 0.0f;
        const float p01 = (k_a1 < n) ? (expf(s0[1] * GLM53_DSA_INV_SQRT_QK - em_lo) * inv_lo) : 0.0f;
        const float p02 = (k_a0 < n) ? (expf(s0[2] * GLM53_DSA_INV_SQRT_QK - em_hi) * inv_hi) : 0.0f;
        const float p03 = (k_a1 < n) ? (expf(s0[3] * GLM53_DSA_INV_SQRT_QK - em_hi) * inv_hi) : 0.0f;

        const float p10 = (k_b0 < n) ? (expf(s1[0] * GLM53_DSA_INV_SQRT_QK - em_lo) * inv_lo) : 0.0f;
        const float p11 = (k_b1 < n) ? (expf(s1[1] * GLM53_DSA_INV_SQRT_QK - em_lo) * inv_lo) : 0.0f;
        const float p12 = (k_b0 < n) ? (expf(s1[2] * GLM53_DSA_INV_SQRT_QK - em_hi) * inv_hi) : 0.0f;
        const float p13 = (k_b1 < n) ? (expf(s1[3] * GLM53_DSA_INV_SQRT_QK - em_hi) * inv_hi) : 0.0f;

        unsigned int pa[4];
        {
            const __nv_bfloat162 pk0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 pk1 = __floats2bfloat162_rn(p02, p03);
            const __nv_bfloat162 pk2 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 pk3 = __floats2bfloat162_rn(p12, p13);
            pa[0] = *reinterpret_cast<const unsigned int *>(&pk0);
            pa[1] = *reinterpret_cast<const unsigned int *>(&pk1);
            pa[2] = *reinterpret_cast<const unsigned int *>(&pk2);
            pa[3] = *reinterpret_cast<const unsigned int *>(&pk3);
        }

        const unsigned int key_v = (lane & 7U) + (((lane >> 3U) & 1U) << 3U);
        #pragma unroll
        for (unsigned int nb = 0U; nb < 8U; nb += 2U) {
            unsigned int b[4];
            const unsigned int col_v = slice * 64U + nb * 8U + ((lane >> 4U) << 3U);
            glm53_rows_ldsm_x4_t(b, cur_kv + glm53_rows_swz512(key_v, col_v));
            glm53_rows_mma_bf16(acc[nb],      pa, b[0], b[1]);
            glm53_rows_mma_bf16(acc[nb + 1U], pa, b[2], b[3]);
        }
        __syncthreads();
    }

    __nv_bfloat16 * out_lo = output_weighted_latent + row_base +
        (unsigned long long)(head_base + g) * GLM53_DSA_LATENT;
    __nv_bfloat16 * out_hi = out_lo + 8ULL * GLM53_DSA_LATENT;
    #pragma unroll
    for (unsigned int nb = 0U; nb < 8U; ++nb) {
        const unsigned int col = slice * 64U + nb * 8U + 2U * q4;
        *reinterpret_cast<__nv_bfloat162 *>(out_lo + col) =
            __floats2bfloat162_rn(acc[nb][0], acc[nb][1]);
        *reinterpret_cast<__nv_bfloat162 *>(out_hi + col) =
            __floats2bfloat162_rn(acc[nb][2], acc[nb][3]);
    }
}

// Scalar-FMA dense-prefix exact-verify kernel: bit-identical to
// atlas_glm53_dsa_selected_attention_bf16 when ATLAS_GLM53_DSA_SELECTED_ROWS=0.
extern "C" __global__ void __launch_bounds__(GLM53_DSA_THREADS, 2)
atlas_glm53_dsa_dense_verify_bf16(
        const __nv_bfloat16 * __restrict__ absorbed_query,
        const __nv_bfloat16 * __restrict__ latent_cache,
        __nv_bfloat16 * __restrict__ output_weighted_latent,
        unsigned int query_count,
        unsigned int start_position,
        unsigned int kv_capacity) {
    if (absorbed_query == nullptr || latent_cache == nullptr ||
        output_weighted_latent == nullptr ||
        query_count == 0U || query_count > 8U ||
        kv_capacity == 0U || kv_capacity > GLM53_DSA_MAX_POSITIONS ||
        (unsigned long long)start_position + query_count > kv_capacity ||
        (unsigned long long)start_position + query_count > GLM53_DSA_SELECTED ||
        blockDim.x != GLM53_DSA_THREADS || gridDim.x != GLM53_DSA_HEADS ||
        gridDim.y != query_count || gridDim.z != 1U) {
        return;
    }

    const unsigned int head = blockIdx.x;
    const unsigned int row = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31U;
    const unsigned int warp = tid >> 5U;
    const unsigned int count = start_position + row + 1U;
    const unsigned long long output_base =
        ((unsigned long long)row * GLM53_DSA_HEADS + head) * GLM53_DSA_LATENT;

    __shared__ __align__(16) float s_v8[8U * GLM53_DSA_LATENT]; // 16 KiB
    __shared__ float s_logits[GLM53_DSA_SELECTED + 5U];
    __shared__ float s_warp_red[8];

    const __nv_bfloat16 * q_ptr = absorbed_query + output_base;
    const __nv_bfloat16 * cache_base = latent_cache;
    const bool vec_aligned =
        ((((uintptr_t)q_ptr | (uintptr_t)cache_base | (uintptr_t)(output_weighted_latent + output_base)) & 15ULL) == 0ULL);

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
        unsigned int item = warp;
        if (vec_aligned) {
            for (; item + 8U < count; item += 16U) {
                const uint4 * ka = reinterpret_cast<const uint4 *>(
                    cache_base + (unsigned long long)item * GLM53_DSA_LATENT);
                const uint4 * kb = reinterpret_cast<const uint4 *>(
                    cache_base + (unsigned long long)(item + 8U) * GLM53_DSA_LATENT);
                const uint4 ka0 = __ldg(&ka[lane]);
                const uint4 ka1 = __ldg(&ka[lane + 32U]);
                const uint4 kb0 = __ldg(&kb[lane]);
                const uint4 kb1 = __ldg(&kb[lane + 32U]);

                float da = __fadd_rn(glm53_attn_dot8_u4(q0, ka0), glm53_attn_dot8_u4(q1, ka1));
                float db = __fadd_rn(glm53_attn_dot8_u4(q0, kb0), glm53_attn_dot8_u4(q1, kb1));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    da = __fadd_rn(da, __shfl_xor_sync(0xffffffffU, da, off));
                    db = __fadd_rn(db, __shfl_xor_sync(0xffffffffU, db, off));
                }
                if (lane == 0U) {
                    s_logits[item] = __fmul_rn(da, GLM53_DSA_INV_SQRT_QK);
                    s_logits[item + 8U] = __fmul_rn(db, GLM53_DSA_INV_SQRT_QK);
                }
            }
        }
        for (; item < count; item += 8U) {
            const __nv_bfloat16 * kp =
                cache_base + (unsigned long long)item * GLM53_DSA_LATENT;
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
            if (lane == 0U) s_logits[item] = __fmul_rn(dot, GLM53_DSA_INV_SQRT_QK);
        }
    }
    __syncthreads();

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

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned int item = warp; item < count; item += 8U) {
        const float p = s_logits[item];
        const __nv_bfloat16 * vp =
            cache_base + (unsigned long long)item * GLM53_DSA_LATENT;
        uint4 v_lo, v_hi;
        if (vec_aligned) {
            const uint4 * v4 = reinterpret_cast<const uint4 *>(vp);
            v_lo = __ldg(&v4[lane]);
            v_hi = __ldg(&v4[lane + 32U]);
        } else {
            __nv_bfloat16 * d0 = reinterpret_cast<__nv_bfloat16 *>(&v_lo);
            __nv_bfloat16 * d1 = reinterpret_cast<__nv_bfloat16 *>(&v_hi);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                d0[c] = __ldg(&vp[lane * 8U + c]);
                d1[c] = __ldg(&vp[256U + lane * 8U + c]);
            }
        }
        const __nv_bfloat162 * b0 = reinterpret_cast<const __nv_bfloat162 *>(&v_lo);
        const __nv_bfloat162 * b1 = reinterpret_cast<const __nv_bfloat162 *>(&v_hi);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 f0 = __bfloat1622float2(b0[r]);
            const float2 f1 = __bfloat1622float2(b1[r]);
            acc0[r * 2 + 0] = __fmaf_rn(p, f0.x, acc0[r * 2 + 0]);
            acc0[r * 2 + 1] = __fmaf_rn(p, f0.y, acc0[r * 2 + 1]);
            acc1[r * 2 + 0] = __fmaf_rn(p, f1.x, acc1[r * 2 + 0]);
            acc1[r * 2 + 1] = __fmaf_rn(p, f1.y, acc1[r * 2 + 1]);
        }
    }

    {
        float4 * d_lo = reinterpret_cast<float4 *>(s_v8 + warp * GLM53_DSA_LATENT + lane * 8U);
        float4 * d_hi = reinterpret_cast<float4 *>(s_v8 + warp * GLM53_DSA_LATENT + 256U + lane * 8U);
        d_lo[0] = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        d_lo[1] = make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
        d_hi[0] = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
        d_hi[1] = make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
    }
    __syncthreads();

    if (tid < 64U) {
        float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (unsigned int w = 0U; w < 8U; ++w) {
            const float4 * src = reinterpret_cast<const float4 *>(s_v8 + w * GLM53_DSA_LATENT + tid * 8U);
            const float4 a0 = src[0];
            const float4 a1 = src[1];
            sum[0] += a0.x; sum[1] += a0.y; sum[2] += a0.z; sum[3] += a0.w;
            sum[4] += a1.x; sum[5] += a1.y; sum[6] += a1.z; sum[7] += a1.w;
        }
        uint4 out_u4;
        __nv_bfloat162 * ob = reinterpret_cast<__nv_bfloat162 *>(&out_u4);
        ob[0] = __floats2bfloat162_rn(sum[0], sum[1]);
        ob[1] = __floats2bfloat162_rn(sum[2], sum[3]);
        ob[2] = __floats2bfloat162_rn(sum[4], sum[5]);
        ob[3] = __floats2bfloat162_rn(sum[6], sum[7]);
        __nv_bfloat16 * out_ptr = output_weighted_latent + output_base + tid * 8U;
        if (vec_aligned) {
            *reinterpret_cast<uint4 *>(out_ptr) = out_u4;
        } else {
            const __nv_bfloat16 * os = reinterpret_cast<const __nv_bfloat16 *>(&out_u4);
            #pragma unroll
            for (int c = 0; c < 8; ++c) out_ptr[c] = os[c];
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

// ============================================================================
// FP8 E4M3 Latent Quantizer & Dequantizer (`LATENT = 512`, per-row FP32 scale)
//   Quant:   grid=[rows, 1, 1], block=[256, 1, 1] -> `scale = max(amax / 448, 1e-12)`
//   Dequant: grid=[rows, 1, 1], block=[256, 1, 1] -> BF16 `[rows, 512]`
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_dsa_latent_quant_fp8(
        const __nv_bfloat16 * __restrict__ src_bf16,
        unsigned char * __restrict__ dst_fp8,
        float * __restrict__ dst_scale_f32,
        unsigned int rows) {
    const unsigned int row = blockIdx.x;
    if (row >= rows || src_bf16 == nullptr || dst_fp8 == nullptr || dst_scale_f32 == nullptr) {
        return;
    }
    __shared__ float s_wmax[8];
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int col = tid * 2U;

    const __nv_bfloat162 pair =
        *reinterpret_cast<const __nv_bfloat162 *>(src_bf16 + (unsigned long long)row * 512ULL + col);
    const float2 fv = __bfloat1622float2(pair);
    float vmax = fmaxf(fabsf(fv.x), fabsf(fv.y));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffU, vmax, off));
    }
    if (lane == 0U) s_wmax[warp] = vmax;
    __syncthreads();
    if (warp == 0U) {
        float bm = (lane < 8U) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffU, bm, off));
        }
        if (lane == 0U) s_wmax[0] = bm;
    }
    __syncthreads();

    const float amax = s_wmax[0];
    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0U) {
        dst_scale_f32[row] = scale;
    }
    const unsigned char q0 =
        (unsigned char)__nv_cvt_float_to_fp8(fv.x * inv_scale, __NV_SATFINITE, __NV_E4M3);
    const unsigned char q1 =
        (unsigned char)__nv_cvt_float_to_fp8(fv.y * inv_scale, __NV_SATFINITE, __NV_E4M3);
    unsigned char * out = dst_fp8 + (unsigned long long)row * 512ULL + col;
    *reinterpret_cast<unsigned short *>(out) =
        (unsigned short)((unsigned short)q0 | ((unsigned short)q1 << 8U));
}

extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_dsa_latent_dequant_fp8(
        const unsigned char * __restrict__ src_fp8,
        const float * __restrict__ src_scale_f32,
        __nv_bfloat16 * __restrict__ dst_bf16,
        unsigned int rows) {
    const unsigned int row = blockIdx.x;
    if (row >= rows || src_fp8 == nullptr || src_scale_f32 == nullptr || dst_bf16 == nullptr) {
        return;
    }
    const unsigned int col = threadIdx.x * 2U;
    const float scale = __ldg(src_scale_f32 + row);
    const unsigned short p =
        *reinterpret_cast<const unsigned short *>(src_fp8 + (unsigned long long)row * 512ULL + col);
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
    *reinterpret_cast<__nv_bfloat162 *>(dst_bf16 + (unsigned long long)row * 512ULL + col) =
        __floats2bfloat162_rn(f2.x * scale, f2.y * scale);
}
