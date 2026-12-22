// SPDX-License-Identifier: AGPL-3.0-only

// Moonshot / Uzu-inspired Block Attention Residuals (`AttnRes`) and low-rank
// `MessageGates` CUDA kernels for SM121a (GB10) and Blackwell targets.
//
// Kernels provided:
//   1. `atlas_attn_res_read_bf16` / `atlas_attn_res_read_f32`:
//      Warp-reduced `UpcastMode::FullLayer` RMSNorm (FP32 variance accumulation)
//      + `scaled_query` dot product + numerically stable online softmax +
//      weighted residual combination across `S <= 16` source block pointers,
//      with single-pass hybrid shared-memory + register source caching.
//   2. `atlas_attn_res_message_gate_bf16` / `atlas_attn_res_message_gate_f32`:
//      Fused low-rank `MessageGates` update combining projected hidden state and
//      sublayer message (`SharedAcrossGates` or `PerGate`) with
//      `forget_gain_weights` (`[2, hidden_dim, rank]`) via warp-specialized
//      128-bit (`uint4`/`float4`) activation prefetch and compacted vector stores.

#include <cuda_bf16.h>
#include <math_constants.h>

static constexpr unsigned int ATLAS_ATTN_RES_MAX_SOURCES = 16u;
static constexpr unsigned int ATLAS_ATTN_RES_SMEM_CACHE_U128 = 2560u; // 40 KiB (10x H=2048 BF16)
static constexpr unsigned int ATLAS_ATTN_RES_REG_TAIL_U128 = 6u;      // +6 regs = 16/16 single-pass!
static constexpr unsigned int ATLAS_MSG_GATE_TILE_K = 256u;

__device__ __forceinline__ void attn_res_unpack_bf16x2(
    unsigned int packed,
    float& v0,
    float& v1
) {
    v0 = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(packed & 0xFFFFu)));
    v1 = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(packed >> 16)));
}

__device__ __forceinline__ unsigned int attn_res_pack_bf16x2(float v0, float v1) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
    unsigned int out;
    __builtin_memcpy(&out, &b2, sizeof(unsigned int));
    return out;
}

__device__ __forceinline__ void attn_res_accum_sq_dot_bf16x8(
    const uint4& xv,
    float q0, float q1, float q2, float q3,
    float q4, float q5, float q6, float q7,
    float& sum_sq,
    float& raw_dot
) {
    float x0, x1;
    attn_res_unpack_bf16x2(xv.x, x0, x1);
    sum_sq += x0 * x0 + x1 * x1;
    raw_dot += x0 * q0 + x1 * q1;
    attn_res_unpack_bf16x2(xv.y, x0, x1);
    sum_sq += x0 * x0 + x1 * x1;
    raw_dot += x0 * q2 + x1 * q3;
    attn_res_unpack_bf16x2(xv.z, x0, x1);
    sum_sq += x0 * x0 + x1 * x1;
    raw_dot += x0 * q4 + x1 * q5;
    attn_res_unpack_bf16x2(xv.w, x0, x1);
    sum_sq += x0 * x0 + x1 * x1;
    raw_dot += x0 * q6 + x1 * q7;
}

__device__ __forceinline__ void attn_res_mad_bf16x8(
    const uint4& xv,
    float w,
    float& acc0, float& acc1, float& acc2, float& acc3,
    float& acc4, float& acc5, float& acc6, float& acc7
) {
    float v0, v1;
    attn_res_unpack_bf16x2(xv.x, v0, v1);
    acc0 += w * v0;
    acc1 += w * v1;
    attn_res_unpack_bf16x2(xv.y, v0, v1);
    acc2 += w * v0;
    acc3 += w * v1;
    attn_res_unpack_bf16x2(xv.z, v0, v1);
    acc4 += w * v0;
    acc5 += w * v1;
    attn_res_unpack_bf16x2(xv.w, v0, v1);
    acc6 += w * v0;
    acc7 += w * v1;
}

__device__ __forceinline__ float attn_res_dot_bf16x8_smem(
    const uint4& wv,
    const float* s_z
) {
    float w0, w1;
    attn_res_unpack_bf16x2(wv.x, w0, w1);
    float acc = s_z[0] * w0 + s_z[1] * w1;
    attn_res_unpack_bf16x2(wv.y, w0, w1);
    acc += s_z[2] * w0 + s_z[3] * w1;
    attn_res_unpack_bf16x2(wv.z, w0, w1);
    acc += s_z[4] * w0 + s_z[5] * w1;
    attn_res_unpack_bf16x2(wv.w, w0, w1);
    acc += s_z[6] * w0 + s_z[7] * w1;
    return acc;
}

__device__ __forceinline__ float attn_res_warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float attn_res_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Warp-safe reduction of per-thread (sum_sq, raw_dot) into per-warp slots
// `s_red_sq[s][0..active_warps-1]` and `s_red_dot[s][0..active_warps-1]`.
// Handles arbitrary `blockDim.x` in [1, 1024] (including non-multiples of 32)
// without inactive-lane shuffles or SMEM out-of-bounds accesses.
__device__ __forceinline__ void attn_res_store_warp_partial(
    float (&s_red_sq)[ATLAS_ATTN_RES_MAX_SOURCES][33],
    float (&s_red_dot)[ATLAS_ATTN_RES_MAX_SOURCES][33],
    float (&s_tail_sq)[32],
    float (&s_tail_dot)[32],
    unsigned int s,
    unsigned int warp_id,
    unsigned int lane_id,
    float sum_sq,
    float raw_dot
) {
    const unsigned int full_warps = blockDim.x >> 5;
    if ((blockDim.x & 31u) == 0u || warp_id < full_warps) {
        sum_sq = attn_res_warp_reduce_sum(sum_sq);
        raw_dot = attn_res_warp_reduce_sum(raw_dot);
        if (lane_id == 0u) {
            s_red_sq[s][warp_id] = sum_sq;
            s_red_dot[s][warp_id] = raw_dot;
        }
    } else {
        const unsigned int tail_lanes = blockDim.x & 31u;
        const unsigned int active_mask = (1u << tail_lanes) - 1u;
        s_tail_sq[lane_id] = sum_sq;
        s_tail_dot[lane_id] = raw_dot;
        __syncwarp(active_mask);
        if (lane_id == 0u) {
            float tsq = 0.0f;
            float tdt = 0.0f;
            for (unsigned int l = 0u; l < tail_lanes; ++l) {
                tsq += s_tail_sq[l];
                tdt += s_tail_dot[l];
            }
            s_red_sq[s][warp_id] = tsq;
            s_red_dot[s][warp_id] = tdt;
        }
        __syncwarp(active_mask);
    }
}

// Finalize batched per-warp `s_red_sq[s][w]` and `s_red_dot[s][w]` into
// normalized softmax weights `s_weights[0..num_sources-1]`.
__device__ __forceinline__ void attn_res_finalize_softmax_from_smem(
    const float (&s_red_sq)[ATLAS_ATTN_RES_MAX_SOURCES][33],
    const float (&s_red_dot)[ATLAS_ATTN_RES_MAX_SOURCES][33],
    float (&s_weights)[ATLAS_ATTN_RES_MAX_SOURCES],
    unsigned int num_sources,
    unsigned int active_warps,
    unsigned int hidden_dim,
    float eps
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const float inv_hidden = 1.0f / static_cast<float>(hidden_dim);

    __syncthreads();
    if ((blockDim.x & 31u) == 0u) {
        if (warp_id == 0u) {
            float my_alpha = -CUDART_INF_F;
            for (unsigned int s = 0u; s < num_sources; ++s) {
                float sq = (lane_id < active_warps) ? s_red_sq[s][lane_id] : 0.0f;
                float dt = (lane_id < active_warps) ? s_red_dot[s][lane_id] : 0.0f;
                sq = attn_res_warp_reduce_sum(sq);
                dt = attn_res_warp_reduce_sum(dt);
                if (lane_id == s) {
                    my_alpha = dt * rsqrtf(sq * inv_hidden + eps);
                }
            }
            float max_a = my_alpha;
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                max_a = fmaxf(max_a, __shfl_xor_sync(0xFFFFFFFFu, max_a, offset));
            }
            const float exp_a = (lane_id < num_sources) ? expf(my_alpha - max_a) : 0.0f;
            float sum_e = exp_a;
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, offset);
            }
            if (lane_id < num_sources) {
                s_weights[lane_id] = exp_a / sum_e;
            }
        }
    } else if (tid == 0u) {
        float max_a = -CUDART_INF_F;
        for (unsigned int s = 0u; s < num_sources; ++s) {
            float sq = 0.0f;
            float dt = 0.0f;
            for (unsigned int w = 0u; w < active_warps; ++w) {
                sq += s_red_sq[s][w];
                dt += s_red_dot[s][w];
            }
            const float a = dt * rsqrtf(sq * inv_hidden + eps);
            s_weights[s] = a;
            max_a = fmaxf(max_a, a);
        }
        float sum_e = 0.0f;
        for (unsigned int s = 0u; s < num_sources; ++s) {
            const float e = expf(s_weights[s] - max_a);
            s_weights[s] = e;
            sum_e += e;
        }
        const float inv_sum = 1.0f / sum_e;
        for (unsigned int s = 0u; s < num_sources; ++s) {
            s_weights[s] *= inv_sum;
        }
    }
    __syncthreads();
}

// Depth-wise Attention Residual Read (BF16 I/O, FullLayer FP32 math).
//
// Grid:  (rows, 1, 1)
// Block: (block_x, 1, 1) where `block_x` is a multiple of 32 in [32, 1024].
extern "C" __global__ __launch_bounds__(1024, 1) void atlas_attn_res_read_bf16(
    const __nv_bfloat16* const* __restrict__ source_ptrs,
    const __nv_bfloat16* __restrict__ scaled_query,
    __nv_bfloat16* __restrict__ output,
    unsigned int num_sources,
    unsigned int rows,
    unsigned int hidden_dim,
    float eps
) {
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    if (row >= rows || hidden_dim == 0u || num_sources == 0u
        || num_sources > ATLAS_ATTN_RES_MAX_SOURCES
        || blockDim.x == 0u || blockDim.x > 1024u) {
        return;
    }

    __shared__ __align__(16) uint4 s_src_cache[ATLAS_ATTN_RES_SMEM_CACHE_U128];
    __shared__ const __nv_bfloat16* s_ptrs[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_weights[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_red_sq[ATLAS_ATTN_RES_MAX_SOURCES][33];
    __shared__ float s_red_dot[ATLAS_ATTN_RES_MAX_SOURCES][33];
    __shared__ float s_tail_sq[32];
    __shared__ float s_tail_dot[32];
    __shared__ int s_align_mode;

    const unsigned long long row_off =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(hidden_dim);
    __nv_bfloat16* out = output + row_off;

    if (blockDim.x >= 32u) {
        if (tid < 32u) {
            unsigned long long addr_bits = 0ull;
            if (tid < num_sources) {
                const __nv_bfloat16* p = source_ptrs[tid] + row_off;
                s_ptrs[tid] = p;
                addr_bits = reinterpret_cast<unsigned long long>(p);
            }
            const int unaligned16 = __any_sync(0xFFFFFFFFu, (addr_bits & 15ull) != 0ull);
            const int unaligned8 = __any_sync(0xFFFFFFFFu, (addr_bits & 7ull) != 0ull);
            const int unaligned4 = __any_sync(0xFFFFFFFFu, (addr_bits & 3ull) != 0ull);
            if (tid == 0u) {
                const unsigned long long qo_bits =
                    reinterpret_cast<unsigned long long>(scaled_query)
                    | reinterpret_cast<unsigned long long>(out);
                if (!unaligned16 && ((qo_bits & 15ull) == 0ull)) {
                    s_align_mode = 3;
                } else if (!unaligned8 && ((qo_bits & 7ull) == 0ull)) {
                    s_align_mode = 2;
                } else if (!unaligned4 && ((qo_bits & 3ull) == 0ull)) {
                    s_align_mode = 1;
                } else {
                    s_align_mode = 0;
                }
            }
        }
    } else if (tid == 0u) {
        unsigned long long all_bits =
            reinterpret_cast<unsigned long long>(scaled_query)
            | reinterpret_cast<unsigned long long>(out);
        for (unsigned int s = 0u; s < num_sources; ++s) {
            const __nv_bfloat16* p = source_ptrs[s] + row_off;
            s_ptrs[s] = p;
            all_bits |= reinterpret_cast<unsigned long long>(p);
        }
        s_align_mode = ((all_bits & 15ull) == 0ull)
            ? 3
            : (((all_bits & 7ull) == 0ull) ? 2 : (((all_bits & 3ull) == 0ull) ? 1 : 0));
    }
    __syncthreads();

    const int align_mode = s_align_mode;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int num_warps = (blockDim.x + 31u) >> 5;

    if (align_mode == 3 && ((hidden_dim & 7u) == 0u) && ((hidden_dim >> 3) <= blockDim.x)
        && ((blockDim.x & 31u) == 0u)) {
        const unsigned int vec8_dim = hidden_dim >> 3;
        const unsigned int vec8_warps = (vec8_dim + 31u) >> 5;
        const unsigned int grp_threads = vec8_warps << 5;
        const unsigned int num_groups = blockDim.x / grp_threads;
        const unsigned int max_smem_s = ATLAS_ATTN_RES_SMEM_CACHE_U128 / vec8_dim;
        const unsigned int smem_s = (num_sources < max_smem_s) ? num_sources : max_smem_s;

        if (num_groups == 1u) {
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
            if (tid < vec8_dim) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(scaled_query) + tid);
                attn_res_unpack_bf16x2(qv.x, q0, q1);
                attn_res_unpack_bf16x2(qv.y, q2, q3);
                attn_res_unpack_bf16x2(qv.z, q4, q5);
                attn_res_unpack_bf16x2(qv.w, q6, q7);
            }

            if (warp_id < vec8_warps) {
                unsigned int s = 0u;
                for (; s + 3u < smem_s; s += 4u) {
                    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 xv2 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 xv3 = make_uint4(0u, 0u, 0u, 0u);
                    if (tid < vec8_dim) {
                        xv0 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s + 0u]) + tid);
                        xv1 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s + 1u]) + tid);
                        xv2 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s + 2u]) + tid);
                        xv3 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s + 3u]) + tid);
                        s_src_cache[(s + 0u) * vec8_dim + tid] = xv0;
                        s_src_cache[(s + 1u) * vec8_dim + tid] = xv1;
                        s_src_cache[(s + 2u) * vec8_dim + tid] = xv2;
                        s_src_cache[(s + 3u) * vec8_dim + tid] = xv3;
                    }
                    float sq0 = 0.0f, dt0 = 0.0f;
                    float sq1 = 0.0f, dt1 = 0.0f;
                    float sq2 = 0.0f, dt2 = 0.0f;
                    float sq3 = 0.0f, dt3 = 0.0f;
                    if (tid < vec8_dim) {
                        attn_res_accum_sq_dot_bf16x8(xv0, q0, q1, q2, q3, q4, q5, q6, q7, sq0, dt0);
                        attn_res_accum_sq_dot_bf16x8(xv1, q0, q1, q2, q3, q4, q5, q6, q7, sq1, dt1);
                        attn_res_accum_sq_dot_bf16x8(xv2, q0, q1, q2, q3, q4, q5, q6, q7, sq2, dt2);
                        attn_res_accum_sq_dot_bf16x8(xv3, q0, q1, q2, q3, q4, q5, q6, q7, sq3, dt3);
                    }
                    sq0 = attn_res_warp_reduce_sum(sq0);
                    dt0 = attn_res_warp_reduce_sum(dt0);
                    sq1 = attn_res_warp_reduce_sum(sq1);
                    dt1 = attn_res_warp_reduce_sum(dt1);
                    sq2 = attn_res_warp_reduce_sum(sq2);
                    dt2 = attn_res_warp_reduce_sum(dt2);
                    sq3 = attn_res_warp_reduce_sum(sq3);
                    dt3 = attn_res_warp_reduce_sum(dt3);
                    if (lane_id == 0u) {
                        s_red_sq[s + 0u][warp_id] = sq0;
                        s_red_dot[s + 0u][warp_id] = dt0;
                        s_red_sq[s + 1u][warp_id] = sq1;
                        s_red_dot[s + 1u][warp_id] = dt1;
                        s_red_sq[s + 2u][warp_id] = sq2;
                        s_red_dot[s + 2u][warp_id] = dt2;
                        s_red_sq[s + 3u][warp_id] = sq3;
                        s_red_dot[s + 3u][warp_id] = dt3;
                    }
                }
                if (s + 1u < smem_s) {
                    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
                    if (tid < vec8_dim) {
                        xv0 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s + 0u]) + tid);
                        xv1 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s + 1u]) + tid);
                        s_src_cache[(s + 0u) * vec8_dim + tid] = xv0;
                        s_src_cache[(s + 1u) * vec8_dim + tid] = xv1;
                    }
                    float sq0 = 0.0f, dt0 = 0.0f;
                    float sq1 = 0.0f, dt1 = 0.0f;
                    if (tid < vec8_dim) {
                        attn_res_accum_sq_dot_bf16x8(xv0, q0, q1, q2, q3, q4, q5, q6, q7, sq0, dt0);
                        attn_res_accum_sq_dot_bf16x8(xv1, q0, q1, q2, q3, q4, q5, q6, q7, sq1, dt1);
                    }
                    sq0 = attn_res_warp_reduce_sum(sq0);
                    dt0 = attn_res_warp_reduce_sum(dt0);
                    sq1 = attn_res_warp_reduce_sum(sq1);
                    dt1 = attn_res_warp_reduce_sum(dt1);
                    if (lane_id == 0u) {
                        s_red_sq[s + 0u][warp_id] = sq0;
                        s_red_dot[s + 0u][warp_id] = dt0;
                        s_red_sq[s + 1u][warp_id] = sq1;
                        s_red_dot[s + 1u][warp_id] = dt1;
                    }
                    s += 2u;
                }
                for (; s < smem_s; ++s) {
                    float sq = 0.0f, dt = 0.0f;
                    if (tid < vec8_dim) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s]) + tid);
                        s_src_cache[s * vec8_dim + tid] = xv;
                        attn_res_accum_sq_dot_bf16x8(xv, q0, q1, q2, q3, q4, q5, q6, q7, sq, dt);
                    }
                    sq = attn_res_warp_reduce_sum(sq);
                    dt = attn_res_warp_reduce_sum(dt);
                    if (lane_id == 0u) {
                        s_red_sq[s][warp_id] = sq;
                        s_red_dot[s][warp_id] = dt;
                    }
                }
            }

            uint4 r_tail[ATLAS_ATTN_RES_REG_TAIL_U128];
            #pragma unroll
            for (unsigned int k = 0u; k < ATLAS_ATTN_RES_REG_TAIL_U128; ++k) {
                r_tail[k] = make_uint4(0u, 0u, 0u, 0u);
                const unsigned int s = smem_s + k;
                if (s < num_sources && warp_id < vec8_warps && tid < vec8_dim) {
                    r_tail[k] = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s]) + tid);
                }
            }
            #pragma unroll
            for (unsigned int k = 0u; k < ATLAS_ATTN_RES_REG_TAIL_U128; ++k) {
                const unsigned int s = smem_s + k;
                if (s < num_sources && warp_id < vec8_warps) {
                    float sq = 0.0f, dt = 0.0f;
                    if (tid < vec8_dim) {
                        attn_res_accum_sq_dot_bf16x8(
                            r_tail[k], q0, q1, q2, q3, q4, q5, q6, q7, sq, dt);
                    }
                    sq = attn_res_warp_reduce_sum(sq);
                    dt = attn_res_warp_reduce_sum(dt);
                    if (lane_id == 0u) {
                        s_red_sq[s][warp_id] = sq;
                        s_red_dot[s][warp_id] = dt;
                    }
                }
            }

            if (warp_id < vec8_warps) {
                for (unsigned int s = smem_s + ATLAS_ATTN_RES_REG_TAIL_U128; s < num_sources; ++s) {
                    float sq = 0.0f, dt = 0.0f;
                    if (tid < vec8_dim) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s]) + tid);
                        attn_res_accum_sq_dot_bf16x8(xv, q0, q1, q2, q3, q4, q5, q6, q7, sq, dt);
                    }
                    sq = attn_res_warp_reduce_sum(sq);
                    dt = attn_res_warp_reduce_sum(dt);
                    if (lane_id == 0u) {
                        s_red_sq[s][warp_id] = sq;
                        s_red_dot[s][warp_id] = dt;
                    }
                }
            }

            attn_res_finalize_softmax_from_smem(
                s_red_sq, s_red_dot, s_weights, num_sources, vec8_warps, hidden_dim, eps);

            if (tid < vec8_dim) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
                for (unsigned int s = 0u; s < smem_s; ++s) {
                    attn_res_mad_bf16x8(
                        s_src_cache[s * vec8_dim + tid], s_weights[s],
                        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                }
                #pragma unroll
                for (unsigned int k = 0u; k < ATLAS_ATTN_RES_REG_TAIL_U128; ++k) {
                    const unsigned int s = smem_s + k;
                    if (s < num_sources) {
                        attn_res_mad_bf16x8(
                            r_tail[k], s_weights[s],
                            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                    }
                }
                for (unsigned int s = smem_s + ATLAS_ATTN_RES_REG_TAIL_U128; s < num_sources; ++s) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s]) + tid);
                    attn_res_mad_bf16x8(
                        xv, s_weights[s],
                        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                }
                uint4 ov;
                ov.x = attn_res_pack_bf16x2(acc0, acc1);
                ov.y = attn_res_pack_bf16x2(acc2, acc3);
                ov.z = attn_res_pack_bf16x2(acc4, acc5);
                ov.w = attn_res_pack_bf16x2(acc6, acc7);
                reinterpret_cast<uint4*>(out)[tid] = ov;
            }
            return;
        }

        // Multi-group (`blk=512, 1024`): all groups issue 4x uint4 bursts in parallel!
        if (tid < num_groups * grp_threads) {
            const unsigned int grp_id = tid / grp_threads;
            const unsigned int grp_tid = tid - grp_id * grp_threads;
            const unsigned int grp_warp = grp_tid >> 5;

            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
            if (grp_tid < vec8_dim) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(scaled_query) + grp_tid);
                attn_res_unpack_bf16x2(qv.x, q0, q1);
                attn_res_unpack_bf16x2(qv.y, q2, q3);
                attn_res_unpack_bf16x2(qv.z, q4, q5);
                attn_res_unpack_bf16x2(qv.w, q6, q7);
            }

            const unsigned int stride4 = num_groups << 2;
            unsigned int s = grp_id;
            for (; s + 3u * num_groups < num_sources; s += stride4) {
                const unsigned int s0 = s;
                const unsigned int s1 = s + num_groups;
                const unsigned int s2 = s + 2u * num_groups;
                const unsigned int s3 = s + 3u * num_groups;
                uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
                uint4 xv2 = make_uint4(0u, 0u, 0u, 0u);
                uint4 xv3 = make_uint4(0u, 0u, 0u, 0u);
                if (grp_tid < vec8_dim) {
                    xv0 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s0]) + grp_tid);
                    xv1 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s1]) + grp_tid);
                    xv2 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s2]) + grp_tid);
                    xv3 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s3]) + grp_tid);
                    if (s0 < smem_s) s_src_cache[s0 * vec8_dim + grp_tid] = xv0;
                    if (s1 < smem_s) s_src_cache[s1 * vec8_dim + grp_tid] = xv1;
                    if (s2 < smem_s) s_src_cache[s2 * vec8_dim + grp_tid] = xv2;
                    if (s3 < smem_s) s_src_cache[s3 * vec8_dim + grp_tid] = xv3;
                }
                float sq0 = 0.0f, dt0 = 0.0f;
                float sq1 = 0.0f, dt1 = 0.0f;
                float sq2 = 0.0f, dt2 = 0.0f;
                float sq3 = 0.0f, dt3 = 0.0f;
                if (grp_tid < vec8_dim) {
                    attn_res_accum_sq_dot_bf16x8(xv0, q0, q1, q2, q3, q4, q5, q6, q7, sq0, dt0);
                    attn_res_accum_sq_dot_bf16x8(xv1, q0, q1, q2, q3, q4, q5, q6, q7, sq1, dt1);
                    attn_res_accum_sq_dot_bf16x8(xv2, q0, q1, q2, q3, q4, q5, q6, q7, sq2, dt2);
                    attn_res_accum_sq_dot_bf16x8(xv3, q0, q1, q2, q3, q4, q5, q6, q7, sq3, dt3);
                }
                sq0 = attn_res_warp_reduce_sum(sq0);
                dt0 = attn_res_warp_reduce_sum(dt0);
                sq1 = attn_res_warp_reduce_sum(sq1);
                dt1 = attn_res_warp_reduce_sum(dt1);
                sq2 = attn_res_warp_reduce_sum(sq2);
                dt2 = attn_res_warp_reduce_sum(dt2);
                sq3 = attn_res_warp_reduce_sum(sq3);
                dt3 = attn_res_warp_reduce_sum(dt3);
                if (lane_id == 0u) {
                    s_red_sq[s0][grp_warp] = sq0;
                    s_red_dot[s0][grp_warp] = dt0;
                    s_red_sq[s1][grp_warp] = sq1;
                    s_red_dot[s1][grp_warp] = dt1;
                    s_red_sq[s2][grp_warp] = sq2;
                    s_red_dot[s2][grp_warp] = dt2;
                    s_red_sq[s3][grp_warp] = sq3;
                    s_red_dot[s3][grp_warp] = dt3;
                }
            }
            for (; s < num_sources; s += num_groups) {
                float sq = 0.0f, dt = 0.0f;
                if (grp_tid < vec8_dim) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s]) + grp_tid);
                    if (s < smem_s) s_src_cache[s * vec8_dim + grp_tid] = xv;
                    attn_res_accum_sq_dot_bf16x8(xv, q0, q1, q2, q3, q4, q5, q6, q7, sq, dt);
                }
                sq = attn_res_warp_reduce_sum(sq);
                dt = attn_res_warp_reduce_sum(dt);
                if (lane_id == 0u) {
                    s_red_sq[s][grp_warp] = sq;
                    s_red_dot[s][grp_warp] = dt;
                }
            }
        }

        attn_res_finalize_softmax_from_smem(
            s_red_sq, s_red_dot, s_weights, num_sources, vec8_warps, hidden_dim, eps);

        const unsigned int vec4_dim = hidden_dim >> 2;
        if (vec4_dim <= blockDim.x) {
            if (tid < vec4_dim) {
                const uint2* cache64 = reinterpret_cast<const uint2*>(s_src_cache);
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (unsigned int s = 0u; s < smem_s; ++s) {
                    const uint2 cv = cache64[s * vec4_dim + tid];
                    const float w = s_weights[s];
                    float v0, v1, v2, v3;
                    attn_res_unpack_bf16x2(cv.x, v0, v1);
                    attn_res_unpack_bf16x2(cv.y, v2, v3);
                    acc0 += w * v0;
                    acc1 += w * v1;
                    acc2 += w * v2;
                    acc3 += w * v3;
                }
                #pragma unroll 4
                for (unsigned int s = smem_s; s < num_sources; ++s) {
                    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(s_ptrs[s]) + tid);
                    const float w = s_weights[s];
                    float v0, v1, v2, v3;
                    attn_res_unpack_bf16x2(xv.x, v0, v1);
                    attn_res_unpack_bf16x2(xv.y, v2, v3);
                    acc0 += w * v0;
                    acc1 += w * v1;
                    acc2 += w * v2;
                    acc3 += w * v3;
                }
                uint2 ov;
                ov.x = attn_res_pack_bf16x2(acc0, acc1);
                ov.y = attn_res_pack_bf16x2(acc2, acc3);
                reinterpret_cast<uint2*>(out)[tid] = ov;
            }
        } else {
            const unsigned int half_dim = hidden_dim >> 1;
            const unsigned int* cache32 = reinterpret_cast<const unsigned int*>(s_src_cache);
            for (unsigned int i = tid; i < half_dim; i += blockDim.x) {
                float acc0 = 0.0f, acc1 = 0.0f;
                for (unsigned int s = 0u; s < smem_s; ++s) {
                    float v0, v1;
                    attn_res_unpack_bf16x2(cache32[s * half_dim + i], v0, v1);
                    const float w = s_weights[s];
                    acc0 += w * v0;
                    acc1 += w * v1;
                }
                #pragma unroll 4
                for (unsigned int s = smem_s; s < num_sources; ++s) {
                    float v0, v1;
                    attn_res_unpack_bf16x2(
                        __ldg(reinterpret_cast<const unsigned int*>(s_ptrs[s]) + i), v0, v1);
                    const float w = s_weights[s];
                    acc0 += w * v0;
                    acc1 += w * v1;
                }
                reinterpret_cast<unsigned int*>(out)[i] = attn_res_pack_bf16x2(acc0, acc1);
            }
        }
        return;
    }

    // General Path (`hidden_dim > 8*blockDim.x`, odd `hidden_dim`, or unaligned pointers)
    if (align_mode == 3) {
        const unsigned int vec8_dim = hidden_dim >> 3;
        const unsigned int vec8_elems = vec8_dim << 3;
        const unsigned int max_smem_s =
            (vec8_dim > 0u) ? (ATLAS_ATTN_RES_SMEM_CACHE_U128 / vec8_dim) : 0u;
        const unsigned int smem_s = (num_sources < max_smem_s) ? num_sources : max_smem_s;
        const uint4* q128 = reinterpret_cast<const uint4*>(scaled_query);

        for (unsigned int s = 0u; s < num_sources; ++s) {
            const uint4* x128 = reinterpret_cast<const uint4*>(s_ptrs[s]);
            float sum_sq = 0.0f, raw_dot = 0.0f;
            for (unsigned int i = tid; i < vec8_dim; i += blockDim.x) {
                const uint4 qv = __ldg(q128 + i);
                const uint4 xv = __ldg(x128 + i);
                if (s < smem_s) s_src_cache[s * vec8_dim + i] = xv;
                float q0, q1, q2, q3, q4, q5, q6, q7;
                attn_res_unpack_bf16x2(qv.x, q0, q1);
                attn_res_unpack_bf16x2(qv.y, q2, q3);
                attn_res_unpack_bf16x2(qv.z, q4, q5);
                attn_res_unpack_bf16x2(qv.w, q6, q7);
                attn_res_accum_sq_dot_bf16x8(xv, q0, q1, q2, q3, q4, q5, q6, q7, sum_sq, raw_dot);
            }
            for (unsigned int d = vec8_elems + tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __bfloat162float(__ldg(s_ptrs[s] + d));
                const float qv = __bfloat162float(__ldg(scaled_query + d));
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
            attn_res_store_warp_partial(
                s_red_sq, s_red_dot, s_tail_sq, s_tail_dot,
                s, warp_id, lane_id, sum_sq, raw_dot);
        }

        attn_res_finalize_softmax_from_smem(
            s_red_sq, s_red_dot, s_weights, num_sources, num_warps, hidden_dim, eps);

        uint4* out128 = reinterpret_cast<uint4*>(out);
        for (unsigned int i = tid; i < vec8_dim; i += blockDim.x) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
            for (unsigned int s = 0u; s < smem_s; ++s) {
                attn_res_mad_bf16x8(
                    s_src_cache[s * vec8_dim + i], s_weights[s],
                    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            }
            #pragma unroll 4
            for (unsigned int s = smem_s; s < num_sources; ++s) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s]) + i);
                attn_res_mad_bf16x8(
                    xv, s_weights[s],
                    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            }
            uint4 ov;
            ov.x = attn_res_pack_bf16x2(acc0, acc1);
            ov.y = attn_res_pack_bf16x2(acc2, acc3);
            ov.z = attn_res_pack_bf16x2(acc4, acc5);
            ov.w = attn_res_pack_bf16x2(acc6, acc7);
            out128[i] = ov;
        }
        for (unsigned int d = vec8_elems + tid; d < hidden_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (unsigned int s = 0u; s < num_sources; ++s) {
                acc += s_weights[s] * __bfloat162float(__ldg(s_ptrs[s] + d));
            }
            out[d] = __float2bfloat16(acc);
        }
    } else if (align_mode >= 1) {
        const unsigned int half_dim = hidden_dim >> 1;
        const unsigned int half_elems = half_dim << 1;
        const unsigned int* q32 = reinterpret_cast<const unsigned int*>(scaled_query);

        for (unsigned int s = 0u; s < num_sources; ++s) {
            const unsigned int* x32 = reinterpret_cast<const unsigned int*>(s_ptrs[s]);
            float sum_sq = 0.0f, raw_dot = 0.0f;
            for (unsigned int i = tid; i < half_dim; i += blockDim.x) {
                float x0, x1, q0, q1;
                attn_res_unpack_bf16x2(__ldg(x32 + i), x0, x1);
                attn_res_unpack_bf16x2(__ldg(q32 + i), q0, q1);
                sum_sq += x0 * x0 + x1 * x1;
                raw_dot += x0 * q0 + x1 * q1;
            }
            for (unsigned int d = half_elems + tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __bfloat162float(__ldg(s_ptrs[s] + d));
                const float qv = __bfloat162float(__ldg(scaled_query + d));
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
            attn_res_store_warp_partial(
                s_red_sq, s_red_dot, s_tail_sq, s_tail_dot,
                s, warp_id, lane_id, sum_sq, raw_dot);
        }

        attn_res_finalize_softmax_from_smem(
            s_red_sq, s_red_dot, s_weights, num_sources, num_warps, hidden_dim, eps);

        unsigned int* out32 = reinterpret_cast<unsigned int*>(out);
        for (unsigned int i = tid; i < half_dim; i += blockDim.x) {
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll 4
            for (unsigned int s = 0u; s < num_sources; ++s) {
                float v0, v1;
                attn_res_unpack_bf16x2(
                    __ldg(reinterpret_cast<const unsigned int*>(s_ptrs[s]) + i), v0, v1);
                const float w = s_weights[s];
                acc0 += w * v0;
                acc1 += w * v1;
            }
            out32[i] = attn_res_pack_bf16x2(acc0, acc1);
        }
        for (unsigned int d = half_elems + tid; d < hidden_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (unsigned int s = 0u; s < num_sources; ++s) {
                acc += s_weights[s] * __bfloat162float(__ldg(s_ptrs[s] + d));
            }
            out[d] = __float2bfloat16(acc);
        }
    } else {
        for (unsigned int s = 0u; s < num_sources; ++s) {
            const __nv_bfloat16* x = s_ptrs[s];
            float sum_sq = 0.0f, raw_dot = 0.0f;
            for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __bfloat162float(__ldg(x + d));
                const float qv = __bfloat162float(__ldg(scaled_query + d));
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
            attn_res_store_warp_partial(
                s_red_sq, s_red_dot, s_tail_sq, s_tail_dot,
                s, warp_id, lane_id, sum_sq, raw_dot);
        }

        attn_res_finalize_softmax_from_smem(
            s_red_sq, s_red_dot, s_weights, num_sources, num_warps, hidden_dim, eps);

        for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (unsigned int s = 0u; s < num_sources; ++s) {
                acc += s_weights[s] * __bfloat162float(__ldg(s_ptrs[s] + d));
            }
            out[d] = __float2bfloat16(acc);
        }
    }
}

// Depth-wise Attention Residual Read (FP32 I/O twin).
//
// Grid:  (rows, 1, 1)
// Block: (block_x, 1, 1) where `block_x` is a multiple of 32 in [32, 1024].
extern "C" __global__ __launch_bounds__(1024, 1) void atlas_attn_res_read_f32(
    const float* const* __restrict__ source_ptrs,
    const float* __restrict__ scaled_query,
    float* __restrict__ output,
    unsigned int num_sources,
    unsigned int rows,
    unsigned int hidden_dim,
    float eps
) {
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    if (row >= rows || hidden_dim == 0u || num_sources == 0u
        || num_sources > ATLAS_ATTN_RES_MAX_SOURCES
        || blockDim.x == 0u || blockDim.x > 1024u) {
        return;
    }

    __shared__ const float* s_ptrs[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_weights[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_red_sq[ATLAS_ATTN_RES_MAX_SOURCES][33];
    __shared__ float s_red_dot[ATLAS_ATTN_RES_MAX_SOURCES][33];
    __shared__ float s_tail_sq[32];
    __shared__ float s_tail_dot[32];
    __shared__ int s_aligned16;

    const unsigned long long row_off =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(hidden_dim);
    float* out = output + row_off;

    if (blockDim.x >= 32u) {
        if (tid < 32u) {
            unsigned long long addr_bits = 0ull;
            if (tid < num_sources) {
                const float* p = source_ptrs[tid] + row_off;
                s_ptrs[tid] = p;
                addr_bits = reinterpret_cast<unsigned long long>(p);
            }
            const int unaligned16 = __any_sync(0xFFFFFFFFu, (addr_bits & 15ull) != 0ull);
            if (tid == 0u) {
                const unsigned long long qo_bits =
                    reinterpret_cast<unsigned long long>(scaled_query)
                    | reinterpret_cast<unsigned long long>(out);
                s_aligned16 = (!unaligned16 && ((qo_bits & 15ull) == 0ull)) ? 1 : 0;
            }
        }
    } else if (tid == 0u) {
        unsigned long long all_bits =
            reinterpret_cast<unsigned long long>(scaled_query)
            | reinterpret_cast<unsigned long long>(out);
        for (unsigned int s = 0u; s < num_sources; ++s) {
            const float* p = source_ptrs[s] + row_off;
            s_ptrs[s] = p;
            all_bits |= reinterpret_cast<unsigned long long>(p);
        }
        s_aligned16 = ((all_bits & 15ull) == 0ull) ? 1 : 0;
    }
    __syncthreads();

    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;

    if (s_aligned16 != 0) {
        const unsigned int vec4_dim = hidden_dim >> 2;
        const unsigned int vec4_elems = vec4_dim << 2;
        const float4* q128 = reinterpret_cast<const float4*>(scaled_query);

        for (unsigned int s = 0u; s < num_sources; ++s) {
            const float4* x128 = reinterpret_cast<const float4*>(s_ptrs[s]);
            float sum_sq = 0.0f, raw_dot = 0.0f;
            for (unsigned int i = tid; i < vec4_dim; i += blockDim.x) {
                const float4 qv = __ldg(q128 + i);
                const float4 xv = __ldg(x128 + i);
                sum_sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                raw_dot += xv.x * qv.x + xv.y * qv.y + xv.z * qv.z + xv.w * qv.w;
            }
            for (unsigned int d = vec4_elems + tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __ldg(s_ptrs[s] + d);
                const float qv = __ldg(scaled_query + d);
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
            attn_res_store_warp_partial(
                s_red_sq, s_red_dot, s_tail_sq, s_tail_dot,
                s, warp_id, lane_id, sum_sq, raw_dot);
        }
    } else {
        for (unsigned int s = 0u; s < num_sources; ++s) {
            const float* x = s_ptrs[s];
            float sum_sq = 0.0f, raw_dot = 0.0f;
            for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __ldg(x + d);
                const float qv = __ldg(scaled_query + d);
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
            attn_res_store_warp_partial(
                s_red_sq, s_red_dot, s_tail_sq, s_tail_dot,
                s, warp_id, lane_id, sum_sq, raw_dot);
        }
    }

    attn_res_finalize_softmax_from_smem(
        s_red_sq, s_red_dot, s_weights, num_sources, (blockDim.x + 31u) >> 5, hidden_dim, eps);

    if (s_aligned16 != 0) {
        const unsigned int vec4_dim = hidden_dim >> 2;
        const unsigned int vec4_elems = vec4_dim << 2;
        float4* out128 = reinterpret_cast<float4*>(out);
        for (unsigned int i = tid; i < vec4_dim; i += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll 4
            for (unsigned int s = 0u; s < num_sources; ++s) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(s_ptrs[s]) + i);
                const float w = s_weights[s];
                acc.x += w * xv.x;
                acc.y += w * xv.y;
                acc.z += w * xv.z;
                acc.w += w * xv.w;
            }
            out128[i] = acc;
        }
        for (unsigned int d = vec4_elems + tid; d < hidden_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (unsigned int s = 0u; s < num_sources; ++s) {
                acc += s_weights[s] * __ldg(s_ptrs[s] + d);
            }
            out[d] = acc;
        }
    } else {
        for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (unsigned int s = 0u; s < num_sources; ++s) {
                acc += s_weights[s] * __ldg(s_ptrs[s] + d);
            }
            out[d] = acc;
        }
    }
}

// Fused Low-Rank MessageGate Update (BF16 I/O, FP32 accumulation).
//
// Grid:  (rows, ceil(hidden_dim / 256), 1)
// Block: (256, 1, 1)
extern "C" __global__ void atlas_attn_res_message_gate_bf16(
    const __nv_bfloat16* __restrict__ h_prev,
    const __nv_bfloat16* __restrict__ sublayer_out,
    const __nv_bfloat16* __restrict__ forget_state_proj,
    const __nv_bfloat16* __restrict__ forget_msg_proj,
    const __nv_bfloat16* __restrict__ gain_state_proj,
    const __nv_bfloat16* __restrict__ gain_msg_proj,
    const __nv_bfloat16* __restrict__ forget_gain_weights,
    __nv_bfloat16* __restrict__ h_next,
    unsigned int rows,
    unsigned int hidden_dim,
    unsigned int rank
) {
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int d_base = blockIdx.y * blockDim.x;
    const unsigned int d = d_base + tid;
    if (row >= rows || hidden_dim == 0u || rank == 0u) {
        return;
    }

    __shared__ __align__(16) uint4 s_act[64];
    __shared__ float s_zf[ATLAS_MSG_GATE_TILE_K];
    __shared__ float s_zg[ATLAS_MSG_GATE_TILE_K];

    const unsigned long long row_off =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(hidden_dim);
    const unsigned long long elem_idx = row_off + d;
    const unsigned long long row_rank_off =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(rank);
    const unsigned long long gate_stride =
        static_cast<unsigned long long>(hidden_dim) * static_cast<unsigned long long>(rank);
    const __nv_bfloat16* wf_row = (d < hidden_dim)
        ? (forget_gain_weights + static_cast<unsigned long long>(d) * rank)
        : nullptr;
    const __nv_bfloat16* wg_row = (d < hidden_dim)
        ? (forget_gain_weights + gate_stride + static_cast<unsigned long long>(d) * rank)
        : nullptr;

    const bool same_gate_latents =
        (gain_state_proj == forget_state_proj) && (gain_msg_proj == forget_msg_proj);

    const __nv_bfloat16* hp_tile = h_prev + row_off + d_base;
    const __nv_bfloat16* so_tile = sublayer_out + row_off + d_base;
    __nv_bfloat16* hn_tile = h_next + row_off + d_base;
    const unsigned long long tile_align_bits =
        reinterpret_cast<unsigned long long>(hp_tile)
        | reinterpret_cast<unsigned long long>(so_tile)
        | reinterpret_cast<unsigned long long>(hn_tile)
        | reinterpret_cast<unsigned long long>(
            forget_gain_weights + static_cast<unsigned long long>(d_base) * rank)
        | reinterpret_cast<unsigned long long>(
            forget_gain_weights + gate_stride + static_cast<unsigned long long>(d_base) * rank);

    // Warp-specialized 128-bit coalesced fast path for full 256-wide tiles (`rank = 8, 16, ...`):
    //   - Warp 0 loads 256 BF16s of `h_prev` (`LDG.E.128`)
    //   - Warp 1 loads 256 BF16s of `sublayer_out` (`LDG.E.128`)
    //   - Warps 2..7 load `s_zf` / `s_zg` in parallel
    //   - All 8 warps prefetch `wf` / `wg` (`LDG.E.128`) before the single `__syncthreads()`
    //   - Each warp packs & writes `h_next` via 4-lane `STG.E.128` (`uint4`) with zero extra sync.
    if ((rank <= ATLAS_MSG_GATE_TILE_K) && ((rank & 7u) == 0u)
        && blockDim.x == 256u && (d_base + 256u <= hidden_dim)
        && ((tile_align_bits & 15ull) == 0ull)) {
        if (tid < 32u) {
            s_act[tid] = __ldg(reinterpret_cast<const uint4*>(hp_tile) + tid);
        } else if (tid < 64u) {
            s_act[tid] = __ldg(reinterpret_cast<const uint4*>(so_tile) + (tid - 32u));
        }
        for (unsigned int k = (tid + 192u) & 255u; k < rank; k += 256u) {
            const unsigned long long idx = row_rank_off + k;
            const float fs = __bfloat162float(__ldg(forget_state_proj + idx));
            const float fm =
                (forget_msg_proj != nullptr) ? __bfloat162float(__ldg(forget_msg_proj + idx)) : 0.0f;
            const float zf = fs + fm;
            s_zf[k] = zf;
            if (same_gate_latents) {
                s_zg[k] = zf;
            } else {
                const float gs = __bfloat162float(__ldg(gain_state_proj + idx));
                const float gm =
                    (gain_msg_proj != nullptr) ? __bfloat162float(__ldg(gain_msg_proj + idx)) : 0.0f;
                s_zg[k] = gs + gm;
            }
        }

        const uint4* wf128 = reinterpret_cast<const uint4*>(wf_row);
        const uint4* wg128 = reinterpret_cast<const uint4*>(wg_row);
        float f_logit = 0.0f;
        float g_logit = 0.0f;

        if (rank == 16u) {
            const uint4 wfv0 = __ldg(wf128 + 0u);
            const uint4 wfv1 = __ldg(wf128 + 1u);
            const uint4 wgv0 = __ldg(wg128 + 0u);
            const uint4 wgv1 = __ldg(wg128 + 1u);
            __syncthreads();
            f_logit = attn_res_dot_bf16x8_smem(wfv0, s_zf + 0u)
                    + attn_res_dot_bf16x8_smem(wfv1, s_zf + 8u);
            g_logit = attn_res_dot_bf16x8_smem(wgv0, s_zg + 0u)
                    + attn_res_dot_bf16x8_smem(wgv1, s_zg + 8u);
        } else {
            const uint4 wfv0 = __ldg(wf128 + 0u);
            const uint4 wgv0 = __ldg(wg128 + 0u);
            __syncthreads();
            f_logit = attn_res_dot_bf16x8_smem(wfv0, s_zf + 0u);
            g_logit = attn_res_dot_bf16x8_smem(wgv0, s_zg + 0u);
            const unsigned int vecs = rank >> 3;
            for (unsigned int v = 1u; v < vecs; ++v) {
                const uint4 wfv = __ldg(wf128 + v);
                const uint4 wgv = __ldg(wg128 + v);
                const unsigned int k0 = v << 3;
                f_logit += attn_res_dot_bf16x8_smem(wfv, s_zf + k0);
                g_logit += attn_res_dot_bf16x8_smem(wgv, s_zg + k0);
            }
        }

        const __nv_bfloat16* s_hp_bf16 = reinterpret_cast<const __nv_bfloat16*>(s_act);
        const float hp_v = __bfloat162float(s_hp_bf16[tid]);
        const float so_v = __bfloat162float(s_hp_bf16[tid + 256u]);
        const float f = attn_res_sigmoid_f32(f_logit);
        const float g = attn_res_sigmoid_f32(g_logit);
        const float out_val = f * hp_v + g * so_v;

        const unsigned int lane_id = tid & 31u;
        const float pair_hi = __shfl_down_sync(0xFFFFFFFFu, out_val, 1);
        const unsigned int packed2 = attn_res_pack_bf16x2(out_val, pair_hi);
        uint4 out_v4;
        out_v4.x = __shfl_sync(0xFFFFFFFFu, packed2, (lane_id << 3) + 0u);
        out_v4.y = __shfl_sync(0xFFFFFFFFu, packed2, (lane_id << 3) + 2u);
        out_v4.z = __shfl_sync(0xFFFFFFFFu, packed2, (lane_id << 3) + 4u);
        out_v4.w = __shfl_sync(0xFFFFFFFFu, packed2, (lane_id << 3) + 6u);
        if (lane_id < 4u) {
            reinterpret_cast<uint4*>(hn_tile + (tid & ~31u))[lane_id] = out_v4;
        }
        return;
    }

    // General path (partial edge tile, odd/unaligned hidden_dim or rank, or rank > 256)
    float hp = 0.0f;
    float so = 0.0f;
    if (d < hidden_dim) {
        hp = __bfloat162float(__ldg(h_prev + elem_idx));
        so = __bfloat162float(__ldg(sublayer_out + elem_idx));
    }

    float f_logit = 0.0f;
    float g_logit = 0.0f;

    for (unsigned int k_base = 0u; k_base < rank; k_base += ATLAS_MSG_GATE_TILE_K) {
        unsigned int tile_len = rank - k_base;
        if (tile_len > ATLAS_MSG_GATE_TILE_K) {
            tile_len = ATLAS_MSG_GATE_TILE_K;
        }

        for (unsigned int i = tid; i < tile_len; i += blockDim.x) {
            const unsigned long long idx = row_rank_off + k_base + i;
            const float fs = __bfloat162float(__ldg(forget_state_proj + idx));
            const float fm =
                (forget_msg_proj != nullptr) ? __bfloat162float(__ldg(forget_msg_proj + idx)) : 0.0f;
            const float zf = fs + fm;
            s_zf[i] = zf;
            if (same_gate_latents) {
                s_zg[i] = zf;
            } else {
                const float gs = __bfloat162float(__ldg(gain_state_proj + idx));
                const float gm =
                    (gain_msg_proj != nullptr) ? __bfloat162float(__ldg(gain_msg_proj + idx)) : 0.0f;
                s_zg[i] = gs + gm;
            }
        }
        __syncthreads();

        if (d < hidden_dim) {
            const __nv_bfloat16* wf_tile = wf_row + k_base;
            const __nv_bfloat16* wg_tile = wg_row + k_base;
            unsigned int kk = 0u;
            const unsigned long long wf_wg_bits =
                reinterpret_cast<unsigned long long>(wf_tile)
                | reinterpret_cast<unsigned long long>(wg_tile);

            if ((tile_len >= 8u) && ((wf_wg_bits & 15ull) == 0ull)) {
                const uint4* wf128 = reinterpret_cast<const uint4*>(wf_tile);
                const uint4* wg128 = reinterpret_cast<const uint4*>(wg_tile);
                const unsigned int vecs = tile_len >> 3;
                for (unsigned int v = 0u; v < vecs; ++v) {
                    const uint4 wfv = __ldg(wf128 + v);
                    const uint4 wgv = __ldg(wg128 + v);
                    const unsigned int k0 = v << 3;
                    f_logit += attn_res_dot_bf16x8_smem(wfv, s_zf + k0);
                    g_logit += attn_res_dot_bf16x8_smem(wgv, s_zg + k0);
                }
                kk = vecs << 3;
            } else if ((tile_len >= 2u) && ((wf_wg_bits & 3ull) == 0ull)) {
                const unsigned int* wf32 = reinterpret_cast<const unsigned int*>(wf_tile);
                const unsigned int* wg32 = reinterpret_cast<const unsigned int*>(wg_tile);
                const unsigned int pairs = tile_len >> 1;
                for (unsigned int p = 0u; p < pairs; ++p) {
                    float wf0, wf1, wg0, wg1;
                    attn_res_unpack_bf16x2(__ldg(wf32 + p), wf0, wf1);
                    attn_res_unpack_bf16x2(__ldg(wg32 + p), wg0, wg1);
                    const unsigned int k0 = p << 1;
                    f_logit += s_zf[k0] * wf0 + s_zf[k0 + 1u] * wf1;
                    g_logit += s_zg[k0] * wg0 + s_zg[k0 + 1u] * wg1;
                }
                kk = pairs << 1;
            }
            for (; kk < tile_len; ++kk) {
                f_logit += s_zf[kk] * __bfloat162float(__ldg(wf_tile + kk));
                g_logit += s_zg[kk] * __bfloat162float(__ldg(wg_tile + kk));
            }
        }
        if (k_base + ATLAS_MSG_GATE_TILE_K < rank) {
            __syncthreads();
        }
    }

    if (d < hidden_dim) {
        const float f = attn_res_sigmoid_f32(f_logit);
        const float g = attn_res_sigmoid_f32(g_logit);
        h_next[elem_idx] = __float2bfloat16(f * hp + g * so);
    }
}

// Fused Low-Rank MessageGate Update (FP32 I/O twin).
//
// Grid:  (rows, ceil(hidden_dim / 256), 1)
// Block: (256, 1, 1)
extern "C" __global__ void atlas_attn_res_message_gate_f32(
    const float* __restrict__ h_prev,
    const float* __restrict__ sublayer_out,
    const float* __restrict__ forget_state_proj,
    const float* __restrict__ forget_msg_proj,
    const float* __restrict__ gain_state_proj,
    const float* __restrict__ gain_msg_proj,
    const float* __restrict__ forget_gain_weights,
    float* __restrict__ h_next,
    unsigned int rows,
    unsigned int hidden_dim,
    unsigned int rank
) {
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int d_base = blockIdx.y * blockDim.x;
    const unsigned int d = d_base + tid;
    if (row >= rows || hidden_dim == 0u || rank == 0u) {
        return;
    }

    __shared__ __align__(16) float4 s_act[128];
    __shared__ float s_zf[ATLAS_MSG_GATE_TILE_K];
    __shared__ float s_zg[ATLAS_MSG_GATE_TILE_K];

    const unsigned long long row_off =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(hidden_dim);
    const unsigned long long elem_idx = row_off + d;
    const unsigned long long row_rank_off =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(rank);
    const unsigned long long gate_stride =
        static_cast<unsigned long long>(hidden_dim) * static_cast<unsigned long long>(rank);
    const float* wf_row = (d < hidden_dim)
        ? (forget_gain_weights + static_cast<unsigned long long>(d) * rank)
        : nullptr;
    const float* wg_row = (d < hidden_dim)
        ? (forget_gain_weights + gate_stride + static_cast<unsigned long long>(d) * rank)
        : nullptr;

    const bool same_gate_latents =
        (gain_state_proj == forget_state_proj) && (gain_msg_proj == forget_msg_proj);

    const float* hp_tile = h_prev + row_off + d_base;
    const float* so_tile = sublayer_out + row_off + d_base;
    float* hn_tile = h_next + row_off + d_base;
    const unsigned long long tile_align_bits =
        reinterpret_cast<unsigned long long>(hp_tile)
        | reinterpret_cast<unsigned long long>(so_tile)
        | reinterpret_cast<unsigned long long>(hn_tile)
        | reinterpret_cast<unsigned long long>(
            forget_gain_weights + static_cast<unsigned long long>(d_base) * rank)
        | reinterpret_cast<unsigned long long>(
            forget_gain_weights + gate_stride + static_cast<unsigned long long>(d_base) * rank);

    if ((rank <= ATLAS_MSG_GATE_TILE_K) && ((rank & 3u) == 0u)
        && blockDim.x == 256u && (d_base + 256u <= hidden_dim)
        && ((tile_align_bits & 15ull) == 0ull)) {
        if (tid < 64u) {
            s_act[tid] = __ldg(reinterpret_cast<const float4*>(hp_tile) + tid);
        } else if (tid < 128u) {
            s_act[tid] = __ldg(reinterpret_cast<const float4*>(so_tile) + (tid - 64u));
        }
        for (unsigned int k = (tid + 128u) & 255u; k < rank; k += 256u) {
            const unsigned long long idx = row_rank_off + k;
            const float fs = __ldg(forget_state_proj + idx);
            const float fm = (forget_msg_proj != nullptr) ? __ldg(forget_msg_proj + idx) : 0.0f;
            const float zf = fs + fm;
            s_zf[k] = zf;
            if (same_gate_latents) {
                s_zg[k] = zf;
            } else {
                const float gs = __ldg(gain_state_proj + idx);
                const float gm = (gain_msg_proj != nullptr) ? __ldg(gain_msg_proj + idx) : 0.0f;
                s_zg[k] = gs + gm;
            }
        }

        const float4* wf128 = reinterpret_cast<const float4*>(wf_row);
        const float4* wg128 = reinterpret_cast<const float4*>(wg_row);
        const float4 wfv0 = __ldg(wf128 + 0u);
        const float4 wgv0 = __ldg(wg128 + 0u);
        __syncthreads();

        float f_logit = s_zf[0] * wfv0.x + s_zf[1] * wfv0.y + s_zf[2] * wfv0.z + s_zf[3] * wfv0.w;
        float g_logit = s_zg[0] * wgv0.x + s_zg[1] * wgv0.y + s_zg[2] * wgv0.z + s_zg[3] * wgv0.w;
        const unsigned int vecs = rank >> 2;
        for (unsigned int v = 1u; v < vecs; ++v) {
            const float4 wfv = __ldg(wf128 + v);
            const float4 wgv = __ldg(wg128 + v);
            const unsigned int k0 = v << 2;
            f_logit += s_zf[k0 + 0u] * wfv.x + s_zf[k0 + 1u] * wfv.y
                     + s_zf[k0 + 2u] * wfv.z + s_zf[k0 + 3u] * wfv.w;
            g_logit += s_zg[k0 + 0u] * wgv.x + s_zg[k0 + 1u] * wgv.y
                     + s_zg[k0 + 2u] * wgv.z + s_zg[k0 + 3u] * wgv.w;
        }

        const float* s_hp_f32 = reinterpret_cast<const float*>(s_act);
        const float f = attn_res_sigmoid_f32(f_logit);
        const float g = attn_res_sigmoid_f32(g_logit);
        const float out_val = f * s_hp_f32[tid] + g * s_hp_f32[tid + 256u];

        const unsigned int lane_id = tid & 31u;
        float4 out_v4;
        out_v4.x = __shfl_sync(0xFFFFFFFFu, out_val, (lane_id << 2) + 0u);
        out_v4.y = __shfl_sync(0xFFFFFFFFu, out_val, (lane_id << 2) + 1u);
        out_v4.z = __shfl_sync(0xFFFFFFFFu, out_val, (lane_id << 2) + 2u);
        out_v4.w = __shfl_sync(0xFFFFFFFFu, out_val, (lane_id << 2) + 3u);
        if (lane_id < 8u) {
            reinterpret_cast<float4*>(hn_tile + (tid & ~31u))[lane_id] = out_v4;
        }
        return;
    }

    float hp = 0.0f;
    float so = 0.0f;
    if (d < hidden_dim) {
        hp = __ldg(h_prev + elem_idx);
        so = __ldg(sublayer_out + elem_idx);
    }

    float f_logit = 0.0f;
    float g_logit = 0.0f;

    for (unsigned int k_base = 0u; k_base < rank; k_base += ATLAS_MSG_GATE_TILE_K) {
        unsigned int tile_len = rank - k_base;
        if (tile_len > ATLAS_MSG_GATE_TILE_K) {
            tile_len = ATLAS_MSG_GATE_TILE_K;
        }

        for (unsigned int i = tid; i < tile_len; i += blockDim.x) {
            const unsigned long long idx = row_rank_off + k_base + i;
            const float fs = __ldg(forget_state_proj + idx);
            const float fm = (forget_msg_proj != nullptr) ? __ldg(forget_msg_proj + idx) : 0.0f;
            const float zf = fs + fm;
            s_zf[i] = zf;
            if (same_gate_latents) {
                s_zg[i] = zf;
            } else {
                const float gs = __ldg(gain_state_proj + idx);
                const float gm = (gain_msg_proj != nullptr) ? __ldg(gain_msg_proj + idx) : 0.0f;
                s_zg[i] = gs + gm;
            }
        }
        __syncthreads();

        if (d < hidden_dim) {
            const float* wf_tile = wf_row + k_base;
            const float* wg_tile = wg_row + k_base;
            unsigned int kk = 0u;
            const unsigned long long wf_wg_bits =
                reinterpret_cast<unsigned long long>(wf_tile)
                | reinterpret_cast<unsigned long long>(wg_tile);
            if ((tile_len >= 4u) && ((wf_wg_bits & 15ull) == 0ull)) {
                const float4* wf128 = reinterpret_cast<const float4*>(wf_tile);
                const float4* wg128 = reinterpret_cast<const float4*>(wg_tile);
                const unsigned int vecs = tile_len >> 2;
                for (unsigned int v = 0u; v < vecs; ++v) {
                    const float4 wfv = __ldg(wf128 + v);
                    const float4 wgv = __ldg(wg128 + v);
                    const unsigned int k0 = v << 2;
                    f_logit += s_zf[k0 + 0u] * wfv.x + s_zf[k0 + 1u] * wfv.y
                             + s_zf[k0 + 2u] * wfv.z + s_zf[k0 + 3u] * wfv.w;
                    g_logit += s_zg[k0 + 0u] * wgv.x + s_zg[k0 + 1u] * wgv.y
                             + s_zg[k0 + 2u] * wgv.z + s_zg[k0 + 3u] * wgv.w;
                }
                kk = vecs << 2;
            }
            for (; kk < tile_len; ++kk) {
                f_logit += s_zf[kk] * __ldg(wf_tile + kk);
                g_logit += s_zg[kk] * __ldg(wg_tile + kk);
            }
        }
        if (k_base + ATLAS_MSG_GATE_TILE_K < rank) {
            __syncthreads();
        }
    }

    if (d < hidden_dim) {
        const float f = attn_res_sigmoid_f32(f_logit);
        const float g = attn_res_sigmoid_f32(g_logit);
        h_next[elem_idx] = f * hp + g * so;
    }
}
