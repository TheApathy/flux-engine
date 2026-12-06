// SPDX-License-Identifier: AGPL-3.0-only

// Moonshot / Uzu-inspired Block Attention Residuals (`AttnRes`) and low-rank
// `MessageGates` CUDA kernels for SM121a (GB10) and Blackwell targets.
//
// Kernels provided:
//   1. `atlas_attn_res_read_bf16` / `atlas_attn_res_read_f32`:
//      Warp-reduced `UpcastMode::FullLayer` RMSNorm (FP32 variance accumulation)
//      + `scaled_query` dot product + numerically stable online softmax +
//      weighted residual combination across `S <= 16` source block pointers.
//   2. `atlas_attn_res_message_gate_bf16` / `atlas_attn_res_message_gate_f32`:
//      Fused low-rank `MessageGates` update combining projected hidden state and
//      sublayer message (`SharedAcrossGates` or `PerGate`) with
//      `forget_gain_weights` (`[2, hidden_dim, rank]`) to compute sigmoid gates
//      `f`, `g` and `h_next = f * h_prev + g * sublayer_out`.

#include <cuda_bf16.h>
#include <math_constants.h>

static constexpr unsigned int ATLAS_ATTN_RES_MAX_SOURCES = 16u;
static constexpr unsigned int ATLAS_ATTN_RES_Q_SMEM_BF16 = 4096u;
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
    float x0, x1, x2, x3, x4, x5, x6, x7;
    attn_res_unpack_bf16x2(xv.x, x0, x1);
    attn_res_unpack_bf16x2(xv.y, x2, x3);
    attn_res_unpack_bf16x2(xv.z, x4, x5);
    attn_res_unpack_bf16x2(xv.w, x6, x7);
    sum_sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
            + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
    raw_dot += x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3
             + x4 * q4 + x5 * q5 + x6 * q6 + x7 * q7;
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
            for (unsigned int i = 0u; i < blockDim.x; ++i) {
                sq += s_red_sq[s][i];
                dt += s_red_dot[s][i];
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
        || num_sources > ATLAS_ATTN_RES_MAX_SOURCES) {
        return;
    }

    __shared__ __align__(16) uint4 s_q_u128[ATLAS_ATTN_RES_Q_SMEM_BF16 / 8u];
    __shared__ const __nv_bfloat16* s_ptrs[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_weights[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_red_sq[ATLAS_ATTN_RES_MAX_SOURCES][33];
    __shared__ float s_red_dot[ATLAS_ATTN_RES_MAX_SOURCES][33];
    __shared__ int s_align_mode;

    const unsigned long long row_off =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(hidden_dim);
    __nv_bfloat16* out = output + row_off;
    __nv_bfloat16* s_q_bf16 = reinterpret_cast<__nv_bfloat16*>(s_q_u128);

    const bool q_aligned16 = ((reinterpret_cast<unsigned long long>(scaled_query) & 15ull) == 0ull);
    if (hidden_dim <= ATLAS_ATTN_RES_Q_SMEM_BF16) {
        if (q_aligned16 && ((hidden_dim & 7u) == 0u)) {
            const unsigned int q_vec8 = hidden_dim >> 3;
            const uint4* q128 = reinterpret_cast<const uint4*>(scaled_query);
            for (unsigned int i = tid; i < q_vec8; i += blockDim.x) {
                s_q_u128[i] = __ldg(q128 + i);
            }
        } else {
            for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
                s_q_bf16[d] = __ldg(scaled_query + d);
            }
        }
    }

    if (blockDim.x >= 32u) {
        if (tid < 32u) {
            unsigned long long addr_bits = 0ull;
            if (tid < num_sources) {
                const __nv_bfloat16* p = source_ptrs[tid] + row_off;
                s_ptrs[tid] = p;
                addr_bits = reinterpret_cast<unsigned long long>(p);
            }
            const int unaligned16 = __any_sync(0xFFFFFFFFu, (addr_bits & 15ull) != 0ull);
            const int unaligned4 = __any_sync(0xFFFFFFFFu, (addr_bits & 3ull) != 0ull);
            if (tid == 0u) {
                const unsigned long long qo_bits =
                    reinterpret_cast<unsigned long long>(scaled_query)
                    | reinterpret_cast<unsigned long long>(out);
                if (!unaligned16 && ((qo_bits & 15ull) == 0ull)) {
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
        s_align_mode = ((all_bits & 15ull) == 0ull) ? 2 : (((all_bits & 3ull) == 0ull) ? 1 : 0);
    }
    __syncthreads();

    const int align_mode = s_align_mode;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    unsigned int active_red_warps = (blockDim.x + 31u) >> 5;
    const __nv_bfloat16* q_src =
        (hidden_dim <= ATLAS_ATTN_RES_Q_SMEM_BF16) ? s_q_bf16 : scaled_query;

    if (align_mode == 2 && ((hidden_dim & 7u) == 0u) && ((hidden_dim >> 3) <= blockDim.x)
        && ((blockDim.x & 31u) == 0u)) {
        // Multi-group pipelined uint4 path: partition warps across sources when blockDim.x > vec8_dim.
        const unsigned int vec8_dim = hidden_dim >> 3;
        const unsigned int vec8_warps = (vec8_dim + 31u) >> 5;
        const unsigned int grp_threads = vec8_warps << 5;
        const unsigned int num_groups = blockDim.x / grp_threads;
        active_red_warps = vec8_warps;

        if (tid < num_groups * grp_threads) {
            const unsigned int grp_id = tid / grp_threads;
            const unsigned int grp_tid = tid - grp_id * grp_threads;
            const unsigned int grp_warp = grp_tid >> 5;

            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
            if (grp_tid < vec8_dim) {
                const uint4 qv = (hidden_dim <= ATLAS_ATTN_RES_Q_SMEM_BF16)
                    ? s_q_u128[grp_tid]
                    : __ldg(reinterpret_cast<const uint4*>(scaled_query) + grp_tid);
                attn_res_unpack_bf16x2(qv.x, q0, q1);
                attn_res_unpack_bf16x2(qv.y, q2, q3);
                attn_res_unpack_bf16x2(qv.z, q4, q5);
                attn_res_unpack_bf16x2(qv.w, q6, q7);
            }

            const unsigned int stride4 = num_groups << 2;
            unsigned int s = grp_id;
            for (; s + 3u * num_groups < num_sources; s += stride4) {
                uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
                uint4 xv2 = make_uint4(0u, 0u, 0u, 0u);
                uint4 xv3 = make_uint4(0u, 0u, 0u, 0u);
                if (grp_tid < vec8_dim) {
                    xv0 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s]) + grp_tid);
                    xv1 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s + num_groups]) + grp_tid);
                    xv2 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s + 2u * num_groups]) + grp_tid);
                    xv3 = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s + 3u * num_groups]) + grp_tid);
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
                    s_red_sq[s][grp_warp] = sq0;
                    s_red_dot[s][grp_warp] = dt0;
                    s_red_sq[s + num_groups][grp_warp] = sq1;
                    s_red_dot[s + num_groups][grp_warp] = dt1;
                    s_red_sq[s + 2u * num_groups][grp_warp] = sq2;
                    s_red_dot[s + 2u * num_groups][grp_warp] = dt2;
                    s_red_sq[s + 3u * num_groups][grp_warp] = sq3;
                    s_red_dot[s + 3u * num_groups][grp_warp] = dt3;
                }
            }
            for (; s < num_sources; s += num_groups) {
                float sum_sq = 0.0f;
                float raw_dot = 0.0f;
                if (grp_tid < vec8_dim) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s]) + grp_tid);
                    attn_res_accum_sq_dot_bf16x8(
                        xv, q0, q1, q2, q3, q4, q5, q6, q7, sum_sq, raw_dot);
                }
                sum_sq = attn_res_warp_reduce_sum(sum_sq);
                raw_dot = attn_res_warp_reduce_sum(raw_dot);
                if (lane_id == 0u) {
                    s_red_sq[s][grp_warp] = sum_sq;
                    s_red_dot[s][grp_warp] = raw_dot;
                }
            }
        }
    } else if (align_mode == 2) {
        const unsigned int vec8_dim = hidden_dim >> 3;
        const unsigned int vec8_elems = vec8_dim << 3;
        const uint4* q128 = reinterpret_cast<const uint4*>(q_src);

        for (unsigned int s = 0u; s < num_sources; ++s) {
            const uint4* x128 = reinterpret_cast<const uint4*>(s_ptrs[s]);
            float sum_sq = 0.0f;
            float raw_dot = 0.0f;
            for (unsigned int i = tid; i < vec8_dim; i += blockDim.x) {
                const uint4 qv = q128[i];
                const uint4 xv = __ldg(x128 + i);
                float q0, q1, q2, q3, q4, q5, q6, q7;
                attn_res_unpack_bf16x2(qv.x, q0, q1);
                attn_res_unpack_bf16x2(qv.y, q2, q3);
                attn_res_unpack_bf16x2(qv.z, q4, q5);
                attn_res_unpack_bf16x2(qv.w, q6, q7);
                attn_res_accum_sq_dot_bf16x8(
                    xv, q0, q1, q2, q3, q4, q5, q6, q7, sum_sq, raw_dot);
            }
            for (unsigned int d = vec8_elems + tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __bfloat162float(__ldg(s_ptrs[s] + d));
                const float qv = __bfloat162float(q_src[d]);
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
            if ((blockDim.x & 31u) == 0u) {
                sum_sq = attn_res_warp_reduce_sum(sum_sq);
                raw_dot = attn_res_warp_reduce_sum(raw_dot);
                if (lane_id == 0u) {
                    s_red_sq[s][warp_id] = sum_sq;
                    s_red_dot[s][warp_id] = raw_dot;
                }
            } else if (tid < 32u) {
                s_red_sq[s][tid] = sum_sq;
                s_red_dot[s][tid] = raw_dot;
            }
        }
    } else if (align_mode == 1) {
        const unsigned int half_dim = hidden_dim >> 1;
        const unsigned int half_elems = half_dim << 1;
        const unsigned int* q32 = reinterpret_cast<const unsigned int*>(q_src);

        for (unsigned int s = 0u; s < num_sources; ++s) {
            const unsigned int* x32 = reinterpret_cast<const unsigned int*>(s_ptrs[s]);
            float sum_sq = 0.0f;
            float raw_dot = 0.0f;
            for (unsigned int i = tid; i < half_dim; i += blockDim.x) {
                float x0, x1, q0, q1;
                attn_res_unpack_bf16x2(__ldg(x32 + i), x0, x1);
                attn_res_unpack_bf16x2(q32[i], q0, q1);
                sum_sq += x0 * x0 + x1 * x1;
                raw_dot += x0 * q0 + x1 * q1;
            }
            for (unsigned int d = half_elems + tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __bfloat162float(__ldg(s_ptrs[s] + d));
                const float qv = __bfloat162float(q_src[d]);
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
            if ((blockDim.x & 31u) == 0u) {
                sum_sq = attn_res_warp_reduce_sum(sum_sq);
                raw_dot = attn_res_warp_reduce_sum(raw_dot);
                if (lane_id == 0u) {
                    s_red_sq[s][warp_id] = sum_sq;
                    s_red_dot[s][warp_id] = raw_dot;
                }
            } else if (tid < 32u) {
                s_red_sq[s][tid] = sum_sq;
                s_red_dot[s][tid] = raw_dot;
            }
        }
    } else {
        for (unsigned int s = 0u; s < num_sources; ++s) {
            const __nv_bfloat16* x = s_ptrs[s];
            float sum_sq = 0.0f;
            float raw_dot = 0.0f;
            for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __bfloat162float(__ldg(x + d));
                const float qv = __bfloat162float(q_src[d]);
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
            if ((blockDim.x & 31u) == 0u) {
                sum_sq = attn_res_warp_reduce_sum(sum_sq);
                raw_dot = attn_res_warp_reduce_sum(raw_dot);
                if (lane_id == 0u) {
                    s_red_sq[s][warp_id] = sum_sq;
                    s_red_dot[s][warp_id] = raw_dot;
                }
            } else if (tid < 32u) {
                s_red_sq[s][tid] = sum_sq;
                s_red_dot[s][tid] = raw_dot;
            }
        }
    }

    attn_res_finalize_softmax_from_smem(
        s_red_sq, s_red_dot, s_weights, num_sources, active_red_warps, hidden_dim, eps);

    if (align_mode == 2) {
        const unsigned int vec8_dim = hidden_dim >> 3;
        const unsigned int vec8_elems = vec8_dim << 3;
        uint4* out128 = reinterpret_cast<uint4*>(out);

        for (unsigned int i = tid; i < vec8_dim; i += blockDim.x) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
            #pragma unroll 4
            for (unsigned int s = 0u; s < num_sources; ++s) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(s_ptrs[s]) + i);
                const float w = s_weights[s];
                float v0, v1, v2, v3, v4, v5, v6, v7;
                attn_res_unpack_bf16x2(xv.x, v0, v1);
                attn_res_unpack_bf16x2(xv.y, v2, v3);
                attn_res_unpack_bf16x2(xv.z, v4, v5);
                attn_res_unpack_bf16x2(xv.w, v6, v7);
                acc0 += w * v0;
                acc1 += w * v1;
                acc2 += w * v2;
                acc3 += w * v3;
                acc4 += w * v4;
                acc5 += w * v5;
                acc6 += w * v6;
                acc7 += w * v7;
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
    } else if (align_mode == 1) {
        const unsigned int half_dim = hidden_dim >> 1;
        const unsigned int half_elems = half_dim << 1;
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
        || num_sources > ATLAS_ATTN_RES_MAX_SOURCES) {
        return;
    }

    __shared__ const float* s_ptrs[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_weights[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_red_sq[ATLAS_ATTN_RES_MAX_SOURCES][33];
    __shared__ float s_red_dot[ATLAS_ATTN_RES_MAX_SOURCES][33];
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
            float sum_sq = 0.0f;
            float raw_dot = 0.0f;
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
            if ((blockDim.x & 31u) == 0u) {
                sum_sq = attn_res_warp_reduce_sum(sum_sq);
                raw_dot = attn_res_warp_reduce_sum(raw_dot);
                if (lane_id == 0u) {
                    s_red_sq[s][warp_id] = sum_sq;
                    s_red_dot[s][warp_id] = raw_dot;
                }
            } else if (tid < 32u) {
                s_red_sq[s][tid] = sum_sq;
                s_red_dot[s][tid] = raw_dot;
            }
        }
    } else {
        for (unsigned int s = 0u; s < num_sources; ++s) {
            const float* x = s_ptrs[s];
            float sum_sq = 0.0f;
            float raw_dot = 0.0f;
            for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __ldg(x + d);
                const float qv = __ldg(scaled_query + d);
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
            if ((blockDim.x & 31u) == 0u) {
                sum_sq = attn_res_warp_reduce_sum(sum_sq);
                raw_dot = attn_res_warp_reduce_sum(raw_dot);
                if (lane_id == 0u) {
                    s_red_sq[s][warp_id] = sum_sq;
                    s_red_dot[s][warp_id] = raw_dot;
                }
            } else if (tid < 32u) {
                s_red_sq[s][tid] = sum_sq;
                s_red_dot[s][tid] = raw_dot;
            }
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
// Combines low-rank state and message projections (`[rows, rank]`) with
// `forget_gain_weights` (`[2, hidden_dim, rank]`) to compute sigmoid forget
// gate `f` and gain gate `g`, updating `h_next = f * h_prev + g * sublayer_out`.
// For `SharedAcrossGates`, pass `gain_state_proj == forget_state_proj` and
// `gain_msg_proj == forget_msg_proj`.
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
    const unsigned int d = blockIdx.y * blockDim.x + tid;
    if (row >= rows || hidden_dim == 0u || rank == 0u) {
        return;
    }

    __shared__ float s_zf[ATLAS_MSG_GATE_TILE_K];
    __shared__ float s_zg[ATLAS_MSG_GATE_TILE_K];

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

    float f_logit = 0.0f;
    float g_logit = 0.0f;

    for (unsigned int k_base = 0u; k_base < rank; k_base += ATLAS_MSG_GATE_TILE_K) {
        unsigned int tile_len = rank - k_base;
        if (tile_len > ATLAS_MSG_GATE_TILE_K) {
            tile_len = ATLAS_MSG_GATE_TILE_K;
        }

        for (unsigned int i = tid; i < tile_len; i += blockDim.x) {
            const unsigned long long idx = row_rank_off + k_base + i;
            const float fs = __bfloat162float(forget_state_proj[idx]);
            const float fm =
                (forget_msg_proj != nullptr) ? __bfloat162float(forget_msg_proj[idx]) : 0.0f;
            const float zf = fs + fm;
            s_zf[i] = zf;
            if (same_gate_latents) {
                s_zg[i] = zf;
            } else {
                const float gs = __bfloat162float(gain_state_proj[idx]);
                const float gm =
                    (gain_msg_proj != nullptr) ? __bfloat162float(gain_msg_proj[idx]) : 0.0f;
                s_zg[i] = gs + gm;
            }
        }
        __syncthreads();

        if (d < hidden_dim) {
            const __nv_bfloat16* wf_tile = wf_row + k_base;
            const __nv_bfloat16* wg_tile = wg_row + k_base;
            unsigned int kk = 0u;
            if ((tile_len >= 2u)
                && ((reinterpret_cast<unsigned long long>(wf_tile) & 3ull) == 0ull)
                && ((reinterpret_cast<unsigned long long>(wg_tile) & 3ull) == 0ull)) {
                const unsigned int* wf32 = reinterpret_cast<const unsigned int*>(wf_tile);
                const unsigned int* wg32 = reinterpret_cast<const unsigned int*>(wg_tile);
                const unsigned int pairs = tile_len >> 1;
                for (unsigned int p = 0u; p < pairs; ++p) {
                    float wf0, wf1, wg0, wg1;
                    attn_res_unpack_bf16x2(wf32[p], wf0, wf1);
                    attn_res_unpack_bf16x2(wg32[p], wg0, wg1);
                    const unsigned int k0 = p << 1;
                    f_logit += s_zf[k0] * wf0 + s_zf[k0 + 1u] * wf1;
                    g_logit += s_zg[k0] * wg0 + s_zg[k0 + 1u] * wg1;
                }
                kk = pairs << 1;
            }
            for (; kk < tile_len; ++kk) {
                f_logit += s_zf[kk] * __bfloat162float(wf_tile[kk]);
                g_logit += s_zg[kk] * __bfloat162float(wg_tile[kk]);
            }
        }
        __syncthreads();
    }

    if (d < hidden_dim) {
        const float f = attn_res_sigmoid_f32(f_logit);
        const float g = attn_res_sigmoid_f32(g_logit);
        const unsigned long long elem_idx =
            static_cast<unsigned long long>(row) * static_cast<unsigned long long>(hidden_dim) + d;
        const float hp = __bfloat162float(h_prev[elem_idx]);
        const float so = __bfloat162float(sublayer_out[elem_idx]);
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
    const unsigned int d = blockIdx.y * blockDim.x + tid;
    if (row >= rows || hidden_dim == 0u || rank == 0u) {
        return;
    }

    __shared__ float s_zf[ATLAS_MSG_GATE_TILE_K];
    __shared__ float s_zg[ATLAS_MSG_GATE_TILE_K];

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

    float f_logit = 0.0f;
    float g_logit = 0.0f;

    for (unsigned int k_base = 0u; k_base < rank; k_base += ATLAS_MSG_GATE_TILE_K) {
        unsigned int tile_len = rank - k_base;
        if (tile_len > ATLAS_MSG_GATE_TILE_K) {
            tile_len = ATLAS_MSG_GATE_TILE_K;
        }

        for (unsigned int i = tid; i < tile_len; i += blockDim.x) {
            const unsigned long long idx = row_rank_off + k_base + i;
            const float fs = forget_state_proj[idx];
            const float fm = (forget_msg_proj != nullptr) ? forget_msg_proj[idx] : 0.0f;
            const float zf = fs + fm;
            s_zf[i] = zf;
            if (same_gate_latents) {
                s_zg[i] = zf;
            } else {
                const float gs = gain_state_proj[idx];
                const float gm = (gain_msg_proj != nullptr) ? gain_msg_proj[idx] : 0.0f;
                s_zg[i] = gs + gm;
            }
        }
        __syncthreads();

        if (d < hidden_dim) {
            const float* wf_tile = wf_row + k_base;
            const float* wg_tile = wg_row + k_base;
            for (unsigned int kk = 0u; kk < tile_len; ++kk) {
                f_logit += s_zf[kk] * wf_tile[kk];
                g_logit += s_zg[kk] * wg_tile[kk];
            }
        }
        __syncthreads();
    }

    if (d < hidden_dim) {
        const float f = attn_res_sigmoid_f32(f_logit);
        const float g = attn_res_sigmoid_f32(g_logit);
        const unsigned long long elem_idx =
            static_cast<unsigned long long>(row) * static_cast<unsigned long long>(hidden_dim) + d;
        h_next[elem_idx] = f * h_prev[elem_idx] + g * sublayer_out[elem_idx];
    }
}
