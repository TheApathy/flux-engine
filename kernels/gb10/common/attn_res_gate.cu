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

static constexpr unsigned int ATLAS_ATTN_RES_MAX_SOURCES = 16u;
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
    unsigned int lo = static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16(v0)));
    unsigned int hi = static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16(v1)));
    return lo | (hi << 16);
}

__device__ __forceinline__ float attn_res_warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float attn_res_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Depth-wise Attention Residual Read (BF16 I/O, FullLayer FP32 math).
//
// Grid:  (rows, 1, 1)
// Block: (block_x, 1, 1) where `block_x` is a multiple of 32 in [32, 1024].
extern "C" __global__ void atlas_attn_res_read_bf16(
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

    __shared__ const __nv_bfloat16* s_ptrs[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_alpha[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_weights[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_warp_sq[32];
    __shared__ float s_warp_dot[32];
    __shared__ int s_all_aligned;
    __shared__ float s_max_alpha;
    __shared__ float s_inv_denom;

    const unsigned long long row_off =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(hidden_dim);
    __nv_bfloat16* out = output + row_off;

    if (tid < num_sources) {
        s_ptrs[tid] = source_ptrs[tid] + row_off;
    }
    __syncthreads();

    if (tid == 0u) {
        int aligned = ((reinterpret_cast<unsigned long long>(scaled_query) & 3ull) == 0ull)
            && ((reinterpret_cast<unsigned long long>(out) & 3ull) == 0ull);
        for (unsigned int s = 0u; s < num_sources; ++s) {
            if ((reinterpret_cast<unsigned long long>(s_ptrs[s]) & 3ull) != 0ull) {
                aligned = 0;
            }
        }
        s_all_aligned = aligned;
    }
    __syncthreads();

    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int num_warps = (blockDim.x + 31u) >> 5;
    const unsigned int half_dim = hidden_dim >> 1;
    const bool use_vec2 = (s_all_aligned != 0);

    float online_max = 0.0f;
    float online_sum = 0.0f;

    for (unsigned int s = 0u; s < num_sources; ++s) {
        const __nv_bfloat16* x = s_ptrs[s];
        float sum_sq = 0.0f;
        float raw_dot = 0.0f;

        if (use_vec2) {
            const unsigned int* x32 = reinterpret_cast<const unsigned int*>(x);
            const unsigned int* q32 = reinterpret_cast<const unsigned int*>(scaled_query);
            for (unsigned int i = tid; i < half_dim; i += blockDim.x) {
                float x0, x1, q0, q1;
                attn_res_unpack_bf16x2(x32[i], x0, x1);
                attn_res_unpack_bf16x2(q32[i], q0, q1);
                sum_sq += x0 * x0 + x1 * x1;
                raw_dot += x0 * q0 + x1 * q1;
            }
            if ((hidden_dim & 1u) != 0u && tid == 0u) {
                const float xv = __bfloat162float(x[hidden_dim - 1u]);
                const float qv = __bfloat162float(scaled_query[hidden_dim - 1u]);
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
        } else {
            for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
                const float xv = __bfloat162float(x[d]);
                const float qv = __bfloat162float(scaled_query[d]);
                sum_sq += xv * xv;
                raw_dot += xv * qv;
            }
        }

        if (blockDim.x >= 32u) {
            sum_sq = attn_res_warp_reduce_sum(sum_sq);
            raw_dot = attn_res_warp_reduce_sum(raw_dot);
            if (num_warps > 1u) {
                if (lane_id == 0u) {
                    s_warp_sq[warp_id] = sum_sq;
                    s_warp_dot[warp_id] = raw_dot;
                }
                __syncthreads();
                if (warp_id == 0u) {
                    float w_sq = (lane_id < num_warps) ? s_warp_sq[lane_id] : 0.0f;
                    float w_dot = (lane_id < num_warps) ? s_warp_dot[lane_id] : 0.0f;
                    w_sq = attn_res_warp_reduce_sum(w_sq);
                    w_dot = attn_res_warp_reduce_sum(w_dot);
                    if (lane_id == 0u) {
                        const float inv_rms = rsqrtf(w_sq / static_cast<float>(hidden_dim) + eps);
                        const float alpha = w_dot * inv_rms;
                        s_alpha[s] = alpha;
                        if (s == 0u) {
                            online_max = alpha;
                            online_sum = 1.0f;
                        } else {
                            const float next_max = fmaxf(online_max, alpha);
                            online_sum = online_sum * expf(online_max - next_max)
                                + expf(alpha - next_max);
                            online_max = next_max;
                        }
                    }
                }
            } else if (tid == 0u) {
                const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_dim) + eps);
                const float alpha = raw_dot * inv_rms;
                s_alpha[s] = alpha;
                if (s == 0u) {
                    online_max = alpha;
                    online_sum = 1.0f;
                } else {
                    const float next_max = fmaxf(online_max, alpha);
                    online_sum = online_sum * expf(online_max - next_max)
                        + expf(alpha - next_max);
                    online_max = next_max;
                }
            }
        } else {
            s_warp_sq[tid] = sum_sq;
            s_warp_dot[tid] = raw_dot;
            __syncthreads();
            if (tid == 0u) {
                float total_sq = 0.0f;
                float total_dot = 0.0f;
                for (unsigned int i = 0u; i < blockDim.x; ++i) {
                    total_sq += s_warp_sq[i];
                    total_dot += s_warp_dot[i];
                }
                const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
                const float alpha = total_dot * inv_rms;
                s_alpha[s] = alpha;
                if (s == 0u) {
                    online_max = alpha;
                    online_sum = 1.0f;
                } else {
                    const float next_max = fmaxf(online_max, alpha);
                    online_sum = online_sum * expf(online_max - next_max)
                        + expf(alpha - next_max);
                    online_max = next_max;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        s_max_alpha = online_max;
        s_inv_denom = 1.0f / online_sum;
    }
    __syncthreads();

    if (tid < num_sources) {
        s_weights[tid] = expf(s_alpha[tid] - s_max_alpha) * s_inv_denom;
    }
    __syncthreads();

    if (use_vec2) {
        unsigned int* out32 = reinterpret_cast<unsigned int*>(out);
        for (unsigned int i = tid; i < half_dim; i += blockDim.x) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (unsigned int s = 0u; s < num_sources; ++s) {
                const unsigned int* x32 = reinterpret_cast<const unsigned int*>(s_ptrs[s]);
                float v0, v1;
                attn_res_unpack_bf16x2(x32[i], v0, v1);
                const float w = s_weights[s];
                acc0 += w * v0;
                acc1 += w * v1;
            }
            out32[i] = attn_res_pack_bf16x2(acc0, acc1);
        }
        if ((hidden_dim & 1u) != 0u && tid == 0u) {
            float acc = 0.0f;
            for (unsigned int s = 0u; s < num_sources; ++s) {
                acc += s_weights[s] * __bfloat162float(s_ptrs[s][hidden_dim - 1u]);
            }
            out[hidden_dim - 1u] = __float2bfloat16(acc);
        }
    } else {
        for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (unsigned int s = 0u; s < num_sources; ++s) {
                acc += s_weights[s] * __bfloat162float(s_ptrs[s][d]);
            }
            out[d] = __float2bfloat16(acc);
        }
    }
}

// Depth-wise Attention Residual Read (FP32 I/O twin).
//
// Grid:  (rows, 1, 1)
// Block: (block_x, 1, 1) where `block_x` is a multiple of 32 in [32, 1024].
extern "C" __global__ void atlas_attn_res_read_f32(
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
    __shared__ float s_alpha[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_weights[ATLAS_ATTN_RES_MAX_SOURCES];
    __shared__ float s_warp_sq[32];
    __shared__ float s_warp_dot[32];
    __shared__ float s_max_alpha;
    __shared__ float s_inv_denom;

    const unsigned long long row_off =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(hidden_dim);
    float* out = output + row_off;

    if (tid < num_sources) {
        s_ptrs[tid] = source_ptrs[tid] + row_off;
    }
    __syncthreads();

    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int num_warps = (blockDim.x + 31u) >> 5;

    float online_max = 0.0f;
    float online_sum = 0.0f;

    for (unsigned int s = 0u; s < num_sources; ++s) {
        const float* x = s_ptrs[s];
        float sum_sq = 0.0f;
        float raw_dot = 0.0f;
        for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
            const float xv = x[d];
            const float qv = scaled_query[d];
            sum_sq += xv * xv;
            raw_dot += xv * qv;
        }

        if (blockDim.x >= 32u) {
            sum_sq = attn_res_warp_reduce_sum(sum_sq);
            raw_dot = attn_res_warp_reduce_sum(raw_dot);
            if (num_warps > 1u) {
                if (lane_id == 0u) {
                    s_warp_sq[warp_id] = sum_sq;
                    s_warp_dot[warp_id] = raw_dot;
                }
                __syncthreads();
                if (warp_id == 0u) {
                    float w_sq = (lane_id < num_warps) ? s_warp_sq[lane_id] : 0.0f;
                    float w_dot = (lane_id < num_warps) ? s_warp_dot[lane_id] : 0.0f;
                    w_sq = attn_res_warp_reduce_sum(w_sq);
                    w_dot = attn_res_warp_reduce_sum(w_dot);
                    if (lane_id == 0u) {
                        const float inv_rms = rsqrtf(w_sq / static_cast<float>(hidden_dim) + eps);
                        const float alpha = w_dot * inv_rms;
                        s_alpha[s] = alpha;
                        if (s == 0u) {
                            online_max = alpha;
                            online_sum = 1.0f;
                        } else {
                            const float next_max = fmaxf(online_max, alpha);
                            online_sum = online_sum * expf(online_max - next_max)
                                + expf(alpha - next_max);
                            online_max = next_max;
                        }
                    }
                }
            } else if (tid == 0u) {
                const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_dim) + eps);
                const float alpha = raw_dot * inv_rms;
                s_alpha[s] = alpha;
                if (s == 0u) {
                    online_max = alpha;
                    online_sum = 1.0f;
                } else {
                    const float next_max = fmaxf(online_max, alpha);
                    online_sum = online_sum * expf(online_max - next_max)
                        + expf(alpha - next_max);
                    online_max = next_max;
                }
            }
        } else {
            s_warp_sq[tid] = sum_sq;
            s_warp_dot[tid] = raw_dot;
            __syncthreads();
            if (tid == 0u) {
                float total_sq = 0.0f;
                float total_dot = 0.0f;
                for (unsigned int i = 0u; i < blockDim.x; ++i) {
                    total_sq += s_warp_sq[i];
                    total_dot += s_warp_dot[i];
                }
                const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
                const float alpha = total_dot * inv_rms;
                s_alpha[s] = alpha;
                if (s == 0u) {
                    online_max = alpha;
                    online_sum = 1.0f;
                } else {
                    const float next_max = fmaxf(online_max, alpha);
                    online_sum = online_sum * expf(online_max - next_max)
                        + expf(alpha - next_max);
                    online_max = next_max;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        s_max_alpha = online_max;
        s_inv_denom = 1.0f / online_sum;
    }
    __syncthreads();

    if (tid < num_sources) {
        s_weights[tid] = expf(s_alpha[tid] - s_max_alpha) * s_inv_denom;
    }
    __syncthreads();

    for (unsigned int d = tid; d < hidden_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int s = 0u; s < num_sources; ++s) {
            acc += s_weights[s] * s_ptrs[s][d];
        }
        out[d] = acc;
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
