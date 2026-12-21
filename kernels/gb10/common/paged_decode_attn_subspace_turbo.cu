// SPDX-License-Identifier: AGPL-3.0-only
//
// Paged Decode Attention with Randomized-SVD Subspace Protection (Theorem #17):
// Reconstructs k_hat_s = U_k c_s + Q(k_perp_s) and v_hat_s = U_v c_s^V + Q(v_perp_s)
// inline inside the online softmax loop.
//
// Supported `kv_mode` values:
//   -  2: Turbo2 (2-bit K & V in WHT domain)
//   -  3: Turbo3 (3-bit K & V in WHT domain)
//   -  4: Turbo4 (4-bit K & V in WHT domain)
//   - 12: Bf16K + Turbo2V (BF16 K original domain, 2-bit V in WHT domain)
//   - 13: Bf16K + Turbo3V (BF16 K original domain, 3-bit V in WHT domain)
//   - 14: Bf16K + Turbo4V (BF16 K original domain, 4-bit V in WHT domain)
//   - 22: Fp8K  + Turbo2V (FP8 K original domain with k_scale, 2-bit V in WHT domain)
//   - 23: Fp8K  + Turbo3V (FP8 K original domain with k_scale, 3-bit V in WHT domain)
//   - 24: Fp8K  + Turbo4V (FP8 K original domain with k_scale, 4-bit V in WHT domain)
//
// Self-contained sm_121a kernels with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifdef TQ_PLUS_SIGNS
#include "tq_plus_signs.cuh"
#endif

#ifndef TQ_PLUS_SPARSE_V_THRESHOLD
#define TQ_PLUS_SPARSE_V_THRESHOLD 1e-3f
#endif

namespace subspace_attn_detail {

static constexpr unsigned int NUM_WARPS = 8u;
static constexpr unsigned int GROUP_SZ = 16u;

__device__ __forceinline__ float fp8_to_f32(__nv_fp8_storage_t b) {
    return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
}

__device__ __forceinline__ float lut_turbo4(unsigned int idx) {
    const unsigned int sym = (idx < 8u) ? idx : (15u - idx);
    const float mag = (sym < 4u)
        ? ((sym == 0u) ? 2.7326f : (sym == 1u) ? 2.0690f : (sym == 2u) ? 1.6180f : 1.2562f)
        : ((sym == 4u) ? 0.9423f : (sym == 5u) ? 0.6568f : (sym == 6u) ? 0.3880f : 0.1284f);
    return __half2float(__float2half((idx < 8u) ? -mag : mag));
}

__device__ __forceinline__ float lut_turbo3(unsigned int idx) {
    const unsigned int sym = (idx < 4u) ? idx : (7u - idx);
    const float mag = (sym == 0u) ? 2.1520f : (sym == 1u) ? 1.3440f : (sym == 2u) ? 0.7560f : 0.2451f;
    return __half2float(__float2half((idx < 4u) ? -mag : mag));
}

__device__ __forceinline__ float lut_turbo2(unsigned int idx) {
    const float raw = (idx == 0u) ? -1.5104f : (idx == 1u) ? -0.4528f : (idx == 2u) ? 0.4528f : 1.5104f;
    return __half2float(__float2half(raw));
}

template <int VEC>
__device__ __forceinline__ void wht_warp(float vals[VEC], unsigned int lane) {
    // Intra-thread butterfly stages
    #pragma unroll
    for (int stride = 1; stride < VEC; stride <<= 1) {
        #pragma unroll
        for (int i = 0; i < VEC; i += (stride << 1)) {
            #pragma unroll
            for (int j = 0; j < stride; ++j) {
                const float a = vals[i + j];
                const float b = vals[i + j + stride];
                vals[i + j] = a + b;
                vals[i + j + stride] = a - b;
            }
        }
    }
    // Inter-thread butterfly stages
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, vals[i], mask);
            vals[i] = (lane & static_cast<unsigned int>(mask)) ? (o - vals[i]) : (vals[i] + o);
        }
    }
    const float norm = (VEC == 4) ? 0.08838834764831844f : 0.0625f; // 1/sqrt(128) or 1/sqrt(256)
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
        vals[i] *= norm;
    }
}

#ifdef TQ_PLUS_SIGNS
template <int VEC>
__device__ __forceinline__ void tq_apply_pre(float vals[VEC], unsigned int lane);

template <int VEC>
__device__ __forceinline__ void tq_apply_post(float vals[VEC], unsigned int lane);

template <>
__device__ __forceinline__ void tq_apply_pre<4>(float vals[4], unsigned int lane) {
    tq_plus::apply_signs_128_pre(vals, lane);
}

template <>
__device__ __forceinline__ void tq_apply_pre<8>(float vals[8], unsigned int lane) {
    tq_plus::apply_signs_256_pre(vals, lane);
}

template <>
__device__ __forceinline__ void tq_apply_post<4>(float vals[4], unsigned int lane) {
    tq_plus::apply_signs_128_post(vals, lane);
}

template <>
__device__ __forceinline__ void tq_apply_post<8>(float vals[8], unsigned int lane) {
    tq_plus::apply_signs_256_post(vals, lane);
}
#endif

template <int VEC>
__device__ __forceinline__ void wht_fwd_warp(float vals[VEC], unsigned int lane) {
#ifdef TQ_PLUS_SIGNS
    tq_apply_pre<VEC>(vals, lane);
#endif
    wht_warp<VEC>(vals, lane);
#ifdef TQ_PLUS_SIGNS
    tq_apply_post<VEC>(vals, lane);
#endif
}

template <int VEC>
__device__ __forceinline__ void wht_inv_warp(float vals[VEC], unsigned int lane) {
#ifdef TQ_PLUS_SIGNS
    tq_apply_post<VEC>(vals, lane);
#endif
    wht_warp<VEC>(vals, lane);
#ifdef TQ_PLUS_SIGNS
    tq_apply_pre<VEC>(vals, lane);
#endif
}

template <int VEC>
__device__ __forceinline__ float dot_k_dispatch(
    unsigned int k_mode,
    const unsigned char* k_block,
    unsigned long long k_data_sec,
    unsigned int pos_in_blk,
    unsigned int kv_head,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int lane_id,
    float k_scale,
    const float* lut,
    const float* q_reg
) {
    if (k_mode == 0u) {
        // BF16 K
        const unsigned long long tok_off = (static_cast<unsigned long long>(pos_in_blk) * num_kv_heads + kv_head) * head_dim;
        const unsigned int* k32 = reinterpret_cast<const unsigned int*>(k_block + tok_off * 2u) + lane_id * (VEC >> 1);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < (VEC >> 1); ++i) {
            const unsigned int pk = k32[i];
            const float k0 = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(pk & 0xFFFFu)));
            const float k1 = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(pk >> 16)));
            dot = fmaf(q_reg[2 * i], k0, dot);
            dot = fmaf(q_reg[2 * i + 1], k1, dot);
        }
        return dot;
    } else if (k_mode == 1u) {
        // FP8 K (q_reg already scaled by inv_sqrt_d; multiply by k_scale)
        const unsigned long long tok_off = (static_cast<unsigned long long>(pos_in_blk) * num_kv_heads + kv_head) * head_dim;
        const unsigned char* kp = k_block + tok_off + lane_id * VEC;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            dot = fmaf(q_reg[i], fp8_to_f32(static_cast<__nv_fp8_storage_t>(kp[i])), dot);
        }
        return dot * k_scale;
    } else if (k_mode == 4u) {
        // Turbo4 K
        const unsigned int hd_bytes = head_dim >> 1;
        const unsigned int hs_bytes = head_dim / GROUP_SZ;
        const unsigned char* kd = k_block + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hd_bytes +
                                  kv_head * hd_bytes + lane_id * (VEC >> 1);
        const unsigned char* ks = k_block + k_data_sec + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hs_bytes +
                                  kv_head * hs_bytes + (lane_id * VEC / GROUP_SZ);
        const float gs = fp8_to_f32(static_cast<__nv_fp8_storage_t>(*ks));
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < (VEC >> 1); ++i) {
            const unsigned char b = kd[i];
            dot = fmaf(q_reg[2 * i], lut[b & 0xFu], dot);
            dot = fmaf(q_reg[2 * i + 1], lut[b >> 4], dot);
        }
        return dot * gs;
    } else if (k_mode == 3u) {
        // Turbo3 K
        const unsigned int hd_bytes = (head_dim * 3u) >> 3;
        const unsigned int hs_bytes = head_dim / GROUP_SZ;
        const unsigned int data_off = (VEC == 8) ? (lane_id * 3u) : ((lane_id >> 1) * 3u);
        const unsigned char* kd = k_block + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hd_bytes +
                                  kv_head * hd_bytes + data_off;
        const unsigned char* ks = k_block + k_data_sec + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hs_bytes +
                                  kv_head * hs_bytes + (lane_id * VEC / GROUP_SZ);
        const float gs = fp8_to_f32(static_cast<__nv_fp8_storage_t>(*ks));
        const unsigned char b0 = kd[0], b1 = kd[1], b2 = kd[2];
        float dot = 0.0f;
        if constexpr (VEC == 8) {
            dot = q_reg[0] * lut[b0 & 7u];
            dot = fmaf(q_reg[1], lut[(b0 >> 3) & 7u], dot);
            dot = fmaf(q_reg[2], lut[((b0 >> 6) | (b1 << 2)) & 7u], dot);
            dot = fmaf(q_reg[3], lut[(b1 >> 1) & 7u], dot);
            dot = fmaf(q_reg[4], lut[(b1 >> 4) & 7u], dot);
            dot = fmaf(q_reg[5], lut[((b1 >> 7) | (b2 << 1)) & 7u], dot);
            dot = fmaf(q_reg[6], lut[(b2 >> 2) & 7u], dot);
            dot = fmaf(q_reg[7], lut[(b2 >> 5) & 7u], dot);
        } else {
            if ((lane_id & 1u) == 0u) {
                dot = q_reg[0] * lut[b0 & 7u];
                dot = fmaf(q_reg[1], lut[(b0 >> 3) & 7u], dot);
                dot = fmaf(q_reg[2], lut[((b0 >> 6) | (b1 << 2)) & 7u], dot);
                dot = fmaf(q_reg[3], lut[(b1 >> 1) & 7u], dot);
            } else {
                dot = q_reg[0] * lut[(b1 >> 4) & 7u];
                dot = fmaf(q_reg[1], lut[((b1 >> 7) | (b2 << 1)) & 7u], dot);
                dot = fmaf(q_reg[2], lut[(b2 >> 2) & 7u], dot);
                dot = fmaf(q_reg[3], lut[(b2 >> 5) & 7u], dot);
            }
        }
        return dot * gs;
    } else {
        // Turbo2 K
        const unsigned int hd_bytes = head_dim >> 2;
        const unsigned int hs_bytes = head_dim / GROUP_SZ;
        const unsigned char* kd = k_block + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hd_bytes +
                                  kv_head * hd_bytes + lane_id * (VEC >> 2);
        const unsigned char* ks = k_block + k_data_sec + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hs_bytes +
                                  kv_head * hs_bytes + (lane_id * VEC / GROUP_SZ);
        const float gs = fp8_to_f32(static_cast<__nv_fp8_storage_t>(*ks));
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < (VEC >> 2); ++i) {
            const unsigned char b = kd[i];
            dot = fmaf(q_reg[4 * i], lut[b & 3u], dot);
            dot = fmaf(q_reg[4 * i + 1], lut[(b >> 2) & 3u], dot);
            dot = fmaf(q_reg[4 * i + 2], lut[(b >> 4) & 3u], dot);
            dot = fmaf(q_reg[4 * i + 3], lut[(b >> 6) & 3u], dot);
        }
        return dot * gs;
    }
}

template <int VEC>
__device__ __forceinline__ void accum_v_dispatch(
    unsigned int v_mode,
    const unsigned char* v_block,
    unsigned long long v_data_sec,
    unsigned int pos_in_blk,
    unsigned int kv_head,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int lane_id,
    const float* lut,
    float p_tok,
    float o_reg[VEC]
) {
    if (v_mode == 4u) {
        const unsigned int hd_bytes = head_dim >> 1;
        const unsigned int hs_bytes = head_dim / GROUP_SZ;
        const unsigned char* vd = v_block + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hd_bytes +
                                  kv_head * hd_bytes + lane_id * (VEC >> 1);
        const unsigned char* vs = v_block + v_data_sec + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hs_bytes +
                                  kv_head * hs_bytes + (lane_id * VEC / GROUP_SZ);
        const float w_grp = p_tok * fp8_to_f32(static_cast<__nv_fp8_storage_t>(*vs));
        #pragma unroll
        for (int i = 0; i < (VEC >> 1); ++i) {
            const unsigned char b = vd[i];
            o_reg[2 * i]     = fmaf(w_grp, lut[b & 0xFu], o_reg[2 * i]);
            o_reg[2 * i + 1] = fmaf(w_grp, lut[b >> 4],   o_reg[2 * i + 1]);
        }
    } else if (v_mode == 3u) {
        const unsigned int hd_bytes = (head_dim * 3u) >> 3;
        const unsigned int hs_bytes = head_dim / GROUP_SZ;
        const unsigned int data_off = (VEC == 8) ? (lane_id * 3u) : ((lane_id >> 1) * 3u);
        const unsigned char* vd = v_block + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hd_bytes +
                                  kv_head * hd_bytes + data_off;
        const unsigned char* vs = v_block + v_data_sec + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hs_bytes +
                                  kv_head * hs_bytes + (lane_id * VEC / GROUP_SZ);
        const float w_grp = p_tok * fp8_to_f32(static_cast<__nv_fp8_storage_t>(*vs));
        const unsigned char b0 = vd[0], b1 = vd[1], b2 = vd[2];
        if constexpr (VEC == 8) {
            o_reg[0] = fmaf(w_grp, lut[b0 & 7u], o_reg[0]);
            o_reg[1] = fmaf(w_grp, lut[(b0 >> 3) & 7u], o_reg[1]);
            o_reg[2] = fmaf(w_grp, lut[((b0 >> 6) | (b1 << 2)) & 7u], o_reg[2]);
            o_reg[3] = fmaf(w_grp, lut[(b1 >> 1) & 7u], o_reg[3]);
            o_reg[4] = fmaf(w_grp, lut[(b1 >> 4) & 7u], o_reg[4]);
            o_reg[5] = fmaf(w_grp, lut[((b1 >> 7) | (b2 << 1)) & 7u], o_reg[5]);
            o_reg[6] = fmaf(w_grp, lut[(b2 >> 2) & 7u], o_reg[6]);
            o_reg[7] = fmaf(w_grp, lut[(b2 >> 5) & 7u], o_reg[7]);
        } else {
            if ((lane_id & 1u) == 0u) {
                o_reg[0] = fmaf(w_grp, lut[b0 & 7u], o_reg[0]);
                o_reg[1] = fmaf(w_grp, lut[(b0 >> 3) & 7u], o_reg[1]);
                o_reg[2] = fmaf(w_grp, lut[((b0 >> 6) | (b1 << 2)) & 7u], o_reg[2]);
                o_reg[3] = fmaf(w_grp, lut[(b1 >> 1) & 7u], o_reg[3]);
            } else {
                o_reg[0] = fmaf(w_grp, lut[(b1 >> 4) & 7u], o_reg[0]);
                o_reg[1] = fmaf(w_grp, lut[((b1 >> 7) | (b2 << 1)) & 7u], o_reg[1]);
                o_reg[2] = fmaf(w_grp, lut[(b2 >> 2) & 7u], o_reg[2]);
                o_reg[3] = fmaf(w_grp, lut[(b2 >> 5) & 7u], o_reg[3]);
            }
        }
    } else {
        const unsigned int hd_bytes = head_dim >> 2;
        const unsigned int hs_bytes = head_dim / GROUP_SZ;
        const unsigned char* vd = v_block + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hd_bytes +
                                  kv_head * hd_bytes + lane_id * (VEC >> 2);
        const unsigned char* vs = v_block + v_data_sec + static_cast<unsigned long long>(pos_in_blk) * num_kv_heads * hs_bytes +
                                  kv_head * hs_bytes + (lane_id * VEC / GROUP_SZ);
        const float w_grp = p_tok * fp8_to_f32(static_cast<__nv_fp8_storage_t>(*vs));
        #pragma unroll
        for (int i = 0; i < (VEC >> 2); ++i) {
            const unsigned char b = vd[i];
            o_reg[4 * i]     = fmaf(w_grp, lut[b & 3u], o_reg[4 * i]);
            o_reg[4 * i + 1] = fmaf(w_grp, lut[(b >> 2) & 3u], o_reg[4 * i + 1]);
            o_reg[4 * i + 2] = fmaf(w_grp, lut[(b >> 4) & 3u], o_reg[4 * i + 2]);
            o_reg[4 * i + 3] = fmaf(w_grp, lut[(b >> 6) & 3u], o_reg[4 * i + 3]);
        }
    }
}

template <int HEAD_DIM_T>
__device__ __forceinline__ void paged_decode_subspace_turbo_impl(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ K_cache,
    const unsigned char* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ subspace_k_pool,
    const __nv_bfloat16* __restrict__ subspace_v_pool,
    const __nv_bfloat16* __restrict__ subspace_u_k,
    const __nv_bfloat16* __restrict__ subspace_u_v,
    __nv_bfloat16* __restrict__ O,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    unsigned int max_blocks_per_seq,
    unsigned int num_q_heads,
    unsigned int num_kv_heads,
    unsigned int subspace_rank,
    unsigned int block_size,
    float inv_sqrt_d,
    float k_scale,
    unsigned int q_stride,
    unsigned long long k_block_stride_bytes,
    unsigned long long k_data_section_bytes,
    unsigned long long v_block_stride_bytes,
    unsigned long long v_data_section_bytes,
    unsigned int kv_mode,
    unsigned int sliding_window,
    unsigned int q_is_wht
) {
    constexpr int VEC = HEAD_DIM_T / 32;
    const unsigned int q_head = blockIdx.x;
    const unsigned int seq_idx = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;

    if (q_head >= num_q_heads || subspace_rank == 0u || subspace_rank > 16u) return;
    const unsigned int seq_len = static_cast<unsigned int>(seq_lens[seq_idx]);
    if (seq_len == 0u) return;

    const unsigned int v_mode = kv_mode % 10u; // 2, 3, or 4
    const unsigned int k_mode = (kv_mode >= 20u) ? 1u : ((kv_mode >= 10u) ? 0u : v_mode); // 0=BF16, 1=FP8, 2/3/4=Turbo

    __shared__ float smem_lut[16];
    __shared__ __nv_bfloat16 smem_u[HEAD_DIM_T * 16];
    __shared__ float smem_qsub[16];
    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_l[NUM_WARPS];
    __shared__ float smem_o[NUM_WARPS][HEAD_DIM_T];
    __shared__ float smem_osub[NUM_WARPS][16];

    if (tid < 16u) {
        smem_lut[tid] = (v_mode == 4u) ? lut_turbo4(tid)
                      : (v_mode == 3u) ? ((tid < 8u) ? lut_turbo3(tid) : 0.0f)
                                       : ((tid < 4u) ? lut_turbo2(tid) : 0.0f);
    }

    const unsigned int gqa_ratio = num_q_heads / num_kv_heads;
    const unsigned int kv_head = q_head / gqa_ratio;

    // Load U_k [HEAD_DIM_T, subspace_rank] into smem_u
    const unsigned int u_elems = HEAD_DIM_T * subspace_rank;
    const __nv_bfloat16* uk_src = subspace_u_k + static_cast<unsigned long long>(kv_head) * u_elems;
    for (unsigned int i = tid; i < u_elems; i += 256u) {
        smem_u[i] = uk_src[i];
    }

    // Load Q slice
    const unsigned int vec_off = lane_id * VEC;
    const unsigned int* q32 = reinterpret_cast<const unsigned int*>(
        Q + static_cast<unsigned long long>(seq_idx) * q_stride +
        static_cast<unsigned long long>(q_head) * HEAD_DIM_T + vec_off
    );
    float q_raw[VEC];
    #pragma unroll
    for (int i = 0; i < (VEC >> 1); ++i) {
        const unsigned int pk = q32[i];
        q_raw[2 * i]     = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(pk & 0xFFFFu))) * inv_sqrt_d;
        q_raw[2 * i + 1] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(pk >> 16))) * inv_sqrt_d;
    }

    float q_orig[VEC];
    float q_perp[VEC];
    if (q_is_wht != 0u) {
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            q_perp[i] = q_raw[i];
            q_orig[i] = q_raw[i];
        }
        wht_inv_warp<VEC>(q_orig, lane_id); // Inverse WHT (S1^T H S2^T under TQ_PLUS_SIGNS) -> recovers original Q
        if (k_mode <= 1u) {
            #pragma unroll
            for (int i = 0; i < VEC; ++i) q_perp[i] = q_orig[i];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            q_orig[i] = q_raw[i];
            q_perp[i] = q_raw[i];
        }
        if (k_mode >= 2u) {
            wht_fwd_warp<VEC>(q_perp, lane_id);
        }
    }
    __syncthreads();

    // Warp 0 computes q_sub[0..r-1] = U_k^T q_orig once
    if (warp_id == 0u) {
        for (unsigned int j = 0u; j < subspace_rank; ++j) {
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                acc = fmaf(__bfloat162float(smem_u[(vec_off + i) * subspace_rank + j]), q_orig[i], acc);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, off);
            }
            if (lane_id == 0u) smem_qsub[j] = acc;
        }
    }
    __syncthreads();

    const unsigned int window_start =
        (sliding_window > 0u && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;
    const unsigned int attended = seq_len - window_start;
    const unsigned int chunk_size = (attended + NUM_WARPS - 1u) / NUM_WARPS;
    unsigned int my_start = window_start + warp_id * chunk_size;
    unsigned int my_end = my_start + chunk_size;
    if (my_end > seq_len) my_end = seq_len;
    if (my_start > seq_len) my_start = seq_len;

    const int* my_bt = block_tables + static_cast<unsigned long long>(seq_idx) * max_blocks_per_seq;
    const unsigned long long sub_block_stride = static_cast<unsigned long long>(block_size) * num_kv_heads * subspace_rank;

    float m = -1e30f;
    float l = 0.0f;
    float o_reg[VEC];
    #pragma unroll
    for (int i = 0; i < VEC; ++i) o_reg[i] = 0.0f;
    float my_osub = 0.0f;

    for (unsigned int pos = my_start; pos < my_end; ++pos) {
        const unsigned int logical_blk = pos / block_size;
        const unsigned int blk_off = pos % block_size;
        const unsigned int phys_blk = static_cast<unsigned int>(my_bt[logical_blk]);

        const unsigned char* k_blk = K_cache + static_cast<unsigned long long>(phys_blk) * k_block_stride_bytes;
        const unsigned char* v_blk = V_cache + static_cast<unsigned long long>(phys_blk) * v_block_stride_bytes;
        const unsigned long long sub_off =
            static_cast<unsigned long long>(phys_blk) * sub_block_stride +
            (static_cast<unsigned long long>(blk_off) * num_kv_heads + kv_head) * subspace_rank;
        const __nv_bfloat16* sub_k = subspace_k_pool + sub_off;
        const __nv_bfloat16* sub_v = subspace_v_pool + sub_off;

        float dot = dot_k_dispatch<VEC>(
            k_mode, k_blk, k_data_section_bytes, blk_off, kv_head, num_kv_heads, HEAD_DIM_T,
            lane_id, k_scale, smem_lut, q_perp
        );
        if (lane_id < subspace_rank) {
            dot = fmaf(smem_qsub[lane_id], __bfloat162float(sub_k[lane_id]), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        float p_tok;
        if (dot > m) {
            const float exp_old = __expf(m - dot);
            l = fmaf(l, exp_old, 1.0f);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) o_reg[i] *= exp_old;
            my_osub *= exp_old;
            m = dot;
            p_tok = 1.0f;
        } else {
            p_tok = __expf(dot - m);
            l += p_tok;
        }

        if (lane_id < subspace_rank) {
            my_osub = fmaf(p_tok, __bfloat162float(sub_v[lane_id]), my_osub);
        }
        if (p_tok > TQ_PLUS_SPARSE_V_THRESHOLD) {
            accum_v_dispatch<VEC>(
                v_mode, v_blk, v_data_section_bytes, blk_off, kv_head, num_kv_heads, HEAD_DIM_T,
                lane_id, smem_lut, p_tok, o_reg
            );
        }
    }

    if (lane_id == 0u) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
    if (lane_id < subspace_rank) {
        smem_osub[warp_id][lane_id] = my_osub;
    }
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
        smem_o[warp_id][vec_off + i] = o_reg[i];
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int stride = NUM_WARPS >> 1; stride > 0u; stride >>= 1) {
        if (warp_id < stride) {
            const unsigned int other = warp_id + stride;
            const float lw = smem_l[other];
            if (lw > 0.0f) {
                const float mw = smem_m[other];
                const float my_m = smem_m[warp_id];
                const float my_l = smem_l[warp_id];
                const float m_new = fmaxf(my_m, mw);
                const float scale_me = __expf(my_m - m_new);
                const float scale_w = __expf(mw - m_new);
                const float new_l = my_l * scale_me + lw * scale_w;
                __syncwarp();
                if (lane_id == 0u) {
                    smem_l[warp_id] = new_l;
                    smem_m[warp_id] = m_new;
                }
                if (lane_id < subspace_rank) {
                    smem_osub[warp_id][lane_id] =
                        smem_osub[warp_id][lane_id] * scale_me +
                        smem_osub[other][lane_id] * scale_w;
                }
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    smem_o[warp_id][vec_off + i] =
                        smem_o[warp_id][vec_off + i] * scale_me +
                        smem_o[other][vec_off + i] * scale_w;
                }
            }
        }
        __syncthreads();
    }

    // Load U_v into smem_u (reusing smem_u after KV loop!)
    const __nv_bfloat16* uv_src = subspace_u_v + static_cast<unsigned long long>(kv_head) * u_elems;
    for (unsigned int i = tid; i < u_elems; i += 256u) {
        smem_u[i] = uv_src[i];
    }
    __syncthreads();

    if (warp_id == 0u) {
        const float final_l = smem_l[0];
        const float inv_l = (final_l > 0.0f) ? (1.0f / final_l) : 0.0f;
        float out_f[VEC];
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            out_f[i] = smem_o[0][vec_off + i];
        }
        wht_inv_warp<VEC>(out_f, lane_id);

        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            float sub_acc = out_f[i];
            for (unsigned int j = 0u; j < subspace_rank; ++j) {
                sub_acc = fmaf(__bfloat162float(smem_u[(vec_off + i) * subspace_rank + j]), smem_osub[0][j], sub_acc);
            }
            out_f[i] = sub_acc * inv_l;
        }

        unsigned int* o32 = reinterpret_cast<unsigned int*>(
            O + static_cast<unsigned long long>(seq_idx) * num_q_heads * HEAD_DIM_T +
            static_cast<unsigned long long>(q_head) * HEAD_DIM_T + vec_off
        );
        #pragma unroll
        for (int i = 0; i < (VEC >> 1); ++i) {
            const unsigned int lo = static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16_rn(out_f[2 * i])));
            const unsigned int hi = static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16_rn(out_f[2 * i + 1])));
            o32[i] = lo | (hi << 16);
        }
    }
}

} // namespace subspace_attn_detail

extern "C" __global__ void paged_decode_attn_subspace_turbo_128(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ K_cache,
    const unsigned char* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ subspace_k_pool,
    const __nv_bfloat16* __restrict__ subspace_v_pool,
    const __nv_bfloat16* __restrict__ subspace_u_k,
    const __nv_bfloat16* __restrict__ subspace_u_v,
    __nv_bfloat16* __restrict__ O,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    unsigned int max_blocks_per_seq,
    unsigned int num_q_heads,
    unsigned int num_kv_heads,
    unsigned int subspace_rank,
    unsigned int block_size,
    float inv_sqrt_d,
    float k_scale,
    unsigned int q_stride,
    unsigned long long k_block_stride_bytes,
    unsigned long long k_data_section_bytes,
    unsigned long long v_block_stride_bytes,
    unsigned long long v_data_section_bytes,
    unsigned int kv_mode,
    unsigned int sliding_window,
    unsigned int q_is_wht
) {
    subspace_attn_detail::paged_decode_subspace_turbo_impl<128>(
        Q, K_cache, V_cache, subspace_k_pool, subspace_v_pool, subspace_u_k, subspace_u_v,
        O, block_tables, seq_lens, max_blocks_per_seq, num_q_heads, num_kv_heads,
        subspace_rank, block_size, inv_sqrt_d, k_scale, q_stride,
        k_block_stride_bytes, k_data_section_bytes, v_block_stride_bytes, v_data_section_bytes,
        kv_mode, sliding_window, q_is_wht
    );
}

extern "C" __global__ void paged_decode_attn_subspace_turbo_256(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ K_cache,
    const unsigned char* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ subspace_k_pool,
    const __nv_bfloat16* __restrict__ subspace_v_pool,
    const __nv_bfloat16* __restrict__ subspace_u_k,
    const __nv_bfloat16* __restrict__ subspace_u_v,
    __nv_bfloat16* __restrict__ O,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    unsigned int max_blocks_per_seq,
    unsigned int num_q_heads,
    unsigned int num_kv_heads,
    unsigned int subspace_rank,
    unsigned int block_size,
    float inv_sqrt_d,
    float k_scale,
    unsigned int q_stride,
    unsigned long long k_block_stride_bytes,
    unsigned long long k_data_section_bytes,
    unsigned long long v_block_stride_bytes,
    unsigned long long v_data_section_bytes,
    unsigned int kv_mode,
    unsigned int sliding_window,
    unsigned int q_is_wht
) {
    subspace_attn_detail::paged_decode_subspace_turbo_impl<256>(
        Q, K_cache, V_cache, subspace_k_pool, subspace_v_pool, subspace_u_k, subspace_u_v,
        O, block_tables, seq_lens, max_blocks_per_seq, num_q_heads, num_kv_heads,
        subspace_rank, block_size, inv_sqrt_d, k_scale, q_stride,
        k_block_stride_bytes, k_data_section_bytes, v_block_stride_bytes, v_data_section_bytes,
        kv_mode, sliding_window, q_is_wht
    );
}
