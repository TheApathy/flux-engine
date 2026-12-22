// SPDX-License-Identifier: AGPL-3.0-only
// Upstream attribution: Incorporates TurboQuant+ / Sparse-V / two-sided WHT
// components derived from TheTom/llama-cpp-turboquant (MIT License) and
// TheTom/turboquant_plus (Apache-2.0 License). See docs/CITATIONS.md and
// THIRD_PARTY_NOTICES.md for full upstream copyright and license notices.

// Paged Decode Attention — Turbo2 (WHT + Lloyd-Max 4-level + per-group FP8 scales).
// 2-bit packed data (4 values per byte) with 4-level Lloyd-Max codebook.
// 6.4x compression vs bf16 (2.5 bits/elem total: 2 b data + 0.5 b FP8 scale per 16-elem group).
//
// Memory layout per KV cache block (K or V separately):
//   [data section:  block_size * num_kv_heads * head_dim/4 bytes (4 × 2-bit indices per byte)]
//   [scale section: block_size * num_kv_heads * head_dim/GROUP_SIZE bytes (FP8 E4M3 scales)]
//
// GROUP_SIZE = 16 elements share one FP8 E4M3 scale.
// Dequant: f32_val = TURBO2_LUT[2-bit index] * fp8_to_f32(scale_byte)
//
// Per-lane geometry across WARP_SIZE=32:
//   HDIM=128 (VEC_BF16=4):  1 data byte/lane,  4 lanes share 1 scale byte (lane_id / 4)
//   HDIM=256 (VEC_BF16=8):  2 data bytes/lane, 2 lanes share 1 scale byte (lane_id / 2)
//   HDIM=512 (VEC_BF16=16): 4 data bytes/lane, 1 lane covers 1 scale byte (lane_id)
//
// Grid: (num_q_heads, num_seqs, 1)
// Block: (256, 1, 1)

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define WARP_SIZE 32
#ifndef HDIM
#define HDIM 256
#endif
#define VEC_BF16 (HDIM / WARP_SIZE)
#define VEC_U32  (HDIM / (WARP_SIZE * 2))
#define VEC_T2_BYTES (VEC_BF16 / 4)
#define NUM_WARPS 8
#define BC 4
#define NVFP4_GROUP_SIZE 16

// Sparse V dequant threshold — skip V load + dequant when attn weight is tiny.
#ifndef TQ_PLUS_SPARSE_V_THRESHOLD
#define TQ_PLUS_SPARSE_V_THRESHOLD 1e-3f
#endif

// ---- Helpers ----------------------------------------------------------------

__device__ __forceinline__ void unpack2_bf16(unsigned int packed, float& v0, float& v1) {
    v0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(packed & 0xFFFF)));
    v1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(packed >> 16)));
}

__device__ __forceinline__ float fp8e4m3_to_f32(__nv_fp8_storage_t b) {
    return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
}

// FOSCAR group-scale folding (QK) for 2-bit Turbo2 (4 indices per byte):
// accumulate raw group dot product across VEC_BF16 elements, then multiply by gs_k once.
__device__ __forceinline__ float turbo2_dot_k(
    const unsigned char* data_ptr,
    __nv_fp8_storage_t sc_raw,
    const float* lut,
    const float* q_reg
) {
    float gs_k = fp8e4m3_to_f32(sc_raw);
#if VEC_BF16 == 8
    unsigned char b0 = data_ptr[0], b1 = data_ptr[1];
    float grp_dot = q_reg[0] * lut[(b0)      & 0x3];
    grp_dot = fmaf(q_reg[1], lut[(b0 >> 2) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[2], lut[(b0 >> 4) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[3], lut[(b0 >> 6) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[4], lut[(b1)      & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[5], lut[(b1 >> 2) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[6], lut[(b1 >> 4) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[7], lut[(b1 >> 6) & 0x3], grp_dot);
#elif VEC_BF16 == 4
    unsigned char b0 = data_ptr[0];
    float grp_dot = q_reg[0] * lut[(b0)      & 0x3];
    grp_dot = fmaf(q_reg[1], lut[(b0 >> 2) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[2], lut[(b0 >> 4) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[3], lut[(b0 >> 6) & 0x3], grp_dot);
#elif VEC_BF16 == 16
    unsigned char b0 = data_ptr[0], b1 = data_ptr[1], b2 = data_ptr[2], b3 = data_ptr[3];
    float grp_dot = q_reg[0] * lut[(b0)       & 0x3];
    grp_dot = fmaf(q_reg[1],  lut[(b0 >> 2) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[2],  lut[(b0 >> 4) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[3],  lut[(b0 >> 6) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[4],  lut[(b1)      & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[5],  lut[(b1 >> 2) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[6],  lut[(b1 >> 4) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[7],  lut[(b1 >> 6) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[8],  lut[(b2)      & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[9],  lut[(b2 >> 2) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[10], lut[(b2 >> 4) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[11], lut[(b2 >> 6) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[12], lut[(b3)      & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[13], lut[(b3 >> 2) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[14], lut[(b3 >> 4) & 0x3], grp_dot);
    grp_dot = fmaf(q_reg[15], lut[(b3 >> 6) & 0x3], grp_dot);
#else
    #error "Unsupported VEC_BF16 (need 4, 8, or 16)"
#endif
    return gs_k * grp_dot;
}

// FOSCAR group-scale folding (PV) for 2-bit Turbo2:
// fold gs_v into token softmax weight (w_grp = p_tok * gs_v) once per group, then FMA.
__device__ __forceinline__ void turbo2_accum_v(
    const unsigned char* data_ptr,
    __nv_fp8_storage_t sc_raw,
    const float* lut,
    float p_tok,
    float* o_reg
) {
    float gs_v = fp8e4m3_to_f32(sc_raw);
    float w_grp = p_tok * gs_v;
#if VEC_BF16 == 8
    unsigned char b0 = data_ptr[0], b1 = data_ptr[1];
    o_reg[0] = fmaf(w_grp, lut[(b0)      & 0x3], o_reg[0]);
    o_reg[1] = fmaf(w_grp, lut[(b0 >> 2) & 0x3], o_reg[1]);
    o_reg[2] = fmaf(w_grp, lut[(b0 >> 4) & 0x3], o_reg[2]);
    o_reg[3] = fmaf(w_grp, lut[(b0 >> 6) & 0x3], o_reg[3]);
    o_reg[4] = fmaf(w_grp, lut[(b1)      & 0x3], o_reg[4]);
    o_reg[5] = fmaf(w_grp, lut[(b1 >> 2) & 0x3], o_reg[5]);
    o_reg[6] = fmaf(w_grp, lut[(b1 >> 4) & 0x3], o_reg[6]);
    o_reg[7] = fmaf(w_grp, lut[(b1 >> 6) & 0x3], o_reg[7]);
#elif VEC_BF16 == 4
    unsigned char b0 = data_ptr[0];
    o_reg[0] = fmaf(w_grp, lut[(b0)      & 0x3], o_reg[0]);
    o_reg[1] = fmaf(w_grp, lut[(b0 >> 2) & 0x3], o_reg[1]);
    o_reg[2] = fmaf(w_grp, lut[(b0 >> 4) & 0x3], o_reg[2]);
    o_reg[3] = fmaf(w_grp, lut[(b0 >> 6) & 0x3], o_reg[3]);
#elif VEC_BF16 == 16
    unsigned char b0 = data_ptr[0], b1 = data_ptr[1], b2 = data_ptr[2], b3 = data_ptr[3];
    o_reg[0]  = fmaf(w_grp, lut[(b0)      & 0x3], o_reg[0]);
    o_reg[1]  = fmaf(w_grp, lut[(b0 >> 2) & 0x3], o_reg[1]);
    o_reg[2]  = fmaf(w_grp, lut[(b0 >> 4) & 0x3], o_reg[2]);
    o_reg[3]  = fmaf(w_grp, lut[(b0 >> 6) & 0x3], o_reg[3]);
    o_reg[4]  = fmaf(w_grp, lut[(b1)      & 0x3], o_reg[4]);
    o_reg[5]  = fmaf(w_grp, lut[(b1 >> 2) & 0x3], o_reg[5]);
    o_reg[6]  = fmaf(w_grp, lut[(b1 >> 4) & 0x3], o_reg[6]);
    o_reg[7]  = fmaf(w_grp, lut[(b1 >> 6) & 0x3], o_reg[7]);
    o_reg[8]  = fmaf(w_grp, lut[(b2)      & 0x3], o_reg[8]);
    o_reg[9]  = fmaf(w_grp, lut[(b2 >> 2) & 0x3], o_reg[9]);
    o_reg[10] = fmaf(w_grp, lut[(b2 >> 4) & 0x3], o_reg[10]);
    o_reg[11] = fmaf(w_grp, lut[(b2 >> 6) & 0x3], o_reg[11]);
    o_reg[12] = fmaf(w_grp, lut[(b3)      & 0x3], o_reg[12]);
    o_reg[13] = fmaf(w_grp, lut[(b3 >> 2) & 0x3], o_reg[13]);
    o_reg[14] = fmaf(w_grp, lut[(b3 >> 4) & 0x3], o_reg[14]);
    o_reg[15] = fmaf(w_grp, lut[(b3 >> 6) & 0x3], o_reg[15]);
#else
    #error "Unsupported VEC_BF16 (need 4, 8, or 16)"
#endif
}

// ============================================================================
// Paged decode attention — Turbo2
// ============================================================================

extern "C" __global__ void paged_decode_attn_turbo2(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ K_cache,
    const unsigned char* __restrict__ V_cache,
    __nv_bfloat16* __restrict__ O,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const unsigned int max_blocks_per_seq,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const unsigned int block_size,
    const float inv_sqrt_d,
    const unsigned int q_stride,
    const unsigned long long block_stride_bytes,
    const unsigned long long data_section_bytes,
    const int* __restrict__ kv_indirection,
    const int* __restrict__ kv_indir_base_ptr,
    const unsigned int kv_indir_stride,
    const unsigned int sliding_window
) {
    const unsigned int q_head = blockIdx.x;
    const unsigned int seq_idx = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid / WARP_SIZE;
    const unsigned int lane_id = tid % WARP_SIZE;

    if (q_head >= num_q_heads) return;

    const unsigned int seq_len = (unsigned int)seq_lens[seq_idx];
    if (seq_len == 0) return;

    const unsigned int kv_indir_base = (kv_indir_base_ptr != nullptr)
        ? (unsigned int)(*((const volatile int*)kv_indir_base_ptr)) : 0u;

    // Turbo2 Lloyd-Max 4-level codebook in shared memory (stored as F32 rounded
    // through FP16 for bit-parity while avoiding per-lookup F16->F32 casts).
    __shared__ float turbo2_lut[4];
    if (tid < 4) {
        float raw = (tid == 0u) ? -1.5104f
                  : (tid == 1u) ? -0.4528f
                  : (tid == 2u) ?  0.4528f
                                :  1.5104f;
        turbo2_lut[tid] = __half2float(__float2half(raw));
    }
    __syncthreads();

    const unsigned int gqa_ratio = num_q_heads / num_kv_heads;
    const unsigned int kv_head = q_head / gqa_ratio;
    const unsigned int vec_offset_bf16 = lane_id * VEC_BF16;

    // Cache addressing for 2-bit data (4 values per byte)
    const unsigned int head_data_bytes = head_dim / 4;
    const unsigned int head_scale_bytes = head_dim / NVFP4_GROUP_SIZE;
    const unsigned int token_data_stride = num_kv_heads * head_data_bytes;
    const unsigned int token_scale_stride = num_kv_heads * head_scale_bytes;
    const unsigned int kv_data_offset = kv_head * head_data_bytes + lane_id * VEC_T2_BYTES;
    const unsigned int kv_scale_offset = kv_head * head_scale_bytes + (lane_id * VEC_BF16 / NVFP4_GROUP_SIZE);

    const int* my_block_table = block_tables + seq_idx * max_blocks_per_seq;

    // Load Q (BF16, strided) and fold inv_sqrt_d once in prologue (FOSCAR)
    const unsigned int* q32 = (const unsigned int*)(Q + (unsigned long long)seq_idx * q_stride
                                                       + (unsigned long long)q_head * head_dim + vec_offset_bf16);
    float q_reg[VEC_BF16];
    #pragma unroll
    for (int i = 0; i < VEC_U32; i++) {
        unpack2_bf16(q32[i], q_reg[2*i], q_reg[2*i+1]);
        q_reg[2*i]   *= inv_sqrt_d;
        q_reg[2*i+1] *= inv_sqrt_d;
    }

    const unsigned int window_start =
        (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;
    const unsigned int attended = seq_len - window_start;
    unsigned int chunk_size = (attended + NUM_WARPS - 1) / NUM_WARPS;
    unsigned int my_start = window_start + warp_id * chunk_size;
    unsigned int my_end = my_start + chunk_size;
    if (my_end > seq_len) my_end = seq_len;
    if (my_start > seq_len) my_start = seq_len;

    float m = -1e30f;
    float l = 0.0f;
    float o_reg[VEC_BF16];
    #pragma unroll
    for (int i = 0; i < VEC_BF16; i++) o_reg[i] = 0.0f;

    const bool tree_active = (kv_indirection != nullptr);
    const int* my_indir = tree_active
        ? kv_indirection + (unsigned long long)seq_idx * kv_indir_stride
        : nullptr;

    unsigned int pos = my_start;
    while (pos < my_end) {
        if (tree_active && pos >= kv_indir_base) {
            unsigned int local_off = pos - kv_indir_base;
            int compact_idx = my_indir[local_off];
            unsigned int actual_pos = kv_indir_base + (unsigned int)compact_idx;
            unsigned int logical_block_t = actual_pos / block_size;
            unsigned int block_offset_t = actual_pos % block_size;
            unsigned int physical_block_t = (unsigned int)my_block_table[logical_block_t];
            const unsigned char* k_block_t = K_cache + (unsigned long long)physical_block_t * block_stride_bytes;
            const unsigned char* v_block_t = V_cache + (unsigned long long)physical_block_t * block_stride_bytes;
            const unsigned char* kd = k_block_t + block_offset_t * token_data_stride + kv_data_offset;
            const unsigned char* ks = k_block_t + data_section_bytes + block_offset_t * token_scale_stride + kv_scale_offset;

            float dot = turbo2_dot_k(kd, (__nv_fp8_storage_t)*ks, turbo2_lut, q_reg);
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                dot += __shfl_xor_sync(0xffffffff, dot, offset);

            float score = dot;
            float p_tok;
            if (score > m) {
                float exp_old = __expf(m - score);
                l = fmaf(l, exp_old, 1.0f);
                #pragma unroll
                for (int i = 0; i < VEC_BF16; i++)
                    o_reg[i] *= exp_old;
                m = score;
                p_tok = 1.0f;
            } else {
                p_tok = __expf(score - m);
                l += p_tok;
            }

            if (p_tok > TQ_PLUS_SPARSE_V_THRESHOLD) {
                const unsigned char* vd = v_block_t + block_offset_t * token_data_stride + kv_data_offset;
                const unsigned char* vs = v_block_t + data_section_bytes + block_offset_t * token_scale_stride + kv_scale_offset;
                turbo2_accum_v(vd, (__nv_fp8_storage_t)*vs, turbo2_lut, p_tok, o_reg);
            }
            pos++;
            continue;
        }

        unsigned int linear_end = (tree_active && kv_indir_base < my_end) ? kv_indir_base : my_end;
        unsigned int logical_block = pos / block_size;
        unsigned int block_offset = pos % block_size;
        unsigned int remaining_in_block = block_size - block_offset;
        unsigned int remaining_total = linear_end - pos;
        unsigned int batch_count = remaining_in_block < remaining_total ? remaining_in_block : remaining_total;

        unsigned int physical_block = (unsigned int)my_block_table[logical_block];
        const unsigned char* k_block = K_cache + (unsigned long long)physical_block * block_stride_bytes;
        const unsigned char* v_block = V_cache + (unsigned long long)physical_block * block_stride_bytes;

        unsigned int processed = 0;
        unsigned int aligned_count = (batch_count / BC) * BC;

        // Batched path: BC=4 positions at a time
        for (; processed < aligned_count; processed += BC) {
            unsigned char k_b[BC][VEC_T2_BYTES];
            __nv_fp8_storage_t k_s[BC];
            #pragma unroll
            for (int b = 0; b < BC; b++) {
                unsigned int p = block_offset + processed + b;
                const unsigned char* kd = k_block + p * token_data_stride + kv_data_offset;
                #pragma unroll
                for (int j = 0; j < VEC_T2_BYTES; j++) k_b[b][j] = kd[j];
                k_s[b] = (__nv_fp8_storage_t)*(k_block + data_section_bytes + p * token_scale_stride + kv_scale_offset);
            }

            float scores[BC];
            #pragma unroll
            for (int b = 0; b < BC; b++) {
                float dot = turbo2_dot_k(k_b[b], k_s[b], turbo2_lut, q_reg);
                #pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                    dot += __shfl_xor_sync(0xffffffff, dot, offset);
                scores[b] = dot;
            }

            // FA4 conditional batched softmax update: skip rescaling when m_max <= m
            float m_max = fmaxf(fmaxf(scores[0], scores[1]), fmaxf(scores[2], scores[3]));
            if (m_max > m) {
                float exp_old = __expf(m - m_max);
                #pragma unroll
                for (int i = 0; i < VEC_BF16; i++)
                    o_reg[i] *= exp_old;
                l *= exp_old;
                m = m_max;
            }

            float exp_factors[BC];
            #pragma unroll
            for (int b = 0; b < BC; b++) {
                exp_factors[b] = __expf(scores[b] - m);
                l += exp_factors[b];
            }

            // Sparse V load + FOSCAR group-scale folded FMA accumulate
            #pragma unroll
            for (int b = 0; b < BC; b++) {
                if (exp_factors[b] > TQ_PLUS_SPARSE_V_THRESHOLD) {
                    unsigned int p = block_offset + processed + b;
                    const unsigned char* vd = v_block + p * token_data_stride + kv_data_offset;
                    const unsigned char* vs = v_block + data_section_bytes + p * token_scale_stride + kv_scale_offset;
                    turbo2_accum_v(vd, (__nv_fp8_storage_t)*vs, turbo2_lut, exp_factors[b], o_reg);
                }
            }
        }

        // Remainder: single positions (with FA4 conditional softmax + sparse V gating)
        for (; processed < batch_count; processed++) {
            unsigned int p = block_offset + processed;
            const unsigned char* kd = k_block + p * token_data_stride + kv_data_offset;
            const unsigned char* ks = k_block + data_section_bytes + p * token_scale_stride + kv_scale_offset;

            float dot = turbo2_dot_k(kd, (__nv_fp8_storage_t)*ks, turbo2_lut, q_reg);
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                dot += __shfl_xor_sync(0xffffffff, dot, offset);

            float score = dot;
            float p_tok;
            if (score > m) {
                float exp_old = __expf(m - score);
                l = fmaf(l, exp_old, 1.0f);
                #pragma unroll
                for (int i = 0; i < VEC_BF16; i++)
                    o_reg[i] *= exp_old;
                m = score;
                p_tok = 1.0f;
            } else {
                p_tok = __expf(score - m);
                l += p_tok;
            }

            if (p_tok > TQ_PLUS_SPARSE_V_THRESHOLD) {
                const unsigned char* vd = v_block + p * token_data_stride + kv_data_offset;
                const unsigned char* vs = v_block + data_section_bytes + p * token_scale_stride + kv_scale_offset;
                turbo2_accum_v(vd, (__nv_fp8_storage_t)*vs, turbo2_lut, p_tok, o_reg);
            }
        }

        pos += batch_count;
    }

    // Tree-based inter-warp reduction
    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_l[NUM_WARPS];
    __shared__ float smem_o[NUM_WARPS][HDIM];

    if (lane_id == 0) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
    #pragma unroll
    for (int i = 0; i < VEC_BF16; i++) {
        smem_o[warp_id][vec_offset_bf16 + i] = o_reg[i];
    }
    __syncthreads();

    #pragma unroll
    for (int stride = NUM_WARPS / 2; stride > 0; stride >>= 1) {
        if (warp_id < (unsigned int)stride) {
            unsigned int other = warp_id + stride;
            float lw = smem_l[other];
            if (lw > 0.0f) {
                float mw = smem_m[other];
                float my_m = smem_m[warp_id];
                float my_l = smem_l[warp_id];
                float m_new = fmaxf(my_m, mw);
                float scale_me = __expf(my_m - m_new);
                float scale_w = __expf(mw - m_new);
                float new_l = my_l * scale_me + lw * scale_w;
                __syncwarp();
                if (lane_id == 0) {
                    smem_l[warp_id] = new_l;
                    smem_m[warp_id] = m_new;
                }
                #pragma unroll
                for (int i = 0; i < VEC_BF16; i++) {
                    smem_o[warp_id][vec_offset_bf16 + i] =
                        smem_o[warp_id][vec_offset_bf16 + i] * scale_me +
                        smem_o[other][vec_offset_bf16 + i] * scale_w;
                }
            }
        }
        __syncthreads();
    }

    if (warp_id == 0) {
        float final_l = smem_l[0];
        float inv_l = (final_l > 0.0f) ? (1.0f / final_l) : 0.0f;
        unsigned int* o32 = (unsigned int*)(O + (unsigned long long)seq_idx * num_q_heads * head_dim
                                              + (unsigned long long)q_head * head_dim + vec_offset_bf16);
        #pragma unroll
        for (int i = 0; i < VEC_U32; i++) {
            float v0 = smem_o[0][vec_offset_bf16 + 2*i]     * inv_l;
            float v1 = smem_o[0][vec_offset_bf16 + 2*i + 1] * inv_l;
            unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v0));
            unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v1));
            o32[i] = lo | (hi << 16);
        }
    }
}
