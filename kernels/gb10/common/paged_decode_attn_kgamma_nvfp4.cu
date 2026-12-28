// SPDX-License-Identifier: AGPL-3.0-only
//
// K=γ-fused Paged Decode Attention — NVFP4 KV cache variant.
//
// FlashAttention-v2 inspired Q-tile fusion for DFlash K=γ verify
// (typically QTILE = γ+1 = 17 queries against ONE shared block_table /
// KV history). The existing `paged_decode_attn_nvfp4` kernel launches
// one CTA per (q_head, query) so K and V are loaded once *per query*
// — at QTILE=17 that's 17× redundant HBM traffic over the KV history.
//
// This kernel collapses the QTILE axis into a single CTA per q_head:
//
//   Grid:  (num_q_heads, 1, 1)
//   Block: (256, 1, 1) = 8 warps × 32 lanes
//
// Each WARP owns a slice of queries (ceil(QTILE / NUM_WARPS) per warp)
// and scans the full KV history for its queries. Online softmax stats
// + output accumulator live in per-lane registers — no shared memory
// for the accumulator, only the E2M1 LUT. This keeps the kernel within
// the 100 KB/SM smem budget on sm_120 (only the 64-byte LUT lives there).
//
// All 8 warps issue identical K/V global loads for any given position,
// so HBM traffic per position is amortized via L1/L2 reuse across warps
// (vs the legacy kernel where 17 separate CTAs miss the cache for the
// same KV history). Inside each warp, one K-load × QPER_WARP queries
// (typically 2-3) gives a direct 2-3× HBM reduction; across-warp L2
// reuse further compounds.
//
// Caller contract:
//   - num_seqs == 1 (one real sequence). num_qtile = γ+1 ≤ QTILE_MAX.
//   - Q tensor: [num_qtile, num_q_heads, head_dim] BF16, q_stride sep.
//   - O tensor: [num_qtile, num_q_heads, head_dim] BF16.
//   - block_tables: [num_qtile, max_blocks_per_seq] i32 — all rows
//     identical (verify_*.rs replicates one block_table per query row).
//   - seq_lens: [num_qtile] i32, one per query (causal cutoff).
//   - kv_indirection MUST be nullptr — tree-aware path uses legacy kernel.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define WARP_SIZE 32
#ifndef HDIM
#define HDIM 256
#endif
#define VEC_BF16 (HDIM / WARP_SIZE)        // 8 for HDIM=256
#define VEC_U32  (HDIM / (WARP_SIZE * 2))  // 4 for HDIM=256
#define NUM_WARPS 8
#define NVFP4_GROUP_SIZE 16
// Hard upper bound per CTA. With NUM_WARPS=8 and QPER_WARP up to 4
// (this gives QTILE_MAX = 32), per-lane register cost is
//   q_reg : QPER_WARP * VEC_BF16 = 32 floats
//   o_reg : QPER_WARP * VEC_BF16 = 32 floats
//   m,l   : QPER_WARP * 2        = 8 floats
// Plus loop-local k_vec/v_vec (16 floats). Total ~90 regs/lane — well
// under the 255-reg/lane limit. QTILE_MAX=32 covers γ ≤ 31.
#ifndef QTILE_MAX
#define QTILE_MAX 32
#endif
#define QPER_WARP_MAX ((QTILE_MAX + NUM_WARPS - 1) / NUM_WARPS)

// ---- Helpers (copied from paged_decode_attn_nvfp4.cu) ----

__device__ __forceinline__ void unpack2_bf16(unsigned int packed, float& v0, float& v1) {
    v0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(packed & 0xFFFF)));
    v1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(packed >> 16)));
}

__device__ __forceinline__ float fp8e4m3_to_f32(__nv_fp8_storage_t b) {
    return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
}

__device__ __forceinline__ float e2m1_lut_entry(unsigned int idx) {
    unsigned int mag = idx & 7u;
    float val = (mag == 0u) ? 0.0f
              : (mag == 1u) ? 0.5f
              : (float)(2u | (mag & 1u)) * (float)(1u << ((mag >> 1) - 1u)) * 0.5f;
    return copysignf(val, (idx & 8u) ? -1.0f : 1.0f);
}

// FOSCAR group-scale folding: unpack raw LUT entries + group scale without
// multiplying each LUT entry by gs (saves 8 muls on K + 8 muls on V per token).
__device__ __forceinline__ void nvfp4_unpack_raw_local(
    const unsigned char* data_ptr,
    const unsigned char* scale_ptr,
    const float* lut,
    float* raw_out,
    float& gs_out
) {
    gs_out = fp8e4m3_to_f32((__nv_fp8_storage_t)*scale_ptr);
#if VEC_BF16 == 8
    unsigned int pk = *(const unsigned int*)data_ptr;
    raw_out[0] = lut[(pk)       & 0xF];
    raw_out[1] = lut[(pk >> 4)  & 0xF];
    raw_out[2] = lut[(pk >> 8)  & 0xF];
    raw_out[3] = lut[(pk >> 12) & 0xF];
    raw_out[4] = lut[(pk >> 16) & 0xF];
    raw_out[5] = lut[(pk >> 20) & 0xF];
    raw_out[6] = lut[(pk >> 24) & 0xF];
    raw_out[7] = lut[pk >> 28];
#elif VEC_BF16 == 4
    unsigned short pk = *(const unsigned short*)data_ptr;
    raw_out[0] = lut[(pk)       & 0xF];
    raw_out[1] = lut[(pk >> 4)  & 0xF];
    raw_out[2] = lut[(pk >> 8)  & 0xF];
    raw_out[3] = lut[pk >> 12];
#else
    #error "Unsupported VEC_BF16"
#endif
}

// FOSCAR + FA4 single-query-slot update for a KV position already unpacked to
// (k_raw, gs_k, v_raw, gs_v), with inv_sqrt_d pre-folded into q_slot.
__device__ __forceinline__ void kgamma_nvfp4_slot_step(
    const float* q_slot,
    const float* k_raw,
    float gs_k,
    const float* v_raw,
    float gs_v,
    float& m_slot,
    float& l_slot,
    float* o_slot
) {
    float grp_dot = q_slot[0] * k_raw[0];
    #pragma unroll
    for (int i = 1; i < VEC_BF16; i++)
        grp_dot = fmaf(q_slot[i], k_raw[i], grp_dot);
    float dot = gs_k * grp_dot;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        dot += __shfl_xor_sync(0xffffffff, dot, offset);
    float score = dot;

    // FA4 conditional online softmax rescaling: skip o_reg *= 1.0f when score <= m
    float p_tok;
    if (score > m_slot) {
        float exp_old = __expf(m_slot - score);
        l_slot = fmaf(l_slot, exp_old, 1.0f);
        #pragma unroll
        for (int i = 0; i < VEC_BF16; i++)
            o_slot[i] *= exp_old;
        m_slot = score;
        p_tok = 1.0f;
    } else {
        p_tok = __expf(score - m_slot);
        l_slot += p_tok;
    }

    float w_grp = p_tok * gs_v;
    #pragma unroll
    for (int i = 0; i < VEC_BF16; i++) {
        o_slot[i] = fmaf(w_grp, v_raw[i], o_slot[i]);
    }
}

// ============================================================================
// K=γ-fused NVFP4 paged decode attention
// ============================================================================

extern "C" __global__ void paged_decode_attn_kgamma_nvfp4(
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
    const unsigned int num_qtile,
    const int* __restrict__ kv_indirection,
    const int* __restrict__ kv_indir_base_ptr,
    const unsigned int kv_indir_stride
) {
    const unsigned int q_head  = blockIdx.x;
    const unsigned int tid     = threadIdx.x;
    const unsigned int warp_id = tid / WARP_SIZE;
    const unsigned int lane_id = tid % WARP_SIZE;

    if (q_head >= num_q_heads) return;
    if (num_qtile == 0 || num_qtile > QTILE_MAX) return;

    (void)kv_indirection; (void)kv_indir_base_ptr; (void)kv_indir_stride;
    (void)head_dim;  // implicit via HDIM template
    (void)max_blocks_per_seq;

    // ---- E2M1 dequant LUT in shared memory (0 stack frame) ----
    __shared__ float e2m1_lut[16];
    if (tid < 16) {
        e2m1_lut[tid] = e2m1_lut_entry(tid);
    }
    __syncthreads();

    // ---- Address arithmetic ----
    const unsigned int gqa_ratio   = num_q_heads / num_kv_heads;
    const unsigned int kv_head     = q_head / gqa_ratio;
    const unsigned int vec_offset_bf16 = lane_id * VEC_BF16;

    const unsigned int head_data_bytes  = HDIM / 2;
    const unsigned int head_scale_bytes = HDIM / NVFP4_GROUP_SIZE;
    const unsigned int token_data_stride  = num_kv_heads * head_data_bytes;
    const unsigned int token_scale_stride = num_kv_heads * head_scale_bytes;
    const unsigned int kv_data_offset  = kv_head * head_data_bytes + lane_id * (VEC_BF16 / 2);
    const unsigned int kv_scale_offset = kv_head * head_scale_bytes + (lane_id * VEC_BF16 / NVFP4_GROUP_SIZE);

    // All QTILE queries share one block_table (K=γ verify replicates).
    const int* my_block_table = block_tables;

    // ---- Determine which queries this WARP owns ----
    // Round-robin slice: warp w gets queries [w, w+NUM_WARPS, w+2*NUM_WARPS, ...].
    // This balances load: warps see distinct seq_lens that differ by only ±1,
    // so a contiguous slice would skew the last warp; round-robin balances.
    unsigned int my_qs[QPER_WARP_MAX];
    unsigned int my_count = 0;
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        unsigned int q = warp_id + (unsigned int)slot * NUM_WARPS;
        if (q < num_qtile) {
            my_qs[slot] = q;
            my_count++;
        } else {
            my_qs[slot] = 0;  // ignored
        }
    }
    if (my_count == 0) return;

    // ---- Load THIS WARP's Q-tile into per-lane registers (FOSCAR: fold inv_sqrt_d) ----
    float q_reg[QPER_WARP_MAX][VEC_BF16];
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        if ((unsigned int)slot < my_count) {
            unsigned int q = my_qs[slot];
            const unsigned int* q32 = (const unsigned int*)(Q
                + (unsigned long long)q * q_stride
                + (unsigned long long)q_head * HDIM
                + vec_offset_bf16);
            #pragma unroll
            for (int i = 0; i < VEC_U32; i++) {
                unpack2_bf16(q32[i], q_reg[slot][2*i], q_reg[slot][2*i + 1]);
                q_reg[slot][2*i]     *= inv_sqrt_d;
                q_reg[slot][2*i + 1] *= inv_sqrt_d;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < VEC_BF16; i++) q_reg[slot][i] = 0.0f;
        }
    }

    // Per-query softmax + output accumulators (registers).
    float m[QPER_WARP_MAX], l[QPER_WARP_MAX];
    float o_reg[QPER_WARP_MAX][VEC_BF16];
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        m[slot] = -1e30f;
        l[slot] = 0.0f;
        #pragma unroll
        for (int i = 0; i < VEC_BF16; i++) o_reg[slot][i] = 0.0f;
    }

    // Per-query causal cutoffs.
    unsigned int my_sl[QPER_WARP_MAX];
    unsigned int max_sl = 0;
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        my_sl[slot] = ((unsigned int)slot < my_count) ? (unsigned int)seq_lens[my_qs[slot]] : 0;
        if (my_sl[slot] > max_sl) max_sl = my_sl[slot];
    }
    if (max_sl == 0) return;

    // ---- Main loop: scan KV positions, fan over this warp's queries ----
    for (unsigned int pos = 0; pos < max_sl; pos++) {
        unsigned int logical_block = pos / block_size;
        unsigned int block_offset  = pos % block_size;
        unsigned int physical_block = (unsigned int)my_block_table[logical_block];

        const unsigned char* k_block = K_cache + (unsigned long long)physical_block * block_stride_bytes;
        const unsigned char* v_block = V_cache + (unsigned long long)physical_block * block_stride_bytes;

        const unsigned char* kd = k_block + block_offset * token_data_stride + kv_data_offset;
        const unsigned char* ks = k_block + data_section_bytes + block_offset * token_scale_stride + kv_scale_offset;
        const unsigned char* vd = v_block + block_offset * token_data_stride + kv_data_offset;
        const unsigned char* vs = v_block + data_section_bytes + block_offset * token_scale_stride + kv_scale_offset;

        float k_raw[VEC_BF16], v_raw[VEC_BF16];
        float gs_k, gs_v;
        nvfp4_unpack_raw_local(kd, ks, e2m1_lut, k_raw, gs_k);
        nvfp4_unpack_raw_local(vd, vs, e2m1_lut, v_raw, gs_v);

        // For each owned query, accumulate with FOSCAR group-scale folding + FA4 softmax.
        #pragma unroll
        for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
            if ((unsigned int)slot >= my_count) break;
            if (pos >= my_sl[slot]) continue;  // causal mask

            kgamma_nvfp4_slot_step(
                q_reg[slot], k_raw, gs_k, v_raw, gs_v,
                m[slot], l[slot], o_reg[slot]
            );
        }
    }

    // ---- Write outputs (each warp writes its own queries) ----
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        if ((unsigned int)slot >= my_count) break;
        unsigned int q = my_qs[slot];
        float inv_l = (l[slot] > 0.0f) ? (1.0f / l[slot]) : 0.0f;
        unsigned int* o32 = (unsigned int*)(O
            + (unsigned long long)q * num_q_heads * HDIM
            + (unsigned long long)q_head * HDIM
            + vec_offset_bf16);
        #pragma unroll
        for (int i = 0; i < VEC_U32; i++) {
            float v0 = o_reg[slot][2*i]     * inv_l;
            float v1 = o_reg[slot][2*i + 1] * inv_l;
            unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v0));
            unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v1));
            o32[i] = lo | (hi << 16);
        }
    }
}

// ============================================================================
// K=γ-fused NVFP4 paged decode attention — VEC variant
// ============================================================================
//
// 2-position dequant batching: in the KV scan, each iteration issues all
// FOUR NVFP4 dequants (K0, V0, K1, V1) back-to-back so the compiler can
// interleave the 4 global loads with the unpack ALU work. Same total HBM
// bytes — but per-pos amortized launch + tile-setup overhead is halved,
// and the LSU can overlap the second pair of loads with the first pair's
// unpack/multiply. With both dot products and softmax updates for each
// owned query also batched (2 positions back-to-back), the per-warp
// reduction's branch-divergence cost amortizes over 2 positions instead
// of 1.
//
// NUM_WARPS kept at 8 (same as baseline) — earlier experiment with
// NUM_WARPS=16 regressed by ~17% on counting because 16 warps × QPER_WARP=2
// performed MORE total slot-loop iterations per pos (32) than 8 × QPER_WARP=3
// (~24), AND added warp-scheduler contention on the reduction phase. The
// slot loop is not the bottleneck — the dequant + warp-reduce per pos is —
// so 2-position batching is the focused unlock.
//
// Per-lane register cost at NUM_WARPS=8, QPER_WARP_MAX=4:
//   q_reg, o_reg : 4 * 8 each = 64 floats (same as baseline)
//   k0/k1/v0/v1 inner-loop : 4 * 8 = 32 floats (was 2 * 8 = 16)
//   Total ~110 regs/lane (was ~95) — well under the 255-reg limit.
//
// Grid:  (num_q_heads, 1, 1)
// Block: (256, 1, 1) = 8 warps × 32 lanes  (same as baseline)
//
// Caller contract is identical to `paged_decode_attn_kgamma_nvfp4`.

#define NUM_WARPS_VEC 8
#define QPER_WARP_VEC_MAX ((QTILE_MAX + NUM_WARPS_VEC - 1) / NUM_WARPS_VEC)

extern "C" __global__ void paged_decode_attn_kgamma_nvfp4_vec(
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
    const unsigned int num_qtile,
    const int* __restrict__ kv_indirection,
    const int* __restrict__ kv_indir_base_ptr,
    const unsigned int kv_indir_stride
) {
    const unsigned int q_head  = blockIdx.x;
    const unsigned int tid     = threadIdx.x;
    const unsigned int warp_id = tid / WARP_SIZE;
    const unsigned int lane_id = tid % WARP_SIZE;

    if (q_head >= num_q_heads) return;
    if (num_qtile == 0 || num_qtile > QTILE_MAX) return;

    (void)kv_indirection; (void)kv_indir_base_ptr; (void)kv_indir_stride;
    (void)head_dim;
    (void)max_blocks_per_seq;

    // ---- E2M1 dequant LUT in shared memory (0 stack frame) ----
    __shared__ float e2m1_lut[16];
    if (tid < 16) {
        e2m1_lut[tid] = e2m1_lut_entry(tid);
    }
    __syncthreads();

    // ---- Address arithmetic ----
    const unsigned int gqa_ratio       = num_q_heads / num_kv_heads;
    const unsigned int kv_head         = q_head / gqa_ratio;
    const unsigned int vec_offset_bf16 = lane_id * VEC_BF16;

    const unsigned int head_data_bytes   = HDIM / 2;
    const unsigned int head_scale_bytes  = HDIM / NVFP4_GROUP_SIZE;
    const unsigned int token_data_stride  = num_kv_heads * head_data_bytes;
    const unsigned int token_scale_stride = num_kv_heads * head_scale_bytes;
    const unsigned int kv_data_offset  = kv_head * head_data_bytes + lane_id * (VEC_BF16 / 2);
    const unsigned int kv_scale_offset = kv_head * head_scale_bytes + (lane_id * VEC_BF16 / NVFP4_GROUP_SIZE);

    const int* my_block_table = block_tables;

    // ---- Determine which queries this WARP owns (round-robin over NUM_WARPS_VEC=8 warps) ----
    unsigned int my_qs[QPER_WARP_VEC_MAX];
    unsigned int my_count = 0;
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_VEC_MAX; slot++) {
        unsigned int q = warp_id + (unsigned int)slot * NUM_WARPS_VEC;
        if (q < num_qtile) {
            my_qs[slot] = q;
            my_count++;
        } else {
            my_qs[slot] = 0;
        }
    }
    if (my_count == 0) return;

    // ---- Load THIS WARP's Q-tile into per-lane registers (FOSCAR: fold inv_sqrt_d) ----
    float q_reg[QPER_WARP_VEC_MAX][VEC_BF16];
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_VEC_MAX; slot++) {
        if ((unsigned int)slot < my_count) {
            unsigned int q = my_qs[slot];
            const unsigned int* q32 = (const unsigned int*)(Q
                + (unsigned long long)q * q_stride
                + (unsigned long long)q_head * HDIM
                + vec_offset_bf16);
            #pragma unroll
            for (int i = 0; i < VEC_U32; i++) {
                unpack2_bf16(q32[i], q_reg[slot][2*i], q_reg[slot][2*i + 1]);
                q_reg[slot][2*i]     *= inv_sqrt_d;
                q_reg[slot][2*i + 1] *= inv_sqrt_d;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < VEC_BF16; i++) q_reg[slot][i] = 0.0f;
        }
    }

    // Per-query softmax + output accumulators (registers).
    float m[QPER_WARP_VEC_MAX], l[QPER_WARP_VEC_MAX];
    float o_reg[QPER_WARP_VEC_MAX][VEC_BF16];
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_VEC_MAX; slot++) {
        m[slot] = -1e30f;
        l[slot] = 0.0f;
        #pragma unroll
        for (int i = 0; i < VEC_BF16; i++) o_reg[slot][i] = 0.0f;
    }

    // Per-query causal cutoffs.
    unsigned int my_sl[QPER_WARP_VEC_MAX];
    unsigned int max_sl = 0;
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_VEC_MAX; slot++) {
        my_sl[slot] = ((unsigned int)slot < my_count) ? (unsigned int)seq_lens[my_qs[slot]] : 0;
        if (my_sl[slot] > max_sl) max_sl = my_sl[slot];
    }
    if (max_sl == 0) return;

    // ---- Main loop: scan KV positions in PAIRS (2 per iter), tail handles odd ----
    unsigned int pos = 0;
    const unsigned int paired_end = (max_sl >= 1) ? (max_sl - 1) : 0;
    for (; pos < paired_end; pos += 2) {
        const unsigned int pos0 = pos;
        const unsigned int pos1 = pos + 1;

        const unsigned int lb0 = pos0 / block_size;
        const unsigned int bo0 = pos0 % block_size;
        const unsigned int lb1 = pos1 / block_size;
        const unsigned int bo1 = pos1 % block_size;

        const unsigned int pb0 = (unsigned int)my_block_table[lb0];
        const unsigned int pb1 = (unsigned int)my_block_table[lb1];

        const unsigned char* k_blk0 = K_cache + (unsigned long long)pb0 * block_stride_bytes;
        const unsigned char* v_blk0 = V_cache + (unsigned long long)pb0 * block_stride_bytes;
        const unsigned char* k_blk1 = K_cache + (unsigned long long)pb1 * block_stride_bytes;
        const unsigned char* v_blk1 = V_cache + (unsigned long long)pb1 * block_stride_bytes;

        const unsigned char* kd0 = k_blk0 + bo0 * token_data_stride  + kv_data_offset;
        const unsigned char* ks0 = k_blk0 + data_section_bytes + bo0 * token_scale_stride + kv_scale_offset;
        const unsigned char* vd0 = v_blk0 + bo0 * token_data_stride  + kv_data_offset;
        const unsigned char* vs0 = v_blk0 + data_section_bytes + bo0 * token_scale_stride + kv_scale_offset;
        const unsigned char* kd1 = k_blk1 + bo1 * token_data_stride  + kv_data_offset;
        const unsigned char* ks1 = k_blk1 + data_section_bytes + bo1 * token_scale_stride + kv_scale_offset;
        const unsigned char* vd1 = v_blk1 + bo1 * token_data_stride  + kv_data_offset;
        const unsigned char* vs1 = v_blk1 + data_section_bytes + bo1 * token_scale_stride + kv_scale_offset;

        // Issue all 4 raw LUT unpacks for the pair (FOSCAR: zero lut*gs muls).
        float k0_raw[VEC_BF16], v0_raw[VEC_BF16], k1_raw[VEC_BF16], v1_raw[VEC_BF16];
        float gs_k0, gs_v0, gs_k1, gs_v1;
        nvfp4_unpack_raw_local(kd0, ks0, e2m1_lut, k0_raw, gs_k0);
        nvfp4_unpack_raw_local(vd0, vs0, e2m1_lut, v0_raw, gs_v0);
        nvfp4_unpack_raw_local(kd1, ks1, e2m1_lut, k1_raw, gs_k1);
        nvfp4_unpack_raw_local(vd1, vs1, e2m1_lut, v1_raw, gs_v1);

        // Process both positions for each owned query.
        #pragma unroll
        for (int slot = 0; slot < QPER_WARP_VEC_MAX; slot++) {
            if ((unsigned int)slot >= my_count) break;

            // ---- pos0 ----
            if (pos0 < my_sl[slot]) {
                kgamma_nvfp4_slot_step(
                    q_reg[slot], k0_raw, gs_k0, v0_raw, gs_v0,
                    m[slot], l[slot], o_reg[slot]
                );
            }

            // ---- pos1 ----
            if (pos1 < my_sl[slot]) {
                kgamma_nvfp4_slot_step(
                    q_reg[slot], k1_raw, gs_k1, v1_raw, gs_v1,
                    m[slot], l[slot], o_reg[slot]
                );
            }
        }
    }

    // ---- Tail (odd) position ----
    if (pos < max_sl) {
        unsigned int lb = pos / block_size;
        unsigned int bo = pos % block_size;
        unsigned int pb = (unsigned int)my_block_table[lb];

        const unsigned char* k_blk = K_cache + (unsigned long long)pb * block_stride_bytes;
        const unsigned char* v_blk = V_cache + (unsigned long long)pb * block_stride_bytes;

        const unsigned char* kd = k_blk + bo * token_data_stride  + kv_data_offset;
        const unsigned char* ks = k_blk + data_section_bytes + bo * token_scale_stride + kv_scale_offset;
        const unsigned char* vd = v_blk + bo * token_data_stride  + kv_data_offset;
        const unsigned char* vs = v_blk + data_section_bytes + bo * token_scale_stride + kv_scale_offset;

        float k_raw[VEC_BF16], v_raw[VEC_BF16];
        float gs_k, gs_v;
        nvfp4_unpack_raw_local(kd, ks, e2m1_lut, k_raw, gs_k);
        nvfp4_unpack_raw_local(vd, vs, e2m1_lut, v_raw, gs_v);

        #pragma unroll
        for (int slot = 0; slot < QPER_WARP_VEC_MAX; slot++) {
            if ((unsigned int)slot >= my_count) break;
            if (pos >= my_sl[slot]) continue;

            kgamma_nvfp4_slot_step(
                q_reg[slot], k_raw, gs_k, v_raw, gs_v,
                m[slot], l[slot], o_reg[slot]
            );
        }
    }

    // ---- Write outputs ----
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_VEC_MAX; slot++) {
        if ((unsigned int)slot >= my_count) break;
        unsigned int q = my_qs[slot];
        float inv_l = (l[slot] > 0.0f) ? (1.0f / l[slot]) : 0.0f;
        unsigned int* o32 = (unsigned int*)(O
            + (unsigned long long)q * num_q_heads * HDIM
            + (unsigned long long)q_head * HDIM
            + vec_offset_bf16);
        #pragma unroll
        for (int i = 0; i < VEC_U32; i++) {
            float v0 = o_reg[slot][2*i]     * inv_l;
            float v1 = o_reg[slot][2*i + 1] * inv_l;
            unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v0));
            unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v1));
            o32[i] = lo | (hi << 16);
        }
    }
}

// ============================================================================
// K=γ-fused NVFP4 paged decode attention — SPLIT-K variant
// ============================================================================
//
// Task #96 follow-up to task #94: the single-CTA kgamma kernel above hits a
// hard occupancy ceiling because grid = (num_q_heads, 1, 1) = 4 CTAs on a
// 48-SM chip (sm_120 / GB10). Each CTA scans the *entire* KV history.
//
// This split-K variant partitions the KV history across `num_splits` CTAs
// per q_head:
//
//   Grid:  (num_q_heads, num_splits, 1)
//   Block: (256, 1, 1) = 8 warps × 32 lanes
//
// Each split CTA computes a partial online-softmax state (m, l, o) per owned
// query (same per-warp Q-tile fusion + round-robin slicing as the parent
// kernel). Partial results are written to a workspace buffer:
//
//   workspace[q, q_head, split] = { o_reg[HDIM], m, l }   // F32
//
// A separate `paged_decode_attn_kgamma_reduce_nvfp4` kernel combines the
// per-split partials using standard log-sum-exp rescaling and writes the
// final BF16 output.
//
// With num_splits = 12, the grid becomes 4×12 = 48 CTAs — one per SM —
// turning the previously-underutilized 4-CTA launch into a fully populated
// chip. Counting decode (γ=16, dominated by KV scan) is the target workload.
//
// Caller contract (unchanged from the single-CTA kernel):
//   - num_seqs == 1 (one real sequence). num_qtile = γ+1 ≤ QTILE_MAX.
//   - Q tensor: [num_qtile, num_q_heads, head_dim] BF16, q_stride sep.
//   - block_tables: [num_qtile, max_blocks_per_seq] i32 — all rows identical.
//   - seq_lens: [num_qtile] i32, one per query (causal cutoff).
//   - kv_indirection NOT supported (tree-aware path uses legacy kernel).
//   - workspace: F32 buffer of size num_qtile * num_q_heads * num_splits *
//                (HDIM + 2). Caller MUST size BufferSizes::splitk_workspace
//                to fit this (gated by ATLAS_FLASH_ATTN_KGAMMA_SPLITK=1).
//   - num_splits ≥ 1. For num_splits=1, prefer the single-CTA kernel.

extern "C" __global__ void paged_decode_attn_kgamma_nvfp4_splitk(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ K_cache,
    const unsigned char* __restrict__ V_cache,
    float* __restrict__ workspace,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const unsigned int max_blocks_per_seq,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const unsigned int block_size,
    const float inv_sqrt_d,
    const unsigned int num_splits,
    const unsigned int q_stride,
    const unsigned long long block_stride_bytes,
    const unsigned long long data_section_bytes,
    const unsigned int num_qtile
) {
    const unsigned int q_head   = blockIdx.x;
    const unsigned int split_id = blockIdx.y;
    const unsigned int tid      = threadIdx.x;
    const unsigned int warp_id  = tid / WARP_SIZE;
    const unsigned int lane_id  = tid % WARP_SIZE;

    if (q_head >= num_q_heads) return;
    if (split_id >= num_splits) return;
    if (num_qtile == 0 || num_qtile > QTILE_MAX) return;

    (void)head_dim;
    (void)max_blocks_per_seq;

    // ---- E2M1 dequant LUT in shared memory (0 stack frame) ----
    __shared__ float e2m1_lut[16];
    if (tid < 16) {
        e2m1_lut[tid] = e2m1_lut_entry(tid);
    }
    __syncthreads();

    // ---- Address arithmetic (identical to single-CTA kernel) ----
    const unsigned int gqa_ratio       = num_q_heads / num_kv_heads;
    const unsigned int kv_head         = q_head / gqa_ratio;
    const unsigned int vec_offset_bf16 = lane_id * VEC_BF16;

    const unsigned int head_data_bytes   = HDIM / 2;
    const unsigned int head_scale_bytes  = HDIM / NVFP4_GROUP_SIZE;
    const unsigned int token_data_stride  = num_kv_heads * head_data_bytes;
    const unsigned int token_scale_stride = num_kv_heads * head_scale_bytes;
    const unsigned int kv_data_offset  = kv_head * head_data_bytes + lane_id * (VEC_BF16 / 2);
    const unsigned int kv_scale_offset = kv_head * head_scale_bytes + (lane_id * VEC_BF16 / NVFP4_GROUP_SIZE);

    const int* my_block_table = block_tables;

    // ---- Determine which queries this WARP owns (same round-robin) ----
    unsigned int my_qs[QPER_WARP_MAX];
    unsigned int my_count = 0;
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        unsigned int q = warp_id + (unsigned int)slot * NUM_WARPS;
        if (q < num_qtile) {
            my_qs[slot] = q;
            my_count++;
        } else {
            my_qs[slot] = 0;
        }
    }
    if (my_count == 0) return;

    // ---- Per-query seq lengths + global max ----
    unsigned int my_sl[QPER_WARP_MAX];
    unsigned int max_sl = 0;
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        my_sl[slot] = ((unsigned int)slot < my_count) ? (unsigned int)seq_lens[my_qs[slot]] : 0;
        if (my_sl[slot] > max_sl) max_sl = my_sl[slot];
    }
    // Do not early-return on max_sl == 0: fall through with empty [0, 0)
    // split range so workspace is initialized to (m=-1e30f, l=0, o=0) for
    // paged_decode_attn_kgamma_reduce_nvfp4.

    // ---- Compute this split's KV range over the GLOBAL max history.
    // Splits partition [0, max_sl). Per-query causal mask still applied
    // inside the inner loop (`pos >= my_sl[slot]` skips). A split whose
    // entire range is past a particular query's seq_len contributes the
    // identity state (m=-inf, l=0) which the reduce kernel safely ignores.
    const unsigned int split_size = (max_sl + num_splits - 1) / num_splits;
    unsigned int kv_start = split_id * split_size;
    unsigned int kv_end   = kv_start + split_size;
    if (kv_end > max_sl) kv_end = max_sl;
    if (kv_start >= max_sl) kv_start = kv_end; // empty split

    // ---- Load THIS WARP's Q-tile into per-lane registers (FOSCAR: fold inv_sqrt_d) ----
    float q_reg[QPER_WARP_MAX][VEC_BF16];
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        if ((unsigned int)slot < my_count) {
            unsigned int q = my_qs[slot];
            const unsigned int* q32 = (const unsigned int*)(Q
                + (unsigned long long)q * q_stride
                + (unsigned long long)q_head * HDIM
                + vec_offset_bf16);
            #pragma unroll
            for (int i = 0; i < VEC_U32; i++) {
                unpack2_bf16(q32[i], q_reg[slot][2*i], q_reg[slot][2*i + 1]);
                q_reg[slot][2*i]     *= inv_sqrt_d;
                q_reg[slot][2*i + 1] *= inv_sqrt_d;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < VEC_BF16; i++) q_reg[slot][i] = 0.0f;
        }
    }

    // Per-query partial accumulators (registers).
    float m[QPER_WARP_MAX], l[QPER_WARP_MAX];
    float o_reg[QPER_WARP_MAX][VEC_BF16];
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        m[slot] = -1e30f;
        l[slot] = 0.0f;
        #pragma unroll
        for (int i = 0; i < VEC_BF16; i++) o_reg[slot][i] = 0.0f;
    }

    // ---- Main loop: scan THIS SPLIT's KV positions ----
    for (unsigned int pos = kv_start; pos < kv_end; pos++) {
        unsigned int logical_block = pos / block_size;
        unsigned int block_offset  = pos % block_size;
        unsigned int physical_block = (unsigned int)my_block_table[logical_block];

        const unsigned char* k_block = K_cache + (unsigned long long)physical_block * block_stride_bytes;
        const unsigned char* v_block = V_cache + (unsigned long long)physical_block * block_stride_bytes;

        const unsigned char* kd = k_block + block_offset * token_data_stride + kv_data_offset;
        const unsigned char* ks = k_block + data_section_bytes + block_offset * token_scale_stride + kv_scale_offset;
        const unsigned char* vd = v_block + block_offset * token_data_stride + kv_data_offset;
        const unsigned char* vs = v_block + data_section_bytes + block_offset * token_scale_stride + kv_scale_offset;

        float k_raw[VEC_BF16], v_raw[VEC_BF16];
        float gs_k, gs_v;
        nvfp4_unpack_raw_local(kd, ks, e2m1_lut, k_raw, gs_k);
        nvfp4_unpack_raw_local(vd, vs, e2m1_lut, v_raw, gs_v);

        #pragma unroll
        for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
            if ((unsigned int)slot >= my_count) break;
            if (pos >= my_sl[slot]) continue;  // causal mask per query

            kgamma_nvfp4_slot_step(
                q_reg[slot], k_raw, gs_k, v_raw, gs_v,
                m[slot], l[slot], o_reg[slot]
            );
        }
    }

    // ---- Write partial (m, l, o) per owned query to workspace ----
    // Layout: workspace[q, q_head, split] holds (HDIM + 2) floats:
    //   [o_reg[0..HDIM-1], m, l]
    // Indexed: q * (num_q_heads * num_splits) + q_head * num_splits + split_id,
    // then * (HDIM + 2) for stride.
    const unsigned int ws_stride = HDIM + 2;
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        if ((unsigned int)slot >= my_count) break;
        unsigned int q = my_qs[slot];
        float* ws_base = workspace
            + ((unsigned long long)q * num_q_heads * num_splits
               + (unsigned long long)q_head * num_splits
               + split_id) * ws_stride;
        // o vector: each lane writes its VEC_BF16 elements
        #pragma unroll
        for (int i = 0; i < VEC_BF16; i++) {
            ws_base[vec_offset_bf16 + i] = o_reg[slot][i];
        }
        // m, l written once per warp
        if (lane_id == 0) {
            ws_base[HDIM]     = m[slot];
            ws_base[HDIM + 1] = l[slot];
        }
    }
}

// ============================================================================
// K=γ split-K REDUCE: merge num_splits partials → final BF16 output per query
// Grid:  (num_q_heads, num_qtile, 1)
// Block: (32, 1, 1)  — one warp, each lane covers VEC_BF16 elements of HDIM
// ============================================================================

extern "C" __global__ void paged_decode_attn_kgamma_reduce_nvfp4(
    const float* __restrict__ workspace,    // [num_qtile, num_q_heads, num_splits, HDIM+2] F32
    __nv_bfloat16* __restrict__ O,          // [num_qtile, num_q_heads, HDIM] BF16
    const unsigned int num_q_heads,
    const unsigned int num_splits,
    const unsigned int num_qtile
) {
    const unsigned int q_head  = blockIdx.x;
    const unsigned int q       = blockIdx.y;
    const unsigned int lane_id = threadIdx.x;  // 0..31

    if (q_head >= num_q_heads) return;
    if (q >= num_qtile) return;

    const unsigned int vec_off = lane_id * VEC_BF16;
    const unsigned int ws_stride = HDIM + 2;
    const float* ws_base = workspace
        + ((unsigned long long)q * num_q_heads * num_splits
           + (unsigned long long)q_head * num_splits) * ws_stride;

    // ---- Initialize from split 0 ----
    float m_acc = ws_base[HDIM];
    float l_acc = ws_base[HDIM + 1];
    float o_acc[VEC_BF16];
    #pragma unroll
    for (int i = 0; i < VEC_BF16; i++) {
        o_acc[i] = ws_base[vec_off + i];
    }

    // ---- Merge splits 1..num_splits-1 via online softmax rescaling ----
    for (unsigned int s = 1; s < num_splits; s++) {
        const float* ws = ws_base + (unsigned long long)s * ws_stride;
        float m_s = ws[HDIM];
        float l_s = ws[HDIM + 1];
        // Empty / past-causal split: m_s = -1e30, l_s = 0. Skip.
        if (l_s <= 0.0f) continue;
        // First valid split when initial split 0 was empty: adopt it directly.
        if (l_acc <= 0.0f) {
            m_acc = m_s;
            l_acc = l_s;
            #pragma unroll
            for (int i = 0; i < VEC_BF16; i++) {
                o_acc[i] = ws[vec_off + i];
            }
            continue;
        }
        float m_new   = fmaxf(m_acc, m_s);
        float scale_a = __expf(m_acc - m_new);
        float scale_s = __expf(m_s   - m_new);
        #pragma unroll
        for (int i = 0; i < VEC_BF16; i++) {
            o_acc[i] = o_acc[i] * scale_a + ws[vec_off + i] * scale_s;
        }
        l_acc = l_acc * scale_a + l_s * scale_s;
        m_acc = m_new;
    }

    // ---- Normalize and write final BF16 output ----
    float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    unsigned int* o32 = (unsigned int*)(O
        + (unsigned long long)q * num_q_heads * HDIM
        + (unsigned long long)q_head * HDIM
        + vec_off);
    #pragma unroll
    for (int i = 0; i < VEC_U32; i++) {
        float v0 = o_acc[2*i]     * inv_l;
        float v1 = o_acc[2*i + 1] * inv_l;
        unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v0));
        unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v1));
        o32[i] = lo | (hi << 16);
    }
}

// ============================================================================
// K=γ-fused NVFP4 paged decode attention — FA2-grafted variant
// ============================================================================
//
// Closer port of FlashAttention-v2's inner-loop technique to Atlas's PTX-only
// model. The baseline kgamma kernel above streams KV one position at a time
// with direct global-memory loads per thread — no SMEM staging, no cp.async
// pipelining, no compute/load overlap. Result: HBM-bound, compute pipeline
// idles waiting on loads.
//
// FA2's `compute_attn_1rowblock` (Dao-AILab/flash-attention csrc/flash_attn/
// src/flash_fwd_kernel.h lines 250-340) gets ~2x throughput vs naive by:
//   1. Tiling K/V into kBlockN = 64-128 chunks loaded once into SMEM
//   2. Double-buffering (kStages=2): cp.async tile N+1 while computing tile N
//   3. cp.async_fence/wait barriers to overlap load with compute
//   4. All threads cooperate on the SMEM load (vectorized 16B per thread)
//
// We graft the same shape onto NVFP4 paged-cache decode:
//
//   Grid:  (num_q_heads, 1, 1)         — same as baseline
//   Block: (256, 1, 1) = 8 warps × 32  — same as baseline
//   TILE_N = 32 positions per KV tile  — covers 1-2 paged blocks (bs=16 or 32)
//
// SMEM layout per stage (double-buffered, 2 stages):
//   k_data[TILE_N][HDIM/2]   bytes (E2M1 nibbles)  → 32 * 128 =  4 KB
//   k_scale[TILE_N][HDIM/16] bytes (FP8 scales)    → 32 *  16 =  0.5 KB
//   v_data[TILE_N][HDIM/2]   bytes                 → 32 * 128 =  4 KB
//   v_scale[TILE_N][HDIM/16] bytes                 → 32 *  16 =  0.5 KB
//                                              per-stage total ≈ 9 KB
//                                              × 2 stages    ≈ 18 KB SMEM
// Plus the 64-byte E2M1 LUT. Well within sm_120's 100 KB/SM budget,
// and small enough to keep occupancy at 1-2 CTAs/SM (the baseline
// kgamma kernel already hits the 4-CTA-per-chip occupancy ceiling).
//
// Inner-loop sequence (per warp):
//   1. ISSUE cp.async loads for tile 0 (all threads cooperate)
//   2. cp.async_fence
//   3. for tile_idx = 0 ... num_tiles - 1:
//        - if tile_idx + 1 < num_tiles: ISSUE cp.async for tile_idx+1
//        - cp.async_wait<1>: wait until tile_idx loads landed
//        - __syncthreads()
//        - for each owned query, for each pos in tile_idx:
//             dequant K from SMEM, dot with Q (in regs), softmax, accum V
//        - __syncthreads() (before SMEM can be overwritten by stage swap)
//
// Per-lane register cost:
//   q_reg, o_reg : QPER_WARP_MAX * VEC_BF16 (≈ 64 floats)
//   m, l         : QPER_WARP_MAX * 2        (8 floats)
//   k_vec, v_vec : VEC_BF16 * 2             (16 floats, inner-loop)
//   ≈ 90-100 regs/lane (similar to baseline; well under 255)
//
// Caller contract is IDENTICAL to `paged_decode_attn_kgamma_nvfp4`. The
// dispatch site (qwen3_attention/trait_impl/multi_seq/attn.rs) selects this
// kernel when `ATLAS_FA2_KGAMMA=1` is set in the env.

// FA2 pipeline config — verified-optimal as of 2026-05-25 benchmark sweep.
//
// SMEM cost per block: FA2_STAGES * 2 * (FA2_KDATA_PER_TILE + FA2_KSCALE_PER_TILE)
//   = STAGES * 2 * (TILE_N*128 + TILE_N*16) = STAGES * TILE_N * 288 bytes.
//
// Tested configs (10-12 runs each, 27B Qwen3.6 DDTree, counting prompt):
//   STAGES=2 TILE=32 (18KB) : mean 45.8 ± 6.9, max 51.4 tok/s  ← KEPT
//   STAGES=4 TILE=32 (36KB) : mean 45.8 ± 2.5, max 50.6 tok/s
//   STAGES=2 TILE=64 (36KB) : mean 43.3 ± 5.9, max 50.9 tok/s
//   STAGES=4 TILE=64 (72KB) : crashes — exceeds 48KB static-SMEM limit
//
// STAGES > 2 is a no-op for latency hiding because the prefetch loop below
// only ever keeps 1 group in flight (`cp.async.wait_group 1` at line ~1256).
// Increasing STAGES would need a prologue that issues N-1 prefetches before
// the main loop + `wait_group N-1` — that's a loop restructuring, not a
// single-knob tweak. STAGES=4 only buys a stdev reduction (6.9 → 2.5) by
// avoiding inflight-prefetch contention but doesn't raise the mean.
// TILE_N=64 is a slight regression: doubling per-tile compute outpaces the
// barrier-amortization win because we still only prefetch 1 tile ahead.
#define FA2_TILE_N    32
#define FA2_STAGES    2
#define FA2_KDATA_PER_TILE  (FA2_TILE_N * (HDIM / 2))       // 32 * 128 = 4096 B
#define FA2_KSCALE_PER_TILE (FA2_TILE_N * (HDIM / NVFP4_GROUP_SIZE))  // 32 * 16 = 512 B
// Each cp.async issues 16 B per call.
#define FA2_CPASYNC_BYTES  16

// Cooperative tile loader: ONE_TILE worth of K_data + K_scale + V_data + V_scale
// for a single stage slot. Falls through to zero-fill for out-of-range positions
// (causal mask handles the result). All 256 threads stride-cooperate; each
// thread issues HDIM-aligned cp.async batches of 16 B.
__device__ __forceinline__ void fa2_issue_tile_loads(
    unsigned char* smem_k_data,        // stage slot: [FA2_TILE_N][HDIM/2]
    unsigned char* smem_k_scale,       // stage slot: [FA2_TILE_N][HDIM/NVFP4_GROUP_SIZE]
    unsigned char* smem_v_data,        // stage slot: [FA2_TILE_N][HDIM/2]
    unsigned char* smem_v_scale,       // stage slot: [FA2_TILE_N][HDIM/NVFP4_GROUP_SIZE]
    const unsigned char* K_cache,
    const unsigned char* V_cache,
    const int* block_table,
    unsigned int tile_start_pos,
    unsigned int tile_end_pos,         // exclusive; min(tile_start + TILE_N, max_sl)
    unsigned int block_size,
    unsigned int kv_head,
    unsigned int num_kv_heads,
    unsigned long long block_stride_bytes,
    unsigned long long data_section_bytes,
    unsigned int tid
) {
    const unsigned int head_data_bytes  = HDIM / 2;             // 128 for HDIM=256, 64 for HDIM=128
    const unsigned int head_scale_bytes = HDIM / NVFP4_GROUP_SIZE;  // 16 for HDIM=256, 8 for HDIM=128
    const unsigned int token_data_stride  = num_kv_heads * head_data_bytes;
    const unsigned int token_scale_stride = num_kv_heads * head_scale_bytes;
    const unsigned int kv_data_base  = kv_head * head_data_bytes;
    const unsigned int kv_scale_base = kv_head * head_scale_bytes;

    // ---- Data section (HDIM/2 bytes per pos = 128 B; need 8 × 16 B cp.async per pos) ----
    // Layout: each tid handles a different (pos, 16B-chunk) pair, strided across the
    // tile. Total chunks per tile: TILE_N * 8 = 256 (matches our 256 threads → 1 chunk each).
    const unsigned int CHUNKS_PER_POS_DATA = head_data_bytes / FA2_CPASYNC_BYTES;  // 8
    const unsigned int TOTAL_DATA_CHUNKS   = FA2_TILE_N * CHUNKS_PER_POS_DATA;     // 256

    for (unsigned int idx = tid; idx < TOTAL_DATA_CHUNKS; idx += 256) {
        unsigned int local_pos   = idx / CHUNKS_PER_POS_DATA;   // 0..TILE_N-1
        unsigned int chunk_in_pos = idx % CHUNKS_PER_POS_DATA;  // 0..7
        unsigned int abs_pos = tile_start_pos + local_pos;

        unsigned char* dst_k = smem_k_data + local_pos * head_data_bytes
                              + chunk_in_pos * FA2_CPASYNC_BYTES;
        unsigned char* dst_v = smem_v_data + local_pos * head_data_bytes
                              + chunk_in_pos * FA2_CPASYNC_BYTES;
        unsigned int sa_k = __cvta_generic_to_shared(dst_k);
        unsigned int sa_v = __cvta_generic_to_shared(dst_v);

        if (abs_pos < tile_end_pos) {
            unsigned int lb = abs_pos / block_size;
            unsigned int bo = abs_pos % block_size;
            unsigned int pb = (unsigned int)block_table[lb];

            const unsigned char* k_blk = K_cache + (unsigned long long)pb * block_stride_bytes;
            const unsigned char* v_blk = V_cache + (unsigned long long)pb * block_stride_bytes;

            const void* gm_k = (const void*)(k_blk + bo * token_data_stride + kv_data_base
                                             + chunk_in_pos * FA2_CPASYNC_BYTES);
            const void* gm_v = (const void*)(v_blk + bo * token_data_stride + kv_data_base
                                             + chunk_in_pos * FA2_CPASYNC_BYTES);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa_k), "l"(gm_k));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa_v), "l"(gm_v));
        } else {
            // Zero-fill OOB so causal mask + softmax stay numerically safe.
            *((uint4*)dst_k) = make_uint4(0, 0, 0, 0);
            *((uint4*)dst_v) = make_uint4(0, 0, 0, 0);
        }
    }

    // ---- Scale section (HDIM/16 bytes per pos: 16 B for HDIM=256, 8 B for HDIM=128) ----
    // Total chunks per tile: TILE_N = 32. First 32 threads issue these.
    if (tid < FA2_TILE_N) {
        unsigned int local_pos = tid;
        unsigned int abs_pos = tile_start_pos + local_pos;

        unsigned char* dst_ks = smem_k_scale + local_pos * head_scale_bytes;
        unsigned char* dst_vs = smem_v_scale + local_pos * head_scale_bytes;
        unsigned int sa_ks = __cvta_generic_to_shared(dst_ks);
        unsigned int sa_vs = __cvta_generic_to_shared(dst_vs);

        if (abs_pos < tile_end_pos) {
            unsigned int lb = abs_pos / block_size;
            unsigned int bo = abs_pos % block_size;
            unsigned int pb = (unsigned int)block_table[lb];

            const unsigned char* k_blk = K_cache + (unsigned long long)pb * block_stride_bytes;
            const unsigned char* v_blk = V_cache + (unsigned long long)pb * block_stride_bytes;

            const void* gm_ks = (const void*)(k_blk + data_section_bytes
                                              + bo * token_scale_stride + kv_scale_base);
            const void* gm_vs = (const void*)(v_blk + data_section_bytes
                                              + bo * token_scale_stride + kv_scale_base);
#if HDIM == 256
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa_ks), "l"(gm_ks));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa_vs), "l"(gm_vs));
#elif HDIM == 128
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sa_ks), "l"(gm_ks));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sa_vs), "l"(gm_vs));
#else
            #error "Unsupported HDIM for fa2_issue_tile_loads"
#endif
        } else {
#if HDIM == 256
            *((uint4*)dst_ks) = make_uint4(0, 0, 0, 0);
            *((uint4*)dst_vs) = make_uint4(0, 0, 0, 0);
#elif HDIM == 128
            *((uint2*)dst_ks) = make_uint2(0, 0);
            *((uint2*)dst_vs) = make_uint2(0, 0);
#else
            #error "Unsupported HDIM for fa2_issue_tile_loads"
#endif
        }
    }
}

extern "C" __global__ void paged_decode_attn_kgamma_nvfp4_fa2(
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
    const unsigned int num_qtile,
    const int* __restrict__ kv_indirection,
    const int* __restrict__ kv_indir_base_ptr,
    const unsigned int kv_indir_stride
) {
    const unsigned int q_head  = blockIdx.x;
    const unsigned int tid     = threadIdx.x;
    const unsigned int warp_id = tid / WARP_SIZE;
    const unsigned int lane_id = tid % WARP_SIZE;

    if (q_head >= num_q_heads) return;
    if (num_qtile == 0 || num_qtile > QTILE_MAX) return;

    (void)kv_indirection; (void)kv_indir_base_ptr; (void)kv_indir_stride;
    (void)head_dim;
    (void)max_blocks_per_seq;

    // ---- E2M1 dequant LUT in shared memory ----
    __shared__ float e2m1_lut[16];
    // ---- KV tile staging in shared memory (double-buffered) ----
    // Layout per stage: [k_data | k_scale | v_data | v_scale]
    //   k_data:  FA2_TILE_N * HDIM/2  bytes  (4096 B)
    //   k_scale: FA2_TILE_N * HDIM/16 bytes  ( 512 B)
    //   v_data:  FA2_TILE_N * HDIM/2  bytes  (4096 B)
    //   v_scale: FA2_TILE_N * HDIM/16 bytes  ( 512 B)
    // Per-stage = 9216 B, × 2 stages = 18432 B.
    __shared__ __align__(16) unsigned char kv_smem
        [FA2_STAGES][2 * (FA2_KDATA_PER_TILE + FA2_KSCALE_PER_TILE)];

    if (tid < 16) {
        e2m1_lut[tid] = e2m1_lut_entry(tid);
    }
    __syncthreads();

    // ---- Per-stage SMEM section pointers (helper macros) ----
    #define K_DATA_PTR(stage)  (&kv_smem[stage][0])
    #define K_SCALE_PTR(stage) (&kv_smem[stage][FA2_KDATA_PER_TILE])
    #define V_DATA_PTR(stage)  (&kv_smem[stage][FA2_KDATA_PER_TILE + FA2_KSCALE_PER_TILE])
    #define V_SCALE_PTR(stage) (&kv_smem[stage][2*FA2_KDATA_PER_TILE + FA2_KSCALE_PER_TILE])

    // ---- Address arithmetic ----
    const unsigned int gqa_ratio       = num_q_heads / num_kv_heads;
    const unsigned int kv_head         = q_head / gqa_ratio;
    const unsigned int vec_offset_bf16 = lane_id * VEC_BF16;

    // SMEM-side dequant offsets: per-lane slice for the same HDIM partition the
    // dot product uses. Each lane reads VEC_BF16 (8) BF16-equivalent values, which
    // is VEC_BF16/2 = 4 bytes of E2M1 data and lane*VEC_BF16/NVFP4_GROUP_SIZE bytes
    // of scale offset.
    const unsigned int smem_data_lane_off  = lane_id * (VEC_BF16 / 2);  // 4
    const unsigned int smem_scale_lane_off = (lane_id * VEC_BF16) / NVFP4_GROUP_SIZE;  // 0 or 1

    const int* my_block_table = block_tables;

    // ---- Determine which queries this WARP owns (same round-robin as baseline) ----
    // NOTE: do NOT early-return when my_count == 0. The cooperative cp.async
    // tile loader and the per-tile __syncthreads() require ALL warps in the
    // CTA to execute the SAME number of iterations. A warp with my_count==0
    // still participates in tile loading (256 threads cooperate) and only
    // skips its slot-loop body. With QTILE=17 and NUM_WARPS=8 every warp
    // gets at least one query — but be safe for future configs.
    unsigned int my_qs[QPER_WARP_MAX];
    unsigned int my_count = 0;
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        unsigned int q = warp_id + (unsigned int)slot * NUM_WARPS;
        if (q < num_qtile) {
            my_qs[slot] = q;
            my_count++;
        } else {
            my_qs[slot] = 0;
        }
    }

    // ---- Load THIS WARP's Q-tile into per-lane registers (FOSCAR: fold inv_sqrt_d) ----
    float q_reg[QPER_WARP_MAX][VEC_BF16];
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        if ((unsigned int)slot < my_count) {
            unsigned int q = my_qs[slot];
            const unsigned int* q32 = (const unsigned int*)(Q
                + (unsigned long long)q * q_stride
                + (unsigned long long)q_head * HDIM
                + vec_offset_bf16);
            #pragma unroll
            for (int i = 0; i < VEC_U32; i++) {
                unpack2_bf16(q32[i], q_reg[slot][2*i], q_reg[slot][2*i + 1]);
                q_reg[slot][2*i]     *= inv_sqrt_d;
                q_reg[slot][2*i + 1] *= inv_sqrt_d;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < VEC_BF16; i++) q_reg[slot][i] = 0.0f;
        }
    }

    // Per-query softmax + output accumulators (registers).
    float m[QPER_WARP_MAX], l[QPER_WARP_MAX];
    float o_reg[QPER_WARP_MAX][VEC_BF16];
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        m[slot] = -1e30f;
        l[slot] = 0.0f;
        #pragma unroll
        for (int i = 0; i < VEC_BF16; i++) o_reg[slot][i] = 0.0f;
    }

    // Per-query causal cutoffs (warp-local).
    unsigned int my_sl[QPER_WARP_MAX];
    unsigned int warp_max_sl = 0;
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        my_sl[slot] = ((unsigned int)slot < my_count) ? (unsigned int)seq_lens[my_qs[slot]] : 0;
        if (my_sl[slot] > warp_max_sl) warp_max_sl = my_sl[slot];
    }
    // CTA-wide max_sl: cp.async pipeline + __syncthreads need all warps to
    // execute the SAME number of tile iterations. Each warp owns DIFFERENT
    // queries with DIFFERENT seq_lens, so warp-local max_sl values differ.
    // Reduce via shared memory so every warp sees the same num_tiles.
    __shared__ unsigned int cta_max_sl_smem;
    if (tid == 0) cta_max_sl_smem = 0;
    __syncthreads();
    // Each warp lane 0 contributes its warp's max via atomicMax.
    if (lane_id == 0 && warp_max_sl > 0) {
        atomicMax(&cta_max_sl_smem, warp_max_sl);
    }
    __syncthreads();
    const unsigned int max_sl = cta_max_sl_smem;

    if (max_sl == 0) {
        // Every query has seq_len 0 — skip compute, jump to output zeroing.
        // CTA-wide consistent so no sync issue.
        goto write_output;
    }

    {
    // ---- FA2-style pipelined tile loop ----
    // num_tiles = ceil(max_sl / FA2_TILE_N). Issue stage-0 first, then for each
    // tile compute (stage curr) while prefetching (stage next). All warps
    // iterate the SAME num_tiles because max_sl is CTA-wide.
    const unsigned int num_tiles = (max_sl + FA2_TILE_N - 1) / FA2_TILE_N;

    // ---- Stage 0 prefetch ----
    {
        unsigned int t0_start = 0;
        unsigned int t0_end   = (t0_start + FA2_TILE_N < max_sl) ? (t0_start + FA2_TILE_N) : max_sl;
        fa2_issue_tile_loads(
            K_DATA_PTR(0), K_SCALE_PTR(0), V_DATA_PTR(0), V_SCALE_PTR(0),
            K_cache, V_cache, my_block_table,
            t0_start, t0_end, block_size, kv_head, num_kv_heads,
            block_stride_bytes, data_section_bytes, tid);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    for (unsigned int tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        const unsigned int curr_stage = tile_idx % FA2_STAGES;
        const unsigned int next_tile  = tile_idx + 1;
        const unsigned int next_stage = next_tile % FA2_STAGES;

        // Prefetch next tile (if any) — overlaps with this tile's compute.
        if (next_tile < num_tiles) {
            unsigned int n_start = next_tile * FA2_TILE_N;
            unsigned int n_end   = (n_start + FA2_TILE_N < max_sl) ? (n_start + FA2_TILE_N) : max_sl;
            fa2_issue_tile_loads(
                K_DATA_PTR(next_stage), K_SCALE_PTR(next_stage),
                V_DATA_PTR(next_stage), V_SCALE_PTR(next_stage),
                K_cache, V_cache, my_block_table,
                n_start, n_end, block_size, kv_head, num_kv_heads,
                block_stride_bytes, data_section_bytes, tid);
            asm volatile("cp.async.commit_group;\n" ::);
            // Wait until only 1 group is in flight (i.e., current tile landed).
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            // Last tile: drain everything.
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        // ---- Compute on this tile from SMEM ----
        const unsigned int tile_start = tile_idx * FA2_TILE_N;
        const unsigned int tile_end_local =
            (tile_start + FA2_TILE_N < max_sl) ? FA2_TILE_N : (max_sl - tile_start);

        const unsigned char* k_data_smem  = K_DATA_PTR(curr_stage);
        const unsigned char* k_scale_smem = K_SCALE_PTR(curr_stage);
        const unsigned char* v_data_smem  = V_DATA_PTR(curr_stage);
        const unsigned char* v_scale_smem = V_SCALE_PTR(curr_stage);

        for (unsigned int local_pos = 0; local_pos < tile_end_local; local_pos++) {
            // Unpack raw LUT entries + group scales for THIS lane (FOSCAR: zero lut*gs muls).
            const unsigned char* kd =
                k_data_smem  + local_pos * (HDIM / 2) + smem_data_lane_off;
            const unsigned char* ks =
                k_scale_smem + local_pos * (HDIM / NVFP4_GROUP_SIZE) + smem_scale_lane_off;
            const unsigned char* vd =
                v_data_smem  + local_pos * (HDIM / 2) + smem_data_lane_off;
            const unsigned char* vs =
                v_scale_smem + local_pos * (HDIM / NVFP4_GROUP_SIZE) + smem_scale_lane_off;

            float k_raw[VEC_BF16], v_raw[VEC_BF16];
            float gs_k, gs_v;
            nvfp4_unpack_raw_local(kd, ks, e2m1_lut, k_raw, gs_k);
            nvfp4_unpack_raw_local(vd, vs, e2m1_lut, v_raw, gs_v);

            const unsigned int abs_pos = tile_start + local_pos;

            #pragma unroll
            for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
                if ((unsigned int)slot >= my_count) break;
                if (abs_pos >= my_sl[slot]) continue;  // causal mask

                kgamma_nvfp4_slot_step(
                    q_reg[slot], k_raw, gs_k, v_raw, gs_v,
                    m[slot], l[slot], o_reg[slot]
                );
            }
        }

        // Barrier before stage rotates (next iteration may write into curr_stage SMEM).
        __syncthreads();
    }
    }

write_output:
    // ---- Write outputs (each warp writes its own queries) ----
    #pragma unroll
    for (int slot = 0; slot < QPER_WARP_MAX; slot++) {
        if ((unsigned int)slot >= my_count) break;
        unsigned int q = my_qs[slot];
        float inv_l = (l[slot] > 0.0f) ? (1.0f / l[slot]) : 0.0f;
        unsigned int* o32 = (unsigned int*)(O
            + (unsigned long long)q * num_q_heads * HDIM
            + (unsigned long long)q_head * HDIM
            + vec_offset_bf16);
        #pragma unroll
        for (int i = 0; i < VEC_U32; i++) {
            float v0 = o_reg[slot][2*i]     * inv_l;
            float v1 = o_reg[slot][2*i + 1] * inv_l;
            unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v0));
            unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v1));
            o32[i] = lo | (hi << 16);
        }
    }

    #undef K_DATA_PTR
    #undef K_SCALE_PTR
    #undef V_DATA_PTR
    #undef V_SCALE_PTR
}

#if HDIM == 128
// ============================================================================
// Tensor-Core FlashDecoding-TC (m16n8k16) + Split-K — NVFP4 KV (HDIM=128)
// ============================================================================
//
// Designed for HDIM=128 high-GQA architectures (e.g. Muse-Glimmer-1.5-30B:
// 32 Q heads, 2 KV heads, GQA=16, 13 global + 39 sliding_window=2048 layers).
//
// At GQA=16 x K=16 = 256 queries per KV head, attention arithmetic intensity is
// ~910 FLOPs/byte (100% compute-bound on FP32 CUDA cores, ~2.9 TFLOP/s).
// Moving Q@K^T and P@V onto Blackwell BF16 Tensor Cores (`mma.sync.aligned.m16n8k16`)
// with software-pipelined cooperative NVFP4 dequant (1 group of 16 elems/thread)
// and register-resident online softmax achieves ~26x speedup over legacy
// `paged_decode_attn_nvfp4` (21.5 ms -> 0.83 ms per global layer at 130K).
//
// Key properties:
//   - SM121-safe manual A/B register loads (no `ldmatrix`, which misbehaves on GB10)
//   - Zero SMEM for Q and P (Q loaded once into 32 u32 regs; P packed in registers)
//   - 17.9 KB SMEM (`smem_K[32][136]` + `smem_V_T[128][36]`), 0 spills, 0 stack
//   - Full per-query `sliding_window` + causal mask with branchless interior tiles
//   - CUDA-graph-invariant Split-K (empty splits safely emit m=-1e30, l=0)
//   - Supports any `num_qtile` in 1..=32 and any `gqa_ratio >= 1`
//   - Reuses `paged_decode_attn_kgamma_reduce_nvfp4` unchanged.
//
// Grid:  (num_kv_heads * ceil(gqa_ratio * num_qtile / 128), num_splits, 1)
// Block: (256, 1, 1) = 8 warps x 32 lanes

#define TC_HDIM_PAD 136
#define TC_N_TILE 32
#define TC_V_T_PAD 36
#define TC_M_WARP 16
#define TC_M_CTA (NUM_WARPS * TC_M_WARP) // 128 queries per CTA

__device__ __forceinline__ unsigned int tc_pack_bf16x2(float a, float b) {
    unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(a));
    unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(b));
    return lo | (hi << 16);
}

extern "C" __global__ void __launch_bounds__(256) paged_decode_attn_kgamma_tc_splitk_nvfp4(
    const __nv_bfloat16* __restrict__ Q,          // [num_qtile, num_q_heads, 128] BF16
    const unsigned char* __restrict__ K_cache,
    const unsigned char* __restrict__ V_cache,
    float* __restrict__ workspace,                // [num_qtile, num_q_heads, num_splits, 130] F32
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const unsigned int max_blocks_per_seq,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const unsigned int block_size,
    const float inv_sqrt_d,
    const unsigned int num_splits,
    const unsigned int q_stride,
    const unsigned long long block_stride_bytes,
    const unsigned long long data_section_bytes,
    const unsigned int num_qtile,
    const unsigned int sliding_window
) {
    const unsigned int gqa_ratio = num_q_heads / num_kv_heads;
    const unsigned int total_m   = gqa_ratio * num_qtile;
    const unsigned int m_tiles_per_kv = (total_m + TC_M_CTA - 1u) / TC_M_CTA;
    const unsigned int kv_head   = blockIdx.x / m_tiles_per_kv;
    const unsigned int m_tile_id = blockIdx.x % m_tiles_per_kv;
    const unsigned int split_id  = blockIdx.y;

    const unsigned int tid       = threadIdx.x;
    const unsigned int warp_id   = tid >> 5;
    const unsigned int lane_id   = tid & 31u;
    const unsigned int group_id  = lane_id >> 2;  // 0..7
    const unsigned int tig       = lane_id & 3u;  // 0..3

    if (kv_head >= num_kv_heads || split_id >= num_splits || num_qtile == 0u || num_qtile > QTILE_MAX) return;
    (void)max_blocks_per_seq;
    (void)head_dim;

    __shared__ float e2m1_lut[16];
    __shared__ __align__(16) unsigned short smem_K[TC_N_TILE][TC_HDIM_PAD];
    __shared__ __align__(16) unsigned short smem_V_T[HDIM][TC_V_T_PAD];
    __shared__ unsigned int cta_min_win_smem;
    __shared__ unsigned int cta_max_sl_smem;

    if (tid < 16u) e2m1_lut[tid] = e2m1_lut_entry(tid);
    if (tid == 0u) {
        cta_min_win_smem = 0xFFFFFFFFu;
        cta_max_sl_smem  = 0u;
    }
    __syncthreads();

    const unsigned int m_base = m_tile_id * TC_M_CTA + warp_id * TC_M_WARP;
    const unsigned int m0_idx = m_base + group_id;
    const unsigned int m1_idx = m0_idx + 8u;
    const bool act0 = (m0_idx < total_m);
    const bool act1 = (m1_idx < total_m);

    const unsigned int q0_row = act0 ? (m0_idx / gqa_ratio) : 0u;
    const unsigned int h0_loc = act0 ? (m0_idx % gqa_ratio) : 0u;
    const unsigned int q1_row = act1 ? (m1_idx / gqa_ratio) : 0u;
    const unsigned int h1_loc = act1 ? (m1_idx % gqa_ratio) : 0u;
    const unsigned int qh0 = kv_head * gqa_ratio + h0_loc;
    const unsigned int qh1 = kv_head * gqa_ratio + h1_loc;

    const unsigned int sl0 = act0 ? (unsigned int)seq_lens[q0_row] : 0u;
    const unsigned int sl1 = act1 ? (unsigned int)seq_lens[q1_row] : 0u;
    const unsigned int win0 = (sliding_window > 0u && sl0 > sliding_window) ? (sl0 - sliding_window) : 0u;
    const unsigned int win1 = (sliding_window > 0u && sl1 > sliding_window) ? (sl1 - sliding_window) : 0u;

    if (tig == 0u) {
        if (act0 && sl0 > 0u) {
            atomicMin(&cta_min_win_smem, win0);
            atomicMax(&cta_max_sl_smem, sl0);
        }
        if (act1 && sl1 > 0u) {
            atomicMin(&cta_min_win_smem, win1);
            atomicMax(&cta_max_sl_smem, sl1);
        }
    }
    __syncthreads();

    unsigned int q_frag[8][4];
    const unsigned short* q_ptr0 = act0
        ? (const unsigned short*)(Q + (unsigned long long)q0_row * q_stride + (unsigned long long)qh0 * 128u)
        : nullptr;
    const unsigned short* q_ptr1 = act1
        ? (const unsigned short*)(Q + (unsigned long long)q1_row * q_stride + (unsigned long long)qh1 * 128u)
        : nullptr;

    #pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        unsigned int c0 = (unsigned int)ks * 16u + tig * 2u;
        unsigned int c1 = c0 + 8u;
        if (act0) {
            q_frag[ks][0] = *(const unsigned int*)&q_ptr0[c0];
            q_frag[ks][2] = *(const unsigned int*)&q_ptr0[c1];
        } else {
            q_frag[ks][0] = 0u;
            q_frag[ks][2] = 0u;
        }
        if (act1) {
            q_frag[ks][1] = *(const unsigned int*)&q_ptr1[c0];
            q_frag[ks][3] = *(const unsigned int*)&q_ptr1[c1];
        } else {
            q_frag[ks][1] = 0u;
            q_frag[ks][3] = 0u;
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; dt++) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m_r0 = -1e30f, l_r0 = 0.0f;
    float m_r1 = -1e30f, l_r1 = 0.0f;

    const unsigned int cta_min_win = cta_min_win_smem;
    const unsigned int cta_max_sl  = cta_max_sl_smem;
    if (cta_max_sl == 0u || cta_min_win >= cta_max_sl) {
        goto write_partials;
    }

    {
        const unsigned int attended = cta_max_sl - cta_min_win;
        const unsigned int split_size = (attended + num_splits - 1u) / num_splits;
        const unsigned int kv_start = cta_min_win + split_id * split_size;
        const unsigned int kv_end_raw = kv_start + split_size;
        const unsigned int kv_end = (kv_end_raw < cta_max_sl) ? kv_end_raw : cta_max_sl;
        if (kv_start >= kv_end) {
            goto write_partials;
        }

        const unsigned int num_tiles = (kv_end - kv_start + TC_N_TILE - 1u) / TC_N_TILE;

        // 32 tokens x 8 NVFP4 groups of 16 elements = 256 groups -> 1 group per thread.
        const unsigned int ld_pos = tid >> 3;  // 0..31
        const unsigned int ld_grp = tid & 7u;  // 0..7
        const unsigned int token_data_stride  = num_kv_heads * 64u;
        const unsigned int token_scale_stride = num_kv_heads * 8u;
        const unsigned int kv_data_off  = kv_head * 64u + ld_grp * 8u;
        const unsigned int kv_scale_off = kv_head * 8u  + ld_grp;

        auto load_raw_nvfp4 = [&](unsigned int tile_start_pos, uint2& k_pk, uint2& v_pk,
                                  unsigned char& k_sc, unsigned char& v_sc) {
            unsigned int abs_pos = tile_start_pos + ld_pos;
            if (abs_pos < kv_end) {
                unsigned int lb = abs_pos / block_size;
                unsigned int bo = abs_pos % block_size;
                unsigned int pb = (unsigned int)block_tables[lb];
                const unsigned char* k_blk = K_cache + (unsigned long long)pb * block_stride_bytes;
                const unsigned char* v_blk = V_cache + (unsigned long long)pb * block_stride_bytes;
                k_pk = *(const uint2*)(k_blk + bo * token_data_stride + kv_data_off);
                v_pk = *(const uint2*)(v_blk + bo * token_data_stride + kv_data_off);
                k_sc = *(k_blk + data_section_bytes + bo * token_scale_stride + kv_scale_off);
                v_sc = *(v_blk + data_section_bytes + bo * token_scale_stride + kv_scale_off);
            } else {
                k_pk = make_uint2(0u, 0u);
                v_pk = make_uint2(0u, 0u);
                k_sc = 0u;
                v_sc = 0u;
            }
        };

        auto dequant_to_smem = [&](uint2 k_pk, uint2 v_pk, unsigned char k_sc, unsigned char v_sc) {
            float gs_k = fp8e4m3_to_f32((__nv_fp8_storage_t)k_sc);
            float gs_v = fp8e4m3_to_f32((__nv_fp8_storage_t)v_sc);
            unsigned int d_base = ld_grp * 16u;
            unsigned int* k_dst32 = (unsigned int*)&smem_K[ld_pos][d_base];
            unsigned int k_words[2] = {k_pk.x, k_pk.y};
            unsigned int v_words[2] = {v_pk.x, v_pk.y};

            #pragma unroll
            for (int w = 0; w < 2; w++) {
                unsigned int kw = k_words[w];
                unsigned int vw = v_words[w];
                #pragma unroll
                for (int pair = 0; pair < 4; pair++) {
                    unsigned int shift = (unsigned int)(pair * 8);
                    float kv0 = e2m1_lut[(kw >> shift)       & 0xFu] * gs_k;
                    float kv1 = e2m1_lut[(kw >> (shift + 4)) & 0xFu] * gs_k;
                    k_dst32[w * 4 + pair] = tc_pack_bf16x2(kv0, kv1);

                    float vv0 = e2m1_lut[(vw >> shift)       & 0xFu] * gs_v;
                    float vv1 = e2m1_lut[(vw >> (shift + 4)) & 0xFu] * gs_v;
                    unsigned int d0 = d_base + (unsigned int)(w * 8 + pair * 2);
                    smem_V_T[d0][ld_pos]      = __bfloat16_as_ushort(__float2bfloat16(vv0));
                    smem_V_T[d0 + 1u][ld_pos] = __bfloat16_as_ushort(__float2bfloat16(vv1));
                }
            }
        };

        uint2 cur_k, cur_v, nxt_k, nxt_v;
        unsigned char cur_ks, cur_vs, nxt_ks, nxt_vs;
        load_raw_nvfp4(kv_start, cur_k, cur_v, cur_ks, cur_vs);

        for (unsigned int tile_idx = 0u; tile_idx < num_tiles; tile_idx++) {
            const unsigned int tile_start = kv_start + tile_idx * TC_N_TILE;
            const unsigned int tile_len =
                (tile_start + TC_N_TILE <= kv_end) ? TC_N_TILE : (kv_end - tile_start);

            dequant_to_smem(cur_k, cur_v, cur_ks, cur_vs);

            if (tile_idx + 1u < num_tiles) {
                load_raw_nvfp4(tile_start + TC_N_TILE, nxt_k, nxt_v, nxt_ks, nxt_vs);
            }
            __syncthreads();

            float acc_s[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                acc_s[nt][0] = 0.0f; acc_s[nt][1] = 0.0f;
                acc_s[nt][2] = 0.0f; acc_s[nt][3] = 0.0f;
            }

            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                unsigned int k_base = (unsigned int)ks * 16u;
                unsigned int a0 = q_frag[ks][0];
                unsigned int a1 = q_frag[ks][1];
                unsigned int a2 = q_frag[ks][2];
                unsigned int a3 = q_frag[ks][3];
                unsigned int kc0 = k_base + tig * 2u;
                unsigned int kc1 = kc0 + 8u;
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    unsigned int n_row = (unsigned int)nt * 8u + group_id;
                    unsigned int b0 = *(const unsigned int*)&smem_K[n_row][kc0];
                    unsigned int b1 = *(const unsigned int*)&smem_K[n_row][kc1];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                        : "=f"(acc_s[nt][0]), "=f"(acc_s[nt][1]),
                          "=f"(acc_s[nt][2]), "=f"(acc_s[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0), "r"(b1),
                          "f"(acc_s[nt][0]), "f"(acc_s[nt][1]),
                          "f"(acc_s[nt][2]), "f"(acc_s[nt][3])
                    );
                }
            }

            const bool r0_unmasked = act0 && (sl0 > 0u) && (tile_start >= win0) && (tile_start + TC_N_TILE <= sl0) && (tile_len == TC_N_TILE);
            const bool r1_unmasked = act1 && (sl1 > 0u) && (tile_start >= win1) && (tile_start + TC_N_TILE <= sl1) && (tile_len == TC_N_TILE);

            if (r0_unmasked && r1_unmasked) {
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    acc_s[nt][0] *= inv_sqrt_d;
                    acc_s[nt][1] *= inv_sqrt_d;
                    acc_s[nt][2] *= inv_sqrt_d;
                    acc_s[nt][3] *= inv_sqrt_d;
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    acc_s[nt][0] *= inv_sqrt_d;
                    acc_s[nt][1] *= inv_sqrt_d;
                    acc_s[nt][2] *= inv_sqrt_d;
                    acc_s[nt][3] *= inv_sqrt_d;
                    unsigned int c0 = (unsigned int)nt * 8u + tig * 2u;
                    unsigned int c1 = c0 + 1u;
                    unsigned int p0 = tile_start + c0;
                    unsigned int p1 = tile_start + c1;
                    if (!act0 || c0 >= tile_len || p0 < win0 || p0 >= sl0) acc_s[nt][0] = -1e30f;
                    if (!act0 || c1 >= tile_len || p1 < win0 || p1 >= sl0) acc_s[nt][1] = -1e30f;
                    if (!act1 || c0 >= tile_len || p0 < win1 || p0 >= sl1) acc_s[nt][2] = -1e30f;
                    if (!act1 || c1 >= tile_len || p1 < win1 || p1 >= sl1) acc_s[nt][3] = -1e30f;
                }
            }

            float rmax0 = -1e30f, rmax1 = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                rmax0 = fmaxf(rmax0, fmaxf(acc_s[nt][0], acc_s[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(acc_s[nt][2], acc_s[nt][3]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

            const bool valid0 = (rmax0 > -1e29f);
            const bool valid1 = (rmax1 > -1e29f);

            if (valid0 && rmax0 > m_r0) {
                float exp_old0 = (m_r0 > -1e29f) ? __expf(m_r0 - rmax0) : 0.0f;
                l_r0 *= exp_old0;
                #pragma unroll
                for (int dt = 0; dt < 16; dt++) {
                    o_acc[dt][0] *= exp_old0;
                    o_acc[dt][1] *= exp_old0;
                }
                m_r0 = rmax0;
            }
            if (valid1 && rmax1 > m_r1) {
                float exp_old1 = (m_r1 > -1e29f) ? __expf(m_r1 - rmax1) : 0.0f;
                l_r1 *= exp_old1;
                #pragma unroll
                for (int dt = 0; dt < 16; dt++) {
                    o_acc[dt][2] *= exp_old1;
                    o_acc[dt][3] *= exp_old1;
                }
                m_r1 = rmax1;
            }

            unsigned int p_a[2][4];
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int kh = 0; kh < 2; kh++) {
                int nt0 = kh * 2;
                int nt1 = nt0 + 1;
                float p00 = (valid0 && acc_s[nt0][0] > -1e29f) ? __expf(acc_s[nt0][0] - m_r0) : 0.0f;
                float p01 = (valid0 && acc_s[nt0][1] > -1e29f) ? __expf(acc_s[nt0][1] - m_r0) : 0.0f;
                float p10 = (valid1 && acc_s[nt0][2] > -1e29f) ? __expf(acc_s[nt0][2] - m_r1) : 0.0f;
                float p11 = (valid1 && acc_s[nt0][3] > -1e29f) ? __expf(acc_s[nt0][3] - m_r1) : 0.0f;

                float p02 = (valid0 && acc_s[nt1][0] > -1e29f) ? __expf(acc_s[nt1][0] - m_r0) : 0.0f;
                float p03 = (valid0 && acc_s[nt1][1] > -1e29f) ? __expf(acc_s[nt1][1] - m_r0) : 0.0f;
                float p12 = (valid1 && acc_s[nt1][2] > -1e29f) ? __expf(acc_s[nt1][2] - m_r1) : 0.0f;
                float p13 = (valid1 && acc_s[nt1][3] > -1e29f) ? __expf(acc_s[nt1][3] - m_r1) : 0.0f;

                sum0 += p00 + p01 + p02 + p03;
                sum1 += p10 + p11 + p12 + p13;

                p_a[kh][0] = tc_pack_bf16x2(p00, p01);
                p_a[kh][1] = tc_pack_bf16x2(p10, p11);
                p_a[kh][2] = tc_pack_bf16x2(p02, p03);
                p_a[kh][3] = tc_pack_bf16x2(p12, p13);
            }
            sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
            sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
            sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
            sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
            l_r0 += sum0;
            l_r1 += sum1;

            #pragma unroll
            for (int kh = 0; kh < 2; kh++) {
                unsigned int k_off = (unsigned int)kh * 16u;
                unsigned int a0 = p_a[kh][0];
                unsigned int a1 = p_a[kh][1];
                unsigned int a2 = p_a[kh][2];
                unsigned int a3 = p_a[kh][3];
                unsigned int vk0 = k_off + tig * 2u;
                unsigned int vk1 = vk0 + 8u;
                #pragma unroll
                for (int dt = 0; dt < 16; dt++) {
                    unsigned int d_row = (unsigned int)dt * 8u + group_id;
                    unsigned int b0 = *(const unsigned int*)&smem_V_T[d_row][vk0];
                    unsigned int b1 = *(const unsigned int*)&smem_V_T[d_row][vk1];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                        : "=f"(o_acc[dt][0]), "=f"(o_acc[dt][1]),
                          "=f"(o_acc[dt][2]), "=f"(o_acc[dt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0), "r"(b1),
                          "f"(o_acc[dt][0]), "f"(o_acc[dt][1]),
                          "f"(o_acc[dt][2]), "f"(o_acc[dt][3])
                    );
                }
            }

            cur_k = nxt_k; cur_v = nxt_v; cur_ks = nxt_ks; cur_vs = nxt_vs;
            __syncthreads();
        }
    }

write_partials:
    const unsigned int ws_stride = 130u;
    if (act0) {
        float* ws0 = workspace
            + ((unsigned long long)q0_row * num_q_heads * num_splits
               + (unsigned long long)qh0 * num_splits
               + split_id) * ws_stride;
        #pragma unroll
        for (int dt = 0; dt < 16; dt++) {
            unsigned int col = (unsigned int)dt * 8u + tig * 2u;
            ws0[col]      = o_acc[dt][0];
            ws0[col + 1u] = o_acc[dt][1];
        }
        if (tig == 0u) {
            ws0[128u] = m_r0;
            ws0[129u] = l_r0;
        }
    }
    if (act1) {
        float* ws1 = workspace
            + ((unsigned long long)q1_row * num_q_heads * num_splits
               + (unsigned long long)qh1 * num_splits
               + split_id) * ws_stride;
        #pragma unroll
        for (int dt = 0; dt < 16; dt++) {
            unsigned int col = (unsigned int)dt * 8u + tig * 2u;
            ws1[col]      = o_acc[dt][2];
            ws1[col + 1u] = o_acc[dt][3];
        }
        if (tig == 0u) {
            ws1[128u] = m_r1;
            ws1[129u] = l_r1;
        }
    }
}
#endif  // HDIM == 128
