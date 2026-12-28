// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_bf16.h>
#include <math.h>

#define WARP_SIZE 32
#define NUM_WARPS 8
#ifndef HDIM
#define HDIM 256
#endif
#define VEC_BF16 (HDIM / WARP_SIZE)
#define VEC_U32 (VEC_BF16 / 2)
#define BC 2

__device__ __forceinline__ void unpack2_bf16_kg(
    unsigned int packed, float& a, float& b) {
    a = __bfloat162float(__ushort_as_bfloat16((unsigned short)(packed & 0xffff)));
    b = __bfloat162float(__ushort_as_bfloat16((unsigned short)(packed >> 16)));
}

extern "C" __global__ void paged_decode_attn_kgamma_bf16(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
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
    const unsigned long long cache_stride,
    const unsigned int num_qtile
) {
    const unsigned int q_head = blockIdx.x;
    const unsigned int global_warp = threadIdx.x / WARP_SIZE;
    const unsigned int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int group = global_warp / NUM_WARPS;
    const unsigned int warp_id = global_warp % NUM_WARPS;
    const unsigned int query = blockIdx.y * 2 + group;

    if (q_head >= num_q_heads || num_qtile < 8 || num_qtile > 32 || head_dim != HDIM) return;
    const bool active = query < num_qtile;
    const unsigned int seq_len = active ? (unsigned int)seq_lens[query] : 0u;
    const unsigned int gqa_ratio = num_q_heads / num_kv_heads;
    const unsigned int kv_head = q_head / gqa_ratio;
    const unsigned int vec_offset = lane_id * VEC_BF16;
    const unsigned long long token_stride = (unsigned long long)num_kv_heads * HDIM;
    const int* table = block_tables;

    const unsigned int* q32 = (const unsigned int*)(Q + (unsigned long long)(active ? query : 0u) * q_stride
        + (unsigned long long)q_head * HDIM + vec_offset);
    float qr[VEC_BF16];
    #pragma unroll
    for (int i = 0; i < VEC_U32; i++) unpack2_bf16_kg(q32[i], qr[2*i], qr[2*i+1]);

    unsigned int q0_len = (blockIdx.y * 2 < num_qtile) ? (unsigned int)seq_lens[blockIdx.y * 2] : 0u;
    unsigned int q1_len = (blockIdx.y * 2 + 1 < num_qtile) ? (unsigned int)seq_lens[blockIdx.y * 2 + 1] : 0u;
    unsigned int max_len = max(q0_len, q1_len);

    unsigned int chunk = (max_len + NUM_WARPS - 1) / NUM_WARPS;
    unsigned int begin = min(warp_id * chunk, max_len);
    unsigned int end = min(begin + chunk, max_len);
    float m = -1e30f, l = 0.0f, out[VEC_BF16];
    #pragma unroll
    for (int i = 0; i < VEC_BF16; i++) out[i] = 0.0f;

    unsigned int pos = begin;
    while (active && pos < end && pos < seq_len) {
        unsigned int logical = pos / block_size;
        unsigned int off = pos % block_size;
        unsigned int count = min(block_size - off, min(end, seq_len) - pos);
        unsigned int physical = (unsigned int)table[logical];
        const __nv_bfloat16* kb = K_cache + (unsigned long long)physical * cache_stride
            + (unsigned long long)off * token_stride + (unsigned long long)kv_head * HDIM;
        const __nv_bfloat16* vb = V_cache + (unsigned long long)physical * cache_stride
            + (unsigned long long)off * token_stride + (unsigned long long)kv_head * HDIM;
        unsigned int done = 0, aligned = (count / BC) * BC;
        for (; done < aligned; done += BC) {
            float scores[BC];
            bool valid[BC];
            #pragma unroll
            for (int b = 0; b < BC; b++) {
                valid[b] = (pos + done + (unsigned int)b < seq_len);
                if (valid[b]) {
                    const unsigned int* k = (const unsigned int*)(kb + (unsigned long long)(done + b) * token_stride + vec_offset);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VEC_U32; i++) {
                        float k0, k1;
                        unpack2_bf16_kg(k[i], k0, k1);
                        dot += qr[2*i] * k0 + qr[2*i+1] * k1;
                    }
                    #pragma unroll
                    for (int x = WARP_SIZE / 2; x > 0; x >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, x);
                    scores[b] = dot * inv_sqrt_d;
                } else {
                    scores[b] = -1e30f;
                }
            }
            float mn = m;
            #pragma unroll
            for (int b = 0; b < BC; b++) {
                if (valid[b]) mn = fmaxf(mn, scores[b]);
            }
            float eo = __expf(m - mn);
            l *= eo;
            #pragma unroll
            for (int i = 0; i < VEC_BF16; i++) out[i] *= eo;
            float ef[BC];
            #pragma unroll
            for (int b = 0; b < BC; b++) {
                if (valid[b]) {
                    ef[b] = __expf(scores[b] - mn);
                    l += ef[b];
                } else {
                    ef[b] = 0.0f;
                }
            }
            m = mn;
            #pragma unroll
            for (int b = 0; b < BC; b++) {
                if (valid[b]) {
                    const unsigned int* v = (const unsigned int*)(vb + (unsigned long long)(done + b) * token_stride + vec_offset);
                    #pragma unroll
                    for (int i = 0; i < VEC_U32; i++) {
                        float v0, v1;
                        unpack2_bf16_kg(v[i], v0, v1);
                        out[2*i]   += ef[b] * v0;
                        out[2*i+1] += ef[b] * v1;
                    }
                }
            }
        }
        for (; done < count; done++) {
            const unsigned int* k = (const unsigned int*)(kb + (unsigned long long)done * token_stride + vec_offset);
            const unsigned int* v = (const unsigned int*)(vb + (unsigned long long)done * token_stride + vec_offset);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < VEC_U32; i++) {
                float k0, k1;
                unpack2_bf16_kg(k[i], k0, k1);
                dot += qr[2*i] * k0 + qr[2*i+1] * k1;
            }
            #pragma unroll
            for (int x = WARP_SIZE / 2; x > 0; x >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, x);
            float score = dot * inv_sqrt_d, mn = fmaxf(m, score), eo = __expf(m - mn), en = __expf(score - mn);
            l = l * eo + en;
            #pragma unroll
            for (int i = 0; i < VEC_U32; i++) {
                float v0, v1;
                unpack2_bf16_kg(v[i], v0, v1);
                out[2*i]   = out[2*i] * eo + en * v0;
                out[2*i+1] = out[2*i+1] * eo + en * v1;
            }
            m = mn;
        }
        pos += count;
    }

    __shared__ float sm[2][NUM_WARPS], sl[2][NUM_WARPS], so[2][NUM_WARPS][HDIM];
    if (lane_id == 0) { sm[group][warp_id] = m; sl[group][warp_id] = l; }
    #pragma unroll
    for (int i = 0; i < VEC_BF16; i++) so[group][warp_id][vec_offset + i] = out[i];
    __syncthreads();

    #pragma unroll
    for (int stride = NUM_WARPS / 2; stride > 0; stride >>= 1) {
        if (warp_id < (unsigned int)stride) {
            unsigned int other = warp_id + stride;
            float lw = sl[group][other];
            if (lw > 0.0f) {
                float mw = sm[group][other], my_m = sm[group][warp_id], my_l = sl[group][warp_id];
                float mn = fmaxf(my_m, mw), sa = __expf(my_m - mn), sb = __expf(mw - mn);
                float new_l = my_l * sa + lw * sb;
                __syncwarp();
                if (lane_id == 0) {
                    sl[group][warp_id] = new_l;
                    sm[group][warp_id] = mn;
                }
                #pragma unroll
                for (int i = 0; i < VEC_BF16; i++) so[group][warp_id][vec_offset + i] =
                    so[group][warp_id][vec_offset + i] * sa + so[group][other][vec_offset + i] * sb;
            }
        }
        __syncthreads();
    }

    if (active && warp_id == 0) {
        float final_l = sl[group][0];
        float il = final_l > 0.0f ? 1.0f / final_l : 0.0f;
        unsigned int* o = (unsigned int*)(O + (unsigned long long)query * num_q_heads * HDIM + (unsigned long long)q_head * HDIM + vec_offset);
        #pragma unroll
        for (int i = 0; i < VEC_U32; i++) {
            unsigned int lo = __bfloat16_as_ushort(__float2bfloat16(so[group][0][vec_offset + 2*i] * il));
            unsigned int hi = __bfloat16_as_ushort(__float2bfloat16(so[group][0][vec_offset + 2*i + 1] * il));
            o[i] = lo | (hi << 16);
        }
    }
}

#if HDIM == 128
// ============================================================================
// Tensor-Core FlashDecoding-TC (m16n8k16) + Split-K — BF16 KV (HDIM=128)
// ============================================================================
//
// BF16 twin of `paged_decode_attn_kgamma_tc_splitk_nvfp4` for HDIM=128
// high-GQA architectures (e.g. Muse-Glimmer-1.5-30B global Layer 51 & boundary
// BF16 layers under `--kv-high-precision-layers 2`, plus full BF16 KV mode).
// Double-buffered `cp.async.cg 16 B` directly into `smem_K[2][32][136]` and
// `smem_V[2][32][136]` (34.8 KB SMEM, 0 spills, ~21x speedup at 130K).
//
// Grid:  (num_kv_heads * ceil(gqa_ratio * num_qtile / 128), num_splits, 1)
// Block: (256, 1, 1) = 8 warps x 32 lanes

#define BF16_TC_HDIM_PAD 136
#define BF16_TC_N_TILE 32
#define BF16_TC_M_WARP 16
#define BF16_TC_M_CTA (NUM_WARPS * BF16_TC_M_WARP) // 128 queries per CTA
#define BF16_TC_QTILE_MAX 32

__device__ __forceinline__ unsigned int bf16_tc_pack2(float a, float b) {
    unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(a));
    unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(b));
    return lo | (hi << 16);
}

extern "C" __global__ void __launch_bounds__(256) paged_decode_attn_kgamma_tc_splitk_bf16(
    const __nv_bfloat16* __restrict__ Q,          // [num_qtile, num_q_heads, 128] BF16
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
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
    const unsigned long long cache_stride,
    const unsigned int num_qtile,
    const unsigned int sliding_window
) {
    const unsigned int gqa_ratio = num_q_heads / num_kv_heads;
    const unsigned int total_m   = gqa_ratio * num_qtile;
    const unsigned int m_tiles_per_kv = (total_m + BF16_TC_M_CTA - 1u) / BF16_TC_M_CTA;
    const unsigned int kv_head   = blockIdx.x / m_tiles_per_kv;
    const unsigned int m_tile_id = blockIdx.x % m_tiles_per_kv;
    const unsigned int split_id  = blockIdx.y;

    const unsigned int tid       = threadIdx.x;
    const unsigned int warp_id   = tid >> 5;
    const unsigned int lane_id   = tid & 31u;
    const unsigned int group_id  = lane_id >> 2;
    const unsigned int tig       = lane_id & 3u;

    if (kv_head >= num_kv_heads || split_id >= num_splits || num_qtile == 0u || num_qtile > BF16_TC_QTILE_MAX) return;
    (void)max_blocks_per_seq;
    (void)head_dim;

    __shared__ __align__(16) unsigned short smem_K[2][BF16_TC_N_TILE][BF16_TC_HDIM_PAD];
    __shared__ __align__(16) unsigned short smem_V[2][BF16_TC_N_TILE][BF16_TC_HDIM_PAD];
    __shared__ unsigned int cta_min_win_smem;
    __shared__ unsigned int cta_max_sl_smem;

    if (tid == 0u) {
        cta_min_win_smem = 0xFFFFFFFFu;
        cta_max_sl_smem  = 0u;
    }
    __syncthreads();

    const unsigned int m_base = m_tile_id * BF16_TC_M_CTA + warp_id * BF16_TC_M_WARP;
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
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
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

        const unsigned int num_tiles = (kv_end - kv_start + BF16_TC_N_TILE - 1u) / BF16_TC_N_TILE;
        const unsigned long long token_stride_elems = (unsigned long long)num_kv_heads * 128ull;
        const unsigned long long kv_head_off_elems  = (unsigned long long)kv_head * 128ull;

        auto issue_bf16_tile = [&](unsigned int stage, unsigned int tile_start_pos) {
            #pragma unroll
            for (unsigned int idx = tid; idx < 512u; idx += 256u) {
                unsigned int lp  = idx >> 4;        // 0..31
                unsigned int chk = idx & 15u;       // 0..15
                unsigned int col = chk * 8u;        // 0..120
                unsigned int abs_pos = tile_start_pos + lp;
                unsigned short* dst_k = &smem_K[stage][lp][col];
                unsigned short* dst_v = &smem_V[stage][lp][col];
                if (abs_pos < kv_end) {
                    unsigned int lb = abs_pos / block_size;
                    unsigned int bo = abs_pos % block_size;
                    unsigned int pb = (unsigned int)block_tables[lb];
                    unsigned long long elem_off = (unsigned long long)pb * cache_stride
                        + (unsigned long long)bo * token_stride_elems
                        + kv_head_off_elems + col;
                    unsigned int sa_k = __cvta_generic_to_shared(dst_k);
                    unsigned int sa_v = __cvta_generic_to_shared(dst_v);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa_k), "l"(K_cache + elem_off));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa_v), "l"(V_cache + elem_off));
                } else {
                    *((uint4*)dst_k) = make_uint4(0u, 0u, 0u, 0u);
                    *((uint4*)dst_v) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        issue_bf16_tile(0u, kv_start);
        asm volatile("cp.async.commit_group;\n" ::);

        for (unsigned int tile_idx = 0u; tile_idx < num_tiles; tile_idx++) {
            const unsigned int curr = tile_idx & 1u;
            const unsigned int next = (tile_idx + 1u) & 1u;
            const unsigned int tile_start = kv_start + tile_idx * BF16_TC_N_TILE;
            const unsigned int tile_len =
                (tile_start + BF16_TC_N_TILE <= kv_end) ? BF16_TC_N_TILE : (kv_end - tile_start);

            if (tile_idx + 1u < num_tiles) {
                issue_bf16_tile(next, tile_start + BF16_TC_N_TILE);
                asm volatile("cp.async.commit_group;\n" ::);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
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
                    unsigned int b0 = *(const unsigned int*)&smem_K[curr][n_row][kc0];
                    unsigned int b1 = *(const unsigned int*)&smem_K[curr][n_row][kc1];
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

            const bool r0_unmasked = act0 && (sl0 > 0u) && (tile_start >= win0) && (tile_start + BF16_TC_N_TILE <= sl0) && (tile_len == BF16_TC_N_TILE);
            const bool r1_unmasked = act1 && (sl1 > 0u) && (tile_start >= win1) && (tile_start + BF16_TC_N_TILE <= sl1) && (tile_len == BF16_TC_N_TILE);

            if (r0_unmasked && r1_unmasked) {
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    acc_s[nt][0] *= inv_sqrt_d; acc_s[nt][1] *= inv_sqrt_d;
                    acc_s[nt][2] *= inv_sqrt_d; acc_s[nt][3] *= inv_sqrt_d;
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    acc_s[nt][0] *= inv_sqrt_d; acc_s[nt][1] *= inv_sqrt_d;
                    acc_s[nt][2] *= inv_sqrt_d; acc_s[nt][3] *= inv_sqrt_d;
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
                    o_acc[dt][0] *= exp_old0; o_acc[dt][1] *= exp_old0;
                }
                m_r0 = rmax0;
            }
            if (valid1 && rmax1 > m_r1) {
                float exp_old1 = (m_r1 > -1e29f) ? __expf(m_r1 - rmax1) : 0.0f;
                l_r1 *= exp_old1;
                #pragma unroll
                for (int dt = 0; dt < 16; dt++) {
                    o_acc[dt][2] *= exp_old1; o_acc[dt][3] *= exp_old1;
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
                p_a[kh][0] = bf16_tc_pack2(p00, p01);
                p_a[kh][1] = bf16_tc_pack2(p10, p11);
                p_a[kh][2] = bf16_tc_pack2(p02, p03);
                p_a[kh][3] = bf16_tc_pack2(p12, p13);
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
                unsigned int k0 = k_off + tig * 2u;
                unsigned int k1 = k0 + 8u;
                #pragma unroll
                for (int dt = 0; dt < 16; dt++) {
                    unsigned int d_col = (unsigned int)dt * 8u + group_id;
                    unsigned int b0 = ((unsigned int)smem_V[curr][k0 + 1u][d_col] << 16)
                                    | (unsigned int)smem_V[curr][k0][d_col];
                    unsigned int b1 = ((unsigned int)smem_V[curr][k1 + 1u][d_col] << 16)
                                    | (unsigned int)smem_V[curr][k1][d_col];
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

// Self-contained Split-K reduce for BF16 FlashDecoding-TC K=γ (HDIM=128).
// Grid: (num_q_heads, num_qtile, 1), Block: (32, 1, 1).
extern "C" __global__ void paged_decode_attn_kgamma_reduce_bf16(
    const float* __restrict__ workspace,
    __nv_bfloat16* __restrict__ O,
    const unsigned int num_q_heads,
    const unsigned int num_splits,
    const unsigned int num_qtile
) {
    const unsigned int q_head  = blockIdx.x;
    const unsigned int q       = blockIdx.y;
    const unsigned int lane_id = threadIdx.x;

    if (q_head >= num_q_heads) return;
    if (q >= num_qtile) return;

    const unsigned int vec_off = lane_id * 4u;
    const unsigned int ws_stride = 130u;
    const float* ws_base = workspace
        + ((unsigned long long)q * num_q_heads * num_splits
           + (unsigned long long)q_head * num_splits) * ws_stride;

    float m_acc = ws_base[128u];
    float l_acc = ws_base[129u];
    float o_acc[4];
    o_acc[0] = ws_base[vec_off + 0u];
    o_acc[1] = ws_base[vec_off + 1u];
    o_acc[2] = ws_base[vec_off + 2u];
    o_acc[3] = ws_base[vec_off + 3u];

    for (unsigned int s = 1u; s < num_splits; s++) {
        const float* ws = ws_base + (unsigned long long)s * ws_stride;
        float m_s = ws[128u];
        float l_s = ws[129u];
        if (l_s <= 0.0f) continue;
        if (l_acc <= 0.0f) {
            m_acc = m_s;
            l_acc = l_s;
            o_acc[0] = ws[vec_off + 0u];
            o_acc[1] = ws[vec_off + 1u];
            o_acc[2] = ws[vec_off + 2u];
            o_acc[3] = ws[vec_off + 3u];
            continue;
        }
        float m_new   = fmaxf(m_acc, m_s);
        float scale_a = __expf(m_acc - m_new);
        float scale_s = __expf(m_s   - m_new);
        o_acc[0] = o_acc[0] * scale_a + ws[vec_off + 0u] * scale_s;
        o_acc[1] = o_acc[1] * scale_a + ws[vec_off + 1u] * scale_s;
        o_acc[2] = o_acc[2] * scale_a + ws[vec_off + 2u] * scale_s;
        o_acc[3] = o_acc[3] * scale_a + ws[vec_off + 3u] * scale_s;
        l_acc = l_acc * scale_a + l_s * scale_s;
        m_acc = m_new;
    }

    float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    unsigned int* o32 = (unsigned int*)(O
        + (unsigned long long)q * num_q_heads * 128u
        + (unsigned long long)q_head * 128u
        + vec_off);
    unsigned int lo0 = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(o_acc[0] * inv_l));
    unsigned int hi0 = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(o_acc[1] * inv_l));
    unsigned int lo1 = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(o_acc[2] * inv_l));
    unsigned int hi1 = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(o_acc[3] * inv_l));
    o32[0] = lo0 | (hi0 << 16);
    o32[1] = lo1 | (hi1 << 16);
}
#endif  // HDIM == 128
