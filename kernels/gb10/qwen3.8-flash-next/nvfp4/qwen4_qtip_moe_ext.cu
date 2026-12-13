// SPDX-License-Identifier: AGPL-3.0-only
//
// Qwen3.8-Flash-Next (`H=2560, I=640, E=512, TOP_K=10`) Extended QTIP MoE Kernels:
//   - Theorem #4  : Per-expert variable-rate QTIP (`qwen4_qtip_stage{1,2}_varrate_m{8,16}`)
//   - Theorem #9  : Fused 32-lane warp tANS decode (`qwen4_qtip_stage{1,2}_tans_b{4..10}_m{8,16}`)
//   - Theorem #10 : Shared-centroid amortized MoE (`qwen4_qtip_centroid_*`, `qwen4_qtip_stage1_centroid_*`)
//   - Theorem #12 : Bennett 32B SMEM FP16 LUT MoE (`qwen4_qtip_stage{1,2}_bennett_b{3,4}_m{8,16}`)
//
// Zero dynamic SMEM, zero register spills on sm_121a, 100% CUDA-graph-capturable.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "../../common/tans_warp_decode.cuh"

namespace qwen4_qtip_ext {

static constexpr int H_DIM = 2560;
static constexpr int I_DIM = 640;
static constexpr int TOP_K = 10;
static constexpr int H_32 = H_DIM / 32;            // 80
static constexpr int K_BLKS_S1 = H_DIM / 16;       // 160
static constexpr int KWID_KBLKS_S1 = K_BLKS_S1 / 4;// 40
static constexpr int N_BURSTS_S1 = KWID_KBLKS_S1 / 2; // 20
static constexpr int G_DOWN_S2 = I_DIM / 16;       // 40
static constexpr int N_KTILES_S2 = G_DOWN_S2 / 8;  // 5 (each K-tile = 2 Had64 = 128 elems = 8 groups)
static constexpr int H_H2 = H_DIM / 2;             // 1280

__device__ __forceinline__ float qtip_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void atomic_max_pos_f32(float* addr, float val) {
    if (val > 0.0f) {
        atomicMax(reinterpret_cast<uint32_t*>(addr), __float_as_uint(val));
    }
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& b0, uint32_t& b1, const void* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void had64_warp(float& a, float& b, int lane) {
    const float t0 = a + b;
    const float t1 = a - b;
    a = t0;
    b = t1;
    #pragma unroll
    for (int o = 1; o <= 16; o <<= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, a, o);
        a = (lane & o) ? (oa - a) : (a + oa);
        const float ob = __shfl_xor_sync(0xffffffffu, b, o);
        b = (lane & o) ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

__device__ __forceinline__ uint32_t hash16(uint32_t s) {
    uint32_t h = (s & 0xFFFFu) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0xC2B2AE35u;
    return h;
}

__device__ __forceinline__ uint32_t decode_hyb2048_u32_lut4(
    uint32_t win, const uint32_t* __restrict__ sLUT4_u32, int bank_q
) {
    const uint32_t h = hash16(win);
    uint32_t w = sLUT4_u32[(((h >> 23) & 0xFFu) << 2) + bank_q];
    const uint32_t w_swp = __byte_perm(w, w, 0x1032u);
    w = (h & 0x00400000u) ? w_swp : w;
    w ^= (h & 0x80008000u);
    return w;
}

__device__ __forceinline__ __half2 u32_as_half2(uint32_t u) {
    union {
        uint32_t raw;
        __half2 h2;
    } cvt;
    cvt.raw = u;
    return cvt.h2;
}

// Dynamic bits_x2 store_row16 for Theorem #4 variable-rate experts (zero register spill).
__device__ __forceinline__ void store_row16_sW_varrate(
    const uint32_t* __restrict__ tile_u32,
    int bits_x2,
    int r,
    const uint32_t* __restrict__ sLUT4_u32,
    int bank_q,
    __half2* __restrict__ sW_row,
    int sw_lane
) {
    const int words = 4 * bits_x2;
    const int start_bit = (8 * r + 1) * bits_x2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < words) ? tile_u32[widx + 2] : 0u;
    const uint32_t w3 = (widx + 3 < words) ? tile_u32[widx + 3] : 0u;

    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    const uint32_t ex32 = __funnelshift_r(w2, w3, bsh);

    auto dec_at = [&](int bit_off) -> uint32_t {
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if (bit_off < 64) {
            win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
        } else {
            win = (ex32 >> (bit_off - 64)) & 0xFFFFu;
        }
        return decode_hyb2048_u32_lut4(win, sLUT4_u32, bank_q);
    };
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] = make_uint4(
        dec_at(0 * bits_x2), dec_at(1 * bits_x2), dec_at(2 * bits_x2), dec_at(3 * bits_x2));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] = make_uint4(
        dec_at(4 * bits_x2), dec_at(5 * bits_x2), dec_at(6 * bits_x2), dec_at(7 * bits_x2));
}

template <int BITS_X2>
__device__ __forceinline__ void store_row16_sW_lut4(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT4_u32,
    int bank_q,
    __half2* __restrict__ sW_row,
    int sw_lane
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;
    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 >= 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    auto dec_at = [&](int bit_off) -> uint32_t {
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if (bit_off < 64) {
            if constexpr (BITS_X2 >= 7) {
                win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
            } else {
                win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
            }
        } else {
            win = (ex32 >> (bit_off - 64)) & 0xFFFFu;
        }
        return decode_hyb2048_u32_lut4(win, sLUT4_u32, bank_q);
    };
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] = make_uint4(
        dec_at(0 * BITS_X2), dec_at(1 * BITS_X2), dec_at(2 * BITS_X2), dec_at(3 * BITS_X2));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] = make_uint4(
        dec_at(4 * BITS_X2), dec_at(5 * BITS_X2), dec_at(6 * BITS_X2), dec_at(7 * BITS_X2));
}

template <int BITS_X2>
__device__ __forceinline__ float dot_row16_f32_lut4(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT4_u32,
    int bank_q,
    const __half2* __restrict__ sx
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;
    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 >= 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bit_off = j * BITS_X2;
        uint32_t win;
        if (bit_off == 0) win = lo32 & 0xFFFFu;
        else if (bit_off < 32) win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        else if (bit_off < 64) {
            if constexpr (BITS_X2 >= 7) win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
            else win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
        } else {
            win = (ex32 >> (bit_off - 64)) & 0xFFFFu;
        }
        const uint32_t u = decode_hyb2048_u32_lut4(win, sLUT4_u32, bank_q);
        const float2 wf = __half22float2(u32_as_half2(u));
        const float2 xf = __half22float2(sx[j]);
        acc0 = fmaf(wf.x, xf.x, acc0);
        acc1 = fmaf(wf.y, xf.y, acc1);
    }
    return acc0 + acc1;
}

// ============================================================================
// Theorem #4: Per-Expert Variable-Rate Stage 1 & Stage 2 Bodies
// ============================================================================
template <int M_TILE>
__device__ __forceinline__ void stage1_varrate_body(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint8_t* __restrict__ W13_q_bytes,
    const uint64_t* __restrict__ W13_expert_offsets,
    const uint8_t* __restrict__ expert_bits_x2,
    const __half* __restrict__ W13_rs,
    const uint32_t* __restrict__ d_lut256,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,
    float* __restrict__ inter_amax,
    int I_r,
    int n_blks
) {
    const int aidx = blockIdx.y;
    if (aidx >= ld_cg_i32(num_active)) return;
    const int e = ld_cg_i32(active_exps + aidx);
    const int cnt = ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) return;
    const int off_base = ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.x;

    const int bits_x2 = static_cast<int>(expert_bits_x2[e]);
    const int u4_pair = 2 * bits_x2;
    const int burst_u4 = 2 * u4_pair;      // <= 40
    const int words_tile = 4 * bits_x2;

    const uint4* W13_q = reinterpret_cast<const uint4*>(W13_q_bytes + W13_expert_offsets[e]) +
                         (static_cast<int64_t>(n_blk) * K_BLKS_S1 + (threadIdx.x >> 5) * KWID_KBLKS_S1) * u4_pair;

    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    const int bank_q = lane & 3;

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    {
        const uint32_t lv0 = d_lut256[tid];
        const uint32_t lv1 = d_lut256[tid + 128];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv0, lv0, lv0, lv0);
        reinterpret_cast<uint4*>(sLUT4)[tid + 128] = make_uint4(lv1, lv1, lv1, lv1);
    }

    __shared__ int s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    alignas(16) __shared__ __half2 s_X[4][M_TILE][16];
    __shared__ uint4 s_B[4][40];
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);
    const __half2* X_had_w = X_had_h2 + kwid * (KWID_KBLKS_S1 * 8);
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        if (tid < nc) s_toks[tid] = ld_cg_i32(exp_toks + off_base + c0 + tid);
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_S1; ++burst) {
            const int x_off = burst * 16;
            if (lane < burst_u4) s_B[kwid][lane] = ld_cs_u4(W13_q + burst * burst_u4 + lane);
            if (lane + 32 < burst_u4) s_B[kwid][lane + 32] = ld_cs_u4(W13_q + burst * burst_u4 + lane + 32);
            {
                const int m = lane >> 2;
                const int c4 = lane & 3;
                const int dst_c4 = c4 ^ (m >> 1);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        const int mg = g * 8 + m;
                        const uint4 xv = (mg < nc)
                            ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[mg]) * H_H2 + x_off)[c4]
                            : make_uint4(0u, 0u, 0u, 0u);
                        reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4] = xv;
                    }
                }
            }
            __syncwarp();

            store_row16_sW_varrate(my_sB + tile_half * words_tile, bits_x2, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();

            store_row16_sW_varrate(my_sB + (2 + tile_half) * words_tile, bits_x2, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                const int xb_c1 = xb_c0 ^ 8;
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }

        const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        float* my_r = s_red + kwid * 256;

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                const int m_off = g * 8;
                const int m_cnt = min(8, nc - m_off);
                __syncthreads();
                my_r[(t4 * 2 + 0) * 32 + gid]      = acc0[g][0]; my_r[(t4 * 2 + 1) * 32 + gid]      = acc0[g][1];
                my_r[(t4 * 2 + 0) * 32 + gid + 8]  = acc0[g][2]; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = acc0[g][3];
                my_r[(t4 * 2 + 0) * 32 + 16 + gid] = acc1[g][0]; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = acc1[g][1];
                my_r[(t4 * 2 + 0) * 32 + 24 + gid] = acc1[g][2]; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = acc1[g][3];
                __syncthreads();
                const int c = tid >> 4;
                const int col = tid & 15;
                float y = 0.0f;
                if (c < m_cnt) {
                    const float rs_g = __half2float(W13_rs[rs_base + col]);
                    const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
                    const float sc_t = X_sc[s_toks[m_off + c]];
                    const float gv = (s_red[0 * 256 + c * 32 + col] + s_red[1 * 256 + c * 32 + col] +
                                      s_red[2 * 256 + c * 32 + col] + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                    const float uv = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                                      s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                    y = qtip_silu(gv) * uv;
                    inter_out[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] = y;
                }
                if (inter_amax != nullptr) {
                    float am = (c < m_cnt) ? fabsf(y) : 0.0f;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    if (c < m_cnt && col == 0) atomic_max_pos_f32(&inter_amax[off_base + c0 + m_off + c], am);
                }
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
}

template <int M_TILE>
__device__ __forceinline__ void stage2_varrate_body(
    const float* __restrict__ inter_in,
    const float* __restrict__ inter_amax,
    const uint8_t* __restrict__ W2_q_bytes,
    const uint64_t* __restrict__ W2_expert_offsets,
    const uint8_t* __restrict__ expert_bits_x2,
    const __half* __restrict__ W2_rs,
    const uint32_t* __restrict__ d_lut256,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16,
    int I_r
) {
    const int aidx = blockIdx.y;
    if (aidx >= ld_cg_i32(num_active)) return;
    const int e = ld_cg_i32(active_exps + aidx);
    const int cnt = ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) return;
    const int off_base = ld_cg_i32(active_offsets + aidx);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_blk = blockIdx.x * 4 + wid;
    const int h = h_blk * 32 + lane;

    const int bits_x2 = static_cast<int>(expert_bits_x2[e]);
    const int u4_pair = 2 * bits_x2;
    const int burst_u4 = 2 * u4_pair;
    const int words_tile = 4 * bits_x2;
    constexpr int HAD64_PER_KTILE = 2;
    constexpr int N_BURSTS_KT = 4;
    constexpr int K_TILE_E = 128;
    constexpr int K_TILE_H2 = 68;

    const uint4* W2_q = reinterpret_cast<const uint4*>(W2_q_bytes + W2_expert_offsets[e]) +
                        static_cast<int64_t>(h_blk) * G_DOWN_S2 * u4_pair;

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_I[M_TILE][K_TILE_H2];
    __shared__ float s_Isc[M_TILE];
    __shared__ int s_toks[M_TILE];
    __shared__ int s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    __shared__ uint4 s_B[4][40];

    const int bank_q = lane & 3;
    {
        const uint32_t lv0 = d_lut256[tid];
        const uint32_t lv1 = d_lut256[tid + 128];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv0, lv0, lv0, lv0);
        reinterpret_cast<uint4*>(sLUT4)[tid + 128] = make_uint4(lv1, lv1, lv1, lv1);
    }
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int sw_l = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        if (exp_wts != nullptr && tid < nc) {
            s_toks[tid]  = ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = ld_cg_f32(exp_wts   + off_base + c0 + tid);
        }
        if (inter_amax != nullptr) {
            if (tid < M_TILE) {
                s_Isc[tid] = (tid < nc) ? fmaxf(ld_cg_f32(inter_amax + off_base + c0 + tid) * (1.0f / 256.0f), 1e-6f) : 1.0f;
            }
        } else {
            for (int c = wid; c < nc; c += 4) {
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r;
                float am = 0.0f;
                for (int i = lane; i < I_r; i += 32) am = fmaxf(am, fabsf(ld_cg_f32(pin + i)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 256.0f), 1e-6f);
            }
            if (tid >= nc && tid < M_TILE) s_Isc[tid] = 1.0f;
        }
        const int pad_c = min(M_TILE, (nc + 7) & ~7);
        if (nc < pad_c) {
            for (int c = nc + wid; c < pad_c; c += 4) {
                if (lane < K_TILE_H2 / 4) reinterpret_cast<uint4*>(s_I[c])[lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES_S2; ++kt) {
            for (int c = wid; c < nc; c += 4) {
                const float inv = 1.0f / s_Isc[c];
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r + kt * K_TILE_E;
                #pragma unroll 1
                for (int hb = 0; hb < HAD64_PER_KTILE; ++hb) {
                    float a = ld_cg_f32(pin + hb * 64 + lane);
                    float b = ld_cg_f32(pin + hb * 64 + 32 + lane);
                    had64_warp(a, b, lane);
                    a *= inv; b *= inv;
                    const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                    const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                    if ((lane & 1) == 0) {
                        s_I[c][hb * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                        s_I[c][hb * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                    }
                }
            }
            __syncthreads();

            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                const int b_idx = b_base + b_loc;
                if (lane < burst_u4) s_B[wid][lane] = ld_cs_u4(W2_q + b_idx * burst_u4 + lane);
                if (lane + 32 < burst_u4) s_B[wid][lane + 32] = ld_cs_u4(W2_q + b_idx * burst_u4 + lane + 32);
                __syncwarp();

                store_row16_sW_varrate(my_sB + tile_half * words_tile, bits_x2, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col0 = b_loc * 16 + i_half_off;
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                            mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();

                store_row16_sW_varrate(my_sB + (2 + tile_half) * words_tile, bits_x2, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col1 = b_loc * 16 + i_half_off + 8;
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                            mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            }
            if (kt + 1 < N_KTILES_S2) __syncthreads();
        }

        float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * H_DIM + h]);

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                const int m_off = g * 8;
                const int m_cnt = min(8, nc - m_off);
                __syncwarp();
                s_out[(t4 * 2 + 0) * 32 + gid]      = acc0[g][0]; s_out[(t4 * 2 + 1) * 32 + gid]      = acc0[g][1];
                s_out[(t4 * 2 + 0) * 32 + gid + 8]  = acc0[g][2]; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = acc0[g][3];
                s_out[(t4 * 2 + 0) * 32 + 16 + gid] = acc1[g][0]; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = acc1[g][1];
                s_out[(t4 * 2 + 0) * 32 + 24 + gid] = acc1[g][2]; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = acc1[g][3];
                __syncwarp();
                if (exp_wts != nullptr) {
                    for (int c = 0; c < m_cnt; ++c) {
                        const int tok = s_toks[m_off + c];
                        const int slt = s_slots[m_off + c];
                        const float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c];
                        out_bf16[(static_cast<int64_t>(tok) * TOP_K + slt) * H_DIM + h] = __float2bfloat16_rn(val);
                    }
                } else {
                    for (int c = 0; c < m_cnt; ++c) {
                        const float val = s_out[c * 32 + lane] * row_sc * s_Isc[m_off + c];
                        out_bf16[static_cast<int64_t>(off_base + c0 + m_off + c) * H_DIM + h] = __float2bfloat16_rn(val);
                    }
                }
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
}

// ============================================================================
// Theorem #9: Fused 32-Lane Warp tANS Stage 1 & Stage 2 Bodies (8 KB SMEM LUT)
// ============================================================================
template <int BITS_X2, int M_TILE>
__device__ __forceinline__ void stage1_tans_tc_body(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint8_t* __restrict__ W13_tans,
    const uint32_t* __restrict__ W13_tans_offsets,
    const uint32_t* __restrict__ d_tans_table,
    const __half* __restrict__ W13_rs,
    const uint32_t* __restrict__ d_lut256,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,
    float* __restrict__ inter_amax,
    int I_r,
    int n_blks
) {
    const int aidx = blockIdx.y;
    if (aidx >= ld_cg_i32(num_active)) return;
    const int e = ld_cg_i32(active_exps + aidx);
    const int cnt = ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) return;
    const int off_base = ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.x;

    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    const int bank_q = lane & 3;

    alignas(16) __shared__ uint32_t sTans[qtip_tans::TANS_TABLE_LEN];
    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    qtip_tans::tans_load_table_128t(d_tans_table, sTans, tid);
    {
        const uint32_t lv0 = d_lut256[tid];
        const uint32_t lv1 = d_lut256[tid + 128];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv0, lv0, lv0, lv0);
        reinterpret_cast<uint4*>(sLUT4)[tid + 128] = make_uint4(lv1, lv1, lv1, lv1);
    }

    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = 2 * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int BYTES_PER_LANE = 2 * BITS_X2;

    const uint32_t tile_idx = static_cast<uint32_t>((e * n_blks + n_blk) * 4 + kwid);
    const uint8_t* tile_base = W13_tans + W13_tans_offsets[tile_idx];

    __shared__ int s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    alignas(16) __shared__ __half2 s_X[4][M_TILE][16];
    __shared__ uint4 s_B[4][BURST_U4];
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);
    const __half2* X_had_w = X_had_h2 + kwid * (KWID_KBLKS_S1 * 8);
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        if (tid < nc) s_toks[tid] = ld_cg_i32(exp_toks + off_base + c0 + tid);
        __syncthreads();

        qtip_tans::TansLaneReader reader = qtip_tans::tans_init_lane_reader(tile_base, lane);

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_S1; ++burst) {
            const int x_off = burst * 16;
            qtip_tans::tans_decode_burst_to_smem<BYTES_PER_LANE>(
                reader, sTans, reinterpret_cast<uint8_t*>(&s_B[kwid][0]), lane
            );
            {
                const int m = lane >> 2;
                const int c4 = lane & 3;
                const int dst_c4 = c4 ^ (m >> 1);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        const int mg = g * 8 + m;
                        const uint4 xv = (mg < nc)
                            ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[mg]) * H_H2 + x_off)[c4]
                            : make_uint4(0u, 0u, 0u, 0u);
                        reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4] = xv;
                    }
                }
            }
            __syncwarp();

            store_row16_sW_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();

            store_row16_sW_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                const int xb_c1 = xb_c0 ^ 8;
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }

        const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        float* my_r = s_red + kwid * 256;

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                const int m_off = g * 8;
                const int m_cnt = min(8, nc - m_off);
                __syncthreads();
                my_r[(t4 * 2 + 0) * 32 + gid]      = acc0[g][0]; my_r[(t4 * 2 + 1) * 32 + gid]      = acc0[g][1];
                my_r[(t4 * 2 + 0) * 32 + gid + 8]  = acc0[g][2]; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = acc0[g][3];
                my_r[(t4 * 2 + 0) * 32 + 16 + gid] = acc1[g][0]; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = acc1[g][1];
                my_r[(t4 * 2 + 0) * 32 + 24 + gid] = acc1[g][2]; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = acc1[g][3];
                __syncthreads();
                const int c = tid >> 4;
                const int col = tid & 15;
                float y = 0.0f;
                if (c < m_cnt) {
                    const float rs_g = __half2float(W13_rs[rs_base + col]);
                    const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
                    const float sc_t = X_sc[s_toks[m_off + c]];
                    const float gv = (s_red[0 * 256 + c * 32 + col] + s_red[1 * 256 + c * 32 + col] +
                                      s_red[2 * 256 + c * 32 + col] + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                    const float uv = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                                      s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                    y = qtip_silu(gv) * uv;
                    inter_out[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] = y;
                }
                if (inter_amax != nullptr) {
                    float am = (c < m_cnt) ? fabsf(y) : 0.0f;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    if (c < m_cnt && col == 0) atomic_max_pos_f32(&inter_amax[off_base + c0 + m_off + c], am);
                }
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
}

template <int BITS_X2, int M_TILE>
__device__ __forceinline__ void stage2_tans_tc_body(
    const float* __restrict__ inter_in,
    const float* __restrict__ inter_amax,
    const uint8_t* __restrict__ W2_tans,
    const uint32_t* __restrict__ W2_tans_offsets,
    const uint32_t* __restrict__ d_tans_table,
    const __half* __restrict__ W2_rs,
    const uint32_t* __restrict__ d_lut256,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16,
    int I_r
) {
    const int aidx = blockIdx.y;
    if (aidx >= ld_cg_i32(num_active)) return;
    const int e = ld_cg_i32(active_exps + aidx);
    const int cnt = ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) return;
    const int off_base = ld_cg_i32(active_offsets + aidx);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_blk = blockIdx.x * 4 + wid;
    const int h = h_blk * 32 + lane;

    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = 2 * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int BYTES_PER_LANE = 2 * BITS_X2;
    constexpr int HAD64_PER_KTILE = 2;
    constexpr int N_BURSTS_KT = 4;
    constexpr int K_TILE_E = 128;
    constexpr int K_TILE_H2 = 68;

    const uint32_t tile_idx = static_cast<uint32_t>(e * H_32 + h_blk);
    const uint8_t* tile_base = W2_tans + W2_tans_offsets[tile_idx];

    alignas(16) __shared__ uint32_t sTans[qtip_tans::TANS_TABLE_LEN];
    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_I[M_TILE][K_TILE_H2];
    __shared__ float s_Isc[M_TILE];
    __shared__ int s_toks[M_TILE];
    __shared__ int s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    __shared__ uint4 s_B[4][BURST_U4];

    qtip_tans::tans_load_table_128t(d_tans_table, sTans, tid);
    const int bank_q = lane & 3;
    {
        const uint32_t lv0 = d_lut256[tid];
        const uint32_t lv1 = d_lut256[tid + 128];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv0, lv0, lv0, lv0);
        reinterpret_cast<uint4*>(sLUT4)[tid + 128] = make_uint4(lv1, lv1, lv1, lv1);
    }
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int sw_l = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        if (exp_wts != nullptr && tid < nc) {
            s_toks[tid]  = ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = ld_cg_f32(exp_wts   + off_base + c0 + tid);
        }
        if (inter_amax != nullptr) {
            if (tid < M_TILE) {
                s_Isc[tid] = (tid < nc) ? fmaxf(ld_cg_f32(inter_amax + off_base + c0 + tid) * (1.0f / 256.0f), 1e-6f) : 1.0f;
            }
        } else {
            for (int c = wid; c < nc; c += 4) {
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r;
                float am = 0.0f;
                for (int i = lane; i < I_r; i += 32) am = fmaxf(am, fabsf(ld_cg_f32(pin + i)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 256.0f), 1e-6f);
            }
            if (tid >= nc && tid < M_TILE) s_Isc[tid] = 1.0f;
        }
        const int pad_c = min(M_TILE, (nc + 7) & ~7);
        if (nc < pad_c) {
            for (int c = nc + wid; c < pad_c; c += 4) {
                if (lane < K_TILE_H2 / 4) reinterpret_cast<uint4*>(s_I[c])[lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        qtip_tans::TansLaneReader reader = qtip_tans::tans_init_lane_reader(tile_base, lane);

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES_S2; ++kt) {
            for (int c = wid; c < nc; c += 4) {
                const float inv = 1.0f / s_Isc[c];
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r + kt * K_TILE_E;
                #pragma unroll 1
                for (int hb = 0; hb < HAD64_PER_KTILE; ++hb) {
                    float a = ld_cg_f32(pin + hb * 64 + lane);
                    float b = ld_cg_f32(pin + hb * 64 + 32 + lane);
                    had64_warp(a, b, lane);
                    a *= inv; b *= inv;
                    const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                    const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                    if ((lane & 1) == 0) {
                        s_I[c][hb * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                        s_I[c][hb * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                    }
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                qtip_tans::tans_decode_burst_to_smem<BYTES_PER_LANE>(
                    reader, sTans, reinterpret_cast<uint8_t*>(&s_B[wid][0]), lane
                );
                __syncwarp();

                store_row16_sW_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col0 = b_loc * 16 + i_half_off;
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                            mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();

                store_row16_sW_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col1 = b_loc * 16 + i_half_off + 8;
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                            mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            }
            if (kt + 1 < N_KTILES_S2) __syncthreads();
        }

        float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * H_DIM + h]);

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                const int m_off = g * 8;
                const int m_cnt = min(8, nc - m_off);
                __syncwarp();
                s_out[(t4 * 2 + 0) * 32 + gid]      = acc0[g][0]; s_out[(t4 * 2 + 1) * 32 + gid]      = acc0[g][1];
                s_out[(t4 * 2 + 0) * 32 + gid + 8]  = acc0[g][2]; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = acc0[g][3];
                s_out[(t4 * 2 + 0) * 32 + 16 + gid] = acc1[g][0]; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = acc1[g][1];
                s_out[(t4 * 2 + 0) * 32 + 24 + gid] = acc1[g][2]; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = acc1[g][3];
                __syncwarp();
                if (exp_wts != nullptr) {
                    for (int c = 0; c < m_cnt; ++c) {
                        const int tok = s_toks[m_off + c];
                        const int slt = s_slots[m_off + c];
                        const float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c];
                        out_bf16[(static_cast<int64_t>(tok) * TOP_K + slt) * H_DIM + h] = __float2bfloat16_rn(val);
                    }
                } else {
                    for (int c = 0; c < m_cnt; ++c) {
                        const float val = s_out[c * 32 + lane] * row_sc * s_Isc[m_off + c];
                        out_bf16[static_cast<int64_t>(off_base + c0 + m_off + c) * H_DIM + h] = __float2bfloat16_rn(val);
                    }
                }
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
}

// ============================================================================
// Theorem #10: Shared-Centroid Stage 1 Body (`y_base_w13` added before SwiGLU)
// ============================================================================
template <int BITS_X2, int M_TILE>
__device__ __forceinline__ void stage1_centroid_tc_body(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W13_q,
    const __half* __restrict__ W13_rs,
    const float* __restrict__ y_base_w13, // [M, 2 * I_r] float32 (gate then up)
    const uint32_t* __restrict__ d_lut256,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,
    float* __restrict__ inter_amax,
    int I_r,
    int n_blks
) {
    const int aidx = blockIdx.y;
    if (aidx >= ld_cg_i32(num_active)) return;
    const int e = ld_cg_i32(active_exps + aidx);
    const int cnt = ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) return;
    const int off_base = ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.x;

    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    const int bank_q = lane & 3;

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    {
        const uint32_t lv0 = d_lut256[tid];
        const uint32_t lv1 = d_lut256[tid + 128];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv0, lv0, lv0, lv0);
        reinterpret_cast<uint4*>(sLUT4)[tid + 128] = make_uint4(lv1, lv1, lv1, lv1);
    }

    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = 2 * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;

    W13_q += ((static_cast<int64_t>(e) * n_blks + n_blk) * K_BLKS_S1 + kwid * KWID_KBLKS_S1) * U4_PAIR;

    __shared__ int s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    alignas(16) __shared__ __half2 s_X[4][M_TILE][16];
    __shared__ uint4 s_B[4][BURST_U4];
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);
    const __half2* X_had_w = X_had_h2 + kwid * (KWID_KBLKS_S1 * 8);
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        if (tid < nc) s_toks[tid] = ld_cg_i32(exp_toks + off_base + c0 + tid);
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_S1; ++burst) {
            const int x_off = burst * 16;
            if (lane < BURST_U4) s_B[kwid][lane] = ld_cs_u4(W13_q + burst * BURST_U4 + lane);
            if constexpr (BURST_U4 > 32) {
                if (lane + 32 < BURST_U4) s_B[kwid][lane + 32] = ld_cs_u4(W13_q + burst * BURST_U4 + lane + 32);
            }
            {
                const int m = lane >> 2;
                const int c4 = lane & 3;
                const int dst_c4 = c4 ^ (m >> 1);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        const int mg = g * 8 + m;
                        const uint4 xv = (mg < nc)
                            ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[mg]) * H_H2 + x_off)[c4]
                            : make_uint4(0u, 0u, 0u, 0u);
                        reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4] = xv;
                    }
                }
            }
            __syncwarp();

            store_row16_sW_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();

            store_row16_sW_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                const int xb_c1 = xb_c0 ^ 8;
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }

        const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        float* my_r = s_red + kwid * 256;

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                const int m_off = g * 8;
                const int m_cnt = min(8, nc - m_off);
                __syncthreads();
                my_r[(t4 * 2 + 0) * 32 + gid]      = acc0[g][0]; my_r[(t4 * 2 + 1) * 32 + gid]      = acc0[g][1];
                my_r[(t4 * 2 + 0) * 32 + gid + 8]  = acc0[g][2]; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = acc0[g][3];
                my_r[(t4 * 2 + 0) * 32 + 16 + gid] = acc1[g][0]; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = acc1[g][1];
                my_r[(t4 * 2 + 0) * 32 + 24 + gid] = acc1[g][2]; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = acc1[g][3];
                __syncthreads();
                const int c = tid >> 4;
                const int col = tid & 15;
                float y = 0.0f;
                if (c < m_cnt) {
                    const int tok = s_toks[m_off + c];
                    const float rs_g = __half2float(W13_rs[rs_base + col]);
                    const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
                    const float sc_t = X_sc[tok];
                    const int64_t base_off = static_cast<int64_t>(tok) * (2 * I_r) + n_blk * 16 + col;
                    const float gv = y_base_w13[base_off] +
                                     (s_red[0 * 256 + c * 32 + col] + s_red[1 * 256 + c * 32 + col] +
                                      s_red[2 * 256 + c * 32 + col] + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                    const float uv = y_base_w13[base_off + I_r] +
                                     (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                                      s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                    y = qtip_silu(gv) * uv;
                    inter_out[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] = y;
                }
                if (inter_amax != nullptr) {
                    float am = (c < m_cnt) ? fabsf(y) : 0.0f;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    if (c < m_cnt && col == 0) atomic_max_pos_f32(&inter_amax[off_base + c0 + m_off + c], am);
                }
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
}

// ============================================================================
// Theorem #12: Bennett 32-Byte SMEM FP16 LUT MoE Bodies (`BITS` in {3, 4})
//   - `d_bennett_lut16`: [16] __half -> `__shared__ __half sCodebook[16]` (32 bytes)
//   - `BITS == 4`: 16x16 tile = 128 bytes (`U4_PAIR = 16`, `WORDS_TILE = 32`)
//   - `BITS == 3`: 16x16 tile = 96 bytes (`U4_PAIR = 12`, `WORDS_TILE = 24`)
// ============================================================================
template <int BITS>
__device__ __forceinline__ void store_row16_bennett_sW(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const __half* __restrict__ sCodebook,
    __half2* __restrict__ sW_row,
    int sw_lane
) {
    if constexpr (BITS == 4) {
        // 16 weights = 2 uint32_t (8 nibbles each)
        const uint32_t w0 = tile_u32[r * 2 + 0];
        const uint32_t w1 = tile_u32[r * 2 + 1];
        __half2 h2[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            h2[j] = __halves2half2(sCodebook[(w0 >> (8 * j)) & 0xFu], sCodebook[(w0 >> (8 * j + 4)) & 0xFu]);
            h2[4 + j] = __halves2half2(sCodebook[(w1 >> (8 * j)) & 0xFu], sCodebook[(w1 >> (8 * j + 4)) & 0xFu]);
        }
        reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] = *reinterpret_cast<const uint4*>(&h2[0]);
        reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] = *reinterpret_cast<const uint4*>(&h2[4]);
    } else {
        // BITS == 3: 16 weights = 6 bytes starting at tile_bytes + r * 6
        const uint8_t* p = reinterpret_cast<const uint8_t*>(tile_u32) + r * 6;
        const uint32_t lo24 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16);
        const uint32_t hi24 = static_cast<uint32_t>(p[3]) | (static_cast<uint32_t>(p[4]) << 8) | (static_cast<uint32_t>(p[5]) << 16);
        __half2 h2[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            h2[j] = __halves2half2(sCodebook[(lo24 >> (6 * j)) & 7u], sCodebook[(lo24 >> (6 * j + 3)) & 7u]);
            h2[4 + j] = __halves2half2(sCodebook[(hi24 >> (6 * j)) & 7u], sCodebook[(hi24 >> (6 * j + 3)) & 7u]);
        }
        reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] = *reinterpret_cast<const uint4*>(&h2[0]);
        reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] = *reinterpret_cast<const uint4*>(&h2[4]);
    }
}

template <int BITS, int M_TILE>
__device__ __forceinline__ void stage1_bennett_tc_body(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W13_q,
    const __half* __restrict__ W13_rs,
    const __half* __restrict__ d_bennett_lut16,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,
    float* __restrict__ inter_amax,
    int I_r,
    int n_blks
) {
    const int aidx = blockIdx.y;
    if (aidx >= ld_cg_i32(num_active)) return;
    const int e = ld_cg_i32(active_exps + aidx);
    const int cnt = ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) return;
    const int off_base = ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.x;

    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __half sCodebook[16]; // exact 32 bytes SMEM
    if (tid < 16) sCodebook[tid] = d_bennett_lut16[tid];

    constexpr int BITS_X2 = BITS * 2;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = 2 * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;

    W13_q += ((static_cast<int64_t>(e) * n_blks + n_blk) * K_BLKS_S1 + kwid * KWID_KBLKS_S1) * U4_PAIR;

    __shared__ int s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    alignas(16) __shared__ __half2 s_X[4][M_TILE][16];
    __shared__ uint4 s_B[4][BURST_U4];
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);
    const __half2* X_had_w = X_had_h2 + kwid * (KWID_KBLKS_S1 * 8);
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        if (tid < nc) s_toks[tid] = ld_cg_i32(exp_toks + off_base + c0 + tid);
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_S1; ++burst) {
            const int x_off = burst * 16;
            if (lane < BURST_U4) s_B[kwid][lane] = ld_cs_u4(W13_q + burst * BURST_U4 + lane);
            if constexpr (BURST_U4 > 32) {
                if (lane + 32 < BURST_U4) s_B[kwid][lane + 32] = ld_cs_u4(W13_q + burst * BURST_U4 + lane + 32);
            }
            {
                const int m = lane >> 2;
                const int c4 = lane & 3;
                const int dst_c4 = c4 ^ (m >> 1);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        const int mg = g * 8 + m;
                        const uint4 xv = (mg < nc)
                            ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[mg]) * H_H2 + x_off)[c4]
                            : make_uint4(0u, 0u, 0u, 0u);
                        reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4] = xv;
                    }
                }
            }
            __syncwarp();

            store_row16_bennett_sW<BITS>(my_sB + tile_half * WORDS_TILE, r_in_tile, sCodebook, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();

            store_row16_bennett_sW<BITS>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sCodebook, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                const int xb_c1 = xb_c0 ^ 8;
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }

        const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        float* my_r = s_red + kwid * 256;

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                const int m_off = g * 8;
                const int m_cnt = min(8, nc - m_off);
                __syncthreads();
                my_r[(t4 * 2 + 0) * 32 + gid]      = acc0[g][0]; my_r[(t4 * 2 + 1) * 32 + gid]      = acc0[g][1];
                my_r[(t4 * 2 + 0) * 32 + gid + 8]  = acc0[g][2]; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = acc0[g][3];
                my_r[(t4 * 2 + 0) * 32 + 16 + gid] = acc1[g][0]; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = acc1[g][1];
                my_r[(t4 * 2 + 0) * 32 + 24 + gid] = acc1[g][2]; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = acc1[g][3];
                __syncthreads();
                const int c = tid >> 4;
                const int col = tid & 15;
                float y = 0.0f;
                if (c < m_cnt) {
                    const float rs_g = __half2float(W13_rs[rs_base + col]);
                    const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
                    const float sc_t = X_sc[s_toks[m_off + c]];
                    const float gv = (s_red[0 * 256 + c * 32 + col] + s_red[1 * 256 + c * 32 + col] +
                                      s_red[2 * 256 + c * 32 + col] + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                    const float uv = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                                      s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                    y = qtip_silu(gv) * uv;
                    inter_out[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] = y;
                }
                if (inter_amax != nullptr) {
                    float am = (c < m_cnt) ? fabsf(y) : 0.0f;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    if (c < m_cnt && col == 0) atomic_max_pos_f32(&inter_amax[off_base + c0 + m_off + c], am);
                }
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
}

template <int BITS, int M_TILE>
__device__ __forceinline__ void stage2_bennett_tc_body(
    const float* __restrict__ inter_in,
    const float* __restrict__ inter_amax,
    const uint4* __restrict__ W2_q,
    const __half* __restrict__ W2_rs,
    const __half* __restrict__ d_bennett_lut16,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16,
    int I_r
) {
    const int aidx = blockIdx.y;
    if (aidx >= ld_cg_i32(num_active)) return;
    const int e = ld_cg_i32(active_exps + aidx);
    const int cnt = ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) return;
    const int off_base = ld_cg_i32(active_offsets + aidx);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_blk = blockIdx.x * 4 + wid;
    const int h = h_blk * 32 + lane;

    __shared__ __half sCodebook[16];
    if (tid < 16) sCodebook[tid] = d_bennett_lut16[tid];

    constexpr int BITS_X2 = BITS * 2;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = 2 * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int HAD64_PER_KTILE = 2;
    constexpr int N_BURSTS_KT = 4;
    constexpr int K_TILE_E = 128;
    constexpr int K_TILE_H2 = 68;

    W2_q += (static_cast<int64_t>(e) * H_32 + h_blk) * G_DOWN_S2 * U4_PAIR;

    alignas(16) __shared__ __half2 s_I[M_TILE][K_TILE_H2];
    __shared__ float s_Isc[M_TILE];
    __shared__ int s_toks[M_TILE];
    __shared__ int s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    __shared__ uint4 s_B[4][BURST_U4];
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int sw_l = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        if (exp_wts != nullptr && tid < nc) {
            s_toks[tid]  = ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = ld_cg_f32(exp_wts   + off_base + c0 + tid);
        }
        if (inter_amax != nullptr) {
            if (tid < M_TILE) {
                s_Isc[tid] = (tid < nc) ? fmaxf(ld_cg_f32(inter_amax + off_base + c0 + tid) * (1.0f / 256.0f), 1e-6f) : 1.0f;
            }
        } else {
            for (int c = wid; c < nc; c += 4) {
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r;
                float am = 0.0f;
                for (int i = lane; i < I_r; i += 32) am = fmaxf(am, fabsf(ld_cg_f32(pin + i)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 256.0f), 1e-6f);
            }
            if (tid >= nc && tid < M_TILE) s_Isc[tid] = 1.0f;
        }
        const int pad_c = min(M_TILE, (nc + 7) & ~7);
        if (nc < pad_c) {
            for (int c = nc + wid; c < pad_c; c += 4) {
                if (lane < K_TILE_H2 / 4) reinterpret_cast<uint4*>(s_I[c])[lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES_S2; ++kt) {
            for (int c = wid; c < nc; c += 4) {
                const float inv = 1.0f / s_Isc[c];
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r + kt * K_TILE_E;
                #pragma unroll 1
                for (int hb = 0; hb < HAD64_PER_KTILE; ++hb) {
                    float a = ld_cg_f32(pin + hb * 64 + lane);
                    float b = ld_cg_f32(pin + hb * 64 + 32 + lane);
                    had64_warp(a, b, lane);
                    a *= inv; b *= inv;
                    const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                    const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                    if ((lane & 1) == 0) {
                        s_I[c][hb * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                        s_I[c][hb * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                    }
                }
            }
            __syncthreads();

            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                const int b_idx = b_base + b_loc;
                if (lane < BURST_U4) s_B[wid][lane] = ld_cs_u4(W2_q + b_idx * BURST_U4 + lane);
                if constexpr (BURST_U4 > 32) {
                    if (lane + 32 < BURST_U4) s_B[wid][lane + 32] = ld_cs_u4(W2_q + b_idx * BURST_U4 + lane + 32);
                }
                __syncwarp();

                store_row16_bennett_sW<BITS>(my_sB + tile_half * WORDS_TILE, r_in_tile, sCodebook, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col0 = b_loc * 16 + i_half_off;
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                            mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();

                store_row16_bennett_sW<BITS>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sCodebook, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col1 = b_loc * 16 + i_half_off + 8;
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                            mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            }
            if (kt + 1 < N_KTILES_S2) __syncthreads();
        }

        float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * H_DIM + h]);

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                const int m_off = g * 8;
                const int m_cnt = min(8, nc - m_off);
                __syncwarp();
                s_out[(t4 * 2 + 0) * 32 + gid]      = acc0[g][0]; s_out[(t4 * 2 + 1) * 32 + gid]      = acc0[g][1];
                s_out[(t4 * 2 + 0) * 32 + gid + 8]  = acc0[g][2]; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = acc0[g][3];
                s_out[(t4 * 2 + 0) * 32 + 16 + gid] = acc1[g][0]; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = acc1[g][1];
                s_out[(t4 * 2 + 0) * 32 + 24 + gid] = acc1[g][2]; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = acc1[g][3];
                __syncwarp();
                if (exp_wts != nullptr) {
                    for (int c = 0; c < m_cnt; ++c) {
                        const int tok = s_toks[m_off + c];
                        const int slt = s_slots[m_off + c];
                        const float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c];
                        out_bf16[(static_cast<int64_t>(tok) * TOP_K + slt) * H_DIM + h] = __float2bfloat16_rn(val);
                    }
                } else {
                    for (int c = 0; c < m_cnt; ++c) {
                        const float val = s_out[c * 32 + lane] * row_sc * s_Isc[m_off + c];
                        out_bf16[static_cast<int64_t>(off_base + c0 + m_off + c) * H_DIM + h] = __float2bfloat16_rn(val);
                    }
                }
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
}

} // namespace qwen4_qtip_ext

// ============================================================================
// Exported Entry Points: Theorem #4 (Variable-Rate Per-Expert)
// ============================================================================
#define DEFINE_VARRATE_S1(M, MIN_B)                                                    \
extern "C" __global__ __launch_bounds__(128, MIN_B)                                    \
void qwen4_qtip_stage1_varrate_m##M(                                                   \
    const __half2* __restrict__ X_had_h2,                                              \
    const float* __restrict__ X_sc,                                                    \
    const uint8_t* __restrict__ W13_q_bytes,                                           \
    const uint64_t* __restrict__ W13_expert_offsets,                                   \
    const uint8_t* __restrict__ expert_bits_x2,                                        \
    const __half* __restrict__ W13_rs,                                                 \
    const uint32_t* __restrict__ d_lut256,                                             \
    const int32_t* __restrict__ active_exps,                                           \
    const int32_t* __restrict__ active_offsets,                                        \
    const int32_t* __restrict__ num_active,                                            \
    const int32_t* __restrict__ exp_counts,                                            \
    const int32_t* __restrict__ exp_toks,                                              \
    float* __restrict__ inter_out,                                                     \
    float* __restrict__ inter_amax,                                                    \
    int I_r,                                                                           \
    int n_blks                                                                         \
) {                                                                                    \
    qwen4_qtip_ext::stage1_varrate_body<M>(                                            \
        X_had_h2, X_sc, W13_q_bytes, W13_expert_offsets, expert_bits_x2,               \
        W13_rs, d_lut256, active_exps, active_offsets, num_active, exp_counts,         \
        exp_toks, inter_out, inter_amax, I_r, n_blks                                   \
    );                                                                                 \
}

#define DEFINE_VARRATE_S2(M, MIN_B)                                                    \
extern "C" __global__ __launch_bounds__(128, MIN_B)                                    \
void qwen4_qtip_stage2_varrate_m##M(                                                   \
    const float* __restrict__ inter_in,                                                \
    const float* __restrict__ inter_amax,                                              \
    const uint8_t* __restrict__ W2_q_bytes,                                            \
    const uint64_t* __restrict__ W2_expert_offsets,                                    \
    const uint8_t* __restrict__ expert_bits_x2,                                        \
    const __half* __restrict__ W2_rs,                                                  \
    const uint32_t* __restrict__ d_lut256,                                             \
    const int32_t* __restrict__ active_exps,                                           \
    const int32_t* __restrict__ active_offsets,                                        \
    const int32_t* __restrict__ num_active,                                            \
    const int32_t* __restrict__ exp_counts,                                            \
    const int32_t* __restrict__ exp_toks,                                              \
    const int32_t* __restrict__ exp_slots,                                             \
    const float* __restrict__ exp_wts,                                                 \
    __nv_bfloat16* __restrict__ out_bf16,                                              \
    int I_r                                                                            \
) {                                                                                    \
    qwen4_qtip_ext::stage2_varrate_body<M>(                                            \
        inter_in, inter_amax, W2_q_bytes, W2_expert_offsets, expert_bits_x2,           \
        W2_rs, d_lut256, active_exps, active_offsets, num_active, exp_counts,          \
        exp_toks, exp_slots, exp_wts, out_bf16, I_r                                    \
    );                                                                                 \
}

DEFINE_VARRATE_S1(8, 4)
DEFINE_VARRATE_S1(16, 4)
DEFINE_VARRATE_S2(8, 4)
DEFINE_VARRATE_S2(16, 4)
#undef DEFINE_VARRATE_S2
#undef DEFINE_VARRATE_S1

// ============================================================================
// Exported Entry Points: Theorem #9 (Fused Warp-Parallel tANS MoE)
// ============================================================================
#define DEFINE_TANS_S1(B, M, MIN_B)                                                    \
extern "C" __global__ __launch_bounds__(128, MIN_B)                                    \
void qwen4_qtip_stage1_tans_b##B##_m##M(                                               \
    const __half2* __restrict__ X_had_h2,                                              \
    const float* __restrict__ X_sc,                                                    \
    const uint8_t* __restrict__ W13_tans,                                              \
    const uint32_t* __restrict__ W13_tans_offsets,                                     \
    const uint32_t* __restrict__ d_tans_table,                                         \
    const __half* __restrict__ W13_rs,                                                 \
    const uint32_t* __restrict__ d_lut256,                                             \
    const int32_t* __restrict__ active_exps,                                           \
    const int32_t* __restrict__ active_offsets,                                        \
    const int32_t* __restrict__ num_active,                                            \
    const int32_t* __restrict__ exp_counts,                                            \
    const int32_t* __restrict__ exp_toks,                                              \
    float* __restrict__ inter_out,                                                     \
    float* __restrict__ inter_amax,                                                    \
    int I_r,                                                                           \
    int n_blks                                                                         \
) {                                                                                    \
    qwen4_qtip_ext::stage1_tans_tc_body<B, M>(                                         \
        X_had_h2, X_sc, W13_tans, W13_tans_offsets, d_tans_table, W13_rs, d_lut256,    \
        active_exps, active_offsets, num_active, exp_counts, exp_toks,                 \
        inter_out, inter_amax, I_r, n_blks                                             \
    );                                                                                 \
}

#define DEFINE_TANS_S2(B, M, MIN_B)                                                    \
extern "C" __global__ __launch_bounds__(128, MIN_B)                                    \
void qwen4_qtip_stage2_tans_b##B##_m##M(                                               \
    const float* __restrict__ inter_in,                                                \
    const float* __restrict__ inter_amax,                                              \
    const uint8_t* __restrict__ W2_tans,                                               \
    const uint32_t* __restrict__ W2_tans_offsets,                                      \
    const uint32_t* __restrict__ d_tans_table,                                         \
    const __half* __restrict__ W2_rs,                                                  \
    const uint32_t* __restrict__ d_lut256,                                             \
    const int32_t* __restrict__ active_exps,                                           \
    const int32_t* __restrict__ active_offsets,                                        \
    const int32_t* __restrict__ num_active,                                            \
    const int32_t* __restrict__ exp_counts,                                            \
    const int32_t* __restrict__ exp_toks,                                              \
    const int32_t* __restrict__ exp_slots,                                             \
    const float* __restrict__ exp_wts,                                                 \
    __nv_bfloat16* __restrict__ out_bf16,                                              \
    int I_r                                                                            \
) {                                                                                    \
    qwen4_qtip_ext::stage2_tans_tc_body<B, M>(                                         \
        inter_in, inter_amax, W2_tans, W2_tans_offsets, d_tans_table, W2_rs, d_lut256, \
        active_exps, active_offsets, num_active, exp_counts,                           \
        exp_toks, exp_slots, exp_wts, out_bf16, I_r                                    \
    );                                                                                 \
}

#define DEFINE_TANS_FOR_BITS(B)                                                        \
    DEFINE_TANS_S1(B, 8,  4)                                                           \
    DEFINE_TANS_S1(B, 16, 4)                                                           \
    DEFINE_TANS_S2(B, 8,  4)                                                           \
    DEFINE_TANS_S2(B, 16, 4)

DEFINE_TANS_FOR_BITS(4)
DEFINE_TANS_FOR_BITS(5)
DEFINE_TANS_FOR_BITS(6)
DEFINE_TANS_FOR_BITS(7)
DEFINE_TANS_FOR_BITS(8)
DEFINE_TANS_FOR_BITS(9)
DEFINE_TANS_FOR_BITS(10)

#undef DEFINE_TANS_FOR_BITS
#undef DEFINE_TANS_S2
#undef DEFINE_TANS_S1

// ============================================================================
// Exported Entry Points: Theorem #10 (Shared-Centroid Amortized MoE)
// ============================================================================
// Computes y_base_w13[M, 2 * I_r] = X[M, H_DIM] @ W13_centroid^T once per token.
// Grid: (2 * I_r, M, 1)  Block: (128, 1, 1)
extern "C" __global__ void qwen4_qtip_centroid_w13_bf16(
    const __nv_bfloat16* __restrict__ X,            // [M, H_DIM]
    const __nv_bfloat16* __restrict__ W13_centroid, // [2 * I_r, H_DIM]
    float* __restrict__ y_base_w13,                 // [M, 2 * I_r]
    int M,
    int I_r
) {
    const int row = blockIdx.x;
    const int m = blockIdx.y;
    if (row >= 2 * I_r || m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * qwen4_qtip_ext::H_DIM);
    const uint4* w4 = reinterpret_cast<const uint4*>(W13_centroid + static_cast<int64_t>(row) * qwen4_qtip_ext::H_DIM);
    float acc = 0.0f;
    for (int i = tid; i < (qwen4_qtip_ext::H_DIM >> 3); i += 128) {
        const uint4 xv = x4[i];
        const uint4 wv = w4[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xb[j]);
            const float2 wf = __bfloat1622float2(wb[j]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        y_base_w13[static_cast<int64_t>(m) * (2 * I_r) + row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

// Accumulates weighted intermediate z_bar[M, I_r] = sum_{p: tok[p]==m} exp_wts[p] * inter_in[p].
// Caller must zero z_bar[M * I_r] before launch.
// Grid: (total_picks, 1, 1)  Block: (128, 1, 1)
extern "C" __global__ void qwen4_qtip_centroid_w2_zsum_f32(
    const float* __restrict__ inter_in,  // [total_picks, I_r]
    const int32_t* __restrict__ exp_toks,// [total_picks]
    const float* __restrict__ exp_wts,   // [total_picks]
    float* __restrict__ z_bar,           // [M, I_r]
    int total_picks,
    int M,
    int I_r
) {
    const int p = blockIdx.x;
    if (p >= total_picks) return;
    const int tok = exp_toks[p];
    if (tok < 0 || tok >= M) return;
    const float wt = exp_wts[p];
    const float* src = inter_in + static_cast<int64_t>(p) * I_r;
    float* dst = z_bar + static_cast<int64_t>(tok) * I_r;
    for (int i = threadIdx.x; i < I_r; i += 128) {
        atomicAdd(&dst[i], wt * src[i]);
    }
}

// Adds W2_centroid[H_DIM, I_r] @ z_bar[M, I_r]^T once per token into out_bf16[M, H_DIM].
// Grid: (H_DIM, M, 1)  Block: (128, 1, 1)
extern "C" __global__ void qwen4_qtip_centroid_w2_add_bf16(
    const float* __restrict__ z_bar,               // [M, I_r]
    const __nv_bfloat16* __restrict__ W2_centroid, // [H_DIM, I_r]
    __nv_bfloat16* __restrict__ out_bf16,          // [M, H_DIM] (in/out)
    int M,
    int I_r
) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= qwen4_qtip_ext::H_DIM || m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* z_row = z_bar + static_cast<int64_t>(m) * I_r;
    const __nv_bfloat16* w_row = W2_centroid + static_cast<int64_t>(h) * I_r;
    float acc = 0.0f;
    for (int i = tid; i < I_r; i += 128) {
        acc = fmaf(z_row[i], __bfloat162float(w_row[i]), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        const int64_t o_idx = static_cast<int64_t>(m) * qwen4_qtip_ext::H_DIM + h;
        const float sum = __bfloat162float(out_bf16[o_idx]) + s_w[0] + s_w[1] + s_w[2] + s_w[3];
        out_bf16[o_idx] = __float2bfloat16_rn(sum);
    }
}

#define DEFINE_CENTROID_S1(B, M, MIN_B)                                                \
extern "C" __global__ __launch_bounds__(128, MIN_B)                                    \
void qwen4_qtip_stage1_centroid_b##B##_m##M(                                           \
    const __half2* __restrict__ X_had_h2,                                              \
    const float* __restrict__ X_sc,                                                    \
    const uint4* __restrict__ W13_q,                                                   \
    const __half* __restrict__ W13_rs,                                                 \
    const float* __restrict__ y_base_w13,                                              \
    const uint32_t* __restrict__ d_lut256,                                             \
    const int32_t* __restrict__ active_exps,                                           \
    const int32_t* __restrict__ active_offsets,                                        \
    const int32_t* __restrict__ num_active,                                            \
    const int32_t* __restrict__ exp_counts,                                            \
    const int32_t* __restrict__ exp_toks,                                              \
    float* __restrict__ inter_out,                                                     \
    float* __restrict__ inter_amax,                                                    \
    int I_r,                                                                           \
    int n_blks                                                                         \
) {                                                                                    \
    qwen4_qtip_ext::stage1_centroid_tc_body<B, M>(                                     \
        X_had_h2, X_sc, W13_q, W13_rs, y_base_w13, d_lut256,                           \
        active_exps, active_offsets, num_active, exp_counts, exp_toks,                 \
        inter_out, inter_amax, I_r, n_blks                                             \
    );                                                                                 \
}

DEFINE_CENTROID_S1(4, 8, 6)
DEFINE_CENTROID_S1(4, 16, 6)
DEFINE_CENTROID_S1(5, 8, 6)
DEFINE_CENTROID_S1(5, 16, 6)
DEFINE_CENTROID_S1(6, 8, 6)
DEFINE_CENTROID_S1(6, 16, 6)
DEFINE_CENTROID_S1(7, 8, 6)
DEFINE_CENTROID_S1(7, 16, 6)
DEFINE_CENTROID_S1(8, 8, 6)
DEFINE_CENTROID_S1(8, 16, 6)
#undef DEFINE_CENTROID_S1

// ============================================================================
// Exported Entry Points: Theorem #12 (Bennett 32B SMEM FP16 LUT MoE)
// ============================================================================
#define DEFINE_BENNETT_S1(BITS, M, MIN_B)                                              \
extern "C" __global__ __launch_bounds__(128, MIN_B)                                    \
void qwen4_qtip_stage1_bennett_b##BITS##_m##M(                                         \
    const __half2* __restrict__ X_had_h2,                                              \
    const float* __restrict__ X_sc,                                                    \
    const uint4* __restrict__ W13_q,                                                   \
    const __half* __restrict__ W13_rs,                                                 \
    const __half* __restrict__ d_bennett_lut16,                                        \
    const int32_t* __restrict__ active_exps,                                           \
    const int32_t* __restrict__ active_offsets,                                        \
    const int32_t* __restrict__ num_active,                                            \
    const int32_t* __restrict__ exp_counts,                                            \
    const int32_t* __restrict__ exp_toks,                                              \
    float* __restrict__ inter_out,                                                     \
    float* __restrict__ inter_amax,                                                    \
    int I_r,                                                                           \
    int n_blks                                                                         \
) {                                                                                    \
    qwen4_qtip_ext::stage1_bennett_tc_body<BITS, M>(                                   \
        X_had_h2, X_sc, W13_q, W13_rs, d_bennett_lut16,                                \
        active_exps, active_offsets, num_active, exp_counts, exp_toks,                 \
        inter_out, inter_amax, I_r, n_blks                                             \
    );                                                                                 \
}

#define DEFINE_BENNETT_S2(BITS, M, MIN_B)                                              \
extern "C" __global__ __launch_bounds__(128, MIN_B)                                    \
void qwen4_qtip_stage2_bennett_b##BITS##_m##M(                                         \
    const float* __restrict__ inter_in,                                                \
    const float* __restrict__ inter_amax,                                              \
    const uint4* __restrict__ W2_q,                                                    \
    const __half* __restrict__ W2_rs,                                                  \
    const __half* __restrict__ d_bennett_lut16,                                        \
    const int32_t* __restrict__ active_exps,                                           \
    const int32_t* __restrict__ active_offsets,                                        \
    const int32_t* __restrict__ num_active,                                            \
    const int32_t* __restrict__ exp_counts,                                            \
    const int32_t* __restrict__ exp_toks,                                              \
    const int32_t* __restrict__ exp_slots,                                             \
    const float* __restrict__ exp_wts,                                                 \
    __nv_bfloat16* __restrict__ out_bf16,                                              \
    int I_r                                                                            \
) {                                                                                    \
    qwen4_qtip_ext::stage2_bennett_tc_body<BITS, M>(                                   \
        inter_in, inter_amax, W2_q, W2_rs, d_bennett_lut16,                            \
        active_exps, active_offsets, num_active, exp_counts,                           \
        exp_toks, exp_slots, exp_wts, out_bf16, I_r                                    \
    );                                                                                 \
}

DEFINE_BENNETT_S1(3, 8, 6)
DEFINE_BENNETT_S1(3, 16, 6)
DEFINE_BENNETT_S1(4, 8, 6)
DEFINE_BENNETT_S1(4, 16, 6)
DEFINE_BENNETT_S2(3, 8, 6)
DEFINE_BENNETT_S2(3, 16, 6)
DEFINE_BENNETT_S2(4, 8, 6)
DEFINE_BENNETT_S2(4, 16, 6)
#undef DEFINE_BENNETT_S2
#undef DEFINE_BENNETT_S1
