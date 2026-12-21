// SPDX-License-Identifier: AGPL-3.0-only
// QTIP-APEX-V3 CUDA Encoder & PlaneU64V2 Reference Decoder (B in {1..7})
//
// Upgrades over V2 (qtip_apex_enc.cu):
//   1. Native B=1..7 factored 12-bit Viterbi (B=1 packs 1 uint2 = 8 B/row/128-blk).
//   2. Direct 16 KB bijective `lut4096_f16` (4096 x f16x2, zero hash collisions!).
//   3. Periodic FP16 baseline subtraction every 16 pairs in BOTH blk128 and row kernels
//      (prevents FP16 DP saturation / ULP underflow under high-skew Hessian weights).
//   4. 16-pair overlap lookahead across 128-block boundaries (runs 80 steps, commits
//      first 64 pairs, preserves exact state continuity at pair 63).
//   5. Direct QTIPA002 coalesced `PlaneU64V2` emission: uint2[N/32][K/128][B][32],
//      matching `fq15_ternary_moe.cu` (`fq15_apex2_*`) 100% bit-for-bit.
//   6. Fast C-exported `qtip_apex_v3_dequant_plane` using exact runtime `__funnelshift_r`
//      decode logic for bit-exact parity verification across B=1..7.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// ---------------------------------------------------------------------------
// LUT Unpacking (V3 Direct Bijective LUT4096 + Legacy V2 Hash Precompute)
// ---------------------------------------------------------------------------
extern "C" __global__ void qtip_v3_unpack_lut4096_k(
    const uint32_t* __restrict__ lut4096_h2,
    float2*         __restrict__ P_out)
{
    const int st = blockIdx.x * blockDim.x + threadIdx.x;
    if (st < 4096) {
        const uint32_t p = lut4096_h2[st];
        P_out[st] = __half22float2(*reinterpret_cast<const __half2*>(&p));
    }
}

__device__ __forceinline__ float2 qtip_v2_hash_dec12(uint32_t st12, const float2* __restrict__ s_lut256) {
    uint32_t h = (st12 & 0xFFFu) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0xC2B2AE35u;
    float2 v = s_lut256[(h >> 23) & 0xFFu];
    float a = (h & 0x00400000u) ? v.y : v.x;
    float b = (h & 0x00400000u) ? v.x : v.y;
    a = __uint_as_float(__float_as_uint(a) ^ ((h & 0x8000u) << 16));
    b = __uint_as_float(__float_as_uint(b) ^ (h & 0x80000000u));
    return make_float2(a, b);
}

extern "C" __global__ void qtip_v3_precompute_lut256_k(
    const uint32_t* __restrict__ lut256_h2,
    float2*         __restrict__ P_out,
    uint32_t*       __restrict__ lut4096_h2)
{
    __shared__ float2 s_lut[256];
    const int tid = threadIdx.x;
    if (tid < 256) {
        uint32_t p = lut256_h2[tid];
        s_lut[tid] = __half22float2(*reinterpret_cast<const __half2*>(&p));
    }
    __syncthreads();
    const int st = blockIdx.x * blockDim.x + tid;
    if (st < 4096) {
        float2 v = qtip_v2_hash_dec12((uint32_t)st, s_lut);
        P_out[st] = v;
        if (lut4096_h2) {
            __half2 h2 = __float22half2_rn(v);
            lut4096_h2[st] = *reinterpret_cast<const uint32_t*>(&h2);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Vectorized Helpers for Factored 12-Bit Viterbi (ALL B in {1..7})
// ---------------------------------------------------------------------------
static constexpr uint16_t APEX_INF_H = 0x7BFFu; // 65504.0f

__device__ __forceinline__ uint32_t apex_min2_u16(
    uint32_t best, uint32_t packed2, int k_base, int shift)
{
    best = min(best, ((packed2 & 0xFFFFu) << shift) | (uint32_t)(k_base));
    best = min(best, ((packed2 >> 16)     << shift) | (uint32_t)(k_base + 1));
    return best;
}

__device__ __forceinline__ uint32_t apex_min8_u16(
    uint32_t best, uint4 v, int k_base, int shift)
{
    best = apex_min2_u16(best, v.x, k_base + 0, shift);
    best = apex_min2_u16(best, v.y, k_base + 2, shift);
    best = apex_min2_u16(best, v.z, k_base + 4, shift);
    best = apex_min2_u16(best, v.w, k_base + 6, shift);
    return best;
}

// Preload the EXACT 16 codebook pairs (px[16], py[16]) owned by `tid` into registers ONCE!
template<int BITS>
__device__ __forceinline__ void apex_preload_p16(
    const float2* __restrict__ P_st,
    int tid,
    float (&px)[16],
    float (&py)[16])
{
    if constexpr (BITS == 1) {
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int low = (tid << 3) + q;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float2 w = P_st[(u << 11) | low];
                px[(q << 1) | u] = w.x;
                py[(q << 1) | u] = w.y;
            }
        }
    } else if constexpr (BITS == 2) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int low = (tid << 2) + q;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 w = P_st[(u << 10) | low];
                px[(q << 2) | u] = w.x;
                py[(q << 2) | u] = w.y;
            }
        }
    } else if constexpr (BITS == 3) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int low = (tid << 1) + q;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 w = P_st[(u << 9) | low];
                px[(q << 3) | u] = w.x;
                py[(q << 3) | u] = w.y;
            }
        }
    } else if constexpr (BITS == 4) {
        const int low = tid;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const float2 w = P_st[(u << 8) | low];
            px[u] = w.x;
            py[u] = w.y;
        }
    } else if constexpr (BITS == 5) {
        const int low = tid >> 1;
        const int part = tid & 1;
        #pragma unroll
        for (int u0 = 0; u0 < 16; ++u0) {
            const int u = (part << 4) + u0;
            const float2 w = P_st[(u << 7) | low];
            px[u0] = w.x;
            py[u0] = w.y;
        }
    } else if constexpr (BITS == 6) {
        const int low = tid >> 2;
        const int part = tid & 3;
        #pragma unroll
        for (int u0 = 0; u0 < 16; ++u0) {
            const int u = (part << 4) + u0;
            const float2 w = P_st[(u << 6) | low];
            px[u0] = w.x;
            py[u0] = w.y;
        }
    } else { // BITS == 7
        const int low = tid >> 3;
        const int part = tid & 7;
        #pragma unroll
        for (int u0 = 0; u0 < 16; ++u0) {
            const int u = (part << 4) + u0;
            const float2 w = P_st[(u << 5) | low];
            px[u0] = w.x;
            py[u0] = w.y;
        }
    }
}

// Single Viterbi trellis step using 2 x uint4 (LDS.128) predecessor loads + register px[16], py[16]!
template<int BITS>
__device__ __forceinline__ void apex_viterbi_step(
    const uint16_t* __restrict__ c_in,
    uint16_t*       __restrict__ c_out,
    uint8_t*        __restrict__ bt_row,
    int tid,
    float x0,
    float x1,
    float cw0,
    float cw1,
    const float (&px)[16],
    const float (&py)[16])
{
    // For ALL B in {1..7}, thread `tid` owns the exact 16 contiguous predecessors
    // c_in[tid*16 .. tid*16 + 15] -> 2 aligned uint4 (LDS.128) loads!
    const uint4* c_in4 = reinterpret_cast<const uint4*>(c_in);
    const uint4 v0 = c_in4[(tid << 1) + 0];
    const uint4 v1 = c_in4[(tid << 1) + 1];

    if constexpr (BITS == 1) {
        const uint32_t pairs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        uint8_t pb = 0u;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int low = (tid << 3) + q;
            const uint32_t best = apex_min2_u16(0xFFFFFFFFu, pairs[q], 0, 1);
            const uint16_t bc_u16 = (uint16_t)(best >> 1);
            pb |= (uint8_t)((best & 1u) << q);
            if (bc_u16 != APEX_INF_H) {
                const float bc = __half2float(__ushort_as_half(bc_u16));
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int idx = (q << 1) | u;
                    const float dx = x0 - px[idx], dy = x1 - py[idx];
                    const float nc = fmaf(cw1, dy * dy, fmaf(cw0, dx * dx, bc));
                    c_out[(u << 11) | low] = __half_as_ushort(__float2half_rn(fminf(nc, 65000.0f)));
                }
            } else {
                c_out[low] = APEX_INF_H;
                c_out[2048 | low] = APEX_INF_H;
            }
        }
        bt_row[tid] = pb;
    } else if constexpr (BITS == 2) {
        const uint32_t pairs_lo[4] = {v0.x, v0.z, v1.x, v1.z};
        const uint32_t pairs_hi[4] = {v0.y, v0.w, v1.y, v1.w};
        uint8_t pb = 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int low = (tid << 2) + q;
            uint32_t best = apex_min2_u16(0xFFFFFFFFu, pairs_lo[q], 0, 2);
            best = apex_min2_u16(best, pairs_hi[q], 2, 2);
            const uint16_t bc_u16 = (uint16_t)(best >> 2);
            pb |= (uint8_t)((best & 3u) << (2 * q));
            if (bc_u16 != APEX_INF_H) {
                const float bc = __half2float(__ushort_as_half(bc_u16));
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int idx = (q << 2) | u;
                    const float dx = x0 - px[idx], dy = x1 - py[idx];
                    const float nc = fmaf(cw1, dy * dy, fmaf(cw0, dx * dx, bc));
                    c_out[(u << 10) | low] = __half_as_ushort(__float2half_rn(fminf(nc, 65000.0f)));
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) c_out[(u << 10) | low] = APEX_INF_H;
            }
        }
        bt_row[tid] = pb;
    } else if constexpr (BITS == 3) {
        const uint4 vs[2] = {v0, v1};
        uint8_t pb = 0u;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int low = (tid << 1) + q;
            const uint32_t best = apex_min8_u16(0xFFFFFFFFu, vs[q], 0, 3);
            const uint16_t bc_u16 = (uint16_t)(best >> 3);
            pb |= (uint8_t)((best & 7u) << (3 * q));
            if (bc_u16 != APEX_INF_H) {
                const float bc = __half2float(__ushort_as_half(bc_u16));
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int idx = (q << 3) | u;
                    const float dx = x0 - px[idx], dy = x1 - py[idx];
                    const float nc = fmaf(cw1, dy * dy, fmaf(cw0, dx * dx, bc));
                    c_out[(u << 9) | low] = __half_as_ushort(__float2half_rn(fminf(nc, 65000.0f)));
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) c_out[(u << 9) | low] = APEX_INF_H;
            }
        }
        bt_row[tid] = pb;
    } else if constexpr (BITS == 4) {
        const int low = tid;
        uint32_t best = apex_min8_u16(0xFFFFFFFFu, v0, 0, 4);
        best = apex_min8_u16(best, v1, 8, 4);
        const uint16_t bc_u16 = (uint16_t)(best >> 4);
        bt_row[tid] = (uint8_t)(best & 15u);
        if (bc_u16 != APEX_INF_H) {
            const float bc = __half2float(__ushort_as_half(bc_u16));
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                const float dx = x0 - px[u], dy = x1 - py[u];
                const float nc = fmaf(cw1, dy * dy, fmaf(cw0, dx * dx, bc));
                c_out[(u << 8) | low] = __half_as_ushort(__float2half_rn(fminf(nc, 65000.0f)));
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 16; ++u) c_out[(u << 8) | low] = APEX_INF_H;
        }
    } else if constexpr (BITS == 5) {
        const int low = tid >> 1;
        const int part = tid & 1;
        const int k0 = part << 4;
        uint32_t best = apex_min8_u16(0xFFFFFFFFu, v0, k0, 5);
        best = apex_min8_u16(best, v1, k0 + 8, 5);
        best = min(best, __shfl_xor_sync(0xffffffffu, best, 1));
        const uint16_t bc_u16 = (uint16_t)(best >> 5);
        if (part == 0) bt_row[low] = (uint8_t)(best & 31u);
        if (bc_u16 != APEX_INF_H) {
            const float bc = __half2float(__ushort_as_half(bc_u16));
            #pragma unroll
            for (int u0 = 0; u0 < 16; ++u0) {
                const int u = k0 + u0;
                const float dx = x0 - px[u0], dy = x1 - py[u0];
                const float nc = fmaf(cw1, dy * dy, fmaf(cw0, dx * dx, bc));
                c_out[(u << 7) | low] = __half_as_ushort(__float2half_rn(fminf(nc, 65000.0f)));
            }
        } else {
            #pragma unroll
            for (int u0 = 0; u0 < 16; ++u0) c_out[((k0 + u0) << 7) | low] = APEX_INF_H;
        }
    } else if constexpr (BITS == 6) {
        const int low = tid >> 2;
        const int part = tid & 3;
        const int k0 = part << 4;
        uint32_t best = apex_min8_u16(0xFFFFFFFFu, v0, k0, 6);
        best = apex_min8_u16(best, v1, k0 + 8, 6);
        best = min(best, __shfl_xor_sync(0xffffffffu, best, 1));
        best = min(best, __shfl_xor_sync(0xffffffffu, best, 2));
        const uint16_t bc_u16 = (uint16_t)(best >> 6);
        if (part == 0) bt_row[low] = (uint8_t)(best & 63u);
        if (bc_u16 != APEX_INF_H) {
            const float bc = __half2float(__ushort_as_half(bc_u16));
            #pragma unroll
            for (int u0 = 0; u0 < 16; ++u0) {
                const int u = k0 + u0;
                const float dx = x0 - px[u0], dy = x1 - py[u0];
                const float nc = fmaf(cw1, dy * dy, fmaf(cw0, dx * dx, bc));
                c_out[(u << 6) | low] = __half_as_ushort(__float2half_rn(fminf(nc, 65000.0f)));
            }
        } else {
            #pragma unroll
            for (int u0 = 0; u0 < 16; ++u0) c_out[((k0 + u0) << 6) | low] = APEX_INF_H;
        }
    } else { // BITS == 7
        const int low = tid >> 3;
        const int part = tid & 7;
        const int k0 = part << 4;
        uint32_t best = apex_min8_u16(0xFFFFFFFFu, v0, k0, 7);
        best = apex_min8_u16(best, v1, k0 + 8, 7);
        best = min(best, __shfl_xor_sync(0xffffffffu, best, 1));
        best = min(best, __shfl_xor_sync(0xffffffffu, best, 2));
        best = min(best, __shfl_xor_sync(0xffffffffu, best, 4));
        const uint16_t bc_u16 = (uint16_t)(best >> 7);
        if (part == 0) bt_row[low] = (uint8_t)(best & 127u);
        if (bc_u16 != APEX_INF_H) {
            const float bc = __half2float(__ushort_as_half(bc_u16));
            #pragma unroll
            for (int u0 = 0; u0 < 16; ++u0) {
                const int u = k0 + u0;
                const float dx = x0 - px[u0], dy = x1 - py[u0];
                const float nc = fmaf(cw1, dy * dy, fmaf(cw0, dx * dx, bc));
                c_out[(u << 5) | low] = __half_as_ushort(__float2half_rn(fminf(nc, 65000.0f)));
            }
        } else {
            #pragma unroll
            for (int u0 = 0; u0 < 16; ++u0) c_out[((k0 + u0) << 5) | low] = APEX_INF_H;
        }
    }
}

// Vectorized 2 x uint4 argmin across all 4096 states -> returns ((min_cost_u16 << 12) | best_st) on tid==0.
__device__ __forceinline__ uint32_t apex_reduce_min_state(
    const uint16_t* __restrict__ c_in,
    uint32_t*       __restrict__ s_warp_best,
    int tid)
{
    const uint4* c4 = reinterpret_cast<const uint4*>(c_in);
    const int s0 = tid << 4;
    uint32_t my_best = apex_min8_u16(0xFFFFFFFFu, c4[(tid << 1) + 0], s0, 12);
    my_best = apex_min8_u16(my_best, c4[(tid << 1) + 1], s0 + 8, 12);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_best = min(my_best, __shfl_down_sync(0xffffffffu, my_best, off));
    }
    if ((tid & 31) == 0) s_warp_best[tid >> 5] = my_best;
    __syncthreads();
    if (tid == 0) {
        uint32_t gb = s_warp_best[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) gb = min(gb, s_warp_best[w]);
        return gb;
    }
    return 0xFFFFFFFFu;
}

// Subtract current min cost from all finite FP16 DP costs to prevent saturation/underflow.
__device__ __forceinline__ void apex_renorm_fp16_costs(
    uint16_t* c_in,
    uint32_t* s_warp_best,
    volatile float* s_cmin_ptr,
    int tid)
{
    const uint32_t gmin = apex_reduce_min_state(c_in, s_warp_best, tid);
    if (tid == 0) {
        const uint16_t m_u16 = (uint16_t)(gmin >> 12);
        *s_cmin_ptr = (m_u16 != APEX_INF_H) ? __half2float(__ushort_as_half(m_u16)) : 0.0f;
    }
    __syncthreads();
    const float cmin = *s_cmin_ptr;
    if (cmin > 0.0f) {
        const int s0 = tid << 4;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint16_t v = c_in[s0 + k];
            if (v != APEX_INF_H) {
                const float fv = fmaxf(__half2float(__ushort_as_half(v)) - cmin, 0.0f);
                c_in[s0 + k] = __half_as_ushort(__float2half_rn(fv));
            }
        }
    }
    __syncthreads();
}

template<int BITS>
__device__ __forceinline__ int apex_bt_prev_state(
    const uint8_t* __restrict__ bt_row,
    int st,
    uint8_t& u_out)
{
    constexpr int NU = 1 << BITS;
    constexpr int NLOW = 4096 / NU;
    constexpr int SHIFT = 12 - BITS;
    constexpr int LOW_MASK = NLOW - 1;
    u_out = (uint8_t)((st >> SHIFT) & (NU - 1));
    const int low = st & LOW_MASK;
    int bv = 0;
    if constexpr (BITS == 1) {
        const uint8_t pb = bt_row[low >> 3];
        bv = (pb >> (low & 7)) & 1;
    } else if constexpr (BITS == 2) {
        const uint8_t pb = bt_row[low >> 2];
        bv = (pb >> (2 * (low & 3))) & 3;
    } else if constexpr (BITS == 3) {
        const uint8_t pb = bt_row[low >> 1];
        bv = (pb >> (3 * (low & 1))) & 7;
    } else {
        bv = (int)bt_row[low];
    }
    return (low << BITS) | bv;
}

// Emit 8*BITS packed bytes for one (row, blk) into either:
//   - plane_layout != 0: QTIPA002 coalesced `uint2[N/32][n_blk][BITS][32]`
//   - plane_layout == 0: QTIPA001 row-major `uint8[N][n_blk][8*BITS]`
template<int BITS>
__device__ __forceinline__ void apex_emit_blk_bytes(
    const uint8_t (&blk_bytes)[8 * BITS],
    uint8_t* __restrict__ packed_out,
    int row,
    int blk,
    int n_blk,
    int plane_layout)
{
    if (plane_layout) {
        const int t32 = row >> 5;
        const int lane = row & 31;
        const uint2* src_u2 = reinterpret_cast<const uint2*>(blk_bytes);
        uint2* dst_u2 = reinterpret_cast<uint2*>(packed_out)
                        + (((size_t)t32 * (size_t)n_blk + (size_t)blk) * (size_t)BITS) * 32u
                        + (size_t)lane;
        #pragma unroll
        for (int p = 0; p < BITS; ++p) {
            dst_u2[(size_t)p * 32u] = src_u2[p];
        }
    } else {
        uint8_t* bp = packed_out + ((size_t)row * (size_t)n_blk + (size_t)blk) * (size_t)(8 * BITS);
        #pragma unroll
        for (int i = 0; i < 8 * BITS; ++i) {
            bp[i] = blk_bytes[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Block-128 Factored Viterbi V3 (for Block-128 Damped LDLQ, B=1..7)
//   - Periodic FP16 baseline subtraction every 16 pairs
//   - 0..16-pair overlap lookahead into next block (runs 64+la_pairs, commits 64)
//   - Direct QTIPA002 PlaneU64V2 (or QTIPA001 RowMajorV1) output
//   - Outputs `out_q_unit` so caller can compute exact full-H row_scale = (w H q^T)/(q H q^T)
// ---------------------------------------------------------------------------
template<int BITS>
__global__ void viterbi12_apex_v3_blk128_k(
    const float*  __restrict__ w_target,     // [N, 128]
    const float*  __restrict__ w_orig,       // [N, 128]
    const float*  __restrict__ w_lookahead,  // [N, 2*la_pairs] or nullptr
    const float*  __restrict__ cw_viterbi,   // [128]
    const float*  __restrict__ cw_lookahead, // [2*la_pairs] or nullptr
    const float*  __restrict__ cw_global,    // [128] or nullptr
    const float*  __restrict__ init_row_sc,  // [N]
    const float2* __restrict__ P_st,         // [4096]
    int32_t*      __restrict__ cur_st,       // [N] in/out
    uint8_t*      __restrict__ packed_out,   // PlaneU64V2 or RowMajorV1
    float*        __restrict__ num_acc,      // [N] in/out or nullptr
    float*        __restrict__ den_acc,      // [N] in/out or nullptr
    float*        __restrict__ out_q_scaled, // [N, 128] or nullptr
    float*        __restrict__ out_q_unit,   // [N, 128] or nullptr
    int N,
    int blk,
    int n_blk,
    int la_pairs,
    int plane_layout)
{
    constexpr int NU = 1 << BITS;
    constexpr int NLOW = 4096 / NU;
    constexpr int SHIFT = 12 - BITS;
    constexpr int BT_STRIDE = (BITS <= 4) ? 256 : NLOW;
    constexpr int MAX_LA = 16;

    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int la = (w_lookahead != nullptr && la_pairs > 0)
                       ? ((la_pairs < MAX_LA) ? la_pairs : MAX_LA)
                       : 0;
    const int total_pairs = 64 + la;

    alignas(16) __shared__ uint16_t s_cost_a[4096];
    alignas(16) __shared__ uint16_t s_cost_b[4096];
    __shared__ uint8_t  s_bt[(64 + MAX_LA) * BT_STRIDE];
    __shared__ uint8_t  s_u[64 + MAX_LA];
    __shared__ uint32_t s_warp_best[8];
    __shared__ float    s_w[128 + 2 * MAX_LA];
    __shared__ float    s_w_orig[128];
    __shared__ float    s_cw[128 + 2 * MAX_LA];
    __shared__ float    s_cw_glob[128];
    __shared__ volatile float s_cmin;

    float px[16], py[16];
    apex_preload_p16<BITS>(P_st, tid, px, py);

    if (tid < 128) {
        s_w[tid]       = w_target[(size_t)row * 128u + (size_t)tid];
        s_w_orig[tid]  = w_orig[(size_t)row * 128u + (size_t)tid];
        s_cw[tid]      = cw_viterbi[tid];
        s_cw_glob[tid] = cw_global ? cw_global[tid] : 1.0f;
    } else if (la > 0 && tid < 128 + 2 * la) {
        const int j = tid - 128;
        s_w[tid]  = w_lookahead[(size_t)row * (size_t)(2 * la_pairs) + (size_t)j];
        s_cw[tid] = cw_lookahead ? cw_lookahead[j] : 1.0f;
    }

    const float row_sc = fmaxf(init_row_sc[row], 1e-8f);
    const float inv_sc = 1.0f / row_sc;
    const int start_st = cur_st[row] & 0xFFF;

    const int s0 = tid << 4;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int s = s0 + k;
        s_cost_a[s] = (s == start_st) ? 0u : APEX_INF_H;
    }
    __syncthreads();

    uint16_t* c_in  = s_cost_a;
    uint16_t* c_out = s_cost_b;

    for (int t = 0; t < total_pairs; ++t) {
        if (t > 0 && (t & 15) == 0) {
            apex_renorm_fp16_costs(c_in, s_warp_best, &s_cmin, tid);
        }
        apex_viterbi_step<BITS>(
            c_in, c_out, s_bt + t * BT_STRIDE, tid,
            s_w[2 * t] * inv_sc, s_w[2 * t + 1] * inv_sc,
            s_cw[2 * t], s_cw[2 * t + 1],
            px, py);
        __syncthreads();
        uint16_t* tmp = c_in; c_in = c_out; c_out = tmp;
    }

    const uint32_t gb = apex_reduce_min_state(c_in, s_warp_best, tid);
    if (tid == 0) {
        int st = (int)(gb & 0xFFFu);
        for (int t = total_pairs - 1; t >= 0; --t) {
            st = apex_bt_prev_state<BITS>(s_bt + t * BT_STRIDE, st, s_u[t]);
        }

        float* dq_sc = out_q_scaled ? (out_q_scaled + (size_t)row * 128u) : nullptr;
        float* dq_u  = out_q_unit   ? (out_q_unit   + (size_t)row * 128u) : nullptr;

        alignas(8) uint8_t blk_bytes[8 * BITS];
        int fst = start_st;
        float num = 0.0f, den = 0.0f;
        for (int grp = 0; grp < 8; ++grp) {
            uint64_t bits64 = 0ull;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int t_idx = grp * 8 + j;
                const uint32_t u = (uint32_t)s_u[t_idx];
                bits64 |= ((uint64_t)u) << (BITS * j);
                fst = ((fst >> BITS) | ((int)u << SHIFT)) & 0xFFFu;
                const float2 q = P_st[fst];
                const int c0 = 2 * t_idx;
                const int c1 = c0 + 1;
                if (num_acc && den_acc) {
                    const float g0 = s_cw_glob[c0], g1 = s_cw_glob[c1];
                    num = fmaf(g0 * s_w_orig[c0], q.x, fmaf(g1 * s_w_orig[c1], q.y, num));
                    den = fmaf(g0 * q.x, q.x, fmaf(g1 * q.y, q.y, den));
                }
                if (dq_sc) { dq_sc[c0] = q.x * row_sc; dq_sc[c1] = q.y * row_sc; }
                if (dq_u)  { dq_u[c0]  = q.x;          dq_u[c1]  = q.y;          }
            }
            #pragma unroll
            for (int bi = 0; bi < BITS; ++bi) {
                blk_bytes[grp * BITS + bi] = (uint8_t)((bits64 >> (8 * bi)) & 0xFFull);
            }
        }
        // Store EXACT state after pair 63 so next block continues seamlessly!
        cur_st[row] = fst;
        apex_emit_blk_bytes<BITS>(blk_bytes, packed_out, row, blk, n_blk, plane_layout);
        if (num_acc && den_acc) {
            num_acc[row] += num;
            den_acc[row] += den;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Turbo Row-Wide Multi-Block Factored Viterbi V3 (for non-LDLQ, B=1..7)
//   - Periodic FP16 baseline subtraction every 16 pairs
//   - Optional 16-pair overlap lookahead across window boundaries
//   - Direct QTIPA002 PlaneU64V2 (or QTIPA001 RowMajorV1) emission
// ---------------------------------------------------------------------------
template<int BITS>
__global__ void viterbi12_apex_v3_row_k(
    const float*  __restrict__ wr_in,       // [N, K]
    const float*  __restrict__ init_row_sc, // [N]
    const float2* __restrict__ P_st,        // [4096]
    uint8_t*      __restrict__ bt_buf,      // [batch_rows, (win_blks * 64 + 16) * BT_STRIDE]
    uint8_t*      __restrict__ packed_out,  // PlaneU64V2 or RowMajorV1
    float*        __restrict__ row_scale,   // [N]
    float*        __restrict__ out_q_unit,  // [N, K] or nullptr
    int row_start,
    int N,
    int K,
    int win_blks,
    int la_pairs,
    int plane_layout)
{
    constexpr int NU = 1 << BITS;
    constexpr int NLOW = 4096 / NU;
    constexpr int SHIFT = 12 - BITS;
    constexpr int BT_STRIDE = (BITS <= 4) ? 256 : NLOW;
    constexpr int MAX_LA = 16;

    const int row = row_start + blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int n_blk = K >> 7;
    const int la_cfg = (la_pairs > 0) ? ((la_pairs < MAX_LA) ? la_pairs : MAX_LA) : 0;

    alignas(16) __shared__ uint16_t s_cost_a[4096];
    alignas(16) __shared__ uint16_t s_cost_b[4096];
    __shared__ uint8_t  s_u[512 + MAX_LA];
    __shared__ uint32_t s_warp_best[8];
    __shared__ float    s_w[128];
    __shared__ volatile float s_cmin;
    __shared__ volatile int   s_chunk_end_st;

    float px[16], py[16];
    apex_preload_p16<BITS>(P_st, tid, px, py);

    const float row_sc = fmaxf(init_row_sc[row], 1e-8f);
    const float inv_sc = 1.0f / row_sc;
    const float* wr_row = wr_in + (size_t)row * (size_t)K;
    float*   dq_row     = out_q_unit ? (out_q_unit + (size_t)row * (size_t)K) : nullptr;
    uint8_t* my_bt      = bt_buf + (size_t)blockIdx.x * (size_t)((win_blks * 64 + MAX_LA) * BT_STRIDE);

    int cur_start_st = 0;
    float num_tot = 0.0f;
    float den_tot = 0.0f;

    for (int blk0 = 0; blk0 < n_blk; blk0 += win_blks) {
        const int nb = ((n_blk - blk0) < win_blks) ? (n_blk - blk0) : win_blks;
        const int n_commit_pairs = nb * 64;
        const int la = ((blk0 + nb) < n_blk) ? la_cfg : 0;
        const int n_total_pairs = n_commit_pairs + la;

        const int s0 = tid << 4;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int s = s0 + k;
            s_cost_a[s] = (s == cur_start_st) ? 0u : APEX_INF_H;
        }
        __syncthreads();

        uint16_t* c_in  = s_cost_a;
        uint16_t* c_out = s_cost_b;

        for (int b = 0; b < nb; ++b) {
            if (tid < 128) {
                s_w[tid] = wr_row[(size_t)(blk0 + b) * 128u + (size_t)tid];
            }
            __syncthreads();

            const int t_base = b * 64;
            for (int t_loc = 0; t_loc < 64; ++t_loc) {
                const int t_abs = t_base + t_loc;
                if (t_abs > 0 && (t_abs & 15) == 0) {
                    apex_renorm_fp16_costs(c_in, s_warp_best, &s_cmin, tid);
                }
                apex_viterbi_step<BITS>(
                    c_in, c_out, my_bt + (size_t)t_abs * (size_t)BT_STRIDE, tid,
                    s_w[2 * t_loc] * inv_sc, s_w[2 * t_loc + 1] * inv_sc,
                    1.0f, 1.0f,
                    px, py);
                __syncthreads();
                uint16_t* tmp = c_in; c_in = c_out; c_out = tmp;
            }
        }

        if (la > 0) {
            if (tid < 2 * la) {
                s_w[tid] = wr_row[(size_t)(blk0 + nb) * 128u + (size_t)tid];
            }
            __syncthreads();
            for (int t_loc = 0; t_loc < la; ++t_loc) {
                const int t_abs = n_commit_pairs + t_loc;
                if ((t_abs & 15) == 0) {
                    apex_renorm_fp16_costs(c_in, s_warp_best, &s_cmin, tid);
                }
                apex_viterbi_step<BITS>(
                    c_in, c_out, my_bt + (size_t)t_abs * (size_t)BT_STRIDE, tid,
                    s_w[2 * t_loc] * inv_sc, s_w[2 * t_loc + 1] * inv_sc,
                    1.0f, 1.0f,
                    px, py);
                __syncthreads();
                uint16_t* tmp = c_in; c_in = c_out; c_out = tmp;
            }
        }

        const uint32_t gb = apex_reduce_min_state(c_in, s_warp_best, tid);
        if (tid == 0) {
            int st = (int)(gb & 0xFFFu);
            for (int t = n_total_pairs - 1; t >= 0; --t) {
                st = apex_bt_prev_state<BITS>(my_bt + (size_t)t * (size_t)BT_STRIDE, st, s_u[t]);
            }

            int fst = cur_start_st;
            for (int b = 0; b < nb; ++b) {
                const int g_blk = blk0 + b;
                alignas(8) uint8_t blk_bytes[8 * BITS];
                for (int grp = 0; grp < 8; ++grp) {
                    uint64_t bits64 = 0ull;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int t_idx = b * 64 + grp * 8 + j;
                        const uint32_t u = (uint32_t)s_u[t_idx];
                        bits64 |= ((uint64_t)u) << (BITS * j);
                        fst = ((fst >> BITS) | ((int)u << SHIFT)) & 0xFFFu;
                        const float2 q = P_st[fst];
                        const int col = g_blk * 128 + grp * 16 + j * 2;
                        num_tot = fmaf(wr_row[col], q.x, fmaf(wr_row[col + 1], q.y, num_tot));
                        den_tot = fmaf(q.x, q.x, fmaf(q.y, q.y, den_tot));
                        if (dq_row) {
                            dq_row[col]     = q.x;
                            dq_row[col + 1] = q.y;
                        }
                    }
                    #pragma unroll
                    for (int bi = 0; bi < BITS; ++bi) {
                        blk_bytes[grp * BITS + bi] = (uint8_t)((bits64 >> (8 * bi)) & 0xFFull);
                    }
                }
                apex_emit_blk_bytes<BITS>(blk_bytes, packed_out, row, g_blk, n_blk, plane_layout);
            }
            s_chunk_end_st = fst;
        }
        __syncthreads();
        cur_start_st = s_chunk_end_st;
    }

    if (tid == 0) {
        row_scale[row] = (den_tot > 1e-12f) ? fmaxf(num_tot / den_tot, 0.0f) : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Exact QTIPA002 PlaneU64V2 Runtime-Matching Decoder (B=1..7)
//   Mirrors `fq15_apex2_load_blk_words` + `__funnelshift_r` in fq15_ternary_moe.cu
//   100% bit-for-bit!
// ---------------------------------------------------------------------------
template<int B>
__device__ __forceinline__ void v3_load_blk_words(
    const uint2* __restrict__ wv2,
    int t32, int lane, int blk, int blocks,
    uint32_t* ws)
{
    const uint2* pb = wv2 + (((size_t)t32 * (size_t)blocks + (size_t)blk) * (size_t)B) * 32u + (size_t)lane;
    #pragma unroll
    for (int p = 0; p < B; ++p) {
        const uint2 v = pb[(size_t)p * 32u];
        ws[2 * p + 0] = v.x;
        ws[2 * p + 1] = v.y;
    }
}

__device__ __forceinline__ float2 v3_u32_f16x2_to_f32x2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

template<int B>
__global__ void qtip_apex_v3_dequant_plane_k(
    const uint32_t* __restrict__ lut4096_h2,
    const uint2*    __restrict__ packed_plane,
    const float*    __restrict__ row_scale,
    float*          __restrict__ out_f32,
    int N,
    int K)
{
    alignas(16) __shared__ uint32_t s_lut[4096];
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) {
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut4096_h2)[i];
    }
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + tid;
    if (row >= N) return;
    const int t32 = row >> 5;
    const int lane = row & 31;
    const int blocks = K >> 7;
    const float rsc = row_scale ? row_scale[row] : 1.0f;
    float* dst_row = out_f32 + (size_t)row * (size_t)K;

    uint32_t st = 0u; // top 12 bits hold 12-bit trellis state (st >> 20)
    for (int blk = 0; blk < blocks; ++blk) {
        uint32_t ws[2 * B];
        v3_load_blk_words<B>(packed_plane, t32, lane, blk, blocks, ws);
        float* dst = dst_row + (size_t)(blk << 7);

        if constexpr (B == 1) {
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t gv = ws[w];
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    st = __funnelshift_r(st, gv, 1u); gv >>= 1;
                    const float2 v = v3_u32_f16x2_to_f32x2(s_lut[st >> 20]);
                    const int col = ((w << 5) + j) << 1;
                    dst[col]     = v.x * rsc;
                    dst[col + 1] = v.y * rsc;
                }
            }
        } else if constexpr (B == 2) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t gv = ws[w];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    st = __funnelshift_r(st, gv, 2u); gv >>= 2;
                    const float2 v = v3_u32_f16x2_to_f32x2(s_lut[st >> 20]);
                    const int col = ((w << 4) + j) << 1;
                    dst[col]     = v.x * rsc;
                    dst[col + 1] = v.y * rsc;
                }
            }
        } else if constexpr (B == 3) {
            const uint32_t g8[8] = {
                ws[0], (ws[0] >> 24) | (ws[1] << 8), (ws[1] >> 16) | (ws[2] << 16), ws[2] >> 8,
                ws[3], (ws[3] >> 24) | (ws[4] << 8), (ws[4] >> 16) | (ws[5] << 16), ws[5] >> 8,
            };
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t gv = g8[w];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    st = __funnelshift_r(st, gv, 3u); gv >>= 3;
                    const float2 v = v3_u32_f16x2_to_f32x2(s_lut[st >> 20]);
                    const int col = ((w << 3) + j) << 1;
                    dst[col]     = v.x * rsc;
                    dst[col + 1] = v.y * rsc;
                }
            }
        } else if constexpr (B == 4) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t gv = ws[w];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    st = __funnelshift_r(st, gv, 4u); gv >>= 4;
                    const float2 v = v3_u32_f16x2_to_f32x2(s_lut[st >> 20]);
                    const int col = ((w << 3) + j) << 1;
                    dst[col]     = v.x * rsc;
                    dst[col + 1] = v.y * rsc;
                }
            }
        } else {
            #pragma unroll 1
            for (int k = 0; k < 64; ++k) {
                const int bit_pos = k * B;
                const int wi = bit_pos >> 5;
                const int sh = bit_pos & 31;
                uint32_t code = ws[wi] >> sh;
                if (sh > 32 - B) code |= ws[wi + 1] << (32 - sh);
                st = __funnelshift_r(st, code, (unsigned int)B);
                const float2 v = v3_u32_f16x2_to_f32x2(s_lut[st >> 20]);
                dst[k << 1]       = v.x * rsc;
                dst[(k << 1) + 1] = v.y * rsc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// C ABI Exports
// ---------------------------------------------------------------------------
extern "C" void launch_apex_v3_unpack_lut4096(const void* lut4096_h2, void* P_out) {
    qtip_v3_unpack_lut4096_k<<<16, 256>>>((const uint32_t*)lut4096_h2, (float2*)P_out);
}

extern "C" void launch_apex_v3_precompute_lut256(const void* lut256_h2, void* P_out, void* lut4096_h2) {
    qtip_v3_precompute_lut256_k<<<16, 256>>>(
        (const uint32_t*)lut256_h2, (float2*)P_out, (uint32_t*)lut4096_h2);
}

extern "C" void launch_apex_v3_blk128(
    int bits,
    const void* w_target,
    const void* w_orig,
    const void* w_lookahead,
    const void* cw_viterbi,
    const void* cw_lookahead,
    const void* cw_global,
    const void* init_row_sc,
    const void* P_st,
    void* cur_st,
    void* packed_out,
    void* num_acc,
    void* den_acc,
    void* out_q_scaled,
    void* out_q_unit,
    int N,
    int blk,
    int n_blk,
    int la_pairs,
    int plane_layout)
{
    #define DISPATCH_BLK(B) case B: \
        viterbi12_apex_v3_blk128_k<B><<<N, 256>>>( \
            (const float*)w_target, (const float*)w_orig, (const float*)w_lookahead, \
            (const float*)cw_viterbi, (const float*)cw_lookahead, (const float*)cw_global, \
            (const float*)init_row_sc, (const float2*)P_st, \
            (int32_t*)cur_st, (uint8_t*)packed_out, \
            (float*)num_acc, (float*)den_acc, \
            (float*)out_q_scaled, (float*)out_q_unit, \
            N, blk, n_blk, la_pairs, plane_layout); \
        break;
    switch (bits) {
        DISPATCH_BLK(1)
        DISPATCH_BLK(2)
        DISPATCH_BLK(3)
        DISPATCH_BLK(4)
        DISPATCH_BLK(5)
        DISPATCH_BLK(6)
        DISPATCH_BLK(7)
        default: break;
    }
    #undef DISPATCH_BLK
}

extern "C" void launch_apex_v3_row(
    int bits,
    const void* wr_in,
    const void* init_row_sc,
    const void* P_st,
    void* bt_buf,
    void* packed_out,
    void* row_scale,
    void* out_q_unit,
    int N,
    int K,
    int win_blks,
    int batch_rows,
    int la_pairs,
    int plane_layout)
{
    const int clamped_win_blks = (win_blks < 1) ? 1 : ((win_blks > 8) ? 8 : win_blks);
    for (int r0 = 0; r0 < N; r0 += batch_rows) {
        const int nb = ((N - r0) < batch_rows) ? (N - r0) : batch_rows;
        #define DISPATCH_ROW(B) case B: \
            viterbi12_apex_v3_row_k<B><<<nb, 256>>>( \
                (const float*)wr_in, (const float*)init_row_sc, \
                (const float2*)P_st, (uint8_t*)bt_buf, \
                (uint8_t*)packed_out, (float*)row_scale, (float*)out_q_unit, \
                r0, N, K, clamped_win_blks, la_pairs, plane_layout); \
            break;
        switch (bits) {
            DISPATCH_ROW(1)
            DISPATCH_ROW(2)
            DISPATCH_ROW(3)
            DISPATCH_ROW(4)
            DISPATCH_ROW(5)
            DISPATCH_ROW(6)
            DISPATCH_ROW(7)
            default: break;
        }
        #undef DISPATCH_ROW
    }
}

extern "C" void qtip_apex_v3_dequant_plane(
    int bits,
    const void* lut4096_h2,
    const void* packed_plane,
    const void* row_scale,
    void* out_f32,
    int N,
    int K)
{
    const int grid = (N + 255) / 256;
    #define DISPATCH_DEQ(B) case B: \
        qtip_apex_v3_dequant_plane_k<B><<<grid, 256>>>( \
            (const uint32_t*)lut4096_h2, (const uint2*)packed_plane, \
            (const float*)row_scale, (float*)out_f32, N, K); \
        break;
    switch (bits) {
        DISPATCH_DEQ(1)
        DISPATCH_DEQ(2)
        DISPATCH_DEQ(3)
        DISPATCH_DEQ(4)
        DISPATCH_DEQ(5)
        DISPATCH_DEQ(6)
        DISPATCH_DEQ(7)
        default: break;
    }
    #undef DISPATCH_DEQ
}
