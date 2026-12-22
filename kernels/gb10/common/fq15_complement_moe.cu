// SPDX-License-Identifier: AGPL-3.0-only
//
// Blackwell sm_121a Routed-MoE Complement-Quotient Subset-Tree LUT & Power-Set LUT Kernels
// for `dsv41-fq15-k384` (`Fq15Format::Base3Sign1b`) with ZERO wire-format change.
//
// Accelerates both stages of `Fq15RoutedMoe` (`fq15_ternary_moe.cu` drop-in ABI parity):
//   1. `fq15_complement_moe_gate_up_swiglu_sm121`:
//        - Exact parameter signature and per-expert byte layout as `fq15_gate_up_swiglu_sm121`.
//        - Static FP32 SMEM union (`49,024 B <= 48 KiB`, 0 dynamic SMEM, 0 opt-in attributes):
//            * Base-3 (`is_b3 != 0`): 4-K-block Complement-Quotient Subset-Tree LUT
//              (`4 * 3,064 * 4 B = 49,024 B`, 122 entries/5-trit group + 14 tail entries),
//              reused across BOTH `w1` (gate) and `w3` (up) for 64 output rows/CTA (128 matrix
//              rows per LUT build) with ZERO divisions/magic multiplies per 5 weights and
//              coalesced 104-byte (`26 x uint32_t`) software-pipelined weight bursts.
//            * Sign-1b (`is_b3 == 0`): 40-K-block 4-bit Complement Power-Set LUT
//              (`40 * 256 * 4 B = 40,960 B`, 8 entries/4-weight group via `T[m ^ 0xF] = -T[m]`),
//              covering all 5,120 columns in ONE single `__syncthreads()` barrier with 100%
//              32-lane warp utilization and 128-byte coalesced (`32 x uint32_t` = 8 blocks)
//              cache-line weight bursts reused across `w1` and `w3`.
//   2. `fq15_complement_moe_down_combine_bf16_sm121`:
//        - Exact parameter signature and per-expert byte layout as `fq15_down_combine_bf16_sm121`.
//        - Iterates `s in 0..top_k` over mixed Base-3 (double-buffered 4-K-block Complement-
//          Quotient LUT + coalesced `vec2` tail for `inter = 2304`) and Sign-1b (1-barrier
//          40-K-block 4-bit Complement Power-Set LUT), accumulating BF16-round-tripped
//          per-expert contributions in FP32 across 64 rows/CTA and writing final BF16 output.
//
// Launch Geometry (zero dynamic SMEM):
//   - `fq15_complement_moe_gate_up_swiglu_sm121`:
//       Grid: (ceil(inter / 64), t * top_k, 1), Block: (512, 1, 1), Dynamic SMEM: 0
//   - `fq15_complement_moe_down_combine_bf16_sm121`:
//       Grid: (ceil(hidden / 64), t, 1),        Block: (512, 1, 1), Dynamic SMEM: 0
//
// Hard sm_121a ISA invariants: 0 B stack frame, 0 B spills, <= 49,152 B static SMEM, 0 odd desc[UR].

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace fq15_complement_moe_detail {

static constexpr uint32_t WARPS_PER_CTA       = 16u;
static constexpr uint32_t BLOCK_THREADS       = WARPS_PER_CTA * 32u; // 512
static constexpr uint32_t ROWS_PER_WARP       = 4u;
static constexpr uint32_t ROWS_PER_CTA        = WARPS_PER_CTA * ROWS_PER_WARP; // 64

// Base-3 Complement-Quotient LUT per 128-col block:
//   25 full 5-trit groups * 122 entries + 1 tail 3-trit group * 14 entries = 3,064 entries.
//   4 * 3,064 * 4 B = 49,024 B <= 49,152 B (48 KiB static SMEM limit).
static constexpr uint32_t BASE3_GRP_ENTRIES   = 122u;
static constexpr uint32_t BASE3_TAIL_OFFSET   = 25u * BASE3_GRP_ENTRIES; // 3050
static constexpr uint32_t BASE3_LUT_ENTRIES   = BASE3_TAIL_OFFSET + 14u; // 3064

// Sign-1b 4-bit Complement Power-Set LUT per 128-col block:
//   32 4-weight groups * 8 entries (bit 3 == 0; bit 3 == 1 negated via T[m ^ 0xF] = -T[m]) = 256 entries.
//   40 * 256 * 4 B = 40,960 B <= 49,024 B (fits entire hidden=5120 OR inter=2304 in 1 barrier!).
static constexpr uint32_t SIGN1B_TILE_BLOCKS  = 40u;
static constexpr uint32_t SIGN1B_BLK_ENTRIES  = 32u * 8u; // 256

static constexpr float INV_255 = 1.0f / 255.0f;

union alignas(16) MoeLutSmem {
    float base3[4][BASE3_LUT_ENTRIES];                   // 49,024 B
    float sign1b[SIGN1B_TILE_BLOCKS][SIGN1B_BLK_ENTRIES]; // 40,960 B
};

__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Multiply-free trit application t * x for t in {-1, 0, +1}.
__device__ __forceinline__ float apply_trit_nomul(float x, uint32_t mask_nz, uint32_t mask_neg) {
    return __uint_as_float((__float_as_uint(x) & mask_nz) ^ mask_neg);
}

// Multiply-free sign flip for s in {-1, +1}.
__device__ __forceinline__ float flip_sign_nomul(float x, uint32_t sign_mask) {
    return __uint_as_float(__float_as_uint(x) ^ sign_mask);
}

// Non-blocking L2 cache prefetch (emits CCTL.E.PF2 with 0 odd desc[UR]).
__device__ __forceinline__ void prefetch_l2_addr(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

// Hardware BF16 round-to-nearest-even round-trip back to FP32.
__device__ __forceinline__ float bf16_roundtrip_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

// Decode Base-3 byte `b` for lane in [0..25]:
//   - Lanes 0..24: Complement involution b -> 242 - b, fixed point 121 (0.0f).
//                  OOB bytes > 242 clamp safely to 121 (0.0f). ZERO divisions/magic muls.
//   - Lane 25    : Surplus extraction q_free = (bc * 19u) >> 9, r = bc - 27u * q_free in [0..26],
//                  complement 26 - r, fixed point 13 (0.0f). Matches `pack_5_trits([t0,t1,t2,0,0])`
//                  (`q_free = 4`) and standard 0..26 identically.
__device__ __forceinline__ void decode_base3_lane(
    uint32_t b,
    uint32_t lane,
    uint32_t& out_idx,
    bool& out_neg
) {
    const uint32_t bc = (b <= 242u) ? b : 121u;
    if (lane < 25u) {
        out_neg = (bc > 121u);
        out_idx = out_neg ? (242u - bc) : bc;
    } else {
        const uint32_t q_free = (bc * 19u) >> 9;
        const uint32_t r = bc - 27u * q_free;
        out_neg = (r > 13u);
        out_idx = out_neg ? (26u - r) : r;
    }
}

// Build 1..4 consecutive 128-col blocks of the Base-3 Complement-Quotient Subset-Tree LUT
// directly from FP32 rotated activations `x_src`.
__device__ __forceinline__ void build_base3_lut_4blk(
    MoeLutSmem& smem,
    const float* __restrict__ x_src,
    uint32_t blk0,
    uint32_t b_cnt,
    uint32_t wid,
    uint32_t lane,
    uint32_t nz0,
    uint32_t ng0,
    uint32_t nz1,
    uint32_t ng1,
    uint32_t nz2,
    uint32_t ng2
) {
    const uint32_t total_bg = b_cnt * 26u;
    for (uint32_t bg = wid; bg < total_bg; bg += WARPS_PER_CTA) {
        const uint32_t sb = (bg >= 78u) ? 3u : ((bg >= 52u) ? 2u : ((bg >= 26u) ? 1u : 0u));
        const uint32_t g = bg - sb * 26u;
        const uint32_t k_base = (blk0 + sb) << 7;
        if (g < 25u) {
            const uint32_t kb = k_base + g * 5u;
            const float x0 = x_src[kb + 0u];
            const float x1 = x_src[kb + 1u];
            const float x2 = x_src[kb + 2u];
            const float x3 = x_src[kb + 3u];
            const float x4 = x_src[kb + 4u];
            if (lane < 27u) {
                const float v = apply_trit_nomul(x0, nz0, ng0)
                              + apply_trit_nomul(x1, nz1, ng1)
                              + apply_trit_nomul(x2, nz2, ng2);
                float* dst = &smem.base3[sb][g * BASE3_GRP_ENTRIES];
                dst[lane]        = v + (-x3 - x4);
                dst[lane + 27u]  = v - x4;
                dst[lane + 54u]  = v + (x3 - x4);
                dst[lane + 81u]  = v - x3;
                if (lane < 14u) {
                    dst[lane + 108u] = v;
                }
            }
        } else if (lane < 14u) {
            const float x0 = x_src[k_base + 125u];
            const float x1 = x_src[k_base + 126u];
            const float x2 = x_src[k_base + 127u];
            smem.base3[sb][BASE3_TAIL_OFFSET + lane] = apply_trit_nomul(x0, nz0, ng0)
                                                     + apply_trit_nomul(x1, nz1, ng1)
                                                     + apply_trit_nomul(x2, nz2, ng2);
        }
    }
}

// Build 1..40 consecutive 128-col blocks of the Sign-1b 4-bit Complement Power-Set LUT.
// Each warp builds 4 groups x 8 entries (32 floats) per iteration with 100% lane utilization
// and zero SMEM bank conflicts.
__device__ __forceinline__ void build_sign1b_4bit_lut(
    MoeLutSmem& smem,
    const float* __restrict__ x_src,
    uint32_t blk0,
    uint32_t b_cnt,
    uint32_t wid,
    uint32_t lane
) {
    const uint32_t e_idx = lane & 7u;
    const uint32_t g_sub = lane >> 3; // 0..3
    const uint32_t sg0 = (e_idx & 1u) ? 0u : 0x80000000u;
    const uint32_t sg1 = (e_idx & 2u) ? 0u : 0x80000000u;
    const uint32_t sg2 = (e_idx & 4u) ? 0u : 0x80000000u;
    const uint32_t total_q = b_cnt * 8u; // 8 quads of 4 groups = 32 groups/block
    for (uint32_t q = wid; q < total_q; q += WARPS_PER_CTA) {
        const uint32_t sb = q >> 3;
        const uint32_t g4 = ((q & 7u) << 2) + g_sub; // 0..31
        const uint32_t kb = ((blk0 + sb) << 7) + (g4 << 2);
        const float x0 = x_src[kb + 0u];
        const float x1 = x_src[kb + 1u];
        const float x2 = x_src[kb + 2u];
        const float x3 = x_src[kb + 3u];
        // Entries 0..7 have bit 3 == 0 => weight_3 == -1.0f.
        smem.sign1b[sb][(g4 << 3) + e_idx] =
            flip_sign_nomul(x0, sg0) + flip_sign_nomul(x1, sg1) + flip_sign_nomul(x2, sg2) - x3;
    }
}

// Consume 4 software-pipelined coalesced Base-3 rows (`my_w[0..3]`, 26 x uint32_t each)
// against `smem.base3[0..3]`. Accumulates unscaled by `row_sc * INV_255` (applied once
// after warp reduction for lower register pressure and identical FP32 precision).
__device__ __forceinline__ void accum_base3_vec4(
    const MoeLutSmem& smem,
    const uint32_t (&my_w)[ROWS_PER_WARP],
    const uint8_t* __restrict__ s_mat,
    uint32_t w_row0,
    uint32_t rows_total,
    uint32_t blocks,
    uint32_t blk0,
    uint32_t lane,
    uint32_t lut_grp_base,
    uint32_t w_i0, uint32_t sh0,
    uint32_t w_i1, uint32_t sh1,
    uint32_t w_i2, uint32_t sh2,
    uint32_t w_i3, uint32_t sh3,
    float (&acc)[ROWS_PER_WARP]
) {
    #pragma unroll
    for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
        const uint32_t row = w_row0 + r;
        const uint32_t wv = my_w[r];
        const uint32_t b0 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i0)) >> sh0) & 0xFFu;
        const uint32_t b1 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i1)) >> sh1) & 0xFFu;
        const uint32_t b2 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i2)) >> sh2) & 0xFFu;
        const uint32_t b3 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i3)) >> sh3) & 0xFFu;
        if (lane < 26u && row < rows_total) {
            const uint64_t s_off = static_cast<uint64_t>(row) * blocks + blk0;
            const float sc0 = static_cast<float>(s_mat[s_off + 0ULL]);
            const float sc1 = static_cast<float>(s_mat[s_off + 1ULL]);
            const float sc2 = static_cast<float>(s_mat[s_off + 2ULL]);
            const float sc3 = static_cast<float>(s_mat[s_off + 3ULL]);
            uint32_t idx;
            bool neg;
            decode_base3_lane(b0, lane, idx, neg);
            acc[r] = fmaf(smem.base3[0][lut_grp_base + idx], neg ? -sc0 : sc0, acc[r]);
            decode_base3_lane(b1, lane, idx, neg);
            acc[r] = fmaf(smem.base3[1][lut_grp_base + idx], neg ? -sc1 : sc1, acc[r]);
            decode_base3_lane(b2, lane, idx, neg);
            acc[r] = fmaf(smem.base3[2][lut_grp_base + idx], neg ? -sc2 : sc2, acc[r]);
            decode_base3_lane(b3, lane, idx, neg);
            acc[r] = fmaf(smem.base3[3][lut_grp_base + idx], neg ? -sc3 : sc3, acc[r]);
        }
    }
}

// Coalesced 2-block Base-3 fast path (`13 x uint32_t = 52 B` per row, e.g. inter=2304 tail blk 16..17).
__device__ __forceinline__ void accum_base3_vec2(
    const MoeLutSmem& smem,
    const uint32_t (&my_w)[ROWS_PER_WARP],
    const uint8_t* __restrict__ s_mat,
    uint32_t w_row0,
    uint32_t rows_total,
    uint32_t blocks,
    uint32_t blk0,
    uint32_t lane,
    uint32_t lut_grp_base,
    uint32_t w_i0, uint32_t sh0,
    uint32_t w_i1, uint32_t sh1,
    float (&acc)[ROWS_PER_WARP]
) {
    #pragma unroll
    for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
        const uint32_t row = w_row0 + r;
        const uint32_t wv = my_w[r];
        const uint32_t b0 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i0)) >> sh0) & 0xFFu;
        const uint32_t b1 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i1)) >> sh1) & 0xFFu;
        if (lane < 26u && row < rows_total) {
            const uint64_t s_off = static_cast<uint64_t>(row) * blocks + blk0;
            const float sc0 = static_cast<float>(s_mat[s_off + 0ULL]);
            const float sc1 = static_cast<float>(s_mat[s_off + 1ULL]);
            uint32_t idx;
            bool neg;
            decode_base3_lane(b0, lane, idx, neg);
            acc[r] = fmaf(smem.base3[0][lut_grp_base + idx], neg ? -sc0 : sc0, acc[r]);
            decode_base3_lane(b1, lane, idx, neg);
            acc[r] = fmaf(smem.base3[1][lut_grp_base + idx], neg ? -sc1 : sc1, acc[r]);
        }
    }
}

__device__ __forceinline__ void accum_base3_tail(
    const MoeLutSmem& smem,
    const uint8_t* __restrict__ p_mat,
    const uint8_t* __restrict__ s_mat,
    uint32_t w_row0,
    uint32_t rows_total,
    uint32_t blocks,
    uint32_t blk0,
    uint32_t b_cnt,
    uint32_t lane,
    uint32_t lut_grp_base,
    float (&acc)[ROWS_PER_WARP]
) {
    if (lane < 26u) {
        #pragma unroll
        for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
            const uint32_t row = w_row0 + r;
            if (row < rows_total) {
                for (uint32_t sb = 0u; sb < b_cnt; ++sb) {
                    const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + (blk0 + sb);
                    const uint32_t b = static_cast<uint32_t>(p_mat[blk_idx * 26ULL + lane]);
                    const float sc = static_cast<float>(s_mat[blk_idx]);
                    uint32_t idx;
                    bool neg;
                    decode_base3_lane(b, lane, idx, neg);
                    acc[r] = fmaf(smem.base3[sb][lut_grp_base + idx], neg ? -sc : sc, acc[r]);
                }
            }
        }
    }
}

// Stream `b_cnt` (<= 40) blocks of one Sign-1b matrix for 4 rows/warp against the resident
// 4-bit Complement Power-Set LUT `smem.sign1b[0..b_cnt-1]`.
// Uses 128-byte coalesced (`32 x uint32_t` = 8 consecutive blocks) cache-line bursts with
// zero register spills (`1` row `wv` at a time, 100% 32-lane utilization).
__device__ __forceinline__ void accum_sign1b_4bit_matrix(
    const MoeLutSmem& smem,
    const uint8_t* __restrict__ p_mat,
    const uint8_t* __restrict__ s_mat,
    uint32_t w_row0,
    uint32_t rows_total,
    uint32_t blocks,
    uint32_t blk0,
    uint32_t b_cnt,
    uint32_t lane,
    bool aligned4,
    float (&acc)[ROWS_PER_WARP]
) {
    const uint32_t lut_lane_base = lane << 3;
    const uint32_t word_in_blk   = lane >> 3;        // 0..3
    const uint32_t nib_shift_u32 = (lane & 7u) << 2; // 0, 4, ..., 28
    const uint32_t byte_in_blk   = lane >> 1;        // 0..15
    const uint32_t nib_shift_u8  = (lane & 1u) << 2; // 0 or 4

    for (uint32_t sb = 0u; sb < b_cnt; sb += 8u) {
        const uint32_t rem = (b_cnt - sb >= 8u) ? 8u : (b_cnt - sb);
        if (rem == 8u && aligned4) {
            #pragma unroll
            for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                const uint32_t row = w_row0 + r;
                const uint64_t s_base = static_cast<uint64_t>(row) * blocks + (blk0 + sb);
                const uint32_t wv = (row < rows_total)
                    ? reinterpret_cast<const uint32_t*>(p_mat + s_base * 16ULL)[lane]
                    : 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t src_lane = (k << 2) + word_in_blk;
                    const uint32_t nib = (__shfl_sync(0xffffffffu, wv, static_cast<int>(src_lane)) >> nib_shift_u32) & 0xFu;
                    if (row < rows_total) {
                        const bool neg = (nib >= 8u);
                        const uint32_t idx = neg ? (nib ^ 0xFu) : nib;
                        const float sc = static_cast<float>(s_mat[s_base + k]);
                        acc[r] = fmaf(smem.sign1b[sb + k][lut_lane_base + idx], neg ? -sc : sc, acc[r]);
                    }
                }
            }
        } else if (rem >= 4u && aligned4) {
            // 4 blocks = 64 B = 16 x uint32_t coalesced burst (covers rem in 4..7).
            #pragma unroll
            for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                const uint32_t row = w_row0 + r;
                const uint64_t s_base = static_cast<uint64_t>(row) * blocks + (blk0 + sb);
                const uint32_t wv = (lane < 16u && row < rows_total)
                    ? reinterpret_cast<const uint32_t*>(p_mat + s_base * 16ULL)[lane]
                    : 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t src_lane = (k << 2) + word_in_blk;
                    const uint32_t nib = (__shfl_sync(0xffffffffu, wv, static_cast<int>(src_lane)) >> nib_shift_u32) & 0xFu;
                    if (row < rows_total) {
                        const bool neg = (nib >= 8u);
                        const uint32_t idx = neg ? (nib ^ 0xFu) : nib;
                        const float sc = static_cast<float>(s_mat[s_base + k]);
                        acc[r] = fmaf(smem.sign1b[sb + k][lut_lane_base + idx], neg ? -sc : sc, acc[r]);
                    }
                }
                if (row < rows_total) {
                    for (uint32_t k = 4u; k < rem; ++k) {
                        const uint64_t blk_idx = s_base + k;
                        const uint32_t nib = (static_cast<uint32_t>(p_mat[blk_idx * 16ULL + byte_in_blk]) >> nib_shift_u8) & 0xFu;
                        const bool neg = (nib >= 8u);
                        const uint32_t idx = neg ? (nib ^ 0xFu) : nib;
                        const float sc = static_cast<float>(s_mat[blk_idx]);
                        acc[r] = fmaf(smem.sign1b[sb + k][lut_lane_base + idx], neg ? -sc : sc, acc[r]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                const uint32_t row = w_row0 + r;
                if (row < rows_total) {
                    for (uint32_t k = 0u; k < rem; ++k) {
                        const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + (blk0 + sb + k);
                        const uint32_t nib = (static_cast<uint32_t>(p_mat[blk_idx * 16ULL + byte_in_blk]) >> nib_shift_u8) & 0xFu;
                        const bool neg = (nib >= 8u);
                        const uint32_t idx = neg ? (nib ^ 0xFu) : nib;
                        const float sc = static_cast<float>(s_mat[blk_idx]);
                        acc[r] = fmaf(smem.sign1b[sb + k][lut_lane_base + idx], neg ? -sc : sc, acc[r]);
                    }
                }
            }
        }
    }
}

} // namespace fq15_complement_moe_detail

// ============================================================================
// 1. Routed-MoE Complement-Quotient LUT Gate + Up + SwiGLU (Base-3 & Sign-1b)
//    Grid: (ceil(inter / 64), t * top_k, 1), Block: (512, 1, 1), Dynamic SMEM: 0
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2)
fq15_complement_moe_gate_up_swiglu_sm121(
    const uint64_t* __restrict__ expert_ptrs,    // [E] device byte pointers
    const uint8_t*  __restrict__ expert_is_b3,   // [E] 1=Base3, 0=Sign1b
    const int32_t*  __restrict__ route_idx,      // [t * top_k]
    const float*    __restrict__ route_w,        // [t * top_k]
    const float*    __restrict__ x_rot,          // [t, hidden]
    float*          __restrict__ h_out,          // [t * top_k, inter]
    int t,
    int top_k,
    int hidden,
    int inter,
    float swiglu_limit
) {
    using namespace fq15_complement_moe_detail;

    if (t < 1 || top_k < 1 || hidden < 128 || (hidden & 127) != 0 || inter < 1) {
        return;
    }

    const uint32_t pick = blockIdx.y;
    const uint32_t top_k_u = static_cast<uint32_t>(top_k);
    const uint32_t tok = pick / top_k_u;
    const uint32_t inter_u = static_cast<uint32_t>(inter);
    const uint32_t cta_row0 = blockIdx.x * ROWS_PER_CTA;
    if (tok >= static_cast<uint32_t>(t) || cta_row0 >= inter_u) {
        return;
    }

    const int32_t eid = route_idx[pick];
    if (eid < 0) {
        return;
    }
    const uint64_t raw_ptr = expert_ptrs[eid];
    if (raw_ptr == 0ULL) {
        return;
    }

    const uint32_t hidden_u = static_cast<uint32_t>(hidden);
    const uint32_t blocks = hidden_u >> 7;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t w_row0 = cta_row0 + wid * ROWS_PER_WARP;

    const float* x_tok = x_rot + static_cast<uint64_t>(tok) * hidden_u;
    // Non-blocking L2 prefetch of x_tok (128 B = 32 FP32 elements per cache line).
    {
        const uint32_t lines = hidden_u >> 5;
        for (uint32_t l = tid; l < lines; l += BLOCK_THREADS) {
            prefetch_l2_addr(x_tok + (static_cast<uint64_t>(l) << 5));
        }
    }

    const uint8_t* base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(raw_ptr));
    const bool is_b3 = (expert_is_b3[eid] != 0u);
    const uint64_t b_per_blk = is_b3 ? 26ULL : 16ULL;
    const uint64_t pack_bytes = static_cast<uint64_t>(inter_u) * blocks * b_per_blk;
    const uint64_t bsc_bytes  = static_cast<uint64_t>(inter_u) * blocks;
    const uint64_t rsc_bytes  = static_cast<uint64_t>(inter_u) * 4ULL;
    const uint64_t mat_bytes  = pack_bytes + bsc_bytes + rsc_bytes;

    const uint8_t* w1_p = base;
    const uint8_t* w1_s = w1_p + pack_bytes;

    const uint8_t* w3_p = base + mat_bytes;
    const uint8_t* w3_s = w3_p + pack_bytes;

    __shared__ MoeLutSmem smem;

    float g_acc[ROWS_PER_WARP];
    float u_acc[ROWS_PER_WARP];
    #pragma unroll
    for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    if (is_b3) {
        const uint32_t d2   = (lane >= 18u) ? 2u : ((lane >= 9u) ? 1u : 0u);
        const uint32_t rem2 = lane - ((d2 == 2u) ? 18u : ((d2 == 1u) ? 9u : 0u));
        const uint32_t d1   = (rem2 >= 6u) ? 2u : ((rem2 >= 3u) ? 1u : 0u);
        const uint32_t d0   = rem2 - ((d1 == 2u) ? 6u : ((d1 == 1u) ? 3u : 0u));

        const uint32_t nz0 = (d0 != 1u) ? 0xFFFFFFFFu : 0u;
        const uint32_t ng0 = (d0 == 0u) ? 0x80000000u : 0u;
        const uint32_t nz1 = (d1 != 1u) ? 0xFFFFFFFFu : 0u;
        const uint32_t ng1 = (d1 == 0u) ? 0x80000000u : 0u;
        const uint32_t nz2 = (d2 != 1u) ? 0xFFFFFFFFu : 0u;
        const uint32_t ng2 = (d2 == 0u) ? 0x80000000u : 0u;

        const uint32_t lut_grp_base = lane * BASE3_GRP_ENTRIES;
        const bool aligned4 =
            ((reinterpret_cast<uintptr_t>(w1_p) & static_cast<uintptr_t>(3u)) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w3_p) & static_cast<uintptr_t>(3u)) == 0u) &&
            ((blocks & 1u) == 0u);

        const uint32_t w_i0 = (lane) >> 2,       sh0 = (lane & 3u) << 3;
        const uint32_t w_i1 = (26u + lane) >> 2, sh1 = ((26u + lane) & 3u) << 3;
        const uint32_t w_i2 = (52u + lane) >> 2, sh2 = ((52u + lane) & 3u) << 3;
        const uint32_t w_i3 = (78u + lane) >> 2, sh3 = ((78u + lane) & 3u) << 3;

        for (uint32_t blk0 = 0u; blk0 < blocks; blk0 += 4u) {
            const uint32_t b_cnt = (blocks - blk0 >= 4u) ? 4u : (blocks - blk0);
            const bool use_vec4 = (b_cnt == 4u) && aligned4;
            const bool use_vec2 = (b_cnt == 2u) && aligned4;
            const uint32_t nw = use_vec4 ? 26u : (use_vec2 ? 13u : 0u);

            // Software-pipeline w1 coalesced bursts BEFORE building the 4-block LUT.
            uint32_t my_w1[ROWS_PER_WARP];
            if (nw != 0u) {
                #pragma unroll
                for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                    const uint32_t row = w_row0 + r;
                    if (lane < nw && row < inter_u) {
                        const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + blk0;
                        my_w1[r] = reinterpret_cast<const uint32_t*>(w1_p + blk_idx * 26ULL)[lane];
                    } else {
                        my_w1[r] = 0u;
                    }
                }
            }

            build_base3_lut_4blk(
                smem, x_tok, blk0, b_cnt, wid, lane, nz0, ng0, nz1, ng1, nz2, ng2
            );
            __syncthreads();

            if (use_vec4) {
                // Issue w3 104-byte bursts BEFORE consuming my_w1 to overlap DRAM latency.
                uint32_t my_w3[ROWS_PER_WARP];
                #pragma unroll
                for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                    const uint32_t row = w_row0 + r;
                    if (lane < 26u && row < inter_u) {
                        const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + blk0;
                        my_w3[r] = reinterpret_cast<const uint32_t*>(w3_p + blk_idx * 26ULL)[lane];
                    } else {
                        my_w3[r] = 0u;
                    }
                }

                accum_base3_vec4(
                    smem, my_w1, w1_s, w_row0, inter_u, blocks, blk0, lane, lut_grp_base,
                    w_i0, sh0, w_i1, sh1, w_i2, sh2, w_i3, sh3, g_acc
                );
                accum_base3_vec4(
                    smem, my_w3, w3_s, w_row0, inter_u, blocks, blk0, lane, lut_grp_base,
                    w_i0, sh0, w_i1, sh1, w_i2, sh2, w_i3, sh3, u_acc
                );
            } else if (use_vec2) {
                uint32_t my_w3[ROWS_PER_WARP];
                #pragma unroll
                for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                    const uint32_t row = w_row0 + r;
                    if (lane < 13u && row < inter_u) {
                        const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + blk0;
                        my_w3[r] = reinterpret_cast<const uint32_t*>(w3_p + blk_idx * 26ULL)[lane];
                    } else {
                        my_w3[r] = 0u;
                    }
                }
                accum_base3_vec2(
                    smem, my_w1, w1_s, w_row0, inter_u, blocks, blk0, lane, lut_grp_base,
                    w_i0, sh0, w_i1, sh1, g_acc
                );
                accum_base3_vec2(
                    smem, my_w3, w3_s, w_row0, inter_u, blocks, blk0, lane, lut_grp_base,
                    w_i0, sh0, w_i1, sh1, u_acc
                );
            } else {
                accum_base3_tail(
                    smem, w1_p, w1_s, w_row0, inter_u, blocks, blk0, b_cnt, lane, lut_grp_base, g_acc
                );
                accum_base3_tail(
                    smem, w3_p, w3_s, w_row0, inter_u, blocks, blk0, b_cnt, lane, lut_grp_base, u_acc
                );
            }

            if (blk0 + 4u < blocks) {
                __syncthreads();
            }
        }
    } else {
        // Sign-1b 4-bit Complement Power-Set LUT: tiles up to 40 blocks (5120 cols) in 1 barrier!
        const bool aligned4 =
            ((reinterpret_cast<uintptr_t>(w1_p) & static_cast<uintptr_t>(3u)) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w3_p) & static_cast<uintptr_t>(3u)) == 0u);

        for (uint32_t blk0 = 0u; blk0 < blocks; blk0 += SIGN1B_TILE_BLOCKS) {
            const uint32_t b_cnt = (blocks - blk0 >= SIGN1B_TILE_BLOCKS)
                ? SIGN1B_TILE_BLOCKS
                : (blocks - blk0);

            build_sign1b_4bit_lut(smem, x_tok, blk0, b_cnt, wid, lane);
            __syncthreads();

            accum_sign1b_4bit_matrix(
                smem, w1_p, w1_s, w_row0, inter_u, blocks, blk0, b_cnt, lane, aligned4, g_acc
            );
            accum_sign1b_4bit_matrix(
                smem, w3_p, w3_s, w_row0, inter_u, blocks, blk0, b_cnt, lane, aligned4, u_acc
            );

            if (blk0 + SIGN1B_TILE_BLOCKS < blocks) {
                __syncthreads();
            }
        }
    }

    const float* w1_r = reinterpret_cast<const float*>(w1_s + bsc_bytes);
    const float* w3_r = reinterpret_cast<const float*>(w3_s + bsc_bytes);
    const float rw = route_w[pick];
    const uint64_t out_base = static_cast<uint64_t>(pick) * inter_u;
    #pragma unroll
    for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
        const uint32_t row = w_row0 + r;
        const float g_sum = warp_sum_xor(g_acc[r]);
        const float u_sum = warp_sum_xor(u_acc[r]);
        if (lane == 0u && row < inter_u) {
            const float g_val = g_sum * (w1_r[row] * INV_255);
            const float u_val = u_sum * (w3_r[row] * INV_255);
            const float g = fminf(g_val, swiglu_limit);
            const float u = fminf(fmaxf(u_val, -swiglu_limit), swiglu_limit);
            const float sig = 1.0f / (1.0f + expf(-g));
            h_out[out_base + row] = bf16_roundtrip_f32(((g * sig) * u) * rw);
        }
    }
}

// ============================================================================
// 2. Routed-MoE Complement-Quotient LUT Down Projection + Top-K BF16 Combine
//    Grid: (ceil(hidden / 64), t, 1), Block: (512, 1, 1), Dynamic SMEM: 0
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2)
fq15_complement_moe_down_combine_bf16_sm121(
    const uint64_t* __restrict__ expert_ptrs,   // [E]
    const uint8_t*  __restrict__ expert_is_b3,  // [E]
    const int32_t*  __restrict__ route_idx,     // [t * top_k]
    const float*    __restrict__ h_rot,         // [t * top_k, inter]
    uint16_t*       __restrict__ out_bf16,      // [t, hidden]
    int t,
    int top_k,
    int hidden,
    int inter
) {
    using namespace fq15_complement_moe_detail;

    if (t < 1 || top_k < 1 || hidden < 128 || (hidden & 127) != 0 || inter < 128 || (inter & 127) != 0) {
        return;
    }

    const uint32_t tok = blockIdx.y;
    const uint32_t hidden_u = static_cast<uint32_t>(hidden);
    const uint32_t cta_row0 = blockIdx.x * ROWS_PER_CTA;
    if (tok >= static_cast<uint32_t>(t) || cta_row0 >= hidden_u) {
        return;
    }

    const uint32_t inter_u = static_cast<uint32_t>(inter);
    const uint32_t top_k_u = static_cast<uint32_t>(top_k);
    const uint32_t h_blocks = hidden_u >> 7;
    const uint32_t i_blocks = inter_u >> 7;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t w_row0 = cta_row0 + wid * ROWS_PER_WARP;

    __shared__ MoeLutSmem smem;

    // Lane 0 owns `total[0..3]` for rows `w_row0 + 0..3` across mixed Base-3 & Sign-1b slots.
    float total[ROWS_PER_WARP];
    #pragma unroll
    for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
        total[r] = 0.0f;
    }

    for (uint32_t s = 0u; s < top_k_u; ++s) {
        const uint32_t pick = tok * top_k_u + s;
        const int32_t eid = route_idx[pick];
        if (eid < 0) {
            continue;
        }
        const uint64_t raw_ptr = expert_ptrs[eid];
        if (raw_ptr == 0ULL) {
            continue;
        }

        const uint8_t* base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(raw_ptr));
        const bool is_b3 = (expert_is_b3[eid] != 0u);
        const uint64_t b_per_blk = is_b3 ? 26ULL : 16ULL;

        const uint64_t w13_mat = static_cast<uint64_t>(inter_u) *
            (static_cast<uint64_t>(h_blocks) * (b_per_blk + 1ULL) + 4ULL);
        const uint8_t* w2_p = base + 2ULL * w13_mat;
        const uint64_t w2_pack_bytes = static_cast<uint64_t>(hidden_u) * i_blocks * b_per_blk;
        const uint64_t w2_bsc_bytes  = static_cast<uint64_t>(hidden_u) * i_blocks;
        const uint8_t* w2_s = w2_p + w2_pack_bytes;

        const float* h_src = h_rot + static_cast<uint64_t>(pick) * inter_u;

        float d_acc[ROWS_PER_WARP];
        #pragma unroll
        for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
            d_acc[r] = 0.0f;
        }

        if (is_b3) {
            const uint32_t d2   = (lane >= 18u) ? 2u : ((lane >= 9u) ? 1u : 0u);
            const uint32_t rem2 = lane - ((d2 == 2u) ? 18u : ((d2 == 1u) ? 9u : 0u));
            const uint32_t d1   = (rem2 >= 6u) ? 2u : ((rem2 >= 3u) ? 1u : 0u);
            const uint32_t d0   = rem2 - ((d1 == 2u) ? 6u : ((d1 == 1u) ? 3u : 0u));

            const uint32_t nz0 = (d0 != 1u) ? 0xFFFFFFFFu : 0u;
            const uint32_t ng0 = (d0 == 0u) ? 0x80000000u : 0u;
            const uint32_t nz1 = (d1 != 1u) ? 0xFFFFFFFFu : 0u;
            const uint32_t ng1 = (d1 == 0u) ? 0x80000000u : 0u;
            const uint32_t nz2 = (d2 != 1u) ? 0xFFFFFFFFu : 0u;
            const uint32_t ng2 = (d2 == 0u) ? 0x80000000u : 0u;

            const uint32_t lut_grp_base = lane * BASE3_GRP_ENTRIES;
            const uint32_t w_i0 = (lane) >> 2,       sh0 = (lane & 3u) << 3;
            const uint32_t w_i1 = (26u + lane) >> 2, sh1 = ((26u + lane) & 3u) << 3;
            const uint32_t w_i2 = (52u + lane) >> 2, sh2 = ((52u + lane) & 3u) << 3;
            const uint32_t w_i3 = (78u + lane) >> 2, sh3 = ((78u + lane) & 3u) << 3;

            const bool aligned4 =
                ((reinterpret_cast<uintptr_t>(w2_p) & static_cast<uintptr_t>(3u)) == 0u) &&
                ((i_blocks & 1u) == 0u);

            // Double-buffered weight bursts across 4-K-block tiles (preloads blk0=0 before loop,
            // issues blk0+4 loads BEFORE consuming current tile to overlap DRAM with LUT+compute).
            uint32_t w_cur[ROWS_PER_WARP];
            if (aligned4) {
                const uint32_t b0_cnt = (i_blocks >= 4u) ? 4u : i_blocks;
                const uint32_t nw0 = (b0_cnt == 4u) ? 26u : ((b0_cnt == 2u) ? 13u : 0u);
                #pragma unroll
                for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                    const uint32_t row = w_row0 + r;
                    if (lane < nw0 && row < hidden_u) {
                        const uint64_t blk_idx = static_cast<uint64_t>(row) * i_blocks;
                        w_cur[r] = reinterpret_cast<const uint32_t*>(w2_p + blk_idx * 26ULL)[lane];
                    } else {
                        w_cur[r] = 0u;
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                    w_cur[r] = 0u;
                }
            }

            for (uint32_t blk0 = 0u; blk0 < i_blocks; blk0 += 4u) {
                const uint32_t b_cnt = (i_blocks - blk0 >= 4u) ? 4u : (i_blocks - blk0);

                build_base3_lut_4blk(
                    smem, h_src, blk0, b_cnt, wid, lane, nz0, ng0, nz1, ng1, nz2, ng2
                );
                __syncthreads();

                uint32_t w_nxt[ROWS_PER_WARP];
                const uint32_t nxt_blk0 = blk0 + 4u;
                if (aligned4 && nxt_blk0 < i_blocks) {
                    const uint32_t nxt_cnt = (i_blocks - nxt_blk0 >= 4u) ? 4u : (i_blocks - nxt_blk0);
                    const uint32_t nw = (nxt_cnt == 4u) ? 26u : ((nxt_cnt == 2u) ? 13u : 0u);
                    #pragma unroll
                    for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                        const uint32_t row = w_row0 + r;
                        if (lane < nw && row < hidden_u) {
                            const uint64_t blk_idx = static_cast<uint64_t>(row) * i_blocks + nxt_blk0;
                            w_nxt[r] = reinterpret_cast<const uint32_t*>(w2_p + blk_idx * 26ULL)[lane];
                        } else {
                            w_nxt[r] = 0u;
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                        w_nxt[r] = 0u;
                    }
                }

                if (aligned4 && b_cnt == 4u) {
                    accum_base3_vec4(
                        smem, w_cur, w2_s, w_row0, hidden_u, i_blocks, blk0, lane, lut_grp_base,
                        w_i0, sh0, w_i1, sh1, w_i2, sh2, w_i3, sh3, d_acc
                    );
                } else if (aligned4 && b_cnt == 2u) {
                    accum_base3_vec2(
                        smem, w_cur, w2_s, w_row0, hidden_u, i_blocks, blk0, lane, lut_grp_base,
                        w_i0, sh0, w_i1, sh1, d_acc
                    );
                } else {
                    accum_base3_tail(
                        smem, w2_p, w2_s, w_row0, hidden_u, i_blocks, blk0, b_cnt, lane, lut_grp_base, d_acc
                    );
                }

                #pragma unroll
                for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
                    w_cur[r] = w_nxt[r];
                }
                __syncthreads();
            }
        } else {
            // Sign-1b 4-bit Complement Power-Set LUT: all 18 blocks (inter=2304) in 1 barrier!
            const bool aligned4 =
                ((reinterpret_cast<uintptr_t>(w2_p) & static_cast<uintptr_t>(3u)) == 0u);

            for (uint32_t blk0 = 0u; blk0 < i_blocks; blk0 += SIGN1B_TILE_BLOCKS) {
                const uint32_t b_cnt = (i_blocks - blk0 >= SIGN1B_TILE_BLOCKS)
                    ? SIGN1B_TILE_BLOCKS
                    : (i_blocks - blk0);

                build_sign1b_4bit_lut(smem, h_src, blk0, b_cnt, wid, lane);
                __syncthreads();

                accum_sign1b_4bit_matrix(
                    smem, w2_p, w2_s, w_row0, hidden_u, i_blocks, blk0, b_cnt, lane, aligned4, d_acc
                );
                __syncthreads();
            }
        }

        const float* w2_r = reinterpret_cast<const float*>(w2_s + w2_bsc_bytes);
        #pragma unroll
        for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
            const uint32_t row = w_row0 + r;
            const float d_sum = warp_sum_xor(d_acc[r]);
            if (lane == 0u && row < hidden_u) {
                total[r] += bf16_roundtrip_f32(d_sum * (w2_r[row] * INV_255));
            }
        }
    }

    if (lane == 0u) {
        const uint64_t out_base = static_cast<uint64_t>(tok) * hidden_u;
        #pragma unroll
        for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
            const uint32_t row = w_row0 + r;
            if (row < hidden_u) {
                out_bf16[out_base + row] = f32_to_bf16_u16(total[r]);
            }
        }
    }
}
