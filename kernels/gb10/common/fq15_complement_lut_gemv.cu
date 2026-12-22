// SPDX-License-Identifier: AGPL-3.0-only
//
// Book of Proof Breakthrough #4:
// Complement-Quotient Subset-Tree LUT & Inclusion-Exclusion Power-Set LUT GEMV Kernels
// for Hadamard-128 FQ15 Sub-2-Bit MoEs on NVIDIA GB10 (sm_121a / sm_120a, B = 1..16).
//
// Mathematical Foundations (Book of Proof Ch. 1.4, 1.6, 3.7, 3.9, 3.10):
//   1. Complement-Quotient Subset-Tree LUT (`FQ15` Base-3, 5 trits/byte, ZERO wire-format change):
//        - Exact wire layout from `atlas-quant::fq15_ternary`:
//            * 128-weight block -> 26 bytes: 25 full 5-trit groups + 1 tail 3-trit byte.
//            * Byte `b = sum_{j=0}^{4} (t_j + 1) * 3^j in [0..=242]`, `t_j in {-1, 0, +1}`.
//        - Complement involution `b -> 242 - b` (Ch. 1.6 Def. 1.6 / Ch. 3.9 Ex. 3.24) negates all
//          5 trits simultaneously with fixed point `b = 121 <-> (0,0,0,0,0)` (`lut[121] = 0.0f`).
//        - All 243 ternary dot products collapse into 122 FP32 LUT entries (`lut[0..121]`), built
//          in parallel across CTA warps with ZERO multiplies and ZERO branches using a 3-way
//          Subset Tree (Ch. 3.10 Ex. 11) + IEEE-754 sign/mask LOP3 bit operations.
//        - Inner-loop decode per Base-3 byte (5 weights) uses ZERO divisions and ZERO magic
//          multiplies; OOB bytes `b > 242` map safely to fixed point `121` (`0.0f`).
//        - Tail byte 25 supports standard `0..26`, `fq15_ternary.rs` `pack_5_trits([t0,t1,t2,0,0])`
//          (`q_free = 4`, bytes `108..134`), AND all 9 Book of Proof Breakthrough 2B surplus states
//          (`q_free = (bc * 19u) >> 9`, `r = bc - 27u * q_free in 0..=26`, complement `26 - r`,
//          fixed point `13`); OOB bytes `> 242` clamp to `bc = 121 -> r = 13` (`0.0f`).
//        - FP32 SMEM LUT (`49,024 B <= 48 KiB` static limit, zero opt-in attribute required):
//            * `M_TILE = 4` (`float4[3064]`): 4x weight reuse for DFlash-2 / DSpark16 verify;
//              1 `LDS.128` + 4 `FFMA` = 20 weight-activation products per decoded byte.
//            * `M == 1` fast path (`float[4][3064]`): batches 4 consecutive K-blocks (512 cols,
//              104 contiguous weight bytes = 26 x uint32_t per row) for 4x fewer barriers and
//              software-pipelined coalesced weight loads.
//
//   2. Inclusion-Exclusion Power-Set LUT (`FQ15` 1-Bit Sign & Bitplane Ternary):
//        - Exact wire layout from `atlas-quant::fq15_ternary`:
//            * 128-weight block -> 16 bytes (LSB-first: bit i == 1 => +1, bit i == 0 => -1).
//        - Complement symmetry `T[m ^ 0xFF] = -T[m]` collapses all 256 8-bit masks into 128 FP32
//          entries per 8-column group (`16 * 128 * 4 B = 8,192 B/token`, `32,768 B` for `M_TILE = 4`).
//        - 16-lane half-warp per output row (2 rows/warp, 100% lane utilization); 1 lookup = 8 weights.
//        - Bitplane ternary `(P, M)` Inclusion-Exclusion helper (`0.5f * (T[P] - T[M])`, Ch. 3.7)
//          identically cancels `P & M` and the global activation sum.
//
// Uniform Launch Geometry (all 3 kernels; requires M >= 1, N >= 1, K >= 128, K % 128 == 0):
//   - Grid         : (ceil(N / 64), ceil(M / 4), 1)
//   - Block        : (512, 1, 1)  (16 warps/CTA, 64 rows/CTA, M_TILE = 4)
//   - Dynamic SMEM : 0 bytes
//
// Self-contained sm_121a / sm_120a kernels: 0 B stack frame, 0 B spills, 0 odd desc[UR].

#include <cuda_bf16.h>
#include <stdint.h>

namespace fq15_complement_detail {

static constexpr uint32_t WARPS_PER_CTA       = 16u;
static constexpr uint32_t BLOCK_THREADS       = WARPS_PER_CTA * 32u; // 512
static constexpr uint32_t M_TILE              = 4u;
static constexpr uint32_t BASE3_ROWS_PER_WARP = 4u;
static constexpr uint32_t ROWS_PER_CTA        = WARPS_PER_CTA * BASE3_ROWS_PER_WARP; // 64
static constexpr uint32_t SIGN1B_PAIRS_WARP   = 2u; // 2 half-warps * 2 pairs = 4 rows/warp -> 64 rows/CTA

// Base-3 Complement-Quotient LUT geometry per 128-col block:
//   25 full groups * 122 entries + 1 tail group * 14 entries = 3,064 entries.
//   4 * 3,064 * 4 B = 49,024 B <= 49,152 B (48 KiB static SMEM limit).
static constexpr uint32_t BASE3_GRP_ENTRIES   = 122u;
static constexpr uint32_t BASE3_TAIL_OFFSET   = 25u * BASE3_GRP_ENTRIES; // 3050
static constexpr uint32_t BASE3_LUT_ENTRIES   = BASE3_TAIL_OFFSET + 14u; // 3064

// 1-Bit Power-Set LUT geometry per 128-col block:
//   16 groups * 128 entries = 2,048 entries.
//   4 * 2,048 * 4 B = 32,768 B (32 KiB static SMEM).
static constexpr uint32_t SIGN1B_LUT_ENTRIES  = 16u * 128u; // 2048

__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_sum_xor(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Branchless, multiply-free trit multiplication t * x for t in {-1, 0, +1}:
//   t == +1 -> mask_nz = 0xFFFFFFFF, mask_neg = 0x00000000 -> +x
//   t ==  0 -> mask_nz = 0x00000000, mask_neg = 0x00000000 -> +0.0f
//   t == -1 -> mask_nz = 0xFFFFFFFF, mask_neg = 0x80000000 -> -x
__device__ __forceinline__ float apply_trit_nomul(float x, uint32_t mask_nz, uint32_t mask_neg) {
    return __uint_as_float((__float_as_uint(x) & mask_nz) ^ mask_neg);
}

// Multiply-free sign flip for s in {-1, +1} via IEEE-754 sign-bit XOR.
__device__ __forceinline__ float flip_sign_nomul(float x, uint32_t sign_mask) {
    return __uint_as_float(__float_as_uint(x) ^ sign_mask);
}

// Non-blocking L2 cache prefetch (emits CCTL.E.PF2 with 0 odd desc[UR]).
__device__ __forceinline__ void prefetch_l2_addr(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

// Decode Base-3 byte `b` for group lane in [0..25]:
//   - Lanes 0..24: Complement involution b -> 242 - b, fixed point 121 (0.0f).
//                  OOB bytes > 242 map safely to 121 (0.0f). ZERO divisions / magic muls.
//   - Lane 25    : Breakthrough 2B surplus extraction q_free = (bc * 19u) >> 9,
//                  r = bc - 27u * q_free in [0..26], complement 26 - r, fixed point 13 (0.0f).
//                  OOB bytes > 242 clamp to bc = 121 -> r = 13 (0.0f).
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

// Lookup single signed Power-Set entry T[mask] from half-table lut128[0..127] via T[~m] = -T[m].
__device__ __forceinline__ float powerset_lookup8(const float* grp_lut128, uint32_t mask) {
    const uint32_t m = mask & 0xFFu;
    const bool neg = (m >= 128u);
    const uint32_t idx = neg ? (m ^ 0xFFu) : m;
    const float v = grp_lut128[idx];
    return neg ? -v : v;
}

// Book of Proof Ch. 3.7 Inclusion-Exclusion bitplane ternary evaluator for 8 weights (P, M):
//   w_i = (+1 if P_i) - (+1 if M_i) in {-1, 0, +1}.
//   0.5f * (T[P] - T[M]) identically cancels P & M and the global sum sum_{i=0}^7 x_i.
__device__ __forceinline__ float powerset_bitplane_ternary_dot8(
    const float* grp_lut128,
    uint32_t pos_mask,
    uint32_t neg_mask
) {
    return 0.5f * (powerset_lookup8(grp_lut128, pos_mask) - powerset_lookup8(grp_lut128, neg_mask));
}

template <typename OutT>
__device__ __forceinline__ void store_output(OutT* dst, float val);

template <>
__device__ __forceinline__ void store_output<__nv_bfloat16>(__nv_bfloat16* dst, float val) {
    *dst = __float2bfloat16_rn(val);
}

template <>
__device__ __forceinline__ void store_output<float>(float* dst, float val) {
    *dst = val;
}

template <typename OutT>
__device__ __forceinline__ void fq15_complement_base3_gemv_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_base3,
    const float* __restrict__ group128_scales,
    OutT* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    const uint32_t m0 = blockIdx.y * M_TILE;
    const uint32_t cta_row0 = blockIdx.x * ROWS_PER_CTA;
    if (M == 0u || N == 0u || K == 0u || (K & 127u) != 0u || m0 >= M || cta_row0 >= N) {
        return;
    }

    const uint32_t m_cnt = (M - m0 >= M_TILE) ? M_TILE : (M - m0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t blocks = K >> 7;

    // Non-blocking L2 prefetch of X cache lines (128 B = 64 BF16s per line) for this token tile.
    {
        const uint32_t lines_per_tok = K >> 6;
        const uint32_t total_lines = m_cnt * lines_per_tok;
        for (uint32_t li = tid; li < total_lines; li += BLOCK_THREADS) {
            const uint32_t t = li / lines_per_tok;
            const uint32_t l = li - t * lines_per_tok;
            prefetch_l2_addr(X + static_cast<uint64_t>(m0 + t) * K + (static_cast<uint64_t>(l) << 6));
        }
    }

    // 49,024 B static SMEM (<= 48 KiB limit):
    //   - f1[4][3064]: 4 consecutive K-blocks for M == 1 (4x fewer barriers, coalesced uint32_t loads)
    //   - f4[3064]   : 4 interleaved tokens for M >= 2 (1x LDS.128 = 20 weight-activation products)
    union alignas(16) Base3LutSmem {
        float  f1[4][BASE3_LUT_ENTRIES];
        float4 f4[BASE3_LUT_ENTRIES];
    };
    __shared__ Base3LutSmem smem;

    // Precompute lane's 3-way Subset-Tree trit bitmasks for lane in [0..26] ONCE (ZERO multiplies).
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

    const uint32_t w_row0 = cta_row0 + wid * BASE3_ROWS_PER_WARP;
    const uint32_t lut_grp_base = lane * BASE3_GRP_ENTRIES;

    // ===================== Fast Path 1: Single-Token (m_cnt == 1) =====================
    // Batches 4 consecutive K-blocks into smem.f1[0..3] with software-pipelined 104-byte
    // coalesced uint32_t loads (26 lanes * 4 B = 104 B = 4 Base-3 blocks per row).
    if (m_cnt == 1u) {
        const __nv_bfloat16* x0p = X + static_cast<uint64_t>(m0) * K;
        float acc[BASE3_ROWS_PER_WARP];
        #pragma unroll
        for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
            acc[r] = 0.0f;
        }

        const bool row_stride_aligned4 =
            ((reinterpret_cast<uintptr_t>(W_base3) & static_cast<uintptr_t>(3u)) == 0u) &&
            ((blocks & 1u) == 0u);

        const uint32_t w_i0 = (lane) >> 2,       sh0 = (lane & 3u) << 3;
        const uint32_t w_i1 = (26u + lane) >> 2, sh1 = ((26u + lane) & 3u) << 3;
        const uint32_t w_i2 = (52u + lane) >> 2, sh2 = ((52u + lane) & 3u) << 3;
        const uint32_t w_i3 = (78u + lane) >> 2, sh3 = ((78u + lane) & 3u) << 3;

        for (uint32_t blk0 = 0u; blk0 < blocks; blk0 += 4u) {
            const uint32_t b_cnt = (blocks - blk0 >= 4u) ? 4u : (blocks - blk0);
            const bool use_vec4 = (b_cnt == 4u) && row_stride_aligned4;

            // Software-pipeline 104-byte weight bursts BEFORE building the 4-block SMEM LUT.
            uint32_t my_w[BASE3_ROWS_PER_WARP];
            if (use_vec4) {
                #pragma unroll
                for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
                    const uint32_t row = w_row0 + r;
                    if (lane < 26u && row < N) {
                        const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + blk0;
                        my_w[r] = reinterpret_cast<const uint32_t*>(W_base3 + blk_idx * 26ULL)[lane];
                    } else {
                        my_w[r] = 0u;
                    }
                }
            }

            // Build 4-block Complement-Quotient Subset-Tree LUTs in parallel across all 16 warps.
            const uint32_t total_bg = b_cnt * 26u;
            for (uint32_t bg = wid; bg < total_bg; bg += WARPS_PER_CTA) {
                const uint32_t sb = (bg >= 78u) ? 3u : ((bg >= 52u) ? 2u : ((bg >= 26u) ? 1u : 0u));
                const uint32_t g = bg - sb * 26u;
                const uint32_t k_base = (blk0 + sb) << 7;
                if (g < 25u) {
                    const uint32_t kb = k_base + g * 5u;
                    const float x0 = __bfloat162float(x0p[kb + 0u]);
                    const float x1 = __bfloat162float(x0p[kb + 1u]);
                    const float x2 = __bfloat162float(x0p[kb + 2u]);
                    const float x3 = __bfloat162float(x0p[kb + 3u]);
                    const float x4 = __bfloat162float(x0p[kb + 4u]);
                    if (lane < 27u) {
                        const float v = apply_trit_nomul(x0, nz0, ng0)
                                      + apply_trit_nomul(x1, nz1, ng1)
                                      + apply_trit_nomul(x2, nz2, ng2);
                        float* dst = &smem.f1[sb][g * BASE3_GRP_ENTRIES];
                        dst[lane]        = v + (-x3 - x4);
                        dst[lane + 27u]  = v - x4;
                        dst[lane + 54u]  = v + (x3 - x4);
                        dst[lane + 81u]  = v - x3;
                        if (lane < 14u) {
                            dst[lane + 108u] = v;
                        }
                    }
                } else if (lane < 14u) {
                    const float x0 = __bfloat162float(x0p[k_base + 125u]);
                    const float x1 = __bfloat162float(x0p[k_base + 126u]);
                    const float x2 = __bfloat162float(x0p[k_base + 127u]);
                    smem.f1[sb][BASE3_TAIL_OFFSET + lane] = apply_trit_nomul(x0, nz0, ng0)
                                                          + apply_trit_nomul(x1, nz1, ng1)
                                                          + apply_trit_nomul(x2, nz2, ng2);
                }
            }
            __syncthreads();

            if (use_vec4) {
                #pragma unroll
                for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
                    const uint32_t row = w_row0 + r;
                    const uint32_t wv = my_w[r];
                    const uint32_t b0 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i0)) >> sh0) & 0xFFu;
                    const uint32_t b1 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i1)) >> sh1) & 0xFFu;
                    const uint32_t b2 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i2)) >> sh2) & 0xFFu;
                    const uint32_t b3 = (__shfl_sync(0xffffffffu, wv, static_cast<int>(w_i3)) >> sh3) & 0xFFu;
                    if (lane < 26u && row < N) {
                        const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + blk0;
                        const float sc0 = (group128_scales != nullptr) ? group128_scales[blk_idx + 0ULL] : 1.0f;
                        const float sc1 = (group128_scales != nullptr) ? group128_scales[blk_idx + 1ULL] : 1.0f;
                        const float sc2 = (group128_scales != nullptr) ? group128_scales[blk_idx + 2ULL] : 1.0f;
                        const float sc3 = (group128_scales != nullptr) ? group128_scales[blk_idx + 3ULL] : 1.0f;
                        uint32_t idx;
                        bool neg;
                        decode_base3_lane(b0, lane, idx, neg);
                        acc[r] = fmaf(smem.f1[0][lut_grp_base + idx], neg ? -sc0 : sc0, acc[r]);
                        decode_base3_lane(b1, lane, idx, neg);
                        acc[r] = fmaf(smem.f1[1][lut_grp_base + idx], neg ? -sc1 : sc1, acc[r]);
                        decode_base3_lane(b2, lane, idx, neg);
                        acc[r] = fmaf(smem.f1[2][lut_grp_base + idx], neg ? -sc2 : sc2, acc[r]);
                        decode_base3_lane(b3, lane, idx, neg);
                        acc[r] = fmaf(smem.f1[3][lut_grp_base + idx], neg ? -sc3 : sc3, acc[r]);
                    }
                }
            } else if (lane < 26u) {
                #pragma unroll
                for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
                    const uint32_t row = w_row0 + r;
                    if (row < N) {
                        for (uint32_t sb = 0u; sb < b_cnt; ++sb) {
                            const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + (blk0 + sb);
                            const uint32_t b = static_cast<uint32_t>(W_base3[blk_idx * 26ULL + lane]);
                            const float sc = (group128_scales != nullptr) ? group128_scales[blk_idx] : 1.0f;
                            uint32_t idx;
                            bool neg;
                            decode_base3_lane(b, lane, idx, neg);
                            acc[r] = fmaf(smem.f1[sb][lut_grp_base + idx], neg ? -sc : sc, acc[r]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
            const uint32_t row = w_row0 + r;
            const float a0 = warp_sum_xor(acc[r]);
            if (lane == 0u && row < N) {
                store_output(Y + static_cast<uint64_t>(m0) * N + row, a0);
            }
        }
        return;
    }

    // ===================== Fast Path 2: Multi-Token (m_cnt = 2..4) =====================
    // Interleaved float4 SMEM LUT (`1x LDS.128` + `4x FFMA` = 20 products per decoded byte)
    // with software-pipelined weight + scale prefetch across consecutive K-blocks.
    const __nv_bfloat16* x0p = X + static_cast<uint64_t>(m0) * K;
    const __nv_bfloat16* x1p = (m_cnt > 1u) ? (X + static_cast<uint64_t>(m0 + 1u) * K) : x0p;
    const __nv_bfloat16* x2p = (m_cnt > 2u) ? (X + static_cast<uint64_t>(m0 + 2u) * K) : x0p;
    const __nv_bfloat16* x3p = (m_cnt > 3u) ? (X + static_cast<uint64_t>(m0 + 3u) * K) : x0p;

    uint32_t b_cur[BASE3_ROWS_PER_WARP];
    float sc_cur[BASE3_ROWS_PER_WARP];
    float acc[BASE3_ROWS_PER_WARP][M_TILE];
    #pragma unroll
    for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
        #pragma unroll
        for (uint32_t t = 0u; t < M_TILE; ++t) {
            acc[r][t] = 0.0f;
        }
        const uint32_t row = w_row0 + r;
        if (lane < 26u && row < N) {
            const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks;
            b_cur[r] = static_cast<uint32_t>(W_base3[blk_idx * 26ULL + lane]);
            sc_cur[r] = (group128_scales != nullptr) ? group128_scales[blk_idx] : 1.0f;
        } else {
            b_cur[r] = 121u;
            sc_cur[r] = 0.0f;
        }
    }

    for (uint32_t blk = 0u; blk < blocks; ++blk) {
        const uint32_t k_base = blk << 7;
        for (uint32_t g = wid; g < 26u; g += WARPS_PER_CTA) {
            if (g < 25u) {
                const uint32_t kb = k_base + g * 5u;
                const float a0 = __bfloat162float(x0p[kb + 0u]);
                const float a1 = __bfloat162float(x0p[kb + 1u]);
                const float a2 = __bfloat162float(x0p[kb + 2u]);
                const float a3 = __bfloat162float(x0p[kb + 3u]);
                const float a4 = __bfloat162float(x0p[kb + 4u]);

                const float b0 = __bfloat162float(x1p[kb + 0u]);
                const float b1 = __bfloat162float(x1p[kb + 1u]);
                const float b2 = __bfloat162float(x1p[kb + 2u]);
                const float b3 = __bfloat162float(x1p[kb + 3u]);
                const float b4 = __bfloat162float(x1p[kb + 4u]);

                const float c0 = __bfloat162float(x2p[kb + 0u]);
                const float c1 = __bfloat162float(x2p[kb + 1u]);
                const float c2 = __bfloat162float(x2p[kb + 2u]);
                const float c3 = __bfloat162float(x2p[kb + 3u]);
                const float c4 = __bfloat162float(x2p[kb + 4u]);

                const float e0 = __bfloat162float(x3p[kb + 0u]);
                const float e1 = __bfloat162float(x3p[kb + 1u]);
                const float e2 = __bfloat162float(x3p[kb + 2u]);
                const float e3 = __bfloat162float(x3p[kb + 3u]);
                const float e4 = __bfloat162float(x3p[kb + 4u]);

                if (lane < 27u) {
                    const float vx = apply_trit_nomul(a0, nz0, ng0)
                                   + apply_trit_nomul(a1, nz1, ng1)
                                   + apply_trit_nomul(a2, nz2, ng2);
                    const float vy = apply_trit_nomul(b0, nz0, ng0)
                                   + apply_trit_nomul(b1, nz1, ng1)
                                   + apply_trit_nomul(b2, nz2, ng2);
                    const float vz = apply_trit_nomul(c0, nz0, ng0)
                                   + apply_trit_nomul(c1, nz1, ng1)
                                   + apply_trit_nomul(c2, nz2, ng2);
                    const float vw = apply_trit_nomul(e0, nz0, ng0)
                                   + apply_trit_nomul(e1, nz1, ng1)
                                   + apply_trit_nomul(e2, nz2, ng2);

                    float4* dst = &smem.f4[g * BASE3_GRP_ENTRIES];
                    dst[lane]       = make_float4(vx + (-a3 - a4), vy + (-b3 - b4), vz + (-c3 - c4), vw + (-e3 - e4));
                    dst[lane + 27u] = make_float4(vx - a4,         vy - b4,         vz - c4,         vw - e4);
                    dst[lane + 54u] = make_float4(vx + (a3 - a4),  vy + (b3 - b4),  vz + (c3 - c4),  vw + (e3 - e4));
                    dst[lane + 81u] = make_float4(vx - a3,         vy - b3,         vz - c3,         vw - e3);
                    if (lane < 14u) {
                        dst[lane + 108u] = make_float4(vx, vy, vz, vw);
                    }
                }
            } else if (lane < 14u) {
                const uint32_t kb = k_base + 125u;
                const float vx = apply_trit_nomul(__bfloat162float(x0p[kb + 0u]), nz0, ng0)
                               + apply_trit_nomul(__bfloat162float(x0p[kb + 1u]), nz1, ng1)
                               + apply_trit_nomul(__bfloat162float(x0p[kb + 2u]), nz2, ng2);
                const float vy = apply_trit_nomul(__bfloat162float(x1p[kb + 0u]), nz0, ng0)
                               + apply_trit_nomul(__bfloat162float(x1p[kb + 1u]), nz1, ng1)
                               + apply_trit_nomul(__bfloat162float(x1p[kb + 2u]), nz2, ng2);
                const float vz = apply_trit_nomul(__bfloat162float(x2p[kb + 0u]), nz0, ng0)
                               + apply_trit_nomul(__bfloat162float(x2p[kb + 1u]), nz1, ng1)
                               + apply_trit_nomul(__bfloat162float(x2p[kb + 2u]), nz2, ng2);
                const float vw = apply_trit_nomul(__bfloat162float(x3p[kb + 0u]), nz0, ng0)
                               + apply_trit_nomul(__bfloat162float(x3p[kb + 1u]), nz1, ng1)
                               + apply_trit_nomul(__bfloat162float(x3p[kb + 2u]), nz2, ng2);
                smem.f4[BASE3_TAIL_OFFSET + lane] = make_float4(vx, vy, vz, vw);
            }
        }
        __syncthreads();

        // Software-pipeline blk + 1 weights and scales before SMEM LUT lookups.
        uint32_t b_nxt[BASE3_ROWS_PER_WARP];
        float sc_nxt[BASE3_ROWS_PER_WARP];
        if (blk + 1u < blocks) {
            #pragma unroll
            for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
                const uint32_t row = w_row0 + r;
                if (lane < 26u && row < N) {
                    const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + (blk + 1u);
                    b_nxt[r] = static_cast<uint32_t>(W_base3[blk_idx * 26ULL + lane]);
                    sc_nxt[r] = (group128_scales != nullptr) ? group128_scales[blk_idx] : 1.0f;
                } else {
                    b_nxt[r] = 121u;
                    sc_nxt[r] = 0.0f;
                }
            }
        }

        if (lane < 26u) {
            #pragma unroll
            for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
                uint32_t idx;
                bool neg;
                decode_base3_lane(b_cur[r], lane, idx, neg);
                const float signed_sc = neg ? -sc_cur[r] : sc_cur[r];
                const float4 v = smem.f4[lut_grp_base + idx];
                acc[r][0] = fmaf(v.x, signed_sc, acc[r][0]);
                acc[r][1] = fmaf(v.y, signed_sc, acc[r][1]);
                acc[r][2] = fmaf(v.z, signed_sc, acc[r][2]);
                acc[r][3] = fmaf(v.w, signed_sc, acc[r][3]);
            }
        }

        #pragma unroll
        for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
            b_cur[r] = b_nxt[r];
            sc_cur[r] = sc_nxt[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0u; r < BASE3_ROWS_PER_WARP; ++r) {
        const uint32_t row = w_row0 + r;
        const float a0 = warp_sum_xor(acc[r][0]);
        if (lane == 0u && row < N) {
            store_output(Y + static_cast<uint64_t>(m0) * N + row, a0);
        }
        if (m_cnt > 1u) {
            const float a1 = warp_sum_xor(acc[r][1]);
            if (lane == 0u && row < N) {
                store_output(Y + static_cast<uint64_t>(m0 + 1u) * N + row, a1);
            }
        }
        if (m_cnt > 2u) {
            const float a2 = warp_sum_xor(acc[r][2]);
            if (lane == 0u && row < N) {
                store_output(Y + static_cast<uint64_t>(m0 + 2u) * N + row, a2);
            }
        }
        if (m_cnt > 3u) {
            const float a3 = warp_sum_xor(acc[r][3]);
            if (lane == 0u && row < N) {
                store_output(Y + static_cast<uint64_t>(m0 + 3u) * N + row, a3);
            }
        }
    }
}

} // namespace fq15_complement_detail

// ============================================================================
// 1. FQ15 Base-3 Complement-Quotient Subset-Tree LUT GEMV (BF16 Output)
//    X               : [M, K] BF16
//    W_base3         : [N, (K / 128) * 26] uint8_t (bit-exact `fq15_ternary.rs`)
//    group128_scales : [N, K / 128] float (or nullptr => 1.0f)
//    Y               : [M, N] BF16
//    Grid: (ceil(N / 64), ceil(M / 4), 1), Block: (512, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2) fq15_complement_base3_gemv_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_base3,
    const float* __restrict__ group128_scales,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    fq15_complement_detail::fq15_complement_base3_gemv_impl<__nv_bfloat16>(
        X, W_base3, group128_scales, Y, M, N, K
    );
}

// ============================================================================
// 2. FQ15 Base-3 Complement-Quotient Subset-Tree LUT GEMV (FP32 Output)
//    X               : [M, K] BF16
//    W_base3         : [N, (K / 128) * 26] uint8_t (bit-exact `fq15_ternary.rs`)
//    group128_scales : [N, K / 128] float (or nullptr => 1.0f)
//    Y               : [M, N] float
//    Grid: (ceil(N / 64), ceil(M / 4), 1), Block: (512, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2) fq15_complement_base3_gemv_fp32out(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_base3,
    const float* __restrict__ group128_scales,
    float* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    fq15_complement_detail::fq15_complement_base3_gemv_impl<float>(
        X, W_base3, group128_scales, Y, M, N, K
    );
}

// ============================================================================
// 3. FQ15 1-Bit Sign Inclusion-Exclusion Power-Set LUT GEMV (BF16 Output)
//    X               : [M, K] BF16
//    W_1bit          : [N, (K / 128) * 16] uint8_t (LSB-first: 1 => +1, 0 => -1)
//    group128_scales : [N, K / 128] float (or nullptr => 1.0f)
//    Y               : [M, N] BF16
//    Grid: (ceil(N / 64), ceil(M / 4), 1), Block: (512, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2) fq15_powerset_1bit_gemv_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_1bit,
    const float* __restrict__ group128_scales,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    using namespace fq15_complement_detail;

    const uint32_t m0 = blockIdx.y * M_TILE;
    const uint32_t cta_row0 = blockIdx.x * ROWS_PER_CTA;
    if (M == 0u || N == 0u || K == 0u || (K & 127u) != 0u || m0 >= M || cta_row0 >= N) {
        return;
    }

    const uint32_t m_cnt = (M - m0 >= M_TILE) ? M_TILE : (M - m0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4;  // 0 or 1 (2 rows per warp, 100% lane util)
    const uint32_t sub  = lane & 15u; // 0..15 (byte / 8-weight group index)
    const uint32_t blocks = K >> 7;

    // Non-blocking L2 prefetch of X cache lines for this token tile.
    {
        const uint32_t lines_per_tok = K >> 6;
        const uint32_t total_lines = m_cnt * lines_per_tok;
        for (uint32_t li = tid; li < total_lines; li += BLOCK_THREADS) {
            const uint32_t t = li / lines_per_tok;
            const uint32_t l = li - t * lines_per_tok;
            prefetch_l2_addr(X + static_cast<uint64_t>(m0 + t) * K + (static_cast<uint64_t>(l) << 6));
        }
    }

    // 32,768 B static SMEM (32 KiB):
    //   - f1[4][2048]: 4 consecutive K-blocks for M == 1 (64 B = 16x uint32_t per row)
    //   - f4[2048]   : 4 interleaved tokens for M >= 2 (1x LDS.128 = 32 products = 8w x 4t)
    union alignas(16) PowerSetLutSmem {
        float  f1[4][SIGN1B_LUT_ENTRIES];
        float4 f4[SIGN1B_LUT_ENTRIES];
    };
    __shared__ PowerSetLutSmem smem;

    // Precompute 5 IEEE-754 sign-flip masks for lower 5 bits of lane (ZERO multiplies).
    const uint32_t sg0 = (lane &  1u) ? 0u : 0x80000000u;
    const uint32_t sg1 = (lane &  2u) ? 0u : 0x80000000u;
    const uint32_t sg2 = (lane &  4u) ? 0u : 0x80000000u;
    const uint32_t sg3 = (lane &  8u) ? 0u : 0x80000000u;
    const uint32_t sg4 = (lane & 16u) ? 0u : 0x80000000u;

    const uint32_t w_row0 = cta_row0 + wid * (2u * SIGN1B_PAIRS_WARP) + half;
    const uint32_t lut_sub_base = sub << 7; // sub * 128

    // ===================== Fast Path 1: Single-Token (m_cnt == 1) =====================
    if (m_cnt == 1u) {
        const __nv_bfloat16* x0p = X + static_cast<uint64_t>(m0) * K;
        float acc[SIGN1B_PAIRS_WARP];
        #pragma unroll
        for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
            acc[p] = 0.0f;
        }

        const bool aligned4 =
            ((reinterpret_cast<uintptr_t>(W_1bit) & static_cast<uintptr_t>(3u)) == 0u);
        const uint32_t half_base = half << 4;
        const uint32_t w_i0 = (sub) >> 2,       sh0 = (sub & 3u) << 3;
        const uint32_t w_i1 = (16u + sub) >> 2, sh1 = ((16u + sub) & 3u) << 3;
        const uint32_t w_i2 = (32u + sub) >> 2, sh2 = ((32u + sub) & 3u) << 3;
        const uint32_t w_i3 = (48u + sub) >> 2, sh3 = ((48u + sub) & 3u) << 3;

        for (uint32_t blk0 = 0u; blk0 < blocks; blk0 += 4u) {
            const uint32_t b_cnt = (blocks - blk0 >= 4u) ? 4u : (blocks - blk0);
            const bool use_vec4 = (b_cnt == 4u) && aligned4;

            // Software-pipeline 64-byte (4-block) coalesced weight loads before LUT build.
            uint32_t my_w[SIGN1B_PAIRS_WARP];
            if (use_vec4) {
                #pragma unroll
                for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
                    const uint32_t row = w_row0 + p * 2u;
                    if (row < N) {
                        const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + blk0;
                        my_w[p] = reinterpret_cast<const uint32_t*>(W_1bit + blk_idx * 16ULL)[sub];
                    } else {
                        my_w[p] = 0u;
                    }
                }
            }

            const uint32_t total_bg = b_cnt * 16u;
            for (uint32_t bg = wid; bg < total_bg; bg += WARPS_PER_CTA) {
                const uint32_t sb = bg >> 4;
                const uint32_t g = bg & 15u;
                const uint32_t kb = ((blk0 + sb) << 7) + (g << 3);
                const float x0 = __bfloat162float(x0p[kb + 0u]);
                const float x1 = __bfloat162float(x0p[kb + 1u]);
                const float x2 = __bfloat162float(x0p[kb + 2u]);
                const float x3 = __bfloat162float(x0p[kb + 3u]);
                const float x4 = __bfloat162float(x0p[kb + 4u]);
                const float x5 = __bfloat162float(x0p[kb + 5u]);
                const float x6 = __bfloat162float(x0p[kb + 6u]);
                const float x7 = __bfloat162float(x0p[kb + 7u]);
                const float base5 = flip_sign_nomul(x0, sg0)
                                  + flip_sign_nomul(x1, sg1)
                                  + flip_sign_nomul(x2, sg2)
                                  + flip_sign_nomul(x3, sg3)
                                  + flip_sign_nomul(x4, sg4);
                float* dst = &smem.f1[sb][g << 7];
                dst[lane]       = base5 + (-x5 - x6 - x7);
                dst[lane + 32u] = base5 + ( x5 - x6 - x7);
                dst[lane + 64u] = base5 + (-x5 + x6 - x7);
                dst[lane + 96u] = base5 + ( x5 + x6 - x7);
            }
            __syncthreads();

            if (use_vec4) {
                #pragma unroll
                for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
                    const uint32_t row = w_row0 + p * 2u;
                    const uint32_t wv = my_w[p];
                    const uint32_t m0b = (__shfl_sync(0xffffffffu, wv, static_cast<int>(half_base + w_i0)) >> sh0) & 0xFFu;
                    const uint32_t m1b = (__shfl_sync(0xffffffffu, wv, static_cast<int>(half_base + w_i1)) >> sh1) & 0xFFu;
                    const uint32_t m2b = (__shfl_sync(0xffffffffu, wv, static_cast<int>(half_base + w_i2)) >> sh2) & 0xFFu;
                    const uint32_t m3b = (__shfl_sync(0xffffffffu, wv, static_cast<int>(half_base + w_i3)) >> sh3) & 0xFFu;
                    if (row < N) {
                        const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + blk0;
                        const float sc0 = (group128_scales != nullptr) ? group128_scales[blk_idx + 0ULL] : 1.0f;
                        const float sc1 = (group128_scales != nullptr) ? group128_scales[blk_idx + 1ULL] : 1.0f;
                        const float sc2 = (group128_scales != nullptr) ? group128_scales[blk_idx + 2ULL] : 1.0f;
                        const float sc3 = (group128_scales != nullptr) ? group128_scales[blk_idx + 3ULL] : 1.0f;
                        {
                            const bool neg = (m0b >= 128u);
                            const uint32_t idx = neg ? (m0b ^ 0xFFu) : m0b;
                            acc[p] = fmaf(smem.f1[0][lut_sub_base + idx], neg ? -sc0 : sc0, acc[p]);
                        }
                        {
                            const bool neg = (m1b >= 128u);
                            const uint32_t idx = neg ? (m1b ^ 0xFFu) : m1b;
                            acc[p] = fmaf(smem.f1[1][lut_sub_base + idx], neg ? -sc1 : sc1, acc[p]);
                        }
                        {
                            const bool neg = (m2b >= 128u);
                            const uint32_t idx = neg ? (m2b ^ 0xFFu) : m2b;
                            acc[p] = fmaf(smem.f1[2][lut_sub_base + idx], neg ? -sc2 : sc2, acc[p]);
                        }
                        {
                            const bool neg = (m3b >= 128u);
                            const uint32_t idx = neg ? (m3b ^ 0xFFu) : m3b;
                            acc[p] = fmaf(smem.f1[3][lut_sub_base + idx], neg ? -sc3 : sc3, acc[p]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
                    const uint32_t row = w_row0 + p * 2u;
                    if (row < N) {
                        for (uint32_t sb = 0u; sb < b_cnt; ++sb) {
                            const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + (blk0 + sb);
                            const uint32_t m = static_cast<uint32_t>(W_1bit[blk_idx * 16ULL + sub]);
                            const float sc = (group128_scales != nullptr) ? group128_scales[blk_idx] : 1.0f;
                            const bool neg = (m >= 128u);
                            const uint32_t idx = neg ? (m ^ 0xFFu) : m;
                            acc[p] = fmaf(smem.f1[sb][lut_sub_base + idx], neg ? -sc : sc, acc[p]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
            const uint32_t row = w_row0 + p * 2u;
            const float a0 = halfwarp_sum_xor(acc[p]);
            if (sub == 0u && row < N) {
                Y[static_cast<uint64_t>(m0) * N + row] = __float2bfloat16_rn(a0);
            }
        }
        return;
    }

    // ===================== Fast Path 2: Multi-Token (m_cnt = 2..4) =====================
    const __nv_bfloat16* x0p = X + static_cast<uint64_t>(m0) * K;
    const __nv_bfloat16* x1p = (m_cnt > 1u) ? (X + static_cast<uint64_t>(m0 + 1u) * K) : x0p;
    const __nv_bfloat16* x2p = (m_cnt > 2u) ? (X + static_cast<uint64_t>(m0 + 2u) * K) : x0p;
    const __nv_bfloat16* x3p = (m_cnt > 3u) ? (X + static_cast<uint64_t>(m0 + 3u) * K) : x0p;

    float acc[SIGN1B_PAIRS_WARP][M_TILE];
    uint32_t m_cur[SIGN1B_PAIRS_WARP];
    float sc_cur[SIGN1B_PAIRS_WARP];
    #pragma unroll
    for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
        #pragma unroll
        for (uint32_t t = 0u; t < M_TILE; ++t) {
            acc[p][t] = 0.0f;
        }
        const uint32_t row = w_row0 + p * 2u;
        if (row < N) {
            const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks;
            m_cur[p] = static_cast<uint32_t>(W_1bit[blk_idx * 16ULL + sub]);
            sc_cur[p] = (group128_scales != nullptr) ? group128_scales[blk_idx] : 1.0f;
        } else {
            m_cur[p] = 0u;
            sc_cur[p] = 0.0f;
        }
    }

    for (uint32_t blk = 0u; blk < blocks; ++blk) {
        const uint32_t k_base = blk << 7;
        for (uint32_t g = wid; g < 16u; g += WARPS_PER_CTA) {
            const uint32_t kb = k_base + (g << 3);
            float4 b5, s00, s01, s10, s11;
            auto eval_tok = [&](
                const __nv_bfloat16* xp,
                float& bo,
                float& o00,
                float& o01,
                float& o10,
                float& o11
            ) {
                const float x0 = __bfloat162float(xp[kb + 0u]);
                const float x1 = __bfloat162float(xp[kb + 1u]);
                const float x2 = __bfloat162float(xp[kb + 2u]);
                const float x3 = __bfloat162float(xp[kb + 3u]);
                const float x4 = __bfloat162float(xp[kb + 4u]);
                const float x5 = __bfloat162float(xp[kb + 5u]);
                const float x6 = __bfloat162float(xp[kb + 6u]);
                const float x7 = __bfloat162float(xp[kb + 7u]);
                bo  = flip_sign_nomul(x0, sg0)
                    + flip_sign_nomul(x1, sg1)
                    + flip_sign_nomul(x2, sg2)
                    + flip_sign_nomul(x3, sg3)
                    + flip_sign_nomul(x4, sg4);
                o00 = -x5 - x6 - x7;
                o01 =  x5 - x6 - x7;
                o10 = -x5 + x6 - x7;
                o11 =  x5 + x6 - x7;
            };
            eval_tok(x0p, b5.x, s00.x, s01.x, s10.x, s11.x);
            eval_tok(x1p, b5.y, s00.y, s01.y, s10.y, s11.y);
            eval_tok(x2p, b5.z, s00.z, s01.z, s10.z, s11.z);
            eval_tok(x3p, b5.w, s00.w, s01.w, s10.w, s11.w);

            float4* dst = &smem.f4[g << 7];
            dst[lane]       = make_float4(b5.x + s00.x, b5.y + s00.y, b5.z + s00.z, b5.w + s00.w);
            dst[lane + 32u] = make_float4(b5.x + s01.x, b5.y + s01.y, b5.z + s01.z, b5.w + s01.w);
            dst[lane + 64u] = make_float4(b5.x + s10.x, b5.y + s10.y, b5.z + s10.z, b5.w + s10.w);
            dst[lane + 96u] = make_float4(b5.x + s11.x, b5.y + s11.y, b5.z + s11.z, b5.w + s11.w);
        }
        __syncthreads();

        uint32_t m_nxt[SIGN1B_PAIRS_WARP];
        float sc_nxt[SIGN1B_PAIRS_WARP];
        if (blk + 1u < blocks) {
            #pragma unroll
            for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
                const uint32_t row = w_row0 + p * 2u;
                if (row < N) {
                    const uint64_t blk_idx = static_cast<uint64_t>(row) * blocks + (blk + 1u);
                    m_nxt[p] = static_cast<uint32_t>(W_1bit[blk_idx * 16ULL + sub]);
                    sc_nxt[p] = (group128_scales != nullptr) ? group128_scales[blk_idx] : 1.0f;
                } else {
                    m_nxt[p] = 0u;
                    sc_nxt[p] = 0.0f;
                }
            }
        }

        #pragma unroll
        for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
            const uint32_t m = m_cur[p];
            const bool neg = (m >= 128u);
            const uint32_t idx = neg ? (m ^ 0xFFu) : m;
            const float signed_sc = neg ? -sc_cur[p] : sc_cur[p];
            const float4 v = smem.f4[lut_sub_base + idx];
            acc[p][0] = fmaf(v.x, signed_sc, acc[p][0]);
            acc[p][1] = fmaf(v.y, signed_sc, acc[p][1]);
            acc[p][2] = fmaf(v.z, signed_sc, acc[p][2]);
            acc[p][3] = fmaf(v.w, signed_sc, acc[p][3]);
        }

        #pragma unroll
        for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
            m_cur[p] = m_nxt[p];
            sc_cur[p] = sc_nxt[p];
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t p = 0u; p < SIGN1B_PAIRS_WARP; ++p) {
        const uint32_t row = w_row0 + p * 2u;
        const float a0 = halfwarp_sum_xor(acc[p][0]);
        if (sub == 0u && row < N) {
            Y[static_cast<uint64_t>(m0) * N + row] = __float2bfloat16_rn(a0);
        }
        if (m_cnt > 1u) {
            const float a1 = halfwarp_sum_xor(acc[p][1]);
            if (sub == 0u && row < N) {
                Y[static_cast<uint64_t>(m0 + 1u) * N + row] = __float2bfloat16_rn(a1);
            }
        }
        if (m_cnt > 2u) {
            const float a2 = halfwarp_sum_xor(acc[p][2]);
            if (sub == 0u && row < N) {
                Y[static_cast<uint64_t>(m0 + 2u) * N + row] = __float2bfloat16_rn(a2);
            }
        }
        if (m_cnt > 3u) {
            const float a3 = halfwarp_sum_xor(acc[p][3]);
            if (sub == 0u && row < N) {
                Y[static_cast<uint64_t>(m0 + 3u) * N + row] = __float2bfloat16_rn(a3);
            }
        }
    }
}
