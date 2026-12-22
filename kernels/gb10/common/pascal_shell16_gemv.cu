// SPDX-License-Identifier: AGPL-3.0-only
//
// In-Register PascalShell16 (Book of Proof Breakthrough #8) GPU Kernels (sm_121a / sm_120a):
//   1. 40-bit PascalShell16 (5 bytes / 16 weights = 2.50 bpw payload, 3-shell E2M1-exact):
//        - Shell 0: c=(3,6,4,2,1) on (0.0, 0.5, 1.0, 1.5, 2.0), nz=13, states=826,579,353,600, off=0
//        - Shell 1: c=(4,6,4,1,1) on (0.0, 0.5, 1.0, 1.5, 3.0), nz=12, states=206,644,838,400, off=826,579,353,600
//        - Shell 2: c=(6,6,2,1,1) on (0.0, 0.5, 1.0, 2.0, 3.0), nz=10, states= 20,664,483,840, off=1,033,224,192,000
//        - Total states = 1,053,888,675,840 < 2^40 (bit-exact match with atlas-quant::proof_codecs::PascalShell16).
//        - Out-of-range codes (>= 1,053,888,675,840) fail safely to all-zero nibbles / 0.0 weights.
//   2. 24-bit PascalShell16_24Bit (3 bytes / 16 weights = 1.50 bpw payload + per-128 scale, 5-shell E2M1-exact):
//        - Shell 0: c=(10,4,2) on (0.0, 1.0, 2.0), nz=6, states=7,687,680, off=0
//        - Shell 1: c=(7, 9,0) on (0.0, 1.0),      nz=9, states=5,857,280, off=7,687,680
//        - Shell 2: c=(10,5,1) on (0.0, 1.0, 2.0), nz=6, states=3,075,072, off=13,544,960
//        - Shell 3: c=(12,3,1) on (0.0, 1.5, 3.0), nz=4, states=  116,480, off=16,620,032
//        - Shell 4: c=(12,4,0) on (0.0, 0.5),      nz=4, states=   29,120, off=16,736,512
//        - Total states = 16,765,632 < 2^24 (99.93% fill; bit-exact match with proof_codecs::PascalShell16_24Bit).
//        - Out-of-range codes (>= 16,765,632) fail safely to 0.0 weights.
//
// Implementation highlights:
//   - 4-bit register-only Pascal quad-peel + 256-byte complete C(8, k) SMEM table (only 2 peel4
//     steps + 1 LDS.U8 to unrank any 16-bit combination; 1 peel4 + 1 LDS.U8 for 40-bit Stage 1;
//     56-byte O(1) LUT for 40-bit Stage 2; O(1) bit ops for 40-bit Stage 3 and 24-bit Stage 1).
//   - Shift-0 exact __umulhi reciprocal division for every mixed-radix modulus (zero hardware divide).
//   - Coalesced 128-bit (uint4) warp bursts (128 blocks = 640 B for 40-bit, 384 B for 24-bit) with
//     32-block __shfl_sync and unaligned byte tail fallbacks for arbitrary K % 16 == 0 and row alignment.
//   - Zero local stack arrays -> 0 B stack frame, 0 B spill stores/loads on sm_121a & sm_120a, 0 odd desc[UR].
//   - Full 64-bit byte/element offset arithmetic for matrices exceeding 4 GiB.
// Self-contained sm_121a/sm_120a kernel with zero external includes.

#include <cuda_bf16.h>
#include <stdint.h>

namespace pascal_shell16_detail {

// 40-bit PascalShell16 exact shell offsets and total codeword count.
static constexpr uint64_t SHELL40_OFF1  = 826579353600ULL;
static constexpr uint64_t SHELL40_OFF2  = 1033224192000ULL;
static constexpr uint64_t SHELL40_TOTAL = 1053888675840ULL;

// 24-bit PascalShell16_24Bit exact shell offsets and total codeword count.
static constexpr uint32_t SHELL24_OFF1  = 7687680u;
static constexpr uint32_t SHELL24_OFF2  = 13544960u;
static constexpr uint32_t SHELL24_OFF3  = 16620032u;
static constexpr uint32_t SHELL24_OFF4  = 16736512u;
static constexpr uint32_t SHELL24_TOTAL = 16765632u;

// Complete lexicographic unrank(8, k, r) bitmask table for k = 0..8 (sum C(8, k) = 256 bytes).
// Staged into shared memory once per CTA (2 byte loads/thread) for zero constant-cache serialization.
__device__ __constant__ uint8_t C_U8[256] = {
    0x00u, 0x01u, 0x02u, 0x04u, 0x08u, 0x10u, 0x20u, 0x40u, 0x80u, 0x03u, 0x05u, 0x09u, 0x11u, 0x21u, 0x41u, 0x81u,
    0x06u, 0x0Au, 0x12u, 0x22u, 0x42u, 0x82u, 0x0Cu, 0x14u, 0x24u, 0x44u, 0x84u, 0x18u, 0x28u, 0x48u, 0x88u, 0x30u,
    0x50u, 0x90u, 0x60u, 0xA0u, 0xC0u, 0x07u, 0x0Bu, 0x13u, 0x23u, 0x43u, 0x83u, 0x0Du, 0x15u, 0x25u, 0x45u, 0x85u,
    0x19u, 0x29u, 0x49u, 0x89u, 0x31u, 0x51u, 0x91u, 0x61u, 0xA1u, 0xC1u, 0x0Eu, 0x16u, 0x26u, 0x46u, 0x86u, 0x1Au,
    0x2Au, 0x4Au, 0x8Au, 0x32u, 0x52u, 0x92u, 0x62u, 0xA2u, 0xC2u, 0x1Cu, 0x2Cu, 0x4Cu, 0x8Cu, 0x34u, 0x54u, 0x94u,
    0x64u, 0xA4u, 0xC4u, 0x38u, 0x58u, 0x98u, 0x68u, 0xA8u, 0xC8u, 0x70u, 0xB0u, 0xD0u, 0xE0u, 0x0Fu, 0x17u, 0x27u,
    0x47u, 0x87u, 0x1Bu, 0x2Bu, 0x4Bu, 0x8Bu, 0x33u, 0x53u, 0x93u, 0x63u, 0xA3u, 0xC3u, 0x1Du, 0x2Du, 0x4Du, 0x8Du,
    0x35u, 0x55u, 0x95u, 0x65u, 0xA5u, 0xC5u, 0x39u, 0x59u, 0x99u, 0x69u, 0xA9u, 0xC9u, 0x71u, 0xB1u, 0xD1u, 0xE1u,
    0x1Eu, 0x2Eu, 0x4Eu, 0x8Eu, 0x36u, 0x56u, 0x96u, 0x66u, 0xA6u, 0xC6u, 0x3Au, 0x5Au, 0x9Au, 0x6Au, 0xAAu, 0xCAu,
    0x72u, 0xB2u, 0xD2u, 0xE2u, 0x3Cu, 0x5Cu, 0x9Cu, 0x6Cu, 0xACu, 0xCCu, 0x74u, 0xB4u, 0xD4u, 0xE4u, 0x78u, 0xB8u,
    0xD8u, 0xE8u, 0xF0u, 0x1Fu, 0x2Fu, 0x4Fu, 0x8Fu, 0x37u, 0x57u, 0x97u, 0x67u, 0xA7u, 0xC7u, 0x3Bu, 0x5Bu, 0x9Bu,
    0x6Bu, 0xABu, 0xCBu, 0x73u, 0xB3u, 0xD3u, 0xE3u, 0x3Du, 0x5Du, 0x9Du, 0x6Du, 0xADu, 0xCDu, 0x75u, 0xB5u, 0xD5u,
    0xE5u, 0x79u, 0xB9u, 0xD9u, 0xE9u, 0xF1u, 0x3Eu, 0x5Eu, 0x9Eu, 0x6Eu, 0xAEu, 0xCEu, 0x76u, 0xB6u, 0xD6u, 0xE6u,
    0x7Au, 0xBAu, 0xDAu, 0xEAu, 0xF2u, 0x7Cu, 0xBCu, 0xDCu, 0xECu, 0xF4u, 0xF8u, 0x3Fu, 0x5Fu, 0x9Fu, 0x6Fu, 0xAFu,
    0xCFu, 0x77u, 0xB7u, 0xD7u, 0xE7u, 0x7Bu, 0xBBu, 0xDBu, 0xEBu, 0xF3u, 0x7Du, 0xBDu, 0xDDu, 0xEDu, 0xF5u, 0xF9u,
    0x7Eu, 0xBEu, 0xDEu, 0xEEu, 0xF6u, 0xFAu, 0xFCu, 0x7Fu, 0xBFu, 0xDFu, 0xEFu, 0xF7u, 0xFBu, 0xFDu, 0xFEu, 0xFFu,
};

// Cumulative start offsets into C_U8 for k = 0..8.
__device__ __constant__ uint8_t C_U8_OFF[9] = {0u, 1u, 9u, 37u, 93u, 163u, 219u, 247u, 255u};

// 40-bit Stage 2 bitmasks: [0..34] = C(7,4), [35..49] = C(6,4), [50..55] = C(4,2) (56 bytes).
__device__ __constant__ uint8_t C_ST2[56] = {
    0x0Fu, 0x17u, 0x27u, 0x47u, 0x1Bu, 0x2Bu, 0x4Bu, 0x33u, 0x53u, 0x63u, 0x1Du, 0x2Du, 0x4Du, 0x35u, 0x55u, 0x65u,
    0x39u, 0x59u, 0x69u, 0x71u, 0x1Eu, 0x2Eu, 0x4Eu, 0x36u, 0x56u, 0x66u, 0x3Au, 0x5Au, 0x6Au, 0x72u, 0x3Cu, 0x5Cu,
    0x6Cu, 0x74u, 0x78u, 0x0Fu, 0x17u, 0x27u, 0x1Bu, 0x2Bu, 0x33u, 0x1Du, 0x2Du, 0x35u, 0x39u, 0x1Eu, 0x2Eu, 0x36u,
    0x3Au, 0x3Cu, 0x03u, 0x05u, 0x09u, 0x06u, 0x0Au, 0x0Cu,
};

// 24-bit Shell 0 Stage 1 complement masks: 0x3F ^ unrank(6, 4, r1) gives the 2 hi positions (15 bytes).
__device__ __constant__ uint8_t C_C6_4_HI[15] = {
    0x30u, 0x28u, 0x18u, 0x24u, 0x14u, 0x0Cu, 0x22u, 0x12u, 0x0Au, 0x06u, 0x21u, 0x11u, 0x09u, 0x05u, 0x03u,
};

// Packed 4-element Pascal row-8 quads {C(8, k-4) | C(8, k-3)<<16, C(8, k-2) | C(8, k-1)<<16} for k = 0..12.
__device__ __constant__ uint2 C_Q8[13] = {
    {0u, 0u},
    {0u, 1u << 16},
    {0u, 1u | (8u << 16)},
    {1u << 16, 8u | (28u << 16)},
    {1u | (8u << 16), 28u | (56u << 16)},
    {8u | (28u << 16), 56u | (70u << 16)},
    {28u | (56u << 16), 70u | (56u << 16)},
    {56u | (70u << 16), 56u | (28u << 16)},
    {70u | (56u << 16), 28u | (8u << 16)},
    {56u | (28u << 16), 8u | (1u << 16)},
    {28u | (8u << 16), 1u},
    {8u | (1u << 16), 0u},
    {1u, 0u},
};

// Packed row-12 quads for 40-bit shells (k0 = 3, 4, 6) and 24-bit shells (c0 = 10, 7, 10, 12, 12).
__device__ __constant__ uint2 C_Q12_40[3] = {
    {0u | (1u << 16), 12u | (66u << 16)},      // sh0: k0 = 3
    {1u | (12u << 16), 66u | (220u << 16)},    // sh1: k0 = 4
    {66u | (220u << 16), 495u | (792u << 16)}, // sh2: k0 = 6
};

__device__ __constant__ uint2 C_Q12_24[5] = {
    {924u | (792u << 16), 495u | (220u << 16)}, // sh0: c0 = 10
    {220u | (495u << 16), 792u | (924u << 16)}, // sh1: c0 = 7
    {924u | (792u << 16), 495u | (220u << 16)}, // sh2: c0 = 10
    {495u | (220u << 16), 66u | (12u << 16)},   // sh3: c0 = 12
    {495u | (220u << 16), 66u | (12u << 16)},   // sh4: c0 = 12
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Pure-register 4-bit lexicographic Pascal peel given packed quad
// q = {C(m-3, k-4) | C(m-3, k-3)<<16, C(m-3, k-2) | C(m-3, k-1)<<16}.
// Matches proof_codecs.rs::unrank_subset bit-for-bit over 4 consecutive positions.
__device__ __forceinline__ uint32_t peel4_u64(uint2 q, uint32_t& rank, int& rem_k) {
    const uint32_t c4 = q.x & 0xFFFFu;
    const uint32_t c3 = q.x >> 16;
    const uint32_t c2 = q.y & 0xFFFFu;
    const uint32_t c1 = q.y >> 16;

    const uint32_t t0 = c4 + c1 + 3u * (c3 + c2);
    const uint32_t b0 = (rank < t0) ? 1u : 0u;
    if (!b0) rank -= t0;

    const uint32_t d3 = b0 ? c4 : c3;
    const uint32_t d2 = b0 ? c3 : c2;
    const uint32_t d1 = b0 ? c2 : c1;
    const uint32_t t1 = d3 + d1 + 2u * d2;
    const uint32_t b1 = (rank < t1) ? 1u : 0u;
    if (!b1) rank -= t1;

    const uint32_t e2 = b1 ? d3 : d2;
    const uint32_t e1 = b1 ? d2 : d1;
    const uint32_t t2 = e2 + e1;
    const uint32_t b2 = (rank < t2) ? 1u : 0u;
    if (!b2) rank -= t2;

    const uint32_t f1 = b2 ? e2 : e1;
    const uint32_t b3 = (rank < f1) ? 1u : 0u;
    if (!b3) rank -= f1;

    rem_k -= static_cast<int>(b0 + b1 + b2 + b3);
    return b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
}

// Unrank a 16-bit lexicographic k-subset using 2 peel4 steps + 1 LDS.U8 from s_u8[256].
__device__ __forceinline__ uint32_t unrank16_u8(
    int k,
    uint32_t rank,
    uint2 q12,
    const uint2* __restrict__ s_q8,
    const uint8_t* __restrict__ s_u8,
    const uint8_t* __restrict__ s_u8_off
) {
    int rem_k = k;
    const uint32_t n0 = peel4_u64(q12, rank, rem_k);
    const uint32_t n1 = peel4_u64(s_q8[rem_k], rank, rem_k);
    const uint32_t hi8 = static_cast<uint32_t>(s_u8[static_cast<uint32_t>(s_u8_off[rem_k]) + rank]);
    return n0 | (n1 << 4) | (hi8 << 8);
}

// Dense-space decoded representation of a 40-bit PascalShell16 block:
//   nz_mask : 16-bit mask of non-zero lanes (popcount = 13, 12, or 10)
//   d_m1    : dense nz-indexed mask of class 1 (0.5)
//   d2_sub  : dense n2-indexed mask of class 2 (1.0) among non-(class 0,1) lanes
//   idx4    : position in 0..n3-1 of the single class 4 lane (2.0 or 3.0)
//   signs   : dense nz-indexed sign bits (1 = negative, 0 = positive)
//   sh      : shell index in {0, 1, 2}
// Out-of-range code40 >= SHELL40_TOTAL sets nz_mask = 0 (safe all-zero output).
struct Decoded40Dense {
    uint32_t nz_mask;
    uint32_t d_m1;
    uint32_t d2_sub;
    uint32_t idx4;
    uint32_t signs;
    uint32_t sh;
};

__device__ __forceinline__ Decoded40Dense decode_code40_dense(
    uint64_t code40,
    const uint2* __restrict__ s_q12,
    const uint2* __restrict__ s_q8,
    const uint8_t* __restrict__ s_u8,
    const uint8_t* __restrict__ s_u8_off,
    const uint8_t* __restrict__ s_st2
) {
    Decoded40Dense out = {0u, 0u, 0u, 0u, 0u, 0u};
    if (code40 >= SHELL40_TOTAL) {
        return out;
    }

    uint32_t sh = 0u;
    uint64_t local_idx = code40;
    if (code40 >= SHELL40_OFF1) {
        if (code40 < SHELL40_OFF2) {
            sh = 1u;
            local_idx = code40 - SHELL40_OFF1;
        } else {
            sh = 2u;
            local_idx = code40 - SHELL40_OFF2;
        }
    }

    const uint32_t nz    = (sh == 0u) ? 13u : ((sh == 1u) ? 12u : 10u);
    const int k0         = static_cast<int>(16u - nz); // 3, 4, 6
    const uint32_t signs = static_cast<uint32_t>(local_idx) & ((1u << nz) - 1u);
    const uint32_t perm  = static_cast<uint32_t>(local_idx >> nz);

    // Exact shift-0 reciprocal division for every shell's (m3, m2, m1).
    const uint32_t m3   = (sh == 0u) ? 3u : 2u;
    const uint32_t mul3 = (sh == 0u) ? 0x55555556u : 0x80000000u;
    const uint32_t m2   = (sh == 0u) ? 35u : ((sh == 1u) ? 15u : 6u);
    const uint32_t mul2 = (sh == 0u) ? 0x07507508u : ((sh == 1u) ? 0x11111112u : 0x2AAAAAABu);
    const uint32_t m1   = (sh == 0u) ? 1716u : ((sh == 1u) ? 924u : 210u);
    const uint32_t mul1 = (sh == 0u) ? 0x002630EFu : ((sh == 1u) ? 0x0046ED2Au : 0x01381382u);

    const uint32_t q3 = __umulhi(perm, mul3);
    const uint32_t r3 = perm - q3 * m3;
    const uint32_t q2 = __umulhi(q3, mul2);
    const uint32_t r2 = q3 - q2 * m2;
    const uint32_t r0 = __umulhi(q2, mul1);
    uint32_t r1       = q2 - r0 * m1;

    // Stage 0: peel k0 zeros out of 0..15 -> 2 peel4 + 1 LDS.U8.
    const uint32_t nz_mask = 0xFFFFu ^ unrank16_u8(k0, r0, s_q12[sh], s_q8, s_u8, s_u8_off);

    // Stage 1: peel 6 class-1 slots out of dense 0..nz-1 -> 0-1 peel4 + 1 LDS.U8.
    int rem_k1 = 6;
    uint32_t d_m1 = 0u;
    int sh1 = 0;
    if (sh == 0u) {
        // n1 = 13: bit 0 uses C(12, 5) = 792.
        const uint32_t take = (r1 < 792u) ? 1u : 0u;
        if (!take) r1 -= 792u;
        rem_k1 -= static_cast<int>(take);
        d_m1 = take;
        sh1 = 1;
    }
    if (sh == 2u) {
        // n1 = 10: first 2 bits use C(8,4)=70, C(8,5)=56 (thresholds 70, 126, 182).
        uint32_t bits2;
        if (r1 < 70u)       { bits2 = 3u; rem_k1 = 4; }
        else if (r1 < 126u) { bits2 = 1u; r1 -= 70u;  rem_k1 = 5; }
        else if (r1 < 182u) { bits2 = 2u; r1 -= 126u; rem_k1 = 5; }
        else                { bits2 = 0u; r1 -= 182u; rem_k1 = 6; }
        d_m1 = bits2;
        sh1 = 2;
    } else {
        d_m1 |= peel4_u64(s_q8[rem_k1], r1, rem_k1) << sh1;
        sh1 += 4;
    }
    d_m1 |= static_cast<uint32_t>(s_u8[static_cast<uint32_t>(s_u8_off[rem_k1]) + r1]) << sh1;

    // Stage 2: O(1) lookup from 56-byte s_st2.
    const uint32_t st2_off = (sh == 0u) ? 0u : ((sh == 1u) ? 35u : 50u);
    const uint32_t d2_sub = static_cast<uint32_t>(s_st2[st2_off + r2]);

    // Stage 3: O(1) index of the single class-4 lane among remaining 3 (sh0) or 2 (sh1,2) slots.
    const uint32_t idx4 = (sh == 0u) ? (2u - r3) : (1u - r3);

    out.nz_mask = nz_mask;
    out.d_m1 = d_m1;
    out.d2_sub = d2_sub;
    out.idx4 = idx4;
    out.signs = signs;
    out.sh = sh;
    return out;
}

__device__ __forceinline__ float dot_decoded40_block16(
    const Decoded40Dense& d,
    const __nv_bfloat16* __restrict__ x_blk
) {
    if (d.nz_mask == 0u) {
        return 0.0f;
    }

    const float val3 = (d.sh == 2u) ? 2.0f : 1.5f;
    const float val4 = (d.sh == 0u) ? 2.0f : 3.0f;

    float dot = 0.0f;
    uint32_t d_m1 = d.d_m1;
    uint32_t d2_sub = d.d2_sub;
    uint32_t s = d.signs;
    uint32_t d3_cnt = 0u;

    auto step = [&](float xv, uint32_t bit) {
        if (d.nz_mask & bit) {
            float w;
            if (d_m1 & 1u) {
                w = 0.5f;
            } else {
                if (d2_sub & 1u) {
                    w = 1.0f;
                } else {
                    w = (d3_cnt == d.idx4) ? val4 : val3;
                    ++d3_cnt;
                }
                d2_sub >>= 1u;
            }
            d_m1 >>= 1u;
            if (s & 1u) w = -w;
            s >>= 1u;
            dot = fmaf(xv, w, dot);
        }
    };

    // Half-at-a-time 128-bit activation loads keep register pressure low for high occupancy.
    {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_blk);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xb[j]);
            step(xf.x, 1u << (2 * j));
            step(xf.y, 1u << (2 * j + 1));
        }
    }
    {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_blk + 8);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xb[j]);
            step(xf.x, 1u << (8 + 2 * j));
            step(xf.y, 1u << (8 + 2 * j + 1));
        }
    }

    return dot;
}

__device__ __forceinline__ float decode_code24_dot_block16(
    uint32_t code24,
    const __nv_bfloat16* __restrict__ x_blk,
    const uint2* __restrict__ s_q12,
    const uint2* __restrict__ s_q8,
    const uint8_t* __restrict__ s_u8,
    const uint8_t* __restrict__ s_u8_off,
    const uint8_t* __restrict__ s_c6_4_hi
) {
    if (code24 >= SHELL24_TOTAL) {
        return 0.0f;
    }

    const uint32_t sh = static_cast<uint32_t>(code24 >= SHELL24_OFF1)
                      + static_cast<uint32_t>(code24 >= SHELL24_OFF2)
                      + static_cast<uint32_t>(code24 >= SHELL24_OFF3)
                      + static_cast<uint32_t>(code24 >= SHELL24_OFF4);

    const uint32_t off = (sh == 0u) ? 0u
                       : ((sh == 1u) ? SHELL24_OFF1
                       : ((sh == 2u) ? SHELL24_OFF2
                       : ((sh == 3u) ? SHELL24_OFF3 : SHELL24_OFF4)));
    const uint32_t rel = code24 - off;
    const uint32_t nz  = (sh == 1u) ? 9u : ((sh >= 3u) ? 4u : 6u);
    const int c0       = static_cast<int>(16u - nz);
    const uint32_t m1  = (sh == 0u) ? 15u : ((sh == 2u) ? 6u : ((sh == 3u) ? 4u : 1u));
    const uint32_t mul = (sh == 0u) ? 0x11111112u : ((sh == 2u) ? 0x2AAAAAABu : 0x40000000u);
    const float l_mid  = (sh == 3u) ? 1.5f : ((sh == 4u) ? 0.5f : 1.0f);

    uint32_t signs      = rel & ((1u << nz) - 1u);
    const uint32_t perm = rel >> nz;

    const uint32_t r0 = (m1 == 1u) ? perm : __umulhi(perm, mul);
    const uint32_t r1 = perm - r0 * m1;

    // Stage 0: peel c0 zeros -> 2 peel4 + 1 LDS.U8.
    const uint32_t nz_mask = 0xFFFFu ^ unrank16_u8(c0, r0, s_q12[sh], s_q8, s_u8, s_u8_off);

    // Stage 1: O(1) dense nz-indexed mask of hi-level positions (val == 2 * l_mid).
    uint32_t hi_nz = (m1 == 15u) ? static_cast<uint32_t>(s_c6_4_hi[r1])
                   : ((m1 > 1u) ? (1u << (m1 - 1u - r1)) : 0u);

    float sum = 0.0f;
    // Half-at-a-time 128-bit BF16 loads with exact bitwise +/-1.0f and +/-2.0f synthesis.
    {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_blk);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xb[j]);
            if (nz_mask & (1u << (2 * j))) {
                const float w = __uint_as_float(
                    (0x3F800000u + ((hi_nz & 1u) << 23)) | ((signs & 1u) << 31)
                );
                signs >>= 1u;
                hi_nz >>= 1u;
                sum = fmaf(xf.x, w, sum);
            }
            if (nz_mask & (1u << (2 * j + 1))) {
                const float w = __uint_as_float(
                    (0x3F800000u + ((hi_nz & 1u) << 23)) | ((signs & 1u) << 31)
                );
                signs >>= 1u;
                hi_nz >>= 1u;
                sum = fmaf(xf.y, w, sum);
            }
        }
    }
    {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_blk + 8);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xb[j]);
            if (nz_mask & (1u << (8 + 2 * j))) {
                const float w = __uint_as_float(
                    (0x3F800000u + ((hi_nz & 1u) << 23)) | ((signs & 1u) << 31)
                );
                signs >>= 1u;
                hi_nz >>= 1u;
                sum = fmaf(xf.x, w, sum);
            }
            if (nz_mask & (1u << (8 + 2 * j + 1))) {
                const float w = __uint_as_float(
                    (0x3F800000u + ((hi_nz & 1u) << 23)) | ((signs & 1u) << 31)
                );
                signs >>= 1u;
                hi_nz >>= 1u;
                sum = fmaf(xf.y, w, sum);
            }
        }
    }

    return sum * l_mid;
}

__device__ __forceinline__ uint64_t load_code40_unaligned(const uint8_t* __restrict__ p) {
    return static_cast<uint64_t>(__ldg(p))
         | (static_cast<uint64_t>(__ldg(p + 1)) << 8)
         | (static_cast<uint64_t>(__ldg(p + 2)) << 16)
         | (static_cast<uint64_t>(__ldg(p + 3)) << 24)
         | (static_cast<uint64_t>(__ldg(p + 4)) << 32);
}

// Coalesced warp loader for 32 consecutive 5-byte (40-bit) blocks (160 bytes = 40 uint32_t).
__device__ __forceinline__ uint64_t load_code40_warp_coalesced(
    const uint8_t* __restrict__ w_base,
    uint32_t lane
) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_base);
    const uint32_t w0 = __ldg(w32 + lane);
    const uint32_t w1 = (lane < 8u) ? __ldg(w32 + 32u + lane) : 0u;

    const uint32_t byte_off = lane * 5u;
    const uint32_t wi = byte_off >> 2u;         // 0..38
    const uint32_t bit_sh = (byte_off & 3u) << 3u;

    const uint32_t lo0 = __shfl_sync(0xffffffffu, w0, static_cast<int>(wi & 31u));
    const uint32_t lo1 = __shfl_sync(0xffffffffu, w1, static_cast<int>(wi & 7u));
    const uint32_t lo  = (wi < 32u) ? lo0 : lo1;

    const uint32_t wi1 = wi + 1u;               // 1..39
    const uint32_t hi0 = __shfl_sync(0xffffffffu, w0, static_cast<int>(wi1 & 31u));
    const uint32_t hi1 = __shfl_sync(0xffffffffu, w1, static_cast<int>(wi1 & 7u));
    const uint32_t hi  = (wi1 < 32u) ? hi0 : hi1;

    const uint32_t code_lo = __funnelshift_r(lo, hi, bit_sh);
    const uint32_t code_hi = (hi >> bit_sh) & 0xFFu;
    return static_cast<uint64_t>(code_lo) | (static_cast<uint64_t>(code_hi) << 32);
}

__device__ __forceinline__ uint32_t load_code24_unaligned(const uint8_t* __restrict__ p) {
    return static_cast<uint32_t>(__ldg(p))
         | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
         | (static_cast<uint32_t>(__ldg(p + 2)) << 16);
}

// Coalesced warp loader for 32 consecutive 3-byte (24-bit) blocks (96 bytes = 24 uint32_t).
__device__ __forceinline__ uint32_t load_code24_warp_coalesced(
    const uint8_t* __restrict__ w_base,
    uint32_t lane
) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_base);
    const uint32_t word = (lane < 24u) ? __ldg(w32 + lane) : 0u;
    const uint32_t byte_off = lane * 3u;
    const uint32_t wi = byte_off >> 2u;            // 0..23
    const uint32_t bit_sh = (byte_off & 3u) << 3u; // 0, 8, 16, 24
    const uint32_t lo = __shfl_sync(0xffffffffu, word, static_cast<int>(wi));
    const uint32_t hi = __shfl_sync(0xffffffffu, word, static_cast<int>(wi + 1u));
    return __funnelshift_r(lo, hi, bit_sh) & 0x00FFFFFFu;
}

// Shared core for 40-bit PascalShell16 GEMV (BF16 or FP32 output).
template <bool FP32_OUT>
__device__ __forceinline__ void pascal_shell16_gemv_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const float* __restrict__ block_scales,
    void* __restrict__ Y_out,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    const uint32_t m = blockIdx.y;
    if (m >= M || K == 0u || (K & 15u) != 0u) {
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint8_t s_u8[256];
    __shared__ uint8_t s_u8_off[9];
    __shared__ uint8_t s_st2[56];
    __shared__ uint2 s_q8[8];
    __shared__ uint2 s_q12[3];
    __shared__ __align__(16) uint32_t s_w[4][160]; // 640 B (128 blocks) per warp

    s_u8[tid] = C_U8[tid];
    s_u8[tid + 128u] = C_U8[tid + 128u];
    if (tid < 56u) s_st2[tid] = C_ST2[tid];
    if (tid < 9u)  s_u8_off[tid] = C_U8_OFF[tid];
    if (tid < 8u)  s_q8[tid] = C_Q8[tid];
    if (tid < 3u)  s_q12[tid] = C_Q12_40[tid];
    __syncthreads();

    const uint32_t n = (blockIdx.x << 2) + wid;
    if (n >= N) {
        return;
    }

    const uint32_t num_blk16 = K >> 4;
    const uint64_t row_bytes = static_cast<uint64_t>(num_blk16) * 5ULL;

    const __nv_bfloat16* x_row = X + static_cast<uint64_t>(m) * static_cast<uint64_t>(K);
    const uint8_t* w_row = W_packed + static_cast<uint64_t>(n) * row_bytes;
    const float* s_row = (block_scales != nullptr)
        ? (block_scales + static_cast<uint64_t>(n) * static_cast<uint64_t>(num_blk16))
        : nullptr;

    float acc = 0.0f;
    uint32_t b_base = 0u;

    // Tier 1: 128-block (640-byte = 40 uint4) 128-bit coalesced warp bursts when 16-byte aligned.
    if ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) {
        const bool s_aligned16 = (s_row != nullptr)
                              && ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u);
        for (; b_base + 128u <= num_blk16; b_base += 128u) {
            const uint4* w128 = reinterpret_cast<const uint4*>(
                w_row + static_cast<uint64_t>(b_base) * 5ULL
            );
            __syncwarp();
            reinterpret_cast<uint4*>(s_w[wid])[lane] = __ldg(w128 + lane);
            if (lane < 8u) {
                reinterpret_cast<uint4*>(s_w[wid])[32u + lane] = __ldg(w128 + 32u + lane);
            }
            __syncwarp();

            const uint32_t b4 = b_base + (lane << 2);
            const uint32_t wbase = lane * 5u;
            float4 sc4;
            if (s_row == nullptr) {
                sc4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            } else if (s_aligned16) {
                sc4 = __ldg(reinterpret_cast<const float4*>(s_row + b4));
            } else {
                sc4 = make_float4(
                    __ldg(s_row + b4),
                    __ldg(s_row + b4 + 1u),
                    __ldg(s_row + b4 + 2u),
                    __ldg(s_row + b4 + 3u)
                );
            }

            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t lo = s_w[wid][wbase + u];
                const uint32_t hi = s_w[wid][wbase + u + 1u];
                const uint32_t shb = u << 3;
                const uint64_t code40 = static_cast<uint64_t>(__funnelshift_r(lo, hi, shb))
                                      | (static_cast<uint64_t>((hi >> shb) & 0xFFu) << 32);
                const Decoded40Dense dec = decode_code40_dense(
                    code40, s_q12, s_q8, s_u8, s_u8_off, s_st2
                );
                const float blk_dot = dot_decoded40_block16(
                    dec, x_row + (static_cast<uint64_t>(b4 + u) << 4)
                );
                const float sc = (u == 0u) ? sc4.x
                               : ((u == 1u) ? sc4.y : ((u == 2u) ? sc4.z : sc4.w));
                acc = fmaf(blk_dot, sc, acc);
            }
        }
    }

    // Tier 2: 32-block (160-byte = 40 uint32_t) coalesced warp path when 4-byte aligned.
    if ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) {
        for (; b_base + 32u <= num_blk16; b_base += 32u) {
            const uint32_t b = b_base + lane;
            const uint64_t code40 = load_code40_warp_coalesced(
                w_row + static_cast<uint64_t>(b_base) * 5ULL,
                lane
            );
            const Decoded40Dense dec = decode_code40_dense(
                code40, s_q12, s_q8, s_u8, s_u8_off, s_st2
            );
            const float blk_dot = dot_decoded40_block16(
                dec, x_row + (static_cast<uint64_t>(b) << 4)
            );
            const float sc = (s_row != nullptr) ? __ldg(s_row + b) : 1.0f;
            acc = fmaf(blk_dot, sc, acc);
        }
    }

    // Tier 3: Remainder / unaligned-row tail path.
    for (uint32_t b = b_base + lane; b < num_blk16; b += 32u) {
        const uint64_t code40 = load_code40_unaligned(w_row + static_cast<uint64_t>(b) * 5ULL);
        const Decoded40Dense dec = decode_code40_dense(
            code40, s_q12, s_q8, s_u8, s_u8_off, s_st2
        );
        const float blk_dot = dot_decoded40_block16(
            dec, x_row + (static_cast<uint64_t>(b) << 4)
        );
        const float sc = (s_row != nullptr) ? __ldg(s_row + b) : 1.0f;
        acc = fmaf(blk_dot, sc, acc);
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        const uint64_t out_idx = static_cast<uint64_t>(m) * static_cast<uint64_t>(N)
                               + static_cast<uint64_t>(n);
        if constexpr (FP32_OUT) {
            static_cast<float*>(Y_out)[out_idx] = acc;
        } else {
            static_cast<__nv_bfloat16*>(Y_out)[out_idx] = __float2bfloat16_rn(acc);
        }
    }
}

} // namespace pascal_shell16_detail

// 1. Unpack 40-bit PascalShell16 blocks [N, (K/16)*5] into packed E2M1 nibble bytes [N, K/2]
//    (lo nibble = lane 2i, hi nibble = lane 2i+1; bit-exact match with unpack_block16_e2m1).
// Grid: ((N * (K / 16) + 127) / 128, 1, 1)  Block: (128, 1, 1)  (grid-stride safe).
extern "C" __global__ void __launch_bounds__(128, 12) pascal_shell16_unpack_e2m1(
    const uint8_t* __restrict__ W_packed,
    uint8_t* __restrict__ out_e2m1,
    uint32_t N,
    uint32_t K
) {
    if (N == 0u || K == 0u || (K & 15u) != 0u) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    __shared__ uint8_t s_u8[256];
    __shared__ uint8_t s_u8_off[9];
    __shared__ uint8_t s_st2[56];
    __shared__ uint2 s_q8[8];
    __shared__ uint2 s_q12[3];

    s_u8[tid] = pascal_shell16_detail::C_U8[tid];
    s_u8[tid + 128u] = pascal_shell16_detail::C_U8[tid + 128u];
    if (tid < 56u) s_st2[tid] = pascal_shell16_detail::C_ST2[tid];
    if (tid < 9u)  s_u8_off[tid] = pascal_shell16_detail::C_U8_OFF[tid];
    if (tid < 8u)  s_q8[tid] = pascal_shell16_detail::C_Q8[tid];
    if (tid < 3u)  s_q12[tid] = pascal_shell16_detail::C_Q12_40[tid];
    __syncthreads();

    const uint64_t total_blocks = static_cast<uint64_t>(N) * static_cast<uint64_t>(K >> 4);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                        + static_cast<uint64_t>(tid);
         blk < total_blocks;
         blk += stride) {
        const uint64_t code40 = pascal_shell16_detail::load_code40_unaligned(
            W_packed + blk * 5ULL
        );
        const pascal_shell16_detail::Decoded40Dense d =
            pascal_shell16_detail::decode_code40_dense(
                code40, s_q12, s_q8, s_u8, s_u8_off, s_st2
            );

        const uint32_t mag3 = (d.sh == 2u) ? 4u : 3u;
        const uint32_t mag4 = (d.sh == 0u) ? 4u : 5u;

        uint32_t lo32 = 0u;
        uint32_t hi32 = 0u;
        uint32_t d_m1 = d.d_m1;
        uint32_t d2_sub = d.d2_sub;
        uint32_t s = d.signs;
        uint32_t d3_cnt = 0u;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t bit = 1u << i;
            uint32_t nib = 0u;
            if (d.nz_mask & bit) {
                if (d_m1 & 1u) {
                    nib = 1u;
                } else {
                    if (d2_sub & 1u) {
                        nib = 2u;
                    } else {
                        nib = (d3_cnt == d.idx4) ? mag4 : mag3;
                        ++d3_cnt;
                    }
                    d2_sub >>= 1u;
                }
                d_m1 >>= 1u;
                nib |= (s & 1u) << 3;
                s >>= 1u;
            }
            lo32 |= nib << (i * 4);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t bit = 1u << (8 + i);
            uint32_t nib = 0u;
            if (d.nz_mask & bit) {
                if (d_m1 & 1u) {
                    nib = 1u;
                } else {
                    if (d2_sub & 1u) {
                        nib = 2u;
                    } else {
                        nib = (d3_cnt == d.idx4) ? mag4 : mag3;
                        ++d3_cnt;
                    }
                    d2_sub >>= 1u;
                }
                d_m1 >>= 1u;
                nib |= (s & 1u) << 3;
                s >>= 1u;
            }
            hi32 |= nib << (i * 4);
        }

        uint8_t* dst = out_e2m1 + blk * 8ULL;
        const uint64_t packed8 = static_cast<uint64_t>(lo32)
                               | (static_cast<uint64_t>(hi32) << 32);
        if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
            *reinterpret_cast<uint64_t*>(dst) = packed8;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[j] = static_cast<uint8_t>(packed8 >> (j * 8));
            }
        }
    }
}

// 2. Fused In-Register 40-bit PascalShell16 (2.50 bpw payload) Decode GEMV (BF16 output):
//    X            : [M, K] BF16 input activations
//    W_packed     : [N, (K / 16) * 5] uint8_t packed 40-bit blocks
//    block_scales : [N, K / 16] float per-16 block scales (nullable -> 1.0f)
//    Y            : [M, N] BF16 output
// Grid: ((N + 3) / 4, M, 1)  Block: (128, 1, 1)  -- 1 warp (32 lanes) per output row.
extern "C" __global__ void __launch_bounds__(128, 10) pascal_shell16_gemv_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const float* __restrict__ block_scales,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    pascal_shell16_detail::pascal_shell16_gemv_impl<false>(
        X, W_packed, block_scales, Y, M, N, K
    );
}

// 3. Fused In-Register 40-bit PascalShell16 (2.50 bpw payload) Decode GEMV (FP32 output):
//    X            : [M, K] BF16 input activations
//    W_packed     : [N, (K / 16) * 5] uint8_t packed 40-bit blocks
//    block_scales : [N, K / 16] float per-16 block scales (nullable -> 1.0f)
//    Y            : [M, N] FP32 output
// Grid: ((N + 3) / 4, M, 1)  Block: (128, 1, 1)  -- 1 warp (32 lanes) per output row.
extern "C" __global__ void __launch_bounds__(128, 10) pascal_shell16_gemv_fp32out(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const float* __restrict__ block_scales,
    float* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    pascal_shell16_detail::pascal_shell16_gemv_impl<true>(
        X, W_packed, block_scales, Y, M, N, K
    );
}

// 4. Fused In-Register 24-bit PascalShell16_24Bit (1.50 bpw payload + per-128 scale) Decode GEMV:
//    X               : [M, K] BF16 input activations
//    W_packed        : [N, (K / 16) * 3] uint8_t packed 24-bit blocks (5-shell E2M1-exact)
//    group128_scales : [N, K / 128] float per-128 group scales (nullable -> 1.0f)
//    Y               : [M, N] BF16 output
// Grid: ((N + 3) / 4, M, 1)  Block: (128, 1, 1)  -- 1 warp (32 lanes) per output row.
extern "C" __global__ void __launch_bounds__(128, 12) pascal_shell16_24bit_gemv_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const float* __restrict__ group128_scales,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    const uint32_t m = blockIdx.y;
    if (m >= M || K == 0u || (K & 15u) != 0u || (group128_scales != nullptr && (K & 127u) != 0u)) {
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint8_t s_u8[256];
    __shared__ uint8_t s_u8_off[9];
    __shared__ uint8_t s_c6_4_hi[15];
    __shared__ uint2 s_q8[13];
    __shared__ uint2 s_q12[5];
    __shared__ __align__(16) uint32_t s_w[4][96]; // 384 B (128 blocks) per warp

    s_u8[tid] = pascal_shell16_detail::C_U8[tid];
    s_u8[tid + 128u] = pascal_shell16_detail::C_U8[tid + 128u];
    if (tid < 15u) s_c6_4_hi[tid] = pascal_shell16_detail::C_C6_4_HI[tid];
    if (tid < 13u) s_q8[tid] = pascal_shell16_detail::C_Q8[tid];
    if (tid < 9u)  s_u8_off[tid] = pascal_shell16_detail::C_U8_OFF[tid];
    if (tid < 5u)  s_q12[tid] = pascal_shell16_detail::C_Q12_24[tid];
    __syncthreads();

    const uint32_t n = (blockIdx.x << 2) + wid;
    if (n >= N) {
        return;
    }

    const uint32_t num_blk16 = K >> 4;
    const uint32_t num_g128  = K >> 7;
    const uint64_t row_bytes = static_cast<uint64_t>(num_blk16) * 3ULL;

    const __nv_bfloat16* x_row = X + static_cast<uint64_t>(m) * static_cast<uint64_t>(K);
    const uint8_t* w_row = W_packed + static_cast<uint64_t>(n) * row_bytes;
    const float* s_row = (group128_scales != nullptr)
        ? (group128_scales + static_cast<uint64_t>(n) * static_cast<uint64_t>(num_g128))
        : nullptr;

    float acc = 0.0f;
    uint32_t b_base = 0u;

    // Tier 1: 128-block (384-byte = 24 uint4) 128-bit coalesced warp bursts when 16-byte aligned.
    // Every lane processes 4 consecutive blocks sharing one group128 scale (b_base >> 3) + (lane >> 1).
    if ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) {
        for (; b_base + 128u <= num_blk16; b_base += 128u) {
            const uint4* w128 = reinterpret_cast<const uint4*>(
                w_row + static_cast<uint64_t>(b_base) * 3ULL
            );
            __syncwarp();
            if (lane < 24u) {
                reinterpret_cast<uint4*>(s_w[wid])[lane] = __ldg(w128 + lane);
            }
            __syncwarp();

            const float sc = (s_row != nullptr)
                ? __ldg(s_row + ((b_base >> 3) + (lane >> 1)))
                : 1.0f;
            const uint32_t wbase = lane * 3u;
            const uint32_t b4 = b_base + (lane << 2);
            float grp_sum = 0.0f;

            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t code24;
                if (u == 0u) {
                    code24 = s_w[wid][wbase] & 0x00FFFFFFu;
                } else if (u == 1u) {
                    code24 = ((s_w[wid][wbase] >> 24) | (s_w[wid][wbase + 1u] << 8)) & 0x00FFFFFFu;
                } else if (u == 2u) {
                    code24 = ((s_w[wid][wbase + 1u] >> 16) | (s_w[wid][wbase + 2u] << 16)) & 0x00FFFFFFu;
                } else {
                    code24 = (s_w[wid][wbase + 2u] >> 8) & 0x00FFFFFFu;
                }
                grp_sum += pascal_shell16_detail::decode_code24_dot_block16(
                    code24,
                    x_row + (static_cast<uint64_t>(b4 + u) << 4),
                    s_q12, s_q8, s_u8, s_u8_off, s_c6_4_hi
                );
            }
            acc = fmaf(grp_sum, sc, acc);
        }
    }

    // Tier 2: 32-block (96-byte = 24 uint32_t) coalesced warp path when 4-byte aligned.
    if ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) {
        for (; b_base + 32u <= num_blk16; b_base += 32u) {
            const uint32_t b = b_base + lane;
            const uint32_t code24 = pascal_shell16_detail::load_code24_warp_coalesced(
                w_row + static_cast<uint64_t>(b_base) * 3ULL,
                lane
            );
            const float blk_dot = pascal_shell16_detail::decode_code24_dot_block16(
                code24,
                x_row + (static_cast<uint64_t>(b) << 4),
                s_q12, s_q8, s_u8, s_u8_off, s_c6_4_hi
            );
            const float sc = (s_row != nullptr) ? __ldg(s_row + (b >> 3)) : 1.0f;
            acc = fmaf(blk_dot, sc, acc);
        }
    }

    // Tier 3: Remainder / unaligned-row tail path.
    for (uint32_t b = b_base + lane; b < num_blk16; b += 32u) {
        const uint32_t code24 = pascal_shell16_detail::load_code24_unaligned(
            w_row + static_cast<uint64_t>(b) * 3ULL
        );
        const float blk_dot = pascal_shell16_detail::decode_code24_dot_block16(
            code24,
            x_row + (static_cast<uint64_t>(b) << 4),
            s_q12, s_q8, s_u8, s_u8_off, s_c6_4_hi
        );
        const float sc = (s_row != nullptr) ? __ldg(s_row + (b >> 3)) : 1.0f;
        acc = fmaf(blk_dot, sc, acc);
    }

    acc = pascal_shell16_detail::warp_sum(acc);
    if (lane == 0u) {
        const uint64_t out_idx = static_cast<uint64_t>(m) * static_cast<uint64_t>(N)
                               + static_cast<uint64_t>(n);
        Y[out_idx] = __float2bfloat16_rn(acc);
    }
}
