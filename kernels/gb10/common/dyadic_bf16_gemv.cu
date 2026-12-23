// SPDX-License-Identifier: AGPL-3.0-only
//
// Zero-VRAM-Overhead 3-Stage Anytime-BF16 ("DyadicSeriesBf16") GPU Kernels
// for NVIDIA GB10 (sm_121a / sm_120a, CUDA 13.0).
//
// Book of Proof Breakthrough 4A (Ch. 13.8 Convergent Geometric Series + Ch. 12.2-12.5 Bijection):
//   Every BF16 weight u (uint16_t: sign(1) | exp(8) | m0(2) | m1(2) | m2(3)) is bijectively
//   partitioned into four zero-overhead planes matching `atlas-quant::proof_codecs::DyadicSeriesGpuTileLayout`:
//     - exp_blob   : 8-bit exponents tANS-compressed into (4, 2048) 32-lane warp tiles
//                    (identical tile layout to `tans_bf16_gemv.cu`, 8-byte zero tail pad)
//     - sm0_packed : 3 bits/weight (bit 2 = sign, bits 1..0 = m0), packed 8 weights / 3 bytes (3.0 bpw)
//     - m1_packed  : 2 bits/weight (mid-2 mantissa bits), packed 4 weights / byte (2.0 bpw)
//     - m2_packed  : 3 bits/weight (low-3 mantissa bits), packed 8 weights / 3 bytes (3.0 bpw)
//
// Exact 3-stage telescoping BF16 sequence (0 differing bits across all 65,536 BF16 bit patterns):
//   - Stage 0 (w0): normal (1 <= exp <= 254): (s << 15) | (exp << 7) | (m0 << 5) | 0x0010
//                   exp == 0 or 0xFF        : (s << 15) | (exp << 7) | (m0 << 5)
//                   (max rel err <= 1/8 |w|, ~5.5-5.8 bpw total DRAM read)
//   - Stage 1 (w1): normal (1 <= exp <= 254): (s << 15) | (exp << 7) | (m0 << 5) | (m1 << 3) | 0x0004
//                   exp == 0 or 0xFF        : (s << 15) | (exp << 7) | (m0 << 5) | (m1 << 3)
//                   (exact r = 1/4 geometric contraction, max rel err <= 1/32 |w|, zero tANS)
//   - Stage 2 (w2): (s << 15) | (exp << 7) | (m0 << 5) | (m1 << 3) | m2
//                   (EXACT original BF16 u16 across all 65,536 bit patterns, zero tANS)
//
// Kernels & Launch Geometries (requires N >= 1, K >= 32, K % 32 == 0):
//   1. `dyadic_bf16_stage0_gemv_fp32`:
//        Grid: (ceil(ceil(N / 4) / 8), M, 1)   Block: (256, 1, 1)
//        8 warps/block (32 rows/block), 33,024 B SMEM (s_tans[2048] + 8 * 3,104 B tile staging ->
//        3 CTAs/SM = 24 warps/SM on sm_121a/sm_120a, doubling tANS latency hiding vs 2 warps/block).
//        Optional `out_exp_cache` ([N, K] u8) populated on `m == 0` when non-null.
//   2. `dyadic_bf16_stage1_refine_fp32`:
//        Grid: (ceil(N / 8), M, 1)             Block: (256, 1, 1)
//        8 warps/block (1 warp/row, 0 B SMEM, zero tANS), accumulates (w1 - w0) * A into Y_inout.
//   3. `dyadic_bf16_stage2_exact_fp32`:
//        Grid: (ceil(N / 8), M, 1)             Block: (256, 1, 1)
//        8 warps/block (1 warp/row, 0 B SMEM, zero tANS), accumulates (w2 - w1) * A into Y_inout.
//   4. `dyadic_bf16_reconstruct_exact`:
//        Grid: (ceil(ceil(N / 4) / 8), ceil(K / 2048), 1)   Block: (256, 1, 1)
//        8 warps/block (32 rows/block), 8,192 B SMEM (s_tans[2048]), bit-exact u16 reconstruction.

#include <cuda_bf16.h>
#include <stdint.h>

#include "tans_warp_decode.cuh"

namespace dyadic_bf16_detail {

static constexpr uint32_t DYADIC_TILE_ROWS = 4u;
static constexpr uint32_t DYADIC_TILE_K = 2048u;
static constexpr uint32_t DYADIC_VEC = 8u;
static constexpr uint32_t DYADIC_WARP_STEP = 256u;

static constexpr uint32_t RECON_WARPS_PER_BLOCK = 8u;
static constexpr uint32_t STAGE0_WARPS_PER_BLOCK = 8u;
// 8,192 B (s_tans) + 8 * 776 * 4 B (s_tiles) = 33,024 B (<= 48 KiB static limit).
// On GB10 sm_121a / sm_120a (102,400 B SMEM/SM, 1,024 B reserved/CTA): 3 CTAs/SM = 24 warps/SM.
static constexpr uint32_t STAGE0_STAGE_WORDS = 776u;

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float dyadic_stage0_f32(uint8_t exp, uint32_t sm0) {
    const uint32_t e = static_cast<uint32_t>(exp);
    const uint32_t mid = (((e + 1u) & 0xFEu) != 0u) ? 0x00100000u : 0u;
    return __uint_as_float(((sm0 & 4u) << 29) | (e << 23) | ((sm0 & 3u) << 21) | mid);
}

__device__ __forceinline__ uint16_t dyadic_stage0_u16(uint8_t exp, uint32_t sm0) {
    const uint32_t e = static_cast<uint32_t>(exp);
    const uint32_t base = ((sm0 & 4u) << 13) | (e << 7) | ((sm0 & 3u) << 5);
    const uint32_t mid = (((e + 1u) & 0xFEu) != 0u) ? 0x0010u : 0u;
    return static_cast<uint16_t>(base | mid);
}

__device__ __forceinline__ uint16_t dyadic_stage1_u16(uint8_t exp, uint32_t sm0, uint32_t m1) {
    const uint32_t e = static_cast<uint32_t>(exp);
    const uint32_t base =
        ((sm0 & 4u) << 13) | (e << 7) | ((sm0 & 3u) << 5) | ((m1 & 3u) << 3);
    const uint32_t mid = (((e + 1u) & 0xFEu) != 0u) ? 0x0004u : 0u;
    return static_cast<uint16_t>(base | mid);
}

__device__ __forceinline__ uint16_t dyadic_stage2_u16(
    uint8_t exp,
    uint32_t sm0,
    uint32_t m1,
    uint32_t m2
) {
    return static_cast<uint16_t>(
        ((sm0 & 4u) << 13) | (static_cast<uint32_t>(exp) << 7) | ((sm0 & 3u) << 5) |
        ((m1 & 3u) << 3) | (m2 & 7u)
    );
}

// Exact Stage 1 delta (bf16_to_f32(u1) - bf16_to_f32(u0)), safe on ±Inf (returns 0.0f when u1 == u0).
__device__ __forceinline__ float dyadic_stage1_delta_f32(uint8_t exp, uint32_t sm0, uint32_t m1) {
    const uint16_t u0 = dyadic_stage0_u16(exp, sm0);
    const uint16_t u1 = dyadic_stage1_u16(exp, sm0, m1);
    return (u1 == u0) ? 0.0f : (bf16_u16_to_f32(u1) - bf16_u16_to_f32(u0));
}

// Fast exact Stage 2 delta for all finite BF16 patterns (exp != 0xFF):
//   - normal (1 <= exp <= 254): (-1)^s * 2^(exp - 127) * (m2 - 4) / 128
//   - zero/subnormal (exp == 0): (-1)^s * 2^(-126) * m2 / 128
// Bit-for-bit identical to bf16_u16_to_f32(u2) - bf16_u16_to_f32(u1) without reading m1_packed.
__device__ __forceinline__ float dyadic_stage2_delta_finite_f32(
    uint8_t exp,
    uint32_t sm0,
    uint32_t m2
) {
    const uint32_t e_eff = (exp == 0u) ? 1u : static_cast<uint32_t>(exp);
    const int num = (exp == 0u) ? static_cast<int>(m2) : (static_cast<int>(m2) - 4);
    const float scale = __uint_as_float(((sm0 & 4u) << 29) | (e_eff << 23));
    return scale * (static_cast<float>(num) * 0.0078125f);
}

// General exact Stage 2 delta including Inf/NaN (exp == 0xFF).
__device__ __forceinline__ float dyadic_stage2_delta_exact_f32(
    uint8_t exp,
    uint32_t sm0,
    uint32_t m1,
    uint32_t m2
) {
    const uint16_t u1 = dyadic_stage1_u16(exp, sm0, m1);
    const uint16_t u2 = dyadic_stage2_u16(exp, sm0, m1, m2);
    return (u2 == u1) ? 0.0f : (bf16_u16_to_f32(u2) - bf16_u16_to_f32(u1));
}

// Exact SWAR test: returns true iff any of the 4 bytes in `x` equals 0xFF.
__device__ __forceinline__ bool swar_has_byte_ff(uint32_t x) {
    return (((~x - 0x01010101u) & x & 0x80808080u) != 0u);
}

__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Coalesced warp-wide load of 96 bytes (256 3-bit symbols = 8 symbols per lane).
// When 4-byte aligned (guaranteed for cudaMalloc buffers + K % 32 == 0), 24 lanes issue
// coalesced 32-bit streaming loads (`__ldcs`) and distribute 24-bit chunks via `__shfl_sync`.
__device__ __forceinline__ uint32_t load_3bit_8_warp(
    const uint8_t* __restrict__ warp_base_ptr,
    unsigned int lane
) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(warp_base_ptr);
    if ((addr & static_cast<uintptr_t>(3u)) == 0u) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(warp_base_ptr);
        const uint32_t my_word = (lane < 24u) ? __ldcs(p32 + lane) : 0u;
        const unsigned int byte_off = lane * 3u;
        const unsigned int w_idx = byte_off >> 2;
        const unsigned int shift = (byte_off & 3u) << 3;
        const uint32_t w_lo = __shfl_sync(0xffffffffu, my_word, static_cast<int>(w_idx));
        const uint32_t w_hi = __shfl_sync(
            0xffffffffu,
            my_word,
            static_cast<int>((w_idx < 23u) ? (w_idx + 1u) : 23u)
        );
        return __funnelshift_r(w_lo, w_hi, shift) & 0x00FFFFFFu;
    }
    const uint8_t* p = warp_base_ptr + lane * 3u;
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16);
}

__device__ __forceinline__ uint32_t load_3bit_scalar(
    const uint8_t* __restrict__ row_ptr,
    unsigned int k_idx
) {
    const unsigned long long byte_off = (static_cast<unsigned long long>(k_idx) >> 3) * 3ull;
    const unsigned int sub = k_idx & 7u;
    const uint32_t p = static_cast<uint32_t>(row_ptr[byte_off]) |
                       (static_cast<uint32_t>(row_ptr[byte_off + 1ull]) << 8) |
                       (static_cast<uint32_t>(row_ptr[byte_off + 2ull]) << 16);
    return (p >> (sub * 3u)) & 7u;
}

__device__ __forceinline__ uint32_t load_2bit_8_lane(
    const uint8_t* __restrict__ row_ptr,
    unsigned int k_base
) {
    const uint8_t* p = row_ptr + (k_base >> 2);
    if ((reinterpret_cast<uintptr_t>(p) & static_cast<uintptr_t>(1u)) == 0u) {
        return static_cast<uint32_t>(__ldcs(reinterpret_cast<const uint16_t*>(p)));
    }
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t load_2bit_scalar(
    const uint8_t* __restrict__ row_ptr,
    unsigned int k_idx
) {
    return (static_cast<uint32_t>(row_ptr[k_idx >> 2]) >> ((k_idx & 3u) << 1)) & 3u;
}

__device__ __forceinline__ const uint8_t* stage_tile_to_smem_or_global(
    const uint8_t* __restrict__ exp_blob,
    uint64_t off0,
    uint64_t off1,
    uint32_t* __restrict__ my_s32,
    unsigned int lane
) {
    const uint8_t* g_tile = exp_blob + off0;
    const uintptr_t g_addr = reinterpret_cast<uintptr_t>(g_tile);
    const bool can_align_start = (off0 >= 4ull) || ((g_addr & static_cast<uintptr_t>(3u)) == 0u);
    if (can_align_start && off1 >= off0) {
        const uintptr_t g_start = g_addr & ~static_cast<uintptr_t>(3u);
        const uintptr_t g_end =
            ((g_addr + static_cast<uintptr_t>(off1 - off0)) & ~static_cast<uintptr_t>(3u)) +
            static_cast<uintptr_t>(8u);
        const uint64_t copy_words_ull = static_cast<uint64_t>((g_end - g_start) >> 2);
        if (copy_words_ull <= static_cast<uint64_t>(STAGE0_STAGE_WORDS)) {
            const unsigned int copy_words = static_cast<unsigned int>(copy_words_ull);
            const uint32_t* g32 = reinterpret_cast<const uint32_t*>(g_start);
            // WAR barrier: under sm_121a Independent Thread Scheduling, ensure all warp lanes
            // finished reading the previous K-tile from `my_s32` before overwriting it.
            __syncwarp();
            for (unsigned int w = lane; w < copy_words; w += 32u) {
                my_s32[w] = __ldcs(g32 + w);
            }
            __syncwarp();
            return reinterpret_cast<const uint8_t*>(my_s32) +
                   static_cast<unsigned int>(g_addr & static_cast<uintptr_t>(3u));
        }
    }
    return g_tile;
}

template <bool WRITE_EXP>
__device__ __forceinline__ float decode8_stage0_dot(
    qtip_tans::TansLaneReader& reader,
    const uint32_t* __restrict__ s_tans,
    uint32_t sm0_pack,
    float a0,
    float a1,
    float a2,
    float a3,
    float a4,
    float a5,
    float a6,
    float a7,
    float acc,
    uint8_t* __restrict__ exp_dst
) {
    const uint8_t e0 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a0, dyadic_stage0_f32(e0, sm0_pack & 7u), acc);
    const uint8_t e1 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a1, dyadic_stage0_f32(e1, (sm0_pack >> 3) & 7u), acc);
    const uint8_t e2 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a2, dyadic_stage0_f32(e2, (sm0_pack >> 6) & 7u), acc);
    const uint8_t e3 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a3, dyadic_stage0_f32(e3, (sm0_pack >> 9) & 7u), acc);

    const uint8_t e4 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a4, dyadic_stage0_f32(e4, (sm0_pack >> 12) & 7u), acc);
    const uint8_t e5 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a5, dyadic_stage0_f32(e5, (sm0_pack >> 15) & 7u), acc);
    const uint8_t e6 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a6, dyadic_stage0_f32(e6, (sm0_pack >> 18) & 7u), acc);
    const uint8_t e7 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a7, dyadic_stage0_f32(e7, (sm0_pack >> 21) & 7u), acc);

    if (WRITE_EXP) {
        const uint32_t ex = static_cast<uint32_t>(e0) |
                            (static_cast<uint32_t>(e1) << 8) |
                            (static_cast<uint32_t>(e2) << 16) |
                            (static_cast<uint32_t>(e3) << 24);
        const uint32_t ey = static_cast<uint32_t>(e4) |
                            (static_cast<uint32_t>(e5) << 8) |
                            (static_cast<uint32_t>(e6) << 16) |
                            (static_cast<uint32_t>(e7) << 24);
        *reinterpret_cast<uint2*>(exp_dst) = make_uint2(ex, ey);
    }
    return acc;
}

template <bool WRITE_EXP>
__device__ __forceinline__ void stage0_warp_loop(
    const __nv_bfloat16* __restrict__ A_row,
    const uint8_t* __restrict__ sm0_packed,
    const uint8_t* __restrict__ exp_blob,
    const uint64_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ s_tans,
    uint32_t* __restrict__ my_s32,
    uint8_t* __restrict__ out_exp_cache,
    float* __restrict__ Y0_row,
    unsigned int r_start,
    unsigned int r_len,
    unsigned int num_k_tiles,
    uint64_t rt_tile_base,
    unsigned int K,
    unsigned int lane
) {
    const uint64_t K_ull = static_cast<uint64_t>(K);
    const uint64_t row_3b_stride = (K_ull >> 3) * 3ull;

    if (r_len == 4u) {
        const uint8_t* sm0_r0 = sm0_packed + static_cast<uint64_t>(r_start) * row_3b_stride;
        const uint8_t* sm0_r1 = sm0_r0 + row_3b_stride;
        const uint8_t* sm0_r2 = sm0_r1 + row_3b_stride;
        const uint8_t* sm0_r3 = sm0_r2 + row_3b_stride;
        uint8_t* exp_r0 = WRITE_EXP ? (out_exp_cache + static_cast<uint64_t>(r_start) * K_ull) : nullptr;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (unsigned int kt = 0u; kt < num_k_tiles; ++kt) {
            const unsigned int k_start = kt * DYADIC_TILE_K;
            const unsigned int k_len = (K - k_start < DYADIC_TILE_K) ? (K - k_start) : DYADIC_TILE_K;
            const unsigned int full_iters = k_len >> 8;
            const unsigned int tail_steps = (k_len & 255u) >> 5;

            const uint64_t off0 = tile_offsets[rt_tile_base + kt];
            const uint64_t off1 = tile_offsets[rt_tile_base + kt + 1u];
            const uint8_t* tile_src = stage_tile_to_smem_or_global(exp_blob, off0, off1, my_s32, lane);
            qtip_tans::TansLaneReader reader =
                qtip_tans::tans_init_lane_reader(tile_src, static_cast<int>(lane));

            for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                const unsigned int k_warp = k_start + iter * DYADIC_WARP_STEP;
                const unsigned int k_base = k_warp + lane * DYADIC_VEC;
                const uint64_t sm0_warp_off = (static_cast<uint64_t>(k_warp) >> 3) * 3ull;

                const uint4 a_vec = __ldg(reinterpret_cast<const uint4*>(A_row + k_base));
                const float a0 = __uint_as_float(a_vec.x << 16);
                const float a1 = __uint_as_float(a_vec.x & 0xFFFF0000u);
                const float a2 = __uint_as_float(a_vec.y << 16);
                const float a3 = __uint_as_float(a_vec.y & 0xFFFF0000u);
                const float a4 = __uint_as_float(a_vec.z << 16);
                const float a5 = __uint_as_float(a_vec.z & 0xFFFF0000u);
                const float a6 = __uint_as_float(a_vec.w << 16);
                const float a7 = __uint_as_float(a_vec.w & 0xFFFF0000u);

                const uint32_t p0 = load_3bit_8_warp(sm0_r0 + sm0_warp_off, lane);
                const uint32_t p1 = load_3bit_8_warp(sm0_r1 + sm0_warp_off, lane);
                const uint32_t p2 = load_3bit_8_warp(sm0_r2 + sm0_warp_off, lane);
                const uint32_t p3 = load_3bit_8_warp(sm0_r3 + sm0_warp_off, lane);

                acc0 = decode8_stage0_dot<WRITE_EXP>(
                    reader, s_tans, p0, a0, a1, a2, a3, a4, a5, a6, a7, acc0,
                    WRITE_EXP ? (exp_r0 + k_base) : nullptr);
                acc1 = decode8_stage0_dot<WRITE_EXP>(
                    reader, s_tans, p1, a0, a1, a2, a3, a4, a5, a6, a7, acc1,
                    WRITE_EXP ? (exp_r0 + K_ull + k_base) : nullptr);
                acc2 = decode8_stage0_dot<WRITE_EXP>(
                    reader, s_tans, p2, a0, a1, a2, a3, a4, a5, a6, a7, acc2,
                    WRITE_EXP ? (exp_r0 + 2ull * K_ull + k_base) : nullptr);
                acc3 = decode8_stage0_dot<WRITE_EXP>(
                    reader, s_tans, p3, a0, a1, a2, a3, a4, a5, a6, a7, acc3,
                    WRITE_EXP ? (exp_r0 + 3ull * K_ull + k_base) : nullptr);
            }

            for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                const unsigned int k_idx = k_start + full_iters * DYADIC_WARP_STEP + ts * 32u + lane;
                const float af = __bfloat162float(A_row[k_idx]);

                const uint8_t e0 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc0 = fmaf(af, dyadic_stage0_f32(e0, load_3bit_scalar(sm0_r0, k_idx)), acc0);
                if (WRITE_EXP) exp_r0[k_idx] = e0;

                const uint8_t e1 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc1 = fmaf(af, dyadic_stage0_f32(e1, load_3bit_scalar(sm0_r1, k_idx)), acc1);
                if (WRITE_EXP) exp_r0[K_ull + k_idx] = e1;

                const uint8_t e2 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc2 = fmaf(af, dyadic_stage0_f32(e2, load_3bit_scalar(sm0_r2, k_idx)), acc2);
                if (WRITE_EXP) exp_r0[2ull * K_ull + k_idx] = e2;

                const uint8_t e3 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc3 = fmaf(af, dyadic_stage0_f32(e3, load_3bit_scalar(sm0_r3, k_idx)), acc3);
                if (WRITE_EXP) exp_r0[3ull * K_ull + k_idx] = e3;
            }
        }

        acc0 = warp_sum_xor(acc0);
        acc1 = warp_sum_xor(acc1);
        acc2 = warp_sum_xor(acc2);
        acc3 = warp_sum_xor(acc3);

        if (lane == 0u) {
            Y0_row[0u] = acc0;
            Y0_row[1u] = acc1;
            Y0_row[2u] = acc2;
            Y0_row[3u] = acc3;
        }
    } else {
        // Tail row-tile (1 <= r_len <= 3) when N is not a multiple of 4.
        const uint8_t* sm0_r0 = sm0_packed + static_cast<uint64_t>(r_start) * row_3b_stride;
        const uint8_t* sm0_r1 = (r_len >= 2u) ? (sm0_r0 + row_3b_stride) : nullptr;
        const uint8_t* sm0_r2 = (r_len >= 3u) ? (sm0_r1 + row_3b_stride) : nullptr;
        uint8_t* exp_r0 = WRITE_EXP ? (out_exp_cache + static_cast<uint64_t>(r_start) * K_ull) : nullptr;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;

        for (unsigned int kt = 0u; kt < num_k_tiles; ++kt) {
            const unsigned int k_start = kt * DYADIC_TILE_K;
            const unsigned int k_len = (K - k_start < DYADIC_TILE_K) ? (K - k_start) : DYADIC_TILE_K;
            const unsigned int full_iters = k_len >> 8;
            const unsigned int tail_steps = (k_len & 255u) >> 5;

            const uint64_t off0 = tile_offsets[rt_tile_base + kt];
            const uint64_t off1 = tile_offsets[rt_tile_base + kt + 1u];
            const uint8_t* tile_src = stage_tile_to_smem_or_global(exp_blob, off0, off1, my_s32, lane);
            qtip_tans::TansLaneReader reader =
                qtip_tans::tans_init_lane_reader(tile_src, static_cast<int>(lane));

            for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                const unsigned int k_warp = k_start + iter * DYADIC_WARP_STEP;
                const unsigned int k_base = k_warp + lane * DYADIC_VEC;
                const uint64_t sm0_warp_off = (static_cast<uint64_t>(k_warp) >> 3) * 3ull;

                const uint4 a_vec = __ldg(reinterpret_cast<const uint4*>(A_row + k_base));
                const float a0 = __uint_as_float(a_vec.x << 16);
                const float a1 = __uint_as_float(a_vec.x & 0xFFFF0000u);
                const float a2 = __uint_as_float(a_vec.y << 16);
                const float a3 = __uint_as_float(a_vec.y & 0xFFFF0000u);
                const float a4 = __uint_as_float(a_vec.z << 16);
                const float a5 = __uint_as_float(a_vec.z & 0xFFFF0000u);
                const float a6 = __uint_as_float(a_vec.w << 16);
                const float a7 = __uint_as_float(a_vec.w & 0xFFFF0000u);

                const uint32_t p0 = load_3bit_8_warp(sm0_r0 + sm0_warp_off, lane);
                acc0 = decode8_stage0_dot<WRITE_EXP>(
                    reader, s_tans, p0, a0, a1, a2, a3, a4, a5, a6, a7, acc0,
                    WRITE_EXP ? (exp_r0 + k_base) : nullptr);
                if (r_len >= 2u) {
                    const uint32_t p1 = load_3bit_8_warp(sm0_r1 + sm0_warp_off, lane);
                    acc1 = decode8_stage0_dot<WRITE_EXP>(
                        reader, s_tans, p1, a0, a1, a2, a3, a4, a5, a6, a7, acc1,
                        WRITE_EXP ? (exp_r0 + K_ull + k_base) : nullptr);
                }
                if (r_len >= 3u) {
                    const uint32_t p2 = load_3bit_8_warp(sm0_r2 + sm0_warp_off, lane);
                    acc2 = decode8_stage0_dot<WRITE_EXP>(
                        reader, s_tans, p2, a0, a1, a2, a3, a4, a5, a6, a7, acc2,
                        WRITE_EXP ? (exp_r0 + 2ull * K_ull + k_base) : nullptr);
                }
            }

            for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                const unsigned int k_idx = k_start + full_iters * DYADIC_WARP_STEP + ts * 32u + lane;
                const float af = __bfloat162float(A_row[k_idx]);

                const uint8_t e0 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc0 = fmaf(af, dyadic_stage0_f32(e0, load_3bit_scalar(sm0_r0, k_idx)), acc0);
                if (WRITE_EXP) exp_r0[k_idx] = e0;

                if (r_len >= 2u) {
                    const uint8_t e1 = qtip_tans::tans_decode_sym(reader, s_tans);
                    acc1 = fmaf(af, dyadic_stage0_f32(e1, load_3bit_scalar(sm0_r1, k_idx)), acc1);
                    if (WRITE_EXP) exp_r0[K_ull + k_idx] = e1;
                }
                if (r_len >= 3u) {
                    const uint8_t e2 = qtip_tans::tans_decode_sym(reader, s_tans);
                    acc2 = fmaf(af, dyadic_stage0_f32(e2, load_3bit_scalar(sm0_r2, k_idx)), acc2);
                    if (WRITE_EXP) exp_r0[2ull * K_ull + k_idx] = e2;
                }
            }
        }

        acc0 = warp_sum_xor(acc0);
        if (r_len >= 2u) acc1 = warp_sum_xor(acc1);
        if (r_len >= 3u) acc2 = warp_sum_xor(acc2);

        if (lane == 0u) {
            Y0_row[0u] = acc0;
            if (r_len >= 2u) Y0_row[1u] = acc1;
            if (r_len >= 3u) Y0_row[2u] = acc2;
        }
    }
}

}  // namespace dyadic_bf16_detail

// Stage 0 DyadicSeriesBf16 GEMV (FP32 output): Y0[m, n] = sum_k w0(n, k) * A[m, k].
// Reads ONLY tANS-compressed exponents + 3-bit sm0_packed (~5.5-5.8 bpw).
// When `out_exp_cache != nullptr` and `m == 0`, writes decoded row-major [N, K] exponent bytes
// so Stage 1 and Stage 2 execute with zero tANS decoding.
// Grid: (ceil(ceil(N / 4) / 8), M, 1)   Block: (256, 1, 1)
extern "C" __global__ void dyadic_bf16_stage0_gemv_fp32(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ sm0_packed,
    const uint8_t* __restrict__ exp_blob,
    const uint64_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    uint8_t* __restrict__ out_exp_cache,
    float* __restrict__ Y0,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    const unsigned int m = blockIdx.y;
    if (m >= M || N == 0u || K == 0u || (K & 31u) != 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    alignas(16) __shared__ uint32_t s_tans[qtip_tans::TANS_TABLE_LEN];
    alignas(16) __shared__ uint32_t
        s_tiles[dyadic_bf16_detail::STAGE0_WARPS_PER_BLOCK][dyadic_bf16_detail::STAGE0_STAGE_WORDS];

    qtip_tans::tans_load_table_256t(d_tans_table, s_tans, static_cast<int>(tid));
    __syncthreads();

    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int num_row_tiles = (N + dyadic_bf16_detail::DYADIC_TILE_ROWS - 1u) >> 2;
    const unsigned int num_k_tiles = (K + dyadic_bf16_detail::DYADIC_TILE_K - 1u) >> 11;
    const unsigned int rt = blockIdx.x * dyadic_bf16_detail::STAGE0_WARPS_PER_BLOCK + wid;
    if (rt >= num_row_tiles) {
        return;
    }

    const unsigned int r_start = rt * dyadic_bf16_detail::DYADIC_TILE_ROWS;
    const unsigned int r_len =
        (N - r_start < dyadic_bf16_detail::DYADIC_TILE_ROWS)
            ? (N - r_start)
            : dyadic_bf16_detail::DYADIC_TILE_ROWS;
    const __nv_bfloat16* A_row = A + static_cast<uint64_t>(m) * K;
    const uint64_t rt_tile_base = static_cast<uint64_t>(rt) * num_k_tiles;
    float* Y0_row = Y0 + static_cast<uint64_t>(m) * N + r_start;
    uint32_t* my_s32 = s_tiles[wid];

    if (out_exp_cache != nullptr && m == 0u) {
        dyadic_bf16_detail::stage0_warp_loop<true>(
            A_row, sm0_packed, exp_blob, tile_offsets, s_tans, my_s32, out_exp_cache, Y0_row,
            r_start, r_len, num_k_tiles, rt_tile_base, K, lane
        );
    } else {
        dyadic_bf16_detail::stage0_warp_loop<false>(
            A_row, sm0_packed, exp_blob, tile_offsets, s_tans, my_s32, nullptr, Y0_row,
            r_start, r_len, num_k_tiles, rt_tile_base, K, lane
        );
    }
}

// Stage 1 DyadicSeriesBf16 Refinement (ZERO tANS decode):
// Accumulates exact delta sum_k (bf16_to_f32(u1) - bf16_to_f32(u0)) * A[m, k] into Y_inout[m, n].
// 1 warp per output row, 0 B SMEM; supports any blockDim.x multiple of 32 (default 256 -> 8 rows/block).
// Grid: (ceil(N / (blockDim.x / 32)), M, 1)   Block: (256, 1, 1)
extern "C" __global__ void dyadic_bf16_stage1_refine_fp32(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ exp_cache,
    const uint8_t* __restrict__ sm0_packed,
    const uint8_t* __restrict__ m1_packed,
    float* __restrict__ Y_inout,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    const unsigned int m = blockIdx.y;
    if (m >= M || N == 0u || K == 0u || (K & 31u) != 0u) {
        return;
    }

    const unsigned int warps_per_block = blockDim.x >> 5;
    const unsigned int wid = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = blockIdx.x * warps_per_block + wid;
    if (row >= N) {
        return;
    }

    const uint64_t K_ull = static_cast<uint64_t>(K);
    const uint64_t row_ull = static_cast<uint64_t>(row);
    const __nv_bfloat16* A_row = A + static_cast<uint64_t>(m) * K_ull;
    const uint8_t* exp_row = exp_cache + row_ull * K_ull;
    const uint8_t* sm0_row = sm0_packed + row_ull * ((K_ull >> 3) * 3ull);
    const uint8_t* m1_row = m1_packed + row_ull * (K_ull >> 2);

    const unsigned int full_iters = K >> 8;
    const unsigned int tail_steps = (K & 255u) >> 5;
    float acc = 0.0f;

    for (unsigned int iter = 0u; iter < full_iters; ++iter) {
        const unsigned int k_warp = iter * dyadic_bf16_detail::DYADIC_WARP_STEP;
        const unsigned int k_base = k_warp + lane * dyadic_bf16_detail::DYADIC_VEC;

        const uint4 a_vec = __ldg(reinterpret_cast<const uint4*>(A_row + k_base));
        const uint2 exp_vec = __ldcs(reinterpret_cast<const uint2*>(exp_row + k_base));
        const uint32_t sm0_pack =
            dyadic_bf16_detail::load_3bit_8_warp(sm0_row + (static_cast<uint64_t>(k_warp) >> 3) * 3ull, lane);
        const uint32_t m1_pack = dyadic_bf16_detail::load_2bit_8_lane(m1_row, k_base);

        const uint32_t ex = exp_vec.x;
        const uint32_t ey = exp_vec.y;

        acc = fmaf(__uint_as_float(a_vec.x << 16),
                   dyadic_bf16_detail::dyadic_stage1_delta_f32(static_cast<uint8_t>(ex & 0xFFu), sm0_pack & 7u, m1_pack & 3u),
                   acc);
        acc = fmaf(__uint_as_float(a_vec.x & 0xFFFF0000u),
                   dyadic_bf16_detail::dyadic_stage1_delta_f32(static_cast<uint8_t>((ex >> 8) & 0xFFu), (sm0_pack >> 3) & 7u, (m1_pack >> 2) & 3u),
                   acc);
        acc = fmaf(__uint_as_float(a_vec.y << 16),
                   dyadic_bf16_detail::dyadic_stage1_delta_f32(static_cast<uint8_t>((ex >> 16) & 0xFFu), (sm0_pack >> 6) & 7u, (m1_pack >> 4) & 3u),
                   acc);
        acc = fmaf(__uint_as_float(a_vec.y & 0xFFFF0000u),
                   dyadic_bf16_detail::dyadic_stage1_delta_f32(static_cast<uint8_t>(ex >> 24), (sm0_pack >> 9) & 7u, (m1_pack >> 6) & 3u),
                   acc);

        acc = fmaf(__uint_as_float(a_vec.z << 16),
                   dyadic_bf16_detail::dyadic_stage1_delta_f32(static_cast<uint8_t>(ey & 0xFFu), (sm0_pack >> 12) & 7u, (m1_pack >> 8) & 3u),
                   acc);
        acc = fmaf(__uint_as_float(a_vec.z & 0xFFFF0000u),
                   dyadic_bf16_detail::dyadic_stage1_delta_f32(static_cast<uint8_t>((ey >> 8) & 0xFFu), (sm0_pack >> 15) & 7u, (m1_pack >> 10) & 3u),
                   acc);
        acc = fmaf(__uint_as_float(a_vec.w << 16),
                   dyadic_bf16_detail::dyadic_stage1_delta_f32(static_cast<uint8_t>((ey >> 16) & 0xFFu), (sm0_pack >> 18) & 7u, (m1_pack >> 12) & 3u),
                   acc);
        acc = fmaf(__uint_as_float(a_vec.w & 0xFFFF0000u),
                   dyadic_bf16_detail::dyadic_stage1_delta_f32(static_cast<uint8_t>(ey >> 24), (sm0_pack >> 21) & 7u, (m1_pack >> 14) & 3u),
                   acc);
    }

    const unsigned int tail_k_start = full_iters * dyadic_bf16_detail::DYADIC_WARP_STEP;
    for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
        const unsigned int k_idx = tail_k_start + ts * 32u + lane;
        const float af = __bfloat162float(A_row[k_idx]);
        const uint8_t exp = exp_row[k_idx];
        const uint32_t sm0 = dyadic_bf16_detail::load_3bit_scalar(sm0_row, k_idx);
        const uint32_t m1 = dyadic_bf16_detail::load_2bit_scalar(m1_row, k_idx);
        acc = fmaf(af, dyadic_bf16_detail::dyadic_stage1_delta_f32(exp, sm0, m1), acc);
    }

    acc = dyadic_bf16_detail::warp_sum_xor(acc);
    if (lane == 0u) {
        Y_inout[static_cast<uint64_t>(m) * N + row] += acc;
    }
}

// Stage 2 DyadicSeriesBf16 Exact Refinement (ZERO tANS decode):
// Accumulates exact delta sum_k (bf16_to_f32(u2) - bf16_to_f32(u1)) * A[m, k] into Y_inout[m, n].
// Fast path skips global m1_packed loads on finite chunks (SWAR exp != 0xFF), falling back to
// exact u2 - u1 with m1_packed only if any byte in the 8-weight chunk has exp == 0xFF (Inf/NaN).
// 1 warp per output row, 0 B SMEM; supports any blockDim.x multiple of 32 (default 256 -> 8 rows/block).
// Grid: (ceil(N / (blockDim.x / 32)), M, 1)   Block: (256, 1, 1)
extern "C" __global__ void dyadic_bf16_stage2_exact_fp32(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ exp_cache,
    const uint8_t* __restrict__ sm0_packed,
    const uint8_t* __restrict__ m1_packed,
    const uint8_t* __restrict__ m2_packed,
    float* __restrict__ Y_inout,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    const unsigned int m = blockIdx.y;
    if (m >= M || N == 0u || K == 0u || (K & 31u) != 0u) {
        return;
    }

    const unsigned int warps_per_block = blockDim.x >> 5;
    const unsigned int wid = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = blockIdx.x * warps_per_block + wid;
    if (row >= N) {
        return;
    }

    const uint64_t K_ull = static_cast<uint64_t>(K);
    const uint64_t row_ull = static_cast<uint64_t>(row);
    const uint64_t row_3b_stride = (K_ull >> 3) * 3ull;
    const __nv_bfloat16* A_row = A + static_cast<uint64_t>(m) * K_ull;
    const uint8_t* exp_row = exp_cache + row_ull * K_ull;
    const uint8_t* sm0_row = sm0_packed + row_ull * row_3b_stride;
    const uint8_t* m1_row = (m1_packed != nullptr) ? (m1_packed + row_ull * (K_ull >> 2)) : nullptr;
    const uint8_t* m2_row = m2_packed + row_ull * row_3b_stride;

    const unsigned int full_iters = K >> 8;
    const unsigned int tail_steps = (K & 255u) >> 5;
    float acc = 0.0f;

    for (unsigned int iter = 0u; iter < full_iters; ++iter) {
        const unsigned int k_warp = iter * dyadic_bf16_detail::DYADIC_WARP_STEP;
        const unsigned int k_base = k_warp + lane * dyadic_bf16_detail::DYADIC_VEC;
        const uint64_t warp_3b_off = (static_cast<uint64_t>(k_warp) >> 3) * 3ull;

        const uint4 a_vec = __ldg(reinterpret_cast<const uint4*>(A_row + k_base));
        const uint2 exp_vec = __ldcs(reinterpret_cast<const uint2*>(exp_row + k_base));
        const uint32_t sm0_pack = dyadic_bf16_detail::load_3bit_8_warp(sm0_row + warp_3b_off, lane);
        const uint32_t m2_pack = dyadic_bf16_detail::load_3bit_8_warp(m2_row + warp_3b_off, lane);

        const uint32_t ex = exp_vec.x;
        const uint32_t ey = exp_vec.y;

        if (__builtin_expect(
                dyadic_bf16_detail::swar_has_byte_ff(ex) || dyadic_bf16_detail::swar_has_byte_ff(ey),
                0
            )) {
            const uint32_t m1_pack =
                (m1_row != nullptr) ? dyadic_bf16_detail::load_2bit_8_lane(m1_row, k_base) : 0u;
            acc = fmaf(__uint_as_float(a_vec.x << 16),
                       dyadic_bf16_detail::dyadic_stage2_delta_exact_f32(static_cast<uint8_t>(ex & 0xFFu), sm0_pack & 7u, m1_pack & 3u, m2_pack & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.x & 0xFFFF0000u),
                       dyadic_bf16_detail::dyadic_stage2_delta_exact_f32(static_cast<uint8_t>((ex >> 8) & 0xFFu), (sm0_pack >> 3) & 7u, (m1_pack >> 2) & 3u, (m2_pack >> 3) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.y << 16),
                       dyadic_bf16_detail::dyadic_stage2_delta_exact_f32(static_cast<uint8_t>((ex >> 16) & 0xFFu), (sm0_pack >> 6) & 7u, (m1_pack >> 4) & 3u, (m2_pack >> 6) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.y & 0xFFFF0000u),
                       dyadic_bf16_detail::dyadic_stage2_delta_exact_f32(static_cast<uint8_t>(ex >> 24), (sm0_pack >> 9) & 7u, (m1_pack >> 6) & 3u, (m2_pack >> 9) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.z << 16),
                       dyadic_bf16_detail::dyadic_stage2_delta_exact_f32(static_cast<uint8_t>(ey & 0xFFu), (sm0_pack >> 12) & 7u, (m1_pack >> 8) & 3u, (m2_pack >> 12) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.z & 0xFFFF0000u),
                       dyadic_bf16_detail::dyadic_stage2_delta_exact_f32(static_cast<uint8_t>((ey >> 8) & 0xFFu), (sm0_pack >> 15) & 7u, (m1_pack >> 10) & 3u, (m2_pack >> 15) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.w << 16),
                       dyadic_bf16_detail::dyadic_stage2_delta_exact_f32(static_cast<uint8_t>((ey >> 16) & 0xFFu), (sm0_pack >> 18) & 7u, (m1_pack >> 12) & 3u, (m2_pack >> 18) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.w & 0xFFFF0000u),
                       dyadic_bf16_detail::dyadic_stage2_delta_exact_f32(static_cast<uint8_t>(ey >> 24), (sm0_pack >> 21) & 7u, (m1_pack >> 14) & 3u, (m2_pack >> 21) & 7u),
                       acc);
        } else {
            acc = fmaf(__uint_as_float(a_vec.x << 16),
                       dyadic_bf16_detail::dyadic_stage2_delta_finite_f32(static_cast<uint8_t>(ex & 0xFFu), sm0_pack & 7u, m2_pack & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.x & 0xFFFF0000u),
                       dyadic_bf16_detail::dyadic_stage2_delta_finite_f32(static_cast<uint8_t>((ex >> 8) & 0xFFu), (sm0_pack >> 3) & 7u, (m2_pack >> 3) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.y << 16),
                       dyadic_bf16_detail::dyadic_stage2_delta_finite_f32(static_cast<uint8_t>((ex >> 16) & 0xFFu), (sm0_pack >> 6) & 7u, (m2_pack >> 6) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.y & 0xFFFF0000u),
                       dyadic_bf16_detail::dyadic_stage2_delta_finite_f32(static_cast<uint8_t>(ex >> 24), (sm0_pack >> 9) & 7u, (m2_pack >> 9) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.z << 16),
                       dyadic_bf16_detail::dyadic_stage2_delta_finite_f32(static_cast<uint8_t>(ey & 0xFFu), (sm0_pack >> 12) & 7u, (m2_pack >> 12) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.z & 0xFFFF0000u),
                       dyadic_bf16_detail::dyadic_stage2_delta_finite_f32(static_cast<uint8_t>((ey >> 8) & 0xFFu), (sm0_pack >> 15) & 7u, (m2_pack >> 15) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.w << 16),
                       dyadic_bf16_detail::dyadic_stage2_delta_finite_f32(static_cast<uint8_t>((ey >> 16) & 0xFFu), (sm0_pack >> 18) & 7u, (m2_pack >> 18) & 7u),
                       acc);
            acc = fmaf(__uint_as_float(a_vec.w & 0xFFFF0000u),
                       dyadic_bf16_detail::dyadic_stage2_delta_finite_f32(static_cast<uint8_t>(ey >> 24), (sm0_pack >> 21) & 7u, (m2_pack >> 21) & 7u),
                       acc);
        }
    }

    const unsigned int tail_k_start = full_iters * dyadic_bf16_detail::DYADIC_WARP_STEP;
    for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
        const unsigned int k_idx = tail_k_start + ts * 32u + lane;
        const float af = __bfloat162float(A_row[k_idx]);
        const uint8_t exp = exp_row[k_idx];
        const uint32_t sm0 = dyadic_bf16_detail::load_3bit_scalar(sm0_row, k_idx);
        const uint32_t m2 = dyadic_bf16_detail::load_3bit_scalar(m2_row, k_idx);
        float dw2;
        if (__builtin_expect(exp == 0xFFu, 0)) {
            const uint32_t m1 =
                (m1_row != nullptr) ? dyadic_bf16_detail::load_2bit_scalar(m1_row, k_idx) : 0u;
            dw2 = dyadic_bf16_detail::dyadic_stage2_delta_exact_f32(exp, sm0, m1, m2);
        } else {
            dw2 = dyadic_bf16_detail::dyadic_stage2_delta_finite_f32(exp, sm0, m2);
        }
        acc = fmaf(af, dw2, acc);
    }

    acc = dyadic_bf16_detail::warp_sum_xor(acc);
    if (lane == 0u) {
        Y_inout[static_cast<uint64_t>(m) * N + row] += acc;
    }
}

// Lossless bit-exact reconstruction of original row-major [N, K] BF16 u16 bit patterns
// across all 65,536 BF16 bit patterns (0 differing bits).
// Grid: (ceil(ceil(N / 4) / 8), ceil(K / 2048), 1)   Block: (256, 1, 1)
extern "C" __global__ void dyadic_bf16_reconstruct_exact(
    const uint8_t* __restrict__ sm0_packed,
    const uint8_t* __restrict__ m1_packed,
    const uint8_t* __restrict__ m2_packed,
    const uint8_t* __restrict__ exp_blob,
    const uint64_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    uint16_t* __restrict__ out_bf16,
    uint32_t N,
    uint32_t K
) {
    if (N == 0u || K == 0u || (K & 31u) != 0u) {
        return;
    }

    const unsigned int num_row_tiles = (N + dyadic_bf16_detail::DYADIC_TILE_ROWS - 1u) >> 2;
    const unsigned int num_k_tiles = (K + dyadic_bf16_detail::DYADIC_TILE_K - 1u) >> 11;
    const unsigned int kt = blockIdx.y;
    if (kt >= num_k_tiles) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    alignas(16) __shared__ uint32_t s_tans[qtip_tans::TANS_TABLE_LEN];
    qtip_tans::tans_load_table_256t(d_tans_table, s_tans, static_cast<int>(tid));
    __syncthreads();

    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int rt = blockIdx.x * dyadic_bf16_detail::RECON_WARPS_PER_BLOCK + wid;
    if (rt >= num_row_tiles) {
        return;
    }

    const unsigned int r_start = rt * dyadic_bf16_detail::DYADIC_TILE_ROWS;
    const unsigned int r_len =
        (N - r_start < dyadic_bf16_detail::DYADIC_TILE_ROWS)
            ? (N - r_start)
            : dyadic_bf16_detail::DYADIC_TILE_ROWS;
    const unsigned int k_start = kt * dyadic_bf16_detail::DYADIC_TILE_K;
    const unsigned int k_len =
        (K - k_start < dyadic_bf16_detail::DYADIC_TILE_K)
            ? (K - k_start)
            : dyadic_bf16_detail::DYADIC_TILE_K;
    const unsigned int full_iters = k_len >> 8;
    const unsigned int tail_steps = (k_len & 255u) >> 5;

    const uint64_t tile_idx = static_cast<uint64_t>(rt) * num_k_tiles + kt;
    qtip_tans::TansLaneReader reader =
        qtip_tans::tans_init_lane_reader(exp_blob + tile_offsets[tile_idx], static_cast<int>(lane));

    const uint64_t K_ull = static_cast<uint64_t>(K);
    const uint64_t row_3b_stride = (K_ull >> 3) * 3ull;
    const uint64_t row_2b_stride = K_ull >> 2;

    for (unsigned int iter = 0u; iter < full_iters; ++iter) {
        const unsigned int k_warp = k_start + iter * dyadic_bf16_detail::DYADIC_WARP_STEP;
        const unsigned int k_base = k_warp + lane * dyadic_bf16_detail::DYADIC_VEC;
        const uint64_t warp_3b_off = (static_cast<uint64_t>(k_warp) >> 3) * 3ull;

        for (unsigned int r = 0u; r < r_len; ++r) {
            const uint64_t row_idx = static_cast<uint64_t>(r_start + r);
            const uint32_t sm0_pack = dyadic_bf16_detail::load_3bit_8_warp(
                sm0_packed + row_idx * row_3b_stride + warp_3b_off, lane);
            const uint32_t m1_pack = dyadic_bf16_detail::load_2bit_8_lane(
                m1_packed + row_idx * row_2b_stride, k_base);
            const uint32_t m2_pack = dyadic_bf16_detail::load_3bit_8_warp(
                m2_packed + row_idx * row_3b_stride + warp_3b_off, lane);

            const uint16_t w0 = dyadic_bf16_detail::dyadic_stage2_u16(
                qtip_tans::tans_decode_sym(reader, s_tans), sm0_pack & 7u, m1_pack & 3u, m2_pack & 7u);
            const uint16_t w1 = dyadic_bf16_detail::dyadic_stage2_u16(
                qtip_tans::tans_decode_sym(reader, s_tans), (sm0_pack >> 3) & 7u, (m1_pack >> 2) & 3u, (m2_pack >> 3) & 7u);
            const uint16_t w2 = dyadic_bf16_detail::dyadic_stage2_u16(
                qtip_tans::tans_decode_sym(reader, s_tans), (sm0_pack >> 6) & 7u, (m1_pack >> 4) & 3u, (m2_pack >> 6) & 7u);
            const uint16_t w3 = dyadic_bf16_detail::dyadic_stage2_u16(
                qtip_tans::tans_decode_sym(reader, s_tans), (sm0_pack >> 9) & 7u, (m1_pack >> 6) & 3u, (m2_pack >> 9) & 7u);
            const uint16_t w4 = dyadic_bf16_detail::dyadic_stage2_u16(
                qtip_tans::tans_decode_sym(reader, s_tans), (sm0_pack >> 12) & 7u, (m1_pack >> 8) & 3u, (m2_pack >> 12) & 7u);
            const uint16_t w5 = dyadic_bf16_detail::dyadic_stage2_u16(
                qtip_tans::tans_decode_sym(reader, s_tans), (sm0_pack >> 15) & 7u, (m1_pack >> 10) & 3u, (m2_pack >> 15) & 7u);
            const uint16_t w6 = dyadic_bf16_detail::dyadic_stage2_u16(
                qtip_tans::tans_decode_sym(reader, s_tans), (sm0_pack >> 18) & 7u, (m1_pack >> 12) & 3u, (m2_pack >> 18) & 7u);
            const uint16_t w7 = dyadic_bf16_detail::dyadic_stage2_u16(
                qtip_tans::tans_decode_sym(reader, s_tans), (sm0_pack >> 21) & 7u, (m1_pack >> 14) & 3u, (m2_pack >> 21) & 7u);

            uint4 out_vec;
            out_vec.x = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
            out_vec.y = static_cast<uint32_t>(w2) | (static_cast<uint32_t>(w3) << 16);
            out_vec.z = static_cast<uint32_t>(w4) | (static_cast<uint32_t>(w5) << 16);
            out_vec.w = static_cast<uint32_t>(w6) | (static_cast<uint32_t>(w7) << 16);
            *reinterpret_cast<uint4*>(out_bf16 + row_idx * K_ull + k_base) = out_vec;
        }
    }

    for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
        const unsigned int k_idx = k_start + full_iters * dyadic_bf16_detail::DYADIC_WARP_STEP + ts * 32u + lane;
        for (unsigned int r = 0u; r < r_len; ++r) {
            const uint64_t row_idx = static_cast<uint64_t>(r_start + r);
            const uint8_t exp = qtip_tans::tans_decode_sym(reader, s_tans);
            const uint32_t sm0 = dyadic_bf16_detail::load_3bit_scalar(sm0_packed + row_idx * row_3b_stride, k_idx);
            const uint32_t m1 = dyadic_bf16_detail::load_2bit_scalar(m1_packed + row_idx * row_2b_stride, k_idx);
            const uint32_t m2 = dyadic_bf16_detail::load_3bit_scalar(m2_packed + row_idx * row_3b_stride, k_idx);
            out_bf16[row_idx * K_ull + k_idx] = dyadic_bf16_detail::dyadic_stage2_u16(exp, sm0, m1, m2);
        }
    }
}
