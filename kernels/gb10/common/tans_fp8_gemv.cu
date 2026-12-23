// SPDX-License-Identifier: AGPL-3.0-only
//
// Bit-Exact Lossless GPU tANS-FP8 ("DFloat6-tANS") Dequantization & Fused GEMV Kernels
// for NVIDIA GB10 / Blackwell (sm_121a & sm_120a, CUDA 13.0).
//
// Wire layout matching `atlas-quant::tans_fp8` bit-for-bit:
//   - Per-weight FP8 E4M3FN byte `b = [sign(1):7 | exp(4):6..3 | mant(3):2..0]`:
//       exp4 = (b >> 3) & 0x0F
//       sm4  = ((b & 0x80) >> 4) | (b & 0x07)
//   - Paired adjacent weights `(w0, w1)` along K:
//       exp_pair = (exp0 & 0x0F) | ((exp1 & 0x0F) << 4)   (256-state tANS symbol)
//       sm_pair  = (sm0  & 0x0F) | ((sm1  & 0x0F) << 4)   (raw byte, 4.0 bpw for even K)
//   - Bit-exact recombination (`uint16_t packed = w0 | (w1 << 8)` across all 65,536 pairs):
//       packed = (sm_pair & 0x07) | ((sm_pair & 0x78) << 4) | ((sm_pair & 0x80) << 8)
//              | ((exp_pair & 0x0F) << 3) | ((exp_pair & 0xF0) << 7)
//   - Tile geometry:
//       TANS_FP8_TILE_ROWS    = 4
//       TANS_FP8_TILE_K       = 2048  (1024 pairs/row)
//       TANS_FP8_PAIR_VEC     = 8     (uint2 = 8 sm_pair bytes = 16 FP8 weights/lane)
//       TANS_FP8_WARP_PAIRS   = 256   (32 lanes * 8 pairs = 512 weights/warp step)
//       TANS_FP8_RAW_FLAG     = 0x8000 (bit 15 of first LE u16 in tile header)
//   - Tile encoding per tile (rt, kt) at tile_idx = rt * num_k_tiles + kt:
//       r_start = rt * 4,    r_len = min(4, N - r_start)
//       k_start = kt * 2048, k_len = min(2048, K - k_start)
//       p_start = kt * 1024, p_len = (k_len + 1) >> 1
//       full_iters = k_len >> 9                                   (512-weight full steps)
//       tail_steps = ((p_len - full_iters * 256) + 31) >> 5       (32-pair tail steps)
//       If `(tile_bytes[1] & 0x80) != 0`: raw 4-byte header + coalesced warp-step exp_pair bytes.
//       Else: 128-byte header 32-lane tANS tile decoded via `tans_warp_decode.cuh`.
//
// Performance architecture (GB10 sm_121a):
//   - `tans_fp8_dequant_fp8`:
//       Grid: (ceil(num_row_tiles / 8), num_k_tiles, 1), Block: (256, 1, 1)
//       8 warps/block (32 rows/block), 8 KiB SMEM `s_tans[2048]`, bit-exact uint4 stores.
//   - `tans_fp8_gemv_bf16` & `tans_fp8_gemv_fp32out`:
//       Grid: (ceil(num_row_tiles / 2), M, 1), Block: (64, 1, 1)
//       2 warps/block (8 output rows/block), 16,032 B SMEM (6 CTAs/SM = 12 warps/SM on sm_121a):
//         * 8,192 B pre-shifted `s_tans[2048]` LUT (`nb | (next_base << 4) | (exp_shifted << 17)`)
//         * 7,840 B (`2 * 3,920 B`) coalesced per-warp `exp_blob` SMEM staging buffer paired
//           with a pure 32-bit SMEM-indexed `SmemTansReader` (pure `LDS` refills, zero generic
//           `LD.E` or 64-bit pointer arithmetic on the hot path; seamless global fallback for
//           oversized tiles > 3,908 B and direct coalesced reads for raw incompressible tiles)
//         * Aligned 4-row fast path hoists all alignment checks outside the K-loop for direct
//           `uint4`/`uint2` streaming loads (`__ldg`/`__ldcs`)
//         * Zero-branch SWAR E4M3 NaN-to-zero + hardware `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`
//           paired dequant with optional 128x128 BF16 block scales
//         * Zero local stack frame, zero register spills, zero odd desc[UR], 64-bit indexing.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "tans_warp_decode.cuh"

namespace tans_fp8_detail {

static constexpr uint32_t TANS_FP8_TILE_ROWS = 4u;
static constexpr uint32_t TANS_FP8_TILE_K = 2048u;
static constexpr uint32_t TANS_FP8_TILE_PAIRS = 1024u;
static constexpr uint32_t TANS_FP8_PAIR_VEC = 8u;
static constexpr uint32_t TANS_FP8_WARP_PAIRS = 256u;
static constexpr uint32_t TANS_FP8_RAW_HEADER_BYTES = 4u;

static constexpr uint32_t DEQUANT_WARPS_PER_BLOCK = 8u;
static constexpr uint32_t GEMV_WARPS_PER_BLOCK = 2u;
// 8,192 B (s_tans) + 2 * 980 * 4 B (s_tiles) = 16,032 B (<= 16,042 B -> 6 CTAs/SM on sm_121a).
static constexpr uint32_t GEMV_STAGE_WORDS = 980u;

// Pure 32-bit SMEM-indexed tANS lane reader: avoids 64-bit generic `LD.E` / `IADD.64` on staged tiles.
struct SmemTansReader {
    uint32_t s_idx;
    uint32_t cur_w;
    uint32_t next_w;
    uint32_t bit_off;
    uint32_t state;
};

__device__ __forceinline__ SmemTansReader init_smem_reader(
    const uint32_t* __restrict__ my_s32,
    uint32_t byte_bias,
    uint32_t lane
) {
    const uint8_t* tile_base = reinterpret_cast<const uint8_t*>(my_s32) + byte_bias;
    const uint32_t init_st = (static_cast<uint32_t>(tile_base[2u * lane]) |
                              (static_cast<uint32_t>(tile_base[2u * lane + 1u]) << 8)) & 0x7FFu;
    const uint32_t lane_off = static_cast<uint32_t>(tile_base[64u + 2u * lane]) |
                              (static_cast<uint32_t>(tile_base[64u + 2u * lane + 1u]) << 8);
    const uint32_t rel_byte = byte_bias + qtip_tans::TANS_HEADER_BYTES + lane_off;
    const uint32_t w_idx = rel_byte >> 2;
    SmemTansReader r;
    r.cur_w = my_s32[w_idx];
    r.next_w = my_s32[w_idx + 1u];
    r.s_idx = w_idx + 2u;
    r.bit_off = (rel_byte & 3u) * 8u;
    r.state = init_st;
    return r;
}

// Pre-shifted `s_tans` entry layout:
//   bits  3..0  : nb          (0..11)
//   bits 14..4  : next_base   (0..2047)
//   bits 31..17 : exp_shifted = ((sym & 0x0F) << 3) | ((sym & 0xF0) << 7)
__device__ __forceinline__ uint32_t fp8_shift_exp_pair(uint32_t exp_pair) {
    return ((exp_pair & 0x0Fu) << 3) | ((exp_pair & 0xF0u) << 7);
}

__device__ __forceinline__ void tans_load_table_preshifted_64t(
    const uint32_t* __restrict__ d_tans_table,
    uint32_t* __restrict__ s_tans,
    unsigned int tid
) {
    #pragma unroll
    for (unsigned int i = 0u; i < 32u; ++i) {
        const uint32_t idx = tid + i * 64u;
        const uint32_t raw = d_tans_table[idx];
        const uint32_t sym = raw & 0xFFu;
        const uint32_t nb = (raw >> 8) & 0xFu;
        const uint32_t next_base = (raw >> 16) & 0x7FFu;
        s_tans[idx] = nb | (next_base << 4) | (fp8_shift_exp_pair(sym) << 17);
    }
}

__device__ __forceinline__ uint32_t decode_smem_exp_shifted(
    SmemTansReader& r,
    const uint32_t* __restrict__ my_s32,
    const uint32_t* __restrict__ s_tans
) {
    const uint32_t e = s_tans[r.state];
    const uint32_t nb = e & 0xFu;
    const uint32_t next_base = (e >> 4) & 0x7FFu;
    const uint32_t win = __funnelshift_r(r.cur_w, r.next_w, r.bit_off);
    const uint32_t bits = win & ((1u << nb) - 1u);
    r.state = next_base + bits;
    r.bit_off += nb;
    if (r.bit_off >= 32u) {
        r.bit_off -= 32u;
        r.cur_w = r.next_w;
        r.next_w = my_s32[r.s_idx++];
    }
    return e >> 17;
}

__device__ __forceinline__ uint32_t decode_global_exp_shifted(
    qtip_tans::TansLaneReader& r,
    const uint32_t* __restrict__ s_tans
) {
    const uint32_t e = s_tans[r.state];
    const uint32_t nb = e & 0xFu;
    const uint32_t next_base = (e >> 4) & 0x7FFu;
    const uint32_t win = __funnelshift_r(r.cur_w, r.next_w, r.bit_off);
    const uint32_t bits = win & ((1u << nb) - 1u);
    r.state = next_base + bits;
    r.bit_off += nb;
    if (r.bit_off >= 32u) {
        r.bit_off -= 32u;
        r.cur_w = r.next_w;
        r.next_w = *(r.p32++);
    }
    return e >> 17;
}

// Bit-exact inverse of `fp8_pair_split`: returns `(w0 | (w1 << 8))` across all 65,536 byte pairs.
__device__ __forceinline__ uint16_t fp8_pair_join_u16(uint32_t exp_pair, uint32_t sm_pair) {
    const uint32_t packed =
        (sm_pair & 0x07u) |
        ((sm_pair & 0x78u) << 4) |
        ((sm_pair & 0x80u) << 8) |
        fp8_shift_exp_pair(exp_pair);
    return static_cast<uint16_t>(packed);
}

// Reconstruct paired FP8 E4M3FN weights from pre-shifted `exp_shifted` + `sm_pair` and convert
// directly to float2 via hardware `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`.
// Zero-branch SWAR mask maps E4M3 NaN (0x7F / 0xFF) to +-0.0f matching Atlas's `fp8_e4m3_to_f32`.
__device__ __forceinline__ float2 fp8_pair_shifted_to_f32x2(uint32_t exp_shifted, uint32_t sm_pair) {
    uint32_t packed =
        exp_shifted |
        (sm_pair & 0x07u) |
        ((sm_pair & 0x78u) << 4) |
        ((sm_pair & 0x80u) << 8);
    const uint32_t nan_bits = ((packed & 0x7F7Fu) + 0x0101u) & 0x8080u;
    packed &= ~(nan_bits - (nan_bits >> 7));
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(static_cast<uint16_t>(packed)));
    float f0, f1;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(static_cast<uint16_t>(h2_bits)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(static_cast<uint16_t>(h2_bits >> 16)));
    return make_float2(f0, f1);
}

__device__ __forceinline__ float pair_shifted_dot_fma(
    uint32_t exp_shifted,
    uint32_t sm_pair,
    float a0,
    float a1,
    float acc
) {
    const float2 w = fp8_pair_shifted_to_f32x2(exp_shifted, sm_pair);
    acc = fmaf(a0, w.x, acc);
    acc = fmaf(a1, w.y, acc);
    return acc;
}

__device__ __forceinline__ uint2 load_u2_streaming(const uint8_t* ptr, bool aligned8) {
    if (aligned8) {
        return __ldcs(reinterpret_cast<const uint2*>(ptr));
    }
    const uint32_t lo = static_cast<uint32_t>(ptr[0]) |
                        (static_cast<uint32_t>(ptr[1]) << 8) |
                        (static_cast<uint32_t>(ptr[2]) << 16) |
                        (static_cast<uint32_t>(ptr[3]) << 24);
    const uint32_t hi = static_cast<uint32_t>(ptr[4]) |
                        (static_cast<uint32_t>(ptr[5]) << 8) |
                        (static_cast<uint32_t>(ptr[6]) << 16) |
                        (static_cast<uint32_t>(ptr[7]) << 24);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ void load_a16_bf16(
    const __nv_bfloat16* ptr,
    bool aligned16,
    uint4& a0,
    uint4& a1
) {
    if (aligned16) {
        a0 = __ldg(reinterpret_cast<const uint4*>(ptr));
        a1 = __ldg(reinterpret_cast<const uint4*>(ptr + 8u));
        return;
    }
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    a0.x = static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
    a0.y = static_cast<uint32_t>(p16[2]) | (static_cast<uint32_t>(p16[3]) << 16);
    a0.z = static_cast<uint32_t>(p16[4]) | (static_cast<uint32_t>(p16[5]) << 16);
    a0.w = static_cast<uint32_t>(p16[6]) | (static_cast<uint32_t>(p16[7]) << 16);
    a1.x = static_cast<uint32_t>(p16[8]) | (static_cast<uint32_t>(p16[9]) << 16);
    a1.y = static_cast<uint32_t>(p16[10]) | (static_cast<uint32_t>(p16[11]) << 16);
    a1.z = static_cast<uint32_t>(p16[12]) | (static_cast<uint32_t>(p16[13]) << 16);
    a1.w = static_cast<uint32_t>(p16[14]) | (static_cast<uint32_t>(p16[15]) << 16);
}

__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float decode8_smem_dot(
    SmemTansReader& reader,
    const uint32_t* __restrict__ my_s32,
    const uint32_t* __restrict__ s_tans,
    uint2 sm_vec,
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7,
    float f8, float f9, float f10, float f11,
    float f12, float f13, float f14, float f15
) {
    const uint32_t sx = sm_vec.x;
    const uint32_t sy = sm_vec.y;
    float dot = 0.0f;
    dot = pair_shifted_dot_fma(decode_smem_exp_shifted(reader, my_s32, s_tans), sx & 0xFFu, f0, f1, dot);
    dot = pair_shifted_dot_fma(decode_smem_exp_shifted(reader, my_s32, s_tans), (sx >> 8) & 0xFFu, f2, f3, dot);
    dot = pair_shifted_dot_fma(decode_smem_exp_shifted(reader, my_s32, s_tans), (sx >> 16) & 0xFFu, f4, f5, dot);
    dot = pair_shifted_dot_fma(decode_smem_exp_shifted(reader, my_s32, s_tans), sx >> 24, f6, f7, dot);

    dot = pair_shifted_dot_fma(decode_smem_exp_shifted(reader, my_s32, s_tans), sy & 0xFFu, f8, f9, dot);
    dot = pair_shifted_dot_fma(decode_smem_exp_shifted(reader, my_s32, s_tans), (sy >> 8) & 0xFFu, f10, f11, dot);
    dot = pair_shifted_dot_fma(decode_smem_exp_shifted(reader, my_s32, s_tans), (sy >> 16) & 0xFFu, f12, f13, dot);
    dot = pair_shifted_dot_fma(decode_smem_exp_shifted(reader, my_s32, s_tans), sy >> 24, f14, f15, dot);
    return dot;
}

// Cold-path fallback helpers use `#pragma unroll 1` to keep kernel binary compact (~16 KiB,
// 100% L1 I-cache resident) while preserving full unrolling on the hot SMEM-staged path.
__device__ __forceinline__ float decode8_global_dot_cold(
    qtip_tans::TansLaneReader& reader,
    const uint32_t* __restrict__ s_tans,
    uint2 sm_vec,
    uint4 a0,
    uint4 a1
) {
    float dot = 0.0f;
    #pragma unroll 1
    for (unsigned int j = 0u; j < 8u; ++j) {
        const uint32_t sm_word = (j < 4u) ? sm_vec.x : sm_vec.y;
        const uint32_t sm_pair = (sm_word >> ((j & 3u) * 8u)) & 0xFFu;
        uint32_t a_pair = 0u;
        switch (j) {
            case 0u: a_pair = a0.x; break;
            case 1u: a_pair = a0.y; break;
            case 2u: a_pair = a0.z; break;
            case 3u: a_pair = a0.w; break;
            case 4u: a_pair = a1.x; break;
            case 5u: a_pair = a1.y; break;
            case 6u: a_pair = a1.z; break;
            default: a_pair = a1.w; break;
        }
        const float af0 = __uint_as_float(a_pair << 16);
        const float af1 = __uint_as_float(a_pair & 0xFFFF0000u);
        dot = pair_shifted_dot_fma(decode_global_exp_shifted(reader, s_tans), sm_pair, af0, af1, dot);
    }
    return dot;
}

__device__ __forceinline__ float raw8_pairs_dot_cold(
    uint2 exp_vec,
    uint2 sm_vec,
    uint4 a0,
    uint4 a1
) {
    float dot = 0.0f;
    #pragma unroll 1
    for (unsigned int j = 0u; j < 8u; ++j) {
        const uint32_t exp_word = (j < 4u) ? exp_vec.x : exp_vec.y;
        const uint32_t sm_word = (j < 4u) ? sm_vec.x : sm_vec.y;
        const uint32_t shift = (j & 3u) * 8u;
        const uint32_t exp_pair = (exp_word >> shift) & 0xFFu;
        const uint32_t sm_pair = (sm_word >> shift) & 0xFFu;
        uint32_t a_pair = 0u;
        switch (j) {
            case 0u: a_pair = a0.x; break;
            case 1u: a_pair = a0.y; break;
            case 2u: a_pair = a0.z; break;
            case 3u: a_pair = a0.w; break;
            case 4u: a_pair = a1.x; break;
            case 5u: a_pair = a1.y; break;
            case 6u: a_pair = a1.z; break;
            default: a_pair = a1.w; break;
        }
        const float af0 = __uint_as_float(a_pair << 16);
        const float af1 = __uint_as_float(a_pair & 0xFFFF0000u);
        dot = pair_shifted_dot_fma(fp8_shift_exp_pair(exp_pair), sm_pair, af0, af1, dot);
    }
    return dot;
}

__device__ __forceinline__ float tail_pair_shifted_dot(
    uint32_t exp_shifted,
    uint32_t sm_pair,
    float a0,
    float a1,
    bool has_k1
) {
    const float2 w = fp8_pair_shifted_to_f32x2(exp_shifted, sm_pair);
    float dot = a0 * w.x;
    if (has_k1) {
        dot = fmaf(a1, w.y, dot);
    }
    return dot;
}

__device__ __forceinline__ bool try_stage_tile_to_smem(
    const uint8_t* __restrict__ exp_blob,
    unsigned long long off0,
    unsigned long long off1,
    uint32_t* __restrict__ my_s32,
    unsigned int lane,
    uint32_t& out_byte_bias
) {
    const uint8_t* g_tile = exp_blob + off0;
    const uintptr_t g_addr = reinterpret_cast<uintptr_t>(g_tile);
    const bool can_align_start = (off0 >= 4ull) || ((g_addr & static_cast<uintptr_t>(3u)) == 0u);
    if (can_align_start && off1 >= off0) {
        const uintptr_t g_start = g_addr & ~static_cast<uintptr_t>(3u);
        const uintptr_t g_end =
            ((g_addr + static_cast<uintptr_t>(off1 - off0)) & ~static_cast<uintptr_t>(3u)) +
            static_cast<uintptr_t>(8u);
        const unsigned long long copy_words_ull = static_cast<unsigned long long>((g_end - g_start) >> 2);
        if (copy_words_ull <= static_cast<unsigned long long>(GEMV_STAGE_WORDS)) {
            const unsigned int copy_words = static_cast<unsigned int>(copy_words_ull);
            const uint32_t* g32 = reinterpret_cast<const uint32_t*>(g_start);
            // WAR barrier: under sm_121a Independent Thread Scheduling, ensure all warp lanes
            // finished reading the previous K-tile from `my_s32` before overwriting it.
            __syncwarp();
            for (unsigned int w = lane; w < copy_words; w += 32u) {
                my_s32[w] = __ldcs(g32 + w);
            }
            __syncwarp();
            out_byte_bias = static_cast<uint32_t>(g_addr & static_cast<uintptr_t>(3u));
            return true;
        }
    }
    out_byte_bias = 0u;
    return false;
}

template <typename OutT>
__device__ __forceinline__ void store_gemv_out(OutT* dst, float val);

template <>
__device__ __forceinline__ void store_gemv_out<__nv_bfloat16>(__nv_bfloat16* dst, float val) {
    *dst = __float2bfloat16_rn(val);
}

template <>
__device__ __forceinline__ void store_gemv_out<float>(float* dst, float val) {
    *dst = val;
}

template <typename OutT>
__device__ __forceinline__ void tans_fp8_gemv_impl(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    const __nv_bfloat16* __restrict__ block_scales,
    OutT* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int scale_stride
) {
    const unsigned int m = blockIdx.y;
    if (m >= M || N == 0u || K == 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    alignas(16) __shared__ uint32_t s_tans[qtip_tans::TANS_TABLE_LEN];
    alignas(16) __shared__ uint32_t s_tiles[GEMV_WARPS_PER_BLOCK][GEMV_STAGE_WORDS];

    tans_load_table_preshifted_64t(d_tans_table, s_tans, tid);
    __syncthreads();

    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int num_row_tiles = (N + TANS_FP8_TILE_ROWS - 1u) >> 2;
    const unsigned int num_k_tiles = (K + TANS_FP8_TILE_K - 1u) >> 11;
    const unsigned int rt = blockIdx.x * GEMV_WARPS_PER_BLOCK + wid;
    if (rt >= num_row_tiles) {
        return;
    }

    const unsigned int r_start = rt * TANS_FP8_TILE_ROWS;
    const unsigned int r_len = (N - r_start < TANS_FP8_TILE_ROWS) ? (N - r_start) : TANS_FP8_TILE_ROWS;
    const unsigned int pairs_per_row = (K + 1u) >> 1;
    const unsigned long long pairs_ull = static_cast<unsigned long long>(pairs_per_row);
    const unsigned long long rt_tile_base = static_cast<unsigned long long>(rt) * num_k_tiles;
    const __nv_bfloat16* A_row = A + static_cast<unsigned long long>(m) * K;
    const bool a_aligned16 = (reinterpret_cast<uintptr_t>(A_row) & static_cast<uintptr_t>(15u)) == 0u;
    const bool sm_aligned8 =
        ((pairs_per_row & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sm_bytes) & static_cast<uintptr_t>(7u)) == 0u);

    const unsigned int eff_scale_stride = (scale_stride != 0u) ? scale_stride : ((K + 127u) >> 7);
    // All 4 rows in a warp tile share r_start >> 7 because 128 % 4 == 0.
    const __nv_bfloat16* scale_row_ptr =
        (block_scales != nullptr)
            ? (block_scales + static_cast<unsigned long long>(r_start >> 7) * eff_scale_stride)
            : nullptr;

    uint32_t* my_s32 = s_tiles[wid];

    // Fast path for aligned full 4-row warp tiles (99.9%+ of all LLM projections):
    // hoists alignment checks outside the K-loop for direct uint4/uint2 streaming loads.
    if (r_len == 4u && a_aligned16 && sm_aligned8) {
        const uint8_t* sm_r0 = sm_bytes + static_cast<unsigned long long>(r_start) * pairs_ull;
        const uint8_t* sm_r1 = sm_r0 + pairs_ull;
        const uint8_t* sm_r2 = sm_r1 + pairs_ull;
        const uint8_t* sm_r3 = sm_r2 + pairs_ull;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (unsigned int kt = 0u; kt < num_k_tiles; ++kt) {
            const unsigned int k_start = kt * TANS_FP8_TILE_K;
            const unsigned int k_len = (K - k_start < TANS_FP8_TILE_K) ? (K - k_start) : TANS_FP8_TILE_K;
            const unsigned int p_start = kt * TANS_FP8_TILE_PAIRS;
            const unsigned int p_len = (k_len + 1u) >> 1;
            const unsigned int full_iters = k_len >> 9;
            const unsigned int rem_pairs = p_len - full_iters * TANS_FP8_WARP_PAIRS;
            const unsigned int tail_steps = (rem_pairs + 31u) >> 5;

            const unsigned long long off0 = tile_offsets[rt_tile_base + kt];
            const unsigned long long off1 = tile_offsets[rt_tile_base + kt + 1u];
            const uint8_t* g_tile = exp_blob + off0;

            // Stage tile into SMEM BEFORE inspecting the header byte to eliminate a serial
            // global DRAM round-trip before the coalesced tile copy can issue.
            uint32_t byte_bias = 0u;
            const bool staged = try_stage_tile_to_smem(exp_blob, off0, off1, my_s32, lane, byte_bias);
            const uint8_t* tile_hdr =
                staged ? (reinterpret_cast<const uint8_t*>(my_s32) + byte_bias) : g_tile;
            const bool is_raw = (tile_hdr[1] & 0x80u) != 0u;

            if (!is_raw) {
                if (staged) {
                    SmemTansReader reader = init_smem_reader(my_s32, byte_bias, lane);

                    for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                        const unsigned int p_base =
                            p_start + iter * TANS_FP8_WARP_PAIRS + lane * TANS_FP8_PAIR_VEC;
                        const unsigned int k_base = p_base << 1;

                        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(A_row + k_base));
                        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(A_row + k_base + 8u));
                        const float f0 = __uint_as_float(a0.x << 16);
                        const float f1 = __uint_as_float(a0.x & 0xFFFF0000u);
                        const float f2 = __uint_as_float(a0.y << 16);
                        const float f3 = __uint_as_float(a0.y & 0xFFFF0000u);
                        const float f4 = __uint_as_float(a0.z << 16);
                        const float f5 = __uint_as_float(a0.z & 0xFFFF0000u);
                        const float f6 = __uint_as_float(a0.w << 16);
                        const float f7 = __uint_as_float(a0.w & 0xFFFF0000u);
                        const float f8 = __uint_as_float(a1.x << 16);
                        const float f9 = __uint_as_float(a1.x & 0xFFFF0000u);
                        const float f10 = __uint_as_float(a1.y << 16);
                        const float f11 = __uint_as_float(a1.y & 0xFFFF0000u);
                        const float f12 = __uint_as_float(a1.z << 16);
                        const float f13 = __uint_as_float(a1.z & 0xFFFF0000u);
                        const float f14 = __uint_as_float(a1.w << 16);
                        const float f15 = __uint_as_float(a1.w & 0xFFFF0000u);

                        const float scale = (scale_row_ptr != nullptr)
                                                ? __bfloat162float(__ldg(scale_row_ptr + (k_base >> 7)))
                                                : 1.0f;

                        const uint2 sm0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + p_base));
                        const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + p_base));
                        const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + p_base));
                        const uint2 sm3 = __ldcs(reinterpret_cast<const uint2*>(sm_r3 + p_base));

                        acc0 = fmaf(scale, decode8_smem_dot(reader, my_s32, s_tans, sm0,
                            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15), acc0);
                        acc1 = fmaf(scale, decode8_smem_dot(reader, my_s32, s_tans, sm1,
                            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15), acc1);
                        acc2 = fmaf(scale, decode8_smem_dot(reader, my_s32, s_tans, sm2,
                            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15), acc2);
                        acc3 = fmaf(scale, decode8_smem_dot(reader, my_s32, s_tans, sm3,
                            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15), acc3);
                    }

                    const unsigned int tail_p_start = p_start + full_iters * TANS_FP8_WARP_PAIRS;
                    for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                        const unsigned int p_idx = tail_p_start + ts * 32u + lane;
                        const uint32_t e0 = decode_smem_exp_shifted(reader, my_s32, s_tans);
                        const uint32_t e1 = decode_smem_exp_shifted(reader, my_s32, s_tans);
                        const uint32_t e2 = decode_smem_exp_shifted(reader, my_s32, s_tans);
                        const uint32_t e3 = decode_smem_exp_shifted(reader, my_s32, s_tans);
                        if (p_idx < pairs_per_row) {
                            const unsigned int k0 = p_idx << 1;
                            const bool has_k1 = (k0 + 1u) < K;
                            const float a0 = __bfloat162float(A_row[k0]);
                            const float a1 = has_k1 ? __bfloat162float(A_row[k0 + 1u]) : 0.0f;
                            const float scale = (scale_row_ptr != nullptr)
                                                    ? __bfloat162float(__ldg(scale_row_ptr + (k0 >> 7)))
                                                    : 1.0f;
                            acc0 = fmaf(scale, tail_pair_shifted_dot(e0, sm_r0[p_idx], a0, a1, has_k1), acc0);
                            acc1 = fmaf(scale, tail_pair_shifted_dot(e1, sm_r1[p_idx], a0, a1, has_k1), acc1);
                            acc2 = fmaf(scale, tail_pair_shifted_dot(e2, sm_r2[p_idx], a0, a1, has_k1), acc2);
                            acc3 = fmaf(scale, tail_pair_shifted_dot(e3, sm_r3[p_idx], a0, a1, has_k1), acc3);
                        }
                    }
                } else {
                    qtip_tans::TansLaneReader reader =
                        qtip_tans::tans_init_lane_reader(g_tile, static_cast<int>(lane));

                    #pragma unroll 1
                    for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                        const unsigned int p_base =
                            p_start + iter * TANS_FP8_WARP_PAIRS + lane * TANS_FP8_PAIR_VEC;
                        const unsigned int k_base = p_base << 1;

                        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(A_row + k_base));
                        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(A_row + k_base + 8u));
                        const float scale = (scale_row_ptr != nullptr)
                                                ? __bfloat162float(__ldg(scale_row_ptr + (k_base >> 7)))
                                                : 1.0f;

                        const uint2 sm0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + p_base));
                        const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + p_base));
                        const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + p_base));
                        const uint2 sm3 = __ldcs(reinterpret_cast<const uint2*>(sm_r3 + p_base));

                        acc0 = fmaf(scale, decode8_global_dot_cold(reader, s_tans, sm0, a0, a1), acc0);
                        acc1 = fmaf(scale, decode8_global_dot_cold(reader, s_tans, sm1, a0, a1), acc1);
                        acc2 = fmaf(scale, decode8_global_dot_cold(reader, s_tans, sm2, a0, a1), acc2);
                        acc3 = fmaf(scale, decode8_global_dot_cold(reader, s_tans, sm3, a0, a1), acc3);
                    }

                    const unsigned int tail_p_start = p_start + full_iters * TANS_FP8_WARP_PAIRS;
                    #pragma unroll 1
                    for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                        const unsigned int p_idx = tail_p_start + ts * 32u + lane;
                        const uint32_t e0 = decode_global_exp_shifted(reader, s_tans);
                        const uint32_t e1 = decode_global_exp_shifted(reader, s_tans);
                        const uint32_t e2 = decode_global_exp_shifted(reader, s_tans);
                        const uint32_t e3 = decode_global_exp_shifted(reader, s_tans);
                        if (p_idx < pairs_per_row) {
                            const unsigned int k0 = p_idx << 1;
                            const bool has_k1 = (k0 + 1u) < K;
                            const float a0 = __bfloat162float(A_row[k0]);
                            const float a1 = has_k1 ? __bfloat162float(A_row[k0 + 1u]) : 0.0f;
                            const float scale = (scale_row_ptr != nullptr)
                                                    ? __bfloat162float(__ldg(scale_row_ptr + (k0 >> 7)))
                                                    : 1.0f;
                            acc0 = fmaf(scale, tail_pair_shifted_dot(e0, sm_r0[p_idx], a0, a1, has_k1), acc0);
                            acc1 = fmaf(scale, tail_pair_shifted_dot(e1, sm_r1[p_idx], a0, a1, has_k1), acc1);
                            acc2 = fmaf(scale, tail_pair_shifted_dot(e2, sm_r2[p_idx], a0, a1, has_k1), acc2);
                            acc3 = fmaf(scale, tail_pair_shifted_dot(e3, sm_r3[p_idx], a0, a1, has_k1), acc3);
                        }
                    }
                }
            } else {
                const uint8_t* raw_exp = g_tile + TANS_FP8_RAW_HEADER_BYTES;
                const bool raw_aligned8 =
                    (reinterpret_cast<uintptr_t>(raw_exp) & static_cast<uintptr_t>(7u)) == 0u;

                #pragma unroll 1
                for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                    const unsigned int p_base =
                        p_start + iter * TANS_FP8_WARP_PAIRS + lane * TANS_FP8_PAIR_VEC;
                    const unsigned int k_base = p_base << 1;

                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(A_row + k_base));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(A_row + k_base + 8u));
                    const float scale = (scale_row_ptr != nullptr)
                                            ? __bfloat162float(__ldg(scale_row_ptr + (k_base >> 7)))
                                            : 1.0f;

                    const uint8_t* iter_raw = raw_exp + static_cast<unsigned long long>(iter) * 4u * 256u;
                    const uint2 ex0 = load_u2_streaming(iter_raw + 0u * 256u + lane * 8u, raw_aligned8);
                    const uint2 ex1 = load_u2_streaming(iter_raw + 1u * 256u + lane * 8u, raw_aligned8);
                    const uint2 ex2 = load_u2_streaming(iter_raw + 2u * 256u + lane * 8u, raw_aligned8);
                    const uint2 ex3 = load_u2_streaming(iter_raw + 3u * 256u + lane * 8u, raw_aligned8);

                    const uint2 sm0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + p_base));
                    const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + p_base));
                    const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + p_base));
                    const uint2 sm3 = __ldcs(reinterpret_cast<const uint2*>(sm_r3 + p_base));

                    acc0 = fmaf(scale, raw8_pairs_dot_cold(ex0, sm0, a0, a1), acc0);
                    acc1 = fmaf(scale, raw8_pairs_dot_cold(ex1, sm1, a0, a1), acc1);
                    acc2 = fmaf(scale, raw8_pairs_dot_cold(ex2, sm2, a0, a1), acc2);
                    acc3 = fmaf(scale, raw8_pairs_dot_cold(ex3, sm3, a0, a1), acc3);
                }

                const uint8_t* tail_raw = raw_exp + static_cast<unsigned long long>(full_iters) * 4u * 256u;
                const unsigned int tail_p_start = p_start + full_iters * TANS_FP8_WARP_PAIRS;
                #pragma unroll 1
                for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                    const unsigned int p_idx = tail_p_start + ts * 32u + lane;
                    if (p_idx < pairs_per_row) {
                        const uint8_t* ts_raw = tail_raw + static_cast<unsigned long long>(ts) * 4u * 32u;
                        const unsigned int k0 = p_idx << 1;
                        const bool has_k1 = (k0 + 1u) < K;
                        const float a0 = __bfloat162float(A_row[k0]);
                        const float a1 = has_k1 ? __bfloat162float(A_row[k0 + 1u]) : 0.0f;
                        const float scale = (scale_row_ptr != nullptr)
                                                ? __bfloat162float(__ldg(scale_row_ptr + (k0 >> 7)))
                                                : 1.0f;
                        acc0 = fmaf(scale, tail_pair_shifted_dot(
                            fp8_shift_exp_pair(ts_raw[0u * 32u + lane]), sm_r0[p_idx], a0, a1, has_k1), acc0);
                        acc1 = fmaf(scale, tail_pair_shifted_dot(
                            fp8_shift_exp_pair(ts_raw[1u * 32u + lane]), sm_r1[p_idx], a0, a1, has_k1), acc1);
                        acc2 = fmaf(scale, tail_pair_shifted_dot(
                            fp8_shift_exp_pair(ts_raw[2u * 32u + lane]), sm_r2[p_idx], a0, a1, has_k1), acc2);
                        acc3 = fmaf(scale, tail_pair_shifted_dot(
                            fp8_shift_exp_pair(ts_raw[3u * 32u + lane]), sm_r3[p_idx], a0, a1, has_k1), acc3);
                    }
                }
            }
        }

        acc0 = warp_sum_xor(acc0);
        acc1 = warp_sum_xor(acc1);
        acc2 = warp_sum_xor(acc2);
        acc3 = warp_sum_xor(acc3);

        if (lane == 0u) {
            OutT* C_row = C + static_cast<unsigned long long>(m) * N + r_start;
            store_gemv_out(C_row + 0u, acc0);
            store_gemv_out(C_row + 1u, acc1);
            store_gemv_out(C_row + 2u, acc2);
            store_gemv_out(C_row + 3u, acc3);
        }
    } else {
        // General fallback for tail row-tiles (1 <= r_len <= 3) or unaligned / odd-K shapes.
        // Scalar accumulators guarantee zero local stack and zero register spills.
        const uint8_t* sm_r0 = sm_bytes + static_cast<unsigned long long>(r_start) * pairs_ull;
        const uint8_t* sm_r1 = (r_len >= 2u) ? (sm_r0 + pairs_ull) : nullptr;
        const uint8_t* sm_r2 = (r_len >= 3u) ? (sm_r1 + pairs_ull) : nullptr;
        const uint8_t* sm_r3 = (r_len >= 4u) ? (sm_r2 + pairs_ull) : nullptr;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        #pragma unroll 1
        for (unsigned int kt = 0u; kt < num_k_tiles; ++kt) {
            const unsigned int k_start = kt * TANS_FP8_TILE_K;
            const unsigned int k_len = (K - k_start < TANS_FP8_TILE_K) ? (K - k_start) : TANS_FP8_TILE_K;
            const unsigned int p_start = kt * TANS_FP8_TILE_PAIRS;
            const unsigned int p_len = (k_len + 1u) >> 1;
            const unsigned int full_iters = k_len >> 9;
            const unsigned int rem_pairs = p_len - full_iters * TANS_FP8_WARP_PAIRS;
            const unsigned int tail_steps = (rem_pairs + 31u) >> 5;

            const unsigned long long off0 = tile_offsets[rt_tile_base + kt];
            const uint8_t* g_tile = exp_blob + off0;
            const bool is_raw = (g_tile[1] & 0x80u) != 0u;

            if (!is_raw) {
                qtip_tans::TansLaneReader reader =
                    qtip_tans::tans_init_lane_reader(g_tile, static_cast<int>(lane));

                #pragma unroll 1
                for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                    const unsigned int p_base =
                        p_start + iter * TANS_FP8_WARP_PAIRS + lane * TANS_FP8_PAIR_VEC;
                    const unsigned int k_base = p_base << 1;

                    uint4 a0, a1;
                    load_a16_bf16(A_row + k_base, a_aligned16, a0, a1);
                    const float scale = (scale_row_ptr != nullptr)
                                            ? __bfloat162float(__ldg(scale_row_ptr + (k_base >> 7)))
                                            : 1.0f;

                    const uint2 sm0 = load_u2_streaming(sm_r0 + p_base, sm_aligned8);
                    acc0 = fmaf(scale, decode8_global_dot_cold(reader, s_tans, sm0, a0, a1), acc0);
                    if (r_len >= 2u) {
                        const uint2 sm1 = load_u2_streaming(sm_r1 + p_base, sm_aligned8);
                        acc1 = fmaf(scale, decode8_global_dot_cold(reader, s_tans, sm1, a0, a1), acc1);
                    }
                    if (r_len >= 3u) {
                        const uint2 sm2 = load_u2_streaming(sm_r2 + p_base, sm_aligned8);
                        acc2 = fmaf(scale, decode8_global_dot_cold(reader, s_tans, sm2, a0, a1), acc2);
                    }
                    if (r_len >= 4u) {
                        const uint2 sm3 = load_u2_streaming(sm_r3 + p_base, sm_aligned8);
                        acc3 = fmaf(scale, decode8_global_dot_cold(reader, s_tans, sm3, a0, a1), acc3);
                    }
                }

                const unsigned int tail_p_start = p_start + full_iters * TANS_FP8_WARP_PAIRS;
                #pragma unroll 1
                for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                    const unsigned int p_idx = tail_p_start + ts * 32u + lane;
                    const uint32_t e0 = decode_global_exp_shifted(reader, s_tans);
                    const uint32_t e1 = (r_len >= 2u) ? decode_global_exp_shifted(reader, s_tans) : 0u;
                    const uint32_t e2 = (r_len >= 3u) ? decode_global_exp_shifted(reader, s_tans) : 0u;
                    const uint32_t e3 = (r_len >= 4u) ? decode_global_exp_shifted(reader, s_tans) : 0u;
                    if (p_idx < pairs_per_row) {
                        const unsigned int k0 = p_idx << 1;
                        const bool has_k1 = (k0 + 1u) < K;
                        const float a0 = __bfloat162float(A_row[k0]);
                        const float a1 = has_k1 ? __bfloat162float(A_row[k0 + 1u]) : 0.0f;
                        const float scale = (scale_row_ptr != nullptr)
                                                ? __bfloat162float(__ldg(scale_row_ptr + (k0 >> 7)))
                                                : 1.0f;
                        acc0 = fmaf(scale, tail_pair_shifted_dot(e0, sm_r0[p_idx], a0, a1, has_k1), acc0);
                        if (r_len >= 2u) {
                            acc1 = fmaf(scale, tail_pair_shifted_dot(e1, sm_r1[p_idx], a0, a1, has_k1), acc1);
                        }
                        if (r_len >= 3u) {
                            acc2 = fmaf(scale, tail_pair_shifted_dot(e2, sm_r2[p_idx], a0, a1, has_k1), acc2);
                        }
                        if (r_len >= 4u) {
                            acc3 = fmaf(scale, tail_pair_shifted_dot(e3, sm_r3[p_idx], a0, a1, has_k1), acc3);
                        }
                    }
                }
            } else {
                const uint8_t* raw_exp = g_tile + TANS_FP8_RAW_HEADER_BYTES;
                const bool raw_aligned8 =
                    (reinterpret_cast<uintptr_t>(raw_exp) & static_cast<uintptr_t>(7u)) == 0u;

                #pragma unroll 1
                for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                    const unsigned int p_base =
                        p_start + iter * TANS_FP8_WARP_PAIRS + lane * TANS_FP8_PAIR_VEC;
                    const unsigned int k_base = p_base << 1;

                    uint4 a0, a1;
                    load_a16_bf16(A_row + k_base, a_aligned16, a0, a1);
                    const float scale = (scale_row_ptr != nullptr)
                                            ? __bfloat162float(__ldg(scale_row_ptr + (k_base >> 7)))
                                            : 1.0f;

                    const uint8_t* iter_raw =
                        raw_exp + static_cast<unsigned long long>(iter) * r_len * 256u;
                    const uint2 ex0 = load_u2_streaming(iter_raw + 0u * 256u + lane * 8u, raw_aligned8);
                    const uint2 sm0 = load_u2_streaming(sm_r0 + p_base, sm_aligned8);
                    acc0 = fmaf(scale, raw8_pairs_dot_cold(ex0, sm0, a0, a1), acc0);
                    if (r_len >= 2u) {
                        const uint2 ex1 = load_u2_streaming(iter_raw + 1u * 256u + lane * 8u, raw_aligned8);
                        const uint2 sm1 = load_u2_streaming(sm_r1 + p_base, sm_aligned8);
                        acc1 = fmaf(scale, raw8_pairs_dot_cold(ex1, sm1, a0, a1), acc1);
                    }
                    if (r_len >= 3u) {
                        const uint2 ex2 = load_u2_streaming(iter_raw + 2u * 256u + lane * 8u, raw_aligned8);
                        const uint2 sm2 = load_u2_streaming(sm_r2 + p_base, sm_aligned8);
                        acc2 = fmaf(scale, raw8_pairs_dot_cold(ex2, sm2, a0, a1), acc2);
                    }
                    if (r_len >= 4u) {
                        const uint2 ex3 = load_u2_streaming(iter_raw + 3u * 256u + lane * 8u, raw_aligned8);
                        const uint2 sm3 = load_u2_streaming(sm_r3 + p_base, sm_aligned8);
                        acc3 = fmaf(scale, raw8_pairs_dot_cold(ex3, sm3, a0, a1), acc3);
                    }
                }

                const uint8_t* tail_raw =
                    raw_exp + static_cast<unsigned long long>(full_iters) * r_len * 256u;
                const unsigned int tail_p_start = p_start + full_iters * TANS_FP8_WARP_PAIRS;
                #pragma unroll 1
                for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                    const unsigned int p_idx = tail_p_start + ts * 32u + lane;
                    if (p_idx < pairs_per_row) {
                        const uint8_t* ts_raw =
                            tail_raw + static_cast<unsigned long long>(ts) * r_len * 32u;
                        const unsigned int k0 = p_idx << 1;
                        const bool has_k1 = (k0 + 1u) < K;
                        const float a0 = __bfloat162float(A_row[k0]);
                        const float a1 = has_k1 ? __bfloat162float(A_row[k0 + 1u]) : 0.0f;
                        const float scale = (scale_row_ptr != nullptr)
                                                ? __bfloat162float(__ldg(scale_row_ptr + (k0 >> 7)))
                                                : 1.0f;
                        acc0 = fmaf(scale, tail_pair_shifted_dot(
                            fp8_shift_exp_pair(ts_raw[0u * 32u + lane]), sm_r0[p_idx], a0, a1, has_k1), acc0);
                        if (r_len >= 2u) {
                            acc1 = fmaf(scale, tail_pair_shifted_dot(
                                fp8_shift_exp_pair(ts_raw[1u * 32u + lane]), sm_r1[p_idx], a0, a1, has_k1), acc1);
                        }
                        if (r_len >= 3u) {
                            acc2 = fmaf(scale, tail_pair_shifted_dot(
                                fp8_shift_exp_pair(ts_raw[2u * 32u + lane]), sm_r2[p_idx], a0, a1, has_k1), acc2);
                        }
                        if (r_len >= 4u) {
                            acc3 = fmaf(scale, tail_pair_shifted_dot(
                                fp8_shift_exp_pair(ts_raw[3u * 32u + lane]), sm_r3[p_idx], a0, a1, has_k1), acc3);
                        }
                    }
                }
            }
        }

        acc0 = warp_sum_xor(acc0);
        if (r_len >= 2u) acc1 = warp_sum_xor(acc1);
        if (r_len >= 3u) acc2 = warp_sum_xor(acc2);
        if (r_len >= 4u) acc3 = warp_sum_xor(acc3);

        if (lane == 0u) {
            OutT* C_row = C + static_cast<unsigned long long>(m) * N + r_start;
            store_gemv_out(C_row + 0u, acc0);
            if (r_len >= 2u) store_gemv_out(C_row + 1u, acc1);
            if (r_len >= 3u) store_gemv_out(C_row + 2u, acc2);
            if (r_len >= 4u) store_gemv_out(C_row + 3u, acc3);
        }
    }
}

__device__ __forceinline__ void store_16_fp8_bytes(
    uint8_t* dst,
    bool aligned16,
    uint4 out_vec
) {
    if (aligned16) {
        *reinterpret_cast<uint4*>(dst) = out_vec;
        return;
    }
    dst[0] = static_cast<uint8_t>(out_vec.x & 0xFFu);
    dst[1] = static_cast<uint8_t>((out_vec.x >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((out_vec.x >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>(out_vec.x >> 24);
    dst[4] = static_cast<uint8_t>(out_vec.y & 0xFFu);
    dst[5] = static_cast<uint8_t>((out_vec.y >> 8) & 0xFFu);
    dst[6] = static_cast<uint8_t>((out_vec.y >> 16) & 0xFFu);
    dst[7] = static_cast<uint8_t>(out_vec.y >> 24);
    dst[8] = static_cast<uint8_t>(out_vec.z & 0xFFu);
    dst[9] = static_cast<uint8_t>((out_vec.z >> 8) & 0xFFu);
    dst[10] = static_cast<uint8_t>((out_vec.z >> 16) & 0xFFu);
    dst[11] = static_cast<uint8_t>(out_vec.z >> 24);
    dst[12] = static_cast<uint8_t>(out_vec.w & 0xFFu);
    dst[13] = static_cast<uint8_t>((out_vec.w >> 8) & 0xFFu);
    dst[14] = static_cast<uint8_t>((out_vec.w >> 16) & 0xFFu);
    dst[15] = static_cast<uint8_t>(out_vec.w >> 24);
}

}  // namespace tans_fp8_detail

// Lossless tANS-FP8 -> row-major FP8 E4M3 [N, K] decompression (bit-exact across all 65,536 pairs).
//   sm_bytes     : [N, ceil(K / 2)] uint8_t raw paired sign+mantissa bytes
//   exp_blob     : concatenated 32-lane tANS / raw fallback tiles + 8 zero tail-pad bytes
//   tile_offsets : [num_row_tiles * num_k_tiles + 1] u64 byte offsets into exp_blob
//   d_tans_table : [2048] uint32_t qtip.tans_table decode LUT
//   out_fp8      : [N, K] uint8_t output FP8 E4M3 matrix
//   N, K         : matrix dimensions (N >= 1, K >= 1; supports odd K and arbitrary tails)
// Grid: (ceil(num_row_tiles / 8), num_k_tiles, 1)   Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void tans_fp8_dequant_fp8(
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    uint8_t* __restrict__ out_fp8,
    unsigned int N,
    unsigned int K
) {
    if (N == 0u || K == 0u) {
        return;
    }

    const unsigned int num_row_tiles = (N + tans_fp8_detail::TANS_FP8_TILE_ROWS - 1u) >> 2;
    const unsigned int num_k_tiles = (K + tans_fp8_detail::TANS_FP8_TILE_K - 1u) >> 11;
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
    const unsigned int rt = blockIdx.x * tans_fp8_detail::DEQUANT_WARPS_PER_BLOCK + wid;
    if (rt >= num_row_tiles) {
        return;
    }

    const unsigned int r_start = rt * tans_fp8_detail::TANS_FP8_TILE_ROWS;
    const unsigned int r_len =
        (N - r_start < tans_fp8_detail::TANS_FP8_TILE_ROWS)
            ? (N - r_start)
            : tans_fp8_detail::TANS_FP8_TILE_ROWS;
    const unsigned int k_start = kt * tans_fp8_detail::TANS_FP8_TILE_K;
    const unsigned int k_len =
        (K - k_start < tans_fp8_detail::TANS_FP8_TILE_K)
            ? (K - k_start)
            : tans_fp8_detail::TANS_FP8_TILE_K;
    const unsigned int pairs_per_row = (K + 1u) >> 1;
    const unsigned int p_start = kt * tans_fp8_detail::TANS_FP8_TILE_PAIRS;
    const unsigned int p_len = (k_len + 1u) >> 1;
    const unsigned int full_iters = k_len >> 9;
    const unsigned int rem_pairs = p_len - full_iters * tans_fp8_detail::TANS_FP8_WARP_PAIRS;
    const unsigned int tail_steps = (rem_pairs + 31u) >> 5;

    const unsigned long long tile_idx = static_cast<unsigned long long>(rt) * num_k_tiles + kt;
    const uint8_t* g_tile = exp_blob + tile_offsets[tile_idx];
    const bool is_raw = (g_tile[1] & 0x80u) != 0u;

    const unsigned long long K_ull = static_cast<unsigned long long>(K);
    const unsigned long long pairs_ull = static_cast<unsigned long long>(pairs_per_row);
    const bool sm_aligned8 =
        ((pairs_per_row & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sm_bytes) & static_cast<uintptr_t>(7u)) == 0u);
    const bool out_aligned16 =
        ((K & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_fp8) & static_cast<uintptr_t>(15u)) == 0u);

    if (!is_raw) {
        qtip_tans::TansLaneReader reader =
            qtip_tans::tans_init_lane_reader(g_tile, static_cast<int>(lane));

        for (unsigned int iter = 0u; iter < full_iters; ++iter) {
            const unsigned int p_base =
                p_start + iter * tans_fp8_detail::TANS_FP8_WARP_PAIRS + lane * tans_fp8_detail::TANS_FP8_PAIR_VEC;
            const unsigned int k_base = p_base << 1;

            for (unsigned int r = 0u; r < r_len; ++r) {
                const unsigned long long row_idx = static_cast<unsigned long long>(r_start + r);
                const uint2 sm_vec = tans_fp8_detail::load_u2_streaming(
                    sm_bytes + row_idx * pairs_ull + p_base,
                    sm_aligned8
                );
                const uint32_t sx = sm_vec.x;
                const uint32_t sy = sm_vec.y;

                const uint16_t p0 = tans_fp8_detail::fp8_pair_join_u16(
                    qtip_tans::tans_decode_sym(reader, s_tans), sx & 0xFFu);
                const uint16_t p1 = tans_fp8_detail::fp8_pair_join_u16(
                    qtip_tans::tans_decode_sym(reader, s_tans), (sx >> 8) & 0xFFu);
                const uint16_t p2 = tans_fp8_detail::fp8_pair_join_u16(
                    qtip_tans::tans_decode_sym(reader, s_tans), (sx >> 16) & 0xFFu);
                const uint16_t p3 = tans_fp8_detail::fp8_pair_join_u16(
                    qtip_tans::tans_decode_sym(reader, s_tans), sx >> 24);
                const uint16_t p4 = tans_fp8_detail::fp8_pair_join_u16(
                    qtip_tans::tans_decode_sym(reader, s_tans), sy & 0xFFu);
                const uint16_t p5 = tans_fp8_detail::fp8_pair_join_u16(
                    qtip_tans::tans_decode_sym(reader, s_tans), (sy >> 8) & 0xFFu);
                const uint16_t p6 = tans_fp8_detail::fp8_pair_join_u16(
                    qtip_tans::tans_decode_sym(reader, s_tans), (sy >> 16) & 0xFFu);
                const uint16_t p7 = tans_fp8_detail::fp8_pair_join_u16(
                    qtip_tans::tans_decode_sym(reader, s_tans), sy >> 24);

                uint4 out_vec;
                out_vec.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
                out_vec.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
                out_vec.z = static_cast<uint32_t>(p4) | (static_cast<uint32_t>(p5) << 16);
                out_vec.w = static_cast<uint32_t>(p6) | (static_cast<uint32_t>(p7) << 16);
                tans_fp8_detail::store_16_fp8_bytes(
                    out_fp8 + row_idx * K_ull + k_base,
                    out_aligned16,
                    out_vec
                );
            }
        }

        const unsigned int tail_p_start = p_start + full_iters * tans_fp8_detail::TANS_FP8_WARP_PAIRS;
        for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
            const unsigned int p_idx = tail_p_start + ts * 32u + lane;
            for (unsigned int r = 0u; r < r_len; ++r) {
                const uint8_t exp_pair = qtip_tans::tans_decode_sym(reader, s_tans);
                if (p_idx < pairs_per_row) {
                    const unsigned long long row_idx = static_cast<unsigned long long>(r_start + r);
                    const uint8_t sm_pair = sm_bytes[row_idx * pairs_ull + p_idx];
                    const uint16_t packed = tans_fp8_detail::fp8_pair_join_u16(exp_pair, sm_pair);
                    const unsigned int k0 = p_idx << 1;
                    const unsigned long long out_off = row_idx * K_ull + k0;
                    out_fp8[out_off] = static_cast<uint8_t>(packed & 0xFFu);
                    if (k0 + 1u < K) {
                        out_fp8[out_off + 1ull] = static_cast<uint8_t>(packed >> 8);
                    }
                }
            }
        }
    } else {
        const uint8_t* raw_exp = g_tile + tans_fp8_detail::TANS_FP8_RAW_HEADER_BYTES;
        const bool raw_aligned8 =
            (reinterpret_cast<uintptr_t>(raw_exp) & static_cast<uintptr_t>(7u)) == 0u;

        for (unsigned int iter = 0u; iter < full_iters; ++iter) {
            const unsigned int p_base =
                p_start + iter * tans_fp8_detail::TANS_FP8_WARP_PAIRS + lane * tans_fp8_detail::TANS_FP8_PAIR_VEC;
            const unsigned int k_base = p_base << 1;
            const uint8_t* iter_raw =
                raw_exp + static_cast<unsigned long long>(iter) * r_len * 256u;

            for (unsigned int r = 0u; r < r_len; ++r) {
                const unsigned long long row_idx = static_cast<unsigned long long>(r_start + r);
                const uint2 exp_vec = tans_fp8_detail::load_u2_streaming(
                    iter_raw + static_cast<unsigned long long>(r) * 256u + lane * 8u,
                    raw_aligned8
                );
                const uint2 sm_vec = tans_fp8_detail::load_u2_streaming(
                    sm_bytes + row_idx * pairs_ull + p_base,
                    sm_aligned8
                );
                const uint32_t ex = exp_vec.x;
                const uint32_t ey = exp_vec.y;
                const uint32_t sx = sm_vec.x;
                const uint32_t sy = sm_vec.y;

                const uint16_t p0 = tans_fp8_detail::fp8_pair_join_u16(ex & 0xFFu, sx & 0xFFu);
                const uint16_t p1 = tans_fp8_detail::fp8_pair_join_u16((ex >> 8) & 0xFFu, (sx >> 8) & 0xFFu);
                const uint16_t p2 = tans_fp8_detail::fp8_pair_join_u16((ex >> 16) & 0xFFu, (sx >> 16) & 0xFFu);
                const uint16_t p3 = tans_fp8_detail::fp8_pair_join_u16(ex >> 24, sx >> 24);
                const uint16_t p4 = tans_fp8_detail::fp8_pair_join_u16(ey & 0xFFu, sy & 0xFFu);
                const uint16_t p5 = tans_fp8_detail::fp8_pair_join_u16((ey >> 8) & 0xFFu, (sy >> 8) & 0xFFu);
                const uint16_t p6 = tans_fp8_detail::fp8_pair_join_u16((ey >> 16) & 0xFFu, (sy >> 16) & 0xFFu);
                const uint16_t p7 = tans_fp8_detail::fp8_pair_join_u16(ey >> 24, sy >> 24);

                uint4 out_vec;
                out_vec.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
                out_vec.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
                out_vec.z = static_cast<uint32_t>(p4) | (static_cast<uint32_t>(p5) << 16);
                out_vec.w = static_cast<uint32_t>(p6) | (static_cast<uint32_t>(p7) << 16);
                tans_fp8_detail::store_16_fp8_bytes(
                    out_fp8 + row_idx * K_ull + k_base,
                    out_aligned16,
                    out_vec
                );
            }
        }

        const uint8_t* tail_raw =
            raw_exp + static_cast<unsigned long long>(full_iters) * r_len * 256u;
        const unsigned int tail_p_start = p_start + full_iters * tans_fp8_detail::TANS_FP8_WARP_PAIRS;
        for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
            const unsigned int p_idx = tail_p_start + ts * 32u + lane;
            if (p_idx < pairs_per_row) {
                const uint8_t* ts_raw =
                    tail_raw + static_cast<unsigned long long>(ts) * r_len * 32u;
                const unsigned int k0 = p_idx << 1;
                for (unsigned int r = 0u; r < r_len; ++r) {
                    const unsigned long long row_idx = static_cast<unsigned long long>(r_start + r);
                    const uint8_t exp_pair = ts_raw[static_cast<unsigned long long>(r) * 32u + lane];
                    const uint8_t sm_pair = sm_bytes[row_idx * pairs_ull + p_idx];
                    const uint16_t packed = tans_fp8_detail::fp8_pair_join_u16(exp_pair, sm_pair);
                    const unsigned long long out_off = row_idx * K_ull + k0;
                    out_fp8[out_off] = static_cast<uint8_t>(packed & 0xFFu);
                    if (k0 + 1u < K) {
                        out_fp8[out_off + 1ull] = static_cast<uint8_t>(packed >> 8);
                    }
                }
            }
        }
    }
}

// Lossless Fused tANS-FP8 GEMV (BF16 output, FP32 accumulation):
//   C[m, n] = sum_k A[m, k] * E4M3(B[n, k]) * scale(n, k)
//   A            : [M, K] __nv_bfloat16 input activations
//   sm_bytes     : [N, ceil(K / 2)] uint8_t raw paired sign+mantissa bytes
//   exp_blob     : concatenated 32-lane tANS / raw fallback tiles + 8 zero tail-pad bytes
//   tile_offsets : [num_row_tiles * num_k_tiles + 1] u64 byte offsets into exp_blob
//   d_tans_table : [2048] uint32_t qtip.tans_table decode LUT
//   block_scales : optional [ceil(N / 128), scale_stride] __nv_bfloat16 128x128 scales (or nullptr)
//   C            : [M, N] __nv_bfloat16 output matrix
//   M, N, K      : matrix dimensions (N >= 1, K >= 1)
//   scale_stride : row stride of block_scales in elements (0 defaults to ceil(K / 128))
// Grid: (ceil(num_row_tiles / 2), M, 1)   Block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64, 6) void tans_fp8_gemv_bf16(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    const __nv_bfloat16* __restrict__ block_scales,
    __nv_bfloat16* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int scale_stride
) {
    tans_fp8_detail::tans_fp8_gemv_impl<__nv_bfloat16>(
        A, sm_bytes, exp_blob, tile_offsets, d_tans_table, block_scales, C, M, N, K, scale_stride
    );
}

// Lossless Fused tANS-FP8 GEMV (FP32 output, FP32 accumulation):
//   C[m, n] = sum_k A[m, k] * E4M3(B[n, k]) * scale(n, k)
//   C            : [M, N] float output matrix (no BF16 downcast; exact logits / LM-head / parity)
// Grid: (ceil(num_row_tiles / 2), M, 1)   Block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64, 6) void tans_fp8_gemv_fp32out(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    const __nv_bfloat16* __restrict__ block_scales,
    float* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int scale_stride
) {
    tans_fp8_detail::tans_fp8_gemv_impl<float>(
        A, sm_bytes, exp_blob, tile_offsets, d_tans_table, block_scales, C, M, N, K, scale_stride
    );
}
