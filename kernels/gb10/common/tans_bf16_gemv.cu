// SPDX-License-Identifier: AGPL-3.0-only
//
// Lossless Unquantized GPU tANS-BF16 ("DFloat11-tANS") Dequantization & Fused GEMV Kernels
// for NVIDIA GB10 (sm_121a, CUDA 13.0).
//
// Bit-exact wire layout matching `atlas-quant::tans_bf16`:
//   - BF16 split per weight `w` (`uint16_t`):
//       exp = (w >> 7) & 0xFF                        (8-bit exponent, tANS-compressed)
//       sm  = ((w >> 8) & 0x80) | (w & 0x7F)         (sign bit + 7-bit mantissa, raw byte)
//   - Bit-exact recombination (bijection over all 65,536 BF16 bit patterns):
//       bf16_join_exp_sm(exp, sm) = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
//   - Tile geometry:
//       TANS_BF16_TILE_ROWS = 4
//       TANS_BF16_TILE_K    = 2048
//       TANS_BF16_VEC       = 8    (uint2 = 8 sm_bytes/lane, uint4 = 8 BF16 A/lane)
//       TANS_BF16_WARP_STEP = 256  (32 lanes * 8 elems)
//   - Per-tile 32-lane tANS symbol order for tile (rt, kt) at tile_idx = rt * num_k_tiles + kt:
//       r_start = rt * 4,    r_len = min(4, N - r_start)
//       k_start = kt * 2048, k_len = min(2048, K - k_start)   (K % 32 == 0)
//       full_iters = k_len / 256, tail_steps = (k_len % 256) / 32
//       1) iter in 0..full_iters:
//            k_base = k_start + iter * 256 + lane * 8
//            for r in 0..r_len: 8 consecutive exponents [k_base .. k_base + 7]
//       2) ts in 0..tail_steps:
//            k_idx = k_start + full_iters * 256 + ts * 32 + lane
//            for r in 0..r_len: 1 exponent at k_idx
//
// Performance architecture (GB10 sm_121a):
//   - `tans_bf16_dequant_bf16`:
//       Grid: (ceil(num_row_tiles / 8), num_k_tiles, 1), Block: (256, 1, 1)
//       8 warps/block (32 rows/block), 8 KiB SMEM `s_tans[2048]`, 100% integer bit-exact stores.
//   - `tans_bf16_gemv_bf16` & `tans_bf16_gemv_fp32out`:
//       Grid: (ceil(num_row_tiles / 2), M, 1), Block: (64, 1, 1)
//       2 warps/block (2 row-tiles = 8 output rows/block), 15,872 B (<= 16 KiB) static SMEM:
//         * 8,192 B `s_tans[2048]` LUT loaded once per block
//         * 7,680 B (`2 * 3,840 B`) coalesced per-warp `exp_blob` SMEM staging buffer
//           (fits 6 blocks/SM = 12 warps/SM on sm_121a, eliminates L1 thrashing from
//           uncoalesced per-lane tANS refills, seamlessly falls back to global memory
//           for adversarial/incompressible tiles > 3,828 B)
//         * `__ldcs` streaming loads for `sm_bytes` and `exp_blob` keep `A` and `d_tans_table`
//           hot in L1/L2 cache; zero register spills, zero local stack, 64-bit indexing throughout.

#include <cuda_bf16.h>
#include <stdint.h>

#include "tans_warp_decode.cuh"

namespace tans_bf16_detail {

static constexpr uint32_t TANS_BF16_TILE_ROWS = 4u;
static constexpr uint32_t TANS_BF16_TILE_K = 2048u;
static constexpr uint32_t TANS_BF16_VEC = 8u;
static constexpr uint32_t TANS_BF16_WARP_STEP = 256u;

static constexpr uint32_t DEQUANT_WARPS_PER_BLOCK = 8u;
static constexpr uint32_t GEMV_WARPS_PER_BLOCK = 2u;
// 8,192 B (s_tans) + 2 * 960 * 4 B (s_tiles) = 15,872 B (<= 16 KiB).
// On GB10 (sm_121a, 102,400 B SMEM/SM, 1,024 B reserved/CTA): 6 CTAs/SM = 12 warps/SM.
static constexpr uint32_t GEMV_STAGE_WORDS = 960u;

__device__ __forceinline__ uint16_t bf16_join_exp_sm(uint8_t exp, uint8_t sm) {
    return static_cast<uint16_t>(
        ((static_cast<uint32_t>(sm) & 0x80u) << 8) |
        (static_cast<uint32_t>(exp) << 7) |
        (static_cast<uint32_t>(sm) & 0x7Fu)
    );
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void tans_load_table_64t(
    const uint32_t* __restrict__ d_tans_table,
    uint32_t* __restrict__ s_tans,
    unsigned int tid
) {
    #pragma unroll
    for (unsigned int i = 0u; i < 32u; ++i) {
        s_tans[tid + i * 64u] = d_tans_table[tid + i * 64u];
    }
}

__device__ __forceinline__ float decode8_dot(
    qtip_tans::TansLaneReader& reader,
    const uint32_t* __restrict__ s_tans,
    uint2 sm_vec,
    float a0,
    float a1,
    float a2,
    float a3,
    float a4,
    float a5,
    float a6,
    float a7,
    float acc
) {
    const uint32_t sx = sm_vec.x;
    const uint32_t sy = sm_vec.y;
    const uint8_t e0 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a0, bf16_u16_to_f32(bf16_join_exp_sm(e0, static_cast<uint8_t>(sx & 0xFFu))), acc);
    const uint8_t e1 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a1, bf16_u16_to_f32(bf16_join_exp_sm(e1, static_cast<uint8_t>((sx >> 8) & 0xFFu))), acc);
    const uint8_t e2 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a2, bf16_u16_to_f32(bf16_join_exp_sm(e2, static_cast<uint8_t>((sx >> 16) & 0xFFu))), acc);
    const uint8_t e3 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a3, bf16_u16_to_f32(bf16_join_exp_sm(e3, static_cast<uint8_t>(sx >> 24))), acc);

    const uint8_t e4 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a4, bf16_u16_to_f32(bf16_join_exp_sm(e4, static_cast<uint8_t>(sy & 0xFFu))), acc);
    const uint8_t e5 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a5, bf16_u16_to_f32(bf16_join_exp_sm(e5, static_cast<uint8_t>((sy >> 8) & 0xFFu))), acc);
    const uint8_t e6 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a6, bf16_u16_to_f32(bf16_join_exp_sm(e6, static_cast<uint8_t>((sy >> 16) & 0xFFu))), acc);
    const uint8_t e7 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a7, bf16_u16_to_f32(bf16_join_exp_sm(e7, static_cast<uint8_t>(sy >> 24))), acc);
    return acc;
}

__device__ __forceinline__ const uint8_t* stage_tile_to_smem_or_global(
    const uint8_t* __restrict__ exp_blob,
    unsigned long long off0,
    unsigned long long off1,
    uint32_t* __restrict__ my_s32,
    unsigned int lane
) {
    const uint8_t* g_tile = exp_blob + off0;
    const uintptr_t g_addr = reinterpret_cast<uintptr_t>(g_tile);
    // Aligning down by up to 3 bytes stays strictly >= exp_blob whenever off0 >= 4 or g_addr % 4 == 0.
    // Upper bound `((g_addr + tile_sz) & ~3) + 8` stays strictly <= exp_blob + off1 + 8 (within the
    // mandatory 8-byte zero tail pad) and covers every 32-bit word `tans_decode_sym` can read.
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
__device__ __forceinline__ void tans_bf16_gemv_impl(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    OutT* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int m = blockIdx.y;
    if (m >= M || N == 0u || K == 0u || (K & 31u) != 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    alignas(16) __shared__ uint32_t s_tans[qtip_tans::TANS_TABLE_LEN];
    alignas(16) __shared__ uint32_t s_tiles[GEMV_WARPS_PER_BLOCK][GEMV_STAGE_WORDS];

    tans_load_table_64t(d_tans_table, s_tans, tid);
    __syncthreads();

    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int num_row_tiles = (N + TANS_BF16_TILE_ROWS - 1u) >> 2;
    const unsigned int num_k_tiles = (K + TANS_BF16_TILE_K - 1u) >> 11;
    const unsigned int rt = blockIdx.x * GEMV_WARPS_PER_BLOCK + wid;
    if (rt >= num_row_tiles) {
        return;
    }

    const unsigned int r_start = rt * TANS_BF16_TILE_ROWS;
    const unsigned int r_len = (N - r_start < TANS_BF16_TILE_ROWS) ? (N - r_start) : TANS_BF16_TILE_ROWS;
    const __nv_bfloat16* A_row = A + static_cast<unsigned long long>(m) * K;
    const unsigned long long rt_tile_base = static_cast<unsigned long long>(rt) * num_k_tiles;
    const unsigned long long K_ull = static_cast<unsigned long long>(K);
    uint32_t* my_s32 = s_tiles[wid];

    if (r_len == 4u) {
        const uint8_t* sm_r0 = sm_bytes + static_cast<unsigned long long>(r_start) * K_ull;
        const uint8_t* sm_r1 = sm_r0 + K_ull;
        const uint8_t* sm_r2 = sm_r1 + K_ull;
        const uint8_t* sm_r3 = sm_r2 + K_ull;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (unsigned int kt = 0u; kt < num_k_tiles; ++kt) {
            const unsigned int k_start = kt * TANS_BF16_TILE_K;
            const unsigned int k_len = (K - k_start < TANS_BF16_TILE_K) ? (K - k_start) : TANS_BF16_TILE_K;
            const unsigned int full_iters = k_len >> 8;
            const unsigned int tail_steps = (k_len & 255u) >> 5;

            const unsigned long long off0 = tile_offsets[rt_tile_base + kt];
            const unsigned long long off1 = tile_offsets[rt_tile_base + kt + 1u];
            const uint8_t* tile_src = stage_tile_to_smem_or_global(exp_blob, off0, off1, my_s32, lane);
            qtip_tans::TansLaneReader reader =
                qtip_tans::tans_init_lane_reader(tile_src, static_cast<int>(lane));

            for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                const unsigned int k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                const uint4 a_vec = __ldg(reinterpret_cast<const uint4*>(A_row + k_base));
                const float a0 = __uint_as_float(a_vec.x << 16);
                const float a1 = __uint_as_float(a_vec.x & 0xFFFF0000u);
                const float a2 = __uint_as_float(a_vec.y << 16);
                const float a3 = __uint_as_float(a_vec.y & 0xFFFF0000u);
                const float a4 = __uint_as_float(a_vec.z << 16);
                const float a5 = __uint_as_float(a_vec.z & 0xFFFF0000u);
                const float a6 = __uint_as_float(a_vec.w << 16);
                const float a7 = __uint_as_float(a_vec.w & 0xFFFF0000u);

                const uint2 sm0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + k_base));
                const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_base));
                const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + k_base));
                const uint2 sm3 = __ldcs(reinterpret_cast<const uint2*>(sm_r3 + k_base));

                acc0 = decode8_dot(reader, s_tans, sm0, a0, a1, a2, a3, a4, a5, a6, a7, acc0);
                acc1 = decode8_dot(reader, s_tans, sm1, a0, a1, a2, a3, a4, a5, a6, a7, acc1);
                acc2 = decode8_dot(reader, s_tans, sm2, a0, a1, a2, a3, a4, a5, a6, a7, acc2);
                acc3 = decode8_dot(reader, s_tans, sm3, a0, a1, a2, a3, a4, a5, a6, a7, acc3);
            }

            for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                const float af = __bfloat162float(A_row[k_idx]);
                const uint8_t e0 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc0 = fmaf(af, bf16_u16_to_f32(bf16_join_exp_sm(e0, sm_r0[k_idx])), acc0);
                const uint8_t e1 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc1 = fmaf(af, bf16_u16_to_f32(bf16_join_exp_sm(e1, sm_r1[k_idx])), acc1);
                const uint8_t e2 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc2 = fmaf(af, bf16_u16_to_f32(bf16_join_exp_sm(e2, sm_r2[k_idx])), acc2);
                const uint8_t e3 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc3 = fmaf(af, bf16_u16_to_f32(bf16_join_exp_sm(e3, sm_r3[k_idx])), acc3);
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
        // Tail row-tile (1 <= r_len <= 3) when N is not a multiple of 4.
        // Scalar accumulators guarantee zero local stack and zero register spills.
        const uint8_t* sm_r0 = sm_bytes + static_cast<unsigned long long>(r_start) * K_ull;
        const uint8_t* sm_r1 = (r_len >= 2u) ? (sm_r0 + K_ull) : nullptr;
        const uint8_t* sm_r2 = (r_len >= 3u) ? (sm_r1 + K_ull) : nullptr;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;

        for (unsigned int kt = 0u; kt < num_k_tiles; ++kt) {
            const unsigned int k_start = kt * TANS_BF16_TILE_K;
            const unsigned int k_len = (K - k_start < TANS_BF16_TILE_K) ? (K - k_start) : TANS_BF16_TILE_K;
            const unsigned int full_iters = k_len >> 8;
            const unsigned int tail_steps = (k_len & 255u) >> 5;

            const unsigned long long off0 = tile_offsets[rt_tile_base + kt];
            const unsigned long long off1 = tile_offsets[rt_tile_base + kt + 1u];
            const uint8_t* tile_src = stage_tile_to_smem_or_global(exp_blob, off0, off1, my_s32, lane);
            qtip_tans::TansLaneReader reader =
                qtip_tans::tans_init_lane_reader(tile_src, static_cast<int>(lane));

            for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                const unsigned int k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                const uint4 a_vec = __ldg(reinterpret_cast<const uint4*>(A_row + k_base));
                const float a0 = __uint_as_float(a_vec.x << 16);
                const float a1 = __uint_as_float(a_vec.x & 0xFFFF0000u);
                const float a2 = __uint_as_float(a_vec.y << 16);
                const float a3 = __uint_as_float(a_vec.y & 0xFFFF0000u);
                const float a4 = __uint_as_float(a_vec.z << 16);
                const float a5 = __uint_as_float(a_vec.z & 0xFFFF0000u);
                const float a6 = __uint_as_float(a_vec.w << 16);
                const float a7 = __uint_as_float(a_vec.w & 0xFFFF0000u);

                const uint2 sm0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + k_base));
                acc0 = decode8_dot(reader, s_tans, sm0, a0, a1, a2, a3, a4, a5, a6, a7, acc0);
                if (r_len >= 2u) {
                    const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_base));
                    acc1 = decode8_dot(reader, s_tans, sm1, a0, a1, a2, a3, a4, a5, a6, a7, acc1);
                }
                if (r_len >= 3u) {
                    const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + k_base));
                    acc2 = decode8_dot(reader, s_tans, sm2, a0, a1, a2, a3, a4, a5, a6, a7, acc2);
                }
            }

            for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                const float af = __bfloat162float(A_row[k_idx]);
                const uint8_t e0 = qtip_tans::tans_decode_sym(reader, s_tans);
                acc0 = fmaf(af, bf16_u16_to_f32(bf16_join_exp_sm(e0, sm_r0[k_idx])), acc0);
                if (r_len >= 2u) {
                    const uint8_t e1 = qtip_tans::tans_decode_sym(reader, s_tans);
                    acc1 = fmaf(af, bf16_u16_to_f32(bf16_join_exp_sm(e1, sm_r1[k_idx])), acc1);
                }
                if (r_len >= 3u) {
                    const uint8_t e2 = qtip_tans::tans_decode_sym(reader, s_tans);
                    acc2 = fmaf(af, bf16_u16_to_f32(bf16_join_exp_sm(e2, sm_r2[k_idx])), acc2);
                }
            }
        }

        acc0 = warp_sum_xor(acc0);
        if (r_len >= 2u) acc1 = warp_sum_xor(acc1);
        if (r_len >= 3u) acc2 = warp_sum_xor(acc2);

        if (lane == 0u) {
            OutT* C_row = C + static_cast<unsigned long long>(m) * N + r_start;
            store_gemv_out(C_row + 0u, acc0);
            if (r_len >= 2u) store_gemv_out(C_row + 1u, acc1);
            if (r_len >= 3u) store_gemv_out(C_row + 2u, acc2);
        }
    }
}

}  // namespace tans_bf16_detail

// Lossless tANS-BF16 -> row-major BF16 [N, K] dequantization (bit-exact across all 65,536 BF16 patterns).
//   sm_bytes     : [N, K] uint8_t raw sign+mantissa bytes
//   exp_blob     : concatenated 32-lane tANS tiles + 8 zero tail-pad bytes
//   tile_offsets : [num_row_tiles * num_k_tiles + 1] u64 byte offsets into exp_blob
//   d_tans_table : [2048] uint32_t qtip.tans_table decode LUT
//   out_bf16     : [N, K] __nv_bfloat16 output matrix
//   N, K         : matrix dimensions (K > 0, K % 32 == 0)
// Grid: (ceil(num_row_tiles / 8), num_k_tiles, 1)   Block: (256, 1, 1)
extern "C" __global__ void tans_bf16_dequant_bf16(
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    __nv_bfloat16* __restrict__ out_bf16,
    unsigned int N,
    unsigned int K
) {
    if (N == 0u || K == 0u || (K & 31u) != 0u) {
        return;
    }

    const unsigned int num_row_tiles = (N + tans_bf16_detail::TANS_BF16_TILE_ROWS - 1u) >> 2;
    const unsigned int num_k_tiles = (K + tans_bf16_detail::TANS_BF16_TILE_K - 1u) >> 11;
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
    const unsigned int rt = blockIdx.x * tans_bf16_detail::DEQUANT_WARPS_PER_BLOCK + wid;
    if (rt >= num_row_tiles) {
        return;
    }

    const unsigned int r_start = rt * tans_bf16_detail::TANS_BF16_TILE_ROWS;
    const unsigned int r_len =
        (N - r_start < tans_bf16_detail::TANS_BF16_TILE_ROWS)
            ? (N - r_start)
            : tans_bf16_detail::TANS_BF16_TILE_ROWS;
    const unsigned int k_start = kt * tans_bf16_detail::TANS_BF16_TILE_K;
    const unsigned int k_len =
        (K - k_start < tans_bf16_detail::TANS_BF16_TILE_K)
            ? (K - k_start)
            : tans_bf16_detail::TANS_BF16_TILE_K;
    const unsigned int full_iters = k_len >> 8;
    const unsigned int tail_steps = (k_len & 255u) >> 5;

    const unsigned long long tile_idx = static_cast<unsigned long long>(rt) * num_k_tiles + kt;
    qtip_tans::TansLaneReader reader =
        qtip_tans::tans_init_lane_reader(exp_blob + tile_offsets[tile_idx], static_cast<int>(lane));

    const unsigned long long K_ull = static_cast<unsigned long long>(K);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_bf16);

    for (unsigned int iter = 0u; iter < full_iters; ++iter) {
        const unsigned int k_base =
            k_start + iter * tans_bf16_detail::TANS_BF16_WARP_STEP + lane * tans_bf16_detail::TANS_BF16_VEC;
        for (unsigned int r = 0u; r < r_len; ++r) {
            const unsigned long long elem_off = static_cast<unsigned long long>(r_start + r) * K_ull + k_base;
            const uint2 sm_vec = __ldcs(reinterpret_cast<const uint2*>(sm_bytes + elem_off));
            const uint32_t sx = sm_vec.x;
            const uint32_t sy = sm_vec.y;

            const uint16_t w0 = tans_bf16_detail::bf16_join_exp_sm(
                qtip_tans::tans_decode_sym(reader, s_tans), static_cast<uint8_t>(sx & 0xFFu));
            const uint16_t w1 = tans_bf16_detail::bf16_join_exp_sm(
                qtip_tans::tans_decode_sym(reader, s_tans), static_cast<uint8_t>((sx >> 8) & 0xFFu));
            const uint16_t w2 = tans_bf16_detail::bf16_join_exp_sm(
                qtip_tans::tans_decode_sym(reader, s_tans), static_cast<uint8_t>((sx >> 16) & 0xFFu));
            const uint16_t w3 = tans_bf16_detail::bf16_join_exp_sm(
                qtip_tans::tans_decode_sym(reader, s_tans), static_cast<uint8_t>(sx >> 24));
            const uint16_t w4 = tans_bf16_detail::bf16_join_exp_sm(
                qtip_tans::tans_decode_sym(reader, s_tans), static_cast<uint8_t>(sy & 0xFFu));
            const uint16_t w5 = tans_bf16_detail::bf16_join_exp_sm(
                qtip_tans::tans_decode_sym(reader, s_tans), static_cast<uint8_t>((sy >> 8) & 0xFFu));
            const uint16_t w6 = tans_bf16_detail::bf16_join_exp_sm(
                qtip_tans::tans_decode_sym(reader, s_tans), static_cast<uint8_t>((sy >> 16) & 0xFFu));
            const uint16_t w7 = tans_bf16_detail::bf16_join_exp_sm(
                qtip_tans::tans_decode_sym(reader, s_tans), static_cast<uint8_t>(sy >> 24));

            uint4 out_vec;
            out_vec.x = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
            out_vec.y = static_cast<uint32_t>(w2) | (static_cast<uint32_t>(w3) << 16);
            out_vec.z = static_cast<uint32_t>(w4) | (static_cast<uint32_t>(w5) << 16);
            out_vec.w = static_cast<uint32_t>(w6) | (static_cast<uint32_t>(w7) << 16);
            *reinterpret_cast<uint4*>(out_bf16 + elem_off) = out_vec;
        }
    }

    for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
        const unsigned int k_idx = k_start + full_iters * tans_bf16_detail::TANS_BF16_WARP_STEP + ts * 32u + lane;
        for (unsigned int r = 0u; r < r_len; ++r) {
            const unsigned long long elem_off = static_cast<unsigned long long>(r_start + r) * K_ull + k_idx;
            const uint8_t sm = sm_bytes[elem_off];
            const uint8_t exp = qtip_tans::tans_decode_sym(reader, s_tans);
            out_u16[elem_off] = tans_bf16_detail::bf16_join_exp_sm(exp, sm);
        }
    }
}

// Lossless Fused tANS-BF16 GEMV (BF16 output, FP32 accumulation): C[m, n] = dot(A[m, :], B[n, :]).
//   A            : [M, K] __nv_bfloat16 input activations
//   sm_bytes     : [N, K] uint8_t raw sign+mantissa bytes
//   exp_blob     : concatenated 32-lane tANS tiles + 8 zero tail-pad bytes
//   tile_offsets : [num_row_tiles * num_k_tiles + 1] u64 byte offsets into exp_blob
//   d_tans_table : [2048] uint32_t qtip.tans_table decode LUT
//   C            : [M, N] __nv_bfloat16 output matrix
//   M, N, K      : matrix dimensions (K > 0, K % 32 == 0)
// Grid: (ceil(num_row_tiles / 2), M, 1)   Block: (64, 1, 1)
extern "C" __global__ void tans_bf16_gemv_bf16(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    __nv_bfloat16* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    tans_bf16_detail::tans_bf16_gemv_impl<__nv_bfloat16>(
        A, sm_bytes, exp_blob, tile_offsets, d_tans_table, C, M, N, K
    );
}

// Lossless Fused tANS-BF16 GEMV (FP32 output, FP32 accumulation): C[m, n] = dot(A[m, :], B[n, :]).
//   A            : [M, K] __nv_bfloat16 input activations
//   sm_bytes     : [N, K] uint8_t raw sign+mantissa bytes
//   exp_blob     : concatenated 32-lane tANS tiles + 8 zero tail-pad bytes
//   tile_offsets : [num_row_tiles * num_k_tiles + 1] u64 byte offsets into exp_blob
//   d_tans_table : [2048] uint32_t qtip.tans_table decode LUT
//   C            : [M, N] float output matrix (no BF16 downcast; e.g. LM head logits)
//   M, N, K      : matrix dimensions (K > 0, K % 32 == 0)
// Grid: (ceil(num_row_tiles / 2), M, 1)   Block: (64, 1, 1)
extern "C" __global__ void tans_bf16_gemv_fp32out(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    float* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    tans_bf16_detail::tans_bf16_gemv_impl<float>(
        A, sm_bytes, exp_blob, tile_offsets, d_tans_table, C, M, N, K
    );
}
