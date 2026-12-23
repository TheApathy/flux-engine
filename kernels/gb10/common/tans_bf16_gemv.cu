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
//           (fits 6 blocks/SM = 12 warps/SM on sm_121a; dedicated 32-bit SMEM-indexed
//           `TansSmemReader` emits pure `LDS` + `IADD3` with zero generic `LD.E`/`IADD.64`
//           on staged tiles, seamlessly falling back to global memory for > 3,828 B tiles)
//         * `__ldcs` streaming loads for `sm_bytes` and `exp_blob` keep `A` and `d_tans_table`
//           hot in L1/L2 cache; zero register spills, zero local stack, 64-bit indexing throughout.
//   - `tans_bf16_gemv_bf16_mtile4`:
//       Grid: (ceil(num_row_tiles / 2), ceil(M / 4), 1), Block: (64, 1, 1)
//       Weight-reusing M_TILE=4 batched GEMV: decodes each tANS exponent + sm_byte ONCE
//       and accumulates up to 4 tokens in registers with bit-exact M=1 FP32 accumulation order.
//   - `tans_bf16_gemv_dual_bf16`:
//       Grid: (ceil(num_row_tiles / 2), ceil(M / 4), 2), Block: (64, 1, 1)
//       Fused dual gate+up projection (`blockIdx.z = 0/1`) with M_TILE=4 weight reuse.
//   - `tans_bf16_gemv_silu_input_bf16`:
//       Grid: (ceil(num_row_tiles / 2), ceil(M / 4), 1), Block: (64, 1, 1)
//       Fused `silu(gate_out) * up_out` + down_proj GEMV with M_TILE=4 weight reuse.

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

// Direct FP32 bit assembly from (exp: u8, sm: u8); bit-identical to
// `bf16_u16_to_f32(bf16_join_exp_sm(exp, sm))` across all 65,536 (exp, sm) pairs
// while avoiding the extra `<< 16` shift per weight in hot GEMV loops.
__device__ __forceinline__ float bf16_exp_sm_to_f32(uint8_t exp, uint8_t sm) {
    const uint32_t bits =
        ((static_cast<uint32_t>(sm) & 0x80u) << 24) |
        (static_cast<uint32_t>(exp) << 23) |
        ((static_cast<uint32_t>(sm) & 0x7Fu) << 16);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
    // Match `kernels/gb10/common/moe_silu_mul.cu` bit-for-bit (including its BF16 round-trip)
    // so `tans_bf16_gemv_silu_input_bf16` is 0-ULP identical to `moe_silu_mul` + unfused `tans_bf16_gemv_bf16`.
    const float sigmoid_g = 1.0f / (1.0f + __expf(-g));
    const float result = g * sigmoid_g * u;
    return __bfloat162float(__float2bfloat16(result));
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

// 32-bit SMEM-indexed tANS lane reader: indexes directly into `__shared__` word array
// so nvcc/ptxas emits pure 32-bit `LDS` + `IADD3` (zero generic 64-bit `LD.E` or `IADD.64`).
struct TansSmemReader {
    uint32_t word_idx;
    uint32_t cur_w;
    uint32_t next_w;
    uint32_t bit_off;
    uint32_t state;
};

__device__ __forceinline__ uint32_t smem_read_u16(
    const uint32_t* __restrict__ s32,
    uint32_t byte_off
) {
    const uint32_t widx = byte_off >> 2;
    const uint32_t boff = (byte_off & 3u) << 3;
    const uint32_t w0 = s32[widx];
    if (boff <= 16u) {
        return (w0 >> boff) & 0xFFFFu;
    }
    const uint32_t w1 = s32[widx + 1u];
    return __funnelshift_r(w0, w1, boff) & 0xFFFFu;
}

__device__ __forceinline__ TansSmemReader tans_init_smem_reader(
    const uint32_t* __restrict__ s32,
    uint32_t base_byte_off,
    unsigned int lane
) {
    const uint32_t init_st = smem_read_u16(s32, base_byte_off + (lane << 1)) & 0x7FFu;
    const uint32_t lane_off = smem_read_u16(s32, base_byte_off + 64u + (lane << 1));
    const uint32_t raw_off = base_byte_off + qtip_tans::TANS_HEADER_BYTES + lane_off;
    const uint32_t widx = raw_off >> 2;
    const uint32_t bit_off = (raw_off & 3u) << 3;

    TansSmemReader r;
    r.cur_w = s32[widx];
    r.next_w = s32[widx + 1u];
    r.word_idx = widx + 2u;
    r.bit_off = bit_off;
    r.state = init_st;
    return r;
}

__device__ __forceinline__ uint8_t tans_smem_decode_sym(
    TansSmemReader& r,
    const uint32_t* __restrict__ s_tans,
    const uint32_t* __restrict__ s32
) {
    const uint32_t e = s_tans[r.state];
    const uint8_t sym = static_cast<uint8_t>(e & 0xFFu);
    const uint32_t nb = (e >> 8) & 0xFFu;
    const uint32_t next_base = e >> 16;
    const uint32_t mask = (1u << nb) - 1u;
    const uint32_t bits = __funnelshift_r(r.cur_w, r.next_w, r.bit_off) & mask;
    r.state = next_base + bits;
    r.bit_off += nb;
    if (r.bit_off >= 32u) {
        r.bit_off -= 32u;
        r.cur_w = r.next_w;
        r.next_w = s32[r.word_idx++];
    }
    return sym;
}

__device__ __forceinline__ float decode8_dot_smem(
    TansSmemReader& reader,
    const uint32_t* __restrict__ s_tans,
    const uint32_t* __restrict__ s32,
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
    const uint8_t e0 = tans_smem_decode_sym(reader, s_tans, s32);
    acc = fmaf(a0, bf16_exp_sm_to_f32(e0, static_cast<uint8_t>(sx & 0xFFu)), acc);
    const uint8_t e1 = tans_smem_decode_sym(reader, s_tans, s32);
    acc = fmaf(a1, bf16_exp_sm_to_f32(e1, static_cast<uint8_t>((sx >> 8) & 0xFFu)), acc);
    const uint8_t e2 = tans_smem_decode_sym(reader, s_tans, s32);
    acc = fmaf(a2, bf16_exp_sm_to_f32(e2, static_cast<uint8_t>((sx >> 16) & 0xFFu)), acc);
    const uint8_t e3 = tans_smem_decode_sym(reader, s_tans, s32);
    acc = fmaf(a3, bf16_exp_sm_to_f32(e3, static_cast<uint8_t>(sx >> 24)), acc);

    const uint8_t e4 = tans_smem_decode_sym(reader, s_tans, s32);
    acc = fmaf(a4, bf16_exp_sm_to_f32(e4, static_cast<uint8_t>(sy & 0xFFu)), acc);
    const uint8_t e5 = tans_smem_decode_sym(reader, s_tans, s32);
    acc = fmaf(a5, bf16_exp_sm_to_f32(e5, static_cast<uint8_t>((sy >> 8) & 0xFFu)), acc);
    const uint8_t e6 = tans_smem_decode_sym(reader, s_tans, s32);
    acc = fmaf(a6, bf16_exp_sm_to_f32(e6, static_cast<uint8_t>((sy >> 16) & 0xFFu)), acc);
    const uint8_t e7 = tans_smem_decode_sym(reader, s_tans, s32);
    acc = fmaf(a7, bf16_exp_sm_to_f32(e7, static_cast<uint8_t>(sy >> 24)), acc);
    return acc;
}

__device__ __forceinline__ float decode8_dot_global(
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
    acc = fmaf(a0, bf16_exp_sm_to_f32(e0, static_cast<uint8_t>(sx & 0xFFu)), acc);
    const uint8_t e1 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a1, bf16_exp_sm_to_f32(e1, static_cast<uint8_t>((sx >> 8) & 0xFFu)), acc);
    const uint8_t e2 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a2, bf16_exp_sm_to_f32(e2, static_cast<uint8_t>((sx >> 16) & 0xFFu)), acc);
    const uint8_t e3 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a3, bf16_exp_sm_to_f32(e3, static_cast<uint8_t>(sx >> 24)), acc);

    const uint8_t e4 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a4, bf16_exp_sm_to_f32(e4, static_cast<uint8_t>(sy & 0xFFu)), acc);
    const uint8_t e5 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a5, bf16_exp_sm_to_f32(e5, static_cast<uint8_t>((sy >> 8) & 0xFFu)), acc);
    const uint8_t e6 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a6, bf16_exp_sm_to_f32(e6, static_cast<uint8_t>((sy >> 16) & 0xFFu)), acc);
    const uint8_t e7 = qtip_tans::tans_decode_sym(reader, s_tans);
    acc = fmaf(a7, bf16_exp_sm_to_f32(e7, static_cast<uint8_t>(sy >> 24)), acc);
    return acc;
}

// Coalesced warp copy of an `exp_blob` tile into per-warp SMEM `my_s32`.
// Returns the starting byte alignment (0..3) within `my_s32` when staged in SMEM,
// or -1 when the tile exceeds `GEMV_STAGE_WORDS` (caller falls back to global `exp_blob + off0`).
__device__ __forceinline__ int stage_tile_to_smem_align(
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
    // mandatory 8-byte zero tail pad) and covers every 32-bit word `tans_smem_decode_sym` can read.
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
            return static_cast<int>(g_addr & static_cast<uintptr_t>(3u));
        }
    }
    return -1;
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
            const int smem_align = stage_tile_to_smem_align(exp_blob, off0, off1, my_s32, lane);
            if (smem_align >= 0) {
                TansSmemReader reader =
                    tans_init_smem_reader(s_tiles[wid], static_cast<uint32_t>(smem_align), lane);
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

                    acc0 = decode8_dot_smem(reader, s_tans, s_tiles[wid], sm0, a0, a1, a2, a3, a4, a5, a6, a7, acc0);
                    acc1 = decode8_dot_smem(reader, s_tans, s_tiles[wid], sm1, a0, a1, a2, a3, a4, a5, a6, a7, acc1);
                    acc2 = decode8_dot_smem(reader, s_tans, s_tiles[wid], sm2, a0, a1, a2, a3, a4, a5, a6, a7, acc2);
                    acc3 = decode8_dot_smem(reader, s_tans, s_tiles[wid], sm3, a0, a1, a2, a3, a4, a5, a6, a7, acc3);
                }

                for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                    const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                    const float af = __bfloat162float(A_row[k_idx]);
                    const uint8_t e0 = tans_smem_decode_sym(reader, s_tans, s_tiles[wid]);
                    acc0 = fmaf(af, bf16_exp_sm_to_f32(e0, sm_r0[k_idx]), acc0);
                    const uint8_t e1 = tans_smem_decode_sym(reader, s_tans, s_tiles[wid]);
                    acc1 = fmaf(af, bf16_exp_sm_to_f32(e1, sm_r1[k_idx]), acc1);
                    const uint8_t e2 = tans_smem_decode_sym(reader, s_tans, s_tiles[wid]);
                    acc2 = fmaf(af, bf16_exp_sm_to_f32(e2, sm_r2[k_idx]), acc2);
                    const uint8_t e3 = tans_smem_decode_sym(reader, s_tans, s_tiles[wid]);
                    acc3 = fmaf(af, bf16_exp_sm_to_f32(e3, sm_r3[k_idx]), acc3);
                }
            } else {
                qtip_tans::TansLaneReader reader =
                    qtip_tans::tans_init_lane_reader(exp_blob + off0, static_cast<int>(lane));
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

                    acc0 = decode8_dot_global(reader, s_tans, sm0, a0, a1, a2, a3, a4, a5, a6, a7, acc0);
                    acc1 = decode8_dot_global(reader, s_tans, sm1, a0, a1, a2, a3, a4, a5, a6, a7, acc1);
                    acc2 = decode8_dot_global(reader, s_tans, sm2, a0, a1, a2, a3, a4, a5, a6, a7, acc2);
                    acc3 = decode8_dot_global(reader, s_tans, sm3, a0, a1, a2, a3, a4, a5, a6, a7, acc3);
                }

                for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                    const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                    const float af = __bfloat162float(A_row[k_idx]);
                    const uint8_t e0 = qtip_tans::tans_decode_sym(reader, s_tans);
                    acc0 = fmaf(af, bf16_exp_sm_to_f32(e0, sm_r0[k_idx]), acc0);
                    const uint8_t e1 = qtip_tans::tans_decode_sym(reader, s_tans);
                    acc1 = fmaf(af, bf16_exp_sm_to_f32(e1, sm_r1[k_idx]), acc1);
                    const uint8_t e2 = qtip_tans::tans_decode_sym(reader, s_tans);
                    acc2 = fmaf(af, bf16_exp_sm_to_f32(e2, sm_r2[k_idx]), acc2);
                    const uint8_t e3 = qtip_tans::tans_decode_sym(reader, s_tans);
                    acc3 = fmaf(af, bf16_exp_sm_to_f32(e3, sm_r3[k_idx]), acc3);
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
            const int smem_align = stage_tile_to_smem_align(exp_blob, off0, off1, my_s32, lane);
            if (smem_align >= 0) {
                TansSmemReader reader =
                    tans_init_smem_reader(s_tiles[wid], static_cast<uint32_t>(smem_align), lane);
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
                    acc0 = decode8_dot_smem(reader, s_tans, s_tiles[wid], sm0, a0, a1, a2, a3, a4, a5, a6, a7, acc0);
                    if (r_len >= 2u) {
                        const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_base));
                        acc1 = decode8_dot_smem(reader, s_tans, s_tiles[wid], sm1, a0, a1, a2, a3, a4, a5, a6, a7, acc1);
                    }
                    if (r_len >= 3u) {
                        const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + k_base));
                        acc2 = decode8_dot_smem(reader, s_tans, s_tiles[wid], sm2, a0, a1, a2, a3, a4, a5, a6, a7, acc2);
                    }
                }

                for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                    const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                    const float af = __bfloat162float(A_row[k_idx]);
                    const uint8_t e0 = tans_smem_decode_sym(reader, s_tans, s_tiles[wid]);
                    acc0 = fmaf(af, bf16_exp_sm_to_f32(e0, sm_r0[k_idx]), acc0);
                    if (r_len >= 2u) {
                        const uint8_t e1 = tans_smem_decode_sym(reader, s_tans, s_tiles[wid]);
                        acc1 = fmaf(af, bf16_exp_sm_to_f32(e1, sm_r1[k_idx]), acc1);
                    }
                    if (r_len >= 3u) {
                        const uint8_t e2 = tans_smem_decode_sym(reader, s_tans, s_tiles[wid]);
                        acc2 = fmaf(af, bf16_exp_sm_to_f32(e2, sm_r2[k_idx]), acc2);
                    }
                }
            } else {
                qtip_tans::TansLaneReader reader =
                    qtip_tans::tans_init_lane_reader(exp_blob + off0, static_cast<int>(lane));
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
                    acc0 = decode8_dot_global(reader, s_tans, sm0, a0, a1, a2, a3, a4, a5, a6, a7, acc0);
                    if (r_len >= 2u) {
                        const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_base));
                        acc1 = decode8_dot_global(reader, s_tans, sm1, a0, a1, a2, a3, a4, a5, a6, a7, acc1);
                    }
                    if (r_len >= 3u) {
                        const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + k_base));
                        acc2 = decode8_dot_global(reader, s_tans, sm2, a0, a1, a2, a3, a4, a5, a6, a7, acc2);
                    }
                }

                for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                    const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                    const float af = __bfloat162float(A_row[k_idx]);
                    const uint8_t e0 = qtip_tans::tans_decode_sym(reader, s_tans);
                    acc0 = fmaf(af, bf16_exp_sm_to_f32(e0, sm_r0[k_idx]), acc0);
                    if (r_len >= 2u) {
                        const uint8_t e1 = qtip_tans::tans_decode_sym(reader, s_tans);
                        acc1 = fmaf(af, bf16_exp_sm_to_f32(e1, sm_r1[k_idx]), acc1);
                    }
                    if (r_len >= 3u) {
                        const uint8_t e2 = qtip_tans::tans_decode_sym(reader, s_tans);
                        acc2 = fmaf(af, bf16_exp_sm_to_f32(e2, sm_r2[k_idx]), acc2);
                    }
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

namespace tans_bf16_detail {

// Extract BF16 lane `j` (0..7) from a `uint4` (8 packed BF16s) as FP32.
__device__ __forceinline__ float unpack_bf16_u4(uint4 v, int j) {
    switch (j) {
        case 0: return __uint_as_float(v.x << 16);
        case 1: return __uint_as_float(v.x & 0xFFFF0000u);
        case 2: return __uint_as_float(v.y << 16);
        case 3: return __uint_as_float(v.y & 0xFFFF0000u);
        case 4: return __uint_as_float(v.z << 16);
        case 5: return __uint_as_float(v.z & 0xFFFF0000u);
        case 6: return __uint_as_float(v.w << 16);
        default: return __uint_as_float(v.w & 0xFFFF0000u);
    }
}

__device__ __forceinline__ uint8_t extract_sm_byte(uint2 sm_vec, int j) {
    const uint32_t word = (j < 4) ? sm_vec.x : sm_vec.y;
    const unsigned int shift = static_cast<unsigned int>((j & 3) * 8);
    return static_cast<uint8_t>((word >> shift) & 0xFFu);
}

template <int MT, bool SMEM_READ>
__device__ __forceinline__ void decode8_dot_mtile_row(
    TansSmemReader& smem_reader,
    qtip_tans::TansLaneReader& glob_reader,
    const uint32_t* __restrict__ s_tans,
    const uint32_t* __restrict__ s32,
    uint2 sm_vec,
    uint4 av0,
    uint4 av1,
    uint4 av2,
    uint4 av3,
    float& acc0,
    float& acc1,
    float& acc2,
    float& acc3
) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t e = SMEM_READ
            ? tans_smem_decode_sym(smem_reader, s_tans, s32)
            : qtip_tans::tans_decode_sym(glob_reader, s_tans);
        const float w = bf16_exp_sm_to_f32(e, extract_sm_byte(sm_vec, j));
        if constexpr (MT >= 1) acc0 = fmaf(unpack_bf16_u4(av0, j), w, acc0);
        if constexpr (MT >= 2) acc1 = fmaf(unpack_bf16_u4(av1, j), w, acc1);
        if constexpr (MT >= 3) acc2 = fmaf(unpack_bf16_u4(av2, j), w, acc2);
        if constexpr (MT >= 4) acc3 = fmaf(unpack_bf16_u4(av3, j), w, acc3);
    }
}

template <int MT, bool SMEM_READ>
__device__ __forceinline__ void decode8_silu_mtile_row(
    TansSmemReader& smem_reader,
    qtip_tans::TansLaneReader& glob_reader,
    const uint32_t* __restrict__ s_tans,
    const uint32_t* __restrict__ s32,
    uint2 sm_vec,
    const float* a0,
    const float* a1,
    const float* a2,
    const float* a3,
    float& acc0,
    float& acc1,
    float& acc2,
    float& acc3
) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t e = SMEM_READ
            ? tans_smem_decode_sym(smem_reader, s_tans, s32)
            : qtip_tans::tans_decode_sym(glob_reader, s_tans);
        const float w = bf16_exp_sm_to_f32(e, extract_sm_byte(sm_vec, j));
        if constexpr (MT >= 1) acc0 = fmaf(a0[j], w, acc0);
        if constexpr (MT >= 2) acc1 = fmaf(a1[j], w, acc1);
        if constexpr (MT >= 3) acc2 = fmaf(a2[j], w, acc2);
        if constexpr (MT >= 4) acc3 = fmaf(a3[j], w, acc3);
    }
}

// Weight-reusing M_TILE core (MT in {1, 2, 3, 4}): decodes each tANS exponent + sm_byte
// ONCE per weight and accumulates up to 4 activation rows in bit-identical FP32 order vs M=1.
template <int MT>
__device__ __forceinline__ void tans_bf16_gemv_mtile_core(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ s_tans,
    uint32_t* __restrict__ s32,
    __nv_bfloat16* __restrict__ C,
    unsigned int m_base,
    unsigned int N,
    unsigned int K,
    unsigned int rt,
    unsigned int num_k_tiles,
    unsigned int lane
) {
    const unsigned int r_start = rt * TANS_BF16_TILE_ROWS;
    const unsigned int r_len = (N - r_start < TANS_BF16_TILE_ROWS) ? (N - r_start) : TANS_BF16_TILE_ROWS;
    const unsigned long long K_ull = static_cast<unsigned long long>(K);
    const unsigned long long N_ull = static_cast<unsigned long long>(N);
    const unsigned long long rt_tile_base = static_cast<unsigned long long>(rt) * num_k_tiles;

    const __nv_bfloat16* A0 = A + static_cast<unsigned long long>(m_base) * K_ull;
    const __nv_bfloat16* A1 = (MT >= 2) ? (A0 + K_ull) : A0;
    const __nv_bfloat16* A2 = (MT >= 3) ? (A1 + K_ull) : A0;
    const __nv_bfloat16* A3 = (MT >= 4) ? (A2 + K_ull) : A0;

    const uint8_t* sm_r0 = sm_bytes + static_cast<unsigned long long>(r_start) * K_ull;
    const uint8_t* sm_r1 = (r_len >= 2u) ? (sm_r0 + K_ull) : sm_r0;
    const uint8_t* sm_r2 = (r_len >= 3u) ? (sm_r1 + K_ull) : sm_r0;
    const uint8_t* sm_r3 = (r_len >= 4u) ? (sm_r2 + K_ull) : sm_r0;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    for (unsigned int kt = 0u; kt < num_k_tiles; ++kt) {
        const unsigned int k_start = kt * TANS_BF16_TILE_K;
        const unsigned int k_len = (K - k_start < TANS_BF16_TILE_K) ? (K - k_start) : TANS_BF16_TILE_K;
        const unsigned int full_iters = k_len >> 8;
        const unsigned int tail_steps = (k_len & 255u) >> 5;

        const unsigned long long off0 = tile_offsets[rt_tile_base + kt];
        const unsigned long long off1 = tile_offsets[rt_tile_base + kt + 1u];
        const int smem_align = stage_tile_to_smem_align(exp_blob, off0, off1, s32, lane);

        if (smem_align >= 0) {
            TansSmemReader s_reader =
                tans_init_smem_reader(s32, static_cast<uint32_t>(smem_align), lane);
            qtip_tans::TansLaneReader dummy_g{};
            for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                const unsigned int k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                uint4 av0 = __ldg(reinterpret_cast<const uint4*>(A0 + k_base));
                uint4 av1 = (MT >= 2) ? __ldg(reinterpret_cast<const uint4*>(A1 + k_base)) : av0;
                uint4 av2 = (MT >= 3) ? __ldg(reinterpret_cast<const uint4*>(A2 + k_base)) : av0;
                uint4 av3 = (MT >= 4) ? __ldg(reinterpret_cast<const uint4*>(A3 + k_base)) : av0;

                const uint2 sm0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + k_base));
                decode8_dot_mtile_row<MT, true>(s_reader, dummy_g, s_tans, s32, sm0, av0, av1, av2, av3, c00, c10, c20, c30);
                if (r_len >= 2u) {
                    const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_base));
                    decode8_dot_mtile_row<MT, true>(s_reader, dummy_g, s_tans, s32, sm1, av0, av1, av2, av3, c01, c11, c21, c31);
                }
                if (r_len >= 3u) {
                    const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + k_base));
                    decode8_dot_mtile_row<MT, true>(s_reader, dummy_g, s_tans, s32, sm2, av0, av1, av2, av3, c02, c12, c22, c32);
                }
                if (r_len >= 4u) {
                    const uint2 sm3 = __ldcs(reinterpret_cast<const uint2*>(sm_r3 + k_base));
                    decode8_dot_mtile_row<MT, true>(s_reader, dummy_g, s_tans, s32, sm3, av0, av1, av2, av3, c03, c13, c23, c33);
                }
            }
            for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                const float a0 = __bfloat162float(A0[k_idx]);
                const float a1 = (MT >= 2) ? __bfloat162float(A1[k_idx]) : 0.0f;
                const float a2 = (MT >= 3) ? __bfloat162float(A2[k_idx]) : 0.0f;
                const float a3 = (MT >= 4) ? __bfloat162float(A3[k_idx]) : 0.0f;

                const float w0 = bf16_exp_sm_to_f32(tans_smem_decode_sym(s_reader, s_tans, s32), sm_r0[k_idx]);
                if constexpr (MT >= 1) c00 = fmaf(a0, w0, c00);
                if constexpr (MT >= 2) c10 = fmaf(a1, w0, c10);
                if constexpr (MT >= 3) c20 = fmaf(a2, w0, c20);
                if constexpr (MT >= 4) c30 = fmaf(a3, w0, c30);
                if (r_len >= 2u) {
                    const float w1 = bf16_exp_sm_to_f32(tans_smem_decode_sym(s_reader, s_tans, s32), sm_r1[k_idx]);
                    if constexpr (MT >= 1) c01 = fmaf(a0, w1, c01);
                    if constexpr (MT >= 2) c11 = fmaf(a1, w1, c11);
                    if constexpr (MT >= 3) c21 = fmaf(a2, w1, c21);
                    if constexpr (MT >= 4) c31 = fmaf(a3, w1, c31);
                }
                if (r_len >= 3u) {
                    const float w2 = bf16_exp_sm_to_f32(tans_smem_decode_sym(s_reader, s_tans, s32), sm_r2[k_idx]);
                    if constexpr (MT >= 1) c02 = fmaf(a0, w2, c02);
                    if constexpr (MT >= 2) c12 = fmaf(a1, w2, c12);
                    if constexpr (MT >= 3) c22 = fmaf(a2, w2, c22);
                    if constexpr (MT >= 4) c32 = fmaf(a3, w2, c32);
                }
                if (r_len >= 4u) {
                    const float w3 = bf16_exp_sm_to_f32(tans_smem_decode_sym(s_reader, s_tans, s32), sm_r3[k_idx]);
                    if constexpr (MT >= 1) c03 = fmaf(a0, w3, c03);
                    if constexpr (MT >= 2) c13 = fmaf(a1, w3, c13);
                    if constexpr (MT >= 3) c23 = fmaf(a2, w3, c23);
                    if constexpr (MT >= 4) c33 = fmaf(a3, w3, c33);
                }
            }
        } else {
            TansSmemReader dummy_s{};
            qtip_tans::TansLaneReader g_reader =
                qtip_tans::tans_init_lane_reader(exp_blob + off0, static_cast<int>(lane));
            for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                const unsigned int k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                uint4 av0 = __ldg(reinterpret_cast<const uint4*>(A0 + k_base));
                uint4 av1 = (MT >= 2) ? __ldg(reinterpret_cast<const uint4*>(A1 + k_base)) : av0;
                uint4 av2 = (MT >= 3) ? __ldg(reinterpret_cast<const uint4*>(A2 + k_base)) : av0;
                uint4 av3 = (MT >= 4) ? __ldg(reinterpret_cast<const uint4*>(A3 + k_base)) : av0;

                const uint2 sm0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + k_base));
                decode8_dot_mtile_row<MT, false>(dummy_s, g_reader, s_tans, s32, sm0, av0, av1, av2, av3, c00, c10, c20, c30);
                if (r_len >= 2u) {
                    const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_base));
                    decode8_dot_mtile_row<MT, false>(dummy_s, g_reader, s_tans, s32, sm1, av0, av1, av2, av3, c01, c11, c21, c31);
                }
                if (r_len >= 3u) {
                    const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + k_base));
                    decode8_dot_mtile_row<MT, false>(dummy_s, g_reader, s_tans, s32, sm2, av0, av1, av2, av3, c02, c12, c22, c32);
                }
                if (r_len >= 4u) {
                    const uint2 sm3 = __ldcs(reinterpret_cast<const uint2*>(sm_r3 + k_base));
                    decode8_dot_mtile_row<MT, false>(dummy_s, g_reader, s_tans, s32, sm3, av0, av1, av2, av3, c03, c13, c23, c33);
                }
            }
            for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                const float a0 = __bfloat162float(A0[k_idx]);
                const float a1 = (MT >= 2) ? __bfloat162float(A1[k_idx]) : 0.0f;
                const float a2 = (MT >= 3) ? __bfloat162float(A2[k_idx]) : 0.0f;
                const float a3 = (MT >= 4) ? __bfloat162float(A3[k_idx]) : 0.0f;

                const float w0 = bf16_exp_sm_to_f32(qtip_tans::tans_decode_sym(g_reader, s_tans), sm_r0[k_idx]);
                if constexpr (MT >= 1) c00 = fmaf(a0, w0, c00);
                if constexpr (MT >= 2) c10 = fmaf(a1, w0, c10);
                if constexpr (MT >= 3) c20 = fmaf(a2, w0, c20);
                if constexpr (MT >= 4) c30 = fmaf(a3, w0, c30);
                if (r_len >= 2u) {
                    const float w1 = bf16_exp_sm_to_f32(qtip_tans::tans_decode_sym(g_reader, s_tans), sm_r1[k_idx]);
                    if constexpr (MT >= 1) c01 = fmaf(a0, w1, c01);
                    if constexpr (MT >= 2) c11 = fmaf(a1, w1, c11);
                    if constexpr (MT >= 3) c21 = fmaf(a2, w1, c21);
                    if constexpr (MT >= 4) c31 = fmaf(a3, w1, c31);
                }
                if (r_len >= 3u) {
                    const float w2 = bf16_exp_sm_to_f32(qtip_tans::tans_decode_sym(g_reader, s_tans), sm_r2[k_idx]);
                    if constexpr (MT >= 1) c02 = fmaf(a0, w2, c02);
                    if constexpr (MT >= 2) c12 = fmaf(a1, w2, c12);
                    if constexpr (MT >= 3) c22 = fmaf(a2, w2, c22);
                    if constexpr (MT >= 4) c32 = fmaf(a3, w2, c32);
                }
                if (r_len >= 4u) {
                    const float w3 = bf16_exp_sm_to_f32(qtip_tans::tans_decode_sym(g_reader, s_tans), sm_r3[k_idx]);
                    if constexpr (MT >= 1) c03 = fmaf(a0, w3, c03);
                    if constexpr (MT >= 2) c13 = fmaf(a1, w3, c13);
                    if constexpr (MT >= 3) c23 = fmaf(a2, w3, c23);
                    if constexpr (MT >= 4) c33 = fmaf(a3, w3, c33);
                }
            }
        }
    }

    auto store_row_m = [&](unsigned int m_off, float v0, float v1, float v2, float v3) {
        v0 = warp_sum_xor(v0);
        if (r_len >= 2u) v1 = warp_sum_xor(v1);
        if (r_len >= 3u) v2 = warp_sum_xor(v2);
        if (r_len >= 4u) v3 = warp_sum_xor(v3);
        if (lane == 0u) {
            __nv_bfloat16* C_row = C + static_cast<unsigned long long>(m_base + m_off) * N_ull + r_start;
            store_gemv_out(C_row + 0u, v0);
            if (r_len >= 2u) store_gemv_out(C_row + 1u, v1);
            if (r_len >= 3u) store_gemv_out(C_row + 2u, v2);
            if (r_len >= 4u) store_gemv_out(C_row + 3u, v3);
        }
    };

    if constexpr (MT >= 1) store_row_m(0u, c00, c01, c02, c03);
    if constexpr (MT >= 2) store_row_m(1u, c10, c11, c12, c13);
    if constexpr (MT >= 3) store_row_m(2u, c20, c21, c22, c23);
    if constexpr (MT >= 4) store_row_m(3u, c30, c31, c32, c33);
}

__device__ __forceinline__ void tans_bf16_gemv_mtile4_dispatch(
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
    const unsigned int m_base = blockIdx.y * 4u;
    if (m_base >= M || N == 0u || K == 0u || (K & 31u) != 0u) {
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

    const unsigned int m_len = (M - m_base < 4u) ? (M - m_base) : 4u;
    if (m_len == 4u) {
        tans_bf16_gemv_mtile_core<4>(
            A, sm_bytes, exp_blob, tile_offsets, s_tans, s_tiles[wid], C, m_base, N, K, rt, num_k_tiles, lane
        );
    } else if (m_len == 3u) {
        tans_bf16_gemv_mtile_core<3>(
            A, sm_bytes, exp_blob, tile_offsets, s_tans, s_tiles[wid], C, m_base, N, K, rt, num_k_tiles, lane
        );
    } else if (m_len == 2u) {
        tans_bf16_gemv_mtile_core<2>(
            A, sm_bytes, exp_blob, tile_offsets, s_tans, s_tiles[wid], C, m_base, N, K, rt, num_k_tiles, lane
        );
    } else {
        tans_bf16_gemv_mtile_core<1>(
            A, sm_bytes, exp_blob, tile_offsets, s_tans, s_tiles[wid], C, m_base, N, K, rt, num_k_tiles, lane
        );
    }
}

template <int MT>
__device__ __forceinline__ void tans_bf16_gemv_silu_mtile_core(
    const __nv_bfloat16* __restrict__ gate_out,
    const __nv_bfloat16* __restrict__ up_out,
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ s_tans,
    uint32_t* __restrict__ s32,
    __nv_bfloat16* __restrict__ C,
    unsigned int m_base,
    unsigned int N,
    unsigned int K,
    unsigned int rt,
    unsigned int num_k_tiles,
    unsigned int lane
) {
    const unsigned int r_start = rt * TANS_BF16_TILE_ROWS;
    const unsigned int r_len = (N - r_start < TANS_BF16_TILE_ROWS) ? (N - r_start) : TANS_BF16_TILE_ROWS;
    const unsigned long long K_ull = static_cast<unsigned long long>(K);
    const unsigned long long N_ull = static_cast<unsigned long long>(N);
    const unsigned long long rt_tile_base = static_cast<unsigned long long>(rt) * num_k_tiles;

    const __nv_bfloat16* G0 = gate_out + static_cast<unsigned long long>(m_base) * K_ull;
    const __nv_bfloat16* G1 = (MT >= 2) ? (G0 + K_ull) : G0;
    const __nv_bfloat16* G2 = (MT >= 3) ? (G1 + K_ull) : G0;
    const __nv_bfloat16* G3 = (MT >= 4) ? (G2 + K_ull) : G0;

    const __nv_bfloat16* U0 = up_out + static_cast<unsigned long long>(m_base) * K_ull;
    const __nv_bfloat16* U1 = (MT >= 2) ? (U0 + K_ull) : U0;
    const __nv_bfloat16* U2 = (MT >= 3) ? (U1 + K_ull) : U0;
    const __nv_bfloat16* U3 = (MT >= 4) ? (U2 + K_ull) : U0;

    const uint8_t* sm_r0 = sm_bytes + static_cast<unsigned long long>(r_start) * K_ull;
    const uint8_t* sm_r1 = (r_len >= 2u) ? (sm_r0 + K_ull) : sm_r0;
    const uint8_t* sm_r2 = (r_len >= 3u) ? (sm_r1 + K_ull) : sm_r0;
    const uint8_t* sm_r3 = (r_len >= 4u) ? (sm_r2 + K_ull) : sm_r0;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    auto load_silu8 = [](const __nv_bfloat16* g_row, const __nv_bfloat16* u_row, unsigned int k_base, float out[8]) {
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(g_row + k_base));
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_row + k_base));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = silu_mul_f32(unpack_bf16_u4(gv, j), unpack_bf16_u4(uv, j));
        }
    };

    for (unsigned int kt = 0u; kt < num_k_tiles; ++kt) {
        const unsigned int k_start = kt * TANS_BF16_TILE_K;
        const unsigned int k_len = (K - k_start < TANS_BF16_TILE_K) ? (K - k_start) : TANS_BF16_TILE_K;
        const unsigned int full_iters = k_len >> 8;
        const unsigned int tail_steps = (k_len & 255u) >> 5;

        const unsigned long long off0 = tile_offsets[rt_tile_base + kt];
        const unsigned long long off1 = tile_offsets[rt_tile_base + kt + 1u];
        const int smem_align = stage_tile_to_smem_align(exp_blob, off0, off1, s32, lane);

        if (smem_align >= 0) {
            TansSmemReader s_reader =
                tans_init_smem_reader(s32, static_cast<uint32_t>(smem_align), lane);
            qtip_tans::TansLaneReader dummy_g{};
            for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                const unsigned int k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                float a0[8], a1[8], a2[8], a3[8];
                if constexpr (MT >= 1) load_silu8(G0, U0, k_base, a0);
                if constexpr (MT >= 2) load_silu8(G1, U1, k_base, a1);
                if constexpr (MT >= 3) load_silu8(G2, U2, k_base, a2);
                if constexpr (MT >= 4) load_silu8(G3, U3, k_base, a3);

                const uint2 sm0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + k_base));
                decode8_silu_mtile_row<MT, true>(s_reader, dummy_g, s_tans, s32, sm0, a0, a1, a2, a3, c00, c10, c20, c30);
                if (r_len >= 2u) {
                    const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_base));
                    decode8_silu_mtile_row<MT, true>(s_reader, dummy_g, s_tans, s32, sm1, a0, a1, a2, a3, c01, c11, c21, c31);
                }
                if (r_len >= 3u) {
                    const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + k_base));
                    decode8_silu_mtile_row<MT, true>(s_reader, dummy_g, s_tans, s32, sm2, a0, a1, a2, a3, c02, c12, c22, c32);
                }
                if (r_len >= 4u) {
                    const uint2 sm3 = __ldcs(reinterpret_cast<const uint2*>(sm_r3 + k_base));
                    decode8_silu_mtile_row<MT, true>(s_reader, dummy_g, s_tans, s32, sm3, a0, a1, a2, a3, c03, c13, c23, c33);
                }
            }
            for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                const float a0 = silu_mul_f32(__bfloat162float(G0[k_idx]), __bfloat162float(U0[k_idx]));
                const float a1 = (MT >= 2) ? silu_mul_f32(__bfloat162float(G1[k_idx]), __bfloat162float(U1[k_idx])) : 0.0f;
                const float a2 = (MT >= 3) ? silu_mul_f32(__bfloat162float(G2[k_idx]), __bfloat162float(U2[k_idx])) : 0.0f;
                const float a3 = (MT >= 4) ? silu_mul_f32(__bfloat162float(G3[k_idx]), __bfloat162float(U3[k_idx])) : 0.0f;

                const float w0 = bf16_exp_sm_to_f32(tans_smem_decode_sym(s_reader, s_tans, s32), sm_r0[k_idx]);
                if constexpr (MT >= 1) c00 = fmaf(a0, w0, c00);
                if constexpr (MT >= 2) c10 = fmaf(a1, w0, c10);
                if constexpr (MT >= 3) c20 = fmaf(a2, w0, c20);
                if constexpr (MT >= 4) c30 = fmaf(a3, w0, c30);
                if (r_len >= 2u) {
                    const float w1 = bf16_exp_sm_to_f32(tans_smem_decode_sym(s_reader, s_tans, s32), sm_r1[k_idx]);
                    if constexpr (MT >= 1) c01 = fmaf(a0, w1, c01);
                    if constexpr (MT >= 2) c11 = fmaf(a1, w1, c11);
                    if constexpr (MT >= 3) c21 = fmaf(a2, w1, c21);
                    if constexpr (MT >= 4) c31 = fmaf(a3, w1, c31);
                }
                if (r_len >= 3u) {
                    const float w2 = bf16_exp_sm_to_f32(tans_smem_decode_sym(s_reader, s_tans, s32), sm_r2[k_idx]);
                    if constexpr (MT >= 1) c02 = fmaf(a0, w2, c02);
                    if constexpr (MT >= 2) c12 = fmaf(a1, w2, c12);
                    if constexpr (MT >= 3) c22 = fmaf(a2, w2, c22);
                    if constexpr (MT >= 4) c32 = fmaf(a3, w2, c32);
                }
                if (r_len >= 4u) {
                    const float w3 = bf16_exp_sm_to_f32(tans_smem_decode_sym(s_reader, s_tans, s32), sm_r3[k_idx]);
                    if constexpr (MT >= 1) c03 = fmaf(a0, w3, c03);
                    if constexpr (MT >= 2) c13 = fmaf(a1, w3, c13);
                    if constexpr (MT >= 3) c23 = fmaf(a2, w3, c23);
                    if constexpr (MT >= 4) c33 = fmaf(a3, w3, c33);
                }
            }
        } else {
            TansSmemReader dummy_s{};
            qtip_tans::TansLaneReader g_reader =
                qtip_tans::tans_init_lane_reader(exp_blob + off0, static_cast<int>(lane));
            for (unsigned int iter = 0u; iter < full_iters; ++iter) {
                const unsigned int k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                float a0[8], a1[8], a2[8], a3[8];
                if constexpr (MT >= 1) load_silu8(G0, U0, k_base, a0);
                if constexpr (MT >= 2) load_silu8(G1, U1, k_base, a1);
                if constexpr (MT >= 3) load_silu8(G2, U2, k_base, a2);
                if constexpr (MT >= 4) load_silu8(G3, U3, k_base, a3);

                const uint2 sm0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + k_base));
                decode8_silu_mtile_row<MT, false>(dummy_s, g_reader, s_tans, s32, sm0, a0, a1, a2, a3, c00, c10, c20, c30);
                if (r_len >= 2u) {
                    const uint2 sm1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_base));
                    decode8_silu_mtile_row<MT, false>(dummy_s, g_reader, s_tans, s32, sm1, a0, a1, a2, a3, c01, c11, c21, c31);
                }
                if (r_len >= 3u) {
                    const uint2 sm2 = __ldcs(reinterpret_cast<const uint2*>(sm_r2 + k_base));
                    decode8_silu_mtile_row<MT, false>(dummy_s, g_reader, s_tans, s32, sm2, a0, a1, a2, a3, c02, c12, c22, c32);
                }
                if (r_len >= 4u) {
                    const uint2 sm3 = __ldcs(reinterpret_cast<const uint2*>(sm_r3 + k_base));
                    decode8_silu_mtile_row<MT, false>(dummy_s, g_reader, s_tans, s32, sm3, a0, a1, a2, a3, c03, c13, c23, c33);
                }
            }
            for (unsigned int ts = 0u; ts < tail_steps; ++ts) {
                const unsigned int k_idx = k_start + full_iters * TANS_BF16_WARP_STEP + ts * 32u + lane;
                const float a0 = silu_mul_f32(__bfloat162float(G0[k_idx]), __bfloat162float(U0[k_idx]));
                const float a1 = (MT >= 2) ? silu_mul_f32(__bfloat162float(G1[k_idx]), __bfloat162float(U1[k_idx])) : 0.0f;
                const float a2 = (MT >= 3) ? silu_mul_f32(__bfloat162float(G2[k_idx]), __bfloat162float(U2[k_idx])) : 0.0f;
                const float a3 = (MT >= 4) ? silu_mul_f32(__bfloat162float(G3[k_idx]), __bfloat162float(U3[k_idx])) : 0.0f;

                const float w0 = bf16_exp_sm_to_f32(qtip_tans::tans_decode_sym(g_reader, s_tans), sm_r0[k_idx]);
                if constexpr (MT >= 1) c00 = fmaf(a0, w0, c00);
                if constexpr (MT >= 2) c10 = fmaf(a1, w0, c10);
                if constexpr (MT >= 3) c20 = fmaf(a2, w0, c20);
                if constexpr (MT >= 4) c30 = fmaf(a3, w0, c30);
                if (r_len >= 2u) {
                    const float w1 = bf16_exp_sm_to_f32(qtip_tans::tans_decode_sym(g_reader, s_tans), sm_r1[k_idx]);
                    if constexpr (MT >= 1) c01 = fmaf(a0, w1, c01);
                    if constexpr (MT >= 2) c11 = fmaf(a1, w1, c11);
                    if constexpr (MT >= 3) c21 = fmaf(a2, w1, c21);
                    if constexpr (MT >= 4) c31 = fmaf(a3, w1, c31);
                }
                if (r_len >= 3u) {
                    const float w2 = bf16_exp_sm_to_f32(qtip_tans::tans_decode_sym(g_reader, s_tans), sm_r2[k_idx]);
                    if constexpr (MT >= 1) c02 = fmaf(a0, w2, c02);
                    if constexpr (MT >= 2) c12 = fmaf(a1, w2, c12);
                    if constexpr (MT >= 3) c22 = fmaf(a2, w2, c22);
                    if constexpr (MT >= 4) c32 = fmaf(a3, w2, c32);
                }
                if (r_len >= 4u) {
                    const float w3 = bf16_exp_sm_to_f32(qtip_tans::tans_decode_sym(g_reader, s_tans), sm_r3[k_idx]);
                    if constexpr (MT >= 1) c03 = fmaf(a0, w3, c03);
                    if constexpr (MT >= 2) c13 = fmaf(a1, w3, c13);
                    if constexpr (MT >= 3) c23 = fmaf(a2, w3, c23);
                    if constexpr (MT >= 4) c33 = fmaf(a3, w3, c33);
                }
            }
        }
    }

    auto store_row_m = [&](unsigned int m_off, float v0, float v1, float v2, float v3) {
        v0 = warp_sum_xor(v0);
        if (r_len >= 2u) v1 = warp_sum_xor(v1);
        if (r_len >= 3u) v2 = warp_sum_xor(v2);
        if (r_len >= 4u) v3 = warp_sum_xor(v3);
        if (lane == 0u) {
            __nv_bfloat16* C_row = C + static_cast<unsigned long long>(m_base + m_off) * N_ull + r_start;
            store_gemv_out(C_row + 0u, v0);
            if (r_len >= 2u) store_gemv_out(C_row + 1u, v1);
            if (r_len >= 3u) store_gemv_out(C_row + 2u, v2);
            if (r_len >= 4u) store_gemv_out(C_row + 3u, v3);
        }
    };

    if constexpr (MT >= 1) store_row_m(0u, c00, c01, c02, c03);
    if constexpr (MT >= 2) store_row_m(1u, c10, c11, c12, c13);
    if constexpr (MT >= 3) store_row_m(2u, c20, c21, c22, c23);
    if constexpr (MT >= 4) store_row_m(3u, c30, c31, c32, c33);
}

}  // namespace tans_bf16_detail

// Weight-reusing M_TILE=4 batched lossless tANS-BF16 GEMV (BF16 output, exact M=1 FP32 accumulation order).
// Decodes each tANS exponent + sm_byte ONCE per weight and reuses across up to 4 tokens per CTA.
// Grid: (ceil(num_row_tiles / 2), ceil(M / 4), 1)   Block: (64, 1, 1)
extern "C" __global__ void tans_bf16_gemv_bf16_mtile4(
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
    tans_bf16_detail::tans_bf16_gemv_mtile4_dispatch(
        A, sm_bytes, exp_blob, tile_offsets, d_tans_table, C, M, N, K
    );
}

// Fused dual gate_proj + up_proj lossless tANS-BF16 GEMV (`blockIdx.z == 0` -> gate, `1` -> up)
// with M_TILE=4 weight reuse across tokens.
// Grid: (ceil(num_row_tiles / 2), ceil(M / 4), 2)   Block: (64, 1, 1)
extern "C" __global__ void tans_bf16_gemv_dual_bf16(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ sm_bytes_1,
    const uint8_t* __restrict__ exp_blob_1,
    const unsigned long long* __restrict__ tile_offsets_1,
    const uint32_t* __restrict__ d_tans_table_1,
    __nv_bfloat16* __restrict__ C1,
    const uint8_t* __restrict__ sm_bytes_2,
    const uint8_t* __restrict__ exp_blob_2,
    const unsigned long long* __restrict__ tile_offsets_2,
    const uint32_t* __restrict__ d_tans_table_2,
    __nv_bfloat16* __restrict__ C2,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    if (blockIdx.z == 0u) {
        tans_bf16_detail::tans_bf16_gemv_mtile4_dispatch(
            A, sm_bytes_1, exp_blob_1, tile_offsets_1, d_tans_table_1, C1, M, N, K
        );
    } else if (blockIdx.z == 1u) {
        tans_bf16_detail::tans_bf16_gemv_mtile4_dispatch(
            A, sm_bytes_2, exp_blob_2, tile_offsets_2, d_tans_table_2, C2, M, N, K
        );
    }
}

// Fused `silu(gate_out) * up_out` + lossless tANS-BF16 down_proj GEMV with M_TILE=4 weight reuse.
// Eliminates the separate `silu_mul` launch and intermediate activation round-trip.
// Grid: (ceil(num_row_tiles / 2), ceil(M / 4), 1)   Block: (64, 1, 1)
extern "C" __global__ void tans_bf16_gemv_silu_input_bf16(
    const __nv_bfloat16* __restrict__ gate_out,
    const __nv_bfloat16* __restrict__ up_out,
    const uint8_t* __restrict__ sm_bytes,
    const uint8_t* __restrict__ exp_blob,
    const unsigned long long* __restrict__ tile_offsets,
    const uint32_t* __restrict__ d_tans_table,
    __nv_bfloat16* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int m_base = blockIdx.y * 4u;
    if (m_base >= M || N == 0u || K == 0u || (K & 31u) != 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    alignas(16) __shared__ uint32_t s_tans[qtip_tans::TANS_TABLE_LEN];
    alignas(16) __shared__ uint32_t s_tiles[tans_bf16_detail::GEMV_WARPS_PER_BLOCK][tans_bf16_detail::GEMV_STAGE_WORDS];

    tans_bf16_detail::tans_load_table_64t(d_tans_table, s_tans, tid);
    __syncthreads();

    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int num_row_tiles = (N + tans_bf16_detail::TANS_BF16_TILE_ROWS - 1u) >> 2;
    const unsigned int num_k_tiles = (K + tans_bf16_detail::TANS_BF16_TILE_K - 1u) >> 11;
    const unsigned int rt = blockIdx.x * tans_bf16_detail::GEMV_WARPS_PER_BLOCK + wid;
    if (rt >= num_row_tiles) {
        return;
    }

    const unsigned int m_len = (M - m_base < 4u) ? (M - m_base) : 4u;
    if (m_len == 4u) {
        tans_bf16_detail::tans_bf16_gemv_silu_mtile_core<4>(
            gate_out, up_out, sm_bytes, exp_blob, tile_offsets, s_tans, s_tiles[wid], C, m_base, N, K, rt, num_k_tiles, lane
        );
    } else if (m_len == 3u) {
        tans_bf16_detail::tans_bf16_gemv_silu_mtile_core<3>(
            gate_out, up_out, sm_bytes, exp_blob, tile_offsets, s_tans, s_tiles[wid], C, m_base, N, K, rt, num_k_tiles, lane
        );
    } else if (m_len == 2u) {
        tans_bf16_detail::tans_bf16_gemv_silu_mtile_core<2>(
            gate_out, up_out, sm_bytes, exp_blob, tile_offsets, s_tans, s_tiles[wid], C, m_base, N, K, rt, num_k_tiles, lane
        );
    } else {
        tans_bf16_detail::tans_bf16_gemv_silu_mtile_core<1>(
            gate_out, up_out, sm_bytes, exp_blob, tile_offsets, s_tans, s_tiles[wid], C, m_base, N, K, rt, num_k_tiles, lane
        );
    }
}
