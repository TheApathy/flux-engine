// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared 32-Lane Warp-Parallel tANS Device Decoder Header (Theorem #9):
//   - Table size L = 2048 (R = 11, 8 KB SMEM LUT `uint32_t s_tans[2048]`).
//   - Entry encoding: (sym & 0xFF) | ((nb_bits & 0xFF) << 8) | ((next_base & 0xFFFF) << 16)
//     where 0 <= state, next_base < 2048 and 0 <= nb_bits <= 11.
//   - Per-tile 128-byte header:
//       bytes  0..64  : uint16_t init_state[32] (in 0..2048)
//       bytes 64..128 : uint16_t lane_byte_offsets[32] (relative to tile_base + 128)
//   - Alignment-safe 32-bit `SHF.R` (`__funnelshift_r`) LSB-first bit-reader;
//     requires >= 8 bytes zero tail padding at the end of compressed tensor.

#pragma once

#include <stdint.h>

namespace qtip_tans {

static constexpr uint32_t TANS_TABLE_LEN = 2048u;
static constexpr uint32_t TANS_HEADER_BYTES = 128u;

struct TansLaneReader {
    const uint32_t* p32;
    uint32_t cur_w;
    uint32_t next_w;
    uint32_t bit_off;
    uint32_t state;
};

__device__ __forceinline__ void tans_load_table_256t(
    const uint32_t* __restrict__ d_tans_table,
    uint32_t* __restrict__ s_tans,
    int tid
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_tans[tid + i * 256] = d_tans_table[tid + i * 256];
    }
}

__device__ __forceinline__ void tans_load_table_128t(
    const uint32_t* __restrict__ d_tans_table,
    uint32_t* __restrict__ s_tans,
    int tid
) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_tans[tid + i * 128] = d_tans_table[tid + i * 128];
    }
}

__device__ __forceinline__ TansLaneReader tans_init_lane_reader(
    const uint8_t* __restrict__ tile_base,
    int lane
) {
    const uint32_t init_st = (static_cast<uint32_t>(tile_base[2 * lane]) |
                              (static_cast<uint32_t>(tile_base[2 * lane + 1]) << 8)) & 0x7FFu;
    const uint32_t lane_off = static_cast<uint32_t>(tile_base[64 + 2 * lane]) |
                              (static_cast<uint32_t>(tile_base[64 + 2 * lane + 1]) << 8);
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(tile_base + TANS_HEADER_BYTES + lane_off);
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(raw_addr & ~static_cast<uintptr_t>(3u));
    const uint32_t bit_off = static_cast<uint32_t>(raw_addr & 3u) * 8u;

    TansLaneReader r;
    r.cur_w = p32[0];
    r.next_w = p32[1];
    r.p32 = p32 + 2;
    r.bit_off = bit_off;
    r.state = init_st;
    return r;
}

__device__ __forceinline__ uint8_t tans_decode_sym(
    TansLaneReader& r,
    const uint32_t* __restrict__ s_tans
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
        r.next_w = *(r.p32++);
    }
    return sym;
}

// Decode `BYTES_PER_LANE` (= 2 * BITS_X2, always even) consecutive bytes for this lane
// directly into `dst_burst_bytes + lane * BYTES_PER_LANE` in SMEM (`s_B[wid]`).
template <int BYTES_PER_LANE>
__device__ __forceinline__ void tans_decode_burst_to_smem(
    TansLaneReader& r,
    const uint32_t* __restrict__ s_tans,
    uint8_t* __restrict__ dst_burst_bytes,
    int lane
) {
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst_burst_bytes) + lane * (BYTES_PER_LANE >> 1);
    #pragma unroll
    for (int j = 0; j < (BYTES_PER_LANE >> 1); ++j) {
        const uint8_t b0 = tans_decode_sym(r, s_tans);
        const uint8_t b1 = tans_decode_sym(r, s_tans);
        dst16[j] = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    }
}

} // namespace qtip_tans
