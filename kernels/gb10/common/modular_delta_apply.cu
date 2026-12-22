// SPDX-License-Identifier: AGPL-3.0-only

// Bit-exact lossless multi-variant hot-swap kernels over Z_{2^b} (u4, u8, bf16).
//
// Matches `atlas_quant::proof_codecs::{ord_u4, unord_u4, ord_u8, unord_u8,
// ord_bf16, unord_bf16}` and ZigZag decoding BIT-FOR-BIT across every bit
// pattern (including signed zeros, subnormals, infinities, and all NaN payloads).
//
// Direction semantics:
//   - direction >= 0 (Apply): out = unord((ord(base) + unzigzag(zz_delta)) mod 2^b)
//   - direction <  0 (Undo):  out = unord((ord(base) - unzigzag(zz_delta)) mod 2^b)
//
// Aliasing & alignment contracts:
//   - In-place aliasing (`out == base`, or even `out == zz_delta`) is safe and
//     race-free: each thread reads its inputs into registers before storing, and
//     vectorized/tail regions are strictly disjoint.
//   - When all three pointers are 16-byte aligned, executes a `uint4` (128-bit)
//     SWAR fast path (32 u4 nibbles / 16 u8 / 8 bf16 per thread per iteration)
//     followed by a scalar tail for non-multiple sizes.
//   - Unaligned pointers automatically fall back to the bit-identical scalar
//     grid-stride loop with zero misaligned accesses.

#include <stdint.h>

namespace {

// ---------------------------------------------------------------------------
// 4-bit packed NVFP4 E2M1 nibbles (2 nibbles per byte, Z_16)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint8_t ord_u4_nibble(uint8_t n) {
    n &= 0x0Fu;
    return (n & 0x08u) ? static_cast<uint8_t>((~n) & 0x0Fu)
                       : static_cast<uint8_t>(n ^ 0x08u);
}

__device__ __forceinline__ uint8_t unord_u4_nibble(uint8_t o) {
    o &= 0x0Fu;
    return (o & 0x08u) ? static_cast<uint8_t>(o ^ 0x08u)
                       : static_cast<uint8_t>((~o) & 0x0Fu);
}

__device__ __forceinline__ uint8_t zigzag_decode_u4_nibble(uint8_t z) {
    z &= 0x0Fu;
    uint8_t half = z >> 1;
    uint8_t neg = static_cast<uint8_t>(-static_cast<int32_t>(z & 1u)) & 0x0Fu;
    return static_cast<uint8_t>((half ^ neg) & 0x0Fu);
}

__device__ __forceinline__ uint8_t apply_u4_byte(
    uint8_t base_b,
    uint8_t zz_b,
    int32_t direction
) {
    uint8_t o_lo = ord_u4_nibble(base_b & 0x0Fu);
    uint8_t o_hi = ord_u4_nibble(base_b >> 4);
    uint8_t d_lo = zigzag_decode_u4_nibble(zz_b & 0x0Fu);
    uint8_t d_hi = zigzag_decode_u4_nibble(zz_b >> 4);
    uint8_t r_lo;
    uint8_t r_hi;
    if (direction >= 0) {
        r_lo = static_cast<uint8_t>((o_lo + d_lo) & 0x0Fu);
        r_hi = static_cast<uint8_t>((o_hi + d_hi) & 0x0Fu);
    } else {
        r_lo = static_cast<uint8_t>((o_lo - d_lo) & 0x0Fu);
        r_hi = static_cast<uint8_t>((o_hi - d_hi) & 0x0Fu);
    }
    return static_cast<uint8_t>(
        unord_u4_nibble(r_lo) | (unord_u4_nibble(r_hi) << 4)
    );
}

__device__ __forceinline__ uint32_t apply_u4_word(
    uint32_t base_w,
    uint32_t zz_w,
    int32_t direction
) {
    // Order-preserving bijection over 8 packed 4-bit nibbles in parallel.
    uint32_t s_ord = base_w & 0x88888888u;
    uint32_t ord_w = base_w ^ (0x88888888u | (s_ord - (s_ord >> 3)));

    // ZigZag decode over 8 packed 4-bit nibbles in parallel.
    uint32_t lsb = zz_w & 0x11111111u;
    uint32_t diff_w = ((zz_w >> 1) & 0x77777777u) ^ (lsb * 0x0Fu);

    // Nibble-wise modular add/sub mod 16 with zero cross-nibble carry/borrow.
    uint32_t res_w;
    if (direction >= 0) {
        res_w = ((ord_w & 0x77777777u) + (diff_w & 0x77777777u))
                ^ ((ord_w ^ diff_w) & 0x88888888u);
    } else {
        res_w = ((ord_w | 0x88888888u) - (diff_w & 0x77777777u))
                ^ (~(ord_w ^ diff_w) & 0x88888888u);
    }

    // Exact inverse bijection unord_u4 across all 8 nibbles.
    uint32_t s_unord = (~res_w) & 0x88888888u;
    return res_w ^ (0x88888888u | (s_unord - (s_unord >> 3)));
}

// ---------------------------------------------------------------------------
// 8-bit FP8 weights (Z_256)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint8_t ord_u8_byte(uint8_t x) {
    return (x & 0x80u) ? static_cast<uint8_t>(~x)
                       : static_cast<uint8_t>(x ^ 0x80u);
}

__device__ __forceinline__ uint8_t unord_u8_byte(uint8_t o) {
    return (o & 0x80u) ? static_cast<uint8_t>(o ^ 0x80u)
                       : static_cast<uint8_t>(~o);
}

__device__ __forceinline__ uint8_t zigzag_decode_u8_byte(uint8_t z) {
    return static_cast<uint8_t>((z >> 1) ^ static_cast<uint8_t>(-static_cast<int32_t>(z & 1u)));
}

__device__ __forceinline__ uint8_t apply_u8_byte(
    uint8_t base_b,
    uint8_t zz_b,
    int32_t direction
) {
    uint8_t o = ord_u8_byte(base_b);
    uint8_t d = zigzag_decode_u8_byte(zz_b);
    uint8_t r = (direction >= 0) ? static_cast<uint8_t>(o + d)
                                 : static_cast<uint8_t>(o - d);
    return unord_u8_byte(r);
}

__device__ __forceinline__ uint32_t apply_u8_word(
    uint32_t base_w,
    uint32_t zz_w,
    int32_t direction
) {
    uint32_t s_ord = base_w & 0x80808080u;
    uint32_t ord_w = base_w ^ (0x80808080u | (s_ord - (s_ord >> 7)));

    uint32_t lsb = zz_w & 0x01010101u;
    uint32_t diff_w = ((zz_w >> 1) & 0x7F7F7F7Fu) ^ (lsb * 0xFFu);

    uint32_t res_w;
    if (direction >= 0) {
        res_w = ((ord_w & 0x7F7F7F7Fu) + (diff_w & 0x7F7F7F7Fu))
                ^ ((ord_w ^ diff_w) & 0x80808080u);
    } else {
        res_w = ((ord_w | 0x80808080u) - (diff_w & 0x7F7F7F7Fu))
                ^ (~(ord_w ^ diff_w) & 0x80808080u);
    }

    uint32_t s_unord = (~res_w) & 0x80808080u;
    return res_w ^ (0x80808080u | (s_unord - (s_unord >> 7)));
}

// ---------------------------------------------------------------------------
// 16-bit BF16 weights (Z_65536)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint16_t ord_bf16_u16(uint16_t x) {
    return (x & 0x8000u) ? static_cast<uint16_t>(~x)
                         : static_cast<uint16_t>(x ^ 0x8000u);
}

__device__ __forceinline__ uint16_t unord_bf16_u16(uint16_t o) {
    return (o & 0x8000u) ? static_cast<uint16_t>(o ^ 0x8000u)
                         : static_cast<uint16_t>(~o);
}

__device__ __forceinline__ uint16_t zigzag_decode_u16_lane(uint16_t z) {
    return static_cast<uint16_t>((z >> 1) ^ static_cast<uint16_t>(-static_cast<int32_t>(z & 1u)));
}

__device__ __forceinline__ uint16_t apply_bf16_u16(
    uint16_t base_h,
    uint16_t zz_h,
    int32_t direction
) {
    uint16_t o = ord_bf16_u16(base_h);
    uint16_t d = zigzag_decode_u16_lane(zz_h);
    uint16_t r = (direction >= 0) ? static_cast<uint16_t>(o + d)
                                  : static_cast<uint16_t>(o - d);
    return unord_bf16_u16(r);
}

__device__ __forceinline__ uint32_t apply_bf16_word(
    uint32_t base_w,
    uint32_t zz_w,
    int32_t direction
) {
    uint32_t s_ord = base_w & 0x80008000u;
    uint32_t ord_w = base_w ^ (0x80008000u | (s_ord - (s_ord >> 15)));

    uint32_t lsb = zz_w & 0x00010001u;
    uint32_t diff_w = ((zz_w >> 1) & 0x7FFF7FFFu) ^ (lsb * 0xFFFFu);

    uint32_t res_w;
    if (direction >= 0) {
        res_w = ((ord_w & 0x7FFF7FFFu) + (diff_w & 0x7FFF7FFFu))
                ^ ((ord_w ^ diff_w) & 0x80008000u);
    } else {
        res_w = ((ord_w | 0x80008000u) - (diff_w & 0x7FFF7FFFu))
                ^ (~(ord_w ^ diff_w) & 0x80008000u);
    }

    uint32_t s_unord = (~res_w) & 0x80008000u;
    return res_w ^ (0x80008000u | (s_unord - (s_unord >> 15)));
}

__device__ __forceinline__ bool is_aligned_16(
    const void* a,
    const void* b,
    const void* c
) {
    uintptr_t mask = reinterpret_cast<uintptr_t>(a)
                     | reinterpret_cast<uintptr_t>(b)
                     | reinterpret_cast<uintptr_t>(c);
    return (mask & 15u) == 0u;
}

} // namespace

// ---------------------------------------------------------------------------
// Exported C ABI kernels
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(256) void modular_delta_apply_u4(
    const uint8_t* base_packed,
    const uint8_t* zz_delta_packed,
    uint8_t* out_packed,
    uint64_t num_bytes,
    int32_t direction
) {
    if (num_bytes == 0u) {
        return;
    }

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    if (is_aligned_16(base_packed, zz_delta_packed, out_packed)) {
        const uint64_t vec_count = num_bytes >> 4;
        const uint4* base_v = reinterpret_cast<const uint4*>(base_packed);
        const uint4* zz_v = reinterpret_cast<const uint4*>(zz_delta_packed);
        uint4* out_v = reinterpret_cast<uint4*>(out_packed);

        for (uint64_t i = tid; i < vec_count; i += stride) {
            const uint4 bv = base_v[i];
            const uint4 zv = zz_v[i];
            uint4 rv;
            rv.x = apply_u4_word(bv.x, zv.x, direction);
            rv.y = apply_u4_word(bv.y, zv.y, direction);
            rv.z = apply_u4_word(bv.z, zv.z, direction);
            rv.w = apply_u4_word(bv.w, zv.w, direction);
            out_v[i] = rv;
        }

        const uint64_t tail_base = vec_count << 4;
        for (uint64_t i = tail_base + tid; i < num_bytes; i += stride) {
            out_packed[i] = apply_u4_byte(base_packed[i], zz_delta_packed[i], direction);
        }
    } else {
        for (uint64_t i = tid; i < num_bytes; i += stride) {
            out_packed[i] = apply_u4_byte(base_packed[i], zz_delta_packed[i], direction);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void modular_delta_apply_u8(
    const uint8_t* base_u8,
    const uint8_t* zz_delta_u8,
    uint8_t* out_u8,
    uint64_t num_elems,
    int32_t direction
) {
    if (num_elems == 0u) {
        return;
    }

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    if (is_aligned_16(base_u8, zz_delta_u8, out_u8)) {
        const uint64_t vec_count = num_elems >> 4;
        const uint4* base_v = reinterpret_cast<const uint4*>(base_u8);
        const uint4* zz_v = reinterpret_cast<const uint4*>(zz_delta_u8);
        uint4* out_v = reinterpret_cast<uint4*>(out_u8);

        for (uint64_t i = tid; i < vec_count; i += stride) {
            const uint4 bv = base_v[i];
            const uint4 zv = zz_v[i];
            uint4 rv;
            rv.x = apply_u8_word(bv.x, zv.x, direction);
            rv.y = apply_u8_word(bv.y, zv.y, direction);
            rv.z = apply_u8_word(bv.z, zv.z, direction);
            rv.w = apply_u8_word(bv.w, zv.w, direction);
            out_v[i] = rv;
        }

        const uint64_t tail_base = vec_count << 4;
        for (uint64_t i = tail_base + tid; i < num_elems; i += stride) {
            out_u8[i] = apply_u8_byte(base_u8[i], zz_delta_u8[i], direction);
        }
    } else {
        for (uint64_t i = tid; i < num_elems; i += stride) {
            out_u8[i] = apply_u8_byte(base_u8[i], zz_delta_u8[i], direction);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void modular_delta_apply_bf16(
    const uint16_t* base_bf16,
    const uint16_t* zz_delta_bf16,
    uint16_t* out_bf16,
    uint64_t num_elems,
    int32_t direction
) {
    if (num_elems == 0u) {
        return;
    }

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    if (is_aligned_16(base_bf16, zz_delta_bf16, out_bf16)) {
        const uint64_t vec_count = num_elems >> 3;
        const uint4* base_v = reinterpret_cast<const uint4*>(base_bf16);
        const uint4* zz_v = reinterpret_cast<const uint4*>(zz_delta_bf16);
        uint4* out_v = reinterpret_cast<uint4*>(out_bf16);

        for (uint64_t i = tid; i < vec_count; i += stride) {
            const uint4 bv = base_v[i];
            const uint4 zv = zz_v[i];
            uint4 rv;
            rv.x = apply_bf16_word(bv.x, zv.x, direction);
            rv.y = apply_bf16_word(bv.y, zv.y, direction);
            rv.z = apply_bf16_word(bv.z, zv.z, direction);
            rv.w = apply_bf16_word(bv.w, zv.w, direction);
            out_v[i] = rv;
        }

        const uint64_t tail_base = vec_count << 3;
        for (uint64_t i = tail_base + tid; i < num_elems; i += stride) {
            out_bf16[i] = apply_bf16_u16(base_bf16[i], zz_delta_bf16[i], direction);
        }
    } else {
        for (uint64_t i = tid; i < num_elems; i += stride) {
            out_bf16[i] = apply_bf16_u16(base_bf16[i], zz_delta_bf16[i], direction);
        }
    }
}
