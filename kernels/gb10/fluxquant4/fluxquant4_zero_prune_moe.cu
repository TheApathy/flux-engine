// SPDX-License-Identifier: AGPL-3.0-only
//
// Flux Engine — Wave-4 Track 4: Unified Zero-Pruning Matrix-Gauge `FluxQuant-4`
// Linear-Space MoE Tensor Core Kernels (`sm_121a` NVIDIA GB10 / DGX Spark).
//
// Executes the unified zero-pruning linear-space MoE equation:
//   y = w_route * Q_out^T (gamma_e * B_c * (Q_in x) + ΔW_e * (Q_in x) + L_e * (R_e * (Q_in x)))
//
// across BOTH single-Spark (`119.21 GiB` UMA) flagship profiles:
//   - Profile A (`GLM-5.3-Flash`, `320B` @ `~2.65-2.75 bpw`, `-40%` True 4-Bit):
//     `fq4_zero_prune_dfloat4_moe_sm121` — `4 KB` E2M1 + `2 KB` UE4M3-delta `smem` LUTs,
//     32-lane warp-striped `DFloat4` decode, `O(r)` `smem` FP8 `EoRA`, in-register `Q_out^T`.
//   - Profile B (`DeepSeek-V4.1-Flash`, `~545B` @ `~1.52-1.62 bpw`, Variable-Rate `E8-NVFP4`):
//     `fq4_zero_prune_vre8_moe_sm121` — `8 KB` 12-bit prefix LUT + `6 KB` pre-decoded
//     `Hot-1536` `E2M1x8` table + L2-constant `C_65536` Gosset lattice tail, decoding
//     every 8-vector in a SINGLE 32-bit `SHF.R.U32` peek straight to `uint32_t` (`8 x E2M1`)
//     for native `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` + `O(r)` `EoRA` + `Q_out^T`.
//
// Architectural Invariants:
//   - `0` bytes global DRAM decompression workspace (`B_c + ΔW_e + L_e R_e` NEVER materialized).
//   - `0` bytes stack frame, `0` spill stores, `0` spill loads on `sm_121a`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace fq4_zp {

constexpr uint32_t M_TILE             = 16u;
constexpr uint32_t CTA_BN             = 128u;  // Exact 128-channel block for fused `Q_out^T` (`H_128^T`)!
constexpr uint32_t WARP_N             = 16u;
constexpr uint32_t MMA_K              = 64u;
constexpr uint32_t MAX_TILE_K         = 1024u;
constexpr uint32_t MAX_EORA_RANK      = 32u;

// Profile A (`DFloat4`) constants
constexpr uint32_t DF4_WARPS          = 2u;
constexpr uint32_t DF4_THREADS        = DF4_WARPS * 32u; // 64 threads, 4 sub_n passes x 32 = 128 N-rows
constexpr uint32_t DF4_E2M1_LUT_LEN   = 2048u;
constexpr uint32_t SCALE_LUT_LEN      = 1024u;
constexpr uint32_t DF4_MAX_TILE_WORDS = 3140u;

// Profile B (`VR-E8-NVFP4`) constants
constexpr uint32_t VRE8_WARPS          = 4u;
constexpr uint32_t VRE8_THREADS        = VRE8_WARPS * 32u; // 128 threads, 2 sub_n passes x 64 = 128 N-rows
constexpr uint32_t VRE8_LUT_LEN        = 4096u;
constexpr uint32_t VRE8_HOT_SYMBOLS    = 1536u;
constexpr uint32_t VRE8_MAX_TILE_WORDS = 1544u;

// Gosset `E_8 cap E2M1^8` compact codebook constants (`e8_nvfp4.rs`)
constexpr uint32_t E8_NUM_BUCKETS      = 3954u;
constexpr uint32_t E8_DIRECT_OFFSET    = E8_NUM_BUCKETS * 16u; // 63,264

// 1 / sqrt(128.0)
constexpr float INV_SQRT_128           = 0.08838834764831844656f;

// Binary-identical to `atlas_quant::dfloat4::DFloat4WarpTileHeader` (`72` bytes).
struct __align__(4) WarpTileHeader {
    uint32_t word_offset;
    uint16_t word_count;
    uint16_t k_steps;
    uint16_t lane_byte_offsets[32];
};

// Profile A CTA Shared Memory (`33,312 B` -> 3 CTAs/SM on GB10 `sm_121a`).
struct __align__(16) ProfileASmem {
    uint16_t e2m1_lut[DF4_E2M1_LUT_LEN];
    uint16_t scale_lut[SCALE_LUT_LEN];
    float    smem_z[M_TILE][MAX_EORA_RANK];
    union {
        uint32_t tile_words[DF4_WARPS][DF4_MAX_TILE_WORDS];
        float    epilogue_y[M_TILE][CTA_BN];
    } ws;
};

// Profile B CTA Shared Memory (`43,136 B` -> 2 CTAs/SM on GB10 `sm_121a`).
struct __align__(16) ProfileBSmem {
    uint16_t vr_e8_lut[VRE8_LUT_LEN];
    uint32_t hot_e8_u32[VRE8_HOT_SYMBOLS];
    uint16_t scale_lut[SCALE_LUT_LEN];
    float    smem_z[M_TILE][MAX_EORA_RANK];
    union {
        uint32_t tile_words[VRE8_WARPS][VRE8_MAX_TILE_WORDS];
        float    epilogue_y[M_TILE][CTA_BN];
    } ws;
};

__device__ __forceinline__ uint32_t canon_e2m1_u32(uint32_t w) {
    const uint32_t m = w & 0x77777777u;
    return w & ((m + 0x77777777u) | 0x77777777u);
}

__device__ __forceinline__ uint4 canon_e2m1_u4(uint4 v) {
    return make_uint4(
        canon_e2m1_u32(v.x),
        canon_e2m1_u32(v.y),
        canon_e2m1_u32(v.z),
        canon_e2m1_u32(v.w));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return bits;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_bits(float x0, float x1) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(x0), "f"(x1));
    return out;
}

__device__ __forceinline__ unsigned long long l2_evict_first_policy() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint32_t ldg_ef_u32(const uint32_t* ptr, unsigned long long pol) {
    uint32_t v;
    asm volatile("ld.global.cs.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 ldg_nc_128(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldg_nc_32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ldg_nc_16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ue4m3_to_f32_dev(uint32_t b) {
    const uint32_t u = b & 0x7fu;
    if (u == 0x7fu) return 0.0f;
    uint32_t h2;
    const uint16_t pair = static_cast<uint16_t>(u);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint8_t b) {
    if ((b & 0x7fu) == 0x7fu) return 0.0f;
    uint32_t h2;
    const uint16_t pair = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ void decode_fp8x4_to_f32(
    uint32_t packed4, float& f0, float& f1, float& f2, float& f3
) {
    uint32_t h01, h23;
    asm("{ .reg .b16 lo, hi;\n"
        "  mov.b32 {lo, hi}, %2;\n"
        "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, hi; }\n"
        : "=r"(h01), "=r"(h23)
        : "r"(packed4));
    const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    f0 = ((packed4 & 0x7fu) == 0x7fu) ? 0.0f : p01.x;
    f1 = (((packed4 >> 8) & 0x7fu) == 0x7fu) ? 0.0f : p01.y;
    f2 = (((packed4 >> 16) & 0x7fu) == 0x7fu) ? 0.0f : p23.x;
    f3 = (((packed4 >> 24) & 0x7fu) == 0x7fu) ? 0.0f : p23.y;
}

// Branchless 7-stage normalized `H_128 / sqrt(128)` butterfly across 32 warp lanes (`float v[4]`/lane).
// Exact bit-order match to `BlockHadamardGauge` (`0` shared memory, `0` barriers, `5` warp shuffles).
__device__ __forceinline__ void warp_fwht128_f32x4(float (&v)[4], uint32_t lane) {
    // Stage h = 1 (intra-lane)
    {
        const float a0 = v[0] + v[1];
        const float a1 = v[0] - v[1];
        const float a2 = v[2] + v[3];
        const float a3 = v[2] - v[3];
        // Stage h = 2 (intra-lane)
        v[0] = a0 + a2;
        v[2] = a0 - a2;
        v[1] = a1 + a3;
        v[3] = a1 - a3;
    }
    // Stages h = 4, 8, 16, 32, 64 (`lane_mask = 1, 2, 4, 8, 16`)
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        const uint32_t mask = 1u << step;
        const float s = ((lane & mask) != 0u) ? -1.0f : 1.0f;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v[0], mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v[1], mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v[2], mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v[3], mask);
        v[0] = __fmaf_rn(s, v[0], p0);
        v[1] = __fmaf_rn(s, v[1], p1);
        v[2] = __fmaf_rn(s, v[2], p2);
        v[3] = __fmaf_rn(s, v[3], p3);
    }
    v[0] *= INV_SQRT_128;
    v[1] *= INV_SQRT_128;
    v[2] *= INV_SQRT_128;
    v[3] *= INV_SQRT_128;
}

__device__ __forceinline__ void apply_sign_mask4(float (&v)[4], uint32_t nibble_mask) {
    if ((nibble_mask & 1u) != 0u) v[0] = -v[0];
    if ((nibble_mask & 2u) != 0u) v[1] = -v[1];
    if ((nibble_mask & 4u) != 0u) v[2] = -v[2];
    if ((nibble_mask & 8u) != 0u) v[3] = -v[3];
}

// 1-cycle `SHF.R.U32` 32-bit bitstream window peek from 4B-aligned `smem`.
__device__ __forceinline__ uint32_t peek32_smem(const uint32_t* s_words, uint32_t bit_cursor) {
    const uint32_t w_idx = bit_cursor >> 5;
    return __funnelshift_r(s_words[w_idx], s_words[w_idx + 1u], bit_cursor);
}

// Decodes 4 modal-base delta `UE4M3` scale bytes into one packed `sfb` `uint32_t`.
__device__ __forceinline__ uint32_t decode_scale_sfb(
    const uint32_t* s_words,
    uint32_t& bit_cursor,
    const uint16_t* s_scale_lut,
    uint32_t row_base
) {
    uint32_t win0 = peek32_smem(s_words, bit_cursor);
    const uint32_t e0 = s_scale_lut[win0 & 0x3FFu];
    const uint32_t l0 = e0 >> 8;
    win0 >>= l0;
    const uint32_t e1 = s_scale_lut[win0 & 0x3FFu];
    bit_cursor += l0 + (e1 >> 8);

    uint32_t win1 = peek32_smem(s_words, bit_cursor);
    const uint32_t e2 = s_scale_lut[win1 & 0x3FFu];
    const uint32_t l2 = e2 >> 8;
    win1 >>= l2;
    const uint32_t e3 = s_scale_lut[win1 & 0x3FFu];
    bit_cursor += l2 + (e3 >> 8);

    const uint32_t b0 = (row_base + (e0 & 0xFFu)) & 0x7Fu;
    const uint32_t b1 = (row_base + (e1 & 0xFFu)) & 0x7Fu;
    const uint32_t b2 = (row_base + (e2 & 0xFFu)) & 0x7Fu;
    const uint32_t b3 = (row_base + (e3 & 0xFFu)) & 0x7Fu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Profile A (`DFloat4`): decodes `8 x E2M1` nibbles (`uint32_t`) from `4 KB` `smem` LUT.
__device__ __forceinline__ uint32_t decode_df4_e2m1x8(
    const uint32_t* s_words,
    uint32_t& bit_cursor,
    const uint16_t* s_e2m1_lut
) {
    uint32_t win0 = peek32_smem(s_words, bit_cursor);
    const uint32_t e0 = s_e2m1_lut[win0 & 0x7FFu];
    const uint32_t l0 = e0 >> 8;
    win0 >>= l0;
    const uint32_t e1 = s_e2m1_lut[win0 & 0x7FFu];
    bit_cursor += l0 + (e1 >> 8);

    uint32_t win1 = peek32_smem(s_words, bit_cursor);
    const uint32_t e2 = s_e2m1_lut[win1 & 0x7FFu];
    const uint32_t l2 = e2 >> 8;
    win1 >>= l2;
    const uint32_t e3 = s_e2m1_lut[win1 & 0x7FFu];
    bit_cursor += l2 + (e3 >> 8);

    const uint32_t lo16 = (e0 & 0xFFu) | ((e1 & 0xFFu) << 8);
    const uint32_t hi16 = (e2 & 0xFFu) | ((e3 & 0xFFu) << 8);
    return lo16 | (hi16 << 16);
}

// L2-constant Gosset `E_8 cap E2M1^8` tail unpacker (`0` FP16 ops).
__device__ __forceinline__ uint32_t decode_e8_tail_code(
    uint32_t code,
    const uint32_t* __restrict__ g_cb_base,
    const uint16_t* __restrict__ g_cb_meta,
    const uint32_t* __restrict__ g_cb_direct
) {
    if (code >= E8_DIRECT_OFFSET) {
        return ldg_nc_32(g_cb_direct + (code - E8_DIRECT_OFFSET));
    }
    const uint32_t b = code >> 4;
    const uint32_t sub = code & 15u;
    const uint32_t base = ldg_nc_32(g_cb_base + b);
    const uint32_t meta = static_cast<uint32_t>(ldg_nc_16(g_cb_meta + b));

    uint32_t flip = ((sub & 1u) << 3) << ((meta & 7u) << 2);
    flip |= ((sub & 2u) << 2) << (((meta >> 3) & 7u) << 2);
    flip |= ((sub & 4u) << 1) << (((meta >> 6) & 7u) << 2);
    flip |= (sub & 8u) << (((meta >> 9) & 7u) << 2);
    const uint32_t par = (static_cast<uint32_t>(__popc(sub)) & (meta >> 12)) << 31;
    return base ^ flip ^ par;
}

// Profile B (`VR-E8-NVFP4`): decodes one Gosset `E_8 cap E2M1^8` 8-vector straight to `uint32_t`
// (`8 x E2M1` nibbles) in a SINGLE 32-bit `SHF.R.U32` peek (`len + 7 <= 19 <= 32`)!
__device__ __forceinline__ uint32_t decode_vr_e8_e2m1x8(
    const uint32_t* s_words,
    uint32_t& bit_cursor,
    const uint16_t* s_vr_lut,
    const uint32_t* s_hot_u32,
    const uint32_t* __restrict__ g_cb_base,
    const uint16_t* __restrict__ g_cb_meta,
    const uint32_t* __restrict__ g_cb_direct
) {
    const uint32_t win = peek32_smem(s_words, bit_cursor);
    const uint32_t entry = s_vr_lut[win & 0xFFFu];
    const uint32_t len = entry >> 12;
    const uint32_t sym = entry & 0x0FFFu;
    if (sym < VRE8_HOT_SYMBOLS) {
        bit_cursor += len;
        return s_hot_u32[sym];
    }
    const uint32_t suf7 = (win >> len) & 0x7Fu;
    bit_cursor += len + 7u;
    const uint32_t code16 = ((sym - VRE8_HOT_SYMBOLS) << 7) | suf7;
    return decode_e8_tail_code(code16, g_cb_base, g_cb_meta, g_cb_direct);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
__device__ __forceinline__ void quad_transpose_k64(
    uint4 v,
    bool p1,
    bool p2,
    uint32_t& c0,
    uint32_t& c1
) {
    const uint32_t e0 = p1 ? v.x : v.y;
    const uint32_t e1 = p1 ? v.z : v.w;
    const uint32_t k0 = p1 ? v.y : v.x;
    const uint32_t k1 = p1 ? v.w : v.z;
    const uint32_t r0 = __shfl_xor_sync(0xFFFFFFFFu, e0, 1);
    const uint32_t r1 = __shfl_xor_sync(0xFFFFFFFFu, e1, 1);
    const uint32_t t00 = p1 ? r0 : k0;
    const uint32_t t10 = p1 ? k0 : r0;
    const uint32_t t01 = p1 ? r1 : k1;
    const uint32_t t11 = p1 ? k1 : r1;

    const uint32_t s0 = p2 ? t00 : t01;
    const uint32_t s1 = p2 ? t10 : t11;
    const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
    c0 = p2 ? q0 : t00;
    c1 = p2 ? q1 : t10;
}

__device__ __forceinline__ void mma_m16n8k64(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},"
        "{%14},{%15,%16},{%17},{%18,%19};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]),
          "r"(sfa), "h"((unsigned short)0), "h"((unsigned short)0),
          "r"(sfb), "h"((unsigned short)0), "h"((unsigned short)0));
}

__device__ __forceinline__ uint16_t cvt_f32x4_to_e2m1x4(
    float x0, float x1, float x2, float x3
) {
    uint16_t out;
    asm volatile(
        "{\n"
        "  .reg .b8 b0, b1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  mov.b16 %0, {b0, b1};\n"
        "}\n"
        : "=h"(out)
        : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
    return out;
}
#endif

// Shared linear-space `FP8 E4M3` `EoRA` right-projection `smem_z[M_TILE][r_eff] = (X_rot_bf16 @ R_e^T) * R_scales`.
template <uint32_t NUM_WARPS>
__device__ __forceinline__ void compute_eora_smem_z(
    float (&smem_z)[M_TILE][MAX_EORA_RANK],
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    const uint8_t* __restrict__ EoRA_R_fp8,
    const float* __restrict__ EoRA_R_scales,
    uint32_t cta_m,
    uint32_t M,
    uint32_t K,
    uint32_t r_eff,
    uint32_t warp_id,
    uint32_t lane_id
) {
    if (r_eff == 0u || X_rot_bf16 == nullptr || EoRA_R_fp8 == nullptr || EoRA_R_scales == nullptr) {
        return;
    }
    for (uint32_t m_loc = warp_id; m_loc < M_TILE; m_loc += NUM_WARPS) {
        const uint32_t gm = cta_m + m_loc;
        for (uint32_t q = 0u; q < r_eff; ++q) {
            float partial = 0.0f;
            if (gm < M) {
                const __nv_bfloat16* x_row = X_rot_bf16 + static_cast<size_t>(gm) * K;
                const uint8_t* r_row = EoRA_R_fp8 + static_cast<size_t>(q) * K;
                for (uint32_t k4 = lane_id * 4u; k4 < K; k4 += 128u) {
                    const uint2 xb4 = *reinterpret_cast<const uint2*>(x_row + k4);
                    const uint32_t rf4 = *reinterpret_cast<const uint32_t*>(r_row + k4);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xb4);
                    const float2 xf01 = __bfloat1622float2(xb[0]);
                    const float2 xf23 = __bfloat1622float2(xb[1]);
                    float rf0, rf1, rf2, rf3;
                    decode_fp8x4_to_f32(rf4, rf0, rf1, rf2, rf3);
                    partial = __fmaf_rn(xf01.x, rf0, partial);
                    partial = __fmaf_rn(xf01.y, rf1, partial);
                    partial = __fmaf_rn(xf23.x, rf2, partial);
                    partial = __fmaf_rn(xf23.y, rf3, partial);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                partial += __shfl_down_sync(0xFFFFFFFFu, partial, off);
            }
            if (lane_id == 0u) {
                smem_z[m_loc][q] = partial * EoRA_R_scales[q];
            }
        }
    }
}

// Shared in-register 128-channel `Q_out^T` (`S_out * H_128^T`) epilogue & coalesced BF16 store.
template <uint32_t NUM_WARPS>
__device__ __forceinline__ void apply_q_out_epilogue_and_store(
    const float (&epilogue_y)[M_TILE][CTA_BN],
    const uint32_t* __restrict__ q_out_signs_u32,
    __nv_bfloat16* __restrict__ C_slot,
    float route_w,
    uint32_t cta_m,
    uint32_t cta_n,
    uint32_t M,
    uint32_t N,
    uint32_t enable_q_out,
    uint32_t warp_id,
    uint32_t lane_id
) {
    const uint32_t col_base = lane_id * 4u;
    const uint32_t gn_base = cta_n + col_base;
    uint32_t sign_nib = 0u;
    if (enable_q_out != 0u && q_out_signs_u32 != nullptr && gn_base < N) {
        const uint32_t word = q_out_signs_u32[gn_base >> 5];
        sign_nib = (word >> (gn_base & 31u)) & 0xFu;
    }

    for (uint32_t m_loc = warp_id; m_loc < M_TILE; m_loc += NUM_WARPS) {
        const uint32_t gm = cta_m + m_loc;
        if (gm >= M) continue;

        const float4 raw4 = *reinterpret_cast<const float4*>(&epilogue_y[m_loc][col_base]);
        float v[4] = {raw4.x, raw4.y, raw4.z, raw4.w};

        if (enable_q_out != 0u && (cta_n + CTA_BN) <= N) {
            warp_fwht128_f32x4(v, lane_id);
            apply_sign_mask4(v, sign_nib);
        }

        v[0] *= route_w;
        v[1] *= route_w;
        v[2] *= route_w;
        v[3] *= route_w;

        __nv_bfloat16* dst_row = C_slot + static_cast<size_t>(gm) * N;
        if (gn_base + 3u < N) {
            const uint32_t lo = f32x2_to_bf16x2_bits(v[0], v[1]);
            const uint32_t hi = f32x2_to_bf16x2_bits(v[2], v[3]);
            *reinterpret_cast<uint2*>(dst_row + gn_base) = make_uint2(lo, hi);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (gn_base + j < N) {
                    *reinterpret_cast<uint16_t*>(dst_row + gn_base + j) = f32_to_bf16_bits(v[j]);
                }
            }
        }
    }
}

} // namespace fq4_zp

// ============================================================================
// 1. `fq4_hadamard128_quant_nvfp4_sm121`
//
// Shared-Input Orthogonal Gauge Pre-Conditioner (`tilde_x = Q_in x`):
//   - Applies `S_in` + 7-stage `H_128 / sqrt(128)` entirely in registers (`0 B` smem!),
//   - Writes `X_rot_bf16 [M, K]` (optional, for router & `EoRA` `R_e (Q_in x)`),
//   - Quantizes `X_rot` per-16 on-chip into `X_rot_e2m1 [M, K/2]` + `X_rot_ue4m3 [M, K/16]`
//     via 2-shuffle quad reduction + hardware `cvt.rn.satfinite.e2m1x2.f32`!
//   - Grid: `(K / 128, M, 1)`, Block: `(128, 1, 1)` (`4` warps -> `4` token rows/CTA or `1` warp/block).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 6)
void fq4_hadamard128_quant_nvfp4_sm121(
    const __nv_bfloat16* __restrict__ X_in_bf16,       // [M, K]
    const uint32_t*      __restrict__ q_in_signs_u32,  // [K / 32] (nullable -> Identity signs)
    __nv_bfloat16*       __restrict__ X_rot_bf16,      // [M, K] (nullable)
    uint8_t*             __restrict__ X_rot_e2m1,      // [M, K / 2]
    uint8_t*             __restrict__ X_rot_ue4m3,     // [M, K / 16]
    float act_scale2,
    uint32_t M,
    uint32_t K
) {
    using namespace fq4_zp;
    if (M == 0u || K == 0u || (K & 127u) != 0u) return;

    const uint32_t warp_id = threadIdx.x >> 5;   // 0..3
    const uint32_t lane_id = threadIdx.x & 31u;  // 0..31
    const uint32_t gm = blockIdx.y * 4u + warp_id;
    const uint32_t k_blk = blockIdx.x * 128u;
    if (gm >= M || k_blk >= K) return;

    const uint32_t col = k_blk + lane_id * 4u;
    const uint2 raw_bf16x4 = *reinterpret_cast<const uint2*>(X_in_bf16 + static_cast<size_t>(gm) * K + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw_bf16x4);
    const float2 f01 = __bfloat1622float2(b2[0]);
    const float2 f23 = __bfloat1622float2(b2[1]);
    float v[4] = {f01.x, f01.y, f23.x, f23.y};

    if (q_in_signs_u32 != nullptr) {
        const uint32_t sword = q_in_signs_u32[col >> 5];
        apply_sign_mask4(v, (sword >> (col & 31u)) & 0xFu);
    }

    warp_fwht128_f32x4(v, lane_id);

    if (X_rot_bf16 != nullptr) {
        const uint32_t lo = f32x2_to_bf16x2_bits(v[0], v[1]);
        const uint32_t hi = f32x2_to_bf16x2_bits(v[2], v[3]);
        *reinterpret_cast<uint2*>(X_rot_bf16 + static_cast<size_t>(gm) * K + col) = make_uint2(lo, hi);
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // 4-lane quad (`16` elements) reduction for `UE4M3` block scale (`0` smem!).
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float inv_s2 = (act_scale2 > 0.0f) ? (1.0f / act_scale2) : 0.0f;
    const uint8_t s_byte = static_cast<uint8_t>(
        __nv_cvt_float_to_fp8((amax * (1.0f / 6.0f)) * inv_s2, __NV_SATFINITE, __NV_E4M3)
    ) & 0x7Fu;
    const float eff_s = act_scale2 * ue4m3_to_f32_dev(s_byte);
    const float inv_eff = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

    const uint16_t p4 = cvt_f32x4_to_e2m1x4(
        v[0] * inv_eff, v[1] * inv_eff, v[2] * inv_eff, v[3] * inv_eff
    );
    *reinterpret_cast<uint16_t*>(
        X_rot_e2m1 + static_cast<size_t>(gm) * (K >> 1) + (col >> 1)
    ) = p4;
    if ((lane_id & 3u) == 0u) {
        X_rot_ue4m3[static_cast<size_t>(gm) * (K >> 4) + (col >> 4)] = s_byte;
    }
#else
    (void)X_rot_e2m1; (void)X_rot_ue4m3; (void)act_scale2;
#endif
}

// ============================================================================
// 2. `fq4_zero_prune_dfloat4_moe_sm121` (Profile A — `GLM-5.3-Flash` `320B`)
//
// Unified Linear-Space Routed MoE Kernel (`-40%` True 4-Bit `DFloat4` + `FP8 EoRA` + `Q_out^T`):
//   y = w_route * Q_out^T (gamma_e B_c (Q_in x) + ΔW_e (Q_in x) + L_e (R_e (Q_in x)))
//   - Grid: `(ceil(N / 128), ceil(M / 16), num_active_experts)`
//   - Block: `(64, 1, 1)` (`2` warps, `3` CTAs/SM, `33,312 B` static `smem`, `0 B` DRAM workspace)
// ============================================================================
extern "C" __global__ __launch_bounds__(fq4_zp::DF4_THREADS, 3)
void fq4_zero_prune_dfloat4_moe_sm121(
    const uint8_t*                __restrict__ A_packed,             // [num_active, M, K/2] `Q_in x` E2M1
    const uint8_t*                __restrict__ A_scale,              // [num_active, M, K/16] `Q_in x` UE4M3
    const float*                  __restrict__ A_scale2,             // [num_active] (nullable -> 1.0f)
    const __nv_bfloat16*          __restrict__ X_rot_bf16,           // [num_active, M, K] `Q_in x` BF16 for EoRA
    const uint8_t*                __restrict__ B_bases_packed,       // [C, N, K/2] shared cluster NVFP4
    const uint8_t*                __restrict__ B_bases_scale,        // [C, N, K/16] shared cluster UE4M3
    const float*                  __restrict__ B_bases_scale2,       // [C]
    const uint16_t*               __restrict__ g_e2m1_lut,           // [2048] layer E2M1x2 Huffman LUT
    const uint16_t*               __restrict__ g_scale_lut,          // [1024] layer UE4M3-delta Huffman LUT
    const uint16_t*               __restrict__ expert_cluster_ids,   // [E]
    const float*                  __restrict__ expert_base_gains,    // [E] gamma_e
    const float*                  __restrict__ expert_delta_scale2,  // [E]
    const uint8_t*                __restrict__ expert_row_bases,     // [E, padded_N]
    const fq4_zp::WarpTileHeader* __restrict__ expert_tile_headers,  // [E, n_tiles * k_tiles]
    const uint32_t*               __restrict__ delta_bitstream_u32,  // Concatenated DFloat4 streams
    const uint64_t*               __restrict__ expert_word_bases,    // [E] (nullable -> 0)
    const uint8_t*                __restrict__ EoRA_L_fp8,           // [E, N, r] (nullable)
    const float*                  __restrict__ EoRA_L_scales,        // [E, N] (nullable)
    const uint8_t*                __restrict__ EoRA_R_fp8,           // [E, r, K] (nullable)
    const float*                  __restrict__ EoRA_R_scales,        // [E, r] (nullable)
    const uint32_t*               __restrict__ q_out_signs_u32,      // [N / 32] (nullable)
    const uint32_t*               __restrict__ active_expert_ids,    // [num_active] (nullable -> slot)
    const float*                  __restrict__ routing_weights,      // [num_active] (nullable -> 1.0f)
    __nv_bfloat16*                __restrict__ C_bf16,               // [num_active, M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t tile_k,
    uint32_t eora_rank,
    uint32_t enable_q_out
) {
    using namespace fq4_zp;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    if (tile_k == 0u || tile_k > MAX_TILE_K || (tile_k & 63u) != 0u) return;

    __shared__ ProfileASmem smem;

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t* g_e2m1_u32 = reinterpret_cast<const uint32_t*>(g_e2m1_lut);
    uint32_t* s_e2m1_u32 = reinterpret_cast<uint32_t*>(smem.e2m1_lut);
    #pragma unroll
    for (uint32_t i = tid_cta; i < (DF4_E2M1_LUT_LEN / 2u); i += DF4_THREADS) {
        s_e2m1_u32[i] = g_e2m1_u32[i];
    }
    const uint32_t* g_sc_u32 = reinterpret_cast<const uint32_t*>(g_scale_lut);
    uint32_t* s_sc_u32 = reinterpret_cast<uint32_t*>(smem.scale_lut);
    #pragma unroll
    for (uint32_t i = tid_cta; i < (SCALE_LUT_LEN / 2u); i += DF4_THREADS) {
        s_sc_u32[i] = g_sc_u32[i];
    }
    for (uint32_t i = tid_cta; i < (M_TILE * CTA_BN); i += DF4_THREADS) {
        reinterpret_cast<float*>(smem.ws.epilogue_y)[i] = 0.0f;
    }

    const uint32_t cta_n = blockIdx.x * CTA_BN;
    const uint32_t cta_m = blockIdx.y * M_TILE;
    const uint32_t slot = blockIdx.z;
    if (cta_n >= N || cta_m >= M) return;

    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane_id = tid_cta & 31u;
    const uint32_t expert_id = (active_expert_ids != nullptr) ? active_expert_ids[slot] : slot;
    const uint32_t cluster_id = static_cast<uint32_t>(expert_cluster_ids[expert_id]);
    const uint32_t r_eff = (eora_rank <= MAX_EORA_RANK) ? eora_rank : MAX_EORA_RANK;

    // Phase 0: Compute `O(r)` `smem_z[16][r_eff]` ONCE for all 128 output channels of this CTA!
    if (r_eff > 0u && X_rot_bf16 != nullptr && EoRA_R_fp8 != nullptr) {
        compute_eora_smem_z<DF4_WARPS>(
            smem.smem_z,
            X_rot_bf16 + static_cast<size_t>(slot) * M * K,
            EoRA_R_fp8 + static_cast<size_t>(expert_id) * r_eff * K,
            (EoRA_R_scales != nullptr) ? (EoRA_R_scales + static_cast<size_t>(expert_id) * r_eff) : nullptr,
            cta_m, M, K, r_eff, warp_id, lane_id
        );
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const float act_s2 = (A_scale2 != nullptr) ? A_scale2[slot] : 1.0f;
    const float route_w = (routing_weights != nullptr) ? routing_weights[slot] : 1.0f;
    const float alpha_base = act_s2 * expert_base_gains[expert_id] * B_bases_scale2[cluster_id];
    const float alpha_delta = act_s2 * expert_delta_scale2[expert_id];

    const int64_t half_K = static_cast<int64_t>(K >> 1);
    const int64_t num_groups = static_cast<int64_t>(K >> 4);
    const uint32_t padded_n = (N + WARP_N - 1u) & ~(WARP_N - 1u);
    const uint32_t n_tiles = padded_n / WARP_N;
    const uint32_t k_tiles = (K + tile_k - 1u) / tile_k;

    const uint8_t* A_slot_packed = A_packed + static_cast<int64_t>(slot) * M * half_K;
    const uint8_t* A_slot_scale = A_scale + static_cast<int64_t>(slot) * M * num_groups;
    const uint8_t* B_base_packed = B_bases_packed + static_cast<int64_t>(cluster_id) * N * half_K;
    const uint8_t* B_base_scale = B_bases_scale + static_cast<int64_t>(cluster_id) * N * num_groups;
    const uint8_t* exp_row_bases = expert_row_bases + static_cast<int64_t>(expert_id) * padded_n;
    const uint32_t* exp_stream =
        delta_bitstream_u32 + ((expert_word_bases != nullptr) ? expert_word_bases[expert_id] : 0ull);
    const unsigned long long pol_ef = l2_evict_first_policy();

    const uint32_t group_id = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    const uint32_t q0 = group_id << 2;
    const bool p1 = (tid & 1u) != 0u;
    const bool p2 = (tid & 2u) != 0u;

    const uint32_t fr0 = cta_m + group_id;
    const uint32_t fr1 = fr0 + 8u;
    const bool a0_valid = (fr0 < M);
    const bool a1_valid = (fr1 < M);
    const uint32_t as_row = cta_m + group_id + ((tid & 1u) << 3);
    const bool as_valid = (as_row < M);

    float sub_out[4][2][4];
    #pragma unroll
    for (int sn = 0; sn < 4; ++sn) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sub_out[sn][nt][0] = 0.0f;
            sub_out[sn][nt][1] = 0.0f;
            sub_out[sn][nt][2] = 0.0f;
            sub_out[sn][nt][3] = 0.0f;
        }
    }

    // Phase 1: 4 passes x 32 N-rows = 128 N-rows per CTA in register accumulators!
    for (uint32_t sub_n = 0u; sub_n < 4u; ++sub_n) {
        const uint32_t warp_n = cta_n + sub_n * 32u + warp_id * WARP_N;
        if (warp_n >= padded_n) break;

        float acc_base[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc_delta[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        const uint32_t b0_gn = warp_n + group_id;
        const uint32_t b1_gn = b0_gn + 8u;
        const bool b0_valid = (b0_gn < N);
        const bool b1_valid = (b1_gn < N);
        const uint32_t bs_gn = warp_n + ((tid >> 1) << 3) + group_id;
        const bool bs_valid = (bs_gn < N);

        const uint32_t r_base0 = static_cast<uint32_t>(exp_row_bases[b0_gn]);
        const uint32_t r_base1 = static_cast<uint32_t>(exp_row_bases[b1_gn]);
        const uint32_t nt_idx = warp_n / WARP_N;
        const WarpTileHeader* exp_tiles =
            expert_tile_headers + (static_cast<int64_t>(expert_id) * n_tiles + nt_idx) * k_tiles;
        uint32_t* s_warp_words = smem.ws.tile_words[warp_id];

        for (uint32_t kt_idx = 0u; kt_idx < k_tiles; ++kt_idx) {
            const WarpTileHeader* hdr = &exp_tiles[kt_idx];
            const uint32_t w_off = hdr->word_offset;
            const uint32_t w_cnt = static_cast<uint32_t>(hdr->word_count);
            const uint32_t k_steps = static_cast<uint32_t>(hdr->k_steps);
            const uint32_t lane_byte_off = static_cast<uint32_t>(hdr->lane_byte_offsets[lane_id]);

            const uint32_t* g_tile = exp_stream + w_off;
            for (uint32_t wi = lane_id; wi < w_cnt; wi += 32u) {
                s_warp_words[wi] = ldg_ef_u32(g_tile + wi, pol_ef);
            }
            if (lane_id < 2u) {
                s_warp_words[w_cnt + lane_id] = 0u;
            }
            __syncwarp();

            uint32_t bit_cursor = lane_byte_off * 8u;
            const uint32_t k_tile_base = kt_idx * tile_k;

            for (uint32_t ks_sub = 0u; ks_sub < k_steps; ks_sub += 4u) {
                const uint32_t sub_steps = ((k_steps - ks_sub) < 4u) ? (k_steps - ks_sub) : 4u;
                uint32_t my_sfb_d0 = 0u;
                uint32_t my_sfb_d1 = 0u;
                if (tid < sub_steps) {
                    my_sfb_d0 = decode_scale_sfb(s_warp_words, bit_cursor, smem.scale_lut, r_base0);
                    my_sfb_d1 = decode_scale_sfb(s_warp_words, bit_cursor, smem.scale_lut, r_base1);
                }

                for (uint32_t ks_local = 0u; ks_local < sub_steps; ++ks_local) {
                    const uint32_t kb = k_tile_base + (ks_sub + ks_local) * MMA_K;
                    const int64_t k_byte = static_cast<int64_t>(kb >> 1) + static_cast<int64_t>(tid << 4);
                    const int64_t g_col = static_cast<int64_t>(kb >> 4);

                    const uint4 ra0 = (a0_valid && !p2)
                        ? ldg_nc_128(A_slot_packed + static_cast<int64_t>(fr0) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 ra1 = (a1_valid && !p2)
                        ? ldg_nc_128(A_slot_packed + static_cast<int64_t>(fr1) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t ras_raw = (as_valid && !p2)
                        ? (ldg_nc_32(A_slot_scale + static_cast<int64_t>(as_row) * num_groups + g_col) & 0x7F7F7F7Fu)
                        : 0u;

                    uint32_t a0_r, a2_r, a1_r, a3_r;
                    quad_transpose_k64(canon_e2m1_u4(ra0), p1, p2, a0_r, a2_r);
                    quad_transpose_k64(canon_e2m1_u4(ra1), p1, p2, a1_r, a3_r);
                    const uint32_t as_peer = __shfl_xor_sync(0xFFFFFFFFu, ras_raw, 2);
                    const uint32_t sfa = p2 ? as_peer : ras_raw;

                    const uint4 rb0 = (b0_valid && !p2)
                        ? ldg_nc_128(B_base_packed + static_cast<int64_t>(b0_gn) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 rb1 = (b1_valid && !p2)
                        ? ldg_nc_128(B_base_packed + static_cast<int64_t>(b1_gn) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t rbs_raw = (bs_valid && !p1)
                        ? (ldg_nc_32(B_base_scale + static_cast<int64_t>(bs_gn) * num_groups + g_col) & 0x7F7F7F7Fu)
                        : 0u;

                    uint32_t bb0, bb1;
                    quad_transpose_k64(canon_e2m1_u4(rb0), p1, p2, bb0, bb1);
                    mma_m16n8k64(acc_base[0], a0_r, a1_r, a2_r, a3_r, bb0, bb1, sfa, __shfl_sync(0xFFFFFFFFu, rbs_raw, q0));

                    quad_transpose_k64(canon_e2m1_u4(rb1), p1, p2, bb0, bb1);
                    mma_m16n8k64(acc_base[1], a0_r, a1_r, a2_r, a3_r, bb0, bb1, sfa, __shfl_sync(0xFFFFFFFFu, rbs_raw, q0 + 2u));

                    const uint32_t db0_0 = decode_df4_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                    const uint32_t db1_0 = decode_df4_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                    mma_m16n8k64(acc_delta[0], a0_r, a1_r, a2_r, a3_r, db0_0, db1_0, sfa, __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ks_local));

                    const uint32_t db0_1 = decode_df4_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                    const uint32_t db1_1 = decode_df4_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                    mma_m16n8k64(acc_delta[1], a0_r, a1_r, a2_r, a3_r, db0_1, db1_1, sfa, __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ks_local));
                }
            }
            __syncwarp();
        }

        // Fuse `alpha_base * acc_base + alpha_delta * acc_delta + EoRA_L * smem_z`!
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t c0 = warp_n + static_cast<uint32_t>(nt) * 8u + tid * 2u;
            const uint32_t c1 = c0 + 1u;
            float y00 = acc_base[nt][0] * alpha_base + acc_delta[nt][0] * alpha_delta;
            float y01 = acc_base[nt][1] * alpha_base + acc_delta[nt][1] * alpha_delta;
            float y10 = acc_base[nt][2] * alpha_base + acc_delta[nt][2] * alpha_delta;
            float y11 = acc_base[nt][3] * alpha_base + acc_delta[nt][3] * alpha_delta;

            if (r_eff > 0u && EoRA_L_fp8 != nullptr && EoRA_L_scales != nullptr) {
                const uint8_t* exp_L = EoRA_L_fp8 + static_cast<size_t>(expert_id) * N * r_eff;
                const float* exp_Ls = EoRA_L_scales + static_cast<size_t>(expert_id) * N;
                const float ls0 = (c0 < N) ? exp_Ls[c0] : 0.0f;
                const float ls1 = (c1 < N) ? exp_Ls[c1] : 0.0f;
                float e00 = 0.0f, e01 = 0.0f, e10 = 0.0f, e11 = 0.0f;
                for (uint32_t q = 0u; q < r_eff; ++q) {
                    const float z0 = smem.smem_z[group_id][q];
                    const float z1 = smem.smem_z[group_id + 8u][q];
                    const float lv0 = (c0 < N) ? fp8_e4m3_to_f32_dev(exp_L[static_cast<size_t>(c0) * r_eff + q]) : 0.0f;
                    const float lv1 = (c1 < N) ? fp8_e4m3_to_f32_dev(exp_L[static_cast<size_t>(c1) * r_eff + q]) : 0.0f;
                    e00 = __fmaf_rn(z0, lv0, e00);
                    e01 = __fmaf_rn(z0, lv1, e01);
                    e10 = __fmaf_rn(z1, lv0, e10);
                    e11 = __fmaf_rn(z1, lv1, e11);
                }
                y00 = __fmaf_rn(e00, ls0, y00);
                y01 = __fmaf_rn(e01, ls1, y01);
                y10 = __fmaf_rn(e10, ls0, y10);
                y11 = __fmaf_rn(e11, ls1, y11);
            }
            sub_out[sub_n][nt][0] = y00;
            sub_out[sub_n][nt][1] = y01;
            sub_out[sub_n][nt][2] = y10;
            sub_out[sub_n][nt][3] = y11;
        }
    }

    __syncthreads();
    // Stage all 128 output channels into `smem.ws.epilogue_y[16][128]` (`union` reuse, `0` extra smem!).
    #pragma unroll
    for (uint32_t sn = 0u; sn < 4u; ++sn) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t loc_c0 = sn * 32u + warp_id * WARP_N + nt * 8u + tid * 2u;
            smem.ws.epilogue_y[group_id][loc_c0]          = sub_out[sn][nt][0];
            smem.ws.epilogue_y[group_id][loc_c0 + 1u]     = sub_out[sn][nt][1];
            smem.ws.epilogue_y[group_id + 8u][loc_c0]     = sub_out[sn][nt][2];
            smem.ws.epilogue_y[group_id + 8u][loc_c0 + 1u]= sub_out[sn][nt][3];
        }
    }
    __syncthreads();

    // Phase 2: Fused in-register `Q_out^T` (`128`-point inverse Hadamard) + BF16 store!
    apply_q_out_epilogue_and_store<DF4_WARPS>(
        smem.ws.epilogue_y,
        q_out_signs_u32,
        C_bf16 + static_cast<size_t>(slot) * M * N,
        route_w,
        cta_m, cta_n, M, N, enable_q_out, warp_id, lane_id
    );
#else
    (void)A_packed; (void)A_scale; (void)A_scale2; (void)B_bases_packed;
    (void)B_bases_scale; (void)B_bases_scale2; (void)expert_base_gains;
    (void)expert_delta_scale2; (void)expert_row_bases; (void)expert_tile_headers;
    (void)delta_bitstream_u32; (void)expert_word_bases; (void)EoRA_L_fp8;
    (void)EoRA_L_scales; (void)q_out_signs_u32; (void)routing_weights;
    (void)C_bf16; (void)enable_q_out;
#endif
}

// ============================================================================
// 3. `fq4_zero_prune_vre8_moe_sm121` (Profile B — `DeepSeek-V4.1-Flash` `~545B`)
//
// Unified Linear-Space Routed MoE Kernel (`~1.52-1.62 bpw` Variable-Rate `E8-NVFP4` + `EoRA` + `Q_out^T`):
//   y = w_route * Q_out^T (gamma_e B_c (Q_in x) + ΔW_e^{VR-E8} (Q_in x) + L_e (R_e (Q_in x)))
//   - Grid: `(ceil(N / 128), ceil(M / 16), num_active_experts)`
//   - Block: `(128, 1, 1)` (`4` warps, `2` CTAs/SM, `43,136 B` static `smem`, `0 B` DRAM workspace)
// ============================================================================
extern "C" __global__ __launch_bounds__(fq4_zp::VRE8_THREADS, 2)
void fq4_zero_prune_vre8_moe_sm121(
    const uint8_t*                __restrict__ A_packed,             // [num_active, M, K/2] `Q_in x` E2M1
    const uint8_t*                __restrict__ A_scale,              // [num_active, M, K/16] `Q_in x` UE4M3
    const float*                  __restrict__ A_scale2,             // [num_active]
    const __nv_bfloat16*          __restrict__ X_rot_bf16,           // [num_active, M, K] `Q_in x` BF16 for EoRA
    const uint8_t*                __restrict__ B_bases_packed,       // [C, N, K/2] shared cluster NVFP4
    const uint8_t*                __restrict__ B_bases_scale,        // [C, N, K/16] shared cluster UE4M3
    const float*                  __restrict__ B_bases_scale2,       // [C]
    const uint16_t*               __restrict__ g_vr_e8_lut,          // [4096] 12-bit VR-E8 Huffman LUT
    const uint32_t*               __restrict__ g_hot_e8_u32,         // [1536] pre-decoded `8 x E2M1` hot table
    const uint16_t*               __restrict__ g_scale_lut,          // [1024] UE4M3-delta Huffman LUT
    const uint32_t*               __restrict__ g_cb_base,            // [3954] E8 sign-bucket bases (L2 const)
    const uint16_t*               __restrict__ g_cb_meta,            // [3954] E8 sign-bucket meta  (L2 const)
    const uint32_t*               __restrict__ g_cb_direct,          // [2272] E8 direct words      (L2 const)
    const uint16_t*               __restrict__ expert_cluster_ids,   // [E]
    const float*                  __restrict__ expert_base_gains,    // [E] gamma_e
    const float*                  __restrict__ expert_delta_scale2,  // [E]
    const uint8_t*                __restrict__ expert_row_bases,     // [E, padded_N]
    const fq4_zp::WarpTileHeader* __restrict__ expert_tile_headers,  // [E, n_tiles * k_tiles]
    const uint32_t*               __restrict__ delta_bitstream_u32,  // Concatenated VR-E8 streams
    const uint64_t*               __restrict__ expert_word_bases,    // [E]
    const uint8_t*                __restrict__ EoRA_L_fp8,           // [E, N, r] (nullable)
    const float*                  __restrict__ EoRA_L_scales,        // [E, N] (nullable)
    const uint8_t*                __restrict__ EoRA_R_fp8,           // [E, r, K] (nullable)
    const float*                  __restrict__ EoRA_R_scales,        // [E, r] (nullable)
    const uint32_t*               __restrict__ q_out_signs_u32,      // [N / 32] (nullable)
    const uint32_t*               __restrict__ active_expert_ids,    // [num_active]
    const float*                  __restrict__ routing_weights,      // [num_active]
    __nv_bfloat16*                __restrict__ C_bf16,               // [num_active, M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t tile_k,
    uint32_t eora_rank,
    uint32_t enable_q_out
) {
    using namespace fq4_zp;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    if (tile_k == 0u || tile_k > MAX_TILE_K || (tile_k & 63u) != 0u) return;

    __shared__ ProfileBSmem smem;

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t* g_vr_u32 = reinterpret_cast<const uint32_t*>(g_vr_e8_lut);
    uint32_t* s_vr_u32 = reinterpret_cast<uint32_t*>(smem.vr_e8_lut);
    #pragma unroll
    for (uint32_t i = tid_cta; i < (VRE8_LUT_LEN / 2u); i += VRE8_THREADS) {
        s_vr_u32[i] = g_vr_u32[i];
    }
    #pragma unroll
    for (uint32_t i = tid_cta; i < VRE8_HOT_SYMBOLS; i += VRE8_THREADS) {
        smem.hot_e8_u32[i] = g_hot_e8_u32[i];
    }
    const uint32_t* g_sc_u32 = reinterpret_cast<const uint32_t*>(g_scale_lut);
    uint32_t* s_sc_u32 = reinterpret_cast<uint32_t*>(smem.scale_lut);
    #pragma unroll
    for (uint32_t i = tid_cta; i < (SCALE_LUT_LEN / 2u); i += VRE8_THREADS) {
        s_sc_u32[i] = g_sc_u32[i];
    }
    for (uint32_t i = tid_cta; i < (M_TILE * CTA_BN); i += VRE8_THREADS) {
        reinterpret_cast<float*>(smem.ws.epilogue_y)[i] = 0.0f;
    }

    const uint32_t cta_n = blockIdx.x * CTA_BN;
    const uint32_t cta_m = blockIdx.y * M_TILE;
    const uint32_t slot = blockIdx.z;
    if (cta_n >= N || cta_m >= M) return;

    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane_id = tid_cta & 31u;
    const uint32_t expert_id = (active_expert_ids != nullptr) ? active_expert_ids[slot] : slot;
    const uint32_t cluster_id = static_cast<uint32_t>(expert_cluster_ids[expert_id]);
    const uint32_t r_eff = (eora_rank <= MAX_EORA_RANK) ? eora_rank : MAX_EORA_RANK;

    if (r_eff > 0u && X_rot_bf16 != nullptr && EoRA_R_fp8 != nullptr) {
        compute_eora_smem_z<VRE8_WARPS>(
            smem.smem_z,
            X_rot_bf16 + static_cast<size_t>(slot) * M * K,
            EoRA_R_fp8 + static_cast<size_t>(expert_id) * r_eff * K,
            (EoRA_R_scales != nullptr) ? (EoRA_R_scales + static_cast<size_t>(expert_id) * r_eff) : nullptr,
            cta_m, M, K, r_eff, warp_id, lane_id
        );
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const float act_s2 = (A_scale2 != nullptr) ? A_scale2[slot] : 1.0f;
    const float route_w = (routing_weights != nullptr) ? routing_weights[slot] : 1.0f;
    const float alpha_base = act_s2 * expert_base_gains[expert_id] * B_bases_scale2[cluster_id];
    const float alpha_delta = act_s2 * expert_delta_scale2[expert_id];

    const int64_t half_K = static_cast<int64_t>(K >> 1);
    const int64_t num_groups = static_cast<int64_t>(K >> 4);
    const uint32_t padded_n = (N + WARP_N - 1u) & ~(WARP_N - 1u);
    const uint32_t n_tiles = padded_n / WARP_N;
    const uint32_t k_tiles = (K + tile_k - 1u) / tile_k;

    const uint8_t* A_slot_packed = A_packed + static_cast<int64_t>(slot) * M * half_K;
    const uint8_t* A_slot_scale = A_scale + static_cast<int64_t>(slot) * M * num_groups;
    const uint8_t* B_base_packed = B_bases_packed + static_cast<int64_t>(cluster_id) * N * half_K;
    const uint8_t* B_base_scale = B_bases_scale + static_cast<int64_t>(cluster_id) * N * num_groups;
    const uint8_t* exp_row_bases = expert_row_bases + static_cast<int64_t>(expert_id) * padded_n;
    const uint32_t* exp_stream =
        delta_bitstream_u32 + ((expert_word_bases != nullptr) ? expert_word_bases[expert_id] : 0ull);
    const unsigned long long pol_ef = l2_evict_first_policy();

    const uint32_t group_id = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    const uint32_t q0 = group_id << 2;
    const bool p1 = (tid & 1u) != 0u;
    const bool p2 = (tid & 2u) != 0u;

    const uint32_t fr0 = cta_m + group_id;
    const uint32_t fr1 = fr0 + 8u;
    const bool a0_valid = (fr0 < M);
    const bool a1_valid = (fr1 < M);
    const uint32_t as_row = cta_m + group_id + ((tid & 1u) << 3);
    const bool as_valid = (as_row < M);

    float sub_out[2][2][4];
    #pragma unroll
    for (int sn = 0; sn < 2; ++sn) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sub_out[sn][nt][0] = 0.0f;
            sub_out[sn][nt][1] = 0.0f;
            sub_out[sn][nt][2] = 0.0f;
            sub_out[sn][nt][3] = 0.0f;
        }
    }

    // Phase 1: 2 passes x 64 N-rows = 128 N-rows per CTA!
    for (uint32_t sub_n = 0u; sub_n < 2u; ++sub_n) {
        const uint32_t warp_n = cta_n + sub_n * 64u + warp_id * WARP_N;
        if (warp_n >= padded_n) break;

        float acc_base[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc_delta[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        const uint32_t b0_gn = warp_n + group_id;
        const uint32_t b1_gn = b0_gn + 8u;
        const bool b0_valid = (b0_gn < N);
        const bool b1_valid = (b1_gn < N);
        const uint32_t bs_gn = warp_n + ((tid >> 1) << 3) + group_id;
        const bool bs_valid = (bs_gn < N);

        const uint32_t r_base0 = static_cast<uint32_t>(exp_row_bases[b0_gn]);
        const uint32_t r_base1 = static_cast<uint32_t>(exp_row_bases[b1_gn]);
        const uint32_t nt_idx = warp_n / WARP_N;
        const WarpTileHeader* exp_tiles =
            expert_tile_headers + (static_cast<int64_t>(expert_id) * n_tiles + nt_idx) * k_tiles;
        uint32_t* s_warp_words = smem.ws.tile_words[warp_id];

        for (uint32_t kt_idx = 0u; kt_idx < k_tiles; ++kt_idx) {
            const WarpTileHeader* hdr = &exp_tiles[kt_idx];
            const uint32_t w_off = hdr->word_offset;
            const uint32_t w_cnt = static_cast<uint32_t>(hdr->word_count);
            const uint32_t k_steps = static_cast<uint32_t>(hdr->k_steps);
            const uint32_t lane_byte_off = static_cast<uint32_t>(hdr->lane_byte_offsets[lane_id]);

            const uint32_t* g_tile = exp_stream + w_off;
            for (uint32_t wi = lane_id; wi < w_cnt; wi += 32u) {
                s_warp_words[wi] = ldg_ef_u32(g_tile + wi, pol_ef);
            }
            if (lane_id < 2u) {
                s_warp_words[w_cnt + lane_id] = 0u;
            }
            __syncwarp();

            uint32_t bit_cursor = lane_byte_off * 8u;
            const uint32_t k_tile_base = kt_idx * tile_k;

            for (uint32_t ks_sub = 0u; ks_sub < k_steps; ks_sub += 4u) {
                const uint32_t sub_steps = ((k_steps - ks_sub) < 4u) ? (k_steps - ks_sub) : 4u;
                uint32_t my_sfb_d0 = 0u;
                uint32_t my_sfb_d1 = 0u;
                if (tid < sub_steps) {
                    my_sfb_d0 = decode_scale_sfb(s_warp_words, bit_cursor, smem.scale_lut, r_base0);
                    my_sfb_d1 = decode_scale_sfb(s_warp_words, bit_cursor, smem.scale_lut, r_base1);
                }

                for (uint32_t ks_local = 0u; ks_local < sub_steps; ++ks_local) {
                    const uint32_t kb = k_tile_base + (ks_sub + ks_local) * MMA_K;
                    const int64_t k_byte = static_cast<int64_t>(kb >> 1) + static_cast<int64_t>(tid << 4);
                    const int64_t g_col = static_cast<int64_t>(kb >> 4);

                    const uint4 ra0 = (a0_valid && !p2)
                        ? ldg_nc_128(A_slot_packed + static_cast<int64_t>(fr0) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 ra1 = (a1_valid && !p2)
                        ? ldg_nc_128(A_slot_packed + static_cast<int64_t>(fr1) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t ras_raw = (as_valid && !p2)
                        ? (ldg_nc_32(A_slot_scale + static_cast<int64_t>(as_row) * num_groups + g_col) & 0x7F7F7F7Fu)
                        : 0u;

                    uint32_t a0_r, a2_r, a1_r, a3_r;
                    quad_transpose_k64(canon_e2m1_u4(ra0), p1, p2, a0_r, a2_r);
                    quad_transpose_k64(canon_e2m1_u4(ra1), p1, p2, a1_r, a3_r);
                    const uint32_t as_peer = __shfl_xor_sync(0xFFFFFFFFu, ras_raw, 2);
                    const uint32_t sfa = p2 ? as_peer : ras_raw;

                    const uint4 rb0 = (b0_valid && !p2)
                        ? ldg_nc_128(B_base_packed + static_cast<int64_t>(b0_gn) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 rb1 = (b1_valid && !p2)
                        ? ldg_nc_128(B_base_packed + static_cast<int64_t>(b1_gn) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t rbs_raw = (bs_valid && !p1)
                        ? (ldg_nc_32(B_base_scale + static_cast<int64_t>(bs_gn) * num_groups + g_col) & 0x7F7F7F7Fu)
                        : 0u;

                    uint32_t bb0, bb1;
                    quad_transpose_k64(canon_e2m1_u4(rb0), p1, p2, bb0, bb1);
                    mma_m16n8k64(acc_base[0], a0_r, a1_r, a2_r, a3_r, bb0, bb1, sfa, __shfl_sync(0xFFFFFFFFu, rbs_raw, q0));

                    quad_transpose_k64(canon_e2m1_u4(rb1), p1, p2, bb0, bb1);
                    mma_m16n8k64(acc_base[1], a0_r, a1_r, a2_r, a3_r, bb0, bb1, sfa, __shfl_sync(0xFFFFFFFFu, rbs_raw, q0 + 2u));

                    const uint32_t db0_0 = decode_vr_e8_e2m1x8(
                        s_warp_words, bit_cursor, smem.vr_e8_lut, smem.hot_e8_u32, g_cb_base, g_cb_meta, g_cb_direct);
                    const uint32_t db1_0 = decode_vr_e8_e2m1x8(
                        s_warp_words, bit_cursor, smem.vr_e8_lut, smem.hot_e8_u32, g_cb_base, g_cb_meta, g_cb_direct);
                    mma_m16n8k64(acc_delta[0], a0_r, a1_r, a2_r, a3_r, db0_0, db1_0, sfa, __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ks_local));

                    const uint32_t db0_1 = decode_vr_e8_e2m1x8(
                        s_warp_words, bit_cursor, smem.vr_e8_lut, smem.hot_e8_u32, g_cb_base, g_cb_meta, g_cb_direct);
                    const uint32_t db1_1 = decode_vr_e8_e2m1x8(
                        s_warp_words, bit_cursor, smem.vr_e8_lut, smem.hot_e8_u32, g_cb_base, g_cb_meta, g_cb_direct);
                    mma_m16n8k64(acc_delta[1], a0_r, a1_r, a2_r, a3_r, db0_1, db1_1, sfa, __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ks_local));
                }
            }
            __syncwarp();
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t c0 = warp_n + static_cast<uint32_t>(nt) * 8u + tid * 2u;
            const uint32_t c1 = c0 + 1u;
            float y00 = acc_base[nt][0] * alpha_base + acc_delta[nt][0] * alpha_delta;
            float y01 = acc_base[nt][1] * alpha_base + acc_delta[nt][1] * alpha_delta;
            float y10 = acc_base[nt][2] * alpha_base + acc_delta[nt][2] * alpha_delta;
            float y11 = acc_base[nt][3] * alpha_base + acc_delta[nt][3] * alpha_delta;

            if (r_eff > 0u && EoRA_L_fp8 != nullptr && EoRA_L_scales != nullptr) {
                const uint8_t* exp_L = EoRA_L_fp8 + static_cast<size_t>(expert_id) * N * r_eff;
                const float* exp_Ls = EoRA_L_scales + static_cast<size_t>(expert_id) * N;
                const float ls0 = (c0 < N) ? exp_Ls[c0] : 0.0f;
                const float ls1 = (c1 < N) ? exp_Ls[c1] : 0.0f;
                float e00 = 0.0f, e01 = 0.0f, e10 = 0.0f, e11 = 0.0f;
                for (uint32_t q = 0u; q < r_eff; ++q) {
                    const float z0 = smem.smem_z[group_id][q];
                    const float z1 = smem.smem_z[group_id + 8u][q];
                    const float lv0 = (c0 < N) ? fp8_e4m3_to_f32_dev(exp_L[static_cast<size_t>(c0) * r_eff + q]) : 0.0f;
                    const float lv1 = (c1 < N) ? fp8_e4m3_to_f32_dev(exp_L[static_cast<size_t>(c1) * r_eff + q]) : 0.0f;
                    e00 = __fmaf_rn(z0, lv0, e00);
                    e01 = __fmaf_rn(z0, lv1, e01);
                    e10 = __fmaf_rn(z1, lv0, e10);
                    e11 = __fmaf_rn(z1, lv1, e11);
                }
                y00 = __fmaf_rn(e00, ls0, y00);
                y01 = __fmaf_rn(e01, ls1, y01);
                y10 = __fmaf_rn(e10, ls0, y10);
                y11 = __fmaf_rn(e11, ls1, y11);
            }
            sub_out[sub_n][nt][0] = y00;
            sub_out[sub_n][nt][1] = y01;
            sub_out[sub_n][nt][2] = y10;
            sub_out[sub_n][nt][3] = y11;
        }
    }

    __syncthreads();
    #pragma unroll
    for (uint32_t sn = 0u; sn < 2u; ++sn) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t loc_c0 = sn * 64u + warp_id * WARP_N + nt * 8u + tid * 2u;
            smem.ws.epilogue_y[group_id][loc_c0]           = sub_out[sn][nt][0];
            smem.ws.epilogue_y[group_id][loc_c0 + 1u]      = sub_out[sn][nt][1];
            smem.ws.epilogue_y[group_id + 8u][loc_c0]      = sub_out[sn][nt][2];
            smem.ws.epilogue_y[group_id + 8u][loc_c0 + 1u] = sub_out[sn][nt][3];
        }
    }
    __syncthreads();

    apply_q_out_epilogue_and_store<VRE8_WARPS>(
        smem.ws.epilogue_y,
        q_out_signs_u32,
        C_bf16 + static_cast<size_t>(slot) * M * N,
        route_w,
        cta_m, cta_n, M, N, enable_q_out, warp_id, lane_id
    );
#else
    (void)A_packed; (void)A_scale; (void)A_scale2; (void)B_bases_packed;
    (void)B_bases_scale; (void)B_bases_scale2; (void)g_cb_base; (void)g_cb_meta;
    (void)g_cb_direct; (void)expert_base_gains; (void)expert_delta_scale2;
    (void)expert_row_bases; (void)expert_tile_headers; (void)delta_bitstream_u32;
    (void)expert_word_bases; (void)EoRA_L_fp8; (void)EoRA_L_scales;
    (void)q_out_signs_u32; (void)routing_weights; (void)C_bf16; (void)enable_q_out;
#endif
}
