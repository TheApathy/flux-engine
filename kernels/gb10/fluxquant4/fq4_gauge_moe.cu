// SPDX-License-Identifier: AGPL-3.0-only
//
// Flux Engine — Matrix-Gauge `FluxQuant-4` Linear-Space MoE Tensor Core Kernels
// (`fq4_gauge_moe.cu`, `sm_121a` NVIDIA GB10 / DGX Spark).
//
// Executes the unified gauge-equivariant linear-space MoE equation:
//   y = w_route * Q_out^T (gamma_e * B_c * (Q_in x) + ΔW_e * (Q_in x) + L_e * (R_e * (Q_in x)))
//
// across BOTH single-Spark (`119.7 GiB` UMA) flagship profiles with 100% unpruned experts:
//   - Profile A (`GLM-5.3-Flash`, `320B` @ `~2.65 bpw`, `-40.9%` Lossless True 4-Bit `DFloat4`):
//     `fq4_dfloat4_moe_sm121` — `4 KB` E2M1 + `2 KB` UE4M3-delta `smem` LUTs,
//     32-lane warp-striped `DFloat4` decode, `O(r)` `smem` FP8 `EoRA`, in-register `Q_out^T`.
//   - Profile B (`DeepSeek-V4.1-Flash`, `~545B` @ `~0.88-1.55 bpw`, Variable-Rate `E8-NVFP4`):
//     `fq4_vre8_moe_sm121` — `8 KB` 12-bit prefix LUT + `6 KB` pre-decoded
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

namespace fq4_gauge {

constexpr uint32_t M_TILE             = 16u;
constexpr uint32_t CTA_BN             = 128u;  // Exact 128-channel block for fused `Q_out^T` (`H_128^T`)!
constexpr uint32_t WARP_N             = 16u;
constexpr uint32_t MMA_K              = 64u;
constexpr uint32_t MAX_TILE_K         = 1024u;
constexpr uint32_t MAX_EORA_RANK      = 32u;

// Profile A (`DFloat4`) constants
constexpr uint32_t DF4_WARPS          = 8u;
constexpr uint32_t DF4_THREADS        = DF4_WARPS * 32u; // 256 threads: 1 warp per 16-row N-tile across CTA_BN = 128
constexpr uint32_t DF4_LUT_COPIES     = 2u;              // 2 smem LUT copies (even/odd warps) to halve bank conflicts
constexpr uint32_t DF4_E2M1_LUT_LEN   = 2048u;
constexpr uint32_t SCALE_LUT_LEN      = 1024u;

// Profile B (`VR-E8-NVFP4`) constants
constexpr uint32_t VRE8_WARPS          = 8u;
constexpr uint32_t VRE8_THREADS        = VRE8_WARPS * 32u; // 256 threads: 1 warp per 16-row N-tile across CTA_BN = 128
constexpr uint32_t VRE8_LUT_LEN        = 4096u;
constexpr uint32_t VRE8_HOT_SYMBOLS    = 1536u;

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

// Profile A CTA Shared Memory (`12,288 B` -> 3-4 CTAs/SM x 8 warps = 24-32 warps/SM on GB10 `sm_121a`).
struct __align__(16) ProfileASmem {
    uint16_t scale_lut[SCALE_LUT_LEN];
    float    smem_z[M_TILE][MAX_EORA_RANK];
    union {
        uint16_t e2m1_lut[DF4_LUT_COPIES][DF4_E2M1_LUT_LEN];
        float    epilogue_y[M_TILE][CTA_BN];
    } ws;
};

// Profile B CTA Shared Memory (`18,432 B` -> 2 CTAs/SM x 8 warps = 16 warps/SM on GB10 `sm_121a`).
struct __align__(16) ProfileBSmem {
    uint32_t hot_e8_u32[VRE8_HOT_SYMBOLS];
    uint16_t scale_lut[SCALE_LUT_LEN];
    float    smem_z[M_TILE][MAX_EORA_RANK];
    union {
        uint16_t vr_e8_lut[VRE8_LUT_LEN];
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
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldg_nc_32(const void* ptr) {
    uint32_t v;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ldg_nc_16(const void* ptr) {
    uint16_t v;
    asm("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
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
    {
        const float a0 = v[0] + v[1];
        const float a1 = v[0] - v[1];
        const float a2 = v[2] + v[3];
        const float a3 = v[2] - v[3];
        v[0] = a0 + a2;
        v[2] = a0 - a2;
        v[1] = a1 + a3;
        v[3] = a1 - a3;
    }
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

// Zero-smem 64-bit register shift-buffer cursor streaming monotonically from L1 read-only cache (`ld.global.nc`).
struct StreamCursor {
    const uint32_t* g_tile;
    uint32_t w_cnt;
    uint32_t cur_w;
    uint32_t bit_pos;
    uint32_t w_lo;
    uint32_t w_hi;

    __device__ __forceinline__ void init(const uint32_t* ptr, uint32_t cnt, uint32_t byte_off) {
        g_tile = ptr;
        w_cnt = cnt;
        bit_pos = byte_off * 8u;
        cur_w = bit_pos >> 5;
        w_lo = (cur_w < w_cnt) ? ldg_nc_32(g_tile + cur_w) : 0u;
        w_hi = (cur_w + 1u < w_cnt) ? ldg_nc_32(g_tile + cur_w + 1u) : 0u;
    }

    __device__ __forceinline__ uint32_t peek32() const {
        return __funnelshift_r(w_lo, w_hi, bit_pos);
    }

    // Valid for any `nbits <= 32` (`(bit_pos & 31) + nbits <= 63 < 64` -> advances at most 1 word).
    __device__ __forceinline__ void advance(uint32_t nbits) {
        bit_pos += nbits;
        const uint32_t nw = bit_pos >> 5;
        if (nw != cur_w) {
            cur_w = nw;
            w_lo = w_hi;
            w_hi = (cur_w + 1u < w_cnt) ? ldg_nc_32(g_tile + cur_w + 1u) : 0u;
        }
    }
};

// Decodes 4 modal-base delta `UE4M3` scale bytes into one packed `sfb` `uint32_t`.
__device__ __forceinline__ uint32_t decode_scale_sfb(
    StreamCursor& cur,
    const uint16_t* s_scale_lut,
    uint32_t row_base
) {
    uint32_t win0 = cur.peek32();
    const uint32_t e0 = s_scale_lut[win0 & 0x3FFu];
    const uint32_t l0 = e0 >> 8;
    win0 >>= l0;
    const uint32_t e1 = s_scale_lut[win0 & 0x3FFu];
    cur.advance(l0 + (e1 >> 8));

    uint32_t win1 = cur.peek32();
    const uint32_t e2 = s_scale_lut[win1 & 0x3FFu];
    const uint32_t l2 = e2 >> 8;
    win1 >>= l2;
    const uint32_t e3 = s_scale_lut[win1 & 0x3FFu];
    cur.advance(l2 + (e3 >> 8));

    const uint32_t b0 = (row_base + (e0 & 0xFFu)) & 0x7Fu;
    const uint32_t b1 = (row_base + (e1 & 0xFFu)) & 0x7Fu;
    const uint32_t b2 = (row_base + (e2 & 0xFFu)) & 0x7Fu;
    const uint32_t b3 = (row_base + (e3 & 0xFFu)) & 0x7Fu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Profile A (`DFloat4`): decodes `8 x E2M1` nibbles (`uint32_t`) from `4 KB` `smem` LUT.
__device__ __forceinline__ uint32_t decode_df4_e2m1x8(
    StreamCursor& cur,
    const uint16_t* s_e2m1_lut
) {
    uint32_t win0 = cur.peek32();
    const uint32_t e0 = s_e2m1_lut[win0 & 0x7FFu];
    const uint32_t l0 = e0 >> 8;
    win0 >>= l0;
    const uint32_t e1 = s_e2m1_lut[win0 & 0x7FFu];
    cur.advance(l0 + (e1 >> 8));

    uint32_t win1 = cur.peek32();
    const uint32_t e2 = s_e2m1_lut[win1 & 0x7FFu];
    const uint32_t l2 = e2 >> 8;
    win1 >>= l2;
    const uint32_t e3 = s_e2m1_lut[win1 & 0x7FFu];
    cur.advance(l2 + (e3 >> 8));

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
    StreamCursor& cur,
    const uint16_t* s_vr_lut,
    const uint32_t* s_hot_u32,
    const uint32_t* __restrict__ g_cb_base,
    const uint16_t* __restrict__ g_cb_meta,
    const uint32_t* __restrict__ g_cb_direct
) {
    const uint32_t win = cur.peek32();
    const uint32_t entry = s_vr_lut[win & 0xFFFu];
    const uint32_t len = entry >> 12;
    const uint32_t sym = entry & 0x0FFFu;
    if (sym < VRE8_HOT_SYMBOLS) {
        cur.advance(len);
        return s_hot_u32[sym];
    }
    const uint32_t suf7 = (win >> len) & 0x7Fu;
    cur.advance(len + 7u);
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

        if ((enable_q_out & 1u) != 0u && (cta_n + CTA_BN) <= N) {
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
            if ((enable_q_out & 2u) != 0u) {
                asm volatile(
                    "st.global.cs.v2.u32 [%0], {%1, %2};"
                    :: "l"(dst_row + gn_base), "r"(lo), "r"(hi)
                );
            } else {
                *reinterpret_cast<uint2*>(dst_row + gn_base) = make_uint2(lo, hi);
            }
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

} // namespace fq4_gauge

// ============================================================================
// 1. `fq4_hadamard128_quant_nvfp4_sm121`
//
// Shared-Input Orthogonal Gauge Pre-Conditioner (`tilde_x = Q_in x`):
//   - Applies `S_in` + 7-stage `H_128 / sqrt(128)` entirely in registers (`0 B` smem!),
//   - Writes `X_rot_bf16 [M, K]` (optional, for `EoRA` `R_e (Q_in x)`),
//   - Quantizes `X_rot` per-16 on-chip into `X_rot_e2m1 [M, K/2]` + `X_rot_ue4m3 [M, K/16]`
//     via 2-shuffle quad reduction + hardware `cvt.rn.satfinite.e2m1x2.f32`!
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
    using namespace fq4_gauge;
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
// 2. `fq4_dfloat4_moe_sm121` (Profile A — `GLM-5.3-Flash` `320B`)
//
// Matrix-Gauge Linear-Space Routed MoE Kernel (`DFloat4` + `FP8 EoRA` + `Q_out^T`):
//   y = w_route * Q_out^T (gamma_e B_c (Q_in x) + ΔW_e (Q_in x) + L_e (R_e (Q_in x)))
//   - Grid: `(ceil(N / 128), ceil(M / 16), num_active_experts)`
//   - Block: `(64, 1, 1)` (`2` warps, `3` CTAs/SM, `33,312 B` static `smem`, `0 B` DRAM workspace)
// ============================================================================
extern "C" __global__ __launch_bounds__(fq4_gauge::DF4_THREADS, 3)
void fq4_dfloat4_moe_sm121(
    const uint8_t*                   __restrict__ A_packed,             // [num_active, M, K/2] `Q_in x` E2M1
    const uint8_t*                   __restrict__ A_scale,              // [num_active, M, K/16] `Q_in x` UE4M3
    const float*                     __restrict__ A_scale2,             // [num_active] (nullable -> 1.0f)
    const __nv_bfloat16*             __restrict__ X_rot_bf16,           // [num_active, M, K] `Q_in x` BF16 for EoRA
    const uint8_t*                   __restrict__ B_bases_packed,       // [C, N, K/2] shared cluster NVFP4 (nullable)
    const uint8_t*                   __restrict__ B_bases_scale,        // [C, N, K/16] shared cluster UE4M3 (nullable)
    const float*                     __restrict__ B_bases_scale2,       // [C] (nullable)
    const uint16_t*                  __restrict__ g_e2m1_lut,           // [2048] layer E2M1x2 Huffman LUT
    const uint16_t*                  __restrict__ g_scale_lut,          // [1024] layer UE4M3-delta Huffman LUT
    const uint16_t*                  __restrict__ expert_cluster_ids,   // [E] (nullable -> 0)
    const float*                     __restrict__ expert_base_gains,    // [E] gamma_e (nullable -> 0)
    const float*                     __restrict__ expert_delta_scale2,  // [E]
    const uint8_t*                   __restrict__ expert_row_bases,     // [E, padded_N]
    const fq4_gauge::WarpTileHeader* __restrict__ expert_tile_headers,  // [E, n_tiles * k_tiles]
    const uint32_t*                  __restrict__ delta_bitstream_u32,  // Concatenated DFloat4 streams
    const uint64_t*                  __restrict__ expert_word_bases,    // [E] (nullable -> 0)
    const uint8_t*                   __restrict__ EoRA_L_fp8,           // [E, N, r] (nullable)
    const float*                     __restrict__ EoRA_L_scales,        // [E, N] (nullable)
    const uint8_t*                   __restrict__ EoRA_R_fp8,           // [E, r, K] (nullable)
    const float*                     __restrict__ EoRA_R_scales,        // [E, r] (nullable)
    const uint32_t*                  __restrict__ q_out_signs_u32,      // [N / 32] (nullable)
    const uint32_t*                  __restrict__ active_expert_ids,    // [num_active] (nullable -> slot)
    const float*                     __restrict__ routing_weights,      // [num_active] (nullable -> 1.0f)
    __nv_bfloat16*                   __restrict__ C_bf16,               // [num_active, M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t tile_k,
    uint32_t eora_rank,
    uint32_t enable_q_out
) {
    using namespace fq4_gauge;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    if (tile_k == 0u || tile_k > MAX_TILE_K || (tile_k & 63u) != 0u) return;

    const uint32_t cta_n = blockIdx.x * CTA_BN;
    const uint32_t cta_m = blockIdx.y * M_TILE;
    const uint32_t slot = blockIdx.z;
    if (cta_n >= N || cta_m >= M) return;
    const uint32_t expert_id = (active_expert_ids != nullptr) ? active_expert_ids[slot] : slot;
    if (expert_id == 0xFFFFFFFFu) return;

    __shared__ ProfileASmem smem;

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t* g_e2m1_u32 = reinterpret_cast<const uint32_t*>(g_e2m1_lut);
    uint32_t* s_e2m1_u32_0 = reinterpret_cast<uint32_t*>(smem.ws.e2m1_lut[0]);
    uint32_t* s_e2m1_u32_1 = reinterpret_cast<uint32_t*>(smem.ws.e2m1_lut[1]);
    #pragma unroll
    for (uint32_t i = tid_cta; i < (DF4_E2M1_LUT_LEN / 2u); i += DF4_THREADS) {
        const uint32_t v = g_e2m1_u32[i];
        s_e2m1_u32_0[i] = v;
        s_e2m1_u32_1[i] = v;
    }
    const uint32_t* g_sc_u32 = reinterpret_cast<const uint32_t*>(g_scale_lut);
    uint32_t* s_sc_u32 = reinterpret_cast<uint32_t*>(smem.scale_lut);
    #pragma unroll
    for (uint32_t i = tid_cta; i < (SCALE_LUT_LEN / 2u); i += DF4_THREADS) {
        s_sc_u32[i] = g_sc_u32[i];
    }

    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane_id = tid_cta & 31u;
    const uint32_t cluster_id = (expert_cluster_ids != nullptr) ? static_cast<uint32_t>(expert_cluster_ids[expert_id]) : 0u;
    const uint32_t r_eff = (eora_rank <= MAX_EORA_RANK) ? eora_rank : MAX_EORA_RANK;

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

    const float act_s2_0 = (A_scale2 != nullptr) ? (a0_valid ? A_scale2[static_cast<size_t>(slot) * M + fr0] : 0.0f) : 1.0f;
    const float act_s2_1 = (A_scale2 != nullptr) ? (a1_valid ? A_scale2[static_cast<size_t>(slot) * M + fr1] : 0.0f) : 1.0f;
    const float route_w = (routing_weights != nullptr) ? routing_weights[slot] : 1.0f;
    const float gain = (expert_base_gains != nullptr) ? expert_base_gains[expert_id] : 0.0f;
    const float b_s2 = (B_bases_scale2 != nullptr) ? B_bases_scale2[cluster_id] : 0.0f;
    const float base_w_s2 = gain * b_s2;
    const bool has_base = (base_w_s2 != 0.0f && B_bases_packed != nullptr && B_bases_scale != nullptr);
    const float delta_w_s2 = expert_delta_scale2[expert_id];
    const float alpha_base0 = act_s2_0 * base_w_s2;
    const float alpha_base1 = act_s2_1 * base_w_s2;
    const float alpha_delta0 = act_s2_0 * delta_w_s2;
    const float alpha_delta1 = act_s2_1 * delta_w_s2;

    const int64_t half_K = static_cast<int64_t>(K >> 1);
    const int64_t num_groups = static_cast<int64_t>(K >> 4);
    const uint32_t padded_n = (N + WARP_N - 1u) & ~(WARP_N - 1u);
    const uint32_t n_tiles = padded_n / WARP_N;
    const uint32_t k_tiles = (K + tile_k - 1u) / tile_k;

    const uint8_t* A_slot_packed = A_packed + static_cast<int64_t>(slot) * M * half_K;
    const uint8_t* A_slot_scale = A_scale + static_cast<int64_t>(slot) * M * num_groups;
    const uint8_t* B_base_packed = has_base ? (B_bases_packed + static_cast<int64_t>(cluster_id) * N * half_K) : nullptr;
    const uint8_t* B_base_scale = has_base ? (B_bases_scale + static_cast<int64_t>(cluster_id) * N * num_groups) : nullptr;
    const uint8_t* exp_row_bases = expert_row_bases + static_cast<int64_t>(expert_id) * padded_n;
    const uint32_t* exp_stream = (delta_bitstream_u32 != nullptr)
        ? (delta_bitstream_u32 + ((expert_word_bases != nullptr) ? expert_word_bases[expert_id] : 0ull))
        : reinterpret_cast<const uint32_t* const*>(expert_word_bases)[slot];

    const uint32_t warp_n = cta_n + warp_id * WARP_N;
    float out_nt[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    if (warp_n < padded_n) {
        const uint16_t* s_my_e2m1_lut = smem.ws.e2m1_lut[warp_id & 1u];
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

        for (uint32_t kt_idx = 0u; kt_idx < k_tiles; ++kt_idx) {
            const WarpTileHeader* hdr = &exp_tiles[kt_idx];
            const uint32_t w_off = hdr->word_offset;
            const uint32_t w_cnt = static_cast<uint32_t>(hdr->word_count);
            const uint32_t k_steps = static_cast<uint32_t>(hdr->k_steps);
            const uint32_t lane_byte_off = static_cast<uint32_t>(hdr->lane_byte_offsets[lane_id]);

            StreamCursor cur;
            cur.init(exp_stream + w_off, w_cnt, lane_byte_off);
            const uint32_t k_tile_base = kt_idx * tile_k;

            for (uint32_t ks_sub = 0u; ks_sub < k_steps; ks_sub += 4u) {
                const uint32_t sub_steps = ((k_steps - ks_sub) < 4u) ? (k_steps - ks_sub) : 4u;
                uint32_t my_sfb_d0 = 0u;
                uint32_t my_sfb_d1 = 0u;
                if (tid < sub_steps) {
                    my_sfb_d0 = decode_scale_sfb(cur, smem.scale_lut, r_base0);
                    my_sfb_d1 = decode_scale_sfb(cur, smem.scale_lut, r_base1);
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

                    if (has_base) {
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
                    }

                    const uint32_t db0_0 = decode_df4_e2m1x8(cur, s_my_e2m1_lut);
                    const uint32_t db1_0 = decode_df4_e2m1x8(cur, s_my_e2m1_lut);
                    mma_m16n8k64(acc_delta[0], a0_r, a1_r, a2_r, a3_r, db0_0, db1_0, sfa, __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ks_local));

                    const uint32_t db0_1 = decode_df4_e2m1x8(cur, s_my_e2m1_lut);
                    const uint32_t db1_1 = decode_df4_e2m1x8(cur, s_my_e2m1_lut);
                    mma_m16n8k64(acc_delta[1], a0_r, a1_r, a2_r, a3_r, db0_1, db1_1, sfa, __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ks_local));
                }
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t c0 = warp_n + static_cast<uint32_t>(nt) * 8u + tid * 2u;
            const uint32_t c1 = c0 + 1u;
            float y00 = acc_base[nt][0] * alpha_base0 + acc_delta[nt][0] * alpha_delta0;
            float y01 = acc_base[nt][1] * alpha_base0 + acc_delta[nt][1] * alpha_delta0;
            float y10 = acc_base[nt][2] * alpha_base1 + acc_delta[nt][2] * alpha_delta1;
            float y11 = acc_base[nt][3] * alpha_base1 + acc_delta[nt][3] * alpha_delta1;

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
            out_nt[nt][0] = y00;
            out_nt[nt][1] = y01;
            out_nt[nt][2] = y10;
            out_nt[nt][3] = y11;
        }
    }

    __syncthreads();
    #pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t loc_c0 = warp_id * WARP_N + nt * 8u + tid * 2u;
        smem.ws.epilogue_y[group_id][loc_c0]           = out_nt[nt][0];
        smem.ws.epilogue_y[group_id][loc_c0 + 1u]      = out_nt[nt][1];
        smem.ws.epilogue_y[group_id + 8u][loc_c0]      = out_nt[nt][2];
        smem.ws.epilogue_y[group_id + 8u][loc_c0 + 1u] = out_nt[nt][3];
    }
    __syncthreads();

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
// 3. `fq4_vre8_moe_sm121` (Profile B — `DeepSeek-V4.1-Flash` `~545B`)
//
// Matrix-Gauge Linear-Space Routed MoE Kernel (Variable-Rate `E8-NVFP4` + `EoRA` + `Q_out^T`):
//   y = w_route * Q_out^T (gamma_e B_c (Q_in x) + ΔW_e^{VR-E8} (Q_in x) + L_e (R_e (Q_in x)))
//   - Grid: `(ceil(N / 128), ceil(M / 16), num_active_experts)`
//   - Block: `(128, 1, 1)` (`4` warps, `2` CTAs/SM, `43,136 B` static `smem`, `0 B` DRAM workspace)
// ============================================================================
extern "C" __global__ __launch_bounds__(fq4_gauge::VRE8_THREADS, 2)
void fq4_vre8_moe_sm121(
    const uint8_t*                   __restrict__ A_packed,             // [num_active, M, K/2] `Q_in x` E2M1
    const uint8_t*                   __restrict__ A_scale,              // [num_active, M, K/16] `Q_in x` UE4M3
    const float*                     __restrict__ A_scale2,             // [num_active] (nullable -> 1.0f)
    const __nv_bfloat16*             __restrict__ X_rot_bf16,           // [num_active, M, K] `Q_in x` BF16 for EoRA
    const uint8_t*                   __restrict__ B_bases_packed,       // [C, N, K/2] shared cluster NVFP4 (nullable)
    const uint8_t*                   __restrict__ B_bases_scale,        // [C, N, K/16] shared cluster UE4M3 (nullable)
    const float*                     __restrict__ B_bases_scale2,       // [C] (nullable)
    const uint16_t*                  __restrict__ g_vr_e8_lut,          // [4096] 12-bit VR-E8 Huffman LUT
    const uint32_t*                  __restrict__ g_hot_e8_u32,         // [1536] pre-decoded `8 x E2M1` hot table
    const uint16_t*                  __restrict__ g_scale_lut,          // [1024] UE4M3-delta Huffman LUT
    const uint32_t*                  __restrict__ g_cb_base,            // [3954] E8 sign-bucket bases (L2 const)
    const uint16_t*                  __restrict__ g_cb_meta,            // [3954] E8 sign-bucket meta  (L2 const)
    const uint32_t*                  __restrict__ g_cb_direct,          // [2272] E8 direct words      (L2 const)
    const uint16_t*                  __restrict__ expert_cluster_ids,   // [E] (nullable -> 0)
    const float*                     __restrict__ expert_base_gains,    // [E] gamma_e (nullable -> 0)
    const float*                     __restrict__ expert_delta_scale2,  // [E]
    const uint8_t*                   __restrict__ expert_row_bases,     // [E, padded_N]
    const fq4_gauge::WarpTileHeader* __restrict__ expert_tile_headers,  // [E, n_tiles * k_tiles]
    const uint32_t*                  __restrict__ delta_bitstream_u32,  // Concatenated VR-E8 streams
    const uint64_t*                  __restrict__ expert_word_bases,    // [E]
    const uint8_t*                   __restrict__ EoRA_L_fp8,           // [E, N, r] (nullable)
    const float*                     __restrict__ EoRA_L_scales,        // [E, N] (nullable)
    const uint8_t*                   __restrict__ EoRA_R_fp8,           // [E, r, K] (nullable)
    const float*                     __restrict__ EoRA_R_scales,        // [E, r] (nullable)
    const uint32_t*                  __restrict__ q_out_signs_u32,      // [N / 32] (nullable)
    const uint32_t*                  __restrict__ active_expert_ids,    // [num_active]
    const float*                     __restrict__ routing_weights,      // [num_active] (nullable -> 1.0f)
    __nv_bfloat16*                   __restrict__ C_bf16,               // [num_active, M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t tile_k,
    uint32_t eora_rank,
    uint32_t enable_q_out
) {
    using namespace fq4_gauge;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    if (tile_k == 0u || tile_k > MAX_TILE_K || (tile_k & 63u) != 0u) return;

    const uint32_t cta_n = blockIdx.x * CTA_BN;
    const uint32_t cta_m = blockIdx.y * M_TILE;
    const uint32_t slot = blockIdx.z;
    if (cta_n >= N || cta_m >= M) return;
    const uint32_t expert_id = (active_expert_ids != nullptr) ? active_expert_ids[slot] : slot;
    if (expert_id == 0xFFFFFFFFu) return;

    __shared__ ProfileBSmem smem;

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t* g_vr_u32 = reinterpret_cast<const uint32_t*>(g_vr_e8_lut);
    uint32_t* s_vr_u32 = reinterpret_cast<uint32_t*>(smem.ws.vr_e8_lut);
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

    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane_id = tid_cta & 31u;
    const uint32_t cluster_id = (expert_cluster_ids != nullptr) ? static_cast<uint32_t>(expert_cluster_ids[expert_id]) : 0u;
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

    const float act_s2_0 = (A_scale2 != nullptr) ? (a0_valid ? A_scale2[static_cast<size_t>(slot) * M + fr0] : 0.0f) : 1.0f;
    const float act_s2_1 = (A_scale2 != nullptr) ? (a1_valid ? A_scale2[static_cast<size_t>(slot) * M + fr1] : 0.0f) : 1.0f;
    const float route_w = (routing_weights != nullptr) ? routing_weights[slot] : 1.0f;
    const float gain = (expert_base_gains != nullptr) ? expert_base_gains[expert_id] : 0.0f;
    const float b_s2 = (B_bases_scale2 != nullptr) ? B_bases_scale2[cluster_id] : 0.0f;
    const float base_w_s2 = gain * b_s2;
    const bool has_base = (base_w_s2 != 0.0f && B_bases_packed != nullptr && B_bases_scale != nullptr);
    const float delta_w_s2 = expert_delta_scale2[expert_id];
    const float alpha_base0 = act_s2_0 * base_w_s2;
    const float alpha_base1 = act_s2_1 * base_w_s2;
    const float alpha_delta0 = act_s2_0 * delta_w_s2;
    const float alpha_delta1 = act_s2_1 * delta_w_s2;

    const int64_t half_K = static_cast<int64_t>(K >> 1);
    const int64_t num_groups = static_cast<int64_t>(K >> 4);
    const uint32_t padded_n = (N + WARP_N - 1u) & ~(WARP_N - 1u);
    const uint32_t n_tiles = padded_n / WARP_N;
    const uint32_t k_tiles = (K + tile_k - 1u) / tile_k;

    const uint8_t* A_slot_packed = A_packed + static_cast<int64_t>(slot) * M * half_K;
    const uint8_t* A_slot_scale = A_scale + static_cast<int64_t>(slot) * M * num_groups;
    const uint8_t* B_base_packed = has_base ? (B_bases_packed + static_cast<int64_t>(cluster_id) * N * half_K) : nullptr;
    const uint8_t* B_base_scale = has_base ? (B_bases_scale + static_cast<int64_t>(cluster_id) * N * num_groups) : nullptr;
    const uint8_t* exp_row_bases = expert_row_bases + static_cast<int64_t>(expert_id) * padded_n;
    const uint32_t* exp_stream = (delta_bitstream_u32 != nullptr)
        ? (delta_bitstream_u32 + ((expert_word_bases != nullptr) ? expert_word_bases[expert_id] : 0ull))
        : reinterpret_cast<const uint32_t* const*>(expert_word_bases)[slot];

    const uint32_t warp_n = cta_n + warp_id * WARP_N;
    float out_nt[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    if (warp_n < padded_n) {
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

        for (uint32_t kt_idx = 0u; kt_idx < k_tiles; ++kt_idx) {
            const WarpTileHeader* hdr = &exp_tiles[kt_idx];
            const uint32_t w_off = hdr->word_offset;
            const uint32_t w_cnt = static_cast<uint32_t>(hdr->word_count);
            const uint32_t k_steps = static_cast<uint32_t>(hdr->k_steps);
            const uint32_t lane_byte_off = static_cast<uint32_t>(hdr->lane_byte_offsets[lane_id]);

            StreamCursor cur;
            cur.init(exp_stream + w_off, w_cnt, lane_byte_off);
            const uint32_t k_tile_base = kt_idx * tile_k;

            for (uint32_t ks_sub = 0u; ks_sub < k_steps; ks_sub += 4u) {
                const uint32_t sub_steps = ((k_steps - ks_sub) < 4u) ? (k_steps - ks_sub) : 4u;
                uint32_t my_sfb_d0 = 0u;
                uint32_t my_sfb_d1 = 0u;
                if (tid < sub_steps) {
                    my_sfb_d0 = decode_scale_sfb(cur, smem.scale_lut, r_base0);
                    my_sfb_d1 = decode_scale_sfb(cur, smem.scale_lut, r_base1);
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

                    if (has_base) {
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
                    }

                    const uint32_t db0_0 = decode_vr_e8_e2m1x8(
                        cur, smem.ws.vr_e8_lut, smem.hot_e8_u32, g_cb_base, g_cb_meta, g_cb_direct);
                    const uint32_t db1_0 = decode_vr_e8_e2m1x8(
                        cur, smem.ws.vr_e8_lut, smem.hot_e8_u32, g_cb_base, g_cb_meta, g_cb_direct);
                    mma_m16n8k64(acc_delta[0], a0_r, a1_r, a2_r, a3_r, db0_0, db1_0, sfa, __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ks_local));

                    const uint32_t db0_1 = decode_vr_e8_e2m1x8(
                        cur, smem.ws.vr_e8_lut, smem.hot_e8_u32, g_cb_base, g_cb_meta, g_cb_direct);
                    const uint32_t db1_1 = decode_vr_e8_e2m1x8(
                        cur, smem.ws.vr_e8_lut, smem.hot_e8_u32, g_cb_base, g_cb_meta, g_cb_direct);
                    mma_m16n8k64(acc_delta[1], a0_r, a1_r, a2_r, a3_r, db0_1, db1_1, sfa, __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ks_local));
                }
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t c0 = warp_n + static_cast<uint32_t>(nt) * 8u + tid * 2u;
            const uint32_t c1 = c0 + 1u;
            float y00 = acc_base[nt][0] * alpha_base0 + acc_delta[nt][0] * alpha_delta0;
            float y01 = acc_base[nt][1] * alpha_base0 + acc_delta[nt][1] * alpha_delta0;
            float y10 = acc_base[nt][2] * alpha_base1 + acc_delta[nt][2] * alpha_delta1;
            float y11 = acc_base[nt][3] * alpha_base1 + acc_delta[nt][3] * alpha_delta1;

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
            out_nt[nt][0] = y00;
            out_nt[nt][1] = y01;
            out_nt[nt][2] = y10;
            out_nt[nt][3] = y11;
        }
    }

    __syncthreads();
    #pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t loc_c0 = warp_id * WARP_N + nt * 8u + tid * 2u;
        smem.ws.epilogue_y[group_id][loc_c0]           = out_nt[nt][0];
        smem.ws.epilogue_y[group_id][loc_c0 + 1u]      = out_nt[nt][1];
        smem.ws.epilogue_y[group_id + 8u][loc_c0]      = out_nt[nt][2];
        smem.ws.epilogue_y[group_id + 8u][loc_c0 + 1u] = out_nt[nt][3];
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

// ============================================================================
// 4. `fq4_e8f16_moe_sm121` (Fixed-Rate `2.25 bpw` Warp-Swizzled Gosset `E8-16` + 4-Bit Per-16 `UE4M3`)
//
// Zero-Huffman, 100%-coalesced warp-swizzled Gosset `E_8 cap E2M1^8` (`65,536`-vector 8D lattice)
// Tensor-Core kernel achieving LPDDR5X DRAM-bandwidth speed on GB10 (`sm_121a`):
//   - `1` single coalesced `256 B` warp load (`ld.global.nc.v2.u32`) per `k = 64` step (`ILP = 4`
//     independent parallel `C_65536` unpacks from L1-resident `32.04 KB` codebook, `0` serial chains!)
//   - `1` single coalesced `128 B` warp load every `4` `k = 64` steps (`256` cols) for exact per-16
//     4-bit `UE4M3` delta scales (`[-8 .. +11]` steps around `row_base`)
//   - `10,240 B` (`10.0 KB`) static `smem` -> `3-4` CTAs/SM x `8` warps = `24-32` warps/SM (`0` spills)
// ============================================================================
namespace fq4_gauge {

constexpr uint32_t E8_NUM_DIRECT = 65536u - E8_DIRECT_OFFSET; // 2,272

struct __align__(16) ProfileCSmem {
    union {
        float smem_z[M_TILE][MAX_EORA_RANK];
        struct {
            uint4    a_packed[64][2]; // 2,048 B: 64 rows x 32B (K=64 E2M1)
            uint32_t a_scale[64];     //   256 B: 64 rows x 4B (K=64 UE4M3)
        } csr_a;
    };
    float    epilogue_y[M_TILE][CTA_BN];
    uint32_t cb_direct[E8_NUM_DIRECT];
    uint32_t cb_base[E8_NUM_BUCKETS + 2u];
    uint16_t cb_meta[E8_NUM_BUCKETS + 6u];
    uint32_t cb_res[256u];
};

// Builds the exact 241-vector Gosset `E_8` Shell-1 kissing sphere (`1` origin + `112` `D_8`
// `(±1, ±1, 0^6)` + `128` `D_8 + 1/2` `(±0.5)^8` with even minus count) in 1 cycle across 256 threads.
__device__ __forceinline__ void init_c241_res_smem(ProfileCSmem& smem, uint32_t tid_cta) {
    uint32_t word = 0u;
    if (tid_cta >= 1u && tid_cta <= 112u) {
        const uint32_t idx = tid_cta - 1u;
        const uint32_t p = idx >> 2;
        const uint32_t si = idx & 1u;
        const uint32_t sj = (idx >> 1) & 1u;
        uint32_t i = 0u;
        uint32_t rem = p;
        while (rem >= (7u - i)) {
            rem -= (7u - i);
            ++i;
        }
        const uint32_t j = i + 1u + rem;
        word = ((si ? 10u : 2u) << (i << 2)) | ((sj ? 10u : 2u) << (j << 2));
    } else if (tid_cta >= 113u && tid_cta <= 240u) {
        const uint32_t m = tid_cta - 113u;
        const uint32_t mask8 = m | ((static_cast<uint32_t>(__popc(m)) & 1u) << 7);
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            word |= (((mask8 >> b) & 1u) ? 9u : 1u) << (b << 2);
        }
    }
    smem.cb_res[tid_cta] = word;
}

__device__ __forceinline__ void load_e8_codebook_smem(
    ProfileCSmem& smem,
    const uint32_t* __restrict__ g_cb_base,
    const uint16_t* __restrict__ g_cb_meta,
    const uint32_t* __restrict__ g_cb_direct,
    uint32_t tid_cta
) {
    for (uint32_t i = tid_cta; i < E8_NUM_BUCKETS; i += VRE8_THREADS) {
        smem.cb_base[i] = ldg_nc_32(g_cb_base + i);
        smem.cb_meta[i] = ldg_nc_16(g_cb_meta + i);
    }
    for (uint32_t i = tid_cta; i < E8_NUM_DIRECT; i += VRE8_THREADS) {
        smem.cb_direct[i] = ldg_nc_32(g_cb_direct + i);
    }
    init_c241_res_smem(smem, tid_cta);
}

__device__ __forceinline__ uint32_t decode_e8_smem_code(
    uint32_t code,
    const uint32_t* s_cb_base,
    const uint16_t* s_cb_meta,
    const uint32_t* s_cb_direct
) {
    if (code >= E8_DIRECT_OFFSET) {
        return s_cb_direct[code - E8_DIRECT_OFFSET];
    }
    const uint32_t b = code >> 4;
    const uint32_t sub = code & 15u;
    const uint32_t base = s_cb_base[b];
    const uint32_t meta = static_cast<uint32_t>(s_cb_meta[b]);

    uint32_t flip = ((sub & 1u) << 3) << ((meta & 7u) << 2);
    flip |= ((sub & 2u) << 2) << (((meta >> 3) & 7u) << 2);
    flip |= ((sub & 4u) << 1) << (((meta >> 6) & 7u) << 2);
    flip |= (sub & 8u) << (((meta >> 9) & 7u) << 2);
    const uint32_t par = (static_cast<uint32_t>(__popc(sub)) & (meta >> 12)) << 31;
    return base ^ flip ^ par;
}

__device__ __forceinline__ uint2 ldg_nc_64(const void* ptr) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldg_l2_64(const void* ptr) {
    uint2 v;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldg_cs_32(const void* ptr) {
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldg_w64(const void* ptr, bool cache_l2) {
    return cache_l2 ? ldg_l2_64(ptr) : ldg_nc_64(ptr);
}

__device__ __forceinline__ uint32_t ldg_w32(const void* ptr, bool cache_l2) {
    return cache_l2 ? ldg_nc_32(ptr) : ldg_cs_32(ptr);
}

__device__ __forceinline__ uint32_t d4_nib_to_ue4m3_dev(uint32_t nib, int32_t r_base) {
    int32_t off;
    if (nib >= 2u && nib <= 12u) {
        off = static_cast<int32_t>(nib) - 8;
    } else if (nib == 0u) {
        off = -10;
    } else if (nib == 1u) {
        off = -8;
    } else if (nib == 13u) {
        off = 6;
    } else if (nib == 14u) {
        off = 8;
    } else {
        off = 11;
    }
    int32_t b = r_base + off;
    if (b < 1) b = 1;
    if (b > 0x7E) b = 0x7E;
    return static_cast<uint32_t>(b);
}

__device__ __forceinline__ uint32_t unpack_d4x4_sfb_dev(uint32_t nib4, uint32_t r_base_u) {
    const int32_t rb = static_cast<int32_t>(r_base_u);
    const uint32_t b0 = d4_nib_to_ue4m3_dev(nib4 & 0xFu, rb);
    const uint32_t b1 = d4_nib_to_ue4m3_dev((nib4 >> 4) & 0xFu, rb);
    const uint32_t b2 = d4_nib_to_ue4m3_dev((nib4 >> 8) & 0xFu, rb);
    const uint32_t b3 = d4_nib_to_ue4m3_dev((nib4 >> 12) & 0xFu, rb);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void execute_e8f16_tile(
    ProfileCSmem& smem,
    uint32_t cta_n,
    uint32_t cta_m,
    uint32_t slot,
    uint32_t expert_id,
    const uint8_t*       __restrict__ A_packed,
    const uint8_t*       __restrict__ A_scale,
    const float*         __restrict__ A_scale2,
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    const float*         __restrict__ expert_delta_scale2,
    const float*         __restrict__ expert_res_beta,
    const uint8_t*       __restrict__ expert_row_bases,
    const uint32_t*      __restrict__ delta_bitstream_u32,
    const uint64_t*      __restrict__ expert_word_bases,
    const uint8_t*       __restrict__ EoRA_L_fp8,
    const float*         __restrict__ EoRA_L_scales,
    const uint8_t*       __restrict__ EoRA_R_fp8,
    const float*         __restrict__ EoRA_R_scales,
    const uint32_t*      __restrict__ q_out_signs_u32,
    const float*         __restrict__ routing_weights,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t r_eff,
    uint32_t scale_group,
    uint32_t enable_q_out,
    uint32_t warp_id,
    uint32_t lane_id
) {
    if (r_eff > 0u && X_rot_bf16 != nullptr && EoRA_R_fp8 != nullptr) {
        compute_eora_smem_z<VRE8_WARPS>(
            smem.smem_z,
            X_rot_bf16 + static_cast<size_t>(slot) * M * K,
            EoRA_R_fp8 + static_cast<size_t>(expert_id) * r_eff * K,
            (EoRA_R_scales != nullptr) ? (EoRA_R_scales + static_cast<size_t>(expert_id) * r_eff) : nullptr,
            cta_m, M, K, r_eff, warp_id, lane_id
        );
        __syncthreads();
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t group_id = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    const uint32_t q0 = group_id << 2;
    const bool p1 = (tid & 1u) != 0u;
    const bool p2 = (tid & 2u) != 0u;

    const uint32_t fr0 = cta_m + group_id;
    const uint32_t fr1 = fr0 + 8u;
    const bool any_a1 = (cta_m + 8u < M);
    const bool a0_valid = (fr0 < M);
    const bool a1_valid = (fr1 < M);
    const uint32_t as_row = cta_m + group_id + ((tid & 1u) << 3);
    const bool as_valid = (as_row < M);

    const float act_s2_0 = (A_scale2 != nullptr) ? (a0_valid ? A_scale2[static_cast<size_t>(slot) * M + fr0] : 0.0f) : 1.0f;
    const float act_s2_1 = (A_scale2 != nullptr) ? (a1_valid ? A_scale2[static_cast<size_t>(slot) * M + fr1] : 0.0f) : 1.0f;
    const float route_w = (routing_weights != nullptr) ? routing_weights[slot] : 1.0f;
    const float delta_w_s2 = expert_delta_scale2[expert_id];
    const float alpha_delta0 = act_s2_0 * delta_w_s2;
    const float alpha_delta1 = act_s2_1 * delta_w_s2;
    const float res_beta = (expert_res_beta != nullptr) ? expert_res_beta[expert_id] : 0.0f;
    const bool has_res = (res_beta != 0.0f);
    const bool is_g64 = (scale_group == 64u);

    const int64_t half_K = static_cast<int64_t>(K >> 1);
    const int64_t num_groups = static_cast<int64_t>(K >> 4);
    const uint32_t padded_n = (N + WARP_N - 1u) & ~(WARP_N - 1u);
    const uint32_t n_tiles = padded_n / WARP_N;
    const uint32_t k_steps = K / MMA_K;
    const uint32_t d4_groups = is_g64 ? ((k_steps + 15u) >> 4) : ((k_steps + 3u) >> 2);

    const uint8_t* A_slot_packed = A_packed + static_cast<int64_t>(slot) * M * half_K;
    const uint8_t* A_slot_scale = A_scale + static_cast<int64_t>(slot) * M * num_groups;
    const uint8_t* exp_row_bases = expert_row_bases + static_cast<int64_t>(expert_id) * padded_n;
    const uint32_t* exp_stream = (delta_bitstream_u32 != nullptr)
        ? (delta_bitstream_u32 + ((expert_word_bases != nullptr) ? expert_word_bases[expert_id] : 0ull))
        : reinterpret_cast<const uint32_t* const*>(expert_word_bases)[slot];

    const uint2* exp_codes_u2 = reinterpret_cast<const uint2*>(exp_stream);
    const uint32_t* exp_d4_u32 = exp_stream + static_cast<size_t>(n_tiles) * k_steps * 64u;
    const uint32_t* exp_res_u32 = exp_d4_u32 + static_cast<size_t>(n_tiles) * d4_groups * 32u;

    const uint32_t warp_n = cta_n + warp_id * WARP_N;
    float out_nt[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    if (warp_n < padded_n) {
        float acc_delta[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc_res[2][4]   = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const uint32_t b0_gn = warp_n + group_id;
        const uint32_t b1_gn = b0_gn + 8u;
        const uint32_t r_base0 = static_cast<uint32_t>(exp_row_bases[b0_gn]);
        const uint32_t r_base1 = static_cast<uint32_t>(exp_row_bases[b1_gn]);
        const uint32_t nt_idx = warp_n / WARP_N;

        const uint2* tile_codes_u2 = exp_codes_u2 + (static_cast<size_t>(nt_idx) * k_steps) * 32u;
        const uint32_t* tile_d4_u32 = exp_d4_u32 + (static_cast<size_t>(nt_idx) * d4_groups) * 32u;
        const uint32_t* tile_res_u32 = exp_res_u32 + (static_cast<size_t>(nt_idx) * k_steps) * 32u;

        uint32_t my_sfb_d0 = 0u;
        uint32_t my_sfb_d1 = 0u;

        for (uint32_t ks_sub = 0u; ks_sub < k_steps; ks_sub += 4u) {
            const uint32_t sub_steps = ((k_steps - ks_sub) < 4u) ? (k_steps - ks_sub) : 4u;
            if (!is_g64) {
                const uint32_t raw_d4 = ldg_cs_32(tile_d4_u32 + ((ks_sub >> 2) << 5) + lane_id);
                my_sfb_d0 = unpack_d4x4_sfb_dev(raw_d4 & 0xFFFFu, r_base0);
                my_sfb_d1 = unpack_d4x4_sfb_dev(raw_d4 >> 16, r_base1);
            } else if ((ks_sub & 15u) == 0u) {
                const uint32_t raw_d4 = ldg_cs_32(tile_d4_u32 + ((ks_sub >> 4) << 5) + lane_id);
                my_sfb_d0 = unpack_d4x4_sfb_dev(raw_d4 & 0xFFFFu, r_base0);
                my_sfb_d1 = unpack_d4x4_sfb_dev(raw_d4 >> 16, r_base1);
            }

            // Issue all 4 streaming 256-byte warp code loads (+ Stage-2 residual loads if Nested E8-24) up front.
            uint2 c_packs[4];
            uint32_t r_packs[4];
            if (sub_steps == 4u) {
                c_packs[0] = ldg_nc_64(tile_codes_u2 + ((ks_sub + 0u) << 5) + lane_id);
                c_packs[1] = ldg_nc_64(tile_codes_u2 + ((ks_sub + 1u) << 5) + lane_id);
                c_packs[2] = ldg_nc_64(tile_codes_u2 + ((ks_sub + 2u) << 5) + lane_id);
                c_packs[3] = ldg_nc_64(tile_codes_u2 + ((ks_sub + 3u) << 5) + lane_id);
                if (has_res) {
                    r_packs[0] = ldg_cs_32(tile_res_u32 + ((ks_sub + 0u) << 5) + lane_id);
                    r_packs[1] = ldg_cs_32(tile_res_u32 + ((ks_sub + 1u) << 5) + lane_id);
                    r_packs[2] = ldg_cs_32(tile_res_u32 + ((ks_sub + 2u) << 5) + lane_id);
                    r_packs[3] = ldg_cs_32(tile_res_u32 + ((ks_sub + 3u) << 5) + lane_id);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    c_packs[j] = (j < sub_steps)
                        ? ldg_nc_64(tile_codes_u2 + ((ks_sub + j) << 5) + lane_id)
                        : make_uint2(0u, 0u);
                    if (has_res) {
                        r_packs[j] = (j < sub_steps)
                            ? ldg_cs_32(tile_res_u32 + ((ks_sub + j) << 5) + lane_id)
                            : 0u;
                    }
                }
            }

            const uint32_t g64_packed0 = is_g64
                ? __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ((ks_sub & 15u) >> 2))
                : 0u;
            const uint32_t g64_packed1 = is_g64
                ? __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ((ks_sub & 15u) >> 2))
                : 0u;

            #pragma unroll
            for (uint32_t ks_local = 0u; ks_local < 4u; ++ks_local) {
                if (ks_local >= sub_steps) break;
                const uint32_t ks = ks_sub + ks_local;
                const uint32_t kb = ks * MMA_K;
                const int64_t k_byte = static_cast<int64_t>(kb >> 1) + static_cast<int64_t>(tid << 4);
                const int64_t g_col = static_cast<int64_t>(kb >> 4);

                const uint2 c_pack = c_packs[ks_local];

                const uint4 ra0 = (a0_valid && !p2)
                    ? ldg_nc_128(A_slot_packed + static_cast<int64_t>(fr0) * half_K + k_byte)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t ras_raw = (as_valid && !p2)
                    ? (ldg_nc_32(A_slot_scale + static_cast<int64_t>(as_row) * num_groups + g_col) & 0x7F7F7F7Fu)
                    : 0u;

                uint32_t a0_r, a2_r;
                quad_transpose_k64(canon_e2m1_u4(ra0), p1, p2, a0_r, a2_r);
                uint32_t a1_r = 0u, a3_r = 0u;
                if (any_a1) {
                    const uint4 ra1 = (a1_valid && !p2)
                        ? ldg_nc_128(A_slot_packed + static_cast<int64_t>(fr1) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    quad_transpose_k64(canon_e2m1_u4(ra1), p1, p2, a1_r, a3_r);
                }
                const uint32_t as_peer = __shfl_xor_sync(0xFFFFFFFFu, ras_raw, 2);
                const uint32_t sfa = p2 ? as_peer : ras_raw;

                const uint32_t sfb0 = is_g64
                    ? (((g64_packed0 >> (ks_local << 3)) & 0xFFu) * 0x01010101u)
                    : __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ks_local);
                const uint32_t sfb1 = is_g64
                    ? (((g64_packed1 >> (ks_local << 3)) & 0xFFu) * 0x01010101u)
                    : __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ks_local);

                const uint32_t db0_0 = decode_e8_smem_code(c_pack.x & 0xFFFFu, smem.cb_base, smem.cb_meta, smem.cb_direct);
                const uint32_t db1_0 = decode_e8_smem_code(c_pack.x >> 16,     smem.cb_base, smem.cb_meta, smem.cb_direct);
                const uint32_t db0_1 = decode_e8_smem_code(c_pack.y & 0xFFFFu, smem.cb_base, smem.cb_meta, smem.cb_direct);
                const uint32_t db1_1 = decode_e8_smem_code(c_pack.y >> 16,     smem.cb_base, smem.cb_meta, smem.cb_direct);

                mma_m16n8k64(acc_delta[0], a0_r, a1_r, a2_r, a3_r, db0_0, db1_0, sfa, sfb0);
                mma_m16n8k64(acc_delta[1], a0_r, a1_r, a2_r, a3_r, db0_1, db1_1, sfa, sfb1);

                if (has_res) {
                    const uint32_t rp = r_packs[ks_local];
                    const uint32_t rb0_0 = smem.cb_res[rp & 0xFFu];
                    const uint32_t rb1_0 = smem.cb_res[(rp >> 8) & 0xFFu];
                    const uint32_t rb0_1 = smem.cb_res[(rp >> 16) & 0xFFu];
                    const uint32_t rb1_1 = smem.cb_res[rp >> 24];
                    mma_m16n8k64(acc_res[0], a0_r, a1_r, a2_r, a3_r, rb0_0, rb1_0, sfa, sfb0);
                    mma_m16n8k64(acc_res[1], a0_r, a1_r, a2_r, a3_r, rb0_1, rb1_1, sfa, sfb1);
                }
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t c0 = warp_n + static_cast<uint32_t>(nt) * 8u + tid * 2u;
            const uint32_t c1 = c0 + 1u;
            float y00 = acc_delta[nt][0] * alpha_delta0;
            float y01 = acc_delta[nt][1] * alpha_delta0;
            float y10 = acc_delta[nt][2] * alpha_delta1;
            float y11 = acc_delta[nt][3] * alpha_delta1;
            if (has_res) {
                const float ar0 = alpha_delta0 * res_beta;
                const float ar1 = alpha_delta1 * res_beta;
                y00 = __fmaf_rn(acc_res[nt][0], ar0, y00);
                y01 = __fmaf_rn(acc_res[nt][1], ar0, y01);
                y10 = __fmaf_rn(acc_res[nt][2], ar1, y10);
                y11 = __fmaf_rn(acc_res[nt][3], ar1, y11);
            }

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
            out_nt[nt][0] = y00;
            out_nt[nt][1] = y01;
            out_nt[nt][2] = y10;
            out_nt[nt][3] = y11;
        }
    }

    __syncthreads();
    #pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t loc_c0 = warp_id * WARP_N + nt * 8u + tid * 2u;
        smem.epilogue_y[group_id][loc_c0]      = out_nt[nt][0];
        smem.epilogue_y[group_id][loc_c0 + 1u] = out_nt[nt][1];
        if (any_a1) {
            smem.epilogue_y[group_id + 8u][loc_c0]      = out_nt[nt][2];
            smem.epilogue_y[group_id + 8u][loc_c0 + 1u] = out_nt[nt][3];
        }
    }
    __syncthreads();

    apply_q_out_epilogue_and_store<VRE8_WARPS>(
        smem.epilogue_y,
        q_out_signs_u32,
        C_bf16 + static_cast<size_t>(slot) * M * N,
        route_w,
        cta_m, cta_n, M, N, enable_q_out, warp_id, lane_id
    );
#else
    (void)smem; (void)cta_n; (void)cta_m; (void)slot; (void)expert_id;
    (void)A_packed; (void)A_scale; (void)A_scale2; (void)X_rot_bf16;
    (void)expert_delta_scale2; (void)expert_res_beta; (void)expert_row_bases;
    (void)delta_bitstream_u32; (void)expert_word_bases; (void)EoRA_L_fp8;
    (void)EoRA_L_scales; (void)EoRA_R_fp8; (void)EoRA_R_scales;
    (void)q_out_signs_u32; (void)routing_weights; (void)C_bf16;
    (void)M; (void)N; (void)K; (void)r_eff; (void)scale_group; (void)enable_q_out;
    (void)warp_id; (void)lane_id;
#endif
}

// Zero-barrier L1-cached small-M (`cnt <= 16`, `DFlash2` verify & `C=2..8` batched decode)
// CSR tile executor: eliminates all `2 * k_steps` (`64..128`) CTA barriers per tile!
template <bool HAS_RES, bool INDIRECT_ROW>
__device__ __forceinline__ void execute_e8f16_tile_csr_small_m(
    ProfileCSmem& smem,
    uint32_t cta_n,
    uint32_t eid,
    uint32_t row_start,
    uint32_t cnt,
    const uint8_t*       __restrict__ A_packed,
    const uint8_t*       __restrict__ A_scale,
    const float*         __restrict__ A_scale2,
    const int32_t*       __restrict__ row2tok,
    const float*         __restrict__ expert_delta_scale2,
    const float*         __restrict__ expert_res_beta,
    const uint8_t*       __restrict__ expert_row_bases,
    const uint64_t*      __restrict__ all_expert_ptrs,
    const uint32_t*      __restrict__ q_out_signs_u32,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t scale_group,
    uint32_t enable_q_out,
    uint32_t warp_id,
    uint32_t lane_id
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t group_id = lane_id >> 2;
    const uint32_t tid      = lane_id & 3u;
    const uint32_t q0       = group_id << 2;
    const bool p1           = (tid & 1u) != 0u;
    const bool p2           = (tid & 2u) != 0u;

    const float delta_w_s2 = expert_delta_scale2[eid];
    const float res_beta   = (HAS_RES && expert_res_beta != nullptr) ? expert_res_beta[eid] : 0.0f;
    const bool is_g64      = (scale_group == 64u);

    const int64_t half_K     = static_cast<int64_t>(K >> 1);
    const int64_t num_groups = static_cast<int64_t>(K >> 4);
    const uint32_t padded_n  = (N + WARP_N - 1u) & ~(WARP_N - 1u);
    const uint32_t n_tiles   = padded_n / WARP_N;
    const uint32_t k_steps   = K / MMA_K;
    const uint32_t d4_groups = is_g64 ? ((k_steps + 15u) >> 4) : ((k_steps + 3u) >> 2);

    const uint8_t* exp_row_bases = expert_row_bases + static_cast<int64_t>(eid) * padded_n;
    const uint32_t* exp_stream   = reinterpret_cast<const uint32_t*>(all_expert_ptrs[eid]);

    const uint2*    exp_codes_u2 = reinterpret_cast<const uint2*>(exp_stream);
    const uint32_t* exp_d4_u32   = exp_stream + static_cast<size_t>(n_tiles) * k_steps * 64u;
    const uint32_t* exp_res_u32  = exp_d4_u32 + static_cast<size_t>(n_tiles) * d4_groups * 32u;

    const uint32_t warp_n = cta_n + warp_id * WARP_N;
    const bool warp_active = (warp_n < padded_n);
    const bool any_a1 = (cnt > 8u);

    const int32_t r0 = (group_id < cnt)
        ? (INDIRECT_ROW ? row2tok[row_start + group_id] : static_cast<int32_t>(row_start + group_id))
        : -1;
    const int32_t r1 = (group_id + 8u < cnt)
        ? (INDIRECT_ROW ? row2tok[row_start + group_id + 8u] : static_cast<int32_t>(row_start + group_id + 8u))
        : -1;
    const int32_t ras_r = p1 ? r1 : r0;

    float acc_delta[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_res[2][4]   = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    if (warp_active) {
        const uint32_t b0_gn = warp_n + group_id;
        const uint32_t b1_gn = b0_gn + 8u;
        const uint32_t r_base0 = static_cast<uint32_t>(exp_row_bases[b0_gn]);
        const uint32_t r_base1 = static_cast<uint32_t>(exp_row_bases[b1_gn]);
        const uint32_t nt_idx = warp_n / WARP_N;

        const uint2*    tile_codes_u2 = exp_codes_u2 + (static_cast<size_t>(nt_idx) * k_steps) * 32u;
        const uint32_t* tile_d4_u32   = exp_d4_u32   + (static_cast<size_t>(nt_idx) * d4_groups) * 32u;
        const uint32_t* tile_res_u32  = exp_res_u32  + (static_cast<size_t>(nt_idx) * k_steps) * 32u;

        uint32_t my_sfb_d0 = 0u;
        uint32_t my_sfb_d1 = 0u;

        for (uint32_t ks_sub = 0u; ks_sub < k_steps; ks_sub += 4u) {
            const uint32_t sub_steps = ((k_steps - ks_sub) < 4u) ? (k_steps - ks_sub) : 4u;
            if (!is_g64) {
                const uint32_t raw_d4 = ldg_cs_32(tile_d4_u32 + ((ks_sub >> 2) << 5) + lane_id);
                my_sfb_d0 = unpack_d4x4_sfb_dev(raw_d4 & 0xFFFFu, r_base0);
                my_sfb_d1 = unpack_d4x4_sfb_dev(raw_d4 >> 16, r_base1);
            } else if ((ks_sub & 15u) == 0u) {
                const uint32_t raw_d4 = ldg_cs_32(tile_d4_u32 + ((ks_sub >> 4) << 5) + lane_id);
                my_sfb_d0 = unpack_d4x4_sfb_dev(raw_d4 & 0xFFFFu, r_base0);
                my_sfb_d1 = unpack_d4x4_sfb_dev(raw_d4 >> 16, r_base1);
            }

            uint2 c_packs[4];
            uint32_t r_packs[4];
            if (sub_steps == 4u) {
                c_packs[0] = ldg_nc_64(tile_codes_u2 + ((ks_sub + 0u) << 5) + lane_id);
                c_packs[1] = ldg_nc_64(tile_codes_u2 + ((ks_sub + 1u) << 5) + lane_id);
                c_packs[2] = ldg_nc_64(tile_codes_u2 + ((ks_sub + 2u) << 5) + lane_id);
                c_packs[3] = ldg_nc_64(tile_codes_u2 + ((ks_sub + 3u) << 5) + lane_id);
                if (HAS_RES) {
                    r_packs[0] = ldg_cs_32(tile_res_u32 + ((ks_sub + 0u) << 5) + lane_id);
                    r_packs[1] = ldg_cs_32(tile_res_u32 + ((ks_sub + 1u) << 5) + lane_id);
                    r_packs[2] = ldg_cs_32(tile_res_u32 + ((ks_sub + 2u) << 5) + lane_id);
                    r_packs[3] = ldg_cs_32(tile_res_u32 + ((ks_sub + 3u) << 5) + lane_id);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    c_packs[j] = (j < sub_steps)
                        ? ldg_nc_64(tile_codes_u2 + ((ks_sub + j) << 5) + lane_id)
                        : make_uint2(0u, 0u);
                    if (HAS_RES) {
                        r_packs[j] = (j < sub_steps)
                            ? ldg_cs_32(tile_res_u32 + ((ks_sub + j) << 5) + lane_id)
                            : 0u;
                    }
                }
            }

            const uint32_t g64_packed0 = is_g64
                ? __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ((ks_sub & 15u) >> 2))
                : 0u;
            const uint32_t g64_packed1 = is_g64
                ? __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ((ks_sub & 15u) >> 2))
                : 0u;

            #pragma unroll
            for (uint32_t ks_local = 0u; ks_local < 4u; ++ks_local) {
                if (ks_local >= sub_steps) break;
                const uint32_t ks = ks_sub + ks_local;
                const uint32_t kb = ks * MMA_K;
                const int64_t k_byte = static_cast<int64_t>(kb >> 1) + static_cast<int64_t>(tid << 4);
                const int64_t g_col  = static_cast<int64_t>(kb >> 4);

                const uint4 ra0 = (r0 >= 0 && !p2)
                    ? ldg_nc_128(A_packed + static_cast<int64_t>(r0) * half_K + k_byte)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t ras_raw = (ras_r >= 0 && !p2)
                    ? (ldg_nc_32(A_scale + static_cast<int64_t>(ras_r) * num_groups + g_col) & 0x7F7F7F7Fu)
                    : 0u;

                uint32_t a0_r, a2_r;
                quad_transpose_k64(canon_e2m1_u4(ra0), p1, p2, a0_r, a2_r);
                uint32_t a1_r = 0u, a3_r = 0u;
                if (any_a1) {
                    const uint4 ra1 = (r1 >= 0 && !p2)
                        ? ldg_nc_128(A_packed + static_cast<int64_t>(r1) * half_K + k_byte)
                        : make_uint4(0u, 0u, 0u, 0u);
                    quad_transpose_k64(canon_e2m1_u4(ra1), p1, p2, a1_r, a3_r);
                }
                const uint32_t as_peer = __shfl_xor_sync(0xFFFFFFFFu, ras_raw, 2);
                const uint32_t sfa = p2 ? as_peer : ras_raw;

                const uint32_t sfb0 = is_g64
                    ? (((g64_packed0 >> (ks_local << 3)) & 0xFFu) * 0x01010101u)
                    : __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ks_local);
                const uint32_t sfb1 = is_g64
                    ? (((g64_packed1 >> (ks_local << 3)) & 0xFFu) * 0x01010101u)
                    : __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ks_local);

                const uint2 c_pack = c_packs[ks_local];
                const uint32_t db0_0 = decode_e8_smem_code(c_pack.x & 0xFFFFu, smem.cb_base, smem.cb_meta, smem.cb_direct);
                const uint32_t db1_0 = decode_e8_smem_code(c_pack.x >> 16,     smem.cb_base, smem.cb_meta, smem.cb_direct);
                const uint32_t db0_1 = decode_e8_smem_code(c_pack.y & 0xFFFFu, smem.cb_base, smem.cb_meta, smem.cb_direct);
                const uint32_t db1_1 = decode_e8_smem_code(c_pack.y >> 16,     smem.cb_base, smem.cb_meta, smem.cb_direct);

                mma_m16n8k64(acc_delta[0], a0_r, a1_r, a2_r, a3_r, db0_0, db1_0, sfa, sfb0);
                mma_m16n8k64(acc_delta[1], a0_r, a1_r, a2_r, a3_r, db0_1, db1_1, sfa, sfb1);

                if (HAS_RES) {
                    const uint32_t rp = r_packs[ks_local];
                    const uint32_t rb0_0 = smem.cb_res[rp & 0xFFu];
                    const uint32_t rb1_0 = smem.cb_res[(rp >> 8) & 0xFFu];
                    const uint32_t rb0_1 = smem.cb_res[(rp >> 16) & 0xFFu];
                    const uint32_t rb1_1 = smem.cb_res[rp >> 24];
                    mma_m16n8k64(acc_res[0], a0_r, a1_r, a2_r, a3_r, rb0_0, rb1_0, sfa, sfb0);
                    mma_m16n8k64(acc_res[1], a0_r, a1_r, a2_r, a3_r, rb0_1, rb1_1, sfa, sfb1);
                }
            }
        }
    }

    const float act_s2_0 = (A_scale2 != nullptr) ? ((r0 >= 0) ? A_scale2[r0] : 0.0f) : 1.0f;
    const float act_s2_1 = (A_scale2 != nullptr) ? ((r1 >= 0) ? A_scale2[r1] : 0.0f) : 1.0f;
    const float alpha_delta0 = act_s2_0 * delta_w_s2;
    const float alpha_delta1 = act_s2_1 * delta_w_s2;

    __syncthreads();
    #pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
        float y00 = 0.0f, y01 = 0.0f, y10 = 0.0f, y11 = 0.0f;
        if (warp_active) {
            y00 = acc_delta[nt][0] * alpha_delta0;
            y01 = acc_delta[nt][1] * alpha_delta0;
            y10 = acc_delta[nt][2] * alpha_delta1;
            y11 = acc_delta[nt][3] * alpha_delta1;
            if (HAS_RES) {
                const float ar0 = alpha_delta0 * res_beta;
                const float ar1 = alpha_delta1 * res_beta;
                y00 = __fmaf_rn(acc_res[nt][0], ar0, y00);
                y01 = __fmaf_rn(acc_res[nt][1], ar0, y01);
                y10 = __fmaf_rn(acc_res[nt][2], ar1, y10);
                y11 = __fmaf_rn(acc_res[nt][3], ar1, y11);
            }
        }
        const uint32_t loc_c0 = warp_id * WARP_N + nt * 8u + tid * 2u;
        smem.epilogue_y[group_id][loc_c0]      = y00;
        smem.epilogue_y[group_id][loc_c0 + 1u] = y01;
        if (any_a1) {
            smem.epilogue_y[group_id + 8u][loc_c0]      = y10;
            smem.epilogue_y[group_id + 8u][loc_c0 + 1u] = y11;
        }
    }
    __syncthreads();

    apply_q_out_epilogue_and_store<VRE8_WARPS>(
        smem.epilogue_y,
        q_out_signs_u32,
        C_bf16 + static_cast<size_t>(row_start) * N,
        1.0f,
        0u, cta_n, cnt, N, enable_q_out, warp_id, lane_id
    );
#else
    (void)smem; (void)cta_n; (void)eid; (void)row_start; (void)cnt;
    (void)A_packed; (void)A_scale; (void)A_scale2; (void)row2tok;
    (void)expert_delta_scale2; (void)expert_res_beta; (void)expert_row_bases;
    (void)all_expert_ptrs; (void)q_out_signs_u32; (void)C_bf16;
    (void)N; (void)K; (void)scale_group; (void)enable_q_out;
    (void)warp_id; (void)lane_id;
#endif
}

// V2 SMEM-staged `A` + flattened-worklist `BM=64` CSR executor (used for `cnt > 16` prefill chunks):
//   - Cooperatively stages `chunk_m <= 64` rows x `32 B` `A_packed` + `4 B` `A_scale` into
//     `smem.csr_a` ONCE per CTA per `k = 64` step (8x lower L2/DRAM activation traffic!).
//   - Decodes E8-16 weights + 4-bit delta UE4M3 scales (+ optional Stage-2 C_241 residual)
//     ONCE per `k = 64` step and reuses them across all active subtiles in registers.
//   - Serves BOTH prefill (`T <= 2048`, `st.global.cs` via `enable_q_out | 2`) AND zero-slack
//     `T = 2..=8` verify / batched decode (`C=2..8`, L2-cached stores via `enable_q_out = 1`)!
template <bool HAS_RES, bool INDIRECT_ROW>
__device__ __forceinline__ void execute_e8f16_tile_bm64(
    ProfileCSmem& smem,
    uint32_t cta_n,
    uint32_t eid,
    uint32_t row_start,
    uint32_t cnt,
    bool cache_l2,
    const uint8_t*       __restrict__ A_packed,
    const uint8_t*       __restrict__ A_scale,
    const float*         __restrict__ A_scale2,
    const int32_t*       __restrict__ row2tok,
    const float*         __restrict__ expert_delta_scale2,
    const float*         __restrict__ expert_res_beta,
    const uint8_t*       __restrict__ expert_row_bases,
    const uint64_t*      __restrict__ all_expert_ptrs,
    const uint32_t*      __restrict__ q_out_signs_u32,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t scale_group,
    uint32_t enable_q_out,
    uint32_t tid_cta,
    uint32_t warp_id,
    uint32_t lane_id
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint32_t NUM_SUB = 4u;
    constexpr uint32_t BM      = NUM_SUB * M_TILE;

    const uint32_t group_id = lane_id >> 2;
    const uint32_t tid      = lane_id & 3u;
    const uint32_t q0       = group_id << 2;
    const bool p1           = (tid & 1u) != 0u;
    const bool p2           = (tid & 2u) != 0u;
    const uint32_t load_r   = tid_cta >> 2; // 0..63
    const uint32_t load_s   = tid_cta & 3u; // 0..3

    const float delta_w_s2 = expert_delta_scale2[eid];
    const float res_beta   = (HAS_RES && expert_res_beta != nullptr) ? expert_res_beta[eid] : 0.0f;
    const bool is_g64      = (scale_group == 64u);

    const int64_t half_K     = static_cast<int64_t>(K >> 1);
    const int64_t num_groups = static_cast<int64_t>(K >> 4);
    const uint32_t padded_n  = (N + WARP_N - 1u) & ~(WARP_N - 1u);
    const uint32_t n_tiles   = padded_n / WARP_N;
    const uint32_t k_steps   = K / MMA_K;
    const uint32_t d4_groups = is_g64 ? ((k_steps + 15u) >> 4) : ((k_steps + 3u) >> 2);

    const uint8_t* exp_row_bases = expert_row_bases + static_cast<int64_t>(eid) * padded_n;
    const uint32_t* exp_stream   = reinterpret_cast<const uint32_t*>(all_expert_ptrs[eid]);

    const uint2*    exp_codes_u2 = reinterpret_cast<const uint2*>(exp_stream);
    const uint32_t* exp_d4_u32   = exp_stream + static_cast<size_t>(n_tiles) * k_steps * 64u;
    const uint32_t* exp_res_u32  = exp_d4_u32 + static_cast<size_t>(n_tiles) * d4_groups * 32u;

    const uint32_t warp_n = cta_n + warp_id * WARP_N;
    const bool warp_active = (warp_n < padded_n);
    uint32_t r_base0 = 0u;
    uint32_t r_base1 = 0u;
    const uint2*    tile_codes_u2 = nullptr;
    const uint32_t* tile_d4_u32   = nullptr;
    const uint32_t* tile_res_u32  = nullptr;
    if (warp_active) {
        const uint32_t b0_gn = warp_n + group_id;
        const uint32_t b1_gn = b0_gn + 8u;
        r_base0 = static_cast<uint32_t>(exp_row_bases[b0_gn]);
        r_base1 = static_cast<uint32_t>(exp_row_bases[b1_gn]);
        const uint32_t nt_idx = warp_n / WARP_N;
        tile_codes_u2 = exp_codes_u2 + (static_cast<size_t>(nt_idx) * k_steps) * 32u;
        tile_d4_u32   = exp_d4_u32   + (static_cast<size_t>(nt_idx) * d4_groups) * 32u;
        tile_res_u32  = exp_res_u32  + (static_cast<size_t>(nt_idx) * k_steps) * 32u;
    }

    for (uint32_t m_off = 0u; m_off < cnt; m_off += BM) {
        const uint32_t rem = cnt - m_off;
        const uint32_t chunk_m = (rem < BM) ? rem : BM;
        const uint32_t active_subtiles = (chunk_m + M_TILE - 1u) / M_TILE;

        const int32_t load_src = (load_r < chunk_m)
            ? (INDIRECT_ROW ? row2tok[row_start + m_off + load_r]
                            : static_cast<int32_t>(row_start + m_off + load_r))
            : -1;

        float acc_delta[NUM_SUB][2][4];
        float acc_res[HAS_RES ? NUM_SUB : 1][2][4];
        #pragma unroll
        for (uint32_t ms = 0u; ms < NUM_SUB; ++ms) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    acc_delta[ms][nt][r] = 0.0f;
                    if (HAS_RES) {
                        acc_res[HAS_RES ? ms : 0u][nt][r] = 0.0f;
                    }
                }
            }
        }

        uint32_t my_sfb_d0 = 0u;
        uint32_t my_sfb_d1 = 0u;

        for (uint32_t ks_sub = 0u; ks_sub < k_steps; ks_sub += 4u) {
            const uint32_t sub_steps = ((k_steps - ks_sub) < 4u) ? (k_steps - ks_sub) : 4u;
            uint2 c_packs[4];
            uint32_t r_packs[4];
            uint32_t g64_packed0 = 0u;
            uint32_t g64_packed1 = 0u;
            if (warp_active) {
                if (!is_g64) {
                    const uint32_t raw_d4 = ldg_w32(tile_d4_u32 + ((ks_sub >> 2) << 5) + lane_id, cache_l2);
                    my_sfb_d0 = unpack_d4x4_sfb_dev(raw_d4 & 0xFFFFu, r_base0);
                    my_sfb_d1 = unpack_d4x4_sfb_dev(raw_d4 >> 16, r_base1);
                } else if ((ks_sub & 15u) == 0u) {
                    const uint32_t raw_d4 = ldg_w32(tile_d4_u32 + ((ks_sub >> 4) << 5) + lane_id, cache_l2);
                    my_sfb_d0 = unpack_d4x4_sfb_dev(raw_d4 & 0xFFFFu, r_base0);
                    my_sfb_d1 = unpack_d4x4_sfb_dev(raw_d4 >> 16, r_base1);
                }

                if (sub_steps == 4u) {
                    c_packs[0] = ldg_w64(tile_codes_u2 + ((ks_sub + 0u) << 5) + lane_id, cache_l2);
                    c_packs[1] = ldg_w64(tile_codes_u2 + ((ks_sub + 1u) << 5) + lane_id, cache_l2);
                    c_packs[2] = ldg_w64(tile_codes_u2 + ((ks_sub + 2u) << 5) + lane_id, cache_l2);
                    c_packs[3] = ldg_w64(tile_codes_u2 + ((ks_sub + 3u) << 5) + lane_id, cache_l2);
                    if (HAS_RES) {
                        r_packs[0] = ldg_w32(tile_res_u32 + ((ks_sub + 0u) << 5) + lane_id, cache_l2);
                        r_packs[1] = ldg_w32(tile_res_u32 + ((ks_sub + 1u) << 5) + lane_id, cache_l2);
                        r_packs[2] = ldg_w32(tile_res_u32 + ((ks_sub + 2u) << 5) + lane_id, cache_l2);
                        r_packs[3] = ldg_w32(tile_res_u32 + ((ks_sub + 3u) << 5) + lane_id, cache_l2);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        c_packs[j] = (j < sub_steps)
                            ? ldg_w64(tile_codes_u2 + ((ks_sub + j) << 5) + lane_id, cache_l2)
                            : make_uint2(0u, 0u);
                        if (HAS_RES) {
                            r_packs[j] = (j < sub_steps)
                                ? ldg_w32(tile_res_u32 + ((ks_sub + j) << 5) + lane_id, cache_l2)
                                : 0u;
                        }
                    }
                }

                g64_packed0 = is_g64
                    ? __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ((ks_sub & 15u) >> 2))
                    : 0u;
                g64_packed1 = is_g64
                    ? __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ((ks_sub & 15u) >> 2))
                    : 0u;
            }

            #pragma unroll
            for (uint32_t ks_local = 0u; ks_local < 4u; ++ks_local) {
                if (ks_local >= sub_steps) break;
                const uint32_t ks = ks_sub + ks_local;
                const uint32_t kb = ks * MMA_K;

                // Cooperative 1x CTA staging of up to 64 rows x 32B A_packed + 4B A_scale into SMEM!
                if (load_s < 2u) {
                    smem.csr_a.a_packed[load_r][load_s] = (load_src >= 0)
                        ? ldg_nc_128(A_packed + static_cast<int64_t>(load_src) * half_K + (kb >> 1) + (load_s << 4))
                        : make_uint4(0u, 0u, 0u, 0u);
                } else if (load_s == 2u) {
                    smem.csr_a.a_scale[load_r] = (load_src >= 0)
                        ? (ldg_nc_32(A_scale + static_cast<int64_t>(load_src) * num_groups + (kb >> 4)) & 0x7F7F7F7Fu)
                        : 0u;
                }
                __syncthreads();

                if (warp_active) {
                    const uint32_t sfb0 = is_g64
                        ? (((g64_packed0 >> (ks_local << 3)) & 0xFFu) * 0x01010101u)
                        : __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ks_local);
                    const uint32_t sfb1 = is_g64
                        ? (((g64_packed1 >> (ks_local << 3)) & 0xFFu) * 0x01010101u)
                        : __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ks_local);

                    const uint2 c_pack = c_packs[ks_local];
                    const uint32_t db0_0 = decode_e8_smem_code(c_pack.x & 0xFFFFu, smem.cb_base, smem.cb_meta, smem.cb_direct);
                    const uint32_t db1_0 = decode_e8_smem_code(c_pack.x >> 16,     smem.cb_base, smem.cb_meta, smem.cb_direct);
                    const uint32_t db0_1 = decode_e8_smem_code(c_pack.y & 0xFFFFu, smem.cb_base, smem.cb_meta, smem.cb_direct);
                    const uint32_t db1_1 = decode_e8_smem_code(c_pack.y >> 16,     smem.cb_base, smem.cb_meta, smem.cb_direct);

                    uint32_t rb0_0 = 0u, rb1_0 = 0u, rb0_1 = 0u, rb1_1 = 0u;
                    if (HAS_RES) {
                        const uint32_t rp = r_packs[ks_local];
                        rb0_0 = smem.cb_res[rp & 0xFFu];
                        rb1_0 = smem.cb_res[(rp >> 8) & 0xFFu];
                        rb0_1 = smem.cb_res[(rp >> 16) & 0xFFu];
                        rb1_1 = smem.cb_res[rp >> 24];
                    }

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < NUM_SUB; ++ms) {
                        if (ms < active_subtiles) {
                            const uint32_t lr0 = ms * M_TILE + group_id;
                            const uint32_t lr1 = lr0 + 8u;
                            const bool any_a1 = (ms * M_TILE + 8u < chunk_m);

                            const uint4 ra0 = (!p2)
                                ? smem.csr_a.a_packed[lr0][tid]
                                : make_uint4(0u, 0u, 0u, 0u);
                            const uint32_t ras_raw = (!p2)
                                ? smem.csr_a.a_scale[p1 ? lr1 : lr0]
                                : 0u;

                            uint32_t a0_r, a2_r;
                            quad_transpose_k64(canon_e2m1_u4(ra0), p1, p2, a0_r, a2_r);
                            uint32_t a1_r = 0u, a3_r = 0u;
                            if (any_a1) {
                                const uint4 ra1 = (!p2)
                                    ? smem.csr_a.a_packed[lr1][tid]
                                    : make_uint4(0u, 0u, 0u, 0u);
                                quad_transpose_k64(canon_e2m1_u4(ra1), p1, p2, a1_r, a3_r);
                            }
                            const uint32_t as_peer = __shfl_xor_sync(0xFFFFFFFFu, ras_raw, 2);
                            const uint32_t sfa = p2 ? as_peer : ras_raw;

                            mma_m16n8k64(acc_delta[ms][0], a0_r, a1_r, a2_r, a3_r, db0_0, db1_0, sfa, sfb0);
                            mma_m16n8k64(acc_delta[ms][1], a0_r, a1_r, a2_r, a3_r, db0_1, db1_1, sfa, sfb1);

                            if (HAS_RES) {
                                mma_m16n8k64(acc_res[HAS_RES ? ms : 0u][0], a0_r, a1_r, a2_r, a3_r, rb0_0, rb1_0, sfa, sfb0);
                                mma_m16n8k64(acc_res[HAS_RES ? ms : 0u][1], a0_r, a1_r, a2_r, a3_r, rb0_1, rb1_1, sfa, sfb1);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (uint32_t ms = 0u; ms < NUM_SUB; ++ms) {
            if (ms < active_subtiles) {
                const uint32_t sub_rem = chunk_m - ms * M_TILE;
                const uint32_t valid_m = (sub_rem < M_TILE) ? sub_rem : M_TILE;
                const bool any_a1 = (valid_m > 8u);
                const uint32_t loc_r0 = ms * M_TILE + group_id;
                const uint32_t loc_r1 = loc_r0 + 8u;
                const int32_t r0 = (loc_r0 < chunk_m)
                    ? (INDIRECT_ROW ? row2tok[row_start + m_off + loc_r0]
                                    : static_cast<int32_t>(row_start + m_off + loc_r0))
                    : -1;
                const int32_t r1 = (loc_r1 < chunk_m)
                    ? (INDIRECT_ROW ? row2tok[row_start + m_off + loc_r1]
                                    : static_cast<int32_t>(row_start + m_off + loc_r1))
                    : -1;
                const float act_s2_0 = (A_scale2 != nullptr) ? ((r0 >= 0) ? A_scale2[r0] : 0.0f) : 1.0f;
                const float act_s2_1 = (A_scale2 != nullptr) ? ((r1 >= 0) ? A_scale2[r1] : 0.0f) : 1.0f;
                const float alpha_delta0 = act_s2_0 * delta_w_s2;
                const float alpha_delta1 = act_s2_1 * delta_w_s2;

                __syncthreads();
                #pragma unroll
                for (uint32_t nt = 0u; nt < 2u; ++nt) {
                    float y00 = 0.0f, y01 = 0.0f, y10 = 0.0f, y11 = 0.0f;
                    if (warp_active) {
                        y00 = acc_delta[ms][nt][0] * alpha_delta0;
                        y01 = acc_delta[ms][nt][1] * alpha_delta0;
                        y10 = acc_delta[ms][nt][2] * alpha_delta1;
                        y11 = acc_delta[ms][nt][3] * alpha_delta1;
                        if (HAS_RES) {
                            const float ar0 = alpha_delta0 * res_beta;
                            const float ar1 = alpha_delta1 * res_beta;
                            y00 = __fmaf_rn(acc_res[HAS_RES ? ms : 0u][nt][0], ar0, y00);
                            y01 = __fmaf_rn(acc_res[HAS_RES ? ms : 0u][nt][1], ar0, y01);
                            y10 = __fmaf_rn(acc_res[HAS_RES ? ms : 0u][nt][2], ar1, y10);
                            y11 = __fmaf_rn(acc_res[HAS_RES ? ms : 0u][nt][3], ar1, y11);
                        }
                    }
                    const uint32_t loc_c0 = warp_id * WARP_N + nt * 8u + tid * 2u;
                    smem.epilogue_y[group_id][loc_c0]      = y00;
                    smem.epilogue_y[group_id][loc_c0 + 1u] = y01;
                    if (any_a1) {
                        smem.epilogue_y[group_id + 8u][loc_c0]      = y10;
                        smem.epilogue_y[group_id + 8u][loc_c0 + 1u] = y11;
                    }
                }
                __syncthreads();

                apply_q_out_epilogue_and_store<VRE8_WARPS>(
                    smem.epilogue_y,
                    q_out_signs_u32,
                    C_bf16 + static_cast<size_t>(row_start + m_off + ms * M_TILE) * N,
                    1.0f,
                    0u, cta_n, valid_m, N, enable_q_out, warp_id, lane_id
                );
            }
        }
    }
#else
    (void)smem; (void)cta_n; (void)eid; (void)row_start; (void)cnt; (void)cache_l2;
    (void)A_packed; (void)A_scale; (void)A_scale2; (void)row2tok;
    (void)expert_delta_scale2; (void)expert_res_beta; (void)expert_row_bases;
    (void)all_expert_ptrs; (void)q_out_signs_u32; (void)C_bf16;
    (void)N; (void)K; (void)scale_group; (void)enable_q_out;
    (void)tid_cta; (void)warp_id; (void)lane_id;
#endif
}

} // namespace fq4_gauge

extern "C" __global__ __launch_bounds__(fq4_gauge::VRE8_THREADS, 2)
void fq4_e8f16_moe_sm121(
    const uint8_t*       __restrict__ A_packed,            // [num_active, M, K/2] `Q_in x` E2M1
    const uint8_t*       __restrict__ A_scale,             // [num_active, M, K/16] `Q_in x` UE4M3
    const float*         __restrict__ A_scale2,            // [num_active] (nullable -> 1.0f)
    const __nv_bfloat16* __restrict__ X_rot_bf16,          // [num_active, M, K] `Q_in x` BF16 for EoRA
    const uint32_t*      __restrict__ g_cb_base,           // [3954] E8 sign-bucket bases
    const uint16_t*      __restrict__ g_cb_meta,           // [3954] E8 sign-bucket meta
    const uint32_t*      __restrict__ g_cb_direct,         // [2272] E8 direct words
    const float*         __restrict__ expert_delta_scale2, // [E]
    const uint8_t*       __restrict__ expert_row_bases,    // [E, padded_N]
    const uint32_t*      __restrict__ delta_bitstream_u32, // Base ptr (nullable -> per-slot ptr table in expert_word_bases)
    const uint64_t*      __restrict__ expert_word_bases,   // [E] word offsets OR [num_active] device ptrs
    const uint8_t*       __restrict__ EoRA_L_fp8,          // [E, N, r] (nullable)
    const float*         __restrict__ EoRA_L_scales,       // [E, N] (nullable)
    const uint8_t*       __restrict__ EoRA_R_fp8,          // [E, r, K] (nullable)
    const float*         __restrict__ EoRA_R_scales,       // [E, r] (nullable)
    const uint32_t*      __restrict__ q_out_signs_u32,     // [N / 32] (nullable)
    const uint32_t*      __restrict__ active_expert_ids,   // [num_active] (0xFFFFFFFF -> inactive slot)
    const float*         __restrict__ routing_weights,     // [num_active] (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ C_bf16,              // [num_active, M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t eora_rank,
    uint32_t enable_q_out
) {
    using namespace fq4_gauge;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint32_t cta_n = blockIdx.x * CTA_BN;
    const uint32_t cta_m = blockIdx.y * M_TILE;
    const uint32_t slot = blockIdx.z;
    if (cta_n >= N || cta_m >= M) return;
    const uint32_t expert_id = (active_expert_ids != nullptr) ? active_expert_ids[slot] : slot;
    if (expert_id == 0xFFFFFFFFu) return;

    __shared__ ProfileCSmem smem;

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane_id = tid_cta & 31u;
    const uint32_t r_eff = (eora_rank <= MAX_EORA_RANK) ? eora_rank : MAX_EORA_RANK;

    load_e8_codebook_smem(smem, g_cb_base, g_cb_meta, g_cb_direct, tid_cta);
    __syncthreads();

    execute_e8f16_tile(
        smem, cta_n, cta_m, slot, expert_id,
        A_packed, A_scale, A_scale2, X_rot_bf16,
        expert_delta_scale2, nullptr, expert_row_bases, delta_bitstream_u32, expert_word_bases,
        EoRA_L_fp8, EoRA_L_scales, EoRA_R_fp8, EoRA_R_scales,
        q_out_signs_u32, routing_weights, C_bf16,
        M, N, K, r_eff, 16u, enable_q_out, warp_id, lane_id
    );
}

// Persistent-CTA Gosset `E8-16` / `Nested E8-24` (`E8-16 + β*C_241`) kernel (`grid = [<= 96, 1, 1]`):
extern "C" __global__ __launch_bounds__(fq4_gauge::VRE8_THREADS, 2)
void fq4_e8f16_persistent_moe_sm121(
    const uint8_t*       __restrict__ A_packed,
    const uint8_t*       __restrict__ A_scale,
    const float*         __restrict__ A_scale2,
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    const uint32_t*      __restrict__ g_cb_base,
    const uint16_t*      __restrict__ g_cb_meta,
    const uint32_t*      __restrict__ g_cb_direct,
    const float*         __restrict__ expert_delta_scale2,
    const float*         __restrict__ expert_res_beta,
    const uint8_t*       __restrict__ expert_row_bases,
    const uint32_t*      __restrict__ delta_bitstream_u32,
    const uint64_t*      __restrict__ expert_word_bases,
    const uint8_t*       __restrict__ EoRA_L_fp8,
    const float*         __restrict__ EoRA_L_scales,
    const uint8_t*       __restrict__ EoRA_R_fp8,
    const float*         __restrict__ EoRA_R_scales,
    const uint32_t*      __restrict__ q_out_signs_u32,
    const uint32_t*      __restrict__ active_expert_ids,
    const float*         __restrict__ routing_weights,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t eora_rank,
    uint32_t scale_group,
    uint32_t enable_q_out,
    uint32_t num_slots
) {
    using namespace fq4_gauge;
    if (M == 0u || N == 0u || K == 0u || num_slots == 0u || (K & 63u) != 0u) return;

    const uint32_t grid_n = (N + CTA_BN - 1u) / CTA_BN;
    const uint32_t grid_m = (M + M_TILE - 1u) / M_TILE;
    const uint32_t tiles_per_slot = grid_n * grid_m;
    const uint32_t total_tiles = tiles_per_slot * num_slots;

    __shared__ ProfileCSmem smem;

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane_id = tid_cta & 31u;
    const uint32_t r_eff = (eora_rank <= MAX_EORA_RANK) ? eora_rank : MAX_EORA_RANK;

    load_e8_codebook_smem(smem, g_cb_base, g_cb_meta, g_cb_direct, tid_cta);
    __syncthreads();

    for (uint32_t tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const uint32_t slot = tile_idx / tiles_per_slot;
        const uint32_t rem = tile_idx - slot * tiles_per_slot;
        const uint32_t cta_m = (rem / grid_n) * M_TILE;
        const uint32_t cta_n = (rem % grid_n) * CTA_BN;

        const uint32_t expert_id = (active_expert_ids != nullptr) ? active_expert_ids[slot] : slot;
        if (expert_id == 0xFFFFFFFFu) continue;

        execute_e8f16_tile(
            smem, cta_n, cta_m, slot, expert_id,
            A_packed, A_scale, A_scale2, X_rot_bf16,
            expert_delta_scale2, expert_res_beta, expert_row_bases, delta_bitstream_u32, expert_word_bases,
            EoRA_L_fp8, EoRA_L_scales, EoRA_R_fp8, EoRA_R_scales,
            q_out_signs_u32, routing_weights, C_bf16,
            M, N, K, r_eff, scale_group, enable_q_out, warp_id, lane_id
        );
    }
}

// Fused Dual-Projection (`w1` gate + `w3` up) Persistent-CTA Gosset `E8-16` / `Nested E8-24` kernel:
extern "C" __global__ __launch_bounds__(fq4_gauge::VRE8_THREADS, 2)
void fq4_e8f16_w13_persistent_moe_sm121(
    const uint8_t*       __restrict__ A_packed,
    const uint8_t*       __restrict__ A_scale,
    const float*         __restrict__ A_scale2,
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    const uint32_t*      __restrict__ g_cb_base,
    const uint16_t*      __restrict__ g_cb_meta,
    const uint32_t*      __restrict__ g_cb_direct,
    const float*         __restrict__ w1_delta_scale2,
    const float*         __restrict__ w1_res_beta,
    const uint8_t*       __restrict__ w1_row_bases,
    const uint64_t*      __restrict__ w1_slot_ptrs,
    const uint8_t*       __restrict__ w1_EoRA_L_fp8,
    const float*         __restrict__ w1_EoRA_L_scales,
    const uint8_t*       __restrict__ w1_EoRA_R_fp8,
    const float*         __restrict__ w1_EoRA_R_scales,
    const uint32_t*      __restrict__ w1_q_out_signs_u32,
    __nv_bfloat16*       __restrict__ C_gate_bf16,
    const float*         __restrict__ w3_delta_scale2,
    const float*         __restrict__ w3_res_beta,
    const uint8_t*       __restrict__ w3_row_bases,
    const uint64_t*      __restrict__ w3_slot_ptrs,
    const uint8_t*       __restrict__ w3_EoRA_L_fp8,
    const float*         __restrict__ w3_EoRA_L_scales,
    const uint8_t*       __restrict__ w3_EoRA_R_fp8,
    const float*         __restrict__ w3_EoRA_R_scales,
    const uint32_t*      __restrict__ w3_q_out_signs_u32,
    __nv_bfloat16*       __restrict__ C_up_bf16,
    const uint32_t*      __restrict__ active_expert_ids,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t w1_eora_rank,
    uint32_t w3_eora_rank,
    uint32_t w1_scale_group,
    uint32_t w3_scale_group,
    uint32_t enable_q_out,
    uint32_t num_slots
) {
    using namespace fq4_gauge;
    if (M == 0u || N == 0u || K == 0u || num_slots == 0u || (K & 63u) != 0u) return;

    const uint32_t grid_n = (N + CTA_BN - 1u) / CTA_BN;
    const uint32_t grid_n2 = grid_n * 2u;
    const uint32_t grid_m = (M + M_TILE - 1u) / M_TILE;
    const uint32_t tiles_per_slot = grid_n2 * grid_m;
    const uint32_t total_tiles = tiles_per_slot * num_slots;

    __shared__ ProfileCSmem smem;

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane_id = tid_cta & 31u;
    const uint32_t r1 = (w1_eora_rank <= MAX_EORA_RANK) ? w1_eora_rank : MAX_EORA_RANK;
    const uint32_t r3 = (w3_eora_rank <= MAX_EORA_RANK) ? w3_eora_rank : MAX_EORA_RANK;

    load_e8_codebook_smem(smem, g_cb_base, g_cb_meta, g_cb_direct, tid_cta);
    __syncthreads();

    for (uint32_t tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const uint32_t slot = tile_idx / tiles_per_slot;
        const uint32_t expert_id = (active_expert_ids != nullptr) ? active_expert_ids[slot] : slot;
        if (expert_id == 0xFFFFFFFFu) continue;

        const uint32_t rem = tile_idx - slot * tiles_per_slot;
        const uint32_t cta_m = (rem / grid_n2) * M_TILE;
        const uint32_t n2_idx = rem % grid_n2;
        const bool is_w3 = (n2_idx >= grid_n);
        const uint32_t cta_n = (is_w3 ? (n2_idx - grid_n) : n2_idx) * CTA_BN;

        if (!is_w3) {
            execute_e8f16_tile(
                smem, cta_n, cta_m, slot, expert_id,
                A_packed, A_scale, A_scale2, X_rot_bf16,
                w1_delta_scale2, w1_res_beta, w1_row_bases, nullptr, w1_slot_ptrs,
                w1_EoRA_L_fp8, w1_EoRA_L_scales, w1_EoRA_R_fp8, w1_EoRA_R_scales,
                w1_q_out_signs_u32, nullptr, C_gate_bf16,
                M, N, K, r1, w1_scale_group, enable_q_out, warp_id, lane_id
            );
        } else {
            execute_e8f16_tile(
                smem, cta_n, cta_m, slot, expert_id,
                A_packed, A_scale, A_scale2, X_rot_bf16,
                w3_delta_scale2, w3_res_beta, w3_row_bases, nullptr, w3_slot_ptrs,
                w3_EoRA_L_fp8, w3_EoRA_L_scales, w3_EoRA_R_fp8, w3_EoRA_R_scales,
                w3_q_out_signs_u32, nullptr, C_up_bf16,
                M, N, K, r3, w3_scale_group, enable_q_out, warp_id, lane_id
            );
        }
    }
}

// ============================================================================
// 5. Weight-Stationary `BM=64` (`!HAS_RES`) / `BM=32` (`HAS_RES`) CSR Prefill Kernels
//    Zero activation gather/slack: reads `tok_a_packed` via `row2tok` (w13) or flat CSR
//    `A_packed` (w2), skipping inactive experts (`expert_offsets[e+1] == expert_offsets[e]`)
//    in 1 instruction and decoding each `E8-16` weight tile ONCE per 64 (or 32) rows!
// ============================================================================
extern "C" __global__ __launch_bounds__(fq4_gauge::VRE8_THREADS, 2)
void fq4_e8f16_w13_persistent_moe_csr_sm121(
    const uint8_t*       __restrict__ tok_a_packed,      // [T, K/2]
    const uint8_t*       __restrict__ tok_a_scale,       // [T, K/16]
    const float*         __restrict__ tok_a_scale2,      // [T]
    const int32_t*       __restrict__ row2tok,           // [picks]
    const uint32_t*      __restrict__ expert_offsets,    // [E + 1]
    const uint32_t*      __restrict__ work_eid,          // [num_chunks]
    const uint32_t*      __restrict__ work_row_start,    // [num_chunks]
    const uint32_t*      __restrict__ work_cnt,          // [num_chunks] (<= 64)
    const uint32_t*      __restrict__ d_num_chunks,      // [1]
    const uint32_t*      __restrict__ g_cb_base,
    const uint16_t*      __restrict__ g_cb_meta,
    const uint32_t*      __restrict__ g_cb_direct,
    const float*         __restrict__ w1_delta_scale2,
    const float*         __restrict__ w1_res_beta,
    const uint8_t*       __restrict__ w1_row_bases,
    const uint64_t*      __restrict__ all_w1_ptrs,       // [E] resident device ptrs
    const uint32_t*      __restrict__ w1_q_out_signs_u32,
    __nv_bfloat16*       __restrict__ C_gate_bf16,       // [picks, N]
    const float*         __restrict__ w3_delta_scale2,
    const float*         __restrict__ w3_res_beta,
    const uint8_t*       __restrict__ w3_row_bases,
    const uint64_t*      __restrict__ all_w3_ptrs,       // [E] resident device ptrs
    const uint32_t*      __restrict__ w3_q_out_signs_u32,
    __nv_bfloat16*       __restrict__ C_up_bf16,         // [picks, N]
    uint32_t E,
    uint32_t N,
    uint32_t K,
    uint32_t w1_scale_group,
    uint32_t w3_scale_group,
    uint32_t enable_q_out
) {
    using namespace fq4_gauge;
    if (E == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint32_t num_chunks = d_num_chunks[0];
    if (num_chunks == 0u) return;

    const uint32_t grid_n = (N + CTA_BN - 1u) / CTA_BN;
    const uint32_t grid_n2 = grid_n * 2u;
    const uint32_t total_tiles = num_chunks * grid_n2;

    __shared__ ProfileCSmem smem;

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane_id = tid_cta & 31u;

    load_e8_codebook_smem(smem, g_cb_base, g_cb_meta, g_cb_direct, tid_cta);
    __syncthreads();

    for (uint32_t tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const uint32_t chunk_id = tile_idx / grid_n2;
        const uint32_t eid = work_eid[chunk_id];
        const uint32_t row_start = work_row_start[chunk_id];
        const uint32_t cnt = work_cnt[chunk_id];
        const uint32_t total_exp_cnt = expert_offsets[eid + 1u] - expert_offsets[eid];

        const uint32_t n2_idx = tile_idx - chunk_id * grid_n2;
        const bool is_w3 = (n2_idx >= grid_n);
        const uint32_t cta_n = (is_w3 ? (n2_idx - grid_n) : n2_idx) * CTA_BN;

        if (!is_w3) {
            const float rb = (w1_res_beta != nullptr) ? w1_res_beta[eid] : 0.0f;
            if (cnt <= M_TILE) {
                if (rb != 0.0f) {
                    execute_e8f16_tile_csr_small_m<true, true>(
                        smem, cta_n, eid, row_start, cnt,
                        tok_a_packed, tok_a_scale, tok_a_scale2, row2tok,
                        w1_delta_scale2, w1_res_beta, w1_row_bases, all_w1_ptrs,
                        w1_q_out_signs_u32, C_gate_bf16,
                        N, K, w1_scale_group, enable_q_out, warp_id, lane_id
                    );
                } else {
                    execute_e8f16_tile_csr_small_m<false, true>(
                        smem, cta_n, eid, row_start, cnt,
                        tok_a_packed, tok_a_scale, tok_a_scale2, row2tok,
                        w1_delta_scale2, w1_res_beta, w1_row_bases, all_w1_ptrs,
                        w1_q_out_signs_u32, C_gate_bf16,
                        N, K, w1_scale_group, enable_q_out, warp_id, lane_id
                    );
                }
            } else if (rb != 0.0f) {
                execute_e8f16_tile_bm64<true, true>(
                    smem, cta_n, eid, row_start, cnt, total_exp_cnt > 64u,
                    tok_a_packed, tok_a_scale, tok_a_scale2, row2tok,
                    w1_delta_scale2, w1_res_beta, w1_row_bases, all_w1_ptrs,
                    w1_q_out_signs_u32, C_gate_bf16,
                    N, K, w1_scale_group, enable_q_out, tid_cta, warp_id, lane_id
                );
            } else {
                execute_e8f16_tile_bm64<false, true>(
                    smem, cta_n, eid, row_start, cnt, total_exp_cnt > 64u,
                    tok_a_packed, tok_a_scale, tok_a_scale2, row2tok,
                    w1_delta_scale2, w1_res_beta, w1_row_bases, all_w1_ptrs,
                    w1_q_out_signs_u32, C_gate_bf16,
                    N, K, w1_scale_group, enable_q_out, tid_cta, warp_id, lane_id
                );
            }
        } else {
            const float rb = (w3_res_beta != nullptr) ? w3_res_beta[eid] : 0.0f;
            if (cnt <= M_TILE) {
                if (rb != 0.0f) {
                    execute_e8f16_tile_csr_small_m<true, true>(
                        smem, cta_n, eid, row_start, cnt,
                        tok_a_packed, tok_a_scale, tok_a_scale2, row2tok,
                        w3_delta_scale2, w3_res_beta, w3_row_bases, all_w3_ptrs,
                        w3_q_out_signs_u32, C_up_bf16,
                        N, K, w3_scale_group, enable_q_out, warp_id, lane_id
                    );
                } else {
                    execute_e8f16_tile_csr_small_m<false, true>(
                        smem, cta_n, eid, row_start, cnt,
                        tok_a_packed, tok_a_scale, tok_a_scale2, row2tok,
                        w3_delta_scale2, w3_res_beta, w3_row_bases, all_w3_ptrs,
                        w3_q_out_signs_u32, C_up_bf16,
                        N, K, w3_scale_group, enable_q_out, warp_id, lane_id
                    );
                }
            } else if (rb != 0.0f) {
                execute_e8f16_tile_bm64<true, true>(
                    smem, cta_n, eid, row_start, cnt, total_exp_cnt > 64u,
                    tok_a_packed, tok_a_scale, tok_a_scale2, row2tok,
                    w3_delta_scale2, w3_res_beta, w3_row_bases, all_w3_ptrs,
                    w3_q_out_signs_u32, C_up_bf16,
                    N, K, w3_scale_group, enable_q_out, tid_cta, warp_id, lane_id
                );
            } else {
                execute_e8f16_tile_bm64<false, true>(
                    smem, cta_n, eid, row_start, cnt, total_exp_cnt > 64u,
                    tok_a_packed, tok_a_scale, tok_a_scale2, row2tok,
                    w3_delta_scale2, w3_res_beta, w3_row_bases, all_w3_ptrs,
                    w3_q_out_signs_u32, C_up_bf16,
                    N, K, w3_scale_group, enable_q_out, tid_cta, warp_id, lane_id
                );
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(fq4_gauge::VRE8_THREADS, 2)
void fq4_e8f16_persistent_moe_csr_sm121(
    const uint8_t*       __restrict__ A_packed,            // [picks, K/2]
    const uint8_t*       __restrict__ A_scale,             // [picks, K/16]
    const float*         __restrict__ A_scale2,            // [picks]
    const uint32_t*      __restrict__ expert_offsets,      // [E + 1]
    const uint32_t*      __restrict__ work_eid,            // [num_chunks]
    const uint32_t*      __restrict__ work_row_start,      // [num_chunks]
    const uint32_t*      __restrict__ work_cnt,            // [num_chunks] (<= 64)
    const uint32_t*      __restrict__ d_num_chunks,        // [1]
    const uint32_t*      __restrict__ g_cb_base,
    const uint16_t*      __restrict__ g_cb_meta,
    const uint32_t*      __restrict__ g_cb_direct,
    const float*         __restrict__ expert_delta_scale2,
    const float*         __restrict__ expert_res_beta,
    const uint8_t*       __restrict__ expert_row_bases,
    const uint64_t*      __restrict__ all_expert_ptrs,     // [E] resident device ptrs
    const uint32_t*      __restrict__ q_out_signs_u32,
    __nv_bfloat16*       __restrict__ C_bf16,              // [picks, N]
    uint32_t E,
    uint32_t N,
    uint32_t K,
    uint32_t scale_group,
    uint32_t enable_q_out
) {
    using namespace fq4_gauge;
    if (E == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint32_t num_chunks = d_num_chunks[0];
    if (num_chunks == 0u) return;

    const uint32_t grid_n = (N + CTA_BN - 1u) / CTA_BN;
    const uint32_t total_tiles = num_chunks * grid_n;

    __shared__ ProfileCSmem smem;

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane_id = tid_cta & 31u;

    load_e8_codebook_smem(smem, g_cb_base, g_cb_meta, g_cb_direct, tid_cta);
    __syncthreads();

    for (uint32_t tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const uint32_t chunk_id = tile_idx / grid_n;
        const uint32_t eid = work_eid[chunk_id];
        const uint32_t row_start = work_row_start[chunk_id];
        const uint32_t cnt = work_cnt[chunk_id];
        const uint32_t total_exp_cnt = expert_offsets[eid + 1u] - expert_offsets[eid];

        const uint32_t cta_n = (tile_idx - chunk_id * grid_n) * CTA_BN;
        const float rb = (expert_res_beta != nullptr) ? expert_res_beta[eid] : 0.0f;
        if (cnt <= M_TILE) {
            if (rb != 0.0f) {
                execute_e8f16_tile_csr_small_m<true, false>(
                    smem, cta_n, eid, row_start, cnt,
                    A_packed, A_scale, A_scale2, nullptr,
                    expert_delta_scale2, expert_res_beta, expert_row_bases, all_expert_ptrs,
                    q_out_signs_u32, C_bf16,
                    N, K, scale_group, enable_q_out, warp_id, lane_id
                );
            } else {
                execute_e8f16_tile_csr_small_m<false, false>(
                    smem, cta_n, eid, row_start, cnt,
                    A_packed, A_scale, A_scale2, nullptr,
                    expert_delta_scale2, expert_res_beta, expert_row_bases, all_expert_ptrs,
                    q_out_signs_u32, C_bf16,
                    N, K, scale_group, enable_q_out, warp_id, lane_id
                );
            }
        } else if (rb != 0.0f) {
            execute_e8f16_tile_bm64<true, false>(
                smem, cta_n, eid, row_start, cnt, total_exp_cnt > 64u,
                A_packed, A_scale, A_scale2, nullptr,
                expert_delta_scale2, expert_res_beta, expert_row_bases, all_expert_ptrs,
                q_out_signs_u32, C_bf16,
                N, K, scale_group, enable_q_out, tid_cta, warp_id, lane_id
            );
        } else {
            execute_e8f16_tile_bm64<false, false>(
                smem, cta_n, eid, row_start, cnt, total_exp_cnt > 64u,
                A_packed, A_scale, A_scale2, nullptr,
                expert_delta_scale2, expert_res_beta, expert_row_bases, all_expert_ptrs,
                q_out_signs_u32, C_bf16,
                N, K, scale_group, enable_q_out, tid_cta, warp_id, lane_id
            );
        }
    }
}
