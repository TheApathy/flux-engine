// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// BM=64 4-CTA cluster-fused inject + inline-W4 upmix with FULL MXFP8 (E4M3 + block-32 UE8M0)
// Tensor-Core MMAs in BOTH Phase 1 (hyper' @ folded_mxfp8) AND Phase 2 (down @ up).
// Fits inside the existing 95,744 B dynamic SMEM budget and halves folded weight L2 footprint
// (3.27 MiB vs 6.33 MiB BF16) while doubling Blackwell SM120/SM121 TC throughput (m16n8k32).

namespace hc_bm64_mxfp8 {

constexpr int kRank2 = HcActiveShape::kMhcRank;              // 320 or 256
constexpr int kRankHalf = HcActiveShape::kMhcRankHalf;       // 160 or 128
constexpr int kRankGroups4 = HcActiveShape::kMhcRankNvfp4Groups;  // 20 or 16
constexpr int kRankGroups8 = HcActiveShape::kMhcRankMxfp8Groups;  // 10 or 8
constexpr int kBlocksK = kHidden / 32;                             // 80
constexpr int kBH2 = 32;
constexpr int kBN2 = kStreams * kBH2;                              // 128
constexpr int kSmemBytes = hc_bm64_upmix::kSmemBytes;              // 95,744 B
constexpr size_t kFoldedMxfp8ScaleOff = static_cast<size_t>(kStreams) * kNTotal * kHidden;  // 3,317,760 B
static_assert(kFoldedMxfp8ScaleOff + static_cast<size_t>(kStreams) * kBlocksK * kNPad <=
                  static_cast<size_t>(kStreams) * kNTotal * kHidden * 2u,
              "folded_mxfp8 fits cleanly inside existing BF16 s.folded scratch");

// Phase 1 SMEM ring layout (kBK1 = 64 = 2 MXFP8 blocks/step -> 40 steps, 78,144 B <= 82,944 B kSmemQ)
constexpr int kBK1 = 64;
constexpr int kSteps1 = kHidden / kBK1;                            // 40
constexpr int kOffB1 = 0;
constexpr int kSubB1 = kNPad * 32;                                 // 11,264 B (1 MXFP8 K=32 sub-block)
constexpr int kStageB1 = 2 * kSubB1;                               // 22,528 B (K=64 stage)
constexpr int kSizeB1 = kStagesB * kStageB1;                       // 67,584 B
constexpr int kOffSB1 = kOffB1 + kSizeB1;                          // 67,584 B
constexpr int kStageSB1 = 2 * kNPad;                               //    704 B (16B-aligned: 44 x 16B)
constexpr int kSizeSB1 = kStagesB * kStageSB1;                     //  2,112 B
constexpr int kOffA1 = kOffSB1 + kSizeSB1;                         // 69,696 B
constexpr int kSubA1 = kBM * 32;                                   //  2,048 B
constexpr int kStageA1 = 2 * kSubA1;                               //  4,096 B
constexpr int kSizeA1 = 2 * kStageA1;                              //  8,192 B
constexpr int kOffSA1 = kOffA1 + kSizeA1;                          // 77,888 B
constexpr int kStageSA1 = 2 * kBM;                                 //    128 B
constexpr int kSizeSA1 = 2 * kStageSA1;                            //    256 B
static_assert(kOffSA1 + kSizeSA1 <= kSmemQ, "Phase 1 kBK=64 MXFP8 ring fits inside sQ");

// Phase 1 DSMEM handoff inside [82,944 .. 94,720) (between sQ and sRstd)
constexpr int kOffDownOwn = hc_bm64_upmix::kOffDownOwn;            // 82,944 B
constexpr int kOffDownFp8 = kOffDownOwn;                           // 82,944 B (16*320 = 5,120 B)
constexpr int kOffDownSc8 = kOffDownFp8 + (kBM / kStreams) * kRank2;  // 88,064 B (16*12 = 192 B)
static_assert(kOffDownSc8 + (kBM / kStreams) * 12 <= kOffRstd,
              "Phase 1 MXFP8 down handoff fits cleanly before sRstd");

// Phase 2 SMEM layout (active after DSMEM copy + cluster.sync(); 86,272 B <= 95,744 B)
constexpr int kOffA2 = 0;                                          // [10][64][32] = 20,480 B
constexpr int kSizeA2 = kRankGroups8 * kBM * 32;
constexpr int kOffSA2 = kOffA2 + kSizeA2;                          // [64][12] = 768 B
constexpr int kSizeSA2 = kBM * 12;
constexpr int kOffRstd2 = kOffSA2 + kSizeSA2;                      // [64][4] f32 = 1,024 B
constexpr int kSizeRstd2 = kBM * kStreams * 4;
constexpr int kOffB2 = kOffRstd2 + kSizeRstd2;                     // [2][128][160] = 40,960 B
constexpr int kStageB2 = kBN2 * kRankHalf;                         // 20,480 B
constexpr int kSizeB2 = 2 * kStageB2;
constexpr int kOffSB2 = kOffB2 + kSizeB2;                          // [2][128][8] = 2,048 B
constexpr int kStageSB2 = kBN2 * 8;                                // 1,024 B
constexpr int kSizeSB2 = 2 * kStageSB2;
constexpr int kOffH2 = kOffSB2 + kSizeSB2;                         // 16,384 B
constexpr int kSizeH2 = kBM * kStreams * kBH2 * 2;
constexpr int kOffO2 = kOffH2 + kSizeH2;                           // 4,096 B
constexpr int kSizeO2 = kBM * kBH2 * 2;
constexpr int kOffWarpDot = kOffO2 + kSizeO2;                      // 512 B
constexpr int kSizeWarpDot = 2 * kBM * 4;
static_assert(kOffRstd2 + kSizeRstd2 <= kOffDownFp8,
              "Phase 2 DSMEM copy dst strictly disjoint from Phase 1 handoff");
static_assert(kOffWarpDot + kSizeWarpDot <= kSmemBytes,
              "Phase 2 BM=64 MXFP8 SMEM fits inside 95,744 B budget");

__device__ __forceinline__ unsigned int ld_su32(unsigned int addr) {
    unsigned int v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

__device__ __forceinline__ unsigned int ld_su8(unsigned int addr) {
    unsigned int v;
    asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

__device__ __forceinline__ void st_sv2(unsigned int addr, uint2 v) {
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(addr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st_sv4(unsigned int addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ float w4a4_rcp_approx_ftz(float v) {
    float r;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ float hc_rcp_nr1(float den) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(den));
    return __fmaf_rn(__fmaf_rn(-den, r, 1.0f), r, r);
}

__device__ __forceinline__ float hc_fast_sigmoid_tanh(float x_half) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x_half));
    return __fmaf_rn(0.5f, t, 0.5f);
}

__device__ __forceinline__ void w4a4_st4_hint(void* dst, unsigned int val, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;\n"
                 :: "l"(dst), "r"(val), "l"(pol) : "memory");
}

__device__ __forceinline__ void cp16_normal_u32(unsigned int dst, const void* src, bool pred) {
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(bytes));
}

__device__ __forceinline__ size_t scale_offset_128x4(
    unsigned int row,
    unsigned int group,
    unsigned int k_tiles) {
    const size_t tile_idx = static_cast<size_t>(row >> 7) * k_tiles + (group >> 2);
    const unsigned int r = row & 127u;
    return (tile_idx << 9) + ((r & 31u) << 4) + ((r >> 5) << 2) + (group & 3u);
}

__device__ __forceinline__ unsigned int w4a4_cvt_f32x8_to_e2m1x8(
    const float (&values)[8],
    float scale) {
#if Q4_HC_HAS_E2M1_CVT
    unsigned int result;
    const float v0 = values[0] * scale;
    const float v1 = values[1] * scale;
    const float v2 = values[2] * scale;
    const float v3 = values[3] * scale;
    const float v4 = values[4] * scale;
    const float v5 = values[5] * scale;
    const float v6 = values[6] * scale;
    const float v7 = values[7] * scale;
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(result)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return result;
#else
    (void)values;
    (void)scale;
    return 0u;
#endif
}

__device__ __forceinline__ unsigned int w4a4_cvt_f32x4_to_e2m1x4(
    const float (&values)[4],
    float scale) {
#if Q4_HC_HAS_E2M1_CVT
    unsigned short result;
    const float v0 = values[0] * scale;
    const float v1 = values[1] * scale;
    const float v2 = values[2] * scale;
    const float v3 = values[3] * scale;
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "mov.b16 %0, {b0, b1};\n"
        "}"
        : "=h"(result)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return static_cast<unsigned int>(result);
#else
    (void)values;
    (void)scale;
    return 0u;
#endif
}

// Phase 1 producer warps (0-7): exact BF16 hyper' + exact FP32 rstd + in-register MXFP8
// quantization (4 consecutive lanes = 1 block of 32) into swizzled sA1 + sSA1.
// When `kHasCore == false` (no pending injection, e.g., layer 0 and post-PLE layer 1),
// skips reading `core`/`residual` and skips writing `hyper` back to DRAM.
// When `kDiscardCore == true` (`moe_rows`: 3.75 MiB across 12 clusters, discarded after
// Phase-1 `cluster.sync()`), keep `pol_el` on `crow` so rank 0 does not demote dirty L2 lines
// to `evict_first` before sibling ranks 1..3 read them and before `discard.global.L2` fires.
template <bool kHasCore = true, bool kDiscardCore = false>
__device__ __forceinline__ float produce_rows_inject_bm64_mxfp8(
    unsigned char* smem,
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ core,
    const __nv_bfloat16* __restrict__ residual,
    int s,
    int t0,
    unsigned int num_tokens,
    float eps) {
    const unsigned int sbase = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    const int pr = threadIdx.x >> 2;   // 0..63
    const int pv = threadIdx.x & 3;    // 0..3 (8 elems each = 32-elem MXFP8 block)
    const int ptoken = t0 + pr;
    const bool prow = ptoken < (int)num_tokens;
    const size_t row_idx = prow ? (size_t)ptoken : 0;
    __nv_bfloat16* hrow = hyper + row_idx * kWidth + s * kHidden + pv * 8;
    const __nv_bfloat16* crow = kHasCore ? (core + row_idx * kHidden + pv * 8) : nullptr;
    const float scale =
        (kHasCore && prow) ? __bfloat162float(residual[row_idx * kWidth + (kWidth - kStreams) + s]) : 0.0f;
    const uint64_t pol_ef = policy_evict_first();
    const uint64_t pol_el = policy_evict_last();

    const unsigned int swz_ch = static_cast<unsigned int>((pv >> 1) ^ ((pr >> 2) & 1));
    const unsigned int sa_row_off =
        sbase + kOffA1 + static_cast<unsigned int>(pr * 32) + (swz_ch << 4) + static_cast<unsigned int>((pv & 1) << 3);
    unsigned char* const ssa_base = smem + kOffSA1 + pr;

    float sums[kSlots];
#pragma unroll
    for (int j = 0; j < kSlots; ++j) sums[j] = 0.0f;
    Vec8 rh[4], rc[4];
    const uint4 zero = make_uint4(0, 0, 0, 0);

    auto load_stage = [&](int q, int stg) {
        if constexpr (kHasCore) {
            rh[stg].raw = prow ? load_row16<true>(hrow + q * kBK) : zero;
            rc[stg].raw = prow
                              ? load_row16_stream<true>(crow + q * kBK, kDiscardCore ? pol_el : pol_ef)
                              : zero;
        } else {
            rh[stg].raw = prow ? load_row16_stream<true>(hrow + q * kBK, pol_el) : zero;
        }
    };

    auto produce_sub = [&](int q, int slot, int buf, int sub, int stg) {
        Vec8 out;
        if constexpr (kHasCore) {
            const __nv_bfloat162* rc_p = reinterpret_cast<const __nv_bfloat162*>(&rc[stg]);
            const __nv_bfloat162* rh_p = reinterpret_cast<const __nv_bfloat162*>(&rh[stg]);
            __nv_bfloat162* out_p = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a = __bfloat1622float2(rc_p[j]);
                const float2 h = __bfloat1622float2(rh_p[j]);
                out_p[j] = __floats2bfloat162_rn(h.x + a.x * scale, h.y + a.y * scale);
            }
            if (prow) {
                store_row16_stream(hrow + q * kBK, out.raw, pol_el);
            }
        } else {
            out = rh[stg];
        }
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&out);
        float fv[8];
        float acc = sums[slot];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            fv[2 * j] = f.x;
            fv[2 * j + 1] = f.y;
            acc += f.x * f.x + f.y * f.y;
        }
        sums[slot] = acc;

        uint2 q_out;
        unsigned char s_out;
        hc_bm64_upmix::mxfp8_quant_quad(fv, q_out, s_out);
        st_sv2(sa_row_off + static_cast<unsigned int>(buf * kStageA1 + sub * kSubA1), q_out);
        if (pv == 0) {
            ssa_base[buf * kStageSA1 + sub * kBM] = s_out;
        }
    };

    static_assert((kSteps1 == 40 || kSteps1 == 32) && kSlots == 16,
                  "kBK=64 producer assumes 32 or 40 steps, 16 slots");
    load_stage(0, 0);
    load_stage(1, 1);
    load_stage(2, 2);
    load_stage(3, 3);
    produce_sub(0, 0, 0, 0, 0);
    produce_sub(1, 1, 0, 1, 1);
    load_stage(4, 0);
    load_stage(5, 1);
    for (int step0 = 0; step0 < kSteps1; step0 += 8) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int step = step0 + u;
            pipe_barrier();
            if (step + 1 < kSteps1) {
                const int next_q0 = 2 * (step + 1);
                const int next_buf = (u + 1) & 1;
                const int stg0 = next_buf * 2;
                const int slot0 = (2 * (u + 1)) & (kSlots - 1);
                produce_sub(next_q0, slot0, next_buf, 0, stg0);
                produce_sub(next_q0 + 1, slot0 + 1, next_buf, 1, stg0 + 1);
                if (next_q0 + 4 < kSteps) {
                    load_stage(next_q0 + 4, stg0);
                    load_stage(next_q0 + 5, stg0 + 1);
                }
            }
        }
    }
    float half[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float* v = sums + 8 * g;
        const float x0 = v[0] + v[4], x1 = v[1] + v[5], x2 = v[2] + v[6], x3 = v[3] + v[7];
        const float y0 = x0 + x2, y1 = x1 + x3;
        float wsum = y0 + y1;
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
        half[g] = wsum;
    }
    return rsqrtf(hc_div_approx(half[0] + half[1], (float)kHidden) + eps);
}

// Phase 1 MMA warps (8-15): m16n8k32 MXFP8 on swizzled sA1 x sB1 (0 bank conflicts).
__device__ __forceinline__ void multiply_rows_mxfp8_u32(
    unsigned char* smem,
    const unsigned char* __restrict__ folded_mxfp8,
    int s,
    float (&acc)[kFrags][4]) {
    unsigned int sbase = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }\n"
                 : "+r"(sbase));
    const int mt = threadIdx.x - kProducers;
    const int mw = mt >> 5;
    const int lane = mt & 31;
    const int wm = mw >> 1;
    const int wn = mw & 1;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int fr0 = wm * 16 + group_id;
    const int fr1 = fr0 + 8;
    const unsigned int a_c0 = static_cast<unsigned int>((((fr0 >> 2) & 1) << 4) + tid4 * 4);
    const unsigned int a_c1 = a_c0 ^ 16u;

    const int n0 = mt >> 1;  // 0..127
    const int ch = mt & 1;   // 0..1 (16B half of 32B row)
    const unsigned char* const fq_base =
        folded_mxfp8 + (static_cast<size_t>(s) * kNTotal + static_cast<size_t>(n0)) * kHidden + ch * 16;
    const unsigned char* const fs_base =
        folded_mxfp8 + kFoldedMxfp8ScaleOff + static_cast<size_t>(s) * kBlocksK * kNPad;
    const unsigned int sb_swz0 = static_cast<unsigned int>((ch ^ ((n0 >> 2) & 1)) << 4);
    const unsigned int sb_dst0 = sbase + kOffB1 + static_cast<unsigned int>(n0 * 32) + sb_swz0;
    const bool pad2 = (n0 + 256) < kNPad;
    const bool ok2 = (n0 + 256) < kNTotal;

    const uint64_t pol_el = policy_evict_last();
    auto load_b = [&](int step, int bslot) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int q = 2 * step + sub;
            const unsigned char* src = fq_base + q * 32;
            unsigned int dst = sb_dst0 + static_cast<unsigned int>(bslot * kStageB1 + sub * kSubB1);
            hc_bm64_upmix::cp16_hint_u32(dst, src, true, pol_el);
            dst += static_cast<unsigned int>(128 * 32);
            src += static_cast<size_t>(128) * kHidden;
            hc_bm64_upmix::cp16_hint_u32(dst, src, true, pol_el);
            if (pad2) {
                dst += static_cast<unsigned int>(128 * 32);
                src += static_cast<size_t>(128) * kHidden;
                hc_bm64_upmix::cp16_hint_u32(dst, ok2 ? src : fq_base, ok2, pol_el);
            }
        }
        if (mt < (kStageSB1 / 16)) {
            hc_bm64_upmix::cp16_hint_u32(
                sbase + kOffSB1 + static_cast<unsigned int>(bslot * kStageSB1 + mt * 16),
                fs_base + static_cast<size_t>(2 * step) * kNPad + mt * 16,
                true, pol_el);
        }
        cp_async_commit();
    };

#pragma unroll
    for (int f = 0; f < kFrags; ++f)
#pragma unroll
        for (int x = 0; x < 4; ++x) acc[f][x] = 0.0f;

    load_b(0, 0);
    load_b(1, 1);

    auto step_mma = [&](int step, int buf, int bslot, int next_bslot) {
        cp_async_wait_prev();
        pipe_barrier();
        if (step + 2 < kSteps1) {
            load_b(step + 2, next_bslot);
        } else {
            cp_async_commit();
        }
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const unsigned int sa_buf =
                sbase + kOffA1 + static_cast<unsigned int>(buf * kStageA1 + sub * kSubA1);
            const unsigned int ssa_buf =
                sbase + kOffSA1 + static_cast<unsigned int>(buf * kStageSA1 + sub * kBM);
            const unsigned int sb_buf =
                sbase + kOffB1 + static_cast<unsigned int>(bslot * kStageB1 + sub * kSubB1);
            const unsigned int ssb_buf =
                sbase + kOffSB1 + static_cast<unsigned int>(bslot * kStageSB1 + sub * kNPad);

            const unsigned int a0 = ld_su32(sa_buf + static_cast<unsigned int>(fr0 * 32) + a_c0);
            const unsigned int a1 = ld_su32(sa_buf + static_cast<unsigned int>(fr1 * 32) + a_c0);
            const unsigned int a2 = ld_su32(sa_buf + static_cast<unsigned int>(fr0 * 32) + a_c1);
            const unsigned int a3 = ld_su32(sa_buf + static_cast<unsigned int>(fr1 * 32) + a_c1);
#if Q4_HC_HAS_SM120_MX_MMA
            const unsigned int sfa = ld_su8(ssa_buf + static_cast<unsigned int>(fr0 + 8 * (lane & 1)));
#else
            const unsigned int sfa = ld_su8(ssa_buf + static_cast<unsigned int>(fr0)) |
                                     (ld_su8(ssa_buf + static_cast<unsigned int>(fr1)) << 8);
#endif
#pragma unroll
            for (int f = 0; f < kFrags; ++f) {
                const int nc = wn * (kFrags * 8) + f * 8 + group_id;
                const unsigned int b_c0 = static_cast<unsigned int>((((nc >> 2) & 1) << 4) + tid4 * 4);
                const unsigned int b_c1 = b_c0 ^ 16u;
                const unsigned int b0 = ld_su32(sb_buf + static_cast<unsigned int>(nc * 32) + b_c0);
                const unsigned int b1 = ld_su32(sb_buf + static_cast<unsigned int>(nc * 32) + b_c1);
                const unsigned int sfb = ld_su8(ssb_buf + static_cast<unsigned int>(nc));
                hc_bm32_mxfp8::mma_mxfp8_m16n8k32(acc[f], a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
    };

    static_assert((kSteps1 == 40 || kSteps1 == 32) && kStagesB == 3,
                  "period-6 unroll assumes kSteps1 in {32, 40}, kStagesB=3");
    constexpr int kMainEnd1 = (kSteps1 / 6) * 6;
    for (int step0 = 0; step0 < kMainEnd1; step0 += 6) {
#pragma unroll
        for (int u = 0; u < 6; ++u) {
            step_mma(step0 + u, u & 1, u % kStagesB, (u + 2) % kStagesB);
        }
    }
    if constexpr (kSteps1 == 40) {
        step_mma(36, 0, 0, 2);
        step_mma(37, 1, 1, 0);
        step_mma(38, 0, 2, 1);
        step_mma(39, 1, 0, 2);
    } else {
        step_mma(30, 0, 0, 2);
        step_mma(31, 1, 1, 0);
    }
}

template <bool kAmax, bool kMxfp8Gate, bool kW4a4Gate = false, typename Shape = HcActiveShape, bool kDiscardCore = false, bool kNvfp4Proj = false, bool kHasCore = true>
__device__ __forceinline__ void inject_upmix_bm64_mxfp8_body(
    unsigned char* smem,
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ core,
    __nv_bfloat16* residual,
    const unsigned char* __restrict__ folded_mxfp8,
    const uint8_t* __restrict__ up_packed,
    const uint8_t* __restrict__ up_scales,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ mixed,
    unsigned int num_tokens,
    float scale2_down,
    float scale2_inject,
    float alpha_up,
    float eps,
    unsigned int* __restrict__ amax_bits,
    unsigned char* __restrict__ xq,
    unsigned char* __restrict__ xs,
    const __nv_bfloat16* __restrict__ shared_gate,
    float* __restrict__ ss_out,
    float* __restrict__ w4_xscale2 = nullptr,
    unsigned char* __restrict__ a8_out = nullptr,
    float* __restrict__ a8_scale_out = nullptr) {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    constexpr int kRowsPerRank = kBM / kStreams;  // 16
    const int t0_tile = static_cast<int>(blockIdx.y) * kBM;

    // ---- Phase 1: Inject + rstd + MXFP8 folded GEMM + in-place MXFP8 down quant ----
    {
        const int tid = threadIdx.x;
        float* srstd = reinterpret_cast<float*>(smem + kOffRstd);
        float p1_acc[kFrags][4];
        if (tid < kProducers) {
            const float r = produce_rows_inject_bm64_mxfp8<kHasCore, kDiscardCore>(
                smem, hyper, core, residual, blockIdx.x, t0_tile, num_tokens, eps);
            if ((tid & 3) == 0) {
                srstd[tid >> 2] = r;
            }
        } else {
            multiply_rows_mxfp8_u32(smem, folded_mxfp8, blockIdx.x, p1_acc);
        }
        __syncthreads();

        float* __restrict__ sq = reinterpret_cast<float*>(smem);
        if (tid >= kProducers) {
            const int mt = tid - kProducers;
            const int lane = mt & 31;
            const int wm = (mt >> 5) >> 1;
            const int wn = (mt >> 5) & 1;
            const int row0 = wm * 16 + (lane >> 2);
            const int row1 = row0 + 8;
            const float rs0 = srstd[row0];
            const float rs1 = srstd[row1];
#pragma unroll
            for (int f = 0; f < kFrags; ++f) {
                const int n = wn * (kFrags * 8) + f * 8 + 2 * (lane & 3);
                if (n >= kNTotal) continue;
                *reinterpret_cast<float2*>(&sq[row0 * kNTotal + n]) =
                    make_float2(rs0 * p1_acc[f][0], rs0 * p1_acc[f][1]);
                *reinterpret_cast<float2*>(&sq[row1 * kNTotal + n]) =
                    make_float2(rs1 * p1_acc[f][2], rs1 * p1_acc[f][3]);
            }
        }
        cluster.sync();

        if constexpr (kDiscardCore) {
            if (core != nullptr && ((reinterpret_cast<uintptr_t>(core) & 127u) == 0u)) {
                const int row0_c = t0_tile + static_cast<int>(blockIdx.x) * kRowsPerRank;
                const int valid_c = min(kRowsPerRank, max(0, (int)num_tokens - row0_c));
                const unsigned char* base_c =
                    reinterpret_cast<const unsigned char*>(core + (size_t)row0_c * kHidden);
                const int c_lines = valid_c * (kHidden * (int)sizeof(__nv_bfloat16) / 128);
                for (int line = tid; line < c_lines; line += kThreads) {
                    const unsigned char* p = base_c + (size_t)line * 128;
                    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
                }
            }
        }

        const int s = blockIdx.x;
        const int t0 = t0_tile;
        const float2* const sq2 = reinterpret_cast<const float2*>(sq);
        const float2* const rq1 = reinterpret_cast<const float2*>(cluster.map_shared_rank(sq, (s + 1) & 3));
        const float2* const rq2 = reinterpret_cast<const float2*>(cluster.map_shared_rank(sq, (s + 2) & 3));
        const float2* const rq3 = reinterpret_cast<const float2*>(cluster.map_shared_rank(sq, (s + 3) & 3));
        __nv_bfloat16* const sdown_own = reinterpret_cast<__nv_bfloat16*>(smem + kOffDownOwn);
        constexpr int kPairsPerRow = kNTotal / 2;
        constexpr int kPairsPerRank = kRowsPerRank * kPairsPerRow;
        for (int idx = tid; idx < kPairsPerRank; idx += kThreads) {
            const int r_local = idx / kPairsPerRow;
            const int p = idx - r_local * kPairsPerRow;
            const int row = s * kRowsPerRank + r_local;
            const int t = t0 + row;
            const unsigned int n = (unsigned int)(2 * p);
            const int q_pair_idx = row * kPairsPerRow + p;
            const float2 vs = sq2[q_pair_idx], v1 = rq1[q_pair_idx], v2 = rq2[q_pair_idx], v3 = rq3[q_pair_idx];
            float2 q0, q1, q2, q3;
            if (s == 0) {
                q0 = vs; q1 = v1; q2 = v2; q3 = v3;
            } else if (s == 1) {
                q0 = v3; q1 = vs; q2 = v1; q3 = v2;
            } else if (s == 2) {
                q0 = v2; q1 = v3; q2 = vs; q3 = v1;
            } else {
                q0 = v1; q1 = v2; q2 = v3; q3 = vs;
            }
            const float sum0 = (((0.0f + q0.x) + q1.x) + q2.x) + q3.x;
            const float sum1 = (((0.0f + q0.y) + q1.y) + q2.y) + q3.y;
            if (n < (unsigned int)kRank2) {
                const float x0 = (scale2_down * sum0) * (1.0f / (float)kStreams);
                const float x1 = (scale2_down * sum1) * (1.0f / (float)kStreams);
                const __nv_bfloat162 dval =
                    __floats2bfloat162_rn(hc_fast_div_rn_1p_exp(x0), hc_fast_div_rn_1p_exp(x1));
                *reinterpret_cast<__nv_bfloat162*>(&sdown_own[r_local * kRank2 + n]) =
                    (t < (int)num_tokens) ? dval : __floats2bfloat162_rn(0.0f, 0.0f);
            } else if (t < (int)num_tokens) {
                const float x0 = (scale2_inject * sum0) * (1.0f / (float)kStreams);
                const float x1 = (scale2_inject * sum1) * (1.0f / (float)kStreams);
                *reinterpret_cast<__nv_bfloat162*>(
                    &residual[(size_t)t * kWidth + (kWidth - kStreams) + (n - kRank2)]) =
                    __floats2bfloat162_rn(2.0f * hc_fast_rcp_rn_1p_exp(x0), 2.0f * hc_fast_rcp_rn_1p_exp(x1));
            }
        }
        __syncthreads();

        // 16 warps quantize 16 owned `down` rows in-place -> MXFP8 (E4M3 + block-32 UE8M0).
        {
            const int r_local = tid >> 5;  // 0..15
            const int lane = tid & 31;
            float fv[16];
            float amax16 = 0.0f;
            if (lane < kRankGroups4) {
                const __nv_bfloat162* src =
                    reinterpret_cast<const __nv_bfloat162*>(sdown_own + r_local * kRank2 + lane * 16);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f = __bfloat1622float2(src[j]);
                    fv[2 * j] = f.x;
                    fv[2 * j + 1] = f.y;
                    amax16 = fmaxf(amax16, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            const float amax32 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
            uint4 q16 = make_uint4(0u, 0u, 0u, 0u);
            unsigned char ss = 0u;
            if (lane < kRankGroups4 && amax32 > 0.0f) {
                const unsigned int bits = __float_as_uint(__fmul_rn(amax32, 1.0f / 448.0f));
                const int k = (bits <= 0x00800000u)
                                  ? -127
                                  : ((bits >= 0x7f000000u)
                                         ? 127
                                         : (static_cast<int>((bits + 0x007fffffu) >> 23) - 127));
                const float inv = __int_as_float((127 - k) << 23);
                q16.x = hc_bm32_mxfp8::pack_e4m3x4_f32(fv[0] * inv, fv[1] * inv, fv[2] * inv, fv[3] * inv);
                q16.y = hc_bm32_mxfp8::pack_e4m3x4_f32(fv[4] * inv, fv[5] * inv, fv[6] * inv, fv[7] * inv);
                q16.z = hc_bm32_mxfp8::pack_e4m3x4_f32(fv[8] * inv, fv[9] * inv, fv[10] * inv, fv[11] * inv);
                q16.w = hc_bm32_mxfp8::pack_e4m3x4_f32(fv[12] * inv, fv[13] * inv, fv[14] * inv, fv[15] * inv);
                ss = static_cast<unsigned char>(k + 127);
            }
            __syncthreads();
            if (lane < kRankGroups4) {
                reinterpret_cast<uint4*>(smem + kOffDownFp8)[r_local * kRankGroups4 + lane] = q16;
                if ((lane & 1) == 0) {
                    (smem + kOffDownSc8)[r_local * 12 + (lane >> 1)] = ss;
                }
            }
        }

        if constexpr (kHasCore && !kDiscardCore) {
            if (core != nullptr && core != mixed && ((reinterpret_cast<uintptr_t>(core) & 127u) == 0u)) {
                const int row0_disc = t0 + s * kRowsPerRank;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1030 || __CUDA_ARCH__ == 1000)
                constexpr int kCoreDirtyWindow = 18432;  // <= 90 MiB in 96 MiB L2
#else
                constexpr int kCoreDirtyWindow = 4608;   // <= 22.5 MiB in 24 MiB GB10 L2
#endif
                if (row0_disc + kCoreDirtyWindow >= (int)num_tokens) {
                    const int valid_rows = min(kRowsPerRank, max(0, (int)num_tokens - row0_disc));
                    const unsigned char* base_disc =
                        reinterpret_cast<const unsigned char*>(core + (size_t)row0_disc * kHidden);
                    const int total_lines = valid_rows * (kHidden * (int)sizeof(__nv_bfloat16) / 128);
                    for (int line = tid; line < total_lines; line += kThreads) {
                        const unsigned char* p = base_disc + (size_t)line * 128;
                        asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
                    }
                }
            }
        }

        asm volatile("fence.proxy.async.global;\n\tfence.acq_rel.cluster;\n" ::: "memory");
        cluster.sync();
    }

    // ---- Phase 2 Setup: DSMEM copy MXFP8 A -> swizzled [10][64][32] + sSA2 + sRstd2 ----
    const int s = blockIdx.x;
    const int t0 = t0_tile;
    int tid;
    asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(tid));
    unsigned int sbase = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }\n"
                 : "+r"(sbase));
    {
        const uint4* fp0 = reinterpret_cast<const uint4*>(cluster.map_shared_rank(smem + kOffDownFp8, 0));
        const uint4* fp1 = reinterpret_cast<const uint4*>(cluster.map_shared_rank(smem + kOffDownFp8, 1));
        const uint4* fp2 = reinterpret_cast<const uint4*>(cluster.map_shared_rank(smem + kOffDownFp8, 2));
        const uint4* fp3 = reinterpret_cast<const uint4*>(cluster.map_shared_rank(smem + kOffDownFp8, 3));
        for (int idx = tid; idx < kBM * kRankGroups4; idx += kThreads) {
            const int row = idx / kRankGroups4;
            const int rem = idx - row * kRankGroups4;
            const int kb = rem >> 1;
            const int ch = rem & 1;
            const int sr = row >> 4;
            const int rl = row & 15;
            const uint4* src = (sr == 0) ? fp0 : ((sr == 1) ? fp1 : ((sr == 2) ? fp2 : fp3));
            const uint4 v = src[rl * kRankGroups4 + rem];
            const unsigned int dst = sbase + kOffA2 +
                                     static_cast<unsigned int>(kb * (kBM * 32) + row * 32) +
                                     static_cast<unsigned int>((ch ^ ((row >> 2) & 1)) << 4);
            st_sv4(dst, v);
        }
        if (tid < kBM * 3) {
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(cluster.map_shared_rank(smem + kOffDownSc8, 0));
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(cluster.map_shared_rank(smem + kOffDownSc8, 1));
            const uint32_t* sc2 = reinterpret_cast<const uint32_t*>(cluster.map_shared_rank(smem + kOffDownSc8, 2));
            const uint32_t* sc3 = reinterpret_cast<const uint32_t*>(cluster.map_shared_rank(smem + kOffDownSc8, 3));
            const int row = tid / 3;
            const int c = tid - row * 3;
            const int sr = row >> 4;
            const int rl = row & 15;
            const uint32_t* src = (sr == 0) ? sc0 : ((sr == 1) ? sc1 : ((sr == 2) ? sc2 : sc3));
            reinterpret_cast<uint32_t*>(smem + kOffSA2)[tid] = src[rl * 3 + c];
        }
        if (tid < kBM * kStreams) {
            const float* rs0 = reinterpret_cast<const float*>(cluster.map_shared_rank(smem + kOffRstd, 0));
            const float* rs1 = reinterpret_cast<const float*>(cluster.map_shared_rank(smem + kOffRstd, 1));
            const float* rs2 = reinterpret_cast<const float*>(cluster.map_shared_rank(smem + kOffRstd, 2));
            const float* rs3 = reinterpret_cast<const float*>(cluster.map_shared_rank(smem + kOffRstd, 3));
            const int rrow = tid >> 2;
            const int rst = tid & 3;
            const float* src = (rst == 0) ? rs0 : ((rst == 1) ? rs1 : ((rst == 2) ? rs2 : rs3));
            reinterpret_cast<float*>(smem + kOffRstd2)[rrow * kStreams + rst] = src[rrow];
        }
    }
    cluster.sync();

    // ---- Phase 2: 20 strided H-tiles/rank with 2-stage double-buffered pre-transcoded MXFP8 TC ----
    // `up_packed` points to pre-swizzled `up_q` [80][2][128][160] E4M3 (3,276,800 B),
    // `up_scales` points to `up_s` [80][2][128][8] UE8M0 (163,840 B), produced once per layer
    // by `qwen4_hc_prep_up_mxfp8` (3.28 MiB L2-resident; zero per-tile NVFP4->MXFP8 transcoding).
    const uint64_t pol_el_up = policy_evict_last();
    auto cp_async_up_half = [&](int ht, int kh, int slot) {
        const size_t slice = static_cast<size_t>(ht) * 2u + static_cast<size_t>(kh);
        const uint8_t* const q_src = up_packed + slice * static_cast<size_t>(kStageB2);
        const uint8_t* const s_src = up_scales + slice * static_cast<size_t>(kStageSB2);
        const unsigned int sb_slot = sbase + kOffB2 + static_cast<unsigned int>(slot * kStageB2);
        const unsigned int ssb_slot = sbase + kOffSB2 + static_cast<unsigned int>(slot * kStageSB2);
        static_assert(kStageB2 == 20480 || kStageB2 == 16384, "supported kStageB2 sizes");
        hc_bm64_upmix::cp16_hint_u32(
            sb_slot + static_cast<unsigned int>(tid * 16), q_src + static_cast<size_t>(tid) * 16u, true, pol_el_up);
        hc_bm64_upmix::cp16_hint_u32(
            sb_slot + static_cast<unsigned int>((tid + kThreads) * 16),
            q_src + static_cast<size_t>(tid + kThreads) * 16u, true, pol_el_up);
        if constexpr (kStageB2 == 20480) {
            if (tid < 256) {
                hc_bm64_upmix::cp16_hint_u32(
                    sb_slot + static_cast<unsigned int>((tid + 2 * kThreads) * 16),
                    q_src + static_cast<size_t>(tid + 2 * kThreads) * 16u, true, pol_el_up);
            }
            if (tid >= 256 && tid < 320) {
                const int sc_i = tid - 256;
                hc_bm64_upmix::cp16_hint_u32(
                    ssb_slot + static_cast<unsigned int>(sc_i * 16),
                    s_src + static_cast<size_t>(sc_i) * 16u, true, pol_el_up);
            }
        } else {
            if (tid < 64) {
                hc_bm64_upmix::cp16_hint_u32(
                    ssb_slot + static_cast<unsigned int>(tid * 16),
                    s_src + static_cast<size_t>(tid) * 16u, true, pol_el_up);
            }
        }
        cp_async_commit();
    };

    // Prime sB2[0] with (ht = s, kh = 0).
    cp_async_up_half(s, 0, 0);

    float nf4_scale2 = 0.0f;
    float inv_nf4_s2_over_6 = 0.0f;
    float a8_scale = 0.0f;
    float inv_a8 = 0.0f;
    if constexpr (kW4a4Gate || kNvfp4Proj) {
        // Compute max(|1 + norm_w|) overlapped with initial cp_async_up_half (0 extra latency).
        float wmax = 0.0f;
        const __nv_bfloat162* const nw2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
        for (int i = tid; i < (kStreams * kHidden) / 2; i += kThreads) {
            const float2 f = __bfloat1622float2(nw2[i]);
            wmax = fmaxf(wmax, fmaxf(fabsf(1.0f + f.x), fabsf(1.0f + f.y)));
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, d));
        }
        float* const s_wmax = reinterpret_cast<float*>(smem + kOffWarpDot);
        if ((tid & 31) == 0) s_wmax[tid >> 5] = wmax;
        asm volatile("cp.async.wait_group 0;\n\tbar.sync 0;\n" ::: "memory");
        wmax = s_wmax[0];
#pragma unroll
        for (int w = 1; w < kThreads / 32; ++w) wmax = fmaxf(wmax, s_wmax[w]);
        const float nf4_bound = fmaxf(32.0f * wmax, 64.0f);
        nf4_scale2 = nf4_bound * (1.0f / 2688.0f);
        inv_nf4_s2_over_6 = 448.0f * hc_rcp_nr1(nf4_bound);
        const float fp8_bound = fmaxf(32.0f * wmax, 64.0f);
        a8_scale = fp8_bound * (1.0f / 448.0f);
        inv_a8 = inv_nf4_s2_over_6;
    } else {
        asm volatile("cp.async.wait_group 0;\n\tbar.sync 0;\n" ::: "memory");
    }

    int cur_slot = 0;
    float amax = 0.0f;
    const float half_alpha_up = 0.5f * alpha_up;
    float dot_acc[2];
    if constexpr (kMxfp8Gate || kW4a4Gate) {
        dot_acc[0] = 0.0f;
        dot_acc[1] = 0.0f;
    }

#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const int warp_id = s + 4 * g;

        constexpr int kHTilesPerGroup = (kHidden / kBH2) / 8;
#pragma unroll 1
        for (int ti = 0; ti < kHTilesPerGroup; ++ti) {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int wm = warp >> 2;
            const int wh = warp & 3;
            const int group_id = lane >> 2;
            const int tid4 = lane & 3;
            const int fr0 = wm * 16 + group_id;
            const int fr1 = fr0 + 8;
            const int m_sfa = fr0 + 8 * (lane & 1);
            const unsigned int a_c0 = static_cast<unsigned int>((((fr0 >> 2) & 1) << 4) + tid4 * 4);
            const unsigned int a_c1 = a_c0 ^ 16u;
            const int ht = warp_id + 8 * ti;
            const int h0 = ht * kBH2;
            const bool do_gate_dot = (kMxfp8Gate || kW4a4Gate) && (ss_out != nullptr) && (shared_gate != nullptr);
            const bool full_tile = ((unsigned int)(t0 + kBM) <= num_tokens);
            const uint64_t pol_ef = policy_evict_first();

            bool has_next_ht = false;
            int next_ht = ht;
            if (ti + 1 < kHTilesPerGroup) {
                has_next_ht = true;
                next_ht = warp_id + 8 * (ti + 1);
            } else if (g == 0) {
                has_next_ht = true;
                next_ht = s + 4;
            }

            float acc[kStreams][4];
#pragma unroll
            for (int st = 0; st < kStreams; ++st)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[st][e] = 0.0f;

            // Step 1 (kh = 0): prefetch up(ht, kh=1) (Group A) AND hyper sH(ht) (Group B),
            // so sH flies across BOTH kh=0 AND kh=1 MXFP8 MMAs (40 MMAs total).
            cp_async_up_half(ht, 1, cur_slot ^ 1);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = tid + j * kThreads;
                const int piece = idx & 3;
                const int st = (idx >> 2) & 3;
                const int row = idx >> 4;
                const int t = t0 + row;
                const bool ok = full_tile || (t < (int)num_tokens);
                const unsigned int dst = sbase + kOffH2 + hc_bm64_upmix::swz_h2(row, st, piece);
                const __nv_bfloat16* src =
                    hyper + (size_t)(ok ? t : 0) * kWidth + st * kHidden + h0 + piece * 8;
                hc_bm64_upmix::cp16_hint_u32(dst, src, ok, pol_ef);
            }
            cp_async_commit();

            {
                const unsigned int sb_slot = sbase + kOffB2 + static_cast<unsigned int>(cur_slot * kStageB2);
                const unsigned int ssb_slot = sbase + kOffSB2 + static_cast<unsigned int>(cur_slot * kStageSB2);
#pragma unroll
                for (int kb_local = 0; kb_local < (kRankGroups8 / 2); ++kb_local) {
                    const int kb = kb_local;
                    const unsigned int sa_kb = sbase + kOffA2 + static_cast<unsigned int>(kb * (kBM * 32));
                    const unsigned int a0 = ld_su32(sa_kb + static_cast<unsigned int>(fr0 * 32) + a_c0);
                    const unsigned int a1 = ld_su32(sa_kb + static_cast<unsigned int>(fr1 * 32) + a_c0);
                    const unsigned int a2 = ld_su32(sa_kb + static_cast<unsigned int>(fr0 * 32) + a_c1);
                    const unsigned int a3 = ld_su32(sa_kb + static_cast<unsigned int>(fr1 * 32) + a_c1);
#if Q4_HC_HAS_SM120_MX_MMA
                    const unsigned int sfa = ld_su8(sbase + kOffSA2 + static_cast<unsigned int>(m_sfa * 12 + kb));
#else
                    const unsigned int sfa =
                        ld_su8(sbase + kOffSA2 + static_cast<unsigned int>(fr0 * 12 + kb)) |
                        (ld_su8(sbase + kOffSA2 + static_cast<unsigned int>(fr1 * 12 + kb)) << 8);
#endif
#pragma unroll
                    for (int st = 0; st < kStreams; ++st) {
                        const int nc = st * 32 + wh * 8 + group_id;
                        const unsigned int b_c0 = static_cast<unsigned int>((((nc >> 2) & 1) << 4) + tid4 * 4);
                        const unsigned int b_c1 = b_c0 ^ 16u;
                        const unsigned int b_base = sb_slot + static_cast<unsigned int>(nc * kRankHalf + kb_local * 32);
                        const unsigned int b0 = ld_su32(b_base + b_c0);
                        const unsigned int b1 = ld_su32(b_base + b_c1);
                        const unsigned int sfb = ld_su8(ssb_slot + static_cast<unsigned int>(nc * 8 + kb_local));
                        hc_bm32_mxfp8::mma_mxfp8_m16n8k32(acc[st], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }
            // Drain Group A (up(ht, kh=1)) while Group B (sH) remains in flight during kh=1.
            asm volatile("cp.async.wait_group 1;\n\tbar.sync 0;\n" ::: "memory");
            cur_slot ^= 1;

            // Step 2 (kh = 1): prefetch up(next_ht, kh=0) (Group C) overlapped with kh=1 MMAs + epilogue.
            if (has_next_ht) {
                cp_async_up_half(next_ht, 0, cur_slot ^ 1);
            }
            {
                const unsigned int sb_slot = sbase + kOffB2 + static_cast<unsigned int>(cur_slot * kStageB2);
                const unsigned int ssb_slot = sbase + kOffSB2 + static_cast<unsigned int>(cur_slot * kStageSB2);
#pragma unroll
                for (int kb_local = 0; kb_local < (kRankGroups8 / 2); ++kb_local) {
                    const int kb = (kRankGroups8 / 2) + kb_local;
                    const unsigned int sa_kb = sbase + kOffA2 + static_cast<unsigned int>(kb * (kBM * 32));
                    const unsigned int a0 = ld_su32(sa_kb + static_cast<unsigned int>(fr0 * 32) + a_c0);
                    const unsigned int a1 = ld_su32(sa_kb + static_cast<unsigned int>(fr1 * 32) + a_c0);
                    const unsigned int a2 = ld_su32(sa_kb + static_cast<unsigned int>(fr0 * 32) + a_c1);
                    const unsigned int a3 = ld_su32(sa_kb + static_cast<unsigned int>(fr1 * 32) + a_c1);
#if Q4_HC_HAS_SM120_MX_MMA
                    const unsigned int sfa = ld_su8(sbase + kOffSA2 + static_cast<unsigned int>(m_sfa * 12 + kb));
#else
                    const unsigned int sfa =
                        ld_su8(sbase + kOffSA2 + static_cast<unsigned int>(fr0 * 12 + kb)) |
                        (ld_su8(sbase + kOffSA2 + static_cast<unsigned int>(fr1 * 12 + kb)) << 8);
#endif
#pragma unroll
                    for (int st = 0; st < kStreams; ++st) {
                        const int nc = st * 32 + wh * 8 + group_id;
                        const unsigned int b_c0 = static_cast<unsigned int>((((nc >> 2) & 1) << 4) + tid4 * 4);
                        const unsigned int b_c1 = b_c0 ^ 16u;
                        const unsigned int b_base = sb_slot + static_cast<unsigned int>(nc * kRankHalf + kb_local * 32);
                        const unsigned int b0 = ld_su32(b_base + b_c0);
                        const unsigned int b1 = ld_su32(b_base + b_c1);
                        const unsigned int sfb = ld_su8(ssb_slot + static_cast<unsigned int>(nc * 8 + kb_local));
                        hc_bm32_mxfp8::mma_mxfp8_m16n8k32(acc[st], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }

            float w1[kStreams][2];
            const int hl = wh * 8 + 2 * (lane & 3);
#pragma unroll
            for (int st = 0; st < kStreams; ++st) {
                const __nv_bfloat162 w2 =
                    *reinterpret_cast<const __nv_bfloat162*>(norm_w + (size_t)st * kHidden + h0 + hl);
                w1[st][0] = 1.0f + __bfloat162float(w2.x);
                w1[st][1] = 1.0f + __bfloat162float(w2.y);
            }
            float2 gf = make_float2(0.0f, 0.0f);
            if constexpr (kMxfp8Gate || kW4a4Gate) {
                if (do_gate_dot) {
                    const __nv_bfloat162 g2 =
                        *reinterpret_cast<const __nv_bfloat162*>(shared_gate + h0 + hl);
                    gf = __bfloat1622float2(g2);
                }
            }
#pragma unroll
            for (int st = 0; st < kStreams; ++st) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[st][e] = hc_fast_sigmoid_tanh(acc[st][e] * half_alpha_up);
                }
            }
            cur_slot ^= 1;

            // Drain Group B (sH) while Group C (up(next_ht, 0), if any) keeps flying across epilogue.
            if (has_next_ht) {
                asm volatile("cp.async.wait_group 1;\n\tbar.sync 0;\n"
                             : "+f"(acc[kStreams - 1][3]) :: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n\tbar.sync 0;\n"
                             : "+f"(acc[kStreams - 1][3]) :: "memory");
            }

            const unsigned int in_piece = static_cast<unsigned int>((lane & 3) * 4);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = wm * 16 + (lane >> 2) + half * 8;
                const bool ok_row = full_tile || (t0 + row < (int)num_tokens);
                const unsigned int o_addr = sbase + kOffO2 + hc_bm64_upmix::swz_o2(row, wh) + in_piece;
                if (ok_row) {
                    const float4 r4 = *reinterpret_cast<const float4*>(smem + kOffRstd2 + row * 16);
                    const float r[kStreams] = {r4.x, r4.y, r4.z, r4.w};
                    __nv_bfloat162 h2[kStreams];
#pragma unroll
                    for (int st = 0; st < kStreams; ++st) {
                        const unsigned int raw_h =
                            ld_su32(sbase + kOffH2 + hc_bm64_upmix::swz_h2(row, st, wh) + in_piece);
                        h2[st] = *reinterpret_cast<const __nv_bfloat162*>(&raw_h);
                    }
                    const __nv_bfloat162 out = hc_bm64_upmix::mix_pair_gated(acc, half, h2, r, w1);
                    const unsigned int raw_o = *reinterpret_cast<const unsigned int*>(&out);
                    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(o_addr), "r"(raw_o) : "memory");
                    if constexpr (kAmax || kMxfp8Gate || kW4a4Gate) {
                        const float2 f = __bfloat1622float2(out);
                        if constexpr (kAmax) {
                            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                        }
                        if constexpr (kMxfp8Gate || kW4a4Gate) {
                            if (do_gate_dot) {
                                dot_acc[half] = __fmaf_rn(f.x, gf.x, dot_acc[half]);
                                dot_acc[half] = __fmaf_rn(f.y, gf.y, dot_acc[half]);
                            }
                        }
                    }
                } else {
                    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(o_addr) : "memory");
                }
            }

            if constexpr (kW4a4Gate || kNvfp4Proj) {
                const bool xq_only = kW4a4Gate ? (a8_out == nullptr) : (mixed == nullptr);
                if (xq_only) {
                    // All 4 warps (128 threads) of `wm` cooperate on 16 rows x 32 elems:
                    // 8 consecutive lanes per row (4 BF16 elems/thread -> half epilogue ALU)
                    // and a single 16-byte `uint4` xq store + 2-byte `uint16_t` xs store per row.
                    const unsigned int wm_bar = 1u + static_cast<unsigned int>(wm);
                    asm volatile("bar.sync %0, 128;\n" :: "r"(wm_bar) : "memory");
                    const int tid_wm = (wh << 5) | lane;
                    const int row = wm * 16 + (tid_wm >> 3);
                    const int hp = lane & 7;
                    const int piece = hp >> 1;
                    const int sub = hp & 1;
                    const int t = t0 + row;
                    const bool ok = full_tile || (t < (int)num_tokens);
                    const unsigned int o_addr =
                        sbase + kOffO2 + hc_bm64_upmix::swz_o2(row, piece) + static_cast<unsigned int>(sub * 8);
                    uint2 v;
                    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                                 : "=r"(v.x), "=r"(v.y)
                                 : "r"(o_addr));
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                    float fv[4];
                    float local_max = 0.0f;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float2 f2 = __bfloat1622float2(p2[j]);
                        fv[2 * j] = f2.x;
                        fv[2 * j + 1] = f2.y;
                        local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                    }
                    float group_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                    group_max = fmaxf(group_max, __shfl_xor_sync(0xffffffffu, group_max, 2));
                    const float fp8_f =
                        (group_max > 0.0f) ? fminf(group_max * inv_nf4_s2_over_6, 448.0f) : 0.0f;
                    const __nv_fp8_e4m3 enc_s = __nv_fp8_e4m3(fp8_f);
                    const float eff_s = static_cast<float>(enc_s) * nf4_scale2;
                    const float inv_eff = (eff_s > 0.0f) ? w4a4_rcp_approx_ftz(eff_s) : 0.0f;
                    const unsigned int packed2 = w4a4_cvt_f32x4_to_e2m1x4(fv, inv_eff);
                    const unsigned int packed2_hi = __shfl_xor_sync(0xffffffffu, packed2, 1);
                    const unsigned int word4 = (packed2 & 0xffffu) | (packed2_hi << 16);
                    const int base_hp = lane & ~7;
                    const unsigned int q0 = word4;
                    const unsigned int q1 = __shfl_sync(0xffffffffu, word4, base_hp + 2);
                    const unsigned int q2 = __shfl_sync(0xffffffffu, word4, base_hp + 4);
                    const unsigned int q3 = __shfl_sync(0xffffffffu, word4, base_hp + 6);
                    const unsigned int s0_b = static_cast<unsigned int>(enc_s.__x);
                    const unsigned int s1_b = __shfl_sync(0xffffffffu, s0_b, base_hp + 4);
                    if (ok && hp == 0) {
                        constexpr int kXqPinWindow =
                            (kW4a4Gate || kNvfp4Proj) ? ((kMixedPinWindow >= 8192) ? 16384 : 8704) : kMixedPinWindow;
                        unsigned char* const xq_dst =
                            xq + static_cast<size_t>(t) * (kHidden / 2) + (h0 >> 1);
                        const uint4 q16 = make_uint4(q0, q1, q2, q3);
                        if (t + kXqPinWindow >= (int)num_tokens) {
                            *reinterpret_cast<uint4*>(xq_dst) = q16;
                        } else {
                            store_row16_stream(reinterpret_cast<__nv_bfloat16*>(xq_dst), q16, pol_ef);
                        }
                        const unsigned short sf_pair =
                            static_cast<unsigned short>((s0_b & 0xffu) | ((s1_b & 0xffu) << 8));
                        if constexpr (kNvfp4Proj) {
                            constexpr unsigned int kScaleKTiles = (kHidden / 16) / 4;  // 40
                            const size_t sc_off = scale_offset_128x4(
                                static_cast<unsigned int>(t),
                                static_cast<unsigned int>(h0 >> 4),
                                kScaleKTiles);
                            *reinterpret_cast<unsigned short*>(xs + sc_off) = sf_pair;
                        } else {
                            *reinterpret_cast<unsigned short*>(
                                xs + static_cast<size_t>(t) * (kHidden / 16) + (h0 >> 4)) = sf_pair;
                        }
                    }
                } else {
                    // Only the 2 warps in pair (4*wm + 2*ng, 4*wm + 2*ng + 1) share a 16-elem
                    // NVFP4 group -> 64-thread named barrier instead of 512-thread __syncthreads(),
                    // and BOTH warps stay 100% active (sub_w=0: NVFP4, sub_w=1: a8_out or mixed).
                    const unsigned int pair_bar = 1u + static_cast<unsigned int>(warp >> 1);
                    asm volatile("bar.sync %0, 64;\n" :: "r"(pair_bar) : "memory");
                    const int ng = wh >> 1;
                    const int sub_w = wh & 1;
                    const int r_in_wm = lane >> 1;
                    const int sub_piece = lane & 1;
                    const int row = wm * 16 + r_in_wm;
                    const int piece = 2 * ng + sub_piece;
                    const int t = t0 + row;
                    const bool ok = full_tile || (t < (int)num_tokens);
                    const unsigned int o_addr = sbase + kOffO2 + hc_bm64_upmix::swz_o2(row, piece);
                    if (sub_w == 0) {
                        uint4 v;
                        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                     : "r"(o_addr));
                        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                        float fv[8];
                        float local_max = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f2 = __bfloat1622float2(p2[j]);
                            fv[2 * j] = f2.x;
                            fv[2 * j + 1] = f2.y;
                            local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                        }
                        const float group_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                        const float fp8_f =
                            (group_max > 0.0f) ? fminf(group_max * inv_nf4_s2_over_6, 448.0f) : 0.0f;
                        const __nv_fp8_e4m3 enc_s = __nv_fp8_e4m3(fp8_f);
                        const float eff_s = static_cast<float>(enc_s) * nf4_scale2;
                        const float inv_eff = (eff_s > 0.0f) ? w4a4_rcp_approx_ftz(eff_s) : 0.0f;
                        const unsigned int packed4 = w4a4_cvt_f32x8_to_e2m1x8(fv, inv_eff);
                        if (ok) {
                            constexpr int kXqPinWindow =
                                (kW4a4Gate || kNvfp4Proj) ? ((kMixedPinWindow >= 8192) ? 16384 : 8704) : kMixedPinWindow;
                            unsigned char* const xq_dst =
                                xq + static_cast<size_t>(t) * (kHidden / 2) + (h0 >> 1) + piece * 4;
                            if (t + kXqPinWindow >= (int)num_tokens) {
                                *reinterpret_cast<unsigned int*>(xq_dst) = packed4;
                            } else {
                                w4a4_st4_hint(xq_dst, packed4, pol_ef);
                            }
                            if (sub_piece == 0) {
                                if constexpr (kNvfp4Proj) {
                                    constexpr unsigned int kScaleKTiles = (kHidden / 16) / 4;  // 40
                                    const size_t sc_off = scale_offset_128x4(
                                        static_cast<unsigned int>(t),
                                        static_cast<unsigned int>((h0 >> 4) + ng),
                                        kScaleKTiles);
                                    xs[sc_off] = enc_s.__x;
                                } else {
                                    xs[static_cast<size_t>(t) * (kHidden / 16) + (h0 >> 4) + ng] = enc_s.__x;
                                }
                            }
                        }
                    } else {
                        if constexpr (kW4a4Gate) {
                            if (a8_out != nullptr && ok) {
                                uint4 v;
                                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                             : "r"(o_addr));
                                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                                float fv[8];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float2 f2 = __bfloat1622float2(p2[j]);
                                    fv[2 * j] = f2.x;
                                    fv[2 * j + 1] = f2.y;
                                }
                                const unsigned int wa0 = hc_bm32_mxfp8::pack_e4m3x4_f32(
                                    fv[0] * inv_a8, fv[1] * inv_a8, fv[2] * inv_a8, fv[3] * inv_a8);
                                const unsigned int wa1 = hc_bm32_mxfp8::pack_e4m3x4_f32(
                                    fv[4] * inv_a8, fv[5] * inv_a8, fv[6] * inv_a8, fv[7] * inv_a8);
                                uint2* const a8_dst = reinterpret_cast<uint2*>(
                                    a8_out + static_cast<size_t>(t) * kHidden + h0 + piece * 8);
                                hc_bm64_upmix::store_row8_hint(a8_dst, make_uint2(wa0, wa1), pol_ef);
                            }
                        } else {
                            if (mixed != nullptr && ok) {
                                uint4 v;
                                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                             : "r"(o_addr));
                                __nv_bfloat16* dst = mixed + (size_t)t * kHidden + h0 + piece * 8;
                                if (t + kMixedPinWindow >= (int)num_tokens) {
                                    *reinterpret_cast<uint4*>(dst) = v;
                                } else {
                                    store_row16_stream(dst, v, pol_ef);
                                }
                            }
                        }
                    }
                }
            } else if constexpr (kMxfp8Gate) {
                __syncthreads();
                if (tid < 256) {
                    const int row = tid >> 2;
                    const int piece = tid & 3;
                    const int t = t0 + row;
                    const bool ok = full_tile || (t < (int)num_tokens);
                    const unsigned int o_addr = sbase + kOffO2 + hc_bm64_upmix::swz_o2(row, piece);
                    uint4 v;
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                 : "r"(o_addr));
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                    float fv[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(p2[j]);
                        fv[2 * j] = f2.x;
                        fv[2 * j + 1] = f2.y;
                    }
                    uint2 q_out;
                    unsigned char s_out;
                    hc_bm64_upmix::mxfp8_quant_quad(fv, q_out, s_out);
                    if (ok) {
                        __nv_bfloat16* dst = mixed + (size_t)t * kHidden + h0 + piece * 8;
                        if (t + kMixedPinWindow >= (int)num_tokens) {
                            *reinterpret_cast<uint4*>(dst) = v;
                        } else {
                            store_row16_stream(dst, v, pol_ef);
                        }
                        uint2* qptr = reinterpret_cast<uint2*>(xq + (size_t)t * kHidden + h0 + piece * 8);
                        hc_bm64_upmix::store_row8_hint(qptr, q_out, pol_ef);
                        if (piece == 0) {
                            xs[(size_t)t * (kHidden / kBH2) + ht] = s_out;
                        }
                    }
                }
            } else {
                __syncthreads();
                const int row = tid >> 3;
                const int hp = tid & 7;
                const int piece = hp >> 1;
                const int sub = hp & 1;
                const int t = t0 + row;
                if (full_tile || (t < (int)num_tokens)) {
                    const unsigned int o_addr =
                        sbase + kOffO2 + hc_bm64_upmix::swz_o2(row, piece) + static_cast<unsigned int>(sub * 8);
                    uint2 v;
                    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                                 : "=r"(v.x), "=r"(v.y)
                                 : "r"(o_addr));
                    __nv_bfloat16* dst = mixed + (size_t)t * kHidden + h0 + hp * 4;
                    if (t + kMixedPinWindow >= (int)num_tokens) {
                        *reinterpret_cast<uint2*>(dst) = v;
                    } else {
                        hc_bm64_upmix::store_row8_hint(dst, v, pol_ef);
                    }
                }
            }
            if (has_next_ht) {
                asm volatile("cp.async.wait_group 0;\n\tbar.sync 0;\n" ::: "memory");
            }
        }
    }

    if constexpr (kAmax) {
        __syncthreads();
        const int warp = tid >> 5;
        const int lane = tid & 31;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
        }
        float* const s_max = reinterpret_cast<float*>(smem + kOffO2);
        if (lane == 0) s_max[warp] = amax;
        __syncthreads();
        if (tid == 0) {
            float blk = s_max[0];
#pragma unroll
            for (int w = 1; w < kThreads / 32; ++w) blk = fmaxf(blk, s_max[w]);
            const unsigned int bits = __float_as_uint(blk);
            if (blk > 0.0f && bits > *reinterpret_cast<volatile unsigned int*>(amax_bits)) {
                atomicMax(amax_bits, bits);
            }
        }
    }

    if constexpr (kW4a4Gate) {
        if (tid < kRowsPerRank) {
            const int t = t0 + s * kRowsPerRank + tid;
            if (t < (int)num_tokens && w4_xscale2 != nullptr) {
                w4_xscale2[t] = nf4_scale2;
            }
        }
        if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0 && a8_scale_out != nullptr) {
            a8_scale_out[0] = a8_scale;
        }
    }

    if constexpr (kNvfp4Proj) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0 && w4_xscale2 != nullptr) {
            w4_xscale2[0] = nf4_scale2;
        }
        if (t0 + kBM >= (int)num_tokens) {
            constexpr unsigned int kScaleGroups = kHidden / 16;      // 160
            constexpr unsigned int kScaleKTiles = kScaleGroups / 4;  // 40
            const unsigned int pad_rows = (num_tokens + 127u) & ~127u;
            if (tid < static_cast<int>(kScaleGroups)) {
                for (unsigned int pr = num_tokens + static_cast<unsigned int>(s); pr < pad_rows;
                     pr += kStreams) {
                    xs[scale_offset_128x4(pr, static_cast<unsigned int>(tid), kScaleKTiles)] = 0u;
                }
            }
        }
    }

    if constexpr (kMxfp8Gate || kW4a4Gate) {
        if (ss_out != nullptr) {
            if (shared_gate == nullptr) {
                if (tid < kRowsPerRank) {
                    const int t = t0 + s * kRowsPerRank + tid;
                    if (t < (int)num_tokens) ss_out[t] = 1.0f;
                }
            } else {
                float* const s_warp_dot = reinterpret_cast<float*>(smem + kOffH2);
                __syncthreads();
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int wm = warp >> 2;
                const int wh = warp & 3;
                const int group_id = lane >> 2;
                float d0 = dot_acc[0];
                float d1 = dot_acc[1];
                d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
                if ((lane & 3) == 0) {
                    const int r0 = wm * 16 + group_id;
                    s_warp_dot[wh * kBM + r0] = d0;
                    s_warp_dot[wh * kBM + r0 + 8] = d1;
                }
                cluster.sync();
                if (tid < kRowsPerRank) {
                    const int row = s * kRowsPerRank + tid;
                    const int t = t0 + row;
                    if (t < (int)num_tokens) {
                        const float* const wd0 =
                            reinterpret_cast<const float*>(cluster.map_shared_rank(s_warp_dot, 0));
                        const float* const wd1 =
                            reinterpret_cast<const float*>(cluster.map_shared_rank(s_warp_dot, 1));
                        const float* const wd2 =
                            reinterpret_cast<const float*>(cluster.map_shared_rank(s_warp_dot, 2));
                        const float* const wd3 =
                            reinterpret_cast<const float*>(cluster.map_shared_rank(s_warp_dot, 3));
                        float total = 0.0f;
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const int off = w * kBM + row;
                            total += wd0[off];
                            total += wd1[off];
                            total += wd2[off];
                            total += wd3[off];
                        }
                        ss_out[t] = hc_fast_sigmoid_tanh(total * 0.5f);
                    }
                }
                cluster.sync();
            }
        }
    }
}

template <bool kAmax, bool kFp4, typename Shape = HcActiveShape, bool kNvfp4Proj = false, bool kSharedMxfp8 = false>
__device__ __forceinline__ void combine_inject_upmix_bm64_mxfp8_body(
    unsigned char* smem,
    __nv_bfloat16* __restrict__ hyper,
    __nv_bfloat16* residual,
    __nv_bfloat16* moe_rows,
    const uint8_t* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    const unsigned char* __restrict__ folded_mxfp8,
    const uint8_t* __restrict__ up_packed,
    const uint8_t* __restrict__ up_scales,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ mixed,
    unsigned int num_tokens,
    float scale2_down,
    float scale2_inject,
    float alpha_up,
    float eps,
    unsigned int* __restrict__ amax_bits,
    unsigned char* __restrict__ a_packed = nullptr,
    unsigned char* __restrict__ a_scale_128x4 = nullptr,
    float* __restrict__ a_scale2_out = nullptr) {
    const MoeRows m{expert_output, slot_scales, token_to_perm, topk_weights, shared_out, nullptr, nullptr, moe_rows};
    const int row0_tile = hc_bm64_upmix::cta_row0_bm64();
    if constexpr (kFp4) {
        moe_form_rows_mxfp4<true, true, kSharedMxfp8>(m, gate_scalars, row0_tile, num_tokens);
    } else {
        moe_form_rows_mx16<true, true>(m, gate_scalars, row0_tile, num_tokens);
    }

    cooperative_groups::this_cluster().sync();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1030 || __CUDA_ARCH__ == 1000)
    constexpr unsigned int kSharedDirtyMaxTokens = 8192u;
#else
    constexpr unsigned int kSharedDirtyMaxTokens = 1536u;
#endif
    if (num_tokens <= kSharedDirtyMaxTokens && shared_out != nullptr && shared_out != mixed &&
        ((reinterpret_cast<uintptr_t>(shared_out) & 127u) == 0u)) {
        constexpr int kRowsShRank = kMoeRows / kStreams;
        const int row0_sh = row0_tile + static_cast<int>(blockIdx.x) * kRowsShRank;
        const int valid_sh = min(kRowsShRank, max(0, (int)num_tokens - row0_sh));
        if constexpr (kSharedMxfp8) {
            const unsigned char* base_sh =
                reinterpret_cast<const unsigned char*>(shared_out) + (size_t)row0_sh * kHidden;
            const int sh_lines = valid_sh * (kHidden / 128);
            for (int line = threadIdx.x; line < sh_lines; line += kThreads) {
                const unsigned char* p = base_sh + (size_t)line * 128;
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
            }
        } else {
            const unsigned char* base_sh =
                reinterpret_cast<const unsigned char*>(shared_out + (size_t)row0_sh * kHidden);
            const int sh_lines = valid_sh * (kHidden * (int)sizeof(__nv_bfloat16) / 128);
            for (int line = threadIdx.x; line < sh_lines; line += kThreads) {
                const unsigned char* p = base_sh + (size_t)line * 128;
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
            }
        }
    }

    inject_upmix_bm64_mxfp8_body<kAmax, false, false, Shape, true, kNvfp4Proj>(
        smem, hyper, moe_rows, residual, folded_mxfp8, up_packed, up_scales, norm_w, mixed,
        num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        amax_bits, a_packed, a_scale_128x4, nullptr, nullptr, a_scale2_out);
}

}  // namespace hc_bm64_mxfp8

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_inject_upmix_bm64_mxfp8(QWEN4_HC_BM64_UPMIX_W4_PARAMS) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || core == nullptr) __trap();
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::inject_upmix_bm64_mxfp8_body<false, false>(
        smem, hyper, core, residual, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr, nullptr, nullptr, nullptr, nullptr);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_inject_upmix_bm64_mxfp8_amax(
    QWEN4_HC_BM64_UPMIX_W4_PARAMS,
    unsigned int* __restrict__ amax_bits) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || core == nullptr) __trap();
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::inject_upmix_bm64_mxfp8_body<true, false>(
        smem, hyper, core, residual, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        amax_bits, nullptr, nullptr, nullptr, nullptr);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_inject_upmix_bm64_mxfp8_mxfp8_gate(
    QWEN4_HC_BM64_UPMIX_W4_PARAMS,
    unsigned char* __restrict__ xq,
    unsigned char* __restrict__ xs,
    const __nv_bfloat16* __restrict__ shared_gate,
    float* __restrict__ ss_out) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || core == nullptr) __trap();
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::inject_upmix_bm64_mxfp8_body<false, true>(
        smem, hyper, core, residual, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr, xq, xs, shared_gate, ss_out);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_inject_upmix_bm64_mxfp8_mxfp8_gate_amax(
    QWEN4_HC_BM64_UPMIX_W4_PARAMS,
    unsigned int* __restrict__ amax_bits,
    unsigned char* __restrict__ xq,
    unsigned char* __restrict__ xs,
    const __nv_bfloat16* __restrict__ shared_gate,
    float* __restrict__ ss_out) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || core == nullptr) __trap();
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::inject_upmix_bm64_mxfp8_body<true, true>(
        smem, hyper, core, residual, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        amax_bits, xq, xs, shared_gate, ss_out);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_inject_upmix_bm64_mxfp8_w4a4_gate(
    QWEN4_HC_BM64_UPMIX_W4_PARAMS,
    unsigned char* __restrict__ w4_xq,
    unsigned char* __restrict__ w4_xs,
    float* __restrict__ w4_xscale2,
    unsigned char* __restrict__ a8_out,
    float* __restrict__ a8_scale_out,
    const __nv_bfloat16* __restrict__ shared_gate,
    float* __restrict__ ss_out) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || core == nullptr) __trap();
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::inject_upmix_bm64_mxfp8_body<false, false, true>(
        smem, hyper, core, residual, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr, w4_xq, w4_xs, shared_gate, ss_out, w4_xscale2, a8_out, a8_scale_out);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_upmix_bm64_mxfp8_mx_gatepre(QWEN4_HC_BM64_COMBINE_UPMIX_W4_PARAMS) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk ||
        moe_rows == nullptr || expert_output == nullptr || slot_scales == nullptr ||
        ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u) ||
        token_to_perm == nullptr || topk_weights == nullptr || shared_out == nullptr ||
        gate_scalars == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::combine_inject_upmix_bm64_mxfp8_body<false, false>(
        smem, hyper, residual, moe_rows, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_upmix_bm64_mxfp8_mx_gatepre_amax(
    QWEN4_HC_BM64_COMBINE_UPMIX_W4_PARAMS,
    unsigned int* __restrict__ amax_bits) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk ||
        moe_rows == nullptr || expert_output == nullptr || slot_scales == nullptr ||
        ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u) ||
        token_to_perm == nullptr || topk_weights == nullptr || shared_out == nullptr ||
        gate_scalars == nullptr || amax_bits == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::combine_inject_upmix_bm64_mxfp8_body<true, false>(
        smem, hyper, residual, moe_rows, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        amax_bits);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_upmix_bm64_mxfp8_fp4_gatepre(QWEN4_HC_BM64_COMBINE_UPMIX_W4_PARAMS) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk ||
        moe_rows == nullptr || expert_output == nullptr || slot_scales == nullptr ||
        ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u) ||
        token_to_perm == nullptr || topk_weights == nullptr || shared_out == nullptr ||
        gate_scalars == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::combine_inject_upmix_bm64_mxfp8_body<false, true>(
        smem, hyper, residual, moe_rows, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_upmix_bm64_mxfp8_fp4_gatepre_amax(
    QWEN4_HC_BM64_COMBINE_UPMIX_W4_PARAMS,
    unsigned int* __restrict__ amax_bits) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk ||
        moe_rows == nullptr || expert_output == nullptr || slot_scales == nullptr ||
        ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u) ||
        token_to_perm == nullptr || topk_weights == nullptr || shared_out == nullptr ||
        gate_scalars == nullptr || amax_bits == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::combine_inject_upmix_bm64_mxfp8_body<true, true>(
        smem, hyper, residual, moe_rows, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        amax_bits);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_inject_upmix_bm64_mxfp8_nvfp4(
    QWEN4_HC_BM64_UPMIX_W4_PARAMS,
    unsigned char* __restrict__ a_packed,
    unsigned char* __restrict__ a_scale_128x4,
    float* __restrict__ a_scale2_out) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || core == nullptr ||
        a_packed == nullptr || a_scale_128x4 == nullptr || a_scale2_out == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::inject_upmix_bm64_mxfp8_body<false, false, false, HcActiveShape, false, true>(
        smem, hyper, core, residual, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr, a_packed, a_scale_128x4, nullptr, nullptr, a_scale2_out);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_nopending_upmix_bm64_mxfp8_nvfp4(
    QWEN4_HC_BM64_UPMIX_W4_PARAMS,
    unsigned char* __restrict__ a_packed,
    unsigned char* __restrict__ a_scale_128x4,
    float* __restrict__ a_scale2_out) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal ||
        a_packed == nullptr || a_scale_128x4 == nullptr || a_scale2_out == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::inject_upmix_bm64_mxfp8_body<false, false, false, HcActiveShape, false, true, false>(
        smem, hyper, nullptr, residual, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr, a_packed, a_scale_128x4, nullptr, nullptr, a_scale2_out);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_upmix_bm64_mxfp8_fp4_gatepre_nvfp4(
    QWEN4_HC_BM64_COMBINE_UPMIX_W4_PARAMS,
    unsigned char* __restrict__ a_packed,
    unsigned char* __restrict__ a_scale_128x4,
    float* __restrict__ a_scale2_out) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk ||
        moe_rows == nullptr || expert_output == nullptr || slot_scales == nullptr ||
        ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u) ||
        token_to_perm == nullptr || topk_weights == nullptr || shared_out == nullptr ||
        gate_scalars == nullptr || a_packed == nullptr || a_scale_128x4 == nullptr ||
        a_scale2_out == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::combine_inject_upmix_bm64_mxfp8_body<false, true, HcActiveShape, true, false>(
        smem, hyper, residual, moe_rows, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr, a_packed, a_scale_128x4, a_scale2_out);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_upmix_bm64_mxfp8_fp4_shfp8_gatepre(QWEN4_HC_BM64_COMBINE_UPMIX_W4_PARAMS) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk ||
        moe_rows == nullptr || expert_output == nullptr || slot_scales == nullptr ||
        ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u) ||
        token_to_perm == nullptr || topk_weights == nullptr || shared_out == nullptr ||
        gate_scalars == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::combine_inject_upmix_bm64_mxfp8_body<false, true, HcActiveShape, false, true>(
        smem, hyper, residual, moe_rows, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_upmix_bm64_mxfp8_fp4_shfp8_gatepre_amax(
    QWEN4_HC_BM64_COMBINE_UPMIX_W4_PARAMS,
    unsigned int* __restrict__ amax_bits) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk ||
        moe_rows == nullptr || expert_output == nullptr || slot_scales == nullptr ||
        ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u) ||
        token_to_perm == nullptr || topk_weights == nullptr || shared_out == nullptr ||
        gate_scalars == nullptr || amax_bits == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::combine_inject_upmix_bm64_mxfp8_body<true, true, HcActiveShape, false, true>(
        smem, hyper, residual, moe_rows, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        amax_bits);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_upmix_bm64_mxfp8_fp4_shfp8_gatepre_nvfp4(
    QWEN4_HC_BM64_COMBINE_UPMIX_W4_PARAMS,
    unsigned char* __restrict__ a_packed,
    unsigned char* __restrict__ a_scale_128x4,
    float* __restrict__ a_scale2_out) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk ||
        moe_rows == nullptr || expert_output == nullptr || slot_scales == nullptr ||
        ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u) ||
        token_to_perm == nullptr || topk_weights == nullptr || shared_out == nullptr ||
        gate_scalars == nullptr || a_packed == nullptr || a_scale_128x4 == nullptr ||
        a_scale2_out == nullptr) {
        __trap();
    }
    hc_bm64_upmix::check_bm64_smem();
    extern __shared__ __align__(16) unsigned char smem[];
    hc_bm64_mxfp8::combine_inject_upmix_bm64_mxfp8_body<false, true, HcActiveShape, true, true>(
        smem, hyper, residual, moe_rows, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, reinterpret_cast<const unsigned char*>(folded),
        up_packed, up_scales, norm_w, mixed, num_tokens, scale2_down, scale2_inject, alpha_up, eps,
        nullptr, a_packed, a_scale_128x4, a_scale2_out);
}
