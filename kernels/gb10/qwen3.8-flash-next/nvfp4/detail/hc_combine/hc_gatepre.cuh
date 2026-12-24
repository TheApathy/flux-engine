// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Precomputed-gate MoE row formation and L2-discard cluster combine GEMM variants.

namespace {

template <bool kFullUnroll = false, bool kDiscardSlots = false>
__device__ __forceinline__ void moe_form_rows_mx16(const MoeRows& m, const float* gate_scalars, int row0,
                                                   unsigned int num_tokens) {
    const int r = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int t = row0 + r;
    if (r >= kMoeRows || t >= (int)num_tokens) return;
    const uint64_t pol = policy_evict_first();
    const uint64_t keep_pol = policy_evict_last();
    const float gate = gate_scalars[t];
    const __nv_bfloat16* sh_row = m.shared_out + (size_t)t * kHidden;
    __nv_bfloat16* out_row = m.out + (size_t)t * kHidden;
    const int my_perm = (lane < kTopk) ? m.token_to_perm[(size_t)t * kTopk + lane] : 0;
    const float my_w = (lane < kTopk) ? m.topk_weights[(size_t)t * kTopk + lane] : 0.0f;
    uint32_t s_word[kTopk];
#pragma unroll
    for (int k = 0; k < kTopk; ++k) {
        const size_t sk = (size_t)(uint32_t)__shfl_sync(0xffffffffu, my_perm, k);
        s_word[k] = (lane < (kMxScalesPerRow / 4))
                        ? reinterpret_cast<const uint32_t*>(m.slot_scales + sk * kMxScalesPerRow)[lane]
                        : 0u;
    }
    const int byte_shift = ((lane >> 1) & 3) * 8;
    constexpr int kHiddenPasses = kHidden / 512;
    constexpr int kHalfTopk = kTopk / 2;
#pragma unroll 1
    for (int u = 0; u < kHiddenPasses; ++u) {
        const int h0 = (u * 32 + lane) * 16;
        const int word_lane = u * 4 + (lane >> 3);
        Vec8 sh0, sh1, out0, out1;
        sh0.raw = load_row16_stream<false>(sh_row + h0, pol);
        sh1.raw = load_row16_stream<false>(sh_row + h0 + 8, pol);
        float acc0[8], acc1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
        if constexpr (kFullUnroll) {
            uint4 raw[kTopk];
#pragma unroll
            for (int k = 0; k < kTopk; ++k) {
                const size_t sk = (size_t)(uint32_t)__shfl_sync(0xffffffffu, my_perm, k);
                raw[k] = load_row16_stream<false>(
                    reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(m.slots) + sk * kHidden + h0),
                    pol);
            }
#pragma unroll
            for (int k = 0; k < kTopk; ++k) {
                const uint32_t ek = (__shfl_sync(0xffffffffu, s_word[k], word_lane) >> byte_shift) & 0xffu;
                const float wk = __shfl_sync(0xffffffffu, my_w, k);
                const float ws = wk * __uint_as_float(ek << 23);
                decode_slot8_acc_ws<true>(make_uint4(raw[k].x, raw[k].y, 0, 0), ws, acc0);
                decode_slot8_acc_ws<true>(make_uint4(raw[k].z, raw[k].w, 0, 0), ws, acc1);
            }
        } else {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint4 raw[kHalfTopk];
#pragma unroll
                for (int j = 0; j < kHalfTopk; ++j) {
                    const int k = half * kHalfTopk + j;
                    const size_t sk = (size_t)(uint32_t)__shfl_sync(0xffffffffu, my_perm, k);
                    raw[j] = load_row16_stream<false>(
                        reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(m.slots) + sk * kHidden + h0),
                        pol);
                }
#pragma unroll
                for (int j = 0; j < kHalfTopk; ++j) {
                    const int k = half * kHalfTopk + j;
                    const uint32_t ek = (__shfl_sync(0xffffffffu, s_word[k], word_lane) >> byte_shift) & 0xffu;
                    const float wk = __shfl_sync(0xffffffffu, my_w, k);
                    const float ws = wk * __uint_as_float(ek << 23);
                    decode_slot8_acc_ws<true>(make_uint4(raw[j].x, raw[j].y, 0, 0), ws, acc0);
                    decode_slot8_acc_ws<true>(make_uint4(raw[j].z, raw[j].w, 0, 0), ws, acc1);
                }
            }
        }
        const __nv_bfloat162* sh0_p = reinterpret_cast<const __nv_bfloat162*>(&sh0);
        const __nv_bfloat162* sh1_p = reinterpret_cast<const __nv_bfloat162*>(&sh1);
        __nv_bfloat162* out0_p = reinterpret_cast<__nv_bfloat162*>(&out0);
        __nv_bfloat162* out1_p = reinterpret_cast<__nv_bfloat162*>(&out1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 s0 = __bfloat1622float2(sh0_p[j]);
            const float2 s1 = __bfloat1622float2(sh1_p[j]);
            const float2 o0 = __bfloat1622float2(__floats2bfloat162_rn(acc0[2 * j], acc0[2 * j + 1]));
            const float2 o1 = __bfloat1622float2(__floats2bfloat162_rn(acc1[2 * j], acc1[2 * j + 1]));
            out0_p[j] = __floats2bfloat162_rn(o0.x + gate * s0.x, o0.y + gate * s0.y);
            out1_p[j] = __floats2bfloat162_rn(o1.x + gate * s1.x, o1.y + gate * s1.y);
        }
        store_row16_stream(out_row + h0, out0.raw, keep_pol);
        store_row16_stream(out_row + h0 + 8, out1.raw, keep_pol);
    }
    if constexpr (kDiscardSlots) {
        if ((reinterpret_cast<uintptr_t>(m.slots) & 127u) == 0u) {
            __syncwarp();
            int dlane;
            asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(dlane));
#pragma unroll
            for (int k = 0; k < kTopk; ++k) {
                const size_t sk = (size_t)(uint32_t)__shfl_sync(0xffffffffu, my_perm, k);
                if (dlane < (kHidden / 128)) {
                    const unsigned char* p =
                        static_cast<const unsigned char*>(m.slots) + sk * kHidden + (size_t)dlane * 128;
                    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
                }
            }
        }
    }
}

__device__ __forceinline__ uint2 load_row8_stream(const void* ptr, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.cs.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
    return v;
}

__device__ __forceinline__ void decode_slot8_mxfp4_acc_ws(uint32_t p4, float ws, float (&acc)[8]) {
#if Q4_HC_HAS_E2M1_CVT
    uint32_t h[4];
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(p4));
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[b]));
        acc[2 * b] = __fmaf_rn(f.x, ws, acc[2 * b]);
        acc[2 * b + 1] = __fmaf_rn(f.y, ws, acc[2 * b + 1]);
    }
#else
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t nib = (p4 >> (4 * i)) & 0xfu;
        const float mag = kLut[nib & 7u];
        const float v = (nib & 8u) ? -mag : mag;
        acc[i] = __fmaf_rn(v, ws, acc[i]);
    }
#endif
}

template <bool kFullUnroll = false, bool kDiscardSlots = false, bool kSharedMxfp8 = false>
__device__ __forceinline__ void moe_form_rows_mxfp4(const MoeRows& m, const float* gate_scalars, int row0,
                                                    unsigned int num_tokens) {
    const int r = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int t = row0 + r;
    if (r >= kMoeRows || t >= (int)num_tokens) return;
    auto ld_cs_u32 = [](const void* ptr) -> uint32_t {
        uint32_t v;
        asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
        return v;
    };
    const uint64_t pol = policy_evict_first();
    const uint64_t keep_pol = policy_evict_last();
    const float gate = __uint_as_float(ld_cs_u32(&gate_scalars[t]));
    const __nv_bfloat16* sh_row = m.shared_out + (size_t)t * kHidden;
    const uint8_t* sh_q_row = reinterpret_cast<const uint8_t*>(m.shared_out) + (size_t)t * kHidden;
    const uint32_t sh_s_word =
        (kSharedMxfp8 && lane < (kMxScalesPerRow / 4))
            ? ld_cs_u32(
                  &reinterpret_cast<const uint32_t*>(
                      reinterpret_cast<const uint8_t*>(m.shared_out) + (size_t)num_tokens * kHidden +
                      (size_t)t * kMxScalesPerRow)[lane])
            : 0u;
    __nv_bfloat16* out_row = m.out + (size_t)t * kHidden;
    const int my_perm =
        (lane < kTopk) ? static_cast<int>(ld_cs_u32(&m.token_to_perm[(size_t)t * kTopk + lane])) : 0;
    const float my_w =
        (lane < kTopk) ? __uint_as_float(ld_cs_u32(&m.topk_weights[(size_t)t * kTopk + lane])) : 0.0f;
    uint32_t s_word[kTopk];
#pragma unroll
    for (int k = 0; k < kTopk; ++k) {
        const size_t sk = (size_t)(uint32_t)__shfl_sync(0xffffffffu, my_perm, k);
        s_word[k] = (lane < (kMxScalesPerRow / 4))
                        ? ld_cs_u32(&reinterpret_cast<const uint32_t*>(m.slot_scales + sk * kMxScalesPerRow)[lane])
                        : 0u;
    }
    const int byte_shift = ((lane >> 1) & 3) * 8;
    constexpr int kHiddenPasses = kHidden / 512;
    constexpr int kHalfTopk = kTopk / 2;
#pragma unroll 1
    for (int u = 0; u < kHiddenPasses; ++u) {
        const int h0 = (u * 32 + lane) * 16;
        const int word_lane = u * 4 + (lane >> 3);
        Vec8 sh0, sh1, out0, out1;
        uint4 q_sh;
        if constexpr (kSharedMxfp8) {
            q_sh = load_row16_stream<false>(reinterpret_cast<const __nv_bfloat16*>(sh_q_row + h0), pol);
        } else {
            sh0.raw = load_row16_stream<false>(sh_row + h0, pol);
            sh1.raw = load_row16_stream<false>(sh_row + h0 + 8, pol);
        }
        float acc0[8], acc1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
        if constexpr (kFullUnroll) {
            uint2 raw[kTopk];
#pragma unroll
            for (int k = 0; k < kTopk; ++k) {
                const size_t sk = (size_t)(uint32_t)__shfl_sync(0xffffffffu, my_perm, k);
                raw[k] = load_row8_stream(
                    static_cast<const uint8_t*>(m.slots) + sk * (kHidden / 2) + (h0 >> 1), pol);
            }
#pragma unroll
            for (int k = 0; k < kTopk; ++k) {
                const uint32_t ek = (__shfl_sync(0xffffffffu, s_word[k], word_lane) >> byte_shift) & 0xffu;
                const float wk = __shfl_sync(0xffffffffu, my_w, k);
                const float ws = wk * __uint_as_float(ek << 23);
                decode_slot8_mxfp4_acc_ws(raw[k].x, ws, acc0);
                decode_slot8_mxfp4_acc_ws(raw[k].y, ws, acc1);
            }
        } else {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint2 raw[kHalfTopk];
#pragma unroll
                for (int j = 0; j < kHalfTopk; ++j) {
                    const int k = half * kHalfTopk + j;
                    const size_t sk = (size_t)(uint32_t)__shfl_sync(0xffffffffu, my_perm, k);
                    raw[j] = load_row8_stream(
                        static_cast<const uint8_t*>(m.slots) + sk * (kHidden / 2) + (h0 >> 1), pol);
                }
#pragma unroll
                for (int j = 0; j < kHalfTopk; ++j) {
                    const int k = half * kHalfTopk + j;
                    const uint32_t ek = (__shfl_sync(0xffffffffu, s_word[k], word_lane) >> byte_shift) & 0xffu;
                    const float wk = __shfl_sync(0xffffffffu, my_w, k);
                    const float ws = wk * __uint_as_float(ek << 23);
                    decode_slot8_mxfp4_acc_ws(raw[j].x, ws, acc0);
                    decode_slot8_mxfp4_acc_ws(raw[j].y, ws, acc1);
                }
            }
        }
        __nv_bfloat162* out0_p = reinterpret_cast<__nv_bfloat162*>(&out0);
        __nv_bfloat162* out1_p = reinterpret_cast<__nv_bfloat162*>(&out1);
        if constexpr (kSharedMxfp8) {
            const uint32_t sh_e = (__shfl_sync(0xffffffffu, sh_s_word, word_lane) >> byte_shift) & 0xffu;
            const float sh_ws = gate * __uint_as_float(sh_e << 23);
            const uint32_t sh_w[4] = {q_sh.x, q_sh.y, q_sh.z, q_sh.w};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const __half2_raw lo0 =
                    __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sh_w[w] & 0xffffu), __NV_E4M3);
                const __half2_raw hi0 =
                    __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sh_w[w] >> 16), __NV_E4M3);
                const __half2_raw lo1 =
                    __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sh_w[w + 2] & 0xffffu), __NV_E4M3);
                const __half2_raw hi1 =
                    __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sh_w[w + 2] >> 16), __NV_E4M3);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&lo0));
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&hi0));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&lo1));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&hi1));
                const float2 o0a = __bfloat1622float2(__floats2bfloat162_rn(acc0[4 * w + 0], acc0[4 * w + 1]));
                const float2 o0b = __bfloat1622float2(__floats2bfloat162_rn(acc0[4 * w + 2], acc0[4 * w + 3]));
                const float2 o1a = __bfloat1622float2(__floats2bfloat162_rn(acc1[4 * w + 0], acc1[4 * w + 1]));
                const float2 o1b = __bfloat1622float2(__floats2bfloat162_rn(acc1[4 * w + 2], acc1[4 * w + 3]));
                out0_p[2 * w + 0] = __floats2bfloat162_rn(o0a.x + sh_ws * a0.x, o0a.y + sh_ws * a0.y);
                out0_p[2 * w + 1] = __floats2bfloat162_rn(o0b.x + sh_ws * b0.x, o0b.y + sh_ws * b0.y);
                out1_p[2 * w + 0] = __floats2bfloat162_rn(o1a.x + sh_ws * a1.x, o1a.y + sh_ws * a1.y);
                out1_p[2 * w + 1] = __floats2bfloat162_rn(o1b.x + sh_ws * b1.x, o1b.y + sh_ws * b1.y);
            }
        } else {
            const __nv_bfloat162* sh0_p = reinterpret_cast<const __nv_bfloat162*>(&sh0);
            const __nv_bfloat162* sh1_p = reinterpret_cast<const __nv_bfloat162*>(&sh1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 s0 = __bfloat1622float2(sh0_p[j]);
                const float2 s1 = __bfloat1622float2(sh1_p[j]);
                const float2 o0 = __bfloat1622float2(__floats2bfloat162_rn(acc0[2 * j], acc0[2 * j + 1]));
                const float2 o1 = __bfloat1622float2(__floats2bfloat162_rn(acc1[2 * j], acc1[2 * j + 1]));
                out0_p[j] = __floats2bfloat162_rn(o0.x + gate * s0.x, o0.y + gate * s0.y);
                out1_p[j] = __floats2bfloat162_rn(o1.x + gate * s1.x, o1.y + gate * s1.y);
            }
        }
        store_row16_stream(out_row + h0, out0.raw, keep_pol);
        store_row16_stream(out_row + h0 + 8, out1.raw, keep_pol);
    }
    if constexpr (kDiscardSlots) {
        if ((reinterpret_cast<uintptr_t>(m.slots) & 127u) == 0u) {
            __syncwarp();
            int dlane;
            asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(dlane));
#pragma unroll
            for (int k = 0; k < kTopk; ++k) {
                const size_t sk = (size_t)(uint32_t)__shfl_sync(0xffffffffu, my_perm, k);
                if (dlane < ((kHidden / 2) / 128)) {
                    const unsigned char* p =
                        static_cast<const unsigned char*>(m.slots) + sk * (kHidden / 2) + (size_t)dlane * 128;
                    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
                }
            }
        }
    }
}

template <bool kMx>
__device__ __forceinline__ void moe_prologue_gatepre(const MoeRows& m, const float* gate_scalars,
                                                     const MoeScratch& sc, int row0,
                                                     unsigned int num_tokens) {
    if constexpr (kMx) {
        (void)sc;
        moe_form_rows_mx16<true, true>(m, gate_scalars, row0, num_tokens);
    } else {
        moe_routing(m, sc, row0, num_tokens);
        if (threadIdx.x >= kMoeRows * kTopk && threadIdx.x < kMoeRows * kTopk + kMoeRows) {
            const int r = (int)threadIdx.x - kMoeRows * kTopk;
            const int t = row0 + r;
            sc.gate[r] = (t < (int)num_tokens) ? gate_scalars[t] : 0.0f;
        }
        __syncthreads();  // routing and gates visible
        moe_form_rows<false, true>(m, sc, row0, num_tokens);
    }
}

template <bool kMx, typename Shape = HcActiveShape>
__device__ __forceinline__ void combine_moe_tile_gatepre(unsigned char* smem, const MoeRows& m,
                                                         const float* gate_scalars, __nv_bfloat16* hyper,
                                                         __nv_bfloat16* residual, const __nv_bfloat16* folded,
                                                         const Outputs& out, unsigned int num_tokens, float eps) {
    static_assert(Shape::kHidden == kHidden && Shape::kTopK == kTopk && Shape::kMhcProjN == kNTotal,
                  "combine_moe_tile_gatepre Shape matches HcBaseGeom");
    if (threadIdx.x >= kProducers) {
        preload_b_stage(smem, folded, blockIdx.x, 0, 0);
        preload_b_stage(smem, folded, blockIdx.x, 1, 1);
    }
    const MoeScratch sc{reinterpret_cast<int*>(smem + kOffPerm), reinterpret_cast<float*>(smem + kOffWts),
                        reinterpret_cast<float*>(smem + kOffGate), reinterpret_cast<float*>(smem)};
    moe_prologue_gatepre<kMx>(m, gate_scalars, sc, (int)(blockIdx.y * kBM + blockIdx.x * kMoeRows), num_tokens);
    float pre_scale = 0.0f;
    Vec8 pre_rh[4];
    if constexpr (kMx) {
        if (threadIdx.x < kProducers) {
            const int s = blockIdx.x;
            const int t0 = blockIdx.y * kBM;
            const int pr = threadIdx.x >> 2;
            const int pv = threadIdx.x & 3;
            const int ptoken = t0 + pr;
            const bool prow = ptoken < (int)num_tokens;
            const size_t row_idx = prow ? (size_t)ptoken : 0;
            const __nv_bfloat16* hrow = hyper + row_idx * kWidth + s * kHidden + pv * 8;
            pre_scale = prow ? __bfloat162float(residual[row_idx * kWidth + (kWidth - kStreams) + s]) : 0.0f;
            const uint64_t stream_pol = policy_evict_first();
            const uint4 zero = make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int stg = 0; stg < 4; ++stg) {
                pre_rh[stg].raw = prow ? load_row16_stream<true>(hrow + stg * kBK, stream_pol) : zero;
            }
        }
    }
    cooperative_groups::this_cluster().sync();
    const Operands op{hyper, m.out, residual, nullptr, nullptr};
    prepare_tile<true, true, true, kMx>(smem, op, folded, out, num_tokens, kHidden, eps, pre_scale, pre_rh);
    const int row0_discard = (int)(blockIdx.y * kBM + blockIdx.x * kMoeRows);
    const int valid_rows = min(kMoeRows, max(0, (int)num_tokens - row0_discard));
    unsigned char* base_discard = reinterpret_cast<unsigned char*>(m.out + (size_t)row0_discard * kHidden);
    const unsigned char* sh_discard = reinterpret_cast<const unsigned char*>(m.shared_out + (size_t)row0_discard * kHidden);
    const bool disc_out = ((reinterpret_cast<uintptr_t>(m.out) & 127u) == 0u);
    const bool disc_sh = (m.shared_out != nullptr) && ((reinterpret_cast<uintptr_t>(m.shared_out) & 127u) == 0u);
    const int total_lines = valid_rows * (kHidden * (int)sizeof(__nv_bfloat16) / 128);
    for (int line = threadIdx.x; line < total_lines; line += kThreads) {
        if (disc_out) {
            unsigned char* p = base_discard + (size_t)line * 128;
            asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
        }
        if (disc_sh) {
            const unsigned char* ps = sh_discard + (size_t)line * 128;
            asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(ps) : "memory");
        }
    }
}

template <bool kMx, typename Shape = HcActiveShape>
__device__ __forceinline__ void moe_rows_block_gatepre(__nv_bfloat16* moe_rows, const void* slots,
                                                       const uint8_t* slot_scales, const int* token_to_perm,
                                                       const float* topk_weights, const __nv_bfloat16* shared_out,
                                                       const float* gate_scalars, unsigned int num_tokens) {
    static_assert(Shape::kHidden == kHidden && Shape::kTopK == kTopk,
                  "moe_rows_block_gatepre Shape matches HcBaseGeom");
    const MoeRows m{slots, slot_scales, token_to_perm, topk_weights, shared_out, nullptr, nullptr, moe_rows};
    if constexpr (kMx) {
        moe_form_rows_mx16(m, gate_scalars, (int)(blockIdx.x * kMoeRows), num_tokens);
    } else {
        __shared__ int perm[kMoeRows * kTopk];
        __shared__ float wts[kMoeRows * kTopk];
        __shared__ float gate[kMoeRows];
        moe_prologue_gatepre<false>(m, gate_scalars, MoeScratch{perm, wts, gate, nullptr}, (int)(blockIdx.x * kMoeRows),
                                    num_tokens);
    }
}

}  // namespace

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_inject_gemm_ws_gatepre(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ core,
    __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ folded,
    float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ down,
    unsigned int num_tokens,
    unsigned int rank,
    unsigned int hidden_size,
    unsigned int hc,
    float scale2_down,
    float scale2_inject,
    float eps) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal) __trap();
    check_dyn_smem<kSmemBytes>();
    extern __shared__ __align__(16) unsigned char smem[];
    const Operands op{hyper, core, residual, nullptr, nullptr};
    const Outputs out{rstd, down, residual, rank, hc, scale2_down, scale2_inject};
    prepare_tile<false, true>(smem, op, folded, out, num_tokens, hidden_size, eps);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_inject_gemm_ws_l2h_gatepre(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ core,
    __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ folded,
    float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ down,
    unsigned int num_tokens,
    unsigned int rank,
    unsigned int hidden_size,
    unsigned int hc,
    float scale2_down,
    float scale2_inject,
    float eps) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal) __trap();
    check_dyn_smem<kSmemBytes>();
    extern __shared__ __align__(16) unsigned char smem[];
    const Operands op{hyper, core, residual, nullptr, nullptr};
    const Outputs out{rstd, down, residual, rank, hc, scale2_down, scale2_inject};
    prepare_tile<true, true>(smem, op, folded, out, num_tokens, hidden_size, eps);
    if (core != nullptr && ((reinterpret_cast<uintptr_t>(core) & 127u) == 0u)) {
        const int row0_discard = (int)(blockIdx.y * kBM + blockIdx.x * kMoeRows);
        const int valid_rows = min(kMoeRows, max(0, (int)num_tokens - row0_discard));
        const unsigned char* base_discard = reinterpret_cast<const unsigned char*>(core + (size_t)row0_discard * kHidden);
        const int total_lines = valid_rows * (kHidden * (int)sizeof(__nv_bfloat16) / 128);
        for (int line = threadIdx.x; line < total_lines; line += kThreads) {
            const unsigned char* p = base_discard + (size_t)line * 128;
            asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
        }
    }
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_moe_gemm_gatepre(
    __nv_bfloat16* __restrict__ hyper,
    __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ folded,
    float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ down,
    __nv_bfloat16* moe_rows,
    const __nv_bfloat16* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    unsigned int num_tokens,
    unsigned int rank,
    unsigned int hidden_size,
    unsigned int hc,
    unsigned int topk,
    float scale2_down,
    float scale2_inject,
    float eps) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk) __trap();
    check_dyn_smem<kSmemBytes>();
    extern __shared__ __align__(16) unsigned char smem[];
    const MoeRows m{expert_output, slot_scales, token_to_perm, topk_weights, shared_out, nullptr, nullptr, moe_rows};
    const Outputs out{rstd, down, residual, rank, hc, scale2_down, scale2_inject};
    combine_moe_tile_gatepre<false>(smem, m, gate_scalars, hyper, residual, folded, out, num_tokens, eps);
}

extern "C" __global__ void __cluster_dims__(kStreams, 1, 1) __launch_bounds__(kThreads, 1)
qwen4_hc_combine_moe_gemm_mx_gatepre(
    __nv_bfloat16* __restrict__ hyper,
    __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ folded,
    float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ down,
    __nv_bfloat16* moe_rows,
    const uint8_t* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    unsigned int num_tokens,
    unsigned int rank,
    unsigned int hidden_size,
    unsigned int hc,
    unsigned int topk,
    float scale2_down,
    float scale2_inject,
    float eps) {
    if (hidden_size != kHidden || hc != kStreams || rank + hc != kNTotal || topk != kTopk ||
        slot_scales == nullptr || ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u)) {
        __trap();
    }
    check_dyn_smem<kSmemBytes>();
    extern __shared__ __align__(16) unsigned char smem[];
    const MoeRows m{expert_output, slot_scales, token_to_perm, topk_weights, shared_out, nullptr, nullptr, moe_rows};
    const Outputs out{rstd, down, residual, rank, hc, scale2_down, scale2_inject};
    combine_moe_tile_gatepre<true>(smem, m, gate_scalars, hyper, residual, folded, out, num_tokens, eps);
}

extern "C" __global__ void __launch_bounds__(kThreads, 2)
qwen4_hc_moe_rows_gatepre(
    __nv_bfloat16* __restrict__ moe_rows,
    const __nv_bfloat16* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    unsigned int num_tokens,
    unsigned int hidden_size,
    unsigned int topk) {
    if (hidden_size != kHidden || topk != kTopk) __trap();
    moe_rows_block_gatepre<false>(moe_rows, expert_output, slot_scales, token_to_perm, topk_weights, shared_out,
                                  gate_scalars, num_tokens);
}

extern "C" __global__ void __launch_bounds__(kThreads, 2)
qwen4_hc_moe_rows_mx_gatepre(
    __nv_bfloat16* __restrict__ moe_rows,
    const uint8_t* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    unsigned int num_tokens,
    unsigned int hidden_size,
    unsigned int topk) {
    if (hidden_size != kHidden || topk != kTopk ||
        slot_scales == nullptr || ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u)) {
        __trap();
    }
    moe_rows_block_gatepre<true>(moe_rows, expert_output, slot_scales, token_to_perm, topk_weights, shared_out,
                                 gate_scalars, num_tokens);
}

extern "C" __global__ void __launch_bounds__(kThreads, 2)
qwen4_hc_moe_rows_mxfp4_gatepre(
    __nv_bfloat16* __restrict__ moe_rows,
    const uint8_t* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    unsigned int num_tokens,
    unsigned int hidden_size,
    unsigned int topk) {
    if (hidden_size != kHidden || topk != kTopk ||
        slot_scales == nullptr || ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u)) {
        __trap();
    }
    const MoeRows m{expert_output, slot_scales, token_to_perm, topk_weights, shared_out, nullptr, nullptr, moe_rows};
    moe_form_rows_mxfp4<true, true>(m, gate_scalars, (int)blockIdx.x * kMoeRows, num_tokens);
}

extern "C" __global__ void __launch_bounds__(kThreads, 2)
qwen4_hc_moe_rows_mxfp4_shfp8_gatepre(
    __nv_bfloat16* __restrict__ moe_rows,
    const uint8_t* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    unsigned int num_tokens,
    unsigned int hidden_size,
    unsigned int topk) {
    if (hidden_size != kHidden || topk != kTopk ||
        slot_scales == nullptr || ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u)) {
        __trap();
    }
    const MoeRows m{expert_output, slot_scales, token_to_perm, topk_weights, shared_out, nullptr, nullptr, moe_rows};
    moe_form_rows_mxfp4<true, true, true>(m, gate_scalars, (int)blockIdx.x * kMoeRows, num_tokens);
}

namespace {

template <bool kSharedMxfp8>
__device__ __forceinline__ void combine_inject_saved_mxfp4_gatepre_impl(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    unsigned int num_tokens,
    unsigned int hidden_size,
    unsigned int hc_count,
    unsigned int topk) {
    if (hidden_size != kHidden || hc_count != kStreams || topk != kTopk ||
        slot_scales == nullptr || ((reinterpret_cast<uintptr_t>(slot_scales) & 3u) != 0u)) {
        __trap();
    }
    const int r = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int t = static_cast<int>(blockIdx.x) * kMoeRows + r;
    if (r >= kMoeRows || t >= static_cast<int>(num_tokens)) return;
    const uint64_t pol = policy_evict_first();
    const float gate = gate_scalars[t];
    const __nv_bfloat16* sh_row = shared_out + static_cast<size_t>(t) * kHidden;
    const uint8_t* sh_q_row = reinterpret_cast<const uint8_t*>(shared_out) + static_cast<size_t>(t) * kHidden;
    const uint32_t sh_s_word =
        (kSharedMxfp8 && lane < (kMxScalesPerRow / 4))
            ? reinterpret_cast<const uint32_t*>(
                  reinterpret_cast<const uint8_t*>(shared_out) + static_cast<size_t>(num_tokens) * kHidden +
                  static_cast<size_t>(t) * kMxScalesPerRow)[lane]
            : 0u;
    const size_t row_base = static_cast<size_t>(t) * kWidth;
    float sc_inj[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        sc_inj[s] = __bfloat162float(residual[row_base + (kWidth - kStreams) + s]);
    }
    const int my_perm = (lane < kTopk) ? token_to_perm[static_cast<size_t>(t) * kTopk + lane] : 0;
    const float my_w = (lane < kTopk) ? topk_weights[static_cast<size_t>(t) * kTopk + lane] : 0.0f;
    uint32_t s_word[kTopk];
#pragma unroll
    for (int k = 0; k < kTopk; ++k) {
        const size_t sk = static_cast<size_t>(static_cast<uint32_t>(__shfl_sync(0xffffffffu, my_perm, k)));
        s_word[k] = (lane < (kMxScalesPerRow / 4))
                        ? reinterpret_cast<const uint32_t*>(slot_scales + sk * kMxScalesPerRow)[lane]
                        : 0u;
    }
    static_assert(kHidden % 512 == 0,
                  "combine_inject_saved_mxfp4_gatepre requires kHidden divisible by 512");
    static_assert((kHidden / 2) % 128 == 0,
                  "combine_inject_saved_mxfp4_gatepre requires packed MXFP4 slot row divisible by 128B");
    static_assert((kHidden / 512) * 4 == (kMxScalesPerRow / 4),
                  "combine_inject_saved_mxfp4_gatepre word_lane coverage must match kMxScalesPerRow");
    const int byte_shift = ((lane >> 1) & 3) * 8;
    constexpr int kHiddenPasses = kHidden / 512;
#pragma unroll 1
    for (int u = 0; u < kHiddenPasses; ++u) {
        const int h0 = (u * 32 + lane) * 16;
        const int word_lane = u * 4 + (lane >> 3);
        Vec8 sh0, sh1;
        uint4 q_sh;
        if constexpr (kSharedMxfp8) {
            q_sh = load_row16_stream<false>(reinterpret_cast<const __nv_bfloat16*>(sh_q_row + h0), pol);
        } else {
            sh0.raw = load_row16_stream<false>(sh_row + h0, pol);
            sh1.raw = load_row16_stream<false>(sh_row + h0 + 8, pol);
        }
        float acc0[8], acc1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
        uint2 raw[kTopk];
#pragma unroll
        for (int k = 0; k < kTopk; ++k) {
            const size_t sk = static_cast<size_t>(static_cast<uint32_t>(__shfl_sync(0xffffffffu, my_perm, k)));
            raw[k] = load_row8_stream(expert_output + sk * (kHidden / 2) + (h0 >> 1), pol);
        }
#pragma unroll
        for (int k = 0; k < kTopk; ++k) {
            const uint32_t ek = (__shfl_sync(0xffffffffu, s_word[k], word_lane) >> byte_shift) & 0xffu;
            const float wk = __shfl_sync(0xffffffffu, my_w, k);
            const float ws = wk * __uint_as_float(ek << 23);
            decode_slot8_mxfp4_acc_ws(raw[k].x, ws, acc0);
            decode_slot8_mxfp4_acc_ws(raw[k].y, ws, acc1);
        }
        float2 c0[4], c1[4];
        if constexpr (kSharedMxfp8) {
            const uint32_t sh_e = (__shfl_sync(0xffffffffu, sh_s_word, word_lane) >> byte_shift) & 0xffu;
            const float sh_ws = gate * __uint_as_float(sh_e << 23);
            const uint32_t sh_w[4] = {q_sh.x, q_sh.y, q_sh.z, q_sh.w};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const __half2_raw lo0 =
                    __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sh_w[w] & 0xffffu), __NV_E4M3);
                const __half2_raw hi0 =
                    __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sh_w[w] >> 16), __NV_E4M3);
                const __half2_raw lo1 =
                    __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sh_w[w + 2] & 0xffffu), __NV_E4M3);
                const __half2_raw hi1 =
                    __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sh_w[w + 2] >> 16), __NV_E4M3);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&lo0));
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&hi0));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&lo1));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&hi1));
                const float2 o0a = __bfloat1622float2(__floats2bfloat162_rn(acc0[4 * w + 0], acc0[4 * w + 1]));
                const float2 o0b = __bfloat1622float2(__floats2bfloat162_rn(acc0[4 * w + 2], acc0[4 * w + 3]));
                const float2 o1a = __bfloat1622float2(__floats2bfloat162_rn(acc1[4 * w + 0], acc1[4 * w + 1]));
                const float2 o1b = __bfloat1622float2(__floats2bfloat162_rn(acc1[4 * w + 2], acc1[4 * w + 3]));
                c0[2 * w + 0] = __bfloat1622float2(__floats2bfloat162_rn(o0a.x + sh_ws * a0.x, o0a.y + sh_ws * a0.y));
                c0[2 * w + 1] = __bfloat1622float2(__floats2bfloat162_rn(o0b.x + sh_ws * b0.x, o0b.y + sh_ws * b0.y));
                c1[2 * w + 0] = __bfloat1622float2(__floats2bfloat162_rn(o1a.x + sh_ws * a1.x, o1a.y + sh_ws * a1.y));
                c1[2 * w + 1] = __bfloat1622float2(__floats2bfloat162_rn(o1b.x + sh_ws * b1.x, o1b.y + sh_ws * b1.y));
            }
        } else {
            const __nv_bfloat162* sh0_p = reinterpret_cast<const __nv_bfloat162*>(&sh0);
            const __nv_bfloat162* sh1_p = reinterpret_cast<const __nv_bfloat162*>(&sh1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 s0 = __bfloat1622float2(sh0_p[j]);
                const float2 s1 = __bfloat1622float2(sh1_p[j]);
                const float2 o0 = __bfloat1622float2(__floats2bfloat162_rn(acc0[2 * j], acc0[2 * j + 1]));
                const float2 o1 = __bfloat1622float2(__floats2bfloat162_rn(acc1[2 * j], acc1[2 * j + 1]));
                c0[j] = __bfloat1622float2(__floats2bfloat162_rn(o0.x + gate * s0.x, o0.y + gate * s0.y));
                c1[j] = __bfloat1622float2(__floats2bfloat162_rn(o1.x + gate * s1.x, o1.y + gate * s1.y));
            }
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float scale = sc_inj[s];
            __nv_bfloat16* hp = hyper + row_base + static_cast<size_t>(s) * kHidden + h0;
            Vec8 h0_v, h1_v;
            h0_v.raw = *reinterpret_cast<const uint4*>(hp);
            h1_v.raw = *reinterpret_cast<const uint4*>(hp + 8);
            __nv_bfloat162* h0_p = reinterpret_cast<__nv_bfloat162*>(&h0_v);
            __nv_bfloat162* h1_p = reinterpret_cast<__nv_bfloat162*>(&h1_v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 old0 = __bfloat1622float2(h0_p[j]);
                const float2 old1 = __bfloat1622float2(h1_p[j]);
                h0_p[j] = __floats2bfloat162_rn(old0.x + c0[j].x * scale, old0.y + c0[j].y * scale);
                h1_p[j] = __floats2bfloat162_rn(old1.x + c1[j].x * scale, old1.y + c1[j].y * scale);
            }
            *reinterpret_cast<uint4*>(hp) = h0_v.raw;
            *reinterpret_cast<uint4*>(hp + 8) = h1_v.raw;
        }
    }
    if ((reinterpret_cast<uintptr_t>(expert_output) & 127u) == 0u) {
        __syncwarp();
        int dlane;
        asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(dlane));
        constexpr int kSlotDiscardLines = (kHidden / 2) / 128;
#pragma unroll
        for (int k = 0; k < kTopk; ++k) {
            const size_t sk = static_cast<size_t>(static_cast<uint32_t>(__shfl_sync(0xffffffffu, my_perm, k)));
            if (dlane < kSlotDiscardLines) {
                const unsigned char* p = expert_output + sk * (kHidden / 2) + static_cast<size_t>(dlane) * 128;
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
            }
        }
    }
    if constexpr (kSharedMxfp8) {
        if ((reinterpret_cast<uintptr_t>(sh_q_row) & 127u) == 0u) {
            if (lane < (kHidden / 128)) {
                const unsigned char* p = sh_q_row + static_cast<size_t>(lane) * 128;
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
            }
        }
    } else {
        if ((reinterpret_cast<uintptr_t>(sh_row) & 127u) == 0u) {
            for (int line = lane; line < (kHidden * 2 / 128); line += 32) {
                const unsigned char* p = reinterpret_cast<const unsigned char*>(sh_row) + static_cast<size_t>(line) * 128;
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
            }
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_saved_mxfp4_gatepre(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    unsigned int num_tokens,
    unsigned int hidden_size,
    unsigned int hc_count,
    unsigned int topk) {
    combine_inject_saved_mxfp4_gatepre_impl<false>(
        hyper, residual, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, num_tokens, hidden_size, hc_count, topk);
}

extern "C" __global__ void __launch_bounds__(kThreads, 1)
qwen4_hc_combine_inject_saved_mxfp4_shfp8_gatepre(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ expert_output,
    const uint8_t* __restrict__ slot_scales,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_scalars,
    unsigned int num_tokens,
    unsigned int hidden_size,
    unsigned int hc_count,
    unsigned int topk) {
    combine_inject_saved_mxfp4_gatepre_impl<true>(
        hyper, residual, expert_output, slot_scales, token_to_perm, topk_weights,
        shared_out, gate_scalars, num_tokens, hidden_size, hc_count, topk);
}

