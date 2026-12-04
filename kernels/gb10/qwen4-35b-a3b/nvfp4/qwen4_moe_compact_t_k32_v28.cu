// SPDX-License-Identifier: AGPL-3.0-only
//
// V28-V31: W4A8 MoE kernel family built on V16 (ATLAS_QWEN4_PREFILL_MOE_W4A8_WIDE=7).
//
// Modularized manifest: includes V16 as the arithmetic/layout SSOT, compile-time
// model shape traits in `qwen4_geometry.cuh`, and focused kernel families under
// `detail/moe_compact/`.

#define OI640_HIDDEN 2048
#define OI640_INTER 512
#define OI640_EXPERTS 256
#define OI640_TOP_K 8
#define QWEN4_MOE_DEFAULT_SHAPE Qwen435bShape
#include "../../common/qwen4_compact_moe/v16_impl.cuh"
#include "qwen4_geometry.cuh"

#include "../../common/qwen4_compact_moe/detail/v28_common.cuh"
#include "../../common/qwen4_compact_moe/detail/v28_base_gemm.cuh"

// The V16 MXFP8 row quantiser under the V28 tag (same code; the runtime loads quant + GEMMs by tag).
extern "C" __global__ void qwen4_mxfp8_quant_rows_v28(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ q, unsigned char* __restrict__ s,
    unsigned int rows, unsigned int cols
) {
    const unsigned long long blocks = static_cast<unsigned long long>(rows) * (cols / 32);
    for (unsigned long long b = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x;
         b < blocks; b += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
        const uint4* x = reinterpret_cast<const uint4*>(src + b * 32);
        float v[32];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 w = x[c];
            const unsigned u[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[8 * c + 2 * i] = __uint_as_float(u[i] << 16);
                v[8 * c + 2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
        }
        unsigned qq[8], ss;
        v10_mxfp8_block(v, qq, ss);
        uint4* out = reinterpret_cast<uint4*>(q + b * 32);
        out[0] = make_uint4(qq[0], qq[1], qq[2], qq[3]);
        out[1] = make_uint4(qq[4], qq[5], qq[6], qq[7]);
        s[b] = static_cast<unsigned char>(ss);
    }
}

#include "../../common/qwen4_compact_moe/detail/v28_shared.cuh"
#include "../../common/qwen4_compact_moe/detail/v28_q4.cuh"
#include "../../common/qwen4_compact_moe/detail/v28_twarp.cuh"
#include "../../common/qwen4_compact_moe/detail/v28_m32.cuh"
#include "../../common/qwen4_compact_moe/detail/v28_plan.cuh"
#include "../../common/qwen4_compact_moe/detail/v29_m256.cuh"
#include "../../common/qwen4_compact_moe/detail/v28_m16.cuh"
#include "../../common/qwen4_compact_moe/detail/v30_2cta.cuh"
#include "../../common/qwen4_compact_moe/detail/v31_ws.cuh"


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ void qwen4_mxfp8_quant_rows_v16_e256_h2048_i512_k8(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ q, unsigned char* __restrict__ s,
    unsigned int rows, unsigned int cols
) {
    const unsigned long long blocks = static_cast<unsigned long long>(rows) * (cols / 32);
    for (unsigned long long b = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x;
         b < blocks; b += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
        const uint4* x = reinterpret_cast<const uint4*>(src + b * 32);
        float v[32];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 w = x[c];
            const unsigned u[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[8 * c + 2 * i] = __uint_as_float(u[i] << 16);
                v[8 * c + 2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
        }
        unsigned qq[8], ss;
        v10_mxfp8_block(v, qq, ss);
        uint4* out = reinterpret_cast<uint4*>(q + b * 32);
        out[0] = make_uint4(qq[0], qq[1], qq[2], qq[3]);
        out[1] = make_uint4(qq[4], qq[5], qq[6], qq[7]);
        s[b] = static_cast<unsigned char>(ss);
    }
}

extern "C" __global__ void qwen4_mxfp8_quant_rows_v16q4_e256_h2048_i512_k8(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ q, unsigned char* __restrict__ s,
    unsigned int rows, unsigned int cols
) {
    const unsigned long long blocks = static_cast<unsigned long long>(rows) * (cols / 32);
    const unsigned lane = threadIdx.x & 31u, quad = lane >> 2, part = lane & 3u;
    const unsigned long long warp =
        (blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x) >> 5;
    const unsigned long long warp_stride = (gridDim.x * static_cast<unsigned long long>(blockDim.x)) >> 5;
    for (unsigned long long base = warp * 8; base < blocks; base += warp_stride * 8) {
        const unsigned long long b = base + quad;
        const bool valid = b < blocks;
        const uint4 w = valid ? *reinterpret_cast<const uint4*>(src + b * 32 + part * 8) : make_uint4(0, 0, 0, 0);
        const unsigned u[4] = {w.x, w.y, w.z, w.w};
        float v[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = __uint_as_float(u[i] << 16);
            v[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
        }
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        unsigned qq[2] = {0u, 0u}, ss = 0u;
        if (amax > 0.0f) {
            int e;
            const float m = frexpf(__fmul_rn(amax, 1.0f / 448.0f), &e);
            int k = (m == 0.5f) ? e - 1 : e;
            k = max(-127, min(127, k));
            const float inv = __int_as_float((127 - k) << 23);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                unsigned wq = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    wq |= static_cast<unsigned>(__nv_cvt_float_to_fp8(v[4 * i + j] * inv, __NV_SATFINITE, __NV_E4M3)) << (8 * j);
                qq[i] = wq;
            }
            ss = static_cast<unsigned>(k + 127);
        }
        if (valid) {
            *reinterpret_cast<uint2*>(q + b * 32 + part * 8) = make_uint2(qq[0], qq[1]);
            if (part == 0) s[b] = static_cast<unsigned char>(ss);
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v16_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v14_impl<true>(aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
                   up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
                   status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v16_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v14_impl<false>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
                    expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_mxfp8_quant_rows_v16q4_gate_e256_h2048_i512_k8(
    const __nv_bfloat16* __restrict__ src,
    unsigned char* __restrict__ q,
    unsigned char* __restrict__ s,
    const __nv_bfloat16* __restrict__ shared_gate,
    float* __restrict__ ss_out,
    unsigned int rows,
    const unsigned int* __restrict__ amax_bits,
    unsigned char* __restrict__ a8_out,
    float* __restrict__ a_scale_out
) {
    constexpr unsigned int kHidden = oi640::HIDDEN;
    constexpr unsigned int kBlocksPerRow = kHidden / 32u;
    constexpr unsigned int kBlendThreads = 256u;
    constexpr unsigned int kGateTerms = kHidden / kBlendThreads;
    constexpr int kNumPasses = (kHidden > 2048u) ? 2 : 1;
    constexpr unsigned int kTailThreads = (kHidden > 2048u) ? ((kHidden - 2048u) / 8u) : 0u;
    constexpr unsigned int kRowLines128 = (kHidden * 2u) / 128u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1030)
    constexpr unsigned int kXqPinMaxRows = 20480u;
    constexpr unsigned int kA8PinMaxRow = 20480u;
#else
    constexpr unsigned int kXqPinMaxRows = 4096u;
    constexpr unsigned int kA8PinMaxRow = 6400u;
#endif

    const unsigned int bt = threadIdx.x;
    const unsigned int warp = bt >> 5;
    const unsigned int lane = bt & 31u;
    const unsigned int quad_in_cta = bt >> 2; // 0..63
    const unsigned int part = bt & 3u;        // 0..3

    const bool want_a8 = (a8_out != nullptr && amax_bits != nullptr);
    const bool want_gate = (shared_gate != nullptr && ss_out != nullptr);
    float fp8_inv = 0.0f;
    uint64_t pol_el = 0;
    uint64_t pol_ef = 0;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_el));
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));
    if (want_a8) {
        const float fp8_amax = fmaxf(__uint_as_float(amax_bits[0]), 1e-30f);
        fp8_inv = 448.0f / fp8_amax;
        if (a_scale_out != nullptr && blockIdx.x == 0u && bt == 0u) {
            a_scale_out[0] = fp8_amax / 448.0f;
        }
    }

    auto load_bf16x8 = [](const __nv_bfloat16* p, bool aligned16) -> uint4 {
        if (aligned16) {
            return __ldg(reinterpret_cast<const uint4*>(p));
        }
        unsigned short h[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] = *reinterpret_cast<const unsigned short*>(p + i);
        }
        return make_uint4(
            static_cast<unsigned>(h[0]) | (static_cast<unsigned>(h[1]) << 16),
            static_cast<unsigned>(h[2]) | (static_cast<unsigned>(h[3]) << 16),
            static_cast<unsigned>(h[4]) | (static_cast<unsigned>(h[5]) << 16),
            static_cast<unsigned>(h[6]) | (static_cast<unsigned>(h[7]) << 16));
    };

    // Pass 0 thread `bt` loads `x_row[bt*8 .. bt*8+7]` = term `i = warp` of target lanes `lane*8 + 0..7`.
    // Pass 1 thread `bt < 64` loads `x_row[2048 + bt*8 .. +7]` = term `i = 8 + warp`.
    // `shared_gate` is only 5 KiB (100% L1-resident), so loading on-demand via `__ldg` saves
    // 8 live registers per thread and keeps full 6-CTA/SM occupancy with zero spills.
    const bool gate_aligned16 = want_gate
        && ((reinterpret_cast<uintptr_t>(shared_gate) & 15u) == 0u);

    __shared__ __align__(16) float s_prod[kGateTerms][kBlendThreads];
    __shared__ float s_dot[2][kBlendThreads / 32u];
    const unsigned int prod_b0 = (lane * 8u) ^ (((lane >> 2) & 1u) << 2);
    const unsigned int prod_b1 = prod_b0 ^ 4u;
    const unsigned int swz_bt = bt ^ (((bt >> 5) & 1u) << 2);
    unsigned int row_parity = 0u;
    const bool src_aligned128 = ((reinterpret_cast<uintptr_t>(src) & 127u) == 0u);

    auto stage_gate_prod = [&](int pass, const float (&v)[8]) {
        const unsigned int term_idx = static_cast<unsigned int>(pass) * 8u + warp;
        const uint4 g_u4 = load_bf16x8(
            shared_gate + static_cast<unsigned int>(pass) * 2048u + bt * 8u,
            gate_aligned16);
        *reinterpret_cast<float4*>(&s_prod[term_idx][prod_b0]) = make_float4(
            v[0] * __uint_as_float(g_u4.x << 16),
            v[1] * __uint_as_float(g_u4.x & 0xffff0000u),
            v[2] * __uint_as_float(g_u4.y << 16),
            v[3] * __uint_as_float(g_u4.y & 0xffff0000u));
        *reinterpret_cast<float4*>(&s_prod[term_idx][prod_b1]) = make_float4(
            v[4] * __uint_as_float(g_u4.z << 16),
            v[5] * __uint_as_float(g_u4.z & 0xffff0000u),
            v[6] * __uint_as_float(g_u4.w << 16),
            v[7] * __uint_as_float(g_u4.w & 0xffff0000u));
    };

    for (unsigned int r = blockIdx.x; r < rows; r += gridDim.x) {
        const __nv_bfloat16* x_row = src + static_cast<unsigned long long>(r) * kHidden;
        if (q == nullptr) {
            if (want_a8 || want_gate) {
                const uint4* xr4 = reinterpret_cast<const uint4*>(x_row);
                uint2* out2 = want_a8
                    ? reinterpret_cast<uint2*>(a8_out + static_cast<unsigned long long>(r) * kHidden)
                    : nullptr;
                #pragma unroll
                for (int pass = 0; pass < kNumPasses; ++pass) {
                    const unsigned int idx = pass * 256u + bt;
                    if (pass == 0 || idx < (kHidden / 8u)) {
                        uint4 w;
                        asm volatile("ld.global.ca.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                                     : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                                     : "l"(xr4 + idx), "l"(pol_ef));
                        const unsigned u[4] = {w.x, w.y, w.z, w.w};
                        float v[8];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            v[2 * i] = __uint_as_float(u[i] << 16);
                            v[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
                        }
                        if (want_gate) {
                            stage_gate_prod(pass, v);
                        }
                        if (out2 != nullptr) {
                            const unsigned wa0 = v10_pack_e4m3x4(
                                v[0] * fp8_inv, v[1] * fp8_inv, v[2] * fp8_inv, v[3] * fp8_inv);
                            const unsigned wa1 = v10_pack_e4m3x4(
                                v[4] * fp8_inv, v[5] * fp8_inv, v[6] * fp8_inv, v[7] * fp8_inv);
                            if (r < kA8PinMaxRow) {
                                asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n"
                                             :: "l"(out2 + idx), "r"(wa0), "r"(wa1), "l"(pol_el)
                                             : "memory");
                            } else {
                                out2[idx] = make_uint2(wa0, wa1);
                            }
                        }
                    }
                }
            }
        } else {
            const unsigned long long row_b0 = static_cast<unsigned long long>(r) * kBlocksPerRow;
            // Pass 0: all 64 quads (256 threads) quantize MX32 blocks 0..63 of row `r` and stage terms 0..7.
            // Pass 1: first 16 quads (threads 0..63, Warps 0..1) quantize MX32 blocks 64..79 and stage terms 8..9.
            #pragma unroll
            for (int pass = 0; pass < kNumPasses; ++pass) {
                if (pass == 0 || static_cast<int>(bt) < static_cast<int>(kTailThreads)) {
                    const unsigned int q_idx = pass * 64u + quad_in_cta;
                    const unsigned long long b = row_b0 + q_idx;
                    uint4 w;
                    const uint4* sptr = reinterpret_cast<const uint4*>(src + b * 32ull + part * 8u);
                    asm volatile("ld.global.ca.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                                 : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                                 : "l"(sptr), "l"(pol_ef));
                    const unsigned u[4] = {w.x, w.y, w.z, w.w};
                    float v[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v[2 * i] = __uint_as_float(u[i] << 16);
                        v[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
                    }
                    if (want_gate) {
                        stage_gate_prod(pass, v);
                    }
                    float amax = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    unsigned qq[2] = {0u, 0u}, ss = 0u;
                    if (amax > 0.0f) {
                        int e;
                        const float m = frexpf(__fmul_rn(amax, 1.0f / 448.0f), &e);
                        int k = (m == 0.5f) ? e - 1 : e;
                        k = max(-127, min(127, k));
                        const float inv = __int_as_float((127 - k) << 23);
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            qq[i] = v10_pack_e4m3x4(
                                v[4 * i + 0] * inv,
                                v[4 * i + 1] * inv,
                                v[4 * i + 2] * inv,
                                v[4 * i + 3] * inv);
                        }
                        ss = static_cast<unsigned>(k + 127);
                    }
                    uint2* qptr = reinterpret_cast<uint2*>(q + b * 32ull + part * 8u);
                    if (rows <= kXqPinMaxRows) {
                        asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n"
                                     :: "l"(qptr), "r"(qq[0]), "r"(qq[1]), "l"(pol_el) : "memory");
                    } else {
                        qptr[0] = make_uint2(qq[0], qq[1]);
                    }
                    if (part == 0u) s[b] = static_cast<unsigned char>(ss);
                    if (want_a8) {
                        unsigned wa[2] = {0u, 0u};
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            wa[i] = v10_pack_e4m3x4(
                                v[4 * i + 0] * fp8_inv,
                                v[4 * i + 1] * fp8_inv,
                                v[4 * i + 2] * fp8_inv,
                                v[4 * i + 3] * fp8_inv);
                        }
                        uint2* optr = reinterpret_cast<uint2*>(a8_out + b * 32ull + part * 8u);
                        if (r < kA8PinMaxRow) {
                            asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n"
                                         :: "l"(optr), "r"(wa[0]), "r"(wa[1]), "l"(pol_el) : "memory");
                        } else {
                            optr[0] = make_uint2(wa[0], wa[1]);
                        }
                    }
                }
            }
        }

        // Exact 256-thread strided dot product + shfl_down + ascending-warp sum (`moe_gates`),
        // consuming the pre-staged products from SMEM with zero second global read of `x_row`.
        if (!want_gate) {
            if (bt == 0u && ss_out != nullptr) ss_out[r] = 1.0f;
            if (want_a8 && src_aligned128) __syncthreads();
        } else {
            __syncthreads();
            float d = 0.0f;
            #pragma unroll
            for (unsigned int i = 0; i < kGateTerms; ++i) {
                d += s_prod[i][swz_bt];
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                d += __shfl_down_sync(0xFFFFFFFFu, d, offset);
            }
            if (lane == 0u) s_dot[row_parity][warp] = d;
            __syncthreads();
            if (bt == 0u) {
                float total = 0.0f;
                #pragma unroll
                for (unsigned int w = 0; w < kBlendThreads / 32u; ++w) total += s_dot[row_parity][w];
                ss_out[r] = 1.0f / (1.0f + __expf(-total));
            }
            row_parity ^= 1u;
        }
        if (want_a8 && src_aligned128 && bt < kRowLines128) {
            asm volatile("discard.global.L2 [%0], 128;\n"
                         :: "l"(reinterpret_cast<const unsigned char*>(x_row) + bt * 128u)
                         : "memory");
        }
    }
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ void qwen4_mxfp8_quant_rows_v28_e256_h2048_i512_k8(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ q, unsigned char* __restrict__ s,
    unsigned int rows, unsigned int cols
) {
    const unsigned long long blocks = static_cast<unsigned long long>(rows) * (cols / 32);
    for (unsigned long long b = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x;
         b < blocks; b += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
        const uint4* x = reinterpret_cast<const uint4*>(src + b * 32);
        float v[32];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 w = x[c];
            const unsigned u[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[8 * c + 2 * i] = __uint_as_float(u[i] << 16);
                v[8 * c + 2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
        }
        unsigned qq[8], ss;
        v10_mxfp8_block(v, qq, ss);
        uint4* out = reinterpret_cast<uint4*>(q + b * 32);
        out[0] = make_uint4(qq[0], qq[1], qq[2], qq[3]);
        out[1] = make_uint4(qq[4], qq[5], qq[6], qq[7]);
        s[b] = static_cast<unsigned char>(ss);
    }
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(512, 2) void qwen4_shared_pretranscode_v28_e256_h2048_i512_k8(
    const unsigned long long* __restrict__ tables,
    unsigned char* __restrict__ bt_gateup, unsigned char* __restrict__ sf_gateup,
    unsigned char* __restrict__ bt_down, unsigned char* __restrict__ sf_down
) {
    v28_shared_pretranscode_impl<Qwen4FlashNextShape>(tables, bt_gateup, sf_gateup, bt_down, sf_down);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_shared_w4a8_gateup_k32_v28_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned char* __restrict__ bt_gateup, const unsigned char* __restrict__ sf_gateup,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_shared_impl<true>(aq, as, bt_gateup, sf_gateup, gate_scale2_vals, up_scale2_vals,
                          nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
                          status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_shared_w4a8_gemm_k32_v28_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned char* __restrict__ bt_down, const unsigned char* __restrict__ sf_down,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_shared_impl<false>(aq, as, bt_down, sf_down, scale2_vals, nullptr, C, nullptr, nullptr,
                           expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_shared_w4a8_gemm_k32_v28_discard_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned char* __restrict__ bt_down, const unsigned char* __restrict__ sf_down,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K,
    const unsigned char* __restrict__ bt_gateup_dead, unsigned int* __restrict__ done_counters
) {
    v28_shared_impl<false, true>(aq, as, bt_down, sf_down, scale2_vals, nullptr, C, nullptr, nullptr,
                                 expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
                                 bt_gateup_dead, done_counters);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_shared_w4a8_gemm_k32_v28_2stage_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned char* __restrict__ bt_down, const unsigned char* __restrict__ sf_down,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K,
    const unsigned char* __restrict__ bt_gateup_dead, unsigned int* __restrict__ done_counters
) {
    v28_shared_down_2stage_impl(aq, as, bt_down, sf_down, scale2_vals, C,
                                expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
                                bt_gateup_dead, done_counters);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_shared_w4a8_gemm_k32_v28_2stage_gated_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned char* __restrict__ bt_down, const unsigned char* __restrict__ sf_down,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K,
    const unsigned char* __restrict__ bt_gateup_dead, unsigned int* __restrict__ done_counters,
    const float* __restrict__ gate_scalars
) {
    v28_shared_down_2stage_impl(aq, as, bt_down, sf_down, scale2_vals, C,
                                expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
                                bt_gateup_dead, done_counters, gate_scalars);
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v28q4_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28q_impl<true, false, false>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v28q4_pf_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28q_impl<true, false, true>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28q_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28q_impl<false, true, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, slot_q, slot_s,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28q_pf_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28q_impl<false, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, slot_q, slot_s,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v28_m64_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<true, 1>(aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
                          up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
                          status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28_m64_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<false, 1>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
                           expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28q_m64_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<false, 1, 3>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
                              slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v28_twarp_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<true, 0>(aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
                          up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
                          status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28_twarp_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<false, 0>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
                           expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28q_twarp_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<false, 0, 3>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
                              slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v28_twarp_win_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K,
    unsigned int wi_begin, unsigned int wi_end
) {
    v28_m64_impl<true, 0>(aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
                          up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
                          status, N, K, nullptr, nullptr, wi_begin, wi_end);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28_twarp_win_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K,
    unsigned int wi_begin, unsigned int wi_end
) {
    v28_m64_impl<false, 0>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
                           expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
                           nullptr, nullptr, wi_begin, wi_end);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28q_twarp_win_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K,
    unsigned int wi_begin, unsigned int wi_end
) {
    v28_m64_impl<false, 0, 3>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
                              slot_q, slot_s, wi_begin, wi_end);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v28_twarp_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<true, 0, 0, true, true>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28_twarp_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<false, 0, 0, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28q_twarp_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<false, 0, 3, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v28_twarp_win_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K,
    unsigned int wi_begin, unsigned int wi_end
) {
    v28_m64_impl<true, 0, 0, true, true>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K, nullptr, nullptr, wi_begin, wi_end);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28_twarp_win_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K,
    unsigned int wi_begin, unsigned int wi_end
) {
    v28_m64_impl<false, 0, 0, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        nullptr, nullptr, wi_begin, wi_end);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28q_twarp_win_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K,
    unsigned int wi_begin, unsigned int wi_end
) {
    v28_m64_impl<false, 0, 3, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s, wi_begin, wi_end);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v28_twarp_m64_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<true, 1, 0, true, true>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28_twarp_m64_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<false, 1, 0, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28q_twarp_m64_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<false, 1, 3, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v28_m64s_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<true, 2>(aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
                          up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
                          status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v28_m64s_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m64_impl<false, 2>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
                           expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_gateup_k32_v28_m32_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_m32_impl<true, 0, false>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_k32_v28_m32_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m32_impl<false, 0, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_k32_v28q_m32_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m32_impl<false, 3, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_gateup_k32_v28_m32_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_m32_impl<true, 0, true>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_k32_v28_m32_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m32_impl<false, 0, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_k32_v28q_m32_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m32_impl<false, 3, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_plan_k32_v28_e256_h2048_i512_k8(
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract,
    oi640::Workspace* __restrict__ workspace,
    int* __restrict__ status
) {
    v28_plan_impl<false>(expert_offsets, sorted_token_ids, contract, workspace, status);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_plan_k32_v28_inter_e256_h2048_i512_k8(
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract,
    oi640::Workspace* __restrict__ workspace,
    int* __restrict__ status
) {
    v28_plan_impl<true>(expert_offsets, sorted_token_ids, contract, workspace, status);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_plan_k32_v29_m256_e256_h2048_i512_k8(
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract,
    oi640::Workspace* __restrict__ workspace,
    int* __restrict__ status
) {
    v28_plan_impl<false, 256u>(expert_offsets, sorted_token_ids, contract, workspace, status);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_plan_k32_v29_m256_inter_e256_h2048_i512_k8(
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract,
    oi640::Workspace* __restrict__ workspace,
    int* __restrict__ status
) {
    v28_plan_impl<true, 256u>(expert_offsets, sorted_token_ids, contract, workspace, status);
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v29_m256_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v29_m256_impl<true, 0, true, false>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v29_m256_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v29_m256_impl<false, 0, true, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v29q_m256_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v29_m256_impl<false, 3, true, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v29_m256_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v29_m256_impl<true, 0, true, true>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v29_m256_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v29_m256_impl<false, 0, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v29q_m256_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v29_m256_impl<false, 3, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(128, 4) void qwen4_moe_compact_t_gemm_gateup_k32_v28_m16_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_m16_impl<true, 0, false>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_moe_compact_t_gemm_k32_v28_m16_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m16_impl<false, 0, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_moe_compact_t_gemm_k32_v28q_m16_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m16_impl<false, 3, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_moe_compact_t_gemm_gateup_k32_v28_m16_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v28_m16_impl<true, 0, true>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_moe_compact_t_gemm_k32_v28_m16_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m16_impl<false, 0, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_moe_compact_t_gemm_k32_v28q_m16_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v28_m16_impl<false, 3, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_gateup_k32_v30_2cta_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v30_2cta_impl<true, 0, true, false>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_k32_v30_2cta_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v30_2cta_impl<false, 0, true, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_k32_v30q_2cta_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v30_2cta_impl<false, 3, true, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_gateup_k32_v30_2cta_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v30_2cta_impl<true, 0, true, true>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_k32_v30_2cta_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v30_2cta_impl<false, 0, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_compact_t_gemm_k32_v30q_2cta_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v30_2cta_impl<false, 3, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v31_ws_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v31_ws_impl<true, 0, true, false>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v31_ws_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v31_ws_impl<false, 0, true, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v31q_ws_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v31_ws_impl<false, 3, true, false>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v31_ws_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v31_ws_impl<true, 0, true, true>(
        aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
        up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
        status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v31_ws_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v31_ws_impl<false, 0, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
        expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v31q_ws_ts4e_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v31_ws_impl<false, 3, true, true>(
        aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K,
        slot_q, slot_s);
}
