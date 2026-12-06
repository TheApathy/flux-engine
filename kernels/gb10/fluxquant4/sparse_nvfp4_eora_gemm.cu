// SPDX-License-Identifier: AGPL-3.0-only
//
// Wave-4 FluxQuant4 (`sm_121a` GB10 Blackwell):
// Native `OMMA.SF.SP.168128` 2:4 Sparse `NVFP4` (`2.75 bpw`) + Fused Linear-Space
// `FP8 E4M3` Hessian `EoRA` Low-Rank Compensator (`O(r)` SRAM, `r <= 32`).
//
// Hardware Tensor Core instruction:
//   `mma.sp::ordered_metadata.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.`
//   `m16n8k128.row.col.f32.e2m1.e2m1.f32.ue4m3`
//   -> compiles to `OMMA.SF.SP.168128.F32.E2M1.E2M1.UE4M3.4X` (`2x` K=128 rate!).
//
// Fused Linear-Space EoRA:
// - Never materializes `W_2of4 + L @ R` in DRAM!
// - Streams `X_bf16` once against `R_fp8 [rank, K]` into `smem_z[BM][32]` (`4 KiB` SRAM),
//   then adds `(smem_z @ L_fp8^T)` directly into the FP32 `OMMA.SF.SP.168128` accumulators!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace fluxquant4_sp_eora {

constexpr int CTA_THREADS = 128; // 4 warps
constexpr int BM = 32;           // 4 × n8 token subtiles on B
constexpr int BN = 64;           // 4 warps × m16 output channels on A
constexpr int BK = 128;          // 1 × k128 OMMA.SF.SP.168128 step
constexpr int MAX_EORA_RANK = 32;

__device__ __forceinline__ void mma_sp_nvfp4_m16n8k128(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t e_meta,
    uint32_t sfa,
    uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k128.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%0, %1, %2, %3}, "
        "%12, 0x0, %13, {0, 0}, %14, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3),
          "r"(e_meta), "r"(sfa), "r"(sfb));
#else
    (void)d;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)b2; (void)b3;
    (void)e_meta; (void)sfa; (void)sfb;
    __trap();
#endif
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
    // Mask NaN encodings (0x7f / 0xff -> 0x00) branchlessly per byte before cvt.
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

} // namespace fluxquant4_sp_eora

extern "C" __global__ __launch_bounds__(fluxquant4_sp_eora::CTA_THREADS, 4) void sparse_nvfp4_eora_gemm_sm121(
    __nv_bfloat16* __restrict__ Y,             // [M, N]
    const uint8_t* __restrict__ X_e2m1,        // [M, K / 2] dense packed E2M1 activations
    const uint8_t* __restrict__ X_ue4m3,       // [M, K / 32] UE4M3 per-32 activation scales
    const __nv_bfloat16* __restrict__ X_bf16,  // [M, K] optional BF16 X for exact EoRA branch
    const uint8_t* __restrict__ W_comp_e2m1,   // [N, K / 4] compressed 2:4 E2M1 weights
    const uint8_t* __restrict__ W_meta,        // [N, K / 16] ordered 2:4 metadata (8B / 128-K)
    const uint8_t* __restrict__ W_ue4m3,       // [N, K / 32] UE4M3 per-32 logical scales
    const uint8_t* __restrict__ EoRA_L_fp8,    // [N, rank] FP8 E4M3 (nullable when rank == 0)
    const float* __restrict__ EoRA_L_scales,   // [N]
    const uint8_t* __restrict__ EoRA_R_fp8,    // [rank, K] FP8 E4M3 (nullable when rank == 0)
    const float* __restrict__ EoRA_R_scales,   // [rank]
    float alpha_x,
    float alpha_w,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t eora_rank
) {
    using namespace fluxquant4_sp_eora;

    __shared__ __align__(16) uint8_t smem_Xp[BM][BK / 2];          // [32][64] = 2048 B
    __shared__ __align__(16) uint8_t smem_Xs[BM][BK / 32];         // [32][4]  = 128 B
    __shared__ __align__(16) float smem_z[BM][MAX_EORA_RANK];      // [32][32] = 4096 B (`O(r)` SRAM!)

    const uint32_t tid_cta = threadIdx.x;
    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane = tid_cta & 31u;
    const uint32_t group_id = lane >> 2; // 0..7
    const uint32_t sub_tid = lane & 3u;  // 0..3

    const uint32_t cta_m = blockIdx.y * BM;
    const uint32_t cta_n = blockIdx.x * BN;

    const uint32_t warp_n_base = cta_n + warp_id * 16u;
    const uint32_t n_row0 = warp_n_base + group_id;
    const uint32_t n_row1 = n_row0 + 8u;
    const uint32_t n_sfa_row = warp_n_base + group_id + 8u * (lane & 1u);

    // 4 token subtiles (BM = 32 = 4 * 8) * 4 floats = 16 FP32 accumulators!
    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    const uint32_t x_row_bytes = K >> 1;
    const uint32_t scale32_row_bytes = K >> 5;
    const uint32_t w_comp_row_bytes = K >> 2;
    const uint32_t w_meta_row_bytes = K >> 4;

    // ------------------------------------------------------------------------
    // Phase 1: Native `OMMA.SF.SP.168128` 2:4 Sparse NVFP4 K=128 Loop
    // ------------------------------------------------------------------------
    for (uint32_t k_base = 0; k_base < K; k_base += BK) {
        // 128 threads * 16B = 2048B = exact `[BM=32, 64B]` dense E2M1 activation tile!
        {
            const uint32_t xm = tid_cta >> 2;             // 0..31
            const uint32_t xcol16 = (tid_cta & 3u) * 16u; // 0, 16, 32, 48
            const uint32_t gm = cta_m + xm;
            uint4 x_vec = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) {
                x_vec = *reinterpret_cast<const uint4*>(
                    &X_e2m1[static_cast<size_t>(gm) * x_row_bytes + (k_base >> 1) + xcol16]
                );
            }
            *reinterpret_cast<uint4*>(&smem_Xp[xm][xcol16]) = x_vec;

            if (tid_cta < BM) {
                const uint32_t gm_s = cta_m + tid_cta;
                uint32_t xs = 0u;
                if (gm_s < M) {
                    xs = *reinterpret_cast<const uint32_t*>(
                        &X_ue4m3[static_cast<size_t>(gm_s) * scale32_row_bytes + (k_base >> 5)]
                    );
                }
                *reinterpret_cast<uint32_t*>(&smem_Xs[tid_cta][0]) = xs;
            }
        }
        __syncthreads();

        // Load compressed 2:4 W [16, 32B] (`a0..a3`), ordered metadata `e_meta`, and `sfa`.
        const uint32_t w_col_byte = (k_base >> 2) + sub_tid * 4u;
        const uint32_t a0 = (n_row0 < N)
            ? *reinterpret_cast<const uint32_t*>(&W_comp_e2m1[static_cast<size_t>(n_row0) * w_comp_row_bytes + w_col_byte])
            : 0u;
        const uint32_t a1 = (n_row1 < N)
            ? *reinterpret_cast<const uint32_t*>(&W_comp_e2m1[static_cast<size_t>(n_row1) * w_comp_row_bytes + w_col_byte])
            : 0u;
        const uint32_t a2 = (n_row0 < N)
            ? *reinterpret_cast<const uint32_t*>(&W_comp_e2m1[static_cast<size_t>(n_row0) * w_comp_row_bytes + w_col_byte + 16u])
            : 0u;
        const uint32_t a3 = (n_row1 < N)
            ? *reinterpret_cast<const uint32_t*>(&W_comp_e2m1[static_cast<size_t>(n_row1) * w_comp_row_bytes + w_col_byte + 16u])
            : 0u;

        // Ordered metadata E: 8 bytes (2 x uint32_t) per row along K=128:
        // sub_tid in {0, 1} holds row0 {lo, hi}; sub_tid in {2, 3} holds row1 {lo, hi}.
        const uint32_t meta_row = (sub_tid < 2u) ? n_row0 : n_row1;
        const uint32_t meta_half = (sub_tid & 1u) * 4u;
        const uint32_t e_meta = (meta_row < N)
            ? *reinterpret_cast<const uint32_t*>(
                  &W_meta[static_cast<size_t>(meta_row) * w_meta_row_bytes + (k_base >> 4) + meta_half]
              )
            : 0x44444444u; // canonical valid ordered (0, 1) nibble pattern for out-of-bounds rows

        const uint32_t sfa = (n_sfa_row < N)
            ? *reinterpret_cast<const uint32_t*>(
                  &W_ue4m3[static_cast<size_t>(n_sfa_row) * scale32_row_bytes + (k_base >> 5)]
              )
            : 0u;

        const uint32_t b_col = sub_tid * 4u;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const uint32_t mr = static_cast<uint32_t>(mt) * 8u + group_id;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_Xp[mr][b_col]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_Xp[mr][b_col + 16u]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&smem_Xp[mr][b_col + 32u]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&smem_Xp[mr][b_col + 48u]);
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&smem_Xs[mr][0]);
            mma_sp_nvfp4_m16n8k128(acc[mt], a0, a1, a2, a3, b0, b1, b2, b3, e_meta, sfa, sfb);
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Phase 2: Fused Linear-Space `FP8 E4M3` Hessian `EoRA` (`O(r)` SRAM!)
    //   Computes `smem_z[BM][rank] = (X_bf16[BM, K] @ R_fp8[rank, K]^T) * r_scales`
    //   via warp-parallel 4-element reductions, then fuses `smem_z @ L_fp8^T` into `acc`!
    // ------------------------------------------------------------------------
    const uint32_t r_eff = (eora_rank <= MAX_EORA_RANK) ? eora_rank : MAX_EORA_RANK;
    if (r_eff > 0u && X_bf16 != nullptr && EoRA_R_fp8 != nullptr && EoRA_L_fp8 != nullptr) {
        // Each of the 4 warps processes token rows `m_local = warp_id, warp_id + 4, ..., < BM`.
        for (uint32_t m_local = warp_id; m_local < BM; m_local += 4u) {
            const uint32_t gm = cta_m + m_local;
            for (uint32_t q = 0u; q < r_eff; ++q) {
                float partial = 0.0f;
                if (gm < M) {
                    const __nv_bfloat16* x_row = &X_bf16[static_cast<size_t>(gm) * K];
                    const uint8_t* r_row = &EoRA_R_fp8[static_cast<size_t>(q) * K];
                    for (uint32_t k4 = lane * 4u; k4 < K; k4 += 128u) {
                        const uint2 x_b16x4 = *reinterpret_cast<const uint2*>(&x_row[k4]);
                        const uint32_t r_f8x4 = *reinterpret_cast<const uint32_t*>(&r_row[k4]);
                        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_b16x4);
                        const float2 xf01 = __bfloat1622float2(xb[0]);
                        const float2 xf23 = __bfloat1622float2(xb[1]);
                        float rf0, rf1, rf2, rf3;
                        decode_fp8x4_to_f32(r_f8x4, rf0, rf1, rf2, rf3);
                        partial = __fmaf_rn(xf01.x, rf0, partial);
                        partial = __fmaf_rn(xf01.y, rf1, partial);
                        partial = __fmaf_rn(xf23.x, rf2, partial);
                        partial = __fmaf_rn(xf23.y, rf3, partial);
                    }
                }
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    partial += __shfl_down_sync(0xffffffffu, partial, offset);
                }
                if (lane == 0u) {
                    smem_z[m_local][q] = partial * EoRA_R_scales[q];
                }
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Epilogue: Fuse `scale_ab * acc + smem_z @ L_fp8^T` -> BF16 store
    // ------------------------------------------------------------------------
    const float scale_ab = alpha_x * alpha_w;
    const float l_sc0 = (r_eff > 0u && n_row0 < N && EoRA_L_scales != nullptr) ? EoRA_L_scales[n_row0] : 0.0f;
    const float l_sc1 = (r_eff > 0u && n_row1 < N && EoRA_L_scales != nullptr) ? EoRA_L_scales[n_row1] : 0.0f;

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const uint32_t m_loc0 = static_cast<uint32_t>(mt) * 8u + sub_tid * 2u;
        const uint32_t m_loc1 = m_loc0 + 1u;
        const uint32_t m0 = cta_m + m_loc0;
        const uint32_t m1 = cta_m + m_loc1;

        float out00 = acc[mt][0] * scale_ab;
        float out10 = acc[mt][1] * scale_ab;
        float out01 = acc[mt][2] * scale_ab;
        float out11 = acc[mt][3] * scale_ab;

        if (r_eff > 0u && EoRA_L_fp8 != nullptr) {
            float e00 = 0.0f, e10 = 0.0f, e01 = 0.0f, e11 = 0.0f;
            for (uint32_t q = 0u; q < r_eff; ++q) {
                const float z0 = smem_z[m_loc0][q];
                const float z1 = smem_z[m_loc1][q];
                const float lv0 = (n_row0 < N)
                    ? fp8_e4m3_to_f32_dev(EoRA_L_fp8[static_cast<size_t>(n_row0) * r_eff + q])
                    : 0.0f;
                const float lv1 = (n_row1 < N)
                    ? fp8_e4m3_to_f32_dev(EoRA_L_fp8[static_cast<size_t>(n_row1) * r_eff + q])
                    : 0.0f;
                e00 = __fmaf_rn(z0, lv0, e00);
                e10 = __fmaf_rn(z1, lv0, e10);
                e01 = __fmaf_rn(z0, lv1, e01);
                e11 = __fmaf_rn(z1, lv1, e11);
            }
            out00 = __fmaf_rn(e00, l_sc0, out00);
            out10 = __fmaf_rn(e10, l_sc0, out10);
            out01 = __fmaf_rn(e01, l_sc1, out01);
            out11 = __fmaf_rn(e11, l_sc1, out11);
        }

        if (m0 < M && n_row0 < N) {
            Y[static_cast<size_t>(m0) * N + n_row0] = __float2bfloat16_rn(out00);
        }
        if (m1 < M && n_row0 < N) {
            Y[static_cast<size_t>(m1) * N + n_row0] = __float2bfloat16_rn(out10);
        }
        if (m0 < M && n_row1 < N) {
            Y[static_cast<size_t>(m0) * N + n_row1] = __float2bfloat16_rn(out01);
        }
        if (m1 < M && n_row1 < N) {
            Y[static_cast<size_t>(m1) * N + n_row1] = __float2bfloat16_rn(out11);
        }
    }
}
