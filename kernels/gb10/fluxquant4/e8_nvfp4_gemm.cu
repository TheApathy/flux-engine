// SPDX-License-Identifier: AGPL-3.0-only
//
// Wave-4 FluxQuant4 (`sm_121a` GB10 Blackwell):
// Gosset `E_8 ∩ E2M1^8` (`2.50 bpw`) Direct-to-`E2M1` Tensor Core GEMM.
//
// Key hardware breakthrough:
// - Each `uint16_t` codeword indexes one of the `65,536` lowest-norm vectors of
//   `E_8 ∩ E2M1^8` (`||v||^2 <= 12`).
// - A `32.04 KiB` compact sign-bucket / parity table in Shared Memory (`smem`)
//   unpacks each `uint16_t` codeword directly into ONE `uint32_t` (`8 × E2M1`
//   nibbles) in integer registers — ZERO FP16/BF16 expansion, ZERO cross-lane
//   shuffles — matching the 8-nibble per-register K-fragment of Blackwell's
//   native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`
//   (`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`) 1-to-1!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace fluxquant4_e8 {

constexpr uint32_t E8_NUM_BUCKETS = 3954u;
constexpr uint32_t E8_DIRECT_OFFSET = E8_NUM_BUCKETS * 16u; // 63,264
constexpr uint32_t E8_NUM_DIRECT = 65536u - E8_DIRECT_OFFSET; // 2,272

constexpr int CTA_THREADS = 128; // 4 warps
constexpr int BM = 64;           // 8 × n8 activation subtiles on B
constexpr int BN = 64;           // 4 warps × m16 weight rows on A
constexpr int BK = 64;           // 1 × k64 OMMA.SF.16864 step

// Unpack one `uint16_t` Gosset `E8 ∩ E2M1^8` codeword directly into `8 × E2M1`
// nibbles (`uint32_t`) using ONLY integer bit operations + `32 KiB` smem tables.
__device__ __forceinline__ uint32_t decode_e8_nvfp4_code(
    uint16_t code,
    const uint32_t* __restrict__ smem_base,
    const uint16_t* __restrict__ smem_meta,
    const uint32_t* __restrict__ smem_direct
) {
    const uint32_t c = static_cast<uint32_t>(code);
    if (c >= E8_DIRECT_OFFSET) {
        return smem_direct[c - E8_DIRECT_OFFSET];
    }
    const uint32_t b = c >> 4;
    const uint32_t sub = c & 15u;
    const uint32_t base = smem_base[b];
    const uint32_t meta = static_cast<uint32_t>(smem_meta[b]);

    uint32_t flip = ((sub & 1u) << 3) << ((meta & 7u) << 2);
    flip |= ((sub & 2u) << 2) << (((meta >> 3) & 7u) << 2);
    flip |= ((sub & 4u) << 1) << (((meta >> 6) & 7u) << 2);
    flip |= (sub & 8u) << (((meta >> 9) & 7u) << 2);
    // Bit 12 of `meta` enables Coset-1 (`D8 + 1/2`) even-sum parity on coordinate 7 (bit 31).
    const uint32_t par = (static_cast<uint32_t>(__popc(sub)) & (meta >> 12)) << 31;
    return base ^ flip ^ par;
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t cvt_f32x8_to_e2m1x8(
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out;
    asm volatile(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(x0), "f"(x1), "f"(x2), "f"(x3),
          "f"(x4), "f"(x5), "f"(x6), "f"(x7));
    return out;
#else
    return 0u;
#endif
}

__device__ __forceinline__ float ue4m3_to_f32_dev(uint32_t b) {
    const uint32_t u = b & 0x7fu;
    if (u == 0x7fu) return 0.0f;
    uint32_t h2;
    const uint16_t pair = static_cast<uint16_t>(u);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
}

} // namespace fluxquant4_e8

// ============================================================================
// Kernel 1: Pre-quantized NVFP4 Activations × 2.50-bpw E8-NVFP4 Weights
//   Y[M, N] = alpha_x * alpha_w * (X_nvfp4[M, K] @ W_e8[N, K]^T)
//   - Places W_e8 on MMA Multiplicand A (m16 per warp -> BN=64 per CTA) so each
//     `uint16_t` codeword is decoded ONCE directly in registers and reused 8x
//     across BM=64 activation rows!
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void e8_nvfp4_gemm_sm121(
    __nv_bfloat16* __restrict__ Y,
    const uint8_t* __restrict__ X_e2m1,        // [M, K / 2]
    const uint8_t* __restrict__ X_ue4m3,       // [M, K / 16]
    const uint16_t* __restrict__ W_codes,      // [N, K / 8]
    const uint8_t* __restrict__ W_ue4m3,       // [N, K / 16]
    const uint32_t* __restrict__ cb_base,      // [3954]
    const uint16_t* __restrict__ cb_meta,      // [3954]
    const uint32_t* __restrict__ cb_direct,    // [2272]
    float alpha_x,
    float alpha_w,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    using namespace fluxquant4_e8;

    __shared__ __align__(16) uint32_t smem_cb_base[E8_NUM_BUCKETS];
    __shared__ __align__(16) uint32_t smem_cb_direct[E8_NUM_DIRECT];
    __shared__ __align__(16) uint16_t smem_cb_meta[E8_NUM_BUCKETS];
    __shared__ __align__(16) uint8_t smem_Xp[BM][BK / 2];    // [64][32] = 2048 B
    __shared__ __align__(16) uint8_t smem_Xs[BM][BK / 16];   // [64][4]  = 256 B

    const uint32_t tid_cta = threadIdx.x;
    for (uint32_t i = tid_cta; i < E8_NUM_BUCKETS; i += CTA_THREADS) {
        smem_cb_base[i] = cb_base[i];
        smem_cb_meta[i] = cb_meta[i];
    }
    for (uint32_t i = tid_cta; i < E8_NUM_DIRECT; i += CTA_THREADS) {
        smem_cb_direct[i] = cb_direct[i];
    }
    __syncthreads();

    const uint32_t cta_m = blockIdx.y * BM;
    const uint32_t cta_n = blockIdx.x * BN;
    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane = tid_cta & 31u;
    const uint32_t group_id = lane >> 2; // 0..7
    const uint32_t sub_tid = lane & 3u;  // 0..3

    const uint32_t warp_n_base = cta_n + warp_id * 16u;
    const uint32_t n_row0 = warp_n_base + group_id;
    const uint32_t n_row1 = n_row0 + 8u;
    const uint32_t n_sfa_row = warp_n_base + group_id + 8u * (lane & 1u);

    // 8 token subtiles (BM = 64 = 8 * 8) x 4 floats/MMA = 32 accumulator registers.
    float acc[8][4];
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    const uint32_t x_row_bytes = K >> 1;
    const uint32_t scale_row_bytes = K >> 4;
    const uint32_t w_code_stride = K >> 3;

    for (uint32_t k_base = 0; k_base < K; k_base += BK) {
        // Cooperatively stage X tile [BM=64, 32B] (128 threads * 16B = 2048B = 1 uint4/thread!)
        {
            const uint32_t xm = tid_cta >> 1;           // 0..63
            const uint32_t xcol16 = (tid_cta & 1u) * 16u; // 0 or 16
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
                        &X_ue4m3[static_cast<size_t>(gm_s) * scale_row_bytes + (k_base >> 4)]
                    );
                }
                *reinterpret_cast<uint32_t*>(&smem_Xs[tid_cta][0]) = xs;
            }
        }
        __syncthreads();

        // Load 4 `uint16_t` Gosset E8 codewords directly into registers & unpack to `uint32_t` E2M1x8!
        const uint32_t code_col0 = (k_base >> 3) + sub_tid;
        const uint32_t code_col1 = code_col0 + 4u;

        const uint16_t c0 = (n_row0 < N) ? W_codes[static_cast<size_t>(n_row0) * w_code_stride + code_col0] : 0u;
        const uint16_t c1 = (n_row1 < N) ? W_codes[static_cast<size_t>(n_row1) * w_code_stride + code_col0] : 0u;
        const uint16_t c2 = (n_row0 < N) ? W_codes[static_cast<size_t>(n_row0) * w_code_stride + code_col1] : 0u;
        const uint16_t c3 = (n_row1 < N) ? W_codes[static_cast<size_t>(n_row1) * w_code_stride + code_col1] : 0u;

        const uint32_t a0 = decode_e8_nvfp4_code(c0, smem_cb_base, smem_cb_meta, smem_cb_direct);
        const uint32_t a1 = decode_e8_nvfp4_code(c1, smem_cb_base, smem_cb_meta, smem_cb_direct);
        const uint32_t a2 = decode_e8_nvfp4_code(c2, smem_cb_base, smem_cb_meta, smem_cb_direct);
        const uint32_t a3 = decode_e8_nvfp4_code(c3, smem_cb_base, smem_cb_meta, smem_cb_direct);

        const uint32_t sfa = (n_sfa_row < N)
            ? *reinterpret_cast<const uint32_t*>(
                  &W_ue4m3[static_cast<size_t>(n_sfa_row) * scale_row_bytes + (k_base >> 4)]
              )
            : 0u;

        const uint32_t b_col_byte = sub_tid * 4u;
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            const uint32_t mr = static_cast<uint32_t>(mt) * 8u + group_id;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_Xp[mr][b_col_byte]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_Xp[mr][b_col_byte + 16u]);
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&smem_Xs[mr][0]);
            mma_nvfp4_m16n8k64(acc[mt], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        __syncthreads();
    }

    // Epilogue: D_mma[n_row (M_mma=16), m_tok (N_mma=8)] -> Y[m_tok, n_row] in BF16.
    const float scale_ab = alpha_x * alpha_w;
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const uint32_t m0 = cta_m + static_cast<uint32_t>(mt) * 8u + sub_tid * 2u;
        const uint32_t m1 = m0 + 1u;
        if (m0 < M && n_row0 < N) {
            Y[static_cast<size_t>(m0) * N + n_row0] = __float2bfloat16_rn(acc[mt][0] * scale_ab);
        }
        if (m1 < M && n_row0 < N) {
            Y[static_cast<size_t>(m1) * N + n_row0] = __float2bfloat16_rn(acc[mt][1] * scale_ab);
        }
        if (m0 < M && n_row1 < N) {
            Y[static_cast<size_t>(m0) * N + n_row1] = __float2bfloat16_rn(acc[mt][2] * scale_ab);
        }
        if (m1 < M && n_row1 < N) {
            Y[static_cast<size_t>(m1) * N + n_row1] = __float2bfloat16_rn(acc[mt][3] * scale_ab);
        }
    }
}

// ============================================================================
// Kernel 2: Fused BF16-Activation On-Chip Quantize + E8-NVFP4 OMMA.SF.16864
//   Quantizes BF16 activations X[M, K] per-16 in smem via hardware `e2m1x2`
//   and feeds directly into `OMMA.SF.16864` with register-decoded E8-NVFP4 W!
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void e8_nvfp4_bf16a_gemm_sm121(
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ X_bf16,  // [M, K]
    const uint16_t* __restrict__ W_codes,      // [N, K / 8]
    const uint8_t* __restrict__ W_ue4m3,       // [N, K / 16]
    const uint32_t* __restrict__ cb_base,      // [3954]
    const uint16_t* __restrict__ cb_meta,      // [3954]
    const uint32_t* __restrict__ cb_direct,    // [2272]
    float alpha_x,
    float alpha_w,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    using namespace fluxquant4_e8;

    __shared__ __align__(16) uint32_t smem_cb_base[E8_NUM_BUCKETS];
    __shared__ __align__(16) uint32_t smem_cb_direct[E8_NUM_DIRECT];
    __shared__ __align__(16) uint16_t smem_cb_meta[E8_NUM_BUCKETS];
    __shared__ __align__(16) uint8_t smem_Xp[32][BK / 2];   // [32][32] = 1024 B
    __shared__ __align__(16) uint8_t smem_Xs[32][BK / 16];  // [32][4]  = 128 B

    const uint32_t tid_cta = threadIdx.x;
    for (uint32_t i = tid_cta; i < E8_NUM_BUCKETS; i += CTA_THREADS) {
        smem_cb_base[i] = cb_base[i];
        smem_cb_meta[i] = cb_meta[i];
    }
    for (uint32_t i = tid_cta; i < E8_NUM_DIRECT; i += CTA_THREADS) {
        smem_cb_direct[i] = cb_direct[i];
    }
    __syncthreads();

    constexpr uint32_t BM_FUSED = 32u;
    const uint32_t cta_m = blockIdx.y * BM_FUSED;
    const uint32_t cta_n = blockIdx.x * BN;
    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane = tid_cta & 31u;
    const uint32_t group_id = lane >> 2;
    const uint32_t sub_tid = lane & 3u;

    const uint32_t warp_n_base = cta_n + warp_id * 16u;
    const uint32_t n_row0 = warp_n_base + group_id;
    const uint32_t n_row1 = n_row0 + 8u;
    const uint32_t n_sfa_row = warp_n_base + group_id + 8u * (lane & 1u);

    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    const uint32_t scale_row_bytes = K >> 4;
    const uint32_t w_code_stride = K >> 3;
    const float inv_alpha_x = (alpha_x > 0.0f) ? (1.0f / alpha_x) : 0.0f;

    for (uint32_t k_base = 0; k_base < K; k_base += BK) {
        // 128 threads = 32 token rows * 4 groups of 16 BF16 elements!
        // Each thread quantizes ONE 16-element BF16 group with zero cross-thread reduction!
        {
            const uint32_t xm = tid_cta >> 2;      // 0..31
            const uint32_t kg = tid_cta & 3u;      // 0..3 (16-element group within BK=64)
            const uint32_t gm = cta_m + xm;
            float vals[16];
            float amax = 0.0f;
            if (gm < M) {
                const uint4* ptr = reinterpret_cast<const uint4*>(
                    &X_bf16[static_cast<size_t>(gm) * K + k_base + kg * 16u]
                );
                const uint4 v0 = ptr[0];
                const uint4 v1 = ptr[1];
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = __bfloat1622float2(b0[i]);
                    const float2 f1 = __bfloat1622float2(b1[i]);
                    vals[2 * i] = f0.x;
                    vals[2 * i + 1] = f0.y;
                    vals[8 + 2 * i] = f1.x;
                    vals[8 + 2 * i + 1] = f1.y;
                }
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    amax = fmaxf(amax, fabsf(vals[i]));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) vals[i] = 0.0f;
            }
            const uint8_t s_byte = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8((amax * (1.0f / 6.0f)) * inv_alpha_x, __NV_SATFINITE, __NV_E4M3)
            ) & 0x7fu;
            const float eff_s = alpha_x * ue4m3_to_f32_dev(s_byte);
            const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

            const uint32_t p0 = cvt_f32x8_to_e2m1x8(
                vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s,
                vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s
            );
            const uint32_t p1 = cvt_f32x8_to_e2m1x8(
                vals[8] * inv_s, vals[9] * inv_s, vals[10] * inv_s, vals[11] * inv_s,
                vals[12] * inv_s, vals[13] * inv_s, vals[14] * inv_s, vals[15] * inv_s
            );
            *reinterpret_cast<uint2*>(&smem_Xp[xm][kg * 8u]) = make_uint2(p0, p1);
            smem_Xs[xm][kg] = s_byte;
        }
        __syncthreads();

        const uint32_t code_col0 = (k_base >> 3) + sub_tid;
        const uint32_t code_col1 = code_col0 + 4u;

        const uint16_t c0 = (n_row0 < N) ? W_codes[static_cast<size_t>(n_row0) * w_code_stride + code_col0] : 0u;
        const uint16_t c1 = (n_row1 < N) ? W_codes[static_cast<size_t>(n_row1) * w_code_stride + code_col0] : 0u;
        const uint16_t c2 = (n_row0 < N) ? W_codes[static_cast<size_t>(n_row0) * w_code_stride + code_col1] : 0u;
        const uint16_t c3 = (n_row1 < N) ? W_codes[static_cast<size_t>(n_row1) * w_code_stride + code_col1] : 0u;

        const uint32_t a0 = decode_e8_nvfp4_code(c0, smem_cb_base, smem_cb_meta, smem_cb_direct);
        const uint32_t a1 = decode_e8_nvfp4_code(c1, smem_cb_base, smem_cb_meta, smem_cb_direct);
        const uint32_t a2 = decode_e8_nvfp4_code(c2, smem_cb_base, smem_cb_meta, smem_cb_direct);
        const uint32_t a3 = decode_e8_nvfp4_code(c3, smem_cb_base, smem_cb_meta, smem_cb_direct);

        const uint32_t sfa = (n_sfa_row < N)
            ? *reinterpret_cast<const uint32_t*>(
                  &W_ue4m3[static_cast<size_t>(n_sfa_row) * scale_row_bytes + (k_base >> 4)]
              )
            : 0u;

        const uint32_t b_col_byte = sub_tid * 4u;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const uint32_t mr = static_cast<uint32_t>(mt) * 8u + group_id;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_Xp[mr][b_col_byte]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_Xp[mr][b_col_byte + 16u]);
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&smem_Xs[mr][0]);
            mma_nvfp4_m16n8k64(acc[mt], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        __syncthreads();
    }

    const float scale_ab = alpha_x * alpha_w;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const uint32_t m0 = cta_m + static_cast<uint32_t>(mt) * 8u + sub_tid * 2u;
        const uint32_t m1 = m0 + 1u;
        if (m0 < M && n_row0 < N) {
            Y[static_cast<size_t>(m0) * N + n_row0] = __float2bfloat16_rn(acc[mt][0] * scale_ab);
        }
        if (m1 < M && n_row0 < N) {
            Y[static_cast<size_t>(m1) * N + n_row0] = __float2bfloat16_rn(acc[mt][1] * scale_ab);
        }
        if (m0 < M && n_row1 < N) {
            Y[static_cast<size_t>(m0) * N + n_row1] = __float2bfloat16_rn(acc[mt][2] * scale_ab);
        }
        if (m1 < M && n_row1 < N) {
            Y[static_cast<size_t>(m1) * N + n_row1] = __float2bfloat16_rn(acc[mt][3] * scale_ab);
        }
    }
}
