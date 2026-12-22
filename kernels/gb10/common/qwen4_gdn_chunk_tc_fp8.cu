// SPDX-License-Identifier: AGPL-3.0-only
//
// Blackwell sm_120+ / sm_121a FP8 E4M3 Tensor-Core Chunked Gated Delta Rule
// (GDN) prefill kernel (BT = 64, K = 128, V = 128).
//
// Self-contained (zero external includes), __launch_bounds__(128, 2).
// - On-the-fly BF16/FP16 -> FP8 E4M3 quantization via cvt.rn.satfinite.e4m3x2.f32
// - FP8 E4M3 Tensor-Core MMA (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32)
//   with FP32 accumulation for intra-chunk QK^T / KK^T, WY projections, output,
//   and recurrent state update
// - Exact FP32 per-chunk log-decay g prefix sum and unit lower-triangular WY
//   inversion (I + M)^{-1}
// - 46,336 B static shared memory (<= 48 KiB) for 2 CTAs/SM residency

namespace {

constexpr int GDN_FP8_BT = 64;
constexpr int GDN_FP8_K = 128;
constexpr int GDN_FP8_V = 128;
constexpr int GDN_FP8_THREADS = 128;

__device__ __forceinline__ float gdn_fp8_load_16_to_f32(
    unsigned short raw,
    unsigned int input_is_f16
) {
    float out;
    if (input_is_f16) {
        asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(raw));
    } else {
        asm("cvt.f32.bf16 %0, %1;" : "=f"(out) : "h"(raw));
    }
    return out;
}

__device__ __forceinline__ unsigned short gdn_fp8_store_f32_to_16(
    float val,
    unsigned int input_is_f16
) {
    unsigned short out;
    if (input_is_f16) {
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(val));
    } else {
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(val));
    }
    return out;
}

__device__ __forceinline__ unsigned short gdn_fp8_cvt_f32x2_to_e4m3x2(float lo, float hi) {
    unsigned short out;
    // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b places b in low byte and a in high byte.
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ unsigned int gdn_fp8_pack_f32x4_to_e4m3x4(
    float f0,
    float f1,
    float f2,
    float f3
) {
    const unsigned short lo = gdn_fp8_cvt_f32x2_to_e4m3x2(f0, f1);
    const unsigned short hi = gdn_fp8_cvt_f32x2_to_e4m3x2(f2, f3);
    return (static_cast<unsigned int>(hi) << 16) | static_cast<unsigned int>(lo);
}

__device__ __forceinline__ void gdn_fp8_cvt_e4m3x2_to_f32x2(
    unsigned short pair,
    float& lo,
    float& hi
) {
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    const unsigned short h_lo = static_cast<unsigned short>(h2 & 0xffffu);
    const unsigned short h_hi = static_cast<unsigned short>(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(h_lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(h_hi));
}

__device__ __forceinline__ unsigned int gdn_fp8_pack_bytes4(
    unsigned char b0,
    unsigned char b1,
    unsigned char b2,
    unsigned char b3
) {
    return static_cast<unsigned int>(b0)
        | (static_cast<unsigned int>(b1) << 8)
        | (static_cast<unsigned int>(b2) << 16)
        | (static_cast<unsigned int>(b3) << 24);
}

__device__ __forceinline__ void gdn_fp8_mma_m16n8k32(
    float (&d)[4],
    unsigned int a0,
    unsigned int a1,
    unsigned int a2,
    unsigned int a3,
    unsigned int b0,
    unsigned int b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // SM120/SM121a full-rate MXFP8 block-scaled MMA with unit UE8M0 scale (0x7f = 2^0 = 1.0).
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {0, 0}, {%10}, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0x7fu)
    );
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

__device__ __forceinline__ unsigned int gdn_fp8_load_u32(const unsigned char* ptr) {
    return *reinterpret_cast<const unsigned int*>(ptr);
}

__device__ __forceinline__ void gdn_fp8_store_u32(unsigned char* ptr, unsigned int val) {
    *reinterpret_cast<unsigned int*>(ptr) = val;
}

__device__ __forceinline__ void gdn_fp8_store_u16(unsigned char* ptr, unsigned short val) {
    *reinterpret_cast<unsigned short*>(ptr) = val;
}

__device__ __forceinline__ float gdn_fp8_ld_cs_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

struct GdnFp8Smem {
    unsigned char sQ[GDN_FP8_BT][GDN_FP8_K];   // 8,192 B
    unsigned char sK[GDN_FP8_BT][GDN_FP8_K];   // 8,192 B
    unsigned char sV[GDN_FP8_BT][GDN_FP8_V];   // 8,192 B (overwritten with U)
    unsigned char sA[GDN_FP8_BT][GDN_FP8_BT];  // 4,096 B
    union {
        float sT[GDN_FP8_BT][GDN_FP8_BT];      // 16,384 B: exact FP32 WY matrix
        struct {
            unsigned char sTV[GDN_FP8_BT][GDN_FP8_BT];  // 4,096 B
            unsigned char sTW[GDN_FP8_BT][GDN_FP8_BT];  // 4,096 B
            unsigned char sW[GDN_FP8_BT][GDN_FP8_K];    // 8,192 B (also sK_dec_T[128][64])
        } wy;
    } scratch;
    float sG[GDN_FP8_BT];             // 256 B
    float sBeta[GDN_FP8_BT];          // 256 B
    float sExpG[GDN_FP8_BT];          // 256 B
    float sInvExpG[GDN_FP8_BT];       // 256 B
    float sExpLastMinus[GDN_FP8_BT];  // 256 B
};

static_assert(sizeof(GdnFp8Smem) == 46336u, "GdnFp8Smem must stay <= 48 KiB for 2 CTAs/SM");

}  // namespace

extern "C" __global__ __launch_bounds__(GDN_FP8_THREADS, 2) void qwen4_gdn_chunk_tc_fp8_e4m3(
    const unsigned short* __restrict__ qkv,
    const float* __restrict__ gate_in,
    const float* __restrict__ beta_in,
    unsigned short* __restrict__ output,
    float* __restrict__ h_state,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int conv_dim,
    unsigned int input_is_f16
) {
    __shared__ GdnFp8Smem smem;

    const int vh = static_cast<int>(blockIdx.x);
    if (num_tokens == 0u || num_k_heads == 0u || num_v_heads == 0u || vh >= static_cast<int>(num_v_heads)) {
        return;
    }
    const int kh = vh / (static_cast<int>(num_v_heads) / static_cast<int>(num_k_heads));

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;       // 0..3
    const int lane = tid & 31;      // 0..31
    const int gid = lane >> 2;      // 0..7
    const int tig = lane & 3;       // 0..3

    const int k_base_off = static_cast<int>(num_k_heads) * GDN_FP8_K;
    const int v_base_off = 2 * k_base_off;
    const int out_stride = static_cast<int>(num_v_heads) * GDN_FP8_V;
    const int gate_stride =
        (beta_in != nullptr) ? static_cast<int>(num_v_heads) : static_cast<int>(2u * num_v_heads);

    float* const H_head = h_state + static_cast<unsigned long long>(vh) * GDN_FP8_K * GDN_FP8_V;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(GDN_FP8_K));

    #pragma unroll 1
    for (unsigned int t0 = 0u; t0 < num_tokens; t0 += static_cast<unsigned int>(GDN_FP8_BT)) {
        const int rem = static_cast<int>(num_tokens - t0);
        const int n_tok = (rem < GDN_FP8_BT) ? rem : GDN_FP8_BT;

        // ── 1. Load Q, K, V (BF16/FP16) with on-the-fly FP8 E4M3 quantization ──
        // 64 rows * 128 cols = 2,048 quads of 4 elements = 16 quads/thread.
        #pragma unroll 1
        for (int q = 0; q < 16; ++q) {
            const int quad_idx = tid + q * GDN_FP8_THREADS;
            const int r = quad_idx >> 5;           // 0..63
            const int c4 = (quad_idx & 31) << 2;   // 0, 4, ..., 124
            if (r < n_tok) {
                const unsigned long long row_off =
                    static_cast<unsigned long long>(t0 + static_cast<unsigned int>(r)) * conv_dim;
                const unsigned short* pq = qkv + row_off + kh * GDN_FP8_K + c4;
                const unsigned short* pk = qkv + row_off + k_base_off + kh * GDN_FP8_K + c4;
                const unsigned short* pv = qkv + row_off + v_base_off + vh * GDN_FP8_V + c4;

                const unsigned int q_fp8 = gdn_fp8_pack_f32x4_to_e4m3x4(
                    gdn_fp8_load_16_to_f32(pq[0], input_is_f16),
                    gdn_fp8_load_16_to_f32(pq[1], input_is_f16),
                    gdn_fp8_load_16_to_f32(pq[2], input_is_f16),
                    gdn_fp8_load_16_to_f32(pq[3], input_is_f16)
                );
                const unsigned int k_fp8 = gdn_fp8_pack_f32x4_to_e4m3x4(
                    gdn_fp8_load_16_to_f32(pk[0], input_is_f16),
                    gdn_fp8_load_16_to_f32(pk[1], input_is_f16),
                    gdn_fp8_load_16_to_f32(pk[2], input_is_f16),
                    gdn_fp8_load_16_to_f32(pk[3], input_is_f16)
                );
                const unsigned int v_fp8 = gdn_fp8_pack_f32x4_to_e4m3x4(
                    gdn_fp8_load_16_to_f32(pv[0], input_is_f16),
                    gdn_fp8_load_16_to_f32(pv[1], input_is_f16),
                    gdn_fp8_load_16_to_f32(pv[2], input_is_f16),
                    gdn_fp8_load_16_to_f32(pv[3], input_is_f16)
                );
                gdn_fp8_store_u32(&smem.sQ[r][c4], q_fp8);
                gdn_fp8_store_u32(&smem.sK[r][c4], k_fp8);
                gdn_fp8_store_u32(&smem.sV[r][c4], v_fp8);
            } else {
                gdn_fp8_store_u32(&smem.sQ[r][c4], 0u);
                gdn_fp8_store_u32(&smem.sK[r][c4], 0u);
                gdn_fp8_store_u32(&smem.sV[r][c4], 0u);
            }
        }

        // Load per-token decay gate g and beta.
        if (tid < GDN_FP8_BT) {
            float lg = 0.0f;
            float bt = 0.0f;
            if (tid < n_tok) {
                const unsigned long long r_idx =
                    static_cast<unsigned long long>(t0 + static_cast<unsigned int>(tid)) * gate_stride + vh;
                const float g = fminf(fmaxf(gdn_fp8_ld_cs_f32(&gate_in[r_idx]), 1e-20f), 1.0f);
                lg = __logf(g);
                bt = (beta_in != nullptr)
                         ? gdn_fp8_ld_cs_f32(&beta_in[r_idx])
                         : gdn_fp8_ld_cs_f32(&gate_in[r_idx + num_v_heads]);
            }
            smem.sG[tid] = lg;
            smem.sBeta[tid] = bt;
        }
        __syncthreads();

        // Prefix sum cumulative log-decay G[0..63] via warp 0.
        if (wid == 0) {
            float x0 = smem.sG[lane];
            float x1 = smem.sG[lane + 32];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float u0 = __shfl_up_sync(0xffffffffu, x0, off);
                const float u1 = __shfl_up_sync(0xffffffffu, x1, off);
                if (lane >= off) {
                    x0 += u0;
                    x1 += u1;
                }
            }
            const float sum_lo = __shfl_sync(0xffffffffu, x0, 31);
            x1 += sum_lo;
            smem.sG[lane] = x0;
            smem.sG[lane + 32] = x1;
            smem.sExpG[lane] = __expf(x0);
            smem.sExpG[lane + 32] = __expf(x1);
            smem.sInvExpG[lane] = __expf(-x0);
            smem.sInvExpG[lane + 32] = __expf(-x1);
        }
        __syncthreads();

        if (tid < GDN_FP8_BT) {
            const float g_last = smem.sG[n_tok - 1];
            smem.sExpLastMinus[tid] = (tid < n_tok) ? __expf(g_last - smem.sG[tid]) : 0.0f;
        }
        __syncthreads();

        // ── 2. Intra-chunk KK^T -> sT (FP32) and QK^T -> sA (FP8 E4M3) ──
        // Warp wid owns rows [16*wid .. 16*wid+15].
        {
            const int m0 = wid * 16;
            const int row0 = m0 + gid;
            const int row1 = row0 + 8;
            const bool fast_exp = (smem.sG[n_tok - 1] > -40.0f);
            const float b_r0 = smem.sBeta[row0];
            const float b_r1 = smem.sBeta[row1];
            const float g_r0 = smem.sG[row0];
            const float g_r1 = smem.sG[row1];
            const float eg_r0 = smem.sExpG[row0];
            const float eg_r1 = smem.sExpG[row1];

            #pragma unroll 1
            for (int n_tile = 0; n_tile < 8; ++n_tile) {
                const int n0 = n_tile * 8;
                const int col0 = n0 + tig * 2;
                const int col1 = col0 + 1;

                if (n0 > m0 + 15) {
                    smem.scratch.sT[row0][col0] = 0.0f;
                    smem.scratch.sT[row0][col1] = 0.0f;
                    smem.scratch.sT[row1][col0] = 0.0f;
                    smem.scratch.sT[row1][col1] = 0.0f;
                    gdn_fp8_store_u16(&smem.sA[row0][col0], 0u);
                    gdn_fp8_store_u16(&smem.sA[row1][col0], 0u);
                    continue;
                }

                float acc_kk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc_qk[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                #pragma unroll
                for (int k0 = 0; k0 < GDN_FP8_K; k0 += 32) {
                    const int k_lo = k0 + tig * 4;
                    const int k_hi = k_lo + 16;

                    const unsigned int b0 = gdn_fp8_load_u32(&smem.sK[n0 + gid][k_lo]);
                    const unsigned int b1 = gdn_fp8_load_u32(&smem.sK[n0 + gid][k_hi]);

                    const unsigned int ak0 = gdn_fp8_load_u32(&smem.sK[row0][k_lo]);
                    const unsigned int ak1 = gdn_fp8_load_u32(&smem.sK[row1][k_lo]);
                    const unsigned int ak2 = gdn_fp8_load_u32(&smem.sK[row0][k_hi]);
                    const unsigned int ak3 = gdn_fp8_load_u32(&smem.sK[row1][k_hi]);
                    gdn_fp8_mma_m16n8k32(acc_kk, ak0, ak1, ak2, ak3, b0, b1);

                    const unsigned int aq0 = gdn_fp8_load_u32(&smem.sQ[row0][k_lo]);
                    const unsigned int aq1 = gdn_fp8_load_u32(&smem.sQ[row1][k_lo]);
                    const unsigned int aq2 = gdn_fp8_load_u32(&smem.sQ[row0][k_hi]);
                    const unsigned int aq3 = gdn_fp8_load_u32(&smem.sQ[row1][k_hi]);
                    gdn_fp8_mma_m16n8k32(acc_qk, aq0, aq1, aq2, aq3, b0, b1);
                }

                const float d00 = fast_exp ? (eg_r0 * smem.sInvExpG[col0]) : __expf(g_r0 - smem.sG[col0]);
                const float d01 = fast_exp ? (eg_r0 * smem.sInvExpG[col1]) : __expf(g_r0 - smem.sG[col1]);
                const float d10 = fast_exp ? (eg_r1 * smem.sInvExpG[col0]) : __expf(g_r1 - smem.sG[col0]);
                const float d11 = fast_exp ? (eg_r1 * smem.sInvExpG[col1]) : __expf(g_r1 - smem.sG[col1]);

                smem.scratch.sT[row0][col0] = (row0 > col0) ? (b_r0 * d00 * acc_kk[0]) : 0.0f;
                smem.scratch.sT[row0][col1] = (row0 > col1) ? (b_r0 * d01 * acc_kk[1]) : 0.0f;
                smem.scratch.sT[row1][col0] = (row1 > col0) ? (b_r1 * d10 * acc_kk[2]) : 0.0f;
                smem.scratch.sT[row1][col1] = (row1 > col1) ? (b_r1 * d11 * acc_kk[3]) : 0.0f;

                const float a00 = (row0 >= col0) ? (acc_qk[0] * d00) : 0.0f;
                const float a01 = (row0 >= col1) ? (acc_qk[1] * d01) : 0.0f;
                const float a10 = (row1 >= col0) ? (acc_qk[2] * d10) : 0.0f;
                const float a11 = (row1 >= col1) ? (acc_qk[3] * d11) : 0.0f;
                gdn_fp8_store_u16(&smem.sA[row0][col0], gdn_fp8_cvt_f32x2_to_e4m3x2(a00, a01));
                gdn_fp8_store_u16(&smem.sA[row1][col0], gdn_fp8_cvt_f32x2_to_e4m3x2(a10, a11));
            }
        }
        __syncthreads();

        // ── 3. Exact FP32 forward-substitution inversion T = (I + M)^{-1} in sT ──
        if (tid == 0) {
            smem.scratch.sT[0][0] = 1.0f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 1; r < GDN_FP8_BT; ++r) {
            float val = 0.0f;
            if (tid < r) {
                float sum = 0.0f;
                #pragma unroll 1
                for (int k = tid; k < r; ++k) {
                    sum = __fmaf_rn(smem.scratch.sT[r][k], smem.scratch.sT[k][tid], sum);
                }
                val = -sum;
            } else if (tid == r) {
                val = 1.0f;
            }
            __syncthreads();
            if (tid <= r) {
                smem.scratch.sT[r][tid] = val;
            }
            __syncthreads();
        }

        // Convert FP32 sT -> FP8 E4M3 sTV (T * diag(beta)) and sTW (T * diag(beta * exp(G)))
        // into the first half of the scratch union via register buffering.
        {
            const int row = tid >> 1;          // 0..63
            const int c_half = (tid & 1) * 32; // 0 or 32
            unsigned int tv_pack[8];
            unsigned int tw_pack[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int c = c_half + q * 4;
                const float t0_v = smem.scratch.sT[row][c + 0];
                const float t1_v = smem.scratch.sT[row][c + 1];
                const float t2_v = smem.scratch.sT[row][c + 2];
                const float t3_v = smem.scratch.sT[row][c + 3];

                const float b0_v = smem.sBeta[c + 0];
                const float b1_v = smem.sBeta[c + 1];
                const float b2_v = smem.sBeta[c + 2];
                const float b3_v = smem.sBeta[c + 3];

                tv_pack[q] = gdn_fp8_pack_f32x4_to_e4m3x4(
                    t0_v * b0_v,
                    t1_v * b1_v,
                    t2_v * b2_v,
                    t3_v * b3_v
                );
                tw_pack[q] = gdn_fp8_pack_f32x4_to_e4m3x4(
                    t0_v * b0_v * smem.sExpG[c + 0],
                    t1_v * b1_v * smem.sExpG[c + 1],
                    t2_v * b2_v * smem.sExpG[c + 2],
                    t3_v * b3_v * smem.sExpG[c + 3]
                );
            }
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int c = c_half + q * 4;
                gdn_fp8_store_u32(&smem.scratch.wy.sTV[row][c], tv_pack[q]);
                gdn_fp8_store_u32(&smem.scratch.wy.sTW[row][c], tw_pack[q]);
            }
        }
        __syncthreads();

        // ── 4. Compute W[64][128] = sTW[64][64] @ sK[64][128] -> sW (FP8 E4M3) ──
        {
            const int m0 = wid * 16;
            const int row0 = m0 + gid;
            const int row1 = row0 + 8;

            #pragma unroll 1
            for (int n_tile = 0; n_tile < 16; ++n_tile) {
                const int n0 = n_tile * 8;
                float w_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                #pragma unroll
                for (int k0 = 0; k0 < GDN_FP8_BT; k0 += 32) {
                    if (k0 <= m0 + 15) {
                        const int k_lo = k0 + tig * 4;
                        const int k_hi = k_lo + 16;
                        const unsigned int a0 = gdn_fp8_load_u32(&smem.scratch.wy.sTW[row0][k_lo]);
                        const unsigned int a1 = gdn_fp8_load_u32(&smem.scratch.wy.sTW[row1][k_lo]);
                        const unsigned int a2 = gdn_fp8_load_u32(&smem.scratch.wy.sTW[row0][k_hi]);
                        const unsigned int a3 = gdn_fp8_load_u32(&smem.scratch.wy.sTW[row1][k_hi]);

                        const int col = n0 + gid;
                        const unsigned int b0 = gdn_fp8_pack_bytes4(
                            smem.sK[k_lo + 0][col],
                            smem.sK[k_lo + 1][col],
                            smem.sK[k_lo + 2][col],
                            smem.sK[k_lo + 3][col]
                        );
                        const unsigned int b1 = gdn_fp8_pack_bytes4(
                            smem.sK[k_hi + 0][col],
                            smem.sK[k_hi + 1][col],
                            smem.sK[k_hi + 2][col],
                            smem.sK[k_hi + 3][col]
                        );
                        gdn_fp8_mma_m16n8k32(w_acc, a0, a1, a2, a3, b0, b1);
                    }
                }

                const int c0 = n0 + tig * 2;
                gdn_fp8_store_u16(
                    &smem.scratch.wy.sW[row0][c0],
                    gdn_fp8_cvt_f32x2_to_e4m3x2(w_acc[0], w_acc[1])
                );
                gdn_fp8_store_u16(
                    &smem.scratch.wy.sW[row1][c0],
                    gdn_fp8_cvt_f32x2_to_e4m3x2(w_acc[2], w_acc[3])
                );
            }
        }
        __syncthreads();

        // ── 5. Compute U[64][128] = sTV @ sV - sW @ H -> overwrite sV (FP8 E4M3) ──
        // Warp wid owns V columns [32*wid .. 32*wid+31] (4 tiles of 8 cols).
        {
            const int v_base = wid * 32;
            #pragma unroll 1
            for (int nt = 0; nt < 4; ++nt) {
                const int n0 = v_base + nt * 8;
                const int col = n0 + gid;

                float u_acc[4][4];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    u_acc[m][0] = 0.0f;
                    u_acc[m][1] = 0.0f;
                    u_acc[m][2] = 0.0f;
                    u_acc[m][3] = 0.0f;
                }

                // Part 5A: sTV @ sV
                #pragma unroll
                for (int k0 = 0; k0 < GDN_FP8_BT; k0 += 32) {
                    const int k_lo = k0 + tig * 4;
                    const int k_hi = k_lo + 16;
                    const unsigned int b0 = gdn_fp8_pack_bytes4(
                        smem.sV[k_lo + 0][col],
                        smem.sV[k_lo + 1][col],
                        smem.sV[k_lo + 2][col],
                        smem.sV[k_lo + 3][col]
                    );
                    const unsigned int b1 = gdn_fp8_pack_bytes4(
                        smem.sV[k_hi + 0][col],
                        smem.sV[k_hi + 1][col],
                        smem.sV[k_hi + 2][col],
                        smem.sV[k_hi + 3][col]
                    );
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m * 16 + 15 >= k0) {
                            const int r0 = m * 16 + gid;
                            const int r1 = r0 + 8;
                            const unsigned int a0 = gdn_fp8_load_u32(&smem.scratch.wy.sTV[r0][k_lo]);
                            const unsigned int a1 = gdn_fp8_load_u32(&smem.scratch.wy.sTV[r1][k_lo]);
                            const unsigned int a2 = gdn_fp8_load_u32(&smem.scratch.wy.sTV[r0][k_hi]);
                            const unsigned int a3 = gdn_fp8_load_u32(&smem.scratch.wy.sTV[r1][k_hi]);
                            gdn_fp8_mma_m16n8k32(u_acc[m], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }

                // Negate so we accumulate (-sTV @ sV + sW @ H), then negate on store.
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    u_acc[m][0] = -u_acc[m][0];
                    u_acc[m][1] = -u_acc[m][1];
                    u_acc[m][2] = -u_acc[m][2];
                    u_acc[m][3] = -u_acc[m][3];
                }

                // Part 5B: + sW @ H (on-the-fly FP32 H -> FP8 E4M3 quantization)
                #pragma unroll
                for (int k0 = 0; k0 < GDN_FP8_K; k0 += 32) {
                    const int k_lo = k0 + tig * 4;
                    const int k_hi = k_lo + 16;
                    const unsigned int b0 = gdn_fp8_pack_f32x4_to_e4m3x4(
                        H_head[(k_lo + 0) * GDN_FP8_V + col],
                        H_head[(k_lo + 1) * GDN_FP8_V + col],
                        H_head[(k_lo + 2) * GDN_FP8_V + col],
                        H_head[(k_lo + 3) * GDN_FP8_V + col]
                    );
                    const unsigned int b1 = gdn_fp8_pack_f32x4_to_e4m3x4(
                        H_head[(k_hi + 0) * GDN_FP8_V + col],
                        H_head[(k_hi + 1) * GDN_FP8_V + col],
                        H_head[(k_hi + 2) * GDN_FP8_V + col],
                        H_head[(k_hi + 3) * GDN_FP8_V + col]
                    );
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int r0 = m * 16 + gid;
                        const int r1 = r0 + 8;
                        const unsigned int a0 = gdn_fp8_load_u32(&smem.scratch.wy.sW[r0][k_lo]);
                        const unsigned int a1 = gdn_fp8_load_u32(&smem.scratch.wy.sW[r1][k_lo]);
                        const unsigned int a2 = gdn_fp8_load_u32(&smem.scratch.wy.sW[r0][k_hi]);
                        const unsigned int a3 = gdn_fp8_load_u32(&smem.scratch.wy.sW[r1][k_hi]);
                        gdn_fp8_mma_m16n8k32(u_acc[m], a0, a1, a2, a3, b0, b1);
                    }
                }

                __syncwarp();
                const int c0 = n0 + tig * 2;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r0 = m * 16 + gid;
                    const int r1 = r0 + 8;
                    gdn_fp8_store_u16(
                        &smem.sV[r0][c0],
                        gdn_fp8_cvt_f32x2_to_e4m3x2(-u_acc[m][0], -u_acc[m][1])
                    );
                    gdn_fp8_store_u16(
                        &smem.sV[r1][c0],
                        gdn_fp8_cvt_f32x2_to_e4m3x2(-u_acc[m][2], -u_acc[m][3])
                    );
                }
            }
        }
        __syncthreads();

        // ── 6. Compute O = diag(exp(G)/sqrt(D)) * (sQ @ H) + sA @ U -> output ──
        {
            const int v_base = wid * 32;
            #pragma unroll 1
            for (int nt = 0; nt < 4; ++nt) {
                const int n0 = v_base + nt * 8;
                const int col = n0 + gid;

                float o_acc[4][4];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    o_acc[m][0] = 0.0f;
                    o_acc[m][1] = 0.0f;
                    o_acc[m][2] = 0.0f;
                    o_acc[m][3] = 0.0f;
                }

                // Part 6A: sQ @ H
                #pragma unroll
                for (int k0 = 0; k0 < GDN_FP8_K; k0 += 32) {
                    const int k_lo = k0 + tig * 4;
                    const int k_hi = k_lo + 16;
                    const unsigned int b0 = gdn_fp8_pack_f32x4_to_e4m3x4(
                        H_head[(k_lo + 0) * GDN_FP8_V + col],
                        H_head[(k_lo + 1) * GDN_FP8_V + col],
                        H_head[(k_lo + 2) * GDN_FP8_V + col],
                        H_head[(k_lo + 3) * GDN_FP8_V + col]
                    );
                    const unsigned int b1 = gdn_fp8_pack_f32x4_to_e4m3x4(
                        H_head[(k_hi + 0) * GDN_FP8_V + col],
                        H_head[(k_hi + 1) * GDN_FP8_V + col],
                        H_head[(k_hi + 2) * GDN_FP8_V + col],
                        H_head[(k_hi + 3) * GDN_FP8_V + col]
                    );
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int r0 = m * 16 + gid;
                        const int r1 = r0 + 8;
                        const unsigned int a0 = gdn_fp8_load_u32(&smem.sQ[r0][k_lo]);
                        const unsigned int a1 = gdn_fp8_load_u32(&smem.sQ[r1][k_lo]);
                        const unsigned int a2 = gdn_fp8_load_u32(&smem.sQ[r0][k_hi]);
                        const unsigned int a3 = gdn_fp8_load_u32(&smem.sQ[r1][k_hi]);
                        gdn_fp8_mma_m16n8k32(o_acc[m], a0, a1, a2, a3, b0, b1);
                    }
                }

                // Apply per-token decay before adding unscaled intra-chunk sA @ U.
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float sc0 = smem.sExpG[m * 16 + gid];
                    const float sc1 = smem.sExpG[m * 16 + gid + 8];
                    o_acc[m][0] *= sc0;
                    o_acc[m][1] *= sc0;
                    o_acc[m][2] *= sc1;
                    o_acc[m][3] *= sc1;
                }

                // Part 6B: + sA @ U (U resides in smem.sV)
                #pragma unroll
                for (int k0 = 0; k0 < GDN_FP8_BT; k0 += 32) {
                    const int k_lo = k0 + tig * 4;
                    const int k_hi = k_lo + 16;
                    const unsigned int b0 = gdn_fp8_pack_bytes4(
                        smem.sV[k_lo + 0][col],
                        smem.sV[k_lo + 1][col],
                        smem.sV[k_lo + 2][col],
                        smem.sV[k_lo + 3][col]
                    );
                    const unsigned int b1 = gdn_fp8_pack_bytes4(
                        smem.sV[k_hi + 0][col],
                        smem.sV[k_hi + 1][col],
                        smem.sV[k_hi + 2][col],
                        smem.sV[k_hi + 3][col]
                    );
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m * 16 + 15 >= k0) {
                            const int r0 = m * 16 + gid;
                            const int r1 = r0 + 8;
                            const unsigned int a0 = gdn_fp8_load_u32(&smem.sA[r0][k_lo]);
                            const unsigned int a1 = gdn_fp8_load_u32(&smem.sA[r1][k_lo]);
                            const unsigned int a2 = gdn_fp8_load_u32(&smem.sA[r0][k_hi]);
                            const unsigned int a3 = gdn_fp8_load_u32(&smem.sA[r1][k_hi]);
                            gdn_fp8_mma_m16n8k32(o_acc[m], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }

                // Apply 1/sqrt(K) scaling in FP32 and store O to global output in matching 16-bit dtype.
                const int c0 = n0 + tig * 2;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r0 = m * 16 + gid;
                    const int r1 = r0 + 8;
                    if (r0 < n_tok) {
                        unsigned short* out_r0 =
                            output + static_cast<unsigned long long>(t0 + static_cast<unsigned int>(r0)) * out_stride
                            + vh * GDN_FP8_V + c0;
                        out_r0[0] = gdn_fp8_store_f32_to_16(o_acc[m][0] * inv_sqrt_d, input_is_f16);
                        out_r0[1] = gdn_fp8_store_f32_to_16(o_acc[m][1] * inv_sqrt_d, input_is_f16);
                    }
                    if (r1 < n_tok) {
                        unsigned short* out_r1 =
                            output + static_cast<unsigned long long>(t0 + static_cast<unsigned int>(r1)) * out_stride
                            + vh * GDN_FP8_V + c0;
                        out_r1[0] = gdn_fp8_store_f32_to_16(o_acc[m][2] * inv_sqrt_d, input_is_f16);
                        out_r1[1] = gdn_fp8_store_f32_to_16(o_acc[m][3] * inv_sqrt_d, input_is_f16);
                    }
                }
            }
        }
        __syncthreads();

        // ── 7. State update: H_new = exp(g_last) * H_old + K_dec^T @ U ──
        // Transpose & decay-scale sK[64][128] -> sK_dec_T[128][64] inside dead smem.scratch.wy.sW.
        unsigned char (*const sK_dec_T)[GDN_FP8_BT] =
            reinterpret_cast<unsigned char (*)[GDN_FP8_BT]>(&smem.scratch.wy.sW[0][0]);
        #pragma unroll 1
        for (int it = 0; it < 32; ++it) {
            const int pair_idx = tid + it * GDN_FP8_THREADS;  // 0..4095
            const int r = pair_idx >> 6;                      // 0..63 (token)
            const int k2 = (pair_idx & 63) << 1;              // 0, 2, ..., 126
            const unsigned short k_pair = *reinterpret_cast<const unsigned short*>(&smem.sK[r][k2]);
            float kf0, kf1;
            gdn_fp8_cvt_e4m3x2_to_f32x2(k_pair, kf0, kf1);
            const float sc = smem.sExpLastMinus[r];
            const unsigned short q_pair = gdn_fp8_cvt_f32x2_to_e4m3x2(kf0 * sc, kf1 * sc);
            sK_dec_T[k2 + 0][r] = static_cast<unsigned char>(q_pair & 0xffu);
            sK_dec_T[k2 + 1][r] = static_cast<unsigned char>(q_pair >> 8);
        }
        __syncthreads();

        {
            const float decay = smem.sExpG[n_tok - 1];
            const int v_base = wid * 32;
            #pragma unroll 1
            for (int nt = 0; nt < 4; ++nt) {
                const int n0 = v_base + nt * 8;
                const int col = n0 + gid;
                const int c0 = n0 + tig * 2;

                #pragma unroll 1
                for (int ks = 0; ks < 8; ++ks) {
                    const int r0 = ks * 16 + gid;
                    const int r1 = r0 + 8;

                    float h_acc[4];
                    h_acc[0] = H_head[r0 * GDN_FP8_V + c0 + 0] * decay;
                    h_acc[1] = H_head[r0 * GDN_FP8_V + c0 + 1] * decay;
                    h_acc[2] = H_head[r1 * GDN_FP8_V + c0 + 0] * decay;
                    h_acc[3] = H_head[r1 * GDN_FP8_V + c0 + 1] * decay;

                    #pragma unroll
                    for (int k0 = 0; k0 < GDN_FP8_BT; k0 += 32) {
                        const int k_lo = k0 + tig * 4;
                        const int k_hi = k_lo + 16;
                        const unsigned int a0 = gdn_fp8_load_u32(&sK_dec_T[r0][k_lo]);
                        const unsigned int a1 = gdn_fp8_load_u32(&sK_dec_T[r1][k_lo]);
                        const unsigned int a2 = gdn_fp8_load_u32(&sK_dec_T[r0][k_hi]);
                        const unsigned int a3 = gdn_fp8_load_u32(&sK_dec_T[r1][k_hi]);

                        const unsigned int b0 = gdn_fp8_pack_bytes4(
                            smem.sV[k_lo + 0][col],
                            smem.sV[k_lo + 1][col],
                            smem.sV[k_lo + 2][col],
                            smem.sV[k_lo + 3][col]
                        );
                        const unsigned int b1 = gdn_fp8_pack_bytes4(
                            smem.sV[k_hi + 0][col],
                            smem.sV[k_hi + 1][col],
                            smem.sV[k_hi + 2][col],
                            smem.sV[k_hi + 3][col]
                        );
                        gdn_fp8_mma_m16n8k32(h_acc, a0, a1, a2, a3, b0, b1);
                    }

                    H_head[r0 * GDN_FP8_V + c0 + 0] = h_acc[0];
                    H_head[r0 * GDN_FP8_V + c0 + 1] = h_acc[1];
                    H_head[r1 * GDN_FP8_V + c0 + 0] = h_acc[2];
                    H_head[r1 * GDN_FP8_V + c0 + 1] = h_acc[3];
                }
            }
        }
        __syncthreads();
    }
}
