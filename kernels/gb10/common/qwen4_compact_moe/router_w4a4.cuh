// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Self-contained Blackwell SM120/SM121a W4A4 NVFP4xNVFP4 MoE Router GEMM + Fused Top-8 Softmax
// for Qwen4-35B-A3B (`E = 256, top_k = 8, H = 2048`), reading linear NVFP4 activations
// (`a_packed [M, K/2]`, `a_scales [M, K/16]`, `a_scale2 [M]`) from either `hc_bm64_mxfp8_w4a4_gate`
// or `qwen4_nvfp4_quant_rows_v32_gate`.

namespace router_w4a4_detail {

__device__ __forceinline__ unsigned int rtr_swz32(unsigned int row, unsigned int ch16) {
    return row * 32u + ((ch16 ^ ((row >> 2) & 1u)) << 4);
}

__device__ __forceinline__ void rtr_cp16(void* dst, const void* src, bool pred) {
    const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void rtr_cp8(void* dst, const void* src, bool pred) {
    const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    const int bytes = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sa), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void rtr_ldsm_x4(unsigned int (&r)[4], const void* smem_ptr) {
    const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(sa));
}

__device__ __forceinline__ void rtr_mma_nvfp4(
    float (&d)[4],
    const unsigned int (&a)[4],
    unsigned int b0,
    unsigned int b1,
    unsigned int sfa,
    unsigned int sfb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

__device__ __forceinline__ unsigned int rtr_bitrev5(unsigned int x) {
    return __brev(x) >> 27;
}

__device__ __forceinline__ void rtr_gemm_bn256_impl(
    const unsigned char* __restrict__ a_packed,
    const unsigned char* __restrict__ a_scales,
    const float* __restrict__ a_scale2,
    const unsigned char* __restrict__ b_packed,
    const unsigned char* __restrict__ b_scales,
    float b_scale2,
    __nv_bfloat16* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    __shared__ __align__(16) unsigned char sA[2][2][64 * 32];
    __shared__ __align__(16) unsigned char sB[2][2][256 * 32];
    __shared__ __align__(16) unsigned char sSA[2][64 * 8];
    __shared__ __align__(16) unsigned char sSB[2][256 * 8];

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int gid = lane >> 2;
    const unsigned int tig = lane & 3u;

    const unsigned int cta_n = blockIdx.x * 256u;
    const unsigned int cta_m = blockIdx.y * 64u;
    if (cta_m >= M || cta_n >= N) return;

    const unsigned int k_half = K >> 1;
    const unsigned int k_grp = K >> 4;
    const unsigned int n_steps = K >> 7;
    if (n_steps == 0u) return;

    auto issue_stage = [&](unsigned int ks, unsigned int sl) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const unsigned int row = static_cast<unsigned int>(rh) * 128u + (tid >> 1);
            const unsigned int ch = tid & 1u;
            const unsigned int gn = cta_n + row;
            const bool ok = gn < N;
            const unsigned char* src = ok
                ? (b_packed + static_cast<unsigned long long>(gn) * k_half + ks * 64u + ch * 16u)
                : b_packed;
            const unsigned int swz = rtr_swz32(row, ch);
            rtr_cp16(&sB[sl][0][swz], src, ok);
            rtr_cp16(&sB[sl][1][swz], src + 32u, ok);
        }
        if (tid < 128u) {
            const unsigned int row = tid >> 1;
            const unsigned int ch = tid & 1u;
            const unsigned int gr = cta_m + row;
            const bool ok = gr < M;
            const unsigned char* src = ok
                ? (a_packed + static_cast<unsigned long long>(gr) * k_half + ks * 64u + ch * 16u)
                : a_packed;
            const unsigned int swz = rtr_swz32(row, ch);
            rtr_cp16(&sA[sl][0][swz], src, ok);
            rtr_cp16(&sA[sl][1][swz], src + 32u, ok);
        } else if (tid < 192u) {
            const unsigned int row = tid - 128u;
            const unsigned int gr = cta_m + row;
            const bool ok = gr < M;
            const unsigned char* src = ok
                ? (a_scales + static_cast<unsigned long long>(gr) * k_grp + ks * 8u)
                : a_scales;
            rtr_cp8(&sSA[sl][row * 8u], src, ok);
        }
        {
            const unsigned int gn = cta_n + tid;
            const bool ok = gn < N;
            const unsigned char* src = ok
                ? (b_scales + static_cast<unsigned long long>(gn) * k_grp + ks * 8u)
                : b_scales;
            rtr_cp8(&sSB[sl][tid * 8u], src, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[2][8][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.0f;

    issue_stage(0u, 0u);

    #pragma unroll 1
    for (unsigned int ks = 0u; ks < n_steps; ++ks) {
        const unsigned int sl = ks & 1u;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (ks + 1u < n_steps) {
            issue_stage(ks + 1u, sl ^ 1u);
        }

        unsigned int t_cur;
        asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(t_cur));
        const unsigned int w_cur = t_cur >> 5;
        const unsigned int l_cur = t_cur & 31u;
        const unsigned int g_cur = l_cur >> 2;
        const unsigned int wm_cur = (w_cur >> 2) * 32u;
        const unsigned int wn_cur = (w_cur & 3u) * 64u;
        const unsigned int b_lane_row = ((l_cur >> 4) & 1u) * 8u + (l_cur & 7u);
        const unsigned int b_lane_ch = (l_cur >> 3) & 1u;
        const unsigned int sa_row0 = wm_cur + g_cur + (l_cur & 1u) * 8u;

        #pragma unroll
        for (unsigned int kh = 0u; kh < 2u; ++kh) {
            unsigned int afr0[4], afr1[4];
            rtr_ldsm_x4(afr0, &sA[sl][kh][rtr_swz32(wm_cur + (l_cur & 15u), l_cur >> 4)]);
            rtr_ldsm_x4(afr1, &sA[sl][kh][rtr_swz32(wm_cur + 16u + (l_cur & 15u), l_cur >> 4)]);
            const unsigned int sfa0 =
                *reinterpret_cast<const unsigned int*>(&sSA[sl][sa_row0 * 8u + kh * 4u]) & 0x7f7f7f7fu;
            const unsigned int sfa1 =
                *reinterpret_cast<const unsigned int*>(&sSA[sl][(sa_row0 + 16u) * 8u + kh * 4u]) & 0x7f7f7f7fu;

            #pragma unroll
            for (unsigned int np = 0u; np < 4u; ++np) {
                const unsigned int n_off = wn_cur + np * 16u;
                unsigned int br[4];
                rtr_ldsm_x4(br, &sB[sl][kh][rtr_swz32(n_off + b_lane_row, b_lane_ch)]);
                const unsigned int sfb0 =
                    *reinterpret_cast<const unsigned int*>(&sSB[sl][(n_off + g_cur) * 8u + kh * 4u]) & 0x7f7f7f7fu;
                const unsigned int sfb1 =
                    *reinterpret_cast<const unsigned int*>(&sSB[sl][(n_off + 8u + g_cur) * 8u + kh * 4u]) & 0x7f7f7f7fu;

                rtr_mma_nvfp4(acc[0][np * 2u + 0u], afr0, br[0], br[1], sfa0, sfb0);
                rtr_mma_nvfp4(acc[0][np * 2u + 1u], afr0, br[2], br[3], sfa0, sfb1);
                rtr_mma_nvfp4(acc[1][np * 2u + 0u], afr1, br[0], br[1], sfa1, sfb0);
                rtr_mma_nvfp4(acc[1][np * 2u + 1u], afr1, br[2], br[3], sfa1, sfb1);
            }
        }
    }

    const unsigned int wm = (wid >> 2) * 32u;
    const unsigned int wn = (wid & 3u) * 64u;
    #pragma unroll
    for (unsigned int r = 0u; r < 2u; ++r) {
        const unsigned int r0 = cta_m + wm + r * 16u + gid;
        const unsigned int r1 = r0 + 8u;
        const bool ok0 = r0 < M;
        const bool ok1 = r1 < M;
        const float sc0 = ok0 ? __fmul_rn(a_scale2[r0], b_scale2) : 0.0f;
        const float sc1 = ok1 ? __fmul_rn(a_scale2[r1], b_scale2) : 0.0f;
        #pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) {
            const unsigned int col = cta_n + wn + j * 8u + tig * 2u;
            if (ok0 && col + 1u < N) {
                const __nv_bfloat162 v0 = __floats2bfloat162_rn(
                    __fmul_rn(acc[r][j][0], sc0), __fmul_rn(acc[r][j][1], sc0));
                *reinterpret_cast<__nv_bfloat162*>(
                    out + static_cast<unsigned long long>(r0) * N + col) = v0;
            }
            if (ok1 && col + 1u < N) {
                const __nv_bfloat162 v1 = __floats2bfloat162_rn(
                    __fmul_rn(acc[r][j][2], sc1), __fmul_rn(acc[r][j][3], sc1));
                *reinterpret_cast<__nv_bfloat162*>(
                    out + static_cast<unsigned long long>(r1) * N + col) = v1;
            }
        }
    }
}

// Single-pass BN=256 (`N = 256`) Blackwell W4A4 Router GEMM + 0-ULP Normalized Top-8 Softmax
// (`qwen4_router_w4a4_topk_256_k8`).
// Eliminates `gate_logits` [M, 256] BF16 global write + global read across all 40 MoE layers,
// producing bit-identical `expert_indices` and `expert_weights` to `qwen4_router_w4a4_gemm` +
// `moe_topk_softmax_batched_w32_e256` (`num_experts = 256, top_k = 8, normalize = 1`).
// Grid: `[div_ceil(M, 64), 1, 1]`, Block: `[256, 1, 1]`.
__device__ __forceinline__ void rtr_topk_256_k8_impl(
    const unsigned char* __restrict__ a_packed,
    const unsigned char* __restrict__ a_scales,
    const float* __restrict__ a_scale2,
    const unsigned char* __restrict__ b_packed,
    const unsigned char* __restrict__ b_scales,
    float b_scale2,
    unsigned int* __restrict__ expert_indices,
    float* __restrict__ expert_weights,
    unsigned int M,
    unsigned int K
) {
    union RouterTopk256Smem {
        struct {
            unsigned char sA[2][2][64 * 32];   //  8,192 B
            unsigned char sB[2][2][256 * 32];  // 32,768 B
            unsigned char sSA[2][64 * 8];      //  1,024 B
            unsigned char sSB[2][256 * 8];     //  4,096 B
        } gemm;                                // 46,080 B
        uint4 logits_v8[64][33];               // 33,792 B (33 uint4 = +4 bank skew, 0 conflicts)
    };
    __shared__ __align__(16) RouterTopk256Smem smem;

    const unsigned int cta_m = blockIdx.x * 64u;
    if (cta_m >= M) return;

    const unsigned int k_half = K >> 1;
    const unsigned int k_grp = K >> 4;
    const unsigned int n_steps = K >> 7;
    if (n_steps == 0u) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int gid = lane >> 2;
    const unsigned int tig = lane & 3u;

    auto issue_stage = [&](unsigned int ks, unsigned int sl) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const unsigned int row = static_cast<unsigned int>(rh) * 128u + (tid >> 1);
            const unsigned int ch = tid & 1u;
            const unsigned char* src =
                b_packed + static_cast<unsigned long long>(row) * k_half + ks * 64u + ch * 16u;
            const unsigned int swz = rtr_swz32(row, ch);
            rtr_cp16(&smem.gemm.sB[sl][0][swz], src, true);
            rtr_cp16(&smem.gemm.sB[sl][1][swz], src + 32u, true);
        }
        if (tid < 128u) {
            const unsigned int row = tid >> 1;
            const unsigned int ch = tid & 1u;
            const unsigned int gr = cta_m + row;
            const bool ok = gr < M;
            const unsigned char* src = ok
                ? (a_packed + static_cast<unsigned long long>(gr) * k_half + ks * 64u + ch * 16u)
                : a_packed;
            const unsigned int swz = rtr_swz32(row, ch);
            rtr_cp16(&smem.gemm.sA[sl][0][swz], src, ok);
            rtr_cp16(&smem.gemm.sA[sl][1][swz], src + 32u, ok);
        } else if (tid < 192u) {
            const unsigned int row = tid - 128u;
            const unsigned int gr = cta_m + row;
            const bool ok = gr < M;
            const unsigned char* src = ok
                ? (a_scales + static_cast<unsigned long long>(gr) * k_grp + ks * 8u)
                : a_scales;
            rtr_cp8(&smem.gemm.sSA[sl][row * 8u], src, ok);
        }
        {
            const unsigned char* src =
                b_scales + static_cast<unsigned long long>(tid) * k_grp + ks * 8u;
            rtr_cp8(&smem.gemm.sSB[sl][tid * 8u], src, true);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[2][8][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.0f;

    issue_stage(0u, 0u);

    #pragma unroll 1
    for (unsigned int ks = 0u; ks < n_steps; ++ks) {
        const unsigned int sl = ks & 1u;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (ks + 1u < n_steps) {
            issue_stage(ks + 1u, sl ^ 1u);
        }

        unsigned int t_cur;
        asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(t_cur));
        const unsigned int w_cur = t_cur >> 5;
        const unsigned int l_cur = t_cur & 31u;
        const unsigned int g_cur = l_cur >> 2;
        const unsigned int wm_cur = (w_cur >> 2) * 32u;
        const unsigned int wn_cur = (w_cur & 3u) * 64u;
        const unsigned int b_lane_row = ((l_cur >> 4) & 1u) * 8u + (l_cur & 7u);
        const unsigned int b_lane_ch = (l_cur >> 3) & 1u;
        const unsigned int sa_row0 = wm_cur + g_cur + (l_cur & 1u) * 8u;

        #pragma unroll
        for (unsigned int kh = 0u; kh < 2u; ++kh) {
            unsigned int afr0[4], afr1[4];
            rtr_ldsm_x4(afr0, &smem.gemm.sA[sl][kh][rtr_swz32(wm_cur + (l_cur & 15u), l_cur >> 4)]);
            rtr_ldsm_x4(afr1, &smem.gemm.sA[sl][kh][rtr_swz32(wm_cur + 16u + (l_cur & 15u), l_cur >> 4)]);
            const unsigned int sfa0 =
                *reinterpret_cast<const unsigned int*>(&smem.gemm.sSA[sl][sa_row0 * 8u + kh * 4u]) & 0x7f7f7f7fu;
            const unsigned int sfa1 =
                *reinterpret_cast<const unsigned int*>(&smem.gemm.sSA[sl][(sa_row0 + 16u) * 8u + kh * 4u]) & 0x7f7f7f7fu;

            #pragma unroll
            for (unsigned int np = 0u; np < 4u; ++np) {
                const unsigned int n_off = wn_cur + np * 16u;
                unsigned int br[4];
                rtr_ldsm_x4(br, &smem.gemm.sB[sl][kh][rtr_swz32(n_off + b_lane_row, b_lane_ch)]);
                const unsigned int sfb0 =
                    *reinterpret_cast<const unsigned int*>(&smem.gemm.sSB[sl][(n_off + g_cur) * 8u + kh * 4u]) & 0x7f7f7f7fu;
                const unsigned int sfb1 =
                    *reinterpret_cast<const unsigned int*>(&smem.gemm.sSB[sl][(n_off + 8u + g_cur) * 8u + kh * 4u]) & 0x7f7f7f7fu;

                rtr_mma_nvfp4(acc[0][np * 2u + 0u], afr0, br[0], br[1], sfa0, sfb0);
                rtr_mma_nvfp4(acc[0][np * 2u + 1u], afr0, br[2], br[3], sfa0, sfb1);
                rtr_mma_nvfp4(acc[1][np * 2u + 0u], afr1, br[0], br[1], sfa1, sfb0);
                rtr_mma_nvfp4(acc[1][np * 2u + 1u], afr1, br[2], br[3], sfa1, sfb1);
            }
        }
    }

    __syncthreads();
    {
        unsigned int* const s_logits_u32 = reinterpret_cast<unsigned int*>(smem.logits_v8);
        constexpr unsigned int kRowStrideU32 = 33u * 4u;
        const unsigned int wm = (wid >> 2) * 32u;
        const unsigned int wn = (wid & 3u) * 64u;
        #pragma unroll
        for (unsigned int r = 0u; r < 2u; ++r) {
            const unsigned int lr0 = wm + r * 16u + gid;
            const unsigned int lr1 = lr0 + 8u;
            const unsigned int gr0 = cta_m + lr0;
            const unsigned int gr1 = cta_m + lr1;
            const float sc0 = (gr0 < M) ? __fmul_rn(a_scale2[gr0], b_scale2) : 0.0f;
            const float sc1 = (gr1 < M) ? __fmul_rn(a_scale2[gr1], b_scale2) : 0.0f;
            #pragma unroll
            for (unsigned int j = 0u; j < 8u; ++j) {
                const unsigned int c_u32 = (wn >> 1) + j * 4u + tig;
                const __nv_bfloat162 v0 = __floats2bfloat162_rn(
                    __fmul_rn(acc[r][j][0], sc0), __fmul_rn(acc[r][j][1], sc0));
                const __nv_bfloat162 v1 = __floats2bfloat162_rn(
                    __fmul_rn(acc[r][j][2], sc1), __fmul_rn(acc[r][j][3], sc1));
                s_logits_u32[lr0 * kRowStrideU32 + c_u32] = *reinterpret_cast<const unsigned int*>(&v0);
                s_logits_u32[lr1 * kRowStrideU32 + c_u32] = *reinterpret_cast<const unsigned int*>(&v1);
            }
        }
    }
    __syncthreads();

    const unsigned int rank_lane = ((lane >> 2) << 5) | (((lane & 1u) << 1) | ((lane & 2u) >> 1));
    constexpr unsigned int kRankImm[8] = {0u, 16u, 8u, 24u, 4u, 20u, 12u, 28u};

    #pragma unroll 1
    for (unsigned int rg = 0u; rg < 8u; ++rg) {
        const unsigned int local_row = rg * 8u + wid;
        const unsigned int token = cta_m + local_row;
        if (token >= M) break;

        float x[8];
        {
            const uint4 w0 = smem.logits_v8[local_row][lane];
            const unsigned int u[4] = {w0.x, w0.y, w0.z, w0.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[2 * i] = __uint_as_float(u[i] << 16);
                x[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
        }

        float global_max = -1e30f;
        float top_val = -1e30f;
        unsigned int top_idx = 0u;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) {
            float bv = -1e30f;
            unsigned int br = 0xffffffffu;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v = x[k];
                const unsigned int r = rank_lane | kRankImm[k];
                if (v > -1e30f && (v > bv || (v == bv && r < br))) {
                    bv = v;
                    br = r;
                }
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
                const unsigned int orr = __shfl_xor_sync(0xffffffffu, br, d);
                if (ov > bv || (ov == bv && orr < br)) {
                    bv = ov;
                    br = orr;
                }
            }
            unsigned int idx, owner, ksel;
            if (br == 0xffffffffu) {
                bv = -1e30f;
                idx = 0u;
                owner = 0u;
                ksel = 0u;
            } else {
                const unsigned int w = br >> 5;
                const unsigned int l = rtr_bitrev5(br & 31u);
                idx = (w << 5) | l;
                owner = idx >> 3;
                ksel = idx & 7u;
            }
            if (lane == owner) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (static_cast<unsigned int>(k) == ksel) x[k] = -1e30f;
                }
            }
            if (t == 0u) global_max = bv;
            if (lane == t) {
                top_val = bv;
                top_idx = idx;
            }
        }

        float ls[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            ls[c] = __expf(x[c] - global_max);
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) ls[c] += __shfl_down_sync(0xffffffffu, ls[c], 2);
        #pragma unroll
        for (int c = 0; c < 8; ++c) ls[c] += __shfl_down_sync(0xffffffffu, ls[c], 1);
        #pragma unroll
        for (int c = 0; c < 4; ++c) ls[c] += ls[c + 4];
        #pragma unroll
        for (int c = 0; c < 2; ++c) ls[c] += ls[c + 2];
        ls[0] += ls[1];

        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += __shfl_sync(0xffffffffu, ls[0], w * 4);
        }
        const float top_exp = (lane < 8u) ? __expf(top_val - global_max) : 0.0f;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) {
            total += __shfl_sync(0xffffffffu, top_exp, t);
        }
        const float softmax_weight = (lane < 8u) ? (top_exp / total) : 0.0f;
        float topk_sum = 0.0f;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) {
            topk_sum += __shfl_sync(0xffffffffu, softmax_weight, t);
        }
        if (lane < 8u) {
            unsigned int* my_indices = expert_indices + static_cast<unsigned long long>(token) * 8ull;
            float* my_weights = expert_weights + static_cast<unsigned long long>(token) * 8ull;
            my_indices[lane] = top_idx;
            my_weights[lane] = softmax_weight / topk_sum;
        }
    }
}

} // namespace router_w4a4_detail

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_router_w4a4_gemm_e256_h2048_i512_k8(
    const unsigned char* __restrict__ a_packed,
    const unsigned char* __restrict__ a_scales,
    const float* __restrict__ a_scale2,
    const unsigned char* __restrict__ b_packed,
    const unsigned char* __restrict__ b_scales,
    float b_scale2,
    __nv_bfloat16* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    router_w4a4_detail::rtr_gemm_bn256_impl(
        a_packed, a_scales, a_scale2, b_packed, b_scales, b_scale2, out, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 1) void qwen4_router_w4a4_topk_256_k8(
    const unsigned char* __restrict__ a_packed,
    const unsigned char* __restrict__ a_scales,
    const float* __restrict__ a_scale2,
    const unsigned char* __restrict__ b_packed,
    const unsigned char* __restrict__ b_scales,
    float b_scale2,
    unsigned int* __restrict__ expert_indices,
    float* __restrict__ expert_weights,
    unsigned int M,
    unsigned int K
) {
    router_w4a4_detail::rtr_topk_256_k8_impl(
        a_packed, a_scales, a_scale2, b_packed, b_scales, b_scale2,
        expert_indices, expert_weights, M, K);
}
