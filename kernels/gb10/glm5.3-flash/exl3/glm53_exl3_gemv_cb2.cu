// SPDX-License-Identifier: AGPL-3.0-only
// Device implementation: ExLlamaV3 MIT, pinned and verified by build.rs.

#include <cuda_fp16.h>
#include <util.h>
#include <util.cuh>
#include <quant/exl3_gemv_kernel.cuh>

namespace {

// Warp-private SMEM-staged GEMV path for K=5 (40 words/tile) and K=6 (48 words/tile),
// where each 16x16 tile exceeds one 32-lane warp register load. Uses the pinned
// ExLlamaV3 `dq_dispatch<bits, cb>`, `mma_ab_h`, and `had_hf_r_128_inner` primitives.
template <int bits, bool c_fp32, int cb, int MMODE, int CFG>
__device__ __forceinline__ void atlas_glm53_exl3_gemv_hi_body(EXL3_GEMM_ARGS)
{
    static_assert(bits == 5 || bits == 6, "hi-bit GEMV body supports 5 and 6 bpw");
    constexpr int WK = CFG == 0 ? 16 : 8;
    constexpr int WARP_NTILES = CFG == 0 ? 2 : 4;
    constexpr int FOLD = CFG == 0 ? 4 : 2;
    constexpr int THREADS = WK * 32;
    constexpr int ROWS = MMODE == 0 ? 1 : EXL3_GEMV_MAX_M;
    constexpr int COLS = WARP_NTILES * 16;
    constexpr int TILE_WORDS = 8 * bits;

    auto grid = cooperative_groups::this_grid();
    {
        int total_warps = size_m * size_k / 128;
        int warps_grid = gridDim.x * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;
        for (; this_warp < total_warps; this_warp += warps_grid)
            had_hf_r_128_inner<true, false>(
                A + this_warp * 128,
                A_had + this_warp * 128,
                suh + (this_warp * 128) % size_k,
                0.088388347648f);
        grid.sync();
        A = A_had;
    }

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int ntiles = size_n / 16;
    const int kslices = size_k / 16;
    const int num_groups = size_n / COLS;

    const int chunk = CEIL_DIVIDE(kslices, WK);
    const int ks0 = warp * chunk;
    const int myn = max(0, min(chunk, kslices - ks0));

    const uint32_t* B32 = (const uint32_t*) B;
    const size_t slice_stride = (size_t) ntiles * TILE_WORDS;
    const half2* A2 = (const half2*) A;
    const half2 hzero = __half2half2(__ushort_as_half(0));

    const int r0 = lane >> 2;
    const size_t a_row0 = (size_t) r0 * (size_k / 2);
    const bool r0_ok = MMODE == 0 ? lane < 4 : r0 < size_m;

    __shared__ float sh_red[WK][ROWS][COLS];
    __shared__ uint32_t sh_stage[WK][WARP_NTILES * TILE_WORDS];

    for (int group = blockIdx.x; group < num_groups; group += gridDim.x)
    {
        const uint32_t* bp = B32 + (size_t) ks0 * slice_stride + (size_t) group * WARP_NTILES * TILE_WORDS;
        FragC_h ch[WARP_NTILES][2] = {};
        float2 acc0[WARP_NTILES][2] = {};

        for (int i = 0; i < myn; ++i)
        {
            const uint32_t* row_p = bp + (size_t) i * slice_stride;
            __syncwarp();
            #pragma unroll
            for (int t = 0; t < WARP_NTILES; ++t)
            {
                const uint32_t* tp = row_p + t * TILE_WORDS;
                sh_stage[warp][t * TILE_WORDS + lane] = __ldcs(tp + lane);
                if (lane < TILE_WORDS - 32)
                    sh_stage[warp][t * TILE_WORDS + 32 + lane] = __ldcs(tp + 32 + lane);
            }
            __syncwarp();

            const size_t a_col = (size_t) (ks0 + i) * 8 + (lane & 3);
            FragB a01, a23;
            a01[0] = r0_ok ? A2[a_row0 + a_col] : hzero;
            a23[0] = r0_ok ? A2[a_row0 + a_col + 4] : hzero;
            a01[1] = hzero;
            a23[1] = hzero;

            #pragma unroll
            for (int t = 0; t < WARP_NTILES; ++t)
            {
                FragB f0, f1;
                dq_dispatch<bits, cb>(&sh_stage[warp][t * TILE_WORDS], lane << 3, f0, f1);
                exl3_gemv_ns::mma_ab_h(a01, a23, f0, ch[t][0]);
                exl3_gemv_ns::mma_ab_h(a01, a23, f1, ch[t][1]);
            }

            if ((i + 1) % FOLD == 0 || i + 1 == myn)
            {
                #pragma unroll
                for (int t = 0; t < WARP_NTILES; ++t)
                    #pragma unroll
                    for (int f = 0; f < 2; ++f)
                    {
                        acc0[t][f].x += __low2float(ch[t][f][0]);
                        acc0[t][f].y += __high2float(ch[t][f][0]);
                        ch[t][f][0] = hzero;
                    }
            }
        }

        {
            const int c0 = 2 * (lane & 3);
            const bool store0 = MMODE == 0 ? lane < 4 : r0 < ROWS;
            const int sr0 = MMODE == 0 ? 0 : r0;
            if (store0)
            {
                #pragma unroll
                for (int t = 0; t < WARP_NTILES; ++t)
                    #pragma unroll
                    for (int f = 0; f < 2; ++f)
                    {
                        const int col = t * 16 + f * 8 + c0;
                        sh_red[warp][sr0][col + 0] = acc0[t][f].x;
                        sh_red[warp][sr0][col + 1] = acc0[t][f].y;
                    }
            }
        }
        __syncthreads();

        const int rows_out = MMODE == 0 ? 1 : min(size_m, ROWS);
        for (int idx = threadIdx.x; idx < COLS * rows_out; idx += THREADS)
        {
            const int r = idx / COLS;
            const int c = idx % COLS;
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < WK; ++j)
                sum += sh_red[j][r][c];
            const int col = group * COLS + c;
            if constexpr (c_fp32) ((float*) C)[(size_t) r * size_n + col] = sum;
            else                  ((half*)  C)[(size_t) r * size_n + col] = __float2half_rn(sum);
        }
        __syncthreads();
    }

    {
        grid.sync();
        int total_warps = size_m * size_n / 128;
        int warps_grid = gridDim.x * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;
        for (; this_warp < total_warps; this_warp += warps_grid)
        {
            if constexpr (c_fp32)
                had_ff_r_128_inner<false, true>(
                    ((const float*) C) + this_warp * 128,
                    ((float*) C) + this_warp * 128,
                    svh + (this_warp * 128) % size_n,
                    0.088388347648f);
            else
                had_hf_r_128_inner<false, true>(
                    ((const half*) C) + this_warp * 128,
                    ((half*) C) + this_warp * 128,
                    svh + (this_warp * 128) % size_n,
                    0.088388347648f);
        }
    }
}

}  // namespace

// Decode verifier specializations: FP16 output, mul1/cb2, rows 2..=8.
// Upstream selects narrow for N <= 8192 and wide for larger outputs.
template __global__ void exl3_gemv_kernel<2, false, 2, 1, 0, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, false, 2, 1, 1, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, false, 2, 1, 0, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, false, 2, 1, 1, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, false, 2, 1, 0, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, false, 2, 1, 1, false>(EXL3_GEMM_ARGS);

// Ordinary-decode specializations: MMODE 0, the upstream m == 1 fast path.
template __global__ void exl3_gemv_kernel<2, false, 2, 0, 0, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, false, 2, 0, 1, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, false, 2, 0, 0, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, false, 2, 0, 1, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, false, 2, 0, 0, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, false, 2, 0, 1, false>(EXL3_GEMM_ARGS);

#define ATLAS_GLM53_EXL3_GEMV_HI_SPEC(BITS, MMODE, CFG)                                      \
    template <>                                                                               \
    __global__ __launch_bounds__((CFG) == 0 ? 512 : 256)                                      \
    void exl3_gemv_kernel<(BITS), false, 2, (MMODE), (CFG), false>(EXL3_GEMM_ARGS)            \
    {                                                                                         \
        atlas_glm53_exl3_gemv_hi_body<(BITS), false, 2, (MMODE), (CFG)>(                      \
            A, B, C, size_m, size_k, size_n, locks, suh, A_had, svh);                         \
    }

ATLAS_GLM53_EXL3_GEMV_HI_SPEC(5, 1, 0)
ATLAS_GLM53_EXL3_GEMV_HI_SPEC(5, 1, 1)
ATLAS_GLM53_EXL3_GEMV_HI_SPEC(6, 1, 0)
ATLAS_GLM53_EXL3_GEMV_HI_SPEC(6, 1, 1)
ATLAS_GLM53_EXL3_GEMV_HI_SPEC(5, 0, 0)
ATLAS_GLM53_EXL3_GEMV_HI_SPEC(5, 0, 1)
ATLAS_GLM53_EXL3_GEMV_HI_SPEC(6, 0, 0)
ATLAS_GLM53_EXL3_GEMV_HI_SPEC(6, 0, 1)

#undef ATLAS_GLM53_EXL3_GEMV_HI_SPEC
