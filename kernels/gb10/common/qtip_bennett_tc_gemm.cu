// SPDX-License-Identifier: AGPL-3.0-only
//
// Warp-Parallel Tensor-Core Bennett-LUT GEMM for Blackwell sm_121a / sm_120a (M <= 16):
//   - Targets DSpark16 verify (M = 2..16) and C = 8 concurrent decode.
//   - Loads 32-byte per-layer Bennett codebook into `__shared__ __nv_bfloat16 sLut[16]`.
//   - 4-warp (128-thread) CTA over a 16x8 output tile with warp-private K-sliced SMEM:
//       * Each warp independently streams K-tiles of 64 (`step = wid, wid+4, ...`) into its
//         private bank-conflict-free SMEM slices `smem_A[wid][16][72]` and `smem_B[wid][8][72]`
//         with zero CTA barriers inside the K-loop (`__syncwarp()` only).
//       * Executes `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` accumulating FP32.
//       * Single epilogue CTA reduction across the 4 warps -> BF16 `[M, N]` output.
//   - Self-contained sm_121a kernels with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace qtip_bennett_tc {

constexpr unsigned int BM = 16u;
constexpr unsigned int BN = 8u;
constexpr unsigned int BK = 64u;
constexpr unsigned int PAD = 8u;
constexpr unsigned int STRIDE = BK + PAD; // 72 BF16 = 144 B (bank-conflict-free)
constexpr unsigned int NUM_WARPS = 4u;

__device__ __forceinline__ void load_x_tile(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16 (&smem_A)[BM][STRIDE],
    unsigned int m_block,
    unsigned int k_base,
    unsigned int M,
    unsigned int K,
    unsigned int lane
) {
    // 16 rows x 8 uint4 (8 BF16 each) = 128 uint4 loads across 32 lanes (4/lane).
    const unsigned int col8 = lane & 7u;
    const unsigned int r0 = lane >> 3; // 0..3
    const unsigned int gk = k_base + (col8 << 3);

    #pragma unroll
    for (unsigned int iter = 0u; iter < 4u; ++iter) {
        const unsigned int r = r0 + (iter << 2);
        const unsigned int gm = m_block + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gm < M && gk < K) {
            v = *reinterpret_cast<const uint4*>(
                X + static_cast<unsigned long long>(gm) * K + gk
            );
        }
        *reinterpret_cast<uint4*>(&smem_A[r][col8 << 3]) = v;
    }
}

__device__ __forceinline__ void load_x_tile_grouped(
    const __nv_bfloat16* __restrict__ X,
    const int32_t (&s_toks)[BM],
    __nv_bfloat16 (&smem_A)[BM][STRIDE],
    unsigned int k_base,
    unsigned int tile_rows,
    unsigned int K,
    unsigned int lane
) {
    // 16 rows x 8 uint4 (8 BF16 each) = 128 uint4 loads across 32 lanes (4/lane).
    const unsigned int col8 = lane & 7u;
    const unsigned int r0 = lane >> 3; // 0..3
    const unsigned int gk = k_base + (col8 << 3);

    #pragma unroll
    for (unsigned int iter = 0u; iter < 4u; ++iter) {
        const unsigned int r = r0 + (iter << 2);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < tile_rows && gk < K) {
            const int32_t tok = s_toks[r];
            if (tok >= 0) {
                v = *reinterpret_cast<const uint4*>(
                    X + static_cast<unsigned long long>(tok) * K + gk
                );
            }
        }
        *reinterpret_cast<uint4*>(&smem_A[r][col8 << 3]) = v;
    }
}

__device__ __forceinline__ uint4 pack8_bf16_u16(const uint16_t (&vals)[8]) {
    uint4 out;
    out.x = static_cast<uint32_t>(vals[0]) | (static_cast<uint32_t>(vals[1]) << 16);
    out.y = static_cast<uint32_t>(vals[2]) | (static_cast<uint32_t>(vals[3]) << 16);
    out.z = static_cast<uint32_t>(vals[4]) | (static_cast<uint32_t>(vals[5]) << 16);
    out.w = static_cast<uint32_t>(vals[6]) | (static_cast<uint32_t>(vals[7]) << 16);
    return out;
}

__device__ __forceinline__ void unpack_w3_tile(
    const uint8_t* __restrict__ W_q3,
    const __half* __restrict__ W_scales,
    const uint16_t* __restrict__ sLut_u16,
    __nv_bfloat16 (&smem_B)[BN][STRIDE],
    unsigned int n_block,
    unsigned int k_base,
    unsigned int N,
    unsigned int K,
    unsigned int group_size,
    unsigned int num_groups,
    bool scale_in_unpack,
    unsigned int lane
) {
    const unsigned int row_bytes = (K * 3u) >> 3;
    const unsigned int grp8 = group_size >> 3;
    const unsigned int col8 = lane & 7u;
    const unsigned int r0 = lane >> 3; // 0..3
    const unsigned int gk8 = (k_base >> 3) + col8;

    // 8 rows x 8 packs (8 x 3-bit indices = 3 bytes each) = 64 packs across 32 lanes (2/lane).
    #pragma unroll
    for (unsigned int iter = 0u; iter < 2u; ++iter) {
        const unsigned int r = r0 + (iter << 2);
        const unsigned int gn = n_block + r;

        uint4 packed_bf16 = make_uint4(0u, 0u, 0u, 0u);
        if (gn < N) {
            const uint8_t* p =
                W_q3 + static_cast<unsigned long long>(gn) * row_bytes + gk8 * 3u;
            const uint32_t bits24 = static_cast<uint32_t>(p[0]) |
                                    (static_cast<uint32_t>(p[1]) << 8) |
                                    (static_cast<uint32_t>(p[2]) << 16);
            uint16_t vals[8];
            if (!scale_in_unpack) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vals[j] = sLut_u16[(bits24 >> (3 * j)) & 7u];
                }
            } else {
                const float sc = __half2float(
                    W_scales[static_cast<unsigned long long>(gn) * num_groups + (gk8 / grp8)]
                );
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __nv_bfloat16 lut_b =
                        __ushort_as_bfloat16(sLut_u16[(bits24 >> (3 * j)) & 7u]);
                    vals[j] = __bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(lut_b) * sc));
                }
            }
            packed_bf16 = pack8_bf16_u16(vals);
        }
        *reinterpret_cast<uint4*>(&smem_B[r][col8 << 3]) = packed_bf16;
    }
}

__device__ __forceinline__ void unpack_w4_tile(
    const uint32_t* __restrict__ W_q4,
    const __half* __restrict__ W_scales,
    const uint16_t* __restrict__ sLut_u16,
    __nv_bfloat16 (&smem_B)[BN][STRIDE],
    unsigned int n_block,
    unsigned int k_base,
    unsigned int N,
    unsigned int K,
    unsigned int group_size,
    unsigned int num_groups,
    bool scale_in_unpack,
    unsigned int lane
) {
    const unsigned int k8 = K >> 3;
    const unsigned int grp8 = group_size >> 3;
    const unsigned int col8 = lane & 7u;
    const unsigned int r0 = lane >> 3; // 0..3
    const unsigned int gk8 = (k_base >> 3) + col8;

    // 8 rows x 8 uint32_t words (8 nibbles each) = 64 words across 32 lanes (2/lane).
    #pragma unroll
    for (unsigned int iter = 0u; iter < 2u; ++iter) {
        const unsigned int r = r0 + (iter << 2);
        const unsigned int gn = n_block + r;

        uint4 packed_bf16 = make_uint4(0u, 0u, 0u, 0u);
        if (gn < N) {
            const uint32_t pk =
                W_q4[static_cast<unsigned long long>(gn) * k8 + gk8];
            uint16_t vals[8];
            if (!scale_in_unpack) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vals[j] = sLut_u16[(pk >> (4 * j)) & 0xFu];
                }
            } else {
                const float sc = __half2float(
                    W_scales[static_cast<unsigned long long>(gn) * num_groups + (gk8 / grp8)]
                );
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __nv_bfloat16 lut_b =
                        __ushort_as_bfloat16(sLut_u16[(pk >> (4 * j)) & 0xFu]);
                    vals[j] = __bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(lut_b) * sc));
                }
            }
            packed_bf16 = pack8_bf16_u16(vals);
        }
        *reinterpret_cast<uint4*>(&smem_B[r][col8 << 3]) = packed_bf16;
    }
}

__device__ __forceinline__ void mma_k64_tile(
    const __nv_bfloat16 (&smem_A)[BM][STRIDE],
    const __nv_bfloat16 (&smem_B)[BN][STRIDE],
    unsigned int group_id,
    unsigned int tid_in_group,
    float (&d)[4]
) {
    const unsigned int ar0 = group_id;
    const unsigned int ar1 = group_id + 8u;
    const unsigned int bn = group_id;

    #pragma unroll
    for (unsigned int k_sub = 0u; k_sub < BK; k_sub += 16u) {
        const unsigned int k0 = k_sub + (tid_in_group << 1);
        const unsigned int k1 = k0 + 8u;

        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_A[ar0][k0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_A[ar1][k0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_A[ar0][k1]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_A[ar1][k1]);

        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_B[bn][k0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_B[bn][k1]);

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%10, %11, %12, %13};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1),
              "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3])
        );
    }
}

__device__ __forceinline__ void reduce_and_store_output(
    __nv_bfloat16* __restrict__ Y,
    const __half* __restrict__ W_scales,
    float (&smem_red)[NUM_WARPS][32][4],
    unsigned int wid,
    unsigned int lane,
    unsigned int m_block,
    unsigned int n_block,
    unsigned int M,
    unsigned int N,
    bool scale_in_epilogue,
    const float (&acc)[4]
) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem_red[wid][lane][i] = acc[i];
    }
    __syncthreads();

    if (wid == 0u) {
        float sum[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum[i] = smem_red[0][lane][i] + smem_red[1][lane][i] +
                     smem_red[2][lane][i] + smem_red[3][lane][i];
        }

        const unsigned int group_id = lane >> 2;
        const unsigned int tid_in_group = lane & 3u;
        const unsigned int r0 = m_block + group_id;
        const unsigned int r1 = r0 + 8u;
        const unsigned int c0 = n_block + (tid_in_group << 1);
        const unsigned int c1 = c0 + 1u;

        if (scale_in_epilogue) {
            const float sc0 = (c0 < N) ? __half2float(W_scales[c0]) : 0.0f;
            const float sc1 = (c1 < N) ? __half2float(W_scales[c1]) : 0.0f;
            sum[0] *= sc0;
            sum[1] *= sc1;
            sum[2] *= sc0;
            sum[3] *= sc1;
        }

        if (r0 < M) {
            if (c0 < N) Y[static_cast<unsigned long long>(r0) * N + c0] = __float2bfloat16_rn(sum[0]);
            if (c1 < N) Y[static_cast<unsigned long long>(r0) * N + c1] = __float2bfloat16_rn(sum[1]);
        }
        if (r1 < M) {
            if (c0 < N) Y[static_cast<unsigned long long>(r1) * N + c0] = __float2bfloat16_rn(sum[2]);
            if (c1 < N) Y[static_cast<unsigned long long>(r1) * N + c1] = __float2bfloat16_rn(sum[3]);
        }
    }
}

__device__ __forceinline__ void atomic_max_pos_f32(float* addr, float val) {
    if (val > 0.0f) {
        atomicMax(reinterpret_cast<uint32_t*>(addr), __float_as_uint(val));
    }
}

__device__ __forceinline__ float silu_mul_f32(float gate, float up) {
    return (gate / (1.0f + expf(-gate))) * up;
}

__device__ __forceinline__ void reduce_and_store_swiglu_output(
    float* __restrict__ inter_f32,
    float* __restrict__ inter_amax,
    const __half* __restrict__ W13_scales,
    float (&smem_red2)[NUM_WARPS][32][8],
    unsigned int wid,
    unsigned int lane,
    unsigned int n_block,
    unsigned int tile_rows,
    unsigned int inter,
    bool scale_in_epilogue,
    const float (&acc_gate)[4],
    const float (&acc_up)[4]
) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem_red2[wid][lane][i] = acc_gate[i];
        smem_red2[wid][lane][i + 4] = acc_up[i];
    }
    __syncthreads();

    if (wid == 0u) {
        float gate_sum[4];
        float up_sum[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            gate_sum[i] = smem_red2[0][lane][i] + smem_red2[1][lane][i] +
                          smem_red2[2][lane][i] + smem_red2[3][lane][i];
            up_sum[i] = smem_red2[0][lane][i + 4] + smem_red2[1][lane][i + 4] +
                        smem_red2[2][lane][i + 4] + smem_red2[3][lane][i + 4];
        }

        const unsigned int group_id = lane >> 2;
        const unsigned int tid_in_group = lane & 3u;
        const unsigned int r0 = group_id;
        const unsigned int r1 = group_id + 8u;
        const unsigned int c0 = n_block + (tid_in_group << 1);
        const unsigned int c1 = c0 + 1u;

        if (scale_in_epilogue) {
            const float g_sc0 = (c0 < inter) ? __half2float(W13_scales[c0]) : 0.0f;
            const float g_sc1 = (c1 < inter) ? __half2float(W13_scales[c1]) : 0.0f;
            const float u_sc0 = (c0 < inter) ? __half2float(W13_scales[inter + c0]) : 0.0f;
            const float u_sc1 = (c1 < inter) ? __half2float(W13_scales[inter + c1]) : 0.0f;
            gate_sum[0] *= g_sc0;
            gate_sum[1] *= g_sc1;
            gate_sum[2] *= g_sc0;
            gate_sum[3] *= g_sc1;
            up_sum[0] *= u_sc0;
            up_sum[1] *= u_sc1;
            up_sum[2] *= u_sc0;
            up_sum[3] *= u_sc1;
        }

        const float y0 = (c0 < inter) ? silu_mul_f32(gate_sum[0], up_sum[0]) : 0.0f;
        const float y1 = (c1 < inter) ? silu_mul_f32(gate_sum[1], up_sum[1]) : 0.0f;
        const float y2 = (c0 < inter) ? silu_mul_f32(gate_sum[2], up_sum[2]) : 0.0f;
        const float y3 = (c1 < inter) ? silu_mul_f32(gate_sum[3], up_sum[3]) : 0.0f;

        if (r0 < tile_rows) {
            if (c0 < inter) inter_f32[static_cast<unsigned long long>(r0) * inter + c0] = y0;
            if (c1 < inter) inter_f32[static_cast<unsigned long long>(r0) * inter + c1] = y1;
        }
        if (r1 < tile_rows) {
            if (c0 < inter) inter_f32[static_cast<unsigned long long>(r1) * inter + c0] = y2;
            if (c1 < inter) inter_f32[static_cast<unsigned long long>(r1) * inter + c1] = y3;
        }

        if (inter_amax != nullptr) {
            float am0 = fmaxf(fabsf(y0), fabsf(y1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
            if (tid_in_group == 0u && r0 < tile_rows) {
                atomic_max_pos_f32(&inter_amax[r0], am0);
            }

            float am1 = fmaxf(fabsf(y2), fabsf(y3));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
            if (tid_in_group == 0u && r1 < tile_rows) {
                atomic_max_pos_f32(&inter_amax[r1], am1);
            }
        }
    }
}

union SharedScratch {
    struct {
        __nv_bfloat16 smem_A[NUM_WARPS][BM][STRIDE];
        __nv_bfloat16 smem_B[NUM_WARPS][BN][STRIDE];
    } tiles;
    float red[NUM_WARPS][32][4];
    float red2[NUM_WARPS][32][8];
};

} // namespace qtip_bennett_tc

// 3-bit Bennett-LUT Tensor-Core GEMM (`mma.sync.aligned.m16n8k16`) for M <= 16.
//   X           : [M, K] BF16 (row-major)
//   W_q3        : [N, K * 3 / 8] uint8_t (8 x 3-bit indices per 3 bytes, LSB-first)
//   W_scales    : [N, K / group_size] __half (per-row when group_size == K)
//   lut16_fp16  : [16] __half per-layer Bennett codebook (32 bytes; slots 0..7 used)
//   Y           : [M, N] BF16 (row-major)
// Grid: ((N + 7) / 8, (M + 15) / 16, 1)  Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void bennett3_tc_gemm_m16_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q3,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ lut16_fp16,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int group_size
) {
    using namespace qtip_bennett_tc;

    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u ||
        group_size < 8u || (group_size & 7u) != 0u || (K % group_size) != 0u) {
        return;
    }

    const unsigned int m_block = blockIdx.y * BM;
    const unsigned int n_block = blockIdx.x * BN;
    if (m_block >= M || n_block >= N) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __nv_bfloat16 sLut[16];
    __shared__ SharedScratch scratch;

    if (tid < 16u) {
        sLut[tid] = __float2bfloat16_rn(__half2float(lut16_fp16[tid]));
    }
    __syncthreads();

    const uint16_t* sLut_u16 = reinterpret_cast<const uint16_t*>(sLut);
    const unsigned int num_k_tiles = K >> 6;
    const unsigned int num_groups = K / group_size;
    const bool per_row_scale = (group_size == K);
    const bool tile_scale = (!per_row_scale) && ((group_size & 63u) == 0u);
    const bool scale_in_unpack = (!per_row_scale) && (!tile_scale);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int group_id = lane >> 2;
    const unsigned int tid_in_group = lane & 3u;
    const unsigned int c0 = n_block + (tid_in_group << 1);
    const unsigned int c1 = c0 + 1u;

    for (unsigned int step = wid; step < num_k_tiles; step += NUM_WARPS) {
        const unsigned int k_base = step << 6;
        load_x_tile(X, scratch.tiles.smem_A[wid], m_block, k_base, M, K, lane);
        unpack_w3_tile(
            W_q3, W_scales, sLut_u16, scratch.tiles.smem_B[wid],
            n_block, k_base, N, K, group_size, num_groups, scale_in_unpack, lane
        );
        __syncwarp();

        if (!tile_scale) {
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, acc
            );
        } else {
            float tile_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, tile_acc
            );
            const unsigned int g = k_base / group_size;
            const float sc0 = (c0 < N)
                ? __half2float(W_scales[static_cast<unsigned long long>(c0) * num_groups + g])
                : 0.0f;
            const float sc1 = (c1 < N)
                ? __half2float(W_scales[static_cast<unsigned long long>(c1) * num_groups + g])
                : 0.0f;
            acc[0] = fmaf(sc0, tile_acc[0], acc[0]);
            acc[1] = fmaf(sc1, tile_acc[1], acc[1]);
            acc[2] = fmaf(sc0, tile_acc[2], acc[2]);
            acc[3] = fmaf(sc1, tile_acc[3], acc[3]);
        }
        __syncwarp();
    }

    __syncthreads();
    reduce_and_store_output(
        Y, W_scales, scratch.red, wid, lane, m_block, n_block, M, N, per_row_scale, acc
    );
}

// 4-bit Bennett-LUT Tensor-Core GEMM (`mma.sync.aligned.m16n8k16`) for M <= 16.
//   X           : [M, K] BF16 (row-major)
//   W_q4        : [N, K / 8] uint32_t (8 x 4-bit nibbles per uint32_t, LSB-first)
//   W_scales    : [N, K / group_size] __half (per-row when group_size == K)
//   lut16_fp16  : [16] __half per-layer Bennett codebook (32 bytes; 16-entry BF16 SMEM LUT)
//   Y           : [M, N] BF16 (row-major)
// Grid: ((N + 7) / 8, (M + 15) / 16, 1)  Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void bennett4_tc_gemm_m16_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ W_q4,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ lut16_fp16,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int group_size
) {
    using namespace qtip_bennett_tc;

    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u ||
        group_size < 8u || (group_size & 7u) != 0u || (K % group_size) != 0u) {
        return;
    }

    const unsigned int m_block = blockIdx.y * BM;
    const unsigned int n_block = blockIdx.x * BN;
    if (m_block >= M || n_block >= N) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __nv_bfloat16 sLut[16];
    __shared__ SharedScratch scratch;

    if (tid < 16u) {
        sLut[tid] = __float2bfloat16_rn(__half2float(lut16_fp16[tid]));
    }
    __syncthreads();

    const uint16_t* sLut_u16 = reinterpret_cast<const uint16_t*>(sLut);
    const unsigned int num_k_tiles = K >> 6;
    const unsigned int num_groups = K / group_size;
    const bool per_row_scale = (group_size == K);
    const bool tile_scale = (!per_row_scale) && ((group_size & 63u) == 0u);
    const bool scale_in_unpack = (!per_row_scale) && (!tile_scale);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int group_id = lane >> 2;
    const unsigned int tid_in_group = lane & 3u;
    const unsigned int c0 = n_block + (tid_in_group << 1);
    const unsigned int c1 = c0 + 1u;

    for (unsigned int step = wid; step < num_k_tiles; step += NUM_WARPS) {
        const unsigned int k_base = step << 6;
        load_x_tile(X, scratch.tiles.smem_A[wid], m_block, k_base, M, K, lane);
        unpack_w4_tile(
            W_q4, W_scales, sLut_u16, scratch.tiles.smem_B[wid],
            n_block, k_base, N, K, group_size, num_groups, scale_in_unpack, lane
        );
        __syncwarp();

        if (!tile_scale) {
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, acc
            );
        } else {
            float tile_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, tile_acc
            );
            const unsigned int g = k_base / group_size;
            const float sc0 = (c0 < N)
                ? __half2float(W_scales[static_cast<unsigned long long>(c0) * num_groups + g])
                : 0.0f;
            const float sc1 = (c1 < N)
                ? __half2float(W_scales[static_cast<unsigned long long>(c1) * num_groups + g])
                : 0.0f;
            acc[0] = fmaf(sc0, tile_acc[0], acc[0]);
            acc[1] = fmaf(sc1, tile_acc[1], acc[1]);
            acc[2] = fmaf(sc0, tile_acc[2], acc[2]);
            acc[3] = fmaf(sc1, tile_acc[3], acc[3]);
        }
        __syncwarp();
    }

    __syncthreads();
    reduce_and_store_output(
        Y, W_scales, scratch.red, wid, lane, m_block, n_block, M, N, per_row_scale, acc
    );
}

// Worklist-grouped 3-bit Bennett-LUT Tensor-Core MoE GEMM (`mma.sync.aligned.m16n8k16`) for M <= 16.
//   active_exps            : [max_active_experts] int32_t expert IDs
//   active_offsets         : [max_active_experts] int32_t token-slot base offsets in exp_toks/Y_bf16
//   num_active             : [1] int32_t active expert count
//   exp_counts             : [E] int32_t assigned token count per expert
//   exp_toks               : [picks] int32_t gathered token row indices into X_bf16
//   W_q                    : [E, expert_q_stride_bytes] uint8_t packed 3-bit Bennett weights
//   W_scales               : [E, expert_s_stride_elems] __half per-group/per-row scales
//   lut16_fp16             : [16] __half per-layer Bennett codebook (slots 0..7 used)
//   X_bf16                 : [M, K] BF16 input activations (row-major)
//   Y_bf16                 : [picks, N] BF16 output activations written at [off + r, N]
// Grid: ((N + 7) / 8, 1, max_active_experts)  Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void bennett3_moe_grouped_tc_gemm_m16_bf16(
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const uint8_t* __restrict__ W_q,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ lut16_fp16,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    unsigned int N,
    unsigned int K,
    unsigned int group_size,
    unsigned long long expert_q_stride_bytes,
    unsigned long long expert_s_stride_elems
) {
    using namespace qtip_bennett_tc;

    if (N == 0u || K == 0u || (K & 63u) != 0u ||
        group_size < 8u || (group_size & 7u) != 0u || (K % group_size) != 0u) {
        return;
    }

    const int32_t n_act = *num_active;
    if (n_act <= 0 || blockIdx.z >= static_cast<unsigned int>(n_act)) {
        return;
    }

    const int32_t aidx = static_cast<int32_t>(blockIdx.z);
    const int32_t e = active_exps[aidx];
    if (e < 0) return;

    const int32_t cnt = exp_counts[e];
    if (cnt <= 0) return;

    const unsigned int m_block = blockIdx.y * BM;
    const unsigned int cnt_u = static_cast<unsigned int>(cnt);
    if (m_block >= cnt_u) return;

    const unsigned int n_block = blockIdx.x * BN;
    if (n_block >= N) return;

    const int32_t off = active_offsets[aidx];
    if (off < 0) return;

    const unsigned int rem_rows = cnt_u - m_block;
    const unsigned int tile_rows = (rem_rows < BM) ? rem_rows : BM;

    const uint8_t* W_q_exp = W_q + static_cast<unsigned long long>(e) * expert_q_stride_bytes;
    const __half* W_scales_exp =
        W_scales + static_cast<unsigned long long>(e) * expert_s_stride_elems;
    __nv_bfloat16* Y_exp =
        Y_bf16 + static_cast<unsigned long long>(static_cast<unsigned int>(off) + m_block) * N;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __nv_bfloat16 sLut[16];
    __shared__ int32_t s_toks[BM];
    __shared__ SharedScratch scratch;

    if (tid < 16u) {
        sLut[tid] = __float2bfloat16_rn(__half2float(lut16_fp16[tid]));
        s_toks[tid] =
            (tid < tile_rows) ? exp_toks[static_cast<unsigned int>(off) + m_block + tid] : -1;
    }
    __syncthreads();

    const uint16_t* sLut_u16 = reinterpret_cast<const uint16_t*>(sLut);
    const unsigned int num_k_tiles = K >> 6;
    const unsigned int num_groups = K / group_size;
    const bool per_row_scale = (group_size == K);
    const bool tile_scale = (!per_row_scale) && ((group_size & 63u) == 0u);
    const bool scale_in_unpack = (!per_row_scale) && (!tile_scale);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int group_id = lane >> 2;
    const unsigned int tid_in_group = lane & 3u;
    const unsigned int c0 = n_block + (tid_in_group << 1);
    const unsigned int c1 = c0 + 1u;

    for (unsigned int step = wid; step < num_k_tiles; step += NUM_WARPS) {
        const unsigned int k_base = step << 6;
        load_x_tile_grouped(X_bf16, s_toks, scratch.tiles.smem_A[wid], k_base, tile_rows, K, lane);
        unpack_w3_tile(
            W_q_exp, W_scales_exp, sLut_u16, scratch.tiles.smem_B[wid],
            n_block, k_base, N, K, group_size, num_groups, scale_in_unpack, lane
        );
        __syncwarp();

        if (!tile_scale) {
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, acc
            );
        } else {
            float tile_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, tile_acc
            );
            const unsigned int g = k_base / group_size;
            const float sc0 = (c0 < N)
                ? __half2float(W_scales_exp[static_cast<unsigned long long>(c0) * num_groups + g])
                : 0.0f;
            const float sc1 = (c1 < N)
                ? __half2float(W_scales_exp[static_cast<unsigned long long>(c1) * num_groups + g])
                : 0.0f;
            acc[0] = fmaf(sc0, tile_acc[0], acc[0]);
            acc[1] = fmaf(sc1, tile_acc[1], acc[1]);
            acc[2] = fmaf(sc0, tile_acc[2], acc[2]);
            acc[3] = fmaf(sc1, tile_acc[3], acc[3]);
        }
        __syncwarp();
    }

    __syncthreads();
    reduce_and_store_output(
        Y_exp, W_scales_exp, scratch.red, wid, lane, 0u, n_block, tile_rows, N, per_row_scale, acc
    );
}

// Worklist-grouped 4-bit Bennett-LUT Tensor-Core MoE GEMM (`mma.sync.aligned.m16n8k16`) for M <= 16.
//   active_exps            : [max_active_experts] int32_t expert IDs
//   active_offsets         : [max_active_experts] int32_t token-slot base offsets in exp_toks/Y_bf16
//   num_active             : [1] int32_t active expert count
//   exp_counts             : [E] int32_t assigned token count per expert
//   exp_toks               : [picks] int32_t gathered token row indices into X_bf16
//   W_q                    : [E, expert_q_stride_bytes] uint8_t packed 4-bit Bennett weights
//   W_scales               : [E, expert_s_stride_elems] __half per-group/per-row scales
//   lut16_fp16             : [16] __half per-layer Bennett codebook (16-entry BF16 SMEM LUT)
//   X_bf16                 : [M, K] BF16 input activations (row-major)
//   Y_bf16                 : [picks, N] BF16 output activations written at [off + r, N]
// Grid: ((N + 7) / 8, 1, max_active_experts)  Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void bennett4_moe_grouped_tc_gemm_m16_bf16(
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const uint8_t* __restrict__ W_q,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ lut16_fp16,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    unsigned int N,
    unsigned int K,
    unsigned int group_size,
    unsigned long long expert_q_stride_bytes,
    unsigned long long expert_s_stride_elems
) {
    using namespace qtip_bennett_tc;

    if (N == 0u || K == 0u || (K & 63u) != 0u ||
        group_size < 8u || (group_size & 7u) != 0u || (K % group_size) != 0u) {
        return;
    }

    const int32_t n_act = *num_active;
    if (n_act <= 0 || blockIdx.z >= static_cast<unsigned int>(n_act)) {
        return;
    }

    const int32_t aidx = static_cast<int32_t>(blockIdx.z);
    const int32_t e = active_exps[aidx];
    if (e < 0) return;

    const int32_t cnt = exp_counts[e];
    if (cnt <= 0) return;

    const unsigned int m_block = blockIdx.y * BM;
    const unsigned int cnt_u = static_cast<unsigned int>(cnt);
    if (m_block >= cnt_u) return;

    const unsigned int n_block = blockIdx.x * BN;
    if (n_block >= N) return;

    const int32_t off = active_offsets[aidx];
    if (off < 0) return;

    const unsigned int rem_rows = cnt_u - m_block;
    const unsigned int tile_rows = (rem_rows < BM) ? rem_rows : BM;

    const uint32_t* W_q_exp = reinterpret_cast<const uint32_t*>(
        W_q + static_cast<unsigned long long>(e) * expert_q_stride_bytes
    );
    const __half* W_scales_exp =
        W_scales + static_cast<unsigned long long>(e) * expert_s_stride_elems;
    __nv_bfloat16* Y_exp =
        Y_bf16 + static_cast<unsigned long long>(static_cast<unsigned int>(off) + m_block) * N;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __nv_bfloat16 sLut[16];
    __shared__ int32_t s_toks[BM];
    __shared__ SharedScratch scratch;

    if (tid < 16u) {
        sLut[tid] = __float2bfloat16_rn(__half2float(lut16_fp16[tid]));
        s_toks[tid] =
            (tid < tile_rows) ? exp_toks[static_cast<unsigned int>(off) + m_block + tid] : -1;
    }
    __syncthreads();

    const uint16_t* sLut_u16 = reinterpret_cast<const uint16_t*>(sLut);
    const unsigned int num_k_tiles = K >> 6;
    const unsigned int num_groups = K / group_size;
    const bool per_row_scale = (group_size == K);
    const bool tile_scale = (!per_row_scale) && ((group_size & 63u) == 0u);
    const bool scale_in_unpack = (!per_row_scale) && (!tile_scale);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int group_id = lane >> 2;
    const unsigned int tid_in_group = lane & 3u;
    const unsigned int c0 = n_block + (tid_in_group << 1);
    const unsigned int c1 = c0 + 1u;

    for (unsigned int step = wid; step < num_k_tiles; step += NUM_WARPS) {
        const unsigned int k_base = step << 6;
        load_x_tile_grouped(X_bf16, s_toks, scratch.tiles.smem_A[wid], k_base, tile_rows, K, lane);
        unpack_w4_tile(
            W_q_exp, W_scales_exp, sLut_u16, scratch.tiles.smem_B[wid],
            n_block, k_base, N, K, group_size, num_groups, scale_in_unpack, lane
        );
        __syncwarp();

        if (!tile_scale) {
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, acc
            );
        } else {
            float tile_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, tile_acc
            );
            const unsigned int g = k_base / group_size;
            const float sc0 = (c0 < N)
                ? __half2float(W_scales_exp[static_cast<unsigned long long>(c0) * num_groups + g])
                : 0.0f;
            const float sc1 = (c1 < N)
                ? __half2float(W_scales_exp[static_cast<unsigned long long>(c1) * num_groups + g])
                : 0.0f;
            acc[0] = fmaf(sc0, tile_acc[0], acc[0]);
            acc[1] = fmaf(sc1, tile_acc[1], acc[1]);
            acc[2] = fmaf(sc0, tile_acc[2], acc[2]);
            acc[3] = fmaf(sc1, tile_acc[3], acc[3]);
        }
        __syncwarp();
    }

    __syncthreads();
    reduce_and_store_output(
        Y_exp, W_scales_exp, scratch.red, wid, lane, 0u, n_block, tile_rows, N, per_row_scale, acc
    );
}

// Fused SwiGLU Worklist-Grouped 3-bit Bennett-LUT Tensor-Core MoE Stage-1 Kernel (`mma.sync.aligned.m16n8k16`).
//   active_exps            : [max_active_experts] int32_t expert IDs
//   active_offsets         : [max_active_experts] int32_t token-slot base offsets in exp_toks/inter_f32/inter_amax
//   num_active             : [1] int32_t active expert count
//   exp_counts             : [E] int32_t assigned token count per expert
//   exp_toks               : [picks] int32_t gathered token row indices into X_bf16
//   W13_q                  : [E, expert_q_stride_bytes] uint8_t stacked [2 * inter, K] packed 3-bit weights
//   W13_scales             : [E, expert_s_stride_elems] __half stacked [2 * inter, K / group_size] scales
//   lut16_fp16             : [16] __half per-layer Bennett codebook (slots 0..7 used)
//   X_bf16                 : [M, K] BF16 input activations (row-major)
//   inter_f32              : [picks, inter] FP32 SwiGLU output written at [off + r, inter]
//   inter_amax             : [picks] FP32 per-slot abs-max updated via atomic max (nullable)
// Grid: ((inter + 7) / 8, 1, max_active_experts)  Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void bennett3_moe_grouped_stage1_swiglu_tc_m16(
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const uint8_t* __restrict__ W13_q,
    const __half* __restrict__ W13_scales,
    const __half* __restrict__ lut16_fp16,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ inter_f32,
    float* __restrict__ inter_amax,
    unsigned int inter,
    unsigned int K,
    unsigned int group_size,
    unsigned long long expert_q_stride_bytes,
    unsigned long long expert_s_stride_elems
) {
    using namespace qtip_bennett_tc;

    if (inter == 0u || K == 0u || (K & 63u) != 0u ||
        group_size < 8u || (group_size & 7u) != 0u || (K % group_size) != 0u) {
        return;
    }

    const int32_t n_act = *num_active;
    if (n_act <= 0 || blockIdx.z >= static_cast<unsigned int>(n_act)) {
        return;
    }

    const int32_t aidx = static_cast<int32_t>(blockIdx.z);
    const int32_t e = active_exps[aidx];
    if (e < 0) return;

    const int32_t cnt = exp_counts[e];
    if (cnt <= 0) return;

    const unsigned int m_block = blockIdx.y * BM;
    const unsigned int cnt_u = static_cast<unsigned int>(cnt);
    if (m_block >= cnt_u) return;

    const unsigned int n_block = blockIdx.x * BN;
    if (n_block >= inter) return;

    const int32_t off = active_offsets[aidx];
    if (off < 0) return;

    const unsigned int rem_rows = cnt_u - m_block;
    const unsigned int tile_rows = (rem_rows < BM) ? rem_rows : BM;
    const unsigned int row_base = static_cast<unsigned int>(off) + m_block;

    const uint8_t* W13_q_exp = W13_q + static_cast<unsigned long long>(e) * expert_q_stride_bytes;
    const __half* W13_scales_exp =
        W13_scales + static_cast<unsigned long long>(e) * expert_s_stride_elems;
    float* inter_exp = inter_f32 + static_cast<unsigned long long>(row_base) * inter;
    float* amax_exp = (inter_amax != nullptr) ? (inter_amax + row_base) : nullptr;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __nv_bfloat16 sLut[16];
    __shared__ int32_t s_toks[BM];
    __shared__ SharedScratch scratch;

    if (tid < 16u) {
        sLut[tid] = __float2bfloat16_rn(__half2float(lut16_fp16[tid]));
        s_toks[tid] = (tid < tile_rows) ? exp_toks[row_base + tid] : -1;
    }
    __syncthreads();

    const uint16_t* sLut_u16 = reinterpret_cast<const uint16_t*>(sLut);
    const unsigned int num_k_tiles = K >> 6;
    const unsigned int num_groups = K / group_size;
    const bool per_row_scale = (group_size == K);
    const bool tile_scale = (!per_row_scale) && ((group_size & 63u) == 0u);
    const bool scale_in_unpack = (!per_row_scale) && (!tile_scale);

    float acc_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int group_id = lane >> 2;
    const unsigned int tid_in_group = lane & 3u;
    const unsigned int c0 = n_block + (tid_in_group << 1);
    const unsigned int c1 = c0 + 1u;
    const unsigned int n_total = inter << 1;

    for (unsigned int step = wid; step < num_k_tiles; step += NUM_WARPS) {
        const unsigned int k_base = step << 6;
        load_x_tile_grouped(X_bf16, s_toks, scratch.tiles.smem_A[wid], k_base, tile_rows, K, lane);

        // Gate projection: rows [n_block .. n_block + 8)
        unpack_w3_tile(
            W13_q_exp, W13_scales_exp, sLut_u16, scratch.tiles.smem_B[wid],
            n_block, k_base, inter, K, group_size, num_groups, scale_in_unpack, lane
        );
        __syncwarp();

        if (!tile_scale) {
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, acc_gate
            );
        } else {
            float tile_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, tile_acc
            );
            const unsigned int g = k_base / group_size;
            const float sc0 = (c0 < inter)
                ? __half2float(W13_scales_exp[static_cast<unsigned long long>(c0) * num_groups + g])
                : 0.0f;
            const float sc1 = (c1 < inter)
                ? __half2float(W13_scales_exp[static_cast<unsigned long long>(c1) * num_groups + g])
                : 0.0f;
            acc_gate[0] = fmaf(sc0, tile_acc[0], acc_gate[0]);
            acc_gate[1] = fmaf(sc1, tile_acc[1], acc_gate[1]);
            acc_gate[2] = fmaf(sc0, tile_acc[2], acc_gate[2]);
            acc_gate[3] = fmaf(sc1, tile_acc[3], acc_gate[3]);
        }
        __syncwarp();

        // Up projection: rows [inter + n_block .. inter + n_block + 8)
        unpack_w3_tile(
            W13_q_exp, W13_scales_exp, sLut_u16, scratch.tiles.smem_B[wid],
            inter + n_block, k_base, n_total, K, group_size, num_groups, scale_in_unpack, lane
        );
        __syncwarp();

        if (!tile_scale) {
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, acc_up
            );
        } else {
            float tile_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, tile_acc
            );
            const unsigned int g = k_base / group_size;
            const unsigned int u0 = inter + c0;
            const unsigned int u1 = inter + c1;
            const float sc0 = (c0 < inter)
                ? __half2float(W13_scales_exp[static_cast<unsigned long long>(u0) * num_groups + g])
                : 0.0f;
            const float sc1 = (c1 < inter)
                ? __half2float(W13_scales_exp[static_cast<unsigned long long>(u1) * num_groups + g])
                : 0.0f;
            acc_up[0] = fmaf(sc0, tile_acc[0], acc_up[0]);
            acc_up[1] = fmaf(sc1, tile_acc[1], acc_up[1]);
            acc_up[2] = fmaf(sc0, tile_acc[2], acc_up[2]);
            acc_up[3] = fmaf(sc1, tile_acc[3], acc_up[3]);
        }
        __syncwarp();
    }

    __syncthreads();
    reduce_and_store_swiglu_output(
        inter_exp, amax_exp, W13_scales_exp, scratch.red2,
        wid, lane, n_block, tile_rows, inter, per_row_scale, acc_gate, acc_up
    );
}

// Fused SwiGLU Worklist-Grouped 4-bit Bennett-LUT Tensor-Core MoE Stage-1 Kernel (`mma.sync.aligned.m16n8k16`).
//   active_exps            : [max_active_experts] int32_t expert IDs
//   active_offsets         : [max_active_experts] int32_t token-slot base offsets in exp_toks/inter_f32/inter_amax
//   num_active             : [1] int32_t active expert count
//   exp_counts             : [E] int32_t assigned token count per expert
//   exp_toks               : [picks] int32_t gathered token row indices into X_bf16
//   W13_q                  : [E, expert_q_stride_bytes] uint8_t stacked [2 * inter, K] packed 4-bit weights
//   W13_scales             : [E, expert_s_stride_elems] __half stacked [2 * inter, K / group_size] scales
//   lut16_fp16             : [16] __half per-layer Bennett codebook (16-entry BF16 SMEM LUT)
//   X_bf16                 : [M, K] BF16 input activations (row-major)
//   inter_f32              : [picks, inter] FP32 SwiGLU output written at [off + r, inter]
//   inter_amax             : [picks] FP32 per-slot abs-max updated via atomic max (nullable)
// Grid: ((inter + 7) / 8, 1, max_active_experts)  Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void bennett4_moe_grouped_stage1_swiglu_tc_m16(
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const uint8_t* __restrict__ W13_q,
    const __half* __restrict__ W13_scales,
    const __half* __restrict__ lut16_fp16,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ inter_f32,
    float* __restrict__ inter_amax,
    unsigned int inter,
    unsigned int K,
    unsigned int group_size,
    unsigned long long expert_q_stride_bytes,
    unsigned long long expert_s_stride_elems
) {
    using namespace qtip_bennett_tc;

    if (inter == 0u || K == 0u || (K & 63u) != 0u ||
        group_size < 8u || (group_size & 7u) != 0u || (K % group_size) != 0u) {
        return;
    }

    const int32_t n_act = *num_active;
    if (n_act <= 0 || blockIdx.z >= static_cast<unsigned int>(n_act)) {
        return;
    }

    const int32_t aidx = static_cast<int32_t>(blockIdx.z);
    const int32_t e = active_exps[aidx];
    if (e < 0) return;

    const int32_t cnt = exp_counts[e];
    if (cnt <= 0) return;

    const unsigned int m_block = blockIdx.y * BM;
    const unsigned int cnt_u = static_cast<unsigned int>(cnt);
    if (m_block >= cnt_u) return;

    const unsigned int n_block = blockIdx.x * BN;
    if (n_block >= inter) return;

    const int32_t off = active_offsets[aidx];
    if (off < 0) return;

    const unsigned int rem_rows = cnt_u - m_block;
    const unsigned int tile_rows = (rem_rows < BM) ? rem_rows : BM;
    const unsigned int row_base = static_cast<unsigned int>(off) + m_block;

    const uint32_t* W13_q_exp = reinterpret_cast<const uint32_t*>(
        W13_q + static_cast<unsigned long long>(e) * expert_q_stride_bytes
    );
    const __half* W13_scales_exp =
        W13_scales + static_cast<unsigned long long>(e) * expert_s_stride_elems;
    float* inter_exp = inter_f32 + static_cast<unsigned long long>(row_base) * inter;
    float* amax_exp = (inter_amax != nullptr) ? (inter_amax + row_base) : nullptr;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ __nv_bfloat16 sLut[16];
    __shared__ int32_t s_toks[BM];
    __shared__ SharedScratch scratch;

    if (tid < 16u) {
        sLut[tid] = __float2bfloat16_rn(__half2float(lut16_fp16[tid]));
        s_toks[tid] = (tid < tile_rows) ? exp_toks[row_base + tid] : -1;
    }
    __syncthreads();

    const uint16_t* sLut_u16 = reinterpret_cast<const uint16_t*>(sLut);
    const unsigned int num_k_tiles = K >> 6;
    const unsigned int num_groups = K / group_size;
    const bool per_row_scale = (group_size == K);
    const bool tile_scale = (!per_row_scale) && ((group_size & 63u) == 0u);
    const bool scale_in_unpack = (!per_row_scale) && (!tile_scale);

    float acc_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int group_id = lane >> 2;
    const unsigned int tid_in_group = lane & 3u;
    const unsigned int c0 = n_block + (tid_in_group << 1);
    const unsigned int c1 = c0 + 1u;
    const unsigned int n_total = inter << 1;

    for (unsigned int step = wid; step < num_k_tiles; step += NUM_WARPS) {
        const unsigned int k_base = step << 6;
        load_x_tile_grouped(X_bf16, s_toks, scratch.tiles.smem_A[wid], k_base, tile_rows, K, lane);

        // Gate projection: rows [n_block .. n_block + 8)
        unpack_w4_tile(
            W13_q_exp, W13_scales_exp, sLut_u16, scratch.tiles.smem_B[wid],
            n_block, k_base, inter, K, group_size, num_groups, scale_in_unpack, lane
        );
        __syncwarp();

        if (!tile_scale) {
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, acc_gate
            );
        } else {
            float tile_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, tile_acc
            );
            const unsigned int g = k_base / group_size;
            const float sc0 = (c0 < inter)
                ? __half2float(W13_scales_exp[static_cast<unsigned long long>(c0) * num_groups + g])
                : 0.0f;
            const float sc1 = (c1 < inter)
                ? __half2float(W13_scales_exp[static_cast<unsigned long long>(c1) * num_groups + g])
                : 0.0f;
            acc_gate[0] = fmaf(sc0, tile_acc[0], acc_gate[0]);
            acc_gate[1] = fmaf(sc1, tile_acc[1], acc_gate[1]);
            acc_gate[2] = fmaf(sc0, tile_acc[2], acc_gate[2]);
            acc_gate[3] = fmaf(sc1, tile_acc[3], acc_gate[3]);
        }
        __syncwarp();

        // Up projection: rows [inter + n_block .. inter + n_block + 8)
        unpack_w4_tile(
            W13_q_exp, W13_scales_exp, sLut_u16, scratch.tiles.smem_B[wid],
            inter + n_block, k_base, n_total, K, group_size, num_groups, scale_in_unpack, lane
        );
        __syncwarp();

        if (!tile_scale) {
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, acc_up
            );
        } else {
            float tile_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_k64_tile(
                scratch.tiles.smem_A[wid], scratch.tiles.smem_B[wid],
                group_id, tid_in_group, tile_acc
            );
            const unsigned int g = k_base / group_size;
            const unsigned int u0 = inter + c0;
            const unsigned int u1 = inter + c1;
            const float sc0 = (c0 < inter)
                ? __half2float(W13_scales_exp[static_cast<unsigned long long>(u0) * num_groups + g])
                : 0.0f;
            const float sc1 = (c1 < inter)
                ? __half2float(W13_scales_exp[static_cast<unsigned long long>(u1) * num_groups + g])
                : 0.0f;
            acc_up[0] = fmaf(sc0, tile_acc[0], acc_up[0]);
            acc_up[1] = fmaf(sc1, tile_acc[1], acc_up[1]);
            acc_up[2] = fmaf(sc0, tile_acc[2], acc_up[2]);
            acc_up[3] = fmaf(sc1, tile_acc[3], acc_up[3]);
        }
        __syncwarp();
    }

    __syncthreads();
    reduce_and_store_swiglu_output(
        inter_exp, amax_exp, W13_scales_exp, scratch.red2,
        wid, lane, n_block, tile_rows, inter, per_row_scale, acc_gate, acc_up
    );
}
