// SPDX-License-Identifier: AGPL-3.0-only

// GLM-5.3 sparse-attention absorption banks at prompt M <= 2048.
//
// The checkpoint packs each head as K_b[256,512], V_b[256,512].  Atlas
// transposes activations to head-major before these calls.  A single launch
// covers all 64 independent heads, replacing 64 tiny cuBLASLt launches.

#include <cuda_bf16.h>

namespace {

constexpr unsigned HEAD_DIM = 256;
constexpr unsigned LATENT = 512;
constexpr unsigned HEAD_WEIGHT_STRIDE = 2 * HEAD_DIM * LATENT;
constexpr unsigned K_STEP = 16;
constexpr unsigned N_TILE = 32;
constexpr unsigned THREADS = 128;
constexpr unsigned ROW_TILE = 16;

template <bool WEIGHT_NK>
__device__ __forceinline__ void absorb_bank(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output,
    unsigned rows,
    unsigned k_dim,
    unsigned n_dim) {
    const unsigned head = blockIdx.x;
    const unsigned n_base = blockIdx.y * N_TILE;
    const unsigned row_base = blockIdx.z * ROW_TILE;
    if (row_base >= rows) return;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3;

    __shared__ __nv_bfloat16 tile_a[16][K_STEP + 2];
    __shared__ __nv_bfloat16 tile_b[K_STEP][N_TILE + 2];

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __nv_bfloat16* head_input = input + (unsigned long long)head * rows * k_dim;
    const __nv_bfloat16* head_weight = weight + (unsigned long long)head * HEAD_WEIGHT_STRIDE;
    __nv_bfloat16* head_output = output + (unsigned long long)head * rows * n_dim;

    for (unsigned k_base = 0; k_base < k_dim; k_base += K_STEP) {
        for (unsigned index = threadIdx.x; index < ROW_TILE * K_STEP; index += THREADS) {
            const unsigned row = index / K_STEP;
            const unsigned col = index % K_STEP;
            const unsigned global_row = row_base + row;
            tile_a[row][col] = global_row < rows
                ? head_input[(unsigned long long)global_row * k_dim + k_base + col]
                : __float2bfloat16(0.0f);
        }
        for (unsigned index = threadIdx.x; index < K_STEP * N_TILE; index += THREADS) {
            // Follow the contiguous checkpoint dimension in both layouts:
            // key weights are [K,N], value weights are [N,K].
            const unsigned k = WEIGHT_NK ? index % K_STEP : index / N_TILE;
            const unsigned n = WEIGHT_NK ? index / K_STEP : index % N_TILE;
            const unsigned global_n = n_base + n;
            __nv_bfloat16 value = __float2bfloat16(0.0f);
            if (global_n < n_dim) {
                if constexpr (WEIGHT_NK) {
                    value = head_weight[(unsigned long long)global_n * k_dim + k_base + k];
                } else {
                    value = head_weight[(unsigned long long)(k_base + k) * n_dim + global_n];
                }
            }
            tile_b[k][n] = value;
        }
        __syncthreads();

        const unsigned short* a = reinterpret_cast<const unsigned short*>(tile_a);
        const unsigned short* b = reinterpret_cast<const unsigned short*>(tile_b);
        constexpr unsigned a_stride = K_STEP + 2;
        constexpr unsigned b_stride = N_TILE + 2;
        const unsigned row0 = group;
        const unsigned row1 = row0 + 8;
        const unsigned col0 = pair * 2;
        const unsigned col1 = col0 + 8;
        const unsigned a0 = *reinterpret_cast<const unsigned int*>(&a[row0 * a_stride + col0]);
        const unsigned a1 = *reinterpret_cast<const unsigned int*>(&a[row1 * a_stride + col0]);
        const unsigned a2 = *reinterpret_cast<const unsigned int*>(&a[row0 * a_stride + col1]);
        const unsigned a3 = *reinterpret_cast<const unsigned int*>(&a[row1 * a_stride + col1]);
        const unsigned n = warp * 8 + group;
        const unsigned bk0 = pair * 2;
        const unsigned bk1 = bk0 + 8;
        const unsigned b0 = (static_cast<unsigned>(b[(bk0 + 1) * b_stride + n]) << 16) |
                            static_cast<unsigned>(b[bk0 * b_stride + n]);
        const unsigned b1 = (static_cast<unsigned>(b[(bk1 + 1) * b_stride + n]) << 16) |
                            static_cast<unsigned>(b[bk1 * b_stride + n]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
            : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]));
        __syncthreads();
    }

    const unsigned out_col0 = n_base + warp * 8 + pair * 2;
    const unsigned out_col1 = out_col0 + 1;
    const unsigned out_row0 = row_base + group;
    const unsigned out_row1 = out_row0 + 8;
    if (out_row0 < rows && out_col0 < n_dim)
        head_output[(unsigned long long)out_row0 * n_dim + out_col0] = __float2bfloat16(acc[0]);
    if (out_row0 < rows && out_col1 < n_dim)
        head_output[(unsigned long long)out_row0 * n_dim + out_col1] = __float2bfloat16(acc[1]);
    if (out_row1 < rows && out_col0 < n_dim)
        head_output[(unsigned long long)out_row1 * n_dim + out_col0] = __float2bfloat16(acc[2]);
    if (out_row1 < rows && out_col1 < n_dim)
        head_output[(unsigned long long)out_row1 * n_dim + out_col1] = __float2bfloat16(acc[3]);
}

}  // namespace

extern "C" __global__ __launch_bounds__(THREADS) void atlas_glm53_dsa_absorb_key_bank(
    const __nv_bfloat16* input,
    const __nv_bfloat16* weight,
    __nv_bfloat16* output,
    unsigned rows) {
    absorb_bank<false>(input, weight, output, rows, HEAD_DIM, LATENT);
}

extern "C" __global__ __launch_bounds__(THREADS) void atlas_glm53_dsa_absorb_value_bank(
    const __nv_bfloat16* input,
    const __nv_bfloat16* weight,
    __nv_bfloat16* output,
    unsigned rows) {
    absorb_bank<true>(input, weight, output, rows, LATENT, HEAD_DIM);
}

#include <stdint.h>

namespace {

constexpr unsigned SMALL_M_HEADS = 64;
constexpr unsigned SMALL_M_KEY_NTILE = 64;

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
    const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
}

// Token-major small-M (1..=8) key absorption:
//   x_tm: [rows, 64, 256] BF16
//   w_kn: packed [64, 2, 256, 512] BF16 (head stride = HEAD_WEIGHT_STRIDE, contiguous along N=512)
//   y_tm: [rows, 64, 512] BF16
// Deterministic FP32 accumulation order across all rows 1..=8 (bit-identical between M=1 and M=2..=8).
template <unsigned ROWS>
__device__ __forceinline__ void absorb_key_bank_tm_small_m_impl(
    const __nv_bfloat16* __restrict__ x_tm,
    const __nv_bfloat16* __restrict__ w_kn,
    __nv_bfloat16* __restrict__ y_tm,
    float (&smem_x)[8][HEAD_DIM],
    float (&smem_red)[16][SMALL_M_KEY_NTILE + 1]) {
    const unsigned n_base = blockIdx.x * SMALL_M_KEY_NTILE;
    const unsigned head = blockIdx.y;
    if (head >= SMALL_M_HEADS || n_base >= LATENT) return;

    const unsigned tid = threadIdx.x;
    const unsigned c = tid & 7u;   // 0..7 -> 8 uint4 loads = 64 BF16s along N
    const unsigned g = tid >> 3u;  // 0..15 -> 16 K-groups across K=256

    #pragma unroll
    for (unsigned m = 0; m < ROWS; ++m) {
        const __nv_bfloat16* x_row =
            x_tm + (unsigned long long)m * (SMALL_M_HEADS * HEAD_DIM) +
            (unsigned long long)head * HEAD_DIM;
        smem_x[m][tid] = __bfloat162float(__ldg(x_row + tid));
        smem_x[m][tid + THREADS] = __bfloat162float(__ldg(x_row + tid + THREADS));
    }
    __syncthreads();

    const __nv_bfloat16* head_w = w_kn + (unsigned long long)head * HEAD_WEIGHT_STRIDE;

    float acc[ROWS][8];
    #pragma unroll
    for (unsigned m = 0; m < ROWS; ++m) {
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            acc[m][j] = 0.0f;
        }
    }

    for (unsigned k = g; k < HEAD_DIM; k += 16u) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
            head_w + (unsigned long long)k * LATENT + n_base + c * 8u));
        float wf[8];
        unpack_bf16x8(wv, wf);
        #pragma unroll
        for (unsigned m = 0; m < ROWS; ++m) {
            const float xv = smem_x[m][k];
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                acc[m][j] += xv * wf[j];
            }
        }
    }

    #pragma unroll
    for (unsigned m = 0; m < ROWS; ++m) {
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            smem_red[g][c * 8u + j] = acc[m][j];
        }
        __syncthreads();
        if (tid < SMALL_M_KEY_NTILE) {
            float sum = 0.0f;
            #pragma unroll
            for (unsigned gg = 0; gg < 16u; ++gg) {
                sum += smem_red[gg][tid];
            }
            y_tm[(unsigned long long)m * (SMALL_M_HEADS * LATENT) +
                 (unsigned long long)head * LATENT + n_base + tid] =
                __float2bfloat16(sum);
        }
        if (m + 1u < ROWS) {
            __syncthreads();
        }
    }
}

// Token-major small-M (1..=8) value absorption:
//   x_tm: [rows, 64, 512] BF16
//   w_nk: packed [64, 2, 256, 512] BF16 (head stride = HEAD_WEIGHT_STRIDE, contiguous along K=512)
//   y_tm: [rows, 64, 256] BF16
// 4 warps/CTA = 4 output N rows/CTA; stages x_tm[0..rows, head, 0..512] in <= 8 KB SMEM.
// Deterministic FP32 dot & warp reduction order across all rows 1..=8.
template <unsigned ROWS>
__device__ __forceinline__ void absorb_value_bank_tm_small_m_impl(
    const __nv_bfloat16* __restrict__ x_tm,
    const __nv_bfloat16* __restrict__ w_nk,
    __nv_bfloat16* __restrict__ y_tm,
    uint4 (&sx_u4)[8][LATENT / 8u]) {
    const unsigned n_base = blockIdx.x * 4u;
    const unsigned head = blockIdx.y;
    if (head >= SMALL_M_HEADS || n_base >= HEAD_DIM) return;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5u;
    const unsigned lane = tid & 31u;
    const unsigned n = n_base + warp;

    constexpr unsigned K_VECS = LATENT / 8u;  // 64 uint4 vectors = 512 BF16s

    const unsigned total_vecs = ROWS * K_VECS;
    for (unsigned idx = tid; idx < total_vecs; idx += THREADS) {
        const unsigned m = idx / K_VECS;
        const unsigned kv = idx % K_VECS;
        const uint4* x_row = reinterpret_cast<const uint4*>(
            x_tm + (unsigned long long)m * (SMALL_M_HEADS * LATENT) +
            (unsigned long long)head * LATENT);
        sx_u4[m][kv] = __ldg(x_row + kv);
    }
    __syncthreads();

    const __nv_bfloat16* head_w = w_nk + (unsigned long long)head * HEAD_WEIGHT_STRIDE;
    const uint4* w_row = reinterpret_cast<const uint4*>(
        head_w + (unsigned long long)n * LATENT);

    float acc[ROWS];
    #pragma unroll
    for (unsigned m = 0; m < ROWS; ++m) {
        acc[m] = 0.0f;
    }

    #pragma unroll
    for (unsigned iter = 0; iter < 2u; ++iter) {
        const unsigned kv = iter * 32u + lane;
        const uint4 wv = __ldg(w_row + kv);
        float wf[8];
        unpack_bf16x8(wv, wf);
        #pragma unroll
        for (unsigned m = 0; m < ROWS; ++m) {
            const uint4 xv = sx_u4[m][kv];
            float xf[8];
            unpack_bf16x8(xv, xf);
            float partial = 0.0f;
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                partial += xf[j] * wf[j];
            }
            acc[m] += partial;
        }
    }

    #pragma unroll
    for (unsigned m = 0; m < ROWS; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned m = 0; m < ROWS; ++m) {
            y_tm[(unsigned long long)m * (SMALL_M_HEADS * HEAD_DIM) +
                 (unsigned long long)head * HEAD_DIM + n] =
                __float2bfloat16(acc[m]);
        }
    }
}

// Fused deterministic BF16 small-M (1..=8) GEMV for DSA indexer_k + compressor_gate.
// 1 warp per output row across k_out_dim + g_out_dim; reads each weight row once via uint4
// and accumulates in identical K-order for rows=1 and rows=2..=8.
template <unsigned ROWS>
__device__ __forceinline__ void indexer_kg_bf16_small_m_impl(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_k,
    const __nv_bfloat16* __restrict__ w_g,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_g,
    uint32_t k_dim,
    uint32_t k_out_dim,
    uint32_t g_out_dim) {
    const unsigned warp = threadIdx.x >> 5u;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned global_out = blockIdx.x * 4u + warp;
    if (global_out >= k_out_dim + g_out_dim) return;

    const bool is_g = global_out >= k_out_dim;
    const unsigned out_row = is_g ? (global_out - k_out_dim) : global_out;
    const __nv_bfloat16* w_ptr = (is_g ? w_g : w_k) + (unsigned long long)out_row * k_dim;
    __nv_bfloat16* y_ptr = is_g ? out_g : out_k;
    const unsigned out_stride = is_g ? g_out_dim : k_out_dim;

    const unsigned k_vecs = k_dim >> 3u;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_ptr);

    float acc[ROWS];
    #pragma unroll
    for (unsigned m = 0; m < ROWS; ++m) {
        acc[m] = 0.0f;
    }

    for (unsigned kv = lane; kv < k_vecs; kv += 32u) {
        const uint4 wv = __ldg(w_vec + kv);
        float wf[8];
        unpack_bf16x8(wv, wf);
        #pragma unroll
        for (unsigned m = 0; m < ROWS; ++m) {
            const uint4* x_vec = reinterpret_cast<const uint4*>(
                x_bf16 + (unsigned long long)m * k_dim);
            const uint4 xv = __ldg(x_vec + kv);
            float xf[8];
            unpack_bf16x8(xv, xf);
            float partial = 0.0f;
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                partial += xf[j] * wf[j];
            }
            acc[m] += partial;
        }
    }

    #pragma unroll
    for (unsigned m = 0; m < ROWS; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned m = 0; m < ROWS; ++m) {
            y_ptr[(unsigned long long)m * out_stride + out_row] =
                __float2bfloat16(acc[m]);
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(THREADS) void atlas_glm53_dsa_absorb_key_bank_tm_small_m(
    const __nv_bfloat16* x_tm,
    const __nv_bfloat16* w_kn,
    __nv_bfloat16* y_tm,
    uint32_t rows) {
    __shared__ float smem_x[8][HEAD_DIM];
    __shared__ float smem_red[16][SMALL_M_KEY_NTILE + 1];
    switch (rows) {
        case 1: absorb_key_bank_tm_small_m_impl<1>(x_tm, w_kn, y_tm, smem_x, smem_red); break;
        case 2: absorb_key_bank_tm_small_m_impl<2>(x_tm, w_kn, y_tm, smem_x, smem_red); break;
        case 3: absorb_key_bank_tm_small_m_impl<3>(x_tm, w_kn, y_tm, smem_x, smem_red); break;
        case 4: absorb_key_bank_tm_small_m_impl<4>(x_tm, w_kn, y_tm, smem_x, smem_red); break;
        case 5: absorb_key_bank_tm_small_m_impl<5>(x_tm, w_kn, y_tm, smem_x, smem_red); break;
        case 6: absorb_key_bank_tm_small_m_impl<6>(x_tm, w_kn, y_tm, smem_x, smem_red); break;
        case 7: absorb_key_bank_tm_small_m_impl<7>(x_tm, w_kn, y_tm, smem_x, smem_red); break;
        case 8: absorb_key_bank_tm_small_m_impl<8>(x_tm, w_kn, y_tm, smem_x, smem_red); break;
        default: break;
    }
}

extern "C" __global__ __launch_bounds__(THREADS) void atlas_glm53_dsa_absorb_value_bank_tm_small_m(
    const __nv_bfloat16* x_tm,
    const __nv_bfloat16* w_nk,
    __nv_bfloat16* y_tm,
    uint32_t rows) {
    __shared__ __align__(16) uint4 sx_u4[8][LATENT / 8u];
    switch (rows) {
        case 1: absorb_value_bank_tm_small_m_impl<1>(x_tm, w_nk, y_tm, sx_u4); break;
        case 2: absorb_value_bank_tm_small_m_impl<2>(x_tm, w_nk, y_tm, sx_u4); break;
        case 3: absorb_value_bank_tm_small_m_impl<3>(x_tm, w_nk, y_tm, sx_u4); break;
        case 4: absorb_value_bank_tm_small_m_impl<4>(x_tm, w_nk, y_tm, sx_u4); break;
        case 5: absorb_value_bank_tm_small_m_impl<5>(x_tm, w_nk, y_tm, sx_u4); break;
        case 6: absorb_value_bank_tm_small_m_impl<6>(x_tm, w_nk, y_tm, sx_u4); break;
        case 7: absorb_value_bank_tm_small_m_impl<7>(x_tm, w_nk, y_tm, sx_u4); break;
        case 8: absorb_value_bank_tm_small_m_impl<8>(x_tm, w_nk, y_tm, sx_u4); break;
        default: break;
    }
}

extern "C" __global__ __launch_bounds__(THREADS) void atlas_glm53_dsa_indexer_kg_bf16_small_m(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* w_k,
    const __nv_bfloat16* w_g,
    __nv_bfloat16* out_k,
    __nv_bfloat16* out_g,
    uint32_t rows,
    uint32_t k_dim,
    uint32_t k_out_dim,
    uint32_t g_out_dim) {
    switch (rows) {
        case 1: indexer_kg_bf16_small_m_impl<1>(x_bf16, w_k, w_g, out_k, out_g, k_dim, k_out_dim, g_out_dim); break;
        case 2: indexer_kg_bf16_small_m_impl<2>(x_bf16, w_k, w_g, out_k, out_g, k_dim, k_out_dim, g_out_dim); break;
        case 3: indexer_kg_bf16_small_m_impl<3>(x_bf16, w_k, w_g, out_k, out_g, k_dim, k_out_dim, g_out_dim); break;
        case 4: indexer_kg_bf16_small_m_impl<4>(x_bf16, w_k, w_g, out_k, out_g, k_dim, k_out_dim, g_out_dim); break;
        case 5: indexer_kg_bf16_small_m_impl<5>(x_bf16, w_k, w_g, out_k, out_g, k_dim, k_out_dim, g_out_dim); break;
        case 6: indexer_kg_bf16_small_m_impl<6>(x_bf16, w_k, w_g, out_k, out_g, k_dim, k_out_dim, g_out_dim); break;
        case 7: indexer_kg_bf16_small_m_impl<7>(x_bf16, w_k, w_g, out_k, out_g, k_dim, k_out_dim, g_out_dim); break;
        case 8: indexer_kg_bf16_small_m_impl<8>(x_bf16, w_k, w_g, out_k, out_g, k_dim, k_out_dim, g_out_dim); break;
        default: break;
    }
}
