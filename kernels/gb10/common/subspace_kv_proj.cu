// SPDX-License-Identifier: AGPL-3.0-only
//
// Subspace Protection for KV Cache: Projection & Oja Basis Update (Theorem #17):
//   - `subspace_kv_project_bf16`: projects incoming K/V onto rank-r BF16 basis U_r
//       c_t = U_r^T x_t -> subspace_{k,v}_pool[block, off, kv_head, 0..r-1]
//       x_perp = x_t - U_r c_t -> {k,v}_resid (safe in-place or out-of-place)
//   - `subspace_kv_oja_update_bf16`: online Oja + Gram-Schmidt orthonormalization
//       update of U_r ([num_kv_heads, head_dim, r] BF16) from prefill tokens.
// Self-contained sm_121a kernels with zero external includes and zero register spills.

#include <cuda_bf16.h>
#include <stdint.h>

namespace subspace_kv_detail {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* s_warp4, unsigned int wid, unsigned int lane) {
    v = warp_sum(v);
    if (lane == 0u) s_warp4[wid] = v;
    __syncthreads();
    if (wid == 0u) {
        float t = (lane < 4u) ? s_warp4[lane] : 0.0f;
        t = (lane < 4u) ? (t + __shfl_xor_sync(0xFu, t, 2)) : 0.0f;
        t = (lane < 4u) ? (t + __shfl_xor_sync(0xFu, t, 1)) : 0.0f;
        if (lane == 0u) s_warp4[0] = t;
    }
    __syncthreads();
    return s_warp4[0];
}

} // namespace subspace_kv_detail

// Project K and V onto top-r BF16 bases U_k, U_v, write c_t into paged sidecar pools,
// and emit orthogonal residuals k_perp = k - U_k c_k, v_perp = v - U_v c_v.
//   key / value          : [num_tokens, key_stride / value_stride] BF16
//   u_k / u_v            : [num_kv_heads, head_dim, r] BF16 row-major
//   subspace_k_pool / v  : [num_blocks, block_size, num_kv_heads, r] BF16
//   k_resid / v_resid    : [num_tokens, key_resid_stride / val_resid_stride] BF16 (may alias key/value)
//   slot_mapping         : [num_tokens] int64_t
//   r                    : subspace rank in 1..=16
//   head_dim             : <= 512
// Grid: (num_tokens, num_kv_heads, 1)  Block: (128, 1, 1)
extern "C" __global__ void subspace_kv_project_bf16(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const __nv_bfloat16* __restrict__ u_k,
    const __nv_bfloat16* __restrict__ u_v,
    __nv_bfloat16* __restrict__ subspace_k_pool,
    __nv_bfloat16* __restrict__ subspace_v_pool,
    __nv_bfloat16* __restrict__ k_resid,
    __nv_bfloat16* __restrict__ v_resid,
    const long long* __restrict__ slot_mapping,
    unsigned int num_tokens,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int subspace_rank,
    unsigned int block_size,
    unsigned int key_stride,
    unsigned int value_stride,
    unsigned int key_resid_stride,
    unsigned int value_resid_stride
) {
    const unsigned int tok = blockIdx.x;
    const unsigned int kv_head = blockIdx.y;
    if (tok >= num_tokens || kv_head >= num_kv_heads) return;
    if (subspace_rank == 0u || subspace_rank > 16u || head_dim == 0u || head_dim > 512u) return;

    const long long slot = slot_mapping[tok];
    if (slot < 0) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    const unsigned int block_idx = static_cast<unsigned int>(slot / static_cast<long long>(block_size));
    const unsigned int block_off = static_cast<unsigned int>(slot % static_cast<long long>(block_size));
    const unsigned long long pool_off =
        ((static_cast<unsigned long long>(block_idx) * block_size + block_off) * num_kv_heads + kv_head) *
        subspace_rank;

    __shared__ float s_vec[512];
    __shared__ float s_c[16];
    __shared__ float s_warp[4];

    // ---- K side ----
    const __nv_bfloat16* k_src = key + static_cast<unsigned long long>(tok) * key_stride +
                                 static_cast<unsigned long long>(kv_head) * head_dim;
    const __nv_bfloat16* uk_base = u_k + static_cast<unsigned long long>(kv_head) * head_dim * subspace_rank;
    __nv_bfloat16* k_dst = k_resid + static_cast<unsigned long long>(tok) * key_resid_stride +
                           static_cast<unsigned long long>(kv_head) * head_dim;

    for (unsigned int d = tid; d < head_dim; d += 128u) {
        s_vec[d] = __bfloat162float(k_src[d]);
    }
    __syncthreads();

    for (unsigned int j = 0u; j < subspace_rank; ++j) {
        float acc = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += 128u) {
            acc = fmaf(__bfloat162float(uk_base[d * subspace_rank + j]), s_vec[d], acc);
        }
        const float cj = subspace_kv_detail::block_sum_128(acc, s_warp, wid, lane);
        if (tid == 0u) {
            s_c[j] = cj;
            subspace_k_pool[pool_off + j] = __float2bfloat16_rn(cj);
        }
    }
    __syncthreads();

    for (unsigned int d = tid; d < head_dim; d += 128u) {
        float x_perp = s_vec[d];
        for (unsigned int j = 0u; j < subspace_rank; ++j) {
            x_perp = fmaf(-__bfloat162float(uk_base[d * subspace_rank + j]), s_c[j], x_perp);
        }
        k_dst[d] = __float2bfloat16_rn(x_perp);
    }
    __syncthreads();

    // ---- V side ----
    const __nv_bfloat16* v_src = value + static_cast<unsigned long long>(tok) * value_stride +
                                 static_cast<unsigned long long>(kv_head) * head_dim;
    const __nv_bfloat16* uv_base = u_v + static_cast<unsigned long long>(kv_head) * head_dim * subspace_rank;
    __nv_bfloat16* v_dst = v_resid + static_cast<unsigned long long>(tok) * value_resid_stride +
                           static_cast<unsigned long long>(kv_head) * head_dim;

    for (unsigned int d = tid; d < head_dim; d += 128u) {
        s_vec[d] = __bfloat162float(v_src[d]);
    }
    __syncthreads();

    for (unsigned int j = 0u; j < subspace_rank; ++j) {
        float acc = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += 128u) {
            acc = fmaf(__bfloat162float(uv_base[d * subspace_rank + j]), s_vec[d], acc);
        }
        const float cj = subspace_kv_detail::block_sum_128(acc, s_warp, wid, lane);
        if (tid == 0u) {
            s_c[j] = cj;
            subspace_v_pool[pool_off + j] = __float2bfloat16_rn(cj);
        }
    }
    __syncthreads();

    for (unsigned int d = tid; d < head_dim; d += 128u) {
        float x_perp = s_vec[d];
        for (unsigned int j = 0u; j < subspace_rank; ++j) {
            x_perp = fmaf(-__bfloat162float(uv_base[d * subspace_rank + j]), s_c[j], x_perp);
        }
        v_dst[d] = __float2bfloat16_rn(x_perp);
    }
}

// Online Oja subspace iteration + Modified Gram-Schmidt orthonormalization on U_r.
//   tokens       : [num_tokens, token_stride] BF16 (e.g. K or V prefill vectors)
//   u_basis      : [num_kv_heads, head_dim, r] BF16 (in/out)
//   num_tokens   : number of sample tokens
//   num_kv_heads : KV heads
//   head_dim     : <= 256
//   subspace_rank: r in 1..=16
//   token_stride : stride between tokens in BF16 elements
//   eta          : Oja step size (e.g. 0.05f)
// Grid: (num_kv_heads, 1, 1)  Block: (128, 1, 1)
extern "C" __global__ void subspace_kv_oja_update_bf16(
    const __nv_bfloat16* __restrict__ tokens,
    __nv_bfloat16* __restrict__ u_basis,
    unsigned int num_tokens,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int subspace_rank,
    unsigned int token_stride,
    float eta
) {
    const unsigned int kv_head = blockIdx.x;
    if (kv_head >= num_kv_heads) return;
    if (subspace_rank == 0u || subspace_rank > 16u || head_dim == 0u || head_dim > 256u) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;

    __shared__ float s_u[256][16];
    __shared__ float s_x[256];
    __shared__ float s_c[16];
    __shared__ float s_warp[4];

    __nv_bfloat16* u_ptr = u_basis + static_cast<unsigned long long>(kv_head) * head_dim * subspace_rank;
    for (unsigned int d = tid; d < head_dim; d += 128u) {
        for (unsigned int j = 0u; j < subspace_rank; ++j) {
            s_u[d][j] = __bfloat162float(u_ptr[d * subspace_rank + j]);
        }
    }
    __syncthreads();

    for (unsigned int t = 0u; t < num_tokens; ++t) {
        const __nv_bfloat16* x_ptr = tokens + static_cast<unsigned long long>(t) * token_stride +
                                     static_cast<unsigned long long>(kv_head) * head_dim;
        for (unsigned int d = tid; d < head_dim; d += 128u) {
            s_x[d] = __bfloat162float(x_ptr[d]);
        }
        __syncthreads();

        for (unsigned int j = 0u; j < subspace_rank; ++j) {
            float acc = 0.0f;
            for (unsigned int d = tid; d < head_dim; d += 128u) {
                acc = fmaf(s_u[d][j], s_x[d], acc);
            }
            const float cj = subspace_kv_detail::block_sum_128(acc, s_warp, wid, lane);
            if (tid == 0u) s_c[j] = cj;
        }
        __syncthreads();

        // Oja step: u_j <- u_j + eta * c_j * (x - sum_{i<=j} c_i u_i)
        for (unsigned int d = tid; d < head_dim; d += 128u) {
            float resid = s_x[d];
            for (unsigned int j = 0u; j < subspace_rank; ++j) {
                resid = fmaf(-s_c[j], s_u[d][j], resid);
                s_u[d][j] = fmaf(eta * s_c[j], resid, s_u[d][j]);
            }
        }
        __syncthreads();
    }

    // Modified Gram-Schmidt orthonormalization over s_u[:, 0..r-1]
    for (unsigned int j = 0u; j < subspace_rank; ++j) {
        for (unsigned int i = 0u; i < j; ++i) {
            float dot = 0.0f;
            for (unsigned int d = tid; d < head_dim; d += 128u) {
                dot = fmaf(s_u[d][i], s_u[d][j], dot);
            }
            const float proj = subspace_kv_detail::block_sum_128(dot, s_warp, wid, lane);
            for (unsigned int d = tid; d < head_dim; d += 128u) {
                s_u[d][j] = fmaf(-proj, s_u[d][i], s_u[d][j]);
            }
            __syncthreads();
        }
        float nsq = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += 128u) {
            nsq = fmaf(s_u[d][j], s_u[d][j], nsq);
        }
        const float norm2 = subspace_kv_detail::block_sum_128(nsq, s_warp, wid, lane);
        const float inv_n = (norm2 > 1e-12f) ? rsqrtf(norm2) : 0.0f;
        for (unsigned int d = tid; d < head_dim; d += 128u) {
            s_u[d][j] *= inv_n;
        }
        __syncthreads();
    }

    for (unsigned int d = tid; d < head_dim; d += 128u) {
        for (unsigned int j = 0u; j < subspace_rank; ++j) {
            u_ptr[d * subspace_rank + j] = __float2bfloat16_rn(s_u[d][j]);
        }
    }
}
