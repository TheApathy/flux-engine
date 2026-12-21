// SPDX-License-Identifier: AGPL-3.0-only

// Muse Glimmer 1.5 elementwise & normalization helpers for SM121.
//
// - `rms_norm_unit_bf16`: weight-less unit RMSNorm (`MuseGlimmerRMSNorm(with_scale=False)`)
//   used by `embed_tokens` and `self_attn.{q,k}` normalization.
// - `rms_norm_abs_bf16`: absolute-weight RMSNorm (`x * rsqrt(mean(x^2)+eps) * w`)
//   used by final `model.language_model.norm` (decoder layer norms use offset `1+w`
//   from `common/rms_norm.cu`).

#include <cuda_bf16.h>
#include <math.h>

__device__ __forceinline__ float mg_warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

__device__ __forceinline__ float mg_block_reduce_sum(float val) {
    __shared__ float warp_sums[32];
    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int lane_id = threadIdx.x & 31u;
    val = mg_warp_reduce_sum(val);
    if (lane_id == 0u) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0u) {
        const unsigned int n_warps = (blockDim.x + 31u) >> 5;
        float w = (lane_id < n_warps) ? warp_sums[lane_id] : 0.0f;
        w = mg_warp_reduce_sum(w);
        if (lane_id == 0u) {
            warp_sums[0] = w;
        }
    }
    __syncthreads();
    return warp_sums[0];
}

// Grid: (num_rows, 1, 1), Block: (min(256, rounded_threads), 1, 1)
// Note: `input` and `output` may alias for in-place RMSNorm, so neither carries `__restrict__`.
extern "C" __global__ void rms_norm_unit_bf16(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    unsigned int dim,
    float eps
) {
    const unsigned int row = blockIdx.x;
    const __nv_bfloat16* x = input + static_cast<size_t>(row) * dim;
    __nv_bfloat16* out = output + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __bfloat162float(x[i]);
        sum_sq += v * v;
    }
    const float total_sq = mg_block_reduce_sum(sum_sq);
    const float rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __bfloat162float(x[i]);
        out[i] = __float2bfloat16(v * rms);
    }
}

// Grid: (num_rows, 1, 1), Block: (256, 1, 1)
// Note: `input` and `output` may alias for in-place RMSNorm; only `weight` is `__restrict__`.
extern "C" __global__ void rms_norm_abs_bf16(
    const __nv_bfloat16* input,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* output,
    unsigned int dim,
    float eps
) {
    const unsigned int row = blockIdx.x;
    const __nv_bfloat16* x = input + static_cast<size_t>(row) * dim;
    __nv_bfloat16* out = output + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __bfloat162float(x[i]);
        sum_sq += v * v;
    }
    const float total_sq = mg_block_reduce_sum(sum_sq);
    const float rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __bfloat162float(x[i]);
        const float w = __bfloat162float(weight[i]);
        out[i] = __float2bfloat16(v * rms * w);
    }
}
