// SPDX-License-Identifier: AGPL-3.0-only
//
// Clean-room CUDA kernels for Looped-Qwen3.8-Flash-Next (ckpt_final v3) & LoopCD:
//   - Rank-r low-rank projections (LoRA r<=32, dflash_bridges r=64, entry/mixer r=128)
//   - HCWorkspaceEntry grouped RMSNorm + stream RMS matching
//   - HCCrossPassMixer grouped RMSNorm + residual kappa scaling
//   - DFlash bridge RMSNorm
//   - LoopCD-Hidden (outlier-masked contrast + masked RMS-matching) & LoopCD-Logits

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) {
        smem[wid] = v;
    }
    __syncthreads();
    float total = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        total = warp_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    return smem[0];
}

__global__ void proj_down_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ a,
    float* __restrict__ tmp,
    uint32_t rows,
    uint32_t k_dim,
    uint32_t rank,
    uint32_t in_stride
) {
    // 8 warps per block (256 threads); each warp computes one (row, r) dot product.
    const uint32_t warp_global = (blockIdx.x * 8u) + (threadIdx.x >> 5);
    const uint32_t total = rows * rank;
    if (warp_global >= total) {
        return;
    }
    const uint32_t row = warp_global / rank;
    const uint32_t r = warp_global % rank;
    const uint32_t lane = threadIdx.x & 31u;
    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * in_stride;
    const float* a_row = a + static_cast<size_t>(r) * k_dim;
    float acc = 0.0f;
    for (uint32_t k = lane; k < k_dim; k += 32u) {
        acc += bf16_to_f32(x_row[k]) * a_row[k];
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        tmp[static_cast<size_t>(row) * rank + r] = acc;
    }
}

__global__ void proj_up_add_bf16_kernel(
    const float* __restrict__ tmp,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    uint32_t rows,
    uint32_t out_dim,
    uint32_t rank,
    uint32_t out_stride,
    float alpha
) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= rows || n >= out_dim) {
        return;
    }
    const float* tmp_row = tmp + static_cast<size_t>(row) * rank;
    const float* b_row = b + static_cast<size_t>(n) * rank;
    float acc = 0.0f;
    for (uint32_t r = 0; r < rank; ++r) {
        acc += tmp_row[r] * b_row[r];
    }
    const size_t idx = static_cast<size_t>(row) * out_stride + n;
    out[idx] = f32_to_bf16(bf16_to_f32(out[idx]) + alpha * acc);
}

__global__ void workspace_entry_prep_kernel(
    const __nv_bfloat16* __restrict__ m_prev,
    const __nv_bfloat16* __restrict__ anchor,
    const float* __restrict__ norm_s,
    const float* __restrict__ norm_a,
    __nv_bfloat16* __restrict__ cat_out,
    __nv_bfloat16* __restrict__ x_out,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t hc_count,
    float gs_eff,
    float eps
) {
    __shared__ float smem[8];
    const uint32_t row = blockIdx.x;
    const uint32_t s = blockIdx.y;
    if (row >= rows || s >= hc_count) {
        return;
    }
    const uint32_t width = hc_count * hidden_size;
    const size_t base = static_cast<size_t>(row) * width + static_cast<size_t>(s) * hidden_size;
    float sq_s = 0.0f;
    float sq_a = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        const float vs = bf16_to_f32(m_prev[base + c]);
        const float va = bf16_to_f32(anchor[base + c]);
        sq_s += vs * vs;
        sq_a += va * va;
    }
    const float mean_s = block_sum_256(sq_s, smem) / static_cast<float>(hidden_size);
    const float mean_a = block_sum_256(sq_a, smem) / static_cast<float>(hidden_size);
    const float inv_rms_s = rsqrtf(mean_s + eps);
    const float inv_rms_a = rsqrtf(mean_a + eps);
    const float rms_anc = sqrtf(mean_a + eps);

    const size_t cat_s_base =
        static_cast<size_t>(row) * (2u * width) + static_cast<size_t>(s) * hidden_size;
    const size_t cat_a_base = cat_s_base + width;
    const size_t w_base = static_cast<size_t>(s) * hidden_size;
    for (uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        const float vs = bf16_to_f32(m_prev[base + c]);
        const float va = bf16_to_f32(anchor[base + c]);
        const float ns = vs * inv_rms_s * norm_s[w_base + c];
        const float na = va * inv_rms_a * norm_a[w_base + c];
        cat_out[cat_s_base + c] = f32_to_bf16(ns);
        cat_out[cat_a_base + c] = f32_to_bf16(na);
        const float s_hat = ns * rms_anc;
        x_out[base + c] = f32_to_bf16(va + gs_eff * (s_hat - va));
    }
}

__global__ void cross_pass_mixer_prep_kernel(
    const __nv_bfloat16* __restrict__ m_prev,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ u_out,
    __nv_bfloat16* __restrict__ x_inout,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t hc_count,
    float dk_eff,
    float eps
) {
    __shared__ float smem[8];
    const uint32_t row = blockIdx.x;
    const uint32_t s = blockIdx.y;
    if (row >= rows || s >= hc_count) {
        return;
    }
    const uint32_t width = hc_count * hidden_size;
    const size_t base = static_cast<size_t>(row) * width + static_cast<size_t>(s) * hidden_size;
    float sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        const float v = bf16_to_f32(m_prev[base + c]);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum_256(sq, smem) / static_cast<float>(hidden_size) + eps);
    const size_t w_base = static_cast<size_t>(s) * hidden_size;
    const float scale_x = 1.0f + dk_eff;
    for (uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        const float v = bf16_to_f32(m_prev[base + c]);
        u_out[base + c] = f32_to_bf16(v * inv_rms * norm_w[w_base + c]);
        x_inout[base + c] = f32_to_bf16(bf16_to_f32(x_inout[base + c]) * scale_x);
    }
}

__global__ void dflash_bridge_norm_kernel(
    const __nv_bfloat16* __restrict__ tap,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ u_out,
    uint32_t rows,
    uint32_t hidden_size,
    float eps
) {
    __shared__ float smem[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t base = static_cast<size_t>(row) * hidden_size;
    float sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        const float v = bf16_to_f32(tap[base + c]);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum_256(sq, smem) / static_cast<float>(hidden_size) + eps);
    for (uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        u_out[base + c] = f32_to_bf16(bf16_to_f32(tap[base + c]) * inv_rms * norm_w[c]);
    }
}

__global__ void loop_cd_hidden_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ ref_hidden,
    uint32_t rows,
    uint32_t width,
    float omega,
    uint32_t rms_match
) {
    __shared__ float smem[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t base = static_cast<size_t>(row) * width;
    float sq_all = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += 256u) {
        const float h = bf16_to_f32(hidden[base + c]);
        sq_all += h * h;
    }
    const float rms_prev = sqrtf(block_sum_256(sq_all, smem) / static_cast<float>(width) + 1e-6f);
    const float thresh = 8.0f * rms_prev;

    float kept_prev_sq = 0.0f;
    float kept_cd_sq = 0.0f;
    float kept_cnt = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += 256u) {
        const float h = bf16_to_f32(hidden[base + c]);
        if (fabsf(h) <= thresh) {
            const float r = bf16_to_f32(ref_hidden[base + c]);
            const float h_cd = h + omega * (h - r);
            kept_prev_sq += h * h;
            kept_cd_sq += h_cd * h_cd;
            kept_cnt += 1.0f;
        }
    }
    const float total_prev_sq = block_sum_256(kept_prev_sq, smem);
    const float total_cd_sq = block_sum_256(kept_cd_sq, smem);
    const float total_cnt = block_sum_256(kept_cnt, smem);
    float gain = 1.0f;
    if (rms_match != 0u && total_cnt > 0.0f && total_cd_sq > 0.0f) {
        gain = sqrtf((total_prev_sq / total_cnt + 1e-6f) / (total_cd_sq / total_cnt + 1e-6f));
    }
    for (uint32_t c = threadIdx.x; c < width; c += 256u) {
        const float h = bf16_to_f32(hidden[base + c]);
        if (fabsf(h) <= thresh) {
            const float r = bf16_to_f32(ref_hidden[base + c]);
            hidden[base + c] = f32_to_bf16((h + omega * (h - r)) * gain);
        }
    }
}

__global__ void loop_cd_logits_kernel(
    __nv_bfloat16* __restrict__ logits,
    const __nv_bfloat16* __restrict__ ref_logits,
    uint32_t n_elems,
    float omega
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) {
        return;
    }
    const float a = bf16_to_f32(logits[i]);
    const float b = bf16_to_f32(ref_logits[i]);
    logits[i] = f32_to_bf16((1.0f + omega) * a - omega * b);
}

}  // namespace

extern "C" int atlas_loop_proj_down_f32(
    const void* x_bf16,
    const float* a_f32,
    float* tmp_f32,
    uint32_t rows,
    uint32_t k_dim,
    uint32_t rank,
    uint32_t in_stride,
    uint64_t stream
) {
    if (rows == 0 || rank == 0) {
        return 0;
    }
    const uint32_t warps = rows * rank;
    const uint32_t blocks = (warps + 7u) / 8u;
    proj_down_f32_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        a_f32,
        tmp_f32,
        rows,
        k_dim,
        rank,
        in_stride
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int atlas_loop_proj_up_add_bf16(
    const float* tmp_f32,
    const float* b_f32,
    void* out_bf16,
    uint32_t rows,
    uint32_t out_dim,
    uint32_t rank,
    uint32_t out_stride,
    float alpha,
    uint64_t stream
) {
    if (rows == 0 || out_dim == 0 || rank == 0) {
        return 0;
    }
    const dim3 block(256, 1, 1);
    const dim3 grid((out_dim + 255u) / 256u, rows, 1u);
    proj_up_add_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        tmp_f32,
        b_f32,
        static_cast<__nv_bfloat16*>(out_bf16),
        rows,
        out_dim,
        rank,
        out_stride,
        alpha
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int atlas_loop_workspace_entry_prep_bf16(
    const void* m_prev_bf16,
    const void* anchor_bf16,
    const float* norm_s_f32,
    const float* norm_a_f32,
    void* cat_out_bf16,
    void* x_out_bf16,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t hc_count,
    float gs_eff,
    float eps,
    uint64_t stream
) {
    if (rows == 0) {
        return 0;
    }
    const dim3 grid(rows, hc_count, 1u);
    workspace_entry_prep_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(m_prev_bf16),
        static_cast<const __nv_bfloat16*>(anchor_bf16),
        norm_s_f32,
        norm_a_f32,
        static_cast<__nv_bfloat16*>(cat_out_bf16),
        static_cast<__nv_bfloat16*>(x_out_bf16),
        rows,
        hidden_size,
        hc_count,
        gs_eff,
        eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int atlas_loop_cross_pass_mixer_prep_bf16(
    const void* m_prev_bf16,
    const float* norm_f32,
    void* u_out_bf16,
    void* x_inout_bf16,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t hc_count,
    float dk_eff,
    float eps,
    uint64_t stream
) {
    if (rows == 0) {
        return 0;
    }
    const dim3 grid(rows, hc_count, 1u);
    cross_pass_mixer_prep_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(m_prev_bf16),
        norm_f32,
        static_cast<__nv_bfloat16*>(u_out_bf16),
        static_cast<__nv_bfloat16*>(x_inout_bf16),
        rows,
        hidden_size,
        hc_count,
        dk_eff,
        eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int atlas_loop_dflash_bridge_norm_bf16(
    const void* tap_bf16,
    const float* norm_f32,
    void* u_out_bf16,
    uint32_t rows,
    uint32_t hidden_size,
    float eps,
    uint64_t stream
) {
    if (rows == 0) {
        return 0;
    }
    dflash_bridge_norm_kernel<<<rows, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(tap_bf16),
        norm_f32,
        static_cast<__nv_bfloat16*>(u_out_bf16),
        rows,
        hidden_size,
        eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int atlas_loop_cd_hidden_bf16(
    void* hidden_bf16,
    const void* ref_bf16,
    uint32_t rows,
    uint32_t width,
    float omega,
    uint32_t rms_match,
    uint64_t stream
) {
    if (rows == 0) {
        return 0;
    }
    loop_cd_hidden_kernel<<<rows, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(hidden_bf16),
        static_cast<const __nv_bfloat16*>(ref_bf16),
        rows,
        width,
        omega,
        rms_match
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int atlas_loop_cd_logits_bf16(
    void* logits_bf16,
    const void* ref_bf16,
    uint32_t n_elems,
    float omega,
    uint64_t stream
) {
    if (n_elems == 0) {
        return 0;
    }
    const uint32_t blocks = (n_elems + 255u) / 256u;
    loop_cd_logits_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(logits_bf16),
        static_cast<const __nv_bfloat16*>(ref_bf16),
        n_elems,
        omega
    );
    return static_cast<int>(cudaGetLastError());
}
