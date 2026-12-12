// SPDX-License-Identifier: AGPL-3.0-only
//
// SM121/SM120 Persistent Spine Fusion kernels for Qwen4 (Flash-Next H=2560/E=512
// and 35B-A3B H=2048/E=256):
//   1. qwen4_rmsnorm_router_shared_gate_fused_bf16:
//      Single-launch PDL-ready RMSNorm + packed [E+16, H] MoE router logits (FP32)
//      + scalar shared_expert_gate sigmoid (FP32), zero global norm round-trip.
//   2. qwen4_hc_pdl_decode_m64_bf16:
//      3-stage PDL decode hyperconnection across M=1..64: 4x4 Sinkhorn-Knopp
//      manifold projection + 4-stream mixing + group-RMSNorm stream collapse.
//   3. qwen4_moe_shared_blend_rmsnorm_fp8_epilogue:
//      Fused residual + routed-MoE + gated shared-expert blend + next-layer RMSNorm
//      emitting both updated BF16 residual and FP8 E4M3 + per-128-block scales.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace qwen4_spine {

#ifdef QWEN4_MHC_35B
constexpr unsigned int kMaxHidden = 2048u;
#else
constexpr unsigned int kMaxHidden = 2560u;
#endif
constexpr unsigned int kMhcStreams = 4u, kBlockThreads = 256u;
constexpr unsigned int kRouterRowsPerCta = 8u, kRouterTokensPerCta = 4u;
constexpr unsigned int kFp8BlockSize = 128u;
constexpr float kFp8E4m3Max = 448.0f;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void pdl_trigger_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}
__device__ __forceinline__ float fast_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ unsigned int pack_bf16x2(float a, float b) {
    const __nv_bfloat162 packed = __floats2bfloat162_rn(a, b);
    unsigned int bits;
    memcpy(&bits, &packed, sizeof(bits));
    return bits;
}
__device__ __forceinline__ float2 unpack_bf16x2(unsigned int bits) {
    __nv_bfloat162 packed;
    memcpy(&packed, &bits, sizeof(packed));
    return __bfloat1622float2(packed);
}
__device__ __forceinline__ unsigned int pack_e4m3x4(float a, float b, float c, float d) {
    unsigned short p0, p1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(c), "f"(d));
    return static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16);
}

__device__ __forceinline__ float dot2_bf16_f32(unsigned int a_bits, unsigned int b_bits) {
    const float2 a = unpack_bf16x2(a_bits), b = unpack_bf16x2(b_bits);
    return a.x * b.x + a.y * b.y;
}
__device__ __forceinline__ float dot8_bf16_f32(uint4 a, uint4 b) {
    return dot2_bf16_f32(a.x, b.x) + dot2_bf16_f32(a.y, b.y) +
           dot2_bf16_f32(a.z, b.z) + dot2_bf16_f32(a.w, b.w);
}
__device__ __forceinline__ float sumsq2_bf16(unsigned int bits) {
    const float2 p = unpack_bf16x2(bits);
    return p.x * p.x + p.y * p.y;
}
__device__ __forceinline__ float sumsq8_bf16(uint4 v) {
    return sumsq2_bf16(v.x) + sumsq2_bf16(v.y) + sumsq2_bf16(v.z) + sumsq2_bf16(v.w);
}
__device__ __forceinline__ unsigned int apply_rms_word(
    unsigned int x_bits, unsigned int w_bits, float rinv, float weight_bias) {
    const float2 x = unpack_bf16x2(x_bits), w = unpack_bf16x2(w_bits);
    return pack_bf16x2(x.x * rinv * (weight_bias + w.x), x.y * rinv * (weight_bias + w.y));
}
__device__ __forceinline__ uint4 apply_rms_vec8(
    uint4 x_vec, uint4 w_vec, float rinv, float weight_bias) {
    return make_uint4(
        apply_rms_word(x_vec.x, w_vec.x, rinv, weight_bias),
        apply_rms_word(x_vec.y, w_vec.y, rinv, weight_bias),
        apply_rms_word(x_vec.z, w_vec.z, rinv, weight_bias),
        apply_rms_word(x_vec.w, w_vec.w, rinv, weight_bias));
}
__device__ __forceinline__ unsigned int mix4_word_bf16x2(
    unsigned int b0, unsigned int b1, unsigned int b2, unsigned int b3,
    float c0, float c1, float c2, float c3) {
    const float2 f0 = unpack_bf16x2(b0), f1 = unpack_bf16x2(b1);
    const float2 f2 = unpack_bf16x2(b2), f3 = unpack_bf16x2(b3);
    return pack_bf16x2(
        c0 * f0.x + c1 * f1.x + c2 * f2.x + c3 * f3.x,
        c0 * f0.y + c1 * f1.y + c2 * f2.y + c3 * f3.y);
}
__device__ __forceinline__ uint4 mix4_vec8_bf16(
    uint4 v0, uint4 v1, uint4 v2, uint4 v3, float c0, float c1, float c2, float c3) {
    return make_uint4(
        mix4_word_bf16x2(v0.x, v1.x, v2.x, v3.x, c0, c1, c2, c3),
        mix4_word_bf16x2(v0.y, v1.y, v2.y, v3.y, c0, c1, c2, c3),
        mix4_word_bf16x2(v0.z, v1.z, v2.z, v3.z, c0, c1, c2, c3),
        mix4_word_bf16x2(v0.w, v1.w, v2.w, v3.w, c0, c1, c2, c3));
}
__device__ __forceinline__ unsigned int norm_collapse4_word(
    unsigned int x0, unsigned int w0, unsigned int x1, unsigned int w1,
    unsigned int x2, unsigned int w2, unsigned int x3, unsigned int w3,
    const float* r, const float* g, float bias) {
    const float2 fx0 = unpack_bf16x2(x0), fw0 = unpack_bf16x2(w0);
    const float2 fx1 = unpack_bf16x2(x1), fw1 = unpack_bf16x2(w1);
    const float2 fx2 = unpack_bf16x2(x2), fw2 = unpack_bf16x2(w2);
    const float2 fx3 = unpack_bf16x2(x3), fw3 = unpack_bf16x2(w3);
    const float lo = g[0] * (fx0.x * r[0] * (bias + fw0.x)) + g[1] * (fx1.x * r[1] * (bias + fw1.x)) +
                     g[2] * (fx2.x * r[2] * (bias + fw2.x)) + g[3] * (fx3.x * r[3] * (bias + fw3.x));
    const float hi = g[0] * (fx0.y * r[0] * (bias + fw0.y)) + g[1] * (fx1.y * r[1] * (bias + fw1.y)) +
                     g[2] * (fx2.y * r[2] * (bias + fw2.y)) + g[3] * (fx3.y * r[3] * (bias + fw3.y));
    return pack_bf16x2(lo, hi);
}

__device__ __forceinline__ unsigned int blend_word_bf16x2(
    unsigned int r_bits, unsigned int m_bits, unsigned int s_bits, float shared_gate) {
    const float2 r = unpack_bf16x2(r_bits), m = unpack_bf16x2(m_bits), s = unpack_bf16x2(s_bits);
    return pack_bf16x2(r.x + m.x + shared_gate * s.x, r.y + m.y + shared_gate * s.y);
}

__device__ __forceinline__ float block_rms_rinv(
    float sum_sq, float* s_warp, float* s_rinv, unsigned int hidden_size, float eps) {
    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int lane_id = threadIdx.x & 31u;
    sum_sq = warp_sum(sum_sq);
    if (lane_id == 0u) s_warp[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0u) {
        float block_sq = warp_sum((lane_id < 8u) ? s_warp[lane_id] : 0.0f);
        if (lane_id == 0u) *s_rinv = rsqrtf(block_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    return *s_rinv;
}

}  // namespace qwen4_spine

// ---------------------------------------------------------------------------
// Kernel 1: Fused RMSNorm + Packed [E+16, H] MoE Router + Shared-Expert Gate
// Grid: (ceil((E + 1) / 8), ceil(M / 4), 1), Block: (256, 1, 1)
// Dynamic SMEM: min(4, M) * H * sizeof(__nv_bfloat16) bytes
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_rmsnorm_router_shared_gate_fused_bf16(
    const __nv_bfloat16* __restrict__ input_bf16,
    const __nv_bfloat16* __restrict__ rms_weight_bf16,
    const __nv_bfloat16* __restrict__ packed_gate_bf16,
    float* __restrict__ router_logits_f32,
    float* __restrict__ shared_gate_sigmoid_f32,
    unsigned int num_tokens, unsigned int hidden_size, unsigned int num_experts,
    float eps, float weight_bias) {
    using namespace qwen4_spine;
    if (hidden_size == 0u || hidden_size > kMaxHidden || (hidden_size & 127u) != 0u) return;

    extern __shared__ __align__(16) __nv_bfloat16 s_norm[];
    __shared__ float s_warp[8], s_rinv;

    const unsigned int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31u;
    const unsigned int token_base = blockIdx.y * kRouterTokensPerCta;
    if (token_base >= num_tokens) return;
    const unsigned int remaining = num_tokens - token_base;
    const unsigned int token_count =
        (remaining < kRouterTokensPerCta) ? remaining : kRouterTokensPerCta;
    const unsigned int vec_count = hidden_size >> 3;
    const uint4* rms_w_vec = reinterpret_cast<const uint4*>(rms_weight_bf16);

    pdl_wait();

    // Stage 1: RMSNorm once per local token directly into shared memory.
    for (unsigned int m = 0u; m < token_count; ++m) {
        const unsigned int tok = token_base + m;
        const uint4* x_row = reinterpret_cast<const uint4*>(
            input_bf16 + static_cast<unsigned long long>(tok) * hidden_size);
        uint4* s_row = reinterpret_cast<uint4*>(
            s_norm + static_cast<unsigned long long>(m) * hidden_size);

        uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
        float sum_sq = 0.0f;
    if (tid < vec_count) { v0 = x_row[tid]; sum_sq += sumsq8_bf16(v0); }
#ifndef QWEN4_MHC_35B
        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
        if (tid + kBlockThreads < vec_count) { v1 = x_row[tid + kBlockThreads]; sum_sq += sumsq8_bf16(v1); }
#endif
        const float rinv = block_rms_rinv(sum_sq, s_warp, &s_rinv, hidden_size, eps);
        if (tid < vec_count) s_row[tid] = apply_rms_vec8(v0, rms_w_vec[tid], rinv, weight_bias);
#ifndef QWEN4_MHC_35B
        if (tid + kBlockThreads < vec_count) {
            const unsigned int idx1 = tid + kBlockThreads;
            s_row[idx1] = apply_rms_vec8(v1, rms_w_vec[idx1], rinv, weight_bias);
        }
#endif
        __syncthreads();
    }

    // Stage 2: One warp per packed output row (0..E-1 router, E shared gate).
    const unsigned int out_row = blockIdx.x * kRouterRowsPerCta + warp_id;
    if (out_row <= num_experts) {
        const uint4* w_row = reinterpret_cast<const uint4*>(
            packed_gate_bf16 + static_cast<unsigned long long>(out_row) * hidden_size);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const uint4* s0 = reinterpret_cast<const uint4*>(s_norm);
        const uint4* s1 = reinterpret_cast<const uint4*>(s_norm + hidden_size);
        const uint4* s2 = reinterpret_cast<const uint4*>(s_norm + 2u * hidden_size);
        const uint4* s3 = reinterpret_cast<const uint4*>(s_norm + 3u * hidden_size);

        if (token_count == kRouterTokensPerCta) {
            for (unsigned int k = lane_id; k < vec_count; k += 32u) {
                const uint4 wv = __ldg(&w_row[k]);
                acc0 += dot8_bf16_f32(s0[k], wv);
                acc1 += dot8_bf16_f32(s1[k], wv);
                acc2 += dot8_bf16_f32(s2[k], wv);
                acc3 += dot8_bf16_f32(s3[k], wv);
            }
        } else {
            for (unsigned int k = lane_id; k < vec_count; k += 32u) {
                const uint4 wv = __ldg(&w_row[k]);
                acc0 += dot8_bf16_f32(s0[k], wv);
                if (token_count > 1u) acc1 += dot8_bf16_f32(s1[k], wv);
                if (token_count > 2u) acc2 += dot8_bf16_f32(s2[k], wv);
            }
        }

        acc0 = warp_sum(acc0);
        if (token_count > 1u) acc1 = warp_sum(acc1);
        if (token_count > 2u) acc2 = warp_sum(acc2);
        if (token_count > 3u) acc3 = warp_sum(acc3);

        if (lane_id == 0u) {
            const float vals[4] = {acc0, acc1, acc2, acc3};
            for (unsigned int m = 0u; m < token_count; ++m) {
                if (out_row < num_experts) {
                    const unsigned long long dst_idx =
                        static_cast<unsigned long long>(token_base + m) * num_experts + out_row;
                    router_logits_f32[dst_idx] = vals[m];
                } else {
                    shared_gate_sigmoid_f32[token_base + m] = fast_sigmoid(vals[m]);
                }
            }
        }
    }

    __syncthreads();
    pdl_trigger_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 2: 3-Stage PDL Decode Hyperconnection across M = 1..64
// Grid: (M, 1, 1), Block: (256, 1, 1), Dynamic SMEM: 4 * H * 2 bytes
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_hc_pdl_decode_m64_bf16(
    const __nv_bfloat16* __restrict__ hyper_bf16,
    const __nv_bfloat16* __restrict__ norm_weight_bf16,
    const float* __restrict__ mix_logits_f32,
    const float* __restrict__ collapse_logits_f32,
    __nv_bfloat16* __restrict__ hyper_mixed_bf16,
    __nv_bfloat16* __restrict__ collapsed_bf16,
    unsigned int num_tokens, unsigned int hidden_size, unsigned int sinkhorn_iters,
    float alpha_mix, float alpha_collapse, float eps, float weight_bias) {
    using namespace qwen4_spine;
    const unsigned int tok = blockIdx.x;
    if (tok >= num_tokens || hidden_size == 0u || hidden_size > kMaxHidden ||
        (hidden_size & 127u) != 0u) return;

    extern __shared__ __align__(16) __nv_bfloat16 s_mixed[];
    __shared__ float s_mat[kMhcStreams][kMhcStreams], s_wpre[kMhcStreams], s_rstd[kMhcStreams];
    __shared__ float s_warp[8][kMhcStreams];

    const unsigned int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31u;
    const unsigned int vec_count = hidden_size >> 3;

    pdl_wait();

    // Stage 1: Warp 0 projects 4x4 Sinkhorn-Knopp matrix; Warp 1 computes w_pre.
    if (warp_id == 0u) {
        const unsigned int row = lane_id >> 2, col = lane_id & 3u;
        float val = (lane_id < 16u)
            ? alpha_mix * mix_logits_f32[static_cast<unsigned long long>(tok) * 16ull + lane_id]
            : 0.0f;
        float row_max = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
        float prob = (lane_id < 16u) ? expf(val - row_max) : 0.0f;

        const unsigned int iters = (sinkhorn_iters > 0u) ? sinkhorn_iters : 1u;
    for (unsigned int it = 0u; it < iters; ++it) {
            float rsum = prob + __shfl_xor_sync(0xffffffffu, prob, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            prob = (lane_id < 16u) ? (prob / (rsum + 1e-12f)) : 0.0f;
            float csum = prob + __shfl_xor_sync(0xffffffffu, prob, 4);
            csum += __shfl_xor_sync(0xffffffffu, csum, 8);
            prob = (lane_id < 16u) ? (prob / (csum + 1e-12f)) : 0.0f;
        }
        if (lane_id < 16u) s_mat[row][col] = prob;
    } else if (warp_id == 1u && lane_id < kMhcStreams) {
        const float logit =
            alpha_collapse * collapse_logits_f32[static_cast<unsigned long long>(tok) * 4ull + lane_id];
        s_wpre[lane_id] = 0.25f / (1.0f + expf(-logit));
    }
    __syncthreads();

    // Stage 2: 4-stream manifold mixing + streaming per-stream sum-of-squares.
    const unsigned long long token_base =
        static_cast<unsigned long long>(tok) * kMhcStreams * hidden_size;
    float sum_sq[kMhcStreams] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int v = tid; v < vec_count; v += kBlockThreads) {
        const uint4 in0 = reinterpret_cast<const uint4*>(hyper_bf16 + token_base)[v];
        const uint4 in1 = reinterpret_cast<const uint4*>(hyper_bf16 + token_base + hidden_size)[v];
        const uint4 in2 = reinterpret_cast<const uint4*>(hyper_bf16 + token_base + 2u * hidden_size)[v];
        const uint4 in3 = reinterpret_cast<const uint4*>(hyper_bf16 + token_base + 3u * hidden_size)[v];

        for (unsigned int s_out = 0u; s_out < kMhcStreams; ++s_out) {
            const uint4 out_vec = mix4_vec8_bf16(
                in0, in1, in2, in3,
                s_mat[s_out][0], s_mat[s_out][1], s_mat[s_out][2], s_mat[s_out][3]);
            reinterpret_cast<uint4*>(hyper_mixed_bf16 + token_base + s_out * hidden_size)[v] = out_vec;
            reinterpret_cast<uint4*>(s_mixed + s_out * hidden_size)[v] = out_vec;
            sum_sq[s_out] += sumsq8_bf16(out_vec);
        }
    }

#pragma unroll
    for (unsigned int s = 0u; s < kMhcStreams; ++s) {
        const float ws = warp_sum(sum_sq[s]);
        if (lane_id == 0u) s_warp[warp_id][s] = ws;
    }
    __syncthreads();
    if (warp_id == 0u && lane_id < kMhcStreams) {
        float total = 0.0f;
#pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) total += s_warp[w][lane_id];
        s_rstd[lane_id] = rsqrtf(total / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    // Stage 3: Group-RMSNorm + 4-stream collapse from SMEM to collapsed_bf16[tok, H].
    const float r[4] = {s_rstd[0], s_rstd[1], s_rstd[2], s_rstd[3]};
    const float g[4] = {s_wpre[0], s_wpre[1], s_wpre[2], s_wpre[3]};
    uint4* dst_row = reinterpret_cast<uint4*>(
        collapsed_bf16 + static_cast<unsigned long long>(tok) * hidden_size);
    for (unsigned int v = tid; v < vec_count; v += kBlockThreads) {
        const uint4 x0 = reinterpret_cast<const uint4*>(s_mixed)[v];
        const uint4 w0 = reinterpret_cast<const uint4*>(norm_weight_bf16)[v];
        const uint4 x1 = reinterpret_cast<const uint4*>(s_mixed + hidden_size)[v];
        const uint4 w1 = reinterpret_cast<const uint4*>(norm_weight_bf16 + hidden_size)[v];
        const uint4 x2 = reinterpret_cast<const uint4*>(s_mixed + 2u * hidden_size)[v];
        const uint4 w2 = reinterpret_cast<const uint4*>(norm_weight_bf16 + 2u * hidden_size)[v];
        const uint4 x3 = reinterpret_cast<const uint4*>(s_mixed + 3u * hidden_size)[v];
        const uint4 w3 = reinterpret_cast<const uint4*>(norm_weight_bf16 + 3u * hidden_size)[v];
        dst_row[v] = make_uint4(
            norm_collapse4_word(x0.x, w0.x, x1.x, w1.x, x2.x, w2.x, x3.x, w3.x, r, g, weight_bias),
            norm_collapse4_word(x0.y, w0.y, x1.y, w1.y, x2.y, w2.y, x3.y, w3.y, r, g, weight_bias),
            norm_collapse4_word(x0.z, w0.z, x1.z, w1.z, x2.z, w2.z, x3.z, w3.z, r, g, weight_bias),
            norm_collapse4_word(x0.w, w0.w, x1.w, w1.w, x2.w, w2.w, x3.w, w3.w, r, g, weight_bias));
    }

    __syncthreads();
    pdl_trigger_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused Shared+Routed MoE Blend + Next-Layer RMSNorm + FP8 E4M3 Block-128
// Grid: (M, 1, 1), Block: (256, 1, 1), Dynamic SMEM: H * 2 bytes
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_moe_shared_blend_rmsnorm_fp8_epilogue(
    const __nv_bfloat16* __restrict__ residual_bf16,
    const __nv_bfloat16* __restrict__ routed_moe_bf16,
    const __nv_bfloat16* __restrict__ shared_expert_bf16,
    const float* __restrict__ shared_gate_sigmoid_f32,
    const __nv_bfloat16* __restrict__ next_rms_weight_bf16,
    __nv_bfloat16* __restrict__ out_residual_bf16,
    uint8_t* __restrict__ out_norm_fp8_e4m3,
    float* __restrict__ out_block_scales_f32,
    unsigned int num_tokens, unsigned int hidden_size, float eps, float weight_bias) {
    using namespace qwen4_spine;
    const unsigned int tok = blockIdx.x;
    if (tok >= num_tokens || hidden_size == 0u || hidden_size > kMaxHidden ||
        (hidden_size & 127u) != 0u) return;

    extern __shared__ __align__(16) __nv_bfloat16 s_res[];
    __shared__ float s_warp[8], s_rinv;

    const unsigned int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31u;
    const unsigned int vec_count = hidden_size >> 3;
    const unsigned long long row_offset = static_cast<unsigned long long>(tok) * hidden_size;

    pdl_wait();

    const float shared_gate = shared_gate_sigmoid_f32[tok];
    const uint4* res_row = reinterpret_cast<const uint4*>(residual_bf16 + row_offset);
    const uint4* routed_row = reinterpret_cast<const uint4*>(routed_moe_bf16 + row_offset);
    const uint4* shared_row = reinterpret_cast<const uint4*>(shared_expert_bf16 + row_offset);
    uint4* out_res_row = reinterpret_cast<uint4*>(out_residual_bf16 + row_offset);
    uint4* s_res_vec = reinterpret_cast<uint4*>(s_res);

    // Pass 1: Blend residual + routed + shared_gate * shared, store BF16 residual + SMEM.
    float sum_sq = 0.0f;
    for (unsigned int v = tid; v < vec_count; v += kBlockThreads) {
        const uint4 r_v = res_row[v], m_v = routed_row[v], s_v = shared_row[v];
        const uint4 blended = make_uint4(
            blend_word_bf16x2(r_v.x, m_v.x, s_v.x, shared_gate),
            blend_word_bf16x2(r_v.y, m_v.y, s_v.y, shared_gate),
            blend_word_bf16x2(r_v.z, m_v.z, s_v.z, shared_gate),
            blend_word_bf16x2(r_v.w, m_v.w, s_v.w, shared_gate));
        out_res_row[v] = blended;
        s_res_vec[v] = blended;
        sum_sq += sumsq8_bf16(blended);
    }

    const float rinv = block_rms_rinv(sum_sq, s_warp, &s_rinv, hidden_size, eps);

    // Pass 2: Next-layer RMSNorm + per-128-block FP8 E4M3 quantization (1 warp per block).
    const unsigned int num_blocks = hidden_size / kFp8BlockSize;
    unsigned int* fp8_row_u32 = reinterpret_cast<unsigned int*>(out_norm_fp8_e4m3 + row_offset);
    float* scale_row = out_block_scales_f32 + static_cast<unsigned long long>(tok) * num_blocks;

    for (unsigned int blk = warp_id; blk < num_blocks; blk += 8u) {
        const unsigned int elem_base = blk * kFp8BlockSize + lane_id * 4u;
        const uint2 res_u2 = *reinterpret_cast<const uint2*>(s_res + elem_base);
        const uint2 w_u2 = *reinterpret_cast<const uint2*>(next_rms_weight_bf16 + elem_base);
        const float2 rv0 = unpack_bf16x2(res_u2.x), rv1 = unpack_bf16x2(res_u2.y);
        const float2 wv0 = unpack_bf16x2(w_u2.x), wv1 = unpack_bf16x2(w_u2.y);
        const float y0 = __bfloat162float(__float2bfloat16(rv0.x * rinv * (weight_bias + wv0.x)));
        const float y1 = __bfloat162float(__float2bfloat16(rv0.y * rinv * (weight_bias + wv0.y)));
        const float y2 = __bfloat162float(__float2bfloat16(rv1.x * rinv * (weight_bias + wv1.x)));
        const float y3 = __bfloat162float(__float2bfloat16(rv1.y * rinv * (weight_bias + wv1.y)));
        const float blk_amax =
            warp_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        const float scale = (blk_amax > 0.0f) ? (blk_amax / kFp8E4m3Max) : 1.0f;
        const float inv_scale = (blk_amax > 0.0f) ? (kFp8E4m3Max / blk_amax) : 0.0f;
        if (lane_id == 0u) scale_row[blk] = scale;
        fp8_row_u32[blk * 32u + lane_id] =
            pack_e4m3x4(y0 * inv_scale, y1 * inv_scale, y2 * inv_scale, y3 * inv_scale);
    }
    __syncthreads();
    pdl_trigger_dependents();
}
