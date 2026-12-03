// SPDX-License-Identifier: AGPL-3.0-only

// Clean-room zero-SMEM Walsh-Hadamard rotated symmetric INT4 (`wht_int4`) KV
// vector quantizer and dequantizer for Blackwell SM120 / SM121.
//
// Supported head dimensions: D in {64, 128, 192, 256, 320, 512}.
// One warp (32 lanes) processes one D-element vector completely in registers:
//   1. Deterministic Rademacher sign `s_i in {-1, +1}` per coordinate,
//   2. Intra-register orthonormal butterfly/Householder mix across the `K = D / 32`
//      elements held by each lane,
//   3. 5-stage 32-lane warp-shuffle Walsh-Hadamard butterfly (`1 / sqrt(32)`),
//   4. Symmetric 4-bit quantization `q in [-7, +7]` (2 nibbles/byte) with
//      least-squares optimal `FP32` scale over `{0.72, 0.84, 1.0} * (amax / 7.0)`.
//
// Packet layout per D-element vector (`D/2 + 4` bytes, always 4-byte aligned):
//   [0..4)         : IEEE-754 little-endian `float` scale
//   [4..4 + D/2)   : packed 4-bit offset-binary nibbles (`u = q + 8`, `q in [-7, +7]`),
//                    low nibble = even element, high nibble = odd element.

#include <cuda_bf16.h>

#define WHT_WARP_SIZE 32
#define WHT_WARPS_PER_CTA 8
#define WHT_INV_SQRT_32 0.17677669529663687f
#define WHT_INV_SQRT_2  0.70710678118654752f

__device__ __forceinline__ float wht_int4_sign(unsigned int idx) {
    unsigned int x = (idx + 1u) * 0x9E3779B1u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float wht32_butterfly_warp(float val, unsigned int lane) {
    #pragma unroll
    for (int mask = 1; mask < WHT_WARP_SIZE; mask <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, val, mask);
        val = (lane & (unsigned int)mask) ? (other - val) : (val + other);
    }
    return val * WHT_INV_SQRT_32;
}

__device__ __forceinline__ float warp_reduce_amax(float val) {
    #pragma unroll
    for (int mask = WHT_WARP_SIZE / 2; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, mask));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int mask = WHT_WARP_SIZE / 2; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    return val;
}

// Symmetric orthonormal involution (`M^T = M`, `M^2 = I`) across `K = D / 32` registers.
template <int K>
__device__ __forceinline__ void wht_mix_lane_regs(float (&r)[K]) {
    if constexpr ((K & (K - 1)) == 0) {
        #pragma unroll
        for (int s = 1; s < K; s <<= 1) {
            #pragma unroll
            for (int i = 0; i < K; i += 2 * s) {
                #pragma unroll
                for (int j = 0; j < s; j++) {
                    float u = r[i + j];
                    float w = r[i + j + s];
                    r[i + j] = u + w;
                    r[i + j + s] = u - w;
                }
            }
        }
        constexpr float inv_sqrt_k = (K == 2) ? WHT_INV_SQRT_2
                                   : (K == 4) ? 0.5f
                                   : (K == 8) ? (0.5f * WHT_INV_SQRT_2)
                                              : 0.25f;
        #pragma unroll
        for (int i = 0; i < K; i++) {
            r[i] *= inv_sqrt_k;
        }
    } else {
        // K in {6, 10}: orthonormal 2-point butterflies + symmetric Householder reflector
        // `R_m = (2/m) 1 1^T - I_m` (`R_m^T = R_m`, `R_m^2 = I_m`).
        #pragma unroll
        for (int i = 0; i < K; i += 2) {
            float u = r[i];
            float w = r[i + 1];
            r[i]     = (u + w) * WHT_INV_SQRT_2;
            r[i + 1] = (u - w) * WHT_INV_SQRT_2;
        }
        constexpr int M = K / 2;
        constexpr float two_over_m = 2.0f / (float)M;
        float sum_even = 0.0f;
        float sum_odd  = 0.0f;
        #pragma unroll
        for (int g = 0; g < M; g++) {
            sum_even += r[2 * g];
            sum_odd  += r[2 * g + 1];
        }
        sum_even *= two_over_m;
        sum_odd  *= two_over_m;
        #pragma unroll
        for (int g = 0; g < M; g++) {
            r[2 * g]     = sum_even - r[2 * g];
            r[2 * g + 1] = sum_odd  - r[2 * g + 1];
        }
    }
}

template <int D>
__device__ __forceinline__ void wht_int4_quantize_vec_dev(
    const __nv_bfloat16* __restrict__ src_vec,
    unsigned char* __restrict__ dst_pkt,
    unsigned int lane
) {
    constexpr int K = D / WHT_WARP_SIZE;
    float rot[K];

    #pragma unroll
    for (int k = 0; k < K; k++) {
        unsigned int idx = (unsigned int)(k * WHT_WARP_SIZE) + lane;
        rot[k] = __bfloat162float(src_vec[idx]) * wht_int4_sign(idx);
    }

    wht_mix_lane_regs<K>(rot);

    float local_amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; k++) {
        float y = wht32_butterfly_warp(rot[k], lane);
        rot[k] = y;
        local_amax = fmaxf(local_amax, fabsf(y));
    }

    float amax = warp_reduce_amax(local_amax);
    if (amax == 0.0f) {
        if (lane == 0u) {
            *((float*)dst_pkt) = 0.0f;
        }
        unsigned char* nibbles_out = dst_pkt + 4;
        if ((lane & 1u) == 0u) {
            #pragma unroll
            for (int k = 0; k < K; k++) {
                nibbles_out[k * 16 + (lane >> 1)] = 0x88u;
            }
        }
        return;
    }

    const float alphas[3] = { 0.72f, 0.84f, 1.0f };
    float best_err = 1.0e30f;
    float best_scale = amax * (1.0f / 7.0f);
    float best_inv = 7.0f / amax;

    #pragma unroll
    for (int a = 0; a < 3; a++) {
        float cand_max = amax * alphas[a];
        float inv_s = 7.0f / cand_max;
        float dot_yq = 0.0f;
        float dot_qq = 0.0f;
        #pragma unroll
        for (int k = 0; k < K; k++) {
            int q = max(-7, min(7, __float2int_rn(rot[k] * inv_s)));
            float qf = (float)q;
            dot_yq = fmaf(rot[k], qf, dot_yq);
            dot_qq = fmaf(qf, qf, dot_qq);
        }
        float sum_yq = warp_reduce_sum(dot_yq);
        float sum_qq = warp_reduce_sum(dot_qq);
        float sc = (sum_qq > 0.0f) ? (sum_yq / sum_qq) : (cand_max * (1.0f / 7.0f));
        float loc_err = 0.0f;
        #pragma unroll
        for (int k = 0; k < K; k++) {
            int q = max(-7, min(7, __float2int_rn(rot[k] * inv_s)));
            float diff = rot[k] - (float)q * sc;
            loc_err = fmaf(diff, diff, loc_err);
        }
        float tot_err = warp_reduce_sum(loc_err);
        if (tot_err < best_err) {
            best_err = tot_err;
            best_scale = sc;
            best_inv = inv_s;
        }
    }

    if (lane == 0u) {
        *((float*)dst_pkt) = best_scale;
    }

    unsigned char* nibbles_out = dst_pkt + 4;
    #pragma unroll
    for (int k = 0; k < K; k++) {
        int q = max(-7, min(7, __float2int_rn(rot[k] * best_inv)));
        unsigned int u = (unsigned int)(q + 8);
        unsigned int u_odd = __shfl_xor_sync(0xFFFFFFFFu, u, 1);
        if ((lane & 1u) == 0u) {
            nibbles_out[k * 16 + (lane >> 1)] = (unsigned char)((u & 0xFu) | ((u_odd & 0xFu) << 4));
        }
    }
}

template <int D>
__device__ __forceinline__ void wht_int4_dequantize_vec_dev(
    const unsigned char* __restrict__ src_pkt,
    __nv_bfloat16* __restrict__ dst_vec,
    unsigned int lane
) {
    constexpr int K = D / WHT_WARP_SIZE;
    float scale = *((const float*)src_pkt);
    if (scale == 0.0f) {
        #pragma unroll
        for (int k = 0; k < K; k++) {
            dst_vec[(unsigned int)(k * WHT_WARP_SIZE) + lane] = __float2bfloat16(0.0f);
        }
        return;
    }

    const unsigned char* nibbles_in = src_pkt + 4;
    float regs[K];
    #pragma unroll
    for (int k = 0; k < K; k++) {
        unsigned char packed = nibbles_in[k * 16 + (lane >> 1)];
        unsigned int u = (lane & 1u) ? ((unsigned int)(packed >> 4) & 0xFu)
                                     : ((unsigned int)packed & 0xFu);
        int q = max(-7, min(7, (int)u - 8));
        float y_hat = (float)q * scale;
        regs[k] = wht32_butterfly_warp(y_hat, lane);
    }

    wht_mix_lane_regs<K>(regs);

    #pragma unroll
    for (int k = 0; k < K; k++) {
        unsigned int idx = (unsigned int)(k * WHT_WARP_SIZE) + lane;
        dst_vec[idx] = __float2bfloat16(regs[k] * wht_int4_sign(idx));
    }
}

// Grid: ((num_vecs + 7) / 8, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void wht_int4_quantize_bf16(
    const __nv_bfloat16* __restrict__ input,
    unsigned char* __restrict__ output_packets,
    const unsigned int num_vecs,
    const unsigned int head_dim
) {
    const unsigned int warp_in_cta = threadIdx.x / WHT_WARP_SIZE;
    const unsigned int lane = threadIdx.x % WHT_WARP_SIZE;
    const unsigned int vec_idx = blockIdx.x * WHT_WARPS_PER_CTA + warp_in_cta;
    if (vec_idx >= num_vecs) return;

    const unsigned long long pkt_stride = (unsigned long long)(head_dim / 2u + 4u);
    const __nv_bfloat16* src_vec = input + (unsigned long long)vec_idx * head_dim;
    unsigned char* dst_pkt = output_packets + (unsigned long long)vec_idx * pkt_stride;

    switch (head_dim) {
        case 64u:  wht_int4_quantize_vec_dev<64>(src_vec, dst_pkt, lane);  break;
        case 128u: wht_int4_quantize_vec_dev<128>(src_vec, dst_pkt, lane); break;
        case 192u: wht_int4_quantize_vec_dev<192>(src_vec, dst_pkt, lane); break;
        case 256u: wht_int4_quantize_vec_dev<256>(src_vec, dst_pkt, lane); break;
        case 320u: wht_int4_quantize_vec_dev<320>(src_vec, dst_pkt, lane); break;
        case 512u: wht_int4_quantize_vec_dev<512>(src_vec, dst_pkt, lane); break;
        default: break;
    }
}

// Grid: ((num_vecs + 7) / 8, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void wht_int4_dequantize_bf16(
    const unsigned char* __restrict__ input_packets,
    __nv_bfloat16* __restrict__ output,
    const unsigned int num_vecs,
    const unsigned int head_dim
) {
    const unsigned int warp_in_cta = threadIdx.x / WHT_WARP_SIZE;
    const unsigned int lane = threadIdx.x % WHT_WARP_SIZE;
    const unsigned int vec_idx = blockIdx.x * WHT_WARPS_PER_CTA + warp_in_cta;
    if (vec_idx >= num_vecs) return;

    const unsigned long long pkt_stride = (unsigned long long)(head_dim / 2u + 4u);
    const unsigned char* src_pkt = input_packets + (unsigned long long)vec_idx * pkt_stride;
    __nv_bfloat16* dst_vec = output + (unsigned long long)vec_idx * head_dim;

    switch (head_dim) {
        case 64u:  wht_int4_dequantize_vec_dev<64>(src_pkt, dst_vec, lane);  break;
        case 128u: wht_int4_dequantize_vec_dev<128>(src_pkt, dst_vec, lane); break;
        case 192u: wht_int4_dequantize_vec_dev<192>(src_pkt, dst_vec, lane); break;
        case 256u: wht_int4_dequantize_vec_dev<256>(src_pkt, dst_vec, lane); break;
        case 320u: wht_int4_dequantize_vec_dev<320>(src_pkt, dst_vec, lane); break;
        case 512u: wht_int4_dequantize_vec_dev<512>(src_pkt, dst_vec, lane); break;
        default: break;
    }
}
