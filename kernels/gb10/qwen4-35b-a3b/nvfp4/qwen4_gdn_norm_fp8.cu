// SPDX-License-Identifier: AGPL-3.0-only
//
// GB10 (SM121a) optimized GDN gated RMSNorm + FP8 / NVFP4 epilogue kernels
// for Qwen4-35B-A3B (`nv = 32`, `head_dim = 128`, `value_dim = 4096`, `conv_dim = 8192`).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ __nv_bfloat162 gdn_u32_as_bf162(unsigned int u) {
    __nv_bfloat162 v;
    __builtin_memcpy(&v, &u, sizeof(v));
    return v;
}

__device__ __forceinline__ __half2 gdn_u32_as_half2(unsigned int u) {
    __half2 v;
    __builtin_memcpy(&v, &u, sizeof(v));
    return v;
}

__device__ __forceinline__ unsigned int gdn_bf162_as_u32(__nv_bfloat162 v) {
    unsigned int u;
    __builtin_memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__ float qwen4_nf8_load(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float qwen4_nf8_load(__half v) { return __half2float(v); }

__device__ __forceinline__ void qwen4_nf8_unpack8(uint4 raw, const __nv_bfloat16*, float (&f)[8]) {
    const float2 f0 = __bfloat1622float2(gdn_u32_as_bf162(raw.x));
    const float2 f1 = __bfloat1622float2(gdn_u32_as_bf162(raw.y));
    const float2 f2 = __bfloat1622float2(gdn_u32_as_bf162(raw.z));
    const float2 f3 = __bfloat1622float2(gdn_u32_as_bf162(raw.w));
    f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
    f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
}

__device__ __forceinline__ void qwen4_nf8_unpack8(uint4 raw, const __half*, float (&f)[8]) {
    const float2 f0 = __half22float2(gdn_u32_as_half2(raw.x));
    const float2 f1 = __half22float2(gdn_u32_as_half2(raw.y));
    const float2 f2 = __half22float2(gdn_u32_as_half2(raw.z));
    const float2 f3 = __half22float2(gdn_u32_as_half2(raw.w));
    f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
    f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
}

// 0-ULP fast-math num / (1.0f + expf(-g)) without slowpath subroutine call.
__device__ __forceinline__ float qwen4_nf8_div_rn_1p_exp(float num, float g) {
    float q;
    asm("{\n\t"
        ".reg .f32 z, t, den;\n\t"
        "mul.rn.ftz.f32 z, %2, 0fbfb8aa3b;\n\t"
        "ex2.approx.ftz.f32 t, z;\n\t"
        "add.rn.ftz.f32 den, t, 0f3f800000;\n\t"
        "div.approx.ftz.f32 %0, %1, den;\n\t"
        "}"
        : "=f"(q) : "f"(num), "f"(g));
    return q;
}

__device__ __forceinline__ __nv_bfloat162 qwen4_nf8_pair_norm_bf162(
    float f0,
    float f1,
    float rms,
    unsigned int g_word,
    unsigned int w_word
) {
    const float2 gv = __bfloat1622float2(gdn_u32_as_bf162(g_word));
    const float2 wv = __bfloat1622float2(gdn_u32_as_bf162(w_word));
    const float v0 = qwen4_nf8_div_rn_1p_exp(f0 * rms * wv.x, gv.x);
    const float v1 = qwen4_nf8_div_rn_1p_exp(f1 * rms * wv.y, gv.y);
    return __floats2bfloat162_rn(v0, v1);
}

__device__ __forceinline__ void qwen4_nf8_pair_norm(
    float f0,
    float f1,
    float rms,
    unsigned int g_word,
    unsigned int w_word,
    float& out0,
    float& out1
) {
    const float2 bf = __bfloat1622float2(qwen4_nf8_pair_norm_bf162(f0, f1, rms, g_word, w_word));
    out0 = bf.x;
    out1 = bf.y;
}

__device__ __forceinline__ float qwen4_nf8_div_448(float amax) {
    float q;
    asm("div.approx.ftz.f32 %0, 0f43e00000, %1;" : "=f"(q) : "f"(amax));
    return q;
}

__device__ __forceinline__ float qwen4_nf8_div_approx(float a, float b) {
    float q;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(a), "f"(b));
    return q;
}

__device__ __forceinline__ float qwen4_nf8_sqrt_approx(float a) {
    float s;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(a));
    return s;
}

__device__ __forceinline__ uint4 qwen4_nf8_ld_ef(const void* p, unsigned long long pol_ef) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol_ef));
    return v;
}

__device__ __forceinline__ void qwen4_nf8_st_u2_wb(void* p, uint2 v) {
    asm volatile("st.global.wb.v2.u32 [%0], {%1, %2};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void qwen4_nf8_st_u2_el(void* p, uint2 v, unsigned long long pol_el) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "l"(pol_el) : "memory");
}

__device__ __forceinline__ void qwen4_nf8_st_u4_el(void* p, uint4 v, unsigned long long pol_el) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol_el) : "memory");
}

__device__ __forceinline__ void qwen4_nf8_st_u4_wb(void* p, uint4 v) {
    asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint2 qwen4_nf8_pack8_e4m3(const float (&vs)[8]) {
    uint2 fp8_u2;
    asm("{\n\t"
        ".reg .b16 h0, h1, h2, h3;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 h0, %3, %2;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 h1, %5, %4;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 h2, %7, %6;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 h3, %9, %8;\n\t"
        "mov.b32 %0, {h0, h1};\n\t"
        "mov.b32 %1, {h2, h3};\n\t"
        "}"
        : "=r"(fp8_u2.x), "=r"(fp8_u2.y)
        : "f"(vs[0]), "f"(vs[1]), "f"(vs[2]), "f"(vs[3]),
          "f"(vs[4]), "f"(vs[5]), "f"(vs[6]), "f"(vs[7]));
    return fp8_u2;
}

// 4-shuffle half-warp (16-lane) sum of 8 per-lane squares (replaces 18-shuffle array sum).
__device__ __forceinline__ float qwen4_nf8_halfwarp_sum8(const float (&f)[8]) {
    const float s0 = f[0] * f[0] + f[4] * f[4];
    const float s1 = f[1] * f[1] + f[5] * f[5];
    const float s2 = f[2] * f[2] + f[6] * f[6];
    const float s3 = f[3] * f[3] + f[7] * f[7];
    float ws = (s0 + s2) + (s1 + s3);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 8);
    return ws;
}

__device__ __forceinline__ float qwen4_nf8_halfwarp_wmax(uint4 w_u4) {
    const __nv_bfloat162 p0 = gdn_u32_as_bf162(w_u4.x);
    const __nv_bfloat162 p1 = gdn_u32_as_bf162(w_u4.y);
    const __nv_bfloat162 p2 = gdn_u32_as_bf162(w_u4.z);
    const __nv_bfloat162 p3 = gdn_u32_as_bf162(w_u4.w);
    const __nv_bfloat162 m = __hmax2(__hmax2(__habs2(p0), __habs2(p1)),
                                     __hmax2(__habs2(p2), __habs2(p3)));
    const float2 mf = __bfloat1622float2(m);
    float wm = fmaxf(mf.x, mf.y);
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    }
    return wm;
}

__device__ __forceinline__ float qwen4_nf8_warp_max32(float wm) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    }
    return wm;
}

__device__ __forceinline__ void qwen4_atomic_max_prechecked(unsigned int* amax_bits, float val) {
    const unsigned int bits = __float_as_uint(val);
    if (bits > 0u && bits > *reinterpret_cast<const volatile unsigned int*>(amax_bits)) {
        atomicMax(amax_bits, bits);
    }
}

// Scalar 1-sync fallback for arbitrary `head_dim != 128` or unaligned pointers in v1 entrypoints.
__device__ __forceinline__ float qwen4_nf8_block_sum_1sync(float v, float* sm) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int lane_id = threadIdx.x & 31u;
    if (lane_id == 0u) sm[warp_id] = v;
    __syncthreads();
    const unsigned int n_warps = (blockDim.x + 31u) >> 5;
    float val = (lane_id < n_warps) ? sm[lane_id] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
    return val;
}

__device__ __forceinline__ float qwen4_nf8_block_max_1sync(float v, float* sm) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int lane_id = threadIdx.x & 31u;
    if (lane_id == 0u) sm[warp_id] = v;
    __syncthreads();
    const unsigned int n_warps = (blockDim.x + 31u) >> 5;
    float val = (lane_id < n_warps) ? sm[lane_id] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    return val;
}

template <typename InT>
__device__ __forceinline__ bool qwen4_v1_vec_eligible(
    const InT* input,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* weight,
    const void* out,
    unsigned int out_elem_bytes,
    unsigned int head_dim,
    unsigned int input_stride,
    unsigned int gate_stride,
    unsigned int output_stride
) {
    return head_dim == 128u
        && blockDim.x == 128u
        && gridDim.y <= 1024u
        && ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u)
        && (out == nullptr || ((reinterpret_cast<uintptr_t>(out) & (out_elem_bytes * 8u - 1u)) == 0u))
        && ((input_stride & 7u) == 0u)
        && ((gate_stride & 7u) == 0u)
        && ((output_stride & 7u) == 0u);
}

// Vectorized zero-barrier V1 `amax` body: each active 128-thread CTA processes 8 heads
// (1 head per 16-lane half-warp) via 128-bit `uint4` streaming loads and 4-shuffle RMS.
template <typename InT>
__device__ __forceinline__ void qwen4_nf8_amax_body(
    const InT* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    unsigned int* __restrict__ amax_bits,
    unsigned int head_dim,
    float eps,
    unsigned int input_stride,
    unsigned int gate_stride
) {
    if (qwen4_v1_vec_eligible(input, gate, weight, nullptr, 1u, head_dim, input_stride, gate_stride, 0u)) {
        const unsigned long long total_items =
            static_cast<unsigned long long>(gridDim.x) * gridDim.y;
        const unsigned long long active_ctas = (total_items + 7ull) >> 3;
        const unsigned long long cta_linear =
            static_cast<unsigned long long>(blockIdx.y) * gridDim.x + blockIdx.x;
        if (cta_linear >= active_ctas) return;

        const unsigned int tid = threadIdx.x;
        const unsigned int lane = tid & 31u;
        const unsigned int hw = tid >> 4;
        const unsigned int q = tid & 15u;
        const unsigned long long item = (cta_linear << 3) + hw;

        float lane_max = 0.0f;
        if (item < total_items) {
            const unsigned int row = static_cast<unsigned int>(item / gridDim.x);
            const unsigned int head = static_cast<unsigned int>(item - static_cast<unsigned long long>(row) * gridDim.x);
            unsigned long long pol_ef;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

            const uint4 x_u4 = qwen4_nf8_ld_ef(
                input + static_cast<unsigned long long>(row) * input_stride + head * 128u + q * 8u, pol_ef);
            const uint4 g_u4 = qwen4_nf8_ld_ef(
                gate + static_cast<unsigned long long>(row) * gate_stride + head * 128u + q * 8u, pol_ef);
            const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight + q * 8u));

            float f[8], gv[8], w[8];
            qwen4_nf8_unpack8(x_u4, input, f);
            qwen4_nf8_unpack8(g_u4, gate, gv);
            qwen4_nf8_unpack8(w_u4, weight, w);

            const float total = qwen4_nf8_halfwarp_sum8(f);
            const float rms = rsqrtf(total * (1.0f / 128.0f) + eps);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float v = __bfloat162float(__float2bfloat16(
                    qwen4_nf8_div_rn_1p_exp(f[c] * rms * w[c], gv[c])));
                lane_max = fmaxf(lane_max, fabsf(v));
            }
        }
        const float warp_max = qwen4_nf8_warp_max32(lane_max);
        if (lane == 0u) {
            qwen4_atomic_max_prechecked(amax_bits, warp_max);
        }
        return;
    }

    __shared__ float sm_sum[4];
    __shared__ float sm_max[4];
    const unsigned int head = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const float f = qwen4_nf8_load(__ldg(input + static_cast<unsigned long long>(row) * input_stride + head * head_dim + i));
    const float total = qwen4_nf8_block_sum_1sync(f * f, sm_sum);
    const float rms = rsqrtf(qwen4_nf8_div_approx(total, static_cast<float>(head_dim)) + eps);
    const float w = __bfloat162float(__ldg(weight + i));
    const float gv = __bfloat162float(__ldg(gate + static_cast<unsigned long long>(row) * gate_stride + head * head_dim + i));
    const float v = __bfloat162float(__float2bfloat16(qwen4_nf8_div_rn_1p_exp(f * rms * w, gv)));
    const float m = qwen4_nf8_block_max_1sync(fabsf(v), sm_max);
    if (i == 0u) qwen4_atomic_max_prechecked(amax_bits, m);
}

// Vectorized zero-barrier V1 `fp8` body: 8 heads per active 128-thread CTA, 128-bit loads,
// 4-shuffle half-warp RMS, and 64-bit `st.global.wb.v2.u32` coalesced E4M3 writes.
template <typename InT>
__device__ __forceinline__ void qwen4_nf8_quant_body(
    const InT* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const unsigned int* __restrict__ amax_bits,
    __nv_fp8_e4m3* __restrict__ out,
    float* __restrict__ scale_out,
    unsigned int head_dim,
    float eps,
    unsigned int input_stride,
    unsigned int gate_stride,
    unsigned int output_stride
) {
    if (qwen4_v1_vec_eligible(input, gate, weight, out, 1u, head_dim, input_stride, gate_stride, output_stride)) {
        const unsigned long long total_items =
            static_cast<unsigned long long>(gridDim.x) * gridDim.y;
        const unsigned long long active_ctas = (total_items + 7ull) >> 3;
        const unsigned long long cta_linear =
            static_cast<unsigned long long>(blockIdx.y) * gridDim.x + blockIdx.x;
        if (cta_linear >= active_ctas) return;

        const unsigned int tid = threadIdx.x;
        const unsigned int hw = tid >> 4;
        const unsigned int q = tid & 15u;
        const unsigned long long item = (cta_linear << 3) + hw;

        const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight + q * 8u));
        float amax;
        if (amax_bits != nullptr) {
            amax = fmaxf(__uint_as_float(__ldg(amax_bits)), 1e-30f);
        } else {
            const float wmax = qwen4_nf8_halfwarp_wmax(w_u4);
            amax = fmaxf(11.31370849898476f * wmax, 1e-30f);
        }
        if (scale_out != nullptr && cta_linear == 0ull && tid == 0u) {
            scale_out[0] = amax * (1.0f / 448.0f);
        }
        if (item >= total_items) return;

        const float inv = qwen4_nf8_div_448(amax);
        const unsigned int row = static_cast<unsigned int>(item / gridDim.x);
        const unsigned int head = static_cast<unsigned int>(item - static_cast<unsigned long long>(row) * gridDim.x);
        unsigned long long pol_ef;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

        const uint4 x_u4 = qwen4_nf8_ld_ef(
            input + static_cast<unsigned long long>(row) * input_stride + head * 128u + q * 8u, pol_ef);
        const uint4 g_u4 = qwen4_nf8_ld_ef(
            gate + static_cast<unsigned long long>(row) * gate_stride + head * 128u + q * 8u, pol_ef);

        float f[8], gv[8], w[8];
        qwen4_nf8_unpack8(x_u4, input, f);
        qwen4_nf8_unpack8(g_u4, gate, gv);
        qwen4_nf8_unpack8(w_u4, weight, w);

        const float total = qwen4_nf8_halfwarp_sum8(f);
        const float rms = rsqrtf(total * (1.0f / 128.0f) + eps);
        float vs[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float v = __bfloat162float(__float2bfloat16(
                qwen4_nf8_div_rn_1p_exp(f[c] * rms * w[c], gv[c])));
            vs[c] = v * inv;
        }
        const uint2 fp8_u2 = qwen4_nf8_pack8_e4m3(vs);
        qwen4_nf8_st_u2_wb(
            out + static_cast<unsigned long long>(row) * output_stride + head * 128u + q * 8u,
            fp8_u2);
        return;
    }

    __shared__ float sm_sum[4];
    __shared__ float sm_wmax[4];
    const unsigned int head = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const float w = __bfloat162float(__ldg(weight + i));
    float amax;
    if (amax_bits != nullptr) {
        amax = fmaxf(__uint_as_float(__ldg(amax_bits)), 1e-30f);
    } else {
        const float wmax = qwen4_nf8_block_max_1sync(fabsf(w), sm_wmax);
        amax = fmaxf(qwen4_nf8_sqrt_approx(static_cast<float>(head_dim)) * wmax, 1e-30f);
    }
    const float inv = qwen4_nf8_div_448(amax);
    const float f = qwen4_nf8_load(__ldg(input + static_cast<unsigned long long>(row) * input_stride + head * head_dim + i));
    const float total = qwen4_nf8_block_sum_1sync(f * f, sm_sum);
    const float rms = rsqrtf(qwen4_nf8_div_approx(total, static_cast<float>(head_dim)) + eps);
    const float gv = __bfloat162float(__ldg(gate + static_cast<unsigned long long>(row) * gate_stride + head * head_dim + i));
    const float v = __bfloat162float(__float2bfloat16(qwen4_nf8_div_rn_1p_exp(f * rms * w, gv)));
    out[static_cast<unsigned long long>(row) * output_stride + head * head_dim + i] = __nv_fp8_e4m3(v * inv);
    if (scale_out != nullptr && head == 0u && row == 0u && i == 0u) {
        scale_out[0] = amax * (1.0f / 448.0f);
    }
}

}  // namespace

#define QWEN4_NF8_ENTRIES(SUFFIX, IN_T)                                                   \
    extern "C" __global__ void __launch_bounds__(128, 12) qwen4_gdn_norm_amax_##SUFFIX(   \
        const IN_T* input, const __nv_bfloat16* gate, const __nv_bfloat16* weight,       \
        unsigned int* amax_bits, unsigned int head_dim, float eps,                       \
        unsigned int input_stride, unsigned int gate_stride) {                           \
        qwen4_nf8_amax_body<IN_T>(input, gate, weight, amax_bits, head_dim, eps,         \
                                  input_stride, gate_stride);                            \
    }                                                                                    \
    extern "C" __global__ void __launch_bounds__(128, 12) qwen4_gdn_norm_fp8_##SUFFIX(    \
        const IN_T* input, const __nv_bfloat16* gate, const __nv_bfloat16* weight,       \
        const unsigned int* amax_bits, __nv_fp8_e4m3* out, float* scale_out,             \
        unsigned int head_dim, float eps, unsigned int input_stride,                     \
        unsigned int gate_stride, unsigned int output_stride) {                          \
        qwen4_nf8_quant_body<IN_T>(input, gate, weight, amax_bits, out, scale_out,      \
                                   head_dim, eps, input_stride, gate_stride,            \
                                   output_stride);                                       \
    }

QWEN4_NF8_ENTRIES(bf16, __nv_bfloat16)
QWEN4_NF8_ENTRIES(f16, __half)

namespace {

#define QWEN4_NF8_DISC_X   1u
#define QWEN4_NF8_DISC_G   2u
#define QWEN4_NF8_DISC_QKV 4u

// 4-Rows-Per-Active-CTA software-pipelined V2 `amax` body (6 CTAs/SM = 48 warps/SM,
// 4x fewer weight loads, 32x fewer warp reductions, monotonic L2 pre-checked atomicMax).
template <typename InT>
__device__ __forceinline__ void qwen4_nf8_amax_v2_body(
    const InT* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    unsigned int* __restrict__ amax_bits,
    unsigned int head_dim,
    float eps,
    unsigned int input_stride,
    unsigned int gate_stride,
    unsigned int rows
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int sub = lane >> 4;
    const unsigned int q = lane & 15u;
    const unsigned int head = blockIdx.x * 16u + warp * 2u + sub;
    const unsigned int rows_per_cta = (rows > 96u) ? 4u : 1u;
    const unsigned int row0 = blockIdx.y * rows_per_cta;
    if (head * 128u >= input_stride || head_dim != 128u || row0 >= rows) return;

    const unsigned int r_end = min(rows_per_cta, rows - row0);
    unsigned long long pol_ef;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight + q * 8u));
    const InT* x_ptr = input + static_cast<unsigned long long>(row0) * input_stride + head * 128u + q * 8u;
    const __nv_bfloat16* g_ptr = gate + static_cast<unsigned long long>(row0) * gate_stride + head * 128u + q * 8u;

    uint4 x_cur = qwen4_nf8_ld_ef(x_ptr, pol_ef);
    uint4 g_cur = qwen4_nf8_ld_ef(g_ptr, pol_ef);
    float lane_max = 0.0f;

    #pragma unroll 1
    for (unsigned int r = 0u; r < r_end; ++r) {
        uint4 x_nxt, g_nxt;
        if (r + 1u < r_end) {
            x_nxt = qwen4_nf8_ld_ef(x_ptr + input_stride, pol_ef);
            g_nxt = qwen4_nf8_ld_ef(g_ptr + gate_stride, pol_ef);
        }
        float f[8];
        qwen4_nf8_unpack8(x_cur, input, f);
        x_cur = x_nxt;
        const uint4 g_use = g_cur;
        g_cur = g_nxt;

        const float total = qwen4_nf8_halfwarp_sum8(f);
        const float rms = rsqrtf(total * (1.0f / 128.0f) + eps);
        const __nv_bfloat162 b0 = qwen4_nf8_pair_norm_bf162(f[0], f[1], rms, g_use.x, w_u4.x);
        const __nv_bfloat162 b1 = qwen4_nf8_pair_norm_bf162(f[2], f[3], rms, g_use.y, w_u4.y);
        const __nv_bfloat162 b2 = qwen4_nf8_pair_norm_bf162(f[4], f[5], rms, g_use.z, w_u4.z);
        const __nv_bfloat162 b3 = qwen4_nf8_pair_norm_bf162(f[6], f[7], rms, g_use.w, w_u4.w);
        const __nv_bfloat162 bm = __hmax2(__hmax2(__habs2(b0), __habs2(b1)),
                                          __hmax2(__habs2(b2), __habs2(b3)));
        const float2 bmf = __bfloat1622float2(bm);
        lane_max = fmaxf(lane_max, fmaxf(bmf.x, bmf.y));
        x_ptr += input_stride;
        g_ptr += gate_stride;
    }

    const float warp_max = qwen4_nf8_warp_max32(lane_max);
    if (lane == 0u) {
        qwen4_atomic_max_prechecked(amax_bits, warp_max);
    }
}

template <typename InT, bool STRIP = false, unsigned int ROWS_PER_CTA = (STRIP ? 8u : 4u)>
__device__ __forceinline__ void qwen4_nf8_quant_v2_body(
    const InT* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const unsigned int* __restrict__ amax_bits,
    __nv_fp8_e4m3* __restrict__ out,
    float* __restrict__ scale_out,
    unsigned int head_dim,
    float eps,
    unsigned int input_stride,
    unsigned int gate_stride,
    unsigned int output_stride,
    unsigned int rows,
    const unsigned char* __restrict__ qkv_discard = nullptr,
    unsigned int discard_flags = QWEN4_NF8_DISC_X
) {
    static_assert(ROWS_PER_CTA >= 1u && ROWS_PER_CTA <= 8u, "ROWS_PER_CTA must be in 1..=8");
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int sub = lane >> 4;
    const unsigned int q = lane & 15u;
    const unsigned int head = blockIdx.x * 16u + warp * 2u + sub;
    const unsigned int row0 = (gridDim.y - 1u - blockIdx.y) * ROWS_PER_CTA;
    if (head >= (output_stride >> 7) || head_dim != 128u || row0 >= rows) return;

    const unsigned int r_end = min(ROWS_PER_CTA, rows - row0);
    const bool x_aligned =
        ((reinterpret_cast<unsigned long long>(input) & 127ull) == 0ull)
        && (((input_stride * static_cast<unsigned int>(sizeof(InT))) & 127u) == 0u);
    const bool can_disc_x =
        ((discard_flags & QWEN4_NF8_DISC_X) != 0u)
        && x_aligned
        && (STRIP || (row0 + 2048u >= rows));
    const bool can_disc_g = STRIP
        && ((discard_flags & QWEN4_NF8_DISC_G) != 0u)
        && ((reinterpret_cast<unsigned long long>(gate) & 127ull) == 0ull)
        && (((gate_stride * static_cast<unsigned int>(sizeof(__nv_bfloat16))) & 127u) == 0u);
    if constexpr (STRIP) {
        if (((discard_flags & QWEN4_NF8_DISC_QKV) != 0u)
            && qkv_discard != nullptr
            && ((reinterpret_cast<unsigned long long>(qkv_discard) & 127ull) == 0ull)) {
            const unsigned int tid_grp = blockIdx.x * 256u + threadIdx.x;
            if (gridDim.x == 3u) {
                const unsigned int total_lines = r_end * 160u;
                if (tid_grp < total_lines) {
                    const unsigned char* qd =
                        qkv_discard + (static_cast<unsigned long long>(row0) * 160ull + tid_grp) * 128ull;
                    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(qd) : "memory");
                    if constexpr (ROWS_PER_CTA > 4u) {
                        if (tid_grp + 768u < total_lines) {
                            asm volatile("discard.global.L2 [%0], 128;\n"
                                         :: "l"(qd + 768ull * 128ull) : "memory");
                        }
                    }
                }
            } else if (gridDim.x <= 2u) {
                const unsigned int lpr = gridDim.x << 6;
                const unsigned int span = gridDim.x << 8;
                const unsigned int total_lines = r_end * lpr;
                if (tid_grp < total_lines) {
                    const unsigned char* qd =
                        qkv_discard + (static_cast<unsigned long long>(row0 * lpr + tid_grp) << 7);
                    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(qd) : "memory");
                    if constexpr (ROWS_PER_CTA > 4u) {
                        if (tid_grp + span < total_lines) {
                            asm volatile("discard.global.L2 [%0], 128;\n"
                                         :: "l"(qd + (static_cast<unsigned long long>(span) << 7)) : "memory");
                        }
                    }
                }
            }
        }
    }

    unsigned long long pol_ef, pol_el;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));
    const bool keep_l2 = (scale_out != nullptr && row0 < 2560u);
    if (keep_l2) {
        asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_el));
    } else {
        pol_el = pol_ef;
    }

    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight + q * 8u));
    float amax;
    if (amax_bits != nullptr) {
        amax = fmaxf(__uint_as_float(__ldg(amax_bits)), 1e-30f);
    } else {
        const float wmax = qwen4_nf8_halfwarp_wmax(w_u4);
        amax = fmaxf(11.31370849898476f * wmax, 1e-30f);
    }
    const float inv = qwen4_nf8_div_448(amax);
    if (scale_out != nullptr && blockIdx.x == 0u && row0 == 0u && threadIdx.x == 0u) {
        scale_out[0] = amax * (1.0f / 448.0f);
    }

    const bool disc_lane = (q == 0u || q == 8u);
    const InT* x_ptr = input + static_cast<unsigned long long>(row0) * input_stride + head * 128u + q * 8u;
    const __nv_bfloat16* g_ptr = gate + static_cast<unsigned long long>(row0) * gate_stride + head * 128u + q * 8u;
    __nv_fp8_e4m3* out_ptr = out + static_cast<unsigned long long>(row0) * output_stride + head * 128u + q * 8u;

    uint4 x_cur = qwen4_nf8_ld_ef(x_ptr, pol_ef);
    uint4 g_cur = qwen4_nf8_ld_ef(g_ptr, pol_ef);

    #pragma unroll 1
    for (unsigned int r = 0u; r < r_end; ++r) {
        uint4 x_nxt, g_nxt;
        if (r + 1u < r_end) {
            x_nxt = qwen4_nf8_ld_ef(x_ptr + input_stride, pol_ef);
            g_nxt = qwen4_nf8_ld_ef(g_ptr + gate_stride, pol_ef);
        }

        float f[8];
        qwen4_nf8_unpack8(x_cur, input, f);
        x_cur = x_nxt;
        const uint4 g_use = g_cur;
        g_cur = g_nxt;

        const float total = qwen4_nf8_halfwarp_sum8(f);
        if (can_disc_x) {
            __syncwarp();
            if (disc_lane) {
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(x_ptr) : "memory");
            }
        }
        const float rms = rsqrtf(total * (1.0f / 128.0f) + eps);
        float vs[8];
        qwen4_nf8_pair_norm(f[0], f[1], rms, g_use.x, w_u4.x, vs[0], vs[1]);
        qwen4_nf8_pair_norm(f[2], f[3], rms, g_use.y, w_u4.y, vs[2], vs[3]);
        qwen4_nf8_pair_norm(f[4], f[5], rms, g_use.z, w_u4.z, vs[4], vs[5]);
        qwen4_nf8_pair_norm(f[6], f[7], rms, g_use.w, w_u4.w, vs[6], vs[7]);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            vs[c] *= inv;
        }
        const uint2 fp8_u2 = qwen4_nf8_pack8_e4m3(vs);
        qwen4_nf8_st_u2_el(out_ptr, fp8_u2, pol_el);
        if (can_disc_g) {
            __syncwarp();
            if (disc_lane) {
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(g_ptr) : "memory");
            }
        }
        x_ptr += input_stride;
        g_ptr += gate_stride;
        out_ptr += output_stride;
    }
}

// Vectorized zero-barrier V1 `gated_rms_norm_*in_amax` body (8 heads per active CTA,
// 128-bit `uint4` BF16 stores, monotonic L2 pre-checked atomicMax).
template <typename InT>
__device__ __forceinline__ void qwen4_gated_rms_norm_16in_amax_body(
    const InT* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output,
    unsigned int* __restrict__ amax_bits,
    unsigned int head_dim,
    float eps,
    unsigned int input_stride,
    unsigned int gate_stride,
    unsigned int output_stride
) {
    if (qwen4_v1_vec_eligible(input, gate, weight, output, 2u, head_dim, input_stride, gate_stride, output_stride)) {
        const unsigned long long total_items =
            static_cast<unsigned long long>(gridDim.x) * gridDim.y;
        const unsigned long long active_ctas = (total_items + 7ull) >> 3;
        const unsigned long long cta_linear =
            static_cast<unsigned long long>(blockIdx.y) * gridDim.x + blockIdx.x;
        if (cta_linear >= active_ctas) return;

        const unsigned int tid = threadIdx.x;
        const unsigned int lane = tid & 31u;
        const unsigned int hw = tid >> 4;
        const unsigned int q = tid & 15u;
        const unsigned long long item = (cta_linear << 3) + hw;

        float lane_max = 0.0f;
        if (item < total_items) {
            const unsigned int row = static_cast<unsigned int>(item / gridDim.x);
            const unsigned int head = static_cast<unsigned int>(item - static_cast<unsigned long long>(row) * gridDim.x);
            unsigned long long pol_ef;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

            const uint4 x_u4 = qwen4_nf8_ld_ef(
                input + static_cast<unsigned long long>(row) * input_stride + head * 128u + q * 8u, pol_ef);
            const uint4 g_u4 = qwen4_nf8_ld_ef(
                gate + static_cast<unsigned long long>(row) * gate_stride + head * 128u + q * 8u, pol_ef);
            const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight + q * 8u));

            float f[8], gv[8], w[8];
            qwen4_nf8_unpack8(x_u4, input, f);
            qwen4_nf8_unpack8(g_u4, gate, gv);
            qwen4_nf8_unpack8(w_u4, weight, w);

            const float total = qwen4_nf8_halfwarp_sum8(f);
            const float rms = rsqrtf(total * (1.0f / 128.0f) + eps);
            float vf[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                vf[c] = qwen4_nf8_div_rn_1p_exp(f[c] * rms * w[c], gv[c]);
            }
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(vf[0], vf[1]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(vf[2], vf[3]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(vf[4], vf[5]);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(vf[6], vf[7]);
            const uint4 out_u4 = make_uint4(
                gdn_bf162_as_u32(b0), gdn_bf162_as_u32(b1),
                gdn_bf162_as_u32(b2), gdn_bf162_as_u32(b3));
            qwen4_nf8_st_u4_wb(
                output + static_cast<unsigned long long>(row) * output_stride + head * 128u + q * 8u,
                out_u4);

            const __nv_bfloat162 bm = __hmax2(__hmax2(__habs2(b0), __habs2(b1)),
                                              __hmax2(__habs2(b2), __habs2(b3)));
            const float2 bmf = __bfloat1622float2(bm);
            lane_max = fmaxf(bmf.x, bmf.y);
        }
        if (amax_bits != nullptr) {
            const float warp_max = qwen4_nf8_warp_max32(lane_max);
            if (lane == 0u) qwen4_atomic_max_prechecked(amax_bits, warp_max);
        }
        return;
    }

    __shared__ float sm_sum[4];
    __shared__ float sm_max[4];
    const unsigned int head = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const float f = qwen4_nf8_load(input[static_cast<unsigned long long>(row) * input_stride + head * head_dim + i]);
    const float total = qwen4_nf8_block_sum_1sync(f * f, sm_sum);
    const float rms = rsqrtf(qwen4_nf8_div_approx(total, static_cast<float>(head_dim)) + eps);
    const float w = __bfloat162float(__ldg(weight + i));
    const float gv = __bfloat162float(gate[static_cast<unsigned long long>(row) * gate_stride + head * head_dim + i]);
    const __nv_bfloat16 b = __float2bfloat16(qwen4_nf8_div_rn_1p_exp(f * rms * w, gv));
    output[static_cast<unsigned long long>(row) * output_stride + head * head_dim + i] = b;
    const float m = qwen4_nf8_block_max_1sync(fabsf(__bfloat162float(b)), sm_max);
    if (i == 0u && amax_bits != nullptr) qwen4_atomic_max_prechecked(amax_bits, m);
}

template <typename InT>
__device__ __forceinline__ void qwen4_gated_rms_norm_16in_amax_v2_body(
    const InT* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output,
    unsigned int* __restrict__ amax_bits,
    unsigned int head_dim,
    float eps,
    unsigned int input_stride,
    unsigned int gate_stride,
    unsigned int output_stride,
    unsigned int rows
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int sub = lane >> 4;
    const unsigned int q = lane & 15u;
    const unsigned int head = blockIdx.x * 16u + warp * 2u + sub;
    const unsigned int rows_per_cta = (rows > 96u) ? 4u : 1u;
    const unsigned int row0 = blockIdx.y * rows_per_cta;
    if (head * 128u >= input_stride || head_dim != 128u || row0 >= rows) return;

    const unsigned int r_end = min(rows_per_cta, rows - row0);
    unsigned long long pol_ef, pol_el;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_el));

    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight + q * 8u));
    const InT* x_ptr = input + static_cast<unsigned long long>(row0) * input_stride + head * 128u + q * 8u;
    const __nv_bfloat16* g_ptr = gate + static_cast<unsigned long long>(row0) * gate_stride + head * 128u + q * 8u;
    __nv_bfloat16* o_ptr = output + static_cast<unsigned long long>(row0) * output_stride + head * 128u + q * 8u;

    uint4 x_cur = qwen4_nf8_ld_ef(x_ptr, pol_ef);
    uint4 g_cur = qwen4_nf8_ld_ef(g_ptr, pol_ef);
    float lane_max = 0.0f;

    #pragma unroll 1
    for (unsigned int r = 0u; r < r_end; ++r) {
        uint4 x_nxt, g_nxt;
        if (r + 1u < r_end) {
            x_nxt = qwen4_nf8_ld_ef(x_ptr + input_stride, pol_ef);
            g_nxt = qwen4_nf8_ld_ef(g_ptr + gate_stride, pol_ef);
        }
        float f[8];
        qwen4_nf8_unpack8(x_cur, input, f);
        x_cur = x_nxt;
        const uint4 g_use = g_cur;
        g_cur = g_nxt;

        const float total = qwen4_nf8_halfwarp_sum8(f);
        const float rms = rsqrtf(total * (1.0f / 128.0f) + eps);
        const __nv_bfloat162 b0 = qwen4_nf8_pair_norm_bf162(f[0], f[1], rms, g_use.x, w_u4.x);
        const __nv_bfloat162 b1 = qwen4_nf8_pair_norm_bf162(f[2], f[3], rms, g_use.y, w_u4.y);
        const __nv_bfloat162 b2 = qwen4_nf8_pair_norm_bf162(f[4], f[5], rms, g_use.z, w_u4.z);
        const __nv_bfloat162 b3 = qwen4_nf8_pair_norm_bf162(f[6], f[7], rms, g_use.w, w_u4.w);
        const uint4 out_u4 = make_uint4(
            gdn_bf162_as_u32(b0), gdn_bf162_as_u32(b1),
            gdn_bf162_as_u32(b2), gdn_bf162_as_u32(b3));
        qwen4_nf8_st_u4_el(o_ptr, out_u4, pol_el);

        const __nv_bfloat162 bm = __hmax2(__hmax2(__habs2(b0), __habs2(b1)),
                                          __hmax2(__habs2(b2), __habs2(b3)));
        const float2 bmf = __bfloat1622float2(bm);
        lane_max = fmaxf(lane_max, fmaxf(bmf.x, bmf.y));

        x_ptr += input_stride;
        g_ptr += gate_stride;
        o_ptr += output_stride;
    }

    if (amax_bits != nullptr) {
        const float warp_max = qwen4_nf8_warp_max32(lane_max);
        if (lane == 0u) qwen4_atomic_max_prechecked(amax_bits, warp_max);
    }
}

}  // namespace

#define QWEN4_NF8_V2_ENTRIES(SUFFIX, IN_T)                                                \
    extern "C" __global__ void __launch_bounds__(256, 5) qwen4_gdn_norm_amax_##SUFFIX##_v2( \
        const IN_T* input, const __nv_bfloat16* gate, const __nv_bfloat16* weight,        \
        unsigned int* amax_bits, unsigned int head_dim, float eps,                        \
        unsigned int input_stride, unsigned int gate_stride, unsigned int rows) {         \
        qwen4_nf8_amax_v2_body<IN_T>(input, gate, weight, amax_bits, head_dim, eps,       \
                                     input_stride, gate_stride, rows);                    \
    }                                                                                     \
    extern "C" __global__ void __launch_bounds__(256, 5) qwen4_gdn_norm_fp8_##SUFFIX##_v2( \
        const IN_T* input, const __nv_bfloat16* gate, const __nv_bfloat16* weight,        \
        const unsigned int* amax_bits, __nv_fp8_e4m3* out, float* scale_out,              \
        unsigned int head_dim, float eps, unsigned int input_stride,                      \
        unsigned int gate_stride, unsigned int output_stride, unsigned int rows,          \
        unsigned int discard_flags) {                                                     \
        qwen4_nf8_quant_v2_body<IN_T, false>(input, gate, weight, amax_bits, out,         \
                                             scale_out, head_dim, eps, input_stride,      \
                                             gate_stride, output_stride, rows,            \
                                             nullptr, discard_flags);                     \
    }                                                                                     \
    extern "C" __global__ void __launch_bounds__(256, 5)                                  \
        qwen4_gdn_norm_fp8_##SUFFIX##_v2_strip(                                           \
            const IN_T* input, const __nv_bfloat16* gate, const __nv_bfloat16* weight,    \
            const unsigned int* amax_bits, __nv_fp8_e4m3* out, float* scale_out,          \
            unsigned int head_dim, float eps, unsigned int input_stride,                  \
            unsigned int gate_stride, unsigned int output_stride, unsigned int rows,      \
            const unsigned char* qkv_discard, unsigned int discard_flags) {               \
        qwen4_nf8_quant_v2_body<IN_T, true>(input, gate, weight, amax_bits, out,          \
                                            scale_out, head_dim, eps, input_stride,       \
                                            gate_stride, output_stride, rows,             \
                                            qkv_discard, discard_flags);                  \
    }                                                                                     \
    extern "C" __global__ void __launch_bounds__(128, 12)                                 \
        qwen4_gated_rms_norm_##SUFFIX##in_amax(                                           \
            const IN_T* input, const __nv_bfloat16* gate, const __nv_bfloat16* weight,    \
            __nv_bfloat16* output, unsigned int* amax_bits, unsigned int head_dim,        \
            float eps, unsigned int input_stride, unsigned int gate_stride,               \
            unsigned int output_stride) {                                                 \
        qwen4_gated_rms_norm_16in_amax_body<IN_T>(input, gate, weight, output, amax_bits, \
                                                  head_dim, eps, input_stride,            \
                                                  gate_stride, output_stride);            \
    }                                                                                     \
    extern "C" __global__ void __launch_bounds__(256, 5)                                  \
        qwen4_gated_rms_norm_##SUFFIX##in_amax_v2(                                        \
            const IN_T* input, const __nv_bfloat16* gate, const __nv_bfloat16* weight,    \
            __nv_bfloat16* output, unsigned int* amax_bits, unsigned int head_dim,        \
            float eps, unsigned int input_stride, unsigned int gate_stride,               \
            unsigned int output_stride, unsigned int rows) {                              \
        qwen4_gated_rms_norm_16in_amax_v2_body<IN_T>(input, gate, weight, output,         \
                                                     amax_bits, head_dim, eps,            \
                                                     input_stride, gate_stride,           \
                                                     output_stride, rows);                \
    }

QWEN4_NF8_V2_ENTRIES(bf16, __nv_bfloat16)
QWEN4_NF8_V2_ENTRIES(f16, __half)

namespace {

__device__ __forceinline__ float qwen4_nvfp4_mul_rn(float lhs, float rhs) {
    float result;
    asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(lhs), "f"(rhs));
    return result;
}

__device__ __forceinline__ float qwen4_nvfp4_rcp_approx_ftz(float value) {
    float result;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
}

__device__ __forceinline__ float qwen4_nvfp4_rcp_nr1_pos(float value) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(value));
    return __fmaf_rn(__fmaf_rn(-value, r, 1.0f), r, r);
}

__device__ __forceinline__ unsigned int qwen4_nvfp4_cvt_f32x8_to_e2m1x8(
    const float (&values)[8],
    float scale
) {
    unsigned int result;
    const float v0 = qwen4_nvfp4_mul_rn(values[0], scale);
    const float v1 = qwen4_nvfp4_mul_rn(values[1], scale);
    const float v2 = qwen4_nvfp4_mul_rn(values[2], scale);
    const float v3 = qwen4_nvfp4_mul_rn(values[3], scale);
    const float v4 = qwen4_nvfp4_mul_rn(values[4], scale);
    const float v5 = qwen4_nvfp4_mul_rn(values[5], scale);
    const float v6 = qwen4_nvfp4_mul_rn(values[6], scale);
    const float v7 = qwen4_nvfp4_mul_rn(values[7], scale);
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(result)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return result;
}

__device__ __forceinline__ unsigned long long qwen4_nvfp4_scale_offset_128x4(
    unsigned int row,
    unsigned int group,
    unsigned int k_tiles
) {
    const unsigned long long tile_idx =
        static_cast<unsigned long long>(row >> 7) * k_tiles + (group >> 2);
    const unsigned int r = row & 127u;
    return (tile_idx << 9) + ((r & 31u) << 4) + ((r >> 5) << 2) + (group & 3u);
}

template <typename InT, unsigned int ROWS_PER_CTA = 8u>
__device__ __forceinline__ void qwen4_nf4_quant_v2_strip_body(
    const InT* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    unsigned char* __restrict__ packed_out,
    unsigned char* __restrict__ scale_out,
    float* __restrict__ alpha_out,
    float weight_scale_2,
    unsigned int head_dim,
    float eps,
    unsigned int input_stride,
    unsigned int gate_stride,
    unsigned int output_stride,
    unsigned int strip_rows,
    unsigned int row_offset,
    unsigned int total_rows,
    const unsigned char* __restrict__ qkv_discard,
    unsigned int discard_flags
) {
    static_assert(ROWS_PER_CTA >= 1u && ROWS_PER_CTA <= 8u, "ROWS_PER_CTA must be in 1..=8");
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int sub = lane >> 4;
    const unsigned int q = lane & 15u;
    const unsigned int head = blockIdx.x * 16u + warp * 2u + sub;
    const unsigned int row0 = (gridDim.y - 1u - blockIdx.y) * ROWS_PER_CTA;
    if (head * 128u >= output_stride || head_dim != 128u || row0 >= strip_rows) return;

    const unsigned int r_end = min(ROWS_PER_CTA, strip_rows - row0);
    const bool x_aligned =
        ((reinterpret_cast<unsigned long long>(input) & 127ull) == 0ull)
        && (((input_stride * static_cast<unsigned int>(sizeof(InT))) & 127u) == 0u);
    const bool can_disc_x = ((discard_flags & QWEN4_NF8_DISC_X) != 0u) && x_aligned;
    const bool can_disc_g =
        ((discard_flags & QWEN4_NF8_DISC_G) != 0u)
        && ((reinterpret_cast<unsigned long long>(gate) & 127ull) == 0ull)
        && (((gate_stride * static_cast<unsigned int>(sizeof(__nv_bfloat16))) & 127u) == 0u);
    const unsigned int qkv_lines_per_row =
        (gridDim.x == 3u) ? 160u : ((gridDim.x == 2u) ? 128u : ((gridDim.x == 1u) ? 64u : 0u));
    const bool can_disc_qkv =
        ((discard_flags & QWEN4_NF8_DISC_QKV) != 0u)
        && qkv_discard != nullptr
        && qkv_lines_per_row != 0u
        && ((reinterpret_cast<unsigned long long>(qkv_discard) & 127ull) == 0ull);

    if (can_disc_qkv) {
        const unsigned int cta_span = gridDim.x * 256u;
        const unsigned int tid_grp = blockIdx.x * 256u + threadIdx.x;
        const unsigned int total_lines = r_end * qkv_lines_per_row;
        if (tid_grp < total_lines) {
            const unsigned char* qd =
                qkv_discard
                + (static_cast<unsigned long long>(row0) * qkv_lines_per_row + tid_grp) * 128ull;
            asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(qd) : "memory");
            if constexpr (ROWS_PER_CTA > 4u) {
                if (tid_grp + cta_span < total_lines) {
                    const unsigned char* qd2 = qd + static_cast<unsigned long long>(cta_span) * 128ull;
                    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(qd2) : "memory");
                }
            }
        }
    }

    unsigned long long pol_ef;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight + q * 8u));
    const float wmax = qwen4_nf8_halfwarp_wmax(w_u4);
    const float amax = fmaxf(11.31370849898476f * wmax, 1e-30f);
    const float scale2 = qwen4_nvfp4_mul_rn(amax, 1.0f / 2688.0f);
    const float inv_scale2_over_6 = qwen4_nvfp4_mul_rn(448.0f, qwen4_nvfp4_rcp_nr1_pos(amax));
    if (alpha_out != nullptr && blockIdx.x == 0u && row0 == 0u && threadIdx.x == 0u) {
        alpha_out[0] = qwen4_nvfp4_mul_rn(scale2, weight_scale_2);
    }

    const unsigned int groups = output_stride >> 4;
    const unsigned int k_tiles = (groups + 3u) >> 2;
    const unsigned int group = head * 8u + (q >> 1);
    const unsigned long long half_out_stride = static_cast<unsigned long long>(output_stride >> 1);
    const bool disc_lane = (q == 0u || q == 8u);

    const InT* x_ptr = input + static_cast<unsigned long long>(row0) * input_stride + head * 128u + q * 8u;
    const __nv_bfloat16* g_ptr = gate + static_cast<unsigned long long>(row0) * gate_stride + head * 128u + q * 8u;
    unsigned char* p_out_ptr =
        packed_out + static_cast<unsigned long long>(row_offset + row0) * half_out_stride
        + static_cast<unsigned long long>(head) * 64ull + static_cast<unsigned long long>(q) * 4ull;

    uint4 x_cur = qwen4_nf8_ld_ef(x_ptr, pol_ef);
    uint4 g_cur = qwen4_nf8_ld_ef(g_ptr, pol_ef);

    #pragma unroll 1
    for (unsigned int r = 0u; r < r_end; ++r) {
        uint4 x_nxt, g_nxt;
        if (r + 1u < r_end) {
            x_nxt = qwen4_nf8_ld_ef(x_ptr + input_stride, pol_ef);
            g_nxt = qwen4_nf8_ld_ef(g_ptr + gate_stride, pol_ef);
        }

        float f[8];
        qwen4_nf8_unpack8(x_cur, input, f);
        x_cur = x_nxt;
        const uint4 g_use = g_cur;
        g_cur = g_nxt;

        const float total = qwen4_nf8_halfwarp_sum8(f);
        if (can_disc_x) {
            __syncwarp();
            if (disc_lane) {
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(x_ptr) : "memory");
            }
        }
        const float rms = rsqrtf(total * (1.0f / 128.0f) + eps);
        float vs[8];
        qwen4_nf8_pair_norm(f[0], f[1], rms, g_use.x, w_u4.x, vs[0], vs[1]);
        qwen4_nf8_pair_norm(f[2], f[3], rms, g_use.y, w_u4.y, vs[2], vs[3]);
        qwen4_nf8_pair_norm(f[4], f[5], rms, g_use.z, w_u4.z, vs[4], vs[5]);
        qwen4_nf8_pair_norm(f[6], f[7], rms, g_use.w, w_u4.w, vs[6], vs[7]);
        float local_max = fmaxf(
            fmaxf(fmaxf(fabsf(vs[0]), fabsf(vs[1])), fmaxf(fabsf(vs[2]), fabsf(vs[3]))),
            fmaxf(fmaxf(fabsf(vs[4]), fabsf(vs[5])), fmaxf(fabsf(vs[6]), fabsf(vs[7]))));

        const float partner_max = __shfl_xor_sync(0xffffffffu, local_max, 1);
        const float group_max = fmaxf(local_max, partner_max);
        const float fp8_float =
            (group_max > 0.0f) ? fminf(qwen4_nvfp4_mul_rn(group_max, inv_scale2_over_6), 448.0f) : 0.0f;
        const __nv_fp8_e4m3 encoded_scale = __nv_fp8_e4m3(fp8_float);
        const float decoded = static_cast<float>(encoded_scale);
        const float effective_scale = qwen4_nvfp4_mul_rn(decoded, scale2);
        const float inv_eff =
            (effective_scale > 0.0f) ? qwen4_nvfp4_rcp_approx_ftz(effective_scale) : 0.0f;

        const unsigned int packed4 = qwen4_nvfp4_cvt_f32x8_to_e2m1x8(vs, inv_eff);
        *reinterpret_cast<unsigned int*>(p_out_ptr) = packed4;

        const unsigned int s0 = static_cast<unsigned int>(encoded_scale.__x);
        const unsigned int s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
        const unsigned int s2 = __shfl_xor_sync(0xffffffffu, s0, 4);
        const unsigned int s3 = __shfl_xor_sync(0xffffffffu, s1, 4);
        if ((q & 7u) == 0u) {
            const unsigned int abs_row = row_offset + row0 + r;
            const unsigned int sf4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            *reinterpret_cast<unsigned int*>(
                scale_out + qwen4_nvfp4_scale_offset_128x4(abs_row, group, k_tiles)) = sf4;
        }

        if (can_disc_g) {
            __syncwarp();
            if (disc_lane) {
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(g_ptr) : "memory");
            }
        }
        x_ptr += input_stride;
        g_ptr += gate_stride;
        p_out_ptr += half_out_stride;
    }

    if (row_offset + strip_rows == total_rows && row0 == 0u && (q & 7u) == 0u) {
        const unsigned int padded_rows = ((total_rows + 127u) >> 7) << 7;
        for (unsigned int pad_row = total_rows; pad_row < padded_rows; ++pad_row) {
            *reinterpret_cast<unsigned int*>(
                scale_out + qwen4_nvfp4_scale_offset_128x4(pad_row, group, k_tiles)) = 0u;
        }
    }
}

}  // namespace

#define QWEN4_NF4_V2_STRIP_ENTRY(SUFFIX, IN_T)                                                \
    extern "C" __global__ void __launch_bounds__(256, 5)                                      \
        qwen4_gdn_norm_nvfp4_##SUFFIX##_v2_strip(                                             \
            const IN_T* input, const __nv_bfloat16* gate, const __nv_bfloat16* weight,        \
            unsigned char* packed_out, unsigned char* scale_out, float* alpha_out,            \
            float weight_scale_2, unsigned int head_dim, float eps,                           \
            unsigned int input_stride, unsigned int gate_stride, unsigned int output_stride,  \
            unsigned int strip_rows, unsigned int row_offset, unsigned int total_rows,        \
            const unsigned char* qkv_discard, unsigned int discard_flags) {                   \
        qwen4_nf4_quant_v2_strip_body<IN_T>(                                                  \
            input, gate, weight, packed_out, scale_out, alpha_out, weight_scale_2, head_dim,  \
            eps, input_stride, gate_stride, output_stride, strip_rows, row_offset,            \
            total_rows, qkv_discard, discard_flags);                                          \
    }

QWEN4_NF4_V2_STRIP_ENTRY(bf16, __nv_bfloat16)
QWEN4_NF4_V2_STRIP_ENTRY(f16, __half)
