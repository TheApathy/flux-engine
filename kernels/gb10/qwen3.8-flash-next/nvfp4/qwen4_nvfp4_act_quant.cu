// SPDX-License-Identifier: AGPL-3.0-only
//
// Zero-sync, CUDA-graph-safe NVFP4 activation quantizers and 128x4 weight-scale
// swizzler for native CUDA 13.0 cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` +
// `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`) projections in Flash-Next.
//
// All kernels operate purely on device pointers (zero host syncs, zero D2H
// scalar reads). Device-side `alpha = act_scale2 * weight_scale_2` is produced
// directly on stream for `CUBLASLT_POINTER_MODE_DEVICE`.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float mul_rn(float lhs, float rhs) {
    float result;
    asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(lhs), "f"(rhs));
    return result;
}

__device__ __forceinline__ float rcp_approx_ftz(float value) {
    float result;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
}

__device__ __forceinline__ float rcp_nr1_pos(float value) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(value));
    return __fmaf_rn(__fmaf_rn(-value, r, 1.0f), r, r);
}

__device__ __forceinline__ void st8_l2_el(void* dst, uint2 v, uint64_t pol_el) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "l"(pol_el) : "memory");
}

__device__ __forceinline__ void st8_cs(void* dst, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st1_l2_el(void* dst, unsigned int v, uint64_t pol_el) {
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;\n"
                 :: "l"(dst), "r"(v), "l"(pol_el) : "memory");
}

__device__ __forceinline__ void st1_cs(void* dst, unsigned int v) {
    asm volatile("st.global.cs.u8 [%0], %1;\n"
                 :: "l"(dst), "r"(v) : "memory");
}

// Blackwell hardware E2M1x2 rounding conversion: packs 8 FP32 values into one
// 32-bit word (low nibble = even index, high nibble = odd index, matching
// cuBLASLt `CUDA_R_4F_E2M1` row-major K-packed layout).
__device__ __forceinline__ unsigned int cvt_f32x8_to_e2m1x8(const float* values, float scale) {
    unsigned int result;
    const float v0 = mul_rn(values[0], scale);
    const float v1 = mul_rn(values[1], scale);
    const float v2 = mul_rn(values[2], scale);
    const float v3 = mul_rn(values[3], scale);
    const float v4 = mul_rn(values[4], scale);
    const float v5 = mul_rn(values[5], scale);
    const float v6 = mul_rn(values[6], scale);
    const float v7 = mul_rn(values[7], scale);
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

// CUDA 13.0 cuBLASLt `128x4` swizzled block-scale byte offset:
// matches `spark_runtime::cublaslt::block_scale_swizzle_offset`.
__device__ __forceinline__ unsigned long long scale_offset_128x4(
    unsigned int row,
    unsigned int group,
    unsigned int k_tiles
) {
    const unsigned long long tile_idx =
        static_cast<unsigned long long>(row >> 7) * k_tiles + (group >> 2);
    const unsigned int r = row & 127u;
    return (tile_idx << 9) + ((r & 31u) << 4) + ((r >> 5) << 2) + (group & 3u);
}

__device__ __forceinline__ void load_bf16_8_ef(
    const __nv_bfloat16* __restrict__ ptr,
    uint64_t pol_ef,
    float* __restrict__ out
) {
    uint4 raw;
    asm volatile(
        "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
        : "l"(ptr), "l"(pol_ef));
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]);
    const float2 f3 = __bfloat1622float2(p[3]);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

__device__ __forceinline__ float decode_e4m3_finite(unsigned char b) {
    if ((b & 0x7fu) == 0x7fu) return 0.0f;
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

__device__ __forceinline__ float block_max_256(float v, float* sm) {
    for (int d = 16; d; d >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    }
    if ((threadIdx.x & 31u) == 0u) {
        sm[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        float w = (threadIdx.x < (blockDim.x >> 5)) ? sm[threadIdx.x] : 0.0f;
        for (int d = 16; d; d >>= 1) {
            w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, d));
        }
        if (threadIdx.x == 0u) sm[0] = w;
    }
    __syncthreads();
    return sm[0];
}

}  // namespace

// Self-contained BF16 global absmax reduction (identical `atomicMax` u32 float-bits
// contract to `qwen4_fp8_proj::qwen4_fp8_act_amax` and fused producer amax slots).
// Caller must zero `amax_bits` (4 bytes) before launch. `count` must be a multiple of 8.
extern "C" __global__ void __launch_bounds__(256) qwen4_nvfp4_act_amax_bf16(
    const __nv_bfloat16* __restrict__ x,
    unsigned long long count,
    unsigned int* __restrict__ amax_bits
) {
    __shared__ float sm[32];
    float m = 0.0f;
    const uint4* v = reinterpret_cast<const uint4*>(x);
    const unsigned long long vecs = count >> 3;
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs;
         i += stride) {
        const uint4 w = v[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    m = block_max_256(m, sm);
    if (threadIdx.x == 0u) {
        atomicMax(amax_bits, __float_as_uint(m));
    }
}

// Vectorized Blackwell PTX BF16 -> NVFP4 E2M1 + 128x4 UE4M3 block-scale quantizer.
//
// Reads global absmax from `amax_bits[0]` (device u32 float bits), writes:
// - `packed_out`: row-major `[rows, cols / 2]` packed E2M1 bytes,
// - `scale_out`: `128x4`-swizzled UE4M3 block scales with every padded row
//   (`rows..padded_rows`) and padded K-group (`groups..padded_groups`) zeroed,
// - `act_scale2_out[0]` (when non-null): `act_scale2 = amax / 2688.0f` (or `1.0f` if zero),
// - `alpha_out[0]` (when non-null): `act_scale2 * weight_scale_2` for direct
//   `CUBLASLT_POINTER_MODE_DEVICE` matmul consumption without a separate alpha launch.
//
// Grid: `[div_ceil(padded_groups, 128), min(padded_rows, 32768), 1]`, Block: `[128, 1, 1]`.
extern "C" __global__ void __launch_bounds__(128) qwen4_nvfp4_quant_bf16_128x4_from_amax(
    const __nv_bfloat16* __restrict__ input,
    const unsigned int* __restrict__ amax_bits,
    unsigned char* __restrict__ packed_out,
    unsigned char* __restrict__ scale_out,
    float* __restrict__ act_scale2_out,
    float* __restrict__ alpha_out,
    float weight_scale_2,
    unsigned int rows,
    unsigned int cols
) {
    const unsigned int group = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int groups = cols >> 4;
    const unsigned int k_tiles = (groups + 3u) >> 2;
    const unsigned int padded_groups = k_tiles << 2;
    if (group >= padded_groups) return;

    const float amax = __uint_as_float(amax_bits[0]);
    const bool positive = isfinite(amax) && (amax > 1e-30f);
    const float scale2 = positive ? mul_rn(amax, 1.0f / 2688.0f) : 1.0f;
    const float inv_scale2_over_6 = positive ? mul_rn(448.0f, rcp_nr1_pos(amax)) : 0.0f;

    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) {
        if (act_scale2_out != nullptr) {
            act_scale2_out[0] = scale2;
        }
        if (alpha_out != nullptr) {
            alpha_out[0] = mul_rn(scale2, weight_scale_2);
        }
    }

    const unsigned int padded_rows = ((rows + 127u) >> 7) << 7;
    const unsigned long long half_cols = static_cast<unsigned long long>(cols >> 1);
    uint64_t pol_ef;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

    for (unsigned int row = blockIdx.y; row < padded_rows; row += gridDim.y) {
        if (row >= rows || group >= groups) {
            scale_out[scale_offset_128x4(row, group, k_tiles)] = 0u;
            continue;
        }

        const __nv_bfloat16* group_in =
            input + static_cast<unsigned long long>(row) * cols + (static_cast<unsigned long long>(group) << 4);
        float values[16];
        load_bf16_8_ef(group_in, pol_ef, values);
        load_bf16_8_ef(group_in + 8u, pol_ef, values + 8);

        float group_max = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            group_max = fmaxf(group_max, fabsf(values[i]));
        }

        const float fp8_float =
            (group_max > 0.0f) ? fminf(mul_rn(group_max, inv_scale2_over_6), 448.0f) : 0.0f;
        const __nv_fp8_e4m3 encoded_scale = __nv_fp8_e4m3(fp8_float);
        scale_out[scale_offset_128x4(row, group, k_tiles)] = encoded_scale.__x;

        const float decoded = static_cast<float>(encoded_scale);
        const float effective_scale = mul_rn(decoded, scale2);
        const float inv_eff = (effective_scale > 0.0f) ? rcp_approx_ftz(effective_scale) : 0.0f;

        uint2 packed;
        packed.x = cvt_f32x8_to_e2m1x8(values, inv_eff);
        packed.y = cvt_f32x8_to_e2m1x8(values + 8, inv_eff);
        *reinterpret_cast<uint2*>(
            packed_out + static_cast<unsigned long long>(row) * half_cols
            + (static_cast<unsigned long long>(group) << 3)) = packed;
    }
}

// Single-pass FP8 E4M3 -> NVFP4 E2M1 + 128x4 UE4M3 block-scale requantizer
// for fused E4M3 producers (`GDN_NORM_FP8`, `QSA_PREFILL_E4M3_OUT`).
//
// Because each E4M3 value satisfies `|q| <= 448.0` and `x = q * a_scale`, setting
// `act_scale2 = a_scale / 6.0` makes every group scale `sf = max(|q|) <= 448.0`
// exact in `UE4M3` with zero absmax reduction pass and zero scale-rounding error.
//
// Grid: `[div_ceil(padded_groups, 128), min(padded_rows, 32768), 1]`, Block: `[128, 1, 1]`.
extern "C" __global__ void __launch_bounds__(128) qwen4_nvfp4_quant_e4m3_128x4(
    const unsigned char* __restrict__ a8,
    const float* __restrict__ a_scale_ptr,
    unsigned char* __restrict__ packed_out,
    unsigned char* __restrict__ scale_out,
    float* __restrict__ act_scale2_out,
    float* __restrict__ alpha_out,
    float weight_scale_2,
    unsigned int rows,
    unsigned int cols
) {
    const unsigned int group = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int groups = cols >> 4;
    const unsigned int k_tiles = (groups + 3u) >> 2;
    const unsigned int padded_groups = k_tiles << 2;
    if (group >= padded_groups) return;

    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) {
        const float a_scale = a_scale_ptr[0];
        const float act_scale2 = mul_rn(a_scale, 1.0f / 6.0f);
        if (act_scale2_out != nullptr) {
            act_scale2_out[0] = act_scale2;
        }
        if (alpha_out != nullptr) {
            alpha_out[0] = mul_rn(act_scale2, weight_scale_2);
        }
    }

    const unsigned int padded_rows = ((rows + 127u) >> 7) << 7;
    const unsigned long long half_cols = static_cast<unsigned long long>(cols >> 1);
    uint64_t pol_ef;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

    for (unsigned int row = blockIdx.y; row < padded_rows; row += gridDim.y) {
        if (row >= rows || group >= groups) {
            scale_out[scale_offset_128x4(row, group, k_tiles)] = 0u;
            continue;
        }

        const unsigned char* group_ptr =
            a8 + static_cast<unsigned long long>(row) * cols + (static_cast<unsigned long long>(group) << 4);
        uint4 raw;
        asm volatile(
            "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
            : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
            : "l"(group_ptr), "l"(pol_ef));

        const unsigned int words[4] = {raw.x, raw.y, raw.z, raw.w};
        float values[16];
        float group_max = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const unsigned int word = words[w];
            const float v0 = decode_e4m3_finite(static_cast<unsigned char>(word & 0xffu));
            const float v1 = decode_e4m3_finite(static_cast<unsigned char>((word >> 8) & 0xffu));
            const float v2 = decode_e4m3_finite(static_cast<unsigned char>((word >> 16) & 0xffu));
            const float v3 = decode_e4m3_finite(static_cast<unsigned char>((word >> 24) & 0xffu));
            values[w * 4 + 0] = v0;
            values[w * 4 + 1] = v1;
            values[w * 4 + 2] = v2;
            values[w * 4 + 3] = v3;
            group_max = fmaxf(group_max, fmaxf(fabsf(v0), fabsf(v1)));
            group_max = fmaxf(group_max, fmaxf(fabsf(v2), fabsf(v3)));
        }

        const __nv_fp8_e4m3 encoded_scale = __nv_fp8_e4m3(fminf(group_max, 448.0f));
        scale_out[scale_offset_128x4(row, group, k_tiles)] = encoded_scale.__x;

        const float decoded = static_cast<float>(encoded_scale);
        const float inv_eff = (decoded > 0.0f) ? mul_rn(6.0f, rcp_approx_ftz(decoded)) : 0.0f;

        uint2 packed;
        packed.x = cvt_f32x8_to_e2m1x8(values, inv_eff);
        packed.y = cvt_f32x8_to_e2m1x8(values + 8, inv_eff);
        *reinterpret_cast<uint2*>(
            packed_out + static_cast<unsigned long long>(row) * half_cols
            + (static_cast<unsigned long long>(group) << 3)) = packed;
    }
}

// One-time weight preparation: swizzles flat `[N, K/16]` UE4M3 scales into
// cuBLASLt `128x4` layout (zeroing all padded rows/groups), and when
// `qg_heads != 0` also row-permutes `[Q_h, G_h]` -> `[Q_all | G_all]` into
// `packed_out` so `q_proj` writes deinterleaved outputs directly.
//
// Grid: `[div_ceil(padded_groups, 128), min(padded_N, 32768), 1]`, Block: `[128, 1, 1]`.
extern "C" __global__ void __launch_bounds__(128) qwen4_nvfp4_swizzle_weight_scales_128x4(
    const unsigned char* __restrict__ packed_in,
    const unsigned char* __restrict__ scale_in,
    unsigned char* __restrict__ packed_out,
    unsigned char* __restrict__ scale_out,
    unsigned int N,
    unsigned int K,
    unsigned int qg_heads,
    unsigned int qg_head_dim
) {
    const unsigned int group = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int groups = K >> 4;
    const unsigned int k_tiles = (groups + 3u) >> 2;
    const unsigned int padded_groups = k_tiles << 2;
    if (group >= padded_groups) return;

    const unsigned int padded_n = ((N + 127u) >> 7) << 7;
    const unsigned long long half_k = static_cast<unsigned long long>(K >> 1);
    const unsigned int group_dim = qg_head_dim << 1;

    for (unsigned int row = blockIdx.y; row < padded_n; row += gridDim.y) {
        if (row >= N || group >= groups) {
            scale_out[scale_offset_128x4(row, group, k_tiles)] = 0u;
            continue;
        }

        unsigned int dst_row = row;
        if (qg_heads != 0u) {
            const unsigned int h = row / group_dim;
            const unsigned int idx = row - h * group_dim;
            dst_row = (idx < qg_head_dim)
                ? (h * qg_head_dim + idx)
                : (qg_heads * qg_head_dim + h * qg_head_dim + (idx - qg_head_dim));
        }

        scale_out[scale_offset_128x4(dst_row, group, k_tiles)] =
            scale_in[static_cast<unsigned long long>(row) * groups + group];

        if (qg_heads != 0u && packed_in != nullptr && packed_out != nullptr) {
            const uint2 p8 = *reinterpret_cast<const uint2*>(
                packed_in + static_cast<unsigned long long>(row) * half_k
                + (static_cast<unsigned long long>(group) << 3));
            *reinterpret_cast<uint2*>(
                packed_out + static_cast<unsigned long long>(dst_row) * half_k
                + (static_cast<unsigned long long>(group) << 3)) = p8;
        }
    }
}

// Compute up to 4 independent device-resident FP32 `alpha[i] = act_scale2[0] * ws2[i]`
// values in a single tiny launch for shared-activation projections (Q/K/V).
// Grid: `[1, 1, 1]`, Block: `[32, 1, 1]`.
extern "C" __global__ void __launch_bounds__(32) qwen4_nvfp4_compute_alphas4(
    const float* __restrict__ act_scale2,
    float w0,
    float w1,
    float w2,
    float w3,
    unsigned int count,
    float* __restrict__ alphas_out
) {
    const unsigned int i = threadIdx.x;
    if (blockIdx.x == 0u && i < count && i < 4u) {
        const float ws2 = (i == 0u) ? w0 : ((i == 1u) ? w1 : ((i == 2u) ? w2 : w3));
        alphas_out[i] = mul_rn(act_scale2[0], ws2);
    }
}

// Device-only `alpha_out[0] = act_scale2[0] * weight_scale2[0]` for cached
// dynamically quantized BF16->NVFP4 weights (`iq_proj`, `ik_proj`), avoiding
// any host `dtoh` synchronization.
extern "C" __global__ void __launch_bounds__(32) qwen4_nvfp4_mul_scale2_dev(
    const float* __restrict__ act_scale2,
    const float* __restrict__ weight_scale2,
    float* __restrict__ alpha_out
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        alpha_out[0] = mul_rn(act_scale2[0], weight_scale2[0]);
    }
}

namespace {

__device__ __constant__ float kBaE2m1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ unsigned int swz_ba_b(unsigned int n_row, unsigned int c8) {
    return n_row * 32u + ((c8 ^ (n_row & 3u)) << 3);
}

__device__ __forceinline__ unsigned int swz_ba_b64(unsigned int n_row, unsigned int c8) {
    return n_row * 64u + ((c8 ^ (n_row & 7u)) << 3);
}

__device__ __forceinline__ unsigned int swz_ba_a32(unsigned int m_row, unsigned int ch16) {
    return m_row * 32u + ((ch16 ^ ((m_row >> 2) & 1u)) << 4);
}

__device__ __forceinline__ unsigned int decode_e2m1_pair_bf16(unsigned int byte_val, float sf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned int h2_raw;
    asm("{ .reg .b8 b0, d1, d2, d3;\n\t"
        "mov.b32 {b0, d1, d2, d3}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
        : "=r"(h2_raw)
        : "r"(byte_val));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_raw));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(mul_rn(f2.x, sf), mul_rn(f2.y, sf));
    return *reinterpret_cast<const unsigned int*>(&b2);
#else
    const float v0 = mul_rn(kBaE2m1Lut[byte_val & 0xfu], sf);
    const float v1 = mul_rn(kBaE2m1Lut[(byte_val >> 4) & 0xfu], sf);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const unsigned int*>(&b2);
#endif
}

__device__ __forceinline__ void ba_mma_bf16(
    float (&d)[4],
    unsigned int a0,
    unsigned int a1,
    unsigned int a2,
    unsigned int a3,
    unsigned int b0,
    unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ba_ldsm_x4(unsigned int (&r)[4], const void* smem) {
    const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(sa));
}

__device__ __forceinline__ void ba_cp16_el(void* smem, const void* gmem, uint64_t pol_el) {
    unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }\n"
                 : "+r"(sa));
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2;\n"
        :: "r"(sa), "l"(gmem), "l"(pol_el));
}

__device__ __forceinline__ void ba_cp16_pred(void* smem, const void* gmem, bool pred) {
    const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(gmem), "r"(bytes));
}

__device__ __forceinline__ float ba_transform_gate_or_beta(
    unsigned int col,
    float x,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    unsigned int& out_vh,
    bool& is_gate
) {
    const unsigned int group = col / 6u;
    const unsigned int within = col - group * 6u;
    if (within < 3u) {
        is_gate = false;
        out_vh = group * 3u + within;
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
        return __fmaf_rn(0.5f, t, 0.5f);
    }
    is_gate = true;
    out_vh = group * 3u + (within - 3u);
    const float a = __expf(fminf(A_log[out_vh], 20.0f));
    const float dt = __logf(1.0f + __expf(fminf(x + dt_bias[out_vh], 20.0f)));
    return __expf(-a * dt);
}

}  // namespace

// Fused BA projection + GDN gate transform directly from cuBLASLt-ready NVFP4
// activations (`a_packed` + `a_scale_128x4` + `act_scale2`) against full-BF16
// `ba_weight` `[96, K]`. Eliminates BF16 `mixed` DRAM traffic on all 36 SSM
// layers as well as the separate cuBLASLt BF16 BA GEMM, `ba_f32` scratch, and
// `qwen4_ba_gates_from_f32*` launch.
//
// Grid: `[div_ceil(M, 64), 1, 1]`, Block: `[128, 1, 1]` (4 warps x 16 rows).
// Requirements: `N == 96` (48 v-heads, 3 v-heads/group), `K % 32 == 0`.
extern "C" __global__ void __launch_bounds__(128, 3) qwen4_ba_gates_from_nvfp4(
    const unsigned char* __restrict__ a_packed,
    const unsigned char* __restrict__ a_scale_128x4,
    const float* __restrict__ act_scale2,
    const __nv_bfloat16* __restrict__ ba_weight,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gates_out,
    unsigned int M,
    unsigned int K,
    unsigned int planar,
    unsigned int out_stride
) {
    __shared__ __align__(16) __nv_bfloat16 sB[2][96 * 64];
    __shared__ __align__(16) unsigned char sA[2][64 * 32];
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int gid = lane >> 2;
    const unsigned int tid4 = lane & 3u;
    const unsigned int cta_m = blockIdx.x * 64u;
    if (cta_m >= M || K == 0u) return;
    const unsigned int ra_local = warp * 16u + gid;
    const unsigned int rb_local = ra_local + 8u;
    const unsigned int ra = cta_m + ra_local;
    const unsigned int rb = cta_m + rb_local;
    const bool ok_a = ra < M;
    const bool ok_b = rb < M;

    const unsigned int half_k = K >> 1;
    const unsigned int k_tiles = (K >> 4) >> 2;
    const unsigned int n_steps = (K + 63u) >> 6;
    uint64_t pol_el;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_el));

    auto issue_ab = [&](unsigned int step, unsigned int stage) {
        const unsigned int k0 = step << 6;
        const bool full_k64 = (k0 + 64u) <= K;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const unsigned int idx = tid + static_cast<unsigned int>(i) * 128u;
            const unsigned int n_row = idx >> 3;
            const unsigned int c8 = idx & 7u;
            const unsigned int col = k0 + (c8 << 3);
            if (full_k64 || col < K) {
                ba_cp16_el(
                    &sB[stage][swz_ba_b64(n_row, c8)],
                    ba_weight + static_cast<unsigned long long>(n_row) * K + col,
                    pol_el);
            } else {
                *reinterpret_cast<uint4*>(&sB[stage][swz_ba_b64(n_row, c8)]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        {
            const unsigned int a_r = tid >> 1;
            const unsigned int ch16 = tid & 1u;
            const unsigned int gm = cta_m + a_r;
            const unsigned int col_b = (k0 >> 1) + (ch16 << 4);
            const bool pred = (gm < M) && (full_k64 || col_b < half_k);
            const unsigned char* src = pred
                ? (a_packed + static_cast<unsigned long long>(gm) * half_k + col_b)
                : a_packed;
            ba_cp16_pred(&sA[stage][swz_ba_a32(a_r, ch16)], src, pred);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[12][4];
#pragma unroll
    for (int nb = 0; nb < 12; ++nb) {
        acc[nb][0] = 0.0f;
        acc[nb][1] = 0.0f;
        acc[nb][2] = 0.0f;
        acc[nb][3] = 0.0f;
    }

    issue_ab(0u, 0u);

    const unsigned int b_row_off = ((lane >> 4) & 1u) * 8u + (lane & 7u);
    const unsigned int b_c8_off = (lane >> 3) & 1u;
    const unsigned int quad_base = lane & ~3u;
    const unsigned int byte_shift = tid4 << 3;

#pragma unroll 1
    for (unsigned int step = 0u; step < n_steps; ++step) {
        const unsigned int stage = step & 1u;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (step + 1u < n_steps) {
            issue_ab(step + 1u, stage ^ 1u);
        }

        const unsigned int k0 = step << 6;
        const unsigned int g0 = step << 2;
        const unsigned int sc_a_pack = ok_a
            ? *reinterpret_cast<const unsigned int*>(a_scale_128x4 + scale_offset_128x4(ra, g0, k_tiles))
            : 0u;
        const unsigned int sc_b_pack = ok_b
            ? *reinterpret_cast<const unsigned int*>(a_scale_128x4 + scale_offset_128x4(rb, g0, k_tiles))
            : 0u;

#pragma unroll
        for (unsigned int sub = 0u; sub < 2u; ++sub) {
            if (k0 + sub * 32u < K) {
                const unsigned int wa = *reinterpret_cast<const unsigned int*>(
                    &sA[stage][swz_ba_a32(ra_local, sub) + (tid4 << 2)]);
                const unsigned int wb = *reinterpret_cast<const unsigned int*>(
                    &sA[stage][swz_ba_a32(rb_local, sub) + (tid4 << 2)]);
                const float sf_a0 = decode_e4m3_finite(static_cast<unsigned char>((sc_a_pack >> (sub * 16u)) & 0xffu));
                const float sf_a1 = decode_e4m3_finite(static_cast<unsigned char>((sc_a_pack >> (sub * 16u + 8u)) & 0xffu));
                const float sf_b0 = decode_e4m3_finite(static_cast<unsigned char>((sc_b_pack >> (sub * 16u)) & 0xffu));
                const float sf_b1 = decode_e4m3_finite(static_cast<unsigned char>((sc_b_pack >> (sub * 16u + 8u)) & 0xffu));

                const unsigned int a_seg0 = __shfl_sync(0xffffffffu, wa, quad_base | 0u);
                const unsigned int a_seg1 = __shfl_sync(0xffffffffu, wa, quad_base | 1u);
                const unsigned int a_seg2 = __shfl_sync(0xffffffffu, wa, quad_base | 2u);
                const unsigned int a_seg3 = __shfl_sync(0xffffffffu, wa, quad_base | 3u);
                const unsigned int b_seg0 = __shfl_sync(0xffffffffu, wb, quad_base | 0u);
                const unsigned int b_seg1 = __shfl_sync(0xffffffffu, wb, quad_base | 1u);
                const unsigned int b_seg2 = __shfl_sync(0xffffffffu, wb, quad_base | 2u);
                const unsigned int b_seg3 = __shfl_sync(0xffffffffu, wb, quad_base | 3u);

                {
                    const unsigned int a0 = decode_e2m1_pair_bf16((a_seg0 >> byte_shift) & 0xffu, sf_a0);
                    const unsigned int a1 = decode_e2m1_pair_bf16((b_seg0 >> byte_shift) & 0xffu, sf_b0);
                    const unsigned int a2 = decode_e2m1_pair_bf16((a_seg1 >> byte_shift) & 0xffu, sf_a0);
                    const unsigned int a3 = decode_e2m1_pair_bf16((b_seg1 >> byte_shift) & 0xffu, sf_b0);
#pragma unroll
                    for (unsigned int np = 0u; np < 6u; ++np) {
                        unsigned int br[4];
                        ba_ldsm_x4(br, &sB[stage][swz_ba_b64(np * 16u + b_row_off, sub * 4u + b_c8_off)]);
                        ba_mma_bf16(acc[np * 2u + 0u], a0, a1, a2, a3, br[0], br[1]);
                        ba_mma_bf16(acc[np * 2u + 1u], a0, a1, a2, a3, br[2], br[3]);
                    }
                }
                {
                    const unsigned int a0 = decode_e2m1_pair_bf16((a_seg2 >> byte_shift) & 0xffu, sf_a1);
                    const unsigned int a1 = decode_e2m1_pair_bf16((b_seg2 >> byte_shift) & 0xffu, sf_b1);
                    const unsigned int a2 = decode_e2m1_pair_bf16((a_seg3 >> byte_shift) & 0xffu, sf_a1);
                    const unsigned int a3 = decode_e2m1_pair_bf16((b_seg3 >> byte_shift) & 0xffu, sf_b1);
#pragma unroll
                    for (unsigned int np = 0u; np < 6u; ++np) {
                        unsigned int br[4];
                        ba_ldsm_x4(br, &sB[stage][swz_ba_b64(np * 16u + b_row_off, sub * 4u + 2u + b_c8_off)]);
                        ba_mma_bf16(acc[np * 2u + 0u], a0, a1, a2, a3, br[0], br[1]);
                        ba_mma_bf16(acc[np * 2u + 1u], a0, a1, a2, a3, br[2], br[3]);
                    }
                }
            }
        }
    }

    const float s2 = act_scale2[0];
    constexpr unsigned int kNv = 48u;
    const unsigned long long planar_beta_off = static_cast<unsigned long long>(M) * kNv;

#pragma unroll
    for (unsigned int nb = 0u; nb < 12u; ++nb) {
        const unsigned int c0 = nb * 8u + tid4 * 2u;
        const unsigned int c1 = c0 + 1u;
        if (ok_a) {
            unsigned int vh0, vh1;
            bool g0_flag, g1_flag;
            const float v0 = ba_transform_gate_or_beta(c0, mul_rn(acc[nb][0], s2), A_log, dt_bias, vh0, g0_flag);
            const float v1 = ba_transform_gate_or_beta(c1, mul_rn(acc[nb][1], s2), A_log, dt_bias, vh1, g1_flag);
            if (planar) {
                gates_out[(g0_flag ? 0ull : planar_beta_off) + static_cast<unsigned long long>(ra) * kNv + vh0] = v0;
                gates_out[(g1_flag ? 0ull : planar_beta_off) + static_cast<unsigned long long>(ra) * kNv + vh1] = v1;
            } else {
                gates_out[static_cast<unsigned long long>(ra) * out_stride + (g0_flag ? vh0 : (kNv + vh0))] = v0;
                gates_out[static_cast<unsigned long long>(ra) * out_stride + (g1_flag ? vh1 : (kNv + vh1))] = v1;
            }
        }
        if (ok_b) {
            unsigned int vh0, vh1;
            bool g0_flag, g1_flag;
            const float v0 = ba_transform_gate_or_beta(c0, mul_rn(acc[nb][2], s2), A_log, dt_bias, vh0, g0_flag);
            const float v1 = ba_transform_gate_or_beta(c1, mul_rn(acc[nb][3], s2), A_log, dt_bias, vh1, g1_flag);
            if (planar) {
                gates_out[(g0_flag ? 0ull : planar_beta_off) + static_cast<unsigned long long>(rb) * kNv + vh0] = v0;
                gates_out[(g1_flag ? 0ull : planar_beta_off) + static_cast<unsigned long long>(rb) * kNv + vh1] = v1;
            } else {
                gates_out[static_cast<unsigned long long>(rb) * out_stride + (g0_flag ? vh0 : (kNv + vh0))] = v0;
                gates_out[static_cast<unsigned long long>(rb) * out_stride + (g1_flag ? vh1 : (kNv + vh1))] = v1;
            }
        }
    }
}

namespace {

__device__ __forceinline__ unsigned int rtr_swz32(unsigned int row, unsigned int ch16) {
    return row * 32u + ((ch16 ^ ((row >> 2) & 1u)) << 4);
}

__device__ __forceinline__ void rtr_cp16(void* dst, const void* src, bool pred) {
    const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void rtr_cp16_ef(void* dst, const void* src, bool pred, uint64_t pol_ef) {
    unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }\n"
                 : "+r"(sa));
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(sa), "l"(src), "r"(bytes), "l"(pol_ef));
}

__device__ __forceinline__ unsigned int rtr_topk_bitrev5(unsigned int x) {
    return __brev(x) >> 27;
}

__device__ __forceinline__ void rtr_cp8(void* dst, const void* src, bool pred) {
    const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    const int bytes = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sa), "l"(src), "r"(bytes));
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

}  // namespace

// Native Blackwell W4A4 NVFP4xNVFP4 MoE router GEMM reading linear pre-quantized
// activations (`a_packed` [M, K/2] + `a_scales` [M, K/16] + `a_scale2` [M] from
// `hc_inject_upmix_bm64_mxfp8_w4a4_gate`) against row-major NVFP4 router weights
// (`b_packed` [N, K/2] + `b_scales` [N, K/16] + `b_scale2`) -> BF16 `out` [M, N].
// Eliminates the 41 MiB/layer FP8 `a8_out` write + read across all 48 MoE layers.
//
// Tile: BM=64, BN=128, BK=128, 256 threads (8 warps = 2 M x 4 N, 32x32/warp).
// Grid: `[div_ceil(N, 128), div_ceil(M, 64), 1]` (N-innermost so all 4 CTAs of each
// M-tile execute concurrently and share the 92 KiB activation tile in L2 cache!).
// Single `__syncthreads()` per K=128 step.
// Requirements: `N % 128 == 0`, `K % 128 == 0`.
extern "C" __global__ void __launch_bounds__(256, 2) qwen4_router_w4a4_gemm(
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
    __shared__ __align__(16) unsigned char sB[2][2][128 * 32];
    __shared__ __align__(16) unsigned char sSA[2][64 * 8];
    __shared__ __align__(16) unsigned char sSB[2][128 * 8];

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int gid = lane >> 2;
    const unsigned int tig = lane & 3u;

    // N-innermost grid: blockIdx.x = n_tile (0..N/128-1), blockIdx.y = m_tile (0..M/64-1).
    const unsigned int cta_n = blockIdx.x * 128u;
    const unsigned int cta_m = blockIdx.y * 64u;
    if (cta_m >= M || cta_n >= N) return;

    const unsigned int k_half = K >> 1;
    const unsigned int k_grp = K >> 4;
    const unsigned int n_steps = K >> 7;
    if (n_steps == 0u) return;

    auto issue_stage = [&](unsigned int ks, unsigned int sl) {
        // sB: 128 rows x 64 B = 256 threads x 2 halves x 16 B
        {
            const unsigned int row = tid >> 1;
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
        // sA: 64 rows x 64 B = 128 threads x 2 halves x 16 B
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
        }
        // sSB (128 x 8 B) & sSA (64 x 8 B)
        if (tid < 128u) {
            const unsigned int gn = cta_n + tid;
            const bool ok = gn < N;
            const unsigned char* src = ok
                ? (b_scales + static_cast<unsigned long long>(gn) * k_grp + ks * 8u)
                : b_scales;
            rtr_cp8(&sSB[sl][tid * 8u], src, ok);
        } else if (tid < 192u) {
            const unsigned int row = tid - 128u;
            const unsigned int gr = cta_m + row;
            const bool ok = gr < M;
            const unsigned char* src = ok
                ? (a_scales + static_cast<unsigned long long>(gr) * k_grp + ks * 8u)
                : a_scales;
            rtr_cp8(&sSA[sl][row * 8u], src, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[2][4][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[r][j][0] = 0.0f;
            acc[r][j][1] = 0.0f;
            acc[r][j][2] = 0.0f;
            acc[r][j][3] = 0.0f;
        }
    }

    // 8 warps = 2 M (32 each) x 4 N (32 each)
    const unsigned int wm = (wid >> 2) * 32u;
    const unsigned int wn = (wid & 3u) * 32u;
    const unsigned int a_swz0 = rtr_swz32(wm + (lane & 15u), lane >> 4);
    const unsigned int a_swz1 = rtr_swz32(wm + 16u + (lane & 15u), lane >> 4);
    const unsigned int b_lane_row = ((lane >> 4) & 1u) * 8u + (lane & 7u);
    const unsigned int b_lane_ch = (lane >> 3) & 1u;
    const unsigned int sa_row0 = wm + gid + (tig & 1u) * 8u;
    const unsigned int sa_row1 = sa_row0 + 16u;

    issue_stage(0u, 0u);

#pragma unroll 1
    for (unsigned int ks = 0u; ks < n_steps; ++ks) {
        const unsigned int sl = ks & 1u;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (ks + 1u < n_steps) {
            issue_stage(ks + 1u, sl ^ 1u);
        }

#pragma unroll
        for (unsigned int kh = 0u; kh < 2u; ++kh) {
            unsigned int afr0[4], afr1[4];
            ba_ldsm_x4(afr0, &sA[sl][kh][a_swz0]);
            ba_ldsm_x4(afr1, &sA[sl][kh][a_swz1]);
            const unsigned int sfa0 =
                *reinterpret_cast<const unsigned int*>(&sSA[sl][sa_row0 * 8u + kh * 4u]) & 0x7f7f7f7fu;
            const unsigned int sfa1 =
                *reinterpret_cast<const unsigned int*>(&sSA[sl][sa_row1 * 8u + kh * 4u]) & 0x7f7f7f7fu;

#pragma unroll
            for (unsigned int np = 0u; np < 2u; ++np) {
                const unsigned int n_off = wn + np * 16u;
                unsigned int br[4];
                ba_ldsm_x4(br, &sB[sl][kh][rtr_swz32(n_off + b_lane_row, b_lane_ch)]);
                const unsigned int sfb0 =
                    *reinterpret_cast<const unsigned int*>(&sSB[sl][(n_off + gid) * 8u + kh * 4u]) & 0x7f7f7f7fu;
                const unsigned int sfb1 =
                    *reinterpret_cast<const unsigned int*>(&sSB[sl][(n_off + 8u + gid) * 8u + kh * 4u]) & 0x7f7f7f7fu;

                rtr_mma_nvfp4(acc[0][np * 2u + 0u], afr0, br[0], br[1], sfa0, sfb0);
                rtr_mma_nvfp4(acc[0][np * 2u + 1u], afr0, br[2], br[3], sfa0, sfb1);
                rtr_mma_nvfp4(acc[1][np * 2u + 0u], afr1, br[0], br[1], sfa1, sfb0);
                rtr_mma_nvfp4(acc[1][np * 2u + 1u], afr1, br[2], br[3], sfa1, sfb1);
            }
        }
    }

    const float scale = mul_rn(a_scale2[0], b_scale2);
#pragma unroll
    for (unsigned int r = 0u; r < 2u; ++r) {
        const unsigned int r0 = cta_m + wm + r * 16u + gid;
        const unsigned int r1 = r0 + 8u;
        const bool ok0 = r0 < M;
        const bool ok1 = r1 < M;
#pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
            const unsigned int col = cta_n + wn + j * 8u + tig * 2u;
            if (ok0 && col + 1u < N) {
                const __nv_bfloat162 v0 =
                    __floats2bfloat162_rn(mul_rn(acc[r][j][0], scale), mul_rn(acc[r][j][1], scale));
                *reinterpret_cast<__nv_bfloat162*>(
                    out + static_cast<unsigned long long>(r0) * N + col) = v0;
            }
            if (ok1 && col + 1u < N) {
                const __nv_bfloat162 v1 =
                    __floats2bfloat162_rn(mul_rn(acc[r][j][2], scale), mul_rn(acc[r][j][3], scale));
                *reinterpret_cast<__nv_bfloat162*>(
                    out + static_cast<unsigned long long>(r1) * N + col) = v1;
            }
        }
    }
}

// Wide-N (`BN=256`) Blackwell W4A4 NVFP4xNVFP4 MoE router GEMM (`N % 256 == 0`).
// Halves N-tiles (`4 -> 2` for `N=512`), cutting `a_packed` (`21 MiB`) DRAM/L2
// reads in half while fitting inside `46,080 B <= 48 KiB` static SMEM at 2 CTAs/SM.
// Grid: `[div_ceil(N, 256), div_ceil(M, 64), 1]`, Block: `[256, 1, 1]`.
extern "C" __global__ void __launch_bounds__(256, 2) qwen4_router_w4a4_gemm_bn256(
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
        // sB: 256 rows x 64 B = 256 threads x 2 row-halves x 2 K-halves x 16 B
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
        // sA: 64 rows x 64 B = 128 threads x 2 K-halves x 16 B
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
        // sSB: 256 x 8 B = 1 thread per row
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
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[r][j][0] = 0.0f;
            acc[r][j][1] = 0.0f;
            acc[r][j][2] = 0.0f;
            acc[r][j][3] = 0.0f;
        }
    }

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
            ba_ldsm_x4(afr0, &sA[sl][kh][rtr_swz32(wm_cur + (l_cur & 15u), l_cur >> 4)]);
            ba_ldsm_x4(afr1, &sA[sl][kh][rtr_swz32(wm_cur + 16u + (l_cur & 15u), l_cur >> 4)]);
            const unsigned int sfa0 =
                *reinterpret_cast<const unsigned int*>(&sSA[sl][sa_row0 * 8u + kh * 4u]) & 0x7f7f7f7fu;
            const unsigned int sfa1 =
                *reinterpret_cast<const unsigned int*>(&sSA[sl][(sa_row0 + 16u) * 8u + kh * 4u]) & 0x7f7f7f7fu;

#pragma unroll
            for (unsigned int np = 0u; np < 4u; ++np) {
                const unsigned int n_off = wn_cur + np * 16u;
                unsigned int br[4];
                ba_ldsm_x4(br, &sB[sl][kh][rtr_swz32(n_off + b_lane_row, b_lane_ch)]);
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

    const float scale = mul_rn(a_scale2[0], b_scale2);
#pragma unroll
    for (unsigned int r = 0u; r < 2u; ++r) {
        const unsigned int r0 = cta_m + wm + r * 16u + gid;
        const unsigned int r1 = r0 + 8u;
        const bool ok0 = r0 < M;
        const bool ok1 = r1 < M;
#pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) {
            const unsigned int col = cta_n + wn + j * 8u + tig * 2u;
            if (ok0 && col + 1u < N) {
                const __nv_bfloat162 v0 =
                    __floats2bfloat162_rn(mul_rn(acc[r][j][0], scale), mul_rn(acc[r][j][1], scale));
                *reinterpret_cast<__nv_bfloat162*>(
                    out + static_cast<unsigned long long>(r0) * N + col) = v0;
            }
            if (ok1 && col + 1u < N) {
                const __nv_bfloat162 v1 =
                    __floats2bfloat162_rn(mul_rn(acc[r][j][2], scale), mul_rn(acc[r][j][3], scale));
                *reinterpret_cast<__nv_bfloat162*>(
                    out + static_cast<unsigned long long>(r1) * N + col) = v1;
            }
        }
    }
}

// Fused 0-ULP Blackwell W4A4 NVFP4xNVFP4 MoE Router GEMM (`N = 512`) + Normalized Top-10 Softmax
// (`qwen4_router_w4a4_topk_512_k10`).
//
// Eliminates the 16.56 MiB/layer `gate_logits` [M, 512] BF16 global write + 16.56 MiB/layer global
// read (1.59 GB across 48 layers at 16K prefill) AND keeps `moe_hc_prepare`'s pinned `w4_xq` slice
// resident in GB10's 24 MiB L2 right into `qwen4_moe_w4a4_gateup_v32`, while producing bit-for-bit
// identical `expert_indices` and `expert_weights` to `qwen4_router_w4a4_gemm` +
// `moe_topk_softmax_batched_w32` (`top_k = 10, normalize = 1`).
//
// Tile: BM=64, 2-pass BN=256 (`N=512`), BK=128, 256 threads (8 warps), 46,080 B union SMEM.
// Grid: `[div_ceil(M, 64), 1, 1]`, Block: `[256, 1, 1]`. Requirements: `K % 128 == 0`.
extern "C" __global__ void __launch_bounds__(256, 1) qwen4_router_w4a4_topk_512_k10(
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
    union RouterTopk512Smem {
        struct {
            unsigned char sA[2][2][64 * 32];   //  8,192 B
            unsigned char sB[2][2][256 * 32];  // 32,768 B
            unsigned char sSA[2][64 * 8];      //  1,024 B
            unsigned char sSB[2][256 * 8];     //  4,096 B
        } gemm;                                // 46,080 B
        uint4 logits_v8[32][65];               // 33,280 B (65 uint4 = +4 bank skew, 0 conflicts)
    };
    __shared__ __align__(16) RouterTopk512Smem smem;

    const unsigned int cta_m = blockIdx.x * 64u;
    if (cta_m >= M) return;

    const unsigned int k_half = K >> 1;
    const unsigned int k_grp = K >> 4;
    const unsigned int n_steps = K >> 7;
    if (n_steps == 0u) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1030 || __CUDA_ARCH__ == 1000)
    constexpr unsigned int kXqPinRows = 16384u;
#else
    constexpr unsigned int kXqPinRows = 8704u;
#endif
    uint64_t pol_ef;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int gid = lane >> 2;
    const unsigned int tig = lane & 3u;
    const unsigned int wn = (wid & 3u) * 64u;

    auto issue_stage = [&](unsigned int nh, unsigned int ks, unsigned int sl) {
        const unsigned int cta_n = nh * 256u;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const unsigned int row = static_cast<unsigned int>(rh) * 128u + (tid >> 1);
            const unsigned int ch = tid & 1u;
            const unsigned int gn = cta_n + row;
            const unsigned char* src =
                b_packed + static_cast<unsigned long long>(gn) * k_half + ks * 64u + ch * 16u;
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
            if (nh == 1u && gr >= kXqPinRows) {
                rtr_cp16_ef(&smem.gemm.sA[sl][0][swz], src, ok, pol_ef);
                rtr_cp16_ef(&smem.gemm.sA[sl][1][swz], src + 32u, ok, pol_ef);
            } else {
                rtr_cp16(&smem.gemm.sA[sl][0][swz], src, ok);
                rtr_cp16(&smem.gemm.sA[sl][1][swz], src + 32u, ok);
            }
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
            const unsigned int gn = cta_n + tid;
            const unsigned char* src =
                b_scales + static_cast<unsigned long long>(gn) * k_grp + ks * 8u;
            rtr_cp8(&smem.gemm.sSB[sl][tid * 8u], src, true);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const float scale = mul_rn(a_scale2[0], b_scale2);
    unsigned int nh0_u[2][8][2];
    float acc[2][8][4];

    #pragma unroll 1
    for (unsigned int nh = 0u; nh < 2u; ++nh) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[r][j][0] = 0.0f;
                acc[r][j][1] = 0.0f;
                acc[r][j][2] = 0.0f;
                acc[r][j][3] = 0.0f;
            }
        }

        issue_stage(nh, 0u, 0u);

        #pragma unroll 1
        for (unsigned int ks = 0u; ks < n_steps; ++ks) {
            const unsigned int sl = ks & 1u;
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
            if (ks + 1u < n_steps) {
                issue_stage(nh, ks + 1u, sl ^ 1u);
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
                ba_ldsm_x4(afr0, &smem.gemm.sA[sl][kh][rtr_swz32(wm_cur + (l_cur & 15u), l_cur >> 4)]);
                ba_ldsm_x4(afr1, &smem.gemm.sA[sl][kh][rtr_swz32(wm_cur + 16u + (l_cur & 15u), l_cur >> 4)]);
                const unsigned int sfa0 =
                    *reinterpret_cast<const unsigned int*>(&smem.gemm.sSA[sl][sa_row0 * 8u + kh * 4u]) & 0x7f7f7f7fu;
                const unsigned int sfa1 =
                    *reinterpret_cast<const unsigned int*>(&smem.gemm.sSA[sl][(sa_row0 + 16u) * 8u + kh * 4u]) & 0x7f7f7f7fu;

#pragma unroll
                for (unsigned int np = 0u; np < 4u; ++np) {
                    const unsigned int n_off = wn_cur + np * 16u;
                    unsigned int br[4];
                    ba_ldsm_x4(br, &smem.gemm.sB[sl][kh][rtr_swz32(n_off + b_lane_row, b_lane_ch)]);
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

        if (nh == 0u) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __nv_bfloat162 v0 =
                        __floats2bfloat162_rn(mul_rn(acc[r][j][0], scale), mul_rn(acc[r][j][1], scale));
                    const __nv_bfloat162 v1 =
                        __floats2bfloat162_rn(mul_rn(acc[r][j][2], scale), mul_rn(acc[r][j][3], scale));
                    nh0_u[r][j][0] = *reinterpret_cast<const unsigned int*>(&v0);
                    nh0_u[r][j][1] = *reinterpret_cast<const unsigned int*>(&v1);
                }
            }
            __syncthreads();
        }
    }

    // Stage [64, 512] BF16 router logits in two 32-row halves into conflict-free SMEM
    // (`logits_v8[32][65]`) and run exact bit-for-bit `moe_topk_softmax_batched_w32`.
    const unsigned int rank_hi = (lane >> 2) << 6;
    const unsigned int rank_lane = rank_hi | (((lane & 1u) << 2) | (lane & 2u));
    constexpr unsigned int kRankImm[16] = {
        0u, 32u, 16u, 48u, 8u, 40u, 24u, 56u,
        1u, 33u, 17u, 49u, 9u, 41u, 25u, 57u
    };
    const unsigned int m_half_count = (cta_m + 32u < M) ? 2u : 1u;

    __syncthreads();
    #pragma unroll 1
    for (unsigned int half_m = 0u; half_m < m_half_count; ++half_m) {
        if ((wid >> 2) == half_m) {
            unsigned int* const s_logits_u32 = reinterpret_cast<unsigned int*>(smem.logits_v8);
            constexpr unsigned int kRowStrideU32 = 65u * 4u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned int lr0 = static_cast<unsigned int>(r) * 16u + gid;
                const unsigned int lr1 = lr0 + 8u;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned int c_u32_0 = (wn >> 1) + static_cast<unsigned int>(j) * 4u + tig;
                    const unsigned int c_u32_1 = 128u + c_u32_0;
                    s_logits_u32[lr0 * kRowStrideU32 + c_u32_0] = nh0_u[r][j][0];
                    s_logits_u32[lr1 * kRowStrideU32 + c_u32_0] = nh0_u[r][j][1];
                    const __nv_bfloat162 v0 =
                        __floats2bfloat162_rn(mul_rn(acc[r][j][0], scale), mul_rn(acc[r][j][1], scale));
                    const __nv_bfloat162 v1 =
                        __floats2bfloat162_rn(mul_rn(acc[r][j][2], scale), mul_rn(acc[r][j][3], scale));
                    s_logits_u32[lr0 * kRowStrideU32 + c_u32_1] = *reinterpret_cast<const unsigned int*>(&v0);
                    s_logits_u32[lr1 * kRowStrideU32 + c_u32_1] = *reinterpret_cast<const unsigned int*>(&v1);
                }
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (unsigned int rg = 0u; rg < 4u; ++rg) {
            const unsigned int local_row = rg * 8u + wid;
            const unsigned int token = cta_m + half_m * 32u + local_row;
            if (token >= M) break;

            float x[16];
            {
                const uint4 w0 = smem.logits_v8[local_row][lane];
                const uint4 w1 = smem.logits_v8[local_row][32u + lane];
                const unsigned int u[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    x[2 * i] = __uint_as_float(u[i] << 16);
                    x[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
                }
            }

            float global_max = -1e30f;
            float top_val = -1e30f;
            unsigned int top_idx = 0u;
#pragma unroll
            for (unsigned int t = 0u; t < 10u; ++t) {
                float bv = -1e30f;
                unsigned int br = 0xffffffffu;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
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
                    const unsigned int w = br >> 6;
                    const unsigned int l = rtr_topk_bitrev5((br >> 1) & 31u);
                    const unsigned int j = br & 1u;
                    idx = (j << 8) | (w << 5) | l;
                    owner = (w << 2) | (l >> 3);
                    ksel = (j << 3) | (l & 7u);
                }
                if (lane == owner) {
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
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
                float local_sum = 0.0f;
                local_sum += __expf(x[c] - global_max);
                local_sum += __expf(x[8 + c] - global_max);
                ls[c] = local_sum;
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
            const float top_exp = (lane < 10u) ? __expf(top_val - global_max) : 0.0f;
#pragma unroll
            for (unsigned int t = 0u; t < 10u; ++t) {
                total += __shfl_sync(0xffffffffu, top_exp, t);
            }
            const float softmax_weight = (lane < 10u) ? (top_exp / total) : 0.0f;
            float topk_sum = 0.0f;
#pragma unroll
            for (unsigned int t = 0u; t < 10u; ++t) {
                topk_sum += __shfl_sync(0xffffffffu, softmax_weight, t);
            }
            if (lane < 10u) {
                unsigned int* my_indices = expert_indices + static_cast<unsigned long long>(token) * 10ull;
                float* my_weights = expert_weights + static_cast<unsigned long long>(token) * 10ull;
                my_indices[lane] = top_idx;
                my_weights[lane] = softmax_weight / topk_sum;
            }
        }
        if (half_m + 1u < m_half_count) {
            __syncthreads();
        }
    }
}

// Generic BF16-weight projection directly from cuBLASLt-ready NVFP4 activations
// (`a_packed` + `a_scale_128x4` + `act_scale2`) -> BF16 `out[M, N]`.
// Used for QSA `iq_proj` (N=512) and `ik_proj` (N=128) so all 12 Attention layers
// can skip writing BF16 `mixed` (81.9 MiB/layer) from `hc_combine_mxfp8_nvfp4`.
//
// Grid: `[div_ceil(N, 64), div_ceil(M, 64), 1]` (N-innermost for L2 sharing of `a_packed`!),
// Block: `[128, 1, 1]` (4 warps x 16 rows). Single `__syncthreads()` per K=32 step.
// Requirements: `N % 64 == 0`, `K % 32 == 0`.
extern "C" __global__ void __launch_bounds__(128, 4) qwen4_bf16_proj_from_nvfp4(
    const unsigned char* __restrict__ a_packed,
    const unsigned char* __restrict__ a_scale_128x4,
    const float* __restrict__ act_scale2,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    __shared__ __align__(16) __nv_bfloat16 sB[2][64 * 32];
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int gid = lane >> 2;
    const unsigned int tid4 = lane & 3u;
    const unsigned int n0 = blockIdx.x * 64u;
    const unsigned int row0 = blockIdx.y * 64u + warp * 16u;
    if (blockIdx.y * 64u >= M || n0 >= N) return;

    const unsigned int ra = row0 + gid;
    const unsigned int rb = ra + 8u;
    const bool ok_a = ra < M;
    const bool ok_b = rb < M;

    const unsigned int half_k = K >> 1;
    const unsigned int k_tiles = (K >> 4) >> 2;
    const unsigned int n_steps = K >> 5;
    if (n_steps == 0u) return;

    uint64_t pol_el;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_el));

    auto issue_b = [&](unsigned int step, unsigned int stage) {
        const unsigned int k0 = step << 5;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned int idx = tid + static_cast<unsigned int>(i) * 128u;
            const unsigned int n_row = idx >> 2;
            const unsigned int c8 = idx & 3u;
            ba_cp16_el(
                &sB[stage][swz_ba_b(n_row, c8)],
                weight + static_cast<unsigned long long>(n0 + n_row) * K + k0 + (c8 << 3),
                pol_el);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[8][4];
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        acc[nb][0] = 0.0f;
        acc[nb][1] = 0.0f;
        acc[nb][2] = 0.0f;
        acc[nb][3] = 0.0f;
    }

    issue_b(0u, 0u);

    const unsigned int b_row_off = ((lane >> 4) & 1u) * 8u + (lane & 7u);
    const unsigned int b_c8_off = (lane >> 3) & 1u;
    const unsigned int quad_base = lane & ~3u;
    const unsigned int byte_shift = tid4 << 3;
    const unsigned char* const a_row_a = ok_a ? (a_packed + static_cast<unsigned long long>(ra) * half_k) : nullptr;
    const unsigned char* const a_row_b = ok_b ? (a_packed + static_cast<unsigned long long>(rb) * half_k) : nullptr;

    for (unsigned int step = 0u; step < n_steps; ++step) {
        const unsigned int stage = step & 1u;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (step + 1u < n_steps) {
            issue_b(step + 1u, stage ^ 1u);
        }

        const unsigned int k0 = step << 5;
        const unsigned int g0 = step << 1;
        const unsigned int wa = ok_a
            ? *reinterpret_cast<const unsigned int*>(a_row_a + (k0 >> 1) + (tid4 << 2))
            : 0u;
        const unsigned int wb = ok_b
            ? *reinterpret_cast<const unsigned int*>(a_row_b + (k0 >> 1) + (tid4 << 2))
            : 0u;
        const unsigned int sa0_u = ok_a ? a_scale_128x4[scale_offset_128x4(ra, g0, k_tiles)] : 0u;
        const unsigned int sa1_u = ok_a ? a_scale_128x4[scale_offset_128x4(ra, g0 + 1u, k_tiles)] : 0u;
        const unsigned int sb0_u = ok_b ? a_scale_128x4[scale_offset_128x4(rb, g0, k_tiles)] : 0u;
        const unsigned int sb1_u = ok_b ? a_scale_128x4[scale_offset_128x4(rb, g0 + 1u, k_tiles)] : 0u;
        const float sf_a0 = decode_e4m3_finite(static_cast<unsigned char>(sa0_u));
        const float sf_a1 = decode_e4m3_finite(static_cast<unsigned char>(sa1_u));
        const float sf_b0 = decode_e4m3_finite(static_cast<unsigned char>(sb0_u));
        const float sf_b1 = decode_e4m3_finite(static_cast<unsigned char>(sb1_u));

        const unsigned int a_seg0 = __shfl_sync(0xffffffffu, wa, quad_base | 0u);
        const unsigned int a_seg1 = __shfl_sync(0xffffffffu, wa, quad_base | 1u);
        const unsigned int a_seg2 = __shfl_sync(0xffffffffu, wa, quad_base | 2u);
        const unsigned int a_seg3 = __shfl_sync(0xffffffffu, wa, quad_base | 3u);
        const unsigned int b_seg0 = __shfl_sync(0xffffffffu, wb, quad_base | 0u);
        const unsigned int b_seg1 = __shfl_sync(0xffffffffu, wb, quad_base | 1u);
        const unsigned int b_seg2 = __shfl_sync(0xffffffffu, wb, quad_base | 2u);
        const unsigned int b_seg3 = __shfl_sync(0xffffffffu, wb, quad_base | 3u);

        {
            const unsigned int a0 = decode_e2m1_pair_bf16((a_seg0 >> byte_shift) & 0xffu, sf_a0);
            const unsigned int a1 = decode_e2m1_pair_bf16((b_seg0 >> byte_shift) & 0xffu, sf_b0);
            const unsigned int a2 = decode_e2m1_pair_bf16((a_seg1 >> byte_shift) & 0xffu, sf_a0);
            const unsigned int a3 = decode_e2m1_pair_bf16((b_seg1 >> byte_shift) & 0xffu, sf_b0);
#pragma unroll
            for (unsigned int np = 0u; np < 4u; ++np) {
                unsigned int br[4];
                ba_ldsm_x4(br, &sB[stage][swz_ba_b(np * 16u + b_row_off, b_c8_off)]);
                ba_mma_bf16(acc[np * 2u + 0u], a0, a1, a2, a3, br[0], br[1]);
                ba_mma_bf16(acc[np * 2u + 1u], a0, a1, a2, a3, br[2], br[3]);
            }
        }
        {
            const unsigned int a0 = decode_e2m1_pair_bf16((a_seg2 >> byte_shift) & 0xffu, sf_a1);
            const unsigned int a1 = decode_e2m1_pair_bf16((b_seg2 >> byte_shift) & 0xffu, sf_b1);
            const unsigned int a2 = decode_e2m1_pair_bf16((a_seg3 >> byte_shift) & 0xffu, sf_a1);
            const unsigned int a3 = decode_e2m1_pair_bf16((b_seg3 >> byte_shift) & 0xffu, sf_b1);
#pragma unroll
            for (unsigned int np = 0u; np < 4u; ++np) {
                unsigned int br[4];
                ba_ldsm_x4(br, &sB[stage][swz_ba_b(np * 16u + b_row_off, 2u + b_c8_off)]);
                ba_mma_bf16(acc[np * 2u + 0u], a0, a1, a2, a3, br[0], br[1]);
                ba_mma_bf16(acc[np * 2u + 1u], a0, a1, a2, a3, br[2], br[3]);
            }
        }
    }

    const float s2 = act_scale2[0];
#pragma unroll
    for (unsigned int nb = 0u; nb < 8u; ++nb) {
        const unsigned int col = n0 + nb * 8u + tid4 * 2u;
        if (ok_a) {
            const __nv_bfloat162 va =
                __floats2bfloat162_rn(mul_rn(acc[nb][0], s2), mul_rn(acc[nb][1], s2));
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<unsigned long long>(ra) * N + col) = va;
        }
        if (ok_b) {
            const __nv_bfloat162 vb =
                __floats2bfloat162_rn(mul_rn(acc[nb][2], s2), mul_rn(acc[nb][3], s2));
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<unsigned long long>(rb) * N + col) = vb;
        }
    }
}
