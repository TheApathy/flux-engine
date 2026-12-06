// SPDX-License-Identifier: AGPL-3.0-only
//
// GB10 (SM121a) optimized zero-sync, CUDA-graph-safe NVFP4 activation quantizers,
// 128x4 weight-scale swizzler, fused BA gate projection, and W4A4 router GEMMs
// for Qwen4-35B-A3B.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

__device__ __forceinline__ uint4 ld16_nc_ef(const void* ptr, uint64_t pol_ef) {
    uint4 raw;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
        : "l"(ptr), "l"(pol_ef));
    return raw;
}

__device__ __forceinline__ void st4_wb(void* dst, unsigned int v) {
    asm volatile("st.global.wb.u32 [%0], %1;\n" :: "l"(dst), "r"(v) : "memory");
}

__device__ __forceinline__ void st8_wb(void* dst, uint2 v) {
    asm volatile("st.global.wb.v2.u32 [%0], {%1, %2};\n" :: "l"(dst), "r"(v.x), "r"(v.y) : "memory");
}

// Blackwell hardware E2M1x2 rounding conversion: packs 8 FP32 values into one
// 32-bit word (low nibble = even index, high nibble = odd index, matching
// cuBLASLt `CUDA_R_4F_E2M1` row-major K-packed layout).
__device__ __forceinline__ unsigned int cvt_f32x8_to_e2m1x8_vals(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7,
    float scale
) {
    unsigned int result;
    const float v0 = mul_rn(f0, scale);
    const float v1 = mul_rn(f1, scale);
    const float v2 = mul_rn(f2, scale);
    const float v3 = mul_rn(f3, scale);
    const float v4 = mul_rn(f4, scale);
    const float v5 = mul_rn(f5, scale);
    const float v6 = mul_rn(f6, scale);
    const float v7 = mul_rn(f7, scale);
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

__device__ __forceinline__ float decode_e4m3_finite(unsigned char b) {
    if ((b & 0x7fu) == 0x7fu) return 0.0f;
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

// Branchless 4-byte E4M3 NaN sanitizer (`0x7f`/`0xff` -> `0x00`) + hardware
// `cvt.rn.f16x2.e4m3x2` decode into two `__half2` pairs.
__device__ __forceinline__ void decode_e4m3x4_to_half2_pair(
    unsigned int w,
    __half2& h_lo,
    __half2& h_hi
) {
    const unsigned int u = w & 0x7f7f7f7fu;
    const unsigned int nan_msb = (u + 0x01010101u) & 0x80808080u;
    const unsigned int nan_mask = nan_msb | (nan_msb - (nan_msb >> 7));
    const unsigned int wc = w & ~nan_mask;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned int r_lo, r_hi;
    asm("{\n\t"
        ".reg .b16 s0, s1;\n\t"
        "mov.b32 {s0, s1}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, s0;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, s1;\n\t"
        "}"
        : "=r"(r_lo), "=r"(r_hi)
        : "r"(wc));
    h_lo = *reinterpret_cast<const __half2*>(&r_lo);
    h_hi = *reinterpret_cast<const __half2*>(&r_hi);
#else
    const float f0 = decode_e4m3_finite(static_cast<unsigned char>(wc & 0xffu));
    const float f1 = decode_e4m3_finite(static_cast<unsigned char>((wc >> 8) & 0xffu));
    const float f2 = decode_e4m3_finite(static_cast<unsigned char>((wc >> 16) & 0xffu));
    const float f3 = decode_e4m3_finite(static_cast<unsigned char>((wc >> 24) & 0xffu));
    h_lo = __floats2half2_rn(f0, f1);
    h_hi = __floats2half2_rn(f2, f3);
#endif
}

__device__ __forceinline__ __nv_bfloat162 u32_as_bf162(unsigned int u) {
    __nv_bfloat162 v;
    __builtin_memcpy(&v, &u, sizeof(v));
    return v;
}

__device__ __forceinline__ __nv_bfloat162 uint4_bf162_absmax(uint4 raw) {
    const __nv_bfloat162 p0 = u32_as_bf162(raw.x);
    const __nv_bfloat162 p1 = u32_as_bf162(raw.y);
    const __nv_bfloat162 p2 = u32_as_bf162(raw.z);
    const __nv_bfloat162 p3 = u32_as_bf162(raw.w);
    return __hmax2(__hmax2(__habs2(p0), __habs2(p1)),
                   __hmax2(__habs2(p2), __habs2(p3)));
}

__device__ __forceinline__ float bf16x8_absmax(uint4 raw) {
    const float2 fm = __bfloat1622float2(uint4_bf162_absmax(raw));
    return fmaxf(fm.x, fm.y);
}

}  // namespace

// Self-contained BF16 global absmax reduction with 4x ILP streaming 128-bit loads,
// 32-bit fast-path indexing (34 regs -> 6 CTAs/SM = single-wave 256-CTA residency on GB10),
// 2-wide BF16 SIMD absmax (`HMNMX2`), single-barrier 8-warp reduction, and monotonic
// L2 pre-checked `atomicMax`.
extern "C" __global__ void __launch_bounds__(256, 6) qwen4_nvfp4_act_amax_bf16(
    const __nv_bfloat16* __restrict__ x,
    unsigned long long count,
    unsigned int* __restrict__ amax_bits
) {
    __shared__ float sm[8];
    const uint4* v = reinterpret_cast<const uint4*>(x);
    const unsigned long long vecs64 = count >> 3;
    uint64_t pol_ef;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

    __nv_bfloat162 bmax = __float2bfloat162_rn(0.0f);
    if ((vecs64 >> 32) == 0ull) {
        const unsigned int vecs = static_cast<unsigned int>(vecs64);
        const unsigned int stride = gridDim.x * blockDim.x;
        const unsigned int stride3 = stride * 3u;
        unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        while (i + stride3 < vecs) {
            const uint4 w0 = ld16_nc_ef(v + i, pol_ef);
            const uint4 w1 = ld16_nc_ef(v + i + stride, pol_ef);
            const uint4 w2 = ld16_nc_ef(v + i + (stride << 1), pol_ef);
            const uint4 w3 = ld16_nc_ef(v + i + stride3, pol_ef);
            const __nv_bfloat162 m01 = __hmax2(uint4_bf162_absmax(w0), uint4_bf162_absmax(w1));
            const __nv_bfloat162 m23 = __hmax2(uint4_bf162_absmax(w2), uint4_bf162_absmax(w3));
            bmax = __hmax2(bmax, __hmax2(m01, m23));
            i += stride << 2;
        }
        while (i < vecs) {
            const uint4 w0 = ld16_nc_ef(v + i, pol_ef);
            bmax = __hmax2(bmax, uint4_bf162_absmax(w0));
            i += stride;
        }
    } else {
        const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
        for (unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < vecs64;
             i += stride) {
            const uint4 w0 = ld16_nc_ef(v + i, pol_ef);
            bmax = __hmax2(bmax, uint4_bf162_absmax(w0));
        }
    }

    const float2 fm = __bfloat1622float2(bmax);
    float m = fmaxf(fm.x, fm.y);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    }
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5;
    if (lane == 0u) {
        sm[warp] = m;
    }
    __syncthreads();
    if (threadIdx.x < 8u) {
        float w = sm[threadIdx.x];
        w = fmaxf(w, __shfl_xor_sync(0xffu, w, 4));
        w = fmaxf(w, __shfl_xor_sync(0xffu, w, 2));
        w = fmaxf(w, __shfl_xor_sync(0xffu, w, 1));
        if (threadIdx.x == 0u) {
            const unsigned int bits = __float_as_uint(w);
            if (bits > 0u && bits > *reinterpret_cast<const volatile unsigned int*>(amax_bits)) {
                atomicMax(amax_bits, bits);
            }
        }
    }
}

// Coalesced Warp-Paired Blackwell BF16 -> NVFP4 E2M1 + 128x4 UE4M3 block-scale quantizer.
//
// Adjacent lanes `(lane, lane ^ 1)` process the two 8-element (`uint4` = 16B) halves of each
// 16-element NVFP4 group so all 32 lanes issue contiguous 512B coalesced `uint4` loads and
// contiguous 128B coalesced `st.global.wb.u32` E2M1 stores (zero L1 RFO, full L2 write-combining),
// exchange `local_max` via a single `__shfl_xor_sync(..., 1)` (zero SMEM, zero barriers), and
// pack 4 adjacent UE4M3 group scales into aligned 32-bit `128x4` stores.
//
// Grid: `[div_ceil(padded_groups, 128), min(padded_rows, 32768), 1]`, Block: `[128, 1, 1]`.
extern "C" __global__ void __launch_bounds__(128, 12) qwen4_nvfp4_quant_bf16_128x4_from_amax(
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
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int groups = cols >> 4;
    const unsigned int k_tiles = (groups + 3u) >> 2;
    const unsigned int padded_groups = k_tiles << 2;
    const unsigned int cta_group_base = blockIdx.x << 7;
    if (cta_group_base >= padded_groups) return;

    const float amax = __uint_as_float(__ldg(amax_bits));
    const bool positive = isfinite(amax) && (amax > 1e-30f);
    const float scale2 = positive ? mul_rn(amax, 1.0f / 2688.0f) : 1.0f;
    const float inv_scale2_over_6 = positive ? mul_rn(448.0f, rcp_nr1_pos(amax)) : 0.0f;

    if (blockIdx.x == 0u && blockIdx.y == 0u && tid == 0u) {
        if (act_scale2_out != nullptr) {
            act_scale2_out[0] = scale2;
        }
        if (alpha_out != nullptr) {
            alpha_out[0] = mul_rn(scale2, weight_scale_2);
        }
    }

    const unsigned int padded_rows = ((rows + 127u) >> 7) << 7;
    const unsigned long long half_cols = static_cast<unsigned long long>(cols >> 1);
    const unsigned int warp_group_base = cta_group_base + (warp << 5);
    const unsigned int g0 = warp_group_base + (lane >> 1);
    const unsigned int g1 = g0 + 16u;
    const unsigned int half_elem_off = (lane & 1u) << 3;

    uint64_t pol_ef;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

    for (unsigned int row = blockIdx.y; row < padded_rows; row += gridDim.y) {
        if (row >= rows) {
            if (tid < 32u) {
                const unsigned int g_zero = cta_group_base + (tid << 2);
                if (g_zero < padded_groups) {
                    *reinterpret_cast<unsigned int*>(
                        scale_out + scale_offset_128x4(row, g_zero, k_tiles)) = 0u;
                }
            }
            continue;
        }

        const __nv_bfloat16* row_in = input + static_cast<unsigned long long>(row) * cols;
        unsigned char* row_pk = packed_out + static_cast<unsigned long long>(row) * half_cols;

        uint4 raw0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 raw1 = make_uint4(0u, 0u, 0u, 0u);
        if (g0 < groups) {
            raw0 = ld16_nc_ef(row_in + (static_cast<unsigned long long>(g0) << 4) + half_elem_off, pol_ef);
        }
        if (g1 < groups) {
            raw1 = ld16_nc_ef(row_in + (static_cast<unsigned long long>(g1) << 4) + half_elem_off, pol_ef);
        }

        if (warp_group_base < padded_groups) {
            const float lmax0 = (g0 < groups) ? bf16x8_absmax(raw0) : 0.0f;
            const float gmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 1));
            const float fp8_f0 =
                (gmax0 > 0.0f) ? fminf(mul_rn(gmax0, inv_scale2_over_6), 448.0f) : 0.0f;
            const __nv_fp8_e4m3 enc0 = __nv_fp8_e4m3(fp8_f0);
            if (g0 < groups) {
                const float eff0 = mul_rn(static_cast<float>(enc0), scale2);
                const float inv0 = (eff0 > 0.0f) ? rcp_approx_ftz(eff0) : 0.0f;
                const float2 f0 = __bfloat1622float2(u32_as_bf162(raw0.x));
                const float2 f1 = __bfloat1622float2(u32_as_bf162(raw0.y));
                const float2 f2 = __bfloat1622float2(u32_as_bf162(raw0.z));
                const float2 f3 = __bfloat1622float2(u32_as_bf162(raw0.w));
                const unsigned int pk4 = cvt_f32x8_to_e2m1x8_vals(
                    f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y, inv0);
                st4_wb(row_pk + (static_cast<unsigned long long>(g0) << 3) + ((lane & 1u) << 2), pk4);
            }
            const unsigned int s0 = (g0 < groups) ? static_cast<unsigned int>(enc0.__x) : 0u;
            const unsigned int s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
            const unsigned int s2 = __shfl_xor_sync(0xffffffffu, s0, 4);
            const unsigned int s3 = __shfl_xor_sync(0xffffffffu, s1, 4);
            if ((lane & 7u) == 0u && g0 < padded_groups) {
                const unsigned int sf4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                *reinterpret_cast<unsigned int*>(
                    scale_out + scale_offset_128x4(row, g0, k_tiles)) = sf4;
            }
        }

        if (warp_group_base + 16u < padded_groups) {
            const float lmax1 = (g1 < groups) ? bf16x8_absmax(raw1) : 0.0f;
            const float gmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 1));
            const float fp8_f1 =
                (gmax1 > 0.0f) ? fminf(mul_rn(gmax1, inv_scale2_over_6), 448.0f) : 0.0f;
            const __nv_fp8_e4m3 enc1 = __nv_fp8_e4m3(fp8_f1);
            if (g1 < groups) {
                const float eff1 = mul_rn(static_cast<float>(enc1), scale2);
                const float inv1 = (eff1 > 0.0f) ? rcp_approx_ftz(eff1) : 0.0f;
                const float2 f0 = __bfloat1622float2(u32_as_bf162(raw1.x));
                const float2 f1 = __bfloat1622float2(u32_as_bf162(raw1.y));
                const float2 f2 = __bfloat1622float2(u32_as_bf162(raw1.z));
                const float2 f3 = __bfloat1622float2(u32_as_bf162(raw1.w));
                const unsigned int pk4 = cvt_f32x8_to_e2m1x8_vals(
                    f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y, inv1);
                st4_wb(row_pk + (static_cast<unsigned long long>(g1) << 3) + ((lane & 1u) << 2), pk4);
            }
            const unsigned int s0 = (g1 < groups) ? static_cast<unsigned int>(enc1.__x) : 0u;
            const unsigned int s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
            const unsigned int s2 = __shfl_xor_sync(0xffffffffu, s0, 4);
            const unsigned int s3 = __shfl_xor_sync(0xffffffffu, s1, 4);
            if ((lane & 7u) == 0u && g1 < padded_groups) {
                const unsigned int sf4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                *reinterpret_cast<unsigned int*>(
                    scale_out + scale_offset_128x4(row, g1, k_tiles)) = sf4;
            }
        }
    }
}

// Single-pass FP8 E4M3 -> NVFP4 E2M1 + 128x4 UE4M3 block-scale requantizer.
// Uses branchless 4-byte-SIMD NaN sanitization + hardware `cvt.rn.f16x2.e4m3x2`,
// `HMNMX2` half2 absmax reduction, `st.global.wb.v2.u32` 64-bit E2M1 stores (bypassing L1 RFO),
// and L2-write-combined 4-lane 32-bit `128x4` scale writes.
//
// Grid: `[div_ceil(padded_groups, 128), min(padded_rows, 32768), 1]`, Block: `[128, 1, 1]`.
extern "C" __global__ void __launch_bounds__(128, 12) qwen4_nvfp4_quant_e4m3_128x4(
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
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int group = (blockIdx.x << 7) + tid;
    const unsigned int groups = cols >> 4;
    const unsigned int k_tiles = (groups + 3u) >> 2;
    const unsigned int padded_groups = k_tiles << 2;
    if ((blockIdx.x << 7) >= padded_groups) return;

    if (blockIdx.x == 0u && blockIdx.y == 0u && tid == 0u) {
        const float a_scale = __ldg(a_scale_ptr);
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
        if (row >= rows) {
            if (tid < 32u) {
                const unsigned int g_zero = (blockIdx.x << 7) + (tid << 2);
                if (g_zero < padded_groups) {
                    *reinterpret_cast<unsigned int*>(
                        scale_out + scale_offset_128x4(row, g_zero, k_tiles)) = 0u;
                }
            }
            continue;
        }

        unsigned int s_byte = 0u;
        if (group < groups) {
            const unsigned char* group_ptr =
                a8 + static_cast<unsigned long long>(row) * cols + (static_cast<unsigned long long>(group) << 4);
            const uint4 raw = ld16_nc_ef(group_ptr, pol_ef);

            __half2 h0, h1, h2, h3, h4, h5, h6, h7;
            decode_e4m3x4_to_half2_pair(raw.x, h0, h1);
            decode_e4m3x4_to_half2_pair(raw.y, h2, h3);
            decode_e4m3x4_to_half2_pair(raw.z, h4, h5);
            decode_e4m3x4_to_half2_pair(raw.w, h6, h7);

            const __half2 m01 = __hmax2(__habs2(h0), __habs2(h1));
            const __half2 m23 = __hmax2(__habs2(h2), __habs2(h3));
            const __half2 m45 = __hmax2(__habs2(h4), __habs2(h5));
            const __half2 m67 = __hmax2(__habs2(h6), __habs2(h7));
            const __half2 mh = __hmax2(__hmax2(m01, m23), __hmax2(m45, m67));
            const float2 mf = __half22float2(mh);
            const float group_max = fmaxf(mf.x, mf.y);

            const __nv_fp8_e4m3 encoded_scale = __nv_fp8_e4m3(fminf(group_max, 448.0f));
            s_byte = static_cast<unsigned int>(encoded_scale.__x);
            const float decoded = static_cast<float>(encoded_scale);
            const float inv_eff = (decoded > 0.0f) ? mul_rn(6.0f, rcp_approx_ftz(decoded)) : 0.0f;

            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            const float2 f4 = __half22float2(h4);
            const float2 f5 = __half22float2(h5);
            const float2 f6 = __half22float2(h6);
            const float2 f7 = __half22float2(h7);

            uint2 packed;
            packed.x = cvt_f32x8_to_e2m1x8_vals(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y, inv_eff);
            packed.y = cvt_f32x8_to_e2m1x8_vals(f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y, inv_eff);
            st8_wb(
                packed_out + static_cast<unsigned long long>(row) * half_cols
                + (static_cast<unsigned long long>(group) << 3),
                packed);
        }

        const unsigned int s1 = __shfl_xor_sync(0xffffffffu, s_byte, 1);
        const unsigned int s2 = __shfl_xor_sync(0xffffffffu, s_byte, 2);
        const unsigned int s3 = __shfl_xor_sync(0xffffffffu, s1, 2);
        if ((lane & 3u) == 0u && group < padded_groups) {
            const unsigned int sf4 = s_byte | (s1 << 8) | (s2 << 16) | (s3 << 24);
            *reinterpret_cast<unsigned int*>(
                scale_out + scale_offset_128x4(row, group, k_tiles)) = sf4;
        }
    }
}

// One-time weight preparation: swizzles flat `[N, K/16]` UE4M3 scales into
// cuBLASLt `128x4` layout (zeroing all padded rows/groups), and when
// `qg_heads != 0` also row-permutes `[Q_h, G_h]` -> `[Q_all | G_all]` into
// `packed_out` so `q_proj` writes deinterleaved outputs directly.
extern "C" __global__ void __launch_bounds__(128, 8) qwen4_nvfp4_swizzle_weight_scales_128x4(
    const unsigned char* __restrict__ packed_in,
    const unsigned char* __restrict__ scale_in,
    unsigned char* __restrict__ packed_out,
    unsigned char* __restrict__ scale_out,
    unsigned int N,
    unsigned int K,
    unsigned int qg_heads,
    unsigned int qg_head_dim
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int group = (blockIdx.x << 7) + tid;
    const unsigned int groups = K >> 4;
    const unsigned int k_tiles = (groups + 3u) >> 2;
    const unsigned int padded_groups = k_tiles << 2;
    if ((blockIdx.x << 7) >= padded_groups) return;

    const unsigned int padded_n = ((N + 127u) >> 7) << 7;
    const unsigned long long half_k = static_cast<unsigned long long>(K >> 1);
    const unsigned int group_dim = qg_head_dim << 1;

    for (unsigned int row = blockIdx.y; row < padded_n; row += gridDim.y) {
        if (row >= N) {
            if (tid < 32u) {
                const unsigned int g_zero = (blockIdx.x << 7) + (tid << 2);
                if (g_zero < padded_groups) {
                    *reinterpret_cast<unsigned int*>(
                        scale_out + scale_offset_128x4(row, g_zero, k_tiles)) = 0u;
                }
            }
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

        const unsigned int sb = (group < groups)
            ? static_cast<unsigned int>(__ldg(scale_in + static_cast<unsigned long long>(row) * groups + group))
            : 0u;
        const unsigned int s1 = __shfl_xor_sync(0xffffffffu, sb, 1);
        const unsigned int s2 = __shfl_xor_sync(0xffffffffu, sb, 2);
        const unsigned int s3 = __shfl_xor_sync(0xffffffffu, s1, 2);
        if ((lane & 3u) == 0u && group < padded_groups) {
            const unsigned int sf4 = sb | (s1 << 8) | (s2 << 16) | (s3 << 24);
            *reinterpret_cast<unsigned int*>(
                scale_out + scale_offset_128x4(dst_row, group, k_tiles)) = sf4;
        }

        if (qg_heads != 0u && group < groups && packed_in != nullptr && packed_out != nullptr) {
            const uint2 p8 = __ldg(reinterpret_cast<const uint2*>(
                packed_in + static_cast<unsigned long long>(row) * half_k
                + (static_cast<unsigned long long>(group) << 3)));
            *reinterpret_cast<uint2*>(
                packed_out + static_cast<unsigned long long>(dst_row) * half_k
                + (static_cast<unsigned long long>(group) << 3)) = p8;
        }
    }
}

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
        alphas_out[i] = mul_rn(__ldg(act_scale2), ws2);
    }
}

extern "C" __global__ void __launch_bounds__(32) qwen4_nvfp4_mul_scale2_dev(
    const float* __restrict__ act_scale2,
    const float* __restrict__ weight_scale2,
    float* __restrict__ alpha_out
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        alpha_out[0] = mul_rn(__ldg(act_scale2), __ldg(weight_scale2));
    }
}

namespace {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __constant__ float kBaE2m1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
#endif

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
    const float a = __expf(fminf(__ldg(A_log + out_vh), 20.0f));
    const float dt = __logf(1.0f + __expf(fminf(x + __ldg(dt_bias + out_vh), 20.0f)));
    return __expf(-a * dt);
}

__device__ __forceinline__ float ba_transform_gate_or_beta_n64(
    unsigned int col,
    unsigned int vpg,
    float x,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    unsigned int& out_vh,
    bool& is_gate
) {
    const unsigned int group_dim = 2u * vpg;
    const unsigned int group = col / group_dim;
    const unsigned int within = col - group * group_dim;
    if (within < vpg) {
        is_gate = false;
        out_vh = group * vpg + within;
        return 1.0f / (1.0f + __expf(-x));
    }
    is_gate = true;
    out_vh = group * vpg + (within - vpg);
    const float a = __expf(fminf(__ldg(A_log + out_vh), 20.0f));
    const float dt = __logf(1.0f + __expf(fminf(x + __ldg(dt_bias + out_vh), 20.0f)));
    return __expf(-a * dt);
}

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
            ? __ldg(reinterpret_cast<const unsigned int*>(a_scale_128x4 + scale_offset_128x4(ra, g0, k_tiles)))
            : 0u;
        const unsigned int sc_b_pack = ok_b
            ? __ldg(reinterpret_cast<const unsigned int*>(a_scale_128x4 + scale_offset_128x4(rb, g0, k_tiles)))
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

    const float s2 = __ldg(act_scale2);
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

extern "C" __global__ void __launch_bounds__(128, 4) qwen4_ba_gates_from_nvfp4_n64(
    const unsigned char* __restrict__ a_packed,
    const unsigned char* __restrict__ a_scale_128x4,
    const float* __restrict__ act_scale2,
    const __nv_bfloat16* __restrict__ ba_weight,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gates_out,
    unsigned int M,
    unsigned int K,
    unsigned int vheads_per_group,
    unsigned int planar,
    unsigned int out_stride
) {
    __shared__ __align__(16) __nv_bfloat16 sB[2][64 * 64];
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
        for (int i = 0; i < 4; ++i) {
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

    float acc[8][4];
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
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
            ? __ldg(reinterpret_cast<const unsigned int*>(a_scale_128x4 + scale_offset_128x4(ra, g0, k_tiles)))
            : 0u;
        const unsigned int sc_b_pack = ok_b
            ? __ldg(reinterpret_cast<const unsigned int*>(a_scale_128x4 + scale_offset_128x4(rb, g0, k_tiles)))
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
                    for (unsigned int np = 0u; np < 4u; ++np) {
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
                    for (unsigned int np = 0u; np < 4u; ++np) {
                        unsigned int br[4];
                        ba_ldsm_x4(br, &sB[stage][swz_ba_b64(np * 16u + b_row_off, sub * 4u + 2u + b_c8_off)]);
                        ba_mma_bf16(acc[np * 2u + 0u], a0, a1, a2, a3, br[0], br[1]);
                        ba_mma_bf16(acc[np * 2u + 1u], a0, a1, a2, a3, br[2], br[3]);
                    }
                }
            }
        }
    }

    const float s2 = __ldg(act_scale2);
    constexpr unsigned int kNv = 32u;
    const unsigned int vpg = (vheads_per_group > 0u && vheads_per_group <= kNv) ? vheads_per_group : 2u;
    const unsigned long long planar_beta_off = static_cast<unsigned long long>(M) * kNv;
    const bool pair_aligned = ((vpg & 1u) == 0u) && ((out_stride & 1u) == 0u);

#pragma unroll
    for (unsigned int nb = 0u; nb < 8u; ++nb) {
        const unsigned int c0 = nb * 8u + tid4 * 2u;
        const unsigned int c1 = c0 + 1u;
        if (ok_a) {
            unsigned int vh0, vh1;
            bool g0_flag, g1_flag;
            const float v0 = ba_transform_gate_or_beta_n64(c0, vpg, mul_rn(acc[nb][0], s2), A_log, dt_bias, vh0, g0_flag);
            const float v1 = ba_transform_gate_or_beta_n64(c1, vpg, mul_rn(acc[nb][1], s2), A_log, dt_bias, vh1, g1_flag);
            if (planar) {
                float* dst0 = gates_out + (g0_flag ? 0ull : planar_beta_off) + static_cast<unsigned long long>(ra) * kNv + vh0;
                if (pair_aligned) {
                    *reinterpret_cast<float2*>(dst0) = make_float2(v0, v1);
                } else {
                    dst0[0] = v0;
                    gates_out[(g1_flag ? 0ull : planar_beta_off) + static_cast<unsigned long long>(ra) * kNv + vh1] = v1;
                }
            } else {
                float* dst0 = gates_out + static_cast<unsigned long long>(ra) * out_stride + (g0_flag ? vh0 : (kNv + vh0));
                if (pair_aligned) {
                    *reinterpret_cast<float2*>(dst0) = make_float2(v0, v1);
                } else {
                    dst0[0] = v0;
                    gates_out[static_cast<unsigned long long>(ra) * out_stride + (g1_flag ? vh1 : (kNv + vh1))] = v1;
                }
            }
        }
        if (ok_b) {
            unsigned int vh0, vh1;
            bool g0_flag, g1_flag;
            const float v0 = ba_transform_gate_or_beta_n64(c0, vpg, mul_rn(acc[nb][2], s2), A_log, dt_bias, vh0, g0_flag);
            const float v1 = ba_transform_gate_or_beta_n64(c1, vpg, mul_rn(acc[nb][3], s2), A_log, dt_bias, vh1, g1_flag);
            if (planar) {
                float* dst0 = gates_out + (g0_flag ? 0ull : planar_beta_off) + static_cast<unsigned long long>(rb) * kNv + vh0;
                if (pair_aligned) {
                    *reinterpret_cast<float2*>(dst0) = make_float2(v0, v1);
                } else {
                    dst0[0] = v0;
                    gates_out[(g1_flag ? 0ull : planar_beta_off) + static_cast<unsigned long long>(rb) * kNv + vh1] = v1;
                }
            } else {
                float* dst0 = gates_out + static_cast<unsigned long long>(rb) * out_stride + (g0_flag ? vh0 : (kNv + vh0));
                if (pair_aligned) {
                    *reinterpret_cast<float2*>(dst0) = make_float2(v0, v1);
                } else {
                    dst0[0] = v0;
                    gates_out[static_cast<unsigned long long>(rb) * out_stride + (g1_flag ? vh1 : (kNv + vh1))] = v1;
                }
            }
        }
    }
}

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

    const unsigned int cta_n = blockIdx.x * 128u;
    const unsigned int cta_m = blockIdx.y * 64u;
    if (cta_m >= M || cta_n >= N) return;

    const unsigned int k_half = K >> 1;
    const unsigned int k_grp = K >> 4;
    const unsigned int n_steps = K >> 7;
    if (n_steps == 0u) return;

    auto issue_stage = [&](unsigned int ks, unsigned int sl) {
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

    const float scale = mul_rn(__ldg(a_scale2), b_scale2);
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
    const float scale = mul_rn(__ldg(a_scale2), b_scale2);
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
            unsigned char sA[2][2][64 * 32];
            unsigned char sB[2][2][256 * 32];
            unsigned char sSA[2][64 * 8];
            unsigned char sSB[2][256 * 8];
        } gemm;
        uint4 logits_v8[32][65];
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

    const float scale = mul_rn(__ldg(a_scale2), b_scale2);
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
            ? __ldg(reinterpret_cast<const unsigned int*>(a_row_a + (k0 >> 1) + (tid4 << 2)))
            : 0u;
        const unsigned int wb = ok_b
            ? __ldg(reinterpret_cast<const unsigned int*>(a_row_b + (k0 >> 1) + (tid4 << 2)))
            : 0u;
        const unsigned int sa0_u = ok_a ? __ldg(a_scale_128x4 + scale_offset_128x4(ra, g0, k_tiles)) : 0u;
        const unsigned int sa1_u = ok_a ? __ldg(a_scale_128x4 + scale_offset_128x4(ra, g0 + 1u, k_tiles)) : 0u;
        const unsigned int sb0_u = ok_b ? __ldg(a_scale_128x4 + scale_offset_128x4(rb, g0, k_tiles)) : 0u;
        const unsigned int sb1_u = ok_b ? __ldg(a_scale_128x4 + scale_offset_128x4(rb, g0 + 1u, k_tiles)) : 0u;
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

    const float s2 = __ldg(act_scale2);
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
