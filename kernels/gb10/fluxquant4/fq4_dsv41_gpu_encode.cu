// SPDX-License-Identifier: AGPL-3.0-only
//
// Flux Engine — GPU-Accelerated Zero-Pruning Matrix-Gauge `FluxQuant-4` Encoder (`sm_121a` GB10).
//
// Compresses all 384 routed `[2304 x 5120]` / `[5120 x 2304]` experts of a DeepSeek-V4.1-Flash
// MoE layer in ~10-15s on a single NVIDIA GB10 GPU:
//   1. GPU random-projection neuron sketching (`[384, 2304, 128]`) + batched `cuBLAS` similarity
//      matrices for exact cross-expert Hungarian (`Git Re-Basin`) neuron alignment (`0` runtime FLOPs).
//   2. GPU `MXFP4` (`E2M1` + `UE8M0/32`) dequantization + neuron permutation + 2D Block-128
//      Walsh-Hadamard gauge (`Q_in`, `Q_out`) + `C`-cluster `NVFP4` centroid synthesis.
//   3. Batched GPU `LoftQ` rank-16 pre-SVD deflation + exact Entropy-Constrained Conway-Sloane
//      `E8 cap E2M1^8` (`65,536` codewords) rate-distortion search + post-lattice rank-16 `FP8` `EoRA`.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>

namespace fq4_enc {

constexpr uint32_t HASH_CAP = 131072u;
constexpr uint32_t HASH_EMPTY = 0xFFFFFFFFu;
constexpr float INV_SQRT_128 = 0.08838834764831844656f;

__constant__ float kE2m1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__constant__ uint8_t kCos0N2[14] = {0, 2, 4, 4, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12};
__constant__ uint8_t kCos0Mags[14][8] = {
    {0, 0, 0, 0, 0, 0, 0, 0},
    {1, 1, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 0, 0, 0, 0},
    {2, 0, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 0, 0},
    {2, 1, 1, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 1, 1},
    {2, 1, 1, 1, 1, 0, 0, 0},
    {2, 2, 0, 0, 0, 0, 0, 0},
    {2, 1, 1, 1, 1, 1, 1, 0},
    {2, 2, 1, 1, 0, 0, 0, 0},
    {3, 1, 0, 0, 0, 0, 0, 0},
    {3, 1, 1, 1, 0, 0, 0, 0},
    {2, 2, 2, 0, 0, 0, 0, 0}
};
__constant__ uint8_t kCos1N2[6] = {2, 4, 6, 8, 10, 12};
__constant__ uint8_t kCos1R[6]  = {0, 1, 2, 3, 4, 5};
__constant__ float kOrbitBits[21] = {
    1.0f, 8.6f, 12.1f, 11.2f, 14.8f, 14.6f, 16.8f, 16.8f, 16.2f, 17.8f, 17.6f,
    17.2f, 18.2f, 18.0f, 8.8f, 12.4f, 15.0f, 17.0f, 17.8f, 18.4f, 18.4f
};

__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t b) {
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t man = b & 0x7u;
    if (exp == 0u) {
        return static_cast<float>(man) * (1.0f / 512.0f);
    }
    if (exp == 15u && man == 7u) {
        return 448.0f;
    }
    return ldexpf(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_dev(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    // Binary search over monotone 0..126 (`7` comparisons, exact nearest UE4M3!)
    int lo = 0, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        float v0 = ue4m3_to_f32_dev(static_cast<uint8_t>(mid));
        float v1 = ue4m3_to_f32_dev(static_cast<uint8_t>(mid + 1));
        if (x > 0.5f * (v0 + v1)) lo = mid + 1;
        else hi = mid;
    }
    return static_cast<uint8_t>(lo);
}

__device__ __forceinline__ uint8_t f32_to_e2m1_nib(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else mag = 7u;
    return (mag == 0u) ? 0u : (sign | mag);
}

__device__ __forceinline__ uint32_t pack_e2m1x8_dev(const float v[8]) {
    uint32_t w = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w |= static_cast<uint32_t>(f32_to_e2m1_nib(v[i])) << (i * 4);
    }
    return w;
}

__device__ __forceinline__ void unpack_e2m1x8_dev(uint32_t w, float out[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = kE2m1Lut[(w >> (i * 4)) & 0xFu];
    }
}

__device__ __forceinline__ uint32_t hash_word32_dev(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x & (HASH_CAP - 1u);
}

__device__ __forceinline__ int32_t lookup_code_dev(
    uint32_t word,
    const uint32_t* __restrict__ hash_keys,
    const uint16_t* __restrict__ hash_codes
) {
    uint32_t slot = hash_word32_dev(word);
    for (int probe = 0; probe < 64; ++probe) {
        const uint32_t k = __ldg(hash_keys + slot);
        if (k == word) return static_cast<int32_t>(__ldg(hash_codes + slot));
        if (k == HASH_EMPTY) return -1;
        slot = (slot + 1u) & (HASH_CAP - 1u);
    }
    return -1;
}

__device__ __forceinline__ void warp_fwht128_f32x4(float (&v)[4], uint32_t lane) {
    {
        const float a0 = v[0] + v[1];
        const float a1 = v[0] - v[1];
        const float a2 = v[2] + v[3];
        const float a3 = v[2] - v[3];
        v[0] = a0 + a2;
        v[2] = a0 - a2;
        v[1] = a1 + a3;
        v[3] = a1 - a3;
    }
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        const uint32_t mask = 1u << step;
        const float s = ((lane & mask) != 0u) ? -1.0f : 1.0f;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v[0], mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v[1], mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v[2], mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v[3], mask);
        v[0] = __fmaf_rn(s, v[0], p0);
        v[1] = __fmaf_rn(s, v[1], p1);
        v[2] = __fmaf_rn(s, v[2], p2);
        v[3] = __fmaf_rn(s, v[3], p3);
    }
    v[0] *= INV_SQRT_128;
    v[1] *= INV_SQRT_128;
    v[2] *= INV_SQRT_128;
    v[3] *= INV_SQRT_128;
}

__device__ __forceinline__ float dequant_mxfp4_elem(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ s_ue8m0,
    uint32_t row,
    uint32_t col,
    uint32_t K
) {
    const uint8_t byte = __ldg(w_packed + static_cast<size_t>(row) * (K >> 1) + (col >> 1));
    const uint8_t nib = ((col & 1u) == 0u) ? (byte & 0xFu) : (byte >> 4);
    const uint8_t sb = __ldg(s_ue8m0 + static_cast<size_t>(row) * (K >> 5) + (col >> 5));
    return ldexpf(kE2m1Lut[nib], static_cast<int>(sb) - 127);
}

// 1. Sketch intermediate neurons `[E, I=2304, D=128]` across `[w1, w3, w2^T]` for Hungarian Re-Basin!
__global__ void kernel_sketch_neurons_mxfp4(
    const uint8_t* __restrict__ w1_p, const uint8_t* __restrict__ s1_p,
    const uint8_t* __restrict__ w3_p, const uint8_t* __restrict__ s3_p,
    const uint8_t* __restrict__ w2_p, const uint8_t* __restrict__ s2_p,
    float* __restrict__ neuron_sketch, // [B_E, I, 128]
    uint32_t I_dim, uint32_t H_dim, uint64_t seed
) {
    // Grid: (I_dim, B_E), Block: 128 threads (1 thread per sketch dim d = 0..127)
    const uint32_t neuron = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    const uint32_t d = threadIdx.x; // 0..127
    if (neuron >= I_dim || d >= 128u) return;

    const size_t w13_stride = static_cast<size_t>(I_dim) * (H_dim >> 1);
    const size_t s13_stride = static_cast<size_t>(I_dim) * (H_dim >> 5);
    const size_t w2_stride  = static_cast<size_t>(H_dim) * (I_dim >> 1);
    const size_t s2_stride  = static_cast<size_t>(H_dim) * (I_dim >> 5);

    const uint8_t* ew1 = w1_p + b_e * w13_stride;
    const uint8_t* es1 = s1_p + b_e * s13_stride;
    const uint8_t* ew3 = w3_p + b_e * w13_stride;
    const uint8_t* es3 = s3_p + b_e * s13_stride;
    const uint8_t* ew2 = w2_p + b_e * w2_stride;
    const uint8_t* es2 = s2_p + b_e * s2_stride;

    // Subsample 64 deterministic positions across H_dim=5120 (`step = 80`) -> 100x faster, high SNR!
    float acc = 0.0f;
    if (d < 44u) {
        for (uint32_t s = 0u; s < 64u; ++s) {
            const uint32_t col = (s * 79u + d * 113u) % H_dim;
            uint64_t h = (seed ^ (static_cast<uint64_t>(d) * 0x9E3779B97F4A7C15ULL + col)) * 0xBF58476D1CE4E5B9ULL;
            const float rsign = ((h >> 32) & 1u) ? -1.0f : 1.0f;
            acc += rsign * dequant_mxfp4_elem(ew1, es1, neuron, col, H_dim);
        }
    } else if (d < 88u) {
        for (uint32_t s = 0u; s < 64u; ++s) {
            const uint32_t col = (s * 83u + d * 127u) % H_dim;
            uint64_t h = (seed ^ (static_cast<uint64_t>(d) * 0x94D049BB133111EBULL + col)) * 0xBF58476D1CE4E5B9ULL;
            const float rsign = ((h >> 32) & 1u) ? -1.0f : 1.0f;
            acc += rsign * dequant_mxfp4_elem(ew3, es3, neuron, col, H_dim);
        }
    } else {
        for (uint32_t s = 0u; s < 64u; ++s) {
            const uint32_t row = (s * 89u + d * 131u) % H_dim;
            uint64_t h = (seed ^ (static_cast<uint64_t>(d) * 0xD6E8FEB86659FD93ULL + row)) * 0xBF58476D1CE4E5B9ULL;
            const float rsign = ((h >> 32) & 1u) ? -1.0f : 1.0f;
            acc += rsign * dequant_mxfp4_elem(ew2, es2, row, neuron, I_dim);
        }
    }
    neuron_sketch[(static_cast<size_t>(b_e) * I_dim + neuron) * 128u + d] = acc * 0.125f;
}

// 2A. Dequantize MXFP4 + apply P_e + apply Q_in (`H_128` along K) -> `tmp [B_E, N, K]`
__global__ void kernel_dequant_perm_qin(
    const uint8_t*  __restrict__ w_packed,
    const uint8_t*  __restrict__ s_ue8m0,
    const uint16_t* __restrict__ perms,          // [B_E, 2304]
    const uint32_t* __restrict__ q_in_signs_u32, // [K / 32]
    float*          __restrict__ out_mat,        // [B_E, N, K]
    uint32_t N, uint32_t K, int perm_mode        // 0=none, 1=row perm (w1/w3), 2=col perm (w2)
) {
    // Grid: (K / 128, N, B_E), Block: 32 threads (1 warp = 128 cols!)
    const uint32_t lane = threadIdx.x;
    const uint32_t k_blk = blockIdx.x * 128u;
    const uint32_t row = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    if (row >= N || k_blk >= K) return;

    const uint8_t* ew = w_packed + static_cast<size_t>(b_e) * N * (K >> 1);
    const uint8_t* es = s_ue8m0  + static_cast<size_t>(b_e) * N * (K >> 5);
    const uint16_t* ep = perms + static_cast<size_t>(b_e) * ((perm_mode == 1) ? N : K);

    const uint32_t src_row = (perm_mode == 1) ? static_cast<uint32_t>(ep[row]) : row;
    const uint32_t col = k_blk + lane * 4u;

    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c = col + j;
        const uint32_t src_col = (perm_mode == 2) ? static_cast<uint32_t>(ep[c]) : c;
        float x = dequant_mxfp4_elem(ew, es, src_row, src_col, K);
        if (q_in_signs_u32 != nullptr) {
            const uint32_t sw = q_in_signs_u32[c >> 5];
            if ((sw >> (c & 31u)) & 1u) x = -x;
        }
        v[j] = x;
    }
    warp_fwht128_f32x4(v, lane);

    float* dst = out_mat + (static_cast<size_t>(b_e) * N + row) * K + col;
    dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
}

// 2B. Apply Q_out (`H_128` along N) in-place on `mat [B_E, N, K]` and optionally atomicAdd into `cluster_sums [C, N, K]`!
__global__ void kernel_apply_qout_and_accum_clusters(
    float*          __restrict__ mat,            // [B_E, N, K]
    const uint32_t* __restrict__ q_out_signs_u32,// [N / 32]
    const uint16_t* __restrict__ cluster_ids,    // [B_E] (nullable)
    float*          __restrict__ cluster_sums,   // [C, N, K] (nullable)
    uint32_t N, uint32_t K
) {
    // Grid: (K, N / 128, B_E), Block: 32 threads (1 warp = 128 rows of 1 column!)
    const uint32_t lane = threadIdx.x;
    const uint32_t col = blockIdx.x;
    const uint32_t n_blk = blockIdx.y * 128u;
    const uint32_t b_e = blockIdx.z;
    if (col >= K || n_blk >= N) return;

    const uint32_t r0 = n_blk + lane * 4u;
    float* base = mat + static_cast<size_t>(b_e) * N * K + col;

    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t r = r0 + j;
        float x = base[static_cast<size_t>(r) * K];
        if (q_out_signs_u32 != nullptr) {
            const uint32_t sw = q_out_signs_u32[r >> 5];
            if ((sw >> (r & 31u)) & 1u) x = -x;
        }
        v[j] = x;
    }
    warp_fwht128_f32x4(v, lane);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t r = r0 + j;
        base[static_cast<size_t>(r) * K] = v[j];
    }
    if (cluster_sums != nullptr && cluster_ids != nullptr) {
        const uint32_t cid = cluster_ids[b_e];
        float* c_dst = cluster_sums + static_cast<size_t>(cid) * N * K + col;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            atomicAdd(&c_dst[static_cast<size_t>(r0 + j) * K], v[j]);
        }
    }
}

// 2C. Quantize cluster centroids `[C, N, K]` to NVFP4 (`E2M1 + UE4M3/16 + scale2`) and write exact `B_deq [C, N, K]`
__global__ void kernel_quantize_centroids_nvfp4(
    float*          __restrict__ cluster_sums, // [C, N, K] -> overwritten with B_deq!
    const uint32_t* __restrict__ cluster_counts,
    const float*    __restrict__ cluster_amax, // [C]
    uint8_t*        __restrict__ b_packed,     // [C, N, K/2]
    uint8_t*        __restrict__ b_scale,      // [C, N, K/16]
    float*          __restrict__ b_scale2,     // [C]
    uint32_t C, uint32_t N, uint32_t K
) {
    const uint32_t g16 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t cid = blockIdx.z;
    if (cid >= C || row >= N || g16 >= (K >> 4)) return;

    const float cnt = fmaxf(static_cast<float>(cluster_counts[cid]), 1.0f);
    const float s2 = fmaxf(cluster_amax[cid] / cnt / (448.0f * 6.0f), 1e-30f);
    if (row == 0u && g16 == 0u) b_scale2[cid] = s2;

    float* c_row = cluster_sums + (static_cast<size_t>(cid) * N + row) * K + g16 * 16u;
    float w[16];
    float local_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        w[j] = c_row[j] / cnt;
        local_max = fmaxf(local_max, fabsf(w[j]));
    }
    const uint8_t sb = f32_to_ue4m3_dev(local_max / (6.0f * s2));
    b_scale[(static_cast<size_t>(cid) * N + row) * (K >> 4) + g16] = sb;
    const float eff_s = s2 * ue4m3_to_f32_dev(sb);
    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

    uint8_t* p_dst = b_packed + (static_cast<size_t>(cid) * N + row) * (K >> 1) + g16 * 8u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t n0 = f32_to_e2m1_nib(w[2 * j] * inv_s);
        const uint8_t n1 = f32_to_e2m1_nib(w[2 * j + 1] * inv_s);
        p_dst[j] = n0 | (n1 << 4);
        c_row[2 * j]     = eff_s * kE2m1Lut[n0];
        c_row[2 * j + 1] = eff_s * kE2m1Lut[n1];
    }
}

__global__ void kernel_cluster_amax(
    const float* __restrict__ cluster_sums,
    float*       __restrict__ cluster_amax,
    uint32_t C, size_t elems_per_c
) {
    const uint32_t cid = blockIdx.y;
    if (cid >= C) return;
    const float* p = cluster_sums + static_cast<size_t>(cid) * elems_per_c;
    float mx = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elems_per_c; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        mx = fmaxf(mx, fabsf(p[i]));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    if ((threadIdx.x & 31u) == 0u) atomicMax(reinterpret_cast<int*>(cluster_amax + cid), __float_as_int(mx));
}

// 3A. Compute `<W_rot, B_c>` and `||B_c||^2` per expert in batch `[B_E]`
__global__ void kernel_dot_gain_accum(
    const float*    __restrict__ w_rot,
    const float*    __restrict__ b_deq,
    const uint16_t* __restrict__ cids,
    double*         __restrict__ dot_wb, // [B_E]
    double*         __restrict__ dot_bb, // [B_E]
    double*         __restrict__ norm_w2,// [B_E]
    uint32_t B_E, size_t NK
) {
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E) return;
    const float* w = w_rot + static_cast<size_t>(b_e) * NK;
    const float* b = b_deq + static_cast<size_t>(cids[b_e]) * NK;
    double swb = 0.0, sbb = 0.0, sww = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < NK; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const double wi = w[i], bi = b[i];
        swb += wi * bi;
        sbb += bi * bi;
        sww += wi * wi;
    }
    for (int o = 16; o > 0; o >>= 1) {
        swb += __shfl_xor_sync(0xFFFFFFFFu, swb, o);
        sbb += __shfl_xor_sync(0xFFFFFFFFu, sbb, o);
        sww += __shfl_xor_sync(0xFFFFFFFFu, sww, o);
    }
    if ((threadIdx.x & 31u) == 0u) {
        atomicAdd(dot_wb + b_e, swb);
        atomicAdd(dot_bb + b_e, sbb);
        atomicAdd(norm_w2 + b_e, sww);
    }
}

__global__ void kernel_form_residual(
    float*          __restrict__ w_rot,  // [B_E, NK] -> becomes R_full!
    const float*    __restrict__ b_deq,
    const uint16_t* __restrict__ cids,
    const double*   __restrict__ dot_wb,
    const double*   __restrict__ dot_bb,
    float*          __restrict__ gains,  // [B_E]
    float*          __restrict__ r_amax, // [B_E]
    double*         __restrict__ r_sq,   // [B_E]
    uint32_t B_E, size_t NK
) {
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E) return;
    const float g = (dot_bb[b_e] > 1e-30) ? static_cast<float>(dot_wb[b_e] / dot_bb[b_e]) : 0.0f;
    if (blockIdx.x == 0u && threadIdx.x == 0u) gains[b_e] = g;
    float* w = w_rot + static_cast<size_t>(b_e) * NK;
    const float* b = b_deq + static_cast<size_t>(cids[b_e]) * NK;
    float mx = 0.0f;
    double sq = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < NK; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float r = w[i] - g * b[i];
        w[i] = r;
        mx = fmaxf(mx, fabsf(r));
        sq += static_cast<double>(r) * static_cast<double>(r);
    }
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
    }
    if ((threadIdx.x & 31u) == 0u) {
        atomicMax(reinterpret_cast<int*>(r_amax + b_e), __float_as_int(mx));
        atomicAdd(r_sq + b_e, sq);
    }
}

// Orthonormalize small `[B_E, K, r]` or `[B_E, N, r]` column matrices via modified Gram-Schmidt (`1` CTA per expert!)
__global__ void kernel_mgs_columns(
    float* __restrict__ mat, // [B_E, rows, r] row-major
    uint32_t rows, uint32_t r
) {
    const uint32_t b_e = blockIdx.x;
    const uint32_t tid = threadIdx.x; // 256 threads
    __shared__ double s_red[8];
    float* M = mat + static_cast<size_t>(b_e) * rows * r;

    for (uint32_t col = 0; col < r; ++col) {
        for (uint32_t prev = 0; prev < col; ++prev) {
            double dot = 0.0;
            for (uint32_t i = tid; i < rows; i += blockDim.x) {
                dot += static_cast<double>(M[i * r + col]) * static_cast<double>(M[i * r + prev]);
            }
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = dot;
            __syncthreads();
            if (tid == 0u) {
                double s = 0.0;
                for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) s += s_red[w];
                s_red[0] = s;
            }
            __syncthreads();
            const float proj = static_cast<float>(s_red[0]);
            for (uint32_t i = tid; i < rows; i += blockDim.x) {
                M[i * r + col] -= proj * M[i * r + prev];
            }
            __syncthreads();
        }
        double n2 = 0.0;
        for (uint32_t i = tid; i < rows; i += blockDim.x) {
            const double v = M[i * r + col];
            n2 += v * v;
        }
        for (int o = 16; o > 0; o >>= 1) n2 += __shfl_xor_sync(0xFFFFFFFFu, n2, o);
        if ((tid & 31u) == 0u) s_red[tid >> 5] = n2;
        __syncthreads();
        if (tid == 0u) {
            double s = 0.0;
            for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) s += s_red[w];
            s_red[0] = (s > 1e-24) ? (1.0 / sqrt(s)) : 0.0;
        }
        __syncthreads();
        const float inv = static_cast<float>(s_red[0]);
        for (uint32_t i = tid; i < rows; i += blockDim.x) {
            M[i * r + col] *= inv;
        }
        __syncthreads();
    }
}

__global__ void kernel_init_rademacher(float* mat, size_t n, uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t z = (seed + i * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    mat[i] = ((z >> 32) & 1u) ? 0.01f : -0.01f;
}

// Quantize EoRA `L [B_E, N, r]` (row-major) and `R_t [B_E, K, r]` (transposed into `[B_E, r, K]`) to FP8 E4M3,
// and optionally subtract `L_q @ R_q` from `src_mat` (`deflate_to_dst`)!
__global__ void kernel_quant_eora_L(
    const float* __restrict__ L_f32,    // [B_E, N, r]
    uint8_t*     __restrict__ L_fp8,    // [B_E, N, r]
    float*       __restrict__ L_scales, // [B_E, N]
    float*       __restrict__ L_deq,    // [B_E, N, r]
    uint32_t B_E, uint32_t N, uint32_t r
) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E || row >= N) return;
    const float* src = L_f32 + (static_cast<size_t>(b_e) * N + row) * r;
    uint8_t* dst_q = L_fp8 + (static_cast<size_t>(b_e) * N + row) * r;
    float* dst_d   = L_deq + (static_cast<size_t>(b_e) * N + row) * r;
    float mx = 0.0f;
    for (uint32_t q = 0; q < r; ++q) mx = fmaxf(mx, fabsf(src[q]));
    const float sc = (mx > 0.0f) ? (mx / 448.0f) : 1.0f;
    L_scales[static_cast<size_t>(b_e) * N + row] = sc;
    const float inv = 1.0f / sc;
    for (uint32_t q = 0; q < r; ++q) {
        const __nv_fp8_e4m3 fq = __nv_fp8_e4m3(fminf(fmaxf(src[q] * inv, -448.0f), 448.0f));
        dst_q[q] = *reinterpret_cast<const uint8_t*>(&fq);
        dst_d[q] = static_cast<float>(fq) * sc;
    }
}

__global__ void kernel_quant_eora_R(
    const float* __restrict__ V_f32,    // [B_E, K, r] (`V` orthonormal columns!)
    uint8_t*     __restrict__ R_fp8,    // [B_E, r, K]
    float*       __restrict__ R_scales, // [B_E, r]
    float*       __restrict__ V_deq,    // [B_E, K, r]
    uint32_t B_E, uint32_t K, uint32_t r
) {
    // Grid: (r, B_E), Block: 256 threads
    const uint32_t q = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (b_e >= B_E || q >= r) return;

    const float* V = V_f32 + static_cast<size_t>(b_e) * K * r;
    float mx = 0.0f;
    for (uint32_t k = tid; k < K; k += blockDim.x) mx = fmaxf(mx, fabsf(V[k * r + q]));
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    __shared__ float s_mx[8];
    if ((tid & 31u) == 0u) s_mx[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_mx[w]);
        s_mx[0] = (m > 0.0f) ? (m / 448.0f) : 1.0f;
        R_scales[static_cast<size_t>(b_e) * r + q] = s_mx[0];
    }
    __syncthreads();
    const float sc = s_mx[0];
    const float inv = 1.0f / sc;
    uint8_t* dst_q = R_fp8 + (static_cast<size_t>(b_e) * r + q) * K;
    float* dst_d   = V_deq + static_cast<size_t>(b_e) * K * r;
    for (uint32_t k = tid; k < K; k += blockDim.x) {
        const __nv_fp8_e4m3 fq = __nv_fp8_e4m3(fminf(fmaxf(V[k * r + q] * inv, -448.0f), 448.0f));
        dst_q[k] = *reinterpret_cast<const uint8_t*>(&fq);
        dst_d[k * r + q] = static_cast<float>(fq) * sc;
    }
}

__global__ void kernel_stats_amax_sq(
    const float* __restrict__ mat,
    float*       __restrict__ amax_out,
    double*      __restrict__ sq_out,
    uint32_t B_E, size_t NK
) {
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E) return;
    const float* p = mat + static_cast<size_t>(b_e) * NK;
    float mx = 0.0f;
    double sq = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < NK; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float v = p[i];
        mx = fmaxf(mx, fabsf(v));
        sq += static_cast<double>(v) * static_cast<double>(v);
    }
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
    }
    if ((threadIdx.x & 31u) == 0u) {
        atomicMax(reinterpret_cast<int*>(amax_out + b_e), __float_as_int(mx));
        atomicAdd(sq_out + b_e, sq);
    }
}

// 3B. Per-row modal `UE4M3` byte (`1` warp per row!)
__global__ void kernel_compute_row_modes(
    const float* __restrict__ target_mat, // [B_E, N, K]
    const float* __restrict__ t_amax,     // [B_E]
    uint8_t*     __restrict__ row_modes,  // [B_E, N]
    float        lambda_rate,
    uint32_t B_E, uint32_t N, uint32_t K
) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E || row >= N) return;

    __shared__ uint32_t s_hist[256];
    for (uint32_t i = lane; i < 256u; i += 32u) s_hist[i] = 0u;
    __syncwarp();

    const float alpha_init = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const uint8_t ec_shift = (lambda_rate > 0.0f) ? 3u : 0u;
    const uint32_t n_g16 = K >> 4;
    const float* w_row = target_mat + (static_cast<size_t>(b_e) * N + row) * K;

    for (uint32_t g16 = lane; g16 < n_g16; g16 += 32u) {
        float g_max = 0.0f, g_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = w_row[g16 * 16u + j];
            g_max = fmaxf(g_max, fabsf(v));
            g_sq += v * v;
        }
        if (g_max > 0.0f) {
            const float est = fmaxf(sqrtf(g_sq) / 3.2f, g_max / 2.8f) / alpha_init;
            uint32_t b = static_cast<uint32_t>(f32_to_ue4m3_dev(est)) + ec_shift;
            if (b < 1u) b = 1u;
            if (b > 0x7Eu) b = 0x7Eu;
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncwarp();
    if (lane == 0u) {
        uint32_t best_c = 0u, best_b = 1u;
        for (uint32_t b = 1u; b < 256u; ++b) {
            if (s_hist[b] > best_c) { best_c = s_hist[b]; best_b = b; }
        }
        row_modes[static_cast<size_t>(b_e) * N + row] = static_cast<uint8_t>(best_b);
    }
}

__device__ __forceinline__ void encode_conway_sloane_ec_dev(
    const float x[8],
    float eff_s_sq,
    float lambda_bits,
    const uint32_t* __restrict__ hash_keys,
    const uint16_t* __restrict__ hash_codes,
    uint16_t zero_code,
    uint16_t& out_code,
    float out_u[8]
) {
    const float pen_scale = (lambda_bits > 0.0f && eff_s_sq > 1e-30f)
        ? (lambda_bits / (2.0f * eff_s_sq)) : 0.0f;

    uint8_t order[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        uint8_t key = order[i];
        float ka = fabsf(x[key]);
        int j = i;
        while (j > 0 && fabsf(x[order[j - 1]]) < ka) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = key;
    }

    float ax[8], sx[8];
    float sum_ax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ax[k] = fabsf(x[order[k]]);
        sum_ax += ax[k];
        sx[k] = (x[k] < 0.0f) ? -1.0f : 1.0f;
    }

    float best_score = -1e30f;
    uint32_t best_word = 0u;

    // 1. 14 Coset-0 (`D_8`) orbits
    for (int oid = 0; oid < 14; ++oid) {
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t m = kCos0Mags[oid][k];
            if (m > 0u) dot += static_cast<float>(m) * ax[k];
        }
        const float sc = dot - 0.5f * static_cast<float>(kCos0N2[oid]) - pen_scale * kOrbitBits[oid];
        if (sc > best_score) {
            best_score = sc;
            float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint8_t m = kCos0Mags[oid][k];
                if (m > 0u) {
                    const uint8_t idx = order[k];
                    v[idx] = sx[idx] * static_cast<float>(m);
                }
            }
            best_word = pack_e2m1x8_dev(v);
        }
    }

    // 2. 6 Coset-1 (`D_8 + 1/2`) orbits
    float prefix_extra = 0.0f;
    for (int ci = 0; ci < 6; ++ci) {
        const int r = static_cast<int>(kCos1R[ci]);
        if (r > 0) prefix_extra += ax[r - 1];
        float dot = 0.5f * sum_ax + prefix_extra;
        float v[8];
        int sum_twice = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t idx = order[k];
            const int dm = (k < r) ? 3 : 1;
            const int sdm = (sx[idx] < 0.0f) ? -dm : dm;
            sum_twice += sdm;
            v[idx] = static_cast<float>(sdm) * 0.5f;
        }
        if ((sum_twice & 3) != 0) {
            dot -= ax[7];
            v[order[7]] = -v[order[7]];
        }
        const float sc = dot - 0.5f * static_cast<float>(kCos1N2[ci]) - pen_scale * kOrbitBits[14 + ci];
        if (sc > best_score) {
            best_score = sc;
            best_word = pack_e2m1x8_dev(v);
        }
    }

    // 3. L17 `(2,2,1,1,1,1,0,0)` check
    const float ub17 = 2.0f * (ax[0] + ax[1]) + ax[2] + ax[3] + ax[4] + ax[5] - 6.0f - pen_scale * kOrbitBits[20];
    if (ub17 > best_score + 1e-6f) {
        float vg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        vg[order[0]] = sx[order[0]] * 2.0f;
        vg[order[1]] = sx[order[1]] * 2.0f;
        for (int k = 2; k < 6; ++k) vg[order[k]] = sx[order[k]];
        const uint32_t wg = pack_e2m1x8_dev(vg);
        if (lookup_code_dev(wg, hash_keys, hash_codes) >= 0) {
            best_word = wg;
        }
    }

    const int32_t c = lookup_code_dev(best_word, hash_keys, hash_codes);
    if (c >= 0) {
        out_code = static_cast<uint16_t>(c);
        unpack_e2m1x8_dev(best_word, out_u);
    } else {
        out_code = zero_code;
        #pragma unroll
        for (int j = 0; j < 8; ++j) out_u[j] = 0.0f;
    }
}

// 3C. GPU Entropy-Constrained Conway-Sloane `E8-NVFP4` Quantizer (`1` thread per 16-weight block!)
__global__ void kernel_ec_e8_quantize_batch(
    const float*    __restrict__ target_mat,    // [B_E, N, K]
    const float*    __restrict__ t_amax,        // [B_E]
    const double*   __restrict__ r_full_sq,     // [B_E]
    const double*   __restrict__ target_sq,     // [B_E]
    const uint8_t*  __restrict__ row_modes,     // [B_E, N]
    const uint32_t* __restrict__ hash_keys,     // [131072]
    const uint16_t* __restrict__ hash_codes,    // [131072]
    const uint8_t*  __restrict__ orbit_of_code, // [65536]
    uint16_t*       __restrict__ out_codes,     // [B_E, N, K/8]
    uint8_t*        __restrict__ out_scales,    // [B_E, N, K/16]
    float*          __restrict__ w_tilde,       // [B_E, N, K]
    float base_lambda_rate, uint8_t radius, uint16_t zero_code,
    uint32_t B_E, uint32_t N, uint32_t K
) {
    const uint32_t g16 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    const uint32_t n_g16 = K >> 4;
    if (b_e >= B_E || row >= N || g16 >= n_g16) return;

    const size_t NK = static_cast<size_t>(N) * K;
    const float alpha_init = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const double tsq = target_sq[b_e];
    const float var_boost = (tsq > 1e-30)
        ? fminf(fmaxf(static_cast<float>(r_full_sq[b_e] / tsq), 1.0f), 3.0f) : 1.0f;
    const float sigma2 = static_cast<float>(tsq / static_cast<double>(NK));
    const float lam = fmaxf(base_lambda_rate, 0.0f) * var_boost * sigma2;

    const uint8_t mode_b = row_modes[static_cast<size_t>(b_e) * N + row];
    const float* src = target_mat + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;

    float t0[8], t1[8];
    float g_max = 0.0f, g_sq = 0.0f;
    float zero_dist = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        t0[j] = src[j];
        t1[j] = src[8 + j];
        g_max = fmaxf(g_max, fmaxf(fabsf(t0[j]), fabsf(t1[j])));
        g_sq += t0[j] * t0[j] + t1[j] * t1[j];
        zero_dist += t0[j] * t0[j] + t1[j] * t1[j];
    }

    if (g_max == 0.0f) {
        out_scales[(static_cast<size_t>(b_e) * N + row) * n_g16 + g16] = mode_b;
        out_codes[(static_cast<size_t>(b_e) * N + row) * (K >> 3) + g16 * 2u] = zero_code;
        out_codes[(static_cast<size_t>(b_e) * N + row) * (K >> 3) + g16 * 2u + 1u] = zero_code;
        float* wt = w_tilde + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) wt[j] = 0.0f;
        return;
    }

    const float est_sc = fmaxf(sqrtf(g_sq) / 3.2f, g_max / 2.8f) / alpha_init;
    int b_center = static_cast<int>(f32_to_ue4m3_dev(est_sc));
    if (b_center < 1) b_center = 1;
    const int b_lo = (b_center - radius > 1) ? (b_center - radius) : 1;
    const int b_hi = (b_center + radius < 0x7E) ? (b_center + radius) : 0x7E;

    uint8_t cands[24];
    int n_cands = 0;
    if (mode_b > 0u) cands[n_cands++] = mode_b;
    for (int b = b_lo; b <= b_hi; ++b) {
        uint8_t ub = static_cast<uint8_t>(b);
        bool dup = false;
        for (int i = 0; i < n_cands; ++i) if (cands[i] == ub) dup = true;
        if (!dup && n_cands < 18) cands[n_cands++] = ub;
    }
    if (lam > 0.0f) {
        const int ups[6] = {3, 5, 7, 10, 13, 16};
        for (int u = 0; u < 6; ++u) {
            uint8_t ub = static_cast<uint8_t>((b_center + ups[u] < 0x7E) ? (b_center + ups[u]) : 0x7E);
            bool dup = false;
            for (int i = 0; i < n_cands; ++i) if (cands[i] == ub) dup = true;
            if (!dup && n_cands < 24) cands[n_cands++] = ub;
        }
    }

    float best_loss = (lam > 0.0f) ? (zero_dist + lam * (1.0f + 2.0f * kOrbitBits[0])) : 1e30f;
    uint8_t best_b = mode_b;
    uint16_t best_c0 = zero_code, best_c1 = zero_code;
    float best_u0[8] = {0,0,0,0,0,0,0,0}, best_u1[8] = {0,0,0,0,0,0,0,0};

    for (int ci = 0; ci < n_cands; ++ci) {
        const uint8_t b = cands[ci];
        const float sb = ue4m3_to_f32_dev(b);
        const float eff_s = alpha_init * sb;
        if (!(eff_s > 0.0f)) continue;
        const float inv_s = 1.0f / eff_s;
        const float eff_s_sq = eff_s * eff_s;

        float x0[8], x1[8], u0[8], u1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x0[j] = t0[j] * inv_s;
            x1[j] = t1[j] * inv_s;
        }
        uint16_t c0, c1;
        encode_conway_sloane_ec_dev(x0, eff_s_sq, lam, hash_keys, hash_codes, zero_code, c0, u0);
        encode_conway_sloane_ec_dev(x1, eff_s_sq, lam, hash_keys, hash_codes, zero_code, c1, u1);

        float dist = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float q0 = t0[j] - eff_s * u0[j];
            const float q1 = t1[j] - eff_s * u1[j];
            dist += q0 * q0 + q1 * q1;
        }
        // True Huffman scale cost: `mode_b` (`delta == 0`) costs 1.0 bit; non-modal UE4M3 delta costs ~7.0 bits!
        const float s_cost = (b == mode_b) ? 1.0f : 7.0f;
        const uint8_t o0 = __ldg(orbit_of_code + c0);
        const uint8_t o1 = __ldg(orbit_of_code + c1);
        const float loss = dist + lam * (s_cost + kOrbitBits[o0] + kOrbitBits[o1]);
        if (loss < best_loss) {
            best_loss = loss;
            best_b = (c0 == zero_code && c1 == zero_code) ? mode_b : b;
            best_c0 = c0;
            best_c1 = c1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { best_u0[j] = u0[j]; best_u1[j] = u1[j]; }
        }
    }

    const float sb = ue4m3_to_f32_dev(best_b);
    out_scales[(static_cast<size_t>(b_e) * N + row) * n_g16 + g16] = best_b;
    out_codes[(static_cast<size_t>(b_e) * N + row) * (K >> 3) + g16 * 2u] = best_c0;
    out_codes[(static_cast<size_t>(b_e) * N + row) * (K >> 3) + g16 * 2u + 1u] = best_c1;
    float* wt = w_tilde + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        wt[j]     = sb * best_u0[j];
        wt[8 + j] = sb * best_u1[j];
    }
}

__global__ void kernel_rayleigh_accum(
    const float* __restrict__ target_mat, // R_full OR deflated target? Note: Rayleigh scale against R_full or T!
    const float* __restrict__ w_tilde,
    double*      __restrict__ dot_tw,
    double*      __restrict__ dot_ww,
    uint32_t B_E, size_t NK
) {
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E) return;
    const float* t = target_mat + static_cast<size_t>(b_e) * NK;
    const float* w = w_tilde    + static_cast<size_t>(b_e) * NK;
    double stw = 0.0, sww = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < NK; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const double ti = t[i], wi = w[i];
        stw += ti * wi;
        sww += wi * wi;
    }
    for (int o = 16; o > 0; o >>= 1) {
        stw += __shfl_xor_sync(0xFFFFFFFFu, stw, o);
        sww += __shfl_xor_sync(0xFFFFFFFFu, sww, o);
    }
    if ((threadIdx.x & 31u) == 0u) {
        atomicAdd(dot_tw + b_e, stw);
        atomicAdd(dot_ww + b_e, sww);
    }
}

__global__ void kernel_post_lattice_error(
    const float*  __restrict__ r_full,
    const float*  __restrict__ w_tilde,
    const double* __restrict__ dot_tw,
    const double* __restrict__ dot_ww,
    const float*  __restrict__ t_amax,
    float*        __restrict__ post_err,     // [B_E, NK]
    float*        __restrict__ tensor_scale, // [B_E]
    uint32_t B_E, size_t NK
) {
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E) return;
    const float alpha_init = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const float alpha = (dot_ww[b_e] > 1e-30)
        ? static_cast<float>(dot_tw[b_e] / dot_ww[b_e]) : alpha_init;
    if (blockIdx.x == 0u && threadIdx.x == 0u) tensor_scale[b_e] = alpha;
    const float* rf = r_full  + static_cast<size_t>(b_e) * NK;
    const float* wt = w_tilde + static_cast<size_t>(b_e) * NK;
    float* pe       = post_err + static_cast<size_t>(b_e) * NK;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < NK; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        pe[i] = rf[i] - alpha * wt[i];
    }
}

__global__ void kernel_final_err_sq(
    const float* __restrict__ post_err, // currently holds `E_e - L_deq @ V_deq^T`!
    double*      __restrict__ err_sq,
    uint32_t B_E, size_t NK
) {
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E) return;
    const float* pe = post_err + static_cast<size_t>(b_e) * NK;
    double sq = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < NK; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const double v = pe[i];
        sq += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
    if ((threadIdx.x & 31u) == 0u) atomicAdd(err_sq + b_e, sq);
}

// Closed-form post-lattice `L* = (E_post @ V_deq) @ (V_deq^T V_deq + eps I)^{-1}` (`1` CTA per expert!)
__global__ void kernel_solve_post_l_gram(
    const float* __restrict__ gram, // [B_E, r, r]
    float*       __restrict__ L_mat,// [B_E, N, r] row-major (`in`: E_post @ V_deq, `out`: L*)
    uint32_t N, uint32_t r
) {
    const uint32_t b_e = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ double s_inv[32][32];
    __shared__ double s_aug[32][32];

    if (tid == 0u) {
        const float* G = gram + static_cast<size_t>(b_e) * r * r;
        double tr = 0.0;
        for (uint32_t i = 0; i < r; ++i) tr += static_cast<double>(G[i * r + i]);
        const double eps = fmax(tr * 1e-6 / fmax(static_cast<double>(r), 1.0), 1e-12);
        for (uint32_t i = 0; i < r; ++i) {
            for (uint32_t j = 0; j < r; ++j) {
                s_aug[i][j] = static_cast<double>(G[i * r + j]) + ((i == j) ? eps : 0.0);
                s_inv[i][j] = (i == j) ? 1.0 : 0.0;
            }
        }
        // Gauss-Jordan on small `r x r` (`r <= 32`) SPD Gram matrix
        for (uint32_t k = 0; k < r; ++k) {
            const double piv = (fabs(s_aug[k][k]) > 1e-18) ? (1.0 / s_aug[k][k]) : 0.0;
            for (uint32_t j = 0; j < r; ++j) {
                s_aug[k][j] *= piv;
                s_inv[k][j] *= piv;
            }
            for (uint32_t i = 0; i < r; ++i) {
                if (i == k) continue;
                const double f = s_aug[i][k];
                for (uint32_t j = 0; j < r; ++j) {
                    s_aug[i][j] -= f * s_aug[k][j];
                    s_inv[i][j] -= f * s_inv[k][j];
                }
            }
        }
    }
    __syncthreads();

    float* L = L_mat + static_cast<size_t>(b_e) * N * r;
    for (uint32_t row = tid; row < N; row += blockDim.x) {
        double tmp[32];
        for (uint32_t q = 0; q < r; ++q) tmp[q] = static_cast<double>(L[row * r + q]);
        for (uint32_t q = 0; q < r; ++q) {
            double acc = 0.0;
            for (uint32_t k = 0; k < r; ++k) acc += tmp[k] * s_inv[k][q];
            L[row * r + q] = static_cast<float>(acc);
        }
    }
}

static int refine_post_lattice_eora_L(
    cublasHandle_t cublas,
    float* d_post_err,      // [B_E, N, K] (`in`: E_post, `out`: E_post - L_deq @ V_deq^T)
    const float* d_V_deq,   // [B_E, K, r] row-major (= col-major [r, K])
    float* d_L,             // [B_E, N, r]
    float* d_L_deq,         // [B_E, N, r]
    float* d_gram,          // [B_E, r, r]
    uint8_t* d_L_fp8,       // [B_E, N, r]
    float*   d_L_scales,    // [B_E, N]
    uint32_t B_E, uint32_t N, uint32_t K, uint32_t r
) {
    const float alpha1 = 1.0f, beta0 = 0.0f, alpha_neg1 = -1.0f, beta1 = 1.0f;
    // 1. Gram `G [r, r] = V_deq^T [r, K] @ V_deq [K, r]` (col-major: V_deq is [r, K], so G = V_cm @ V_cm^T!)
    if (cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            r, r, K, &alpha1,
            d_V_deq, r, static_cast<long long>(K) * r,
            d_V_deq, r, static_cast<long long>(K) * r,
            &beta0,
            d_gram, r, static_cast<long long>(r) * r, B_E) != CUBLAS_STATUS_SUCCESS) return -11;

    // 2. `L_raw [N, r] = E_post [N, K] @ V_deq [K, r]` (col-major: L_cm [r, N] = V_cm [r, K] @ E_cm [K, N])
    if (cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, N, K, &alpha1,
            d_V_deq, r, static_cast<long long>(K) * r,
            d_post_err, K, static_cast<long long>(N) * K,
            &beta0,
            d_L, r, static_cast<long long>(N) * r, B_E) != CUBLAS_STATUS_SUCCESS) return -12;

    // 3. `L* = L_raw @ G^{-1}` + quantize `L_fp8` + deflate `d_post_err -= L_deq @ V_deq^T`
    kernel_solve_post_l_gram<<<B_E, 256>>>(d_gram, d_L, N, r);
    kernel_quant_eora_L<<<dim3((N + 127) / 128, B_E), 128>>>(d_L, d_L_fp8, d_L_scales, d_L_deq, B_E, N, r);

    if (cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            K, N, r, &alpha_neg1,
            d_V_deq, r, static_cast<long long>(K) * r,
            d_L_deq, r, static_cast<long long>(N) * r,
            &beta1,
            d_post_err, K, static_cast<long long>(N) * K, B_E) != CUBLAS_STATUS_SUCCESS) return -13;
    return 0;
}


// Helper: 3-iteration batched subspace SVD `M [B_E, N, K]` -> quantized `(L_fp8, L_sc, R_fp8, R_sc)`
// and subtracts `L_deq @ R_deq` from `deflate_target [B_E, N, K]`!
static int run_batched_eora_svd(
    cublasHandle_t cublas,
    const float* d_M,          // [B_E, N, K] row-major (= col-major [K, N]!)
    float* d_deflate_target,   // [B_E, N, K] (`-= L_deq @ R_deq`)
    float* d_V,                // [B_E, K, r] row-major (= col-major [r, K])
    float* d_L,                // [B_E, N, r] row-major (= col-major [r, N])
    float* d_V_deq,            // [B_E, K, r]
    float* d_L_deq,            // [B_E, N, r]
    uint8_t* d_L_fp8,          // [B_E, N, r]
    float*   d_L_scales,       // [B_E, N]
    uint8_t* d_R_fp8,          // [B_E, r, K]
    float*   d_R_scales,       // [B_E, r]
    uint32_t B_E, uint32_t N, uint32_t K, uint32_t r, uint64_t seed
) {
    // Note on row-major vs cuBLAS col-major:
    //   M is row-major [N, K] => col-major M_cm is [K, N] = M^T!
    //   V is row-major [K, r] => col-major V_cm is [r, K] = V^T!
    //   L is row-major [N, r] => col-major L_cm is [r, N] = L^T!
    //   1) L = M @ V   <=> L^T [r, N] = V^T [r, K] @ M^T [K, N]: CUBLAS_OP_N, CUBLAS_OP_N, m=r, n=N, k=K!
    //   2) V = M^T @ L <=> V^T [r, K] = L^T [r, N] @ M   [N, K]: CUBLAS_OP_N, CUBLAS_OP_T, m=r, n=K, k=N!
    const size_t vr_elems = static_cast<size_t>(B_E) * K * r;
    kernel_init_rademacher<<<(vr_elems + 255) / 256, 256>>>(d_V, vr_elems, seed);
    kernel_mgs_columns<<<B_E, 256>>>(d_V, K, r);

    const float alpha1 = 1.0f, beta0 = 0.0f, alpha_neg1 = -1.0f, beta1 = 1.0f;
    for (int iter = 0; iter < 3; ++iter) {
        if (cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                r, N, K, &alpha1,
                d_V, r, static_cast<long long>(K) * r,
                d_M, K, static_cast<long long>(N) * K,
                &beta0,
                d_L, r, static_cast<long long>(N) * r, B_E) != CUBLAS_STATUS_SUCCESS) return -1;
        kernel_mgs_columns<<<B_E, 256>>>(d_L, N, r);

        if (cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                r, K, N, &alpha1,
                d_L, r, static_cast<long long>(N) * r,
                d_M, K, static_cast<long long>(N) * K,
                &beta0,
                d_V, r, static_cast<long long>(K) * r, B_E) != CUBLAS_STATUS_SUCCESS) return -2;
        kernel_mgs_columns<<<B_E, 256>>>(d_V, K, r);
    }
    // Final L = M @ V (carrying singular values!)
    if (cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, N, K, &alpha1,
            d_V, r, static_cast<long long>(K) * r,
            d_M, K, static_cast<long long>(N) * K,
            &beta0,
            d_L, r, static_cast<long long>(N) * r, B_E) != CUBLAS_STATUS_SUCCESS) return -3;

    kernel_quant_eora_L<<<dim3((N + 127) / 128, B_E), 128>>>(d_L, d_L_fp8, d_L_scales, d_L_deq, B_E, N, r);
    kernel_quant_eora_R<<<dim3(r, B_E), 256>>>(d_V, d_R_fp8, d_R_scales, d_V_deq, B_E, K, r);

    // Subtract `L_deq @ V_deq^T` from `d_deflate_target`:
    // In col-major: `target^T [K, N] -= V_deq [col-major r, K]^T @ L_deq [col-major r, N]`:
    // m=K, n=N, k=r, OP_T on V_deq (lda=r), OP_N on L_deq (ldb=r), ldc=K!
    if (d_deflate_target != nullptr) {
        if (cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, N, r, &alpha_neg1,
                d_V_deq, r, static_cast<long long>(K) * r,
                d_L_deq, r, static_cast<long long>(N) * r,
                &beta1,
                d_deflate_target, K, static_cast<long long>(N) * K, B_E) != CUBLAS_STATUS_SUCCESS) return -4;
    }
    return 0;
}


} // namespace fq4_enc

#define FQ4_CUDA_TRY(call) do { cudaError_t err = (call); if (err != cudaSuccess) { fprintf(stderr, "FQ4 GPU err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); return -100; } } while(0)

extern "C" int fq4_gpu_sketch_experts_mxfp4(
    const uint8_t* h_w1_p, const uint8_t* h_s1_p,
    const uint8_t* h_w3_p, const uint8_t* h_s3_p,
    const uint8_t* h_w2_p, const uint8_t* h_s2_p,
    float* h_neuron_sketch, // [E, I, 128]
    uint32_t E, uint32_t I_dim, uint32_t H_dim, uint64_t seed
) {
    using namespace fq4_enc;
    const uint32_t B_E = 32u;
    const size_t w13_b = static_cast<size_t>(I_dim) * (H_dim >> 1);
    const size_t s13_b = static_cast<size_t>(I_dim) * (H_dim >> 5);
    const size_t w2_b  = static_cast<size_t>(H_dim) * (I_dim >> 1);
    const size_t s2_b  = static_cast<size_t>(H_dim) * (I_dim >> 5);

    uint8_t *d_w1, *d_s1, *d_w3, *d_s3, *d_w2, *d_s2;
    float *d_sk;
    FQ4_CUDA_TRY(cudaMalloc(&d_w1, B_E * w13_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_s1, B_E * s13_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_w3, B_E * w13_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_s3, B_E * s13_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_w2, B_E * w2_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_s2, B_E * s2_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_sk, static_cast<size_t>(B_E) * I_dim * 128u * 4u));

    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_w1, h_w1_p + e0 * w13_b, cur * w13_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_s1, h_s1_p + e0 * s13_b, cur * s13_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_w3, h_w3_p + e0 * w13_b, cur * w13_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_s3, h_s3_p + e0 * s13_b, cur * s13_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_w2, h_w2_p + e0 * w2_b,  cur * w2_b,  cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_s2, h_s2_p + e0 * s2_b,  cur * s2_b,  cudaMemcpyHostToDevice));

        kernel_sketch_neurons_mxfp4<<<dim3(I_dim, cur), 128>>>(d_w1, d_s1, d_w3, d_s3, d_w2, d_s2, d_sk, I_dim, H_dim, seed);
        FQ4_CUDA_TRY(cudaMemcpy(
            h_neuron_sketch + static_cast<size_t>(e0) * I_dim * 128u,
            d_sk, static_cast<size_t>(cur) * I_dim * 128u * 4u, cudaMemcpyDeviceToHost));
    }

    cudaFree(d_w1); cudaFree(d_s1); cudaFree(d_w3); cudaFree(d_s3);
    cudaFree(d_w2); cudaFree(d_s2); cudaFree(d_sk);
    return 0;
}


extern "C" int fq4_gpu_encode_projection_mxfp4(
    const uint8_t*  h_w_packed,      // [E, N, K/2]
    const uint8_t*  h_s_ue8m0,       // [E, N, K/32]
    const uint16_t* h_perms,         // [E, 2304]
    const uint16_t* h_cluster_ids,   // [E]
    const uint32_t* h_q_in_signs,    // [K / 32]
    const uint32_t* h_q_out_signs,   // [N / 32]
    const uint32_t* h_hash_keys,     // [131072]
    const uint16_t* h_hash_codes,    // [131072]
    const uint8_t*  h_orbit_of_code, // [65536]
    uint8_t*        h_b_packed,      // out [C, N, K/2]
    uint8_t*        h_b_scale,       // out [C, N, K/16]
    float*          h_b_scale2,      // out [C]
    float*          h_expert_gains,  // out [E]
    uint16_t*       h_out_codes,     // out [E, N, K/8]
    uint8_t*        h_out_scales,    // out [E, N, K/16]
    float*          h_tensor_scales, // out [E]
    uint8_t*        h_eora_L_fp8,    // out [E, N, r]
    float*          h_eora_L_scales, // out [E, N]
    uint8_t*        h_eora_R_fp8,    // out [E, r, K]
    float*          h_eora_R_scales, // out [E, r]
    double*         h_stats_out,     // out [2]: [sum_norm_w2, sum_final_err2]
    uint32_t E, uint32_t C, uint32_t N, uint32_t K, uint32_t r,
    int perm_mode, float lambda_rate, uint8_t radius, uint16_t zero_code, uint64_t seed
) {
    using namespace fq4_enc;
    const uint32_t B_E = 32u;
    const size_t NK = static_cast<size_t>(N) * K;
    const size_t w_b = static_cast<size_t>(N) * (K >> 1);
    const size_t s_b = static_cast<size_t>(N) * (K >> 5);
    const uint32_t perm_len = (perm_mode == 1) ? N : K;

    cublasHandle_t cublas;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return -1;

    uint8_t *d_w, *d_s, *d_bp, *d_bs, *d_row_modes, *d_out_sc, *d_Lf, *d_Rf;
    uint16_t *d_perms, *d_cids, *d_hcodes, *d_out_codes;
    uint32_t *d_qin, *d_qout, *d_hkeys, *d_ccounts;
    uint8_t *d_orbit;
    float *d_mat, *d_target, *d_wtilde, *d_csums, *d_camax, *d_bs2;
    float *d_gains, *d_ramax, *d_tamax, *d_tsc, *d_V, *d_L, *d_Vd, *d_Ld, *d_Lsc, *d_Rsc, *d_gram;
    double *d_dwb, *d_dbb, *d_nw2, *d_rsq, *d_tsq, *d_dtw, *d_dww, *d_esq;

    FQ4_CUDA_TRY(cudaMalloc(&d_w, B_E * w_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_s, B_E * s_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_perms, B_E * perm_len * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_cids, B_E * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qin, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qout, (N >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hkeys, HASH_CAP * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hcodes, HASH_CAP * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_orbit, 65536u));

    FQ4_CUDA_TRY(cudaMalloc(&d_csums, static_cast<size_t>(C) * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_camax, C * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_ccounts, C * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_bp, static_cast<size_t>(C) * N * (K >> 1)));
    FQ4_CUDA_TRY(cudaMalloc(&d_bs, static_cast<size_t>(C) * N * (K >> 4)));
    FQ4_CUDA_TRY(cudaMalloc(&d_bs2, C * 4u));

    FQ4_CUDA_TRY(cudaMalloc(&d_mat, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_target, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_wtilde, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_row_modes, static_cast<size_t>(B_E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_codes, static_cast<size_t>(B_E) * N * (K >> 3) * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_sc, static_cast<size_t>(B_E) * N * (K >> 4)));

    FQ4_CUDA_TRY(cudaMalloc(&d_gains, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_ramax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tamax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tsc, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_V, static_cast<size_t>(B_E) * K * r * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_L, static_cast<size_t>(B_E) * N * r * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_Vd, static_cast<size_t>(B_E) * K * r * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_Ld, static_cast<size_t>(B_E) * N * r * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_Lf, static_cast<size_t>(B_E) * N * r));
    FQ4_CUDA_TRY(cudaMalloc(&d_Lsc, static_cast<size_t>(B_E) * N * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_Rf, static_cast<size_t>(B_E) * r * K));
    FQ4_CUDA_TRY(cudaMalloc(&d_Rsc, static_cast<size_t>(B_E) * r * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_gram, static_cast<size_t>(B_E) * (r > 0u ? r * r : 1u) * 4u));

    FQ4_CUDA_TRY(cudaMalloc(&d_dwb, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dbb, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_nw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_rsq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tsq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dtw, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dww, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_esq, B_E * 8u));

    FQ4_CUDA_TRY(cudaMemcpy(d_qin, h_q_in_signs, (K >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_qout, h_q_out_signs, (N >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hkeys, h_hash_keys, HASH_CAP * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hcodes, h_hash_codes, HASH_CAP * 2u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_orbit, h_orbit_of_code, 65536u, cudaMemcpyHostToDevice));

    FQ4_CUDA_TRY(cudaMemset(d_csums, 0, static_cast<size_t>(C) * NK * 4u));
    FQ4_CUDA_TRY(cudaMemset(d_camax, 0, C * 4u));
    std::vector<uint32_t> h_ccounts(C, 0u);
    for (uint32_t e = 0; e < E; ++e) h_ccounts[h_cluster_ids[e]]++;
    FQ4_CUDA_TRY(cudaMemcpy(d_ccounts, h_ccounts.data(), C * 4u, cudaMemcpyHostToDevice));

    // Pass 1: Accumulate exact rotated cluster sums across all E experts
    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_w, h_w_packed + e0 * w_b, cur * w_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_s, h_s_ue8m0 + e0 * s_b, cur * s_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_perms, h_perms + static_cast<size_t>(e0) * perm_len, cur * perm_len * 2u, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_cids, h_cluster_ids + e0, cur * 2u, cudaMemcpyHostToDevice));

        kernel_dequant_perm_qin<<<dim3(K / 128u, N, cur), 32>>>(d_w, d_s, d_perms, d_qin, d_mat, N, K, perm_mode);
        kernel_apply_qout_and_accum_clusters<<<dim3(K, N / 128u, cur), 32>>>(d_mat, d_qout, d_cids, d_csums, N, K);
    }
    kernel_cluster_amax<<<dim3(256, C), 256>>>(d_csums, d_camax, C, NK);
    kernel_quantize_centroids_nvfp4<<<dim3(((K >> 4) + 127) / 128, N, C), 128>>>(
        d_csums, d_ccounts, d_camax, d_bp, d_bs, d_bs2, C, N, K);

    FQ4_CUDA_TRY(cudaMemcpy(h_b_packed, d_bp, static_cast<size_t>(C) * N * (K >> 1), cudaMemcpyDeviceToHost));
    FQ4_CUDA_TRY(cudaMemcpy(h_b_scale,  d_bs, static_cast<size_t>(C) * N * (K >> 4), cudaMemcpyDeviceToHost));
    FQ4_CUDA_TRY(cudaMemcpy(h_b_scale2, d_bs2, C * 4u, cudaMemcpyDeviceToHost));

    // Pass 2: Encode all E experts in batches of 32
    double total_nw2 = 0.0, total_err2 = 0.0;
    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_w, h_w_packed + e0 * w_b, cur * w_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_s, h_s_ue8m0 + e0 * s_b, cur * s_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_perms, h_perms + static_cast<size_t>(e0) * perm_len, cur * perm_len * 2u, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_cids, h_cluster_ids + e0, cur * 2u, cudaMemcpyHostToDevice));

        kernel_dequant_perm_qin<<<dim3(K / 128u, N, cur), 32>>>(d_w, d_s, d_perms, d_qin, d_mat, N, K, perm_mode);
        kernel_apply_qout_and_accum_clusters<<<dim3(K, N / 128u, cur), 32>>>(d_mat, d_qout, nullptr, nullptr, N, K);

        FQ4_CUDA_TRY(cudaMemset(d_dwb, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dbb, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_nw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_ramax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_rsq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_tamax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_tsq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dtw, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dww, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_esq, 0, cur * 8u));

        kernel_dot_gain_accum<<<dim3(256, cur), 256>>>(d_mat, d_csums, d_cids, d_dwb, d_dbb, d_nw2, cur, NK);
        kernel_form_residual<<<dim3(256, cur), 256>>>(d_mat, d_csums, d_cids, d_dwb, d_dbb, d_gains, d_ramax, d_rsq, cur, NK);

        // Copy R_full -> d_target and run LoftQ pre-SVD deflation (`d_target -= L0 @ R0`)!
        FQ4_CUDA_TRY(cudaMemcpy(d_target, d_mat, cur * NK * 4u, cudaMemcpyDeviceToDevice));
        if (r > 0u) {
            int rc = run_batched_eora_svd(
                cublas, d_mat, d_target, d_V, d_L, d_Vd, d_Ld,
                d_Lf, d_Lsc, d_Rf, d_Rsc, cur, N, K, r, seed ^ (e0 * 1337ULL));
            if (rc != 0) return rc;
        }
        kernel_stats_amax_sq<<<dim3(256, cur), 256>>>(d_target, d_tamax, d_tsq, cur, NK);

        // EC-E8-NVFP4 Lattice Quantize `d_target`
        kernel_compute_row_modes<<<dim3(N, cur), 32>>>(d_target, d_tamax, d_row_modes, lambda_rate, cur, N, K);
        kernel_ec_e8_quantize_batch<<<dim3(((K >> 4) + 127) / 128, N, cur), 128>>>(
            d_target, d_tamax, d_rsq, d_tsq, d_row_modes, d_hkeys, d_hcodes, d_orbit,
            d_out_codes, d_out_sc, d_wtilde, lambda_rate, radius, zero_code, cur, N, K);

        // Closed-form Rayleigh scale against deflated `d_target`, then form true post-lattice error `E_e = R_full - alpha * W_tilde`!
        kernel_rayleigh_accum<<<dim3(256, cur), 256>>>(d_target, d_wtilde, d_dtw, d_dww, cur, NK);
        kernel_post_lattice_error<<<dim3(256, cur), 256>>>(d_mat, d_wtilde, d_dtw, d_dww, d_tamax, d_target, d_tsc, cur, NK);

        // Closed-form optimal post-lattice `L*` refinement (`1` GEMM + `r x r` Gram solve, keeping `R_fp8` fixed!)
        if (r > 0u) {
            int rc = refine_post_lattice_eora_L(
                cublas, d_target, d_Vd, d_L, d_Ld, d_gram,
                d_Lf, d_Lsc, cur, N, K, r);
            if (rc != 0) return rc;
        }
        kernel_final_err_sq<<<dim3(256, cur), 256>>>(d_target, d_esq, cur, NK);

        FQ4_CUDA_TRY(cudaMemcpy(h_expert_gains + e0, d_gains, cur * 4u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_tensor_scales + e0, d_tsc, cur * 4u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(
            h_out_codes + static_cast<size_t>(e0) * N * (K >> 3),
            d_out_codes, static_cast<size_t>(cur) * N * (K >> 3) * 2u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(
            h_out_scales + static_cast<size_t>(e0) * N * (K >> 4),
            d_out_sc, static_cast<size_t>(cur) * N * (K >> 4), cudaMemcpyDeviceToHost));
        if (r > 0u) {
            FQ4_CUDA_TRY(cudaMemcpy(h_eora_L_fp8 + static_cast<size_t>(e0) * N * r, d_Lf, static_cast<size_t>(cur) * N * r, cudaMemcpyDeviceToHost));
            FQ4_CUDA_TRY(cudaMemcpy(h_eora_L_scales + static_cast<size_t>(e0) * N, d_Lsc, static_cast<size_t>(cur) * N * 4u, cudaMemcpyDeviceToHost));
            FQ4_CUDA_TRY(cudaMemcpy(h_eora_R_fp8 + static_cast<size_t>(e0) * r * K, d_Rf, static_cast<size_t>(cur) * r * K, cudaMemcpyDeviceToHost));
            FQ4_CUDA_TRY(cudaMemcpy(h_eora_R_scales + static_cast<size_t>(e0) * r, d_Rsc, static_cast<size_t>(cur) * r * 4u, cudaMemcpyDeviceToHost));
        }

        std::vector<double> h_nw(cur), h_es(cur);
        FQ4_CUDA_TRY(cudaMemcpy(h_nw.data(), d_nw2, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_es.data(), d_esq, cur * 8u, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < cur; ++i) {
            total_nw2 += h_nw[i];
            total_err2 += h_es[i];
        }
    }
    h_stats_out[0] = total_nw2;
    h_stats_out[1] = total_err2;

    cublasDestroy(cublas);
    cudaFree(d_w); cudaFree(d_s); cudaFree(d_perms); cudaFree(d_cids);
    cudaFree(d_qin); cudaFree(d_qout); cudaFree(d_hkeys); cudaFree(d_hcodes); cudaFree(d_orbit);
    cudaFree(d_csums); cudaFree(d_camax); cudaFree(d_ccounts); cudaFree(d_bp); cudaFree(d_bs); cudaFree(d_bs2);
    cudaFree(d_mat); cudaFree(d_target); cudaFree(d_wtilde); cudaFree(d_row_modes); cudaFree(d_out_codes); cudaFree(d_out_sc);
    cudaFree(d_gains); cudaFree(d_ramax); cudaFree(d_tamax); cudaFree(d_tsc);
    cudaFree(d_V); cudaFree(d_L); cudaFree(d_Vd); cudaFree(d_Ld);
    cudaFree(d_Lf); cudaFree(d_Lsc); cudaFree(d_Rf); cudaFree(d_Rsc); cudaFree(d_gram);
    cudaFree(d_dwb); cudaFree(d_dbb); cudaFree(d_nw2); cudaFree(d_rsq); cudaFree(d_tsq);
    cudaFree(d_dtw); cudaFree(d_dww); cudaFree(d_esq);
    return 0;
}

namespace fq4_enc {

__constant__ float kDf4NibBits[8] = {1.1f, 2.4f, 3.2f, 4.0f, 4.7f, 5.4f, 6.0f, 6.5f};

__global__ void kernel_df4_row_modes(
    const float* __restrict__ w_rot,     // [B_E, N, K]
    const float* __restrict__ w_amax,    // [B_E]
    uint8_t*     __restrict__ row_modes, // [B_E, N]
    float        k_div,
    uint32_t     B_E,
    uint32_t     N,
    uint32_t     K
) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E || row >= N) return;

    __shared__ uint32_t s_hist[128];
    for (uint32_t i = lane; i < 128u; i += 32u) s_hist[i] = 0u;
    __syncwarp();

    const float s2_mult = fmaxf(2.0f, 1.5f / fmaxf(k_div, 0.15f));
    const float s2_init = fmaxf(s2_mult * w_amax[b_e] / (448.0f * 6.0f), 1e-30f);
    const uint32_t n_g16 = K >> 4;
    const float* w_row = w_rot + (static_cast<size_t>(b_e) * N + row) * K;

    for (uint32_t g16 = lane; g16 < n_g16; g16 += 32u) {
        float g_max = 0.0f, g_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = w_row[g16 * 16u + j];
            g_max = fmaxf(g_max, fabsf(v));
            g_sq += v * v;
        }
        if (g_max > 0.0f) {
            const float g_rms = sqrtf(g_sq * 0.0625f);
            const float target_s = fmaxf(g_rms / k_div, g_max * (1.0f / 6.0f));
            uint32_t b = static_cast<uint32_t>(f32_to_ue4m3_dev(target_s / s2_init));
            if (b < 1u) b = 1u;
            if (b > 0x7Eu) b = 0x7Eu;
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncwarp();
    if (lane == 0u) {
        uint32_t best_c = 0u, best_b = 1u;
        for (uint32_t b = 1u; b <= 0x7Eu; ++b) {
            if (s_hist[b] > best_c) { best_c = s_hist[b]; best_b = b; }
        }
        row_modes[static_cast<size_t>(b_e) * N + row] = static_cast<uint8_t>(best_b);
    }
}

__global__ void kernel_df4_ecsq_quantize_batch(
    const float*   __restrict__ w_rot,      // [B_E, N, K]
    const float*   __restrict__ w_amax,     // [B_E]
    const double*  __restrict__ norm_w2,    // [B_E]
    const uint8_t* __restrict__ row_modes,  // [B_E, N]
    uint8_t*       __restrict__ out_packed, // [B_E, N, K/2]
    uint8_t*       __restrict__ out_scales, // [B_E, N, K/16]
    float*         __restrict__ w_tilde,    // [B_E, N, K]
    float          k_div,
    float          lam_rel,
    uint32_t       B_E,
    uint32_t       N,
    uint32_t       K
) {
    const uint32_t g16 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    const uint32_t n_g16 = K >> 4;
    if (b_e >= B_E || row >= N || g16 >= n_g16) return;

    const size_t NK = static_cast<size_t>(N) * K;
    const float s2_mult = fmaxf(2.0f, 1.5f / fmaxf(k_div, 0.15f));
    const float s2_init = fmaxf(s2_mult * w_amax[b_e] / (448.0f * 6.0f), 1e-30f);
    const float sigma2 = static_cast<float>(norm_w2[b_e] / static_cast<double>(NK));
    const float lam = fmaxf(lam_rel, 0.0f) * sigma2;
    const uint8_t mode_b = row_modes[static_cast<size_t>(b_e) * N + row];

    const float* src = w_rot + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
    float w[16];
    float g_max = 0.0f, g_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float v = src[j];
        w[j] = v;
        g_max = fmaxf(g_max, fabsf(v));
        g_sq += v * v;
    }

    if (g_max == 0.0f) {
        out_scales[(static_cast<size_t>(b_e) * N + row) * n_g16 + g16] = mode_b;
        uint8_t* pd = out_packed + (static_cast<size_t>(b_e) * N + row) * (K >> 1) + g16 * 8u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) pd[j] = 0u;
        float* wt = w_tilde + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) wt[j] = 0.0f;
        return;
    }

    const float g_rms = sqrtf(g_sq * 0.0625f);
    const float target_s = fmaxf(g_rms / k_div, g_max * (1.0f / 6.0f));
    int sb_init = static_cast<int>(f32_to_ue4m3_dev(target_s / s2_init));
    if (sb_init < 1) sb_init = 1;
    if (sb_init > 0x7E) sb_init = 0x7E;

    uint8_t cands[6];
    int n_cands = 0;
    if (mode_b > 0u) cands[n_cands++] = mode_b;
    for (int d = -1; d <= 2; ++d) {
        int cb = sb_init + d;
        if (cb < 1) cb = 1;
        if (cb > 0x7E) cb = 0x7E;
        const uint8_t ucb = static_cast<uint8_t>(cb);
        bool dup = false;
        for (int i = 0; i < n_cands; ++i) if (cands[i] == ucb) dup = true;
        if (!dup) cands[n_cands++] = ucb;
    }

    float best_j = g_sq + lam * (0.8f + 16.0f * kDf4NibBits[0]);
    uint8_t best_sb = mode_b;
    uint8_t best_nibs[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    for (int ci = 0; ci < n_cands; ++ci) {
        const uint8_t cb = cands[ci];
        const float es = s2_init * ue4m3_to_f32_dev(cb);
        if (!(es > 0.0f)) continue;
        const float inv_es = 1.0f / es;
        const float s_cost = (cb == mode_b) ? 0.8f : 5.5f;
        float tot_j = lam * s_cost;
        uint8_t cur_nibs[16];
        bool any_nz = false;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = w[j];
            const uint8_t nib = f32_to_e2m1_nib(v * inv_es);
            const uint8_t mag = nib & 0x7u;
            const float qv = es * kE2m1Lut[nib];
            const float d = v - qv;
            const float j_m = d * d + lam * kDf4NibBits[mag];
            const float j_0 = v * v + lam * kDf4NibBits[0];
            if (j_0 <= j_m || mag == 0u) {
                cur_nibs[j] = 0u;
                tot_j += j_0;
            } else {
                cur_nibs[j] = nib;
                tot_j += j_m;
                any_nz = true;
            }
        }
        if (tot_j < best_j) {
            best_j = tot_j;
            best_sb = any_nz ? cb : mode_b;
            #pragma unroll
            for (int j = 0; j < 16; ++j) best_nibs[j] = cur_nibs[j];
        }
    }

    out_scales[(static_cast<size_t>(b_e) * N + row) * n_g16 + g16] = best_sb;
    uint8_t* pd = out_packed + (static_cast<size_t>(b_e) * N + row) * (K >> 1) + g16 * 8u;
    float* wt = w_tilde + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
    const float sb_val = ue4m3_to_f32_dev(best_sb);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t n0 = best_nibs[2 * j];
        const uint8_t n1 = best_nibs[2 * j + 1];
        pd[j] = n0 | (n1 << 4);
        wt[2 * j]     = (n0 == 0u) ? 0.0f : (sb_val * kE2m1Lut[n0]);
        wt[2 * j + 1] = (n1 == 0u) ? 0.0f : (sb_val * kE2m1Lut[n1]);
    }
}

__global__ void kernel_df4_finalize_scale_and_err(
    const float*  __restrict__ w_rot,
    const float*  __restrict__ w_tilde,
    const double* __restrict__ norm_w2,
    const double* __restrict__ dot_wq,
    const double* __restrict__ dot_qq,
    const float*  __restrict__ w_amax,
    float*        __restrict__ tensor_scale,
    double*       __restrict__ err_sq,
    float         vp_blend,
    uint32_t      B_E,
    size_t        NK
) {
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E) return;
    const float s2_init = fmaxf(8.0f * w_amax[b_e] / (448.0f * 6.0f), 1e-30f);
    const double dqq = dot_qq[b_e];
    const double dwq = dot_wq[b_e];
    const double nw2 = norm_w2[b_e];
    float alpha = s2_init;
    if (dqq > 1e-30 && dwq > 0.0) {
        const double a_mmse = dwq / dqq;
        const double a_vp = sqrt(nw2 / dqq);
        alpha = static_cast<float>((1.0 - static_cast<double>(vp_blend)) * a_mmse + static_cast<double>(vp_blend) * a_vp);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) tensor_scale[b_e] = alpha;

    const float* wr = w_rot   + static_cast<size_t>(b_e) * NK;
    const float* wt = w_tilde + static_cast<size_t>(b_e) * NK;
    double sq = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < NK; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const double diff = static_cast<double>(wr[i]) - static_cast<double>(alpha) * static_cast<double>(wt[i]);
        sq += diff * diff;
    }
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
    if ((threadIdx.x & 31u) == 0u) atomicAdd(err_sq + b_e, sq);
}

} // namespace fq4_enc

extern "C" int fq4_gpu_encode_dfloat4_mxfp4(
    const uint8_t*  h_w_packed,        // [E, N, K/2]
    const uint8_t*  h_s_ue8m0,         // [E, N, K/32]
    const uint32_t* h_q_in_signs,      // [K / 32]
    const uint32_t* h_q_out_signs,     // [N / 32]
    uint8_t*        h_out_packed_e2m1, // out [E, N, K/2]
    uint8_t*        h_out_scales_ue4m3,// out [E, N, K/16]
    float*          h_tensor_scales,   // out [E]
    double*         h_stats_out,       // out [2]: [sum_norm_w2, sum_final_err2]
    uint32_t E, uint32_t N, uint32_t K,
    float k_div, float lam_rel, float vp_blend
) {
    using namespace fq4_enc;
    const uint32_t B_E = 32u;
    const size_t NK = static_cast<size_t>(N) * K;
    const size_t w_b = static_cast<size_t>(N) * (K >> 1);
    const size_t s_b = static_cast<size_t>(N) * (K >> 5);
    const size_t sc16_b = static_cast<size_t>(N) * (K >> 4);

    uint8_t *d_w, *d_s, *d_row_modes, *d_out_p, *d_out_sc;
    uint32_t *d_qin, *d_qout;
    float *d_mat, *d_wtilde, *d_amax, *d_tsc;
    double *d_nw2, *d_dwq, *d_dqq, *d_esq;

    FQ4_CUDA_TRY(cudaMalloc(&d_w, B_E * w_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_s, B_E * s_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_qin, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qout, (N >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_mat, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_wtilde, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_row_modes, static_cast<size_t>(B_E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_p, B_E * w_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_sc, B_E * sc16_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_amax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tsc, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_nw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dwq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dqq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_esq, B_E * 8u));

    FQ4_CUDA_TRY(cudaMemcpy(d_qin, h_q_in_signs, (K >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_qout, h_q_out_signs, (N >> 5) * 4u, cudaMemcpyHostToDevice));

    double total_nw2 = 0.0, total_err2 = 0.0;
    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_w, h_w_packed + e0 * w_b, cur * w_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_s, h_s_ue8m0 + e0 * s_b, cur * s_b, cudaMemcpyHostToDevice));

        kernel_dequant_perm_qin<<<dim3(K / 128u, N, cur), 32>>>(d_w, d_s, nullptr, d_qin, d_mat, N, K, 0);
        kernel_apply_qout_and_accum_clusters<<<dim3(K, N / 128u, cur), 32>>>(d_mat, d_qout, nullptr, nullptr, N, K);

        FQ4_CUDA_TRY(cudaMemset(d_amax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_nw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dwq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dqq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_esq, 0, cur * 8u));

        kernel_stats_amax_sq<<<dim3(256, cur), 256>>>(d_mat, d_amax, d_nw2, cur, NK);
        kernel_df4_row_modes<<<dim3(N, cur), 32>>>(d_mat, d_amax, d_row_modes, k_div, cur, N, K);
        kernel_df4_ecsq_quantize_batch<<<dim3(((K >> 4) + 127) / 128, N, cur), 128>>>(
            d_mat, d_amax, d_nw2, d_row_modes, d_out_p, d_out_sc, d_wtilde, k_div, lam_rel, cur, N, K);
        kernel_rayleigh_accum<<<dim3(256, cur), 256>>>(d_mat, d_wtilde, d_dwq, d_dqq, cur, NK);
        kernel_df4_finalize_scale_and_err<<<dim3(256, cur), 256>>>(
            d_mat, d_wtilde, d_nw2, d_dwq, d_dqq, d_amax, d_tsc, d_esq, vp_blend, cur, NK);

        FQ4_CUDA_TRY(cudaMemcpy(h_out_packed_e2m1 + e0 * w_b, d_out_p, cur * w_b, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_out_scales_ue4m3 + e0 * sc16_b, d_out_sc, cur * sc16_b, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_tensor_scales + e0, d_tsc, cur * 4u, cudaMemcpyDeviceToHost));

        std::vector<double> h_nw(cur), h_es(cur);
        FQ4_CUDA_TRY(cudaMemcpy(h_nw.data(), d_nw2, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_es.data(), d_esq, cur * 8u, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < cur; ++i) {
            total_nw2 += h_nw[i];
            total_err2 += h_es[i];
        }
    }
    h_stats_out[0] = total_nw2;
    h_stats_out[1] = total_err2;

    cudaFree(d_w); cudaFree(d_s); cudaFree(d_qin); cudaFree(d_qout);
    cudaFree(d_mat); cudaFree(d_wtilde); cudaFree(d_row_modes);
    cudaFree(d_out_p); cudaFree(d_out_sc); cudaFree(d_amax); cudaFree(d_tsc);
    cudaFree(d_nw2); cudaFree(d_dwq); cudaFree(d_dqq); cudaFree(d_esq);
    return 0;
}

namespace fq4_enc {

constexpr uint32_t GPU_DF4_MAX_TILE_WORDS = 3168u;

struct __align__(4) GpuWarpTileHeader {
    uint32_t word_offset;
    uint16_t word_count;
    uint16_t k_steps;
    uint16_t lane_byte_offsets[32];
};

__device__ __forceinline__ uint8_t pack_e2m1_pair_sym_dev(uint8_t byte) {
    const uint8_t m = byte & 0x77u;
    const uint8_t canon = byte & ((m + 0x77u) | 0x77u);
    const uint8_t lo = canon & 0x0Fu;
    const uint8_t hi = (canon >> 4) & 0x0Fu;
    const uint8_t lo_s = (lo > 8u) ? (lo - 1u) : lo;
    const uint8_t hi_s = (hi > 8u) ? (hi - 1u) : hi;
    return static_cast<uint8_t>(lo_s + 15u * hi_s);
}

// Exact `argmax_u32_256` per row over `scales_ue4m3 [B_E, N, K/16]` (matches `dfloat4.rs` bit-for-bit!)
__global__ void kernel_exact_df4_row_bases(
    const uint8_t* __restrict__ scales_ue4m3, // [B_E, N, K/16]
    uint8_t*       __restrict__ row_bases,    // [B_E, N]
    uint32_t B_E, uint32_t N, uint32_t K
) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E || row >= N) return;

    __shared__ uint32_t s_hist[256];
    for (uint32_t i = lane; i < 256u; i += 32u) s_hist[i] = 0u;
    __syncwarp();

    const uint32_t num_groups = K >> 4;
    const uint8_t* sc_row = scales_ue4m3 + (static_cast<size_t>(b_e) * N + row) * num_groups;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        atomicAdd(&s_hist[sc_row[g]], 1u);
    }
    __syncwarp();

    if (lane == 0u) {
        uint8_t best_idx = 0u;
        uint32_t best_cnt = s_hist[0];
        for (uint32_t i = 1u; i < 256u; ++i) {
            if (s_hist[i] > best_cnt) {
                best_cnt = s_hist[i];
                best_idx = static_cast<uint8_t>(i);
            }
        }
        row_bases[static_cast<size_t>(b_e) * N + row] = best_idx;
    }
}

// 1 warp (32 lanes) encodes one `(16, tile_k)` `DFloat4` warp-tile in parallel (`0` inter-lane stalls)!
__global__ __launch_bounds__(64, 2)
void kernel_pack_dfloat4_warp_tiles(
    const uint8_t*     __restrict__ packed_e2m1,  // [B_E, N, K/2]
    const uint8_t*     __restrict__ scales_ue4m3, // [B_E, N, K/16]
    const uint8_t*     __restrict__ row_bases,    // [B_E, N]
    const uint16_t*    __restrict__ e2m1_lsb,     // [225]
    const uint8_t*     __restrict__ e2m1_len,     // [225]
    const uint16_t*    __restrict__ sc_lsb,       // [256]
    const uint8_t*     __restrict__ sc_len,       // [256]
    GpuWarpTileHeader* __restrict__ out_headers,  // [B_E, n_tiles * k_tiles]
    uint32_t*          __restrict__ out_words,    // [B_E, n_tiles * k_tiles, GPU_DF4_MAX_TILE_WORDS]
    uint32_t B_E, uint32_t N, uint32_t K, uint32_t tile_k
) {
    __shared__ uint16_t s_e2_lsb[225];
    __shared__ uint8_t  s_e2_len[225];
    __shared__ uint16_t s_sc_lsb[256];
    __shared__ uint8_t  s_sc_len[256];
    __shared__ uint8_t  s_lane_buf[2][32][416];
    __shared__ uint32_t s_flat_u32[2][GPU_DF4_MAX_TILE_WORDS];

    const uint32_t tid_cta = threadIdx.x;
    for (uint32_t i = tid_cta; i < 225u; i += 64u) {
        s_e2_lsb[i] = e2m1_lsb[i];
        s_e2_len[i] = e2m1_len[i];
    }
    for (uint32_t i = tid_cta; i < 256u; i += 64u) {
        s_sc_lsb[i] = sc_lsb[i];
        s_sc_len[i] = sc_len[i];
    }
    __syncthreads();

    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane = tid_cta & 31u;
    const uint32_t n_tiles = N / 16u;
    const uint32_t k_tiles = (K + tile_k - 1u) / tile_k;
    const uint32_t tiles_per_e = n_tiles * k_tiles;
    const uint32_t tile_in_e = blockIdx.x * 2u + warp_id;
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E || tile_in_e >= tiles_per_e) return;

    const uint32_t nt_idx = tile_in_e / k_tiles;
    const uint32_t kt_idx = tile_in_e % k_tiles;
    const uint32_t warp_n = nt_idx * 16u;
    const uint32_t k_base = kt_idx * tile_k;
    const uint32_t k_len = ((K - k_base) < tile_k) ? (K - k_base) : tile_k;
    const uint32_t ks_count = k_len / 64u;

    const uint32_t half_K = K >> 1;
    const uint32_t num_groups = K >> 4;
    const uint8_t* exp_p = packed_e2m1  + static_cast<size_t>(b_e) * N * half_K;
    const uint8_t* exp_s = scales_ue4m3 + static_cast<size_t>(b_e) * N * num_groups;
    const uint8_t* exp_rb = row_bases   + static_cast<size_t>(b_e) * N;

    const uint32_t group_id = lane >> 2;
    const uint32_t tid = lane & 3u;
    const uint32_t r0 = warp_n + group_id;
    const uint32_t r1 = r0 + 8u;
    const uint8_t rb0 = (r0 < N) ? exp_rb[r0] : 0u;
    const uint8_t rb1 = (r1 < N) ? exp_rb[r1] : 0u;

    uint8_t* my_buf = s_lane_buf[warp_id][lane];
    uint64_t acc = 0ull;
    uint32_t bits = 0u;
    uint32_t n_bytes = 0u;

    for (uint32_t ks_sub = 0u; ks_sub < ks_count; ks_sub += 4u) {
        const uint32_t sub_steps = ((ks_count - ks_sub) < 4u) ? (ks_count - ks_sub) : 4u;
        if (tid < sub_steps) {
            const uint32_t g_base = (k_base >> 4) + (ks_sub + tid) * 4u;
            const uint32_t rows2[2] = {r0, r1};
            const uint8_t  rbs2[2]  = {rb0, rb1};
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const uint32_t row = rows2[ri];
                const uint8_t r_base = rbs2[ri];
                #pragma unroll
                for (uint32_t g_off = 0u; g_off < 4u; ++g_off) {
                    const uint32_t g = g_base + g_off;
                    const uint8_t sb = (row < N && g < num_groups)
                        ? exp_s[static_cast<size_t>(row) * num_groups + g]
                        : r_base;
                    const uint8_t ds = static_cast<uint8_t>(sb - r_base);
                    acc |= static_cast<uint64_t>(s_sc_lsb[ds]) << bits;
                    bits += s_sc_len[ds];
                    while (bits >= 8u) {
                        my_buf[n_bytes++] = static_cast<uint8_t>(acc & 0xFFu);
                        acc >>= 8;
                        bits -= 8u;
                    }
                }
            }
        }

        for (uint32_t ks_local = 0u; ks_local < sub_steps; ++ks_local) {
            const uint32_t kb = k_base + (ks_sub + ks_local) * 64u;
            const uint32_t rows2[2] = {r0, r1};
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const uint32_t row = rows2[ri];
                #pragma unroll
                for (uint32_t half = 0u; half <= 32u; half += 32u) {
                    const uint32_t col_byte_base = ((kb + half) >> 1) + tid * 4u;
                    #pragma unroll
                    for (uint32_t b_off = 0u; b_off < 4u; ++b_off) {
                        const uint32_t cb = col_byte_base + b_off;
                        const uint8_t raw = (row < N && cb < half_K)
                            ? exp_p[static_cast<size_t>(row) * half_K + cb]
                            : 0u;
                        const uint8_t sym = pack_e2m1_pair_sym_dev(raw);
                        acc |= static_cast<uint64_t>(s_e2_lsb[sym]) << bits;
                        bits += s_e2_len[sym];
                        while (bits >= 8u) {
                            my_buf[n_bytes++] = static_cast<uint8_t>(acc & 0xFFu);
                            acc >>= 8;
                            bits -= 8u;
                        }
                    }
                }
            }
        }
    }
    while (bits > 0u) {
        my_buf[n_bytes++] = static_cast<uint8_t>(acc & 0xFFu);
        acc >>= 8;
        bits = (bits >= 8u) ? (bits - 8u) : 0u;
    }

    // Inclusive warp scan on `n_bytes`
    uint32_t scan = n_bytes;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, scan, d);
        if (lane >= static_cast<uint32_t>(d)) scan += up;
    }
    const uint32_t lane_off = scan - n_bytes;
    const uint32_t total_bytes = __shfl_sync(0xFFFFFFFFu, scan, 31);
    const uint32_t padded_bytes = (total_bytes + 3u) & ~3u;
    const uint32_t word_count = padded_bytes >> 2;

    if (lane == 0u) {
        // Zero trailing padding word before lanes scatter bytes
        if (word_count > 0u) {
            s_flat_u32[warp_id][word_count - 1u] = 0u;
        }
    }
    __syncwarp();

    uint8_t* flat_bytes = reinterpret_cast<uint8_t*>(s_flat_u32[warp_id]);
    for (uint32_t i = 0u; i < n_bytes; ++i) {
        flat_bytes[lane_off + i] = my_buf[i];
    }
    __syncwarp();

    const size_t global_tile = static_cast<size_t>(b_e) * tiles_per_e + tile_in_e;
    GpuWarpTileHeader* hdr = out_headers + global_tile;
    hdr->lane_byte_offsets[lane] = static_cast<uint16_t>(lane_off);
    if (lane == 0u) {
        hdr->word_offset = 0u; // filled sequentially per expert on host during compaction
        hdr->word_count = static_cast<uint16_t>(word_count);
        hdr->k_steps = static_cast<uint16_t>(ks_count);
    }

    uint32_t* dst_w = out_words + global_tile * GPU_DF4_MAX_TILE_WORDS;
    for (uint32_t wi = lane; wi < word_count; wi += 32u) {
        dst_w[wi] = s_flat_u32[warp_id][wi];
    }
}

} // namespace fq4_enc

extern "C" int fq4_gpu_pack_dfloat4_batch(
    const uint8_t*  h_packed_e2m1,  // [B_E, N, K/2]
    const uint8_t*  h_scales_ue4m3, // [B_E, N, K/16]
    const uint16_t* h_e2m1_lsb,     // [225]
    const uint8_t*  h_e2m1_len,     // [225]
    const uint16_t* h_sc_lsb,       // [256]
    const uint8_t*  h_sc_len,       // [256]
    uint8_t*        h_row_bases,    // out [B_E, N]
    uint8_t*        h_tile_headers, // out [B_E, tiles_per_e, 72]
    uint32_t*       h_tile_words,   // out [B_E, tiles_per_e, 3168]
    uint32_t B_E, uint32_t N, uint32_t K, uint32_t tile_k
) {
    using namespace fq4_enc;
    const size_t p_b = static_cast<size_t>(B_E) * N * (K >> 1);
    const size_t s_b = static_cast<size_t>(B_E) * N * (K >> 4);
    const uint32_t tiles_per_e = (N / 16u) * ((K + tile_k - 1u) / tile_k);
    const size_t total_tiles = static_cast<size_t>(B_E) * tiles_per_e;

    uint8_t *d_p, *d_s, *d_rb, *d_el, *d_sl;
    uint16_t *d_ec, *d_sc;
    GpuWarpTileHeader *d_hdr;
    uint32_t *d_words;

    FQ4_CUDA_TRY(cudaMalloc(&d_p, p_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_s, s_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_rb, static_cast<size_t>(B_E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_ec, 225u * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_el, 225u));
    FQ4_CUDA_TRY(cudaMalloc(&d_sc, 256u * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_sl, 256u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hdr, total_tiles * sizeof(GpuWarpTileHeader)));
    FQ4_CUDA_TRY(cudaMalloc(&d_words, total_tiles * GPU_DF4_MAX_TILE_WORDS * 4u));

    FQ4_CUDA_TRY(cudaMemcpy(d_p, h_packed_e2m1, p_b, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_s, h_scales_ue4m3, s_b, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_ec, h_e2m1_lsb, 225u * 2u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_el, h_e2m1_len, 225u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_sc, h_sc_lsb, 256u * 2u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_sl, h_sc_len, 256u, cudaMemcpyHostToDevice));

    kernel_exact_df4_row_bases<<<dim3(N, B_E), 32>>>(d_s, d_rb, B_E, N, K);
    kernel_pack_dfloat4_warp_tiles<<<dim3((tiles_per_e + 1u) / 2u, B_E), 64>>>(
        d_p, d_s, d_rb, d_ec, d_el, d_sc, d_sl, d_hdr, d_words, B_E, N, K, tile_k);

    FQ4_CUDA_TRY(cudaMemcpy(h_row_bases, d_rb, static_cast<size_t>(B_E) * N, cudaMemcpyDeviceToHost));
    FQ4_CUDA_TRY(cudaMemcpy(h_tile_headers, d_hdr, total_tiles * sizeof(GpuWarpTileHeader), cudaMemcpyDeviceToHost));
    FQ4_CUDA_TRY(cudaMemcpy(h_tile_words, d_words, total_tiles * GPU_DF4_MAX_TILE_WORDS * 4u, cudaMemcpyDeviceToHost));

    cudaFree(d_p); cudaFree(d_s); cudaFree(d_rb);
    cudaFree(d_ec); cudaFree(d_el); cudaFree(d_sc); cudaFree(d_sl);
    cudaFree(d_hdr); cudaFree(d_words);
    return 0;
}

namespace fq4_enc {

__device__ __forceinline__ float fp8_e4m3fn_to_f32_dev(uint8_t b) {
    const uint8_t m = b & 0x7Fu;
    if (m == 0x7Fu) return 0.0f; // E4M3FN NaN guard
    const float mag = ue4m3_to_f32_dev(m);
    return ((b & 0x80u) != 0u) ? -mag : mag;
}

// Dequantize `[128, 128]` block-scaled `F8_E4M3` (`GLM-5.3-Flash` `288` routed experts) + apply `Q_in` (`H_128` along K)
__global__ void kernel_dequant_fp8_blk128_qin(
    const uint8_t*  __restrict__ w_fp8,         // [B_E, N, K]
    const float*    __restrict__ s_inv,         // [B_E, N / 128, K / 128]
    const uint32_t* __restrict__ q_in_signs_u32,// [K / 32]
    float*          __restrict__ out_mat,       // [B_E, N, K]
    uint32_t N, uint32_t K
) {
    // Grid: (K / 128, N, B_E), Block: 32 threads (1 warp = 128 cols = 1 FP8 scale block!)
    const uint32_t lane = threadIdx.x;
    const uint32_t k_blk_idx = blockIdx.x;
    const uint32_t k_blk = k_blk_idx * 128u;
    const uint32_t row = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    if (row >= N || k_blk >= K) return;

    const uint32_t n_blks = N >> 7;
    const uint32_t k_blks = K >> 7;
    const uint8_t* ew = w_fp8 + (static_cast<size_t>(b_e) * N + row) * K;
    const float scale = s_inv[(static_cast<size_t>(b_e) * n_blks + (row >> 7)) * k_blks + k_blk_idx];
    const uint32_t col = k_blk + lane * 4u;

    const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(ew + col);
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c = col + j;
        const uint8_t fb = static_cast<uint8_t>((raw4 >> (j * 8)) & 0xFFu);
        float x = fp8_e4m3fn_to_f32_dev(fb) * scale;
        if (q_in_signs_u32 != nullptr) {
            const uint32_t sw = q_in_signs_u32[c >> 5];
            if ((sw >> (c & 31u)) & 1u) x = -x;
        }
        v[j] = x;
    }
    warp_fwht128_f32x4(v, lane);

    float* dst = out_mat + (static_cast<size_t>(b_e) * N + row) * K + col;
    dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
}

} // namespace fq4_enc

extern "C" int fq4_gpu_encode_dfloat4_fp8_blk128(
    const uint8_t*  h_w_fp8,           // [E, N, K]
    const float*    h_scale_inv,       // [E, N/128, K/128]
    const uint32_t* h_q_in_signs,      // [K / 32]
    const uint32_t* h_q_out_signs,     // [N / 32]
    uint8_t*        h_out_packed_e2m1, // out [E, N, K/2]
    uint8_t*        h_out_scales_ue4m3,// out [E, N, K/16]
    float*          h_tensor_scales,   // out [E]
    double*         h_stats_out,       // out [2]: [sum_norm_w2, sum_final_err2]
    uint32_t E, uint32_t N, uint32_t K,
    float k_div, float lam_rel, float vp_blend
) {
    using namespace fq4_enc;
    const uint32_t B_E = 32u;
    const size_t NK = static_cast<size_t>(N) * K;
    const size_t fp8_b = NK;
    const size_t sinv_elems = static_cast<size_t>(N >> 7) * (K >> 7);
    const size_t w_b = static_cast<size_t>(N) * (K >> 1);
    const size_t sc16_b = static_cast<size_t>(N) * (K >> 4);

    uint8_t *d_w, *d_row_modes, *d_out_p, *d_out_sc;
    uint32_t *d_qin, *d_qout;
    float *d_sinv, *d_mat, *d_wtilde, *d_amax, *d_tsc;
    double *d_nw2, *d_dwq, *d_dqq, *d_esq;

    FQ4_CUDA_TRY(cudaMalloc(&d_w, B_E * fp8_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_sinv, B_E * sinv_elems * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qin, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qout, (N >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_mat, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_wtilde, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_row_modes, static_cast<size_t>(B_E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_p, B_E * w_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_sc, B_E * sc16_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_amax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tsc, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_nw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dwq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dqq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_esq, B_E * 8u));

    FQ4_CUDA_TRY(cudaMemcpy(d_qin, h_q_in_signs, (K >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_qout, h_q_out_signs, (N >> 5) * 4u, cudaMemcpyHostToDevice));

    double total_nw2 = 0.0, total_err2 = 0.0;
    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_w, h_w_fp8 + static_cast<size_t>(e0) * fp8_b, cur * fp8_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_sinv, h_scale_inv + static_cast<size_t>(e0) * sinv_elems, cur * sinv_elems * 4u, cudaMemcpyHostToDevice));

        kernel_dequant_fp8_blk128_qin<<<dim3(K / 128u, N, cur), 32>>>(d_w, d_sinv, d_qin, d_mat, N, K);
        kernel_apply_qout_and_accum_clusters<<<dim3(K, N / 128u, cur), 32>>>(d_mat, d_qout, nullptr, nullptr, N, K);

        FQ4_CUDA_TRY(cudaMemset(d_amax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_nw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dwq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dqq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_esq, 0, cur * 8u));

        kernel_stats_amax_sq<<<dim3(256, cur), 256>>>(d_mat, d_amax, d_nw2, cur, NK);
        kernel_df4_row_modes<<<dim3(N, cur), 32>>>(d_mat, d_amax, d_row_modes, k_div, cur, N, K);
        kernel_df4_ecsq_quantize_batch<<<dim3(((K >> 4) + 127) / 128, N, cur), 128>>>(
            d_mat, d_amax, d_nw2, d_row_modes, d_out_p, d_out_sc, d_wtilde, k_div, lam_rel, cur, N, K);
        kernel_rayleigh_accum<<<dim3(256, cur), 256>>>(d_mat, d_wtilde, d_dwq, d_dqq, cur, NK);
        kernel_df4_finalize_scale_and_err<<<dim3(256, cur), 256>>>(
            d_mat, d_wtilde, d_nw2, d_dwq, d_dqq, d_amax, d_tsc, d_esq, vp_blend, cur, NK);

        FQ4_CUDA_TRY(cudaMemcpy(h_out_packed_e2m1 + static_cast<size_t>(e0) * w_b, d_out_p, cur * w_b, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_out_scales_ue4m3 + static_cast<size_t>(e0) * sc16_b, d_out_sc, cur * sc16_b, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_tensor_scales + e0, d_tsc, cur * 4u, cudaMemcpyDeviceToHost));

        std::vector<double> h_nw(cur), h_es(cur);
        FQ4_CUDA_TRY(cudaMemcpy(h_nw.data(), d_nw2, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_es.data(), d_esq, cur * 8u, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < cur; ++i) {
            total_nw2 += h_nw[i];
            total_err2 += h_es[i];
        }
    }
    h_stats_out[0] = total_nw2;
    h_stats_out[1] = total_err2;

    cudaFree(d_w); cudaFree(d_sinv); cudaFree(d_qin); cudaFree(d_qout);
    cudaFree(d_mat); cudaFree(d_wtilde); cudaFree(d_row_modes);
    cudaFree(d_out_p); cudaFree(d_out_sc); cudaFree(d_amax); cudaFree(d_tsc);
    cudaFree(d_nw2); cudaFree(d_dwq); cudaFree(d_dqq); cudaFree(d_esq);
    return 0;
}

namespace fq4_enc {

__global__ void kernel_reconstruct_nvfp4_to_f32(
    const uint8_t* __restrict__ in_packed,  // [B_E, N, K/2]
    const uint8_t* __restrict__ in_scales,  // [B_E, N, K/16]
    const float*   __restrict__ in_tsc,     // [B_E]
    float*         __restrict__ out_w_rot,  // [B_E, N, K]
    uint32_t B_E, uint32_t N, uint32_t K
) {
    const uint32_t g16 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    const uint32_t n_g16 = K >> 4;
    if (b_e >= B_E || row >= N || g16 >= n_g16) return;

    const float alpha = in_tsc[b_e];
    const uint8_t sb = in_scales[(static_cast<size_t>(b_e) * N + row) * n_g16 + g16];
    const float es = alpha * ue4m3_to_f32_dev(sb);
    const uint8_t* sp = in_packed + (static_cast<size_t>(b_e) * N + row) * (K >> 1) + g16 * 8u;
    float* dst = out_w_rot + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint8_t b = sp[p];
        dst[2 * p]     = es * kE2m1Lut[b & 0x0Fu];
        dst[2 * p + 1] = es * kE2m1Lut[(b >> 4) & 0x0Fu];
    }
}

__global__ void kernel_df4_transcode_row_modes(
    const float*  __restrict__ w_rot,
    const float*  __restrict__ w_amax,
    const float*  __restrict__ in_tsc,
    uint8_t*      __restrict__ row_modes,
    float         k_div,
    uint32_t      B_E,
    uint32_t      N,
    uint32_t      K
) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E || row >= N) return;

    __shared__ uint32_t s_hist[128];
    for (uint32_t i = lane; i < 128u; i += 32u) s_hist[i] = 0u;
    __syncwarp();

    const float s2_base = fmaxf(in_tsc[b_e], fmaxf(12.0f * w_amax[b_e] / (448.0f * 6.0f), 1e-30f));
    const uint32_t n_g16 = K >> 4;
    const float* w_row = w_rot + (static_cast<size_t>(b_e) * N + row) * K;
    const float kd = fmaxf(k_div, 0.10f);

    for (uint32_t g16 = lane; g16 < n_g16; g16 += 32u) {
        float g_max = 0.0f, g_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = w_row[g16 * 16u + j];
            g_max = fmaxf(g_max, fabsf(v));
            g_sq += v * v;
        }
        if (g_max > 0.0f) {
            const float g_rms = sqrtf(g_sq * 0.0625f);
            const float target_s = fmaxf(g_rms / kd, g_max * (1.0f / 6.0f));
            uint32_t b = static_cast<uint32_t>(f32_to_ue4m3_dev(target_s / s2_base));
            if (b < 1u) b = 1u;
            if (b > 0x7Eu) b = 0x7Eu;
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncwarp();
    if (lane == 0u) {
        uint32_t best_c = 0u, best_b = 1u;
        for (uint32_t b = 1u; b <= 0x7Eu; ++b) {
            if (s_hist[b] > best_c) { best_c = s_hist[b]; best_b = b; }
        }
        row_modes[static_cast<size_t>(b_e) * N + row] = static_cast<uint8_t>(best_b);
    }
}

__global__ void kernel_df4_pair_rdo_transcode_batch(
    const float*   __restrict__ w_rot,      // [B_E, N, K]
    const float*   __restrict__ w_amax,     // [B_E]
    const uint8_t* __restrict__ in_scales,  // [B_E, N, K/16]
    const float*   __restrict__ in_tsc,     // [B_E]
    const double*  __restrict__ norm_w2,    // [B_E]
    const uint8_t* __restrict__ row_modes,  // [B_E, N]
    const float*   __restrict__ pair_bits,  // [225]
    const float*   __restrict__ sc_bits,    // [256]
    uint8_t*       __restrict__ out_packed, // [B_E, N, K/2]
    uint8_t*       __restrict__ out_scales, // [B_E, N, K/16]
    float*         __restrict__ w_tilde,    // [B_E, N, K]
    float          k_div,
    float          lam_rel,
    uint32_t       B_E,
    uint32_t       N,
    uint32_t       K
) {
    __shared__ float s_pbits[225];
    __shared__ float s_sbits[256];
    for (uint32_t i = threadIdx.x; i < 225u; i += blockDim.x) s_pbits[i] = pair_bits[i];
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) s_sbits[i] = sc_bits[i];
    __syncthreads();

    const uint32_t g16 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    const uint32_t n_g16 = K >> 4;
    if (b_e >= B_E || row >= N || g16 >= n_g16) return;

    const size_t NK = static_cast<size_t>(N) * K;
    const float s2_base = fmaxf(in_tsc[b_e], fmaxf(12.0f * w_amax[b_e] / (448.0f * 6.0f), 1e-30f));
    const float sigma2 = static_cast<float>(norm_w2[b_e] / static_cast<double>(NK));
    const float lam = fmaxf(lam_rel, 0.0f) * sigma2;
    const float lam_sc = fmaxf(lam, 0.25f * sigma2);
    const uint8_t mode_b = row_modes[static_cast<size_t>(b_e) * N + row];

    const float* src = w_rot + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
    float w[16];
    float g_max = 0.0f, g_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float v = src[j];
        w[j] = v;
        g_max = fmaxf(g_max, fabsf(v));
        g_sq += v * v;
    }

    if (g_max == 0.0f) {
        out_scales[(static_cast<size_t>(b_e) * N + row) * n_g16 + g16] = mode_b;
        uint8_t* pd = out_packed + (static_cast<size_t>(b_e) * N + row) * (K >> 1) + g16 * 8u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) pd[j] = 0u;
        float* wt = w_tilde + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) wt[j] = 0.0f;
        return;
    }

    const float g_rms = sqrtf(g_sq * 0.0625f);
    const float target_s = fmaxf(g_rms / fmaxf(k_div, 0.10f), g_max * (1.0f / 6.0f));
    const int sb_init = static_cast<int>(f32_to_ue4m3_dev(target_s / s2_base));

    uint8_t cands[7];
    int n_cands = 0;
    auto push_cand = [&](int cb) {
        if (cb < 1) cb = 1;
        if (cb > 0x7E) cb = 0x7E;
        const uint8_t u = static_cast<uint8_t>(cb);
        for (int i = 0; i < n_cands; ++i) if (cands[i] == u) return;
        cands[n_cands++] = u;
    };
    const float es_mode = s2_base * ue4m3_to_f32_dev(mode_b);
    if (mode_b > 0u) push_cand(static_cast<int>(mode_b));
    if (g_max > 5.25f * es_mode) {
        push_cand(sb_init);
        push_cand(sb_init + 1);
        push_cand(sb_init + 2);
    }

    float best_j = g_sq + lam_sc * s_sbits[0] + lam * (8.0f * s_pbits[0]);
    uint8_t best_sb = mode_b;
    uint8_t best_nibs[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    for (int ci = 0; ci < n_cands; ++ci) {
        const uint8_t cb = cands[ci];
        const float es = s2_base * ue4m3_to_f32_dev(cb);
        if (!(es > 0.0f)) continue;
        const float inv_es = 1.0f / es;
        const uint8_t ds = static_cast<uint8_t>(cb - mode_b);
        float tot_j = lam_sc * s_sbits[ds];
        uint8_t cur_nibs[16];
        bool any_nz = false;

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float w0 = w[2 * p];
            const float w1 = w[2 * p + 1];
            const uint8_t nib0 = f32_to_e2m1_nib(w0 * inv_es);
            const uint8_t nib1 = f32_to_e2m1_nib(w1 * inv_es);
            const uint8_t sg0 = nib0 & 8u;
            const uint8_t sg1 = nib1 & 8u;
            const uint8_t m0 = nib0 & 7u;
            const uint8_t m1 = nib1 & 7u;

            uint8_t m0_list[3];
            int n0_cnt = 0;
            m0_list[n0_cnt++] = 0u;
            if (m0 > 1u) m0_list[n0_cnt++] = static_cast<uint8_t>(m0 - 1u);
            if (m0 > 0u) m0_list[n0_cnt++] = m0;

            uint8_t m1_list[3];
            int n1_cnt = 0;
            m1_list[n1_cnt++] = 0u;
            if (m1 > 1u) m1_list[n1_cnt++] = static_cast<uint8_t>(m1 - 1u);
            if (m1 > 0u) m1_list[n1_cnt++] = m1;

            float best_pj = 1e38f;
            uint8_t bp0 = 0u, bp1 = 0u;
            for (int i0 = 0; i0 < n0_cnt; ++i0) {
                const uint8_t c0 = m0_list[i0];
                const uint8_t cn0 = (c0 == 0u) ? 0u : static_cast<uint8_t>(sg0 | c0);
                const float d0 = w0 - es * kE2m1Lut[cn0];
                const float d0_sq = d0 * d0;
                for (int i1 = 0; i1 < n1_cnt; ++i1) {
                    const uint8_t c1 = m1_list[i1];
                    const uint8_t cn1 = (c1 == 0u) ? 0u : static_cast<uint8_t>(sg1 | c1);
                    const float d1 = w1 - es * kE2m1Lut[cn1];
                    const uint8_t sym = pack_e2m1_pair_sym_dev(static_cast<uint8_t>(cn0 | (cn1 << 4)));
                    const float pj = d0_sq + d1 * d1 + lam * s_pbits[sym];
                    if (pj < best_pj) {
                        best_pj = pj;
                        bp0 = cn0;
                        bp1 = cn1;
                    }
                }
            }
            cur_nibs[2 * p]     = bp0;
            cur_nibs[2 * p + 1] = bp1;
            tot_j += best_pj;
            if ((bp0 | bp1) != 0u) any_nz = true;
        }
        if (tot_j < best_j) {
            best_j = tot_j;
            best_sb = any_nz ? cb : mode_b;
            #pragma unroll
            for (int j = 0; j < 16; ++j) best_nibs[j] = cur_nibs[j];
        }
    }

    out_scales[(static_cast<size_t>(b_e) * N + row) * n_g16 + g16] = best_sb;
    uint8_t* pd = out_packed + (static_cast<size_t>(b_e) * N + row) * (K >> 1) + g16 * 8u;
    float* wt = w_tilde + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
    const float sb_val = ue4m3_to_f32_dev(best_sb);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t n0 = best_nibs[2 * j];
        const uint8_t n1 = best_nibs[2 * j + 1];
        pd[j] = static_cast<uint8_t>(n0 | (n1 << 4));
        wt[2 * j]     = (n0 == 0u) ? 0.0f : (sb_val * kE2m1Lut[n0]);
        wt[2 * j + 1] = (n1 == 0u) ? 0.0f : (sb_val * kE2m1Lut[n1]);
    }
}

__global__ void kernel_df4_finalize_transcode_scale(
    const float*  __restrict__ w_rot,
    const float*  __restrict__ w_tilde,
    const double* __restrict__ norm_w2,
    const double* __restrict__ dot_wq,
    const double* __restrict__ dot_qq,
    const float*  __restrict__ in_tsc,
    float*        __restrict__ out_tsc,
    double*       __restrict__ err_sq,
    float         vp_blend,
    uint32_t      B_E,
    size_t        NK
) {
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E) return;
    const double dqq = dot_qq[b_e];
    const double dwq = dot_wq[b_e];
    const double nw2 = norm_w2[b_e];
    float alpha = in_tsc[b_e];
    if (dqq > 1e-30 && dwq > 0.0) {
        const double a_mmse = dwq / dqq;
        const double a_vp = sqrt(nw2 / dqq);
        alpha = static_cast<float>((1.0 - static_cast<double>(vp_blend)) * a_mmse + static_cast<double>(vp_blend) * a_vp);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) out_tsc[b_e] = alpha;

    const float* wr = w_rot   + static_cast<size_t>(b_e) * NK;
    const float* wt = w_tilde + static_cast<size_t>(b_e) * NK;
    double sq = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < NK; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const double diff = static_cast<double>(wr[i]) - static_cast<double>(alpha) * static_cast<double>(wt[i]);
        sq += diff * diff;
    }
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
    if ((threadIdx.x & 31u) == 0u) atomicAdd(err_sq + b_e, sq);
}

} // namespace fq4_enc

extern "C" int fq4_gpu_rdo_transcode_dfloat4(
    const uint8_t* h_in_packed_e2m1,   // [E, N, K/2]
    const uint8_t* h_in_scales_ue4m3,  // [E, N, K/16]
    const float*   h_in_tensor_scales, // [E]
    const float*   h_pair_bits,        // [225]
    const float*   h_sc_bits,          // [256]
    uint8_t*       h_out_packed_e2m1,  // out [E, N, K/2]
    uint8_t*       h_out_scales_ue4m3, // out [E, N, K/16]
    float*         h_out_tensor_scales,// out [E]
    double*        h_stats_out,        // out [2]: [sum_norm_w2, sum_final_err2]
    uint32_t E, uint32_t N, uint32_t K,
    float k_div, float lam_rel, float vp_blend
) {
    using namespace fq4_enc;
    const uint32_t B_E = 32u;
    const size_t NK = static_cast<size_t>(N) * K;
    const size_t w_b = static_cast<size_t>(N) * (K >> 1);
    const size_t sc16_b = static_cast<size_t>(N) * (K >> 4);

    uint8_t *d_in_p, *d_in_sc, *d_row_modes, *d_out_p, *d_out_sc;
    float *d_in_tsc, *d_pbits, *d_sbits, *d_mat, *d_wtilde, *d_amax, *d_out_tsc;
    double *d_nw2, *d_dwq, *d_dqq, *d_esq;

    FQ4_CUDA_TRY(cudaMalloc(&d_in_p, B_E * w_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_in_sc, B_E * sc16_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_in_tsc, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_pbits, 225u * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_sbits, 256u * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_mat, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_wtilde, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_row_modes, static_cast<size_t>(B_E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_p, B_E * w_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_sc, B_E * sc16_b));
    FQ4_CUDA_TRY(cudaMalloc(&d_amax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_tsc, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_nw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dwq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dqq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_esq, B_E * 8u));

    FQ4_CUDA_TRY(cudaMemcpy(d_pbits, h_pair_bits, 225u * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_sbits, h_sc_bits, 256u * 4u, cudaMemcpyHostToDevice));

    double total_nw2 = 0.0, total_err2 = 0.0;
    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_in_p, h_in_packed_e2m1 + static_cast<size_t>(e0) * w_b, cur * w_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_in_sc, h_in_scales_ue4m3 + static_cast<size_t>(e0) * sc16_b, cur * sc16_b, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_in_tsc, h_in_tensor_scales + e0, cur * 4u, cudaMemcpyHostToDevice));

        kernel_reconstruct_nvfp4_to_f32<<<dim3(((K >> 4) + 127u) / 128u, N, cur), 128>>>(
            d_in_p, d_in_sc, d_in_tsc, d_mat, cur, N, K);

        FQ4_CUDA_TRY(cudaMemset(d_amax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_nw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dwq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dqq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_esq, 0, cur * 8u));

        kernel_stats_amax_sq<<<dim3(256, cur), 256>>>(d_mat, d_amax, d_nw2, cur, NK);
        kernel_df4_transcode_row_modes<<<dim3(N, cur), 32>>>(d_mat, d_amax, d_in_tsc, d_row_modes, k_div, cur, N, K);
        kernel_df4_pair_rdo_transcode_batch<<<dim3(((K >> 4) + 127u) / 128u, N, cur), 128>>>(
            d_mat, d_amax, d_in_sc, d_in_tsc, d_nw2, d_row_modes, d_pbits, d_sbits,
            d_out_p, d_out_sc, d_wtilde, k_div, lam_rel, cur, N, K);
        kernel_rayleigh_accum<<<dim3(256, cur), 256>>>(d_mat, d_wtilde, d_dwq, d_dqq, cur, NK);
        kernel_df4_finalize_transcode_scale<<<dim3(256, cur), 256>>>(
            d_mat, d_wtilde, d_nw2, d_dwq, d_dqq, d_in_tsc, d_out_tsc, d_esq, vp_blend, cur, NK);

        FQ4_CUDA_TRY(cudaMemcpy(h_out_packed_e2m1 + static_cast<size_t>(e0) * w_b, d_out_p, cur * w_b, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_out_scales_ue4m3 + static_cast<size_t>(e0) * sc16_b, d_out_sc, cur * sc16_b, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_out_tensor_scales + e0, d_out_tsc, cur * 4u, cudaMemcpyDeviceToHost));

        std::vector<double> h_nw(cur), h_es(cur);
        FQ4_CUDA_TRY(cudaMemcpy(h_nw.data(), d_nw2, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_es.data(), d_esq, cur * 8u, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < cur; ++i) {
            total_nw2 += h_nw[i];
            total_err2 += h_es[i];
        }
    }
    h_stats_out[0] = total_nw2;
    h_stats_out[1] = total_err2;

    cudaFree(d_in_p); cudaFree(d_in_sc); cudaFree(d_in_tsc);
    cudaFree(d_pbits); cudaFree(d_sbits);
    cudaFree(d_mat); cudaFree(d_wtilde); cudaFree(d_row_modes);
    cudaFree(d_out_p); cudaFree(d_out_sc); cudaFree(d_amax); cudaFree(d_out_tsc);
    cudaFree(d_nw2); cudaFree(d_dwq); cudaFree(d_dqq); cudaFree(d_esq);
    return 0;
}

namespace fq4_enc {

__device__ __forceinline__ uint32_t peek32_smem_enc(const uint32_t* s_words, uint32_t bit_cursor) {
    const uint32_t w_idx = bit_cursor >> 5;
    return __funnelshift_r(s_words[w_idx], s_words[w_idx + 1u], bit_cursor);
}

// Bit-exact GPU mirror of `kernel_pack_dfloat4_warp_tiles`: unpacks all 288 experts of a projection
// in ~15 ms straight back to `(packed_e2m1 [E, N, K/2], scales_ue4m3 [E, N, K/16])`.
__global__ __launch_bounds__(64, 2)
void kernel_unpack_dfloat4_warp_tiles(
    const uint32_t*          __restrict__ bundles_u32,        // flat layer `expert_bundles_u32`
    const uint64_t*          __restrict__ expert_base_words,  // [E] word start of this projection per expert
    const uint8_t*           __restrict__ row_bases,          // [E, N]
    const GpuWarpTileHeader* __restrict__ tile_headers,       // [E, tiles_per_e]
    const uint16_t*          __restrict__ e2m1_lut,           // [2048]
    const uint16_t*          __restrict__ scale_lut,          // [1024]
    uint8_t*                 __restrict__ out_packed_e2m1,    // [E, N, K/2]
    uint8_t*                 __restrict__ out_scales_ue4m3,   // [E, N, K/16]
    uint32_t E, uint32_t N, uint32_t K, uint32_t tile_k
) {
    __shared__ uint16_t s_e2m1_lut[2048];
    __shared__ uint16_t s_scale_lut[1024];
    __shared__ uint32_t s_tile_words[2][GPU_DF4_MAX_TILE_WORDS + 4u];

    const uint32_t tid_cta = threadIdx.x;
    for (uint32_t i = tid_cta; i < 2048u; i += 64u) s_e2m1_lut[i] = e2m1_lut[i];
    for (uint32_t i = tid_cta; i < 1024u; i += 64u) s_scale_lut[i] = scale_lut[i];
    __syncthreads();

    const uint32_t warp_id = tid_cta >> 5;
    const uint32_t lane = tid_cta & 31u;
    const uint32_t n_tiles = N / 16u;
    const uint32_t k_tiles = (K + tile_k - 1u) / tile_k;
    const uint32_t tiles_per_e = n_tiles * k_tiles;
    const uint32_t tile_in_e = blockIdx.x * 2u + warp_id;
    const uint32_t e = blockIdx.y;
    if (e >= E || tile_in_e >= tiles_per_e) return;

    const GpuWarpTileHeader hdr = tile_headers[static_cast<size_t>(e) * tiles_per_e + tile_in_e];
    const uint32_t wc = hdr.word_count;
    const uint32_t* g_src = bundles_u32 + expert_base_words[e] + hdr.word_offset;
    for (uint32_t wi = lane; wi < wc; wi += 32u) {
        s_tile_words[warp_id][wi] = g_src[wi];
    }
    if (lane < 4u) {
        s_tile_words[warp_id][wc + lane] = 0u;
    }
    __syncwarp();

    const uint32_t nt_idx = tile_in_e / k_tiles;
    const uint32_t kt_idx = tile_in_e % k_tiles;
    const uint32_t warp_n = nt_idx * 16u;
    const uint32_t k_base = kt_idx * tile_k;
    const uint32_t ks_count = hdr.k_steps;

    const uint32_t half_K = K >> 1;
    const uint32_t num_groups = K >> 4;
    uint8_t* exp_p = out_packed_e2m1  + static_cast<size_t>(e) * N * half_K;
    uint8_t* exp_s = out_scales_ue4m3 + static_cast<size_t>(e) * N * num_groups;
    const uint8_t* exp_rb = row_bases + static_cast<size_t>(e) * N;

    const uint32_t group_id = lane >> 2;
    const uint32_t tid = lane & 3u;
    const uint32_t r0 = warp_n + group_id;
    const uint32_t r1 = r0 + 8u;
    const uint8_t rb0 = (r0 < N) ? exp_rb[r0] : 0u;
    const uint8_t rb1 = (r1 < N) ? exp_rb[r1] : 0u;

    uint32_t bit_cursor = static_cast<uint32_t>(hdr.lane_byte_offsets[lane]) * 8u;
    const uint32_t* sw = s_tile_words[warp_id];

    for (uint32_t ks_sub = 0u; ks_sub < ks_count; ks_sub += 4u) {
        const uint32_t sub_steps = ((ks_count - ks_sub) < 4u) ? (ks_count - ks_sub) : 4u;
        if (tid < sub_steps) {
            const uint32_t g_base = (k_base >> 4) + (ks_sub + tid) * 4u;
            const uint32_t rows2[2] = {r0, r1};
            const uint8_t  rbs2[2]  = {rb0, rb1};
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const uint32_t row = rows2[ri];
                const uint8_t r_base = rbs2[ri];
                #pragma unroll
                for (uint32_t g_off = 0u; g_off < 4u; ++g_off) {
                    const uint32_t win = peek32_smem_enc(sw, bit_cursor);
                    const uint32_t entry = s_scale_lut[win & 0x3FFu];
                    bit_cursor += (entry >> 8);
                    const uint8_t sb = static_cast<uint8_t>(r_base + (entry & 0xFFu)) & 0x7Fu;
                    const uint32_t g = g_base + g_off;
                    if (row < N && g < num_groups) {
                        exp_s[static_cast<size_t>(row) * num_groups + g] = sb;
                    }
                }
            }
        }

        for (uint32_t ks_local = 0u; ks_local < sub_steps; ++ks_local) {
            const uint32_t kb = k_base + (ks_sub + ks_local) * 64u;
            const uint32_t rows2[2] = {r0, r1};
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const uint32_t row = rows2[ri];
                #pragma unroll
                for (uint32_t half = 0u; half <= 32u; half += 32u) {
                    const uint32_t col_byte_base = ((kb + half) >> 1) + tid * 4u;
                    #pragma unroll
                    for (uint32_t b_off = 0u; b_off < 4u; ++b_off) {
                        const uint32_t win = peek32_smem_enc(sw, bit_cursor);
                        const uint32_t entry = s_e2m1_lut[win & 0x7FFu];
                        bit_cursor += (entry >> 8);
                        const uint8_t raw = static_cast<uint8_t>(entry & 0xFFu);
                        const uint32_t cb = col_byte_base + b_off;
                        if (row < N && cb < half_K) {
                            exp_p[static_cast<size_t>(row) * half_K + cb] = raw;
                        }
                    }
                }
            }
        }
    }
}

} // namespace fq4_enc

extern "C" int fq4_gpu_unpack_dfloat4_batch(
    const uint32_t* h_bundles_u32,
    size_t          bundles_word_len,
    const uint64_t* h_expert_base_words, // [E]
    const uint8_t*  h_row_bases,         // [E, N]
    const uint8_t*  h_tile_headers,      // [E, tiles_per_e, 72]
    const uint16_t* h_e2m1_lut,          // [2048]
    const uint16_t* h_scale_lut,         // [1024]
    uint8_t*        h_out_packed_e2m1,   // out [E, N, K/2]
    uint8_t*        h_out_scales_ue4m3,  // out [E, N, K/16]
    uint32_t E, uint32_t N, uint32_t K, uint32_t tile_k
) {
    using namespace fq4_enc;
    const uint32_t tiles_per_e = (N / 16u) * ((K + tile_k - 1u) / tile_k);
    const size_t hdr_bytes = static_cast<size_t>(E) * tiles_per_e * sizeof(GpuWarpTileHeader);
    const size_t p_bytes = static_cast<size_t>(E) * N * (K >> 1);
    const size_t s_bytes = static_cast<size_t>(E) * N * (K >> 4);

    uint32_t* d_bundles = nullptr;
    uint64_t* d_bases = nullptr;
    uint8_t *d_rb = nullptr, *d_p = nullptr, *d_s = nullptr;
    GpuWarpTileHeader* d_hdr = nullptr;
    uint16_t *d_elut = nullptr, *d_slut = nullptr;

    FQ4_CUDA_TRY(cudaMalloc(&d_bundles, bundles_word_len * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_bases, static_cast<size_t>(E) * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_rb, static_cast<size_t>(E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_hdr, hdr_bytes));
    FQ4_CUDA_TRY(cudaMalloc(&d_elut, 2048u * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_slut, 1024u * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_p, p_bytes));
    FQ4_CUDA_TRY(cudaMalloc(&d_s, s_bytes));

    FQ4_CUDA_TRY(cudaMemcpy(d_bundles, h_bundles_u32, bundles_word_len * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_bases, h_expert_base_words, static_cast<size_t>(E) * 8u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_rb, h_row_bases, static_cast<size_t>(E) * N, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hdr, h_tile_headers, hdr_bytes, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_elut, h_e2m1_lut, 2048u * 2u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_slut, h_scale_lut, 1024u * 2u, cudaMemcpyHostToDevice));

    kernel_unpack_dfloat4_warp_tiles<<<dim3((tiles_per_e + 1u) / 2u, E), 64>>>(
        d_bundles, d_bases, d_rb, d_hdr, d_elut, d_slut, d_p, d_s, E, N, K, tile_k);
    FQ4_CUDA_TRY(cudaGetLastError());

    FQ4_CUDA_TRY(cudaMemcpy(h_out_packed_e2m1, d_p, p_bytes, cudaMemcpyDeviceToHost));
    FQ4_CUDA_TRY(cudaMemcpy(h_out_scales_ue4m3, d_s, s_bytes, cudaMemcpyDeviceToHost));

    cudaFree(d_bundles); cudaFree(d_bases); cudaFree(d_rb); cudaFree(d_hdr);
    cudaFree(d_elut); cudaFree(d_slut); cudaFree(d_p); cudaFree(d_s);
    return 0;
}

// ============================================================================
// Fixed-Rate `2.250 bpw` Gosset `E8-16` (`C_65536`) + 4-Bit Per-16 `UE4M3` GPU Encoder & Swizzler
// Supports both Round-to-Nearest AND Second-Order `128x128` Hadamard-Space `Block-LDLQ` (`imatrix`)
// + Hessian-Weighted Rayleigh Rescaling. Matches `fq4_e8f16_moe_sm121` bit-for-bit.
// ============================================================================
namespace fq4_enc {

__device__ __forceinline__ uint8_t d4_nib_to_ue4m3_enc(uint32_t nib, int32_t r_base) {
    int32_t off;
    if (nib >= 2u && nib <= 12u) {
        off = static_cast<int32_t>(nib) - 8;
    } else if (nib == 0u) {
        off = -10;
    } else if (nib == 1u) {
        off = -8;
    } else if (nib == 13u) {
        off = 6;
    } else if (nib == 14u) {
        off = 8;
    } else {
        off = 11;
    }
    int32_t b = r_base + off;
    if (b < 1) b = 1;
    if (b > 0x7E) b = 0x7E;
    return static_cast<uint8_t>(b);
}

// Shell-5 centered modal `UE4M3` byte per row (`||x||^2 ~ 7..10` where `C_65536` is densest!).
__global__ void kernel_compute_row_modes_e8f16(
    const float* __restrict__ target_mat, // [B_E, N, K]
    const float* __restrict__ t_amax,     // [B_E]
    uint8_t*     __restrict__ row_modes,  // [B_E, N]
    uint32_t B_E, uint32_t N, uint32_t K
) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E || row >= N) return;

    __shared__ uint32_t s_hist[256];
    for (uint32_t i = lane; i < 256u; i += 32u) s_hist[i] = 0u;
    __syncwarp();

    const float alpha_init = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const uint32_t n_g16 = K >> 4;
    const float* w_row = target_mat + (static_cast<size_t>(b_e) * N + row) * K;

    for (uint32_t g16 = lane; g16 < n_g16; g16 += 32u) {
        float g_max = 0.0f, g_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = w_row[g16 * 16u + j];
            g_max = fmaxf(g_max, fabsf(v));
            g_sq += v * v;
        }
        if (g_max > 0.0f) {
            const float est = fmaxf(sqrtf(g_sq) / 3.85f, g_max / 2.95f) / alpha_init;
            uint32_t b = static_cast<uint32_t>(f32_to_ue4m3_dev(est));
            if (b < 1u) b = 1u;
            if (b > 0x7Eu) b = 0x7Eu;
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncwarp();
    if (lane == 0u) {
        uint32_t best_c = 0u, best_b = 1u;
        for (uint32_t b = 1u; b <= 0x7Eu; ++b) {
            if (s_hist[b] > best_c) { best_c = s_hist[b]; best_b = b; }
        }
        row_modes[static_cast<size_t>(b_e) * N + row] = static_cast<uint8_t>(best_b);
    }
}

__device__ __forceinline__ uint32_t ut128_idx(uint32_t r_u, uint32_t c_u) {
    return ((r_u * (255u - r_u)) >> 1) + c_u;
}

__device__ __forceinline__ void solve_right_unit_upper_8(
    float (&delta)[8],
    const __half* s_U,
    uint32_t c_base
) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = delta[j];
        #pragma unroll
        for (int m = 0; m < j; ++m) {
            v -= delta[m] * __half2float(s_U[ut128_idx(c_base + m, c_base + j)]);
        }
        delta[j] = v;
    }
}

// Second-Order `128x128` Hadamard-Space `Block-LDLQ` (`QuIP#`/`GPTQ` Error Feedback) GPU Quantizer:
//   - Grid: `(ceil(N / 32), K / 128, B_E)`, Block: `32` threads (`1` warp = `32` rows of 1 `128`-col block!)
//   - `s_U [8256]` (`16.1 KB` FP16 packed upper-unitriangular `U` from `H_blk = U D U^T`) +
//     `s_hdiag [128]` (`0.5 KB`) + `s_fb [32][132]` (`16.5 KB` bank-conflict-free error feedback) = `33.1 KB` smem (`0` spills!)
__global__ __launch_bounds__(32, 1)
void kernel_e8f16_ldlq_quantize_batch(
    const float*    __restrict__ target_mat,   // [B_E, N, K]
    const float*    __restrict__ t_amax,       // [B_E]
    const uint8_t*  __restrict__ row_modes,    // [B_E, N]
    const __half*   __restrict__ u_packed_f16, // [K / 128, 8256]
    const float*    __restrict__ h_diag_f32,   // [K]
    const uint32_t* __restrict__ hash_keys,    // [131072]
    const uint16_t* __restrict__ hash_codes,   // [131072]
    uint16_t*       __restrict__ out_codes,    // [B_E, N, K/8]
    uint8_t*        __restrict__ out_d4,       // [B_E, N, K/16]
    float*          __restrict__ w_tilde,      // [B_E, N, K]
    uint16_t zero_code,
    uint32_t B_E, uint32_t N, uint32_t K
) {
    __shared__ __half s_U[8256];
    __shared__ float  s_hd[128];
    __shared__ float  s_fb[32][132];

    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * 32u + lane;
    const uint32_t kb_idx = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    if (b_e >= B_E || (kb_idx * 128u) >= K) return;

    const __half* g_U = u_packed_f16 + static_cast<size_t>(kb_idx) * 8256u;
    for (uint32_t i = lane; i < 8256u; i += 32u) {
        s_U[i] = g_U[i];
    }
    for (uint32_t i = lane; i < 128u; i += 32u) {
        s_hd[i] = h_diag_f32[kb_idx * 128u + i];
    }
    for (uint32_t c = 0u; c < 128u; ++c) {
        s_fb[lane][c] = 0.0f;
    }
    __syncwarp();

    if (row >= N) return;

    const float alpha_init = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const int32_t mode_b = static_cast<int32_t>(row_modes[static_cast<size_t>(b_e) * N + row]);
    const uint32_t k_off = kb_idx * 128u;
    const uint32_t n_g16 = K >> 4;
    const uint32_t n_c8 = K >> 3;
    const float* w_blk = target_mat + (static_cast<size_t>(b_e) * N + row) * K + k_off;
    float* wt_blk = w_tilde + (static_cast<size_t>(b_e) * N + row) * K + k_off;
    uint16_t* oc_row = out_codes + (static_cast<size_t>(b_e) * N + row) * n_c8 + (k_off >> 3);
    uint8_t*  od_row = out_d4    + (static_cast<size_t>(b_e) * N + row) * n_g16 + (k_off >> 4);

    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t c_base = g * 16u;
        float w0[8], w1[8], delta0[8], s1_prior[8], hd0[8], hd1[8];
        float g_max = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w0[j] = w_blk[c_base + j];
            w1[j] = w_blk[c_base + 8u + j];
            delta0[j] = s_fb[lane][c_base + j];
            s1_prior[j] = s_fb[lane][c_base + 8u + j];
            hd0[j] = s_hd[c_base + j];
            hd1[j] = s_hd[c_base + 8u + j];
        }
        solve_right_unit_upper_8(delta0, s_U, c_base);

        float target0[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            target0[j] = w0[j] + delta0[j];
            g_max = fmaxf(g_max, fmaxf(fabsf(target0[j]), fabsf(w1[j] + s1_prior[j])));
        }

        if (g_max == 0.0f) {
            od_row[g] = 8u;
            oc_row[g * 2u] = zero_code;
            oc_row[g * 2u + 1u] = zero_code;
            #pragma unroll
            for (int j = 0; j < 16; ++j) wt_blk[c_base + j] = 0.0f;
            continue;
        }

        float best_loss = 1e30f;
        uint8_t best_nib = 8u;
        uint8_t best_b = d4_nib_to_ue4m3_enc(8u, mode_b);
        uint16_t best_c0 = zero_code, best_c1 = zero_code;
        float best_u0[8] = {0,0,0,0,0,0,0,0}, best_u1[8] = {0,0,0,0,0,0,0,0};
        uint8_t prev_b = 0xFFu;

        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            const uint8_t b = d4_nib_to_ue4m3_enc(nib, mode_b);
            if (b == prev_b) continue;
            prev_b = b;
            const float sb = ue4m3_to_f32_dev(b);
            const float eff_s = alpha_init * sb;
            if (!(eff_s > 0.0f)) continue;
            const float inv_s = 1.0f / eff_s;
            const float eff_s_sq = eff_s * eff_s;

            float x0[8], u0[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) x0[j] = target0[j] * inv_s;
            uint16_t c0;
            encode_conway_sloane_ec_dev(x0, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c0, u0);

            float e0[8], delta1[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                e0[j] = w0[j] - eff_s * u0[j];
                delta1[j] = s1_prior[j];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float ei = e0[i];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    delta1[j] = __fmaf_rn(ei, __half2float(s_U[ut128_idx(c_base + i, c_base + 8u + j)]), delta1[j]);
                }
            }
            solve_right_unit_upper_8(delta1, s_U, c_base + 8u);

            float target1[8], x1[8], u1[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                target1[j] = w1[j] + delta1[j];
                x1[j] = target1[j] * inv_s;
            }
            uint16_t c1;
            encode_conway_sloane_ec_dev(x1, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c1, u1);

            float loss = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float q0 = target0[j] - eff_s * u0[j];
                const float q1 = target1[j] - eff_s * u1[j];
                loss += hd0[j] * (q0 * q0) + hd1[j] * (q1 * q1);
            }
            if (loss < best_loss) {
                best_loss = loss;
                best_nib = static_cast<uint8_t>(nib);
                best_b = b;
                best_c0 = c0;
                best_c1 = c1;
                #pragma unroll
                for (int j = 0; j < 8; ++j) { best_u0[j] = u0[j]; best_u1[j] = u1[j]; }
            }
        }

        const float sb = ue4m3_to_f32_dev(best_b);
        const float best_eff_s = alpha_init * sb;
        od_row[g] = best_nib;
        oc_row[g * 2u] = best_c0;
        oc_row[g * 2u + 1u] = best_c1;

        float e16[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wt_blk[c_base + j]      = sb * best_u0[j];
            wt_blk[c_base + 8u + j] = sb * best_u1[j];
            e16[j]     = w0[j] - best_eff_s * best_u0[j];
            e16[8 + j] = w1[j] - best_eff_s * best_u1[j];
        }

        // Push causal error feedback into all remaining columns `(c_base + 16 .. 127)` of this 128-col Hadamard block!
        for (uint32_t col = c_base + 16u; col < 128u; ++col) {
            float acc = s_fb[lane][col];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc = __fmaf_rn(e16[i], __half2float(s_U[ut128_idx(c_base + i, col)]), acc);
            }
            s_fb[lane][col] = acc;
        }
    }
}

// Exhaustively searches all 16 hardware-exact `d4 in 0..15` scale nibbles around `row_modes[b_e, row]`
// and selects the minimum-distortion `(d4*, c0*, c1*)` tuple in `C_65536 x C_65536` (`lambda = 0`!).
__global__ void kernel_e8f16_quantize_batch(
    const float*    __restrict__ target_mat, // [B_E, N, K]
    const float*    __restrict__ t_amax,     // [B_E]
    const uint8_t*  __restrict__ row_modes,  // [B_E, N]
    const uint32_t* __restrict__ hash_keys,  // [131072]
    const uint16_t* __restrict__ hash_codes, // [131072]
    uint16_t*       __restrict__ out_codes,  // [B_E, N, K/8]
    uint8_t*        __restrict__ out_d4,     // [B_E, N, K/16] (values in 0..15)
    float*          __restrict__ w_tilde,    // [B_E, N, K]
    uint16_t zero_code,
    uint32_t B_E, uint32_t N, uint32_t K
) {
    const uint32_t g16 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    const uint32_t n_g16 = K >> 4;
    if (b_e >= B_E || row >= N || g16 >= n_g16) return;

    const float alpha_init = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const int32_t mode_b = static_cast<int32_t>(row_modes[static_cast<size_t>(b_e) * N + row]);
    const float* src = target_mat + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;

    float t0[8], t1[8];
    float g_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        t0[j] = src[j];
        t1[j] = src[8 + j];
        g_max = fmaxf(g_max, fmaxf(fabsf(t0[j]), fabsf(t1[j])));
    }

    if (g_max == 0.0f) {
        out_d4[(static_cast<size_t>(b_e) * N + row) * n_g16 + g16] = 8u; // off = 0 -> mode_b
        out_codes[(static_cast<size_t>(b_e) * N + row) * (K >> 3) + g16 * 2u] = zero_code;
        out_codes[(static_cast<size_t>(b_e) * N + row) * (K >> 3) + g16 * 2u + 1u] = zero_code;
        float* wt = w_tilde + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) wt[j] = 0.0f;
        return;
    }

    float best_dist = 1e30f;
    uint8_t best_nib = 8u;
    uint8_t best_b = d4_nib_to_ue4m3_enc(8u, mode_b);
    uint16_t best_c0 = zero_code, best_c1 = zero_code;
    float best_u0[8] = {0,0,0,0,0,0,0,0}, best_u1[8] = {0,0,0,0,0,0,0,0};
    uint8_t prev_b = 0xFFu;

    for (uint32_t nib = 0u; nib < 16u; ++nib) {
        const uint8_t b = d4_nib_to_ue4m3_enc(nib, mode_b);
        if (b == prev_b) continue;
        prev_b = b;
        const float sb = ue4m3_to_f32_dev(b);
        const float eff_s = alpha_init * sb;
        if (!(eff_s > 0.0f)) continue;
        const float inv_s = 1.0f / eff_s;
        const float eff_s_sq = eff_s * eff_s;

        float x0[8], x1[8], u0[8], u1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x0[j] = t0[j] * inv_s;
            x1[j] = t1[j] * inv_s;
        }
        uint16_t c0, c1;
        encode_conway_sloane_ec_dev(x0, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c0, u0);
        encode_conway_sloane_ec_dev(x1, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c1, u1);

        float dist = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float q0 = t0[j] - eff_s * u0[j];
            const float q1 = t1[j] - eff_s * u1[j];
            dist += q0 * q0 + q1 * q1;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_nib = static_cast<uint8_t>(nib);
            best_b = b;
            best_c0 = c0;
            best_c1 = c1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { best_u0[j] = u0[j]; best_u1[j] = u1[j]; }
        }
    }

    const float sb = ue4m3_to_f32_dev(best_b);
    out_d4[(static_cast<size_t>(b_e) * N + row) * n_g16 + g16] = best_nib;
    out_codes[(static_cast<size_t>(b_e) * N + row) * (K >> 3) + g16 * 2u] = best_c0;
    out_codes[(static_cast<size_t>(b_e) * N + row) * (K >> 3) + g16 * 2u + 1u] = best_c1;
    float* wt = w_tilde + (static_cast<size_t>(b_e) * N + row) * K + g16 * 16u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        wt[j]     = sb * best_u0[j];
        wt[8 + j] = sb * best_u1[j];
    }
}

__global__ void kernel_dot_pair_accum(
    const float* __restrict__ a_mat,
    const float* __restrict__ b_mat,
    double*      __restrict__ out_dot,
    uint32_t B_E, size_t NK
) {
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E) return;
    const float* a = a_mat + static_cast<size_t>(b_e) * NK;
    const float* b = b_mat + static_cast<size_t>(b_e) * NK;
    double s = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < NK; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    if ((threadIdx.x & 31u) == 0u) atomicAdd(out_dot + b_e, s);
}

// Multiplies `out_mat [cur, N, K]` = `in_mat [cur, N, K] @ diag_128(hess_blks [K/128, 128, 128])` via cuBLAS.
static int apply_block128_hessian(
    cublasHandle_t cublas,
    const float* d_in,       // [cur, N, K] row-major
    const float* d_hess_blk, // [K/128, 128, 128] symmetric
    float* d_out,            // [cur, N, K] row-major
    uint32_t cur, uint32_t N, uint32_t K
) {
    const uint32_t n_blks = K / 128u;
    const float alpha1 = 1.0f, beta0 = 0.0f;
    // For each expert `b_e`, in_blk is row-major [N, 128] with ld = K -> col-major [128, N] with ld = K!
    // We want out_blk^T [128, N] = H_blk [128, 128] @ in_blk^T [128, N] (strided across `n_blks` blocks!).
    for (uint32_t b_e = 0; b_e < cur; ++b_e) {
        const float* e_in = d_in + static_cast<size_t>(b_e) * N * K;
        float* e_out = d_out + static_cast<size_t>(b_e) * N * K;
        if (cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                128, N, 128, &alpha1,
                d_hess_blk, 128, 128LL * 128LL,
                e_in, K, 128LL,
                &beta0,
                e_out, K, 128LL,
                n_blks) != CUBLAS_STATUS_SUCCESS) return -61;
    }
    return 0;
}

// Warp-swizzles `[B_E, N, K/8]` E8 `u16` codes + `[B_E, N, K/16]` 4-bit scale deltas into the exact
// `[B_E, words_per_expert]` coalesced `[codes_u2 | d4_u32]` layout consumed by `fq4_e8f16_moe_sm121`.
__global__ void kernel_swizzle_e8f16_batch(
    const uint16_t* __restrict__ in_codes, // [B_E, N, K/8]
    const uint8_t*  __restrict__ in_d4,    // [B_E, N, K/16]
    uint32_t*       __restrict__ out_words,// [B_E, words_per_expert]
    uint16_t zero_code,
    uint32_t B_E, uint32_t N, uint32_t K
) {
    // Grid: (n_tiles, B_E), Block: 32 threads (1 warp = 1 16-row N-tile!)
    const uint32_t lane_id = threadIdx.x;
    const uint32_t nt_idx = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    const uint32_t padded_n = (N + 15u) & ~15u;
    const uint32_t n_tiles = padded_n / 16u;
    if (b_e >= B_E || nt_idx >= n_tiles) return;

    const uint32_t k_steps = K / 64u;
    const uint32_t k_quads = (k_steps + 3u) >> 2;
    const size_t codes_words = static_cast<size_t>(n_tiles) * k_steps * 64u;
    const size_t words_per_e = codes_words + static_cast<size_t>(n_tiles) * k_quads * 32u;

    const uint32_t group_id = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    const uint32_t r0 = nt_idx * 16u + group_id;
    const uint32_t r1 = r0 + 8u;
    const uint32_t e8_cols = K >> 3;
    const uint32_t n_g16 = K >> 4;

    const uint16_t* exp_c = in_codes + static_cast<size_t>(b_e) * N * e8_cols;
    const uint8_t*  exp_d = in_d4    + static_cast<size_t>(b_e) * N * n_g16;
    uint32_t* exp_out = out_words + static_cast<size_t>(b_e) * words_per_e;
    uint2* out_codes_u2 = reinterpret_cast<uint2*>(exp_out) + (static_cast<size_t>(nt_idx) * k_steps) * 32u;
    uint32_t* out_d4_u32 = exp_out + codes_words + (static_cast<size_t>(nt_idx) * k_quads) * 32u;

    for (uint32_t ks = 0u; ks < k_steps; ++ks) {
        const uint32_t c_idx0 = ks * 8u + tid;
        const uint32_t c_idx1 = ks * 8u + 4u + tid;
        const uint32_t c0_0 = (r0 < N) ? exp_c[static_cast<size_t>(r0) * e8_cols + c_idx0] : zero_code;
        const uint32_t c1_0 = (r0 < N) ? exp_c[static_cast<size_t>(r0) * e8_cols + c_idx1] : zero_code;
        const uint32_t c0_1 = (r1 < N) ? exp_c[static_cast<size_t>(r1) * e8_cols + c_idx0] : zero_code;
        const uint32_t c1_1 = (r1 < N) ? exp_c[static_cast<size_t>(r1) * e8_cols + c_idx1] : zero_code;
        out_codes_u2[(ks << 5) + lane_id] = make_uint2(c0_0 | (c1_0 << 16), c0_1 | (c1_1 << 16));
    }

    for (uint32_t kq = 0u; kq < k_quads; ++kq) {
        const uint32_t ks = kq * 4u + tid;
        uint32_t nib4_0 = 0x8888u;
        uint32_t nib4_1 = 0x8888u;
        if (ks < k_steps) {
            const uint32_t g_base = ks * 4u;
            if (r0 < N) {
                const uint8_t* drow0 = exp_d + static_cast<size_t>(r0) * n_g16 + g_base;
                nib4_0 = (static_cast<uint32_t>(drow0[0] & 0xFu))
                       | (static_cast<uint32_t>(drow0[1] & 0xFu) << 4)
                       | (static_cast<uint32_t>(drow0[2] & 0xFu) << 8)
                       | (static_cast<uint32_t>(drow0[3] & 0xFu) << 12);
            }
            if (r1 < N) {
                const uint8_t* drow1 = exp_d + static_cast<size_t>(r1) * n_g16 + g_base;
                nib4_1 = (static_cast<uint32_t>(drow1[0] & 0xFu))
                       | (static_cast<uint32_t>(drow1[1] & 0xFu) << 4)
                       | (static_cast<uint32_t>(drow1[2] & 0xFu) << 8)
                       | (static_cast<uint32_t>(drow1[3] & 0xFu) << 12);
            }
        }
        out_d4_u32[(kq << 5) + lane_id] = nib4_0 | (nib4_1 << 16);
    }
}

} // namespace fq4_enc

extern "C" int fq4_gpu_encode_e8f16_fp8_blk128(
    const uint8_t*  h_w_fp8,          // [E, N, K]
    const float*    h_scale_inv,      // [E, N/128, K/128]
    const uint32_t* h_q_in_signs,     // [K / 32]
    const uint32_t* h_q_out_signs,    // [N / 32]
    const uint32_t* h_hash_keys,      // [131072]
    const uint16_t* h_hash_codes,     // [131072]
    const uint16_t* h_u_packed_f16,   // [K / 128, 8256] optional Block-LDLQ unit-upper U (nullable -> RTN)
    const float*    h_hdiag_f32,      // [K] optional rotated Hessian diagonal (nullable)
    const float*    h_hess_blk_f32,   // [K / 128, 128, 128] optional rotated Hessian blocks (nullable)
    uint32_t*       h_out_swizzled,   // out [E, words_per_expert]
    uint8_t*        h_out_row_bases,  // out [E, N]
    float*          h_tensor_scales,  // out [E]
    uint8_t*        h_eora_L_fp8,     // out [E, N, r] (nullable if r == 0)
    float*          h_eora_L_scales,  // out [E, N]    (nullable if r == 0)
    uint8_t*        h_eora_R_fp8,     // out [E, r, K] (nullable if r == 0)
    float*          h_eora_R_scales,  // out [E, r]    (nullable if r == 0)
    double*         h_stats_out,      // out [4]: [sum_norm_w2, sum_final_err2, sum_hess_w2, sum_hess_err2]
    uint16_t        zero_code,
    uint32_t E, uint32_t N, uint32_t K, uint32_t r, uint64_t seed
) {
    using namespace fq4_enc;
    const uint32_t B_E = 32u;
    const size_t NK = static_cast<size_t>(N) * K;
    const size_t sinv_elems = static_cast<size_t>(N >> 7) * (K >> 7);
    const uint32_t padded_n = (N + 15u) & ~15u;
    const uint32_t n_tiles = padded_n / 16u;
    const uint32_t k_steps = K / 64u;
    const uint32_t k_quads = (k_steps + 3u) >> 2;
    const size_t words_per_e = static_cast<size_t>(n_tiles) * (k_steps * 64u + k_quads * 32u);
    const bool use_ldlq = (h_u_packed_f16 != nullptr && h_hdiag_f32 != nullptr && h_hess_blk_f32 != nullptr);

    cublasHandle_t cublas = nullptr;
    if (r > 0u || use_ldlq) {
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return -50;
    }

    uint8_t *d_w = nullptr, *d_row_modes = nullptr, *d_out_d4 = nullptr;
    uint16_t *d_hcodes = nullptr, *d_out_codes = nullptr;
    __half *d_u_f16 = nullptr;
    uint32_t *d_qin = nullptr, *d_qout = nullptr, *d_hkeys = nullptr, *d_swiz = nullptr;
    float *d_sinv = nullptr, *d_mat = nullptr, *d_target = nullptr, *d_wtilde = nullptr, *d_h_buf = nullptr;
    float *d_hdiag = nullptr, *d_hblk = nullptr;
    float *d_amax = nullptr, *d_tamax = nullptr, *d_tsc = nullptr;
    double *d_nw2 = nullptr, *d_tsq = nullptr, *d_dtw = nullptr, *d_dww = nullptr, *d_esq = nullptr;
    double *d_hw2 = nullptr, *d_hesq = nullptr;

    float *d_V = nullptr, *d_L = nullptr, *d_Vd = nullptr, *d_Ld = nullptr, *d_gram = nullptr;
    uint8_t *d_Lf = nullptr, *d_Rf = nullptr;
    float *d_Lsc = nullptr, *d_Rsc = nullptr;

    FQ4_CUDA_TRY(cudaMalloc(&d_w, B_E * NK));
    FQ4_CUDA_TRY(cudaMalloc(&d_sinv, B_E * sinv_elems * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qin, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qout, (N >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hkeys, 131072u * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hcodes, 131072u * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_mat, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_target, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_wtilde, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_row_modes, static_cast<size_t>(B_E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_codes, B_E * (NK >> 3) * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_d4, B_E * (NK >> 4)));
    FQ4_CUDA_TRY(cudaMalloc(&d_swiz, B_E * words_per_e * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_amax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tamax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tsc, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_nw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tsq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dtw, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_dww, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_esq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hesq, B_E * 8u));

    if (use_ldlq) {
        const size_t n_blks = K / 128u;
        FQ4_CUDA_TRY(cudaMalloc(&d_u_f16, n_blks * 8256u * 2u));
        FQ4_CUDA_TRY(cudaMalloc(&d_hdiag, K * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_hblk, n_blks * 128u * 128u * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_h_buf, B_E * NK * 4u));
        FQ4_CUDA_TRY(cudaMemcpy(d_u_f16, h_u_packed_f16, n_blks * 8256u * 2u, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_hdiag, h_hdiag_f32, K * 4u, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_hblk, h_hess_blk_f32, n_blks * 128u * 128u * 4u, cudaMemcpyHostToDevice));
    }

    if (r > 0u) {
        FQ4_CUDA_TRY(cudaMalloc(&d_V, static_cast<size_t>(B_E) * K * r * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_L, static_cast<size_t>(B_E) * N * r * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_Vd, static_cast<size_t>(B_E) * K * r * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_Ld, static_cast<size_t>(B_E) * N * r * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_gram, static_cast<size_t>(B_E) * r * r * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_Lf, static_cast<size_t>(B_E) * N * r));
        FQ4_CUDA_TRY(cudaMalloc(&d_Lsc, static_cast<size_t>(B_E) * N * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_Rf, static_cast<size_t>(B_E) * r * K));
        FQ4_CUDA_TRY(cudaMalloc(&d_Rsc, static_cast<size_t>(B_E) * r * 4u));
    }

    FQ4_CUDA_TRY(cudaMemcpy(d_qin, h_q_in_signs, (K >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_qout, h_q_out_signs, (N >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hkeys, h_hash_keys, 131072u * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hcodes, h_hash_codes, 131072u * 2u, cudaMemcpyHostToDevice));

    double total_nw2 = 0.0, total_err2 = 0.0, total_hw2 = 0.0, total_herr2 = 0.0;
    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_w, h_w_fp8 + static_cast<size_t>(e0) * NK, cur * NK, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_sinv, h_scale_inv + static_cast<size_t>(e0) * sinv_elems, cur * sinv_elems * 4u, cudaMemcpyHostToDevice));

        kernel_dequant_fp8_blk128_qin<<<dim3(K / 128u, N, cur), 32>>>(d_w, d_sinv, d_qin, d_mat, N, K);
        kernel_apply_qout_and_accum_clusters<<<dim3(K, N / 128u, cur), 32>>>(d_mat, d_qout, nullptr, nullptr, N, K);

        FQ4_CUDA_TRY(cudaMemset(d_amax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_nw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_tamax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_tsq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dtw, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_dww, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_esq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_hw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_hesq, 0, cur * 8u));

        kernel_stats_amax_sq<<<dim3(256, cur), 256>>>(d_mat, d_amax, d_nw2, cur, NK);
        if (use_ldlq) {
            int hrc = apply_block128_hessian(cublas, d_mat, d_hblk, d_h_buf, cur, N, K);
            if (hrc != 0) return hrc;
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat, d_h_buf, d_hw2, cur, NK);
        }

        FQ4_CUDA_TRY(cudaMemcpy(d_target, d_mat, cur * NK * 4u, cudaMemcpyDeviceToDevice));
        if (r > 0u) {
            int rc = run_batched_eora_svd(
                cublas, d_mat, d_target, d_V, d_L, d_Vd, d_Ld,
                d_Lf, d_Lsc, d_Rf, d_Rsc, cur, N, K, r, seed ^ (static_cast<uint64_t>(e0) * 1337ULL));
            if (rc != 0) return rc;
        }
        kernel_stats_amax_sq<<<dim3(256, cur), 256>>>(d_target, d_tamax, d_tsq, cur, NK);
        kernel_compute_row_modes_e8f16<<<dim3(N, cur), 32>>>(d_target, d_tamax, d_row_modes, cur, N, K);

        if (use_ldlq) {
            kernel_e8f16_ldlq_quantize_batch<<<dim3((N + 31u) / 32u, K / 128u, cur), 32>>>(
                d_target, d_tamax, d_row_modes, d_u_f16, d_hdiag, d_hkeys, d_hcodes,
                d_out_codes, d_out_d4, d_wtilde, zero_code, cur, N, K);
            int hrc = apply_block128_hessian(cublas, d_wtilde, d_hblk, d_h_buf, cur, N, K);
            if (hrc != 0) return hrc;
            // Closed-form Hessian-weighted Rayleigh scale: `<target, W_tilde @ H> / <W_tilde, W_tilde @ H>`!
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_target, d_h_buf, d_dtw, cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde, d_h_buf, d_dww, cur, NK);
        } else {
            kernel_e8f16_quantize_batch<<<dim3(((K >> 4) + 127) / 128, N, cur), 128>>>(
                d_target, d_tamax, d_row_modes, d_hkeys, d_hcodes, d_out_codes, d_out_d4, d_wtilde,
                zero_code, cur, N, K);
            kernel_rayleigh_accum<<<dim3(256, cur), 256>>>(d_target, d_wtilde, d_dtw, d_dww, cur, NK);
        }

        kernel_post_lattice_error<<<dim3(256, cur), 256>>>(d_mat, d_wtilde, d_dtw, d_dww, d_tamax, d_target, d_tsc, cur, NK);
        if (r > 0u) {
            int rc = refine_post_lattice_eora_L(
                cublas, d_target, d_Vd, d_L, d_Ld, d_gram,
                d_Lf, d_Lsc, cur, N, K, r);
            if (rc != 0) return rc;
        }
        kernel_final_err_sq<<<dim3(256, cur), 256>>>(d_target, d_esq, cur, NK);
        if (use_ldlq) {
            int hrc = apply_block128_hessian(cublas, d_target, d_hblk, d_h_buf, cur, N, K);
            if (hrc != 0) return hrc;
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_target, d_h_buf, d_hesq, cur, NK);
        }

        kernel_swizzle_e8f16_batch<<<dim3(n_tiles, cur), 32>>>(
            d_out_codes, d_out_d4, d_swiz, zero_code, cur, N, K);
        FQ4_CUDA_TRY(cudaGetLastError());

        FQ4_CUDA_TRY(cudaMemcpy(h_out_swizzled + static_cast<size_t>(e0) * words_per_e, d_swiz, cur * words_per_e * 4u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_out_row_bases + static_cast<size_t>(e0) * N, d_row_modes, static_cast<size_t>(cur) * N, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_tensor_scales + e0, d_tsc, cur * 4u, cudaMemcpyDeviceToHost));
        if (r > 0u) {
            FQ4_CUDA_TRY(cudaMemcpy(h_eora_L_fp8 + static_cast<size_t>(e0) * N * r, d_Lf, static_cast<size_t>(cur) * N * r, cudaMemcpyDeviceToHost));
            FQ4_CUDA_TRY(cudaMemcpy(h_eora_L_scales + static_cast<size_t>(e0) * N, d_Lsc, static_cast<size_t>(cur) * N * 4u, cudaMemcpyDeviceToHost));
            FQ4_CUDA_TRY(cudaMemcpy(h_eora_R_fp8 + static_cast<size_t>(e0) * r * K, d_Rf, static_cast<size_t>(cur) * r * K, cudaMemcpyDeviceToHost));
            FQ4_CUDA_TRY(cudaMemcpy(h_eora_R_scales + static_cast<size_t>(e0) * r, d_Rsc, static_cast<size_t>(cur) * r * 4u, cudaMemcpyDeviceToHost));
        }

        std::vector<double> h_nw(cur), h_es(cur);
        FQ4_CUDA_TRY(cudaMemcpy(h_nw.data(), d_nw2, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_es.data(), d_esq, cur * 8u, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < cur; ++i) {
            total_nw2 += h_nw[i];
            total_err2 += h_es[i];
        }
        if (use_ldlq) {
            std::vector<double> h_hw(cur), h_he(cur);
            FQ4_CUDA_TRY(cudaMemcpy(h_hw.data(), d_hw2, cur * 8u, cudaMemcpyDeviceToHost));
            FQ4_CUDA_TRY(cudaMemcpy(h_he.data(), d_hesq, cur * 8u, cudaMemcpyDeviceToHost));
            for (uint32_t i = 0; i < cur; ++i) {
                total_hw2 += h_hw[i];
                total_herr2 += h_he[i];
            }
        }
    }
    h_stats_out[0] = total_nw2;
    h_stats_out[1] = total_err2;
    h_stats_out[2] = use_ldlq ? total_hw2 : total_nw2;
    h_stats_out[3] = use_ldlq ? total_herr2 : total_err2;

    if (cublas != nullptr) cublasDestroy(cublas);
    cudaFree(d_w); cudaFree(d_sinv); cudaFree(d_qin); cudaFree(d_qout);
    cudaFree(d_hkeys); cudaFree(d_hcodes);
    cudaFree(d_mat); cudaFree(d_target); cudaFree(d_wtilde);
    cudaFree(d_row_modes); cudaFree(d_out_codes); cudaFree(d_out_d4); cudaFree(d_swiz);
    cudaFree(d_amax); cudaFree(d_tamax); cudaFree(d_tsc);
    cudaFree(d_nw2); cudaFree(d_tsq); cudaFree(d_dtw); cudaFree(d_dww); cudaFree(d_esq);
    cudaFree(d_hw2); cudaFree(d_hesq);
    if (use_ldlq) {
        cudaFree(d_u_f16); cudaFree(d_hdiag); cudaFree(d_hblk); cudaFree(d_h_buf);
    }
    if (r > 0u) {
        cudaFree(d_V); cudaFree(d_L); cudaFree(d_Vd); cudaFree(d_Ld); cudaFree(d_gram);
        cudaFree(d_Lf); cudaFree(d_Lsc); cudaFree(d_Rf); cudaFree(d_Rsc);
    }
    return 0;
}

namespace fq4_enc {

__global__ void kernel_bf16_to_f32_and_rot128(
    const uint16_t* __restrict__ in_bf16,       // [T, K]
    const uint32_t* __restrict__ q_in_signs_u32,// [K / 32] (nullable -> raw f32 only)
    float*          __restrict__ out_f32,       // [T, K]
    uint32_t T, uint32_t K
) {
    // Grid: (K / 128, T), Block: 32 threads (1 warp = 128 cols!)
    const uint32_t lane = threadIdx.x;
    const uint32_t kb = blockIdx.x * 128u;
    const uint32_t tok = blockIdx.y;
    if (tok >= T || kb >= K) return;
    const uint32_t col = kb + lane * 4u;
    const uint16_t* row_in = in_bf16 + static_cast<size_t>(tok) * K;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c = col + j;
        uint32_t bits = static_cast<uint32_t>(row_in[c]) << 16;
        float x = *reinterpret_cast<const float*>(&bits);
        if (q_in_signs_u32 != nullptr) {
            const uint32_t sw = q_in_signs_u32[c >> 5];
            if ((sw >> (c & 31u)) & 1u) x = -x;
        }
        v[j] = x;
    }
    if (q_in_signs_u32 != nullptr) {
        warp_fwht128_f32x4(v, lane);
    }
    float* dst = out_f32 + static_cast<size_t>(tok) * K + col;
    dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
}

__global__ void kernel_swiglu10_rot128(
    const float*    __restrict__ gate_f32,      // [M_tot, I]
    const float*    __restrict__ up_f32,        // [M_tot, I]
    const uint32_t* __restrict__ w2_qin_signs,  // [I / 32]
    float*          __restrict__ out_z_rot,     // [M_tot, I]
    uint32_t M_tot, uint32_t I_dim
) {
    // Grid: (I / 128, M_tot), Block: 32 threads
    const uint32_t lane = threadIdx.x;
    const uint32_t ib = blockIdx.x * 128u;
    const uint32_t row = blockIdx.y;
    if (row >= M_tot || ib >= I_dim) return;
    const uint32_t col = ib + lane * 4u;
    const float* gr = gate_f32 + static_cast<size_t>(row) * I_dim;
    const float* ur = up_f32   + static_cast<size_t>(row) * I_dim;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c = col + j;
        const float g = fminf(gr[c], 10.0f);
        const float u = fminf(fmaxf(ur[c], -10.0f), 10.0f);
        float z = (g / (1.0f + expf(-g))) * u;
        if (w2_qin_signs != nullptr) {
            const uint32_t sw = w2_qin_signs[c >> 5];
            if ((sw >> (c & 31u)) & 1u) z = -z;
        }
        v[j] = z;
    }
    warp_fwht128_f32x4(v, lane);
    float* dst = out_z_rot + static_cast<size_t>(row) * I_dim + col;
    dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
}

} // namespace fq4_enc

// Builds `[K / 128, 128, 128]` rotated block Hessian `H_blk = (X_rot^T X_rot) / T_cal` on GPU for w1/w3!
extern "C" int fq4_gpu_build_w13_rot_hessian(
    const uint16_t* h_x_bf16,         // [T_cal, K]
    const uint32_t* h_qin_signs,      // [K / 32]
    float*          h_out_hess_blks,  // out [K / 128, 128, 128]
    uint32_t T_cal, uint32_t K
) {
    using namespace fq4_enc;
    if (T_cal == 0u || (K & 127u) != 0u) return -70;
    const uint32_t n_blks = K / 128u;
    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return -71;

    uint16_t* d_x_bf16 = nullptr;
    uint32_t* d_qin = nullptr;
    float *d_x_rot = nullptr, *d_hblk = nullptr;
    FQ4_CUDA_TRY(cudaMalloc(&d_x_bf16, static_cast<size_t>(T_cal) * K * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qin, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_x_rot, static_cast<size_t>(T_cal) * K * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hblk, static_cast<size_t>(n_blks) * 128u * 128u * 4u));

    FQ4_CUDA_TRY(cudaMemcpy(d_x_bf16, h_x_bf16, static_cast<size_t>(T_cal) * K * 2u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_qin, h_qin_signs, (K >> 5) * 4u, cudaMemcpyHostToDevice));
    kernel_bf16_to_f32_and_rot128<<<dim3(n_blks, T_cal), 32>>>(d_x_bf16, d_qin, d_x_rot, T_cal, K);

    // `d_x_rot` is row-major [T_cal, K] -> each 128-block is col-major [128, T_cal] with ld = K, stride = 128!
    // `H_blk [128, 128] = (1 / T_cal) * X_blk_cm [128, T_cal] @ X_blk_cm^T [T_cal, 128]`!
    const float alpha = 1.0f / static_cast<float>(T_cal), beta0 = 0.0f;
    if (cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            128, 128, T_cal, &alpha,
            d_x_rot, K, 128LL,
            d_x_rot, K, 128LL,
            &beta0,
            d_hblk, 128, 128LL * 128LL,
            n_blks) != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(cublas);
        return -72;
    }
    FQ4_CUDA_TRY(cudaMemcpy(h_out_hess_blks, d_hblk, static_cast<size_t>(n_blks) * 128u * 128u * 4u, cudaMemcpyDeviceToHost));
    cublasDestroy(cublas);
    cudaFree(d_x_bf16); cudaFree(d_qin); cudaFree(d_x_rot); cudaFree(d_hblk);
    return 0;
}

// Builds `[I / 128, 128, 128]` post-`SwiGLU_10` rotated block Hessian for `w2` (`down_proj`)
// across 16 strided exact upstream-FP8 experts (`e = 0, stride, 2*stride, ...`) in ~4 ms on GPU!
extern "C" int fq4_gpu_build_w2_rot_hessian(
    const uint16_t* h_x_bf16,         // [T_cal, K]
    const uint8_t*  h_w1_fp8,         // [E, I, K]
    const float*    h_w1_sinv,        // [E, I/128, K/128]
    const uint8_t*  h_w3_fp8,         // [E, I, K]
    const float*    h_w3_sinv,        // [E, I/128, K/128]
    const uint32_t* h_w2_qin_signs,   // [I / 32]
    float*          h_out_hess_blks,  // out [I / 128, 128, 128]
    uint32_t T_cal, uint32_t E, uint32_t I_dim, uint32_t K
) {
    using namespace fq4_enc;
    if (T_cal == 0u || E == 0u || (I_dim & 127u) != 0u || (K & 127u) != 0u) return -80;
    const uint32_t S_E = (E >= 32u) ? 32u : E;
    const uint32_t stride = E / S_E;
    const size_t IK = static_cast<size_t>(I_dim) * K;
    const size_t sinv_elems = static_cast<size_t>(I_dim >> 7) * (K >> 7);
    const uint32_t i_blks = I_dim / 128u;

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return -81;

    uint16_t* d_x_bf16 = nullptr;
    uint32_t* d_w2_qin = nullptr;
    uint8_t *d_w1_f8 = nullptr, *d_w3_f8 = nullptr;
    float *d_w1_s = nullptr, *d_w3_s = nullptr;
    float *d_x = nullptr, *d_w1 = nullptr, *d_w3 = nullptr;
    float *d_gate = nullptr, *d_up = nullptr, *d_z_rot = nullptr, *d_hblk = nullptr;

    FQ4_CUDA_TRY(cudaMalloc(&d_x_bf16, static_cast<size_t>(T_cal) * K * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_x, static_cast<size_t>(T_cal) * K * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w2_qin, (I_dim >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w1_f8, IK));
    FQ4_CUDA_TRY(cudaMalloc(&d_w1_s, sinv_elems * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w3_f8, IK));
    FQ4_CUDA_TRY(cudaMalloc(&d_w3_s, sinv_elems * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w1, IK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w3, IK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_gate, static_cast<size_t>(T_cal) * I_dim * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_up, static_cast<size_t>(T_cal) * I_dim * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_z_rot, static_cast<size_t>(T_cal) * I_dim * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hblk, static_cast<size_t>(i_blks) * 128u * 128u * 4u));
    FQ4_CUDA_TRY(cudaMemset(d_hblk, 0, static_cast<size_t>(i_blks) * 128u * 128u * 4u));

    FQ4_CUDA_TRY(cudaMemcpy(d_x_bf16, h_x_bf16, static_cast<size_t>(T_cal) * K * 2u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_w2_qin, h_w2_qin_signs, (I_dim >> 5) * 4u, cudaMemcpyHostToDevice));
    // Raw unrotated FP32 `X [T_cal, K]` (`q_in_signs == nullptr` skips Hadamard!)
    kernel_bf16_to_f32_and_rot128<<<dim3(K / 128u, T_cal), 32>>>(d_x_bf16, nullptr, d_x, T_cal, K);

    const float alpha1 = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    const float alpha_acc = 1.0f / static_cast<float>(static_cast<size_t>(S_E) * T_cal);

    for (uint32_t si = 0; si < S_E; ++si) {
        const size_t eid = static_cast<size_t>(si) * stride;
        FQ4_CUDA_TRY(cudaMemcpy(d_w1_f8, h_w1_fp8 + eid * IK, IK, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_w1_s,  h_w1_sinv + eid * sinv_elems, sinv_elems * 4u, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_w3_f8, h_w3_fp8 + eid * IK, IK, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_w3_s,  h_w3_sinv + eid * sinv_elems, sinv_elems * 4u, cudaMemcpyHostToDevice));

        // Dequantize raw FP8 (`q_in_signs == nullptr`? Wait: `kernel_dequant_fp8_blk128_qin` always runs `warp_fwht128_f32x4`!
        //Wait: `(W Q_in^T) (Q_in x) == W x` by orthogonality of `H_128 / sqrt(128)` (`H_128^T = H_128` and `H_128^2 / 128 = I`)!!
        // YES!! Passing `nullptr` to BOTH `kernel_dequant_fp8_blk128_qin` AND `H_128(X)` gives `(W H)(H x) = W (H^2 x) = W x` EXACTLY!!
        kernel_dequant_fp8_blk128_qin<<<dim3(K / 128u, I_dim, 1), 32>>>(d_w1_f8, d_w1_s, nullptr, d_w1, I_dim, K);
        kernel_dequant_fp8_blk128_qin<<<dim3(K / 128u, I_dim, 1), 32>>>(d_w3_f8, d_w3_s, nullptr, d_w3, I_dim, K);
        if (si == 0u) {
            // Apply identity-sign `H_128 / sqrt(128)` to `d_x` ONCE so `(W H)(H x) = W x`!
            uint32_t* d_zero_signs = nullptr;
            FQ4_CUDA_TRY(cudaMalloc(&d_zero_signs, (K >> 5) * 4u));
            FQ4_CUDA_TRY(cudaMemset(d_zero_signs, 0, (K >> 5) * 4u));
            kernel_bf16_to_f32_and_rot128<<<dim3(K / 128u, T_cal), 32>>>(d_x_bf16, d_zero_signs, d_x, T_cal, K);
            cudaFree(d_zero_signs);
        }

        // Row-major `gate [T_cal, I] = X [T_cal, K] @ W1^T [K, I]`
        // => Col-major `gate^T [I, T_cal] = W1_cm^T [I, K] @ X_cm [K, T_cal]` (`OP_T` on `d_w1` `[K, I]`, `OP_N` on `d_x` `[K, T_cal]`)!
        if (cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, I_dim, T_cal, K, &alpha1, d_w1, K, d_x, K, &beta0, d_gate, I_dim) != CUBLAS_STATUS_SUCCESS) return -82;
        if (cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, I_dim, T_cal, K, &alpha1, d_w3, K, d_x, K, &beta0, d_up,   I_dim) != CUBLAS_STATUS_SUCCESS) return -83;

        kernel_swiglu10_rot128<<<dim3(i_blks, T_cal), 32>>>(d_gate, d_up, d_w2_qin, d_z_rot, T_cal, I_dim);

        if (cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                128, 128, T_cal, &alpha_acc,
                d_z_rot, I_dim, 128LL,
                d_z_rot, I_dim, 128LL,
                &beta1,
                d_hblk, 128, 128LL * 128LL,
                i_blks) != CUBLAS_STATUS_SUCCESS) return -84;
    }

    FQ4_CUDA_TRY(cudaMemcpy(h_out_hess_blks, d_hblk, static_cast<size_t>(i_blks) * 128u * 128u * 4u, cudaMemcpyDeviceToHost));
    cublasDestroy(cublas);
    cudaFree(d_x_bf16); cudaFree(d_x); cudaFree(d_w2_qin);
    cudaFree(d_w1_f8); cudaFree(d_w1_s); cudaFree(d_w3_f8); cudaFree(d_w3_s);
    cudaFree(d_w1); cudaFree(d_w3); cudaFree(d_gate); cudaFree(d_up); cudaFree(d_z_rot); cudaFree(d_hblk);
    return 0;
}

// ============================================================================
// Nested Gosset `E8-24` (`E8-16 + β * C_241` Shell-1 Kissing Sphere) + Per-64 `UE4M3`
// Asymmetric GPU Encoder (`fq4_gpu_encode_e8_nested_fp8_blk128`)
// ============================================================================
namespace fq4_enc {

// Exact `O(8)` global optimum over all 241 vectors of Gosset `E_8` Shell-1 kissing sphere `C_241`:
//   - Code `0`: origin `(0^8)`
//   - Codes `1..=112`: `112` `D_8` Shell-1 vectors `(±1, ±1, 0^6)`
//   - Codes `113..=240`: `128` `D_8 + 1/2` Shell-1 vectors `(±0.5)^8` with even negative count
// Bijective with `init_c241_res_smem` in `fq4_gauge_moe.cu`.
__device__ __forceinline__ void encode_c241_dev(
    const float r[8],
    uint8_t& out_byte,
    float out_u[8]
) {
    float best_score = 0.0f;
    uint8_t best_code = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) out_u[k] = 0.0f;

    // 1. Exact optimum over all 112 `D_8` Shell-1 `(±1, ±1, 0^6)` vectors (`||u||^2 = 2`)
    int i0 = 0, i1 = 1;
    float a0 = fabsf(r[0]), a1 = fabsf(r[1]);
    if (a1 > a0) {
        int ti = i0; i0 = i1; i1 = ti;
        float ta = a0; a0 = a1; a1 = ta;
    }
    #pragma unroll
    for (int k = 2; k < 8; ++k) {
        const float ak = fabsf(r[k]);
        if (ak > a0) {
            i1 = i0; a1 = a0;
            i0 = k;  a0 = ak;
        } else if (ak > a1) {
            i1 = k;  a1 = ak;
        }
    }
    const float sc_d8 = a0 + a1 - 1.0f;
    if (sc_d8 > best_score) {
        best_score = sc_d8;
        const uint32_t a = static_cast<uint32_t>((i0 < i1) ? i0 : i1);
        const uint32_t b = static_cast<uint32_t>((i0 < i1) ? i1 : i0);
        const uint32_t pair_idx = ((a * (15u - a)) >> 1) + (b - a - 1u);
        const uint32_t si = (r[a] < 0.0f) ? 1u : 0u;
        const uint32_t sj = (r[b] < 0.0f) ? 1u : 0u;
        best_code = static_cast<uint8_t>(1u + ((pair_idx << 2) | si | (sj << 1)));
        out_u[a] = si ? -1.0f : 1.0f;
        out_u[b] = sj ? -1.0f : 1.0f;
    }

    // 2. Exact optimum over all 128 `D_8 + 1/2` Shell-1 `(±0.5)^8` vectors (`||u||^2 = 2`)
    float sum_abs = 0.0f;
    int neg_cnt = 0;
    int min_idx = 0;
    float min_abs = 1e30f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float ak = fabsf(r[k]);
        sum_abs += ak;
        if (r[k] < 0.0f) ++neg_cnt;
        if (ak < min_abs) {
            min_abs = ak;
            min_idx = k;
        }
    }
    const float dot_half = 0.5f * sum_abs - ((neg_cnt & 1) ? min_abs : 0.0f);
    const float sc_half = dot_half - 1.0f;
    if (sc_half > best_score) {
        uint32_t m = 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            bool is_neg = (r[k] < 0.0f);
            if ((neg_cnt & 1) && k == min_idx) is_neg = !is_neg;
            out_u[k] = is_neg ? -0.5f : 0.5f;
            if (k < 7 && is_neg) m |= (1u << k);
        }
        best_code = static_cast<uint8_t>(113u + m);
    }
    out_byte = best_code;
}

__global__ void kernel_compute_row_modes_e8_g64(
    const float* __restrict__ target_mat,
    const float* __restrict__ t_amax,
    const float* __restrict__ alpha_override, // nullable -> use t_amax heuristic
    uint8_t*     __restrict__ row_modes,
    uint32_t B_E, uint32_t N, uint32_t K
) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E || row >= N) return;

    __shared__ uint32_t s_hist[256];
    for (uint32_t i = lane; i < 256u; i += 32u) s_hist[i] = 0u;
    __syncwarp();

    const float alpha_heur = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const float alpha_ov = (alpha_override != nullptr) ? alpha_override[b_e] : 0.0f;
    const float alpha_init = (alpha_ov > 1e-30f) ? alpha_ov : alpha_heur;
    const uint32_t n_g64 = K >> 6;
    const float* w_row = target_mat + (static_cast<size_t>(b_e) * N + row) * K;

    for (uint32_t g64 = lane; g64 < n_g64; g64 += 32u) {
        float g_max = 0.0f, g_sq = 0.0f;
        for (uint32_t j = 0u; j < 64u; ++j) {
            const float v = w_row[g64 * 64u + j];
            g_max = fmaxf(g_max, fabsf(v));
            g_sq += v * v;
        }
        if (g_max > 0.0f) {
            const float est = fmaxf(sqrtf(g_sq) / 8.5f, g_max / 3.0f) / alpha_init;
            uint32_t b = static_cast<uint32_t>(f32_to_ue4m3_dev(est));
            if (b < 1u) b = 1u;
            if (b > 0x7Eu) b = 0x7Eu;
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncwarp();
    if (lane == 0u) {
        uint32_t best_c = 0u, best_b = 1u;
        for (uint32_t b = 1u; b <= 0x7Eu; ++b) {
            if (s_hist[b] > best_c) { best_c = s_hist[b]; best_b = b; }
        }
        row_modes[static_cast<size_t>(b_e) * N + row] = static_cast<uint8_t>(best_b);
    }
}

// Second-Order `128x128` Hadamard-Space `Block-LDLQ` Quantizer for Per-64 `E8-16-G64`
// and Per-Expert Asymmetric `Nested E8-24-G64` (`E8-16 + beta * C_241`).
__global__ __launch_bounds__(32, 2)
void kernel_e8_g64_ldlq_quantize_batch(
    const float*    __restrict__ target_mat,      // [B_E, N, K]
    const float*    __restrict__ t_amax,          // [B_E]
    const float*    __restrict__ alpha_override,  // [B_E] (nullable -> t_amax heuristic)
    const float*    __restrict__ beta_override,   // [B_E] (nullable -> 0.5)
    const uint8_t*  __restrict__ expert_res_mask, // [B_E] (nullable -> all follow enable_res)
    const uint8_t*  __restrict__ row_modes,       // [B_E, N]
    const __half*   __restrict__ u_packed_f16,    // [K / 128, 8256] (nullable -> RTN)
    const float*    __restrict__ h_diag_f32,      // [K] (LDLQ Schur diagonal D_j; nullable -> 1.0)
    const uint32_t* __restrict__ hash_keys,       // [131072]
    const uint16_t* __restrict__ hash_codes,      // [131072]
    uint16_t*       __restrict__ out_codes,       // [B_E, N, K/8]
    uint8_t*        __restrict__ out_res,         // [B_E, N, K/8] (nullable when enable_res == 0)
    uint8_t*        __restrict__ out_d4,          // [B_E, N, K/64]
    float*          __restrict__ w_tilde1,        // [B_E, N, K]
    float*          __restrict__ w_tilde2,        // [B_E, N, K] (nullable when enable_res == 0)
    uint16_t zero_code,
    uint32_t B_E, uint32_t N, uint32_t K,
    uint32_t enable_res,
    uint32_t nib_lo,
    uint32_t nib_hi
) {
    __shared__ __half s_U[8256];
    __shared__ float  s_hd[128];
    __shared__ float  s_fb[32][132];
    __shared__ float  s_fb_trial[32][66];

    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * 32u + lane;
    const uint32_t kb_idx = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    if (b_e >= B_E || (kb_idx * 128u) >= K) return;

    const bool use_ldlq = (u_packed_f16 != nullptr && h_diag_f32 != nullptr);
    if (use_ldlq) {
        const __half* g_U = u_packed_f16 + static_cast<size_t>(kb_idx) * 8256u;
        for (uint32_t i = lane; i < 8256u; i += 32u) s_U[i] = g_U[i];
        for (uint32_t i = lane; i < 128u; i += 32u) s_hd[i] = h_diag_f32[kb_idx * 128u + i];
    } else {
        for (uint32_t i = lane; i < 128u; i += 32u) s_hd[i] = 1.0f;
    }
    for (uint32_t c = 0u; c < 128u; ++c) s_fb[lane][c] = 0.0f;
    __syncwarp();

    if (row >= N) return;

    const bool e_res = (enable_res != 0u) && (expert_res_mask == nullptr || expert_res_mask[b_e] != 0u);
    const float alpha_heur = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const float alpha_ov = (alpha_override != nullptr) ? alpha_override[b_e] : 0.0f;
    const float alpha_init = (alpha_ov > 1e-30f) ? alpha_ov : alpha_heur;
    const float beta_raw = (e_res && beta_override != nullptr) ? beta_override[b_e] : 0.5f;
    const float beta_eff = (beta_raw >= 0.25f && beta_raw <= 0.75f) ? beta_raw : 0.5f;
    const float inv_beta = 1.0f / beta_eff;
    const int32_t mode_b = static_cast<int32_t>(row_modes[static_cast<size_t>(b_e) * N + row]);
    const uint32_t k_off = kb_idx * 128u;
    const uint32_t n_g64 = K >> 6;
    const uint32_t n_c8 = K >> 3;
    const float* w_blk = target_mat + (static_cast<size_t>(b_e) * N + row) * K + k_off;
    float* wt1_blk = w_tilde1 + (static_cast<size_t>(b_e) * N + row) * K + k_off;
    float* wt2_blk = (e_res && w_tilde2 != nullptr)
        ? (w_tilde2 + (static_cast<size_t>(b_e) * N + row) * K + k_off)
        : nullptr;
    uint16_t* oc_row = out_codes + (static_cast<size_t>(b_e) * N + row) * n_c8 + (k_off >> 3);
    uint8_t*  or_row = (e_res && out_res != nullptr)
        ? (out_res + (static_cast<size_t>(b_e) * N + row) * n_c8 + (k_off >> 3))
        : nullptr;
    uint8_t*  od_row = out_d4 + (static_cast<size_t>(b_e) * N + row) * n_g64 + (k_off >> 6);

    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t c_base = g * 64u;
        float g_max = 0.0f;
        for (uint32_t j = 0u; j < 64u; ++j) {
            g_max = fmaxf(g_max, fabsf(w_blk[c_base + j] + s_fb[lane][c_base + j]));
        }
        if (g_max == 0.0f) {
            od_row[g] = 8u;
            for (uint32_t v = 0u; v < 8u; ++v) {
                oc_row[g * 8u + v] = zero_code;
                if (or_row != nullptr) or_row[g * 8u + v] = 0u;
            }
            for (uint32_t j = 0u; j < 64u; ++j) {
                wt1_blk[c_base + j] = 0.0f;
                if (wt2_blk != nullptr) wt2_blk[c_base + j] = 0.0f;
            }
            continue;
        }

        float best_loss = 1e30f;
        uint8_t best_nib = 8u;
        uint8_t best_b = d4_nib_to_ue4m3_enc(8u, mode_b);
        uint8_t prev_b = 0xFFu;

        for (uint32_t nib = nib_lo; nib <= nib_hi; ++nib) {
            const uint8_t b = d4_nib_to_ue4m3_enc(nib, mode_b);
            if (b == prev_b) continue;
            prev_b = b;
            const float sb = ue4m3_to_f32_dev(b);
            const float eff_s = alpha_init * sb;
            if (!(eff_s > 0.0f)) continue;
            const float inv_s = 1.0f / eff_s;
            const float eff_s_sq = eff_s * eff_s;

            for (uint32_t j = 0u; j < 64u; ++j) {
                s_fb_trial[lane][j] = s_fb[lane][c_base + j];
            }

            float loss = 0.0f;
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t vc = v * 8u;
                float wv[8], dv[8], tv[8], xv[8], u1[8], u2[8], utot[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    wv[j] = w_blk[c_base + vc + j];
                    dv[j] = s_fb_trial[lane][vc + j];
                }
                if (use_ldlq) {
                    solve_right_unit_upper_8(dv, s_U, c_base + vc);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tv[j] = wv[j] + dv[j];
                    xv[j] = tv[j] * inv_s;
                }
                uint16_t c1;
                encode_conway_sloane_ec_dev(xv, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c1, u1);
                if (e_res) {
                    float rv[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) rv[j] = (xv[j] - u1[j]) * inv_beta;
                    uint8_t rb;
                    encode_c241_dev(rv, rb, u2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) utot[j] = u1[j] + beta_eff * u2[j];
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) utot[j] = u1[j];
                }

                float ev[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float qerr = tv[j] - eff_s * utot[j];
                    loss += s_hd[c_base + vc + j] * (qerr * qerr);
                    ev[j] = wv[j] - eff_s * utot[j];
                }
                if (use_ldlq && v < 7u) {
                    for (uint32_t col = vc + 8u; col < 64u; ++col) {
                        float acc = s_fb_trial[lane][col];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc = __fmaf_rn(ev[i], __half2float(s_U[ut128_idx(c_base + vc + i, c_base + col)]), acc);
                        }
                        s_fb_trial[lane][col] = acc;
                    }
                }
            }
            if (loss < best_loss) {
                best_loss = loss;
                best_nib = static_cast<uint8_t>(nib);
                best_b = b;
            }
        }

        // Replay winning `best_nib` once to emit outputs and commit causal feedback into `s_fb[lane][64..127]`.
        const float sb = ue4m3_to_f32_dev(best_b);
        const float best_eff_s = alpha_init * sb;
        const float inv_s = 1.0f / best_eff_s;
        const float eff_s_sq = best_eff_s * best_eff_s;
        od_row[g] = best_nib;

        for (uint32_t j = 0u; j < 64u; ++j) {
            s_fb_trial[lane][j] = s_fb[lane][c_base + j];
        }
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t vc = v * 8u;
            float wv[8], dv[8], tv[8], xv[8], u1[8], u2[8], utot[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wv[j] = w_blk[c_base + vc + j];
                dv[j] = s_fb_trial[lane][vc + j];
            }
            if (use_ldlq) {
                solve_right_unit_upper_8(dv, s_U, c_base + vc);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                tv[j] = wv[j] + dv[j];
                xv[j] = tv[j] * inv_s;
            }
            uint16_t c1;
            encode_conway_sloane_ec_dev(xv, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c1, u1);
            oc_row[g * 8u + v] = c1;
            if (e_res) {
                float rv[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) rv[j] = (xv[j] - u1[j]) * inv_beta;
                uint8_t rb;
                encode_c241_dev(rv, rb, u2);
                if (or_row != nullptr) or_row[g * 8u + v] = rb;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    utot[j] = u1[j] + beta_eff * u2[j];
                    wt1_blk[c_base + vc + j] = sb * u1[j];
                    if (wt2_blk != nullptr) wt2_blk[c_base + vc + j] = sb * u2[j];
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    utot[j] = u1[j];
                    wt1_blk[c_base + vc + j] = sb * u1[j];
                }
            }

            if (use_ldlq) {
                float ev[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) ev[j] = wv[j] - best_eff_s * utot[j];
                for (uint32_t col = vc + 8u; col < 64u; ++col) {
                    float acc = s_fb_trial[lane][col];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc = __fmaf_rn(ev[i], __half2float(s_U[ut128_idx(c_base + vc + i, c_base + col)]), acc);
                    }
                    s_fb_trial[lane][col] = acc;
                }
                if (g == 0u) {
                    for (uint32_t col = 64u; col < 128u; ++col) {
                        float acc = s_fb[lane][col];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc = __fmaf_rn(ev[i], __half2float(s_U[ut128_idx(vc + i, col)]), acc);
                        }
                        s_fb[lane][col] = acc;
                    }
                }
            }
        }
    }
}

// Reverse-sweep `128x128` Block-Hessian Coordinate-Descent Polish (`15..0`, all 32 warp lanes active).
// Strictly monotonic: each 8D lattice update is committed only when exact quadratic Hessian
// error `delta_L = -2 * delta^T g + delta^T H_vv delta < -1e-9`.
__global__ __launch_bounds__(32, 2)
void kernel_e8_g64_cd_polish_batch(
    const float*    __restrict__ target_mat,      // [B_E, N, K]
    const float*    __restrict__ alpha1_arr,      // [B_E]
    const float*    __restrict__ beta_arr,        // [B_E] (nullable)
    const uint8_t*  __restrict__ expert_res_mask, // [B_E] (nullable)
    const uint8_t*  __restrict__ row_modes,       // [B_E, N]
    const float*    __restrict__ hess_blks,       // [K / 128, 128, 128]
    const uint32_t* __restrict__ hash_keys,       // [131072]
    const uint16_t* __restrict__ hash_codes,      // [131072]
    uint16_t*       __restrict__ out_codes,       // [B_E, N, K/8]
    uint8_t*        __restrict__ out_res,         // [B_E, N, K/8] (nullable)
    const uint8_t*  __restrict__ out_d4,          // [B_E, N, K/64]
    float*          __restrict__ w_tilde1,        // [B_E, N, K]
    float*          __restrict__ w_tilde2,        // [B_E, N, K] (nullable)
    uint16_t zero_code,
    uint32_t B_E, uint32_t N, uint32_t K,
    uint32_t enable_res
) {
    __shared__ __half s_H[128][128]; // 32 KB normalized symmetric 128x128 Hessian
    __shared__ __half s_e[32][128];  //  8 KB current residual error e = w - w_hat for 32 rows
    __shared__ float  s_hdiag[128];  // 512 B normalized diagonal H[j][j]

    const uint32_t lane = threadIdx.x;
    const uint32_t kb_idx = blockIdx.y;
    const uint32_t b_e = blockIdx.z;
    if (b_e >= B_E || (kb_idx * 128u) >= K) return;

    const float* g_H = hess_blks + static_cast<size_t>(kb_idx) * 128u * 128u;
    float local_hmax = 0.0f;
    for (uint32_t j = lane; j < 128u; j += 32u) {
        const float d = fmaxf(g_H[j * 128u + j], 0.0f);
        local_hmax = fmaxf(local_hmax, d);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_hmax = fmaxf(local_hmax, __shfl_xor_sync(0xFFFFFFFFu, local_hmax, off));
    }
    const float inv_hmax = (local_hmax > 1e-30f) ? (1.0f / local_hmax) : 1.0f;
    for (uint32_t idx = lane; idx < 128u * 128u; idx += 32u) {
        const uint32_t r = idx >> 7;
        const uint32_t c = idx & 127u;
        const float sym = 0.5f * (g_H[r * 128u + c] + g_H[c * 128u + r]) * inv_hmax;
        s_H[r][c] = __float2half_rn(sym);
    }
    for (uint32_t j = lane; j < 128u; j += 32u) {
        s_hdiag[j] = fmaxf(g_H[j * 128u + j] * inv_hmax, 1e-6f);
    }
    __syncwarp();

    const uint32_t row = blockIdx.x * 32u + lane;
    if (row >= N) return;

    const bool e_res = (enable_res != 0u) && (expert_res_mask == nullptr || expert_res_mask[b_e] != 0u);
    const float a1 = alpha1_arr[b_e];
    if (!(a1 > 1e-30f)) return;
    const float beta = (e_res && beta_arr != nullptr) ? beta_arr[b_e] : 0.0f;
    const float a2 = a1 * beta;
    const float inv_beta = (fabsf(beta) > 1e-4f) ? (1.0f / beta) : 2.0f;

    const int32_t mode_b = static_cast<int32_t>(row_modes[static_cast<size_t>(b_e) * N + row]);
    const uint32_t k_off = kb_idx * 128u;
    const uint32_t n_g64 = K >> 6;
    const uint32_t n_c8 = K >> 3;
    const float* w_blk = target_mat + (static_cast<size_t>(b_e) * N + row) * K + k_off;
    float* wt1_blk = w_tilde1 + (static_cast<size_t>(b_e) * N + row) * K + k_off;
    float* wt2_blk = (e_res && w_tilde2 != nullptr)
        ? (w_tilde2 + (static_cast<size_t>(b_e) * N + row) * K + k_off)
        : nullptr;
    uint16_t* oc_row = out_codes + (static_cast<size_t>(b_e) * N + row) * n_c8 + (k_off >> 3);
    uint8_t*  or_row = (e_res && out_res != nullptr)
        ? (out_res + (static_cast<size_t>(b_e) * N + row) * n_c8 + (k_off >> 3))
        : nullptr;
    const uint8_t* od_row = out_d4 + (static_cast<size_t>(b_e) * N + row) * n_g64 + (k_off >> 6);

    const float sb0 = ue4m3_to_f32_dev(d4_nib_to_ue4m3_enc(od_row[0], mode_b));
    const float sb1 = ue4m3_to_f32_dev(d4_nib_to_ue4m3_enc(od_row[1], mode_b));

    for (uint32_t c = 0u; c < 128u; ++c) {
        const float wh = (wt2_blk != nullptr)
            ? __fmaf_rn(a2, wt2_blk[c], a1 * wt1_blk[c])
            : (a1 * wt1_blk[c]);
        s_e[lane][c] = __float2half_rn(w_blk[c] - wh);
    }

    for (int step = 15; step >= 0; --step) {
        const uint32_t v = static_cast<uint32_t>(step);
        const uint32_t c0 = v * 8u;
        const float sb = (v < 8u) ? sb0 : sb1;
        const float eff_s = a1 * sb;
        if (!(eff_s > 1e-30f)) continue;
        const float inv_s = 1.0f / eff_s;
        const float eff_s_sq = eff_s * eff_s;

        float g8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t c = 0u; c < 128u; ++c) {
            const float ec = __half2float(s_e[lane][c]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                g8[j] = __fmaf_rn(__half2float(s_H[c0 + j][c]), ec, g8[j]);
            }
        }

        float cur_wh[8], x_cand[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float ej = __half2float(s_e[lane][c0 + j]);
            cur_wh[j] = w_blk[c0 + j] - ej;
            const float t_j = cur_wh[j] + g8[j] / s_hdiag[c0 + j];
            x_cand[j] = t_j * inv_s;
        }

        uint16_t c1_new;
        float u1_new[8], u2_new[8];
        encode_conway_sloane_ec_dev(x_cand, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c1_new, u1_new);
        uint8_t rb_new = 0u;
        float delta[8];
        if (e_res) {
            float rv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) rv[j] = (x_cand[j] - u1_new[j]) * inv_beta;
            encode_c241_dev(rv, rb_new, u2_new);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float new_wh = eff_s * (u1_new[j] + beta * u2_new[j]);
                delta[j] = new_wh - cur_wh[j];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float new_wh = eff_s * u1_new[j];
                delta[j] = new_wh - cur_wh[j];
            }
        }

        // Exact quadratic change: delta_L = -2 * delta^T g + delta^T H_vv delta.
        float lin = 0.0f;
        float quad = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            lin = __fmaf_rn(delta[j], g8[j], lin);
            float hd = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                hd = __fmaf_rn(__half2float(s_H[c0 + j][c0 + k]), delta[k], hd);
            }
            quad = __fmaf_rn(delta[j], hd, quad);
        }
        const float delta_l = quad - 2.0f * lin;
        if (delta_l < -1e-9f) {
            oc_row[v] = c1_new;
            if (or_row != nullptr) or_row[v] = rb_new;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wt1_blk[c0 + j] = sb * u1_new[j];
                if (wt2_blk != nullptr) wt2_blk[c0 + j] = sb * u2_new[j];
                const float new_e = __half2float(s_e[lane][c0 + j]) - delta[j];
                s_e[lane][c0 + j] = __float2half_rn(new_e);
            }
        }
    }
}

__global__ void kernel_solve_nested_rayleigh_and_err(
    const float*   __restrict__ orig_mat,
    const float*   __restrict__ w_tilde1,
    const float*   __restrict__ w_tilde2,
    const uint8_t* __restrict__ expert_res_mask, // nullable -> all nested
    const double*  __restrict__ g11_arr,
    const double*  __restrict__ g12_arr,
    const double*  __restrict__ g22_arr,
    const double*  __restrict__ b1_arr,
    const double*  __restrict__ b2_arr,
    const float*   __restrict__ t_amax,
    float*         __restrict__ err_out,
    float*         __restrict__ out_alpha1,
    float*         __restrict__ out_beta,
    uint32_t B_E, size_t NK
) {
    const uint32_t b = blockIdx.y;
    if (b >= B_E) return;
    const bool e_res = (w_tilde2 != nullptr) && (expert_res_mask == nullptr || expert_res_mask[b] != 0u);
    const double g11 = g11_arr[b];
    const double b1  = b1_arr[b];
    float a1, a2, beta;
    if (e_res) {
        const double g12 = g12_arr[b];
        const double g22 = g22_arr[b];
        const double b2  = b2_arr[b];
        const double det = g11 * g22 - g12 * g12;
        if (det > 1e-24 * g11 * g22 && g11 > 1e-30 && g22 > 1e-30) {
            a1 = static_cast<float>((g22 * b1 - g12 * b2) / det);
            a2 = static_cast<float>((g11 * b2 - g12 * b1) / det);
        } else if (g11 > 1e-30) {
            a1 = static_cast<float>(b1 / g11);
            a2 = 0.5f * a1;
        } else {
            a1 = fmaxf(t_amax[b] / (112.0f * 2.8f), 1e-30f);
            a2 = 0.5f * a1;
        }
        if (!(a1 > 1e-30f)) a1 = fmaxf(t_amax[b] / (112.0f * 2.8f), 1e-30f);
        beta = a2 / a1;
        if (fabsf(beta) < 1e-5f) beta = 0.5f;
    } else {
        a1 = (g11 > 1e-30) ? static_cast<float>(b1 / g11) : fmaxf(t_amax[b] / (112.0f * 2.8f), 1e-30f);
        if (!(a1 > 1e-30f)) a1 = fmaxf(t_amax[b] / (112.0f * 2.8f), 1e-30f);
        a2 = 0.0f;
        beta = 0.0f;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        out_alpha1[b] = a1;
        out_beta[b] = beta;
    }
    const float* mo = orig_mat + static_cast<size_t>(b) * NK;
    const float* w1 = w_tilde1 + static_cast<size_t>(b) * NK;
    const float* w2 = e_res ? (w_tilde2 + static_cast<size_t>(b) * NK) : nullptr;
    float* eo = err_out + static_cast<size_t>(b) * NK;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < NK; idx += stride) {
        eo[idx] = e_res ? (mo[idx] - (a1 * w1[idx] + a2 * w2[idx])) : (mo[idx] - a1 * w1[idx]);
    }
}

__global__ void kernel_swizzle_e8_g64_batch(
    const uint16_t* __restrict__ in_codes, // [B_E, N, K/8]
    const uint8_t*  __restrict__ in_res,   // [B_E, N, K/8] (nullable)
    const uint8_t*  __restrict__ in_d4,    // [B_E, N, K/64]
    uint32_t*       __restrict__ out_words,// [B_E, words_per_expert]
    uint16_t zero_code,
    uint32_t B_E, uint32_t N, uint32_t K
) {
    const uint32_t lane_id = threadIdx.x;
    const uint32_t nt_idx = blockIdx.x;
    const uint32_t b_e = blockIdx.y;
    const uint32_t padded_n = (N + 15u) & ~15u;
    const uint32_t n_tiles = padded_n / 16u;
    if (b_e >= B_E || nt_idx >= n_tiles) return;

    const uint32_t k_steps = K / 64u;
    const uint32_t k_16s = (k_steps + 15u) >> 4;
    const size_t codes_words = static_cast<size_t>(n_tiles) * k_steps * 64u;
    const size_t d4_words = static_cast<size_t>(n_tiles) * k_16s * 32u;
    const size_t res_words = (in_res != nullptr) ? (static_cast<size_t>(n_tiles) * k_steps * 32u) : 0u;
    const size_t words_per_e = codes_words + d4_words + res_words;

    const uint32_t group_id = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    const uint32_t r0 = nt_idx * 16u + group_id;
    const uint32_t r1 = r0 + 8u;
    const uint32_t e8_cols = K >> 3;
    const uint32_t n_g64 = K >> 6;

    const uint16_t* exp_c = in_codes + static_cast<size_t>(b_e) * N * e8_cols;
    const uint8_t*  exp_r = (in_res != nullptr) ? (in_res + static_cast<size_t>(b_e) * N * e8_cols) : nullptr;
    const uint8_t*  exp_d = in_d4 + static_cast<size_t>(b_e) * N * n_g64;
    uint32_t* exp_out = out_words + static_cast<size_t>(b_e) * words_per_e;
    uint2* out_codes_u2 = reinterpret_cast<uint2*>(exp_out) + (static_cast<size_t>(nt_idx) * k_steps) * 32u;
    uint32_t* out_d4_u32 = exp_out + codes_words + (static_cast<size_t>(nt_idx) * k_16s) * 32u;
    uint32_t* out_res_u32 = exp_out + codes_words + d4_words + (static_cast<size_t>(nt_idx) * k_steps) * 32u;

    for (uint32_t ks = 0u; ks < k_steps; ++ks) {
        const uint32_t c_idx0 = ks * 8u + tid;
        const uint32_t c_idx1 = ks * 8u + 4u + tid;
        const uint32_t c0_0 = (r0 < N) ? exp_c[static_cast<size_t>(r0) * e8_cols + c_idx0] : zero_code;
        const uint32_t c1_0 = (r0 < N) ? exp_c[static_cast<size_t>(r0) * e8_cols + c_idx1] : zero_code;
        const uint32_t c0_1 = (r1 < N) ? exp_c[static_cast<size_t>(r1) * e8_cols + c_idx0] : zero_code;
        const uint32_t c1_1 = (r1 < N) ? exp_c[static_cast<size_t>(r1) * e8_cols + c_idx1] : zero_code;
        out_codes_u2[(ks << 5) + lane_id] = make_uint2(c0_0 | (c1_0 << 16), c0_1 | (c1_1 << 16));
        if (exp_r != nullptr) {
            const uint32_t rb0_0 = (r0 < N) ? exp_r[static_cast<size_t>(r0) * e8_cols + c_idx0] : 0u;
            const uint32_t rb1_0 = (r0 < N) ? exp_r[static_cast<size_t>(r0) * e8_cols + c_idx1] : 0u;
            const uint32_t rb0_1 = (r1 < N) ? exp_r[static_cast<size_t>(r1) * e8_cols + c_idx0] : 0u;
            const uint32_t rb1_1 = (r1 < N) ? exp_r[static_cast<size_t>(r1) * e8_cols + c_idx1] : 0u;
            out_res_u32[(ks << 5) + lane_id] = rb0_0 | (rb1_0 << 8) | (rb0_1 << 16) | (rb1_1 << 24);
        }
    }

    for (uint32_t k16 = 0u; k16 < k_16s; ++k16) {
        const uint32_t ks0 = k16 * 16u + tid * 4u;
        uint32_t nib4_0 = 0x8888u;
        uint32_t nib4_1 = 0x8888u;
        if (r0 < N) {
            const uint8_t* drow0 = exp_d + static_cast<size_t>(r0) * n_g64;
            uint32_t v0 = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t d = ((ks0 + j) < k_steps) ? (drow0[ks0 + j] & 0xFu) : 8u;
                v0 |= (d << (j * 4u));
            }
            nib4_0 = v0;
        }
        if (r1 < N) {
            const uint8_t* drow1 = exp_d + static_cast<size_t>(r1) * n_g64;
            uint32_t v1 = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t d = ((ks0 + j) < k_steps) ? (drow1[ks0 + j] & 0xFu) : 8u;
                v1 |= (d << (j * 4u));
            }
            nib4_1 = v1;
        }
        out_d4_u32[(k16 << 5) + lane_id] = nib4_0 | (nib4_1 << 16);
    }
}

} // namespace fq4_enc

extern "C" int fq4_gpu_score_hessian_norms_fp8_blk128(
    const uint8_t*  h_w_fp8,
    const float*    h_scale_inv,
    const uint32_t* h_q_in_signs,
    const uint32_t* h_q_out_signs,
    const float*    h_hess_blks,
    double*         h_out_expert_hw2, // [E]
    uint32_t        E,
    uint32_t        N,
    uint32_t        K
) {
    using namespace fq4_enc;
    if ((N & 127u) != 0u || (K & 127u) != 0u || h_hess_blks == nullptr || h_out_expert_hw2 == nullptr) return -1;
    const size_t NK = static_cast<size_t>(N) * K;
    const uint32_t sn_dim = (N + 127u) >> 7;
    const uint32_t sk_dim = (K + 127u) >> 7;
    const size_t sinv_per_e = static_cast<size_t>(sn_dim) * sk_dim;
    const uint32_t B_E = 16u;

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return -70;

    uint8_t* d_w = nullptr;
    float *d_sinv = nullptr, *d_mat = nullptr, *d_hblk = nullptr, *d_h_buf = nullptr;
    uint32_t *d_qin = nullptr, *d_qout = nullptr;
    double* d_hw2 = nullptr;

    FQ4_CUDA_TRY(cudaMalloc(&d_w, B_E * NK));
    FQ4_CUDA_TRY(cudaMalloc(&d_sinv, B_E * sinv_per_e * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qin, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qout, (N >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_mat, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hblk, static_cast<size_t>(sk_dim) * 128u * 128u * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_h_buf, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hw2, B_E * 8u));

    FQ4_CUDA_TRY(cudaMemcpy(d_qin, h_q_in_signs, (K >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_qout, h_q_out_signs, (N >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hblk, h_hess_blks, static_cast<size_t>(sk_dim) * 128u * 128u * 4u, cudaMemcpyHostToDevice));

    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_w, h_w_fp8 + static_cast<size_t>(e0) * NK, cur * NK, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_sinv, h_scale_inv + static_cast<size_t>(e0) * sinv_per_e, cur * sinv_per_e * 4u, cudaMemcpyHostToDevice));
        kernel_dequant_fp8_blk128_qin<<<dim3(K / 128u, N, cur), 32>>>(d_w, d_sinv, d_qin, d_mat, N, K);
        kernel_apply_qout_and_accum_clusters<<<dim3(K, N / 128u, cur), 32>>>(d_mat, d_qout, nullptr, nullptr, N, K);
        FQ4_CUDA_TRY(cudaMemset(d_hw2, 0, cur * 8u));
        int hrc = apply_block128_hessian(cublas, d_mat, d_hblk, d_h_buf, cur, N, K);
        if (hrc != 0) return hrc;
        kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat, d_h_buf, d_hw2, cur, NK);
        FQ4_CUDA_TRY(cudaMemcpy(h_out_expert_hw2 + e0, d_hw2, cur * 8u, cudaMemcpyDeviceToHost));
    }

    cublasDestroy(cublas);
    cudaFree(d_w); cudaFree(d_sinv); cudaFree(d_qin); cudaFree(d_qout);
    cudaFree(d_mat); cudaFree(d_hblk); cudaFree(d_h_buf); cudaFree(d_hw2);
    return 0;
}

extern "C" int fq4_gpu_encode_e8_nested_fp8_blk128(
    const uint8_t*  h_w_fp8,
    const float*    h_scale_inv,
    const uint32_t* h_q_in_signs,
    const uint32_t* h_q_out_signs,
    const uint32_t* h_hash_keys,
    const uint16_t* h_hash_codes,
    const uint16_t* h_ldlq_u_f16,
    const float*    h_ldlq_hdiag,
    const float*    h_hess_blks,
    const uint8_t*  h_expert_res_mask, // [E] (nullable -> all follow enable_res)
    uint32_t*       h_out_swizzled,
    uint8_t*        h_out_row_bases,
    float*          h_tensor_scales,
    float*          h_res_betas,
    double*         h_stats_out,
    uint16_t        zero_code,
    uint32_t        E,
    uint32_t        N,
    uint32_t        K,
    uint32_t        enable_res
) {
    using namespace fq4_enc;
    if ((N & 127u) != 0u || (K & 127u) != 0u) return -1;
    const size_t NK = static_cast<size_t>(N) * K;
    const uint32_t sn_dim = (N + 127u) >> 7;
    const uint32_t sk_dim = (K + 127u) >> 7;
    const size_t sinv_per_e = static_cast<size_t>(sn_dim) * sk_dim;
    const uint32_t n_tiles = N / 16u;
    const uint32_t k_steps = K / 64u;
    const uint32_t k_16s = (k_steps + 15u) >> 4;
    const size_t codes_words = static_cast<size_t>(n_tiles) * k_steps * 64u;
    const size_t d4_words = static_cast<size_t>(n_tiles) * k_16s * 32u;
    const size_t res_words = enable_res ? (static_cast<size_t>(n_tiles) * k_steps * 32u) : 0u;
    const size_t words_per_e = codes_words + d4_words + res_words;

    const bool use_ldlq = (h_ldlq_u_f16 != nullptr && h_ldlq_hdiag != nullptr && h_hess_blks != nullptr);
    const uint32_t B_E = 16u;

    cublasHandle_t cublas = nullptr;
    if (use_ldlq) {
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return -70;
    }

    uint8_t* d_w = nullptr; float* d_sinv = nullptr;
    uint32_t *d_qin = nullptr, *d_qout = nullptr, *d_hkeys = nullptr;
    uint16_t* d_hcodes = nullptr;
    float *d_mat = nullptr, *d_target = nullptr, *d_wtilde1 = nullptr, *d_wtilde2 = nullptr;
    uint8_t *d_row_modes = nullptr, *d_out_d4 = nullptr, *d_out_res = nullptr, *d_res_mask = nullptr;
    uint16_t* d_out_codes = nullptr;
    uint32_t* d_swiz = nullptr;
    float *d_amax = nullptr, *d_tsc = nullptr, *d_beta = nullptr;
    double *d_nw2 = nullptr, *d_g11 = nullptr, *d_g12 = nullptr, *d_g22 = nullptr;
    double *d_b1 = nullptr, *d_b2 = nullptr, *d_esq = nullptr, *d_hw2 = nullptr, *d_hesq = nullptr;
    __half* d_u_f16 = nullptr;
    float *d_hdiag = nullptr, *d_hblk = nullptr, *d_h_buf = nullptr, *d_h_buf2 = nullptr;

    FQ4_CUDA_TRY(cudaMalloc(&d_w, B_E * NK));
    FQ4_CUDA_TRY(cudaMalloc(&d_sinv, B_E * sinv_per_e * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qin, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qout, (N >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hkeys, HASH_CAP * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hcodes, HASH_CAP * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_mat, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_target, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_wtilde1, B_E * NK * 4u));
    if (enable_res) {
        FQ4_CUDA_TRY(cudaMalloc(&d_wtilde2, B_E * NK * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_out_res, B_E * (NK >> 3)));
        if (h_expert_res_mask != nullptr) {
            FQ4_CUDA_TRY(cudaMalloc(&d_res_mask, B_E));
        }
    }
    FQ4_CUDA_TRY(cudaMalloc(&d_row_modes, static_cast<size_t>(B_E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_codes, B_E * (NK >> 3) * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_d4, B_E * (NK >> 6)));
    FQ4_CUDA_TRY(cudaMalloc(&d_swiz, B_E * words_per_e * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_amax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tsc, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_beta, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_nw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_g11, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_g12, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_g22, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_b1, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_b2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_esq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hesq, B_E * 8u));

    if (use_ldlq) {
        FQ4_CUDA_TRY(cudaMalloc(&d_u_f16, static_cast<size_t>(sk_dim) * 8256u * 2u));
        FQ4_CUDA_TRY(cudaMalloc(&d_hdiag, static_cast<size_t>(K) * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_hblk, static_cast<size_t>(sk_dim) * 128u * 128u * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_h_buf, B_E * NK * 4u));
        if (enable_res) FQ4_CUDA_TRY(cudaMalloc(&d_h_buf2, B_E * NK * 4u));
        FQ4_CUDA_TRY(cudaMemcpy(d_u_f16, h_ldlq_u_f16, static_cast<size_t>(sk_dim) * 8256u * 2u, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_hdiag, h_ldlq_hdiag, static_cast<size_t>(K) * 4u, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_hblk, h_hess_blks, static_cast<size_t>(sk_dim) * 128u * 128u * 4u, cudaMemcpyHostToDevice));
    }

    FQ4_CUDA_TRY(cudaMemcpy(d_qin, h_q_in_signs, (K >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_qout, h_q_out_signs, (N >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hkeys, h_hash_keys, HASH_CAP * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hcodes, h_hash_codes, HASH_CAP * 2u, cudaMemcpyHostToDevice));

    auto run_rayleigh_solve = [&](uint32_t cur) -> int {
        FQ4_CUDA_TRY(cudaMemset(d_g11, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_g12, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_g22, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_b1,  0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_b2,  0, cur * 8u));
        if (enable_res) {
            if (use_ldlq) {
                int hrc1 = apply_block128_hessian(cublas, d_wtilde1, d_hblk, d_h_buf, cur, N, K);
                if (hrc1 != 0) return hrc1;
                int hrc2 = apply_block128_hessian(cublas, d_wtilde2, d_hblk, d_h_buf2, cur, N, K);
                if (hrc2 != 0) return hrc2;
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_h_buf,  d_g11, cur, NK);
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_h_buf2, d_g12, cur, NK);
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde2, d_h_buf2, d_g22, cur, NK);
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_h_buf,  d_b1,  cur, NK);
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_h_buf2, d_b2,  cur, NK);
            } else {
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_wtilde1, d_g11, cur, NK);
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_wtilde2, d_g12, cur, NK);
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde2, d_wtilde2, d_g22, cur, NK);
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_wtilde1, d_b1,  cur, NK);
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_wtilde2, d_b2,  cur, NK);
            }
            kernel_solve_nested_rayleigh_and_err<<<dim3(256, cur), 256>>>(
                d_mat, d_wtilde1, d_wtilde2, d_res_mask, d_g11, d_g12, d_g22, d_b1, d_b2,
                d_amax, d_target, d_tsc, d_beta, cur, NK);
        } else {
            if (use_ldlq) {
                int hrc1 = apply_block128_hessian(cublas, d_wtilde1, d_hblk, d_h_buf, cur, N, K);
                if (hrc1 != 0) return hrc1;
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_h_buf, d_b1,  cur, NK);
                kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_h_buf, d_g11, cur, NK);
            } else {
                kernel_rayleigh_accum<<<dim3(256, cur), 256>>>(d_mat, d_wtilde1, d_b1, d_g11, cur, NK);
            }
            kernel_post_lattice_error<<<dim3(256, cur), 256>>>(d_mat, d_wtilde1, d_b1, d_g11, d_amax, d_target, d_tsc, cur, NK);
        }
        return 0;
    };

    double total_nw2 = 0.0, total_err2 = 0.0, total_hw2 = 0.0, total_herr2 = 0.0;
    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_w, h_w_fp8 + static_cast<size_t>(e0) * NK, cur * NK, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_sinv, h_scale_inv + static_cast<size_t>(e0) * sinv_per_e, cur * sinv_per_e * 4u, cudaMemcpyHostToDevice));
        if (d_res_mask != nullptr) {
            FQ4_CUDA_TRY(cudaMemcpy(d_res_mask, h_expert_res_mask + e0, cur, cudaMemcpyHostToDevice));
        }

        kernel_dequant_fp8_blk128_qin<<<dim3(K / 128u, N, cur), 32>>>(d_w, d_sinv, d_qin, d_mat, N, K);
        kernel_apply_qout_and_accum_clusters<<<dim3(K, N / 128u, cur), 32>>>(d_mat, d_qout, nullptr, nullptr, N, K);

        FQ4_CUDA_TRY(cudaMemset(d_amax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_nw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_esq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_hw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_hesq, 0, cur * 8u));
        if (enable_res) {
            FQ4_CUDA_TRY(cudaMemset(d_wtilde2, 0, cur * NK * 4u));
            FQ4_CUDA_TRY(cudaMemset(d_out_res, 0, cur * (NK >> 3)));
        }

        kernel_stats_amax_sq<<<dim3(256, cur), 256>>>(d_mat, d_amax, d_nw2, cur, NK);
        if (use_ldlq) {
            int hrc = apply_block128_hessian(cublas, d_mat, d_hblk, d_h_buf, cur, N, K);
            if (hrc != 0) return hrc;
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat, d_h_buf, d_hw2, cur, NK);
        }

        // Pass 1: Heuristic alpha_init -> Block-LDLQ (full 0..=15 nibble search) -> exact Rayleigh.
        kernel_compute_row_modes_e8_g64<<<dim3(N, cur), 32>>>(d_mat, d_amax, nullptr, d_row_modes, cur, N, K);
        kernel_e8_g64_ldlq_quantize_batch<<<dim3((N + 31u) / 32u, K / 128u, cur), 32>>>(
            d_mat, d_amax, nullptr, nullptr, d_res_mask, d_row_modes, d_u_f16, d_hdiag, d_hkeys, d_hcodes,
            d_out_codes, d_out_res, d_out_d4, d_wtilde1, d_wtilde2,
            zero_code, cur, N, K, enable_res, 0u, 15u);
        int rrc1 = run_rayleigh_solve(cur);
        if (rrc1 != 0) return rrc1;

        // Pass 2: Re-center row_modes & Block-LDLQ on exact Pass-1 Rayleigh (focused 5..=11 nibbles).
        kernel_compute_row_modes_e8_g64<<<dim3(N, cur), 32>>>(d_mat, d_amax, d_tsc, d_row_modes, cur, N, K);
        kernel_e8_g64_ldlq_quantize_batch<<<dim3((N + 31u) / 32u, K / 128u, cur), 32>>>(
            d_mat, d_amax, d_tsc, enable_res ? d_beta : nullptr, d_res_mask, d_row_modes, d_u_f16, d_hdiag, d_hkeys, d_hcodes,
            d_out_codes, d_out_res, d_out_d4, d_wtilde1, d_wtilde2,
            zero_code, cur, N, K, enable_res, 5u, 11u);
        int rrc2 = run_rayleigh_solve(cur);
        if (rrc2 != 0) return rrc2;

        // Pass 3: Strictly monotonic reverse-sweep 128x128 Block-Hessian Coordinate-Descent polish (32 lanes/warp).
        if (use_ldlq) {
            kernel_e8_g64_cd_polish_batch<<<dim3((N + 31u) / 32u, K / 128u, cur), 32>>>(
                d_mat, d_tsc, enable_res ? d_beta : nullptr, d_res_mask, d_row_modes, d_hblk, d_hkeys, d_hcodes,
                d_out_codes, d_out_res, d_out_d4, d_wtilde1, d_wtilde2,
                zero_code, cur, N, K, enable_res);
            int rrc3 = run_rayleigh_solve(cur);
            if (rrc3 != 0) return rrc3;
        }

        kernel_final_err_sq<<<dim3(256, cur), 256>>>(d_target, d_esq, cur, NK);
        if (use_ldlq) {
            int hrc = apply_block128_hessian(cublas, d_target, d_hblk, d_h_buf, cur, N, K);
            if (hrc != 0) return hrc;
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_target, d_h_buf, d_hesq, cur, NK);
        }

        kernel_swizzle_e8_g64_batch<<<dim3(n_tiles, cur), 32>>>(
            d_out_codes, d_out_res, d_out_d4, d_swiz, zero_code, cur, N, K);
        FQ4_CUDA_TRY(cudaGetLastError());

        FQ4_CUDA_TRY(cudaMemcpy(h_out_swizzled + static_cast<size_t>(e0) * words_per_e, d_swiz, cur * words_per_e * 4u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_out_row_bases + static_cast<size_t>(e0) * N, d_row_modes, static_cast<size_t>(cur) * N, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_tensor_scales + e0, d_tsc, cur * 4u, cudaMemcpyDeviceToHost));
        if (enable_res && h_res_betas != nullptr) {
            FQ4_CUDA_TRY(cudaMemcpy(h_res_betas + e0, d_beta, cur * 4u, cudaMemcpyDeviceToHost));
        }

        std::vector<double> h_nw(cur), h_es(cur);
        FQ4_CUDA_TRY(cudaMemcpy(h_nw.data(), d_nw2, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_es.data(), d_esq, cur * 8u, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < cur; ++i) { total_nw2 += h_nw[i]; total_err2 += h_es[i]; }
        if (use_ldlq) {
            std::vector<double> h_hw(cur), h_he(cur);
            FQ4_CUDA_TRY(cudaMemcpy(h_hw.data(), d_hw2, cur * 8u, cudaMemcpyDeviceToHost));
            FQ4_CUDA_TRY(cudaMemcpy(h_he.data(), d_hesq, cur * 8u, cudaMemcpyDeviceToHost));
            for (uint32_t i = 0; i < cur; ++i) { total_hw2 += h_hw[i]; total_herr2 += h_he[i]; }
        }
    }
    h_stats_out[0] = total_nw2;
    h_stats_out[1] = total_err2;
    h_stats_out[2] = use_ldlq ? total_hw2 : total_nw2;
    h_stats_out[3] = use_ldlq ? total_herr2 : total_err2;

    if (cublas != nullptr) cublasDestroy(cublas);
    cudaFree(d_w); cudaFree(d_sinv); cudaFree(d_qin); cudaFree(d_qout);
    cudaFree(d_hkeys); cudaFree(d_hcodes);
    cudaFree(d_mat); cudaFree(d_target); cudaFree(d_wtilde1);
    if (enable_res) {
        cudaFree(d_wtilde2); cudaFree(d_out_res);
        if (d_res_mask != nullptr) cudaFree(d_res_mask);
    }
    cudaFree(d_row_modes); cudaFree(d_out_codes); cudaFree(d_out_d4); cudaFree(d_swiz);
    cudaFree(d_amax); cudaFree(d_tsc); cudaFree(d_beta);
    cudaFree(d_nw2); cudaFree(d_g11); cudaFree(d_g12); cudaFree(d_g22);
    cudaFree(d_b1); cudaFree(d_b2); cudaFree(d_esq); cudaFree(d_hw2); cudaFree(d_hesq);
    if (use_ldlq) {
        cudaFree(d_u_f16); cudaFree(d_hdiag); cudaFree(d_hblk); cudaFree(d_h_buf);
        if (enable_res) cudaFree(d_h_buf2);
    }
    return 0;
}

namespace fq4_enc {

__global__ void kernel_dequant_nvfp4_to_f32(
    const uint8_t* __restrict__ w_packed,   // [cur, N * (K / 2)]
    const uint8_t* __restrict__ w_scales,   // [cur, N * (K / 16)]
    const float*   __restrict__ t_scales,   // [cur]
    float*         __restrict__ out_mat,    // [cur, N * K]
    uint32_t N,
    uint32_t K
) {
    const uint32_t e = blockIdx.y;
    const size_t half_K = static_cast<size_t>(K >> 1);
    const size_t sc_K   = static_cast<size_t>(K >> 4);
    const size_t half_NK = static_cast<size_t>(N) * half_K;
    const uint8_t* ep = w_packed + static_cast<size_t>(e) * half_NK;
    const uint8_t* es = w_scales + static_cast<size_t>(e) * static_cast<size_t>(N) * sc_K;
    float* dst = out_mat + static_cast<size_t>(e) * static_cast<size_t>(N) * K;
    const float s2 = t_scales[e];

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < half_NK;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t row = idx / half_K;
        const size_t cb  = idx - row * half_K;
        const uint8_t raw = ep[idx];
        const float eff = s2 * ue4m3_to_f32_dev(es[row * sc_K + (cb >> 3)]);
        const size_t out_off = row * K + (cb << 1);
        dst[out_off]      = kE2m1Lut[raw & 0xFu] * eff;
        dst[out_off + 1u] = kE2m1Lut[raw >> 4]   * eff;
    }
}

// High-occupancy (`0` SMEM, `256` threads/CTA) RTN quantizer for `E8-16-G64` and `Nested E8-24-G64`.
// 1 thread processes one 64-weight group `(b_e, row, g64)` independently at full SM121 occupancy.
__global__ __launch_bounds__(256)
void kernel_e8_g64_fast_quantize_batch(
    const float*    __restrict__ target_mat,      // [B_E, N, K]
    const float*    __restrict__ t_amax,          // [B_E]
    const float*    __restrict__ alpha_override,  // [B_E] (nullable)
    const float*    __restrict__ beta_override,   // [B_E] (nullable)
    const uint8_t*  __restrict__ expert_res_mask, // [B_E] (nullable)
    const uint8_t*  __restrict__ row_modes,       // [B_E, N]
    const uint32_t* __restrict__ hash_keys,       // [131072]
    const uint16_t* __restrict__ hash_codes,      // [131072]
    uint16_t*       __restrict__ out_codes,       // [B_E, N, K/8]
    uint8_t*        __restrict__ out_res,         // [B_E, N, K/8] (nullable)
    uint8_t*        __restrict__ out_d4,          // [B_E, N, K/64]
    float*          __restrict__ w_tilde1,        // [B_E, N, K]
    float*          __restrict__ w_tilde2,        // [B_E, N, K] (nullable)
    uint16_t zero_code,
    uint32_t B_E, uint32_t N, uint32_t K,
    uint32_t enable_res,
    uint32_t nib_lo,
    uint32_t nib_hi
) {
    const uint32_t n_g64 = K >> 6;
    const size_t total_g = static_cast<size_t>(N) * n_g64;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t b_e = blockIdx.y;
    if (b_e >= B_E || gid >= total_g) return;

    const uint32_t row = static_cast<uint32_t>(gid / n_g64);
    const uint32_t g64 = static_cast<uint32_t>(gid - static_cast<size_t>(row) * n_g64);
    const uint32_t k_off = g64 << 6;
    const uint32_t n_c8 = K >> 3;

    const bool e_res = (enable_res != 0u) && (expert_res_mask == nullptr || expert_res_mask[b_e] != 0u);
    const float alpha_heur = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const float alpha_ov = (alpha_override != nullptr) ? alpha_override[b_e] : 0.0f;
    const float alpha_init = (alpha_ov > 1e-30f) ? alpha_ov : alpha_heur;
    const float beta_raw = (e_res && beta_override != nullptr) ? beta_override[b_e] : 0.5f;
    const float beta_eff = (beta_raw >= 0.25f && beta_raw <= 0.75f) ? beta_raw : 0.5f;
    const float inv_beta = 1.0f / beta_eff;
    const int32_t mode_b = static_cast<int32_t>(row_modes[static_cast<size_t>(b_e) * N + row]);

    const size_t row_off = (static_cast<size_t>(b_e) * N + row) * K + k_off;
    const float* w_grp = target_mat + row_off;
    float* wt1_grp = w_tilde1 + row_off;
    float* wt2_grp = (e_res && w_tilde2 != nullptr) ? (w_tilde2 + row_off) : nullptr;
    uint16_t* oc_grp = out_codes + (static_cast<size_t>(b_e) * N + row) * n_c8 + (g64 << 3);
    uint8_t*  or_grp = (e_res && out_res != nullptr)
        ? (out_res + (static_cast<size_t>(b_e) * N + row) * n_c8 + (g64 << 3))
        : nullptr;
    uint8_t*  od_ptr = out_d4 + (static_cast<size_t>(b_e) * N + row) * n_g64 + g64;

    float g_max = 0.0f;
    for (uint32_t j = 0u; j < 64u; ++j) {
        g_max = fmaxf(g_max, fabsf(w_grp[j]));
    }
    if (g_max == 0.0f) {
        *od_ptr = 8u;
        for (uint32_t v = 0u; v < 8u; ++v) {
            oc_grp[v] = zero_code;
            if (or_grp != nullptr) or_grp[v] = 0u;
        }
        for (uint32_t j = 0u; j < 64u; ++j) {
            wt1_grp[j] = 0.0f;
            if (wt2_grp != nullptr) wt2_grp[j] = 0.0f;
        }
        return;
    }

    float best_loss = 1e30f;
    uint8_t best_nib = 8u;
    uint8_t best_b = d4_nib_to_ue4m3_enc(8u, mode_b);
    uint8_t prev_b = 0xFFu;

    for (uint32_t nib = nib_lo; nib <= nib_hi; ++nib) {
        const uint8_t b = d4_nib_to_ue4m3_enc(nib, mode_b);
        if (b == prev_b) continue;
        prev_b = b;
        const float sb = ue4m3_to_f32_dev(b);
        const float eff_s = alpha_init * sb;
        if (!(eff_s > 0.0f)) continue;
        const float inv_s = 1.0f / eff_s;
        const float eff_s_sq = eff_s * eff_s;

        float loss = 0.0f;
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t vc = v * 8u;
            float wv[8], xv[8], u1[8], u2[8], utot[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wv[j] = w_grp[vc + j];
                xv[j] = wv[j] * inv_s;
            }
            uint16_t c1;
            encode_conway_sloane_ec_dev(xv, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c1, u1);
            if (e_res) {
                float rv[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) rv[j] = (xv[j] - u1[j]) * inv_beta;
                uint8_t rb;
                encode_c241_dev(rv, rb, u2);
                #pragma unroll
                for (int j = 0; j < 8; ++j) utot[j] = u1[j] + beta_eff * u2[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) utot[j] = u1[j];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float qerr = wv[j] - eff_s * utot[j];
                loss += qerr * qerr;
            }
        }
        if (loss < best_loss) {
            best_loss = loss;
            best_nib = static_cast<uint8_t>(nib);
            best_b = b;
        }
    }

    const float sb = ue4m3_to_f32_dev(best_b);
    const float best_eff_s = alpha_init * sb;
    const float inv_s = 1.0f / best_eff_s;
    const float eff_s_sq = best_eff_s * best_eff_s;
    *od_ptr = best_nib;

    for (uint32_t v = 0u; v < 8u; ++v) {
        const uint32_t vc = v * 8u;
        float wv[8], xv[8], u1[8], u2[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wv[j] = w_grp[vc + j];
            xv[j] = wv[j] * inv_s;
        }
        uint16_t c1;
        encode_conway_sloane_ec_dev(xv, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c1, u1);
        oc_grp[v] = c1;
        if (e_res) {
            float rv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) rv[j] = (xv[j] - u1[j]) * inv_beta;
            uint8_t rb;
            encode_c241_dev(rv, rb, u2);
            if (or_grp != nullptr) or_grp[v] = rb;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wt1_grp[vc + j] = sb * u1[j];
                if (wt2_grp != nullptr) wt2_grp[vc + j] = sb * u2[j];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wt1_grp[vc + j] = sb * u1[j];
            }
        }
    }
}

} // namespace fq4_enc

extern "C" int fq4_gpu_encode_e8_nested_from_nvfp4(
    const uint8_t*  h_in_packed_e2m1,   // [E, N, K/2] ALREADY rotated by (Q_in, Q_out)
    const uint8_t*  h_in_scales_ue4m3,  // [E, N, K/16]
    const float*    h_in_tensor_scales, // [E]
    const uint32_t* h_hash_keys,
    const uint16_t* h_hash_codes,
    const uint8_t*  h_expert_res_mask,  // [E] (nullable -> all follow enable_res)
    uint32_t*       h_out_swizzled,
    uint8_t*        h_out_row_bases,
    float*          h_tensor_scales,
    float*          h_res_betas,
    double*         h_stats_out,
    uint16_t        zero_code,
    uint32_t        E,
    uint32_t        N,
    uint32_t        K,
    uint32_t        enable_res
) {
    using namespace fq4_enc;
    if ((N & 127u) != 0u || (K & 127u) != 0u) return -1;
    const size_t NK = static_cast<size_t>(N) * K;
    const size_t p_per_e = NK >> 1;
    const size_t s_per_e = NK >> 4;
    const uint32_t n_tiles = N / 16u;
    const uint32_t k_steps = K / 64u;
    const uint32_t k_16s = (k_steps + 15u) >> 4;
    const size_t codes_words = static_cast<size_t>(n_tiles) * k_steps * 64u;
    const size_t d4_words = static_cast<size_t>(n_tiles) * k_16s * 32u;
    const size_t res_words = enable_res ? (static_cast<size_t>(n_tiles) * k_steps * 32u) : 0u;
    const size_t words_per_e = codes_words + d4_words + res_words;
    const uint32_t B_E = 16u;

    uint8_t *d_in_p = nullptr, *d_in_s = nullptr;
    float *d_in_ts = nullptr;
    uint32_t* d_hkeys = nullptr;
    uint16_t* d_hcodes = nullptr;
    float *d_mat = nullptr, *d_target = nullptr, *d_wtilde1 = nullptr, *d_wtilde2 = nullptr;
    uint8_t *d_row_modes = nullptr, *d_out_d4 = nullptr, *d_out_res = nullptr, *d_res_mask = nullptr;
    uint16_t* d_out_codes = nullptr;
    uint32_t* d_swiz = nullptr;
    float *d_amax = nullptr, *d_tsc = nullptr, *d_beta = nullptr;
    double *d_nw2 = nullptr, *d_g11 = nullptr, *d_g12 = nullptr, *d_g22 = nullptr;
    double *d_b1 = nullptr, *d_b2 = nullptr, *d_esq = nullptr;

    FQ4_CUDA_TRY(cudaMalloc(&d_in_p, B_E * p_per_e));
    FQ4_CUDA_TRY(cudaMalloc(&d_in_s, B_E * s_per_e));
    FQ4_CUDA_TRY(cudaMalloc(&d_in_ts, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hkeys, HASH_CAP * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hcodes, HASH_CAP * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_mat, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_target, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_wtilde1, B_E * NK * 4u));
    if (enable_res) {
        FQ4_CUDA_TRY(cudaMalloc(&d_wtilde2, B_E * NK * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_out_res, B_E * (NK >> 3)));
        if (h_expert_res_mask != nullptr) {
            FQ4_CUDA_TRY(cudaMalloc(&d_res_mask, B_E));
        }
    }
    FQ4_CUDA_TRY(cudaMalloc(&d_row_modes, static_cast<size_t>(B_E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_codes, B_E * (NK >> 3) * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_d4, B_E * (NK >> 6)));
    FQ4_CUDA_TRY(cudaMalloc(&d_swiz, B_E * words_per_e * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_amax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tsc, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_beta, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_nw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_g11, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_g12, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_g22, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_b1, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_b2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_esq, B_E * 8u));

    FQ4_CUDA_TRY(cudaMemcpy(d_hkeys, h_hash_keys, HASH_CAP * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hcodes, h_hash_codes, HASH_CAP * 2u, cudaMemcpyHostToDevice));

    auto run_rayleigh = [&](uint32_t cur) -> int {
        FQ4_CUDA_TRY(cudaMemset(d_g11, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_g12, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_g22, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_b1,  0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_b2,  0, cur * 8u));
        if (enable_res) {
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_wtilde1, d_g11, cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_wtilde2, d_g12, cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde2, d_wtilde2, d_g22, cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_wtilde1, d_b1,  cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_wtilde2, d_b2,  cur, NK);
            kernel_solve_nested_rayleigh_and_err<<<dim3(256, cur), 256>>>(
                d_mat, d_wtilde1, d_wtilde2, d_res_mask, d_g11, d_g12, d_g22, d_b1, d_b2,
                d_amax, d_target, d_tsc, d_beta, cur, NK);
        } else {
            kernel_rayleigh_accum<<<dim3(256, cur), 256>>>(d_mat, d_wtilde1, d_b1, d_g11, cur, NK);
            kernel_post_lattice_error<<<dim3(256, cur), 256>>>(
                d_mat, d_wtilde1, d_b1, d_g11, d_amax, d_target, d_tsc, cur, NK);
        }
        return 0;
    };

    double total_nw2 = 0.0, total_err2 = 0.0;
    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_in_p, h_in_packed_e2m1 + static_cast<size_t>(e0) * p_per_e, cur * p_per_e, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_in_s, h_in_scales_ue4m3 + static_cast<size_t>(e0) * s_per_e, cur * s_per_e, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_in_ts, h_in_tensor_scales + e0, cur * 4u, cudaMemcpyHostToDevice));
        if (d_res_mask != nullptr) {
            FQ4_CUDA_TRY(cudaMemcpy(d_res_mask, h_expert_res_mask + e0, cur, cudaMemcpyHostToDevice));
        }

        kernel_dequant_nvfp4_to_f32<<<dim3(512, cur), 256>>>(d_in_p, d_in_s, d_in_ts, d_mat, N, K);

        FQ4_CUDA_TRY(cudaMemset(d_amax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_nw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_esq, 0, cur * 8u));
        if (enable_res) {
            FQ4_CUDA_TRY(cudaMemset(d_wtilde2, 0, cur * NK * 4u));
            FQ4_CUDA_TRY(cudaMemset(d_out_res, 0, cur * (NK >> 3)));
        }

        kernel_stats_amax_sq<<<dim3(256, cur), 256>>>(d_mat, d_amax, d_nw2, cur, NK);

        // Pass 1: High-occupancy 0-SMEM search (4..=12 nibbles) -> exact Rayleigh scale solve.
        const uint32_t g_blocks = static_cast<uint32_t>(((static_cast<size_t>(N) * (K >> 6)) + 255u) / 256u);
        kernel_compute_row_modes_e8_g64<<<dim3(N, cur), 32>>>(d_mat, d_amax, nullptr, d_row_modes, cur, N, K);
        kernel_e8_g64_fast_quantize_batch<<<dim3(g_blocks, cur), 256>>>(
            d_mat, d_amax, nullptr, nullptr, d_res_mask, d_row_modes, d_hkeys, d_hcodes,
            d_out_codes, d_out_res, d_out_d4, d_wtilde1, d_wtilde2,
            zero_code, cur, N, K, enable_res, 4u, 12u);
        int rrc1 = run_rayleigh(cur);
        if (rrc1 != 0) return rrc1;

        // Pass 2: Re-center row_modes on exact Pass-1 Rayleigh (focused 6..=10 nibbles).
        kernel_compute_row_modes_e8_g64<<<dim3(N, cur), 32>>>(d_mat, d_amax, d_tsc, d_row_modes, cur, N, K);
        kernel_e8_g64_fast_quantize_batch<<<dim3(g_blocks, cur), 256>>>(
            d_mat, d_amax, d_tsc, enable_res ? d_beta : nullptr, d_res_mask, d_row_modes, d_hkeys, d_hcodes,
            d_out_codes, d_out_res, d_out_d4, d_wtilde1, d_wtilde2,
            zero_code, cur, N, K, enable_res, 6u, 10u);
        int rrc2 = run_rayleigh(cur);
        if (rrc2 != 0) return rrc2;

        kernel_final_err_sq<<<dim3(256, cur), 256>>>(d_target, d_esq, cur, NK);
        kernel_swizzle_e8_g64_batch<<<dim3(n_tiles, cur), 32>>>(
            d_out_codes, d_out_res, d_out_d4, d_swiz, zero_code, cur, N, K);
        FQ4_CUDA_TRY(cudaGetLastError());

        FQ4_CUDA_TRY(cudaMemcpy(h_out_swizzled + static_cast<size_t>(e0) * words_per_e, d_swiz, cur * words_per_e * 4u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_out_row_bases + static_cast<size_t>(e0) * N, d_row_modes, static_cast<size_t>(cur) * N, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_tensor_scales + e0, d_tsc, cur * 4u, cudaMemcpyDeviceToHost));
        if (enable_res && h_res_betas != nullptr) {
            FQ4_CUDA_TRY(cudaMemcpy(h_res_betas + e0, d_beta, cur * 4u, cudaMemcpyDeviceToHost));
        }

        std::vector<double> h_nw(cur), h_es(cur);
        FQ4_CUDA_TRY(cudaMemcpy(h_nw.data(), d_nw2, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_es.data(), d_esq, cur * 8u, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < cur; ++i) { total_nw2 += h_nw[i]; total_err2 += h_es[i]; }
    }
    h_stats_out[0] = total_nw2;
    h_stats_out[1] = total_err2;

    cudaFree(d_in_p); cudaFree(d_in_s); cudaFree(d_in_ts);
    cudaFree(d_hkeys); cudaFree(d_hcodes);
    cudaFree(d_mat); cudaFree(d_target); cudaFree(d_wtilde1);
    if (enable_res) {
        cudaFree(d_wtilde2); cudaFree(d_out_res);
        if (d_res_mask != nullptr) cudaFree(d_res_mask);
    }
    cudaFree(d_row_modes); cudaFree(d_out_codes); cudaFree(d_out_d4); cudaFree(d_swiz);
    cudaFree(d_amax); cudaFree(d_tsc); cudaFree(d_beta);
    cudaFree(d_nw2); cudaFree(d_g11); cudaFree(d_g12); cudaFree(d_g22);
    cudaFree(d_b1); cudaFree(d_b2); cudaFree(d_esq);
    return 0;
}

// ============================================================================
// Full-Matrix `K x K` (`4096x4096` / `2048x2048`) Block-64 LDLQ + cuSOLVER
// Reverse Cholesky + Full-Matrix Rayleigh Encoder (`fq4_gpu_encode_e8_nested_full_ldlq_fp8_blk128`)
// ============================================================================
namespace fq4_enc {

__global__ void kernel_build_rev_damped_f64(
    const float* __restrict__ h_in,   // [K, K]
    double*      __restrict__ a_rev,  // [K, K] col-major symmetric reversed
    double damp,
    uint32_t K
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= K || c >= K) return;
    const uint32_t i = K - 1u - r;
    const uint32_t j = K - 1u - c;
    const double sym = 0.5 * (static_cast<double>(h_in[static_cast<size_t>(i) * K + j]) +
                              static_cast<double>(h_in[static_cast<size_t>(j) * K + i]));
    double v = sym;
    if (r == c) {
        if (v < 0.0) v = 0.0;
        v += damp;
    }
    a_rev[static_cast<size_t>(c) * K + r] = v;
}

__global__ void kernel_extract_u_d_from_chol_rev(
    const double* __restrict__ l_rev,  // [K, K] col-major lower triangular L from A_rev = L L^T
    float*        __restrict__ u_out,  // [K, K] row-major unit upper triangular U
    float*        __restrict__ d_out,  // [K] Schur diagonal D
    uint32_t K
) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= K || j >= K) return;
    if (i > j) {
        u_out[static_cast<size_t>(i) * K + j] = 0.0f;
        return;
    }
    const uint32_t r = K - 1u - i;
    const uint32_t c = K - 1u - j;
    const double l_cc = l_rev[static_cast<size_t>(c) * K + c];
    if (i == j) {
        d_out[i] = static_cast<float>(l_cc * l_cc);
        u_out[static_cast<size_t>(i) * K + j] = 1.0f;
    } else {
        const double l_rc = l_rev[static_cast<size_t>(c) * K + r];
        u_out[static_cast<size_t>(i) * K + j] = static_cast<float>((l_cc > 1e-18) ? (l_rc / l_cc) : 0.0);
    }
}

__global__ __launch_bounds__(128, 1)
void kernel_e8_g64_ldlq_slab64_batch(
    const float*    __restrict__ target_mat,      // [B_E, N, K]
    const float*    __restrict__ fb_mat,          // [B_E, N, K] accumulated cross-slab error feedback
    const float*    __restrict__ t_amax,          // [B_E]
    const float*    __restrict__ alpha_override,  // [B_E] (nullable)
    const float*    __restrict__ beta_override,   // [B_E] (nullable)
    const uint8_t*  __restrict__ expert_res_mask, // [B_E] (nullable)
    const uint8_t*  __restrict__ row_modes,       // [B_E, N]
    const float*    __restrict__ u_full_f32,      // [K, K] row-major unit upper triangular U
    const float*    __restrict__ h_diag_f32,      // [K] Schur diagonal D_j
    const uint32_t* __restrict__ hash_keys,       // [131072]
    const uint16_t* __restrict__ hash_codes,      // [131072]
    uint16_t*       __restrict__ out_codes,       // [B_E, N, K/8]
    uint8_t*        __restrict__ out_res,         // [B_E, N, K/8] (nullable)
    uint8_t*        __restrict__ out_d4,          // [B_E, N, K/64]
    float*          __restrict__ w_tilde1,        // [B_E, N, K]
    float*          __restrict__ w_tilde2,        // [B_E, N, K] (nullable)
    float*          __restrict__ err_slab,        // [B_E * N, 64] exact slab error (w_orig - w_hat)
    uint16_t zero_code,
    uint32_t B_E, uint32_t N, uint32_t K,
    uint32_t g_slab,
    uint32_t enable_res,
    uint32_t nib_lo,
    uint32_t nib_hi
) {
    __shared__ float  s_U64[64][64];      // 16.0 KB shared by all 128 threads (4 warps)
    __shared__ float  s_hd64[64];         //  0.25 KB
    __shared__ __half s_fb_trial[128][66];// 16.5 KB (total 32.75 KB -> 4x warp occupancy!)

    const uint32_t tid = threadIdx.x;
    const uint32_t row = blockIdx.x * 128u + tid;
    const uint32_t b_e = blockIdx.y;
    const uint32_t k0 = g_slab * 64u;
    if (b_e >= B_E || k0 >= K) return;

    for (uint32_t idx = tid; idx < 4096u; idx += 128u) {
        const uint32_t r = idx >> 6;
        const uint32_t c = idx & 63u;
        s_U64[r][c] = u_full_f32[static_cast<size_t>(k0 + r) * K + (k0 + c)];
    }
    if (tid < 64u) {
        s_hd64[tid] = h_diag_f32[k0 + tid];
    }
    __syncthreads();

    if (row >= N) return;

    const bool e_res = (enable_res != 0u) && (expert_res_mask == nullptr || expert_res_mask[b_e] != 0u);
    const float alpha_heur = fmaxf(t_amax[b_e] / (112.0f * 2.8f), 1e-30f);
    const float alpha_ov = (alpha_override != nullptr) ? alpha_override[b_e] : 0.0f;
    const float alpha_init = (alpha_ov > 1e-30f) ? alpha_ov : alpha_heur;
    const float beta_raw = (e_res && beta_override != nullptr) ? beta_override[b_e] : 0.5f;
    const float beta_eff = (beta_raw >= 0.25f && beta_raw <= 0.75f) ? beta_raw : 0.5f;
    const float inv_beta = 1.0f / beta_eff;
    const int32_t mode_b = static_cast<int32_t>(row_modes[static_cast<size_t>(b_e) * N + row]);

    const size_t global_row = static_cast<size_t>(b_e) * N + row;
    const size_t row_k0 = global_row * K + k0;
    const uint32_t n_g64 = K >> 6;
    const uint32_t n_c8 = K >> 3;

    const float* w_blk = target_mat + row_k0;
    const float* fb_in = fb_mat + row_k0;
    float* wt1_blk = w_tilde1 + row_k0;
    float* wt2_blk = (e_res && w_tilde2 != nullptr) ? (w_tilde2 + row_k0) : nullptr;
    uint16_t* oc_grp = out_codes + global_row * n_c8 + (g_slab << 3);
    uint8_t*  or_grp = (e_res && out_res != nullptr) ? (out_res + global_row * n_c8 + (g_slab << 3)) : nullptr;
    uint8_t*  od_ptr = out_d4 + global_row * n_g64 + g_slab;
    float*    es_row = err_slab + global_row * 64u;

    float g_max = 0.0f;
    for (uint32_t j = 0u; j < 64u; ++j) {
        g_max = fmaxf(g_max, fabsf(w_blk[j] + fb_in[j]));
    }
    if (g_max == 0.0f) {
        *od_ptr = 8u;
        for (uint32_t v = 0u; v < 8u; ++v) {
            oc_grp[v] = zero_code;
            if (or_grp != nullptr) or_grp[v] = 0u;
        }
        for (uint32_t j = 0u; j < 64u; ++j) {
            wt1_blk[j] = 0.0f;
            if (wt2_blk != nullptr) wt2_blk[j] = 0.0f;
            es_row[j] = w_blk[j];
        }
        return;
    }

    float best_loss = 1e30f;
    uint8_t best_nib = 8u;
    uint8_t best_b = d4_nib_to_ue4m3_enc(8u, mode_b);
    uint8_t prev_b = 0xFFu;

    for (uint32_t nib = nib_lo; nib <= nib_hi; ++nib) {
        const uint8_t b = d4_nib_to_ue4m3_enc(nib, mode_b);
        if (b == prev_b) continue;
        prev_b = b;
        const float sb = ue4m3_to_f32_dev(b);
        const float eff_s = alpha_init * sb;
        if (!(eff_s > 0.0f)) continue;
        const float inv_s = 1.0f / eff_s;
        const float eff_s_sq = eff_s * eff_s;

        for (uint32_t j = 0u; j < 64u; ++j) {
            s_fb_trial[tid][j] = __float2half_rn(fb_in[j]);
        }

        float loss = 0.0f;
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t vc = v * 8u;
            float wv[8], dv[8], tv[8], xv[8], u1[8], u2[8], utot[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wv[j] = w_blk[vc + j];
                dv[j] = __half2float(s_fb_trial[tid][vc + j]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float val = dv[j];
                #pragma unroll
                for (int m = 0; m < j; ++m) {
                    val -= dv[m] * s_U64[vc + m][vc + j];
                }
                dv[j] = val;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                tv[j] = wv[j] + dv[j];
                xv[j] = tv[j] * inv_s;
            }
            uint16_t c1;
            encode_conway_sloane_ec_dev(xv, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c1, u1);
            if (e_res) {
                float rv[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) rv[j] = (xv[j] - u1[j]) * inv_beta;
                uint8_t rb;
                encode_c241_dev(rv, rb, u2);
                #pragma unroll
                for (int j = 0; j < 8; ++j) utot[j] = u1[j] + beta_eff * u2[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) utot[j] = u1[j];
            }

            float ev[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float qerr = tv[j] - eff_s * utot[j];
                loss += s_hd64[vc + j] * (qerr * qerr);
                ev[j] = wv[j] - eff_s * utot[j];
            }
            if (v < 7u) {
                for (uint32_t col = vc + 8u; col < 64u; ++col) {
                    float acc = __half2float(s_fb_trial[tid][col]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc = __fmaf_rn(ev[i], s_U64[vc + i][col], acc);
                    }
                    s_fb_trial[tid][col] = __float2half_rn(acc);
                }
            }
        }
        if (loss < best_loss) {
            best_loss = loss;
            best_nib = static_cast<uint8_t>(nib);
            best_b = b;
        }
    }

    const float sb = ue4m3_to_f32_dev(best_b);
    const float best_eff_s = alpha_init * sb;
    const float inv_s = 1.0f / best_eff_s;
    const float eff_s_sq = best_eff_s * best_eff_s;
    *od_ptr = best_nib;

    for (uint32_t j = 0u; j < 64u; ++j) {
        s_fb_trial[tid][j] = __float2half_rn(fb_in[j]);
    }
    for (uint32_t v = 0u; v < 8u; ++v) {
        const uint32_t vc = v * 8u;
        float wv[8], dv[8], tv[8], xv[8], u1[8], u2[8], utot[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wv[j] = w_blk[vc + j];
            dv[j] = __half2float(s_fb_trial[tid][vc + j]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float val = dv[j];
            #pragma unroll
            for (int m = 0; m < j; ++m) {
                val -= dv[m] * s_U64[vc + m][vc + j];
            }
            dv[j] = val;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            tv[j] = wv[j] + dv[j];
            xv[j] = tv[j] * inv_s;
        }
        uint16_t c1;
        encode_conway_sloane_ec_dev(xv, eff_s_sq, 0.0f, hash_keys, hash_codes, zero_code, c1, u1);
        oc_grp[v] = c1;
        if (e_res) {
            float rv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) rv[j] = (xv[j] - u1[j]) * inv_beta;
            uint8_t rb;
            encode_c241_dev(rv, rb, u2);
            if (or_grp != nullptr) or_grp[v] = rb;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                utot[j] = u1[j] + beta_eff * u2[j];
                wt1_blk[vc + j] = sb * u1[j];
                if (wt2_blk != nullptr) wt2_blk[vc + j] = sb * u2[j];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                utot[j] = u1[j];
                wt1_blk[vc + j] = sb * u1[j];
            }
        }
        float ev[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ev[j] = wv[j] - best_eff_s * utot[j];
            es_row[vc + j] = ev[j];
        }
        if (v < 7u) {
            for (uint32_t col = vc + 8u; col < 64u; ++col) {
                float acc = __half2float(s_fb_trial[tid][col]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc = __fmaf_rn(ev[i], s_U64[vc + i][col], acc);
                }
                s_fb_trial[tid][col] = __float2half_rn(acc);
            }
        }
    }
}

static int apply_full_hessian(
    cublasHandle_t cublas,
    const float* d_in,     // [cur, N, K] row-major
    const float* d_hfull,  // [K, K] symmetric
    float* d_out,          // [cur, N, K] row-major
    uint32_t cur, uint32_t N, uint32_t K
) {
    const float alpha = 1.0f, beta = 0.0f;
    const int M = static_cast<int>(cur * N);
    if (cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, M, K, &alpha, d_hfull, K, d_in, K, &beta, d_out, K) != CUBLAS_STATUS_SUCCESS) {
        return -91;
    }
    return 0;
}

} // namespace fq4_enc

extern "C" int fq4_gpu_build_w13_full_hessian(
    const uint16_t* h_x_bf16,      // [T_cal, K]
    const uint32_t* h_qin_signs,   // [K / 32]
    float*          h_out_hfull,   // out [K, K]
    uint32_t T_cal, uint32_t K
) {
    using namespace fq4_enc;
    if (T_cal == 0u || (K & 127u) != 0u) return -70;
    const uint32_t n_blks = K / 128u;
    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return -71;

    const uint32_t CHUNK = 4096u;
    uint16_t* d_x_bf16 = nullptr;
    uint32_t* d_qin = nullptr;
    float *d_x_rot = nullptr, *d_hfull = nullptr;
    FQ4_CUDA_TRY(cudaMalloc(&d_x_bf16, static_cast<size_t>(CHUNK) * K * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qin, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_x_rot, static_cast<size_t>(CHUNK) * K * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hfull, static_cast<size_t>(K) * K * 4u));
    FQ4_CUDA_TRY(cudaMemset(d_hfull, 0, static_cast<size_t>(K) * K * 4u));
    FQ4_CUDA_TRY(cudaMemcpy(d_qin, h_qin_signs, (K >> 5) * 4u, cudaMemcpyHostToDevice));

    const float alpha = 1.0f / static_cast<float>(T_cal);
    const float beta1 = 1.0f;
    for (uint32_t t0 = 0u; t0 < T_cal; t0 += CHUNK) {
        const uint32_t cur = ((T_cal - t0) < CHUNK) ? (T_cal - t0) : CHUNK;
        FQ4_CUDA_TRY(cudaMemcpy(d_x_bf16, h_x_bf16 + static_cast<size_t>(t0) * K, static_cast<size_t>(cur) * K * 2u, cudaMemcpyHostToDevice));
        kernel_bf16_to_f32_and_rot128<<<dim3(n_blks, cur), 32>>>(d_x_bf16, d_qin, d_x_rot, cur, K);
        if (cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, K, K, cur, &alpha, d_x_rot, K, d_x_rot, K, &beta1, d_hfull, K) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(cublas);
            return -72;
        }
    }
    FQ4_CUDA_TRY(cudaMemcpy(h_out_hfull, d_hfull, static_cast<size_t>(K) * K * 4u, cudaMemcpyDeviceToHost));
    cublasDestroy(cublas);
    cudaFree(d_x_bf16); cudaFree(d_qin); cudaFree(d_x_rot); cudaFree(d_hfull);
    return 0;
}

extern "C" int fq4_gpu_build_w2_full_hessian(
    const uint16_t* h_x_bf16,       // [T_cal, K]
    const uint8_t*  h_w1_fp8,       // [E, I, K]
    const float*    h_w1_sinv,      // [E, I/128, K/128]
    const uint8_t*  h_w3_fp8,       // [E, I, K]
    const float*    h_w3_sinv,      // [E, I/128, K/128]
    const uint32_t* h_w2_qin_signs, // [I / 32]
    float*          h_out_hfull,    // out [I, I]
    uint32_t T_cal, uint32_t E, uint32_t I_dim, uint32_t K
) {
    using namespace fq4_enc;
    if (T_cal == 0u || E == 0u || (I_dim & 127u) != 0u || (K & 127u) != 0u) return -80;
    const uint32_t S_E = (E >= 64u) ? 64u : E;
    const uint32_t stride_e = E / S_E;
    // Cap tokens used for H2 to <= 8192 evenly strided (4x overdetermined for I=2048!)
    const uint32_t stride_t = (T_cal > 8192u) ? (T_cal / 8192u) : 1u;
    const uint32_t T_use = (T_cal + stride_t - 1u) / stride_t;
    const uint32_t CHUNK = 2048u;

    const size_t IK = static_cast<size_t>(I_dim) * K;
    const size_t sinv_elems = static_cast<size_t>(I_dim >> 7) * (K >> 7);
    const uint32_t i_blks = I_dim / 128u;

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return -81;

    // Pack strided tokens on host once (`T_use * K * 2` <= 64 MB)
    std::vector<uint16_t> h_x_sub(static_cast<size_t>(T_use) * K);
    for (uint32_t ti = 0u; ti < T_use; ++ti) {
        const size_t src = static_cast<size_t>(ti) * stride_t * K;
        memcpy(h_x_sub.data() + static_cast<size_t>(ti) * K, h_x_bf16 + src, static_cast<size_t>(K) * 2u);
    }

    uint16_t* d_x_bf16 = nullptr;
    uint32_t *d_w2_qin = nullptr, *d_zero_signs = nullptr;
    uint8_t *d_w1_f8 = nullptr, *d_w3_f8 = nullptr;
    float *d_w1_s = nullptr, *d_w3_s = nullptr;
    float *d_x_all = nullptr, *d_w1 = nullptr, *d_w3 = nullptr;
    float *d_gate = nullptr, *d_up = nullptr, *d_z_rot = nullptr, *d_hfull = nullptr;

    FQ4_CUDA_TRY(cudaMalloc(&d_x_bf16, static_cast<size_t>(T_use) * K * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_x_all, static_cast<size_t>(T_use) * K * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_zero_signs, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMemset(d_zero_signs, 0, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w2_qin, (I_dim >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w1_f8, IK));
    FQ4_CUDA_TRY(cudaMalloc(&d_w1_s, sinv_elems * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w3_f8, IK));
    FQ4_CUDA_TRY(cudaMalloc(&d_w3_s, sinv_elems * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w1, IK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_w3, IK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_gate, static_cast<size_t>(CHUNK) * I_dim * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_up, static_cast<size_t>(CHUNK) * I_dim * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_z_rot, static_cast<size_t>(CHUNK) * I_dim * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hfull, static_cast<size_t>(I_dim) * I_dim * 4u));
    FQ4_CUDA_TRY(cudaMemset(d_hfull, 0, static_cast<size_t>(I_dim) * I_dim * 4u));

    FQ4_CUDA_TRY(cudaMemcpy(d_x_bf16, h_x_sub.data(), static_cast<size_t>(T_use) * K * 2u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_w2_qin, h_w2_qin_signs, (I_dim >> 5) * 4u, cudaMemcpyHostToDevice));
    // Apply identity-sign H_128 to X once so (W H)(H x) = W x!
    kernel_bf16_to_f32_and_rot128<<<dim3(K / 128u, T_use), 32>>>(d_x_bf16, d_zero_signs, d_x_all, T_use, K);

    const float alpha1 = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    const float alpha_acc = 1.0f / static_cast<float>(static_cast<size_t>(S_E) * T_use);

    for (uint32_t si = 0u; si < S_E; ++si) {
        const size_t eid = static_cast<size_t>(si) * stride_e;
        FQ4_CUDA_TRY(cudaMemcpy(d_w1_f8, h_w1_fp8 + eid * IK, IK, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_w1_s,  h_w1_sinv + eid * sinv_elems, sinv_elems * 4u, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_w3_f8, h_w3_fp8 + eid * IK, IK, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_w3_s,  h_w3_sinv + eid * sinv_elems, sinv_elems * 4u, cudaMemcpyHostToDevice));

        kernel_dequant_fp8_blk128_qin<<<dim3(K / 128u, I_dim, 1), 32>>>(d_w1_f8, d_w1_s, nullptr, d_w1, I_dim, K);
        kernel_dequant_fp8_blk128_qin<<<dim3(K / 128u, I_dim, 1), 32>>>(d_w3_f8, d_w3_s, nullptr, d_w3, I_dim, K);

        for (uint32_t t0 = 0u; t0 < T_use; t0 += CHUNK) {
            const uint32_t cur = ((T_use - t0) < CHUNK) ? (T_use - t0) : CHUNK;
            const float* d_xc = d_x_all + static_cast<size_t>(t0) * K;
            if (cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, I_dim, cur, K, &alpha1, d_w1, K, d_xc, K, &beta0, d_gate, I_dim) != CUBLAS_STATUS_SUCCESS) return -82;
            if (cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, I_dim, cur, K, &alpha1, d_w3, K, d_xc, K, &beta0, d_up,   I_dim) != CUBLAS_STATUS_SUCCESS) return -83;
            kernel_swiglu10_rot128<<<dim3(i_blks, cur), 32>>>(d_gate, d_up, d_w2_qin, d_z_rot, cur, I_dim);
            if (cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, I_dim, I_dim, cur, &alpha_acc, d_z_rot, I_dim, d_z_rot, I_dim, &beta1, d_hfull, I_dim) != CUBLAS_STATUS_SUCCESS) return -84;
        }
    }

    FQ4_CUDA_TRY(cudaMemcpy(h_out_hfull, d_hfull, static_cast<size_t>(I_dim) * I_dim * 4u, cudaMemcpyDeviceToHost));
    cublasDestroy(cublas);
    cudaFree(d_x_bf16); cudaFree(d_x_all); cudaFree(d_zero_signs); cudaFree(d_w2_qin);
    cudaFree(d_w1_f8); cudaFree(d_w1_s); cudaFree(d_w3_f8); cudaFree(d_w3_s);
    cudaFree(d_w1); cudaFree(d_w3); cudaFree(d_gate); cudaFree(d_up); cudaFree(d_z_rot); cudaFree(d_hfull);
    return 0;
}

extern "C" int fq4_gpu_factor_full_hessian(
    const float* h_hfull,    // [K, K] symmetric Hessian
    float*       h_out_u,    // out [K, K] row-major unit upper triangular U
    float*       h_out_d,    // out [K] Schur diagonal D
    uint32_t     K,
    double       rel_damp
) {
    using namespace fq4_enc;
    if (K == 0u || h_hfull == nullptr || h_out_u == nullptr || h_out_d == nullptr) return -95;

    // Compute trace on host (O(K), exact FP64)
    double tr = 0.0;
    for (uint32_t i = 0u; i < K; ++i) {
        double d = static_cast<double>(h_hfull[static_cast<size_t>(i) * K + i]);
        if (d > 0.0) tr += d;
    }
    double damp = rel_damp * (tr / static_cast<double>(K));
    if (damp < 1e-8) damp = 1e-8;

    cusolverDnHandle_t cusolver = nullptr;
    if (cusolverDnCreate(&cusolver) != CUSOLVER_STATUS_SUCCESS) return -96;

    float *d_h = nullptr, *d_u = nullptr, *d_d = nullptr;
    double *d_a = nullptr, *d_work = nullptr;
    int *d_info = nullptr;
    int lwork = 0;

    FQ4_CUDA_TRY(cudaMalloc(&d_h, static_cast<size_t>(K) * K * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_a, static_cast<size_t>(K) * K * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_u, static_cast<size_t>(K) * K * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_d, static_cast<size_t>(K) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_info, sizeof(int)));
    FQ4_CUDA_TRY(cudaMemcpy(d_h, h_hfull, static_cast<size_t>(K) * K * 4u, cudaMemcpyHostToDevice));

    dim3 blk(16, 16);
    dim3 grd((K + 15u) / 16u, (K + 15u) / 16u);
    kernel_build_rev_damped_f64<<<grd, blk>>>(d_h, d_a, damp, K);

    if (cusolverDnDpotrf_bufferSize(cusolver, CUBLAS_FILL_MODE_LOWER, static_cast<int>(K), d_a, static_cast<int>(K), &lwork) != CUSOLVER_STATUS_SUCCESS) {
        cusolverDnDestroy(cusolver);
        return -97;
    }
    FQ4_CUDA_TRY(cudaMalloc(&d_work, static_cast<size_t>(lwork) * sizeof(double)));
    if (cusolverDnDpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, static_cast<int>(K), d_a, static_cast<int>(K), d_work, lwork, d_info) != CUSOLVER_STATUS_SUCCESS) {
        cusolverDnDestroy(cusolver);
        return -98;
    }
    int h_info = 0;
    FQ4_CUDA_TRY(cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_info != 0) {
        cusolverDnDestroy(cusolver);
        return -99;
    }

    kernel_extract_u_d_from_chol_rev<<<grd, blk>>>(d_a, d_u, d_d, K);
    FQ4_CUDA_TRY(cudaGetLastError());
    FQ4_CUDA_TRY(cudaMemcpy(h_out_u, d_u, static_cast<size_t>(K) * K * 4u, cudaMemcpyDeviceToHost));
    FQ4_CUDA_TRY(cudaMemcpy(h_out_d, d_d, static_cast<size_t>(K) * 4u, cudaMemcpyDeviceToHost));

    cusolverDnDestroy(cusolver);
    cudaFree(d_h); cudaFree(d_a); cudaFree(d_u); cudaFree(d_d); cudaFree(d_work); cudaFree(d_info);
    return 0;
}

extern "C" int fq4_gpu_encode_e8_nested_full_ldlq_fp8_blk128(
    const uint8_t*  h_w_fp8,
    const float*    h_scale_inv,
    const uint32_t* h_q_in_signs,
    const uint32_t* h_q_out_signs,
    const uint32_t* h_hash_keys,
    const uint16_t* h_hash_codes,
    const float*    h_full_u_f32,      // [K, K] unit upper triangular U
    const float*    h_full_hdiag,      // [K] Schur diagonal D
    const float*    h_full_hess,       // [K, K] full symmetric H
    const uint8_t*  h_expert_res_mask, // [E] (nullable)
    uint32_t*       h_out_swizzled,
    uint8_t*        h_out_row_bases,
    float*          h_tensor_scales,
    float*          h_res_betas,
    double*         h_stats_out,
    uint16_t        zero_code,
    uint32_t        E,
    uint32_t        N,
    uint32_t        K,
    uint32_t        enable_res
) {
    using namespace fq4_enc;
    if ((N & 127u) != 0u || (K & 127u) != 0u || h_full_u_f32 == nullptr || h_full_hdiag == nullptr || h_full_hess == nullptr) return -1;
    const size_t NK = static_cast<size_t>(N) * K;
    const uint32_t sn_dim = (N + 127u) >> 7;
    const uint32_t sk_dim = (K + 127u) >> 7;
    const size_t sinv_per_e = static_cast<size_t>(sn_dim) * sk_dim;
    const uint32_t n_tiles = N / 16u;
    const uint32_t k_steps = K / 64u;
    const uint32_t k_16s = (k_steps + 15u) >> 4;
    const size_t codes_words = static_cast<size_t>(n_tiles) * k_steps * 64u;
    const size_t d4_words = static_cast<size_t>(n_tiles) * k_16s * 32u;
    const size_t res_words = enable_res ? (static_cast<size_t>(n_tiles) * k_steps * 32u) : 0u;
    const size_t words_per_e = codes_words + d4_words + res_words;
    const uint32_t B_E = 16u;

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return -70;

    uint8_t* d_w = nullptr; float* d_sinv = nullptr;
    uint32_t *d_qin = nullptr, *d_qout = nullptr, *d_hkeys = nullptr;
    uint16_t* d_hcodes = nullptr;
    float *d_mat = nullptr, *d_target = nullptr, *d_wtilde1 = nullptr, *d_wtilde2 = nullptr;
    float *d_fb = nullptr, *d_err_slab = nullptr;
    uint8_t *d_row_modes = nullptr, *d_out_d4 = nullptr, *d_out_res = nullptr, *d_res_mask = nullptr;
    uint16_t* d_out_codes = nullptr;
    uint32_t* d_swiz = nullptr;
    float *d_amax = nullptr, *d_tsc = nullptr, *d_beta = nullptr;
    double *d_nw2 = nullptr, *d_g11 = nullptr, *d_g12 = nullptr, *d_g22 = nullptr;
    double *d_b1 = nullptr, *d_b2 = nullptr, *d_esq = nullptr, *d_hw2 = nullptr, *d_hesq = nullptr;
    float *d_u_full = nullptr, *d_hdiag = nullptr, *d_hfull = nullptr, *d_h_buf = nullptr, *d_h_buf2 = nullptr;

    FQ4_CUDA_TRY(cudaMalloc(&d_w, B_E * NK));
    FQ4_CUDA_TRY(cudaMalloc(&d_sinv, B_E * sinv_per_e * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qin, (K >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_qout, (N >> 5) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hkeys, HASH_CAP * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hcodes, HASH_CAP * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_mat, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_target, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_fb, B_E * NK * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_err_slab, static_cast<size_t>(B_E) * N * 64u * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_wtilde1, B_E * NK * 4u));
    if (enable_res) {
        FQ4_CUDA_TRY(cudaMalloc(&d_wtilde2, B_E * NK * 4u));
        FQ4_CUDA_TRY(cudaMalloc(&d_out_res, B_E * (NK >> 3)));
        if (h_expert_res_mask != nullptr) FQ4_CUDA_TRY(cudaMalloc(&d_res_mask, B_E));
    }
    FQ4_CUDA_TRY(cudaMalloc(&d_row_modes, static_cast<size_t>(B_E) * N));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_codes, B_E * (NK >> 3) * 2u));
    FQ4_CUDA_TRY(cudaMalloc(&d_out_d4, B_E * (NK >> 6)));
    FQ4_CUDA_TRY(cudaMalloc(&d_swiz, B_E * words_per_e * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_amax, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_tsc, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_beta, B_E * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_nw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_g11, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_g12, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_g22, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_b1, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_b2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_esq, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hw2, B_E * 8u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hesq, B_E * 8u));

    FQ4_CUDA_TRY(cudaMalloc(&d_u_full, static_cast<size_t>(K) * K * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hdiag, static_cast<size_t>(K) * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_hfull, static_cast<size_t>(K) * K * 4u));
    FQ4_CUDA_TRY(cudaMalloc(&d_h_buf, B_E * NK * 4u));
    if (enable_res) FQ4_CUDA_TRY(cudaMalloc(&d_h_buf2, B_E * NK * 4u));

    FQ4_CUDA_TRY(cudaMemcpy(d_u_full, h_full_u_f32, static_cast<size_t>(K) * K * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hdiag, h_full_hdiag, static_cast<size_t>(K) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hfull, h_full_hess, static_cast<size_t>(K) * K * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_qin, h_q_in_signs, (K >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_qout, h_q_out_signs, (N >> 5) * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hkeys, h_hash_keys, HASH_CAP * 4u, cudaMemcpyHostToDevice));
    FQ4_CUDA_TRY(cudaMemcpy(d_hcodes, h_hash_codes, HASH_CAP * 2u, cudaMemcpyHostToDevice));

    auto run_full_ldlq_pass = [&](uint32_t cur, const float* alpha_ov, const float* beta_ov, uint32_t nlo, uint32_t nhi) -> int {
        FQ4_CUDA_TRY(cudaMemset(d_fb, 0, static_cast<size_t>(cur) * NK * 4u));
        const float one = 1.0f;
        const int M = static_cast<int>(cur * N);
        for (uint32_t g = 0u; g < k_steps; ++g) {
            kernel_e8_g64_ldlq_slab64_batch<<<dim3((N + 127u) / 128u, cur), 128>>>(
                d_mat, d_fb, d_amax, alpha_ov, beta_ov, d_res_mask, d_row_modes,
                d_u_full, d_hdiag, d_hkeys, d_hcodes,
                d_out_codes, d_out_res, d_out_d4, d_wtilde1, d_wtilde2, d_err_slab,
                zero_code, cur, N, K, g, enable_res, nlo, nhi);
            if (g + 1u < k_steps) {
                const uint32_t k0 = g * 64u;
                const uint32_t k1 = k0 + 64u;
                const int k_rem = static_cast<int>(K - k1);
                if (cublasSgemm(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        k_rem, M, 64, &one,
                        d_u_full + static_cast<size_t>(k0) * K + k1, K,
                        d_err_slab, 64,
                        &one,
                        d_fb + k1, K) != CUBLAS_STATUS_SUCCESS) {
                    return -92;
                }
            }
        }
        return 0;
    };

    auto run_rayleigh_full = [&](uint32_t cur) -> int {
        FQ4_CUDA_TRY(cudaMemset(d_g11, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_g12, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_g22, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_b1,  0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_b2,  0, cur * 8u));
        if (enable_res) {
            int hrc1 = apply_full_hessian(cublas, d_wtilde1, d_hfull, d_h_buf, cur, N, K);
            if (hrc1 != 0) return hrc1;
            int hrc2 = apply_full_hessian(cublas, d_wtilde2, d_hfull, d_h_buf2, cur, N, K);
            if (hrc2 != 0) return hrc2;
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_h_buf,  d_g11, cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_h_buf2, d_g12, cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde2, d_h_buf2, d_g22, cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_h_buf,  d_b1,  cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_h_buf2, d_b2,  cur, NK);
            kernel_solve_nested_rayleigh_and_err<<<dim3(256, cur), 256>>>(
                d_mat, d_wtilde1, d_wtilde2, d_res_mask, d_g11, d_g12, d_g22, d_b1, d_b2,
                d_amax, d_target, d_tsc, d_beta, cur, NK);
        } else {
            int hrc1 = apply_full_hessian(cublas, d_wtilde1, d_hfull, d_h_buf, cur, N, K);
            if (hrc1 != 0) return hrc1;
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat,     d_h_buf, d_b1,  cur, NK);
            kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_wtilde1, d_h_buf, d_g11, cur, NK);
            kernel_post_lattice_error<<<dim3(256, cur), 256>>>(d_mat, d_wtilde1, d_b1, d_g11, d_amax, d_target, d_tsc, cur, NK);
        }
        return 0;
    };

    double total_nw2 = 0.0, total_err2 = 0.0, total_hw2 = 0.0, total_herr2 = 0.0;
    for (uint32_t e0 = 0; e0 < E; e0 += B_E) {
        const uint32_t cur = ((E - e0) < B_E) ? (E - e0) : B_E;
        FQ4_CUDA_TRY(cudaMemcpy(d_w, h_w_fp8 + static_cast<size_t>(e0) * NK, cur * NK, cudaMemcpyHostToDevice));
        FQ4_CUDA_TRY(cudaMemcpy(d_sinv, h_scale_inv + static_cast<size_t>(e0) * sinv_per_e, cur * sinv_per_e * 4u, cudaMemcpyHostToDevice));
        if (d_res_mask != nullptr) FQ4_CUDA_TRY(cudaMemcpy(d_res_mask, h_expert_res_mask + e0, cur, cudaMemcpyHostToDevice));

        kernel_dequant_fp8_blk128_qin<<<dim3(K / 128u, N, cur), 32>>>(d_w, d_sinv, d_qin, d_mat, N, K);
        kernel_apply_qout_and_accum_clusters<<<dim3(K, N / 128u, cur), 32>>>(d_mat, d_qout, nullptr, nullptr, N, K);

        FQ4_CUDA_TRY(cudaMemset(d_amax, 0, cur * 4u));
        FQ4_CUDA_TRY(cudaMemset(d_nw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_esq, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_hw2, 0, cur * 8u));
        FQ4_CUDA_TRY(cudaMemset(d_hesq, 0, cur * 8u));
        if (enable_res) {
            FQ4_CUDA_TRY(cudaMemset(d_wtilde2, 0, cur * NK * 4u));
            FQ4_CUDA_TRY(cudaMemset(d_out_res, 0, cur * (NK >> 3)));
        }

        kernel_stats_amax_sq<<<dim3(256, cur), 256>>>(d_mat, d_amax, d_nw2, cur, NK);
        int hrc0 = apply_full_hessian(cublas, d_mat, d_hfull, d_h_buf, cur, N, K);
        if (hrc0 != 0) return hrc0;
        kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_mat, d_h_buf, d_hw2, cur, NK);

        kernel_compute_row_modes_e8_g64<<<dim3(N, cur), 32>>>(d_mat, d_amax, nullptr, d_row_modes, cur, N, K);
        int p1 = run_full_ldlq_pass(cur, nullptr, nullptr, 3u, 13u);
        if (p1 != 0) return p1;
        int r1 = run_rayleigh_full(cur);
        if (r1 != 0) return r1;

        kernel_compute_row_modes_e8_g64<<<dim3(N, cur), 32>>>(d_mat, d_amax, d_tsc, d_row_modes, cur, N, K);
        int p2 = run_full_ldlq_pass(cur, d_tsc, enable_res ? d_beta : nullptr, 2u, 14u);
        if (p2 != 0) return p2;
        int r2 = run_rayleigh_full(cur);
        if (r2 != 0) return r2;

        kernel_final_err_sq<<<dim3(256, cur), 256>>>(d_target, d_esq, cur, NK);
        int hrc_f = apply_full_hessian(cublas, d_target, d_hfull, d_h_buf, cur, N, K);
        if (hrc_f != 0) return hrc_f;
        kernel_dot_pair_accum<<<dim3(256, cur), 256>>>(d_target, d_h_buf, d_hesq, cur, NK);

        kernel_swizzle_e8_g64_batch<<<dim3(n_tiles, cur), 32>>>(
            d_out_codes, d_out_res, d_out_d4, d_swiz, zero_code, cur, N, K);
        FQ4_CUDA_TRY(cudaGetLastError());

        FQ4_CUDA_TRY(cudaMemcpy(h_out_swizzled + static_cast<size_t>(e0) * words_per_e, d_swiz, cur * words_per_e * 4u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_out_row_bases + static_cast<size_t>(e0) * N, d_row_modes, static_cast<size_t>(cur) * N, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_tensor_scales + e0, d_tsc, cur * 4u, cudaMemcpyDeviceToHost));
        if (enable_res && h_res_betas != nullptr) {
            FQ4_CUDA_TRY(cudaMemcpy(h_res_betas + e0, d_beta, cur * 4u, cudaMemcpyDeviceToHost));
        }

        std::vector<double> h_nw(cur), h_es(cur), h_hw(cur), h_he(cur);
        FQ4_CUDA_TRY(cudaMemcpy(h_nw.data(), d_nw2, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_es.data(), d_esq, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_hw.data(), d_hw2, cur * 8u, cudaMemcpyDeviceToHost));
        FQ4_CUDA_TRY(cudaMemcpy(h_he.data(), d_hesq, cur * 8u, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < cur; ++i) {
            total_nw2 += h_nw[i]; total_err2 += h_es[i];
            total_hw2 += h_hw[i]; total_herr2 += h_he[i];
        }
    }
    h_stats_out[0] = total_nw2;
    h_stats_out[1] = total_err2;
    h_stats_out[2] = total_hw2;
    h_stats_out[3] = total_herr2;

    cublasDestroy(cublas);
    cudaFree(d_w); cudaFree(d_sinv); cudaFree(d_qin); cudaFree(d_qout);
    cudaFree(d_hkeys); cudaFree(d_hcodes);
    cudaFree(d_mat); cudaFree(d_target); cudaFree(d_fb); cudaFree(d_err_slab); cudaFree(d_wtilde1);
    if (enable_res) {
        cudaFree(d_wtilde2); cudaFree(d_out_res);
        if (d_res_mask != nullptr) cudaFree(d_res_mask);
    }
    cudaFree(d_row_modes); cudaFree(d_out_codes); cudaFree(d_out_d4); cudaFree(d_swiz);
    cudaFree(d_amax); cudaFree(d_tsc); cudaFree(d_beta);
    cudaFree(d_nw2); cudaFree(d_g11); cudaFree(d_g12); cudaFree(d_g22);
    cudaFree(d_b1); cudaFree(d_b2); cudaFree(d_esq); cudaFree(d_hw2); cudaFree(d_hesq);
    cudaFree(d_u_full); cudaFree(d_hdiag); cudaFree(d_hfull); cudaFree(d_h_buf);
    if (enable_res) cudaFree(d_h_buf2);
    return 0;
}
