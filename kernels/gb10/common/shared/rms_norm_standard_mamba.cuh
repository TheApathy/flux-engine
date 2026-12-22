// SPDX-License-Identifier: AGPL-3.0-only
#include "rms_norm_standard_core.cuh"

// Fused RMS Norm + Gated variant (for Mamba layers).
// out = rms_norm(x * SiLU(gate))   where SiLU(z) = z * sigmoid(z)
//
// Uses STANDARD weight (no 1+ offset).
// Gated RMS norm with norm_before_gate=False and per-group normalization.
// (Nemotron-H convention from mamba_ssm: gate first, then normalize per-group.)
//
// Algorithm:
//   1. temp = input * silu(gate)
//   2. For each group of group_size elements, compute RMS of temp
//   3. output = temp * weight / rms_per_group
//
// Grid: (num_tokens, 1, 1)
// Block: (min(hidden_size, 1024), 1, 1)
//
// Assumes hidden_size <= blockDim * 4 (each thread handles at most 1 quad),
// and group_size is a multiple of 4.
extern "C" __global__ void gated_rms_norm(
    const __nv_bfloat16* __restrict__ input,   // [num_tokens, hidden_size]
    const __nv_bfloat16* __restrict__ gate,    // [num_tokens, gate_stride]
    const __nv_bfloat16* __restrict__ weight,  // [hidden_size]
    __nv_bfloat16* __restrict__ output,         // [num_tokens, hidden_size]
    unsigned int hidden_size,
    float eps,
    unsigned int gate_stride,
    unsigned int group_size                     // typically 512 for Nemotron-H
) {
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const __nv_bfloat16* x = input + (unsigned long long)token * hidden_size;
    const __nv_bfloat16* g = gate + (unsigned long long)token * gate_stride;
    __nv_bfloat16* out = output + (unsigned long long)token * hidden_size;

    if (group_size == 0 || (hidden_size & 3u) != 0 || (hidden_size % group_size) != 0) return;
    const unsigned int quad_size = hidden_size / 4;
    const unsigned int group_quads = group_size / 4;
    if (group_quads < 32 || (group_quads & 31u) != 0) return;
    const unsigned int num_groups = hidden_size / group_size;
    const unsigned int warps_per_group = (group_quads + 31) / 32;
    if (num_groups == 0 || num_groups > 8 || warps_per_group > 16 || quad_size > blockDim.x) return;

    const bool vec64_aligned =
        ((reinterpret_cast<unsigned long long>(x)
          | reinterpret_cast<unsigned long long>(g)
          | reinterpret_cast<unsigned long long>(weight)
          | reinterpret_cast<unsigned long long>(out)) & 7ull) == 0ull;
    const unsigned long long* x64 = vec64_aligned ? (const unsigned long long*)x : nullptr;
    const unsigned long long* g64 = vec64_aligned ? (const unsigned long long*)g : nullptr;
    const unsigned long long* w64 = vec64_aligned ? (const unsigned long long*)weight : nullptr;
    unsigned long long* out64 = vec64_aligned ? (unsigned long long*)out : nullptr;

    // ── Pass 1: Compute temp = input * silu(gate), accumulate per-group sum_sq ──
    float temp_cache[16];  // cache for temp values (max 4 quads per thread)
    float my_sum_sq = 0.0f;
    unsigned int n_cached = 0;
    unsigned int my_group = 0xFFFFFFFF;

    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        float f0, f1, f2, f3;
        float g0, g1, g2, g3;
        if (vec64_aligned) {
            unsigned long long xv = x64[i];
            unpack_bf16x2((unsigned int)xv, f0, f1);
            unpack_bf16x2((unsigned int)(xv >> 32), f2, f3);

            unsigned long long gv = g64[i];
            unpack_bf16x2((unsigned int)gv, g0, g1);
            unpack_bf16x2((unsigned int)(gv >> 32), g2, g3);
        } else {
            unsigned int base = i * 4;
            f0 = __bfloat162float(x[base + 0]);
            f1 = __bfloat162float(x[base + 1]);
            f2 = __bfloat162float(x[base + 2]);
            f3 = __bfloat162float(x[base + 3]);
            g0 = __bfloat162float(g[base + 0]);
            g1 = __bfloat162float(g[base + 1]);
            g2 = __bfloat162float(g[base + 2]);
            g3 = __bfloat162float(g[base + 3]);
        }

        // silu(z) = z * sigmoid(z)
        float s0 = g0 / (1.0f + __expf(-g0));
        float s1 = g1 / (1.0f + __expf(-g1));
        float s2 = g2 / (1.0f + __expf(-g2));
        float s3 = g3 / (1.0f + __expf(-g3));

        // temp = input * silu(gate)
        float t0 = f0 * s0, t1 = f1 * s1, t2 = f2 * s2, t3 = f3 * s3;
        temp_cache[n_cached]     = t0;
        temp_cache[n_cached + 1] = t1;
        temp_cache[n_cached + 2] = t2;
        temp_cache[n_cached + 3] = t3;
        n_cached += 4;

        my_sum_sq += t0*t0 + t1*t1 + t2*t2 + t3*t3;
        my_group = i / group_quads;
    }

    // ── Per-group reduction using shared memory ──
    // With hidden_size=4096, group_size=512, num_groups=8, blockDim=1024:
    //   128 threads per group (4 warps), each thread handles 1 quad
    // shared: [num_groups][max_warps_per_group] — max 32 warps per block
    __shared__ float group_warp_sums[8][16];  // 8 groups × up to 16 warps/group
    __shared__ float group_rms[8];

    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    // Warp-level reduction of sum_sq
    float warp_sum = warp_reduce_sum(my_sum_sq);

    // Determine which group this warp belongs to (by first thread in warp)
    unsigned int warp_first_quad = (warp_id * 32);
    unsigned int warp_group = (warp_first_quad < quad_size) ? (warp_first_quad / group_quads) : 0;
    unsigned int warp_within_group = warp_id % warps_per_group;

    if (lane_id == 0 && my_group != 0xFFFFFFFF && warp_group < num_groups) {
        group_warp_sums[warp_group][warp_within_group] = warp_sum;
    }
    __syncthreads();

    // One thread per group computes the total and rms
    if (tid < num_groups) {
        float total = 0.0f;
        for (unsigned int w = 0; w < warps_per_group; w++) {
            total += group_warp_sums[tid][w];
        }
        group_rms[tid] = rsqrtf(total / (float)group_size + eps);
    }
    __syncthreads();

    // ── Pass 2: Apply per-group rms and weight ──
    unsigned int ci = 0;
    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        float rms = group_rms[i / group_quads];

        float t0 = temp_cache[ci];
        float t1 = temp_cache[ci + 1];
        float t2 = temp_cache[ci + 2];
        float t3 = temp_cache[ci + 3];
        ci += 4;

        if (vec64_aligned) {
            unsigned long long wv = w64[i];
            float w0, w1, w2, w3;
            unpack_bf16x2((unsigned int)wv, w0, w1);
            unpack_bf16x2((unsigned int)(wv >> 32), w2, w3);

            unsigned int lo = pack_bf16x2(t0 * rms * w0, t1 * rms * w1);
            unsigned int hi = pack_bf16x2(t2 * rms * w2, t3 * rms * w3);
            out64[i] = ((unsigned long long)hi << 32) | (unsigned long long)lo;
        } else {
            unsigned int base = i * 4;
            out[base + 0] = __float2bfloat16(t0 * rms * __bfloat162float(weight[base + 0]));
            out[base + 1] = __float2bfloat16(t1 * rms * __bfloat162float(weight[base + 1]));
            out[base + 2] = __float2bfloat16(t2 * rms * __bfloat162float(weight[base + 2]));
            out[base + 3] = __float2bfloat16(t3 * rms * __bfloat162float(weight[base + 3]));
        }
    }
}

// L2 Normalization (in-place): x[i] = x[i] / sqrt(sum(x^2) + eps)
//
// Used for Q/K normalization.
//
// Grid: (num_heads, num_tokens, 1)
// Block: (min(head_dim, 1024), 1, 1)
extern "C" __global__ void l2_norm_bf16(
    __nv_bfloat16* __restrict__ data,
    unsigned int head_dim,
    float eps,
    unsigned int stride
) {
    unsigned int head = blockIdx.x;
    unsigned int token = blockIdx.y;
    unsigned int tid = threadIdx.x;

    __nv_bfloat16* x =
        data + (unsigned long long)token * stride + (unsigned long long)head * head_dim;

    float sum_sq = 0.0f;
    const unsigned int half_size = head_dim / 2;
    const bool x_aligned = (reinterpret_cast<unsigned long long>(x) & 3ull) == 0ull;

    if (x_aligned) {
        const unsigned int* x32 = (const unsigned int*)x;
        for (unsigned int i = tid; i < half_size; i += blockDim.x) {
            float v0, v1;
            unpack_bf16x2(x32[i], v0, v1);
            sum_sq += v0 * v0 + v1 * v1;
        }
        if ((head_dim & 1) && tid == 0) {
            float val = __bfloat162float(x[head_dim - 1]);
            sum_sq += val * val;
        }
    } else {
        for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
            float val = __bfloat162float(x[i]);
            sum_sq += val * val;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float inv_norm = rsqrtf(warp_sums[0] + eps);

    if (x_aligned) {
        const unsigned int* x32 = (const unsigned int*)x;
        unsigned int* out32 = (unsigned int*)x;
        for (unsigned int i = tid; i < half_size; i += blockDim.x) {
            float v0, v1;
            unpack_bf16x2(x32[i], v0, v1);
            out32[i] = pack_bf16x2(v0 * inv_norm, v1 * inv_norm);
        }
        if ((head_dim & 1) && tid == 0) {
            float val = __bfloat162float(x[head_dim - 1]);
            x[head_dim - 1] = __float2bfloat16(val * inv_norm);
        }
    } else {
        for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
            float val = __bfloat162float(x[i]);
            x[i] = __float2bfloat16(val * inv_norm);
        }
    }
}

