// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1 routed-MoE epilogues that round to bf16 at the SAME points as the
// serving engine's prefill path (`tools/fp4_moe.py`, `_moe_up_kernel` / `_moe_down_kernel`):
//
//   h   = bf16( silu(min(g, L)) * clamp(u, -L, L) * route_w )   <- the ONLY bf16 rounding
//   out = bf16( sum_k  down_k )                                  <- fp32 over the six picks
//
// The generic `moe_silu_mul` + `moe_unpermute_reduce_indexed` pair rounds gate, up, act
// and every expert's down output to bf16 as well, which measured rel_l2 ~3.8e-3 against
// the engine — the same size as the oracle comparator's 1% control, so indistinguishable
// from noise there. These take fp32 GEMM outputs instead.
//
// Grid: (ceil(rows * inter / 256), 1, 1), Block: (256, 1, 1) for swiglu;
//       (num_tokens, 1, 1), Block: (256, 1, 1) for the unpermute.

#include <cstdint>
#include <cuda_bf16.h>

namespace {

__device__ __forceinline__ __nv_bfloat16 swiglu_weighted_elem(
    float gv,
    float uv,
    float w,
    float limit
) {
    const float g = fminf(gv, limit);
    const float u = fminf(fmaxf(uv, -limit), limit);
    const float sig = 1.0f / (1.0f + expf(-g));
    // Same association as the reference: ((g * sig) * u) * w.
    return __float2bfloat16(((g * sig) * u) * w);
}

__device__ __forceinline__ uint2 pack_bf16x4(float x, float y, float z, float w) {
    const __nv_bfloat162 b01 = __halves2bfloat162(__float2bfloat16(x), __float2bfloat16(y));
    const __nv_bfloat162 b23 = __halves2bfloat162(__float2bfloat16(z), __float2bfloat16(w));
    uint2 out;
    out.x = *reinterpret_cast<const unsigned int*>(&b01);
    out.y = *reinterpret_cast<const unsigned int*>(&b23);
    return out;
}

}  // namespace

// gate/up: [rows, inter] fp32 (expert-major permuted rows). row_weight: [rows] — the
// route weight of the (token, pick) that permuted row belongs to.
extern "C" __global__ void dsv41_swiglu_weighted(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ row_weight,
    __nv_bfloat16* __restrict__ h,
    unsigned int rows,
    unsigned int inter,
    float limit
) {
    const unsigned long long total = (unsigned long long)rows * inter;

    // Fast path: 64-bit float2 loads + full-cacheline 32-bit __nv_bfloat162 stores (128B/warp),
    // keeping 50% of launched CTAs active so MUFU.EX2 + IEEE fdiv stay saturated across small &
    // large row counts while eliminating partial-cacheline cold-L2 RFO writes and 64-bit udiv.
    if ((inter & 1u) == 0u &&
        ((((uintptr_t)gate | (uintptr_t)up) & 7u) == 0u) &&
        (((uintptr_t)h & 3u) == 0u)) {
        const unsigned int inter2 = inter >> 1;
        const unsigned long long total2 = total >> 1;
        const unsigned long long idx64 = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
        if (idx64 >= total2) return;

        unsigned int row;
        if (total2 <= 0xffffffffull) {
            const unsigned int idx32 = (unsigned int)idx64;
            if ((inter2 & (inter2 - 1u)) == 0u) {
                row = idx32 >> (__ffs((int)inter2) - 1);
            } else if ((inter2 & 255u) == 0u && blockDim.x == 256u) {
                row = blockIdx.x / (inter2 >> 8);
            } else {
                row = idx32 / inter2;
            }
        } else {
            row = (unsigned int)(idx64 / inter2);
        }

        const float2 g2 = __ldg(reinterpret_cast<const float2*>(gate) + idx64);
        const float2 u2 = __ldg(reinterpret_cast<const float2*>(up) + idx64);
        const float w = __ldg(&row_weight[row]);
        reinterpret_cast<__nv_bfloat162*>(h)[idx64] = __halves2bfloat162(
            swiglu_weighted_elem(g2.x, u2.x, w, limit),
            swiglu_weighted_elem(g2.y, u2.y, w, limit));
        return;
    }

    const unsigned long long idx = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const unsigned int row = (total <= 0xffffffffull)
        ? ((unsigned int)idx / inter)
        : (unsigned int)(idx / inter);
    h[idx] = swiglu_weighted_elem(__ldg(&gate[idx]), __ldg(&up[idx]), __ldg(&row_weight[row]), limit);
}

// expert_out: [total_expanded, hidden] fp32, ALREADY weighted (the weight went into h).
// token_to_perm: [num_tokens, topk] -> permuted row. Summed k = 0..topk-1 in order.
extern "C" __global__ void dsv41_unpermute_sum_f32(
    const float* __restrict__ expert_out,
    __nv_bfloat16* __restrict__ output,
    const int* __restrict__ token_to_perm,
    unsigned int hidden,
    unsigned int num_tokens,
    unsigned int topk
) {
    constexpr unsigned int MAX_SMEM_TOPK = 64;
    __shared__ long long s_row_base[MAX_SMEM_TOPK];

    const unsigned int token = blockIdx.x;
    if (token >= num_tokens) return;

    if (topk <= MAX_SMEM_TOPK) {
        for (unsigned int k = threadIdx.x; k < topk; k += blockDim.x) {
            const long long row = __ldg(&token_to_perm[(unsigned long long)token * topk + k]);
            s_row_base[k] = row * (long long)hidden;
        }
        __syncthreads();
    }

    __nv_bfloat16* out_row = output + (unsigned long long)token * hidden;

    // Fast path 1: 128-bit float4 loads + 64-bit bf16x4 stores when hidden % 4 == 0 and aligned.
    if (topk <= MAX_SMEM_TOPK &&
        (hidden & 3u) == 0u &&
        (((uintptr_t)expert_out & 15u) == 0u) &&
        (((uintptr_t)out_row & 7u) == 0u)) {
        const unsigned int hidden4 = hidden >> 2;
        uint2* out4 = reinterpret_cast<uint2*>(out_row);

        unsigned int c4 = threadIdx.x;
        for (; c4 + blockDim.x < hidden4; c4 += 2u * blockDim.x) {
            float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 4
            for (unsigned int k = 0; k < topk; ++k) {
                const float4* src4 = reinterpret_cast<const float4*>(expert_out + s_row_base[k]);
                const float4 v0 = __ldg(src4 + c4);
                const float4 v1 = __ldg(src4 + c4 + blockDim.x);
                acc0.x += v0.x; acc0.y += v0.y; acc0.z += v0.z; acc0.w += v0.w;
                acc1.x += v1.x; acc1.y += v1.y; acc1.z += v1.z; acc1.w += v1.w;
            }
            out4[c4] = pack_bf16x4(acc0.x, acc0.y, acc0.z, acc0.w);
            out4[c4 + blockDim.x] = pack_bf16x4(acc1.x, acc1.y, acc1.z, acc1.w);
        }
        if (c4 < hidden4) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 4
            for (unsigned int k = 0; k < topk; ++k) {
                const float4* src4 = reinterpret_cast<const float4*>(expert_out + s_row_base[k]);
                const float4 v = __ldg(src4 + c4);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            out4[c4] = pack_bf16x4(acc.x, acc.y, acc.z, acc.w);
        }
        return;
    }

    // Fast path 2: 64-bit float2 loads + 32-bit bf16x2 stores when hidden % 2 == 0 (e.g. 7170).
    if (topk <= MAX_SMEM_TOPK &&
        (hidden & 1u) == 0u &&
        (((uintptr_t)expert_out & 7u) == 0u) &&
        (((uintptr_t)out_row & 3u) == 0u)) {
        const unsigned int hidden2 = hidden >> 1;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out_row);
        for (unsigned int c2 = threadIdx.x; c2 < hidden2; c2 += blockDim.x) {
            float2 acc = make_float2(0.0f, 0.0f);
#pragma unroll 4
            for (unsigned int k = 0; k < topk; ++k) {
                const float2* src2 = reinterpret_cast<const float2*>(expert_out + s_row_base[k]);
                const float2 v = __ldg(src2 + c2);
                acc.x += v.x;
                acc.y += v.y;
            }
            out2[c2] = __halves2bfloat162(__float2bfloat16(acc.x), __float2bfloat16(acc.y));
        }
        return;
    }

    // Scalar fallback for odd hidden, unaligned pointers, or large topk.
    if (topk <= MAX_SMEM_TOPK) {
        for (unsigned int c = threadIdx.x; c < hidden; c += blockDim.x) {
            float acc = 0.0f;
            for (unsigned int k = 0; k < topk; ++k) {
                acc += __ldg(&expert_out[s_row_base[k] + c]);
            }
            out_row[c] = __float2bfloat16(acc);
        }
    } else {
        for (unsigned int c = threadIdx.x; c < hidden; c += blockDim.x) {
            float acc = 0.0f;
            for (unsigned int k = 0; k < topk; ++k) {
                const long long row = __ldg(&token_to_perm[(unsigned long long)token * topk + k]);
                acc += __ldg(&expert_out[row * hidden + c]);
            }
            out_row[c] = __float2bfloat16(acc);
        }
    }
}

// Router top-k on the device: one block of 128 threads per token.
//
//   score  = sqrt(softplus(logit))            (softplus: x > 20 ? x : log1p(exp(x)), fp32)
//   biased = score + (image_row ? bias_vl : bias), or -inf where the expert is NOT resident
//   top-k by biased, ties -> LOWER expert id   (what torch.topk yields here; the host router
//                                               replayed the engine exactly with this rule)
//   w_j    = score_j / (sum_{picks, in pick order} score + 1e-20) * route_scale
//
// Replaces a [T, 384] D2H plus a host sort that measured 6.5 ms per layer at T=2048.
namespace {
constexpr int ROUTE_THREADS = 128;
constexpr int ROUTE_EXPERTS = 384;
constexpr int ROUTE_PER_THREAD = ROUTE_EXPERTS / ROUTE_THREADS;
constexpr int ROUTE_MAX_K = 8;

// (value, id) argmax with the lower id winning ties.
__device__ __forceinline__ bool route_better(float v, int id, float bv, int bid) {
    return v > bv || (v == bv && id < bid);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(ROUTE_THREADS) dsv41_route_topk(
    const float* __restrict__ logits,         // [T, 384] fp32 router GEMM output
    const float* __restrict__ bias,           // [384]
    const float* __restrict__ bias_vl,        // [384]
    const unsigned char* __restrict__ image,  // [T] 1 = image row
    const unsigned char* __restrict__ resident, // [384] 1 = routable
    int* __restrict__ out_idx,                // [T, k]
    float* __restrict__ out_w,                // [T, k]
    unsigned int k,
    float route_scale
) {
    __shared__ float s_score[ROUTE_EXPERTS];
    __shared__ float s_biased[ROUTE_EXPERTS];

    if (k > (unsigned int)ROUTE_MAX_K) k = (unsigned int)ROUTE_MAX_K;
    const unsigned int token = blockIdx.x;
    const float* row = logits + (unsigned long long)token * ROUTE_EXPERTS;

    // Issue logits, residency, image flag, and bias loads together to overlap cold-L2 misses.
    const unsigned char is_img = __ldg(&image[token]);
    float rx[ROUTE_PER_THREAD];
    unsigned char rres[ROUTE_PER_THREAD];
    float rb[ROUTE_PER_THREAD];
    if (bias != nullptr && bias_vl != nullptr) {
        float rb0[ROUTE_PER_THREAD];
        float rb1[ROUTE_PER_THREAD];
#pragma unroll
        for (int j = 0; j < ROUTE_PER_THREAD; ++j) {
            const int e = threadIdx.x + j * ROUTE_THREADS;
            rx[j] = __ldg(&row[e]);
            rres[j] = __ldg(&resident[e]);
            rb0[j] = __ldg(&bias[e]);
            rb1[j] = __ldg(&bias_vl[e]);
        }
#pragma unroll
        for (int j = 0; j < ROUTE_PER_THREAD; ++j) {
            rb[j] = is_img ? rb1[j] : rb0[j];
        }
    } else {
        const float* b = is_img ? bias_vl : bias;
#pragma unroll
        for (int j = 0; j < ROUTE_PER_THREAD; ++j) {
            const int e = threadIdx.x + j * ROUTE_THREADS;
            rx[j] = __ldg(&row[e]);
            rres[j] = __ldg(&resident[e]);
            rb[j] = __ldg(&b[e]);
        }
    }

#pragma unroll
    for (int j = 0; j < ROUTE_PER_THREAD; ++j) {
        const int e = threadIdx.x + j * ROUTE_THREADS;
        const float x = rx[j];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        const float score = sqrtf(sp);
        s_score[e] = score;
        s_biased[e] = rres[j] ? (score + rb[j]) : -INFINITY;
    }
    __syncthreads();

    if (threadIdx.x >= 32 || k == 0) return;

    const int lane = threadIdx.x;
    constexpr int PER_LANE = ROUTE_EXPERTS / 32; // 12 experts per lane in registers
    float v[PER_LANE];
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) {
        v[j] = s_biased[lane + j * 32];
    }

    int my_pick = 0;
#pragma unroll 1
    for (unsigned int pick = 0; pick < k; ++pick) {
        float bv = -INFINITY;
        int bid = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < PER_LANE; ++j) {
            const int e = lane + j * 32;
            if (route_better(v[j], e, bv, bid)) {
                bv = v[j];
                bid = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oid = __shfl_down_sync(0xffffffffu, bid, off);
            if (route_better(ov, oid, bv, bid)) {
                bv = ov;
                bid = oid;
            }
        }
        if (lane == 0 && bid == 0x7fffffff) bid = 0;
        const int chosen = __shfl_sync(0xffffffffu, bid, 0);
        if ((unsigned int)lane == pick) my_pick = chosen;
#pragma unroll
        for (int j = 0; j < PER_LANE; ++j) {
            if (lane + j * 32 == chosen) v[j] = -INFINITY;
        }
    }

    const float my_score = ((unsigned int)lane < k) ? s_score[my_pick] : 0.0f;
    float sum = 0.0f;
    for (unsigned int p = 0; p < k; ++p) {
        sum += __shfl_sync(0xffffffffu, my_score, p);
    }
    const float den = sum + 1e-20f;
    if ((unsigned int)lane < k) {
        const unsigned long long out_off = (unsigned long long)token * k + lane;
        out_idx[out_off] = my_pick;
        out_w[out_off] = (my_score / den) * route_scale;
    }
}
