// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1 DSpark draft/verify glue: the Markov-head draft loop, greedy row argmax, and the
// greedy accept rule. Everything reads its token ids from device memory, so a draft step and a
// verify step need no host round trip until the single accept readback.
//
// Reference: engine/model.py::dspark_draft (Markov bias) and v41_engine.py lean greedy verify.

#include <cuda_bf16.h>
#include <stdint.h>

#define DS_WARPS 8
#define DS_RANK 256

// lg[v] = f32(logits_row[v]) + f32(bf16(markov_head[v] . markov_embed[ids[i]]))   (fp32 accumulate)
// F.linear(e.bf16, markov_head) rounds its output to bf16 before `.float()`, as done here.
// Grid (ceil(V / DS_WARPS)), Block (32 * DS_WARPS). Warp -> one vocab row.
extern "C" __global__ void __launch_bounds__(32 * DS_WARPS) dsv41_markov_bias(
    const __nv_bfloat16* __restrict__ logits_row, const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ head, const uint32_t* __restrict__ ids, const int i,
    float* __restrict__ lg, const unsigned V) {
    const unsigned warp = threadIdx.x >> 5, L = threadIdx.x & 31;
    const unsigned v = blockIdx.x * DS_WARPS + warp;
    if (v >= V) return;
    const uint32_t tok = ids[i];
    // 256 = 32 lanes x 8: one uint4 of the embedding row and of the head row per lane.
    const uint4 e = __ldg(reinterpret_cast<const uint4*>(embed + (size_t)tok * DS_RANK) + L);
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(head + (size_t)v * DS_RANK) + L);
    const uint32_t ee[4] = {e.x, e.y, e.z, e.w}, ww[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(ee[q] << 16), __uint_as_float(ww[q] << 16)));
        acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(ee[q] & 0xffff0000u), __uint_as_float(ww[q] & 0xffff0000u)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (L == 0) lg[v] = __bfloat162float(logits_row[v]) + __bfloat162float(__float2bfloat16(acc));
}

// Batched Markov bias for C sequences at draft step `step_i` (0..k): reads markov_head[v] ONCE
// across all C sequences. Bit-identical per sequence to `dsv41_markov_bias`.
// logits_base: [C * k, V] bf16 (seq b, step_i -> row b * k + step_i)
// ids_base:    [C, k + 1] u32  (seq b, step_i -> ids_base[b * (k + 1) + step_i])
// lg_base:     [C, V] fp32
// Grid (ceil(V / DS_WARPS)), Block (32 * DS_WARPS).
extern "C" __global__ void __launch_bounds__(32 * DS_WARPS) dsv41_markov_bias_batch(
    const __nv_bfloat16* __restrict__ logits_base, const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ head, const uint32_t* __restrict__ ids_base,
    const int step_i, float* __restrict__ lg_base, const int C, const int k, const unsigned V) {
    const unsigned warp = threadIdx.x >> 5, L = threadIdx.x & 31;
    const unsigned v = blockIdx.x * DS_WARPS + warp;
    if (v >= V) return;
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(head + (size_t)v * DS_RANK) + L);
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    for (int b = 0; b < C; ++b) {
        const uint32_t tok = ids_base[b * (k + 1) + step_i];
        const uint4 e = __ldg(reinterpret_cast<const uint4*>(embed + (size_t)tok * DS_RANK) + L);
        const uint32_t ee[4] = {e.x, e.y, e.z, e.w};
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(ee[q] << 16), __uint_as_float(ww[q] << 16)));
            acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(ee[q] & 0xffff0000u), __uint_as_float(ww[q] & 0xffff0000u)));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (L == 0) {
            const size_t logit_row = (size_t)(b * k + step_i) * V;
            lg_base[(size_t)b * V + v] =
                __bfloat162float(logits_base[logit_row + v]) + __bfloat162float(__float2bfloat16(acc));
        }
    }
}

// Batched argmax over C fp32 rows [C, V] -> ids_base[b * (k + 1) + step_i + 1].
// Ties: LOWEST index (identical to `dsv41_argmax_f32`). Grid (C), Block (1024).
extern "C" __global__ void __launch_bounds__(1024) dsv41_argmax_f32_batch(
    const float* __restrict__ x, const unsigned V, uint32_t* __restrict__ ids_base,
    const int k, const int step_i) {
    __shared__ float sv[32];
    __shared__ unsigned si[32];
    const unsigned b = blockIdx.x;
    const float* row = x + (size_t)b * V;
    float best = -INFINITY;
    unsigned bi = 0xffffffffu;
    for (unsigned v = threadIdx.x; v < V; v += blockDim.x) {
        const float f = row[v];
        if (f > best) { best = f; bi = v; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float of = __shfl_xor_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (of > best || (of == best && oi < bi)) { best = of; bi = oi; }
    }
    const int w = threadIdx.x >> 5, L = threadIdx.x & 31;
    if (L == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        best = L < nw ? sv[L] : -INFINITY;
        bi = L < nw ? si[L] : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) {
            const float of = __shfl_xor_sync(0xffffffffu, best, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (of > best || (of == best && oi < bi)) { best = of; bi = oi; }
        }
        if (L == 0) ids_base[b * (k + 1) + step_i + 1] = (bi == 0xffffffffu) ? 0u : bi;
    }
}

// Argmax of one fp32 row -> out[slot] (ties: the LOWEST index, as torch.argmax). Grid (1), Block 1024.
extern "C" __global__ void __launch_bounds__(1024) dsv41_argmax_f32(const float* __restrict__ x, const unsigned V,
                                                                    uint32_t* __restrict__ out, const int slot) {
    __shared__ float sv[32];
    __shared__ unsigned si[32];
    float best = -INFINITY;
    unsigned bi = 0xffffffffu;
    for (unsigned v = threadIdx.x; v < V; v += blockDim.x) {
        const float f = x[v];
        if (f > best) { best = f; bi = v; }  // v ascends per thread: strict > keeps the lowest index
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float of = __shfl_xor_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (of > best || (of == best && oi < bi)) { best = of; bi = oi; }
    }
    const int w = threadIdx.x >> 5, L = threadIdx.x & 31;
    if (L == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        best = L < nw ? sv[L] : -INFINITY;
        bi = L < nw ? si[L] : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) {
            const float of = __shfl_xor_sync(0xffffffffu, best, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (of > best || (of == best && oi < bi)) { best = of; bi = oi; }
        }
        if (L == 0) out[slot] = (bi == 0xffffffffu) ? 0u : bi;
    }
}

// Argmax of each bf16 logits row r (stride V) -> am[r]. Grid (T), Block 1024.
extern "C" __global__ void __launch_bounds__(1024) dsv41_argmax_rows_bf16(const __nv_bfloat16* __restrict__ x,
                                                                          const unsigned V, uint32_t* __restrict__ am) {
    __shared__ float sv[32];
    __shared__ unsigned si[32];
    const __nv_bfloat16* row = x + (size_t)blockIdx.x * V;
    float best = -INFINITY;
    unsigned bi = 0xffffffffu;
    for (unsigned v = threadIdx.x; v < V; v += blockDim.x) {
        const float f = __bfloat162float(row[v]);
        if (f > best) { best = f; bi = v; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float of = __shfl_xor_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (of > best || (of == best && oi < bi)) { best = of; bi = oi; }
    }
    const int w = threadIdx.x >> 5, L = threadIdx.x & 31;
    if (L == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        best = L < nw ? sv[L] : -INFINITY;
        bi = L < nw ? si[L] : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) {
            const float of = __shfl_xor_sync(0xffffffffu, best, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (of > best || (of == best && oi < bi)) { best = of; bi = oi; }
        }
        if (L == 0) am[blockIdx.x] = (bi == 0xffffffffu) ? 0u : bi;
    }
}

// Greedy accept: a = number of LEADING drafts[i] == am[i] (i < B), bonus = am[a].
// res = {a, am[0..=B], drafts[0..B]} (2B + 2 u32): ONE readback carries everything the host needs.
// Grid (1), Block (1).
extern "C" __global__ void dsv41_dspark_accept(const uint32_t* __restrict__ am, const uint32_t* __restrict__ drafts,
                                               const int B, uint32_t* __restrict__ res) {
    int a = 0;
    while (a < B && am[a] == drafts[a]) ++a;
    res[0] = (uint32_t)a;
    for (int i = 0; i <= B; ++i) res[1 + i] = am[i];
    for (int i = 0; i < B; ++i) res[2 + B + i] = drafts[i];
}

// Sampled draft (T > 0): q = softmax(lg / T) over the vocab (fp32, as Python's
// `torch.softmax(lg / temperature, -1)`, no top_p), written to `q`; then ids[slot] = the
// inverse-CDF sample of q at uniform `u` (a host/request RNG value, so a step is reproducible).
// Deterministic: fixed thread->range split, an in-order block scan. Grid (1), Block 1024.
extern "C" __global__ void __launch_bounds__(1024) dsv41_sample_softmax(const float* __restrict__ lg, const unsigned V,
                                                                         const float temperature, const float u,
                                                                         float* __restrict__ q, uint32_t* __restrict__ ids,
                                                                         const int slot) {
    __shared__ float red[1024];
    __shared__ float part[1024];
    __shared__ int last_pos_tid;
    const int tid = threadIdx.x, nt = blockDim.x;
    const float inv_t = 1.0f / temperature;
    float m = -INFINITY;
    for (unsigned v = tid; v < V; v += nt) m = fmaxf(m, lg[v] * inv_t);
    red[tid] = m;
    __syncthreads();
    for (int s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float mx = red[0];
    __syncthreads();
    // Contiguous ranges per thread so the CDF order is the vocab order.
    const unsigned chunk = (V + nt - 1) / nt;
    const unsigned lo = tid * chunk, hi = min(V, lo + chunk);
    float s = 0.0f;
    unsigned last_pos_v = lo;
    bool has_pos = false;
    for (unsigned v = lo; v < hi; ++v) {
        const float e = expf(lg[v] * inv_t - mx);
        q[v] = e;
        if (e > 0.0f) {
            last_pos_v = v;
            has_pos = true;
        }
        s += e;
    }
    part[tid] = s;
    __syncthreads();
    if (tid == 0) {  // in-order exclusive scan
        float acc = 0.0f;
        int last_tid = -1;
        for (int i = 0; i < nt; ++i) {
            const float x = part[i];
            part[i] = acc;
            if (x > 0.0f) last_tid = i;
            acc += x;
        }
        red[0] = acc;
        last_pos_tid = last_tid;
    }
    __syncthreads();
    const float total = red[0];
    const int ltid = last_pos_tid;
    if (!isfinite(total) || total <= 0.0f || ltid < 0 || !isfinite(u) || u < 0.0f || u >= 1.0f) {
        // Poison q with zeros so the host rejection verifier fails closed instead of using stale ids.
        for (unsigned v = lo; v < hi; ++v) q[v] = 0.0f;
        if (tid == 0) ids[slot] = 0;
        return;
    }
    const float inv = 1.0f / total;
    const float target = u * total;
    // Walk unnormalized `e` values BEFORE multiplying `q` by `inv`, eliminating `e*(1/total)*total`
    // round-trip drift. Assign `target >= total` to the last thread with positive mass so empty tail
    // threads (when V is not divisible by nt) never write `V - 1` with zero probability.
    const float base = part[tid];
    const float end = tid + 1 < nt ? part[tid + 1] : total;
    const bool mine = (has_pos && target >= base && target < end) || (tid == ltid && target >= total);
    if (mine) {
        float acc = base;
        unsigned pick = last_pos_v;
        for (unsigned v = lo; v < hi; ++v) {
            const float e = q[v];
            if (e <= 0.0f) continue;
            acc += e;
            if (acc > target) { pick = v; break; }
        }
        ids[slot] = pick;
    }
    for (unsigned v = lo; v < hi; ++v) q[v] *= inv;
}
