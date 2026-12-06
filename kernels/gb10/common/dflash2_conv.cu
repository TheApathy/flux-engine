// SPDX-License-Identifier: AGPL-3.0-only
//
// DFlash2 `GroupedDynamicCausalConv` kernels for single-sequence and batched
// draft steps (`layers/ops/dflash2_conv.rs`).
//
// Exposes four entry points:
//   - `dflash2_conv_prepare` / `dflash2_conv_finish`: single-sequence stage-0
//     and stage-1 flat element-parallel launches (`grid = ceil(n_attn*h/256)`,
//     `block = 256`).
//   - `dflash2_conv_prepare_batched` / `dflash2_conv_finish_batched`: batched
//     multi-sequence stage-0 and stage-1 variants (`grid = ceil(n_attn*h/256)`,
//     `block = 256`).
//
// Math (matches z-lab/dflash `dflash/model.py`):
//   out[l,g,s] = Σ_o (base[stage][o][g*GS+s] + dyn[l,stage,o,g]) * x[l-o,g,s]
// with x[-1] = 0 (causal pad at the block start), GROUP_SIZE 16, KERNEL_SIZE 2.

#include <cuda_bf16.h>
#include <stdint.h>

#define DF2_GS 16u
#define DF2_K  2u
// Switch from 32-bit (2xBF16) to 128-bit (8xBF16 uint4) once >= 40 uint4 CTAs
// (>= 2 full waves across GB10's 20 SMs) are active; keeps all 20 SMs busy at
// small draft lengths (n_attn = 8..16) while saturating 128-bit coalesced memory
// bandwidth and 8x group-broadcast reuse at medium/large n_attn (128..1024+).
#define DF2_U4_MIN_GROUPS_X_ROWS 5120u

union Df2PackBf16x2 {
    unsigned int u;
    __nv_bfloat162 b2;
};

__device__ __forceinline__ float2 df2_u32_to_f32x2(unsigned int u) {
    Df2PackBf16x2 p;
    p.u = u;
    return __bfloat1622float2(p.b2);
}

__device__ __forceinline__ unsigned int df2_f32x2_to_u32(float lo, float hi) {
    Df2PackBf16x2 p;
    p.b2 = __floats2bfloat162_rn(lo, hi);
    return p.u;
}

__device__ __forceinline__ void df2_divmod_row(
    unsigned int vid,
    unsigned int vpr,
    unsigned int& t,
    unsigned int& vc
) {
    if ((vpr & (vpr - 1u)) == 0u) {
        const unsigned int sh = 31u - __clz(vpr);
        t = vid >> sh;
        vc = vid & (vpr - 1u);
    } else {
        t = vid / vpr;
        vc = vid - t * vpr;
    }
}

__device__ __forceinline__ bool df2_has_prev_batched(unsigned int t, unsigned int block_len) {
    if (block_len <= 1u) return false;
    return ((block_len & (block_len - 1u)) == 0u)
        ? ((t & (block_len - 1u)) != 0u)
        : ((t % block_len) > 0u);
}

__device__ __forceinline__ unsigned int df2_eval_pair(
    unsigned int b0_u, unsigned int x0_u, float d0,
    unsigned int b1_u, unsigned int x1_u, float d1
) {
    const float2 bf0 = df2_u32_to_f32x2(b0_u);
    const float2 xf0 = df2_u32_to_f32x2(x0_u);
    const float2 bf1 = df2_u32_to_f32x2(b1_u);
    const float2 xf1 = df2_u32_to_f32x2(x1_u);
    const float a0 = __fmaf_rn(__fadd_rn(bf1.x, d1), xf1.x, __fmul_rn(__fadd_rn(bf0.x, d0), xf0.x));
    const float a1 = __fmaf_rn(__fadd_rn(bf1.y, d1), xf1.y, __fmul_rn(__fadd_rn(bf0.y, d0), xf0.y));
    return df2_f32x2_to_u32(a0, a1);
}

__device__ __forceinline__ unsigned int df2_eval_pair0(
    unsigned int b0_u, unsigned int x0_u, float d0
) {
    const float2 bf0 = df2_u32_to_f32x2(b0_u);
    const float2 xf0 = df2_u32_to_f32x2(x0_u);
    return df2_f32x2_to_u32(
        __fmul_rn(__fadd_rn(bf0.x, d0), xf0.x),
        __fmul_rn(__fadd_rn(bf0.y, d0), xf0.y)
    );
}

// Stage 0 over `hidden`, plus export of the stage-1 dynamic rows for `finish`.
//   x        [n_attn, h]                 h = groups*16
//   dyn      [n_attn, 2*K*groups]        both stages
//   base     [2, K, h]                   stage 0 is the first K*h
//   out      [n_attn, h]
//   dyn1_out [n_attn, K*groups]          stage-1 slice, consumed by finish
extern "C" __global__ void dflash2_conv_prepare(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ dyn1_out,
    unsigned int n_attn,
    unsigned int groups
) {
    const unsigned int vid = (blockIdx.x << 8) + threadIdx.x;
    const size_t ng = (size_t)n_attn * (size_t)groups;
    if (ng == 0ull) return;

    const uintptr_t ptr_mask = (uintptr_t)x | (uintptr_t)base | (uintptr_t)out;
    if ((ng >= DF2_U4_MIN_GROUPS_X_ROWS) && ((ptr_mask & 15u) == 0u)) {
        const unsigned int vpr = groups << 1;
        if ((size_t)vid >= (ng << 1)) return;

        unsigned int t, vc;
        df2_divmod_row(vid, vpr, t, vc);
        const unsigned int g = vc >> 1;
        const __nv_bfloat16* dr = dyn + (size_t)t * (groups << 2);
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        const uint4* bv = reinterpret_cast<const uint4*>(base);
        const size_t roff = (size_t)t * vpr + vc;

        const float d0 = __bfloat162float(__ldg(&dr[g]));
        const uint4 b0 = __ldg(&bv[vc]);
        const uint4 x0 = __ldg(&xv[roff]);

        uint4 ov;
        if (t > 0u) {
            const float d1 = __bfloat162float(__ldg(&dr[groups + g]));
            const uint4 b1 = __ldg(&bv[vpr + vc]);
            const uint4 x1 = __ldg(&xv[roff - vpr]);
            ov.x = df2_eval_pair(b0.x, x0.x, d0, b1.x, x1.x, d1);
            ov.y = df2_eval_pair(b0.y, x0.y, d0, b1.y, x1.y, d1);
            ov.z = df2_eval_pair(b0.z, x0.z, d0, b1.z, x1.z, d1);
            ov.w = df2_eval_pair(b0.w, x0.w, d0, b1.w, x1.w, d1);
        } else {
            ov.x = df2_eval_pair0(b0.x, x0.x, d0);
            ov.y = df2_eval_pair0(b0.y, x0.y, d0);
            ov.z = df2_eval_pair0(b0.z, x0.z, d0);
            ov.w = df2_eval_pair0(b0.w, x0.w, d0);
        }
        reinterpret_cast<uint4*>(out)[roff] = ov;

        const unsigned int d1len = groups << 1;
        if (((groups & 3u) == 0u) && ((((uintptr_t)dyn | (uintptr_t)dyn1_out) & 15u) == 0u)) {
            if (vc < (groups >> 2)) {
                reinterpret_cast<uint4*>(dyn1_out + (size_t)t * d1len)[vc] =
                    __ldg(&reinterpret_cast<const uint4*>(dr + d1len)[vc]);
            }
        } else if ((((uintptr_t)dyn | (uintptr_t)dyn1_out) & 3u) == 0u) {
            if (vc < groups) {
                reinterpret_cast<unsigned int*>(dyn1_out + (size_t)t * d1len)[vc] =
                    __ldg(&reinterpret_cast<const unsigned int*>(dr + d1len)[vc]);
            }
        } else {
            dyn1_out[(size_t)t * d1len + vc] = __ldg(&dr[d1len + vc]);
        }
        return;
    }

    if ((ptr_mask & 3u) == 0u) {
        const unsigned int vpr = groups << 3;
        if ((size_t)vid >= (ng << 3)) return;

        unsigned int t, vc;
        df2_divmod_row(vid, vpr, t, vc);
        const unsigned int g = vc >> 3;
        const __nv_bfloat16* dr = dyn + (size_t)t * (groups << 2);
        const unsigned int* xv = reinterpret_cast<const unsigned int*>(x);
        const unsigned int* bv = reinterpret_cast<const unsigned int*>(base);
        const size_t roff = (size_t)t * vpr + vc;

        const float d0 = __bfloat162float(__ldg(&dr[g]));
        const unsigned int b0 = __ldg(&bv[vc]);
        const unsigned int x0 = __ldg(&xv[roff]);
        unsigned int ov;
        if (t > 0u) {
            const float d1 = __bfloat162float(__ldg(&dr[groups + g]));
            ov = df2_eval_pair(b0, x0, d0, __ldg(&bv[vpr + vc]), __ldg(&xv[roff - vpr]), d1);
        } else {
            ov = df2_eval_pair0(b0, x0, d0);
        }
        reinterpret_cast<unsigned int*>(out)[roff] = ov;

        const unsigned int d1len = groups << 1;
        if ((((uintptr_t)dyn | (uintptr_t)dyn1_out) & 3u) == 0u) {
            if (vc < groups) {
                reinterpret_cast<unsigned int*>(dyn1_out + (size_t)t * d1len)[vc] =
                    __ldg(&reinterpret_cast<const unsigned int*>(dr + d1len)[vc]);
            }
        } else if (vc < d1len) {
            dyn1_out[(size_t)t * d1len + vc] = __ldg(&dr[d1len + vc]);
        }
        return;
    }

    const unsigned int h = groups * DF2_GS;
    if (vid >= n_attn * h) return;

    const unsigned int t = vid / h;
    const unsigned int c = vid - t * h;
    const unsigned int g = c / DF2_GS;

    const unsigned int dyn_stride = 2u * DF2_K * groups;
    const __nv_bfloat16* dr = dyn + (size_t)t * dyn_stride;

    float acc = (__bfloat162float(base[c]) + __bfloat162float(dr[g]))
              * __bfloat162float(x[(size_t)t * h + c]);
    if (t > 0) {
        acc += (__bfloat162float(base[h + c]) + __bfloat162float(dr[groups + g]))
             * __bfloat162float(x[(size_t)(t - 1) * h + c]);
    }
    out[(size_t)t * h + c] = __float2bfloat16(acc);

    const unsigned int d1 = DF2_K * groups;
    if (c < d1) {
        dyn1_out[(size_t)t * d1 + c] = dr[d1 + c];
    }
}

// Stage 1 over the sublayer output.
//   dyn  [n_attn, K*groups]   the slice `prepare` exported
//   base [2, K, h]            stage 1 begins at K*h
extern "C" __global__ void dflash2_conv_finish(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    unsigned int n_attn,
    unsigned int groups
) {
    const unsigned int vid = (blockIdx.x << 8) + threadIdx.x;
    const size_t ng = (size_t)n_attn * (size_t)groups;
    if (ng == 0ull) return;

    const unsigned int h = groups * DF2_GS;
    const __nv_bfloat16* b1 = base + (size_t)DF2_K * h;
    const uintptr_t ptr_mask = (uintptr_t)x | (uintptr_t)b1 | (uintptr_t)out;

    if ((ng >= DF2_U4_MIN_GROUPS_X_ROWS) && ((ptr_mask & 15u) == 0u)) {
        const unsigned int vpr = groups << 1;
        if ((size_t)vid >= (ng << 1)) return;

        unsigned int t, vc;
        df2_divmod_row(vid, vpr, t, vc);
        const unsigned int g = vc >> 1;
        const __nv_bfloat16* dr = dyn + (size_t)t * (groups << 1);
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        const uint4* bv = reinterpret_cast<const uint4*>(b1);
        const size_t roff = (size_t)t * vpr + vc;

        const float d0 = __bfloat162float(__ldg(&dr[g]));
        const uint4 b0 = __ldg(&bv[vc]);
        const uint4 x0 = __ldg(&xv[roff]);

        uint4 ov;
        if (t > 0u) {
            const float d1 = __bfloat162float(__ldg(&dr[groups + g]));
            const uint4 b1v = __ldg(&bv[vpr + vc]);
            const uint4 x1v = __ldg(&xv[roff - vpr]);
            ov.x = df2_eval_pair(b0.x, x0.x, d0, b1v.x, x1v.x, d1);
            ov.y = df2_eval_pair(b0.y, x0.y, d0, b1v.y, x1v.y, d1);
            ov.z = df2_eval_pair(b0.z, x0.z, d0, b1v.z, x1v.z, d1);
            ov.w = df2_eval_pair(b0.w, x0.w, d0, b1v.w, x1v.w, d1);
        } else {
            ov.x = df2_eval_pair0(b0.x, x0.x, d0);
            ov.y = df2_eval_pair0(b0.y, x0.y, d0);
            ov.z = df2_eval_pair0(b0.z, x0.z, d0);
            ov.w = df2_eval_pair0(b0.w, x0.w, d0);
        }
        reinterpret_cast<uint4*>(out)[roff] = ov;
        return;
    }

    if ((ptr_mask & 3u) == 0u) {
        const unsigned int vpr = groups << 3;
        if ((size_t)vid >= (ng << 3)) return;

        unsigned int t, vc;
        df2_divmod_row(vid, vpr, t, vc);
        const unsigned int g = vc >> 3;
        const __nv_bfloat16* dr = dyn + (size_t)t * (groups << 1);
        const unsigned int* xv = reinterpret_cast<const unsigned int*>(x);
        const unsigned int* bv = reinterpret_cast<const unsigned int*>(b1);
        const size_t roff = (size_t)t * vpr + vc;

        const float d0 = __bfloat162float(__ldg(&dr[g]));
        const unsigned int b0 = __ldg(&bv[vc]);
        const unsigned int x0 = __ldg(&xv[roff]);
        unsigned int ov;
        if (t > 0u) {
            const float d1 = __bfloat162float(__ldg(&dr[groups + g]));
            ov = df2_eval_pair(b0, x0, d0, __ldg(&bv[vpr + vc]), __ldg(&xv[roff - vpr]), d1);
        } else {
            ov = df2_eval_pair0(b0, x0, d0);
        }
        reinterpret_cast<unsigned int*>(out)[roff] = ov;
        return;
    }

    if (vid >= n_attn * h) return;

    const unsigned int t = vid / h;
    const unsigned int c = vid - t * h;
    const unsigned int g = c / DF2_GS;

    const unsigned int dyn_stride = DF2_K * groups;
    const __nv_bfloat16* dr = dyn + (size_t)t * dyn_stride;

    float acc = (__bfloat162float(b1[c]) + __bfloat162float(dr[g]))
              * __bfloat162float(x[(size_t)t * h + c]);
    if (t > 0) {
        acc += (__bfloat162float(b1[h + c]) + __bfloat162float(dr[groups + g]))
             * __bfloat162float(x[(size_t)(t - 1) * h + c]);
    }
    out[(size_t)t * h + c] = __float2bfloat16(acc);
}

// Batched stage-0 conv across concatenated sequence blocks of length
// `block_len` (`n_attn = batch_size * block_len`). Resets causal history at
// every `t % block_len == 0` boundary so adjacent sequences never bleed.
extern "C" __global__ void dflash2_conv_prepare_batched(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ dyn1_out,
    unsigned int n_attn,
    unsigned int groups,
    unsigned int block_len
) {
    const unsigned int vid = (blockIdx.x << 8) + threadIdx.x;
    const size_t ng = (size_t)n_attn * (size_t)groups;
    if (ng == 0ull) return;

    const uintptr_t ptr_mask = (uintptr_t)x | (uintptr_t)base | (uintptr_t)out;
    if ((ng >= DF2_U4_MIN_GROUPS_X_ROWS) && ((ptr_mask & 15u) == 0u)) {
        const unsigned int vpr = groups << 1;
        if ((size_t)vid >= (ng << 1)) return;

        unsigned int t, vc;
        df2_divmod_row(vid, vpr, t, vc);
        const unsigned int g = vc >> 1;
        const __nv_bfloat16* dr = dyn + (size_t)t * (groups << 2);
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        const uint4* bv = reinterpret_cast<const uint4*>(base);
        const size_t roff = (size_t)t * vpr + vc;

        const float d0 = __bfloat162float(__ldg(&dr[g]));
        const uint4 b0 = __ldg(&bv[vc]);
        const uint4 x0 = __ldg(&xv[roff]);

        uint4 ov;
        if (df2_has_prev_batched(t, block_len)) {
            const float d1 = __bfloat162float(__ldg(&dr[groups + g]));
            const uint4 b1 = __ldg(&bv[vpr + vc]);
            const uint4 x1 = __ldg(&xv[roff - vpr]);
            ov.x = df2_eval_pair(b0.x, x0.x, d0, b1.x, x1.x, d1);
            ov.y = df2_eval_pair(b0.y, x0.y, d0, b1.y, x1.y, d1);
            ov.z = df2_eval_pair(b0.z, x0.z, d0, b1.z, x1.z, d1);
            ov.w = df2_eval_pair(b0.w, x0.w, d0, b1.w, x1.w, d1);
        } else {
            ov.x = df2_eval_pair0(b0.x, x0.x, d0);
            ov.y = df2_eval_pair0(b0.y, x0.y, d0);
            ov.z = df2_eval_pair0(b0.z, x0.z, d0);
            ov.w = df2_eval_pair0(b0.w, x0.w, d0);
        }
        reinterpret_cast<uint4*>(out)[roff] = ov;

        const unsigned int d1len = groups << 1;
        if (((groups & 3u) == 0u) && ((((uintptr_t)dyn | (uintptr_t)dyn1_out) & 15u) == 0u)) {
            if (vc < (groups >> 2)) {
                reinterpret_cast<uint4*>(dyn1_out + (size_t)t * d1len)[vc] =
                    __ldg(&reinterpret_cast<const uint4*>(dr + d1len)[vc]);
            }
        } else if ((((uintptr_t)dyn | (uintptr_t)dyn1_out) & 3u) == 0u) {
            if (vc < groups) {
                reinterpret_cast<unsigned int*>(dyn1_out + (size_t)t * d1len)[vc] =
                    __ldg(&reinterpret_cast<const unsigned int*>(dr + d1len)[vc]);
            }
        } else {
            dyn1_out[(size_t)t * d1len + vc] = __ldg(&dr[d1len + vc]);
        }
        return;
    }

    if ((ptr_mask & 3u) == 0u) {
        const unsigned int vpr = groups << 3;
        if ((size_t)vid >= (ng << 3)) return;

        unsigned int t, vc;
        df2_divmod_row(vid, vpr, t, vc);
        const unsigned int g = vc >> 3;
        const __nv_bfloat16* dr = dyn + (size_t)t * (groups << 2);
        const unsigned int* xv = reinterpret_cast<const unsigned int*>(x);
        const unsigned int* bv = reinterpret_cast<const unsigned int*>(base);
        const size_t roff = (size_t)t * vpr + vc;

        const float d0 = __bfloat162float(__ldg(&dr[g]));
        const unsigned int b0 = __ldg(&bv[vc]);
        const unsigned int x0 = __ldg(&xv[roff]);
        unsigned int ov;
        if (df2_has_prev_batched(t, block_len)) {
            const float d1 = __bfloat162float(__ldg(&dr[groups + g]));
            ov = df2_eval_pair(b0, x0, d0, __ldg(&bv[vpr + vc]), __ldg(&xv[roff - vpr]), d1);
        } else {
            ov = df2_eval_pair0(b0, x0, d0);
        }
        reinterpret_cast<unsigned int*>(out)[roff] = ov;

        const unsigned int d1len = groups << 1;
        if ((((uintptr_t)dyn | (uintptr_t)dyn1_out) & 3u) == 0u) {
            if (vc < groups) {
                reinterpret_cast<unsigned int*>(dyn1_out + (size_t)t * d1len)[vc] =
                    __ldg(&reinterpret_cast<const unsigned int*>(dr + d1len)[vc]);
            }
        } else if (vc < d1len) {
            dyn1_out[(size_t)t * d1len + vc] = __ldg(&dr[d1len + vc]);
        }
        return;
    }

    const unsigned int h = groups * DF2_GS;
    if (vid >= n_attn * h) return;

    const unsigned int t = vid / h;
    const unsigned int c = vid - t * h;
    const unsigned int g = c / DF2_GS;

    const unsigned int dyn_stride = 2u * DF2_K * groups;
    const __nv_bfloat16* dr = dyn + (size_t)t * dyn_stride;

    float acc = (__bfloat162float(base[c]) + __bfloat162float(dr[g]))
              * __bfloat162float(x[(size_t)t * h + c]);
    if (block_len > 1u && (t % block_len) > 0u) {
        acc += (__bfloat162float(base[h + c]) + __bfloat162float(dr[groups + g]))
             * __bfloat162float(x[(size_t)(t - 1) * h + c]);
    }
    out[(size_t)t * h + c] = __float2bfloat16(acc);

    const unsigned int d1 = DF2_K * groups;
    if (c < d1) {
        dyn1_out[(size_t)t * d1 + c] = dr[d1 + c];
    }
}

// Batched stage-1 conv across concatenated sequence blocks of length
// `block_len`. Resets causal history at every `t % block_len == 0` boundary.
extern "C" __global__ void dflash2_conv_finish_batched(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    unsigned int n_attn,
    unsigned int groups,
    unsigned int block_len
) {
    const unsigned int vid = (blockIdx.x << 8) + threadIdx.x;
    const size_t ng = (size_t)n_attn * (size_t)groups;
    if (ng == 0ull) return;

    const unsigned int h = groups * DF2_GS;
    const __nv_bfloat16* b1 = base + (size_t)DF2_K * h;
    const uintptr_t ptr_mask = (uintptr_t)x | (uintptr_t)b1 | (uintptr_t)out;

    if ((ng >= DF2_U4_MIN_GROUPS_X_ROWS) && ((ptr_mask & 15u) == 0u)) {
        const unsigned int vpr = groups << 1;
        if ((size_t)vid >= (ng << 1)) return;

        unsigned int t, vc;
        df2_divmod_row(vid, vpr, t, vc);
        const unsigned int g = vc >> 1;
        const __nv_bfloat16* dr = dyn + (size_t)t * (groups << 1);
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        const uint4* bv = reinterpret_cast<const uint4*>(b1);
        const size_t roff = (size_t)t * vpr + vc;

        const float d0 = __bfloat162float(__ldg(&dr[g]));
        const uint4 b0 = __ldg(&bv[vc]);
        const uint4 x0 = __ldg(&xv[roff]);

        uint4 ov;
        if (df2_has_prev_batched(t, block_len)) {
            const float d1 = __bfloat162float(__ldg(&dr[groups + g]));
            const uint4 b1v = __ldg(&bv[vpr + vc]);
            const uint4 x1v = __ldg(&xv[roff - vpr]);
            ov.x = df2_eval_pair(b0.x, x0.x, d0, b1v.x, x1v.x, d1);
            ov.y = df2_eval_pair(b0.y, x0.y, d0, b1v.y, x1v.y, d1);
            ov.z = df2_eval_pair(b0.z, x0.z, d0, b1v.z, x1v.z, d1);
            ov.w = df2_eval_pair(b0.w, x0.w, d0, b1v.w, x1v.w, d1);
        } else {
            ov.x = df2_eval_pair0(b0.x, x0.x, d0);
            ov.y = df2_eval_pair0(b0.y, x0.y, d0);
            ov.z = df2_eval_pair0(b0.z, x0.z, d0);
            ov.w = df2_eval_pair0(b0.w, x0.w, d0);
        }
        reinterpret_cast<uint4*>(out)[roff] = ov;
        return;
    }

    if ((ptr_mask & 3u) == 0u) {
        const unsigned int vpr = groups << 3;
        if ((size_t)vid >= (ng << 3)) return;

        unsigned int t, vc;
        df2_divmod_row(vid, vpr, t, vc);
        const unsigned int g = vc >> 3;
        const __nv_bfloat16* dr = dyn + (size_t)t * (groups << 1);
        const unsigned int* xv = reinterpret_cast<const unsigned int*>(x);
        const unsigned int* bv = reinterpret_cast<const unsigned int*>(b1);
        const size_t roff = (size_t)t * vpr + vc;

        const float d0 = __bfloat162float(__ldg(&dr[g]));
        const unsigned int b0 = __ldg(&bv[vc]);
        const unsigned int x0 = __ldg(&xv[roff]);
        unsigned int ov;
        if (df2_has_prev_batched(t, block_len)) {
            const float d1 = __bfloat162float(__ldg(&dr[groups + g]));
            ov = df2_eval_pair(b0, x0, d0, __ldg(&bv[vpr + vc]), __ldg(&xv[roff - vpr]), d1);
        } else {
            ov = df2_eval_pair0(b0, x0, d0);
        }
        reinterpret_cast<unsigned int*>(out)[roff] = ov;
        return;
    }

    if (vid >= n_attn * h) return;

    const unsigned int t = vid / h;
    const unsigned int c = vid - t * h;
    const unsigned int g = c / DF2_GS;

    const unsigned int dyn_stride = DF2_K * groups;
    const __nv_bfloat16* dr = dyn + (size_t)t * dyn_stride;

    float acc = (__bfloat162float(b1[c]) + __bfloat162float(dr[g]))
              * __bfloat162float(x[(size_t)t * h + c]);
    if (block_len > 1u && (t % block_len) > 0u) {
        acc += (__bfloat162float(b1[h + c]) + __bfloat162float(dr[groups + g]))
             * __bfloat162float(x[(size_t)(t - 1) * h + c]);
    }
    out[(size_t)t * h + c] = __float2bfloat16(acc);
}
