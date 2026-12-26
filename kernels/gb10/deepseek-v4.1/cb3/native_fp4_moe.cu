// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1 routed experts in the PUBLISHED checkpoint format, read where they are.
//
// `native_arena.rs` reads an expert's tensors from the shard into page-locked host memory with
// O_DIRECT and hands these kernels the addresses. Nothing is repacked, requantised or copied to a
// second buffer, so the weights applied here are the bytes DeepSeek published.
//
// EXPERT FORMAT (the drafter's `mtp::Fp4Linear`):
//   w1, w3  packed e2m1 [2304, 2560] bytes (K = 5120; low nibble = even k, high nibble = odd k)
//   w2      packed e2m1 [5120, 1152] bytes (K = 2304)
//   s1..s3  UE8M0, one byte per 32 consecutive k of a row: [N, K / 32], value 2^(s - 127)
// Experts arrive as a table of addresses `ptrs` u64 [E][6] = {w1, s1, w3, s3, w2, s2}.
//
// ALIGNMENT. O_DIRECT keeps a tensor's file offset modulo the page, and safetensors only aligns
// to 8 bytes: half of the published shards put their experts at 8 (mod 16). Every weight load here
// is therefore 8 bytes wide; a 16-byte load would fault on those shards.
//
// TWO SHAPES of the same product:
//   - `dsv41_native_{gateup,down}_r{1,2,4,8}`: grouped GEMV for decode, DSpark verify and the
//     replay pass, up to 8 rows a group.
//   - `dsv41_native_{gate_up,down}_gemm[_m32]`: grouped tensor-core GEMM for prefill,
//     weights decoded in shared memory. Same tile shapes, shared-memory layout and rounding points
//     as `cb3_moe_gemm.cu`; only the weight fetch and decode differ.
//
// NUMERICS. e2m1 x 2^(s-127) is exact in bf16 and in fp32, and its product with a bf16 activation
// is exact in fp32, so `__fmaf_rn` below rounds once per accumulation, exactly as multiply-then-add
// would. Gate and up stay fp32 through the clamp, SwiGLU and route weight; h is rounded to bf16
// once; the down projection writes fp32 for the sum over picks. These are the rounding points of
// the released reference (`h = bf16(silu(min(g, L)) * clamp(u) * w)`).

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>

namespace {

constexpr int HIDDEN = 5120;
constexpr int INTER = 2304;

// ═════════════════════════════════════════════════════════════════════════════════════════════
// Decode: grouped GEMV
// ═════════════════════════════════════════════════════════════════════════════════════════════

constexpr int TOPK = 6;
constexpr int GV_MAXR = 8;             // rows one expert can receive in a decode pass (T <= 8)
constexpr int GV_GI = 2 + GV_MAXR;     // ints per group: {expert, rows, pick index x 8}
constexpr int GV_WARPS = 8;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// 8 packed bytes -> 16 floats in k order.
__device__ __forceinline__ void fp4x16(const uint2 v, float* w) {
    const uint32_t u[2] = {v.x, v.y};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __half2_raw hr =
                __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((u[i] >> (8 * b)) & 0xffu), __NV_E2M1);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            w[8 * i + 2 * b] = f.x;
            w[8 * i + 2 * b + 1] = f.y;
        }
    }
}

__device__ __forceinline__ void bf16x8(const uint4 v, float* f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

// One FP4 row against up to R activation rows. Lane L takes the 16-weight half groups
// c = L, L + 32, ..., so a warp's weight loads are contiguous 256-byte runs of 8-byte words.
// All weight and scale loads of the row are issued before any arithmetic.
template <int R, int K>
__device__ __forceinline__ void fp4_row(const uint8_t* __restrict__ w_row, const uint8_t* __restrict__ s_row,
                                        const __nv_bfloat16* const* xr, int nr, float* acc) {
    constexpr int G = K / 16;
    constexpr int PER = (G + 31) / 32;
    const int L = threadIdx.x & 31;
    uint2 wv[PER];
    uint32_t sv[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int c = L + 32 * i;
        const bool live = c < G;
        wv[i] = live ? __ldg(reinterpret_cast<const uint2*>(w_row) + c) : make_uint2(0, 0);
        sv[i] = live ? (uint32_t)__ldg(s_row + (c >> 1)) : 127u;
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int c = L + 32 * i;
        if (c >= G) break;
        float w[16];
        fp4x16(wv[i], w);
        const float s = ldexpf(1.0f, (int)sv[i] - 127);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= nr) break;
            float x[16];
#pragma unroll
            for (int q = 0; q < 2; ++q) bf16x8(__ldg(reinterpret_cast<const uint4*>(xr[r] + 16 * c) + q), x + 8 * q);
            float p = 0.0f;
#pragma unroll
            for (int q = 0; q < 16; ++q) p = __fmaf_rn(w[q], x[q], p);
            acc[r] = __fmaf_rn(p, s, acc[r]);
        }
    }
}

// Gate + up + SwiGLU. Grid (2304 / GV_WARPS, groups), block 32 * GV_WARPS. A warp owns output
// column n of one expert. h[pick, n] = bf16(silu(min(g, L)) * clamp(u, -L, L) * route_w[pick]).
template <int R>
__device__ __forceinline__ void gateup_gemv(const unsigned long long* __restrict__ ptrs,
                                            const __nv_bfloat16* __restrict__ y, const int* __restrict__ groups,
                                            const float* __restrict__ row_w, __nv_bfloat16* __restrict__ h,
                                            float limit) {
    const int warp = threadIdx.x >> 5, L = threadIdx.x & 31;
    const int n = blockIdx.x * GV_WARPS + warp;
    if (n >= INTER) return;
    const int* G = groups + blockIdx.y * GV_GI;
    const int nr = min(G[1], R);
    const unsigned long long* P = ptrs + (size_t)G[0] * 6;
    const __nv_bfloat16* xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) xr[r] = y + (size_t)(G[2 + (r < nr ? r : 0)] / TOPK) * HIDDEN;
    float ag[R], au[R];
#pragma unroll
    for (int r = 0; r < R; ++r) ag[r] = au[r] = 0.0f;
    const size_t rw = (size_t)n * (HIDDEN / 2), rs = (size_t)n * (HIDDEN / 32);
    fp4_row<R, HIDDEN>(reinterpret_cast<const uint8_t*>(P[0]) + rw, reinterpret_cast<const uint8_t*>(P[1]) + rs, xr, nr, ag);
    fp4_row<R, HIDDEN>(reinterpret_cast<const uint8_t*>(P[2]) + rw, reinterpret_cast<const uint8_t*>(P[3]) + rs, xr, nr, au);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= nr) break;
        const float gs = warp_sum(ag[r]), us = warp_sum(au[r]);
        if (L == 0) {
            const int row = G[2 + r];
            const float gv = fminf(gs, limit);
            const float uv = fminf(fmaxf(us, -limit), limit);
            const float sig = 1.0f / (1.0f + expf(-gv));
            h[(size_t)row * INTER + n] = __float2bfloat16(gv * sig * uv * row_w[row]);
        }
    }
}

// Down projection. Grid (5120 / GV_WARPS, groups), block 32 * GV_WARPS. down[pick, n], fp32.
template <int R>
__device__ __forceinline__ void down_gemv(const unsigned long long* __restrict__ ptrs,
                                          const __nv_bfloat16* __restrict__ h, const int* __restrict__ groups,
                                          float* __restrict__ down) {
    const int warp = threadIdx.x >> 5, L = threadIdx.x & 31;
    const int n = blockIdx.x * GV_WARPS + warp;
    if (n >= HIDDEN) return;
    const int* G = groups + blockIdx.y * GV_GI;
    const int nr = min(G[1], R);
    const unsigned long long* P = ptrs + (size_t)G[0] * 6;
    const __nv_bfloat16* xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) xr[r] = h + (size_t)G[2 + (r < nr ? r : 0)] * INTER;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    fp4_row<R, INTER>(reinterpret_cast<const uint8_t*>(P[4]) + (size_t)n * (INTER / 2),
                      reinterpret_cast<const uint8_t*>(P[5]) + (size_t)n * (INTER / 32), xr, nr, acc);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= nr) break;
        const float v = warp_sum(acc[r]);
        if (L == 0) down[(size_t)G[2 + r] * HIDDEN + n] = v;
    }
}

// ═════════════════════════════════════════════════════════════════════════════════════════════
// Prefill: grouped tensor-core GEMM, weights decoded in shared memory
// ═════════════════════════════════════════════════════════════════════════════════════════════

constexpr int BN = 64;
constexpr int BK = 64;  // two 32-weight scale groups per K step
constexpr int THREADS = 256;

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

/// The packed bytes one thread decodes: one row's one 32-weight scale group.
struct Raw {
    uint2 a, b;
    uint32_t s;
};

__device__ __forceinline__ Raw fetch_group(const uint8_t* w_row, const uint8_t* s_row, int k0) {
    const uint2* p = reinterpret_cast<const uint2*>(w_row + k0 / 2);
    Raw r;
    r.a = __ldg(p);
    r.b = __ldg(p + 1);
    r.s = (uint32_t)__ldg(s_row + k0 / 32);
    return r;
}

/// The eight e2m1 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} times 2^(s - 127) as bf16, split into a
/// low-byte and a high-byte table so `prmt` can select four weights at once. The magnitudes have
/// bf16 exponents 126..129, so for 2 <= s <= 252 every non-zero entry stays normal and the scale is
/// an exponent add; zero is masked out of it. Outside that range the float multiply is used.
__device__ __forceinline__ void scaled_table(uint32_t s, uint32_t (&tl)[2], uint32_t (&th)[2]) {
    constexpr uint32_t V[4] = {0x3F000000u, 0x3FC03F80u, 0x40404000u, 0x40C04080u};
    uint32_t p[4];
    if (s - 2u <= 250u) {
        const uint32_t d = ((s - 127u) << 7) & 0xFFFFu;
        const uint32_t dd = d | (d << 16);
        p[0] = __vadd2(V[0], dd & 0xFFFF0000u);
        p[1] = __vadd2(V[1], dd);
        p[2] = __vadd2(V[2], dd);
        p[3] = __vadd2(V[3], dd);
    } else {
        const float scale = ldexpf(1.0f, (int)s - 127);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat16 e0 = __float2bfloat16(__uint_as_float(V[j] << 16) * scale);
            const __nv_bfloat16 e1 = __float2bfloat16(__uint_as_float(V[j] & 0xFFFF0000u) * scale);
            p[j] = (uint32_t)(*reinterpret_cast<const unsigned short*>(&e0)) |
                   ((uint32_t)(*reinterpret_cast<const unsigned short*>(&e1)) << 16);
        }
    }
    tl[0] = prmt(p[0], p[1], 0x6420);
    th[0] = prmt(p[0], p[1], 0x7531);
    tl[1] = prmt(p[2], p[3], 0x6420);
    th[1] = prmt(p[2], p[3], 0x7531);
}

/// Four 3-bit magnitudes, one per byte -> a prmt selector (one per nibble, bit 3 clear: a set
/// bit 3 would replicate the selected byte's sign instead of copying it).
__device__ __forceinline__ uint32_t selector(uint32_t m) {
    const uint32_t t = m | (m >> 4);
    return (t & 0xFFu) | ((t >> 8) & 0xFF00u);
}

/// 32 packed weights -> 16 bf16 pairs in k order (pair i holds k = 2i low, 2i + 1 high).
__device__ __forceinline__ void decode32(const Raw& r, uint32_t (&out)[16]) {
    uint32_t tl[2], th[2];
    scaled_table(r.s, tl, th);
    const uint32_t w[4] = {r.a.x, r.a.y, r.b.x, r.b.y};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t s0 = selector(w[q] & 0x07070707u);         // even k: low nibbles
        const uint32_t s1 = selector((w[q] >> 4) & 0x07070707u);  // odd k: high nibbles
        const uint32_t lo0 = prmt(tl[0], tl[1], s0), lo1 = prmt(tl[0], tl[1], s1);
        const uint32_t hi0 = prmt(th[0], th[1], s0) | ((w[q] << 4) & 0x80808080u);
        const uint32_t hi1 = prmt(th[0], th[1], s1) | (w[q] & 0x80808080u);
        const uint32_t x01 = prmt(lo0, lo1, 0x5140), x23 = prmt(lo0, lo1, 0x7362);
        const uint32_t y01 = prmt(hi0, hi1, 0x5140), y23 = prmt(hi0, hi1, 0x7362);
        out[4 * q + 0] = prmt(x01, y01, 0x5140);
        out[4 * q + 1] = prmt(x01, y01, 0x7362);
        out[4 * q + 2] = prmt(x23, y23, 0x5140);
        out[4 * q + 3] = prmt(x23, y23, 0x7362);
    }
}

// SHARED LAYOUT (as `cb3_moe_gemm.cu`): a row of a K step is 64 bf16 = 8 16-byte chunks, unpadded,
// with the chunk index XOR-swizzled by row % 8 so ldmatrix and the decoders touch 8 bank groups.
__device__ __forceinline__ int swz(int row, int chunk) { return row * (BK / 8) + (chunk ^ (row & 7)); }

__device__ __forceinline__ void store_group(const Raw& r, uint4* dst, int row, int half) {
    uint32_t out[16];
    decode32(r, out);
#pragma unroll
    for (int q = 0; q < 4; ++q)
        dst[swz(row, 4 * half + q)] = make_uint4(out[4 * q], out[4 * q + 1], out[4 * q + 2], out[4 * q + 3]);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const uint4* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// Tile shape per M-tile height: 128 rows = 4 x 2 warps of 32 x 32; 32 rows = 8 warps of 32 x 8.
/// An output element's MMA sequence is the same in both, so the shape never changes a value.
template <int TBM>
struct Shape {
    static constexpr int WARPS_N = 8 / (TBM / 32);
    static constexpr int WN = BN / WARPS_N;
    static constexpr int NB = WN / 8;
    static constexpr int ACT = TBM * (BK / 8) / THREADS;
    static constexpr int GU_STAGE = (TBM + 2 * BN) * (BK / 8);
    static constexpr int DN_STAGE = (TBM + BN) * (BK / 8);
};

template <int TBM>
__device__ __forceinline__ void fetch_act(const __nv_bfloat16* const (&rp)[Shape<TBM>::ACT], int k0,
                                          uint4 (&v)[Shape<TBM>::ACT]) {
    const int col = (threadIdx.x % (BK / 8)) * 8;
#pragma unroll
    for (int e = 0; e < Shape<TBM>::ACT; ++e)
        // L2 only: a CTA reads each activation chunk once.
        v[e] = rp[e] ? __ldcg(reinterpret_cast<const uint4*>(rp[e] + k0 + col)) : make_uint4(0, 0, 0, 0);
}

template <int TBM>
__device__ __forceinline__ void store_act(const uint4 (&v)[Shape<TBM>::ACT], uint4* dst) {
#pragma unroll
    for (int e = 0; e < Shape<TBM>::ACT; ++e) {
        const int c = threadIdx.x + e * THREADS;
        dst[swz(c / (BK / 8), c % (BK / 8))] = v[e];
    }
}

__device__ __forceinline__ void load_a(uint32_t (&a)[2][4], const uint4* s_a, int wm, int kk) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < 2; ++i) ldmatrix_x4(a[i], s_a + swz(wm + i * 16 + lane % 16, kk / 8 + lane / 16));
}

template <int NB>
__device__ __forceinline__ void load_b(uint32_t (&b)[NB][2], const uint4* s_w, int wn, int kk) {
    const int lane = threadIdx.x % 32;
    if constexpr (NB == 1) {
        const uint32_t a = (uint32_t)__cvta_generic_to_shared(s_w + swz(wn + lane % 8, kk / 8 + (lane / 8) % 2));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b[0][0]), "=r"(b[0][1]) : "r"(a));
    } else {
#pragma unroll
        for (int j = 0; j < NB / 2; ++j) {
            uint32_t r[4];
            ldmatrix_x4(r, s_w + swz(wn + j * 16 + lane % 8 + (lane / 16) * 8, kk / 8 + (lane / 8) % 2));
            b[2 * j][0] = r[0];
            b[2 * j][1] = r[1];
            b[2 * j + 1][0] = r[2];
            b[2 * j + 1][1] = r[3];
        }
    }
}

template <int NB>
__device__ __forceinline__ void mma_strip(float (&acc)[2][NB][4], const uint32_t (&a)[2][4], const uint32_t (&b)[NB][2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) mma_bf16(acc[i][nb], a[i], b[nb][0], b[nb][1]);
}

// WORK LIST: tiles[] = {row_begin, rows, expert, h_begin}. `row_begin` indexes the expert-major row
// order (`src_tok`, `row_weight`, `out`); `h_begin` indexes the bounded h scratch, which consecutive
// launches reuse. Grid (N / BN, tiles), N fastest, so one tile's activations are read once and hit L2.

/// h[h_begin + row, n] = bf16(silu(min(g, L)) * clamp(u, -L, L) * route_w[row]), g and u fp32.
template <int TBM>
__device__ __forceinline__ void gate_up_gemm(const __nv_bfloat16* __restrict__ y, const int* __restrict__ src_tok,
                                             const int4* __restrict__ tiles,
                                             const unsigned long long* __restrict__ ptrs,
                                             const float* __restrict__ row_weight, __nv_bfloat16* __restrict__ h,
                                             float limit) {
    using Sh = Shape<TBM>;
    constexpr int NB = Sh::NB, K = HIDDEN, N = INTER;
    extern __shared__ __align__(128) uint4 smem[];

    const int4 tile = tiles[blockIdx.y];
    const int row_begin = tile.x, rows = tile.y;
    const int n0 = blockIdx.x * BN;
    const unsigned long long* P = ptrs + (size_t)tile.z * 6;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = (warp / Sh::WARPS_N) * 32, wn = (warp % Sh::WARPS_N) * Sh::WN;
    const bool live = wm < rows;
    float acc_g[2][NB][4], acc_u[2][NB][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NB; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc_g[i][j][e] = acc_u[i][j][e] = 0.0f;

    // Thread t decodes scale group t % 2 of row (t % 128) / 2 of w1 (t < 128) or w3 (t >= 128).
    const bool is_up = threadIdx.x >= 128;
    const int drow = (threadIdx.x % 128) / 2, dgrp = threadIdx.x % 2;
    const int w_off = (is_up ? TBM + BN : TBM) * (BK / 8);
    const size_t dn = (size_t)(n0 + drow);
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(P[is_up ? 2 : 0]) + dn * (K / 2);
    const uint8_t* s_row = reinterpret_cast<const uint8_t*>(P[is_up ? 3 : 1]) + dn * (K / 32);
    Raw cur = fetch_group(w_row, s_row, dgrp * 32);

    const __nv_bfloat16* rp[Sh::ACT];
#pragma unroll
    for (int e = 0; e < Sh::ACT; ++e) {
        const int row = (threadIdx.x + e * THREADS) / (BK / 8);
        rp[e] = row < rows ? y + (size_t)src_tok[row_begin + row] * K : nullptr;
    }
    uint4 a_reg[Sh::ACT];
    fetch_act<TBM>(rp, 0, a_reg);

    for (int k0 = 0; k0 < K; k0 += BK) {
        store_act<TBM>(a_reg, smem);
        store_group(cur, smem + w_off, drow, dgrp);
        __syncthreads();
        // The next step's loads go out now and land during the MMAs.
        if (k0 + BK < K) {
            cur = fetch_group(w_row, s_row, k0 + BK + dgrp * 32);
            fetch_act<TBM>(rp, k0 + BK, a_reg);
        }
        if (live) {
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a[2][4], b1[NB][2], b3[NB][2];
                load_a(a, smem, wm, kk);
                load_b<NB>(b1, smem + TBM * (BK / 8), wn, kk);
                load_b<NB>(b3, smem + (TBM + BN) * (BK / 8), wn, kk);
                mma_strip<NB>(acc_g, a, b1);
                mma_strip<NB>(acc_u, a, b3);
            }
        }
        __syncthreads();
    }

    if (!live) return;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = wm + i * 16 + lane / 4 + half * 8;
            if (row >= rows) continue;
            const float w = row_weight[row_begin + row];
            __nv_bfloat16* dst = h + (size_t)(tile.w + row) * N + n0 + wn + (lane % 4) * 2;
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                float s[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float g = fminf(acc_g[i][j][2 * half + e], limit);
                    const float u = fminf(fmaxf(acc_u[i][j][2 * half + e], -limit), limit);
                    const float sig = 1.0f / (1.0f + expf(-g));
                    s[e] = g * sig * u;
                }
                *reinterpret_cast<__nv_bfloat162*>(dst + j * 8) =
                    __halves2bfloat162(__float2bfloat16(s[0] * w), __float2bfloat16(s[1] * w));
            }
        }
}

/// out[row_begin + row, n] = h[h_begin + row, :] . w2[n, :], fp32.
template <int TBM>
__device__ __forceinline__ void down_gemm(const __nv_bfloat16* __restrict__ h, const int4* __restrict__ tiles,
                                          const unsigned long long* __restrict__ ptrs, float* __restrict__ out) {
    using Sh = Shape<TBM>;
    constexpr int NB = Sh::NB, K = INTER, N = HIDDEN;
    extern __shared__ __align__(128) uint4 smem[];

    const int4 tile = tiles[blockIdx.y];
    const int row_begin = tile.x, rows = tile.y;
    const int n0 = blockIdx.x * BN;
    const unsigned long long* P = ptrs + (size_t)tile.z * 6;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = (warp / Sh::WARPS_N) * 32, wn = (warp % Sh::WARPS_N) * Sh::WN;
    const bool live = wm < rows;
    float acc[2][NB][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NB; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // Threads 0..127 decode (group t % 2 of row t / 2); 128..255 only move activations.
    const bool decoder = threadIdx.x < 128;
    const int drow = (threadIdx.x % 128) / 2, dgrp = threadIdx.x % 2;
    constexpr int W_OFF = TBM * (BK / 8);
    const size_t dn = (size_t)(n0 + drow);
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(P[4]) + dn * (K / 2);
    const uint8_t* s_row = reinterpret_cast<const uint8_t*>(P[5]) + dn * (K / 32);
    Raw cur{};
    if (decoder) cur = fetch_group(w_row, s_row, dgrp * 32);

    const __nv_bfloat16* rp[Sh::ACT];
#pragma unroll
    for (int e = 0; e < Sh::ACT; ++e) {
        const int row = (threadIdx.x + e * THREADS) / (BK / 8);
        rp[e] = row < rows ? h + (size_t)(tile.w + row) * K : nullptr;
    }
    uint4 a_reg[Sh::ACT];
    fetch_act<TBM>(rp, 0, a_reg);

    for (int k0 = 0; k0 < K; k0 += BK) {
        store_act<TBM>(a_reg, smem);
        if (decoder) store_group(cur, smem + W_OFF, drow, dgrp);
        __syncthreads();
        if (k0 + BK < K) {
            if (decoder) cur = fetch_group(w_row, s_row, k0 + BK + dgrp * 32);
            fetch_act<TBM>(rp, k0 + BK, a_reg);
        }
        if (live) {
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a[2][4], b[NB][2];
                load_a(a, smem, wm, kk);
                load_b<NB>(b, smem + W_OFF, wn, kk);
                mma_strip<NB>(acc, a, b);
            }
        }
        __syncthreads();
    }

    if (!live) return;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = wm + i * 16 + lane / 4 + half * 8;
            if (row >= rows) continue;
            float* dst = out + (size_t)(row_begin + row) * N + n0 + wn + (lane % 4) * 2;
#pragma unroll
            for (int j = 0; j < NB; ++j)
                *reinterpret_cast<float2*>(dst + j * 8) = make_float2(acc[i][j][2 * half], acc[i][j][2 * half + 1]);
        }
}

}  // namespace

// Dynamic shared memory the launcher passes (`native_moe.rs`).
static_assert(Shape<128>::GU_STAGE * 16 == 32768 && Shape<128>::DN_STAGE * 16 == 24576, "native_moe.rs sizes");
static_assert(Shape<32>::GU_STAGE * 16 == 20480 && Shape<32>::DN_STAGE * 16 == 12288, "native_moe.rs sizes");

#define NATIVE_GEMV(R)                                                                                      \
    extern "C" __global__ void __launch_bounds__(32 * GV_WARPS) dsv41_native_gateup_r##R(                   \
        const unsigned long long* ptrs, const __nv_bfloat16* y, const int* groups, const float* row_w,      \
        __nv_bfloat16* h, float limit) {                                                                    \
        gateup_gemv<R>(ptrs, y, groups, row_w, h, limit);                                                   \
    }                                                                                                       \
    extern "C" __global__ void __launch_bounds__(32 * GV_WARPS) dsv41_native_down_r##R(                     \
        const unsigned long long* ptrs, const __nv_bfloat16* h, const int* groups, float* down) {           \
        down_gemv<R>(ptrs, h, groups, down);                                                                \
    }
NATIVE_GEMV(1)
NATIVE_GEMV(2)
NATIVE_GEMV(4)
NATIVE_GEMV(8)

#define NATIVE_GATE_UP_PARAMS                                                                               \
    const __nv_bfloat16* y, const int* src_tok, const int4* tiles, const unsigned long long* ptrs,          \
        const float* row_weight, __nv_bfloat16* h, float limit
#define NATIVE_DOWN_PARAMS const __nv_bfloat16* h, const int4* tiles, const unsigned long long* ptrs, float* out

extern "C" __global__ void __launch_bounds__(THREADS) dsv41_native_gate_up_gemm(NATIVE_GATE_UP_PARAMS) {
    gate_up_gemm<128>(y, src_tok, tiles, ptrs, row_weight, h, limit);
}
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_native_down_gemm(NATIVE_DOWN_PARAMS) {
    down_gemm<128>(h, tiles, ptrs, out);
}
extern "C" __global__ void __launch_bounds__(THREADS, 2) dsv41_native_gate_up_gemm_m32(NATIVE_GATE_UP_PARAMS) {
    gate_up_gemm<32>(y, src_tok, tiles, ptrs, row_weight, h, limit);
}
extern "C" __global__ void __launch_bounds__(THREADS, 2) dsv41_native_down_gemm_m32(NATIVE_DOWN_PARAMS) {
    down_gemm<32>(h, tiles, ptrs, out);
}
