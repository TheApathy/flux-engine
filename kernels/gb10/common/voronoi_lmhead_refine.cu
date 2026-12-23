// SPDX-License-Identifier: AGPL-3.0-only
//
// Book of Proof Breakthroughs #1 & #2 GPU Kernels for NVIDIA GB10 (sm_121a / sm_120a):
//   1. `lmhead_collect_witness_set_fp32`   — Sound directed-rounding quantifier-negation witness
//                                            collector (`z_v + b_v >= z_top - b_top`) with
//                                            vectorized 128-bit loads, warp-aggregated atomics,
//                                            clean `-Inf` grammar skip, and fail-closed
//                                            overflow/anomaly reporting.
//   2. `voronoi_bf16_dequant_rows`         — 0 KB SMEM, zero-tANS, O(1) per-row random-access
//                                            Voronoi Plane-0 + Plane-1 bit-exact BF16 decoder
//                                            matching `atlas-quant::proof_codecs::VoronoiProgressiveBf16Matrix`
//                                            with 0 differing bits across all 65,536 BF16 patterns.
//   3. `voronoi_bf16_decode_rows_gemv_fp32`— Fused selective-row Voronoi decode + exact BF16xBF16->FP32
//                                            dot product over only the `|W(h)| + 1` witness rows.
//
// Launch Geometries:
//   1. `lmhead_collect_witness_set_fp32`:
//        Caller MUST zero-initialize `*out_witness_count = 0` before launch.
//        Grid: `(ceil(V / 1024), 1, 1)` (vectorized 4 tokens/thread, or any grid-stride size),
//        Block: `(256, 1, 1)`, 0 B SMEM.
//        Fail-closed contract:
//          - If `*out_witness_count > max_witnesses` (including bit-31 `0x80000000u` set on any
//            `NaN`, `+Inf`, invalid/negative bound, invalid `top_token`, or FP64 overflow), the
//            caller MUST treat certification as overflowed/uncertifiable and fall back to exact path.
//   2. `voronoi_bf16_dequant_rows` & `voronoi_bf16_decode_rows_gemv_fp32`:
//        Requires `N >= 1`, `K >= 16`, `K % 16 == 0`, `blockDim.x % 32 == 0` (1 warp per selected row).
//        Recommended for small witness sets (`num_rows <= 64`):
//          Grid: `(num_rows, 1, 1)`, Block: `(32, 1, 1)`, 0 B SMEM (1 SM per witness row).
//        Recommended for bulk row decode (`num_rows > 64`):
//          Grid: `(ceil(num_rows / 4), 1, 1)`, Block: `(128, 1, 1)`, 0 B SMEM (4 warps/CTA).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace voronoi_lmhead_detail {

static constexpr uint32_t WITNESS_FAIL_CLOSED_BIT = 0x80000000u;
static constexpr uint32_t VORONOI_ZERO_UNARY_ESC = 8u;
static constexpr uint16_t BF16_MAX_FINITE_MAG = 0x7F7Fu;
static constexpr uint32_t FP32_QNAN_BITS = 0x7FC00000u;
static constexpr uint32_t FP32_POS_INF_BITS = 0x7F800000u;
static constexpr uint32_t MAX_CAUCHY_SEGMENTS = 16u;

// Exact UE4M3 (`F8_E4M3FN`, sign bit masked, `0x7F` NaN -> `0.0f`) to `f32`,
// bit-identical to `atlas-quant::dfloat4::ue4m3_to_f32` for all 256 byte values.
__device__ __forceinline__ float ue4m3_to_f32(uint8_t byte) {
    const uint32_t mag = static_cast<uint32_t>(byte & 0x7Fu);
    if (mag == 0u || mag == 0x7Fu) {
        return 0.0f;
    }
    const uint32_t exp = mag >> 3;
    const uint32_t mant = mag & 7u;
    if (exp == 0u) {
        return static_cast<float>(mant) * 0.001953125f;  // 0.015625f / 8.0f (exact 2^-9)
    }
    const uint32_t f32_bits = ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

// Exact IEEE-754 RNE `f32 -> bf16` bit conversion matching
// `atlas-quant::progressive_bf16::f32_to_bf16_rne`.
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float val) {
    const uint32_t bits = __float_as_uint(val);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

// Exact non-negative `f64 -> bf16` magnitude matching
// `atlas-quant::proof_codecs::f64_nonneg_to_bf16_mag`.
__device__ __forceinline__ uint16_t f64_nonneg_to_bf16_mag(double val) {
    const double max_finite = static_cast<double>(__uint_as_float(0x7F7F0000u));
    if (!isfinite(val) || val >= max_finite) {
        return BF16_MAX_FINITE_MAG;
    }
    if (val <= 0.0) {
        return 0u;
    }
    const uint16_t u = f32_to_bf16_rne(__double2float_rn(val));
    return (u < BF16_MAX_FINITE_MAG) ? u : BF16_MAX_FINITE_MAG;
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// Warp-parallel Voronoi group metadata precomputation (0 KB SMEM):
// All 32 lanes cooperate to compute 4 NVFP4 groups (`lane_g = lane >> 3`, `b_idx = lane & 7`):
//   - For `b_idx in 1..7` (non-zero `mag_nib`):
//       `meta_lo = lo_u | (width << 16)`
//       `meta_hi = k    | (threshold << 16)`   (for `alphabet = width + 1 >= 2`)
//   - For `b_idx == 0` (zero `mag_nib`):
//       `meta_lo = zero_max_exp | (zero_max_mant << 8)`
//       `meta_hi = z_k          | (z_threshold << 16)` (for `z_alpha = zero_max_mant + 1`)
// Uses explicit IEEE-754 RN intrinsics (`__dmul_rn`, `__dadd_rn`) so interval bounds are
// bit-identical to Rust `voronoi_mag_bounds` / `voronoi_zero_max_bf16` regardless of FMAD mode.
__device__ __forceinline__ void compute_voronoi_meta_warp(
    uint8_t sb,
    double s2_f64,
    uint32_t b_idx,
    bool valid_group,
    uint32_t& out_meta_lo,
    uint32_t& out_meta_hi
) {
    uint32_t my_b = 0u;
    uint32_t zero_max = 0u;

    if (valid_group) {
        const double sb_f64 = static_cast<double>(ue4m3_to_f32(sb));
        const double eff = __dmul_rn(sb_f64, s2_f64);

        double val;
        if (b_idx < 7u) {
            const double mult =
                (b_idx < 4u)
                    ? ((b_idx < 2u) ? ((b_idx == 0u) ? 0.25 : 0.75) : ((b_idx == 2u) ? 1.25 : 1.75))
                    : ((b_idx < 6u) ? ((b_idx == 4u) ? 2.50 : 3.50) : 5.00);
            val = __dmul_rn(mult, eff);
        } else {
            if (sb < 0x7Eu) {
                const double next_sb =
                    static_cast<double>(ue4m3_to_f32(static_cast<uint8_t>(sb + 1u)));
                const double mid = __dmul_rn(0.5, __dadd_rn(sb_f64, next_sb));
                val = __dmul_rn(__dmul_rn(6.0, mid), s2_f64);
            } else {
                val = __dmul_rn(6.0, eff);
            }
        }

        my_b = static_cast<uint32_t>(f64_nonneg_to_bf16_mag(val));
        if (b_idx == 0u && eff > 0.0 && isfinite(eff)) {
            zero_max = (my_b < static_cast<uint32_t>(BF16_MAX_FINITE_MAG))
                ? (my_b + 1u)
                : static_cast<uint32_t>(BF16_MAX_FINITE_MAG);
        }
    }

    // Fetch neighbor `b[b_idx - 1]` within each 8-lane group via single warp shuffle.
    const uint32_t prev_b = __shfl_up_sync(0xffffffffu, my_b, 1);

    if (!valid_group) {
        out_meta_lo = 0u;
        out_meta_hi = 0u;
        return;
    }

    if (b_idx > 0u) {
        const uint32_t lo_u = (prev_b > 0u) ? (prev_b - 1u) : 0u;
        uint32_t hi_u = (my_b < static_cast<uint32_t>(BF16_MAX_FINITE_MAG))
            ? (my_b + 1u)
            : static_cast<uint32_t>(BF16_MAX_FINITE_MAG);
        if (hi_u < lo_u) {
            hi_u = lo_u;
        }
        const uint32_t width = (hi_u - lo_u) + 1u;
        const uint32_t alphabet = width + 1u;  // Always >= 2
        const uint32_t k = 31u - static_cast<uint32_t>(__clz(alphabet));
        const uint32_t threshold = (1u << (k + 1u)) - alphabet;
        out_meta_lo = lo_u | (width << 16);
        out_meta_hi = k | (threshold << 16);
    } else {
        const uint32_t zero_max_exp = (zero_max >> 7) & 0xFFu;
        const uint32_t zero_max_mant = zero_max & 0x7Fu;
        const uint32_t z_alpha = zero_max_mant + 1u;
        uint32_t z_k = 0u;
        uint32_t z_th = 0u;
        if (z_alpha > 1u) {
            z_k = 31u - static_cast<uint32_t>(__clz(z_alpha));
            z_th = (1u << (z_k + 1u)) - z_alpha;
        }
        out_meta_lo = zero_max_exp | (zero_max_mant << 8);
        out_meta_hi = z_k | (z_th << 16);
    }
}

// Pure-register 32-bit funnel-shift MSB-first bit reader matching
// `atlas-quant::proof_codecs::BitReader` bit-for-bit.
// Keeps valid bits MSB-aligned across `(acc_hi, acc_lo)` with all lower bits zeroed.
// Uses signed `int32_t bits` and 32-bit `uint32_t corrupt` so hot-path bit consumption
// is completely branchless and avoids byte-packing `PRMT` stalls.
struct VoronoiBitReader {
    const uint8_t* ptr;
    const uint8_t* ptr_end_aligned;
    const uint8_t* ptr_end;
    uint32_t acc_hi;
    uint32_t acc_lo;
    int32_t bits;
    uint32_t corrupt;

    __device__ __forceinline__ void push_byte(uint8_t b) {
        uint64_t full = (static_cast<uint64_t>(acc_hi) << 32) | static_cast<uint64_t>(acc_lo);
        full |= (static_cast<uint64_t>(b) << static_cast<uint32_t>(56 - bits));
        acc_hi = static_cast<uint32_t>(full >> 32);
        acc_lo = static_cast<uint32_t>(full);
        bits += 8;
    }

    __device__ __forceinline__ VoronoiBitReader(const uint8_t* start, const uint8_t* end)
        : ptr(start), ptr_end_aligned(start), ptr_end(end),
          acc_hi(0u), acc_lo(0u), bits(0), corrupt(0u) {
        while (ptr < ptr_end &&
               ((reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(3u)) != 0u)) {
            push_byte(*ptr++);
        }
        const size_t rem = static_cast<size_t>(ptr_end - ptr);
        ptr_end_aligned = ptr + (rem & ~static_cast<size_t>(3u));
        if (bits < 32 && ptr < ptr_end_aligned) {
            const uint32_t w_le = *reinterpret_cast<const uint32_t*>(ptr);
            const uint32_t w_be = __byte_perm(w_le, 0u, 0x0123u);
            const uint32_t b_u = static_cast<uint32_t>(bits);
            acc_hi |= (w_be >> b_u);
            acc_lo = __funnelshift_r(0u, w_be, b_u);
            ptr += 4;
            bits += 32;
        }
    }

    // Call ONCE per weight: guarantees `bits >= 32` whenever >= 4 aligned bytes remain,
    // or drains remaining 0..3 tail bytes near row end.
    __device__ __forceinline__ void ensure_32() {
        if (bits < 32 && bits >= 0) {
            if (ptr < ptr_end_aligned) {
                const uint32_t w_le = *reinterpret_cast<const uint32_t*>(ptr);
                const uint32_t w_be = __byte_perm(w_le, 0u, 0x0123u);
                const uint32_t b_u = static_cast<uint32_t>(bits);
                acc_hi |= (w_be >> b_u);
                acc_lo = __funnelshift_r(0u, w_be, b_u);
                ptr += 4;
                bits += 32;
            } else {
                while (bits <= 56 && ptr < ptr_end) {
                    push_byte(*ptr++);
                }
            }
        }
    }

    // Consume `1 <= n <= 31` bits via hardware 32-bit funnel shift (branchless).
    __device__ __forceinline__ void consume_bits(uint32_t n) {
        acc_hi = __funnelshift_l(acc_lo, acc_hi, n);
        acc_lo <<= n;
        bits -= static_cast<int32_t>(n);
        corrupt |= (static_cast<uint32_t>(bits) >> 31);
    }

    // Branchless fixed-width read (`1 <= n <= 16`) assuming `ensure_32()` was called.
    __device__ __forceinline__ uint32_t read_bits_fast(uint32_t n) {
        const uint32_t out = acc_hi >> (32u - n);
        consume_bits(n);
        return out;
    }

    // Branchless truncated binary decode using precomputed `(k, threshold)` for `alphabet >= 2`.
    __device__ __forceinline__ uint32_t read_tb_precomp(
        uint32_t alphabet,
        uint32_t k,
        uint32_t threshold
    ) {
        const uint32_t peek_kp1 = acc_hi >> (31u - k);
        const uint32_t x = peek_kp1 >> 1;
        const bool is_short = (x < threshold);
        const uint32_t consume = is_short ? k : (k + 1u);
        const uint32_t val = is_short ? x : (peek_kp1 - threshold);
        consume_bits(consume);
        corrupt |= static_cast<uint32_t>(val >= alphabet);
        return val;
    }

    // Single-instruction CLZ unary decode (`0^delta 1` for `delta < 8`, or `0^8` escape).
    __device__ __forceinline__ uint32_t read_zero_unary_fast() {
        const uint32_t lz = static_cast<uint32_t>(__clz(acc_hi));
        const bool found =
            (lz < VORONOI_ZERO_UNARY_ESC) && (static_cast<int32_t>(lz) < bits);
        const uint32_t delta = found ? lz : VORONOI_ZERO_UNARY_ESC;
        const uint32_t consume = found ? (lz + 1u) : VORONOI_ZERO_UNARY_ESC;
        consume_bits(consume);
        return delta;
    }
};

// Decode one BF16 weight using warp-precomputed group metadata `(m_lo0..7, m_hi0..7)`.
// Pure 32-bit register select + branchless funnel-shift bit-reader: 0 SMEM, 0 stack, 0 spills.
__device__ __forceinline__ uint16_t decode_voronoi_weight_meta(
    VoronoiBitReader& reader,
    uint32_t nib,
    uint32_t ml0, uint32_t mh0,
    uint32_t ml1, uint32_t mh1,
    uint32_t ml2, uint32_t mh2,
    uint32_t ml3, uint32_t mh3,
    uint32_t ml4, uint32_t mh4,
    uint32_t ml5, uint32_t mh5,
    uint32_t ml6, uint32_t mh6,
    uint32_t ml7, uint32_t mh7
) {
    reader.ensure_32();
    const uint32_t mag_nib = nib & 7u;
    if (mag_nib > 0u) {
        const uint32_t expected_sign = (nib >> 3) & 1u;
        const uint32_t m_lo =
            (mag_nib < 4u)
                ? ((mag_nib < 2u) ? ml1 : ((mag_nib == 2u) ? ml2 : ml3))
                : ((mag_nib < 6u) ? ((mag_nib == 4u) ? ml4 : ml5)
                                  : ((mag_nib == 6u) ? ml6 : ml7));
        const uint32_t m_hi =
            (mag_nib < 4u)
                ? ((mag_nib < 2u) ? mh1 : ((mag_nib == 2u) ? mh2 : mh3))
                : ((mag_nib < 6u) ? ((mag_nib == 4u) ? mh4 : mh5)
                                  : ((mag_nib == 6u) ? mh6 : mh7));
        const uint32_t lo_u = m_lo & 0xFFFFu;
        const uint32_t width = m_lo >> 16;
        const uint32_t k = m_hi & 0xFFFFu;
        const uint32_t threshold = m_hi >> 16;

        const uint32_t r = reader.read_tb_precomp(width + 1u, k, threshold);
        if (r == width) {
            return static_cast<uint16_t>(reader.read_bits_fast(16u));
        }
        return static_cast<uint16_t>((expected_sign << 15) | (lo_u + r));
    }

    const uint32_t delta = reader.read_zero_unary_fast();
    if (delta == VORONOI_ZERO_UNARY_ESC) {
        return static_cast<uint16_t>(reader.read_bits_fast(16u));
    }
    const uint32_t sign = reader.read_bits_fast(1u);
    const uint32_t zero_max_exp = ml0 & 0xFFu;
    if (delta > zero_max_exp) {
        reader.corrupt = 1u;
        return 0x7FC0u;
    }
    const uint32_t exp = zero_max_exp - delta;
    uint32_t mant;
    if (delta == 0u) {
        const uint32_t zero_max_mant = (ml0 >> 8) & 0xFFu;
        if (zero_max_mant == 0u) {
            mant = 0u;
        } else {
            mant = reader.read_tb_precomp(zero_max_mant + 1u, mh0 & 0xFFFFu, mh0 >> 16);
        }
    } else {
        mant = reader.read_bits_fast(7u);
    }
    return static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
}

// Load 8 contiguous packed nibble bytes (16 weights for one NVFP4 group) safely regardless of alignment.
__device__ __forceinline__ uint64_t load_group_nibbles_u64(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & static_cast<uintptr_t>(7u)) == 0u) {
        return *reinterpret_cast<const uint64_t*>(p);
    }
    uint64_t v = 0ull;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8u));
    }
    return v;
}

__device__ __forceinline__ void prefetch_row_l1_warp(
    const uint8_t* p1_start,
    uint64_t p1_bytes,
    const uint8_t* row_packed,
    uint64_t packed_bytes,
    uint32_t lane
) {
    const uint64_t off = static_cast<uint64_t>(lane) * 128ull;
    if (off < p1_bytes) {
        const uint8_t* addr = p1_start + off;
        asm volatile("prefetch.global.L1 [%0];" :: "l"(addr));
    }
    if (off < packed_bytes) {
        const uint8_t* addr = row_packed + off;
        asm volatile("prefetch.global.L1 [%0];" :: "l"(addr));
    }
}

// Evaluate one token `v64` under sound two-stage directed rounding (FP32-RU pre-filter -> FP64-RU exact).
template <bool USE_DRIFT>
__device__ __forceinline__ void eval_witness_token(
    uint64_t v64,
    uint64_t top64,
    float z_v,
    float err_raw,
    float norm_raw,
    float h_norm_f,
    float h_drift_f,
    float extra_ulp_f,
    float l_top_f32_lo,
    double h_norm_d,
    double h_drift_d,
    double extra_ulp_d,
    double l_top_d,
    bool& out_witness,
    bool& out_anomaly
) {
    out_witness = false;
    out_anomaly = false;
    if (v64 == top64) {
        return;
    }
    if (z_v == -INFINITY) {
        return;
    }
    if (!isfinite(z_v)) {
        out_witness = true;
        out_anomaly = true;
        return;
    }
    if (!isfinite(err_raw) || err_raw < 0.0f ||
        (USE_DRIFT && (!isfinite(norm_raw) || norm_raw < 0.0f))) {
        out_witness = true;
        out_anomaly = true;
        return;
    }

    const float err_f = (err_raw == 0.0f) ? 0.0f : err_raw;
    const float norm_f = USE_DRIFT ? ((norm_raw == 0.0f) ? 0.0f : norm_raw) : 0.0f;

    // Stage 1: Exact outward-rounded FP32 pre-filter (full-rate on GB10).
    // Guaranteed `uv32 >= uv64 >= z_v + b_v_real` and `l_top_f32_lo <= l_top_d <= z_top - b_top_real`.
    const float wt32 = __fmul_ru(err_f, h_norm_f);
    const float bv32 = USE_DRIFT
        ? __fadd_ru(__fadd_ru(wt32, __fmul_ru(norm_f, h_drift_f)), extra_ulp_f)
        : __fadd_ru(wt32, extra_ulp_f);
    const float uv32 = __fadd_ru(z_v, bv32);

    if (!(uv32 < l_top_f32_lo)) {
        // Stage 2: Exact outward-rounded FP64 verification for surviving boundary/witness candidates.
        const double wt64 = __dmul_ru(static_cast<double>(err_f), h_norm_d);
        const double bv64 = USE_DRIFT
            ? __dadd_ru(__dadd_ru(wt64, __dmul_ru(static_cast<double>(norm_f), h_drift_d)), extra_ulp_d)
            : __dadd_ru(wt64, extra_ulp_d);
        const double uv64 = __dadd_ru(static_cast<double>(z_v), bv64);

        if (!isfinite(bv64) || !isfinite(uv64)) {
            out_witness = true;
            out_anomaly = true;
        } else if (!(uv64 < l_top_d)) {
            out_witness = true;
        }
    }
}

__device__ __forceinline__ void emit_warp_witness_slot(
    unsigned int warp_mask,
    uint32_t lane,
    bool is_witness,
    uint64_t v64,
    uint32_t max_witnesses,
    uint32_t* __restrict__ out_witness_ids,
    uint32_t* __restrict__ out_witness_count
) {
    const uint32_t w_mask = __ballot_sync(warp_mask, is_witness);
    if (w_mask != 0u) {
        const uint32_t warp_cnt = static_cast<uint32_t>(__popc(w_mask));
        const uint32_t first_lane = static_cast<uint32_t>(__ffs(static_cast<int>(w_mask)) - 1);
        uint32_t base_slot = 0u;
        if (lane == first_lane) {
            base_slot = atomicAdd(out_witness_count, warp_cnt);
        }
        base_slot = __shfl_sync(warp_mask, base_slot, static_cast<int>(first_lane));

        if (is_witness) {
            const uint32_t lane_prefix_mask = (1u << lane) - 1u;
            const uint32_t rank = static_cast<uint32_t>(__popc(w_mask & lane_prefix_mask));
            const uint64_t dst = static_cast<uint64_t>(base_slot) + static_cast<uint64_t>(rank);
            if (dst < static_cast<uint64_t>(max_witnesses) && out_witness_ids != nullptr) {
                out_witness_ids[dst] = static_cast<uint32_t>(v64);
            }
        }
    }
}

template <bool USE_DRIFT>
__device__ __forceinline__ void scan_witness_vec4_loop(
    const float4* __restrict__ logits_v4,
    const uint2* __restrict__ err_v4,
    const uint2* __restrict__ norm_v4,
    uint64_t V_vec4,
    uint64_t top64,
    uint64_t bdim64,
    uint64_t gstride64,
    unsigned int warp_mask,
    uint32_t lane,
    float h_norm_f,
    float h_drift_f,
    float extra_ulp_f,
    float l_top_f32_lo,
    double h_norm_d,
    double h_drift_d,
    double extra_ulp_d,
    double l_top_d,
    uint32_t max_witnesses,
    uint32_t* __restrict__ out_witness_ids,
    uint32_t* __restrict__ out_witness_count
) {
    for (uint64_t base_v = static_cast<uint64_t>(blockIdx.x) * bdim64;
         base_v < V_vec4;
         base_v += gstride64) {
        const uint64_t vi = base_v + static_cast<uint64_t>(threadIdx.x);
        const uint64_t v0 = vi << 2;

        bool w0 = false, w1 = false, w2 = false, w3 = false;
        bool a_any = false;

        if (vi < V_vec4) {
            const float4 z4 = __ldcs(logits_v4 + vi);
            const uint2 e_u2 = __ldcs(err_v4 + vi);
            const float2 ef01 = __half22float2(*reinterpret_cast<const __half2*>(&e_u2.x));
            const float2 ef23 = __half22float2(*reinterpret_cast<const __half2*>(&e_u2.y));

            float2 nf01 = make_float2(0.0f, 0.0f);
            float2 nf23 = make_float2(0.0f, 0.0f);
            if (USE_DRIFT) {
                const uint2 n_u2 = __ldcs(norm_v4 + vi);
                nf01 = __half22float2(*reinterpret_cast<const __half2*>(&n_u2.x));
                nf23 = __half22float2(*reinterpret_cast<const __half2*>(&n_u2.y));
            }

            bool a0 = false, a1 = false, a2 = false, a3 = false;
            eval_witness_token<USE_DRIFT>(
                v0 + 0ull, top64, z4.x, ef01.x, nf01.x,
                h_norm_f, h_drift_f, extra_ulp_f, l_top_f32_lo,
                h_norm_d, h_drift_d, extra_ulp_d, l_top_d, w0, a0
            );
            eval_witness_token<USE_DRIFT>(
                v0 + 1ull, top64, z4.y, ef01.y, nf01.y,
                h_norm_f, h_drift_f, extra_ulp_f, l_top_f32_lo,
                h_norm_d, h_drift_d, extra_ulp_d, l_top_d, w1, a1
            );
            eval_witness_token<USE_DRIFT>(
                v0 + 2ull, top64, z4.z, ef23.x, nf23.x,
                h_norm_f, h_drift_f, extra_ulp_f, l_top_f32_lo,
                h_norm_d, h_drift_d, extra_ulp_d, l_top_d, w2, a2
            );
            eval_witness_token<USE_DRIFT>(
                v0 + 3ull, top64, z4.w, ef23.y, nf23.y,
                h_norm_f, h_drift_f, extra_ulp_f, l_top_f32_lo,
                h_norm_d, h_drift_d, extra_ulp_d, l_top_d, w3, a3
            );
            a_any = a0 || a1 || a2 || a3;
        }

        const bool any_w_lane = w0 || w1 || w2 || w3;
        if (__any_sync(warp_mask, any_w_lane)) {
            emit_warp_witness_slot(
                warp_mask, lane, w0, v0 + 0ull, max_witnesses, out_witness_ids, out_witness_count
            );
            emit_warp_witness_slot(
                warp_mask, lane, w1, v0 + 1ull, max_witnesses, out_witness_ids, out_witness_count
            );
            emit_warp_witness_slot(
                warp_mask, lane, w2, v0 + 2ull, max_witnesses, out_witness_ids, out_witness_count
            );
            emit_warp_witness_slot(
                warp_mask, lane, w3, v0 + 3ull, max_witnesses, out_witness_ids, out_witness_count
            );
        }

        const uint32_t a_mask = __ballot_sync(warp_mask, a_any);
        if (a_mask != 0u) {
            const uint32_t first_anom = static_cast<uint32_t>(__ffs(static_cast<int>(a_mask)) - 1);
            if (lane == first_anom) {
                atomicOr(out_witness_count, WITNESS_FAIL_CLOSED_BIT);
            }
        }
    }
}

}  // namespace voronoi_lmhead_detail

// ============================================================================
// Kernel 1: Sound Outward-Rounded Quantifier-Negation Witness Collector
// ============================================================================
extern "C" __global__ void lmhead_collect_witness_set_fp32(
    const float* __restrict__ approx_logits,       // [V] Plane-0 logits
    const __half* __restrict__ row_err_l2_upper,   // [V] outward-rounded ||e_v||_2
    const __half* __restrict__ row_norm_l2_upper,  // [V] outward-rounded ||w_v^BF16||_2 (optional, nullptr if delta_h==0)
    uint32_t V,
    uint32_t top_token,
    float hidden_norm_l2_upper,
    float hidden_drift_l2_upper,
    float extra_logit_ulp_upper,
    uint32_t max_witnesses,
    uint32_t* __restrict__ out_witness_ids,        // [max_witnesses]
    uint32_t* __restrict__ out_witness_count       // [1] total rivals needing refinement (may exceed max_witnesses -> caller detects overflow fail-closed!)
) {
    if (out_witness_count == nullptr) {
        return;
    }

    const unsigned int warp_mask = __activemask();
    const uint32_t lane = threadIdx.x & 31u;

    // Validate global preconditions (fail-closed by setting bit-31 overflow sentinel).
    const bool scalar_valid =
        (V > 0u) &&
        (top_token < V) &&
        (approx_logits != nullptr) &&
        (row_err_l2_upper != nullptr) &&
        isfinite(hidden_norm_l2_upper) && (hidden_norm_l2_upper >= 0.0f) &&
        isfinite(hidden_drift_l2_upper) && (hidden_drift_l2_upper >= 0.0f) &&
        isfinite(extra_logit_ulp_upper) && (extra_logit_ulp_upper >= 0.0f);

    const float h_norm_f = (hidden_norm_l2_upper == 0.0f) ? 0.0f : hidden_norm_l2_upper;
    const float h_drift_f = (hidden_drift_l2_upper == 0.0f) ? 0.0f : hidden_drift_l2_upper;
    const float extra_ulp_f = (extra_logit_ulp_upper == 0.0f) ? 0.0f : extra_logit_ulp_upper;
    const bool use_drift = (h_drift_f > 0.0f);

    if (!scalar_valid || (use_drift && row_norm_l2_upper == nullptr)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            atomicOr(out_witness_count, voronoi_lmhead_detail::WITNESS_FAIL_CLOSED_BIT);
        }
        return;
    }

    const double h_norm_d = static_cast<double>(h_norm_f);
    const double h_drift_d = static_cast<double>(h_drift_f);
    const double extra_ulp_d = static_cast<double>(extra_ulp_f);

    // Compute `l_top_d` ONCE in the lowest active lane of the warp and broadcast via shuffle.
    const int leader_lane = __ffs(static_cast<int>(warp_mask)) - 1;
    uint32_t l_top_lo_bits = 0u;
    uint32_t l_top_hi_bits = 0u;
    float l_top_f32_lo = 0.0f;
    int top_bounds_ok_i = 0;

    if (static_cast<int>(lane) == leader_lane) {
        const float top_logit_f = __ldg(approx_logits + static_cast<uint64_t>(top_token));
        const float top_err_f =
            __half2float(__ldg(row_err_l2_upper + static_cast<uint64_t>(top_token)));
        const float top_norm_f = use_drift
            ? __half2float(__ldg(row_norm_l2_upper + static_cast<uint64_t>(top_token)))
            : 0.0f;

        const bool top_valid =
            isfinite(top_logit_f) &&
            isfinite(top_err_f) && (top_err_f >= 0.0f) &&
            (!use_drift || (isfinite(top_norm_f) && top_norm_f >= 0.0f));

        if (top_valid) {
            const double top_err_d = (top_err_f == 0.0f) ? 0.0 : static_cast<double>(top_err_f);
            const double top_w = __dmul_ru(top_err_d, h_norm_d);
            double top_d = 0.0;
            if (use_drift) {
                const double top_norm_d =
                    (top_norm_f == 0.0f) ? 0.0 : static_cast<double>(top_norm_f);
                top_d = __dmul_ru(top_norm_d, h_drift_d);
            }
            const double b_top_d = __dadd_ru(__dadd_ru(top_w, top_d), extra_ulp_d);
            const double l_top_d_local = __dsub_rd(static_cast<double>(top_logit_f), b_top_d);
            if (isfinite(b_top_d) && (b_top_d >= 0.0) && isfinite(l_top_d_local)) {
                const unsigned long long d_bits =
                    static_cast<unsigned long long>(__double_as_longlong(l_top_d_local));
                l_top_lo_bits = static_cast<uint32_t>(d_bits & 0xFFFFFFFFull);
                l_top_hi_bits = static_cast<uint32_t>(d_bits >> 32);
                l_top_f32_lo = __double2float_rd(l_top_d_local);
                top_bounds_ok_i = 1;
            }
        }
    }

    top_bounds_ok_i = __shfl_sync(warp_mask, top_bounds_ok_i, leader_lane);
    if (top_bounds_ok_i == 0) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            atomicOr(out_witness_count, voronoi_lmhead_detail::WITNESS_FAIL_CLOSED_BIT);
        }
        return;
    }

    l_top_lo_bits = __shfl_sync(warp_mask, l_top_lo_bits, leader_lane);
    l_top_hi_bits = __shfl_sync(warp_mask, l_top_hi_bits, leader_lane);
    l_top_f32_lo = __shfl_sync(warp_mask, l_top_f32_lo, leader_lane);
    const double l_top_d = __longlong_as_double(
        static_cast<long long>(
            (static_cast<unsigned long long>(l_top_hi_bits) << 32) |
            static_cast<unsigned long long>(l_top_lo_bits)
        )
    );

    const uint64_t V64 = static_cast<uint64_t>(V);
    const uint64_t top64 = static_cast<uint64_t>(top_token);
    const uint64_t bdim64 = static_cast<uint64_t>(blockDim.x);
    const uint64_t gstride64 = static_cast<uint64_t>(gridDim.x) * bdim64;

    // Fast vectorized path: 4 tokens/thread via 128-bit `float4` + 64-bit `uint2` (`4 x __half`).
    const bool vec4_aligned =
        ((reinterpret_cast<uintptr_t>(approx_logits) & static_cast<uintptr_t>(15u)) == 0u) &&
        ((reinterpret_cast<uintptr_t>(row_err_l2_upper) & static_cast<uintptr_t>(7u)) == 0u) &&
        (!use_drift ||
         ((reinterpret_cast<uintptr_t>(row_norm_l2_upper) & static_cast<uintptr_t>(7u)) == 0u));

    const uint64_t V_vec4 = vec4_aligned ? (V64 >> 2) : 0ull;
    const float4* __restrict__ logits_v4 = reinterpret_cast<const float4*>(approx_logits);
    const uint2* __restrict__ err_v4 = reinterpret_cast<const uint2*>(row_err_l2_upper);
    const uint2* __restrict__ norm_v4 = reinterpret_cast<const uint2*>(row_norm_l2_upper);

    if (!use_drift) {
        voronoi_lmhead_detail::scan_witness_vec4_loop<false>(
            logits_v4, err_v4, norm_v4, V_vec4, top64, bdim64, gstride64,
            warp_mask, lane, h_norm_f, h_drift_f, extra_ulp_f, l_top_f32_lo,
            h_norm_d, h_drift_d, extra_ulp_d, l_top_d,
            max_witnesses, out_witness_ids, out_witness_count
        );
    } else {
        voronoi_lmhead_detail::scan_witness_vec4_loop<true>(
            logits_v4, err_v4, norm_v4, V_vec4, top64, bdim64, gstride64,
            warp_mask, lane, h_norm_f, h_drift_f, extra_ulp_f, l_top_f32_lo,
            h_norm_d, h_drift_d, extra_ulp_d, l_top_d,
            max_witnesses, out_witness_ids, out_witness_count
        );
    }

    // Scalar tail for `V % 4 != 0` or unaligned pointers.
    const uint64_t tail_start = V_vec4 << 2;
    for (uint64_t base = tail_start + static_cast<uint64_t>(blockIdx.x) * bdim64;
         base < V64;
         base += gstride64) {
        const uint64_t v64 = base + static_cast<uint64_t>(threadIdx.x);
        bool is_witness = false;
        bool is_anomaly = false;

        if (v64 < V64) {
            const float z_v = __ldcs(approx_logits + v64);
            const float err_raw =
                (z_v == -INFINITY || !isfinite(z_v))
                    ? 0.0f
                    : __half2float(__ldcs(row_err_l2_upper + v64));
            const float norm_raw =
                (use_drift && z_v != -INFINITY && isfinite(z_v))
                    ? __half2float(__ldcs(row_norm_l2_upper + v64))
                    : 0.0f;
            if (!use_drift) {
                voronoi_lmhead_detail::eval_witness_token<false>(
                    v64, top64, z_v, err_raw, 0.0f,
                    h_norm_f, h_drift_f, extra_ulp_f, l_top_f32_lo,
                    h_norm_d, h_drift_d, extra_ulp_d, l_top_d, is_witness, is_anomaly
                );
            } else {
                voronoi_lmhead_detail::eval_witness_token<true>(
                    v64, top64, z_v, err_raw, norm_raw,
                    h_norm_f, h_drift_f, extra_ulp_f, l_top_f32_lo,
                    h_norm_d, h_drift_d, extra_ulp_d, l_top_d, is_witness, is_anomaly
                );
            }
        }

        voronoi_lmhead_detail::emit_warp_witness_slot(
            warp_mask, lane, is_witness, v64, max_witnesses, out_witness_ids, out_witness_count
        );

        const uint32_t a_mask = __ballot_sync(warp_mask, is_anomaly);
        if (a_mask != 0u) {
            const uint32_t first_anom = static_cast<uint32_t>(__ffs(static_cast<int>(a_mask)) - 1);
            if (lane == first_anom) {
                atomicOr(out_witness_count, voronoi_lmhead_detail::WITNESS_FAIL_CLOSED_BIT);
            }
        }
    }
}

// ============================================================================
// Kernel 2: 0-KB-SMEM Bit-Exact Selective-Row Voronoi Progressive BF16 Decoder
// ============================================================================
extern "C" __global__ void voronoi_bf16_dequant_rows(
    const uint8_t* __restrict__ plane0_nibbles,    // [N, K / 2] packed E2M1 nibbles
    const uint8_t* __restrict__ plane0_scales,     // [N, K / 16] UE4M3 block scales
    float plane0_scale2,                           // global tensor scale2
    const uint8_t* __restrict__ plane1_bytes,      // concatenated per-row Voronoi Plane-1 bitstreams
    const uint32_t* __restrict__ row_byte_offsets, // [N + 1] byte offsets into plane1_bytes
    const uint32_t* __restrict__ row_ids,          // [num_rows] arbitrary row indices (nullptr => 0..num_rows)
    uint16_t* __restrict__ out_bf16,               // [num_rows, K] exact BF16 bit patterns
    uint32_t num_rows,
    uint32_t N,
    uint32_t K
) {
    if (num_rows == 0u || N == 0u || K == 0u || (K & 15u) != 0u ||
        plane0_nibbles == nullptr || plane0_scales == nullptr ||
        plane1_bytes == nullptr || row_byte_offsets == nullptr ||
        out_bf16 == nullptr || !isfinite(plane0_scale2)) {
        return;
    }

    const uint32_t warps_per_cta = blockDim.x >> 5;
    if (warps_per_cta == 0u) {
        return;
    }
    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t idx = blockIdx.x * warps_per_cta + warp_in_cta;
    if (idx >= num_rows) {
        return;
    }

    const uint32_t row = (row_ids != nullptr) ? row_ids[idx] : idx;
    if (row >= N) {
        return;
    }

    const uint64_t row64 = static_cast<uint64_t>(row);
    const uint64_t byte_start = static_cast<uint64_t>(row_byte_offsets[row64]);
    const uint64_t byte_end = static_cast<uint64_t>(row_byte_offsets[row64 + 1u]);
    if (byte_start > byte_end) {
        return;
    }

    const uint64_t K64 = static_cast<uint64_t>(K);
    const uint32_t groups_per_row = K >> 4;
    const uint8_t* row_packed = plane0_nibbles + row64 * (K64 >> 1);
    const uint8_t* row_scales = plane0_scales + row64 * static_cast<uint64_t>(groups_per_row);
    uint16_t* dst_row = out_bf16 + static_cast<uint64_t>(idx) * K64;

    const double s2_f64 = static_cast<double>(plane0_scale2);
    const uint32_t lane_g = lane >> 3;
    const uint32_t lane_b = lane & 7u;

    // Warp-parallel L1 prefetch of this row's Plane-1 bitstream + Plane-0 nibbles (hides cold DRAM misses).
    voronoi_lmhead_detail::prefetch_row_l1_warp(
        plane1_bytes + byte_start, byte_end - byte_start,
        row_packed, K64 >> 1, lane
    );

    voronoi_lmhead_detail::VoronoiBitReader reader(
        plane1_bytes + byte_start,
        plane1_bytes + byte_end
    );

    const bool dst_aligned4 =
        ((reinterpret_cast<uintptr_t>(dst_row) & static_cast<uintptr_t>(3u)) == 0u);

    for (uint32_t g_base = 0u; g_base < groups_per_row; g_base += 4u) {
        const uint32_t g_count = ((groups_per_row - g_base) < 4u)
            ? (groups_per_row - g_base)
            : 4u;

        // Parallel warp-wide precomputation of `(lo_u, width, k, threshold)` for 4 groups (64 weights).
        const uint32_t g_this = g_base + lane_g;
        const bool valid_g = (g_this < groups_per_row);
        const uint8_t sb_this = valid_g ? row_scales[g_this] : 0u;
        uint32_t my_ml = 0u;
        uint32_t my_mh = 0u;
        voronoi_lmhead_detail::compute_voronoi_meta_warp(
            sb_this, s2_f64, lane_b, valid_g, my_ml, my_mh
        );

        for (uint32_t gl = 0u; gl < g_count; ++gl) {
            const int bl = static_cast<int>(gl << 3);
            const uint32_t ml0 = __shfl_sync(0xffffffffu, my_ml, bl + 0);
            const uint32_t mh0 = __shfl_sync(0xffffffffu, my_mh, bl + 0);
            const uint32_t ml1 = __shfl_sync(0xffffffffu, my_ml, bl + 1);
            const uint32_t mh1 = __shfl_sync(0xffffffffu, my_mh, bl + 1);
            const uint32_t ml2 = __shfl_sync(0xffffffffu, my_ml, bl + 2);
            const uint32_t mh2 = __shfl_sync(0xffffffffu, my_mh, bl + 2);
            const uint32_t ml3 = __shfl_sync(0xffffffffu, my_ml, bl + 3);
            const uint32_t mh3 = __shfl_sync(0xffffffffu, my_mh, bl + 3);
            const uint32_t ml4 = __shfl_sync(0xffffffffu, my_ml, bl + 4);
            const uint32_t mh4 = __shfl_sync(0xffffffffu, my_mh, bl + 4);
            const uint32_t ml5 = __shfl_sync(0xffffffffu, my_ml, bl + 5);
            const uint32_t mh5 = __shfl_sync(0xffffffffu, my_mh, bl + 5);
            const uint32_t ml6 = __shfl_sync(0xffffffffu, my_ml, bl + 6);
            const uint32_t mh6 = __shfl_sync(0xffffffffu, my_mh, bl + 6);
            const uint32_t ml7 = __shfl_sync(0xffffffffu, my_ml, bl + 7);
            const uint32_t mh7 = __shfl_sync(0xffffffffu, my_mh, bl + 7);

            if (lane == 0u) {
                const uint32_t g = g_base + gl;
                const uint64_t packed8 = voronoi_lmhead_detail::load_group_nibbles_u64(
                    row_packed + static_cast<uint64_t>(g) * 8ull
                );
                uint32_t p_lo = static_cast<uint32_t>(packed8);
                const uint32_t p_hi = static_cast<uint32_t>(packed8 >> 32);
                uint16_t* g_dst = dst_row + static_cast<uint64_t>(g) * 16ull;

                uint16_t w_even = 0u;
                #pragma unroll 1
                for (uint32_t t = 0u; t < 16u; ++t) {
                    const uint32_t nib = p_lo & 0xFu;
                    p_lo = (t == 7u) ? p_hi : (p_lo >> 4);
                    const uint16_t w = voronoi_lmhead_detail::decode_voronoi_weight_meta(
                        reader, nib,
                        ml0, mh0, ml1, mh1, ml2, mh2, ml3, mh3,
                        ml4, mh4, ml5, mh5, ml6, mh6, ml7, mh7
                    );
                    if ((t & 1u) == 0u) {
                        w_even = w;
                    } else if (dst_aligned4) {
                        reinterpret_cast<uint32_t*>(g_dst)[t >> 1] =
                            static_cast<uint32_t>(w_even) | (static_cast<uint32_t>(w) << 16);
                    } else {
                        g_dst[t - 1u] = w_even;
                        g_dst[t] = w;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 3: 0-KB-SMEM Fused Selective-Row Voronoi Decode + Exact BF16 GEMV (FP32)
// ============================================================================
extern "C" __global__ void voronoi_bf16_decode_rows_gemv_fp32(
    const __nv_bfloat16* __restrict__ x,           // [K] BF16 activation vector
    const uint8_t* __restrict__ plane0_nibbles,    // [N, K / 2] packed E2M1 nibbles
    const uint8_t* __restrict__ plane0_scales,     // [N, K / 16] UE4M3 block scales
    float plane0_scale2,                           // global tensor scale2
    const uint8_t* __restrict__ plane1_bytes,      // concatenated per-row Voronoi Plane-1 bitstreams
    const uint32_t* __restrict__ row_byte_offsets, // [N + 1] byte offsets into plane1_bytes
    const uint32_t* __restrict__ row_ids,          // [num_rows] arbitrary row indices (nullptr => 0..num_rows)
    float* __restrict__ out_exact_logits,          // [num_rows] exact FP32 dot products
    uint32_t num_rows,
    uint32_t N,
    uint32_t K
) {
    if (num_rows == 0u || out_exact_logits == nullptr) {
        return;
    }

    const uint32_t warps_per_cta = blockDim.x >> 5;
    if (warps_per_cta == 0u) {
        return;
    }
    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t idx = blockIdx.x * warps_per_cta + warp_in_cta;
    if (idx >= num_rows) {
        return;
    }

    if (N == 0u || K == 0u || (K & 15u) != 0u ||
        x == nullptr || plane0_nibbles == nullptr || plane0_scales == nullptr ||
        plane1_bytes == nullptr || row_byte_offsets == nullptr || !isfinite(plane0_scale2)) {
        if (lane == 0u) {
            out_exact_logits[idx] = __uint_as_float(voronoi_lmhead_detail::FP32_QNAN_BITS);
        }
        return;
    }

    const uint32_t row = (row_ids != nullptr) ? row_ids[idx] : idx;
    if (row >= N) {
        if (lane == 0u) {
            out_exact_logits[idx] = __uint_as_float(voronoi_lmhead_detail::FP32_QNAN_BITS);
        }
        return;
    }

    const uint64_t row64 = static_cast<uint64_t>(row);
    const uint64_t byte_start = static_cast<uint64_t>(row_byte_offsets[row64]);
    const uint64_t byte_end = static_cast<uint64_t>(row_byte_offsets[row64 + 1u]);
    if (byte_start > byte_end) {
        if (lane == 0u) {
            out_exact_logits[idx] = __uint_as_float(voronoi_lmhead_detail::FP32_QNAN_BITS);
        }
        return;
    }

    const uint64_t K64 = static_cast<uint64_t>(K);
    const uint32_t groups_per_row = K >> 4;
    const uint8_t* row_packed = plane0_nibbles + row64 * (K64 >> 1);
    const uint8_t* row_scales = plane0_scales + row64 * static_cast<uint64_t>(groups_per_row);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x);

    const double s2_f64 = static_cast<double>(plane0_scale2);
    const uint32_t lane_g = lane >> 3;
    const uint32_t lane_b = lane & 7u;

    // Warp-parallel L1 prefetch of this row's Plane-1 bitstream + Plane-0 nibbles (hides cold DRAM misses).
    voronoi_lmhead_detail::prefetch_row_l1_warp(
        plane1_bytes + byte_start, byte_end - byte_start,
        row_packed, K64 >> 1, lane
    );

    voronoi_lmhead_detail::VoronoiBitReader reader(
        plane1_bytes + byte_start,
        plane1_bytes + byte_end
    );

    float acc = 0.0f;

    for (uint32_t g_base = 0u; g_base < groups_per_row; g_base += 4u) {
        const uint32_t g_count = ((groups_per_row - g_base) < 4u)
            ? (groups_per_row - g_base)
            : 4u;

        // Parallel warp-wide precomputation of `(lo_u, width, k, threshold)` for 4 groups (64 weights).
        const uint32_t g_this = g_base + lane_g;
        const bool valid_g = (g_this < groups_per_row);
        const uint8_t sb_this = valid_g ? row_scales[g_this] : 0u;
        uint32_t my_ml = 0u;
        uint32_t my_mh = 0u;
        voronoi_lmhead_detail::compute_voronoi_meta_warp(
            sb_this, s2_f64, lane_b, valid_g, my_ml, my_mh
        );

        for (uint32_t gl = 0u; gl < g_count; ++gl) {
            const int bl = static_cast<int>(gl << 3);
            const uint32_t ml0 = __shfl_sync(0xffffffffu, my_ml, bl + 0);
            const uint32_t mh0 = __shfl_sync(0xffffffffu, my_mh, bl + 0);
            const uint32_t ml1 = __shfl_sync(0xffffffffu, my_ml, bl + 1);
            const uint32_t mh1 = __shfl_sync(0xffffffffu, my_mh, bl + 1);
            const uint32_t ml2 = __shfl_sync(0xffffffffu, my_ml, bl + 2);
            const uint32_t mh2 = __shfl_sync(0xffffffffu, my_mh, bl + 2);
            const uint32_t ml3 = __shfl_sync(0xffffffffu, my_ml, bl + 3);
            const uint32_t mh3 = __shfl_sync(0xffffffffu, my_mh, bl + 3);
            const uint32_t ml4 = __shfl_sync(0xffffffffu, my_ml, bl + 4);
            const uint32_t mh4 = __shfl_sync(0xffffffffu, my_mh, bl + 4);
            const uint32_t ml5 = __shfl_sync(0xffffffffu, my_ml, bl + 5);
            const uint32_t mh5 = __shfl_sync(0xffffffffu, my_mh, bl + 5);
            const uint32_t ml6 = __shfl_sync(0xffffffffu, my_ml, bl + 6);
            const uint32_t mh6 = __shfl_sync(0xffffffffu, my_mh, bl + 6);
            const uint32_t ml7 = __shfl_sync(0xffffffffu, my_ml, bl + 7);
            const uint32_t mh7 = __shfl_sync(0xffffffffu, my_mh, bl + 7);

            if (lane == 0u) {
                const uint32_t g = g_base + gl;
                const uint64_t packed8 = voronoi_lmhead_detail::load_group_nibbles_u64(
                    row_packed + static_cast<uint64_t>(g) * 8ull
                );
                uint32_t p_lo = static_cast<uint32_t>(packed8);
                const uint32_t p_hi = static_cast<uint32_t>(packed8 >> 32);
                const uint16_t* gx = x_u16 + static_cast<uint64_t>(g) * 16ull;

                #pragma unroll 1
                for (uint32_t t = 0u; t < 16u; ++t) {
                    // Issue L1 load of x[t] BEFORE decoding weight w so load latency overlaps decode.
                    const uint16_t xv = __ldg(gx + t);
                    const uint32_t nib = p_lo & 0xFu;
                    p_lo = (t == 7u) ? p_hi : (p_lo >> 4);
                    const uint16_t w = voronoi_lmhead_detail::decode_voronoi_weight_meta(
                        reader, nib,
                        ml0, mh0, ml1, mh1, ml2, mh2, ml3, mh3,
                        ml4, mh4, ml5, mh5, ml6, mh6, ml7, mh7
                    );
                    acc += voronoi_lmhead_detail::bf16_u16_to_f32(w) *
                           voronoi_lmhead_detail::bf16_u16_to_f32(xv);
                }
            }
        }
    }

    if (lane == 0u) {
        out_exact_logits[idx] = (reader.corrupt != 0u)
            ? __uint_as_float(voronoi_lmhead_detail::FP32_QNAN_BITS)
            : acc;
    }
}

// ============================================================================
// Kernel 4: Directed-Rounding Upward Segmented Hidden-Vector L2 Norms (BF16)
// ============================================================================
// Computes `out_seg_l2_upper[s] >= ||h_s||_2` for `s in 0..num_segments` using
// IEEE-754 round-toward-+Inf FP64 arithmetic (`__dmul_ru`, `__dadd_ru`,
// `__dsqrt_ru`, `__double2float_ru`). Zero SMEM, zero host sync, 100% CUDA-graph
// capturable.
// Launch: Grid=(1, 1, 1), Block=(num_segments * 32, 1, 1), 0 B SMEM.
extern "C" __global__ void lmhead_compute_hidden_seg_l2_upper_bf16(
    const __nv_bfloat16* __restrict__ hidden_bf16,  // [K]
    float* __restrict__ out_seg_l2_upper,           // [num_segments]
    uint32_t K,
    uint32_t num_segments
) {
    if (out_seg_l2_upper == nullptr) {
        return;
    }
    const uint32_t seg = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (num_segments == 0u || num_segments > voronoi_lmhead_detail::MAX_CAUCHY_SEGMENTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            out_seg_l2_upper[0] = __uint_as_float(voronoi_lmhead_detail::FP32_POS_INF_BITS);
        }
        return;
    }
    if (seg >= num_segments) {
        return;
    }
    const bool valid =
        (hidden_bf16 != nullptr) &&
        (K > 0u) &&
        ((K % num_segments) == 0u);
    if (!valid) {
        if (lane == 0u) {
            out_seg_l2_upper[seg] = __uint_as_float(voronoi_lmhead_detail::FP32_POS_INF_BITS);
        }
        return;
    }

    const uint32_t seg_len = K / num_segments;
    const uint64_t seg_base = static_cast<uint64_t>(seg) * static_cast<uint64_t>(seg_len);
    const uint16_t* h_u16 = reinterpret_cast<const uint16_t*>(hidden_bf16) + seg_base;

    double sum_sq_up = 0.0;
    bool bad = false;
    for (uint32_t i = lane; i < seg_len; i += 32u) {
        const float v = voronoi_lmhead_detail::bf16_u16_to_f32(__ldg(h_u16 + i));
        if (!isfinite(v)) {
            bad = true;
        } else {
            const double vd = static_cast<double>(v);
            sum_sq_up = __dadd_ru(sum_sq_up, __dmul_ru(vd, vd));
        }
    }

    // Exact upward-rounded 64-bit warp reduction across all 32 lanes.
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long bits =
            static_cast<unsigned long long>(__double_as_longlong(sum_sq_up));
        const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(bits), offset);
        const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(bits >> 32), offset);
        const double other = __longlong_as_double(
            static_cast<long long>((static_cast<unsigned long long>(hi) << 32) | lo)
        );
        sum_sq_up = __dadd_ru(sum_sq_up, other);
    }
    const bool any_bad = (__any_sync(0xffffffffu, bad) != 0);

    if (lane == 0u) {
        if (any_bad || !isfinite(sum_sq_up) || sum_sq_up < 0.0) {
            out_seg_l2_upper[seg] = __uint_as_float(voronoi_lmhead_detail::FP32_POS_INF_BITS);
        } else {
            const double root_up = __dsqrt_ru(sum_sq_up);
            out_seg_l2_upper[seg] = isfinite(root_up)
                ? __double2float_ru(root_up)
                : __uint_as_float(voronoi_lmhead_detail::FP32_POS_INF_BITS);
        }
    }
}

namespace voronoi_lmhead_detail {

template <bool USE_DRIFT>
__device__ __forceinline__ void eval_segmented_witness_token(
    uint64_t v64,
    uint64_t top64,
    float z_v,
    float wt32,
    bool seg_err_bad,
    float norm_raw,
    const __half* __restrict__ seg_err_l2_upper_soa,
    uint64_t v_stride64,
    uint32_t num_segments,
    const double* __restrict__ s_hs_d,
    float h_drift_f,
    float extra_ulp_f,
    float l_top_f32_lo,
    double h_drift_d,
    double extra_ulp_d,
    double l_top_d,
    bool& out_witness,
    bool& out_anomaly
) {
    out_witness = false;
    out_anomaly = false;

    if (v64 == top64) {
        return;
    }
    // Grammar-masked `-Inf` logits cannot win argmax; skip cleanly without failing closed.
    if (z_v == -INFINITY) {
        return;
    }
    if (!isfinite(z_v) || seg_err_bad || !isfinite(wt32) || wt32 < 0.0f) {
        out_witness = true;
        out_anomaly = true;
        return;
    }
    if (USE_DRIFT && (!isfinite(norm_raw) || norm_raw < 0.0f)) {
        out_witness = true;
        out_anomaly = true;
        return;
    }

    const float norm_f = USE_DRIFT ? ((norm_raw == 0.0f) ? 0.0f : norm_raw) : 0.0f;
    const float bv32 = USE_DRIFT
        ? __fadd_ru(__fadd_ru(wt32, __fmul_ru(norm_f, h_drift_f)), extra_ulp_f)
        : __fadd_ru(wt32, extra_ulp_f);
    const float uv32 = __fadd_ru(z_v, bv32);

    if (!(uv32 < l_top_f32_lo)) {
        // Stage 2: Exact directed-rounding FP64 verification for surviving candidates only.
        double wt64 = 0.0;
        for (uint32_t s = 0u; s < num_segments; ++s) {
            const float es = __half2float(
                __ldg(seg_err_l2_upper_soa + static_cast<uint64_t>(s) * v_stride64 + v64)
            );
            if (!isfinite(es) || es < 0.0f) {
                out_witness = true;
                out_anomaly = true;
                return;
            }
            const double es_d = (es == 0.0f) ? 0.0 : static_cast<double>(es);
            wt64 = __dadd_ru(wt64, __dmul_ru(es_d, s_hs_d[s]));
        }
        const double bv64 = USE_DRIFT
            ? __dadd_ru(__dadd_ru(wt64, __dmul_ru(static_cast<double>(norm_f), h_drift_d)), extra_ulp_d)
            : __dadd_ru(wt64, extra_ulp_d);
        const double uv64 = __dadd_ru(static_cast<double>(z_v), bv64);

        if (!isfinite(bv64) || !isfinite(uv64)) {
            out_witness = true;
            out_anomaly = true;
        } else if (!(uv64 < l_top_d)) {
            out_witness = true;
        }
    }
}

template <bool USE_DRIFT>
__device__ __forceinline__ void scan_segmented_witness_vec4_loop(
    const float4* __restrict__ logits_v4,
    const __half* __restrict__ seg_err_l2_upper_soa,
    const uint2* __restrict__ seg_err_v4,
    const uint2* __restrict__ norm_v4,
    uint64_t V_vec4,
    uint64_t v_stride64,
    uint64_t v_stride_vec4,
    uint32_t num_segments,
    const float* __restrict__ s_hs_f,
    const double* __restrict__ s_hs_d,
    uint64_t top64,
    uint64_t bdim64,
    uint64_t gstride64,
    unsigned int warp_mask,
    uint32_t lane,
    float h_drift_f,
    float extra_ulp_f,
    float l_top_f32_lo,
    double h_drift_d,
    double extra_ulp_d,
    double l_top_d,
    uint32_t max_witnesses,
    uint32_t* __restrict__ out_witness_ids,
    uint32_t* __restrict__ out_witness_count
) {
    for (uint64_t base_v = static_cast<uint64_t>(blockIdx.x) * bdim64;
         base_v < V_vec4;
         base_v += gstride64) {
        const uint64_t vi = base_v + static_cast<uint64_t>(threadIdx.x);
        const uint64_t v0 = vi << 2;

        bool w0 = false, w1 = false, w2 = false, w3 = false;
        bool a_any = false;

        if (vi < V_vec4) {
            const float4 z4 = __ldcs(logits_v4 + vi);

            float wt0 = 0.0f, wt1 = 0.0f, wt2 = 0.0f, wt3 = 0.0f;
            bool b0 = false, b1 = false, b2 = false, b3 = false;
            for (uint32_t s = 0u; s < num_segments; ++s) {
                const float hs = s_hs_f[s];
                const uint2 e_u2 = __ldcs(seg_err_v4 + static_cast<uint64_t>(s) * v_stride_vec4 + vi);
                const float2 ef01 = __half22float2(*reinterpret_cast<const __half2*>(&e_u2.x));
                const float2 ef23 = __half22float2(*reinterpret_cast<const __half2*>(&e_u2.y));

                b0 = b0 || (!isfinite(ef01.x) || ef01.x < 0.0f);
                b1 = b1 || (!isfinite(ef01.y) || ef01.y < 0.0f);
                b2 = b2 || (!isfinite(ef23.x) || ef23.x < 0.0f);
                b3 = b3 || (!isfinite(ef23.y) || ef23.y < 0.0f);

                const float e0 = (ef01.x == 0.0f) ? 0.0f : ef01.x;
                const float e1 = (ef01.y == 0.0f) ? 0.0f : ef01.y;
                const float e2 = (ef23.x == 0.0f) ? 0.0f : ef23.x;
                const float e3 = (ef23.y == 0.0f) ? 0.0f : ef23.y;

                wt0 = __fadd_ru(wt0, __fmul_ru(e0, hs));
                wt1 = __fadd_ru(wt1, __fmul_ru(e1, hs));
                wt2 = __fadd_ru(wt2, __fmul_ru(e2, hs));
                wt3 = __fadd_ru(wt3, __fmul_ru(e3, hs));
            }

            float2 nf01 = make_float2(0.0f, 0.0f);
            float2 nf23 = make_float2(0.0f, 0.0f);
            if (USE_DRIFT) {
                const uint2 n_u2 = __ldcs(norm_v4 + vi);
                nf01 = __half22float2(*reinterpret_cast<const __half2*>(&n_u2.x));
                nf23 = __half22float2(*reinterpret_cast<const __half2*>(&n_u2.y));
            }

            bool a0 = false, a1 = false, a2 = false, a3 = false;
            eval_segmented_witness_token<USE_DRIFT>(
                v0 + 0ull, top64, z4.x, wt0, b0, nf01.x,
                seg_err_l2_upper_soa, v_stride64, num_segments, s_hs_d,
                h_drift_f, extra_ulp_f, l_top_f32_lo,
                h_drift_d, extra_ulp_d, l_top_d, w0, a0
            );
            eval_segmented_witness_token<USE_DRIFT>(
                v0 + 1ull, top64, z4.y, wt1, b1, nf01.y,
                seg_err_l2_upper_soa, v_stride64, num_segments, s_hs_d,
                h_drift_f, extra_ulp_f, l_top_f32_lo,
                h_drift_d, extra_ulp_d, l_top_d, w1, a1
            );
            eval_segmented_witness_token<USE_DRIFT>(
                v0 + 2ull, top64, z4.z, wt2, b2, nf23.x,
                seg_err_l2_upper_soa, v_stride64, num_segments, s_hs_d,
                h_drift_f, extra_ulp_f, l_top_f32_lo,
                h_drift_d, extra_ulp_d, l_top_d, w2, a2
            );
            eval_segmented_witness_token<USE_DRIFT>(
                v0 + 3ull, top64, z4.w, wt3, b3, nf23.y,
                seg_err_l2_upper_soa, v_stride64, num_segments, s_hs_d,
                h_drift_f, extra_ulp_f, l_top_f32_lo,
                h_drift_d, extra_ulp_d, l_top_d, w3, a3
            );
            a_any = a0 || a1 || a2 || a3;
        }

        const bool any_w_lane = w0 || w1 || w2 || w3;
        if (__any_sync(warp_mask, any_w_lane)) {
            emit_warp_witness_slot(
                warp_mask, lane, w0, v0 + 0ull, max_witnesses, out_witness_ids, out_witness_count
            );
            emit_warp_witness_slot(
                warp_mask, lane, w1, v0 + 1ull, max_witnesses, out_witness_ids, out_witness_count
            );
            emit_warp_witness_slot(
                warp_mask, lane, w2, v0 + 2ull, max_witnesses, out_witness_ids, out_witness_count
            );
            emit_warp_witness_slot(
                warp_mask, lane, w3, v0 + 3ull, max_witnesses, out_witness_ids, out_witness_count
            );
        }

        const uint32_t a_mask = __ballot_sync(warp_mask, a_any);
        if (a_mask != 0u) {
            const uint32_t first_anom = static_cast<uint32_t>(__ffs(static_cast<int>(a_mask)) - 1);
            if (lane == first_anom) {
                atomicOr(out_witness_count, WITNESS_FAIL_CLOSED_BIT);
            }
        }
    }
}

}  // namespace voronoi_lmhead_detail

// ============================================================================
// Kernel 5: Segmented L2 SoA Cauchy-Schwarz Greedy-Argmax Witness Collector (`S<=16`)
// ============================================================================
// Computes outward-rounded segmented Cauchy-Schwarz bounds (greedy argmax only; callers MUST
// supply `extra_logit_ulp_upper >= sound_fp32_dot_ulp_upper(...)` whenever Plane-0 and exact
// GEMV use different FP32 summation orders; note `--use_fast_math` FTZ near |h| ~ 1e-37):
//   |z_v^exact - z_v^approx| <= sum_{s=0}^{S-1} ||e_{v,s}||_2 * ||h_s||_2 <= ||e_v||_2 * ||h||_2
// Reads `seg_err_l2_upper_soa[s, v]` in Structure-of-Arrays layout (`[S, V_stride]` `__half`)
// with 64-bit coalesced `uint2` loads per segment, static 196 B SMEM for `h_seg_norms` (zero spills).
// Launch: Grid=(ceil(V / 1024), 1, 1), Block=(256, 1, 1), 0 B dynamic SMEM.
extern "C" __global__ void lmhead_collect_witness_set_segmented_soa_fp32(
    const float* __restrict__ approx_logits,         // [V] Plane-0 logits
    const __half* __restrict__ seg_err_l2_upper_soa, // [num_segments, V_stride] SoA outward ||e_{v,s}||_2
    const __half* __restrict__ row_norm_l2_upper,    // [V] optional ||w_v^BF16||_2 (nullptr if drift==0)
    const float* __restrict__ hidden_seg_l2_upper,   // [num_segments] outward ||h_s||_2 on device
    uint32_t V,
    uint32_t V_stride,
    uint32_t num_segments,
    uint32_t top_token,
    float hidden_drift_l2_upper,
    float extra_logit_ulp_upper,
    uint32_t max_witnesses,
    uint32_t* __restrict__ out_witness_ids,          // [max_witnesses]
    uint32_t* __restrict__ out_witness_count         // [1]
) {
    if (out_witness_count == nullptr) {
        return;
    }

    const bool scalar_valid =
        (V > 0u) &&
        (V_stride >= V) &&
        (num_segments >= 1u) &&
        (num_segments <= voronoi_lmhead_detail::MAX_CAUCHY_SEGMENTS) &&
        (top_token < V) &&
        (approx_logits != nullptr) &&
        (seg_err_l2_upper_soa != nullptr) &&
        (hidden_seg_l2_upper != nullptr) &&
        isfinite(hidden_drift_l2_upper) && (hidden_drift_l2_upper >= 0.0f) &&
        isfinite(extra_logit_ulp_upper) && (extra_logit_ulp_upper >= 0.0f);

    const float h_drift_f = (hidden_drift_l2_upper == 0.0f) ? 0.0f : hidden_drift_l2_upper;
    const float extra_ulp_f = (extra_logit_ulp_upper == 0.0f) ? 0.0f : extra_logit_ulp_upper;
    const bool use_drift = (h_drift_f > 0.0f);

    if (!scalar_valid || (use_drift && row_norm_l2_upper == nullptr)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            atomicOr(out_witness_count, voronoi_lmhead_detail::WITNESS_FAIL_CLOSED_BIT);
        }
        return;
    }

    // Load `hidden_seg_l2_upper[0..num_segments]` once per CTA into static SMEM (192 B, 0 spills).
    __shared__ float s_hs_f[voronoi_lmhead_detail::MAX_CAUCHY_SEGMENTS];
    __shared__ double s_hs_d[voronoi_lmhead_detail::MAX_CAUCHY_SEGMENTS];
    __shared__ uint32_t s_hs_bad;
    if (threadIdx.x == 0u) {
        s_hs_bad = 0u;
    }
    __syncthreads();
    if (threadIdx.x < num_segments) {
        const float raw = __ldg(hidden_seg_l2_upper + threadIdx.x);
        if (!isfinite(raw) || raw < 0.0f) {
            atomicOr(&s_hs_bad, 1u);
            s_hs_f[threadIdx.x] = 0.0f;
            s_hs_d[threadIdx.x] = 0.0;
        } else {
            const float clean = (raw == 0.0f) ? 0.0f : raw;
            s_hs_f[threadIdx.x] = clean;
            s_hs_d[threadIdx.x] = static_cast<double>(clean);
        }
    }
    __syncthreads();

    if (s_hs_bad != 0u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            atomicOr(out_witness_count, voronoi_lmhead_detail::WITNESS_FAIL_CLOSED_BIT);
        }
        return;
    }

    const unsigned int warp_mask = __activemask();
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t V64 = static_cast<uint64_t>(V);
    const uint64_t v_stride64 = static_cast<uint64_t>(V_stride);
    const uint64_t top64 = static_cast<uint64_t>(top_token);

    const double h_drift_d = static_cast<double>(h_drift_f);
    const double extra_ulp_d = static_cast<double>(extra_ulp_f);

    // Compute `l_top_d` ONCE in the lowest active lane of each warp and broadcast via shuffle.
    const int leader_lane = __ffs(static_cast<int>(warp_mask)) - 1;
    uint32_t l_top_lo_bits = 0u;
    uint32_t l_top_hi_bits = 0u;
    float l_top_f32_lo = 0.0f;
    int top_bounds_ok_i = 0;

    if (static_cast<int>(lane) == leader_lane) {
        const float top_logit_f = __ldg(approx_logits + top64);
        const float top_norm_f = use_drift ? __half2float(__ldg(row_norm_l2_upper + top64)) : 0.0f;
        bool top_valid =
            isfinite(top_logit_f) &&
            (!use_drift || (isfinite(top_norm_f) && top_norm_f >= 0.0f));
        double top_w = 0.0;
        if (top_valid) {
            for (uint32_t s = 0u; s < num_segments; ++s) {
                const float es = __half2float(
                    __ldg(seg_err_l2_upper_soa + static_cast<uint64_t>(s) * v_stride64 + top64)
                );
                if (!isfinite(es) || es < 0.0f) {
                    top_valid = false;
                    break;
                }
                const double es_d = (es == 0.0f) ? 0.0 : static_cast<double>(es);
                top_w = __dadd_ru(top_w, __dmul_ru(es_d, s_hs_d[s]));
            }
        }
        if (top_valid) {
            double top_d = 0.0;
            if (use_drift) {
                const double top_norm_d =
                    (top_norm_f == 0.0f) ? 0.0 : static_cast<double>(top_norm_f);
                top_d = __dmul_ru(top_norm_d, h_drift_d);
            }
            const double b_top_d = __dadd_ru(__dadd_ru(top_w, top_d), extra_ulp_d);
            const double l_top_d_local = __dsub_rd(static_cast<double>(top_logit_f), b_top_d);
            if (isfinite(b_top_d) && (b_top_d >= 0.0) && isfinite(l_top_d_local)) {
                const unsigned long long d_bits =
                    static_cast<unsigned long long>(__double_as_longlong(l_top_d_local));
                l_top_lo_bits = static_cast<uint32_t>(d_bits & 0xFFFFFFFFull);
                l_top_hi_bits = static_cast<uint32_t>(d_bits >> 32);
                l_top_f32_lo = __double2float_rd(l_top_d_local);
                top_bounds_ok_i = 1;
            }
        }
    }

    top_bounds_ok_i = __shfl_sync(warp_mask, top_bounds_ok_i, leader_lane);
    if (top_bounds_ok_i == 0) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            atomicOr(out_witness_count, voronoi_lmhead_detail::WITNESS_FAIL_CLOSED_BIT);
        }
        return;
    }

    l_top_lo_bits = __shfl_sync(warp_mask, l_top_lo_bits, leader_lane);
    l_top_hi_bits = __shfl_sync(warp_mask, l_top_hi_bits, leader_lane);
    l_top_f32_lo = __shfl_sync(warp_mask, l_top_f32_lo, leader_lane);
    const double l_top_d = __longlong_as_double(
        static_cast<long long>(
            (static_cast<unsigned long long>(l_top_hi_bits) << 32) |
            static_cast<unsigned long long>(l_top_lo_bits)
        )
    );

    const uint64_t bdim64 = static_cast<uint64_t>(blockDim.x);
    const uint64_t gstride64 = static_cast<uint64_t>(gridDim.x) * bdim64;

    const bool vec4_aligned =
        ((V_stride & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(approx_logits) & static_cast<uintptr_t>(15u)) == 0u) &&
        ((reinterpret_cast<uintptr_t>(seg_err_l2_upper_soa) & static_cast<uintptr_t>(7u)) == 0u) &&
        (!use_drift ||
         ((reinterpret_cast<uintptr_t>(row_norm_l2_upper) & static_cast<uintptr_t>(7u)) == 0u));

    const uint64_t V_vec4 = vec4_aligned ? (V64 >> 2) : 0ull;
    const uint64_t v_stride_vec4 = v_stride64 >> 2;
    const float4* __restrict__ logits_v4 = reinterpret_cast<const float4*>(approx_logits);
    const uint2* __restrict__ seg_err_v4 = reinterpret_cast<const uint2*>(seg_err_l2_upper_soa);
    const uint2* __restrict__ norm_v4 = reinterpret_cast<const uint2*>(row_norm_l2_upper);

    if (!use_drift) {
        voronoi_lmhead_detail::scan_segmented_witness_vec4_loop<false>(
            logits_v4, seg_err_l2_upper_soa, seg_err_v4, norm_v4,
            V_vec4, v_stride64, v_stride_vec4, num_segments, s_hs_f, s_hs_d,
            top64, bdim64, gstride64, warp_mask, lane,
            h_drift_f, extra_ulp_f, l_top_f32_lo,
            h_drift_d, extra_ulp_d, l_top_d,
            max_witnesses, out_witness_ids, out_witness_count
        );
    } else {
        voronoi_lmhead_detail::scan_segmented_witness_vec4_loop<true>(
            logits_v4, seg_err_l2_upper_soa, seg_err_v4, norm_v4,
            V_vec4, v_stride64, v_stride_vec4, num_segments, s_hs_f, s_hs_d,
            top64, bdim64, gstride64, warp_mask, lane,
            h_drift_f, extra_ulp_f, l_top_f32_lo,
            h_drift_d, extra_ulp_d, l_top_d,
            max_witnesses, out_witness_ids, out_witness_count
        );
    }

    // Scalar tail for `V % 4 != 0` or unaligned pointers.
    const uint64_t tail_start = V_vec4 << 2;
    for (uint64_t base = tail_start + static_cast<uint64_t>(blockIdx.x) * bdim64;
         base < V64;
         base += gstride64) {
        const uint64_t v64 = base + static_cast<uint64_t>(threadIdx.x);
        bool is_witness = false;
        bool is_anomaly = false;

        if (v64 < V64) {
            const float z_v = __ldcs(approx_logits + v64);
            float wt32 = 0.0f;
            bool seg_bad = false;
            if (z_v != -INFINITY && isfinite(z_v)) {
                for (uint32_t s = 0u; s < num_segments; ++s) {
                    const float es = __half2float(
                        __ldcs(seg_err_l2_upper_soa + static_cast<uint64_t>(s) * v_stride64 + v64)
                    );
                    if (!isfinite(es) || es < 0.0f) {
                        seg_bad = true;
                        break;
                    }
                    const float e_clean = (es == 0.0f) ? 0.0f : es;
                    wt32 = __fadd_ru(wt32, __fmul_ru(e_clean, s_hs_f[s]));
                }
            }
            const float norm_raw =
                (use_drift && z_v != -INFINITY && isfinite(z_v))
                    ? __half2float(__ldcs(row_norm_l2_upper + v64))
                    : 0.0f;
            if (!use_drift) {
                voronoi_lmhead_detail::eval_segmented_witness_token<false>(
                    v64, top64, z_v, wt32, seg_bad, 0.0f,
                    seg_err_l2_upper_soa, v_stride64, num_segments, s_hs_d,
                    h_drift_f, extra_ulp_f, l_top_f32_lo,
                    h_drift_d, extra_ulp_d, l_top_d, is_witness, is_anomaly
                );
            } else {
                voronoi_lmhead_detail::eval_segmented_witness_token<true>(
                    v64, top64, z_v, wt32, seg_bad, norm_raw,
                    seg_err_l2_upper_soa, v_stride64, num_segments, s_hs_d,
                    h_drift_f, extra_ulp_f, l_top_f32_lo,
                    h_drift_d, extra_ulp_d, l_top_d, is_witness, is_anomaly
                );
            }
        }

        voronoi_lmhead_detail::emit_warp_witness_slot(
            warp_mask, lane, is_witness, v64, max_witnesses, out_witness_ids, out_witness_count
        );

        const uint32_t a_mask = __ballot_sync(warp_mask, is_anomaly);
        if (a_mask != 0u) {
            const uint32_t first_anom = static_cast<uint32_t>(__ffs(static_cast<int>(a_mask)) - 1);
            if (lane == first_anom) {
                atomicOr(out_witness_count, voronoi_lmhead_detail::WITNESS_FAIL_CLOSED_BIT);
            }
        }
    }
}
