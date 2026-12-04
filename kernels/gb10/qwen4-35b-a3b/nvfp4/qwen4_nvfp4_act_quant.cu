// SPDX-License-Identifier: AGPL-3.0-only
#include "../../qwen3.8-flash-next/nvfp4/qwen4_nvfp4_act_quant.cu"

namespace {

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
    const float a = __expf(fminf(A_log[out_vh], 20.0f));
    const float dt = __logf(1.0f + __expf(fminf(x + dt_bias[out_vh], 20.0f)));
    return __expf(-a * dt);
}

}  // namespace

// Fused BA projection + GDN gate transform directly from cuBLASLt-ready NVFP4
// activations (`a_packed` + `a_scale_128x4` + `act_scale2`) against full-BF16
// `ba_weight` `[64, K]` for Qwen4-35B-A3B (`nv == 32`, `N == 64`).
// Supports both group-interleaved `[B_vpg, A_vpg] x nk` (`vheads_per_group = 2`)
// and sequential `[B_all(32), A_all(32)]` (`vheads_per_group = 32`).
//
// Grid: `[div_ceil(M, 64), 1, 1]`, Block: `[128, 1, 1]` (4 warps x 16 rows).
// Requirements: `N == 64` (32 v-heads), `K % 32 == 0`.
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

    const float s2 = act_scale2[0];
    constexpr unsigned int kNv = 32u;
    const unsigned int vpg = (vheads_per_group > 0u && vheads_per_group <= kNv) ? vheads_per_group : 2u;
    const unsigned long long planar_beta_off = static_cast<unsigned long long>(M) * kNv;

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
            const float v0 = ba_transform_gate_or_beta_n64(c0, vpg, mul_rn(acc[nb][2], s2), A_log, dt_bias, vh0, g0_flag);
            const float v1 = ba_transform_gate_or_beta_n64(c1, vpg, mul_rn(acc[nb][3], s2), A_log, dt_bias, vh1, g1_flag);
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
