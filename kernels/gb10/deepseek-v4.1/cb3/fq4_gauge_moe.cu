// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1 Matrix-Gauge `FluxQuant-4` (`fq4_gauge_moe`) Target Wrapper & Fused Epilogues.
//
// Pulls in the canonical `fq4_gauge_moe.cu` Tensor Core kernels (`fq4_vre8_moe_sm121`,
// `fq4_dfloat4_moe_sm121`, `fq4_hadamard128_quant_nvfp4_sm121`) and adds the 4 DeepSeek-V4.1
// glue kernels for zero-sync CUDA-graph decode (`T <= 8`) and `M=16` grouped prefill (`T > 8`):
//   1. `dsv41_fq4_prepare_input_decode_sm121`
//   2. `dsv41_fq4_prepare_input_grouped_sm121`
//   3. `dsv41_fq4_swiglu_quant_w2_sm121`
//   4. `dsv41_fq4_sum_picks_bf16`

#include "../../fluxquant4/fq4_gauge_moe.cu"

namespace dsv41_fq4 {

constexpr uint32_t TOP_K = 6u;
constexpr uint32_t BLOCK_THREADS = 256u;
constexpr uint32_t BLOCK_WARPS = BLOCK_THREADS / 32u;

__device__ __forceinline__ float cta_reduce_amax_8warps(
    float local_max,
    uint32_t warp_id,
    uint32_t lane_id,
    float (&s_wmax)[BLOCK_WARPS]
) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    if (lane_id == 0u) {
        s_wmax[warp_id] = local_max;
    }
    __syncthreads();
    float m = 0.0f;
    if (warp_id == 0u) {
        m = (lane_id < BLOCK_WARPS) ? s_wmax[lane_id] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        if (lane_id == 0u) {
            s_wmax[0] = m;
        }
    }
    __syncthreads();
    return s_wmax[0];
}

__device__ __forceinline__ void quantize_rotated_row_to_nvfp4(
    const __nv_bfloat16* __restrict__ x_rot_row,
    uint8_t*             __restrict__ dst_e2m1,
    uint8_t*             __restrict__ dst_ue4m3,
    float                act_s2,
    uint32_t             K,
    uint32_t             warp_id,
    uint32_t             lane_id
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const float inv_s2 = (act_s2 > 0.0f) ? (1.0f / act_s2) : 0.0f;
    for (uint32_t k_blk = warp_id * 128u; k_blk < K; k_blk += BLOCK_WARPS * 128u) {
        const uint32_t col = k_blk + lane_id * 4u;
        const uint2 raw4 = *reinterpret_cast<const uint2*>(x_rot_row + col);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
        const float2 f01 = __bfloat1622float2(b2[0]);
        const float2 f23 = __bfloat1622float2(b2[1]);
        const float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        const uint8_t s_byte = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8((amax * (1.0f / 6.0f)) * inv_s2, __NV_SATFINITE, __NV_E4M3)
        ) & 0x7Fu;
        const float eff_s = act_s2 * fq4_gauge::ue4m3_to_f32_dev(s_byte);
        const float inv_eff = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

        const uint16_t p4 = fq4_gauge::cvt_f32x4_to_e2m1x4(
            v0 * inv_eff, v1 * inv_eff, v2 * inv_eff, v3 * inv_eff
        );
        *reinterpret_cast<uint16_t*>(dst_e2m1 + (col >> 1)) = p4;
        if ((lane_id & 3u) == 0u) {
            dst_ue4m3[col >> 4] = s_byte;
        }
    }
#else
    (void)x_rot_row; (void)dst_e2m1; (void)dst_ue4m3; (void)act_s2; (void)K; (void)warp_id; (void)lane_id;
#endif
}

} // namespace dsv41_fq4

// 1. Decode / DSpark-Verify (`T <= 8`, `M = 1`, `num_slots = T * 6`):
//    Rotates `y [T, K=5120]` by `Q_in`, computes exact per-token dynamic `act_s2`, quantizes to
//    NVFP4, and broadcasts across the token's `6` routed expert pick slots (`0` host syncs!).
//    Grid: `(T, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void dsv41_fq4_prepare_input_decode_sm121(
    const __nv_bfloat16* __restrict__ y_bf16,        // [T, K]
    const uint32_t*      __restrict__ q_in_signs_u32,// [K / 32]
    __nv_bfloat16*       __restrict__ X_rot_bf16,    // [T * 6, K]
    uint8_t*             __restrict__ A_packed,      // [T * 6, K / 2]
    uint8_t*             __restrict__ A_scale,       // [T * 6, K / 16]
    float*               __restrict__ A_scale2,      // [T * 6]
    uint32_t K
) {
    using namespace fq4_gauge;
    using namespace dsv41_fq4;
    __shared__ float s_wmax[BLOCK_WARPS];

    const uint32_t tok = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const __nv_bfloat16* src_row = y_bf16 + static_cast<size_t>(tok) * K;
    __nv_bfloat16* rot_p0 = X_rot_bf16 + static_cast<size_t>(tok * TOP_K) * K;

    float local_max = 0.0f;
    for (uint32_t k_blk = warp_id * 128u; k_blk < K; k_blk += BLOCK_WARPS * 128u) {
        const uint32_t col = k_blk + lane_id * 4u;
        const uint2 raw4 = *reinterpret_cast<const uint2*>(src_row + col);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
        const float2 f01 = __bfloat1622float2(b2[0]);
        const float2 f23 = __bfloat1622float2(b2[1]);
        float v[4] = {f01.x, f01.y, f23.x, f23.y};

        if (q_in_signs_u32 != nullptr) {
            const uint32_t sword = q_in_signs_u32[col >> 5];
            apply_sign_mask4(v, (sword >> (col & 31u)) & 0xFu);
        }
        warp_fwht128_f32x4(v, lane_id);

        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const uint2 packed_bf16 = make_uint2(
            f32x2_to_bf16x2_bits(v[0], v[1]),
            f32x2_to_bf16x2_bits(v[2], v[3])
        );
        #pragma unroll
        for (uint32_t pick = 0u; pick < TOP_K; ++pick) {
            *reinterpret_cast<uint2*>(rot_p0 + static_cast<size_t>(pick) * K + col) = packed_bf16;
        }
    }

    const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
    const float act_s2 = fmaxf(row_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
    if (threadIdx.x < TOP_K) {
        A_scale2[tok * TOP_K + threadIdx.x] = act_s2;
    }

    uint8_t* p0_e2m1 = A_packed + static_cast<size_t>(tok * TOP_K) * (K >> 1);
    uint8_t* p0_sc   = A_scale  + static_cast<size_t>(tok * TOP_K) * (K >> 4);
    quantize_rotated_row_to_nvfp4(rot_p0, p0_e2m1, p0_sc, act_s2, K, warp_id, lane_id);
    __syncthreads();

    // Replicate quantized pick 0 (`2560B` packed + `320B` scale) to picks 1..5
    const uint32_t half_K_u32 = K >> 3;
    const uint32_t* src_e32 = reinterpret_cast<const uint32_t*>(p0_e2m1);
    for (uint32_t pick = 1u; pick < TOP_K; ++pick) {
        uint32_t* dst_e32 = reinterpret_cast<uint32_t*>(p0_e2m1 + static_cast<size_t>(pick) * (K >> 1));
        for (uint32_t i = threadIdx.x; i < half_K_u32; i += BLOCK_THREADS) {
            dst_e32[i] = src_e32[i];
        }
        uint32_t* dst_s32 = reinterpret_cast<uint32_t*>(p0_sc + static_cast<size_t>(pick) * (K >> 4));
        const uint32_t* src_s32 = reinterpret_cast<const uint32_t*>(p0_sc);
        for (uint32_t i = threadIdx.x; i < (K >> 6); i += BLOCK_THREADS) {
            dst_s32[i] = src_s32[i];
        }
    }
}

// 2. Grouped Prefill (`T > 8`, `M = 16` rows per slot, `num_slots` active 16-row tiles):
//    Gathers `slot_src_tok [num_slots * 16]` (`-1` = zero slack row) from `y_bf16 [T, K]`,
//    applies `Q_in`, computes exact per-row `A_scale2[row_idx]` (bit-identical to `M = 1` decode!),
//    and quantizes all 16 rows to `A_packed` + `A_scale`.
//    Grid: `(num_slots, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void dsv41_fq4_prepare_input_grouped_sm121(
    const __nv_bfloat16* __restrict__ y_bf16,        // [T, K]
    const int32_t*       __restrict__ slot_src_tok,  // [num_slots * 16] (`-1` for slack rows)
    const uint32_t*      __restrict__ q_in_signs_u32,// [K / 32]
    __nv_bfloat16*       __restrict__ X_rot_bf16,    // [num_slots * 16, K]
    uint8_t*             __restrict__ A_packed,      // [num_slots * 16, K / 2]
    uint8_t*             __restrict__ A_scale,       // [num_slots * 16, K / 16]
    float*               __restrict__ A_scale2,      // [num_slots * 16]
    uint32_t K
) {
    using namespace fq4_gauge;
    using namespace dsv41_fq4;
    __shared__ float s_wmax[BLOCK_WARPS];

    const uint32_t slot = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;

    for (uint32_t m = 0u; m < M_TILE; ++m) {
        const uint32_t row_idx = slot * M_TILE + m;
        const int32_t src_tok = slot_src_tok[row_idx];
        __nv_bfloat16* dst_rot = X_rot_bf16 + static_cast<size_t>(row_idx) * K;
        uint8_t* de = A_packed + static_cast<size_t>(row_idx) * (K >> 1);
        uint8_t* ds = A_scale  + static_cast<size_t>(row_idx) * (K >> 4);

        if (src_tok < 0) {
            for (uint32_t col = threadIdx.x * 4u; col < K; col += BLOCK_THREADS * 4u) {
                *reinterpret_cast<uint2*>(dst_rot + col) = make_uint2(0u, 0u);
            }
            for (uint32_t i = threadIdx.x * 4u; i < (K >> 1); i += BLOCK_THREADS * 4u) {
                *reinterpret_cast<uint32_t*>(de + i) = 0u;
            }
            for (uint32_t i = threadIdx.x * 4u; i < (K >> 4); i += BLOCK_THREADS * 4u) {
                *reinterpret_cast<uint32_t*>(ds + i) = 0u;
            }
            if (threadIdx.x == 0u) {
                A_scale2[row_idx] = 0.0f;
            }
            continue;
        }

        const __nv_bfloat16* src_row = y_bf16 + static_cast<size_t>(src_tok) * K;
        float local_max = 0.0f;
        for (uint32_t k_blk = warp_id * 128u; k_blk < K; k_blk += BLOCK_WARPS * 128u) {
            const uint32_t col = k_blk + lane_id * 4u;
            const uint2 raw4 = *reinterpret_cast<const uint2*>(src_row + col);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
            const float2 f01 = __bfloat1622float2(b2[0]);
            const float2 f23 = __bfloat1622float2(b2[1]);
            float v[4] = {f01.x, f01.y, f23.x, f23.y};

            if (q_in_signs_u32 != nullptr) {
                const uint32_t sword = q_in_signs_u32[col >> 5];
                apply_sign_mask4(v, (sword >> (col & 31u)) & 0xFu);
            }
            warp_fwht128_f32x4(v, lane_id);

            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
            *reinterpret_cast<uint2*>(dst_rot + col) = make_uint2(
                f32x2_to_bf16x2_bits(v[0], v[1]),
                f32x2_to_bf16x2_bits(v[2], v[3])
            );
        }

        const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
        const float act_s2 = fmaxf(row_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
        if (threadIdx.x == 0u) {
            A_scale2[row_idx] = act_s2;
        }
        quantize_rotated_row_to_nvfp4(dst_rot, de, ds, act_s2, K, warp_id, lane_id);
        __syncthreads();
    }
}

// 3. Fused Clamped Weighted SwiGLU (`limit = 10.0f`) + `w2` Input Hadamard-128 + Per-Row NVFP4 Quantize!
//    Matches DeepSeek-V4.1's exact `h = bf16(((min(g, L) * sigmoid(min(g, L))) * clamp(u, -L, L)) * w)`
//    rounding point bit-identically across BOTH Decode (`M = 1`) and Grouped Prefill (`M = 16`).
//    Grid: `(num_slots, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void dsv41_fq4_swiglu_quant_w2_sm121(
    const __nv_bfloat16* __restrict__ gate_bf16,       // [num_slots * M, I]
    const __nv_bfloat16* __restrict__ up_bf16,         // [num_slots * M, I]
    const float*         __restrict__ row_weights,     // [num_slots * M] (`0.0f` for slack rows)
    const uint32_t*      __restrict__ q_in_w2_signs,   // [I / 32]
    __nv_bfloat16*       __restrict__ H_rot_bf16,      // [num_slots * M, I]
    uint8_t*             __restrict__ H_packed,        // [num_slots * M, I / 2]
    uint8_t*             __restrict__ H_scale,         // [num_slots * M, I / 16]
    float*               __restrict__ H_scale2,        // [num_slots * M]
    uint32_t M,
    uint32_t I_dim,
    float    limit
) {
    using namespace fq4_gauge;
    using namespace dsv41_fq4;
    __shared__ float s_wmax[BLOCK_WARPS];

    const uint32_t slot = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;

    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t row_idx = slot * M + m;
        const float rw = row_weights[row_idx];
        __nv_bfloat16* dst_rot = H_rot_bf16 + static_cast<size_t>(row_idx) * I_dim;
        uint8_t* de = H_packed + static_cast<size_t>(row_idx) * (I_dim >> 1);
        uint8_t* ds = H_scale  + static_cast<size_t>(row_idx) * (I_dim >> 4);

        if (rw == 0.0f) {
            for (uint32_t col = threadIdx.x * 4u; col < I_dim; col += BLOCK_THREADS * 4u) {
                *reinterpret_cast<uint2*>(dst_rot + col) = make_uint2(0u, 0u);
            }
            for (uint32_t i = threadIdx.x * 4u; i < (I_dim >> 1); i += BLOCK_THREADS * 4u) {
                *reinterpret_cast<uint32_t*>(de + i) = 0u;
            }
            for (uint32_t i = threadIdx.x * 4u; i < (I_dim >> 4); i += BLOCK_THREADS * 4u) {
                *reinterpret_cast<uint32_t*>(ds + i) = 0u;
            }
            if (threadIdx.x == 0u) {
                H_scale2[row_idx] = 0.0f;
            }
            continue;
        }
        const __nv_bfloat16* g_row = gate_bf16 + static_cast<size_t>(row_idx) * I_dim;
        const __nv_bfloat16* u_row = up_bf16   + static_cast<size_t>(row_idx) * I_dim;

        float local_max = 0.0f;
        for (uint32_t k_blk = warp_id * 128u; k_blk < I_dim; k_blk += BLOCK_WARPS * 128u) {
            const uint32_t col = k_blk + lane_id * 4u;
            const uint2 gr4 = *reinterpret_cast<const uint2*>(g_row + col);
            const uint2 ur4 = *reinterpret_cast<const uint2*>(u_row + col);
            const __nv_bfloat162* gb2 = reinterpret_cast<const __nv_bfloat162*>(&gr4);
            const __nv_bfloat162* ub2 = reinterpret_cast<const __nv_bfloat162*>(&ur4);
            const float2 gf01 = __bfloat1622float2(gb2[0]);
            const float2 gf23 = __bfloat1622float2(gb2[1]);
            const float2 uf01 = __bfloat1622float2(ub2[0]);
            const float2 uf23 = __bfloat1622float2(ub2[1]);
            const float gv[4] = {gf01.x, gf01.y, gf23.x, gf23.y};
            const float uv[4] = {uf01.x, uf01.y, uf23.x, uf23.y};

            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = fminf(gv[j], limit);
                const float u = fminf(fmaxf(uv[j], -limit), limit);
                const float sig = 1.0f / (1.0f + expf(-g));
                const __nv_bfloat16 h_bf = __float2bfloat16(((g * sig) * u) * rw);
                v[j] = __bfloat162float(h_bf);
            }

            if (q_in_w2_signs != nullptr) {
                const uint32_t sword = q_in_w2_signs[col >> 5];
                apply_sign_mask4(v, (sword >> (col & 31u)) & 0xFu);
            }
            warp_fwht128_f32x4(v, lane_id);

            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
            *reinterpret_cast<uint2*>(dst_rot + col) = make_uint2(
                f32x2_to_bf16x2_bits(v[0], v[1]),
                f32x2_to_bf16x2_bits(v[2], v[3])
            );
        }

        const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
        const float act_s2 = fmaxf(row_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
        if (threadIdx.x == 0u) {
            H_scale2[row_idx] = act_s2;
        }
        quantize_rotated_row_to_nvfp4(dst_rot, de, ds, act_s2, I_dim, warp_id, lane_id);
        __syncthreads();
    }
}

// 4. Unified 6-Pick FP32 Sum -> BF16 Output (`tok2row == nullptr` => contiguous decode `t*6 + k`).
//    Grid: `(ceil(H / 256), T, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void dsv41_fq4_sum_picks_bf16(
    const __nv_bfloat16* __restrict__ down_bf16,
    const int32_t*       __restrict__ tok2row,   // [T * 6] (nullable -> `t * 6 + k`)
    __nv_bfloat16*       __restrict__ out_bf16,  // [T, H]
    uint32_t H_dim,
    uint32_t T
) {
    const uint32_t tok = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= T || col >= H_dim) return;

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < dsv41_fq4::TOP_K; ++k) {
        const int32_t row = (tok2row != nullptr)
            ? tok2row[tok * dsv41_fq4::TOP_K + k]
            : static_cast<int32_t>(tok * dsv41_fq4::TOP_K + k);
        acc += __bfloat162float(down_bf16[static_cast<size_t>(row) * H_dim + col]);
    }
    out_bf16[static_cast<size_t>(tok) * H_dim + col] = __float2bfloat16(acc);
}
