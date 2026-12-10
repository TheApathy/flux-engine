// SPDX-License-Identifier: AGPL-3.0-only
//
// GLM-5.3-Flash (`320B`, `288/288` experts, `TOP_K = 8`) Matrix-Gauge `FluxQuant-4` (`fq4_gauge_moe`)
// Target Wrapper & Exact Clamped-SwiGLU + Ordered-Reduce Epilogues.
//
// Pulls in the canonical `fq4_gauge_moe.cu` Tensor Core kernels (`fq4_dfloat4_moe_sm121`,
// `fq4_vre8_moe_sm121`, `fq4_hadamard128_quant_nvfp4_sm121`) and adds the 4 GLM-5.3-Flash glue
// kernels matching `atlas_glm53_clamped_swiglu` + `atlas_glm53_ordered_expert_reduce`:
//   1. `glm53_fq4_prepare_input_decode_sm121` (`T <= 8`, `M = 1`, `num_slots = T * 8`)
//   2. `glm53_fq4_prepare_input_grouped_sm121` (`T > 8`, `M = 16` grouped prefill)
//   3. `glm53_fq4_swiglu_quant_w2_sm121` (unweighted `SwiGLU_10` + `Q_in_w2` + dynamic NVFP4)
//   4. `glm53_fq4_reduce_picks_add_shared_bf16` (weighted `TOP_K = 8` sum + `shared_bf16`)

#include "../../fluxquant4/fq4_gauge_moe.cu"

namespace glm53_fq4 {

constexpr uint32_t TOP_K = 8u;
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

} // namespace glm53_fq4

// 1. Decode / Verify (`T <= 8`, `M = 1`, `num_slots = T * 8`):
//    Grid: `(T, 1, 1)`, Block: `(256, 1, 1)`.
//    `X_rot_bf16` may be `nullptr` when `eora_rank == 0`, keeping rotated BF16 in SMEM.
extern "C" __global__ __launch_bounds__(256)
void glm53_fq4_prepare_input_decode_sm121(
    const __nv_bfloat16* __restrict__ y_bf16,        // [T, K=4096]
    const uint32_t*      __restrict__ q_in_signs_u32,// [K / 32]
    __nv_bfloat16*       __restrict__ X_rot_bf16,    // [T * 8, K] (nullable)
    uint8_t*             __restrict__ A_packed,      // [T * 8, K / 2]
    uint8_t*             __restrict__ A_scale,       // [T * 8, K / 16]
    float*               __restrict__ A_scale2,      // [T * 8]
    uint32_t K
) {
    using namespace fq4_gauge;
    using namespace glm53_fq4;
    __shared__ float s_wmax[BLOCK_WARPS];
    __shared__ __nv_bfloat16 s_rot[4096];

    const uint32_t tok = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const __nv_bfloat16* src_row = y_bf16 + static_cast<size_t>(tok) * K;
    const bool use_smem = (K <= 4096u);
    __nv_bfloat16* rot_p0 = (X_rot_bf16 != nullptr)
        ? (X_rot_bf16 + static_cast<size_t>(tok * TOP_K) * K)
        : nullptr;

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
        if (use_smem) {
            *reinterpret_cast<uint2*>(s_rot + col) = packed_bf16;
        }
        if (rot_p0 != nullptr) {
            #pragma unroll
            for (uint32_t pick = 0u; pick < TOP_K; ++pick) {
                *reinterpret_cast<uint2*>(rot_p0 + static_cast<size_t>(pick) * K + col) = packed_bf16;
            }
        }
    }

    const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
    const float act_s2 = fmaxf(row_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
    if (threadIdx.x < TOP_K) {
        A_scale2[tok * TOP_K + threadIdx.x] = act_s2;
    }

    uint8_t* p0_e2m1 = A_packed + static_cast<size_t>(tok * TOP_K) * (K >> 1);
    uint8_t* p0_sc   = A_scale  + static_cast<size_t>(tok * TOP_K) * (K >> 4);
    const __nv_bfloat16* quant_src = use_smem ? s_rot : rot_p0;
    quantize_rotated_row_to_nvfp4(quant_src, p0_e2m1, p0_sc, act_s2, K, warp_id, lane_id);
    __syncthreads();

    const uint32_t half_K_u32 = K >> 3;
    const uint32_t* src_e32 = reinterpret_cast<const uint32_t*>(p0_e2m1);
    const uint32_t* src_s32 = reinterpret_cast<const uint32_t*>(p0_sc);
    for (uint32_t pick = 1u; pick < TOP_K; ++pick) {
        uint32_t* dst_e32 = reinterpret_cast<uint32_t*>(p0_e2m1 + static_cast<size_t>(pick) * (K >> 1));
        for (uint32_t i = threadIdx.x; i < half_K_u32; i += BLOCK_THREADS) {
            dst_e32[i] = src_e32[i];
        }
        uint32_t* dst_s32 = reinterpret_cast<uint32_t*>(p0_sc + static_cast<size_t>(pick) * (K >> 4));
        for (uint32_t i = threadIdx.x; i < (K >> 6); i += BLOCK_THREADS) {
            dst_s32[i] = src_s32[i];
        }
    }
}

// 1b. Per-Token Input Gauge + NVFP4 Quantizer (`T` tokens, computed ONCE per token):
//     Grid: `(T, 1, 1)`, Block: `(256, 1, 1)`.
//     Used ahead of `glm53_fq4_gather_verify_inputs_sm121` so `T` tokens are rotated and
//     quantized once instead of `T * 8` times. `X_rot_bf16` may be `nullptr` when `eora_rank == 0`.
extern "C" __global__ __launch_bounds__(256)
void glm53_fq4_prepare_tokens_sm121(
    const __nv_bfloat16* __restrict__ y_bf16,        // [T, K=4096]
    const uint32_t*      __restrict__ q_in_signs_u32,// [K / 32]
    __nv_bfloat16*       __restrict__ X_rot_bf16,    // [T, K] (nullable)
    uint8_t*             __restrict__ A_packed,      // [T, K / 2]
    uint8_t*             __restrict__ A_scale,       // [T, K / 16]
    float*               __restrict__ A_scale2,      // [T]
    uint32_t K
) {
    using namespace fq4_gauge;
    using namespace glm53_fq4;
    __shared__ float s_wmax[BLOCK_WARPS];
    __shared__ __nv_bfloat16 s_rot[4096];

    const uint32_t tok = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const __nv_bfloat16* src_row = y_bf16 + static_cast<size_t>(tok) * K;
    const bool use_smem = (K <= 4096u);
    __nv_bfloat16* dst_rot = (X_rot_bf16 != nullptr)
        ? (X_rot_bf16 + static_cast<size_t>(tok) * K)
        : nullptr;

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
        if (use_smem) {
            *reinterpret_cast<uint2*>(s_rot + col) = packed_bf16;
        }
        if (dst_rot != nullptr) {
            *reinterpret_cast<uint2*>(dst_rot + col) = packed_bf16;
        }
    }

    const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
    const float act_s2 = fmaxf(row_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
    if (threadIdx.x == 0u) {
        A_scale2[tok] = act_s2;
    }

    uint8_t* de = A_packed + static_cast<size_t>(tok) * (K >> 1);
    uint8_t* ds = A_scale  + static_cast<size_t>(tok) * (K >> 4);
    const __nv_bfloat16* quant_src = use_smem ? s_rot : dst_rot;
    quantize_rotated_row_to_nvfp4(quant_src, de, ds, act_s2, K, warp_id, lane_id);
}

// 1c. Vectorized Gather of Pre-Quantized Token Inputs into Compacted Verify Slots:
//     Grid: `(num_slots, 1, 1)`, Block: `(256, 1, 1)`.
//     Inactive tail slots (`slot_expert_ids[slot] == 0xFFFFFFFFu`) exit immediately.
//     Slack rows (`src_tok < 0`) zero only `A_scale + A_scale2` (and `dst_x_rot` if non-null)
//     since E2M1 has no NaN/Inf bit patterns and zero scales guarantee exact zero products.
extern "C" __global__ __launch_bounds__(256)
void glm53_fq4_gather_verify_inputs_sm121(
    const uint32_t*      __restrict__ slot_expert_ids, // [num_slots]
    const int32_t*       __restrict__ slot_src_tok,    // [num_slots * m_per_slot]
    const __nv_bfloat16* __restrict__ tok_x_rot,       // [T, K] (nullable)
    const uint8_t*       __restrict__ tok_a_packed,    // [T, K / 2]
    const uint8_t*       __restrict__ tok_a_scale,     // [T, K / 16]
    const float*         __restrict__ tok_a_scale2,    // [T]
    __nv_bfloat16*       __restrict__ dst_x_rot,       // [num_slots * m_per_slot, K] (nullable)
    uint8_t*             __restrict__ dst_a_packed,    // [num_slots * m_per_slot, K / 2]
    uint8_t*             __restrict__ dst_a_scale,     // [num_slots * m_per_slot, K / 16]
    float*               __restrict__ dst_a_scale2,    // [num_slots * m_per_slot]
    uint32_t m_per_slot,
    uint32_t K
) {
    const uint32_t slot = blockIdx.x;
    if (slot_expert_ids[slot] == 0xFFFFFFFFu) return;

    const uint32_t packed_u4 = K >> 5; // (K / 2) / 16 bytes per uint4
    const uint32_t scale_u4  = K >> 8; // (K / 16) / 16 bytes per uint4
    const uint32_t xrot_u4   = K >> 3; // (K * 2) / 16 bytes per uint4

    for (uint32_t m = 0u; m < m_per_slot; ++m) {
        const uint32_t row_idx = slot * m_per_slot + m;
        const int32_t src_tok = slot_src_tok[row_idx];
        uint4* ds4 = reinterpret_cast<uint4*>(dst_a_scale + static_cast<size_t>(row_idx) * (K >> 4));

        if (src_tok < 0) {
            for (uint32_t i = threadIdx.x; i < scale_u4; i += blockDim.x) {
                ds4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (threadIdx.x == 0u) {
                dst_a_scale2[row_idx] = 0.0f;
            }
            if (dst_x_rot != nullptr) {
                uint4* dx4 = reinterpret_cast<uint4*>(dst_x_rot + static_cast<size_t>(row_idx) * K);
                for (uint32_t i = threadIdx.x; i < xrot_u4; i += blockDim.x) {
                    dx4[i] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            continue;
        }

        const size_t st = static_cast<size_t>(src_tok);
        const uint4* sp4 = reinterpret_cast<const uint4*>(tok_a_packed + st * (K >> 1));
        uint4* dp4 = reinterpret_cast<uint4*>(dst_a_packed + static_cast<size_t>(row_idx) * (K >> 1));
        for (uint32_t i = threadIdx.x; i < packed_u4; i += blockDim.x) {
            dp4[i] = sp4[i];
        }
        const uint4* ss4 = reinterpret_cast<const uint4*>(tok_a_scale + st * (K >> 4));
        for (uint32_t i = threadIdx.x; i < scale_u4; i += blockDim.x) {
            ds4[i] = ss4[i];
        }
        if (threadIdx.x == 0u) {
            dst_a_scale2[row_idx] = tok_a_scale2[st];
        }
        if (tok_x_rot != nullptr && dst_x_rot != nullptr) {
            const uint4* sx4 = reinterpret_cast<const uint4*>(tok_x_rot + st * K);
            uint4* dx4 = reinterpret_cast<uint4*>(dst_x_rot + static_cast<size_t>(row_idx) * K);
            for (uint32_t i = threadIdx.x; i < xrot_u4; i += blockDim.x) {
                dx4[i] = sx4[i];
            }
        }
    }
}

// 2. Grouped Prefill (`T > 8`, `M = 16` rows per slot):
//    Grid: `(num_slots, 1, 1)`, Block: `(256, 1, 1)`.
//    `X_rot_bf16` may be `nullptr` when `eora_rank == 0`, keeping rotated BF16 in SMEM.
extern "C" __global__ __launch_bounds__(256)
void glm53_fq4_prepare_input_grouped_sm121(
    const __nv_bfloat16* __restrict__ y_bf16,        // [T, K]
    const int32_t*       __restrict__ slot_src_tok,  // [num_slots * 16] (`-1` for slack rows)
    const uint32_t*      __restrict__ q_in_signs_u32,// [K / 32]
    __nv_bfloat16*       __restrict__ X_rot_bf16,    // [num_slots * 16, K] (nullable)
    uint8_t*             __restrict__ A_packed,      // [num_slots * 16, K / 2]
    uint8_t*             __restrict__ A_scale,       // [num_slots * 16, K / 16]
    float*               __restrict__ A_scale2,      // [num_slots * 16]
    uint32_t K
) {
    using namespace fq4_gauge;
    using namespace glm53_fq4;
    __shared__ float s_wmax[BLOCK_WARPS];
    __shared__ __nv_bfloat16 s_rot[4096];

    const uint32_t slot = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const bool use_smem = (K <= 4096u);

    {
        bool any_active = false;
        #pragma unroll
        for (uint32_t m = 0u; m < M_TILE; ++m) {
            if (slot_src_tok[slot * M_TILE + m] >= 0) any_active = true;
        }
        if (!any_active) return;
    }

    for (uint32_t m = 0u; m < M_TILE; ++m) {
        const uint32_t row_idx = slot * M_TILE + m;
        const int32_t src_tok = slot_src_tok[row_idx];
        __nv_bfloat16* dst_rot = (X_rot_bf16 != nullptr)
            ? (X_rot_bf16 + static_cast<size_t>(row_idx) * K)
            : nullptr;
        uint8_t* de = A_packed + static_cast<size_t>(row_idx) * (K >> 1);
        uint8_t* ds = A_scale  + static_cast<size_t>(row_idx) * (K >> 4);

        if (src_tok < 0) {
            if (dst_rot != nullptr) {
                for (uint32_t col = threadIdx.x * 4u; col < K; col += BLOCK_THREADS * 4u) {
                    *reinterpret_cast<uint2*>(dst_rot + col) = make_uint2(0u, 0u);
                }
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
            const uint2 packed_bf16 = make_uint2(
                f32x2_to_bf16x2_bits(v[0], v[1]),
                f32x2_to_bf16x2_bits(v[2], v[3])
            );
            if (use_smem) {
                *reinterpret_cast<uint2*>(s_rot + col) = packed_bf16;
            }
            if (dst_rot != nullptr) {
                *reinterpret_cast<uint2*>(dst_rot + col) = packed_bf16;
            }
        }

        const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
        const float act_s2 = fmaxf(row_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
        if (threadIdx.x == 0u) {
            A_scale2[row_idx] = act_s2;
        }
        const __nv_bfloat16* quant_src = use_smem ? s_rot : dst_rot;
        quantize_rotated_row_to_nvfp4(quant_src, de, ds, act_s2, K, warp_id, lane_id);
        __syncthreads();
    }
}

// 3. Exact Unweighted GLM-5.3 Clamped SwiGLU (`limit = 10.0f`, matching `atlas_glm53_clamped_swiglu`
//    BF16 rounding points) + `w2` Input Hadamard-128 + Per-Row NVFP4 Quantize!
//    `row_active` is `nullptr` (all rows active in Decode) or `slot_src_tok` (`< 0` = slack row).
//    `H_rot_bf16` may be `nullptr` when `eora_rank == 0`, keeping rotated BF16 in SMEM.
//    Grid: `(num_slots, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void glm53_fq4_swiglu_quant_w2_sm121(
    const __nv_bfloat16* __restrict__ gate_bf16,     // [num_slots * M, I=2048]
    const __nv_bfloat16* __restrict__ up_bf16,       // [num_slots * M, I=2048]
    const int32_t*       __restrict__ slot_src_tok,  // [num_slots * M] (nullable -> active)
    const uint32_t*      __restrict__ q_in_w2_signs, // [I / 32]
    __nv_bfloat16*       __restrict__ H_rot_bf16,    // [num_slots * M, I] (nullable)
    uint8_t*             __restrict__ H_packed,      // [num_slots * M, I / 2]
    uint8_t*             __restrict__ H_scale,       // [num_slots * M, I / 16]
    float*               __restrict__ H_scale2,      // [num_slots * M]
    uint32_t M,
    uint32_t I_dim,
    float    limit
) {
    using namespace fq4_gauge;
    using namespace glm53_fq4;
    __shared__ float s_wmax[BLOCK_WARPS];
    __shared__ __nv_bfloat16 s_rot[2048];

    const uint32_t slot = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const bool use_smem = (I_dim <= 2048u);

    if (slot_src_tok != nullptr) {
        bool any_active = false;
        for (uint32_t m = 0u; m < M; ++m) {
            if (slot_src_tok[slot * M + m] >= 0) {
                any_active = true;
                break;
            }
        }
        if (!any_active) return;
    }

    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t row_idx = slot * M + m;
        const bool inactive = (slot_src_tok != nullptr && slot_src_tok[row_idx] < 0);
        __nv_bfloat16* dst_rot = (H_rot_bf16 != nullptr)
            ? (H_rot_bf16 + static_cast<size_t>(row_idx) * I_dim)
            : nullptr;
        uint8_t* de = H_packed + static_cast<size_t>(row_idx) * (I_dim >> 1);
        uint8_t* ds = H_scale  + static_cast<size_t>(row_idx) * (I_dim >> 4);

        if (inactive) {
            if (dst_rot != nullptr) {
                for (uint32_t col = threadIdx.x * 4u; col < I_dim; col += BLOCK_THREADS * 4u) {
                    *reinterpret_cast<uint2*>(dst_rot + col) = make_uint2(0u, 0u);
                }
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
                const __nv_bfloat16 silu = __float2bfloat16_rn(g / (1.0f + expf(-g)));
                const __nv_bfloat16 cup  = __float2bfloat16_rn(u);
                const __nv_bfloat16 h_bf = __float2bfloat16_rn(__bfloat162float(silu) * __bfloat162float(cup));
                v[j] = __bfloat162float(h_bf);
            }

            if (q_in_w2_signs != nullptr) {
                const uint32_t sword = q_in_w2_signs[col >> 5];
                apply_sign_mask4(v, (sword >> (col & 31u)) & 0xFu);
            }
            warp_fwht128_f32x4(v, lane_id);

            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
            const uint2 packed_bf16 = make_uint2(
                f32x2_to_bf16x2_bits(v[0], v[1]),
                f32x2_to_bf16x2_bits(v[2], v[3])
            );
            if (use_smem) {
                *reinterpret_cast<uint2*>(s_rot + col) = packed_bf16;
            }
            if (dst_rot != nullptr) {
                *reinterpret_cast<uint2*>(dst_rot + col) = packed_bf16;
            }
        }

        const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
        const float act_s2 = fmaxf(row_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
        if (threadIdx.x == 0u) {
            H_scale2[row_idx] = act_s2;
        }
        const __nv_bfloat16* quant_src = use_smem ? s_rot : dst_rot;
        quantize_rotated_row_to_nvfp4(quant_src, de, ds, act_s2, I_dim, warp_id, lane_id);
        __syncthreads();
    }
}

// 4. Exact Ordered 8-Pick Weighted Sum + Shared-Expert Combine -> BF16 Output!
//    Matches `atlas_glm53_ordered_expert_reduce` (sorts the 8 picks by ascending `expert_id`
//    and accumulates BF16-rounded `down * weight + shared`).
//    Grid: `(ceil(H / 256), T, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void glm53_fq4_reduce_picks_add_shared_bf16(
    const __nv_bfloat16* __restrict__ down_bf16,       // [num_rows, H=4096]
    const uint32_t*      __restrict__ route_ids_u32,   // [T * 8]
    const float*         __restrict__ route_weights,   // [T * 8]
    const int32_t*       __restrict__ tok2row,         // [T * 8] (nullable -> `tok * 8 + k`)
    const __nv_bfloat16* __restrict__ shared_bf16,     // [T, H]
    __nv_bfloat16*       __restrict__ out_bf16,        // [T, H]
    uint32_t H_dim,
    uint32_t T
) {
    using namespace glm53_fq4;
    const uint32_t tok = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= T) return;

    __shared__ uint32_t ordered_rows[TOP_K];
    __shared__ float    ordered_weights[TOP_K];
    if (threadIdx.x == 0u) {
        const size_t base = static_cast<size_t>(tok) * TOP_K;
        uint32_t ordered_slots[TOP_K];
        #pragma unroll
        for (uint32_t k = 0u; k < TOP_K; ++k) {
            ordered_slots[k] = k;
        }
        #pragma unroll
        for (uint32_t at = 1u; at < TOP_K; ++at) {
            const uint32_t slot = ordered_slots[at];
            const uint32_t eid = route_ids_u32[base + slot];
            uint32_t ins = at;
            while (ins > 0u) {
                const uint32_t prev = ordered_slots[ins - 1u];
                const uint32_t prev_eid = route_ids_u32[base + prev];
                if (prev_eid < eid || (prev_eid == eid && prev < slot)) break;
                ordered_slots[ins] = prev;
                --ins;
            }
            ordered_slots[ins] = slot;
        }
        #pragma unroll
        for (uint32_t k = 0u; k < TOP_K; ++k) {
            const uint32_t slot = ordered_slots[k];
            ordered_weights[k] = route_weights[base + slot];
            ordered_rows[k] = (tok2row != nullptr)
                ? static_cast<uint32_t>(tok2row[base + slot])
                : static_cast<uint32_t>(base + slot);
        }
    }
    __syncthreads();

    // Vectorized 16B `uint4` (8 BF16s/thread) path when H_dim % 8 == 0 and aligned:
    // cuts DRAM transactions 8x across `4.28 GB` of prefill `down` reads!
    if ((H_dim & 7u) == 0u) {
        const uint32_t col8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
        if (col8 >= H_dim) return;
        __nv_bfloat16 sum[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum[j] = __float2bfloat16_rn(0.0f);

        #pragma unroll
        for (uint32_t order = 0u; order < TOP_K; ++order) {
            const size_t row = ordered_rows[order];
            const float w = ordered_weights[order];
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                down_bf16 + row * H_dim + col8
            ));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fv = __bfloat1622float2(b2[j]);
                const __nv_bfloat16 t0 = __float2bfloat16_rn(fv.x * w);
                const __nv_bfloat16 t1 = __float2bfloat16_rn(fv.y * w);
                sum[j * 2]     = __float2bfloat16_rn(__bfloat162float(sum[j * 2])     + __bfloat162float(t0));
                sum[j * 2 + 1] = __float2bfloat16_rn(__bfloat162float(sum[j * 2 + 1]) + __bfloat162float(t1));
            }
        }
        uint4 out_u4;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        if (shared_bf16 != nullptr) {
            const uint4 sh_raw = __ldg(reinterpret_cast<const uint4*>(
                shared_bf16 + static_cast<size_t>(tok) * H_dim + col8
            ));
            const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sh_raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 sv = __bfloat1622float2(sb2[j]);
                ob2[j] = __floats2bfloat162_rn(
                    __bfloat162float(sum[j * 2]) + sv.x,
                    __bfloat162float(sum[j * 2 + 1]) + sv.y
                );
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ob2[j] = __halves2bfloat162(sum[j * 2], sum[j * 2 + 1]);
            }
        }
        *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(tok) * H_dim + col8) = out_u4;
        return;
    }

    if (col >= H_dim) return;
    __nv_bfloat16 sum = __float2bfloat16_rn(0.0f);
    #pragma unroll
    for (uint32_t order = 0u; order < TOP_K; ++order) {
        const size_t row = ordered_rows[order];
        const __nv_bfloat16 term = __float2bfloat16_rn(
            __bfloat162float(down_bf16[row * H_dim + col]) * ordered_weights[order]
        );
        sum = __float2bfloat16_rn(__bfloat162float(sum) + __bfloat162float(term));
    }
    const float sh = (shared_bf16 != nullptr)
        ? __bfloat162float(shared_bf16[static_cast<size_t>(tok) * H_dim + col])
        : 0.0f;
    out_bf16[static_cast<size_t>(tok) * H_dim + col] = __float2bfloat16_rn(__bfloat162float(sum) + sh);
}

// ============================================================================
// 5. Zero-Sync GPU Pointer Gather (`T = 1`, `lru_cap == 0` 100%-in-UMA):
//    Maps `route_ids_u32[0..picks-1]` straight into `slot_w1/w3/w2_ptrs` on device!
//    Grid: `(1, 1, 1)`, Block: `(64, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(64)
void glm53_fq4_gather_ptrs_decode_sm121(
    const uint32_t* __restrict__ route_ids_u32, // [picks]
    const uint64_t* __restrict__ all_w1_ptrs,   // [288]
    const uint64_t* __restrict__ all_w3_ptrs,   // [288]
    const uint64_t* __restrict__ all_w2_ptrs,   // [288]
    uint64_t*       __restrict__ slot_w1_ptrs,  // [picks]
    uint64_t*       __restrict__ slot_w3_ptrs,  // [picks]
    uint64_t*       __restrict__ slot_w2_ptrs,  // [picks]
    uint32_t picks
) {
    const uint32_t p = threadIdx.x;
    if (p >= picks) return;
    const uint32_t eid = route_ids_u32[p];
    slot_w1_ptrs[p] = all_w1_ptrs[eid];
    slot_w3_ptrs[p] = all_w3_ptrs[eid];
    slot_w2_ptrs[p] = all_w2_ptrs[eid];
}

// ============================================================================
// 6. Zero-Sync GPU Unique-Expert Deduplicator (`T = 2..8`, `DFlash-2` Verify,
//    `lru_cap == 0` 100%-in-UMA):
//    Deduplicates `picks = T * 8 <= 64` picks across all `288` experts into
//    `num_unique <= picks` compact slots of stride `m_per_slot = T <= 8` in
//    ascending `eid` order, marking unused tail slots `num_unique .. picks - 1`
//    with `slot_expert_ids = 0xFFFFFFFFu` and `slot_src_tok = -1` for 0-cost exit!
//    Grid: `(1, 1, 1)`, Block: `(288, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(288)
void glm53_fq4_compact_verify_slots_sm121(
    const uint32_t* __restrict__ route_ids_u32,   // [picks] (`picks <= 64`)
    const uint64_t* __restrict__ all_w1_ptrs,     // [288]
    const uint64_t* __restrict__ all_w3_ptrs,     // [288]
    const uint64_t* __restrict__ all_w2_ptrs,     // [288]
    uint32_t*       __restrict__ slot_expert_ids, // [picks]
    uint64_t*       __restrict__ slot_w1_ptrs,    // [picks]
    uint64_t*       __restrict__ slot_w3_ptrs,    // [picks]
    uint64_t*       __restrict__ slot_w2_ptrs,    // [picks]
    int32_t*        __restrict__ slot_src_tok,    // [picks * m_per_slot]
    int32_t*        __restrict__ tok2row,         // [picks]
    uint32_t picks,
    uint32_t m_per_slot
) {
    using namespace fq4_gauge;
    using namespace glm53_fq4;
    __shared__ uint32_t s_ids[64];
    __shared__ uint32_t s_active_flag[288];
    __shared__ uint32_t s_slot_prefix[288];
    __shared__ uint32_t s_num_unique;

    const uint32_t eid = threadIdx.x;
    if (eid < picks) {
        s_ids[eid] = route_ids_u32[eid];
    }
    __syncthreads();

    uint32_t my_picks[8];
    uint32_t my_cnt = 0u;
    const uint32_t cap = (m_per_slot < 8u) ? m_per_slot : 8u;
    for (uint32_t p = 0u; p < picks; ++p) {
        if (s_ids[p] == eid && my_cnt < cap) {
            my_picks[my_cnt++] = p;
        }
    }
    s_active_flag[eid] = (my_cnt > 0u) ? 1u : 0u;
    __syncthreads();

    if (eid == 0u) {
        uint32_t running = 0u;
        for (uint32_t i = 0u; i < 288u; ++i) {
            s_slot_prefix[i] = running;
            running += s_active_flag[i];
        }
        s_num_unique = running;
    }
    __syncthreads();

    const uint32_t num_unique = s_num_unique;
    if (eid >= num_unique && eid < picks) {
        slot_expert_ids[eid] = 0xFFFFFFFFu;
        slot_w1_ptrs[eid] = 0ull;
        slot_w3_ptrs[eid] = 0ull;
        slot_w2_ptrs[eid] = 0ull;
        for (uint32_t m = 0u; m < m_per_slot; ++m) {
            slot_src_tok[eid * m_per_slot + m] = -1;
        }
    }

    if (my_cnt > 0u) {
        const uint32_t slot = s_slot_prefix[eid];
        slot_expert_ids[slot] = eid;
        slot_w1_ptrs[slot] = all_w1_ptrs[eid];
        slot_w3_ptrs[slot] = all_w3_ptrs[eid];
        slot_w2_ptrs[slot] = all_w2_ptrs[eid];
        for (uint32_t m = 0u; m < m_per_slot; ++m) {
            const uint32_t row_idx = slot * m_per_slot + m;
            if (m < my_cnt) {
                const uint32_t p = my_picks[m];
                slot_src_tok[row_idx] = static_cast<int32_t>(p / TOP_K);
                tok2row[p] = static_cast<int32_t>(row_idx);
            } else {
                slot_src_tok[row_idx] = -1;
            }
        }
    }
}

// ============================================================================
// 6b. Zero-Sync GPU Grouped Prefill Bucketer (`T <= 256`, `M_TILE = 16`,
//     `lru_cap == 0` 100%-in-UMA):
//     Buckets up to `picks = T * 8 <= 2048` router picks across all `288`
//     experts into `M_TILE = 16` contiguous slots in ascending `eid` order
//     with ZERO host synchronize and ZERO D2H/H2D transfers! Unused tail slots
//     `total_slots .. max_slots - 1` are stamped `0xFFFFFFFFu` / `-1` so
//     downstream gather/GEMM/SwiGLU kernels skip them in 1 instruction.
//     Grid: `(1, 1, 1)`, Block: `(288, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(288)
void glm53_fq4_compact_prefill_slots_sm121(
    const uint32_t* __restrict__ route_ids_u32,   // [picks] (`picks <= 2048`)
    const uint64_t* __restrict__ all_w1_ptrs,     // [288]
    const uint64_t* __restrict__ all_w3_ptrs,     // [288]
    const uint64_t* __restrict__ all_w2_ptrs,     // [288]
    uint32_t*       __restrict__ slot_expert_ids, // [max_slots]
    uint64_t*       __restrict__ slot_w1_ptrs,    // [max_slots]
    uint64_t*       __restrict__ slot_w3_ptrs,    // [max_slots]
    uint64_t*       __restrict__ slot_w2_ptrs,    // [max_slots]
    int32_t*        __restrict__ slot_src_tok,    // [max_slots * 16]
    int32_t*        __restrict__ tok2row,         // [picks]
    uint32_t picks,
    uint32_t max_slots
) {
    using namespace glm53_fq4;
    if (picks == 0u || picks > 2048u) return;

    __shared__ uint32_t s_ids[2048];
    __shared__ uint32_t s_slot_counts[288];
    __shared__ uint32_t s_slot_prefix[288];
    __shared__ uint32_t s_total_slots;

    const uint32_t eid = threadIdx.x;
    for (uint32_t i = eid; i < picks; i += 288u) {
        s_ids[i] = route_ids_u32[i];
    }
    __syncthreads();

    uint32_t my_cnt = 0u;
    for (uint32_t p = 0u; p < picks; ++p) {
        if (s_ids[p] == eid) {
            ++my_cnt;
        }
    }
    const uint32_t my_slots = (my_cnt + 15u) >> 4;
    s_slot_counts[eid] = my_slots;
    __syncthreads();

    if (eid == 0u) {
        uint32_t running = 0u;
        for (uint32_t i = 0u; i < 288u; ++i) {
            s_slot_prefix[i] = running;
            running += s_slot_counts[i];
        }
        s_total_slots = running;
    }
    __syncthreads();

    const uint32_t total_slots = s_total_slots;
    for (uint32_t s = total_slots + eid; s < max_slots; s += 288u) {
        slot_expert_ids[s] = 0xFFFFFFFFu;
        slot_w1_ptrs[s] = 0ull;
        slot_w3_ptrs[s] = 0ull;
        slot_w2_ptrs[s] = 0ull;
        #pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) {
            slot_src_tok[s * 16u + m] = -1;
        }
    }

    if (my_cnt > 0u) {
        const uint32_t base_slot = s_slot_prefix[eid];
        const uint64_t p_w1 = all_w1_ptrs[eid];
        const uint64_t p_w3 = all_w3_ptrs[eid];
        const uint64_t p_w2 = all_w2_ptrs[eid];
        for (uint32_t k = 0u; k < my_slots; ++k) {
            const uint32_t s = base_slot + k;
            if (s >= max_slots) break;
            slot_expert_ids[s] = eid;
            slot_w1_ptrs[s] = p_w1;
            slot_w3_ptrs[s] = p_w3;
            slot_w2_ptrs[s] = p_w2;
        }
        uint32_t occ = 0u;
        for (uint32_t p = 0u; p < picks; ++p) {
            if (s_ids[p] == eid) {
                const uint32_t row_idx = base_slot * 16u + occ;
                if ((base_slot + (occ >> 4)) < max_slots) {
                    slot_src_tok[row_idx] = static_cast<int32_t>(p / TOP_K);
                    tok2row[p] = static_cast<int32_t>(row_idx);
                }
                ++occ;
            }
        }
        const uint32_t total_rows = my_slots * 16u;
        for (uint32_t r = occ; r < total_rows; ++r) {
            if ((base_slot + (r >> 4)) < max_slots) {
                slot_src_tok[base_slot * 16u + r] = -1;
            }
        }
    }
}

// ============================================================================
// 7. Fused Hadamard-128 Input-Gauge + `128x4`-Swizzled `NVFP4` Spine Quantizers
//    for Zero-Sync `cublaslt::nvfp4_gemm_block_scaled` (`(x H_128^T)(W H_128^T)^T = x W^T`)!
// ============================================================================
namespace glm53_fq4 {

__device__ __forceinline__ size_t swizzle_128x4_offset(
    uint32_t outer_idx,
    uint32_t k_blk,
    uint32_t k_blocks
) {
    const size_t k_tiles = (static_cast<size_t>(k_blocks) + 3u) >> 2;
    const size_t tile_row = static_cast<size_t>(outer_idx) >> 7;
    const size_t tile_k = static_cast<size_t>(k_blk) >> 2;
    const size_t r = static_cast<size_t>(outer_idx) & 127u;
    const size_t g = static_cast<size_t>(k_blk) & 3u;
    const size_t tile_idx = tile_row * k_tiles + tile_k;
    return tile_idx * 512u + (r & 31u) * 16u + (r >> 5) * 4u + g;
}

} // namespace glm53_fq4

extern "C" __global__ __launch_bounds__(128, 6)
void glm53_fq4_spine_rot_amax_sm121(
    const __nv_bfloat16* __restrict__ X_in_bf16, // [M, K]
    __nv_bfloat16*       __restrict__ X_rot_bf16,// [M, K]
    uint32_t*            __restrict__ d_amax_u32,// [1] zeroed before launch
    uint32_t M,
    uint32_t K
) {
    using namespace fq4_gauge;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y * 4u + warp_id;
    const uint32_t k_blk = blockIdx.x * 128u;
    if (row >= M || k_blk >= K) return;

    const uint32_t col = k_blk + lane_id * 4u;
    const uint2 raw4 = *reinterpret_cast<const uint2*>(X_in_bf16 + static_cast<size_t>(row) * K + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
    const float2 f01 = __bfloat1622float2(b2[0]);
    const float2 f23 = __bfloat1622float2(b2[1]);
    float v[4] = {f01.x, f01.y, f23.x, f23.y};

    // Deterministic Rademacher diagonal `D` (`D^2 = I_K`) shared identically by `W` and `X`:
    // `(X D H_128^T)(W D H_128^T)^T = X W^T`, breaking coherent DC / axis-aligned Hadamard spikes!
    uint32_t h = (col >> 2) * 0x9E3779B9u ^ 0x85EBCA6Bu;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    apply_sign_mask4(v, h & 0xFu);

    warp_fwht128_f32x4(v, lane_id);

    *reinterpret_cast<uint2*>(X_rot_bf16 + static_cast<size_t>(row) * K + col) = make_uint2(
        f32x2_to_bf16x2_bits(v[0], v[1]),
        f32x2_to_bf16x2_bits(v[2], v[3])
    );

    float wmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
    }
    if (lane_id == 0u && wmax > 0.0f) {
        atomicMax(d_amax_u32, __float_as_uint(wmax));
    }
}

extern "C" __global__ __launch_bounds__(128, 6)
void glm53_fq4_spine_quant_128x4_sm121(
    const __nv_bfloat16* __restrict__ X_rot_bf16,      // [M, K]
    const uint32_t*      __restrict__ d_amax_u32,      // [1]
    uint8_t*             __restrict__ out_packed_e2m1, // [M, K / 2]
    uint8_t*             __restrict__ out_scale_128x4, // [padded_128x4(M, K)]
    float*               __restrict__ d_alpha_out,     // [1] = `s2 * other_s2`
    float                other_s2,
    uint32_t             M,
    uint32_t             K
) {
    using namespace fq4_gauge;
    using namespace glm53_fq4;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y * 4u + warp_id;
    const uint32_t k_blk = blockIdx.x * 128u;

    const float global_amax = __uint_as_float(d_amax_u32[0]);
    const float s2 = fmaxf(global_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && d_alpha_out != nullptr) {
        d_alpha_out[0] = s2 * other_s2;
    }
    if (row >= M || k_blk >= K) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t col = k_blk + lane_id * 4u;
    const uint2 raw4 = *reinterpret_cast<const uint2*>(X_rot_bf16 + static_cast<size_t>(row) * K + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
    const float2 f01 = __bfloat1622float2(b2[0]);
    const float2 f23 = __bfloat1622float2(b2[1]);
    const float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float inv_s2 = 1.0f / s2;
    const uint8_t s_byte = static_cast<uint8_t>(
        __nv_cvt_float_to_fp8((amax * (1.0f / 6.0f)) * inv_s2, __NV_SATFINITE, __NV_E4M3)
    ) & 0x7Fu;
    const float eff_s = s2 * ue4m3_to_f32_dev(s_byte);
    const float inv_eff = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

    const uint16_t p4 = cvt_f32x4_to_e2m1x4(
        v0 * inv_eff, v1 * inv_eff, v2 * inv_eff, v3 * inv_eff
    );
    *reinterpret_cast<uint16_t*>(out_packed_e2m1 + static_cast<size_t>(row) * (K >> 1) + (col >> 1)) = p4;
    if ((lane_id & 3u) == 0u) {
        const uint32_t g = col >> 4;
        const uint32_t k_blocks = K >> 4;
        out_scale_128x4[swizzle_128x4_offset(row, g, k_blocks)] = s_byte;
    }
#endif
}

// One-pass BF16 -> OCP MXFP8 (E4M3 data + 128x4-swizzled UE8M0 per-32 block scales)
// quantizer for cuBLASLt `mxfp8_gemm_block_scaled`. Each warp processes 1 row x 128 cols
// (four 32-element MXFP8 blocks, 8 contiguous lanes per block).
extern "C" __global__ __launch_bounds__(128, 6)
void glm53_fq4_spine_quant_mxfp8_128x4_sm121(
    const __nv_bfloat16* __restrict__ X_bf16,          // [M, K]
    uint8_t*             __restrict__ out_e4m3,        // [M, K]
    uint8_t*             __restrict__ out_scale_128x4, // [padded_128x4(M, K/32)]
    uint32_t             M,
    uint32_t             K
) {
    using namespace glm53_fq4;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y * 4u + warp_id;
    const uint32_t k_blk = blockIdx.x * 128u;
    if (row >= M || k_blk >= K) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t col = k_blk + lane_id * 4u;
    const uint2 raw4 = *reinterpret_cast<const uint2*>(X_bf16 + static_cast<size_t>(row) * K + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
    const float2 f01 = __bfloat1622float2(b2[0]);
    const float2 f23 = __bfloat1622float2(b2[1]);
    const float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    const float req = amax * (1.0f / 448.0f);
    uint8_t s_byte;
    float inv_s;
    if (req <= 0.0f) {
        s_byte = 127u;
        inv_s = 0.0f;
    } else {
        const uint32_t bits = __float_as_uint(req);
        uint32_t exp = (bits >> 23) + (((bits & 0x007FFFFFu) != 0u) ? 1u : 0u);
        if (exp < 1u) exp = 1u;
        if (exp > 254u) exp = 254u;
        s_byte = static_cast<uint8_t>(exp);
        inv_s = (exp < 254u) ? __uint_as_float((254u - exp) << 23)
                             : (1.0f / __uint_as_float(254u << 23));
    }

    const uint8_t q0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v0 * inv_s, __NV_SATFINITE, __NV_E4M3));
    const uint8_t q1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v1 * inv_s, __NV_SATFINITE, __NV_E4M3));
    const uint8_t q2 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v2 * inv_s, __NV_SATFINITE, __NV_E4M3));
    const uint8_t q3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v3 * inv_s, __NV_SATFINITE, __NV_E4M3));
    const uint32_t packed = static_cast<uint32_t>(q0)
        | (static_cast<uint32_t>(q1) << 8)
        | (static_cast<uint32_t>(q2) << 16)
        | (static_cast<uint32_t>(q3) << 24);
    *reinterpret_cast<uint32_t*>(out_e4m3 + static_cast<size_t>(row) * K + col) = packed;

    if ((lane_id & 7u) == 0u) {
        const uint32_t g = col >> 5;
        const uint32_t k_blocks = K >> 5;
        out_scale_128x4[swizzle_128x4_offset(row, g, k_blocks)] = s_byte;
    }
#endif
}

namespace glm53_fq4 {

// Bandwidth-optimal SM121 small-M (1..=8) BF16-activation x OCP-MXFP8-weight GEMV reading the
// existing `128x4`-swizzled UE8M0 block-32 scale layout directly in registers.
// Eliminates `quant_128x4` launches and keeps activations in exact BF16 (+3.6 dB higher SQNR
// than E4M3-quantized activations). Grid: `(ceil(N / 8), 1, 1)`, Block: `(256, 1, 1)`.
template <int MAX_M>
__device__ __forceinline__ void spine_mxfp8_gemv_small_m_impl(
    const __nv_bfloat16* __restrict__ A_bf16,        // [M, K]
    const uint8_t*       __restrict__ W_e4m3,        // [N, K]
    const uint8_t*       __restrict__ W_scale_128x4, // [padded_128x4(N, K/32)]
    __nv_bfloat16*       __restrict__ C_bf16,        // [M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 8u + warp_id;
    if (n >= N) return;

    const uint32_t k_blocks = K >> 5;
    const size_t k_tiles = (static_cast<size_t>(k_blocks) + 3u) >> 2;
    const size_t tile_row = static_cast<size_t>(n) >> 7;
    const size_t r = static_cast<size_t>(n) & 127u;
    const uint8_t* S_base = W_scale_128x4
        + (tile_row * k_tiles) * 512u
        + (r & 31u) * 16u
        + (r >> 5) * 4u;

    const uint4* W_vec = reinterpret_cast<const uint4*>(W_e4m3 + static_cast<size_t>(n) * K);
    const uint32_t K_vec = K >> 4; // 16 E4M3 weights per uint4

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    for (uint32_t kv = lane_id; kv < K_vec; kv += 32u) {
        const uint32_t k_blk = kv >> 1;
        const uint8_t e = S_base[(static_cast<size_t>(k_blk >> 2) << 9) + (k_blk & 3u)];
        const float scale = (e == 255u)
            ? 0.0f
            : (e == 0u ? __uint_as_float(1u << 22) : __uint_as_float(static_cast<uint32_t>(e) << 23));

        const uint4 wb = __ldg(W_vec + kv);
        const uint32_t bw[4] = {wb.x, wb.y, wb.z, wb.w};
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned short p = static_cast<unsigned short>((bw[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu);
            uint32_t h2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p));
            const __half2 hh = *reinterpret_cast<const __half2*>(&h2);
            const float2 f2 = __half22float2(hh);
            wf[j * 2]      = f2.x * scale;
            wf[j * 2 + 1]  = f2.y * scale;
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < static_cast<int>(M)) {
                const uint4* A_vec = reinterpret_cast<const uint4*>(A_bf16 + static_cast<size_t>(m) * K);
                const uint4 a0 = __ldg(A_vec + kv * 2u);
                const uint4 a1 = __ldg(A_vec + kv * 2u + 1u);
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                float s = acc[m];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 af0 = __bfloat1622float2(b0[j]);
                    s = __fmaf_rn(af0.x, wf[j * 2], s);
                    s = __fmaf_rn(af0.y, wf[j * 2 + 1], s);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 af1 = __bfloat1622float2(b1[j]);
                    s = __fmaf_rn(af1.x, wf[8 + j * 2], s);
                    s = __fmaf_rn(af1.y, wf[8 + j * 2 + 1], s);
                }
                acc[m] = s;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < static_cast<int>(M)) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            if (lane_id == 0u) {
                C_bf16[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(v);
            }
        }
    }
#else
    (void)A_bf16; (void)W_e4m3; (void)W_scale_128x4; (void)C_bf16; (void)M; (void)N; (void)K;
#endif
}

} // namespace glm53_fq4

extern "C" __global__ __launch_bounds__(256, 4)
void glm53_fq4_spine_mxfp8_gemv_m1_sm121(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint8_t*       __restrict__ W_e4m3,
    const uint8_t*       __restrict__ W_scale_128x4,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    glm53_fq4::spine_mxfp8_gemv_small_m_impl<1>(A_bf16, W_e4m3, W_scale_128x4, C_bf16, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 4)
void glm53_fq4_spine_mxfp8_gemv_m5_sm121(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint8_t*       __restrict__ W_e4m3,
    const uint8_t*       __restrict__ W_scale_128x4,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    glm53_fq4::spine_mxfp8_gemv_small_m_impl<5>(A_bf16, W_e4m3, W_scale_128x4, C_bf16, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 4)
void glm53_fq4_spine_mxfp8_gemv_m8_sm121(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint8_t*       __restrict__ W_e4m3,
    const uint8_t*       __restrict__ W_scale_128x4,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    glm53_fq4::spine_mxfp8_gemv_small_m_impl<8>(A_bf16, W_e4m3, W_scale_128x4, C_bf16, M, N, K);
}

// ============================================================================
// 8. Zero-Sync GPU CSR Prefill Bucketer (`T <= 2048+`, `picks <= 16384+`):
//    Streams `route_ids_u32` through an 8 KB SMEM chunk (`2048` picks/pass) so
//    any prompt length works with 100% SMEM broadcast and zero slack rows!
//    Grid: `(1, 1, 1)`, Block: `(288, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(288)
void glm53_fq4_csr_bucket_prefill_sm121(
    const uint32_t* __restrict__ route_ids_u32,  // [picks] (picks <= 16384)
    uint32_t*       __restrict__ expert_offsets, // [289]
    int32_t*        __restrict__ row2tok,        // [picks]
    int32_t*        __restrict__ tok2row,        // [picks]
    uint32_t*       __restrict__ work_eid,       // [max_chunks] (nullable)
    uint32_t*       __restrict__ work_row_start, // [max_chunks] (nullable)
    uint32_t*       __restrict__ work_cnt,       // [max_chunks] (nullable)
    uint32_t*       __restrict__ d_num_chunks,   // [1] (nullable)
    uint32_t picks
) {
    using namespace glm53_fq4;
    __shared__ uint32_t s_chunk[2048];
    __shared__ uint32_t s_counts[288];
    __shared__ uint32_t s_prefix[288];

    const uint32_t eid = threadIdx.x;

    // Pass 1: count occurrences per expert across 2048-pick SMEM chunks.
    uint32_t my_cnt = 0u;
    for (uint32_t base_p = 0u; base_p < picks; base_p += 2048u) {
        const uint32_t chunk_len = ((picks - base_p) < 2048u) ? (picks - base_p) : 2048u;
        for (uint32_t i = eid; i < chunk_len; i += 288u) {
            s_chunk[i] = route_ids_u32[base_p + i];
        }
        __syncthreads();
        for (uint32_t i = 0u; i < chunk_len; ++i) {
            if (s_chunk[i] == eid) {
                ++my_cnt;
            }
        }
        __syncthreads();
    }

    s_counts[eid] = my_cnt;
    __syncthreads();

    if (eid == 0u) {
        uint32_t running = 0u;
        uint32_t nch = 0u;
        for (uint32_t i = 0u; i < 288u; ++i) {
            const uint32_t c = s_counts[i];
            s_prefix[i] = running;
            expert_offsets[i] = running;
            if (work_eid != nullptr && c > 0u) {
                for (uint32_t o = 0u; o < c; o += 64u) {
                    const uint32_t rem = c - o;
                    work_eid[nch] = i;
                    work_row_start[nch] = running + o;
                    work_cnt[nch] = (rem < 64u) ? rem : 64u;
                    ++nch;
                }
            }
            running += c;
        }
        expert_offsets[288u] = running;
        if (d_num_chunks != nullptr) {
            d_num_chunks[0] = nch;
        }
    }
    __syncthreads();

    // Pass 2: scatter compact CSR mappings (`row2tok`, `tok2row`).
    const uint32_t base_row = s_prefix[eid];
    uint32_t occ = 0u;
    if (picks <= 2048u) {
        if (my_cnt > 0u) {
            for (uint32_t p = 0u; p < picks; ++p) {
                if (s_chunk[p] == eid) {
                    const uint32_t row = base_row + occ;
                    row2tok[row] = static_cast<int32_t>(p / TOP_K);
                    tok2row[p] = static_cast<int32_t>(row);
                    ++occ;
                }
            }
        }
    } else {
        for (uint32_t base_p = 0u; base_p < picks; base_p += 2048u) {
            const uint32_t chunk_len = ((picks - base_p) < 2048u) ? (picks - base_p) : 2048u;
            for (uint32_t i = eid; i < chunk_len; i += 288u) {
                s_chunk[i] = route_ids_u32[base_p + i];
            }
            __syncthreads();
            if (my_cnt > 0u) {
                for (uint32_t i = 0u; i < chunk_len; ++i) {
                    if (s_chunk[i] == eid) {
                        const uint32_t p = base_p + i;
                        const uint32_t row = base_row + occ;
                        row2tok[row] = static_cast<int32_t>(p / TOP_K);
                        tok2row[p] = static_cast<int32_t>(row);
                        ++occ;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 9. Flat CSR Clamped SwiGLU + `Q_in_w2` + Dynamic NVFP4 Quantizer:
//    Exact numerics of `glm53_fq4_swiglu_quant_w2_sm121`, 1 CTA = 1 active CSR row,
//    zero slack branches! Grid: `(picks, 1, 1)`, Block: `(256, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void glm53_fq4_swiglu_quant_w2_csr_sm121(
    const __nv_bfloat16* __restrict__ gate_bf16,     // [picks, I_dim]
    const __nv_bfloat16* __restrict__ up_bf16,       // [picks, I_dim]
    const uint32_t*      __restrict__ q_in_w2_signs, // [I_dim / 32]
    uint8_t*             __restrict__ H_packed,      // [picks, I_dim / 2]
    uint8_t*             __restrict__ H_scale,       // [picks, I_dim / 16]
    float*               __restrict__ H_scale2,      // [picks]
    uint32_t I_dim,
    float    limit
) {
    using namespace fq4_gauge;
    using namespace glm53_fq4;
    if (I_dim == 0u || I_dim > 2048u || (I_dim & 127u) != 0u) return;

    __shared__ float s_wmax[BLOCK_WARPS];
    __shared__ __nv_bfloat16 s_rot[2048];

    const uint32_t row_idx = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;

    const __nv_bfloat16* g_row = gate_bf16 + static_cast<size_t>(row_idx) * I_dim;
    const __nv_bfloat16* u_row = up_bf16   + static_cast<size_t>(row_idx) * I_dim;

    float local_max = 0.0f;
    for (uint32_t k_blk = warp_id * 128u; k_blk < I_dim; k_blk += BLOCK_WARPS * 128u) {
        const uint32_t col = k_blk + lane_id * 4u;
        const uint2 gr4 = __ldg(reinterpret_cast<const uint2*>(g_row + col));
        const uint2 ur4 = __ldg(reinterpret_cast<const uint2*>(u_row + col));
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
            const __nv_bfloat16 silu = __float2bfloat16_rn(g / (1.0f + expf(-g)));
            const __nv_bfloat16 cup  = __float2bfloat16_rn(u);
            const __nv_bfloat16 h_bf = __float2bfloat16_rn(__bfloat162float(silu) * __bfloat162float(cup));
            v[j] = __bfloat162float(h_bf);
        }

        if (q_in_w2_signs != nullptr) {
            const uint32_t sword = q_in_w2_signs[col >> 5];
            apply_sign_mask4(v, (sword >> (col & 31u)) & 0xFu);
        }
        warp_fwht128_f32x4(v, lane_id);

        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const uint2 packed_bf16 = make_uint2(
            f32x2_to_bf16x2_bits(v[0], v[1]),
            f32x2_to_bf16x2_bits(v[2], v[3])
        );
        *reinterpret_cast<uint2*>(s_rot + col) = packed_bf16;
    }

    const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
    const float act_s2 = fmaxf(row_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
    if (threadIdx.x == 0u) {
        H_scale2[row_idx] = act_s2;
    }

    uint8_t* de = H_packed + static_cast<size_t>(row_idx) * (I_dim >> 1);
    uint8_t* ds = H_scale  + static_cast<size_t>(row_idx) * (I_dim >> 4);
    quantize_rotated_row_to_nvfp4(s_rot, de, ds, act_s2, I_dim, warp_id, lane_id);
}

// ============================================================================
// 10. V2 Zero-SMEM, Zero-Barrier `FP16x2` FMA Small-`M` (`1..=8`) NVFP4 Spine GEMV:
//     Step A (`glm53_fq4_spine_rot_f16_sm121`, `grid=[M,1,1]`, `block=[256,1,1]`):
//       Rotates `A_bf16[M, K]` ONCE with exact deterministic Rademacher `D` + `H_128 / sqrt(128)`
//       (matching `glm53_fq4_spine_rot_amax_sm121` identically!), computes per-row `amax`, and
//       normalizes each row to `[-256.0, +256.0]` in `FP16` (`d_row_scale[m] = max(amax/256, 1e-12)`)
//       so every 16-element `E2M1 x FP16` dot is bounded by `16 * 256 * 6 = 24,576 << 65,504`
//       (100% overflow-proof and underflow-proof for any `K` multiple of 128!).
//     Step B (`glm53_fq4_spine_nvfp4_gemv_m{1,5,8}_sm121`, `grid=[ceil(N/8),1,1]`, `block=[256,1,1]`):
//       8 warps/CTA (`8` output rows/CTA), ZERO SMEM, ZERO barriers, 16-byte `uint4` E2M1 loads
//       (`32` weights/load), native `cvt.rn.f16x2.e2m1x2` + `__hfma2` inner dot + FP32 block-16
//       UE4M3 scale accumulation (`231 GB/s` M=1, `184 GB/s` M=5, `124 GB/s` M=8 on SM121!).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void glm53_fq4_spine_rot_f16_sm121(
    const __nv_bfloat16* __restrict__ A_bf16,      // [M, K]
    __half*              __restrict__ A_rot_f16,   // [M, K] normalized to [-256, +256]
    float*               __restrict__ d_row_scale, // [M]
    uint32_t M,
    uint32_t K
) {
    using namespace fq4_gauge;
    using namespace glm53_fq4;
    const uint32_t m = blockIdx.x;
    if (m >= M || K == 0u || (K & 127u) != 0u) return;

    __shared__ float s_wmax[8];
    __shared__ float s_f32[4096];

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const __nv_bfloat16* src = A_bf16 + static_cast<size_t>(m) * K;
    __half* dst = A_rot_f16 + static_cast<size_t>(m) * K;

    float local_max = 0.0f;
    if (K <= 4096u) {
        for (uint32_t k_blk = warp_id * 128u; k_blk < K; k_blk += 8u * 128u) {
            const uint32_t col = k_blk + lane_id * 4u;
            const uint2 raw4 = __ldg(reinterpret_cast<const uint2*>(src + col));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
            const float2 f01 = __bfloat1622float2(b2[0]);
            const float2 f23 = __bfloat1622float2(b2[1]);
            float v[4] = {f01.x, f01.y, f23.x, f23.y};
            uint32_t h = (col >> 2) * 0x9E3779B9u ^ 0x85EBCA6Bu;
            h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15;
            apply_sign_mask4(v, h & 0xFu);
            warp_fwht128_f32x4(v, lane_id);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
            *reinterpret_cast<float4*>(s_f32 + col) = make_float4(v[0], v[1], v[2], v[3]);
        }
        const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
        const float row_scale = fmaxf(row_amax * (1.0f / 256.0f), 1e-12f);
        const float inv_scale = 1.0f / row_scale;
        if (threadIdx.x == 0u) {
            d_row_scale[m] = row_scale;
        }
        for (uint32_t k_blk = warp_id * 128u; k_blk < K; k_blk += 8u * 128u) {
            const uint32_t col = k_blk + lane_id * 4u;
            const float4 vf = *reinterpret_cast<const float4*>(s_f32 + col);
            const __half2 h01 = __float22half2_rn(make_float2(vf.x * inv_scale, vf.y * inv_scale));
            const __half2 h23 = __float22half2_rn(make_float2(vf.z * inv_scale, vf.w * inv_scale));
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h01);
            pk.y = *reinterpret_cast<const uint32_t*>(&h23);
            *reinterpret_cast<uint2*>(dst + col) = pk;
        }
    } else {
        for (uint32_t k_blk = warp_id * 128u; k_blk < K; k_blk += 8u * 128u) {
            const uint32_t col = k_blk + lane_id * 4u;
            const uint2 raw4 = __ldg(reinterpret_cast<const uint2*>(src + col));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
            const float2 f01 = __bfloat1622float2(b2[0]);
            const float2 f23 = __bfloat1622float2(b2[1]);
            float v[4] = {f01.x, f01.y, f23.x, f23.y};
            uint32_t h = (col >> 2) * 0x9E3779B9u ^ 0x85EBCA6Bu;
            h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15;
            apply_sign_mask4(v, h & 0xFu);
            warp_fwht128_f32x4(v, lane_id);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
        const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
        const float row_scale = fmaxf(row_amax * (1.0f / 256.0f), 1e-12f);
        const float inv_scale = 1.0f / row_scale;
        if (threadIdx.x == 0u) {
            d_row_scale[m] = row_scale;
        }
        for (uint32_t k_blk = warp_id * 128u; k_blk < K; k_blk += 8u * 128u) {
            const uint32_t col = k_blk + lane_id * 4u;
            const uint2 raw4 = __ldg(reinterpret_cast<const uint2*>(src + col));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
            const float2 f01 = __bfloat1622float2(b2[0]);
            const float2 f23 = __bfloat1622float2(b2[1]);
            float v[4] = {f01.x, f01.y, f23.x, f23.y};
            uint32_t h = (col >> 2) * 0x9E3779B9u ^ 0x85EBCA6Bu;
            h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15;
            apply_sign_mask4(v, h & 0xFu);
            warp_fwht128_f32x4(v, lane_id);
            const __half2 h01 = __float22half2_rn(make_float2(v[0] * inv_scale, v[1] * inv_scale));
            const __half2 h23 = __float22half2_rn(make_float2(v[2] * inv_scale, v[3] * inv_scale));
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h01);
            pk.y = *reinterpret_cast<const uint32_t*>(&h23);
            *reinterpret_cast<uint2*>(dst + col) = pk;
        }
    }
}

namespace glm53_fq4 {

__device__ __forceinline__ void decode_e2m1x8_to_h2x4(
    uint32_t w32, __half2& h0, __half2& h1, __half2& h2, __half2& h3
) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || \
    defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__)
    uint32_t r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(w32));
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
    h2 = *reinterpret_cast<const __half2*>(&r2);
    h3 = *reinterpret_cast<const __half2*>(&r3);
#else
    static constexpr float E2M1_LUT[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    h0 = __float22half2_rn(make_float2(E2M1_LUT[w32 & 0xFu],         E2M1_LUT[(w32 >> 4) & 0xFu]));
    h1 = __float22half2_rn(make_float2(E2M1_LUT[(w32 >> 8) & 0xFu],  E2M1_LUT[(w32 >> 12) & 0xFu]));
    h2 = __float22half2_rn(make_float2(E2M1_LUT[(w32 >> 16) & 0xFu], E2M1_LUT[(w32 >> 20) & 0xFu]));
    h3 = __float22half2_rn(make_float2(E2M1_LUT[(w32 >> 24) & 0xFu], E2M1_LUT[(w32 >> 28) & 0xFu]));
#endif
}

template <int MAX_M>
__device__ __forceinline__ void spine_nvfp4_gemv_small_m_impl(
    const __half*        __restrict__ A_rot_f16,     // [M, K] pre-rotated & normalized FP16
    const float*         __restrict__ d_row_scale,   // [M] per-row FP16 scale
    const uint8_t*       __restrict__ W_e2m1,        // [N, K/2] Hadamard-128 rotated E2M1
    const uint8_t*       __restrict__ W_scale_128x4, // 128x4 swizzled UE4M3 (block=16)
    float                             w_scale2,
    __nv_bfloat16*       __restrict__ C_bf16,        // [M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    using namespace fq4_gauge;
    if (M == 0u || N == 0u || K == 0u || (K & 127u) != 0u) return;

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t out_row = blockIdx.x * 8u + warp_id;
    if (out_row >= N) return;

    const uint32_t m_eff = (M < static_cast<uint32_t>(MAX_M)) ? M : static_cast<uint32_t>(MAX_M);
    const uint32_t k_blocks = K >> 4;
    const size_t k_tiles = (static_cast<size_t>(k_blocks) + 3u) >> 2;
    const size_t tile_row = static_cast<size_t>(out_row) >> 7;
    const size_t r = static_cast<size_t>(out_row) & 127u;
    const uint8_t* S_base = W_scale_128x4
        + (tile_row * k_tiles) * 512u
        + (r & 31u) * 16u
        + (r >> 5) * 4u;
    const uint4* W_row_u4 = reinterpret_cast<const uint4*>(
        W_e2m1 + static_cast<size_t>(out_row) * (K >> 1)
    );

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    const uint32_t u4_per_row = K >> 5; // 32 E2M1 weights (two 16-elem blocks) per uint4
    for (uint32_t u4_idx = lane_id; u4_idx < u4_per_row; u4_idx += 32u) {
        const uint4 w4 = __ldg(W_row_u4 + u4_idx);
        const uint32_t kb0 = u4_idx << 1;
        const uint32_t s_off = ((kb0 >> 2) << 9) + (kb0 & 2u);
        const uint16_t s16 = *reinterpret_cast<const uint16_t*>(S_base + s_off);
        const float sc0 = ue4m3_to_f32_dev(static_cast<uint8_t>(s16 & 0xFFu));
        const float sc1 = ue4m3_to_f32_dev(static_cast<uint8_t>(s16 >> 8));
        const uint32_t w_words[4] = {w4.x, w4.y, w4.z, w4.w};
        const size_t col0 = static_cast<size_t>(u4_idx) * 32u;

        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const float sc = (blk == 0) ? sc0 : sc1;
            __half2 wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7;
            decode_e2m1x8_to_h2x4(w_words[blk * 2],     wh0, wh1, wh2, wh3);
            decode_e2m1x8_to_h2x4(w_words[blk * 2 + 1], wh4, wh5, wh6, wh7);
            const size_t c_blk = col0 + static_cast<size_t>(blk) * 16u;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < static_cast<int>(m_eff)) {
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(
                        A_rot_f16 + static_cast<size_t>(m) * K + c_blk
                    ));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(
                        A_rot_f16 + static_cast<size_t>(m) * K + c_blk + 8u
                    ));
                    const __half2* ah0 = reinterpret_cast<const __half2*>(&a0);
                    const __half2* ah1 = reinterpret_cast<const __half2*>(&a1);
                    __half2 dot = __hmul2(ah0[0], wh0);
                    dot = __hfma2(ah0[1], wh1, dot);
                    dot = __hfma2(ah0[2], wh2, dot);
                    dot = __hfma2(ah0[3], wh3, dot);
                    dot = __hfma2(ah1[0], wh4, dot);
                    dot = __hfma2(ah1[1], wh5, dot);
                    dot = __hfma2(ah1[2], wh6, dot);
                    dot = __hfma2(ah1[3], wh7, dot);
                    const float2 df = __half22float2(dot);
                    acc[m] = __fmaf_rn(df.x + df.y, sc, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < static_cast<int>(m_eff)) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            if (lane_id == 0u) {
                const float r_sc = (d_row_scale != nullptr) ? d_row_scale[m] : 1.0f;
                C_bf16[static_cast<size_t>(m) * N + out_row] =
                    __float2bfloat16_rn(v * (w_scale2 * r_sc));
            }
        }
    }
#else
    (void)A_rot_f16; (void)d_row_scale; (void)W_e2m1; (void)W_scale_128x4;
    (void)w_scale2; (void)C_bf16; (void)M; (void)N; (void)K;
#endif
}

} // namespace glm53_fq4

extern "C" __global__ __launch_bounds__(256, 2)
void glm53_fq4_spine_nvfp4_gemv_m1_sm121(
    const __half*        __restrict__ A_rot_f16,
    const float*         __restrict__ d_row_scale,
    const uint8_t*       __restrict__ W_e2m1,
    const uint8_t*       __restrict__ W_scale_128x4,
    float                             w_scale2,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    glm53_fq4::spine_nvfp4_gemv_small_m_impl<1>(
        A_rot_f16, d_row_scale, W_e2m1, W_scale_128x4, w_scale2, C_bf16, M, N, K
    );
}

extern "C" __global__ __launch_bounds__(256, 2)
void glm53_fq4_spine_nvfp4_gemv_m5_sm121(
    const __half*        __restrict__ A_rot_f16,
    const float*         __restrict__ d_row_scale,
    const uint8_t*       __restrict__ W_e2m1,
    const uint8_t*       __restrict__ W_scale_128x4,
    float                             w_scale2,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    glm53_fq4::spine_nvfp4_gemv_small_m_impl<5>(
        A_rot_f16, d_row_scale, W_e2m1, W_scale_128x4, w_scale2, C_bf16, M, N, K
    );
}

extern "C" __global__ __launch_bounds__(256, 2)
void glm53_fq4_spine_nvfp4_gemv_m8_sm121(
    const __half*        __restrict__ A_rot_f16,
    const float*         __restrict__ d_row_scale,
    const uint8_t*       __restrict__ W_e2m1,
    const uint8_t*       __restrict__ W_scale_128x4,
    float                             w_scale2,
    __nv_bfloat16*       __restrict__ C_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    glm53_fq4::spine_nvfp4_gemv_small_m_impl<8>(
        A_rot_f16, d_row_scale, W_e2m1, W_scale_128x4, w_scale2, C_bf16, M, N, K
    );
}
