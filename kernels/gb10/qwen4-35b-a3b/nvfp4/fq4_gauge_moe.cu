// SPDX-License-Identifier: AGPL-3.0-only
//
// Qwen4-35B-A3B (`H=2048, I=512, E=256, TOP_K=8, L=40`) Matrix-Gauge `FluxQuant-4`
// (`3.25 bpw` Nested `E8-24` @ `scale_group=16`) Target Wrapper & Glue Kernels.
//
// Pulls in the canonical `fq4_gauge_moe.cu` SM121 Blackwell Tensor Core CSR kernels:
//   - `fq4_e8f16_w13_persistent_moe_csr_sm121`
//   - `fq4_e8f16_persistent_moe_csr_sm121`
//
// And provides 5 zero-sync, CUDA-graph-capturable Qwen4 glue kernels:
//   1. `qwen4_fq4_prepare_tokens_sm121`              — `Q_in` (`S` + `H_128`) + per-row dynamic NVFP4
//   2. `qwen4_fq4_csr_bucket_sm121`                  — zero-sync CSR bucketer (`E=256`, `T<=8192`)
//   3. `qwen4_fq4_csr_worklist_from_offsets_sm121`   — builds `BM=64` worklist from `moe_sort_by_expert`
//   4. `qwen4_fq4_silu_mul_quant_w2_csr_sm121`       — unclamped SiLU(gate)*up + `Q_in_w2` + NVFP4
//   5. `qwen4_fq4_reduce_csr_bf16`                   — weighted `TOP_K` CSR gather-reduce to BF16

#include "../../fluxquant4/fq4_gauge_moe.cu"

namespace qwen4_fq4 {

constexpr uint32_t NUM_EXPERTS   = 256u;
constexpr uint32_t BLOCK_THREADS = 256u;
constexpr uint32_t BLOCK_WARPS   = BLOCK_THREADS / 32u;
constexpr uint32_t MAX_TOP_K     = 16u;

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

} // namespace qwen4_fq4

// ============================================================================
// 1. Per-Token Input Gauge (`Q_in = (I x H_128) S`) + Dynamic NVFP4 Quantizer
//    Grid: `(T, 1, 1)`, Block: `(256, 1, 1)`. Supports `K <= 4096` (`K % 128 == 0`).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_fq4_prepare_tokens_sm121(
    const __nv_bfloat16* __restrict__ x_bf16,        // [T, K]
    const uint32_t*      __restrict__ q_in_signs_u32,// [K / 32] (nullable)
    uint8_t*             __restrict__ A_packed,      // [T, K / 2]
    uint8_t*             __restrict__ A_scale,       // [T, K / 16]
    float*               __restrict__ A_scale2,      // [T]
    uint32_t K
) {
    using namespace fq4_gauge;
    using namespace qwen4_fq4;
    if (K == 0u || K > 4096u || (K & 127u) != 0u) return;

    __shared__ float s_wmax[BLOCK_WARPS];
    __shared__ __nv_bfloat16 s_rot[4096];

    const uint32_t tok = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const __nv_bfloat16* src_row = x_bf16 + static_cast<size_t>(tok) * K;

    float local_max = 0.0f;
    for (uint32_t k_blk = warp_id * 128u; k_blk < K; k_blk += BLOCK_WARPS * 128u) {
        const uint32_t col = k_blk + lane_id * 4u;
        const uint2 raw4 = __ldg(reinterpret_cast<const uint2*>(src_row + col));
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
        *reinterpret_cast<uint2*>(s_rot + col) = packed_bf16;
    }

    const float row_amax = cta_reduce_amax_8warps(local_max, warp_id, lane_id, s_wmax);
    const float act_s2 = fmaxf(row_amax * (1.0f / (448.0f * 6.0f)), 1e-30f);
    if (threadIdx.x == 0u) {
        A_scale2[tok] = act_s2;
    }

    uint8_t* de = A_packed + static_cast<size_t>(tok) * (K >> 1);
    uint8_t* ds = A_scale  + static_cast<size_t>(tok) * (K >> 4);
    quantize_rotated_row_to_nvfp4(s_rot, de, ds, act_s2, K, warp_id, lane_id);
}

// ============================================================================
// 2. Zero-Sync GPU CSR Bucketer for `E = 256` (`T <= 8192`, `picks <= 65536`)
//    Streams `route_ids_u32` through an 8 KB SMEM chunk (`2048` picks/pass).
//    Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_fq4_csr_bucket_sm121(
    const uint32_t* __restrict__ route_ids_u32,  // [picks]
    uint32_t*       __restrict__ expert_offsets, // [257]
    int32_t*        __restrict__ row2tok,        // [picks]
    int32_t*        __restrict__ tok2row,        // [picks]
    uint32_t*       __restrict__ work_eid,       // [max_chunks]
    uint32_t*       __restrict__ work_row_start, // [max_chunks]
    uint32_t*       __restrict__ work_cnt,       // [max_chunks]
    uint32_t*       __restrict__ d_num_chunks,   // [1]
    uint32_t picks,
    uint32_t top_k
) {
    using namespace qwen4_fq4;
    if (top_k == 0u) return;

    __shared__ uint32_t s_chunk[2048];
    __shared__ uint32_t s_counts[NUM_EXPERTS];
    __shared__ uint32_t s_prefix[NUM_EXPERTS];

    const uint32_t eid = threadIdx.x;

    // Pass 1: count occurrences per expert across 2048-pick SMEM chunks.
    uint32_t my_cnt = 0u;
    for (uint32_t base_p = 0u; base_p < picks; base_p += 2048u) {
        const uint32_t chunk_len = ((picks - base_p) < 2048u) ? (picks - base_p) : 2048u;
        for (uint32_t i = eid; i < chunk_len; i += NUM_EXPERTS) {
            const uint32_t id = route_ids_u32[base_p + i];
            s_chunk[i] = id;
            if (id >= NUM_EXPERTS) {
                tok2row[base_p + i] = -1;
            }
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
        for (uint32_t i = 0u; i < NUM_EXPERTS; ++i) {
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
        expert_offsets[NUM_EXPERTS] = running;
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
                    row2tok[row] = static_cast<int32_t>(p / top_k);
                    tok2row[p] = static_cast<int32_t>(row);
                    ++occ;
                }
            }
        }
    } else {
        for (uint32_t base_p = 0u; base_p < picks; base_p += 2048u) {
            const uint32_t chunk_len = ((picks - base_p) < 2048u) ? (picks - base_p) : 2048u;
            for (uint32_t i = eid; i < chunk_len; i += NUM_EXPERTS) {
                s_chunk[i] = route_ids_u32[base_p + i];
            }
            __syncthreads();
            if (my_cnt > 0u) {
                for (uint32_t i = 0u; i < chunk_len; ++i) {
                    if (s_chunk[i] == eid) {
                        const uint32_t p = base_p + i;
                        const uint32_t row = base_row + occ;
                        row2tok[row] = static_cast<int32_t>(p / top_k);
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
// 3. Build `BM=64` CSR Worklist Directly From Existing `expert_offsets[E + 1]`
//    Used by prefill (`run_qwen4_compact`), where `moe_sort_by_expert` has
//    already populated `expert_offsets` and `sorted_token_ids` (`== row2tok`).
//    Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_fq4_csr_worklist_from_offsets_sm121(
    const uint32_t* __restrict__ expert_offsets, // [num_experts + 1]
    uint32_t*       __restrict__ work_eid,       // [max_chunks]
    uint32_t*       __restrict__ work_row_start, // [max_chunks]
    uint32_t*       __restrict__ work_cnt,       // [max_chunks]
    uint32_t*       __restrict__ d_num_chunks,   // [1]
    uint32_t num_experts
) {
    if (threadIdx.x != 0u) return;
    uint32_t nch = 0u;
    for (uint32_t eid = 0u; eid < num_experts; ++eid) {
        const uint32_t start = expert_offsets[eid];
        const uint32_t end = expert_offsets[eid + 1u];
        if (end <= start) continue;
        const uint32_t cnt = end - start;
        for (uint32_t o = 0u; o < cnt; o += 64u) {
            const uint32_t rem = cnt - o;
            work_eid[nch] = eid;
            work_row_start[nch] = start + o;
            work_cnt[nch] = (rem < 64u) ? rem : 64u;
            ++nch;
        }
    }
    d_num_chunks[0] = nch;
}

// ============================================================================
// 4. Flat CSR Unclamped Qwen4 `SiLU(gate) * up` + `Q_in_w2` + Dynamic NVFP4
//    Grid: `(picks, 1, 1)`, Block: `(256, 1, 1)`. Supports `I_dim <= 2048` (`I_dim % 128 == 0`).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_fq4_silu_mul_quant_w2_csr_sm121(
    const __nv_bfloat16* __restrict__ gate_bf16,     // [picks, I_dim]
    const __nv_bfloat16* __restrict__ up_bf16,       // [picks, I_dim]
    const uint32_t*      __restrict__ q_in_w2_signs, // [I_dim / 32] (nullable)
    uint8_t*             __restrict__ H_packed,      // [picks, I_dim / 2]
    uint8_t*             __restrict__ H_scale,       // [picks, I_dim / 16]
    float*               __restrict__ H_scale2,      // [picks]
    uint32_t I_dim
) {
    using namespace fq4_gauge;
    using namespace qwen4_fq4;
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
            const float g = gv[j];
            const float silu = g / (1.0f + expf(-g));
            v[j] = __bfloat162float(__float2bfloat16_rn(silu * uv[j]));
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
// 5. Weighted `TOP_K` CSR Gather-Reduce to BF16
//    Grid: `(num_tokens, 1, 1)`, Block: `(256, 1, 1)`. `H % 4 == 0`, `top_k <= 16`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_fq4_reduce_csr_bf16(
    const __nv_bfloat16* __restrict__ down_bf16,     // [picks, H]
    const int32_t*       __restrict__ tok2row,       // [num_tokens * top_k]
    const float*         __restrict__ route_weights, // [num_tokens * top_k]
    __nv_bfloat16*       __restrict__ out_bf16,      // [num_tokens, H]
    uint32_t num_tokens,
    uint32_t H,
    uint32_t top_k
) {
    using namespace fq4_gauge;
    using namespace qwen4_fq4;
    const uint32_t tok = blockIdx.x;
    if (tok >= num_tokens || top_k == 0u || top_k > MAX_TOP_K || (H & 3u) != 0u) return;

    __shared__ int32_t s_rows[MAX_TOP_K];
    __shared__ float   s_wts[MAX_TOP_K];
    if (threadIdx.x < top_k) {
        const size_t p = static_cast<size_t>(tok) * top_k + threadIdx.x;
        s_rows[threadIdx.x] = tok2row[p];
        s_wts[threadIdx.x]  = route_weights[p];
    }
    __syncthreads();

    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(tok) * H;
    for (uint32_t col = threadIdx.x * 4u; col < H; col += BLOCK_THREADS * 4u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t r = s_rows[k];
            const float w = s_wts[k];
            if (r < 0 || w == 0.0f) continue;
            const uint2 raw4 = __ldg(reinterpret_cast<const uint2*>(
                down_bf16 + static_cast<size_t>(r) * H + col
            ));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
            const float2 f01 = __bfloat1622float2(b2[0]);
            const float2 f23 = __bfloat1622float2(b2[1]);
            acc0 = __fmaf_rn(f01.x, w, acc0);
            acc1 = __fmaf_rn(f01.y, w, acc1);
            acc2 = __fmaf_rn(f23.x, w, acc2);
            acc3 = __fmaf_rn(f23.y, w, acc3);
        }
        const uint2 packed = make_uint2(
            f32x2_to_bf16x2_bits(acc0, acc1),
            f32x2_to_bf16x2_bits(acc2, acc3)
        );
        *reinterpret_cast<uint2*>(dst + col) = packed;
    }
}
