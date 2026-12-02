// SPDX-License-Identifier: AGPL-3.0-only
//
// Flux Engine — Clean-Room SphereIndex (136 B/blk @ D=256), Partial-RoPE
// Shrunk-Box (Quest-alpha), Zero-Copy Sparse Decode Block-Table Builder, and
// 128-Token Mean-Query Block-Sparse Prefill Kernels (SM120 / SM121 / SM103).
//
// Supported head dimensions: D in {32, 64, ..., 512} (any D >= 32, D % 32 == 0),
// KV block size B = 16 tokens, rotary prefix width d_rope in 0..=D (d_rope % 2 == 0).
//
// Kernels:
//   1. `sphere_index_build_bf16_sm120`:
//      1-warp-per-(block, kv_head) pure-register SphereIndex summary builder
//      from contiguous BF16 [num_blocks, 16, num_kv_heads, D] keys.
//   2. `sphere_index_update_paged_k_sm120`:
//      CUDA-graph-safe 1-warp-per-(logical_block, kv_head) SphereIndex updater
//      reading paged K_cache (BF16 / FP8 E4M3 / NVFP4) via device block_tables
//      and optional device seq_lens.
//   3. `sphere_index_mean_pool_q_tiles_sm120`:
//      128-token query-tile mean pooler (`q_bar`) for Breakthrough #5 sparse prefill.
//   4. `sphere_index_score_blocks_sm120`:
//      CUDA-graph-safe GQA-grouped R_32 + dual-subspace Cauchy-Schwarz block scorer.
//   5. `sphere_index_select_block_table_sm120`:
//      CUDA-graph-safe 1-hop non-cascading successor co-fetch (`b+1`) + deterministic
//      4-pass 8-bit radix Top-K + ascending `sparse_block_table` & `sparse_seq_lens`
//      builder (with optional current-chunk suffix append for sparse prefill tiles).
//   6. `quest_alpha_score_bf16_sm120`:
//      Companion Partial-RoPE Shrunk-Box (`Quest-alpha`) block scorer.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#define SPHERE_WARP_SIZE   32u
#define SPHERE_BLOCK_SIZE  16u
#define SPHERE_INV_SQRT32  0.17677669529663689f
#define SPHERE_NEG_INF     (-INFINITY)

#define SPHERE_KDTYPE_BF16  0u
#define SPHERE_KDTYPE_FP8   1u
#define SPHERE_KDTYPE_NVFP4 2u

// Explicit inline PTX conversions for portable IEEE-754 rounding across SM103/SM120/SM121.
__device__ __forceinline__ unsigned short sphere_f32_to_bf16_rn(float x) {
    unsigned short bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return bits;
}

__device__ __forceinline__ float sphere_bf16_bits_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short sphere_f32_to_f16_rn(float x) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return bits;
}

__device__ __forceinline__ float sphere_f16_bits_to_f32(unsigned short bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

__device__ __forceinline__ float sphere_fp8e4m3_to_f32(unsigned char raw) {
    return __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)raw, __NV_E4M3));
}

__device__ __forceinline__ float sphere_e2m1_to_f32(unsigned int nib) {
    const unsigned int mag = nib & 7u;
    const float val = (mag == 0u) ? 0.0f
                    : (mag == 1u) ? 0.5f
                    : (float)(2u | (mag & 1u)) * (float)(1u << ((mag >> 1u) - 1u)) * 0.5f;
    return (nib & 8u) ? -val : val;
}

__device__ __forceinline__ unsigned int sphere_warp_sum_u32(unsigned int v) {
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        v += __shfl_xor_sync(0xffffffffu, v, 1 << step);
    }
    return v;
}

__device__ __forceinline__ float sphere_warp_sum(float v) {
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        v += __shfl_xor_sync(0xffffffffu, v, 1 << step);
    }
    return v;
}

__device__ __forceinline__ float sphere_warp_max(float v) {
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1 << step));
    }
    return v;
}

// Deterministic SplitMix64 32-lane Rademacher sign bits for chunk `c`:
// bit `lane` == 1 => -1.0f, bit `lane` == 0 => +1.0f.
__device__ __forceinline__ unsigned int sphere_splitmix64_signs(unsigned int c) {
    unsigned long long z = 0x517cc1b727220a95ULL ^ (unsigned long long)c;
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31u);
    return (unsigned int)(z & 0xffffffffULL);
}

// Pure-register Block-32 orthonormal randomized Walsh-Hadamard transform R_32.
// Zero shared memory; strictly orthonormal ((R x) . (R y) == x . y).
__device__ __forceinline__ float sphere_r32_chunk(
    float val,
    unsigned int chunk_idx,
    unsigned int lane
) {
    const unsigned int signs = sphere_splitmix64_signs(chunk_idx);
    float x = ((signs >> lane) & 1u) ? -val : val;
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        const unsigned int mask = 1u << step;
        const float partner = __shfl_xor_sync(0xffffffffu, x, mask);
        x = ((lane & mask) == 0u) ? (x + partner) : (partner - x);
    }
    return x * SPHERE_INV_SQRT32;
}

__device__ __forceinline__ float sphere_sanitize_f32(float x) {
    return isfinite(x) ? x : 0.0f;
}

__device__ __forceinline__ float sphere_load_paged_k_elem(
    const unsigned char* __restrict__ block_base,
    unsigned int k_dtype_code,
    float fp8_k_scale,
    unsigned long long nvfp4_data_bytes,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int tok_in_blk,
    unsigned int kv_head,
    unsigned int d
) {
    const unsigned int n_elems = num_kv_heads * head_dim;
    const unsigned int elem_in_tok = kv_head * head_dim + d;
    if (k_dtype_code == SPHERE_KDTYPE_BF16) {
        const unsigned short* p = (const unsigned short*)block_base;
        const unsigned short bits = p[(unsigned long long)tok_in_blk * n_elems + elem_in_tok];
        return sphere_sanitize_f32(sphere_bf16_bits_to_f32(bits));
    } else if (k_dtype_code == SPHERE_KDTYPE_FP8) {
        const unsigned char raw = block_base[(unsigned long long)tok_in_blk * n_elems + elem_in_tok];
        return sphere_sanitize_f32(sphere_fp8e4m3_to_f32(raw) * fp8_k_scale);
    } else {
        const unsigned int packed_row_bytes = n_elems >> 1u;
        const unsigned int group_row_bytes = n_elems >> 4u;
        const unsigned char byte_val =
            block_base[(unsigned long long)tok_in_blk * packed_row_bytes + (elem_in_tok >> 1u)];
        const unsigned int nib = (elem_in_tok & 1u) ? (byte_val >> 4u) : (byte_val & 0xFu);
        const unsigned char sc_raw =
            block_base[nvfp4_data_bytes + (unsigned long long)tok_in_blk * group_row_bytes + (elem_in_tok >> 4u)];
        return sphere_sanitize_f32(sphere_e2m1_to_f32(nib) * sphere_fp8e4m3_to_f32(sc_raw));
    }
}

template <unsigned int MAX_C>
__device__ __forceinline__ void sphere_emit_summary_from_bf16(
    const unsigned short* __restrict__ k_block_base, // [16, num_kv_heads, head_dim]
    unsigned char* __restrict__ dst_summary,         // [8 + head_dim / 2] (8B aligned)
    unsigned int n_valid,
    unsigned int num_kv_heads,
    unsigned int kv_head,
    unsigned int head_dim,
    unsigned int d_rope,
    unsigned int lane
) {
    const unsigned int n_chunks = head_dim >> 5u;
    const unsigned int tok_stride = num_kv_heads * head_dim;
    const unsigned int head_off = kv_head * head_dim;
    const float inv_n = __fdiv_rn(1.0f, (float)n_valid);

    float mu[MAX_C];
    #pragma unroll
    for (unsigned int c = 0u; c < MAX_C; ++c) {
        mu[c] = 0.0f;
    }

    for (unsigned int t = 0u; t < n_valid; ++t) {
        const unsigned short* tok_ptr = k_block_base + (unsigned long long)t * tok_stride + head_off;
        #pragma unroll
        for (unsigned int c = 0u; c < MAX_C; ++c) {
            if (c < n_chunks) {
                const unsigned int d = (c << 5u) + lane;
                mu[c] += sphere_sanitize_f32(sphere_bf16_bits_to_f32(tok_ptr[d]));
            }
        }
    }

    #pragma unroll
    for (unsigned int c = 0u; c < MAX_C; ++c) {
        if (c < n_chunks) {
            mu[c] *= inv_n;
        }
    }

    float max_rope_sq = 0.0f;
    float max_nope_sq = 0.0f;
    for (unsigned int t = 0u; t < n_valid; ++t) {
        const unsigned short* tok_ptr = k_block_base + (unsigned long long)t * tok_stride + head_off;
        float rope_sq = 0.0f;
        float nope_sq = 0.0f;
        #pragma unroll
        for (unsigned int c = 0u; c < MAX_C; ++c) {
            if (c < n_chunks) {
                const unsigned int d = (c << 5u) + lane;
                const float kv = sphere_sanitize_f32(sphere_bf16_bits_to_f32(tok_ptr[d]));
                const float diff = kv - mu[c];
                const float sq = diff * diff;
                if (d < d_rope) {
                    rope_sq += sq;
                } else {
                    nope_sq += sq;
                }
            }
        }
        rope_sq = sphere_warp_sum(rope_sq);
        nope_sq = sphere_warp_sum(nope_sq);
        max_rope_sq = fmaxf(max_rope_sq, rope_sq);
        max_nope_sq = fmaxf(max_nope_sq, nope_sq);
    }

    const float r_rope = __fsqrt_rn(fmaxf(max_rope_sq, 0.0f));
    const float r_nope = __fsqrt_rn(fmaxf(max_nope_sq, 0.0f));

    float local_amax = 0.0f;
    #pragma unroll
    for (unsigned int c = 0u; c < MAX_C; ++c) {
        if (c < n_chunks) {
            const float u = sphere_r32_chunk(mu[c], c, lane);
            mu[c] = u;
            local_amax = fmaxf(local_amax, fabsf(u));
        }
    }
    float amax = sphere_warp_max(local_amax);
    if (!isfinite(amax) || amax <= 0.0f) {
        amax = 0.0f;
    }
    const float scale = (amax > 0.0f) ? __fdiv_rn(amax, 7.0f) : 0.0f;

    if (lane == 0u) {
        const unsigned int w0 = __float_as_uint(scale);
        const unsigned int lo16 = (unsigned int)sphere_f32_to_f16_rn(r_rope);
        const unsigned int hi16 = (unsigned int)sphere_f32_to_f16_rn(r_nope);
        const unsigned int w1 = lo16 | (hi16 << 16u);
        *((uint2*)dst_summary) = make_uint2(w0, w1);
    }

    unsigned int* packed_u32 = (unsigned int*)(dst_summary + 8u);
    #pragma unroll
    for (unsigned int c = 0u; c < MAX_C; ++c) {
        if (c < n_chunks) {
            int q = 0;
            if (scale > 0.0f) {
                const int r = __float2int_rn(__fdiv_rn(mu[c], scale));
                q = (r < -7) ? -7 : ((r > 7) ? 7 : r);
            }
            const unsigned int nib = (unsigned int)(q & 0xF);
            unsigned int word = nib << ((lane & 7u) * 4u);
            word |= __shfl_xor_sync(0xffffffffu, word, 1);
            word |= __shfl_xor_sync(0xffffffffu, word, 2);
            word |= __shfl_xor_sync(0xffffffffu, word, 4);
            if ((lane & 7u) == 0u) {
                packed_u32[(c << 2u) + (lane >> 3u)] = word;
            }
        }
    }
}

template <unsigned int MAX_C, unsigned int KDTYPE>
__device__ __forceinline__ void sphere_emit_summary_from_paged_k(
    const unsigned char* __restrict__ k_block_base,
    unsigned char* __restrict__ dst_summary,
    unsigned int n_valid,
    unsigned int num_kv_heads,
    unsigned int kv_head,
    unsigned int head_dim,
    unsigned int d_rope,
    float fp8_k_scale,
    unsigned long long nvfp4_data_bytes,
    unsigned int lane
) {
    const unsigned int n_chunks = head_dim >> 5u;
    const float inv_n = __fdiv_rn(1.0f, (float)n_valid);

    float mu[MAX_C];
    #pragma unroll
    for (unsigned int c = 0u; c < MAX_C; ++c) {
        mu[c] = 0.0f;
    }

    #pragma unroll 1
    for (unsigned int t = 0u; t < n_valid; ++t) {
        #pragma unroll
        for (unsigned int c = 0u; c < MAX_C; ++c) {
            if (c < n_chunks) {
                const unsigned int d = (c << 5u) + lane;
                mu[c] += sphere_load_paged_k_elem(
                    k_block_base,
                    KDTYPE,
                    fp8_k_scale,
                    nvfp4_data_bytes,
                    num_kv_heads,
                    head_dim,
                    t,
                    kv_head,
                    d
                );
            }
        }
    }

    #pragma unroll
    for (unsigned int c = 0u; c < MAX_C; ++c) {
        if (c < n_chunks) {
            mu[c] *= inv_n;
        }
    }

    float max_rope_sq = 0.0f;
    float max_nope_sq = 0.0f;
    #pragma unroll 1
    for (unsigned int t = 0u; t < n_valid; ++t) {
        float rope_sq = 0.0f;
        float nope_sq = 0.0f;
        #pragma unroll
        for (unsigned int c = 0u; c < MAX_C; ++c) {
            if (c < n_chunks) {
                const unsigned int d = (c << 5u) + lane;
                const float kv = sphere_load_paged_k_elem(
                    k_block_base,
                    KDTYPE,
                    fp8_k_scale,
                    nvfp4_data_bytes,
                    num_kv_heads,
                    head_dim,
                    t,
                    kv_head,
                    d
                );
                const float diff = kv - mu[c];
                const float sq = diff * diff;
                if (d < d_rope) {
                    rope_sq += sq;
                } else {
                    nope_sq += sq;
                }
            }
        }
        rope_sq = sphere_warp_sum(rope_sq);
        nope_sq = sphere_warp_sum(nope_sq);
        max_rope_sq = fmaxf(max_rope_sq, rope_sq);
        max_nope_sq = fmaxf(max_nope_sq, nope_sq);
    }

    const float r_rope = __fsqrt_rn(fmaxf(max_rope_sq, 0.0f));
    const float r_nope = __fsqrt_rn(fmaxf(max_nope_sq, 0.0f));

    float local_amax = 0.0f;
    #pragma unroll
    for (unsigned int c = 0u; c < MAX_C; ++c) {
        if (c < n_chunks) {
            const float u = sphere_r32_chunk(mu[c], c, lane);
            mu[c] = u;
            local_amax = fmaxf(local_amax, fabsf(u));
        }
    }
    float amax = sphere_warp_max(local_amax);
    if (!isfinite(amax) || amax <= 0.0f) {
        amax = 0.0f;
    }
    const float scale = (amax > 0.0f) ? __fdiv_rn(amax, 7.0f) : 0.0f;

    if (lane == 0u) {
        const unsigned int w0 = __float_as_uint(scale);
        const unsigned int lo16 = (unsigned int)sphere_f32_to_f16_rn(r_rope);
        const unsigned int hi16 = (unsigned int)sphere_f32_to_f16_rn(r_nope);
        const unsigned int w1 = lo16 | (hi16 << 16u);
        *((uint2*)dst_summary) = make_uint2(w0, w1);
    }

    unsigned int* packed_u32 = (unsigned int*)(dst_summary + 8u);
    #pragma unroll
    for (unsigned int c = 0u; c < MAX_C; ++c) {
        if (c < n_chunks) {
            int q = 0;
            if (scale > 0.0f) {
                const int r = __float2int_rn(__fdiv_rn(mu[c], scale));
                q = (r < -7) ? -7 : ((r > 7) ? 7 : r);
            }
            const unsigned int nib = (unsigned int)(q & 0xF);
            unsigned int word = nib << ((lane & 7u) * 4u);
            word |= __shfl_xor_sync(0xffffffffu, word, 1);
            word |= __shfl_xor_sync(0xffffffffu, word, 2);
            word |= __shfl_xor_sync(0xffffffffu, word, 4);
            if ((lane & 7u) == 0u) {
                packed_u32[(c << 2u) + (lane >> 3u)] = word;
            }
        }
    }
}

// ============================================================================
// 1. Contiguous BF16 block summary builder
// ============================================================================
extern "C" __global__ __launch_bounds__(32, 8) void sphere_index_build_bf16_sm120(
    const __nv_bfloat16* __restrict__ k_blocks, // [num_blocks, 16, num_kv_heads, head_dim]
    unsigned char* __restrict__ sphere_out,     // [num_blocks, num_kv_heads, 8 + head_dim/2]
    const unsigned int* __restrict__ valid_lens,// optional [num_blocks] in 1..=16 (NULL => 16)
    const unsigned int num_blocks,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const unsigned int d_rope
) {
    const unsigned int kv_head = blockIdx.x;
    const unsigned int blk = blockIdx.y;
    const unsigned int lane = threadIdx.x;
    if (kv_head >= num_kv_heads || blk >= num_blocks) {
        return;
    }

    unsigned int n_valid = (valid_lens != NULL) ? valid_lens[blk] : SPHERE_BLOCK_SIZE;
    if (n_valid == 0u || head_dim < 32u || head_dim > 512u || (head_dim & 31u) != 0u) {
        return;
    }
    if (n_valid > SPHERE_BLOCK_SIZE) {
        n_valid = SPHERE_BLOCK_SIZE;
    }

    const unsigned int summary_bytes = 8u + (head_dim >> 1u);
    const unsigned long long block_elems =
        (unsigned long long)SPHERE_BLOCK_SIZE * num_kv_heads * head_dim;
    const unsigned short* k_base =
        ((const unsigned short*)k_blocks) + (unsigned long long)blk * block_elems;
    unsigned char* dst =
        sphere_out + ((unsigned long long)blk * num_kv_heads + kv_head) * summary_bytes;

    if (head_dim <= 256u) {
        sphere_emit_summary_from_bf16<8u>(
            k_base, dst, n_valid, num_kv_heads, kv_head, head_dim, d_rope, lane
        );
    } else {
        sphere_emit_summary_from_bf16<16u>(
            k_base, dst, n_valid, num_kv_heads, kv_head, head_dim, d_rope, lane
        );
    }
}

// ============================================================================
// 2. CUDA-Graph-Safe Paged K_cache SphereIndex Updater
// ============================================================================
extern "C" __global__ __launch_bounds__(32, 8) void sphere_index_update_paged_k_sm120(
    const void* __restrict__ k_cache,
    unsigned char* __restrict__ sphere_pool,   // [num_phys_blocks, num_kv_heads, summary_bytes]
    const int* __restrict__ block_tables,      // [num_seqs, max_blocks_per_seq]
    const int* __restrict__ seq_lens,          // optional [num_seqs] device ptr (NULL => fixed_seq_len)
    const unsigned int max_blocks_per_seq,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const unsigned int d_rope,
    const unsigned int k_dtype_code,
    const float fp8_k_scale,
    const unsigned long long k_block_stride_bytes,
    const unsigned long long nvfp4_data_bytes,
    const unsigned int mode_tail_count,        // 0 => [start_logical_block + blockIdx.z]; >0 => last N blocks
    const unsigned int start_logical_block,
    const unsigned int fixed_seq_len,
    const unsigned int num_phys_blocks
) {
    const unsigned int kv_head = blockIdx.x;
    const unsigned int seq_idx = blockIdx.y;
    const unsigned int z_idx = blockIdx.z;
    const unsigned int lane = threadIdx.x;

    if (kv_head >= num_kv_heads || head_dim < 32u || head_dim > 512u || (head_dim & 31u) != 0u) {
        return;
    }

    const int raw_seq_len = (seq_lens != NULL) ? seq_lens[seq_idx] : (int)fixed_seq_len;
    if (raw_seq_len <= 0) {
        return;
    }
    const unsigned int seq_len = (unsigned int)raw_seq_len;
    const unsigned int total_blocks = (seq_len + SPHERE_BLOCK_SIZE - 1u) / SPHERE_BLOCK_SIZE;

    unsigned int logical_blk = 0u;
    if (mode_tail_count > 0u) {
        if (z_idx >= mode_tail_count || z_idx >= total_blocks) {
            return;
        }
        logical_blk = total_blocks - 1u - z_idx;
    } else {
        logical_blk = start_logical_block + z_idx;
        if (logical_blk >= total_blocks) {
            return;
        }
    }
    if (logical_blk >= max_blocks_per_seq) {
        return;
    }

    const int phys_blk_signed =
        block_tables[(unsigned long long)seq_idx * max_blocks_per_seq + logical_blk];
    if (phys_blk_signed < 0 || (unsigned int)phys_blk_signed >= num_phys_blocks) {
        return;
    }
    const unsigned int phys_blk = (unsigned int)phys_blk_signed;

    const unsigned int blk_start_pos = logical_blk * SPHERE_BLOCK_SIZE;
    unsigned int n_valid = seq_len - blk_start_pos;
    if (n_valid > SPHERE_BLOCK_SIZE) {
        n_valid = SPHERE_BLOCK_SIZE;
    }

    const unsigned int summary_bytes = 8u + (head_dim >> 1u);
    const unsigned char* k_base =
        ((const unsigned char*)k_cache) + (unsigned long long)phys_blk * k_block_stride_bytes;
    unsigned char* dst =
        sphere_pool + ((unsigned long long)phys_blk * num_kv_heads + kv_head) * summary_bytes;

    if (head_dim <= 256u) {
        if (k_dtype_code == SPHERE_KDTYPE_BF16) {
            sphere_emit_summary_from_paged_k<8u, SPHERE_KDTYPE_BF16>(
                k_base, dst, n_valid, num_kv_heads, kv_head, head_dim, d_rope,
                fp8_k_scale, nvfp4_data_bytes, lane
            );
        } else if (k_dtype_code == SPHERE_KDTYPE_FP8) {
            sphere_emit_summary_from_paged_k<8u, SPHERE_KDTYPE_FP8>(
                k_base, dst, n_valid, num_kv_heads, kv_head, head_dim, d_rope,
                fp8_k_scale, nvfp4_data_bytes, lane
            );
        } else {
            sphere_emit_summary_from_paged_k<8u, SPHERE_KDTYPE_NVFP4>(
                k_base, dst, n_valid, num_kv_heads, kv_head, head_dim, d_rope,
                fp8_k_scale, nvfp4_data_bytes, lane
            );
        }
    } else {
        if (k_dtype_code == SPHERE_KDTYPE_BF16) {
            sphere_emit_summary_from_paged_k<16u, SPHERE_KDTYPE_BF16>(
                k_base, dst, n_valid, num_kv_heads, kv_head, head_dim, d_rope,
                fp8_k_scale, nvfp4_data_bytes, lane
            );
        } else if (k_dtype_code == SPHERE_KDTYPE_FP8) {
            sphere_emit_summary_from_paged_k<16u, SPHERE_KDTYPE_FP8>(
                k_base, dst, n_valid, num_kv_heads, kv_head, head_dim, d_rope,
                fp8_k_scale, nvfp4_data_bytes, lane
            );
        } else {
            sphere_emit_summary_from_paged_k<16u, SPHERE_KDTYPE_NVFP4>(
                k_base, dst, n_valid, num_kv_heads, kv_head, head_dim, d_rope,
                fp8_k_scale, nvfp4_data_bytes, lane
            );
        }
    }
}

// ============================================================================
// 3. Breakthrough #5: 128-Token Query-Tile Mean Pooler (`q_bar`)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void sphere_index_mean_pool_q_tiles_sm120(
    const __nv_bfloat16* __restrict__ q,       // [q_len, q_stride] BF16
    __nv_bfloat16* __restrict__ q_bar_out,     // [num_tiles, num_q_heads, head_dim] BF16
    const unsigned int q_len,
    const unsigned int num_q_heads,
    const unsigned int head_dim,
    const unsigned int q_stride,
    const unsigned int tile_tokens
) {
    const unsigned int q_head = blockIdx.x;
    const unsigned int tile_idx = blockIdx.y;
    const unsigned int tid = threadIdx.x;

    if (q_head >= num_q_heads || tile_tokens == 0u) {
        return;
    }
    const unsigned int t_start = tile_idx * tile_tokens;
    if (t_start >= q_len) {
        return;
    }
    unsigned int t_end = t_start + tile_tokens;
    if (t_end > q_len) {
        t_end = q_len;
    }
    const unsigned int count = t_end - t_start;
    const float inv_count = __fdiv_rn(1.0f, (float)count);

    const unsigned short* q_u16 = (const unsigned short*)q;
    unsigned short* out_u16 =
        ((unsigned short*)q_bar_out)
        + ((unsigned long long)tile_idx * num_q_heads + q_head) * head_dim;

    for (unsigned int d = tid; d < head_dim; d += 128u) {
        float sum = 0.0f;
        for (unsigned int t = t_start; t < t_end; ++t) {
            const unsigned long long idx =
                (unsigned long long)t * q_stride + (unsigned long long)q_head * head_dim + d;
            sum += sphere_sanitize_f32(sphere_bf16_bits_to_f32(q_u16[idx]));
        }
        out_u16[d] = sphere_f32_to_bf16_rn(sum * inv_count);
    }
}

// ============================================================================
// 4. CUDA-Graph-Safe GQA-Grouped SphereIndex Block Scorer
// ============================================================================
template <unsigned int MAX_C>
__device__ __forceinline__ void sphere_score_tile64(
    const unsigned short* __restrict__ q_row,    // [num_q_heads * head_dim] BF16
    const unsigned char* __restrict__ sphere_pool,
    const int* __restrict__ row_block_table,     // [max_blocks_per_seq] (NULL => identity b)
    float* __restrict__ row_scores,              // [score_stride]
    unsigned int num_blocks_valid,
    unsigned int num_phys_blocks,
    unsigned int num_q_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int d_rope,
    float beta,
    unsigned int kv_agg_mode,                    // 0 = sum across kv_heads, 1 = max across kv_heads
    unsigned int b_cta_base
) {
    const unsigned int warp_id = threadIdx.x >> 5u;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int b_warp_base = b_cta_base + (warp_id << 4u);
    if (b_warp_base >= num_blocks_valid) {
        return;
    }

    const unsigned int n_chunks = head_dim >> 5u;
    const unsigned int gqa_ratio = num_q_heads / num_kv_heads;
    const unsigned int summary_bytes = 8u + (head_dim >> 1u);

    float seq_scores[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        seq_scores[i] = (kv_agg_mode == 0u) ? 0.0f : SPHERE_NEG_INF;
    }

    for (unsigned int kv_head = 0u; kv_head < num_kv_heads; ++kv_head) {
        float rq_sum[MAX_C];
        #pragma unroll
        for (unsigned int c = 0u; c < MAX_C; ++c) {
            rq_sum[c] = 0.0f;
        }
        float q_rope_norm_sum = 0.0f;
        float q_nope_norm_sum = 0.0f;

        const unsigned int q_base_head = kv_head * gqa_ratio;
        for (unsigned int g = 0u; g < gqa_ratio; ++g) {
            const unsigned short* q_ptr =
                q_row + (unsigned long long)(q_base_head + g) * head_dim;
            float rope_sq = 0.0f;
            float nope_sq = 0.0f;
            #pragma unroll
            for (unsigned int c = 0u; c < MAX_C; ++c) {
                if (c < n_chunks) {
                    const unsigned int d = (c << 5u) + lane;
                    const float qv = sphere_sanitize_f32(sphere_bf16_bits_to_f32(q_ptr[d]));
                    const float sq = qv * qv;
                    if (d < d_rope) {
                        rope_sq += sq;
                    } else {
                        nope_sq += sq;
                    }
                    rq_sum[c] += sphere_r32_chunk(qv, c, lane);
                }
            }
            q_rope_norm_sum += __fsqrt_rn(fmaxf(sphere_warp_sum(rope_sq), 0.0f));
            q_nope_norm_sum += __fsqrt_rn(fmaxf(sphere_warp_sum(nope_sq), 0.0f));
        }

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned int b = b_warp_base + (unsigned int)i;
            if (b < num_blocks_valid) {
                const int phys_signed = (row_block_table != NULL) ? row_block_table[b] : (int)b;
                float head_score = SPHERE_NEG_INF;
                if (phys_signed >= 0 && (unsigned int)phys_signed < num_phys_blocks) {
                    const unsigned char* s_ptr =
                        sphere_pool
                        + ((unsigned long long)(unsigned int)phys_signed * num_kv_heads + kv_head)
                            * summary_bytes;
                    const uint2 hdr = *((const uint2*)s_ptr);
                    const float scale = __uint_as_float(hdr.x);
                    const float r_rope = sphere_f16_bits_to_f32((unsigned short)(hdr.y & 0xFFFFu));
                    const float r_nope = sphere_f16_bits_to_f32((unsigned short)(hdr.y >> 16u));

                    const unsigned int* packed_u32 = (const unsigned int*)(s_ptr + 8u);
                    float dot_i4 = 0.0f;
                    #pragma unroll
                    for (unsigned int c = 0u; c < MAX_C; ++c) {
                        if (c < n_chunks) {
                            const unsigned int word = packed_u32[(c << 2u) + (lane >> 3u)];
                            const unsigned int shift = (lane & 7u) * 4u;
                            const int signed_nib = ((int)((word >> shift) << 28u)) >> 28;
                            dot_i4 = fmaf(rq_sum[c], (float)signed_nib, dot_i4);
                        }
                    }
                    const float mean_dot = sphere_warp_sum(dot_i4) * scale;
                    const float tail_bonus =
                        beta * (q_rope_norm_sum * r_rope + q_nope_norm_sum * r_nope);
                    head_score = mean_dot + tail_bonus;
                }
                if (kv_agg_mode == 0u) {
                    seq_scores[i] += head_score;
                } else {
                    seq_scores[i] = fmaxf(seq_scores[i], head_score);
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned int b = b_warp_base + (unsigned int)i;
            if (b < num_blocks_valid) {
                row_scores[b] = seq_scores[i];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sphere_index_score_blocks_sm120(
    const __nv_bfloat16* __restrict__ q,         // [num_rows, q_stride] BF16
    const unsigned char* __restrict__ sphere_pool,
    const int* __restrict__ block_tables,        // optional [num_rows_or_1, max_blocks_per_seq]
    const int* __restrict__ seq_lens,            // optional [num_rows] device ptr (NULL => fixed_num_blocks * 16)
    float* __restrict__ scores_out,              // [num_rows, score_stride]
    const unsigned int max_blocks_per_seq,
    const unsigned int score_stride,
    const unsigned int num_phys_blocks,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const unsigned int d_rope,
    const unsigned int q_stride,
    const float beta,
    const unsigned int kv_agg_mode,              // 0 = sum, 1 = max
    const unsigned int shared_block_table,       // 1 => all rows share block_tables[0] (prefill tiles / verify)
    const unsigned int fixed_num_blocks
) {
    const unsigned int b_cta_base = blockIdx.x * 64u;
    const unsigned int row = blockIdx.y;

    if (num_kv_heads == 0u || num_q_heads == 0u || (num_q_heads % num_kv_heads) != 0u) {
        return;
    }
    if (head_dim < 32u || head_dim > 512u || (head_dim & 31u) != 0u) {
        return;
    }

    unsigned int num_blocks_valid = fixed_num_blocks;
    if (seq_lens != NULL) {
        const int raw_len = seq_lens[row];
        if (raw_len <= 0) {
            return;
        }
        num_blocks_valid = ((unsigned int)raw_len + SPHERE_BLOCK_SIZE - 1u) / SPHERE_BLOCK_SIZE;
    }
    if (num_blocks_valid > score_stride) {
        num_blocks_valid = score_stride;
    }
    if (block_tables != NULL && num_blocks_valid > max_blocks_per_seq) {
        num_blocks_valid = max_blocks_per_seq;
    }
    if (b_cta_base >= num_blocks_valid) {
        return;
    }

    const unsigned short* q_row =
        ((const unsigned short*)q) + (unsigned long long)row * q_stride;
    const int* row_bt = (block_tables == NULL)
        ? NULL
        : (block_tables + (unsigned long long)(shared_block_table ? 0u : row) * max_blocks_per_seq);
    float* row_scores = scores_out + (unsigned long long)row * score_stride;

    if (head_dim <= 256u) {
        sphere_score_tile64<8u>(
            q_row,
            sphere_pool,
            row_bt,
            row_scores,
            num_blocks_valid,
            num_phys_blocks,
            num_q_heads,
            num_kv_heads,
            head_dim,
            d_rope,
            beta,
            kv_agg_mode,
            b_cta_base
        );
    } else {
        sphere_score_tile64<16u>(
            q_row,
            sphere_pool,
            row_bt,
            row_scores,
            num_blocks_valid,
            num_phys_blocks,
            num_q_heads,
            num_kv_heads,
            head_dim,
            d_rope,
            beta,
            kv_agg_mode,
            b_cta_base
        );
    }
}

// ============================================================================
// 5. CUDA-Graph-Safe 1-Hop Successor Co-Fetch + Radix Top-K + Sparse Block Table
// ============================================================================
__device__ __forceinline__ unsigned int sphere_float_to_ord_u32(float x) {
    if (isnan(x)) {
        x = SPHERE_NEG_INF;
    } else if (x == 0.0f) {
        x = 0.0f; // canonicalize -0.0f -> +0.0f for deterministic tie-break
    }
    const unsigned int bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float sphere_effective_middle_score(
    const float* __restrict__ scores,
    unsigned int b,
    unsigned int m_start
) {
    const float cur = isnan(scores[b]) ? SPHERE_NEG_INF : scores[b];
    if (b <= m_start) {
        return cur;
    }
    const float prev = isnan(scores[b - 1u]) ? SPHERE_NEG_INF : scores[b - 1u];
    const float promoted = nextafterf(prev, SPHERE_NEG_INF);
    return fmaxf(cur, promoted);
}

// Inclusive 32-lane warp scan of a 0/1 predicate, returning (exclusive_prefix, warp_total).
__device__ __forceinline__ void sphere_warp_prefix_u32(
    unsigned int pred,
    unsigned int lane,
    unsigned int& excl_prefix,
    unsigned int& warp_total
) {
    const unsigned int mask = __ballot_sync(0xffffffffu, pred != 0u);
    const unsigned int lower_mask = (1u << lane) - 1u;
    excl_prefix = (unsigned int)__popc(mask & lower_mask);
    warp_total = (unsigned int)__popc(mask);
}

extern "C" __global__ __launch_bounds__(256, 4) void sphere_index_select_block_table_sm120(
    const float* __restrict__ scores,            // [num_rows, score_stride]
    const int* __restrict__ dense_block_tables,  // [num_rows_or_1, dense_table_stride] (NULL => identity)
    const int* __restrict__ seq_lens,            // optional [num_rows] device ptr (NULL => fixed_seq_len)
    int* __restrict__ sparse_block_tables,       // [num_rows, sparse_table_stride]
    int* __restrict__ sparse_seq_lens,           // optional [num_rows]
    const unsigned int dense_table_stride,
    const unsigned int sparse_table_stride,
    const unsigned int score_stride,
    const unsigned int resident_cap_blocks,      // W / 16
    const unsigned int sink_blocks,              // default 4
    const unsigned int local_blocks,             // default 16
    const unsigned int shared_dense_table,       // 1 => all rows read dense_block_tables[0]
    const unsigned int fixed_seq_len,            // used when seq_lens == NULL
    const unsigned int suffix_start_block,       // prefill: append dense[suffix_start .. suffix_start + suffix_count]
    const unsigned int suffix_max_blocks         // 0 for decode; >0 for prefill chunk suffix
) {
    __shared__ unsigned int s_hist[256];
    __shared__ unsigned int s_warp_totals[8];
    __shared__ unsigned int s_warp_eq_totals[8];
    __shared__ unsigned int s_prefix_target;
    __shared__ unsigned int s_k_rem;
    __shared__ unsigned int s_ties_rem;
    __shared__ unsigned int s_write_cursor;

    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5u;
    const unsigned int lane = tid & 31u;

    const int raw_seq_len = (seq_lens != NULL) ? seq_lens[row] : (int)fixed_seq_len;
    int* dst_table = sparse_block_tables + (unsigned long long)row * sparse_table_stride;
    if (raw_seq_len <= 0 || resident_cap_blocks == 0u) {
        for (unsigned int i = tid; i < sparse_table_stride; i += 256u) {
            dst_table[i] = 0;
        }
        if (sparse_seq_lens != NULL && tid == 0u) {
            sparse_seq_lens[row] = 0;
        }
        return;
    }

    const unsigned int seq_len = (unsigned int)raw_seq_len;
    unsigned int num_blocks = (seq_len + SPHERE_BLOCK_SIZE - 1u) / SPHERE_BLOCK_SIZE;
    if (dense_block_tables != NULL && num_blocks > dense_table_stride) {
        num_blocks = dense_table_stride;
    }
    const int* src_table = (dense_block_tables == NULL)
        ? NULL
        : (dense_block_tables + (unsigned long long)(shared_dense_table ? 0u : row) * dense_table_stride);

    // Dense fast-path when all blocks already fit inside `resident_cap_blocks`.
    if (num_blocks <= resident_cap_blocks) {
        for (unsigned int i = tid; i < num_blocks && i < sparse_table_stride; i += 256u) {
            dst_table[i] = (src_table != NULL) ? src_table[i] : (int)i;
        }
        unsigned int written = num_blocks;
        if (suffix_max_blocks > 0u) {
            for (unsigned int s = tid; s < suffix_max_blocks; s += 256u) {
                const unsigned int dst_idx = written + s;
                const unsigned int src_idx = suffix_start_block + s;
                if (dst_idx < sparse_table_stride) {
                    dst_table[dst_idx] = (src_table != NULL && src_idx < dense_table_stride)
                        ? src_table[src_idx]
                        : (int)src_idx;
                }
            }
            written += suffix_max_blocks;
        }
        for (unsigned int i = written + tid; i < sparse_table_stride; i += 256u) {
            dst_table[i] = 0;
        }
        if (sparse_seq_lens != NULL && tid == 0u) {
            sparse_seq_lens[row] = (int)seq_len;
        }
        return;
    }

    // Sparse regime: `num_blocks > resident_cap_blocks`.
    const unsigned int k_cap =
        (resident_cap_blocks <= sparse_table_stride) ? resident_cap_blocks : sparse_table_stride;
    const unsigned int sink_end = (sink_blocks < k_cap) ? sink_blocks : k_cap;
    const unsigned int rem_after_sink = k_cap - sink_end;
    const unsigned int eff_local_req = (local_blocks > 0u) ? local_blocks : 1u;
    const unsigned int local_keep =
        (rem_after_sink > 0u)
            ? ((eff_local_req < rem_after_sink) ? eff_local_req : rem_after_sink)
            : 0u;
    const unsigned int local_start = num_blocks - local_keep;
    const unsigned int m_start = sink_end;
    const unsigned int m_end = (local_start <= score_stride) ? local_start : score_stride;
    const unsigned int k_sparse = rem_after_sink - local_keep;

    // 1. Write sink blocks [0 .. sink_end) and local blocks [local_start .. num_blocks).
    for (unsigned int i = tid; i < sink_end; i += 256u) {
        dst_table[i] = (src_table != NULL) ? src_table[i] : (int)i;
    }
    for (unsigned int i = tid; i < local_keep; i += 256u) {
        const unsigned int src_b = local_start + i;
        dst_table[sink_end + k_sparse + i] = (src_table != NULL) ? src_table[src_b] : (int)src_b;
    }

    // 2. Select exact Top-`k_sparse` middle blocks from [m_start .. m_end)
    //    via 4-pass 8-bit radix select + single ascending compaction pass.
    if (k_sparse > 0u && m_end > m_start) {
        const float* row_scores = scores + (unsigned long long)row * score_stride;
        if (tid == 0u) {
            s_prefix_target = 0u;
            s_k_rem = k_sparse - 1u; // 0-indexed rank from top
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const unsigned int shift = (unsigned int)((3 - pass) * 8);
            const unsigned int prefix_mask =
                (pass == 0) ? 0u : (0xFFFFFFFFu << (unsigned int)((4 - pass) * 8));

            s_hist[tid] = 0u;
            __syncthreads();

            const unsigned int cur_prefix = s_prefix_target;
            for (unsigned int b = m_start + tid; b < m_end; b += 256u) {
                const float eff = sphere_effective_middle_score(row_scores, b, m_start);
                const unsigned int key = sphere_float_to_ord_u32(eff);
                if ((key & prefix_mask) == cur_prefix) {
                    const unsigned int bucket = (key >> shift) & 0xFFu;
                    atomicAdd(&s_hist[bucket], 1u);
                }
            }
            __syncthreads();

            if (tid == 0u) {
                unsigned int rem = s_k_rem;
                unsigned int chosen = 0u;
                for (int bkt = 255; bkt >= 0; --bkt) {
                    const unsigned int cnt = s_hist[bkt];
                    if (cnt > rem) {
                        chosen = (unsigned int)bkt;
                        break;
                    }
                    rem -= cnt;
                }
                s_prefix_target = cur_prefix | (chosen << shift);
                s_k_rem = rem;
            }
            __syncthreads();
        }

        // Count strictly greater keys (`key > threshold`) so `ties_rem` is exact.
        const unsigned int threshold_key = s_prefix_target;
        s_hist[tid] = 0u;
        __syncthreads();
        unsigned int local_gt = 0u;
        for (unsigned int b = m_start + tid; b < m_end; b += 256u) {
            const float eff = sphere_effective_middle_score(row_scores, b, m_start);
            if (sphere_float_to_ord_u32(eff) > threshold_key) {
                local_gt += 1u;
            }
        }
        const unsigned int lane_gt_sum = sphere_warp_sum_u32(local_gt);
        if (lane == 0u) {
            s_warp_totals[warp_id] = lane_gt_sum;
        }
        __syncthreads();

        if (tid == 0u) {
            unsigned int total_gt = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                total_gt += s_warp_totals[w];
            }
            s_ties_rem = (total_gt < k_sparse) ? (k_sparse - total_gt) : 0u;
            s_write_cursor = 0u;
        }
        __syncthreads();

        // Walk middle blocks in strictly ascending 256-block tiles -> output is
        // automatically sorted in ascending logical block order with lowest-`b` tie-break!
        for (unsigned int tile_b = m_start; tile_b < m_end; tile_b += 256u) {
            const unsigned int b = tile_b + tid;
            unsigned int is_gt = 0u;
            unsigned int is_eq = 0u;
            if (b < m_end) {
                const float eff = sphere_effective_middle_score(row_scores, b, m_start);
                const unsigned int key = sphere_float_to_ord_u32(eff);
                is_gt = (key > threshold_key) ? 1u : 0u;
                is_eq = (key == threshold_key) ? 1u : 0u;
            }

            unsigned int eq_excl = 0u, eq_warp_tot = 0u;
            sphere_warp_prefix_u32(is_eq, lane, eq_excl, eq_warp_tot);
            if (lane == 0u) {
                s_warp_eq_totals[warp_id] = eq_warp_tot;
            }
            __syncthreads();

            unsigned int eq_warp_base = 0u;
            #pragma unroll
            for (unsigned int w = 0u; w < 8u; ++w) {
                if (w < warp_id) {
                    eq_warp_base += s_warp_eq_totals[w];
                }
            }
            const unsigned int eq_rank_in_tile = eq_warp_base + eq_excl;
            const unsigned int ties_avail = s_ties_rem;
            const unsigned int take_eq = (is_eq != 0u && eq_rank_in_tile < ties_avail) ? 1u : 0u;
            const unsigned int selected = is_gt | take_eq;

            unsigned int sel_excl = 0u, sel_warp_tot = 0u;
            sphere_warp_prefix_u32(selected, lane, sel_excl, sel_warp_tot);
            if (lane == 0u) {
                s_warp_totals[warp_id] = sel_warp_tot;
            }
            __syncthreads();

            unsigned int sel_warp_base = 0u;
            #pragma unroll
            for (unsigned int w = 0u; w < 8u; ++w) {
                if (w < warp_id) {
                    sel_warp_base += s_warp_totals[w];
                }
            }
            const unsigned int base_cursor = s_write_cursor;
            if (selected != 0u) {
                const unsigned int out_idx = sink_end + base_cursor + sel_warp_base + sel_excl;
                if (out_idx < sink_end + k_sparse) {
                    dst_table[out_idx] = (src_table != NULL) ? src_table[b] : (int)b;
                }
            }
            __syncthreads();

            if (tid == 0u) {
                unsigned int tile_eq_total = 0u;
                unsigned int tile_sel_total = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    tile_eq_total += s_warp_eq_totals[w];
                    tile_sel_total += s_warp_totals[w];
                }
                const unsigned int eq_consumed =
                    (tile_eq_total < ties_avail) ? tile_eq_total : ties_avail;
                s_ties_rem = ties_avail - eq_consumed;
                s_write_cursor = base_cursor + tile_sel_total;
            }
            __syncthreads();
        }
    }

    // 3. Optional prefill current-chunk suffix append + zero-fill tail + sparse_seq_len.
    unsigned int total_written = k_cap;
    if (suffix_max_blocks > 0u) {
        for (unsigned int s = tid; s < suffix_max_blocks; s += 256u) {
            const unsigned int dst_idx = k_cap + s;
            const unsigned int src_idx = suffix_start_block + s;
            if (dst_idx < sparse_table_stride) {
                dst_table[dst_idx] = (src_table != NULL && src_idx < dense_table_stride)
                    ? src_table[src_idx]
                    : (int)src_idx;
            }
        }
        total_written += suffix_max_blocks;
    }
    for (unsigned int i = total_written + tid; i < sparse_table_stride; i += 256u) {
        dst_table[i] = 0;
    }

    if (sparse_seq_lens != NULL && tid == 0u) {
        const unsigned int tail_tokens = ((seq_len - 1u) % SPHERE_BLOCK_SIZE) + 1u;
        const unsigned int eff_seq_len = (k_cap - 1u) * SPHERE_BLOCK_SIZE + tail_tokens;
        sparse_seq_lens[row] = (int)eff_seq_len;
    }
}

// ============================================================================
// 6. Companion Partial-RoPE Shrunk-Box (`Quest-alpha`) Block Scorer
// ============================================================================
extern "C" __global__ __launch_bounds__(32, 8) void quest_alpha_score_bf16_sm120(
    const __nv_bfloat16* __restrict__ q,         // [num_q_heads, head_dim] BF16
    const __nv_bfloat16* __restrict__ k_blocks,  // [num_blocks, 16, num_kv_heads, head_dim] BF16
    const unsigned int* __restrict__ valid_lens, // optional [num_blocks] in 1..=16 (NULL => 16)
    float* __restrict__ scores_out,              // [num_blocks]
    const unsigned int num_blocks,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const float alpha,
    const unsigned int kv_agg_mode               // 0 = sum across kv_heads, 1 = max across kv_heads
) {
    const unsigned int blk = blockIdx.x;
    const unsigned int lane = threadIdx.x;
    if (blk >= num_blocks || num_kv_heads == 0u || (num_q_heads % num_kv_heads) != 0u) {
        return;
    }
    if (head_dim < 32u || head_dim > 512u || (head_dim & 31u) != 0u) {
        return;
    }

    unsigned int n_valid = (valid_lens != NULL) ? valid_lens[blk] : SPHERE_BLOCK_SIZE;
    if (n_valid == 0u) {
        if (lane == 0u) {
            scores_out[blk] = SPHERE_NEG_INF;
        }
        return;
    }
    if (n_valid > SPHERE_BLOCK_SIZE) {
        n_valid = SPHERE_BLOCK_SIZE;
    }

    const unsigned int n_chunks = head_dim >> 5u;
    const unsigned int gqa_ratio = num_q_heads / num_kv_heads;
    const unsigned int tok_stride = num_kv_heads * head_dim;
    const unsigned short* k_base =
        ((const unsigned short*)k_blocks)
        + (unsigned long long)blk * SPHERE_BLOCK_SIZE * tok_stride;
    const unsigned short* q_u16 = (const unsigned short*)q;

    float agg_score = (kv_agg_mode == 0u) ? 0.0f : SPHERE_NEG_INF;

    for (unsigned int kv_head = 0u; kv_head < num_kv_heads; ++kv_head) {
        float partial = 0.0f;
        for (unsigned int c = 0u; c < n_chunks; ++c) {
            const unsigned int d = (c << 5u) + lane;
            float k_min = INFINITY;
            float k_max = SPHERE_NEG_INF;
            for (unsigned int t = 0u; t < n_valid; ++t) {
                const float kv = sphere_sanitize_f32(
                    sphere_bf16_bits_to_f32(k_base[(unsigned long long)t * tok_stride + kv_head * head_dim + d])
                );
                k_min = fminf(k_min, kv);
                k_max = fmaxf(k_max, kv);
            }
            const float k_mid = 0.5f * (k_max + k_min);
            const float k_rad = 0.5f * (k_max - k_min);

            float q_sum = 0.0f;
            float q_abs_sum = 0.0f;
            const unsigned int q_head_base = kv_head * gqa_ratio;
            for (unsigned int g = 0u; g < gqa_ratio; ++g) {
                const float qv = sphere_sanitize_f32(
                    sphere_bf16_bits_to_f32(q_u16[(unsigned long long)(q_head_base + g) * head_dim + d])
                );
                q_sum += qv;
                q_abs_sum += fabsf(qv);
            }
            partial += q_sum * k_mid + alpha * q_abs_sum * k_rad;
        }
        const float head_score = sphere_warp_sum(partial);
        if (kv_agg_mode == 0u) {
            agg_score += head_score;
        } else {
            agg_score = fmaxf(agg_score, head_score);
        }
    }

    if (lane == 0u) {
        scores_out[blk] = agg_score;
    }
}
