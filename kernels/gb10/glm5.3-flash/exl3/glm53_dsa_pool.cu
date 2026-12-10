// SPDX-License-Identifier: AGPL-3.0-only
#include "../iq3/glm53_dsa_pool.cu"

#include <stdint.h>

#define GLM53_DSA_VERIFY_MAX_ROWS 8U
#define GLM53_DSA_VERIFY_LATENT 512U
#define GLM53_DSA_VERIFY_THREADS 256U
#define GLM53_DSA_SNAPSHOT_SLOT_BYTES 12288ULL

__device__ __forceinline__ void glm53_dsa_copy_bytes_256(
        unsigned char * __restrict__ dst,
        const unsigned char * __restrict__ src,
        unsigned int bytes,
        unsigned int tid) {
    if (bytes == 0U || dst == nullptr || src == nullptr) {
        return;
    }
    if (bytes >= 16U && ((((uintptr_t)dst | (uintptr_t)src) & 15ULL) == 0ULL)) {
        const unsigned int vecs = bytes >> 4U;
        const uint4 * s4 = reinterpret_cast<const uint4 *>(src);
        uint4 * d4 = reinterpret_cast<uint4 *>(dst);
        for (unsigned int i = tid; i < vecs; i += GLM53_DSA_VERIFY_THREADS) {
            d4[i] = s4[i];
        }
        const unsigned int tail_base = vecs << 4U;
        for (unsigned int i = tail_base + tid; i < bytes; i += GLM53_DSA_VERIFY_THREADS) {
            dst[i] = src[i];
        }
        return;
    }
    for (unsigned int i = tid; i < bytes; i += GLM53_DSA_VERIFY_THREADS) {
        dst[i] = src[i];
    }
}

// Single-launch copy of up to 6 disjoint DSA carry spans between cache buffers
// and a packed 256-aligned prefix-commit snapshot slot. Replaces up to 6 tiny
// cuMemcpyDtoDAsync calls per layer/row.
extern "C" __global__ void __launch_bounds__(GLM53_DSA_VERIFY_THREADS, 1)
atlas_glm53_dsa_snapshot_copy(
        unsigned char * __restrict__ dst0, const unsigned char * __restrict__ src0, unsigned int bytes0,
        unsigned char * __restrict__ dst1, const unsigned char * __restrict__ src1, unsigned int bytes1,
        unsigned char * __restrict__ dst2, const unsigned char * __restrict__ src2, unsigned int bytes2,
        unsigned char * __restrict__ dst3, const unsigned char * __restrict__ src3, unsigned int bytes3,
        unsigned char * __restrict__ dst4, const unsigned char * __restrict__ src4, unsigned int bytes4,
        unsigned char * __restrict__ dst5, const unsigned char * __restrict__ src5, unsigned int bytes5) {
    if (blockDim.x != GLM53_DSA_VERIFY_THREADS || gridDim.x != 1U ||
        gridDim.y != 1U || gridDim.z != 1U) {
        return;
    }
    const unsigned int tid = threadIdx.x;
    glm53_dsa_copy_bytes_256(dst0, src0, bytes0, tid);
    glm53_dsa_copy_bytes_256(dst1, src1, bytes1, tid);
    glm53_dsa_copy_bytes_256(dst2, src2, bytes2, tid);
    glm53_dsa_copy_bytes_256(dst3, src3, bytes3, tid);
    glm53_dsa_copy_bytes_256(dst4, src4, bytes4, tid);
    glm53_dsa_copy_bytes_256(dst5, src5, bytes5, tid);
}

// Fused exact-verify DSA state commit for M = 1..=8 rows in ONE launch:
//   1. Computes completed kpool4 entries (bit-identical to atlas_glm53_dsa_pool_k4)
//      and publishes them directly to persistent pool_keys / pool_validity.
//   2. Publishes all M latent rows into persistent latent_cache and stages the
//      final row + receipt into latent_overlay / published_ends / published_nonces.
//   3. Advances persistent prior_tail_{keys,gates,validity} + out_tail_validity.
//   4. Writes query metadata for both wide and scalar buffers.
//   5. When prefix_snapshots != nullptr, populates all M row snapshot slots
//      (0..M) in the exact DsaVerifyPlan 256-aligned packed layout.
extern "C" __global__ void __launch_bounds__(GLM53_DSA_VERIFY_THREADS, 1)
atlas_glm53_dsa_verify_state_commit_k4(
        const __nv_bfloat16 * __restrict__ input_keys,
        const __nv_bfloat16 * __restrict__ input_gates,
        const __nv_bfloat16 * __restrict__ kv_cmpr_norm,
        const float * __restrict__ ape,
        __nv_bfloat16 * __restrict__ latent_cache,
        __nv_bfloat16 * __restrict__ latent_overlay,
        unsigned int * __restrict__ published_ends,
        unsigned long long * __restrict__ published_nonces,
        __nv_bfloat16 * __restrict__ pool_keys,
        unsigned char * __restrict__ pool_validity,
        __nv_bfloat16 * __restrict__ prior_tail_keys,
        __nv_bfloat16 * __restrict__ prior_tail_gates,
        unsigned char * __restrict__ prior_tail_validity,
        unsigned char * __restrict__ out_tail_validity,
        unsigned int * __restrict__ wide_seq_len,
        unsigned int * __restrict__ wide_q_pos,
        unsigned char * __restrict__ wide_q_valid,
        unsigned char * __restrict__ wide_tail_valid,
        unsigned int * __restrict__ scalar_seq_len,
        unsigned int * __restrict__ scalar_q_pos,
        unsigned char * __restrict__ scalar_q_valid,
        unsigned char * __restrict__ prefix_snapshots,
        unsigned int position,
        unsigned int rows,
        unsigned int capacity,
        unsigned long long nonce) {
    if (input_keys == nullptr || input_gates == nullptr || kv_cmpr_norm == nullptr ||
        ape == nullptr || latent_cache == nullptr || latent_overlay == nullptr ||
        published_ends == nullptr || published_nonces == nullptr ||
        pool_keys == nullptr || pool_validity == nullptr ||
        prior_tail_keys == nullptr || prior_tail_gates == nullptr ||
        prior_tail_validity == nullptr || out_tail_validity == nullptr ||
        wide_seq_len == nullptr || wide_q_pos == nullptr ||
        wide_q_valid == nullptr || wide_tail_valid == nullptr ||
        scalar_seq_len == nullptr || scalar_q_pos == nullptr ||
        scalar_q_valid == nullptr ||
        rows == 0U || rows > GLM53_DSA_VERIFY_MAX_ROWS ||
        capacity == 0U || capacity > GLM53_DSA_MAX_POSITIONS ||
        (unsigned long long)position + rows > capacity ||
        nonce == 0ULL ||
        blockDim.x != GLM53_DSA_VERIFY_THREADS ||
        gridDim.x != 1U || gridDim.y != 1U || gridDim.z != 1U) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int initial_tail = position & (GLM53_DSA_KPOOL - 1U);
    const unsigned int total = initial_tail + rows;
    const unsigned int complete_pools = total / GLM53_DSA_KPOOL;
    const unsigned int final_tail = total % GLM53_DSA_KPOOL;

    // Max total = 3 + 8 = 11 entries; max complete_pools = 11 / 4 = 2.
    __shared__ __nv_bfloat16 s_keys[11][GLM53_DSA_INDEX_DIM];
    __shared__ __nv_bfloat16 s_gates[11][GLM53_DSA_INDEX_DIM];
    __shared__ unsigned char s_valid[11];
    __shared__ __nv_bfloat16 s_pools[3][GLM53_DSA_INDEX_DIM];
    __shared__ unsigned char s_pool_valid[3];

    // 1. Load prior carry tail + new row keys/gates/validity into shared memory
    //    before mutating prior_tail_*.
    const unsigned int total_elems = total * GLM53_DSA_INDEX_DIM;
    for (unsigned int idx = tid; idx < total_elems; idx += GLM53_DSA_VERIFY_THREADS) {
        const unsigned int entry = idx / GLM53_DSA_INDEX_DIM;
        const unsigned int ch = idx % GLM53_DSA_INDEX_DIM;
        if (entry < initial_tail) {
            s_keys[entry][ch] = prior_tail_keys[entry * GLM53_DSA_INDEX_DIM + ch];
            s_gates[entry][ch] = prior_tail_gates[entry * GLM53_DSA_INDEX_DIM + ch];
        } else {
            const unsigned int row = entry - initial_tail;
            s_keys[entry][ch] = input_keys[row * GLM53_DSA_INDEX_DIM + ch];
            s_gates[entry][ch] = input_gates[row * GLM53_DSA_INDEX_DIM + ch];
        }
    }
    if (tid < total) {
        s_valid[tid] = (tid < initial_tail) ? prior_tail_validity[tid] : 1U;
    }
    __syncthreads();

    // 2. Compute completed kpool4 rows (exact bit-identical math to atlas_glm53_dsa_pool_k4)
    //    and publish directly into persistent pool_keys / pool_validity.
    if (tid < GLM53_DSA_INDEX_DIM) {
        const unsigned int ch = tid;
        for (unsigned int pool = 0U; pool < complete_pools; ++pool) {
            const unsigned int first = pool * GLM53_DSA_KPOOL;
            float logits[GLM53_DSA_KPOOL];
            float exponentials[GLM53_DSA_KPOOL];
            unsigned char valid[GLM53_DSA_KPOOL];
            float maximum = -CUDART_INF_F;
            bool all_valid = true;
            #pragma unroll
            for (unsigned int slot = 0U; slot < GLM53_DSA_KPOOL; ++slot) {
                const unsigned int combined = first + slot;
                valid[slot] = s_valid[combined];
                all_valid = all_valid && (valid[slot] != 0U);
                if (valid[slot] != 0U) {
                    const float gate = __bfloat162float(s_gates[combined][ch]);
                    logits[slot] = gate + ape[(unsigned long long)slot * GLM53_DSA_INDEX_DIM + ch];
                    maximum = fmaxf(maximum, logits[slot]);
                } else {
                    logits[slot] = -CUDART_INF_F;
                }
            }
            float denominator = 0.0f;
            #pragma unroll
            for (unsigned int slot = 0U; slot < GLM53_DSA_KPOOL; ++slot) {
                exponentials[slot] = valid[slot] != 0U
                    ? expf(logits[slot] - maximum) : 0.0f;
                denominator += exponentials[slot];
            }
            float accumulated = 0.0f;
            #pragma unroll
            for (unsigned int slot = 0U; slot < GLM53_DSA_KPOOL; ++slot) {
                const float probability = denominator == 0.0f
                    ? 0.0f : exponentials[slot] / denominator;
                const __nv_bfloat16 probability_bf16 = __float2bfloat16_rn(probability);
                const __nv_bfloat16 key = s_keys[first + slot][ch];
                const __nv_bfloat16 product = __float2bfloat16_rn(
                    __bfloat162float(probability_bf16) * __bfloat162float(key));
                accumulated = __fadd_rn(accumulated, __bfloat162float(product));
            }
            const __nv_bfloat16 out_key = __float2bfloat16_rn(accumulated);
            s_pools[pool][ch] = out_key;
            const unsigned long long pool_row =
                (unsigned long long)(position / GLM53_DSA_KPOOL) + pool;
            pool_keys[pool_row * GLM53_DSA_INDEX_DIM + ch] = out_key;
            if (ch == 0U) {
                const unsigned char pv = all_valid ? 1U : 0U;
                s_pool_valid[pool] = pv;
                pool_validity[pool_row] = pv;
            }
        }
    }

    // 3. Publish all M latent rows into persistent latent_cache and stage the
    //    final row into latent_overlay.
    glm53_dsa_copy_bytes_256(
        reinterpret_cast<unsigned char *>(
            latent_cache + (unsigned long long)position * GLM53_DSA_VERIFY_LATENT),
        reinterpret_cast<const unsigned char *>(kv_cmpr_norm),
        rows * GLM53_DSA_VERIFY_LATENT * 2U,
        tid);
    glm53_dsa_copy_bytes_256(
        reinterpret_cast<unsigned char *>(latent_overlay),
        reinterpret_cast<const unsigned char *>(
            kv_cmpr_norm + (unsigned long long)(rows - 1U) * GLM53_DSA_VERIFY_LATENT),
        GLM53_DSA_VERIFY_LATENT * 2U,
        tid);

    // 4. Advance persistent tail carry to final state (after all M rows).
    if (tid < GLM53_DSA_INDEX_DIM) {
        const unsigned int ch = tid;
        const unsigned int tail_first = complete_pools * GLM53_DSA_KPOOL;
        #pragma unroll
        for (unsigned int slot = 0U; slot < GLM53_DSA_TAIL; ++slot) {
            const bool present = slot < final_tail;
            const unsigned int combined = tail_first + slot;
            const unsigned int out_idx = slot * GLM53_DSA_INDEX_DIM + ch;
            prior_tail_keys[out_idx] = present
                ? s_keys[combined][ch] : __float2bfloat16_rn(0.0f);
            prior_tail_gates[out_idx] = present
                ? s_gates[combined][ch] : __float2bfloat16_rn(0.0f);
            if (ch == 0U) {
                const unsigned char tv = present
                    ? (s_valid[combined] != 0U ? 1U : 0U) : 0U;
                prior_tail_validity[slot] = tv;
                out_tail_validity[slot] = tv;
            }
        }
    }

    // 5. Write query metadata for both wide and scalar buffers.
    const unsigned int end_position = position + rows;
    if (tid == 0U) {
        wide_seq_len[0] = end_position;
        scalar_seq_len[0] = end_position;
        scalar_q_pos[0] = end_position - 1U;
        scalar_q_valid[0] = 1U;
    }
    if (tid < rows) {
        wide_q_pos[tid] = position + tid;
        wide_q_valid[tid] = 1U;
    }
    if (tid < GLM53_DSA_TAIL) {
        wide_tail_valid[tid] = 1U;
    }

    // Ensure s_pools / s_pool_valid and latent_overlay are visible before
    // publishing receipt metadata and writing prefix-commit snapshots.
    __syncthreads();

    if (tid == 0U) {
        published_ends[0] = end_position;
        __threadfence();
        atomicExch(published_nonces, nonce);
    }

    // 6. Populate all M prefix-commit snapshot slots (0..rows) in the exact
    //    DsaVerifyPlan 256-aligned packed layout.
    if (prefix_snapshots != nullptr) {
        for (unsigned int r = 0U; r < rows; ++r) {
            const unsigned int count = r + 1U;
            const unsigned int cp_r = (initial_tail + count) / GLM53_DSA_KPOOL;
            const unsigned int ft_r = (initial_tail + count) % GLM53_DSA_KPOOL;
            unsigned char * slot_base =
                prefix_snapshots + (unsigned long long)r * GLM53_DSA_SNAPSHOT_SLOT_BYTES;
            unsigned int cursor = 0U;

            // Span 0: latent rows 0..count (count * 1024 B, multiple of 256).
            const unsigned int latent_bytes = count * GLM53_DSA_VERIFY_LATENT * 2U;
            glm53_dsa_copy_bytes_256(
                slot_base + cursor,
                reinterpret_cast<const unsigned char *>(kv_cmpr_norm),
                latent_bytes,
                tid);
            cursor += latent_bytes;

            // Spans 1 & 2: completed pools + validity (omitted when cp_r == 0).
            if (cp_r > 0U) {
                __nv_bfloat16 * snap_pk =
                    reinterpret_cast<__nv_bfloat16 *>(slot_base + cursor);
                const unsigned int pk_elems = cp_r * GLM53_DSA_INDEX_DIM;
                for (unsigned int i = tid; i < pk_elems; i += GLM53_DSA_VERIFY_THREADS) {
                    snap_pk[i] = s_pools[i / GLM53_DSA_INDEX_DIM][i % GLM53_DSA_INDEX_DIM];
                }
                cursor += cp_r * GLM53_DSA_INDEX_DIM * 2U;

                if (tid < cp_r) {
                    slot_base[cursor + tid] = s_pool_valid[tid];
                }
                // 1 <= cp_r <= 2, so align_up(cp_r, 256) == 256.
                cursor += 256U;
            }

            // Spans 3, 4, 5: tail keys (768 B), tail gates (768 B), tail validity (3 B).
            const unsigned int tail_first_r = cp_r * GLM53_DSA_KPOOL;
            __nv_bfloat16 * snap_tk = reinterpret_cast<__nv_bfloat16 *>(slot_base + cursor);
            __nv_bfloat16 * snap_tg =
                reinterpret_cast<__nv_bfloat16 *>(slot_base + cursor + 768U);
            for (unsigned int i = tid; i < GLM53_DSA_TAIL * GLM53_DSA_INDEX_DIM;
                 i += GLM53_DSA_VERIFY_THREADS) {
                const unsigned int s = i / GLM53_DSA_INDEX_DIM;
                const unsigned int ch = i % GLM53_DSA_INDEX_DIM;
                const bool present = s < ft_r;
                snap_tk[i] = present
                    ? s_keys[tail_first_r + s][ch] : __float2bfloat16_rn(0.0f);
                snap_tg[i] = present
                    ? s_gates[tail_first_r + s][ch] : __float2bfloat16_rn(0.0f);
            }
            if (tid < GLM53_DSA_TAIL) {
                slot_base[cursor + 1536U + tid] = (tid < ft_r)
                    ? (s_valid[tail_first_r + tid] != 0U ? 1U : 0U) : 0U;
            }
        }
    }
}

