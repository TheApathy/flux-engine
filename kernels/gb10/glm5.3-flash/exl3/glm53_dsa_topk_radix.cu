// SPDX-License-Identifier: AGPL-3.0-only
// GLM-5.3 DSA kpool4 selector by radix select (ATLAS_GLM53_DSA_TOPK_RADIX=1).
//
// Bit-identical replacement for atlas_glm53_dsa_topk_k4 (same ABI, grid and
// output). Maps every admitted pool to a unique 64-bit key:
//   hi = 0xffffffff for NaN, otherwise order-preserving float key (-0.0 -> +0.0)
//   lo = 0xffffffff - pool (smaller pool index wins ties).
//
// cand-1 optimizations (GB10 sm_121a):
//   - __match_any_sync warp-aggregated atomicAdd for shared-memory histograms
//     and selected-key compaction (eliminates 32-way bank/atomic serialization)
//   - 128-bit float4 (__ldg) score loads + 32-bit validity loads
//   - Fused Pass-0 admitted count + shift=56 histogram, limit<=512 direct gather,
//     and exact early termination when histogram[digit] == need
//   - Bitwise IEEE-754 nextafter(-INF) for finite predecessor scores
//   - Warp-shuffle bitonic sort for stride <= 16 (35 of 45 barriers eliminated)
//   - Eliminate redundant full-row -1 pre-fill on overwritten [0 .. want*4) prefix

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define GLM53_DSA_RX_TOPK 2048U
#define GLM53_DSA_RX_KPOOL 4U
#define GLM53_DSA_RX_SELECTED 512U
#define GLM53_DSA_RX_OUTPUT_WIDTH 2051U
#define GLM53_DSA_RX_MAX_QUERIES 8192U
#define GLM53_DSA_RX_MAX_POOLS 262144U
#define GLM53_DSA_RX_MAX_POSITIONS 1048576U
#define GLM53_DSA_RX_THREADS 256U
#define GLM53_DSA_RX_MAX_GRID_YZ 65535ULL

__device__ __forceinline__ unsigned glm53_rx_score_hi(float score) {
    if (isnan(score)) {
        return 0xffffffffU;
    }
    unsigned bits = __float_as_uint(score);
    if (bits == 0x80000000U) bits = 0U;  // -0.0 == +0.0 in the reference
    return (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
}

__device__ __forceinline__ unsigned long long glm53_rx_key(float score, unsigned pool) {
    return ((unsigned long long)glm53_rx_score_hi(score) << 32) |
           (unsigned long long)(0xffffffffU - pool);
}

__device__ __forceinline__ float glm53_rx_nextafter_neg_inf(float prev) {
    unsigned bits = __float_as_uint(prev);
    if ((bits & 0x7fffffffU) == 0U) {
        return __uint_as_float(0x80000001U);
    }
    bits = (bits & 0x80000000U) ? (bits + 1U) : (bits - 1U);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float glm53_rx_promote(float raw, float prev, unsigned char prev_valid) {
    if (prev_valid == 0U || !isfinite(prev)) {
        return raw;
    }
    const float promoted = glm53_rx_nextafter_neg_inf(prev);
    return isnan(raw) ? promoted : fmaxf(raw, promoted);
}

__device__ __forceinline__ float glm53_rx_eff_score(
        const float * __restrict__ row_scores,
        const unsigned char * __restrict__ validity,
        unsigned pool,
        int successor_cofetch) {
    const float raw = __ldg(&row_scores[pool]);
    if (!successor_cofetch || pool == 0U) {
        return raw;
    }
    const unsigned char pv = __ldg(&validity[pool - 1U]);
    if (pv == 0U) {
        return raw;
    }
    return glm53_rx_promote(raw, __ldg(&row_scores[pool - 1U]), pv);
}

__device__ __forceinline__ void glm53_rx_hist_add(unsigned * histogram, unsigned bin) {
    const unsigned active = __activemask();
    const unsigned peers = __match_any_sync(active, bin);
    const unsigned leader = (unsigned)(__ffs((int)peers) - 1);
    if ((threadIdx.x & 31U) == leader) {
        atomicAdd(&histogram[bin], (unsigned)__popc(peers));
    }
}

__device__ __forceinline__ void glm53_rx_gather_push(
        unsigned long long * selected_keys,
        unsigned * selected_count_shared,
        unsigned long long key) {
    const unsigned active = __activemask();
    const unsigned leader = (unsigned)(__ffs((int)active) - 1);
    unsigned base_slot = 0U;
    if ((threadIdx.x & 31U) == leader) {
        base_slot = atomicAdd(selected_count_shared, (unsigned)__popc(active));
    }
    base_slot = __shfl_sync(active, base_slot, (int)leader);
    const unsigned rank_in_warp =
        (unsigned)__popc(active & ((1U << (threadIdx.x & 31U)) - 1U));
    const unsigned slot = base_slot + rank_in_warp;
    if (slot < GLM53_DSA_RX_SELECTED) {
        selected_keys[slot] = key;
    }
}

__device__ __forceinline__ unsigned long long glm53_rx_shfl_xor_u64(
        unsigned long long v, int lane_mask) {
    const unsigned lo = __shfl_xor_sync(0xffffffffU, (unsigned)v, lane_mask);
    const unsigned hi = __shfl_xor_sync(0xffffffffU, (unsigned)(v >> 32), lane_mask);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}

extern "C" __global__ void __launch_bounds__(GLM53_DSA_RX_THREADS, 4)
atlas_glm53_dsa_topk_k4_radix(
        const float * __restrict__ scores,
        const unsigned char * __restrict__ pool_validity,
        const unsigned int * __restrict__ sequence_lengths,
        const unsigned int * __restrict__ query_positions,
        const unsigned char * __restrict__ query_validity,
        const unsigned char * __restrict__ tail_validity,
        int * __restrict__ output_indices,
        unsigned int batch, unsigned int query_count,
        unsigned int pool_count, unsigned int kv_capacity,
        int successor_cofetch) {
    const unsigned long long rows = (unsigned long long)batch * query_count;
    const unsigned long long expected_y =
        rows < GLM53_DSA_RX_MAX_GRID_YZ ? rows : GLM53_DSA_RX_MAX_GRID_YZ;
    const unsigned long long expected_z = expected_y == 0ULL ? 0ULL :
        (rows + expected_y - 1ULL) / expected_y;
    if (scores == nullptr || pool_validity == nullptr ||
        sequence_lengths == nullptr || query_positions == nullptr ||
        query_validity == nullptr || tail_validity == nullptr ||
        output_indices == nullptr ||
        batch == 0U || query_count == 0U ||
        query_count > GLM53_DSA_RX_MAX_QUERIES || pool_count == 0U ||
        pool_count > GLM53_DSA_RX_MAX_POOLS || kv_capacity == 0U ||
        kv_capacity > GLM53_DSA_RX_MAX_POSITIONS ||
        pool_count > (kv_capacity + GLM53_DSA_RX_KPOOL - 1U) / GLM53_DSA_RX_KPOOL ||
        blockDim.x != GLM53_DSA_RX_THREADS || gridDim.x != 1U ||
        (unsigned long long)gridDim.y != expected_y ||
        (unsigned long long)gridDim.z != expected_z ||
        expected_z > GLM53_DSA_RX_MAX_GRID_YZ) {
        return;
    }
    const unsigned long long row =
        (unsigned long long)blockIdx.y + (unsigned long long)gridDim.y * blockIdx.z;
    if (row >= rows) {
        return;
    }
    const unsigned lane = threadIdx.x;
    const unsigned long long output_base = row * GLM53_DSA_RX_OUTPUT_WIDTH;

    const unsigned long long batch_index = row / query_count;
    const unsigned sequence_length =
        (__ldg(&query_validity[row]) != 0U) ? __ldg(&sequence_lengths[batch_index]) : 0U;
    const unsigned query_position =
        (sequence_length != 0U) ? __ldg(&query_positions[row]) : 0U;
    const unsigned complete_pools = sequence_length / GLM53_DSA_RX_KPOOL;

    if (sequence_length == 0U || sequence_length > kv_capacity ||
        query_position >= sequence_length || complete_pools > pool_count) {
        for (unsigned index = lane; index < GLM53_DSA_RX_OUTPUT_WIDTH; index += GLM53_DSA_RX_THREADS) {
            output_indices[output_base + index] = -1;
        }
        return;
    }

    const unsigned visible_end = (query_position + 1U) / GLM53_DSA_RX_KPOOL;
    const unsigned limit = min(min(pool_count, complete_pools), visible_end);
    const float * row_scores = scores + row * pool_count;
    const unsigned char * validity = pool_validity + batch_index * pool_count;
    const bool vec4_aligned =
        ((((uintptr_t)row_scores) & 15ULL) == 0ULL) &&
        ((((uintptr_t)validity) & 3ULL) == 0ULL);
    const unsigned vec_limit = vec4_aligned ? (limit & ~3U) : 0U;

    __shared__ unsigned histogram[256];
    __shared__ unsigned long long prefix_shared;
    __shared__ unsigned remaining_shared;
    __shared__ unsigned admitted_shared;
    __shared__ unsigned done_shared;
    __shared__ unsigned long long selected_keys[GLM53_DSA_RX_SELECTED];
    __shared__ unsigned selected_count_shared;

    if (limit <= GLM53_DSA_RX_SELECTED) {
        // Fast path: admitted <= limit <= 512, so all admitted pools are selected!
        if (lane == 0U) {
            selected_count_shared = 0U;
        }
        __syncthreads();
        for (unsigned pool = lane; pool < limit; pool += GLM53_DSA_RX_THREADS) {
            if (__ldg(&validity[pool]) == 0U) continue;
            const float eff = glm53_rx_eff_score(row_scores, validity, pool, successor_cofetch);
            glm53_rx_gather_push(selected_keys, &selected_count_shared, glm53_rx_key(eff, pool));
        }
        __syncthreads();
    } else {
        // Fused Pass 0: compute shift=56 histogram AND total admitted count in 1 scan!
        histogram[lane] = 0U;
        if (lane == 0U) {
            prefix_shared = 0ULL;
            done_shared = 0U;
            selected_count_shared = 0U;
        }
        __syncthreads();

        for (unsigned base = lane * 4U; base < vec_limit; base += GLM53_DSA_RX_THREADS * 4U) {
            const unsigned vpack = __ldg((const unsigned *)(validity + base));
            if (vpack == 0U) continue;
            const float4 s4 = __ldg((const float4 *)(row_scores + base));
            float prev_s = 0.0f;
            unsigned char prev_v = 0U;
            if (successor_cofetch && base > 0U) {
                prev_v = __ldg(&validity[base - 1U]);
                if (prev_v != 0U) prev_s = __ldg(&row_scores[base - 1U]);
            }
            const float raw_arr[4] = {s4.x, s4.y, s4.z, s4.w};
            #pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                const unsigned char cur_v = (unsigned char)((vpack >> (i * 8U)) & 0xffU);
                if (cur_v != 0U) {
                    const float eff = successor_cofetch
                        ? glm53_rx_promote(raw_arr[i], prev_s, prev_v)
                        : raw_arr[i];
                    const unsigned hi = glm53_rx_score_hi(eff);
                    glm53_rx_hist_add(histogram, hi >> 24U);
                }
                prev_s = raw_arr[i];
                prev_v = cur_v;
            }
        }
        for (unsigned pool = vec_limit + lane; pool < limit; pool += GLM53_DSA_RX_THREADS) {
            if (__ldg(&validity[pool]) == 0U) continue;
            const float eff = glm53_rx_eff_score(row_scores, validity, pool, successor_cofetch);
            const unsigned hi = glm53_rx_score_hi(eff);
            glm53_rx_hist_add(histogram, hi >> 24U);
        }
        __syncthreads();

        // Parallel sum of histogram[0..255] gives exact `admitted` count!
        {
            unsigned c = histogram[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                c += __shfl_xor_sync(0xffffffffU, c, off);
            }
            __shared__ unsigned warp_adm[8];
            if ((lane & 31U) == 0U) warp_adm[lane >> 5U] = c;
            __syncthreads();
            if (lane == 0U) {
                const unsigned adm = warp_adm[0] + warp_adm[1] + warp_adm[2] + warp_adm[3] +
                                     warp_adm[4] + warp_adm[5] + warp_adm[6] + warp_adm[7];
                admitted_shared = adm;
                if (adm > GLM53_DSA_RX_SELECTED) {
                    unsigned need = GLM53_DSA_RX_SELECTED;
                    unsigned digit = 255U;
                    for (;; --digit) {
                        const unsigned count = histogram[digit];
                        if (count >= need) {
                            if (count == need) done_shared = 1U;
                            break;
                        }
                        need -= count;
                        if (digit == 0U) break;
                    }
                    prefix_shared = ((unsigned long long)digit << 56);
                    remaining_shared = need;
                } else {
                    done_shared = 1U;
                }
            }
            __syncthreads();
        }

        unsigned long long threshold = 0ULL;
        if (admitted_shared > GLM53_DSA_RX_SELECTED) {
            unsigned long long mask = 0xff00000000000000ULL;
            for (int shift = 48; shift >= 0 && done_shared == 0U; shift -= 8) {
                histogram[lane] = 0U;
                __syncthreads();
                const unsigned long long prefix = prefix_shared;

                for (unsigned base = lane * 4U; base < vec_limit; base += GLM53_DSA_RX_THREADS * 4U) {
                    const unsigned vpack = __ldg((const unsigned *)(validity + base));
                    if (vpack == 0U) continue;
                    const float4 s4 = __ldg((const float4 *)(row_scores + base));
                    float prev_s = 0.0f;
                    unsigned char prev_v = 0U;
                    if (successor_cofetch && base > 0U) {
                        prev_v = __ldg(&validity[base - 1U]);
                        if (prev_v != 0U) prev_s = __ldg(&row_scores[base - 1U]);
                    }
                    const float raw_arr[4] = {s4.x, s4.y, s4.z, s4.w};
                    #pragma unroll
                    for (unsigned i = 0U; i < 4U; ++i) {
                        const unsigned char cur_v = (unsigned char)((vpack >> (i * 8U)) & 0xffU);
                        if (cur_v != 0U) {
                            const float eff = successor_cofetch
                                ? glm53_rx_promote(raw_arr[i], prev_s, prev_v)
                                : raw_arr[i];
                            const unsigned long long key = glm53_rx_key(eff, base + i);
                            if ((key & mask) == prefix) {
                                glm53_rx_hist_add(histogram, (unsigned)(key >> shift) & 255U);
                            }
                        }
                        prev_s = raw_arr[i];
                        prev_v = cur_v;
                    }
                }
                for (unsigned pool = vec_limit + lane; pool < limit; pool += GLM53_DSA_RX_THREADS) {
                    if (__ldg(&validity[pool]) == 0U) continue;
                    const float eff = glm53_rx_eff_score(row_scores, validity, pool, successor_cofetch);
                    const unsigned long long key = glm53_rx_key(eff, pool);
                    if ((key & mask) == prefix) {
                        glm53_rx_hist_add(histogram, (unsigned)(key >> shift) & 255U);
                    }
                }
                __syncthreads();
                if (lane == 0U) {
                    unsigned need = remaining_shared;
                    unsigned digit = 255U;
                    for (;; --digit) {
                        const unsigned count = histogram[digit];
                        if (count >= need) {
                            if (count == need) done_shared = 1U;
                            break;
                        }
                        need -= count;
                        if (digit == 0U) break;
                    }
                    prefix_shared = prefix | ((unsigned long long)digit << shift);
                    remaining_shared = need;
                }
                __syncthreads();
                mask |= 255ULL << shift;
            }
            threshold = prefix_shared;
        }

        // Vectorized + warp-aggregated gather of all keys >= threshold
        for (unsigned base = lane * 4U; base < vec_limit; base += GLM53_DSA_RX_THREADS * 4U) {
            const unsigned vpack = __ldg((const unsigned *)(validity + base));
            if (vpack == 0U) continue;
            const float4 s4 = __ldg((const float4 *)(row_scores + base));
            float prev_s = 0.0f;
            unsigned char prev_v = 0U;
            if (successor_cofetch && base > 0U) {
                prev_v = __ldg(&validity[base - 1U]);
                if (prev_v != 0U) prev_s = __ldg(&row_scores[base - 1U]);
            }
            const float raw_arr[4] = {s4.x, s4.y, s4.z, s4.w};
            #pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                const unsigned char cur_v = (unsigned char)((vpack >> (i * 8U)) & 0xffU);
                if (cur_v != 0U) {
                    const float eff = successor_cofetch
                        ? glm53_rx_promote(raw_arr[i], prev_s, prev_v)
                        : raw_arr[i];
                    const unsigned long long key = glm53_rx_key(eff, base + i);
                    if (key >= threshold) {
                        glm53_rx_gather_push(selected_keys, &selected_count_shared, key);
                    }
                }
                prev_s = raw_arr[i];
                prev_v = cur_v;
            }
        }
        for (unsigned pool = vec_limit + lane; pool < limit; pool += GLM53_DSA_RX_THREADS) {
            if (__ldg(&validity[pool]) == 0U) continue;
            const float eff = glm53_rx_eff_score(row_scores, validity, pool, successor_cofetch);
            const unsigned long long key = glm53_rx_key(eff, pool);
            if (key >= threshold) {
                glm53_rx_gather_push(selected_keys, &selected_count_shared, key);
            }
        }
        __syncthreads();
    }

    const unsigned want = min(selected_count_shared, GLM53_DSA_RX_SELECTED);
    for (unsigned slot = want + lane; slot < GLM53_DSA_RX_SELECTED; slot += GLM53_DSA_RX_THREADS) {
        selected_keys[slot] = 0ULL;
    }
    __syncthreads();

    // Descending bitonic sort of 512 keys: warp-shuffle for stride <= 16 (zero barriers!).
    const unsigned wlane = lane & 31U;
    for (unsigned width = 2U; width <= GLM53_DSA_RX_SELECTED; width <<= 1U) {
        unsigned stride = width >> 1U;
        for (; stride >= 32U; stride >>= 1U) {
            for (unsigned item = lane; item < GLM53_DSA_RX_SELECTED; item += GLM53_DSA_RX_THREADS) {
                const unsigned partner = item ^ stride;
                if (partner > item) {
                    const bool descending = (item & width) == 0U;
                    const unsigned long long a = selected_keys[item];
                    const unsigned long long b = selected_keys[partner];
                    if (descending ? (a < b) : (a > b)) {
                        selected_keys[item] = b;
                        selected_keys[partner] = a;
                    }
                }
            }
            __syncthreads();
        }
        if (stride != 0U) {
            unsigned long long k0 = selected_keys[lane];
            unsigned long long k1 = selected_keys[lane + GLM53_DSA_RX_THREADS];
            const bool desc0 = (lane & width) == 0U;
            const bool desc1 = ((lane + GLM53_DSA_RX_THREADS) & width) == 0U;
            for (unsigned s = stride; s != 0U; s >>= 1U) {
                const bool upper = (wlane & s) != 0U;
                const unsigned long long p0 = glm53_rx_shfl_xor_u64(k0, (int)s);
                const unsigned long long p1 = glm53_rx_shfl_xor_u64(k1, (int)s);
                if (desc0 ? (upper ? (k0 > p0) : (k0 < p0))
                          : (upper ? (k0 < p0) : (k0 > p0))) {
                    k0 = p0;
                }
                if (desc1 ? (upper ? (k1 > p1) : (k1 < p1))
                          : (upper ? (k1 < p1) : (k1 > p1))) {
                    k1 = p1;
                }
            }
            selected_keys[lane] = k0;
            selected_keys[lane + GLM53_DSA_RX_THREADS] = k1;
            __syncthreads();
        }
    }

    const unsigned expanded_end = want * GLM53_DSA_RX_KPOOL;
    for (unsigned output = lane; output < expanded_end; output += GLM53_DSA_RX_THREADS) {
        const unsigned rank = output >> 2U;
        const unsigned offset = output & 3U;
        const unsigned pool = 0xffffffffU - (unsigned)(selected_keys[rank] & 0xffffffffULL);
        output_indices[output_base + output] = (int)(pool * GLM53_DSA_RX_KPOOL + offset);
    }
    // Only fill -1 on the unwritten suffix [expanded_end .. 2051) before writing tail!
    for (unsigned index = expanded_end + lane; index < GLM53_DSA_RX_OUTPUT_WIDTH;
         index += GLM53_DSA_RX_THREADS) {
        output_indices[output_base + index] = -1;
    }
    __syncthreads();

    if (lane == 0U) {
        const unsigned tail_output = expanded_end;
        const unsigned visible_count = query_position + 1U;
        const unsigned tail_count = visible_count % GLM53_DSA_RX_KPOOL;
        const unsigned tail_start = visible_count - tail_count;
        #pragma unroll
        for (unsigned offset = 0U; offset < GLM53_DSA_RX_KPOOL - 1U; ++offset) {
            const unsigned index = tail_start + offset;
            const unsigned pool = index / GLM53_DSA_RX_KPOOL;
            const unsigned slot = index % GLM53_DSA_RX_KPOOL;
            const bool valid = pool < complete_pools
                ? __ldg(&pool_validity[batch_index * pool_count + pool]) != 0U
                : (slot < GLM53_DSA_RX_KPOOL - 1U &&
                   __ldg(&tail_validity[batch_index * (GLM53_DSA_RX_KPOOL - 1U) + slot]) != 0U);
            if (offset < tail_count && index < sequence_length && valid) {
                output_indices[output_base + tail_output + offset] = (int)index;
            }
        }
    }
}
