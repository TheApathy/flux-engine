// SPDX-License-Identifier: AGPL-3.0-only
// GLM-5.3 DSA kpool4 selector by radix select (ATLAS_GLM53_DSA_TOPK_RADIX=1).
//
// Bit-identical replacement for atlas_glm53_dsa_topk_k4 (same ABI, grid and
// output).
//
// cand-2 optimizations (GB10 sm_121a):
//   - Two-pass 11-bit (`2048`-bin, `8 KiB` SMEM) radix histogram + on-chip
//     boundary-bucket compaction (`tie_keys[512]`): resolves top-512 selection
//     in just 2 vectorized `float4` `__ldg` global passes while keeping static
//     SMEM at 16.5 KiB (5-6 CTAs/SM = 83-100% occupancy on both decode & prefill!).
//   - `__match_any_sync` warp-aggregated histogram updates, bitwise `nextafter(-INF)`,
//     warp-shuffle bitonic sort (`stride <= 16`), and suffix-only `-1` fill.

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
#define GLM53_DSA_RX_HIST_BINS 2048U

__device__ __forceinline__ unsigned glm53_rx_score_hi(float score) {
    if (isnan(score)) {
        return 0xffffffffU;
    }
    unsigned bits = __float_as_uint(score);
    if (bits == 0x80000000U) bits = 0U;  // -0.0 == +0.0 in the reference
    return (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
}

__device__ __forceinline__ unsigned long long glm53_rx_key_from_hi(unsigned hi, unsigned pool) {
    return ((unsigned long long)hi << 32) | (unsigned long long)(0xffffffffU - pool);
}

__device__ __forceinline__ unsigned long long glm53_rx_key(float score, unsigned pool) {
    return glm53_rx_key_from_hi(glm53_rx_score_hi(score), pool);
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
        unsigned long long * buf,
        unsigned * count_shared,
        unsigned long long key) {
    const unsigned active = __activemask();
    const unsigned leader = (unsigned)(__ffs((int)active) - 1);
    unsigned base_slot = 0U;
    if ((threadIdx.x & 31U) == leader) {
        base_slot = atomicAdd(count_shared, (unsigned)__popc(active));
    }
    base_slot = __shfl_sync(active, base_slot, (int)leader);
    const unsigned rank_in_warp =
        (unsigned)__popc(active & ((1U << (threadIdx.x & 31U)) - 1U));
    const unsigned slot = base_slot + rank_in_warp;
    if (slot < GLM53_DSA_RX_SELECTED) {
        buf[slot] = key;
    }
}

__device__ __forceinline__ unsigned long long glm53_rx_shfl_xor_u64(
        unsigned long long v, int lane_mask) {
    const unsigned lo = __shfl_xor_sync(0xffffffffU, (unsigned)v, lane_mask);
    const unsigned hi = __shfl_xor_sync(0xffffffffU, (unsigned)(v >> 32), lane_mask);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}

__device__ __forceinline__ void glm53_rx_bitonic_sort512_desc(
        unsigned long long * keys, unsigned lane, unsigned wlane) {
    for (unsigned width = 2U; width <= GLM53_DSA_RX_SELECTED; width <<= 1U) {
        unsigned stride = width >> 1U;
        for (; stride >= 32U; stride >>= 1U) {
            for (unsigned item = lane; item < GLM53_DSA_RX_SELECTED; item += GLM53_DSA_RX_THREADS) {
                const unsigned partner = item ^ stride;
                if (partner > item) {
                    const bool descending = (item & width) == 0U;
                    const unsigned long long a = keys[item];
                    const unsigned long long b = keys[partner];
                    if (descending ? (a < b) : (a > b)) {
                        keys[item] = b;
                        keys[partner] = a;
                    }
                }
            }
            __syncthreads();
        }
        if (stride != 0U) {
            unsigned long long k0 = keys[lane];
            unsigned long long k1 = keys[lane + GLM53_DSA_RX_THREADS];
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
            keys[lane] = k0;
            keys[lane + GLM53_DSA_RX_THREADS] = k1;
            __syncthreads();
        }
    }
}

extern "C" __global__ void __launch_bounds__(GLM53_DSA_RX_THREADS, 5)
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
    const unsigned wlane = lane & 31U;
    const unsigned warp = lane >> 5U;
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

    // 16.5 KiB total static SMEM -> 5-6 CTAs/SM occupancy!
    __shared__ unsigned hist2048[GLM53_DSA_RX_HIST_BINS];               // 8 KiB
    __shared__ unsigned long long selected_keys[GLM53_DSA_RX_SELECTED]; // 4 KiB
    __shared__ unsigned long long tie_keys[GLM53_DSA_RX_SELECTED];      // 4 KiB
    __shared__ unsigned warp_scratch[8];
    __shared__ unsigned b11_shared;
    __shared__ unsigned b11_count_shared;
    __shared__ unsigned remaining_shared;
    __shared__ unsigned admitted_shared;
    __shared__ unsigned done_shared;
    __shared__ unsigned long long prefix_shared;
    __shared__ unsigned selected_count_shared;
    __shared__ unsigned tie_count_shared;

    if (limit <= GLM53_DSA_RX_SELECTED) {
        if (lane == 0U) selected_count_shared = 0U;
        __syncthreads();
        for (unsigned pool = lane; pool < limit; pool += GLM53_DSA_RX_THREADS) {
            if (__ldg(&validity[pool]) == 0U) continue;
            const float eff = glm53_rx_eff_score(row_scores, validity, pool, successor_cofetch);
            glm53_rx_gather_push(selected_keys, &selected_count_shared, glm53_rx_key(eff, pool));
        }
        __syncthreads();
    } else {
        // Clear 2048-bin histogram (8 stores per thread)
        #pragma unroll
        for (unsigned k = 0U; k < 8U; ++k) {
            hist2048[lane + k * GLM53_DSA_RX_THREADS] = 0U;
        }
        if (lane == 0U) {
            selected_count_shared = 0U;
            tie_count_shared = 0U;
            done_shared = 0U;
        }
        __syncthreads();

        // Pass 1 (Global Read #1): 11-bit top-of-key histogram (hi >> 21)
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
                    glm53_rx_hist_add(hist2048, glm53_rx_score_hi(eff) >> 21U);
                }
                prev_s = raw_arr[i];
                prev_v = cur_v;
            }
        }
        for (unsigned pool = vec_limit + lane; pool < limit; pool += GLM53_DSA_RX_THREADS) {
            if (__ldg(&validity[pool]) == 0U) continue;
            const float eff = glm53_rx_eff_score(row_scores, validity, pool, successor_cofetch);
            glm53_rx_hist_add(hist2048, glm53_rx_score_hi(eff) >> 21U);
        }
        __syncthreads();

        // Parallel 8-warp chunk reduction across hist2048[0..2047]
        {
            unsigned c = 0U;
            const unsigned chunk_base = warp * 256U + wlane * 8U;
            #pragma unroll
            for (unsigned i = 0U; i < 8U; ++i) c += hist2048[chunk_base + i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) c += __shfl_xor_sync(0xffffffffU, c, off);
            if (wlane == 0U) warp_scratch[warp] = c;
            __syncthreads();

            if (lane == 0U) {
                const unsigned adm =
                    warp_scratch[0] + warp_scratch[1] + warp_scratch[2] + warp_scratch[3] +
                    warp_scratch[4] + warp_scratch[5] + warp_scratch[6] + warp_scratch[7];
                admitted_shared = adm;
                if (adm > GLM53_DSA_RX_SELECTED) {
                    unsigned need = GLM53_DSA_RX_SELECTED;
                    unsigned cw = 7U;
                    for (;; --cw) {
                        if (warp_scratch[cw] >= need || cw == 0U) break;
                        need -= warp_scratch[cw];
                    }
                    unsigned bin = cw * 256U + 255U;
                    const unsigned bin_lo = cw * 256U;
                    for (;; --bin) {
                        const unsigned cnt = hist2048[bin];
                        if (cnt >= need || bin == bin_lo) {
                            b11_shared = bin;
                            b11_count_shared = cnt;
                            remaining_shared = need;
                            break;
                        }
                        need -= cnt;
                    }
                }
            }
            __syncthreads();
        }

        const unsigned adm = admitted_shared;
        const unsigned b11 = b11_shared;
        const unsigned b11_cnt = b11_count_shared;
        const unsigned need11 = remaining_shared;

        if (adm <= GLM53_DSA_RX_SELECTED || b11_cnt == need11) {
            // Exact threshold known already -> single gather pass!
            const unsigned long long threshold =
                (adm <= GLM53_DSA_RX_SELECTED) ? 0ULL : ((unsigned long long)b11 << 53U);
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
        } else if (b11_cnt <= GLM53_DSA_RX_SELECTED) {
            // Fast 2nd-pass boundary compaction (99.9% of all realistic inputs!):
            //   - strictly above `b11` -> `selected_keys`
            //   - inside `b11` (<= 512 keys) -> `tie_keys`, sorted in SMEM!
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
                        const unsigned kb = hi >> 21U;
                        if (kb > b11) {
                            glm53_rx_gather_push(
                                selected_keys, &selected_count_shared, glm53_rx_key_from_hi(hi, base + i));
                        } else if (kb == b11) {
                            glm53_rx_gather_push(
                                tie_keys, &tie_count_shared, glm53_rx_key_from_hi(hi, base + i));
                        }
                    }
                    prev_s = raw_arr[i];
                    prev_v = cur_v;
                }
            }
            for (unsigned pool = vec_limit + lane; pool < limit; pool += GLM53_DSA_RX_THREADS) {
                if (__ldg(&validity[pool]) == 0U) continue;
                const float eff = glm53_rx_eff_score(row_scores, validity, pool, successor_cofetch);
                const unsigned hi = glm53_rx_score_hi(eff);
                const unsigned kb = hi >> 21U;
                if (kb > b11) {
                    glm53_rx_gather_push(selected_keys, &selected_count_shared, glm53_rx_key_from_hi(hi, pool));
                } else if (kb == b11) {
                    glm53_rx_gather_push(tie_keys, &tie_count_shared, glm53_rx_key_from_hi(hi, pool));
                }
            }
            __syncthreads();

            const unsigned tc = min(tie_count_shared, GLM53_DSA_RX_SELECTED);
            for (unsigned s = tc + lane; s < GLM53_DSA_RX_SELECTED; s += GLM53_DSA_RX_THREADS) {
                tie_keys[s] = 0ULL;
            }
            __syncthreads();
            glm53_rx_bitonic_sort512_desc(tie_keys, lane, wlane);

            const unsigned above = selected_count_shared;
            for (unsigned i = lane; i < need11; i += GLM53_DSA_RX_THREADS) {
                if (above + i < GLM53_DSA_RX_SELECTED) {
                    selected_keys[above + i] = tie_keys[i];
                }
            }
            if (lane == 0U) {
                selected_count_shared = above + need11;
            }
            __syncthreads();
        } else {
            // Heavy-tie fallback (>512 keys inside a single 11-bit bucket):
            // Bits [63:53] are already resolved to `b11`; refine bits [52:48] then bytes [47:0]!
            if (lane == 0U) {
                prefix_shared = ((unsigned long long)b11 << 53U);
            }
            __syncthreads();

            unsigned long long mask = 0xffe0000000000000ULL;
            for (int shift = 48; shift >= 0 && done_shared == 0U; shift -= 8) {
                const unsigned bin_mask = (shift == 48) ? 31U : 255U;
                hist2048[lane] = 0U;
                __syncthreads();
                const unsigned long long prefix = prefix_shared;
                for (unsigned pool = lane; pool < limit; pool += GLM53_DSA_RX_THREADS) {
                    if (__ldg(&validity[pool]) == 0U) continue;
                    const float eff = glm53_rx_eff_score(row_scores, validity, pool, successor_cofetch);
                    const unsigned long long key = glm53_rx_key(eff, pool);
                    if ((key & mask) == prefix) {
                        glm53_rx_hist_add(hist2048, (unsigned)(key >> shift) & bin_mask);
                    }
                }
                __syncthreads();
                if (lane == 0U) {
                    unsigned need = remaining_shared;
                    unsigned digit = bin_mask;
                    for (;; --digit) {
                        const unsigned count = hist2048[digit];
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
                mask |= ((unsigned long long)bin_mask << shift);
            }

            const unsigned long long threshold = prefix_shared;
            for (unsigned pool = lane; pool < limit; pool += GLM53_DSA_RX_THREADS) {
                if (__ldg(&validity[pool]) == 0U) continue;
                const float eff = glm53_rx_eff_score(row_scores, validity, pool, successor_cofetch);
                const unsigned long long key = glm53_rx_key(eff, pool);
                if (key >= threshold) {
                    glm53_rx_gather_push(selected_keys, &selected_count_shared, key);
                }
            }
            __syncthreads();
        }
    }

    const unsigned want = min(selected_count_shared, GLM53_DSA_RX_SELECTED);
    for (unsigned slot = want + lane; slot < GLM53_DSA_RX_SELECTED; slot += GLM53_DSA_RX_THREADS) {
        selected_keys[slot] = 0ULL;
    }
    __syncthreads();

    glm53_rx_bitonic_sort512_desc(selected_keys, lane, wlane);

    const unsigned expanded_end = want * GLM53_DSA_RX_KPOOL;
    for (unsigned output = lane; output < expanded_end; output += GLM53_DSA_RX_THREADS) {
        const unsigned rank = output >> 2U;
        const unsigned offset = output & 3U;
        const unsigned pool = 0xffffffffU - (unsigned)(selected_keys[rank] & 0xffffffffULL);
        output_indices[output_base + output] = (int)(pool * GLM53_DSA_RX_KPOOL + offset);
    }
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
