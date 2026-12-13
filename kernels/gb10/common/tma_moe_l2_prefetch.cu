// SPDX-License-Identifier: AGPL-3.0-only
//
// Speculative TMA / L2 Expert Prefetching Kernels for Blackwell (sm_121a / sm_120a).
//
// Prefetches predicted top_k MoE expert weight slices into L2 cache asynchronously
// while attention / GDN runs on another stream or prior to routed MoE dispatch.
//
// Features:
//   - On sm_120+ (Blackwell), uses warp-elected `cp.async.bulk.prefetch.L2.global`
//     (TMA bulk L2 prefetch) on 16-byte-aligned interior chunks (64 KiB per command)
//     and coalesced warp-level `prefetch.global.L2` for unaligned/tail cache lines.
//   - On older architectures (< sm_120), falls back safely to coalesced warp-level
//     `prefetch.global.L2` at 128-byte cache-line granularity.
//   - Zero shared memory, zero dynamic allocations, zero stack / zero register spills.
//
// Launch convention for both kernels:
//   Grid : (blocks_per_expert, top_k, 1)   (blocks_per_expert >= 1)
//   Block: (128, 1, 1)                     (4 warps; any multiple of 32 works)

#include <stdint.h>

namespace tma_moe_l2_detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
static constexpr uint32_t kTmaAlignBytes  = 16u;
static constexpr uint32_t kTmaChunkBytes  = 65536u;
#else
static constexpr uint32_t kCacheLineBytes = 128u;
#endif

__device__ __forceinline__ void prefetch_l2_line(const uint8_t* ptr) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
__device__ __forceinline__ void prefetch_l2_tma_bulk(const uint8_t* ptr, uint32_t nbytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ptr), "r"(nbytes));
}
#endif

// Prefetches [ptr, ptr + nbytes) into L2 using TMA bulk prefetch on sm_120+
// with safe coalesced `prefetch.global.L2` fallback for unaligned tails or < sm_120.
__device__ __forceinline__ void prefetch_range_l2(
    const uint8_t* __restrict__ ptr,
    uint32_t nbytes
) {
    if (ptr == nullptr || nbytes == 0u) {
        return;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;

    // Align start address up to 16 bytes for cp.async.bulk.prefetch.L2.global.
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(ptr);
    const uint32_t misalign = static_cast<uint32_t>(raw_addr & (kTmaAlignBytes - 1u));
    const uint32_t head_pad = (misalign == 0u) ? 0u : (kTmaAlignBytes - misalign);

    if (head_pad > 0u && blockIdx.x == 0u && tid == 0u) {
        prefetch_l2_line(ptr);
    }

    if (nbytes <= head_pad) {
        return;
    }

    const uint8_t* aligned_ptr = ptr + head_pad;
    const uint32_t aligned_bytes = nbytes - head_pad;
    const uint32_t bulk_bytes = aligned_bytes & ~(kTmaAlignBytes - 1u);
    const uint32_t tail_bytes = aligned_bytes - bulk_bytes;

    // Partition 64 KiB TMA chunks across all warps in the grid's X dimension.
    // Only lane 0 of each warp issues the hardware bulk prefetch command.
    if (lane == 0u && bulk_bytes > 0u) {
        const uint32_t total_warps = gridDim.x * warps_per_block;
        const uint32_t global_warp = blockIdx.x * warps_per_block + warp_id;
        const uint32_t num_chunks = (bulk_bytes + kTmaChunkBytes - 1u) / kTmaChunkBytes;

        for (uint32_t c = global_warp; c < num_chunks; c += total_warps) {
            const uint32_t off = c * kTmaChunkBytes;
            const uint32_t rem = bulk_bytes - off;
            const uint32_t len = (rem < kTmaChunkBytes) ? rem : kTmaChunkBytes;
            prefetch_l2_tma_bulk(aligned_ptr + off, len);
        }
    }

    if (tail_bytes > 0u && blockIdx.x == 0u && tid == 0u) {
        prefetch_l2_line(aligned_ptr + bulk_bytes);
    }
#else
    // Coalesced warp-level L2 cache-line prefetch fallback for < sm_120.
    const uint32_t total_threads = gridDim.x * blockDim.x;
    const uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t num_lines = (nbytes + kCacheLineBytes - 1u) / kCacheLineBytes;

    for (uint32_t line = global_tid; line < num_lines; line += total_threads) {
        prefetch_l2_line(ptr + static_cast<uint64_t>(line) * kCacheLineBytes);
    }
#endif
}

} // namespace tma_moe_l2_detail

// Generic MoE expert L2 prefetch kernel over a contiguous [E, expert_stride_bytes] u8 table.
//   base_ptr            : device pointer to expert 0
//   expert_ids          : [top_k] int32_t predicted/active expert IDs (negative IDs skipped)
//   expert_stride_bytes : byte stride between consecutive experts in base_ptr
//   bytes_per_expert    : active payload bytes to prefetch per expert (<= expert_stride_bytes)
//   top_k               : number of entries in expert_ids
extern "C" __global__ __launch_bounds__(128, 4) void moe_l2_prefetch_experts_u8(
    const uint8_t* __restrict__ base_ptr,
    const int32_t* __restrict__ expert_ids,
    uint64_t expert_stride_bytes,
    uint32_t bytes_per_expert,
    uint32_t top_k
) {
    if (base_ptr == nullptr || expert_ids == nullptr || bytes_per_expert == 0u || top_k == 0u) {
        return;
    }

    for (uint32_t k = blockIdx.y; k < top_k; k += gridDim.y) {
        const int32_t eid = expert_ids[k];
        if (eid < 0) {
            continue;
        }
        const uint8_t* expert_ptr =
            base_ptr + static_cast<uint64_t>(static_cast<uint32_t>(eid)) * expert_stride_bytes;
        tma_moe_l2_detail::prefetch_range_l2(expert_ptr, bytes_per_expert);
    }
}

// Specialized QTIP MoE L2 prefetch kernel for (w13_q, w13_rs, w2_q, w2_rs) tables.
//   w13_q / w13_rs : gate+up quantized codes and row scales tables (nullable to skip)
//   w2_q  / w2_rs  : down_proj quantized codes and row scales tables (nullable to skip)
//   expert_ids     : [top_k] int32_t predicted/active expert IDs (negative IDs skipped)
//   *_stride_bytes : byte stride between consecutive experts in each table
//   *_bytes        : active payload bytes to prefetch per expert in each table
//   top_k          : number of entries in expert_ids
extern "C" __global__ __launch_bounds__(128, 4) void moe_l2_prefetch_qtip_experts(
    const uint8_t* __restrict__ w13_q,
    const uint8_t* __restrict__ w13_rs,
    const uint8_t* __restrict__ w2_q,
    const uint8_t* __restrict__ w2_rs,
    const int32_t* __restrict__ expert_ids,
    uint64_t w13_q_stride_bytes,
    uint32_t w13_q_bytes,
    uint64_t w13_rs_stride_bytes,
    uint32_t w13_rs_bytes,
    uint64_t w2_q_stride_bytes,
    uint32_t w2_q_bytes,
    uint64_t w2_rs_stride_bytes,
    uint32_t w2_rs_bytes,
    uint32_t top_k
) {
    if (expert_ids == nullptr || top_k == 0u) {
        return;
    }

    for (uint32_t k = blockIdx.y; k < top_k; k += gridDim.y) {
        const int32_t eid = expert_ids[k];
        if (eid < 0) {
            continue;
        }
        const uint64_t ueid = static_cast<uint64_t>(static_cast<uint32_t>(eid));

        if (w13_q != nullptr && w13_q_bytes > 0u) {
            tma_moe_l2_detail::prefetch_range_l2(w13_q + ueid * w13_q_stride_bytes, w13_q_bytes);
        }
        if (w13_rs != nullptr && w13_rs_bytes > 0u) {
            tma_moe_l2_detail::prefetch_range_l2(w13_rs + ueid * w13_rs_stride_bytes, w13_rs_bytes);
        }
        if (w2_q != nullptr && w2_q_bytes > 0u) {
            tma_moe_l2_detail::prefetch_range_l2(w2_q + ueid * w2_q_stride_bytes, w2_q_bytes);
        }
        if (w2_rs != nullptr && w2_rs_bytes > 0u) {
            tma_moe_l2_detail::prefetch_range_l2(w2_rs + ueid * w2_rs_stride_bytes, w2_rs_bytes);
        }
    }
}

// Pointer-table MoE L2 prefetch kernel for NVFP4 / FP8 routed expert tables
// (`gate_ptrs[eid]`, `up_ptrs[eid]`, `down_ptrs[eid]`, each nullable to skip).
//   gate_ptrs / up_ptrs / down_ptrs : device arrays of per-expert weight pointers
//   expert_ids                      : [total_picks] uint32_t active expert IDs
//   gate_up_bytes                   : bytes per expert in gate_ptrs and up_ptrs
//   down_bytes                      : bytes per expert in down_ptrs
//   total_picks                     : number of entries in expert_ids (rows * top_k)
extern "C" __global__ __launch_bounds__(128, 4) void moe_l2_prefetch_expert_ptrs(
    const uint8_t* const* __restrict__ gate_ptrs,
    const uint8_t* const* __restrict__ up_ptrs,
    const uint8_t* const* __restrict__ down_ptrs,
    const uint32_t* __restrict__ expert_ids,
    uint32_t gate_up_bytes,
    uint32_t down_bytes,
    uint32_t total_picks
) {
    if (expert_ids == nullptr || total_picks == 0u) {
        return;
    }

    for (uint32_t k = blockIdx.y; k < total_picks; k += gridDim.y) {
        const uint32_t eid = expert_ids[k];

        if (gate_ptrs != nullptr && gate_up_bytes > 0u) {
            tma_moe_l2_detail::prefetch_range_l2(gate_ptrs[eid], gate_up_bytes);
        }
        if (up_ptrs != nullptr && gate_up_bytes > 0u) {
            tma_moe_l2_detail::prefetch_range_l2(up_ptrs[eid], gate_up_bytes);
        }
        if (down_ptrs != nullptr && down_bytes > 0u) {
            tma_moe_l2_detail::prefetch_range_l2(down_ptrs[eid], down_bytes);
        }
    }
}

// Deduplicated worklist-driven down-projection L2 prefetch kernel.
// Consumes `unique_first_slot[0..max_worklist_ctas]` produced by `moe_build_unique_worklist_e512`
// (entries == 0xFFFFFFFFu are skipped), prefetching ONLY `down_ptrs[expert_ids[slot]]`
// capped at `max_unique_prefetch` experts so active L2 footprint stays within 16 MiB.
extern "C" __global__ __launch_bounds__(128, 4) void moe_l2_prefetch_worklist_down_ptrs(
    const uint8_t* const* __restrict__ down_ptrs,
    const uint32_t* __restrict__ expert_ids,
    const uint32_t* __restrict__ unique_first_slot,
    uint32_t max_worklist_ctas,
    uint32_t down_bytes,
    uint32_t max_unique_prefetch
) {
    if (down_ptrs == nullptr || expert_ids == nullptr || unique_first_slot == nullptr ||
        down_bytes == 0u || max_worklist_ctas == 0u || max_unique_prefetch == 0u) {
        return;
    }

    const uint32_t limit =
        (max_worklist_ctas < max_unique_prefetch) ? max_worklist_ctas : max_unique_prefetch;
    for (uint32_t u = blockIdx.y; u < limit; u += gridDim.y) {
        const uint32_t slot = unique_first_slot[u];
        if (slot == 0xFFFFFFFFu) {
            break;
        }
        const uint32_t eid = expert_ids[slot];
        tma_moe_l2_detail::prefetch_range_l2(down_ptrs[eid], down_bytes);
    }
}
