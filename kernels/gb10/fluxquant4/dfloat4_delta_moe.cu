// SPDX-License-Identifier: AGPL-3.0-only
//
// Flux Engine — Wave-4 Track 3: Linear-Space `DFloat4` SRAM-LUT Entropy Decoder
// & Cross-Expert `NVFP4` Cluster-Delta MoE Tensor Core Kernel (`sm_121a` GB10).
//
// Mathematical & Architectural Properties:
//   1. ZERO DRAM Decompression Workspace & ZERO `B_c + ΔW_e` Materialization:
//      Each CTA stages only one `(16, tile_k <= 1024)` compressed warp-tile per
//      warp in `O(tile)` Shared Memory (`30.5 KB` total static `smem`/CTA ->
//      3 concurrent CTAs/SM on GB10), decodes `8 x E2M1` nibbles per lane in
//      parallel from a single `2048 x uint16_t` (`4 KB`) canonical Huffman LUT
//      with ZERO inter-thread prefix-sum stalls and ZERO nibble-transpose shuffles,
//      and accumulates `Y = alpha_B * (B_c * X) + alpha_Δ * (ΔW_e * X)` directly
//      inside FP32 Tensor Core accumulator registers via native Blackwell
//      `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`.
//   2. Cache-Hierarchy Partitioning on 24 MB GB10 L2:
//      Shared cluster bases `B_c` are fetched via `ld.global.nc` (`LDG.E.128.CONSTANT`)
//      so shared centroids stay hot in L2 across co-routed experts, whereas unique
//      per-expert `DFloat4` bitstreams stream with `L2::evict_first` cache hints.

#include <cuda_bf16.h>
#include <stdint.h>

#define DF4_M_TILE          16u
#define DF4_WARP_N          16u
#define DF4_WARPS_PER_CTA   2u
#define DF4_CTA_THREADS     (DF4_WARPS_PER_CTA * 32u)
#define DF4_CTA_N           (DF4_WARPS_PER_CTA * DF4_WARP_N)
#define DF4_MMA_K           64u
#define DF4_MAX_TILE_K      1024u
#define DF4_E2M1_LUT_SIZE   2048u
#define DF4_SCALE_LUT_SIZE  1024u
// Max compressed words for one `(16, 1024)` warp-tile:
// 32 lanes * ceil((32*10 + 256*11) / 8) = 12,544 B = 3,136 words + 4 pad words.
#define DF4_MAX_TILE_WORDS  3140u

#if __CUDA_ARCH__ >= 1200
#define DF4_MIN_CTAS_PER_SM 3
#else
#define DF4_MIN_CTAS_PER_SM 2
#endif

// Binary-identical to `atlas_quant::dfloat4::DFloat4WarpTileHeader` (`72` bytes).
struct __align__(4) DFloat4WarpTileHeader {
    uint32_t word_offset;
    uint16_t word_count;
    uint16_t k_steps;
    uint16_t lane_byte_offsets[32];
};

struct __align__(16) DFloat4CtaSmem {
    uint16_t e2m1_lut[DF4_E2M1_LUT_SIZE];                      //  4,096 B (4 KB)
    uint16_t scale_lut[DF4_SCALE_LUT_SIZE];                    //  2,048 B (2 KB)
    uint32_t tile_words[DF4_WARPS_PER_CTA][DF4_MAX_TILE_WORDS]; // 25,120 B (O(tile))
};

// Branchless 3-op SWAR E2M1 `-0.0` (0x8) -> `+0.0` (0x0) canonicalization.
__device__ __forceinline__ uint32_t df4_canon_e2m1_u32(uint32_t w) {
    const uint32_t m = w & 0x77777777u;
    return w & ((m + 0x77777777u) | 0x77777777u);
}

__device__ __forceinline__ uint4 df4_canon_e2m1_u4(uint4 v) {
    return make_uint4(
        df4_canon_e2m1_u32(v.x),
        df4_canon_e2m1_u32(v.y),
        df4_canon_e2m1_u32(v.z),
        df4_canon_e2m1_u32(v.w));
}

__device__ __forceinline__ uint16_t df4_f32_to_bf16_rn(float x) {
    uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return bits;
}

__device__ __forceinline__ unsigned long long df4_l2_evict_first_policy() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint32_t df4_ldg_ef_u32(
    const uint32_t* ptr,
    unsigned long long pol
) {
    uint32_t v;
    asm volatile(
        "ld.global.cs.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 df4_ldg_nc_128(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t df4_ldg_nc_32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

// Hardware 1-cycle `SHF.R.U32` 32-bit unaligned bitstream peek from 4B-aligned `smem`.
__device__ __forceinline__ uint32_t df4_peek32(
    const uint32_t* s_words,
    uint32_t bit_cursor
) {
    const uint32_t w_idx = bit_cursor >> 5;
    return __funnelshift_r(s_words[w_idx], s_words[w_idx + 1u], bit_cursor);
}

// Decodes 4 modal-base delta-coded `UE4M3` scale bytes into one packed `sfb` `uint32_t`.
__device__ __forceinline__ uint32_t df4_decode_scale_sfb(
    const uint32_t* s_words,
    uint32_t& bit_cursor,
    const uint16_t* s_scale_lut,
    uint32_t row_base
) {
    uint32_t win0 = df4_peek32(s_words, bit_cursor);
    const uint32_t e0 = s_scale_lut[win0 & 0x3FFu];
    const uint32_t l0 = e0 >> 8;
    win0 >>= l0;
    const uint32_t e1 = s_scale_lut[win0 & 0x3FFu];
    bit_cursor += l0 + (e1 >> 8);

    uint32_t win1 = df4_peek32(s_words, bit_cursor);
    const uint32_t e2 = s_scale_lut[win1 & 0x3FFu];
    const uint32_t l2 = e2 >> 8;
    win1 >>= l2;
    const uint32_t e3 = s_scale_lut[win1 & 0x3FFu];
    bit_cursor += l2 + (e3 >> 8);

    const uint32_t b0 = (row_base + (e0 & 0xFFu)) & 0x7Fu;
    const uint32_t b1 = (row_base + (e1 & 0xFFu)) & 0x7Fu;
    const uint32_t b2 = (row_base + (e2 & 0xFFu)) & 0x7Fu;
    const uint32_t b3 = (row_base + (e3 & 0xFFu)) & 0x7Fu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Decodes `8 x E2M1` nibbles (`4` canonical `E2M1x2` bytes = `1 x uint32_t` MMA register)
// in parallel per warp lane from the `4 KB` `smem` LUT with ZERO inter-thread sync.
__device__ __forceinline__ uint32_t df4_decode_e2m1x8(
    const uint32_t* s_words,
    uint32_t& bit_cursor,
    const uint16_t* s_e2m1_lut
) {
    uint32_t win0 = df4_peek32(s_words, bit_cursor);
    const uint32_t e0 = s_e2m1_lut[win0 & 0x7FFu];
    const uint32_t l0 = e0 >> 8;
    win0 >>= l0;
    const uint32_t e1 = s_e2m1_lut[win0 & 0x7FFu];
    bit_cursor += l0 + (e1 >> 8);

    uint32_t win1 = df4_peek32(s_words, bit_cursor);
    const uint32_t e2 = s_e2m1_lut[win1 & 0x7FFu];
    const uint32_t l2 = e2 >> 8;
    win1 >>= l2;
    const uint32_t e3 = s_e2m1_lut[win1 & 0x7FFu];
    bit_cursor += l2 + (e3 >> 8);

    const uint32_t lo16 = (e0 & 0xFFu) | ((e1 & 0xFFu) << 8);
    const uint32_t hi16 = (e2 & 0xFFu) | ((e3 & 0xFFu) << 8);
    return lo16 | (hi16 << 16);
}

#if __CUDA_ARCH__ >= 1200
// Intra-quad 4x4 `uint32_t` butterfly transpose for dense activation `A` and shared base `B_c`
// (`K = 64` step: lanes `tid=0,1` hold the 32B row slice `[0..16)` and `[16..32)`, lanes `tid=2,3` hold 0).
__device__ __forceinline__ void df4_quad_transpose_k64(
    uint4 v,
    bool p1,
    bool p2,
    uint32_t& c0,
    uint32_t& c1
) {
    const uint32_t e0 = p1 ? v.x : v.y;
    const uint32_t e1 = p1 ? v.z : v.w;
    const uint32_t k0 = p1 ? v.y : v.x;
    const uint32_t k1 = p1 ? v.w : v.z;
    const uint32_t r0 = __shfl_xor_sync(0xFFFFFFFFu, e0, 1);
    const uint32_t r1 = __shfl_xor_sync(0xFFFFFFFFu, e1, 1);
    const uint32_t t00 = p1 ? r0 : k0;
    const uint32_t t10 = p1 ? k0 : r0;
    const uint32_t t01 = p1 ? r1 : k1;
    const uint32_t t11 = p1 ? k1 : r1;

    const uint32_t s0 = p2 ? t00 : t01;
    const uint32_t s1 = p2 ? t10 : t11;
    const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
    c0 = p2 ? q0 : t00;
    c1 = p2 ? q1 : t10;
}

__device__ __forceinline__ void df4_mma_m16n8k64(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},"
        "{%14},{%15,%16},{%17},{%18,%19};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]),
          "r"(sfa), "h"((unsigned short)0), "h"((unsigned short)0),
          "r"(sfb), "h"((unsigned short)0), "h"((unsigned short)0));
}
#else
__device__ __constant__ float DF4_E2M1_SCALAR_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float df4_ue4m3_to_f32(uint8_t byte) {
    const uint32_t exp = (byte >> 3) & 0xFu;
    const uint32_t man = byte & 0x7u;
    if (exp == 0u) return (float)man * 0.001953125f;
    if (exp == 15u && man == 7u) return 0.0f;
    return __uint_as_float(((exp + 120u) << 23) | (man << 20));
}
#endif

// ============================================================================
// 1. `dfloat4_delta_moe_gemm_sm121`
//
// Linear-Space Routed MoE W4A4 Kernel (`Y_s = w_route[s] * (gamma_e B_c + ΔW_e) X_s^T`):
//   - Grid:  `(ceil(N / 32), ceil(M / 16), num_active_experts)`
//   - Block: `(64, 1, 1)` — 2 warps (`32` N-cols x `16` M-rows per CTA)
//   - SRAM:  `31,264 B` static `smem` (`4 KB` E2M1 LUT + `2 KB` UE4M3 LUT + `O(tile)` buffer)
//   - DRAM Workspace: `0 B` (`B_c + ΔW_e` is NEVER materialized in DRAM or `smem`!)
// ============================================================================
extern "C" __global__
__launch_bounds__(DF4_CTA_THREADS, DF4_MIN_CTAS_PER_SM)
void dfloat4_delta_moe_gemm_sm121(
    const uint8_t*               __restrict__ A_packed,             // [num_active, M, K/2] E2M1
    const uint8_t*               __restrict__ A_scale,              // [num_active, M, K/16] UE4M3
    const float*                 __restrict__ A_scale2,             // [num_active] (nullable -> 1.0f)
    const uint8_t*               __restrict__ B_bases_packed,       // [C, N, K/2] shared cluster NVFP4
    const uint8_t*               __restrict__ B_bases_scale,        // [C, N, K/16] shared cluster UE4M3
    const float*                 __restrict__ B_bases_scale2,       // [C] per-cluster scale2
    const uint16_t*              __restrict__ g_e2m1_lut,           // [2048] layer E2M1x2 Huffman LUT
    const uint16_t*              __restrict__ g_scale_lut,          // [1024] layer UE4M3-delta Huffman LUT
    const uint16_t*              __restrict__ expert_cluster_ids,   // [E] cluster index c(e)
    const float*                 __restrict__ expert_base_gains,    // [E] gamma_e
    const float*                 __restrict__ expert_delta_scale2,  // [E] delta weight_scale_2
    const uint8_t*               __restrict__ expert_row_bases,     // [E, padded_N] modal UE4M3 bases
    const DFloat4WarpTileHeader* __restrict__ expert_tile_headers,  // [E, n_tiles * k_tiles]
    const uint32_t*              __restrict__ delta_bitstream_u32,  // Concatenated expert bitstreams
    const uint64_t*              __restrict__ expert_word_bases,    // [E] base u32 offset per expert
    const uint32_t*              __restrict__ active_expert_ids,    // [num_active] (nullable -> slot)
    const float*                 __restrict__ routing_weights,      // [num_active] (nullable -> 1.0f)
    __nv_bfloat16*               __restrict__ C_bf16,               // [num_active, M, N] BF16 output
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t tile_k
) {
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    if (tile_k == 0u || tile_k > DF4_MAX_TILE_K || (tile_k & 63u) != 0u) return;

    __shared__ DFloat4CtaSmem smem;

    // Cooperatively populate the 4 KB E2M1 LUT and 2 KB UE4M3-delta LUT once per CTA.
    const uint32_t tid_linear = threadIdx.x;
    const uint32_t* g_e2m1_u32 = reinterpret_cast<const uint32_t*>(g_e2m1_lut);
    uint32_t* s_e2m1_u32 = reinterpret_cast<uint32_t*>(smem.e2m1_lut);
    #pragma unroll
    for (uint32_t i = tid_linear; i < (DF4_E2M1_LUT_SIZE / 2u); i += DF4_CTA_THREADS) {
        s_e2m1_u32[i] = g_e2m1_u32[i];
    }
    const uint32_t* g_scale_u32 = reinterpret_cast<const uint32_t*>(g_scale_lut);
    uint32_t* s_scale_u32 = reinterpret_cast<uint32_t*>(smem.scale_lut);
    #pragma unroll
    for (uint32_t i = tid_linear; i < (DF4_SCALE_LUT_SIZE / 2u); i += DF4_CTA_THREADS) {
        s_scale_u32[i] = g_scale_u32[i];
    }
    __syncthreads();

    const uint32_t cta_n = blockIdx.x * DF4_CTA_N;
    const uint32_t cta_m = blockIdx.y * DF4_M_TILE;
    const uint32_t slot = blockIdx.z;
    if (cta_n >= N || cta_m >= M) return;

    const uint32_t warp_id = tid_linear >> 5;
    const uint32_t lane_id = tid_linear & 31u;
    const uint32_t warp_n = cta_n + warp_id * DF4_WARP_N;
    const uint32_t padded_n = (N + DF4_WARP_N - 1u) & ~(DF4_WARP_N - 1u);
    if (warp_n >= padded_n) return;

    const uint32_t expert_id = (active_expert_ids != nullptr) ? active_expert_ids[slot] : slot;
    const uint32_t cluster_id = static_cast<uint32_t>(expert_cluster_ids[expert_id]);

    const float act_s2 = (A_scale2 != nullptr) ? A_scale2[slot] : 1.0f;
    const float route_w = (routing_weights != nullptr) ? routing_weights[slot] : 1.0f;
    const float alpha_base = route_w * act_s2 * expert_base_gains[expert_id] * B_bases_scale2[cluster_id];
    const float alpha_delta = route_w * act_s2 * expert_delta_scale2[expert_id];

    const int64_t half_K = static_cast<int64_t>(K >> 1);
    const int64_t num_groups = static_cast<int64_t>(K >> 4);
    const uint32_t n_tiles = padded_n / DF4_WARP_N;
    const uint32_t k_tiles = (K + tile_k - 1u) / tile_k;
    const uint32_t nt_idx = warp_n / DF4_WARP_N;

    const uint8_t* A_slot_packed = A_packed + static_cast<int64_t>(slot) * M * half_K;
    const uint8_t* A_slot_scale = A_scale + static_cast<int64_t>(slot) * M * num_groups;
    const uint8_t* B_base_packed = B_bases_packed + static_cast<int64_t>(cluster_id) * N * half_K;
    const uint8_t* B_base_scale = B_bases_scale + static_cast<int64_t>(cluster_id) * N * num_groups;

    const uint8_t* exp_row_bases = expert_row_bases + static_cast<int64_t>(expert_id) * padded_n;
    const DFloat4WarpTileHeader* exp_tiles =
        expert_tile_headers + (static_cast<int64_t>(expert_id) * n_tiles + nt_idx) * k_tiles;
    const uint32_t* exp_stream =
        delta_bitstream_u32 + ((expert_word_bases != nullptr) ? expert_word_bases[expert_id] : 0ull);
    uint32_t* s_warp_words = smem.tile_words[warp_id];
    const unsigned long long pol_ef = df4_l2_evict_first_policy();

#if __CUDA_ARCH__ >= 1200
    const uint32_t group_id = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    const uint32_t q0 = group_id << 2;
    const bool p1 = (tid & 1u) != 0u;
    const bool p2 = (tid & 2u) != 0u;

    float acc_base[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_delta[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const uint32_t b0_gn = warp_n + group_id;
    const uint32_t b1_gn = b0_gn + 8u;
    const bool b0_valid = (b0_gn < N);
    const bool b1_valid = (b1_gn < N);

    const uint32_t fr0 = cta_m + group_id;
    const uint32_t fr1 = fr0 + 8u;
    const bool a0_valid = (fr0 < M);
    const bool a1_valid = (fr1 < M);

    const uint32_t as_row = cta_m + group_id + ((tid & 1u) << 3);
    const bool as_valid = (as_row < M);
    const uint32_t bs_gn = warp_n + ((tid >> 1) << 3) + group_id;
    const bool bs_valid = (bs_gn < N);

    const uint32_t r_base0 = static_cast<uint32_t>(exp_row_bases[b0_gn]);
    const uint32_t r_base1 = static_cast<uint32_t>(exp_row_bases[b1_gn]);

    for (uint32_t kt_idx = 0u; kt_idx < k_tiles; ++kt_idx) {
        const DFloat4WarpTileHeader* hdr = &exp_tiles[kt_idx];
        const uint32_t w_off = hdr->word_offset;
        const uint32_t w_cnt = static_cast<uint32_t>(hdr->word_count);
        const uint32_t k_steps = static_cast<uint32_t>(hdr->k_steps);
        const uint32_t lane_byte_off = static_cast<uint32_t>(hdr->lane_byte_offsets[lane_id]);

        // Coalesced warp-streaming load of compressed tile into `O(tile)` SRAM (`L2::evict_first`).
        const uint32_t* g_tile = exp_stream + w_off;
        for (uint32_t wi = lane_id; wi < w_cnt; wi += 32u) {
            s_warp_words[wi] = df4_ldg_ef_u32(g_tile + wi, pol_ef);
        }
        if (lane_id < 2u) {
            s_warp_words[w_cnt + lane_id] = 0u;
        }
        __syncwarp();

        uint32_t bit_cursor = lane_byte_off * 8u;
        const uint32_t k_tile_base = kt_idx * tile_k;

        for (uint32_t ks_sub = 0u; ks_sub < k_steps; ks_sub += 4u) {
            const uint32_t sub_steps = ((k_steps - ks_sub) < 4u) ? (k_steps - ks_sub) : 4u;

            // 1. Parallel 32-lane decode of delta-coded UE4M3 scales for up to 4 K=64 steps.
            uint32_t my_sfb_d0 = 0u;
            uint32_t my_sfb_d1 = 0u;
            if (tid < sub_steps) {
                my_sfb_d0 = df4_decode_scale_sfb(s_warp_words, bit_cursor, smem.scale_lut, r_base0);
                my_sfb_d1 = df4_decode_scale_sfb(s_warp_words, bit_cursor, smem.scale_lut, r_base1);
            }

            // 2. Fused K=64 Tensor Core MMA loop accumulating `B_c * X` and `ΔW_e * X` in FP32 regs!
            for (uint32_t ks_local = 0u; ks_local < sub_steps; ++ks_local) {
                const uint32_t kb = k_tile_base + (ks_sub + ks_local) * DF4_MMA_K;
                const int64_t k_byte = static_cast<int64_t>(kb >> 1) + static_cast<int64_t>(tid << 4);
                const int64_t g_col = static_cast<int64_t>(kb >> 4);

                // Load activation A (`[16, 64]`) + A_scale (`sfa`).
                const uint4 ra0 = (a0_valid && !p2)
                    ? df4_ldg_nc_128(A_slot_packed + static_cast<int64_t>(fr0) * half_K + k_byte)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint4 ra1 = (a1_valid && !p2)
                    ? df4_ldg_nc_128(A_slot_packed + static_cast<int64_t>(fr1) * half_K + k_byte)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t ras_raw = (as_valid && !p2)
                    ? (df4_ldg_nc_32(A_slot_scale + static_cast<int64_t>(as_row) * num_groups + g_col) & 0x7F7F7F7Fu)
                    : 0u;

                uint32_t a0_r, a2_r, a1_r, a3_r;
                df4_quad_transpose_k64(df4_canon_e2m1_u4(ra0), p1, p2, a0_r, a2_r);
                df4_quad_transpose_k64(df4_canon_e2m1_u4(ra1), p1, p2, a1_r, a3_r);
                const uint32_t as_peer = __shfl_xor_sync(0xFFFFFFFFu, ras_raw, 2);
                const uint32_t sfa = p2 ? as_peer : ras_raw;

                // Load shared cluster base B_c (`L2-cached` via `ld.global.nc`) and issue Base MMA!
                const uint4 rb0 = (b0_valid && !p2)
                    ? df4_ldg_nc_128(B_base_packed + static_cast<int64_t>(b0_gn) * half_K + k_byte)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint4 rb1 = (b1_valid && !p2)
                    ? df4_ldg_nc_128(B_base_packed + static_cast<int64_t>(b1_gn) * half_K + k_byte)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t rbs_raw = (bs_valid && !p1)
                    ? (df4_ldg_nc_32(B_base_scale + static_cast<int64_t>(bs_gn) * num_groups + g_col) & 0x7F7F7F7Fu)
                    : 0u;

                uint32_t bb0, bb1;
                df4_quad_transpose_k64(df4_canon_e2m1_u4(rb0), p1, p2, bb0, bb1);
                const uint32_t sfb_b0 = __shfl_sync(0xFFFFFFFFu, rbs_raw, q0 + 0u);
                df4_mma_m16n8k64(acc_base[0], a0_r, a1_r, a2_r, a3_r, bb0, bb1, sfa, sfb_b0);

                df4_quad_transpose_k64(df4_canon_e2m1_u4(rb1), p1, p2, bb0, bb1);
                const uint32_t sfb_b1 = __shfl_sync(0xFFFFFFFFu, rbs_raw, q0 + 2u);
                df4_mma_m16n8k64(acc_base[1], a0_r, a1_r, a2_r, a3_r, bb0, bb1, sfa, sfb_b1);

                // Decode `ΔW_e` pre-transposed registers directly in-place & issue Delta MMA!
                const uint32_t db0_0 = df4_decode_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                const uint32_t db1_0 = df4_decode_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                const uint32_t sfb_d0 = __shfl_sync(0xFFFFFFFFu, my_sfb_d0, q0 + ks_local);
                df4_mma_m16n8k64(acc_delta[0], a0_r, a1_r, a2_r, a3_r, db0_0, db1_0, sfa, sfb_d0);

                const uint32_t db0_1 = df4_decode_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                const uint32_t db1_1 = df4_decode_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                const uint32_t sfb_d1 = __shfl_sync(0xFFFFFFFFu, my_sfb_d1, q0 + ks_local);
                df4_mma_m16n8k64(acc_delta[1], a0_r, a1_r, a2_r, a3_r, db0_1, db1_1, sfa, sfb_d1);
            }
        }
        __syncwarp();
    }

    // Epilogue: fuse `alpha_base * acc_base + alpha_delta * acc_delta` in FP32 regs -> BF16!
    __nv_bfloat16* C_slot = C_bf16 + static_cast<int64_t>(slot) * M * N;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const uint32_t c0 = warp_n + static_cast<uint32_t>(nt) * 8u + tid * 2u;
        const uint32_t c1 = c0 + 1u;
        if (fr0 < M && c0 < N) {
            *reinterpret_cast<uint16_t*>(&C_slot[static_cast<int64_t>(fr0) * N + c0]) =
                df4_f32_to_bf16_rn(acc_base[nt][0] * alpha_base + acc_delta[nt][0] * alpha_delta);
        }
        if (fr0 < M && c1 < N) {
            *reinterpret_cast<uint16_t*>(&C_slot[static_cast<int64_t>(fr0) * N + c1]) =
                df4_f32_to_bf16_rn(acc_base[nt][1] * alpha_base + acc_delta[nt][1] * alpha_delta);
        }
        if (fr1 < M && c0 < N) {
            *reinterpret_cast<uint16_t*>(&C_slot[static_cast<int64_t>(fr1) * N + c0]) =
                df4_f32_to_bf16_rn(acc_base[nt][2] * alpha_base + acc_delta[nt][2] * alpha_delta);
        }
        if (fr1 < M && c1 < N) {
            *reinterpret_cast<uint16_t*>(&C_slot[static_cast<int64_t>(fr1) * N + c1]) =
                df4_f32_to_bf16_rn(acc_base[nt][3] * alpha_base + acc_delta[nt][3] * alpha_delta);
        }
    }
#else
    (void)A_slot_packed; (void)A_slot_scale; (void)B_base_packed; (void)B_base_scale;
    (void)exp_row_bases; (void)exp_tiles; (void)exp_stream; (void)s_warp_words;
    (void)pol_ef; (void)alpha_base; (void)alpha_delta; (void)C_bf16;
#endif
}

// ============================================================================
// 2. `dfloat4_pure_gemm_sm121`
//
// Standalone 100% Bit-Exact Lossless `DFloat4` W4A4 Tensor Core GEMM Kernel:
// Decodes lossless `DFloat4` tiles (`~4.14 bpw`) in `O(tile)` SRAM directly
// into `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`
// with ZERO global DRAM decompression buffer and bit-identical Tensor Core math.
// ============================================================================
extern "C" __global__
__launch_bounds__(DF4_CTA_THREADS, DF4_MIN_CTAS_PER_SM)
void dfloat4_pure_gemm_sm121(
    const uint8_t*               __restrict__ A_packed,       // [M, K/2] E2M1
    const uint8_t*               __restrict__ A_scale,        // [M, K/16] UE4M3
    const uint16_t*              __restrict__ g_e2m1_lut,     // [2048] E2M1x2 Huffman LUT
    const uint16_t*              __restrict__ g_scale_lut,    // [1024] UE4M3-delta Huffman LUT
    const uint8_t*               __restrict__ row_bases,      // [padded_N] modal UE4M3 bases
    const DFloat4WarpTileHeader* __restrict__ tile_headers,   // [n_tiles * k_tiles]
    const uint32_t*              __restrict__ bitstream_u32,  // Compressed u32 stream
    __nv_bfloat16*               __restrict__ C_bf16,         // [M, N] BF16 output
    const float scale2_ab,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t tile_k
) {
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    if (tile_k == 0u || tile_k > DF4_MAX_TILE_K || (tile_k & 63u) != 0u) return;

    __shared__ DFloat4CtaSmem smem;

    const uint32_t tid_linear = threadIdx.x;
    const uint32_t* g_e2m1_u32 = reinterpret_cast<const uint32_t*>(g_e2m1_lut);
    uint32_t* s_e2m1_u32 = reinterpret_cast<uint32_t*>(smem.e2m1_lut);
    #pragma unroll
    for (uint32_t i = tid_linear; i < (DF4_E2M1_LUT_SIZE / 2u); i += DF4_CTA_THREADS) {
        s_e2m1_u32[i] = g_e2m1_u32[i];
    }
    const uint32_t* g_scale_u32 = reinterpret_cast<const uint32_t*>(g_scale_lut);
    uint32_t* s_scale_u32 = reinterpret_cast<uint32_t*>(smem.scale_lut);
    #pragma unroll
    for (uint32_t i = tid_linear; i < (DF4_SCALE_LUT_SIZE / 2u); i += DF4_CTA_THREADS) {
        s_scale_u32[i] = g_scale_u32[i];
    }
    __syncthreads();

    const uint32_t cta_n = blockIdx.x * DF4_CTA_N;
    const uint32_t cta_m = blockIdx.y * DF4_M_TILE;
    if (cta_n >= N || cta_m >= M) return;

    const uint32_t warp_id = tid_linear >> 5;
    const uint32_t lane_id = tid_linear & 31u;
    const uint32_t warp_n = cta_n + warp_id * DF4_WARP_N;
    const uint32_t padded_n = (N + DF4_WARP_N - 1u) & ~(DF4_WARP_N - 1u);
    if (warp_n >= padded_n) return;

    const int64_t half_K = static_cast<int64_t>(K >> 1);
    const int64_t num_groups = static_cast<int64_t>(K >> 4);
    const uint32_t k_tiles = (K + tile_k - 1u) / tile_k;
    const uint32_t nt_idx = warp_n / DF4_WARP_N;
    const DFloat4WarpTileHeader* warp_tiles = tile_headers + static_cast<int64_t>(nt_idx) * k_tiles;
    uint32_t* s_warp_words = smem.tile_words[warp_id];
    const unsigned long long pol_ef = df4_l2_evict_first_policy();

#if __CUDA_ARCH__ >= 1200
    const uint32_t group_id = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    const uint32_t q0 = group_id << 2;
    const bool p1 = (tid & 1u) != 0u;
    const bool p2 = (tid & 2u) != 0u;

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const uint32_t fr0 = cta_m + group_id;
    const uint32_t fr1 = fr0 + 8u;
    const bool a0_valid = (fr0 < M);
    const bool a1_valid = (fr1 < M);
    const uint32_t as_row = cta_m + group_id + ((tid & 1u) << 3);
    const bool as_valid = (as_row < M);

    const uint32_t r_base0 = static_cast<uint32_t>(row_bases[warp_n + group_id]);
    const uint32_t r_base1 = static_cast<uint32_t>(row_bases[warp_n + 8u + group_id]);

    for (uint32_t kt_idx = 0u; kt_idx < k_tiles; ++kt_idx) {
        const DFloat4WarpTileHeader* hdr = &warp_tiles[kt_idx];
        const uint32_t w_off = hdr->word_offset;
        const uint32_t w_cnt = static_cast<uint32_t>(hdr->word_count);
        const uint32_t k_steps = static_cast<uint32_t>(hdr->k_steps);
        const uint32_t lane_byte_off = static_cast<uint32_t>(hdr->lane_byte_offsets[lane_id]);

        const uint32_t* g_tile = bitstream_u32 + w_off;
        for (uint32_t wi = lane_id; wi < w_cnt; wi += 32u) {
            s_warp_words[wi] = df4_ldg_ef_u32(g_tile + wi, pol_ef);
        }
        if (lane_id < 2u) {
            s_warp_words[w_cnt + lane_id] = 0u;
        }
        __syncwarp();

        uint32_t bit_cursor = lane_byte_off * 8u;
        const uint32_t k_tile_base = kt_idx * tile_k;

        for (uint32_t ks_sub = 0u; ks_sub < k_steps; ks_sub += 4u) {
            const uint32_t sub_steps = ((k_steps - ks_sub) < 4u) ? (k_steps - ks_sub) : 4u;
            uint32_t my_sfb0 = 0u;
            uint32_t my_sfb1 = 0u;
            if (tid < sub_steps) {
                my_sfb0 = df4_decode_scale_sfb(s_warp_words, bit_cursor, smem.scale_lut, r_base0);
                my_sfb1 = df4_decode_scale_sfb(s_warp_words, bit_cursor, smem.scale_lut, r_base1);
            }

            for (uint32_t ks_local = 0u; ks_local < sub_steps; ++ks_local) {
                const uint32_t kb = k_tile_base + (ks_sub + ks_local) * DF4_MMA_K;
                const int64_t k_byte = static_cast<int64_t>(kb >> 1) + static_cast<int64_t>(tid << 4);
                const int64_t g_col = static_cast<int64_t>(kb >> 4);

                const uint4 ra0 = (a0_valid && !p2)
                    ? df4_ldg_nc_128(A_packed + static_cast<int64_t>(fr0) * half_K + k_byte)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint4 ra1 = (a1_valid && !p2)
                    ? df4_ldg_nc_128(A_packed + static_cast<int64_t>(fr1) * half_K + k_byte)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t ras_raw = (as_valid && !p2)
                    ? (df4_ldg_nc_32(A_scale + static_cast<int64_t>(as_row) * num_groups + g_col) & 0x7F7F7F7Fu)
                    : 0u;

                uint32_t a0_r, a2_r, a1_r, a3_r;
                df4_quad_transpose_k64(df4_canon_e2m1_u4(ra0), p1, p2, a0_r, a2_r);
                df4_quad_transpose_k64(df4_canon_e2m1_u4(ra1), p1, p2, a1_r, a3_r);
                const uint32_t as_peer = __shfl_xor_sync(0xFFFFFFFFu, ras_raw, 2);
                const uint32_t sfa = p2 ? as_peer : ras_raw;

                const uint32_t b0_0 = df4_decode_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                const uint32_t b1_0 = df4_decode_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                const uint32_t sfb0 = __shfl_sync(0xFFFFFFFFu, my_sfb0, q0 + ks_local);
                df4_mma_m16n8k64(acc[0], a0_r, a1_r, a2_r, a3_r, b0_0, b1_0, sfa, sfb0);

                const uint32_t b0_1 = df4_decode_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                const uint32_t b1_1 = df4_decode_e2m1x8(s_warp_words, bit_cursor, smem.e2m1_lut);
                const uint32_t sfb1 = __shfl_sync(0xFFFFFFFFu, my_sfb1, q0 + ks_local);
                df4_mma_m16n8k64(acc[1], a0_r, a1_r, a2_r, a3_r, b0_1, b1_1, sfa, sfb1);
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const uint32_t c0 = warp_n + static_cast<uint32_t>(nt) * 8u + tid * 2u;
        const uint32_t c1 = c0 + 1u;
        if (fr0 < M && c0 < N) {
            *reinterpret_cast<uint16_t*>(&C_bf16[static_cast<int64_t>(fr0) * N + c0]) =
                df4_f32_to_bf16_rn(acc[nt][0] * scale2_ab);
        }
        if (fr0 < M && c1 < N) {
            *reinterpret_cast<uint16_t*>(&C_bf16[static_cast<int64_t>(fr0) * N + c1]) =
                df4_f32_to_bf16_rn(acc[nt][1] * scale2_ab);
        }
        if (fr1 < M && c0 < N) {
            *reinterpret_cast<uint16_t*>(&C_bf16[static_cast<int64_t>(fr1) * N + c0]) =
                df4_f32_to_bf16_rn(acc[nt][2] * scale2_ab);
        }
        if (fr1 < M && c1 < N) {
            *reinterpret_cast<uint16_t*>(&C_bf16[static_cast<int64_t>(fr1) * N + c1]) =
                df4_f32_to_bf16_rn(acc[nt][3] * scale2_ab);
        }
    }
#else
    (void)A_packed; (void)A_scale; (void)row_bases; (void)warp_tiles;
    (void)bitstream_u32; (void)s_warp_words; (void)pol_ef; (void)scale2_ab; (void)C_bf16;
#endif
}
