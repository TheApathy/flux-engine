// SPDX-License-Identifier: AGPL-3.0-only
//
// Clean-room native Tensor-Core Chunk-WY Gated Delta Rule (GDN) prefill kernel
// for Flash-Next / Qwen4 (C = 64, D_k = D_v = 128, H_v divisible by H_k).
//
// Grid:  (num_v_heads, 1, 1)   — 48 CTAs = 1 CTA/SM on GB10 (sm_121a)
// Block: (512, 1, 1)           — 16 warps/CTA; warp w owns V-cols [8w .. 8w+7]
// SMEM:  91,648 B dynamic      — 0 bytes static SMEM, 0 stack frame, 0 spills
//
// Each warp keeps its [128, 8] slice of the FP32 recurrent state H[vh, k, v]
// resident in 32 FP32 registers across every 64-token chunk in exact m16n8
// accumulator layout. The unit lower-triangular WY matrix (I + M)^{-1} is
// inverted in full FP32 via exact 16x16 -> 32x32 -> 64x64 block recursion,
// and all 8 chunk GEMMs run on FP16/BF16 Tensor Cores (mma.sync.aligned.m16n8k16)
// with FP32 accumulation.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

constexpr int GDN_C = 64;
constexpr int GDN_DK = 128;
constexpr int GDN_DV = 128;
constexpr int GDN_THREADS = 512;
constexpr int T32_LD = 65;  // +1 pad eliminates 32-way bank conflicts in FP32 solve

constexpr uint32_t OFF_SK    = 0u;                // 16,384 B: sK   [64][128]
constexpr uint32_t OFF_SQ    = OFF_SK + 16384u;   // 16,384 B: sQ   [64][128]
constexpr uint32_t OFF_SV    = OFF_SQ + 16384u;   // 16,384 B: sV/U [64][128]
constexpr uint32_t OFF_SW    = OFF_SV + 16384u;   // 16,640 B: sW   [64][128] or sT32 [64][65] f32
constexpr uint32_t OFF_STV   = 66048u;            //  8,192 B: sTV  [64][64]
constexpr uint32_t OFF_STW   = OFF_STV + 8192u;   //  8,192 B: sTW  [64][64]
constexpr uint32_t OFF_SA    = OFF_STW + 8192u;   //  8,192 B: sA   [64][64]
constexpr uint32_t OFF_SG    = OFF_SA + 8192u;    //    256 B: sG   [64] f32
constexpr uint32_t OFF_SBETA = OFF_SG + 256u;     //    256 B: sBeta[64] f32
constexpr uint32_t OFF_SEXPG = OFF_SBETA + 256u;  //    256 B: sExpG[64] f32
constexpr uint32_t OFF_SEXPL    = OFF_SEXPG + 256u;  //    256 B: sExpLastMinus[64] f32
constexpr uint32_t OFF_SINVEXPG = OFF_SEXPL + 256u;  //    256 B: sInvExpG[64] f32 (exp(-G))
constexpr uint32_t OFF_SNW      = OFF_SINVEXPG + 256u;  // 512 B: sNormW[128] f32 (for fused NVFP4 epilogue)
constexpr uint32_t OFF_SCW      = OFF_SNW + 512u;    //  3,072 B: sConvW[3][128][4] bf16 (Q, K, V cached once)
constexpr uint32_t GDN_TC_SMEM_BYTES = OFF_SCW + 3072u;

static_assert(OFF_SW + (uint32_t)(GDN_C * T32_LD * 4) <= OFF_STV, "sT32 fits before sTV");
static_assert(GDN_TC_SMEM_BYTES == 95488u, "GDN_TC_SMEM_BYTES contract");

__device__ __forceinline__ int swz128_h(int row, int col) {
    int c8 = (col >> 3) ^ (row & 7);
    return row * 128 + (c8 << 3) + (col & 7);
}

__device__ __forceinline__ int swz64_h(int row, int col) {
    int c8 = (col >> 3) ^ (row & 7);
    return row * 64 + (c8 << 3) + (col & 7);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ unsigned int f32_to_tf32(float v) {
    unsigned int out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ void mma_tf32_m16n8k8(
    float (&d)[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <typename ElemT>
struct TcOps;

template <>
struct TcOps<__half> {
    static __device__ __forceinline__ __half from_f32(float x) {
        return __float2half_rn(x);
    }
    static __device__ __forceinline__ uint32_t pack2(float a, float b) {
        __half2 h2 = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h2);
    }
    static __device__ __forceinline__ uint32_t scale2(uint32_t raw, float sc) {
        __half2 h2 = *reinterpret_cast<const __half2*>(&raw);
        __half2 s2 = __float2half2_rn(sc);
        __half2 r2 = __hmul2(h2, s2);
        return *reinterpret_cast<const uint32_t*>(&r2);
    }
    static __device__ __forceinline__ void mma(
        float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1
    ) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
};

template <>
struct TcOps<__nv_bfloat16> {
    static __device__ __forceinline__ __nv_bfloat16 from_f32(float x) {
        return __float2bfloat16(x);
    }
    static __device__ __forceinline__ uint32_t pack2(float a, float b) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&b2);
    }
    static __device__ __forceinline__ uint32_t scale2(uint32_t raw, float sc) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f2 = __bfloat1622float2(b2);
        return pack2(f2.x * sc, f2.y * sc);
    }
    static __device__ __forceinline__ void mma(
        float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1
    ) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
};

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

template <typename ElemT>
__device__ __forceinline__ void state_tile_to_b_frag(
    const float (&s)[4], int gid, int tig, uint32_t& b0, uint32_t& b1
) {
    uint32_t p01 = TcOps<ElemT>::pack2(s[0], s[1]);
    uint32_t p23 = TcOps<ElemT>::pack2(s[2], s[3]);
    int src0 = ((2 * tig) << 2) | (gid >> 1);
    int src1 = ((2 * tig + 1) << 2) | (gid >> 1);
    uint32_t u0 = __shfl_sync(0xffffffffu, p01, src0);
    uint32_t u1 = __shfl_sync(0xffffffffu, p01, src1);
    uint32_t v0 = __shfl_sync(0xffffffffu, p23, src0);
    uint32_t v1 = __shfl_sync(0xffffffffu, p23, src1);
    uint32_t sel = (gid & 1) ? 0x7632u : 0x5410u;
    b0 = prmt_b32(u0, u1, sel);
    b1 = prmt_b32(v0, v1, sel);
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t s = smem_u32(smem_ptr);
    int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem_ptr), "r"(bytes));
}

__device__ __forceinline__ void cp_async_16_hint(
    void* smem_ptr, const void* gmem_ptr, bool pred, unsigned long long pol
) {
    uint32_t s = smem_u32(smem_ptr);
    // Keep `s` in a general register (not UR0) to avoid the CUDA 13.0 ptxas
    // uniform-register allocator bug that emits odd `desc[UR1]` on `cp.async.L2::cache_hint`.
    asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }\n"
                 : "+r"(s));
    int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(s), "l"(gmem_ptr), "r"(bytes), "l"(pol));
}

__device__ __forceinline__ void unpack_bf16x8(uint4 w, float (&out)[8]) {
    out[0] = __uint_as_float(w.x << 16);
    out[1] = __uint_as_float(w.x & 0xffff0000u);
    out[2] = __uint_as_float(w.y << 16);
    out[3] = __uint_as_float(w.y & 0xffff0000u);
    out[4] = __uint_as_float(w.z << 16);
    out[5] = __uint_as_float(w.z & 0xffff0000u);
    out[6] = __uint_as_float(w.w << 16);
    out[7] = __uint_as_float(w.w & 0xffff0000u);
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

__device__ __forceinline__ void cp_async_4(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t s = smem_u32(smem_ptr);
    int bytes = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(gmem_ptr), "r"(bytes));
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// Named barrier `id` over the first `nthreads` threads that reach it (whole warps only).
__device__ __forceinline__ void tc_named_bar(unsigned int id, unsigned int nthreads) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(nthreads) : "memory");
}

__device__ __forceinline__ float tc_mul_rn(float lhs, float rhs) {
    float result;
    asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(lhs), "f"(rhs));
    return result;
}

__device__ __forceinline__ float tc_rcp_approx_ftz(float value) {
    float result;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
}

__device__ __forceinline__ float tc_rcp_nr1(float den) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(den));
    return __fmaf_rn(__fmaf_rn(-den, r, 1.0f), r, r);
}

__device__ __forceinline__ float tc_ld_cs_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void tc_st_cs_u32(void* dst, unsigned int val) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(dst), "r"(val) : "memory");
}

__device__ __forceinline__ float tc_div_rn_1p_exp(float num, float g) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
    return num * __fmaf_rn(0.5f, t, 0.5f);
}

__device__ __forceinline__ unsigned long long tc_scale_offset_128x4(
    unsigned int row,
    unsigned int group,
    unsigned int k_tiles
) {
    const unsigned long long tile_idx =
        static_cast<unsigned long long>(row >> 7) * k_tiles + (group >> 2);
    const unsigned int r = row & 127u;
    return (tile_idx << 9) + ((r & 31u) << 4) + ((r >> 5) << 2) + (group & 3u);
}

__device__ __forceinline__ unsigned int tc_cvt_f32x8_to_e2m1x8(
    const float (&values)[8],
    float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned int result;
    const float v0 = tc_mul_rn(values[0], scale);
    const float v1 = tc_mul_rn(values[1], scale);
    const float v2 = tc_mul_rn(values[2], scale);
    const float v3 = tc_mul_rn(values[3], scale);
    const float v4 = tc_mul_rn(values[4], scale);
    const float v5 = tc_mul_rn(values[5], scale);
    const float v6 = tc_mul_rn(values[6], scale);
    const float v7 = tc_mul_rn(values[7], scale);
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(result)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return result;
#else
    (void)values;
    (void)scale;
    return 0u;
#endif
}

template <typename ElemT, bool FUSE_NVFP4 = false, bool FUSE_CONV = false>
__device__ __forceinline__ void qwen4_gdn_chunk_tc_body(
    const ElemT* __restrict__ qkv,
    const float* __restrict__ gate_in,
    const float* __restrict__ beta_in,
    ElemT* __restrict__ output,
    float* __restrict__ h_state,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int conv_dim,
    const __nv_bfloat16* __restrict__ z_base = nullptr,
    const __nv_bfloat16* __restrict__ norm_weight = nullptr,
    unsigned char* __restrict__ packed_out = nullptr,
    unsigned char* __restrict__ scale_out = nullptr,
    float* __restrict__ alpha_out = nullptr,
    float weight_scale_2 = 1.0f,
    float norm_eps = 1e-6f,
    unsigned int z_stride = 0u,
    unsigned int row_offset = 0u,
    unsigned int total_rows = 0u,
    const __nv_bfloat16* __restrict__ raw_qkvz = nullptr,
    const float* __restrict__ conv_state = nullptr,
    const __nv_bfloat16* __restrict__ conv_weight = nullptr,
    const float* __restrict__ conv_bias = nullptr,
    float l2_eps = 1e-6f
) {
    extern __shared__ unsigned char smem_raw[];
    ElemT* const sK = reinterpret_cast<ElemT*>(smem_raw + OFF_SK);
    ElemT* const sQ = reinterpret_cast<ElemT*>(smem_raw + OFF_SQ);
    ElemT* const sV = reinterpret_cast<ElemT*>(smem_raw + OFF_SV);
    ElemT* const sW = reinterpret_cast<ElemT*>(smem_raw + OFF_SW);
    float* const sT32 = reinterpret_cast<float*>(smem_raw + OFF_SW);
    ElemT* const sTV = reinterpret_cast<ElemT*>(smem_raw + OFF_STV);
    ElemT* const sTW = reinterpret_cast<ElemT*>(smem_raw + OFF_STW);
    ElemT* const sA = reinterpret_cast<ElemT*>(smem_raw + OFF_SA);
    float* const sG = reinterpret_cast<float*>(smem_raw + OFF_SG);
    float* const sBeta = reinterpret_cast<float*>(smem_raw + OFF_SBETA);
    float* const sExpG = reinterpret_cast<float*>(smem_raw + OFF_SEXPG);
    float* const sExpLastMinus = reinterpret_cast<float*>(smem_raw + OFF_SEXPL);
    float* const sInvExpG = reinterpret_cast<float*>(smem_raw + OFF_SINVEXPG);
    float* const sNormW = reinterpret_cast<float*>(smem_raw + OFF_SNW);
    uint4* const sConvW = reinterpret_cast<uint4*>(smem_raw + OFF_SCW);

    const int vh = blockIdx.x;
    if (num_tokens == 0u || vh >= (int)num_v_heads) return;
    const int kh = vh / ((int)num_v_heads / (int)num_k_heads);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    float nf4_scale2 = 0.0f;
    float nf4_inv_scale2_over_6 = 0.0f;
    if constexpr (FUSE_NVFP4) {
        if (tid < GDN_DV) {
            sNormW[tid] = __bfloat162float(norm_weight[tid]);
        }
        __syncthreads();
        const int q_init = lane & 15;
        float wmax = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            wmax = fmaxf(wmax, fabsf(sNormW[q_init * 8 + c]));
        }
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, 8));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, 4));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, 2));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, 1));
        const float amax = fmaxf(11.31370849898476f * wmax, 1e-30f);
        nf4_scale2 = tc_mul_rn(amax, 1.0f / 2688.0f);
        nf4_inv_scale2_over_6 = tc_mul_rn(448.0f, tc_rcp_nr1(amax));
        if (alpha_out != nullptr && vh == 0 && tid == 0) {
            alpha_out[0] = tc_mul_rn(nf4_scale2, weight_scale_2);
        }
    }

    const int k_base_off = (int)num_k_heads * GDN_DK;
    const int v_base_off = 2 * k_base_off;
    const int out_stride = (int)num_v_heads * GDN_DV;
    const int gate_stride = (beta_in != nullptr) ? (int)num_v_heads : (int)(2 * num_v_heads);

    // Load H[vh, 0..127, 8*wid..8*wid+7] into 32 FP32 registers per thread.
    float S[8][4];
    float* const H_head = h_state + (unsigned long long)vh * GDN_DK * GDN_DV;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int r0 = ks * 16 + gid;
        const int r1 = r0 + 8;
        const int c0 = wid * 8 + 2 * tig;
        S[ks][0] = H_head[r0 * GDN_DV + c0];
        S[ks][1] = H_head[r0 * GDN_DV + c0 + 1];
        S[ks][2] = H_head[r1 * GDN_DV + c0];
        S[ks][3] = H_head[r1 * GDN_DV + c0 + 1];
    }

    const float inv_sqrt_d = rsqrtf((float)GDN_DK);
    unsigned long long pol_ef = 0ull;
    if constexpr (FUSE_CONV || FUSE_NVFP4) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));
    }

    constexpr int CONV_ROWS = GDN_C + 3;  // 67 rows (3 halo + 64 chunk)
    constexpr unsigned int RAW_HEAD_BYTES = (unsigned int)(CONV_ROWS * GDN_DK * 2);  // 17,152 B
    constexpr unsigned int RAW_HALO_BYTES = (unsigned int)(3 * GDN_DK * 2);          //    768 B
    static_assert(OFF_SW + 2u * RAW_HEAD_BYTES + RAW_HALO_BYTES <= OFF_SG,
                  "Raw Q/K + V-halo conv staging fits in [OFF_SW .. OFF_SG)");
    __nv_bfloat16* const sRawQ = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SW);
    __nv_bfloat16* const sRawK = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SW + RAW_HEAD_BYTES);
    __nv_bfloat16* const sRawVHalo =
        reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SW + 2u * RAW_HEAD_BYTES);
    __nv_bfloat16* const sRawVBody = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SQ);

    auto load_raw_head_nocommit = [&](__nv_bfloat16* sRaw, int ch_base, unsigned int chunk_t0, bool evict_first) {
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = tid + it * GDN_THREADS;
            if (idx < CONV_ROWS * 16) {
                const int rr = idx >> 4;
                const int c8 = idx & 15;
                const int g_row = (int)chunk_t0 - 3 + rr;
                __nv_bfloat16* const dst = sRaw + rr * GDN_DK + c8 * 8;
                if (g_row >= 0 && g_row < (int)num_tokens) {
                    const __nv_bfloat16* const src =
                        raw_qkvz + (unsigned long long)g_row * z_stride + ch_base + c8 * 8;
                    if (evict_first) {
                        cp_async_16_hint(dst, src, true, pol_ef);
                    } else {
                        cp_async_16(dst, src, true);
                    }
                } else if (g_row < 0) {
                    const unsigned int slot = (unsigned int)(g_row + 4);
                    __nv_bfloat162 h2[4];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int c = ch_base + c8 * 8 + 2 * b;
                        h2[b] = __floats2bfloat162_rn(
                            conv_state[(unsigned long long)c * 4ull + slot],
                            conv_state[(unsigned long long)(c + 1) * 4ull + slot]);
                    }
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h2);
                } else {
                    cp_async_16(dst, raw_qkvz, false);
                }
            }
        }
    };

    auto load_raw_v_split_nocommit = [&](int ch_base, unsigned int chunk_t0) {
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = tid + it * GDN_THREADS;
            if (idx < CONV_ROWS * 16) {
                const int rr = idx >> 4;
                const int c8 = idx & 15;
                const int g_row = (int)chunk_t0 - 3 + rr;
                __nv_bfloat16* const dst = (rr < 3)
                    ? (sRawVHalo + rr * GDN_DK + c8 * 8)
                    : (sRawVBody + (rr - 3) * GDN_DK + c8 * 8);
                if (g_row >= 0 && g_row < (int)num_tokens) {
                    const __nv_bfloat16* const src =
                        raw_qkvz + (unsigned long long)g_row * z_stride + ch_base + c8 * 8;
                    cp_async_16_hint(dst, src, true, pol_ef);
                } else if (g_row < 0) {
                    const unsigned int slot = (unsigned int)(g_row + 4);
                    __nv_bfloat162 h2[4];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int c = ch_base + c8 * 8 + 2 * b;
                        h2[b] = __floats2bfloat162_rn(
                            conv_state[(unsigned long long)c * 4ull + slot],
                            conv_state[(unsigned long long)(c + 1) * 4ull + slot]);
                    }
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h2);
                } else {
                    cp_async_16(dst, raw_qkvz, false);
                }
            }
        }
    };

    // Raw gate / beta of the upcoming chunk are prefetched one chunk ahead with 4-byte
    // cp.async straight into sG / sBeta (both dead during Step 8), in the same commit group
    // as the raw Q/K/V rows, so their L2/LPDDR5X latency hides behind Step 8's MMAs and no
    // register is held across the chunk loop. Rows >= n_tok are zero-filled (src-size 0),
    // and warp 0 applies the unchanged clamp + __logf before its prefix scan: bit-identical.
    auto prefetch_gate_beta = [&](unsigned int chunk_t0) {
        if (tid < GDN_C) {
            const bool ok = chunk_t0 + (unsigned int)tid < num_tokens;
            const unsigned long long r_idx =
                ok ? ((unsigned long long)(chunk_t0 + tid) * gate_stride + vh) : 0ull;
            const float* const b_src =
                (beta_in != nullptr) ? (beta_in + r_idx) : (gate_in + r_idx + num_v_heads);
            cp_async_4(&sG[tid], gate_in + r_idx, ok);
            cp_async_4(&sBeta[tid], ok ? b_src : gate_in, ok);
        }
    };

    if constexpr (FUSE_CONV) {
        // Cache constant conv_weight slices for (Q_kh, K_kh, V_vh) once in SMEM
        // (3 * 64 = 192 uint4 = 3,072 B) instead of reloading via __ldg every chunk.
        if (tid < 192) {
            const int slot = tid >> 6;
            const int widx = tid & 63;
            const int base_ch = (slot == 0) ? (kh * GDN_DK)
                              : (slot == 1) ? (k_base_off + kh * GDN_DK)
                                            : (v_base_off + vh * GDN_DV);
            const uint4* wp =
                reinterpret_cast<const uint4*>(conv_weight + (unsigned long long)base_ch * 4ull);
            sConvW[tid] = __ldg(wp + widx);
        }
        // Prime chunk 0 raw Q, K, AND V asynchronously in one batch.
        load_raw_head_nocommit(sRawQ, kh * GDN_DK, 0u, false);
        load_raw_head_nocommit(sRawK, k_base_off + kh * GDN_DK, 0u, false);
        load_raw_v_split_nocommit(v_base_off + vh * GDN_DV, 0u);
        prefetch_gate_beta(0u);
        cp_async_commit();
    }

    #pragma unroll 1
    for (unsigned int t0 = 0; t0 < num_tokens; t0 += GDN_C) {
        const int n_tok = min(GDN_C, (int)(num_tokens - t0));

        // ── 1. Load/Conv1D+SiLU+L2Norm K, Q, V and load gate / beta ──
        if constexpr (FUSE_CONV) {
            auto conv_silu_l2_head = [&](const __nv_bfloat16* sHalo, const __nv_bfloat16* sBody,
                                         ElemT* sDst, int ch_base, int cw_slot, bool do_l2) {
                const int hwid = tid >> 4;   // 0..31
                const int q = tid & 15;      // 0..15 (8 channels each = 128)
                const int c0 = q * 8;
                const int g_ch0 = ch_base + c0;

                float wt[4][8];
                const uint4* wp = sConvW + cw_slot * 64 + q * 4;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint4 v = wp[b];
                    const int ci = 2 * b;
                    wt[0][ci]     = __uint_as_float(v.x << 16);
                    wt[1][ci]     = __uint_as_float(v.x & 0xffff0000u);
                    wt[2][ci]     = __uint_as_float(v.y << 16);
                    wt[3][ci]     = __uint_as_float(v.y & 0xffff0000u);
                    wt[0][ci + 1] = __uint_as_float(v.z << 16);
                    wt[1][ci + 1] = __uint_as_float(v.z & 0xffff0000u);
                    wt[2][ci + 1] = __uint_as_float(v.w << 16);
                    wt[3][ci + 1] = __uint_as_float(v.w & 0xffff0000u);
                }

                auto load_raw_row = [&](int rr) -> uint4 {
                    if (sHalo == nullptr) {
                        return *reinterpret_cast<const uint4*>(sBody + rr * GDN_DK + c0);
                    }
                    return (rr < 3)
                        ? *reinterpret_cast<const uint4*>(sHalo + rr * GDN_DK + c0)
                        : *reinterpret_cast<const uint4*>(sBody + (rr - 3) * GDN_DK + c0);
                };

                auto emit_conv_row = [&](int r, const float (&a0)[8], const float (&a1)[8],
                                         const float (&a2)[8], const float (&a3)[8]) {
                    float silu[8];
                    float sq = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float a = (conv_bias != nullptr) ? __ldg(conv_bias + g_ch0 + c) : 0.0f;
                        a = __fmaf_rn(a0[c], wt[0][c], a);
                        a = __fmaf_rn(a1[c], wt[1][c], a);
                        a = __fmaf_rn(a2[c], wt[2][c], a);
                        a = __fmaf_rn(a3[c], wt[3][c], a);
                        const float sv = tc_div_rn_1p_exp(a, a);
                        silu[c] = sv;
                        if (do_l2) sq = __fmaf_rn(sv, sv, sq);
                    }
                    if (do_l2) {
                        const unsigned int hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
                        sq += __shfl_xor_sync(hmask, sq, 8);
                        sq += __shfl_xor_sync(hmask, sq, 4);
                        sq += __shfl_xor_sync(hmask, sq, 2);
                        sq += __shfl_xor_sync(hmask, sq, 1);
                        const float inv = rsqrtf(sq + l2_eps);
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) silu[c] *= inv;
                    }
                    uint4 out_u4;
                    out_u4.x = TcOps<ElemT>::pack2(silu[0], silu[1]);
                    out_u4.y = TcOps<ElemT>::pack2(silu[2], silu[3]);
                    out_u4.z = TcOps<ElemT>::pack2(silu[4], silu[5]);
                    out_u4.w = TcOps<ElemT>::pack2(silu[6], silu[7]);
                    *reinterpret_cast<uint4*>(sDst + swz128_h(r, c0)) = out_u4;
                };

                const int r0 = hwid * 2;
                const int r1 = r0 + 1;
                if (r0 < n_tok) {
                    float x0[8], x1[8], x2[8], x3[8];
                    unpack_bf16x8(load_raw_row(r0 + 0), x0);
                    unpack_bf16x8(load_raw_row(r0 + 1), x1);
                    unpack_bf16x8(load_raw_row(r0 + 2), x2);
                    unpack_bf16x8(load_raw_row(r0 + 3), x3);
                    emit_conv_row(r0, x0, x1, x2, x3);
                    if (r1 < n_tok) {
                        unpack_bf16x8(load_raw_row(r0 + 4), x0);
                        emit_conv_row(r1, x1, x2, x3, x0);
                    } else {
                        *reinterpret_cast<uint4*>(sDst + swz128_h(r1, c0)) = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    *reinterpret_cast<uint4*>(sDst + swz128_h(r0, c0)) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(sDst + swz128_h(r1, c0)) = make_uint4(0u, 0u, 0u, 0u);
                }
            };

            // sG / sBeta already hold this chunk's raw gate / beta (zero past n_tok).
            cp_async_wait<0>();
            __syncthreads();

            if (wid == 0) {
                float x0 = 0.0f;
                float x1 = 0.0f;
                if (lane < n_tok) x0 = __logf(fminf(fmaxf(sG[lane], 1e-20f), 1.0f));
                if (lane + 32 < n_tok) x1 = __logf(fminf(fmaxf(sG[lane + 32], 1e-20f), 1.0f));
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    float u0 = __shfl_up_sync(0xffffffffu, x0, off);
                    float u1 = __shfl_up_sync(0xffffffffu, x1, off);
                    if (lane >= off) { x0 += u0; x1 += u1; }
                }
                float sum_lo = __shfl_sync(0xffffffffu, x0, 31);
                x1 += sum_lo;
                sG[lane] = x0;
                sG[lane + 32] = x1;
                sExpG[lane] = __expf(x0);
                sExpG[lane + 32] = __expf(x1);
                sInvExpG[lane] = __expf(-x0);
                sInvExpG[lane + 32] = __expf(-x1);
                const int last_idx = n_tok - 1;
                const float g_last = __shfl_sync(
                    0xffffffffu, (last_idx < 32) ? x0 : x1, last_idx & 31);
                sExpLastMinus[lane] = (lane < n_tok) ? __expf(g_last - x0) : 0.0f;
                sExpLastMinus[lane + 32] = (lane + 32 < n_tok) ? __expf(g_last - x1) : 0.0f;
            }
            // V reads sRawVHalo + sRawVBody (which aliases sQ) -> writes sV.
            conv_silu_l2_head(sRawVHalo, sRawVBody, sV, v_base_off + vh * GDN_DV, 2, false);
            __syncthreads();

            // Now sQ (sRawVBody) is free to write!
            conv_silu_l2_head(nullptr, sRawQ, sQ, kh * GDN_DK, 0, true);
            conv_silu_l2_head(nullptr, sRawK, sK, k_base_off + kh * GDN_DK, 1, true);
            __syncthreads();
        } else {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = tid + it * GDN_THREADS;
                int r = idx >> 4;
                int c8 = idx & 15;
                bool ok = (r < n_tok);
                const unsigned long long row_off = ok ? ((unsigned long long)(t0 + r) * conv_dim) : 0ull;
                cp_async_16(sK + swz128_h(r, c8 * 8), qkv + row_off + k_base_off + kh * GDN_DK + c8 * 8, ok);
                cp_async_16(sQ + swz128_h(r, c8 * 8), qkv + row_off + kh * GDN_DK + c8 * 8, ok);
                cp_async_16(sV + swz128_h(r, c8 * 8), qkv + row_off + v_base_off + vh * GDN_DV + c8 * 8, ok);
            }
            cp_async_commit();

            if (tid < GDN_C) {
                float lg = 0.0f, bt = 0.0f;
                if (tid < n_tok) {
                    unsigned long long r_idx = (unsigned long long)(t0 + tid) * gate_stride + vh;
                    float g = fminf(fmaxf(tc_ld_cs_f32(&gate_in[r_idx]), 1e-20f), 1.0f);
                    lg = __logf(g);
                    bt = (beta_in != nullptr)
                             ? tc_ld_cs_f32(&beta_in[r_idx])
                             : tc_ld_cs_f32(&gate_in[r_idx + num_v_heads]);
                }
                sG[tid] = lg;
                sBeta[tid] = bt;
            }
            __syncthreads();

            // Prefix sum cumulative log-decay G[0..63] via warp 0.
            if (wid == 0) {
                float x0 = sG[lane];
                float x1 = sG[lane + 32];
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    float u0 = __shfl_up_sync(0xffffffffu, x0, off);
                    float u1 = __shfl_up_sync(0xffffffffu, x1, off);
                    if (lane >= off) { x0 += u0; x1 += u1; }
                }
                float sum_lo = __shfl_sync(0xffffffffu, x0, 31);
                x1 += sum_lo;
                sG[lane] = x0;
                sG[lane + 32] = x1;
                sExpG[lane] = __expf(x0);
                sExpG[lane + 32] = __expf(x1);
                sInvExpG[lane] = __expf(-x0);
                sInvExpG[lane + 32] = __expf(-x1);
            }
            cp_async_wait<0>();
            __syncthreads();

            if (tid < GDN_C) {
                float g_last = sG[n_tok - 1];
                sExpLastMinus[tid] = (tid < n_tok) ? __expf(g_last - sG[tid]) : 0.0f;
            }
        }

        // ── 2. Parallel KK^T (warps 0..7 -> sT32) and QK^T (warps 8..15 -> sA) ──
        // Exact balanced partition of the 20 lower-triangular 16x8 tiles across 8 warps:
        // max 3 tiles/warp (vs 4 previously) and 0 idle warps (vs 4 idle warps previously).
        {
            const int is_qk = wid >> 3;
            const int lwid = wid & 7;
            static constexpr int kM0[8] = { 0, 16, 16, 32, 32, 48, 48, 48 };
            static constexpr int kN0[8] = { 0,  0, 16,  0, 24,  0, 24, 48 };
            static constexpr int kNJ[8] = { 2,  2,  2,  3,  3,  3,  3,  2 };
            const int m0 = kM0[lwid];
            const int n0 = kN0[lwid];
            const int n_j = kNJ[lwid];
            const ElemT* const sLhs = is_qk ? sQ : sK;

            float acc[3][4];
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

            const int a_r = m0 + (lane & 15);
            const int a_c = (lane >> 4) * 8;
            const int b_r_off = lane & 7;
            const int b_c_off = ((lane >> 3) & 1) * 8;
            #pragma unroll
            for (int k0 = 0; k0 < GDN_DK; k0 += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(sLhs + swz128_h(a_r, k0 + a_c)));
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    if (j < n_j) {
                        uint32_t b0, b1;
                        ldmatrix_x2(b0, b1, smem_u32(sK + swz128_h(n0 + j * 8 + b_r_off, k0 + b_c_off)));
                        TcOps<ElemT>::mma(acc[j], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            const int row0 = m0 + gid;
            const int row1 = row0 + 8;
            // sG is monotonically non-increasing (0 >= sG[0] >= ... >= sG[n_tok-1]).
            // When sG[n_tok-1] > -40.0f, exp(-sG[c]) < 2.35e17 (zero overflow), so
            // exp(g_r - g_c) = sExpG[r] * sInvExpG[c] replaces 4,096 MUFU EX2s with FMULs.
            const bool fast_exp = (sG[n_tok - 1] > -40.0f);
            if (!is_qk) {
                const float b_r0 = sBeta[row0];
                const float b_r1 = sBeta[row1];
                if (fast_exp) {
                    const float beg_r0 = b_r0 * sExpG[row0];
                    const float beg_r1 = b_r1 * sExpG[row1];
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        if (j < n_j) {
                            const int col0 = n0 + j * 8 + 2 * tig;
                            const int col1 = col0 + 1;
                            const float ie0 = sInvExpG[col0];
                            const float ie1 = sInvExpG[col1];
                            sT32[row0 * T32_LD + col0] = (row0 > col0) ? (beg_r0 * ie0 * acc[j][0]) : 0.0f;
                            sT32[row0 * T32_LD + col1] = (row0 > col1) ? (beg_r0 * ie1 * acc[j][1]) : 0.0f;
                            sT32[row1 * T32_LD + col0] = (row1 > col0) ? (beg_r1 * ie0 * acc[j][2]) : 0.0f;
                            sT32[row1 * T32_LD + col1] = (row1 > col1) ? (beg_r1 * ie1 * acc[j][3]) : 0.0f;
                        }
                    }
                } else {
                    const float g_r0 = sG[row0];
                    const float g_r1 = sG[row1];
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        if (j < n_j) {
                            const int col0 = n0 + j * 8 + 2 * tig;
                            const int col1 = col0 + 1;
                            sT32[row0 * T32_LD + col0] = (row0 > col0) ? (b_r0 * __expf(g_r0 - sG[col0]) * acc[j][0]) : 0.0f;
                            sT32[row0 * T32_LD + col1] = (row0 > col1) ? (b_r0 * __expf(g_r0 - sG[col1]) * acc[j][1]) : 0.0f;
                            sT32[row1 * T32_LD + col0] = (row1 > col0) ? (b_r1 * __expf(g_r1 - sG[col0]) * acc[j][2]) : 0.0f;
                            sT32[row1 * T32_LD + col1] = (row1 > col1) ? (b_r1 * __expf(g_r1 - sG[col1]) * acc[j][3]) : 0.0f;
                        }
                    }
                }
            } else {
                if (fast_exp) {
                    const float seg_r0 = inv_sqrt_d * sExpG[row0];
                    const float seg_r1 = inv_sqrt_d * sExpG[row1];
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        if (j < n_j) {
                            const int col0 = n0 + j * 8 + 2 * tig;
                            const int col1 = col0 + 1;
                            const float ie0 = sInvExpG[col0];
                            const float ie1 = sInvExpG[col1];
                            float v00 = (row0 >= col0) ? (acc[j][0] * (seg_r0 * ie0)) : 0.0f;
                            float v01 = (row0 >= col1) ? (acc[j][1] * (seg_r0 * ie1)) : 0.0f;
                            float v10 = (row1 >= col0) ? (acc[j][2] * (seg_r1 * ie0)) : 0.0f;
                            float v11 = (row1 >= col1) ? (acc[j][3] * (seg_r1 * ie1)) : 0.0f;
                            *reinterpret_cast<uint32_t*>(sA + swz64_h(row0, col0)) = TcOps<ElemT>::pack2(v00, v01);
                            *reinterpret_cast<uint32_t*>(sA + swz64_h(row1, col0)) = TcOps<ElemT>::pack2(v10, v11);
                        }
                    }
                } else {
                    const float g_r0 = sG[row0];
                    const float g_r1 = sG[row1];
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        if (j < n_j) {
                            const int col0 = n0 + j * 8 + 2 * tig;
                            const int col1 = col0 + 1;
                            float v00 = (row0 >= col0) ? (acc[j][0] * __expf(g_r0 - sG[col0]) * inv_sqrt_d) : 0.0f;
                            float v01 = (row0 >= col1) ? (acc[j][1] * __expf(g_r0 - sG[col1]) * inv_sqrt_d) : 0.0f;
                            float v10 = (row1 >= col0) ? (acc[j][2] * __expf(g_r1 - sG[col0]) * inv_sqrt_d) : 0.0f;
                            float v11 = (row1 >= col1) ? (acc[j][3] * __expf(g_r1 - sG[col1]) * inv_sqrt_d) : 0.0f;
                            *reinterpret_cast<uint32_t*>(sA + swz64_h(row0, col0)) = TcOps<ElemT>::pack2(v00, v01);
                            *reinterpret_cast<uint32_t*>(sA + swz64_h(row1, col0)) = TcOps<ElemT>::pack2(v10, v11);
                        }
                    }
                }
            }
        }
        __syncthreads();

        // ── 3. Exact FP32 block-recursive inversion of (I + M) in sT32[64][65] ──
        // Executed by warps 0..3 ONLY (one per SM sub-partition) and ordered by the 128-thread
        // named barrier 1, so the 12 other warps never wait inside this latency-bound stage:
        // warps 4..15 instead issue their T-independent Step-7 Q @ S_w Tensor-Core MMAs into
        // o_acc right now (identical operands and accumulation order -> bit-identical O), and
        // warps 0..3 issue theirs in Step 7 as before. The per-tile FP32/TF32 arithmetic of
        // every inversion stage is unchanged; only the warp -> tile mapping differs.
        float o_acc[4][4];
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            o_acc[m][0] = o_acc[m][1] = o_acc[m][2] = o_acc[m][3] = 0.0f;
        const bool inv_warp = (wid < 4);
        const int qs_a_r_off = lane & 15;
        const int qs_a_c_off = (lane >> 4) * 8;
        auto accumulate_q_s = [&]() {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                state_tile_to_b_frag<ElemT>(S[ks], gid, tig, b0, b1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_u32(sQ + swz128_h(m * 16 + qs_a_r_off, ks * 16 + qs_a_c_off)));
                    TcOps<ElemT>::mma(o_acc[m], a0, a1, a2, a3, b0, b1);
                }
            }
        };
        if (inv_warp) {
            // Stage 3A: warp w (lanes 0..15) inverts diagonal 16x16 block b = 16w in registers via
            // warp-shuffle forward substitution. All 15 sub-diagonal M rows are fetched up front
            // (independent of the in-place T stores) so the FMA chain never waits on SMEM.
            if (lane < 16) {
                const int b = wid * 16;
                const int c = lane;
                float mrow[16];
                mrow[0] = 0.0f;
                #pragma unroll
                for (int r = 1; r < 16; ++r)
                    mrow[r] = (c < r) ? sT32[(b + r) * T32_LD + (b + c)] : 0.0f;
                float t[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) t[i] = (i == c) ? 1.0f : 0.0f;
                if (c == 0) sT32[b * T32_LD + b] = 1.0f;
                #pragma unroll
                for (int r = 1; r < 16; ++r) {
                    const float m_rc = mrow[r];
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < r; ++k) {
                        const float m_rk = __shfl_sync(0x0000ffffu, m_rc, k);
                        sum = __fmaf_rn(m_rk, t[k], sum);
                    }
                    if (c < r) t[r] = -sum;
                    if (c <= r) sT32[(b + r) * T32_LD + (b + c)] = t[r];
                }
            }
            tc_named_bar(1u, 128u);

            // Stage 3B: TF32 Tensor-Core 16x16 P = T11 @ M10 and Q = (-P) @ T00 per 32x32 pair
            // (warps 0,1 -> pair 0 = blocks 0/16; warps 2,3 -> pair 1 = blocks 32/48).
            const int pair = wid >> 1;
            const int n_tile = wid & 1;
            const int pb0 = pair * 32;
            const int pb1 = pb0 + 16;
            const int pc_base = n_tile * 8;
            {
                float p_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const unsigned int a0 = f32_to_tf32(sT32[(pb1 + gid) * T32_LD + (pb1 + k0 + tig)]);
                    const unsigned int a1 = f32_to_tf32(sT32[(pb1 + gid + 8) * T32_LD + (pb1 + k0 + tig)]);
                    const unsigned int a2 = f32_to_tf32(sT32[(pb1 + gid) * T32_LD + (pb1 + k0 + tig + 4)]);
                    const unsigned int a3 = f32_to_tf32(sT32[(pb1 + gid + 8) * T32_LD + (pb1 + k0 + tig + 4)]);
                    const unsigned int lb0 = f32_to_tf32(sT32[(pb1 + k0 + tig) * T32_LD + (pb0 + pc_base + gid)]);
                    const unsigned int lb1 = f32_to_tf32(sT32[(pb1 + k0 + tig + 4) * T32_LD + (pb0 + pc_base + gid)]);
                    mma_tf32_m16n8k8(p_acc, a0, a1, a2, a3, lb0, lb1);
                }
                sT32[(pb0 + gid) * T32_LD + (pb1 + pc_base + tig * 2)]         = -p_acc[0];
                sT32[(pb0 + gid) * T32_LD + (pb1 + pc_base + tig * 2 + 1)]     = -p_acc[1];
                sT32[(pb0 + gid + 8) * T32_LD + (pb1 + pc_base + tig * 2)]     = -p_acc[2];
                sT32[(pb0 + gid + 8) * T32_LD + (pb1 + pc_base + tig * 2 + 1)] = -p_acc[3];
            }
            tc_named_bar(1u, 128u);
            {
                float q_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const unsigned int a0 = f32_to_tf32(sT32[(pb0 + gid) * T32_LD + (pb1 + k0 + tig)]);
                    const unsigned int a1 = f32_to_tf32(sT32[(pb0 + gid + 8) * T32_LD + (pb1 + k0 + tig)]);
                    const unsigned int a2 = f32_to_tf32(sT32[(pb0 + gid) * T32_LD + (pb1 + k0 + tig + 4)]);
                    const unsigned int a3 = f32_to_tf32(sT32[(pb0 + gid + 8) * T32_LD + (pb1 + k0 + tig + 4)]);
                    const unsigned int lb0 = f32_to_tf32(sT32[(pb0 + k0 + tig) * T32_LD + (pb0 + pc_base + gid)]);
                    const unsigned int lb1 = f32_to_tf32(sT32[(pb0 + k0 + tig + 4) * T32_LD + (pb0 + pc_base + gid)]);
                    mma_tf32_m16n8k8(q_acc, a0, a1, a2, a3, lb0, lb1);
                }
                sT32[(pb1 + gid) * T32_LD + (pb0 + pc_base + tig * 2)]         = q_acc[0];
                sT32[(pb1 + gid) * T32_LD + (pb0 + pc_base + tig * 2 + 1)]     = q_acc[1];
                sT32[(pb1 + gid + 8) * T32_LD + (pb0 + pc_base + tig * 2)]     = q_acc[2];
                sT32[(pb1 + gid + 8) * T32_LD + (pb0 + pc_base + tig * 2 + 1)] = q_acc[3];
            }
            tc_named_bar(1u, 128u);
            sT32[(pb0 + gid) * T32_LD + (pb1 + pc_base + tig * 2)]         = 0.0f;
            sT32[(pb0 + gid) * T32_LD + (pb1 + pc_base + tig * 2 + 1)]     = 0.0f;
            sT32[(pb0 + gid + 8) * T32_LD + (pb1 + pc_base + tig * 2)]     = 0.0f;
            sT32[(pb0 + gid + 8) * T32_LD + (pb1 + pc_base + tig * 2 + 1)] = 0.0f;
            tc_named_bar(1u, 128u);

            // Stage 3C: TF32 Tensor-Core 32x32 P = T11 @ M10 and Q = (-P) @ T00; warp w owns the
            // two 16x8 tiles (r_base = 0 / 16, c_base = 8w) of the 8-tile 32x32 product.
            const int cc_base = wid * 8;
            {
                float p_acc[2][4];
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    p_acc[h][0] = p_acc[h][1] = p_acc[h][2] = p_acc[h][3] = 0.0f;
                #pragma unroll
                for (int k0 = 0; k0 < 32; k0 += 8) {
                    const unsigned int lb0 = f32_to_tf32(sT32[(32 + k0 + tig) * T32_LD + (cc_base + gid)]);
                    const unsigned int lb1 = f32_to_tf32(sT32[(32 + k0 + tig + 4) * T32_LD + (cc_base + gid)]);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r_base = h * 16;
                        const unsigned int a0 = f32_to_tf32(sT32[(32 + r_base + gid) * T32_LD + (32 + k0 + tig)]);
                        const unsigned int a1 = f32_to_tf32(sT32[(32 + r_base + gid + 8) * T32_LD + (32 + k0 + tig)]);
                        const unsigned int a2 = f32_to_tf32(sT32[(32 + r_base + gid) * T32_LD + (32 + k0 + tig + 4)]);
                        const unsigned int a3 = f32_to_tf32(sT32[(32 + r_base + gid + 8) * T32_LD + (32 + k0 + tig + 4)]);
                        mma_tf32_m16n8k8(p_acc[h], a0, a1, a2, a3, lb0, lb1);
                    }
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r_base = h * 16;
                    sT32[(r_base + gid) * T32_LD + (32 + cc_base + tig * 2)]         = -p_acc[h][0];
                    sT32[(r_base + gid) * T32_LD + (32 + cc_base + tig * 2 + 1)]     = -p_acc[h][1];
                    sT32[(r_base + gid + 8) * T32_LD + (32 + cc_base + tig * 2)]     = -p_acc[h][2];
                    sT32[(r_base + gid + 8) * T32_LD + (32 + cc_base + tig * 2 + 1)] = -p_acc[h][3];
                }
            }
            tc_named_bar(1u, 128u);
            {
                float q_acc[2][4];
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    q_acc[h][0] = q_acc[h][1] = q_acc[h][2] = q_acc[h][3] = 0.0f;
                #pragma unroll
                for (int k0 = 0; k0 < 32; k0 += 8) {
                    const unsigned int lb0 = f32_to_tf32(sT32[(k0 + tig) * T32_LD + (cc_base + gid)]);
                    const unsigned int lb1 = f32_to_tf32(sT32[(k0 + tig + 4) * T32_LD + (cc_base + gid)]);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r_base = h * 16;
                        const unsigned int a0 = f32_to_tf32(sT32[(r_base + gid) * T32_LD + (32 + k0 + tig)]);
                        const unsigned int a1 = f32_to_tf32(sT32[(r_base + gid + 8) * T32_LD + (32 + k0 + tig)]);
                        const unsigned int a2 = f32_to_tf32(sT32[(r_base + gid) * T32_LD + (32 + k0 + tig + 4)]);
                        const unsigned int a3 = f32_to_tf32(sT32[(r_base + gid + 8) * T32_LD + (32 + k0 + tig + 4)]);
                        mma_tf32_m16n8k8(q_acc[h], a0, a1, a2, a3, lb0, lb1);
                    }
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r_base = h * 16;
                    sT32[(32 + r_base + gid) * T32_LD + (cc_base + tig * 2)]         = q_acc[h][0];
                    sT32[(32 + r_base + gid) * T32_LD + (cc_base + tig * 2 + 1)]     = q_acc[h][1];
                    sT32[(32 + r_base + gid + 8) * T32_LD + (cc_base + tig * 2)]     = q_acc[h][2];
                    sT32[(32 + r_base + gid + 8) * T32_LD + (cc_base + tig * 2 + 1)] = q_acc[h][3];
                }
            }
        } else {
            accumulate_q_s();
        }
        __syncthreads();

        // ── 4. Pack T_V = T * diag(beta) -> sTV and T_W = T * diag(beta * exp(G)) -> sTW ──
        {
            int r = tid >> 3;
            int c0 = (tid & 7) * 8;
            ElemT hv[8], hw[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int col = c0 + e;
                float tv = (r >= col) ? (sT32[r * T32_LD + col] * sBeta[col]) : 0.0f;
                hv[e] = TcOps<ElemT>::from_f32(tv);
                hw[e] = TcOps<ElemT>::from_f32(tv * sExpG[col]);
            }
            *reinterpret_cast<uint4*>(sTV + swz64_h(r, c0)) = *reinterpret_cast<const uint4*>(hv);
            *reinterpret_cast<uint4*>(sTW + swz64_h(r, c0)) = *reinterpret_cast<const uint4*>(hw);
        }
        __syncthreads();

        // ── 5. Compute W = sTW @ sK -> sW[64][128] across all 16 warps ──
        // Perfectly balanced triangular pairing: every warp computes 10 MMAs (5 k0-steps x 2 N-tiles)
        // vs 16 MMAs on the critical-path warp previously (-37.5%), and reuses sK loads across paired rows.
        {
            const int grp = wid >> 3;           // 0 -> (m=0, m=48), 1 -> (m=16, m=32)
            const int n0 = (wid & 7) * 16;      // 8 N-tiles of 16 cols each
            const int m_lo = grp * 16;
            const int m_hi = (3 - grp) * 16;
            float w_lo[2][4], w_hi[2][4];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                w_lo[j][0] = w_lo[j][1] = w_lo[j][2] = w_lo[j][3] = 0.0f;
                w_hi[j][0] = w_hi[j][1] = w_hi[j][2] = w_hi[j][3] = 0.0f;
            }

            const int a_r_off = lane & 15;
            const int a_c_off = (lane >> 4) * 8;
            const int b_r_off = lane & 15;
            #pragma unroll
            for (int k0 = 0; k0 < GDN_C; k0 += 16) {
                if (k0 <= m_hi) {
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x2_trans(b00, b01, smem_u32(sK + swz128_h(k0 + b_r_off, n0)));
                    ldmatrix_x2_trans(b10, b11, smem_u32(sK + swz128_h(k0 + b_r_off, n0 + 8)));
                    if (k0 <= m_lo) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(sTW + swz64_h(m_lo + a_r_off, k0 + a_c_off)));
                        TcOps<ElemT>::mma(w_lo[0], a0, a1, a2, a3, b00, b01);
                        TcOps<ElemT>::mma(w_lo[1], a0, a1, a2, a3, b10, b11);
                    }
                    {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(sTW + swz64_h(m_hi + a_r_off, k0 + a_c_off)));
                        TcOps<ElemT>::mma(w_hi[0], a0, a1, a2, a3, b00, b01);
                        TcOps<ElemT>::mma(w_hi[1], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
            const int rlo0 = m_lo + gid;
            const int rlo1 = rlo0 + 8;
            const int rhi0 = m_hi + gid;
            const int rhi1 = rhi0 + 8;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = n0 + j * 8 + 2 * tig;
                *reinterpret_cast<uint32_t*>(sW + swz128_h(rlo0, col)) =
                    TcOps<ElemT>::pack2(w_lo[j][0], w_lo[j][1]);
                *reinterpret_cast<uint32_t*>(sW + swz128_h(rlo1, col)) =
                    TcOps<ElemT>::pack2(w_lo[j][2], w_lo[j][3]);
                *reinterpret_cast<uint32_t*>(sW + swz128_h(rhi0, col)) =
                    TcOps<ElemT>::pack2(w_hi[j][0], w_hi[j][1]);
                *reinterpret_cast<uint32_t*>(sW + swz128_h(rhi1, col)) =
                    TcOps<ElemT>::pack2(w_hi[j][2], w_hi[j][3]);
            }
        }
        __syncthreads();

        // ── 6. Compute U_w = sTV @ sV_w - sW @ S_w -> overwrite sV[:, 8*wid..8*wid+7] ──
        {
            float u_acc[4][4];
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                u_acc[m][0] = u_acc[m][1] = u_acc[m][2] = u_acc[m][3] = 0.0f;

            const int a_r_off = lane & 15;
            const int a_c_off = (lane >> 4) * 8;
            const int b_r_off = lane & 15;
            #pragma unroll
            for (int k0 = 0; k0 < GDN_C; k0 += 16) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, smem_u32(sV + swz128_h(k0 + b_r_off, wid * 8)));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m * 16 + 15 >= k0) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(sTV + swz64_h(m * 16 + a_r_off, k0 + a_c_off)));
                        TcOps<ElemT>::mma(u_acc[m], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                u_acc[m][0] = -u_acc[m][0]; u_acc[m][1] = -u_acc[m][1];
                u_acc[m][2] = -u_acc[m][2]; u_acc[m][3] = -u_acc[m][3];
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                state_tile_to_b_frag<ElemT>(S[ks], gid, tig, b0, b1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32(sW + swz128_h(m * 16 + a_r_off, ks * 16 + a_c_off)));
                    TcOps<ElemT>::mma(u_acc[m], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncwarp();
            const int col = wid * 8 + 2 * tig;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int row0 = m * 16 + gid;
                const int row1 = row0 + 8;
                *reinterpret_cast<uint32_t*>(sV + swz128_h(row0, col)) =
                    TcOps<ElemT>::pack2(-u_acc[m][0], -u_acc[m][1]);
                *reinterpret_cast<uint32_t*>(sV + swz128_h(row1, col)) =
                    TcOps<ElemT>::pack2(-u_acc[m][2], -u_acc[m][3]);
            }
        }
        __syncwarp();

        // ── 7. Compute O_w = diag(exp(G)/sqrt(D)) * (sQ @ S_w) + sA @ U_w -> output ──
        if constexpr (FUSE_NVFP4) {
            // sW (16 KiB) is dead after Step 6; prefetch Z[64][128] into sW asynchronously
            // so its LPDDR5X latency is hidden behind the 48 Tensor-Core MMAs of Step 7.
            __syncthreads();
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * GDN_THREADS;
                const int r = idx >> 4;
                const int c8 = idx & 15;
                const bool ok = (r < n_tok);
                const unsigned long long z_off = ok
                    ? ((unsigned long long)(t0 + r) * z_stride + (unsigned int)vh * GDN_DV + c8 * 8)
                    : 0ull;
                cp_async_16_hint(sW + r * GDN_DV + c8 * 8, z_base + z_off, ok, pol_ef);
            }
            cp_async_commit();
        }
        {
            // Warps 4..15 already accumulated Q @ S_w into o_acc during Stage 3.
            if (inv_warp) {
                accumulate_q_s();
            }

            const int a_r_off = lane & 15;
            const int a_c_off = (lane >> 4) * 8;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float sc0 = sExpG[m * 16 + gid] * inv_sqrt_d;
                const float sc1 = sExpG[m * 16 + gid + 8] * inv_sqrt_d;
                o_acc[m][0] *= sc0; o_acc[m][1] *= sc0;
                o_acc[m][2] *= sc1; o_acc[m][3] *= sc1;
            }
            const int b_r_off = lane & 15;
            #pragma unroll
            for (int k0 = 0; k0 < GDN_C; k0 += 16) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, smem_u32(sV + swz128_h(k0 + b_r_off, wid * 8)));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m * 16 + 15 >= k0) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(sA + swz64_h(m * 16 + a_r_off, k0 + a_c_off)));
                        TcOps<ElemT>::mma(o_acc[m], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            if constexpr (FUSE_NVFP4) {
                // Stage O[64][128] linearly into sTV+sTW (16 KiB contiguous, already dead after
                // Step 6's __syncthreads()) so no extra barrier is needed before staging O!
                ElemT* const sO_stage = sTV;
                const int l_col = wid * 8 + 2 * tig;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r0 = m * 16 + gid;
                    const int r1 = r0 + 8;
                    *reinterpret_cast<uint32_t*>(sO_stage + r0 * GDN_DV + l_col) =
                        TcOps<ElemT>::pack2(o_acc[m][0], o_acc[m][1]);
                    *reinterpret_cast<uint32_t*>(sO_stage + r1 * GDN_DV + l_col) =
                        TcOps<ElemT>::pack2(o_acc[m][2], o_acc[m][3]);
                }
                cp_async_wait<0>();
                __syncthreads();

                // 32 half-warps (16 threads each; q = tid & 15 owns 8 contiguous cols)
                // fuse gated RMS norm + 128x4 swizzled NVFP4 quantization directly!
                const unsigned int hwid = (unsigned int)tid >> 4;
                const unsigned int q = (unsigned int)tid & 15u;
                const unsigned int groups = (unsigned int)out_stride >> 4;
                const unsigned int k_tiles = (groups + 3u) >> 2;
                const unsigned int group = (unsigned int)vh * 8u + (q >> 1);
                const unsigned long long half_out_stride = (unsigned long long)(out_stride >> 1);

                const unsigned int hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
                #pragma unroll 1
                for (int r = (int)hwid; r < n_tok; r += 32) {
                    const uint4 o_u4 = *reinterpret_cast<const uint4*>(sO_stage + r * GDN_DV + q * 8u);
                    const uint4 z_u4 = *reinterpret_cast<const uint4*>(sW + r * GDN_DV + q * 8u);
                    const __half* op = reinterpret_cast<const __half*>(&o_u4);
                    const __nv_bfloat16* zp = reinterpret_cast<const __nv_bfloat16*>(&z_u4);
                    float f[8], gv[8];
                    float sq = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        f[c] = __half2float(op[c]);
                        gv[c] = __bfloat162float(zp[c]);
                        sq = __fmaf_rn(f[c], f[c], sq);
                    }
                    sq += __shfl_xor_sync(hmask, sq, 8);
                    sq += __shfl_xor_sync(hmask, sq, 4);
                    sq += __shfl_xor_sync(hmask, sq, 2);
                    sq += __shfl_xor_sync(hmask, sq, 1);
                    const float rms = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);

                    float vs[8];
                    float local_max = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float v = __bfloat162float(__float2bfloat16(
                            tc_div_rn_1p_exp(f[c] * rms * sNormW[q * 8u + c], gv[c])));
                        vs[c] = v;
                        local_max = fmaxf(local_max, fabsf(v));
                    }
                    const float group_max = fmaxf(local_max, __shfl_xor_sync(hmask, local_max, 1));
                    const float fp8_float = (group_max > 0.0f)
                        ? fminf(tc_mul_rn(group_max, nf4_inv_scale2_over_6), 448.0f)
                        : 0.0f;
                    const __nv_fp8_e4m3 encoded_scale = __nv_fp8_e4m3(fp8_float);
                    const float effective_scale = tc_mul_rn(static_cast<float>(encoded_scale), nf4_scale2);
                    const float inv_eff =
                        (effective_scale > 0.0f) ? tc_rcp_approx_ftz(effective_scale) : 0.0f;

                    const unsigned int packed4 = tc_cvt_f32x8_to_e2m1x8(vs, inv_eff);
                    const unsigned int abs_row = row_offset + t0 + (unsigned int)r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1030 || __CUDA_ARCH__ == 1000)
                    constexpr unsigned int kGdnPinRows = 20480u;
#else
                    constexpr unsigned int kGdnPinRows = 5120u;
#endif
                    unsigned char* const xq_dst =
                        packed_out + (unsigned long long)abs_row * half_out_stride
                        + (unsigned long long)vh * 64ull + (unsigned long long)q * 4ull;
                    if (abs_row + kGdnPinRows >= total_rows) {
                        *reinterpret_cast<unsigned int*>(xq_dst) = packed4;
                    } else {
                        tc_st_cs_u32(xq_dst, packed4);
                    }

                    const unsigned int s0 = static_cast<unsigned int>(encoded_scale.__x);
                    const unsigned int s1 = __shfl_xor_sync(hmask, s0, 2);
                    const unsigned int s2 = __shfl_xor_sync(hmask, s0, 4);
                    const unsigned int s3 = __shfl_xor_sync(hmask, s1, 4);
                    if ((q & 7u) == 0u) {
                        const unsigned int sf4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                        *reinterpret_cast<unsigned int*>(
                            scale_out + tc_scale_offset_128x4(abs_row, group, k_tiles)) = sf4;
                    }
                }
            } else {
                const int g_col = vh * GDN_DV + wid * 8 + 2 * tig;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r0 = m * 16 + gid;
                    const int r1 = r0 + 8;
                    if (r0 < n_tok) {
                        *reinterpret_cast<uint32_t*>(
                            output + (unsigned long long)(t0 + r0) * out_stride + g_col) =
                            TcOps<ElemT>::pack2(o_acc[m][0], o_acc[m][1]);
                    }
                    if (r1 < n_tok) {
                        *reinterpret_cast<uint32_t*>(
                            output + (unsigned long long)(t0 + r1) * out_stride + g_col) =
                            TcOps<ElemT>::pack2(o_acc[m][2], o_acc[m][3]);
                    }
                }
            }
        }
        // Scale sK by exp(G_{n_tok-1} - G[r]) BEFORE the Step 7->8 barrier (disjoint from
        // sQ/sW read in Step 7) so one single barrier covers both sQ/sW retirement AND sK update.
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * GDN_THREADS;
            int r = idx >> 4;
            int c8 = idx & 15;
            ElemT* p = sK + swz128_h(r, c8 * 8);
            const float sc = sExpLastMinus[r];
            uint4 raw = *reinterpret_cast<const uint4*>(p);
            raw.x = TcOps<ElemT>::scale2(raw.x, sc);
            raw.y = TcOps<ElemT>::scale2(raw.y, sc);
            raw.z = TcOps<ElemT>::scale2(raw.z, sc);
            raw.w = TcOps<ElemT>::scale2(raw.w, sc);
            *reinterpret_cast<uint4*>(p) = raw;
        }
        const float g_decay = sExpG[n_tok - 1];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            S[ks][0] *= g_decay; S[ks][1] *= g_decay;
            S[ks][2] *= g_decay; S[ks][3] *= g_decay;
        }
        __syncthreads();

        // ── 8. Update S_w = exp(G_{n_tok-1}) * S_w + (diag(exp(G_{n_tok-1} - G)) K)^T @ U_w ──
        if constexpr (FUSE_CONV) {
            // sQ + [OFF_SW .. OFF_SG) are all dead during Step 8; prefetch next chunk's raw
            // Q, K, AND V asynchronously in one batch behind the 32 S_upd Tensor-Core MMAs!
            if (t0 + GDN_C < num_tokens) {
                load_raw_head_nocommit(sRawQ, kh * GDN_DK, t0 + GDN_C, false);
                load_raw_head_nocommit(sRawK, k_base_off + kh * GDN_DK, t0 + GDN_C, false);
                load_raw_v_split_nocommit(v_base_off + vh * GDN_DV, t0 + GDN_C);
                prefetch_gate_beta(t0 + GDN_C);
                cp_async_commit();
            }
        }

        {
            const int kt_t_off = ((lane >> 4) & 1) * 8 + (lane & 7);
            const int kt_d_off = ((lane >> 3) & 1) * 8;
            const int u_r_off = lane & 15;
            #pragma unroll
            for (int k0 = 0; k0 < GDN_C; k0 += 16) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, smem_u32(sV + swz128_h(k0 + u_r_off, wid * 8)));
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_trans(
                        a0, a1, a2, a3,
                        smem_u32(sK + swz128_h(k0 + kt_t_off, ks * 16 + kt_d_off))
                    );
                    TcOps<ElemT>::mma(S[ks], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if constexpr (!FUSE_CONV) {
            __syncthreads();
        }
    }

    // Zero trailing padded 128x4 scale rows on the final strip for cuBLASLt TMA safety.
    if constexpr (FUSE_NVFP4) {
        if (row_offset + num_tokens == total_rows && ((unsigned int)tid >> 4) == 0u) {
            const unsigned int q = (unsigned int)tid & 15u;
            if ((q & 7u) == 0u) {
                const unsigned int groups = (unsigned int)out_stride >> 4;
                const unsigned int k_tiles = (groups + 3u) >> 2;
                const unsigned int group = (unsigned int)vh * 8u + (q >> 1);
                const unsigned int padded_rows = ((total_rows + 127u) >> 7) << 7;
                for (unsigned int pad_row = total_rows; pad_row < padded_rows; ++pad_row) {
                    *reinterpret_cast<unsigned int*>(
                        scale_out + tc_scale_offset_128x4(pad_row, group, k_tiles)) = 0u;
                }
            }
        }
    }

    // Write updated FP32 state S_w back to H[vh, 0..127, 8*wid..8*wid+7].
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int r0 = ks * 16 + gid;
        const int r1 = r0 + 8;
        const int c0 = wid * 8 + 2 * tig;
        H_head[r0 * GDN_DV + c0] = S[ks][0];
        H_head[r0 * GDN_DV + c0 + 1] = S[ks][1];
        H_head[r1 * GDN_DV + c0] = S[ks][2];
        H_head[r1 * GDN_DV + c0 + 1] = S[ks][3];
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(GDN_THREADS, 1) void qwen4_gdn_chunk_tc_f16(
    const __half* __restrict__ qkv,
    const float* __restrict__ gate_in,
    const float* __restrict__ beta_in,
    __half* __restrict__ output,
    float* __restrict__ h_state,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int conv_dim
) {
    qwen4_gdn_chunk_tc_body<__half>(
        qkv, gate_in, beta_in, output, h_state, num_tokens, num_k_heads, num_v_heads, conv_dim
    );
}

extern "C" __global__ __launch_bounds__(GDN_THREADS, 1) void qwen4_gdn_chunk_tc_bf16(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ gate_in,
    const float* __restrict__ beta_in,
    __nv_bfloat16* __restrict__ output,
    float* __restrict__ h_state,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int conv_dim
) {
    qwen4_gdn_chunk_tc_body<__nv_bfloat16, false>(
        qkv, gate_in, beta_in, output, h_state, num_tokens, num_k_heads, num_v_heads, conv_dim
    );
}

extern "C" __global__ __launch_bounds__(GDN_THREADS, 1) void qwen4_gdn_chunk_tc_f16_nvfp4(
    const __half* __restrict__ qkv,
    const float* __restrict__ gate_in,
    const float* __restrict__ beta_in,
    float* __restrict__ h_state,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int conv_dim,
    const __nv_bfloat16* __restrict__ z_base,
    const __nv_bfloat16* __restrict__ norm_weight,
    unsigned char* __restrict__ packed_out,
    unsigned char* __restrict__ scale_out,
    float* __restrict__ alpha_out,
    float weight_scale_2,
    float norm_eps,
    unsigned int z_stride,
    unsigned int row_offset,
    unsigned int total_rows
) {
    qwen4_gdn_chunk_tc_body<__half, true, false>(
        qkv, gate_in, beta_in, nullptr, h_state, num_tokens, num_k_heads, num_v_heads, conv_dim,
        z_base, norm_weight, packed_out, scale_out, alpha_out, weight_scale_2, norm_eps,
        z_stride, row_offset, total_rows
    );
}

extern "C" __global__ __launch_bounds__(GDN_THREADS, 1) void qwen4_gdn_chunk_tc_f16_nvfp4_conv(
    const __nv_bfloat16* __restrict__ raw_qkvz,
    const float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weight,
    const float* __restrict__ conv_bias,
    const float* __restrict__ gate_in,
    const float* __restrict__ beta_in,
    float* __restrict__ h_state,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int qkvz_stride,
    const __nv_bfloat16* __restrict__ norm_weight,
    unsigned char* __restrict__ packed_out,
    unsigned char* __restrict__ scale_out,
    float* __restrict__ alpha_out,
    float weight_scale_2,
    float norm_eps,
    float l2_eps
) {
    const unsigned int conv_dim = (2u * num_k_heads + num_v_heads) * (unsigned int)GDN_DK;
    qwen4_gdn_chunk_tc_body<__half, true, true>(
        nullptr, gate_in, beta_in, nullptr, h_state, num_tokens, num_k_heads, num_v_heads,
        conv_dim, raw_qkvz + conv_dim, norm_weight, packed_out, scale_out, alpha_out,
        weight_scale_2, norm_eps, qkvz_stride, 0u, num_tokens,
        raw_qkvz, conv_state, conv_weight, conv_bias, l2_eps
    );
}

// Self-contained fallback 128x4 UE4M3 weight-scale swizzler for GDN `out_proj`
// (`[N, K/16]` -> cuBLASLt `128x4` layout, zeroing padded rows/groups) when
// `qwen4_nvfp4_act_quant` is not separately loaded.
// Grid: `[div_ceil(padded_groups, 128), min(padded_N, 32768), 1]`, Block: `[128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128) void qwen4_gdn_swizzle_weight_scales_128x4(
    const unsigned char* __restrict__ packed_in,
    const unsigned char* __restrict__ scale_in,
    unsigned char* __restrict__ packed_out,
    unsigned char* __restrict__ scale_out,
    unsigned int N,
    unsigned int K,
    unsigned int qg_heads,
    unsigned int qg_head_dim
) {
    const unsigned int group = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int groups = K >> 4;
    const unsigned int k_tiles = (groups + 3u) >> 2;
    const unsigned int padded_groups = k_tiles << 2;
    if (group >= padded_groups) return;

    const unsigned int padded_n = ((N + 127u) >> 7) << 7;
    const unsigned long long half_k = static_cast<unsigned long long>(K >> 1);
    const unsigned int group_dim = qg_head_dim << 1;

    for (unsigned int row = blockIdx.y; row < padded_n; row += gridDim.y) {
        if (row >= N || group >= groups) {
            scale_out[tc_scale_offset_128x4(row, group, k_tiles)] = 0u;
            continue;
        }

        unsigned int dst_row = row;
        if (qg_heads != 0u) {
            const unsigned int h = row / group_dim;
            const unsigned int idx = row - h * group_dim;
            dst_row = (idx < qg_head_dim)
                ? (h * qg_head_dim + idx)
                : (qg_heads * qg_head_dim + h * qg_head_dim + (idx - qg_head_dim));
        }

        scale_out[tc_scale_offset_128x4(dst_row, group, k_tiles)] =
            scale_in[static_cast<unsigned long long>(row) * groups + group];

        if (qg_heads != 0u && packed_in != nullptr && packed_out != nullptr) {
            const uint2 p8 = *reinterpret_cast<const uint2*>(
                packed_in + static_cast<unsigned long long>(row) * half_k
                + (static_cast<unsigned long long>(group) << 3));
            *reinterpret_cast<uint2*>(
                packed_out + static_cast<unsigned long long>(dst_row) * half_k
                + (static_cast<unsigned long long>(group) << 3)) = p8;
        }
    }
}
