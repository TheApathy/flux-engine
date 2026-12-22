// SPDX-License-Identifier: AGPL-3.0-only

// Atlas Register-Tiled Gated Delta Rule Prefill — 35B model shadow.
//
// Each thread holds its H column (128 floats) entirely in registers.
// Eliminates all shared memory latency for H access (0-cycle vs ~20-cycle).
//
// Optimizations over parent:
// - __launch_bounds__(128, 1): forces minBlocksPerSM=1, allowing compiler to
//   allocate up to 512 registers/thread (vs 42 with default occupancy target
//   of 12 blocks/SM on SM121). Without this, H_reg[128] spills to L1 cache
//   (28-cycle latency) causing ~8× slowdown vs ideal register access.
// - 4-way independent accumulators for hk_dot and q_dot reductions
//   (breaks serial FMA dependency chain: 512 cycles → ~140 cycles per pass)
// - Double-buffered smem for k/q (eliminates 1 syncthreads per token,
//   overlaps next token's L2 loads with current token's compute)
//
// Grid: (num_v_heads, batch, 1)   Block: (128, 1, 1)

#include <cuda_bf16.h>

#define K_DIM 128

// Volatile 128-bit shared-memory float4 load: prevents ptxas from CSE-hoisting
// all 128 elements of cur_k/cur_q across Pass 1 and Pass 2 while preserving full
// 128-bit LDS.128 broadcast throughput and exact bit-for-bit FP evaluation order.
template <int OFF_BYTES>
__device__ __forceinline__ float4 q38_gdn_ld_smem_v4_volatile(unsigned int base_smem) {
    float4 v;
    asm volatile(
        "ld.volatile.shared.v4.f32 {%0, %1, %2, %3}, [%4+%5];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "r"(base_smem), "n"(OFF_BYTES)
    );
    return v;
}

#define Q38_GDN_PASS1_4(H_REG, K_SMEM, J, A, B, C, D) do { \
    float4 _kv = q38_gdn_ld_smem_v4_volatile<(J) * 4>((K_SMEM)); \
    (A) += (H_REG)[(J) + 0] * _kv.x; \
    (B) += (H_REG)[(J) + 1] * _kv.y; \
    (C) += (H_REG)[(J) + 2] * _kv.z; \
    (D) += (H_REG)[(J) + 3] * _kv.w; \
} while (0)

#define Q38_GDN_PASS1_16(H_REG, K_SMEM, J, A, B, C, D) do { \
    Q38_GDN_PASS1_4(H_REG, K_SMEM, (J) + 0, A, B, C, D); \
    Q38_GDN_PASS1_4(H_REG, K_SMEM, (J) + 4, A, B, C, D); \
    Q38_GDN_PASS1_4(H_REG, K_SMEM, (J) + 8, A, B, C, D); \
    Q38_GDN_PASS1_4(H_REG, K_SMEM, (J) + 12, A, B, C, D); \
} while (0)

#define Q38_GDN_PASS1_128(H_REG, K_SMEM, A, B, C, D) do { \
    Q38_GDN_PASS1_16(H_REG, K_SMEM, 0, A, B, C, D); \
    Q38_GDN_PASS1_16(H_REG, K_SMEM, 16, A, B, C, D); \
    Q38_GDN_PASS1_16(H_REG, K_SMEM, 32, A, B, C, D); \
    Q38_GDN_PASS1_16(H_REG, K_SMEM, 48, A, B, C, D); \
    Q38_GDN_PASS1_16(H_REG, K_SMEM, 64, A, B, C, D); \
    Q38_GDN_PASS1_16(H_REG, K_SMEM, 80, A, B, C, D); \
    Q38_GDN_PASS1_16(H_REG, K_SMEM, 96, A, B, C, D); \
    Q38_GDN_PASS1_16(H_REG, K_SMEM, 112, A, B, C, D); \
} while (0)

#define Q38_GDN_PASS2_4(H_REG, K_SMEM, Q_SMEM, G, VN, J, A, B, C, D) do { \
    float4 _kv = q38_gdn_ld_smem_v4_volatile<(J) * 4>((K_SMEM)); \
    float4 _qv = q38_gdn_ld_smem_v4_volatile<(J) * 4>((Q_SMEM)); \
    float _h0 = (G) * (H_REG)[(J) + 0] + _kv.x * (VN); \
    float _h1 = (G) * (H_REG)[(J) + 1] + _kv.y * (VN); \
    float _h2 = (G) * (H_REG)[(J) + 2] + _kv.z * (VN); \
    float _h3 = (G) * (H_REG)[(J) + 3] + _kv.w * (VN); \
    (H_REG)[(J) + 0] = _h0; \
    (H_REG)[(J) + 1] = _h1; \
    (H_REG)[(J) + 2] = _h2; \
    (H_REG)[(J) + 3] = _h3; \
    (A) += _h0 * _qv.x; \
    (B) += _h1 * _qv.y; \
    (C) += _h2 * _qv.z; \
    (D) += _h3 * _qv.w; \
} while (0)

#define Q38_GDN_PASS2_16(H_REG, K_SMEM, Q_SMEM, G, VN, J, A, B, C, D) do { \
    Q38_GDN_PASS2_4(H_REG, K_SMEM, Q_SMEM, G, VN, (J) + 0, A, B, C, D); \
    Q38_GDN_PASS2_4(H_REG, K_SMEM, Q_SMEM, G, VN, (J) + 4, A, B, C, D); \
    Q38_GDN_PASS2_4(H_REG, K_SMEM, Q_SMEM, G, VN, (J) + 8, A, B, C, D); \
    Q38_GDN_PASS2_4(H_REG, K_SMEM, Q_SMEM, G, VN, (J) + 12, A, B, C, D); \
} while (0)

#define Q38_GDN_PASS2_128(H_REG, K_SMEM, Q_SMEM, G, VN, A, B, C, D) do { \
    Q38_GDN_PASS2_16(H_REG, K_SMEM, Q_SMEM, G, VN, 0, A, B, C, D); \
    Q38_GDN_PASS2_16(H_REG, K_SMEM, Q_SMEM, G, VN, 16, A, B, C, D); \
    Q38_GDN_PASS2_16(H_REG, K_SMEM, Q_SMEM, G, VN, 32, A, B, C, D); \
    Q38_GDN_PASS2_16(H_REG, K_SMEM, Q_SMEM, G, VN, 48, A, B, C, D); \
    Q38_GDN_PASS2_16(H_REG, K_SMEM, Q_SMEM, G, VN, 64, A, B, C, D); \
    Q38_GDN_PASS2_16(H_REG, K_SMEM, Q_SMEM, G, VN, 80, A, B, C, D); \
    Q38_GDN_PASS2_16(H_REG, K_SMEM, Q_SMEM, G, VN, 96, A, B, C, D); \
    Q38_GDN_PASS2_16(H_REG, K_SMEM, Q_SMEM, G, VN, 112, A, B, C, D); \
} while (0)

// Force ptxas to rematerialize H_global + j * v_dim + tid on store instead of
// keeping all 128 64-bit global addresses live across the entire token loop.
__device__ __forceinline__ float* q38_gdn_barrier_ptr(float* p) {
    asm volatile("" : "+l"(p));
    return p;
}

extern "C" __global__ void __launch_bounds__(128, 1)
gated_delta_rule_prefill(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int batch_size,
    unsigned int seq_len,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gb_stride
) {
    const unsigned int vh = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;

    // Double-buffered k[128] + q[128] (512 floats = 2 KB)
    extern __shared__ float smem[];
    float* smem_k0 = smem;
    float* smem_q0 = smem + K_DIM;
    float* smem_k1 = smem + 2 * K_DIM;
    float* smem_q1 = smem + 3 * K_DIM;

    float* H_global = h_state + ((unsigned long long)(b * num_v_heads + vh) * K_DIM * v_dim);

    // Load H column into registers — each thread owns one column of H[128×128]
    float H_reg[K_DIM];
    {
        const float* H_load = H_global + tid;
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H_reg[j] = *H_load;
            H_load += v_dim;
        }
    }

    float inv_sqrt_d = rsqrtf((float)k_dim);

    const unsigned long long qk_batch_off = (unsigned long long)b * seq_len * qk_stride;
    const unsigned long long v_batch_off  = (unsigned long long)b * seq_len * v_stride;
    const unsigned long long gb_batch_off = (unsigned long long)b * seq_len * gb_stride;

    if (seq_len == 0) goto store_h;

    // Load first token's k/q into buffer 0
    {
        unsigned long long qk_off = qk_batch_off + kh * k_dim;
        smem_k0[tid] = (float)key[qk_off + tid];
        smem_q0[tid] = (float)query[qk_off + tid];
    }
    __syncthreads();

    // Process tokens with double-buffered k/q loads
    for (unsigned int t = 0; t < seq_len; t++) {
        // Select current and next buffers
        float* cur_k = (t & 1) ? smem_k1 : smem_k0;
        float* cur_q = (t & 1) ? smem_q1 : smem_q0;
        float* nxt_k = (t & 1) ? smem_k0 : smem_k1;
        float* nxt_q = (t & 1) ? smem_q0 : smem_q1;

        // Issue loads for NEXT token into other buffer (overlaps with compute)
        if (t + 1 < seq_len) {
            unsigned long long qk_off_nxt = qk_batch_off + (unsigned long long)(t + 1) * qk_stride + kh * k_dim;
            nxt_k[tid] = (float)key[qk_off_nxt + tid];
            nxt_q[tid] = (float)query[qk_off_nxt + tid];
        }

        float v_i = (float)value[v_batch_off + (unsigned long long)t * v_stride + vh * v_dim + tid];
        float g_t = fminf(fmaxf(gate[gb_batch_off + (unsigned long long)t * gb_stride + vh], 0.0f), 1.0f);
        float bt_t = beta[gb_batch_off + (unsigned long long)t * gb_stride + vh];

        // Pass 1: hk_dot = H_reg^T · k
        // 4 independent accumulators break serial FMA dependency chain
        const unsigned int cur_k_smem = static_cast<unsigned int>(__cvta_generic_to_shared(cur_k));
        const unsigned int cur_q_smem = static_cast<unsigned int>(__cvta_generic_to_shared(cur_q));
        float hk0 = 0.0f, hk1 = 0.0f, hk2 = 0.0f, hk3 = 0.0f;
        Q38_GDN_PASS1_128(H_reg, cur_k_smem, hk0, hk1, hk2, hk3);
        float hk_dot = (hk0 + hk1) + (hk2 + hk3);

        float v_new = (v_i - g_t * hk_dot) * bt_t;

        // Pass 2: update H_reg, compute q_dot = H_new^T · q
        // 4 independent accumulators for q_dot
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
        Q38_GDN_PASS2_128(H_reg, cur_k_smem, cur_q_smem, g_t, v_new, qd0, qd1, qd2, qd3);
        float q_dot = (qd0 + qd1) + (qd2 + qd3);

        output[((unsigned long long)(b * seq_len + t) * num_v_heads + vh) * v_dim + tid] =
            __float2bfloat16(q_dot * inv_sqrt_d);

        __syncthreads();  // Ensures next token's k/q are fully loaded
    }

store_h:
    // ── SSM state normalization (decode-only, Stuffed Mamba mitigation) ──
    if (seq_len <= 1) {
        float local_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            local_sq += H_reg[j] * H_reg[j];
        }
        unsigned int mask = __activemask();
        float ws = local_sq;
        ws += __shfl_down_sync(mask, ws, 16);
        ws += __shfl_down_sync(mask, ws, 8);
        ws += __shfl_down_sync(mask, ws, 4);
        ws += __shfl_down_sync(mask, ws, 2);
        ws += __shfl_down_sync(mask, ws, 1);
        __shared__ float ns[4];
        if (tid % 32 == 0) ns[tid / 32] = ws;
        __syncthreads();
        if (tid < 4) {
            float s = ns[tid];
            s += __shfl_down_sync(0xf, s, 2);
            s += __shfl_down_sync(0xf, s, 1);
            if (tid == 0) ns[0] = s;
        }
        __syncthreads();
        const float MAX_NORM = 100.0f;
        float norm_sq = ns[0];
        if (norm_sq > MAX_NORM * MAX_NORM) {
            float scale = MAX_NORM * rsqrtf(norm_sq);
            #pragma unroll
            for (int j = 0; j < K_DIM; j++) {
                H_reg[j] *= scale;
            }
        }
    }

    // Write H from registers → global
    float* H_store = q38_gdn_barrier_ptr(H_global) + tid;
    #pragma unroll
    for (int j = 0; j < K_DIM; j++) {
        *H_store = H_reg[j];
        H_store += v_dim;
    }
}

// ═══════════════════════════════════════════════════════════════════
// Split-v_dim prefill: 2 CTAs per v-head, 64 threads each.
//
// Identical math to gated_delta_rule_prefill, but splits v_dim across
// 2 independent CTAs per v-head. Doubles SM utilization (64 CTAs on
// 48 SMs vs 32 CTAs on 32 SMs) and allows cross-block latency hiding
// on SMs that host 2 independent blocks.
//
// Thread tid_local (0..63) handles v_dim column (split*64 + tid_local).
// Each thread still loads H_reg[K_DIM=128] — no register pressure change.
// Each thread loads 2 smem elements per k/q buffer (stride blockDim.x=64).
//
// Grid: (num_v_heads * 2, batch, 1)   Block: (64, 1, 1)
// ═══════════════════════════════════════════════════════════════════

extern "C" __global__ void __launch_bounds__(64, 1)
gated_delta_rule_prefill_split(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int batch_size,
    unsigned int seq_len,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gb_stride
) {
    // blockIdx.x = vh * 2 + split  (0..num_v_heads*2 - 1)
    const unsigned int vh    = blockIdx.x / 2;
    const unsigned int split = blockIdx.x % 2;
    const unsigned int b     = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size) return;

    const unsigned int tid_local  = threadIdx.x;               // 0..63
    const unsigned int half       = blockDim.x;                 // 64
    const unsigned int tid        = split * half + tid_local;   // 0..127
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;

    // Double-buffered k[K_DIM] + q[K_DIM] in smem (same footprint as original).
    extern __shared__ float smem[];
    float* smem_k0 = smem;
    float* smem_q0 = smem + K_DIM;
    float* smem_k1 = smem + 2 * K_DIM;
    float* smem_q1 = smem + 3 * K_DIM;

    float* H_global = h_state + ((unsigned long long)(b * num_v_heads + vh) * K_DIM * v_dim);

    // Load H column for tid into registers.
    float H_reg[K_DIM];
    {
        const float* H_load = H_global + tid;
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H_reg[j] = *H_load;
            H_load += v_dim;
        }
    }

    float inv_sqrt_d = rsqrtf((float)k_dim);

    const unsigned long long qk_batch_off = (unsigned long long)b * seq_len * qk_stride;
    const unsigned long long v_batch_off  = (unsigned long long)b * seq_len * v_stride;
    const unsigned long long gb_batch_off = (unsigned long long)b * seq_len * gb_stride;

    if (seq_len == 0) goto store_h_split;

    // Load first token's k/q into buffer 0.
    // Each thread loads 2 elements (indices tid_local and tid_local+half=tid_local+64).
    {
        unsigned long long qk_off = qk_batch_off + kh * k_dim;
        smem_k0[tid_local]        = (float)key[qk_off + tid_local];
        smem_k0[tid_local + half] = (float)key[qk_off + tid_local + half];
        smem_q0[tid_local]        = (float)query[qk_off + tid_local];
        smem_q0[tid_local + half] = (float)query[qk_off + tid_local + half];
    }
    __syncthreads();

    for (unsigned int t = 0; t < seq_len; t++) {
        float* cur_k = (t & 1) ? smem_k1 : smem_k0;
        float* cur_q = (t & 1) ? smem_q1 : smem_q0;
        float* nxt_k = (t & 1) ? smem_k0 : smem_k1;
        float* nxt_q = (t & 1) ? smem_q0 : smem_q1;

        if (t + 1 < seq_len) {
            unsigned long long qk_off_nxt = qk_batch_off + (unsigned long long)(t + 1) * qk_stride + kh * k_dim;
            nxt_k[tid_local]        = (float)key[qk_off_nxt + tid_local];
            nxt_k[tid_local + half] = (float)key[qk_off_nxt + tid_local + half];
            nxt_q[tid_local]        = (float)query[qk_off_nxt + tid_local];
            nxt_q[tid_local + half] = (float)query[qk_off_nxt + tid_local + half];
        }

        float v_i  = (float)value[v_batch_off + (unsigned long long)t * v_stride + vh * v_dim + tid];
        float g_t  = fminf(fmaxf(gate[gb_batch_off + (unsigned long long)t * gb_stride + vh], 0.0f), 1.0f);
        float bt_t = beta[gb_batch_off + (unsigned long long)t * gb_stride + vh];

        const unsigned int cur_k_smem = static_cast<unsigned int>(__cvta_generic_to_shared(cur_k));
        const unsigned int cur_q_smem = static_cast<unsigned int>(__cvta_generic_to_shared(cur_q));
        float hk0 = 0.0f, hk1 = 0.0f, hk2 = 0.0f, hk3 = 0.0f;
        Q38_GDN_PASS1_128(H_reg, cur_k_smem, hk0, hk1, hk2, hk3);
        float hk_dot = (hk0 + hk1) + (hk2 + hk3);

        float v_new = (v_i - g_t * hk_dot) * bt_t;

        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
        Q38_GDN_PASS2_128(H_reg, cur_k_smem, cur_q_smem, g_t, v_new, qd0, qd1, qd2, qd3);
        float q_dot = (qd0 + qd1) + (qd2 + qd3);

        output[((unsigned long long)(b * seq_len + t) * num_v_heads + vh) * v_dim + tid] =
            __float2bfloat16(q_dot * inv_sqrt_d);

        __syncthreads();
    }

store_h_split:
    {
        float* H_store = q38_gdn_barrier_ptr(H_global) + tid;
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            *H_store = H_reg[j];
            H_store += v_dim;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// 4-way split prefill: 4 CTAs per v-head, 32 threads each (128 total).
//
// 128 CTAs on 48 SMs: ~2.67 blocks/SM average → SMs run 2-3 independent
// blocks, enabling cross-block latency hiding even with 1 warp per block.
// Each thread loads 4 smem elements per k/q buffer (stride 32).
//
// Grid: (num_v_heads * 4, batch, 1)   Block: (32, 1, 1)
// ═══════════════════════════════════════════════════════════════════

extern "C" __global__ void __launch_bounds__(32, 1)
gated_delta_rule_prefill_split4(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int batch_size,
    unsigned int seq_len,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gb_stride
) {
    // blockIdx.x = vh * 4 + split  (0..num_v_heads*4 - 1)
    const unsigned int vh    = blockIdx.x / 4;
    const unsigned int split = blockIdx.x % 4;
    const unsigned int b     = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size) return;

    const unsigned int tid_local  = threadIdx.x;               // 0..31
    const unsigned int quarter    = blockDim.x;                 // 32
    const unsigned int tid        = split * quarter + tid_local; // 0..127
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;

    // Double-buffered k[K_DIM] + q[K_DIM] in smem (same footprint as original).
    extern __shared__ float smem[];
    float* smem_k0 = smem;
    float* smem_q0 = smem + K_DIM;
    float* smem_k1 = smem + 2 * K_DIM;
    float* smem_q1 = smem + 3 * K_DIM;

    float* H_global = h_state + ((unsigned long long)(b * num_v_heads + vh) * K_DIM * v_dim);

    float H_reg[K_DIM];
    {
        const float* H_load = H_global + tid;
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H_reg[j] = *H_load;
            H_load += v_dim;
        }
    }

    float inv_sqrt_d = rsqrtf((float)k_dim);

    const unsigned long long qk_batch_off = (unsigned long long)b * seq_len * qk_stride;
    const unsigned long long v_batch_off  = (unsigned long long)b * seq_len * v_stride;
    const unsigned long long gb_batch_off = (unsigned long long)b * seq_len * gb_stride;

    if (seq_len == 0) goto store_h_split4;

    // Load first token's k/q into buffer 0 — each thread loads 4 elements.
    {
        unsigned long long qk_off = qk_batch_off + kh * k_dim;
        smem_k0[tid_local]            = (float)key[qk_off + tid_local];
        smem_k0[tid_local + quarter]  = (float)key[qk_off + tid_local + quarter];
        smem_k0[tid_local + 2*quarter]= (float)key[qk_off + tid_local + 2*quarter];
        smem_k0[tid_local + 3*quarter]= (float)key[qk_off + tid_local + 3*quarter];
        smem_q0[tid_local]            = (float)query[qk_off + tid_local];
        smem_q0[tid_local + quarter]  = (float)query[qk_off + tid_local + quarter];
        smem_q0[tid_local + 2*quarter]= (float)query[qk_off + tid_local + 2*quarter];
        smem_q0[tid_local + 3*quarter]= (float)query[qk_off + tid_local + 3*quarter];
    }
    __syncthreads();

    for (unsigned int t = 0; t < seq_len; t++) {
        float* cur_k = (t & 1) ? smem_k1 : smem_k0;
        float* cur_q = (t & 1) ? smem_q1 : smem_q0;
        float* nxt_k = (t & 1) ? smem_k0 : smem_k1;
        float* nxt_q = (t & 1) ? smem_q0 : smem_q1;

        if (t + 1 < seq_len) {
            unsigned long long qk_off_nxt = qk_batch_off + (unsigned long long)(t + 1) * qk_stride + kh * k_dim;
            nxt_k[tid_local]            = (float)key[qk_off_nxt + tid_local];
            nxt_k[tid_local + quarter]  = (float)key[qk_off_nxt + tid_local + quarter];
            nxt_k[tid_local + 2*quarter]= (float)key[qk_off_nxt + tid_local + 2*quarter];
            nxt_k[tid_local + 3*quarter]= (float)key[qk_off_nxt + tid_local + 3*quarter];
            nxt_q[tid_local]            = (float)query[qk_off_nxt + tid_local];
            nxt_q[tid_local + quarter]  = (float)query[qk_off_nxt + tid_local + quarter];
            nxt_q[tid_local + 2*quarter]= (float)query[qk_off_nxt + tid_local + 2*quarter];
            nxt_q[tid_local + 3*quarter]= (float)query[qk_off_nxt + tid_local + 3*quarter];
        }

        float v_i  = (float)value[v_batch_off + (unsigned long long)t * v_stride + vh * v_dim + tid];
        float g_t  = fminf(fmaxf(gate[gb_batch_off + (unsigned long long)t * gb_stride + vh], 0.0f), 1.0f);
        float bt_t = beta[gb_batch_off + (unsigned long long)t * gb_stride + vh];

        const unsigned int cur_k_smem = static_cast<unsigned int>(__cvta_generic_to_shared(cur_k));
        const unsigned int cur_q_smem = static_cast<unsigned int>(__cvta_generic_to_shared(cur_q));
        float hk0 = 0.0f, hk1 = 0.0f, hk2 = 0.0f, hk3 = 0.0f;
        Q38_GDN_PASS1_128(H_reg, cur_k_smem, hk0, hk1, hk2, hk3);
        float hk_dot = (hk0 + hk1) + (hk2 + hk3);

        float v_new = (v_i - g_t * hk_dot) * bt_t;

        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
        Q38_GDN_PASS2_128(H_reg, cur_k_smem, cur_q_smem, g_t, v_new, qd0, qd1, qd2, qd3);
        float q_dot = (qd0 + qd1) + (qd2 + qd3);

        output[((unsigned long long)(b * seq_len + t) * num_v_heads + vh) * v_dim + tid] =
            __float2bfloat16(q_dot * inv_sqrt_d);

        __syncthreads();
    }

store_h_split4:
    {
        float* H_store = q38_gdn_barrier_ptr(H_global) + tid;
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            *H_store = H_reg[j];
            H_store += v_dim;
        }
    }
}

// ───────────────────────────────────────────────────────────────────────
// Q12 Phase 2b: same-chunk-len batched split4. h_state per-stream via
// h_state_ptrs[b]; QKV/gate/beta/output stacked with `b * seq_len * stride`
// offset; otherwise byte-identical to gated_delta_rule_prefill_split4.
// Single-stream variant above unchanged.
// ───────────────────────────────────────────────────────────────────────
extern "C" __global__ void __launch_bounds__(32, 1)
gated_delta_rule_prefill_split4_batched(
    float* const* __restrict__ h_state_ptrs,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int batch_size,
    unsigned int seq_len,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gb_stride
) {
    const unsigned int vh    = blockIdx.x / 4;
    const unsigned int split = blockIdx.x % 4;
    const unsigned int b     = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size) return;

    const unsigned int tid_local  = threadIdx.x;
    const unsigned int quarter    = blockDim.x;
    const unsigned int tid        = split * quarter + tid_local;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;

    const unsigned long long qk_batch_off = (unsigned long long)b * seq_len * qk_stride;
    const unsigned long long v_batch_off  = (unsigned long long)b * seq_len * v_stride;
    const unsigned long long gb_batch_off = (unsigned long long)b * seq_len * gb_stride;
    const unsigned long long out_batch_off = (unsigned long long)b * seq_len * num_v_heads * v_dim;

    extern __shared__ float smem[];
    float* smem_k0 = smem;
    float* smem_q0 = smem + K_DIM;
    float* smem_k1 = smem + 2 * K_DIM;
    float* smem_q1 = smem + 3 * K_DIM;

    float* H_global = h_state_ptrs[b] + ((unsigned long long)vh * K_DIM * v_dim);

    float H_reg[K_DIM];
    {
        const float* H_load = H_global + tid;
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H_reg[j] = *H_load;
            H_load += v_dim;
        }
    }

    float inv_sqrt_d = rsqrtf((float)k_dim);

    if (seq_len == 0) goto store_h_split4_batched;

    {
        unsigned long long qk_off = qk_batch_off + kh * k_dim;
        smem_k0[tid_local]            = (float)key[qk_off + tid_local];
        smem_k0[tid_local + quarter]  = (float)key[qk_off + tid_local + quarter];
        smem_k0[tid_local + 2*quarter]= (float)key[qk_off + tid_local + 2*quarter];
        smem_k0[tid_local + 3*quarter]= (float)key[qk_off + tid_local + 3*quarter];
        smem_q0[tid_local]            = (float)query[qk_off + tid_local];
        smem_q0[tid_local + quarter]  = (float)query[qk_off + tid_local + quarter];
        smem_q0[tid_local + 2*quarter]= (float)query[qk_off + tid_local + 2*quarter];
        smem_q0[tid_local + 3*quarter]= (float)query[qk_off + tid_local + 3*quarter];
    }
    __syncthreads();

    for (unsigned int t = 0; t < seq_len; t++) {
        float* cur_k = (t & 1) ? smem_k1 : smem_k0;
        float* cur_q = (t & 1) ? smem_q1 : smem_q0;
        float* nxt_k = (t & 1) ? smem_k0 : smem_k1;
        float* nxt_q = (t & 1) ? smem_q0 : smem_q1;

        if (t + 1 < seq_len) {
            unsigned long long qk_off_nxt = qk_batch_off + (unsigned long long)(t + 1) * qk_stride + kh * k_dim;
            nxt_k[tid_local]            = (float)key[qk_off_nxt + tid_local];
            nxt_k[tid_local + quarter]  = (float)key[qk_off_nxt + tid_local + quarter];
            nxt_k[tid_local + 2*quarter]= (float)key[qk_off_nxt + tid_local + 2*quarter];
            nxt_k[tid_local + 3*quarter]= (float)key[qk_off_nxt + tid_local + 3*quarter];
            nxt_q[tid_local]            = (float)query[qk_off_nxt + tid_local];
            nxt_q[tid_local + quarter]  = (float)query[qk_off_nxt + tid_local + quarter];
            nxt_q[tid_local + 2*quarter]= (float)query[qk_off_nxt + tid_local + 2*quarter];
            nxt_q[tid_local + 3*quarter]= (float)query[qk_off_nxt + tid_local + 3*quarter];
        }

        float v_i  = (float)value[v_batch_off + (unsigned long long)t * v_stride + vh * v_dim + tid];
        float g_t  = fminf(fmaxf(gate[gb_batch_off + (unsigned long long)t * gb_stride + vh], 0.0f), 1.0f);
        float bt_t = beta[gb_batch_off + (unsigned long long)t * gb_stride + vh];

        const unsigned int cur_k_smem = static_cast<unsigned int>(__cvta_generic_to_shared(cur_k));
        const unsigned int cur_q_smem = static_cast<unsigned int>(__cvta_generic_to_shared(cur_q));
        float hk0 = 0.0f, hk1 = 0.0f, hk2 = 0.0f, hk3 = 0.0f;
        Q38_GDN_PASS1_128(H_reg, cur_k_smem, hk0, hk1, hk2, hk3);
        float hk_dot = (hk0 + hk1) + (hk2 + hk3);

        float v_new = (v_i - g_t * hk_dot) * bt_t;

        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
        Q38_GDN_PASS2_128(H_reg, cur_k_smem, cur_q_smem, g_t, v_new, qd0, qd1, qd2, qd3);
        float q_dot = (qd0 + qd1) + (qd2 + qd3);

        output[out_batch_off + ((unsigned long long)t * num_v_heads + vh) * v_dim + tid] =
            __float2bfloat16(q_dot * inv_sqrt_d);

        __syncthreads();
    }

store_h_split4_batched:
    {
        float* H_store = q38_gdn_barrier_ptr(H_global) + tid;
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            *H_store = H_reg[j];
            H_store += v_dim;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// Decode, Chunk2, Chunk3 kernels — identical to parent (no changes).
// ═══════════════════════════════════════════════════════════════════

#define BLOCK_SIZE 128

extern "C" __global__ void gated_delta_rule_decode(
    float* __restrict__ h_state,
    const float* __restrict__ query,       // FP32 — prevents recurrent precision drift
    const float* __restrict__ key,         // FP32
    const float* __restrict__ value,       // FP32
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int batch_size,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim
) {
    const unsigned int vh = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    float* H = h_state + ((b * num_v_heads + vh) * k_dim * v_dim);
    const float* q_ptr = query + (b * num_k_heads + kh) * k_dim;
    const float* k_ptr = key + (b * num_k_heads + kh) * k_dim;
    const float* v_ptr = value + (b * num_v_heads + vh) * v_dim;
    const float g = fminf(fmaxf(gate[b * num_v_heads + vh], 0.0f), 1.0f);
    const float bt = beta[b * num_v_heads + vh];
    __shared__ float smem_k[128];
    __shared__ float smem_q[128];
    if (tid < k_dim) {
        smem_k[tid] = k_ptr[tid];
        smem_q[tid] = q_ptr[tid];
    }
    __syncthreads();
    if (tid < v_dim) {
        float v_i = v_ptr[tid];
        float hk_dot = 0.0f;
        #pragma unroll 4
        for (unsigned int j = 0; j < k_dim; j += 4) {
            float h0 = H[(j+0)*v_dim+tid]; float h1 = H[(j+1)*v_dim+tid];
            float h2 = H[(j+2)*v_dim+tid]; float h3 = H[(j+3)*v_dim+tid];
            hk_dot += h0*smem_k[j] + h1*smem_k[j+1] + h2*smem_k[j+2] + h3*smem_k[j+3];
        }
        float v_new_i = (v_i - g * hk_dot) * bt;
        float q_dot = 0.0f;
        #pragma unroll 4
        for (unsigned int j = 0; j < k_dim; j += 4) {
            float h0 = H[(j+0)*v_dim+tid]; float h1 = H[(j+1)*v_dim+tid];
            float h2 = H[(j+2)*v_dim+tid]; float h3 = H[(j+3)*v_dim+tid];
            h0 = g*h0 + smem_k[j]*v_new_i;     h1 = g*h1 + smem_k[j+1]*v_new_i;
            h2 = g*h2 + smem_k[j+2]*v_new_i;   h3 = g*h3 + smem_k[j+3]*v_new_i;
            H[(j+0)*v_dim+tid]=h0; H[(j+1)*v_dim+tid]=h1;
            H[(j+2)*v_dim+tid]=h2; H[(j+3)*v_dim+tid]=h3;
            q_dot += h0*smem_q[j] + h1*smem_q[j+1] + h2*smem_q[j+2] + h3*smem_q[j+3];
        }
        float inv_sqrt_d = rsqrtf((float)k_dim);
        output[(b*num_v_heads+vh)*v_dim+tid] = __float2bfloat16(q_dot*inv_sqrt_d);
    }
}

// FP32 output variant — eliminates BF16 truncation in recurrent path.
extern "C" __global__ void __launch_bounds__(128, 1)
gated_delta_rule_decode_f32(
    float* __restrict__ h_state,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ output,
    unsigned int batch_size,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim
) {
    const unsigned int vh = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    float* H = h_state + ((b * num_v_heads + vh) * k_dim * v_dim);
    const float* q_ptr = query + (b * num_k_heads + kh) * k_dim;
    const float* k_ptr = key + (b * num_k_heads + kh) * k_dim;
    const float* v_ptr = value + (b * num_v_heads + vh) * v_dim;
    const float g = fminf(fmaxf(gate[b * num_v_heads + vh], 0.0f), 1.0f);
    const float bt = beta[b * num_v_heads + vh];
    __shared__ float smem_k[128];
    __shared__ float smem_q[128];
    if (tid < k_dim) {
        smem_k[tid] = k_ptr[tid];
        smem_q[tid] = q_ptr[tid];
    }
    __syncthreads();
    if (tid < v_dim) {
        float v_i = v_ptr[tid];
        float H_reg[K_DIM];
        const unsigned int k_smem = static_cast<unsigned int>(__cvta_generic_to_shared(smem_k));
        const unsigned int q_smem = static_cast<unsigned int>(__cvta_generic_to_shared(smem_q));
        float hk_dot = 0.0f;
        #define Q38_DEC_P1_4(J) do { \
            float h0 = H[((J)+0)*v_dim+tid]; float h1 = H[((J)+1)*v_dim+tid]; \
            float h2 = H[((J)+2)*v_dim+tid]; float h3 = H[((J)+3)*v_dim+tid]; \
            H_reg[(J)+0] = h0; H_reg[(J)+1] = h1; \
            H_reg[(J)+2] = h2; H_reg[(J)+3] = h3; \
            float4 _kv = q38_gdn_ld_smem_v4_volatile<(J) * 4>(k_smem); \
            hk_dot += h0*_kv.x + h1*_kv.y + h2*_kv.z + h3*_kv.w; \
        } while (0)
        #define Q38_DEC_P1_16(J) do { \
            Q38_DEC_P1_4((J)+0); Q38_DEC_P1_4((J)+4); Q38_DEC_P1_4((J)+8); Q38_DEC_P1_4((J)+12); \
        } while (0)
        Q38_DEC_P1_16(0); Q38_DEC_P1_16(16); Q38_DEC_P1_16(32); Q38_DEC_P1_16(48);
        Q38_DEC_P1_16(64); Q38_DEC_P1_16(80); Q38_DEC_P1_16(96); Q38_DEC_P1_16(112);
        #undef Q38_DEC_P1_16
        #undef Q38_DEC_P1_4
        float v_new_i = (v_i - g * hk_dot) * bt;
        float* H_store = q38_gdn_barrier_ptr(H) + tid;
        float q_dot = 0.0f;
        #define Q38_DEC_P2_4(J) do { \
            float4 _kv = q38_gdn_ld_smem_v4_volatile<(J) * 4>(k_smem); \
            float4 _qv = q38_gdn_ld_smem_v4_volatile<(J) * 4>(q_smem); \
            float h0 = g*H_reg[(J)+0] + _kv.x*v_new_i; \
            float h1 = g*H_reg[(J)+1] + _kv.y*v_new_i; \
            float h2 = g*H_reg[(J)+2] + _kv.z*v_new_i; \
            float h3 = g*H_reg[(J)+3] + _kv.w*v_new_i; \
            H_store[((J)+0)*v_dim]=h0; H_store[((J)+1)*v_dim]=h1; \
            H_store[((J)+2)*v_dim]=h2; H_store[((J)+3)*v_dim]=h3; \
            q_dot += h0*_qv.x + h1*_qv.y + h2*_qv.z + h3*_qv.w; \
        } while (0)
        #define Q38_DEC_P2_16(J) do { \
            Q38_DEC_P2_4((J)+0); Q38_DEC_P2_4((J)+4); Q38_DEC_P2_4((J)+8); Q38_DEC_P2_4((J)+12); \
        } while (0)
        Q38_DEC_P2_16(0); Q38_DEC_P2_16(16); Q38_DEC_P2_16(32); Q38_DEC_P2_16(48);
        Q38_DEC_P2_16(64); Q38_DEC_P2_16(80); Q38_DEC_P2_16(96); Q38_DEC_P2_16(112);
        #undef Q38_DEC_P2_16
        #undef Q38_DEC_P2_4
        float inv_sqrt_d = rsqrtf((float)k_dim);
        output[(b*num_v_heads+vh)*v_dim+tid] = q_dot * inv_sqrt_d;  // FP32 direct
    }
}

// Flat-chain multi-row counterpart of gated_delta_rule_decode_f32. A single
// value-head CTA advances rows in order and writes every post-row H snapshot,
// retaining the exact K=1 FP32 update and q-dot association.
extern "C" __global__ void gated_delta_rule_decode_f32_sequence(
    float* __restrict__ h_state,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ output,
    float* __restrict__ h_state_inter,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gate_beta_stride,
    unsigned int output_stride,
    unsigned int inter_stride
) {
    const unsigned int vh = blockIdx.x;
    if (vh >= num_v_heads) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    float* H = h_state + (unsigned long long)vh * k_dim * v_dim;
    __shared__ float smem_k[128];
    __shared__ float smem_q[128];

    for (unsigned int token = 0; token < num_tokens; token++) {
        const float* q_ptr = query
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* k_ptr = key
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* v_ptr = value
            + (unsigned long long)token * v_stride + vh * v_dim;
        const float g = fminf(fmaxf(
            gate[(unsigned long long)token * gate_beta_stride + vh], 0.0f), 1.0f);
        const float bt =
            beta[(unsigned long long)token * gate_beta_stride + vh];
        if (tid < k_dim) {
            smem_k[tid] = k_ptr[tid];
            smem_q[tid] = q_ptr[tid];
        }
        __syncthreads();
        if (tid < v_dim) {
            float v_i = v_ptr[tid];
            float hk_dot = 0.0f;
            #pragma unroll 4
            for (unsigned int j = 0; j < k_dim; j += 4) {
                float h0 = H[(j+0)*v_dim+tid]; float h1 = H[(j+1)*v_dim+tid];
                float h2 = H[(j+2)*v_dim+tid]; float h3 = H[(j+3)*v_dim+tid];
                hk_dot += h0*smem_k[j] + h1*smem_k[j+1] + h2*smem_k[j+2] + h3*smem_k[j+3];
            }
            float v_new_i = (v_i - g * hk_dot) * bt;
            float q_dot = 0.0f;
            #pragma unroll 4
            for (unsigned int j = 0; j < k_dim; j += 4) {
                float h0 = H[(j+0)*v_dim+tid]; float h1 = H[(j+1)*v_dim+tid];
                float h2 = H[(j+2)*v_dim+tid]; float h3 = H[(j+3)*v_dim+tid];
                h0 = g*h0 + smem_k[j]*v_new_i;     h1 = g*h1 + smem_k[j+1]*v_new_i;
                h2 = g*h2 + smem_k[j+2]*v_new_i;   h3 = g*h3 + smem_k[j+3]*v_new_i;
                H[(j+0)*v_dim+tid]=h0; H[(j+1)*v_dim+tid]=h1;
                H[(j+2)*v_dim+tid]=h2; H[(j+3)*v_dim+tid]=h3;
                q_dot += h0*smem_q[j] + h1*smem_q[j+1] + h2*smem_q[j+2] + h3*smem_q[j+3];
            }
            float inv_sqrt_d = rsqrtf((float)k_dim);
            output[(unsigned long long)token * output_stride + vh*v_dim+tid] =
                q_dot * inv_sqrt_d;
            float* snapshot = h_state_inter
                + (unsigned long long)token * inter_stride
                + (unsigned long long)vh * k_dim * v_dim;
            #pragma unroll 4
            for (unsigned int j = 0; j < k_dim; j += 4) {
                snapshot[(j+0)*v_dim+tid] = H[(j+0)*v_dim+tid];
                snapshot[(j+1)*v_dim+tid] = H[(j+1)*v_dim+tid];
                snapshot[(j+2)*v_dim+tid] = H[(j+2)*v_dim+tid];
                snapshot[(j+3)*v_dim+tid] = H[(j+3)*v_dim+tid];
            }
        }
        __syncthreads();
    }
}

// ── Non-rollback register-resident sequence recurrence (no snapshots) ──────
// Identical arithmetic to gated_delta_rule_decode_f32_sequence, updating the
// final recurrent state `h_state` and computing per-token `output` (when
// `output != h_state_inter`), while omitting per-token `h_state_inter`
// snapshot writes (~89% less global H traffic on multi-token calls).
//
// Contract: safe ONLY for non-rollback prefill and batched decode paths that
// commit the full sequence. Speculative-decode paths that may roll back to an
// intermediate token MUST use `gated_delta_rule_decode_f32_sequence` (or
// `gated_delta_rule_decode_f32_sequence_persistent`), which emit `h_state_inter`.
extern "C" __global__ void __launch_bounds__(128, 3)
gated_delta_rule_decode_f32_sequence_nosnap(
    float* __restrict__ h_state,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ output,
    float* __restrict__ h_state_inter,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gate_beta_stride,
    unsigned int output_stride,
    unsigned int inter_stride
) {
    const unsigned int vh = blockIdx.x;
    if (vh >= num_v_heads) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    const bool compute_output = (output != h_state_inter);
    float* H = h_state + (unsigned long long)vh * k_dim * v_dim;
    __shared__ float smem_k[128];
    __shared__ float smem_q[128];

    // Each thread owns column tid of the k_dim x v_dim state; load once.
    float H_reg[K_DIM];
    if (tid < v_dim) {
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H_reg[j] = H[(unsigned long long)j * v_dim + tid];
        }
    }

    for (unsigned int token = 0; token < num_tokens; token++) {
        const float* k_ptr = key
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* v_ptr = value
            + (unsigned long long)token * v_stride + vh * v_dim;
        const float g = fminf(fmaxf(
            gate[(unsigned long long)token * gate_beta_stride + vh], 0.0f), 1.0f);
        const float bt =
            beta[(unsigned long long)token * gate_beta_stride + vh];
        if (tid < k_dim) {
            smem_k[tid] = k_ptr[tid];
            if (compute_output) {
                const float* q_ptr = query
                    + (unsigned long long)token * qk_stride + kh * k_dim;
                smem_q[tid] = q_ptr[tid];
            }
        }
        __syncthreads();
        if (tid < v_dim) {
            float v_i = v_ptr[tid];
            float hk_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                hk_dot += H_reg[j] * smem_k[j]
                        + H_reg[j + 1] * smem_k[j + 1]
                        + H_reg[j + 2] * smem_k[j + 2]
                        + H_reg[j + 3] * smem_k[j + 3];
            }
            float v_new_i = (v_i - g * hk_dot) * bt;
            const volatile float* vk = (const volatile float*)smem_k;
            if (compute_output) {
                float q_dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < K_DIM; j += 4) {
                    float h0 = g * H_reg[j] + vk[j] * v_new_i;
                    float h1 = g * H_reg[j + 1] + vk[j + 1] * v_new_i;
                    float h2 = g * H_reg[j + 2] + vk[j + 2] * v_new_i;
                    float h3 = g * H_reg[j + 3] + vk[j + 3] * v_new_i;
                    H_reg[j] = h0;
                    H_reg[j + 1] = h1;
                    H_reg[j + 2] = h2;
                    H_reg[j + 3] = h3;
                    q_dot += h0 * smem_q[j]
                           + h1 * smem_q[j + 1]
                           + h2 * smem_q[j + 2]
                           + h3 * smem_q[j + 3];
                }
                float inv_sqrt_d = rsqrtf((float)k_dim);
                output[(unsigned long long)token * output_stride + vh * v_dim + tid] =
                    q_dot * inv_sqrt_d;
            } else {
                #pragma unroll
                for (int j = 0; j < K_DIM; j += 4) {
                    H_reg[j]     = g * H_reg[j]     + vk[j]     * v_new_i;
                    H_reg[j + 1] = g * H_reg[j + 1] + vk[j + 1] * v_new_i;
                    H_reg[j + 2] = g * H_reg[j + 2] + vk[j + 2] * v_new_i;
                    H_reg[j + 3] = g * H_reg[j + 3] + vk[j + 3] * v_new_i;
                }
            }
        }
        __syncthreads();
    }

    // Final H writeback.
    if (tid < v_dim) {
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H[(unsigned long long)j * v_dim + tid] = H_reg[j];
        }
    }
}

// Register-resident H counterpart of gated_delta_rule_decode_f32_sequence.
// Identical arithmetic order (single-accumulator hk_dot/q_dot, unroll-4,
// --fmad=false), but the per-head H column lives in registers for the whole
// token loop instead of being re-read from global 3x per token (pass 1 read,
// pass 2 read/write, snapshot read). Global traffic drops from
// ~3 * k_dim * v_dim * num_tokens to ~1 * k_dim * v_dim per layer call
// (initial load + final writeback + num_tokens snapshot writes, which are
// the exact-state commit contract and stay in global).
//
// Grid: (num_v_heads, 1, 1)  Block: (128, 1, 1)
// Shared: 2 * k_dim * 4 bytes (k + q buffers).
extern "C" __global__ void __launch_bounds__(128, 1)
gated_delta_rule_decode_f32_sequence_persistent(
    float* __restrict__ h_state,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ output,
    float* __restrict__ h_state_inter,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gate_beta_stride,
    unsigned int output_stride,
    unsigned int inter_stride
) {
    const unsigned int vh = blockIdx.x;
    if (vh >= num_v_heads) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    float* H = h_state + (unsigned long long)vh * k_dim * v_dim;
    extern __shared__ float smem[];
    float* smem_k = smem;
    float* smem_q = smem + K_DIM;

    // Each thread owns column tid of the k_dim x v_dim state; load once.
    float H_reg[K_DIM];
    if (tid < v_dim) {
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H_reg[j] = H[(unsigned long long)j * v_dim + tid];
        }
    }

    for (unsigned int token = 0; token < num_tokens; token++) {
        const float* q_ptr = query
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* k_ptr = key
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* v_ptr = value
            + (unsigned long long)token * v_stride + vh * v_dim;
        const float g = fminf(fmaxf(
            gate[(unsigned long long)token * gate_beta_stride + vh], 0.0f), 1.0f);
        const float bt =
            beta[(unsigned long long)token * gate_beta_stride + vh];
        if (tid < k_dim) {
            smem_k[tid] = k_ptr[tid];
            smem_q[tid] = q_ptr[tid];
        }
        __syncthreads();
        if (tid < v_dim) {
            float v_i = v_ptr[tid];
            // Pass 1: hk_dot = H^T . k (single accumulator, unroll over K_DIM
            // so H_reg[j] indexing is compile-time constant and stays in RF)
            float hk_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                hk_dot += H_reg[j] * smem_k[j]
                        + H_reg[j + 1] * smem_k[j + 1]
                        + H_reg[j + 2] * smem_k[j + 2]
                        + H_reg[j + 3] * smem_k[j + 3];
            }
            float v_new_i = (v_i - g * hk_dot) * bt;
            // Pass 2: H <- g*H + k*v_new; q_dot = H_new^T . q
            const volatile float* vk = (const volatile float*)smem_k;
            float q_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                float h0 = g * H_reg[j] + vk[j] * v_new_i;
                float h1 = g * H_reg[j + 1] + vk[j + 1] * v_new_i;
                float h2 = g * H_reg[j + 2] + vk[j + 2] * v_new_i;
                float h3 = g * H_reg[j + 3] + vk[j + 3] * v_new_i;
                H_reg[j] = h0;
                H_reg[j + 1] = h1;
                H_reg[j + 2] = h2;
                H_reg[j + 3] = h3;
                q_dot += h0 * smem_q[j]
                       + h1 * smem_q[j + 1]
                       + h2 * smem_q[j + 2]
                       + h3 * smem_q[j + 3];
            }
            float inv_sqrt_d = rsqrtf((float)k_dim);
            output[(unsigned long long)token * output_stride + vh * v_dim + tid] =
                q_dot * inv_sqrt_d;
            // Exact-state snapshot (commit contract): write post-token H.
            float* snapshot = h_state_inter
                + (unsigned long long)token * inter_stride
                + (unsigned long long)vh * k_dim * v_dim;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                snapshot[(j + 0) * v_dim + tid] = H_reg[j];
                snapshot[(j + 1) * v_dim + tid] = H_reg[j + 1];
                snapshot[(j + 2) * v_dim + tid] = H_reg[j + 2];
                snapshot[(j + 3) * v_dim + tid] = H_reg[j + 3];
            }
        }
        __syncthreads();
    }

    // Final H writeback.
    if (tid < v_dim) {
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H[(unsigned long long)j * v_dim + tid] = H_reg[j];
        }
    }
}

// ── LAZY-COMMIT twin of the persistent kernel ────────────────────────────
// Skips ALL per-token H snapshots (measured 58.6% of this kernel: 413 -> 171
// us/call at matched k=16 histograms). Rollback recomputes the needed state
// instead: h_state is left holding the step-initial H, and the replay is the
// nosnap kernel over the first `num_accepted` retained tokens — identical
// arithmetic in identical order, so the reconstructed state is bit-exact.
// FLAT-CHAIN ONLY: the tree kernel reads inter[parent] mid-launch and must
// keep writing every slot (verified against gated_delta_rule_tree.cu).
extern "C" __global__ void __launch_bounds__(128, 3)
gated_delta_rule_decode_f32_sequence_lazyfinal(
    float* __restrict__ h_state,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ output,
    float* __restrict__ h_state_inter,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gate_beta_stride,
    unsigned int output_stride,
    unsigned int inter_stride
) {
    const unsigned int vh = blockIdx.x;
    if (vh >= num_v_heads) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    float* H = h_state + (unsigned long long)vh * k_dim * v_dim;
    extern __shared__ float smem[];
    float* smem_k = smem;
    float* smem_q = smem + K_DIM;

    // Each thread owns column tid of the k_dim x v_dim state; load once.
    float H_reg[K_DIM];
    if (tid < v_dim) {
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H_reg[j] = H[(unsigned long long)j * v_dim + tid];
        }
    }

    for (unsigned int token = 0; token < num_tokens; token++) {
        const float* q_ptr = query
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* k_ptr = key
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* v_ptr = value
            + (unsigned long long)token * v_stride + vh * v_dim;
        const float g = fminf(fmaxf(
            gate[(unsigned long long)token * gate_beta_stride + vh], 0.0f), 1.0f);
        const float bt =
            beta[(unsigned long long)token * gate_beta_stride + vh];
        if (tid < k_dim) {
            smem_k[tid] = k_ptr[tid];
            smem_q[tid] = q_ptr[tid];
        }
        __syncthreads();
        if (tid < v_dim) {
            float v_i = v_ptr[tid];
            // Pass 1: hk_dot = H^T . k (single accumulator, unroll over K_DIM
            // so H_reg[j] indexing is compile-time constant and stays in RF)
            float hk_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                hk_dot += H_reg[j] * smem_k[j]
                        + H_reg[j + 1] * smem_k[j + 1]
                        + H_reg[j + 2] * smem_k[j + 2]
                        + H_reg[j + 3] * smem_k[j + 3];
            }
            float v_new_i = (v_i - g * hk_dot) * bt;
            // Pass 2: H <- g*H + k*v_new; q_dot = H_new^T . q
            const volatile float* vk = (const volatile float*)smem_k;
            float q_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                float h0 = g * H_reg[j] + vk[j] * v_new_i;
                float h1 = g * H_reg[j + 1] + vk[j + 1] * v_new_i;
                float h2 = g * H_reg[j + 2] + vk[j + 2] * v_new_i;
                float h3 = g * H_reg[j + 3] + vk[j + 3] * v_new_i;
                H_reg[j] = h0;
                H_reg[j + 1] = h1;
                H_reg[j + 2] = h2;
                H_reg[j + 3] = h3;
                q_dot += h0 * smem_q[j]
                       + h1 * smem_q[j + 1]
                       + h2 * smem_q[j + 2]
                       + h3 * smem_q[j + 3];
            }
            float inv_sqrt_d = rsqrtf((float)k_dim);
            output[(unsigned long long)token * output_stride + vh * v_dim + tid] =
                q_dot * inv_sqrt_d;
        }
        __syncthreads();
    }

    // LAZY-COMMIT CONTRACT: h_state is NOT touched — it still holds the
    // step-initial H, which is exactly what the rollback replay needs as its
    // starting state. The final (post-all-tokens) H goes into the LAST
    // intermediate slot, so the all-accepted commit reads inter[num_tokens-1]
    // just as it would from the snapshotting kernels. Per-token snapshots are
    // skipped entirely: the commit contract reads exactly one index
    // (impl_b2.rs), and replay reconstructs it bit-exactly from initial H +
    // this step's retained q/k/v/gate/beta (same arithmetic, same order).
    if (num_tokens > 0 && tid < v_dim) {
        float* fin = h_state_inter
            + (unsigned long long)(num_tokens - 1) * inter_stride
            + (unsigned long long)vh * k_dim * v_dim;
        #pragma unroll
        for (int j = 0; j < K_DIM; j += 4) {
            fin[(j + 0) * v_dim + tid] = H_reg[j];
            fin[(j + 1) * v_dim + tid] = H_reg[j + 1];
            fin[(j + 2) * v_dim + tid] = H_reg[j + 2];
            fin[(j + 3) * v_dim + tid] = H_reg[j + 3];
        }
    }
}

extern "C" __global__ void gated_delta_rule_chunk2(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    float* __restrict__ h_state_intermediate,
    unsigned int batch_size,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gb_stride
) {
    const unsigned int vh = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    const unsigned int hv_size = k_dim * v_dim;
    float* H = h_state + ((b*num_v_heads+vh)*hv_size);
    float* H_inter = h_state_intermediate + ((b*num_v_heads+vh)*hv_size);
    const __nv_bfloat16* q0=query+(b*2)*qk_stride+kh*k_dim;
    const __nv_bfloat16* k0=key+(b*2)*qk_stride+kh*k_dim;
    const __nv_bfloat16* v0=value+(b*2)*v_stride+vh*v_dim;
    const float g0=fminf(fmaxf(gate[(b*2)*gb_stride+vh], 0.0f), 1.0f), bt0=beta[(b*2)*gb_stride+vh];
    const __nv_bfloat16* q1=query+(b*2+1)*qk_stride+kh*k_dim;
    const __nv_bfloat16* k1=key+(b*2+1)*qk_stride+kh*k_dim;
    const __nv_bfloat16* v1=value+(b*2+1)*v_stride+vh*v_dim;
    const float g1=fminf(fmaxf(gate[(b*2+1)*gb_stride+vh], 0.0f), 1.0f), bt1=beta[(b*2+1)*gb_stride+vh];
    __shared__ float sk0[128],sq0[128],sk1[128],sq1[128];
    if (tid<k_dim) {
        sk0[tid]=(float)k0[tid]; sq0[tid]=(float)q0[tid];
        sk1[tid]=(float)k1[tid]; sq1[tid]=(float)q1[tid];
    }
    __syncthreads();
    if (tid<v_dim) {
        float vi0=(float)v0[tid], vi1=(float)v1[tid];
        float hk0=0.0f;
        #pragma unroll 4
        for (unsigned int j=0;j<k_dim;j+=4) {
            float h0=H[(j+0)*v_dim+tid],h1=H[(j+1)*v_dim+tid],h2=H[(j+2)*v_dim+tid],h3=H[(j+3)*v_dim+tid];
            hk0+=h0*sk0[j]+h1*sk0[j+1]+h2*sk0[j+2]+h3*sk0[j+3];
        }
        float v_new_0=(vi0-g0*hk0)*bt0;
        float q0_dot=0.0f,hk1=0.0f;
        #pragma unroll 4
        for (unsigned int j=0;j<k_dim;j+=4) {
            float h0=H[(j+0)*v_dim+tid],h1=H[(j+1)*v_dim+tid],h2=H[(j+2)*v_dim+tid],h3=H[(j+3)*v_dim+tid];
            h0=g0*h0+sk0[j]*v_new_0; h1=g0*h1+sk0[j+1]*v_new_0;
            h2=g0*h2+sk0[j+2]*v_new_0; h3=g0*h3+sk0[j+3]*v_new_0;
            H_inter[(j+0)*v_dim+tid]=h0; H_inter[(j+1)*v_dim+tid]=h1;
            H_inter[(j+2)*v_dim+tid]=h2; H_inter[(j+3)*v_dim+tid]=h3;
            q0_dot+=h0*sq0[j]+h1*sq0[j+1]+h2*sq0[j+2]+h3*sq0[j+3];
            hk1+=h0*sk1[j]+h1*sk1[j+1]+h2*sk1[j+2]+h3*sk1[j+3];
        }
        float v_new_1=(vi1-g1*hk1)*bt1;
        float q1_dot=0.0f;
        #pragma unroll 4
        for (unsigned int j=0;j<k_dim;j+=4) {
            float h0=H_inter[(j+0)*v_dim+tid],h1=H_inter[(j+1)*v_dim+tid],h2=H_inter[(j+2)*v_dim+tid],h3=H_inter[(j+3)*v_dim+tid];
            h0=g1*h0+sk1[j]*v_new_1; h1=g1*h1+sk1[j+1]*v_new_1;
            h2=g1*h2+sk1[j+2]*v_new_1; h3=g1*h3+sk1[j+3]*v_new_1;
            H[(j+0)*v_dim+tid]=h0; H[(j+1)*v_dim+tid]=h1;
            H[(j+2)*v_dim+tid]=h2; H[(j+3)*v_dim+tid]=h3;
            q1_dot+=h0*sq1[j]+h1*sq1[j+1]+h2*sq1[j+2]+h3*sq1[j+3];
        }
        float inv_sqrt_d=rsqrtf((float)k_dim);
        output[(b*2*num_v_heads+vh)*v_dim+tid]=__float2bfloat16(q0_dot*inv_sqrt_d);
        output[((b*2+1)*num_v_heads+vh)*v_dim+tid]=__float2bfloat16(q1_dot*inv_sqrt_d);
    }
}

extern "C" __global__ void gated_delta_rule_chunk3(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    float* __restrict__ h_state_inter0,
    float* __restrict__ h_state_inter1,
    unsigned int batch_size,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gb_stride
) {
    const unsigned int vh = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    const unsigned int hv_size = k_dim * v_dim;
    float* H = h_state + ((b*num_v_heads+vh)*hv_size);
    float* Hi0 = h_state_inter0 + ((b*num_v_heads+vh)*hv_size);
    float* Hi1 = h_state_inter1 + ((b*num_v_heads+vh)*hv_size);
    const __nv_bfloat16* q0=query+(b*3)*qk_stride+kh*k_dim;
    const __nv_bfloat16* k0=key+(b*3)*qk_stride+kh*k_dim;
    const __nv_bfloat16* v0=value+(b*3)*v_stride+vh*v_dim;
    const float g0=fminf(fmaxf(gate[(b*3)*gb_stride+vh], 0.0f), 1.0f), bt0=beta[(b*3)*gb_stride+vh];
    const __nv_bfloat16* q1=query+(b*3+1)*qk_stride+kh*k_dim;
    const __nv_bfloat16* k1=key+(b*3+1)*qk_stride+kh*k_dim;
    const __nv_bfloat16* v1=value+(b*3+1)*v_stride+vh*v_dim;
    const float g1=fminf(fmaxf(gate[(b*3+1)*gb_stride+vh], 0.0f), 1.0f), bt1=beta[(b*3+1)*gb_stride+vh];
    const __nv_bfloat16* q2=query+(b*3+2)*qk_stride+kh*k_dim;
    const __nv_bfloat16* k2=key+(b*3+2)*qk_stride+kh*k_dim;
    const __nv_bfloat16* v2=value+(b*3+2)*v_stride+vh*v_dim;
    const float g2=fminf(fmaxf(gate[(b*3+2)*gb_stride+vh], 0.0f), 1.0f), bt2=beta[(b*3+2)*gb_stride+vh];
    __shared__ float sk0[128],sq0[128],sk1[128],sq1[128],sk2[128],sq2[128];
    if (tid<k_dim) {
        sk0[tid]=(float)k0[tid]; sq0[tid]=(float)q0[tid];
        sk1[tid]=(float)k1[tid]; sq1[tid]=(float)q1[tid];
        sk2[tid]=(float)k2[tid]; sq2[tid]=(float)q2[tid];
    }
    __syncthreads();
    if (tid<v_dim) {
        float vi0=(float)v0[tid],vi1=(float)v1[tid],vi2=(float)v2[tid];
        float hk0=0.0f;
        #pragma unroll 4
        for (unsigned int j=0;j<k_dim;j+=4) {
            float h0=H[(j+0)*v_dim+tid],h1=H[(j+1)*v_dim+tid],h2=H[(j+2)*v_dim+tid],h3=H[(j+3)*v_dim+tid];
            hk0+=h0*sk0[j]+h1*sk0[j+1]+h2*sk0[j+2]+h3*sk0[j+3];
        }
        float v_new_0=(vi0-g0*hk0)*bt0;
        float q0_dot=0.0f,hk1=0.0f;
        #pragma unroll 4
        for (unsigned int j=0;j<k_dim;j+=4) {
            float h0=H[(j+0)*v_dim+tid],h1=H[(j+1)*v_dim+tid],h2=H[(j+2)*v_dim+tid],h3=H[(j+3)*v_dim+tid];
            h0=g0*h0+sk0[j]*v_new_0; h1=g0*h1+sk0[j+1]*v_new_0;
            h2=g0*h2+sk0[j+2]*v_new_0; h3=g0*h3+sk0[j+3]*v_new_0;
            Hi0[(j+0)*v_dim+tid]=h0; Hi0[(j+1)*v_dim+tid]=h1;
            Hi0[(j+2)*v_dim+tid]=h2; Hi0[(j+3)*v_dim+tid]=h3;
            q0_dot+=h0*sq0[j]+h1*sq0[j+1]+h2*sq0[j+2]+h3*sq0[j+3];
            hk1+=h0*sk1[j]+h1*sk1[j+1]+h2*sk1[j+2]+h3*sk1[j+3];
        }
        float v_new_1=(vi1-g1*hk1)*bt1;
        float q1_dot=0.0f,hk2=0.0f;
        #pragma unroll 4
        for (unsigned int j=0;j<k_dim;j+=4) {
            float h0=Hi0[(j+0)*v_dim+tid],h1=Hi0[(j+1)*v_dim+tid],h2=Hi0[(j+2)*v_dim+tid],h3=Hi0[(j+3)*v_dim+tid];
            h0=g1*h0+sk1[j]*v_new_1; h1=g1*h1+sk1[j+1]*v_new_1;
            h2=g1*h2+sk1[j+2]*v_new_1; h3=g1*h3+sk1[j+3]*v_new_1;
            Hi1[(j+0)*v_dim+tid]=h0; Hi1[(j+1)*v_dim+tid]=h1;
            Hi1[(j+2)*v_dim+tid]=h2; Hi1[(j+3)*v_dim+tid]=h3;
            q1_dot+=h0*sq1[j]+h1*sq1[j+1]+h2*sq1[j+2]+h3*sq1[j+3];
            hk2+=h0*sk2[j]+h1*sk2[j+1]+h2*sk2[j+2]+h3*sk2[j+3];
        }
        float v_new_2=(vi2-g2*hk2)*bt2;
        float q2_dot=0.0f;
        #pragma unroll 4
        for (unsigned int j=0;j<k_dim;j+=4) {
            float h0=Hi1[(j+0)*v_dim+tid],h1=Hi1[(j+1)*v_dim+tid],h2=Hi1[(j+2)*v_dim+tid],h3=Hi1[(j+3)*v_dim+tid];
            h0=g2*h0+sk2[j]*v_new_2; h1=g2*h1+sk2[j+1]*v_new_2;
            h2=g2*h2+sk2[j+2]*v_new_2; h3=g2*h3+sk2[j+3]*v_new_2;
            H[(j+0)*v_dim+tid]=h0; H[(j+1)*v_dim+tid]=h1;
            H[(j+2)*v_dim+tid]=h2; H[(j+3)*v_dim+tid]=h3;
            q2_dot+=h0*sq2[j]+h1*sq2[j+1]+h2*sq2[j+2]+h3*sq2[j+3];
        }
        float inv_sqrt_d=rsqrtf((float)k_dim);
        output[(b*3*num_v_heads+vh)*v_dim+tid]=__float2bfloat16(q0_dot*inv_sqrt_d);
        output[((b*3+1)*num_v_heads+vh)*v_dim+tid]=__float2bfloat16(q1_dot*inv_sqrt_d);
        output[((b*3+2)*num_v_heads+vh)*v_dim+tid]=__float2bfloat16(q2_dot*inv_sqrt_d);
    }
}

// ── Cross-sequence multi-row twins (ATLAS_QWEN4_BATCHED_K5_GDN_MULTI) ────
// One launch runs the ordered K-row GDN recurrence for every sequence of a
// cross-sequence verify frame: grid (num_v_heads, num_seqs). Block
// (vh, s) executes, for sequence s, exactly the statement sequence of
// gated_delta_rule_decode_f32_sequence_persistent (SNAPSHOT_ALL) or
// gated_delta_rule_decode_f32_sequence_lazyfinal (!SNAPSHOT_ALL) on that
// sequence's own state, conv rows, gates and intermediates, so each
// sequence's results are bit-identical to its single-sequence launch.
// Per-sequence pointers come from device tables:
//   h_ptrs[s]     live FP32 H (persistent: final H written back; lazyfinal:
//                 left at step-initial)
//   rows_ptrs[s]  FP32 conv rows [q | k | v | out] (row stride qkv_stride);
//                 when (gate_ptrs[s] & 1) is set in lazyfinal mode, the tail
//                 at `rows + 16 * qk_stride` receives retained [gate | beta]
//                 rows (matching Rust's GDN_LAZY_MAX_K = 16 arena layout).
//   gate_ptrs[s]  FP32 gates [gate | beta] (row stride gate_beta_stride),
//                 bit 0 tagged to request copy into `rows + 16 * qk_stride`.
//   inter_ptrs[s] FP32 H intermediates (row stride inter_stride)
template <bool SNAPSHOT_ALL>
__device__ __forceinline__ void gdn_f32_sequence_multi_body(
    float* __restrict__ h_state,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ output,
    float* __restrict__ h_state_inter,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gate_beta_stride,
    unsigned int output_stride,
    unsigned int inter_stride,
    float* __restrict__ retain_gates = nullptr
) {
    const unsigned int vh = blockIdx.x;
    if (vh >= num_v_heads) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    float* H = h_state + (unsigned long long)vh * k_dim * v_dim;
    extern __shared__ float smem[];
    float* smem_k = smem;
    float* smem_q = smem + K_DIM;

    float H_reg[K_DIM];
    if (tid < v_dim) {
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H_reg[j] = H[(unsigned long long)j * v_dim + tid];
        }
    }

    for (unsigned int token = 0; token < num_tokens; token++) {
        const float* q_ptr = query
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* k_ptr = key
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* v_ptr = value
            + (unsigned long long)token * v_stride + vh * v_dim;
        const float raw_g = gate[(unsigned long long)token * gate_beta_stride + vh];
        const float g = fminf(fmaxf(raw_g, 0.0f), 1.0f);
        const float bt =
            beta[(unsigned long long)token * gate_beta_stride + vh];
        if (!SNAPSHOT_ALL && retain_gates != nullptr && tid == 0) {
            retain_gates[(unsigned long long)token * gate_beta_stride + vh] = raw_g;
            retain_gates[(unsigned long long)token * gate_beta_stride + num_v_heads + vh] = bt;
        }
        if (tid < k_dim) {
            smem_k[tid] = k_ptr[tid];
            smem_q[tid] = q_ptr[tid];
        }
        __syncthreads();
        if (tid < v_dim) {
            float v_i = v_ptr[tid];
            float hk_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                hk_dot += H_reg[j] * smem_k[j]
                        + H_reg[j + 1] * smem_k[j + 1]
                        + H_reg[j + 2] * smem_k[j + 2]
                        + H_reg[j + 3] * smem_k[j + 3];
            }
            float v_new_i = (v_i - g * hk_dot) * bt;
            const volatile float* vk = (const volatile float*)smem_k;
            float q_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                float h0 = g * H_reg[j] + vk[j] * v_new_i;
                float h1 = g * H_reg[j + 1] + vk[j + 1] * v_new_i;
                float h2 = g * H_reg[j + 2] + vk[j + 2] * v_new_i;
                float h3 = g * H_reg[j + 3] + vk[j + 3] * v_new_i;
                H_reg[j] = h0;
                H_reg[j + 1] = h1;
                H_reg[j + 2] = h2;
                H_reg[j + 3] = h3;
                q_dot += h0 * smem_q[j]
                       + h1 * smem_q[j + 1]
                       + h2 * smem_q[j + 2]
                       + h3 * smem_q[j + 3];
            }
            float inv_sqrt_d = rsqrtf((float)k_dim);
            output[(unsigned long long)token * output_stride + vh * v_dim + tid] =
                q_dot * inv_sqrt_d;
            if (SNAPSHOT_ALL) {
                float* snapshot = h_state_inter
                    + (unsigned long long)token * inter_stride
                    + (unsigned long long)vh * k_dim * v_dim;
                #pragma unroll
                for (int j = 0; j < K_DIM; j += 4) {
                    snapshot[(j + 0) * v_dim + tid] = H_reg[j];
                    snapshot[(j + 1) * v_dim + tid] = H_reg[j + 1];
                    snapshot[(j + 2) * v_dim + tid] = H_reg[j + 2];
                    snapshot[(j + 3) * v_dim + tid] = H_reg[j + 3];
                }
            }
        }
        __syncthreads();
    }

    if (SNAPSHOT_ALL) {
        if (tid < v_dim) {
            #pragma unroll
            for (int j = 0; j < K_DIM; j++) {
                H[(unsigned long long)j * v_dim + tid] = H_reg[j];
            }
        }
    } else if (num_tokens > 0 && tid < v_dim) {
        float* fin = h_state_inter
            + (unsigned long long)(num_tokens - 1) * inter_stride
            + (unsigned long long)vh * k_dim * v_dim;
        #pragma unroll
        for (int j = 0; j < K_DIM; j += 4) {
            fin[(j + 0) * v_dim + tid] = H_reg[j];
            fin[(j + 1) * v_dim + tid] = H_reg[j + 1];
            fin[(j + 2) * v_dim + tid] = H_reg[j + 2];
            fin[(j + 3) * v_dim + tid] = H_reg[j + 3];
        }
    }
}

#define GDN_F32_SEQUENCE_MULTI_KERNEL(NAME, SNAPSHOT_ALL, MIN_BLOCKS)           \
extern "C" __global__ void __launch_bounds__(128, MIN_BLOCKS) NAME(             \
    const unsigned long long* __restrict__ h_ptrs,                              \
    const unsigned long long* __restrict__ rows_ptrs,                           \
    const unsigned long long* __restrict__ gate_ptrs,                           \
    const unsigned long long* __restrict__ inter_ptrs,                          \
    unsigned int num_tokens,                                                    \
    unsigned int num_k_heads,                                                   \
    unsigned int num_v_heads,                                                   \
    unsigned int k_dim,                                                         \
    unsigned int v_dim,                                                         \
    unsigned int key_offset,                                                    \
    unsigned int value_offset,                                                  \
    unsigned int output_offset,                                                 \
    unsigned int beta_offset,                                                   \
    unsigned int qk_stride,                                                     \
    unsigned int v_stride,                                                      \
    unsigned int gate_beta_stride,                                              \
    unsigned int output_stride,                                                 \
    unsigned int inter_stride                                                   \
) {                                                                             \
    const unsigned int s = blockIdx.y;                                          \
    float* rows = (float*)rows_ptrs[s];                                         \
    const unsigned long long raw_gate_ptr = gate_ptrs[s];                       \
    const float* gates = (const float*)(raw_gate_ptr & ~1ull);                  \
    float* retain_gates = ((raw_gate_ptr & 1ull) != 0ull)                       \
        ? (rows + 16ull * (unsigned long long)qk_stride)                        \
        : nullptr;                                                              \
    gdn_f32_sequence_multi_body<SNAPSHOT_ALL>(                                  \
        (float*)h_ptrs[s], rows, rows + key_offset, rows + value_offset,        \
        gates, gates + beta_offset, rows + output_offset,                       \
        (float*)inter_ptrs[s], num_tokens, num_k_heads, num_v_heads, k_dim,    \
        v_dim, qk_stride, v_stride, gate_beta_stride, output_stride,            \
        inter_stride, retain_gates);                                            \
}

GDN_F32_SEQUENCE_MULTI_KERNEL(gated_delta_rule_decode_f32_sequence_persistent_multi, true, 2)
GDN_F32_SEQUENCE_MULTI_KERNEL(gated_delta_rule_decode_f32_sequence_lazyfinal_multi, false, 3)

// ── Split-V (SPLIT_V = 4) bit-exact multi-CTA sequence kernels ───────────────
// Splits the 128 independent V-columns of each value head across 4 CTAs
// (gridDim.y = 4, 32 V-columns/CTA = 1 warp, block = 32):
//   - Grid: (num_v_heads, 4, 1) -> 192 CTAs for 48 heads (saturates 188 SMs!)
//   - Shared: 2 * k_dim * 4 bytes (k + q buffers, loaded in 4 coalesced steps)
//   - 0-ULP bit-identical to `gated_delta_rule_decode_f32_sequence_{persistent,lazyfinal}`
//     and `nosnap` rollback replay (identical per-column FP32 unroll-4 order,
//     zero atomics, zero extra scratch).
template <bool LAZY_FINAL>
__device__ __forceinline__ void gdn_f32_sequence_splitv4_body(
    float* __restrict__ h_state,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ output,
    float* __restrict__ h_state_inter,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gate_beta_stride,
    unsigned int output_stride,
    unsigned int inter_stride
) {
    const unsigned int vh = blockIdx.x;
    const unsigned int sv = blockIdx.y;
    if (vh >= num_v_heads || sv >= 4u) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int v_col = sv * 32u + tid;
    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    float* H = h_state + (unsigned long long)vh * k_dim * v_dim;
    extern __shared__ float smem[];
    float* smem_k = smem;
    float* smem_q = smem + K_DIM;

    float H_reg[K_DIM];
    if (v_col < v_dim) {
        #pragma unroll
        for (int j = 0; j < K_DIM; j++) {
            H_reg[j] = H[(unsigned long long)j * v_dim + v_col];
        }
    }

    for (unsigned int token = 0; token < num_tokens; token++) {
        const float* q_ptr = query
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* k_ptr = key
            + (unsigned long long)token * qk_stride + kh * k_dim;
        const float* v_ptr = value
            + (unsigned long long)token * v_stride + vh * v_dim;
        const float g = fminf(fmaxf(
            gate[(unsigned long long)token * gate_beta_stride + vh], 0.0f), 1.0f);
        const float bt =
            beta[(unsigned long long)token * gate_beta_stride + vh];
        #pragma unroll
        for (unsigned int i = tid; i < K_DIM; i += 32u) {
            if (i < k_dim) {
                smem_k[i] = k_ptr[i];
                smem_q[i] = q_ptr[i];
            }
        }
        __syncwarp();
        if (v_col < v_dim) {
            float v_i = v_ptr[v_col];
            float hk_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                hk_dot += H_reg[j] * smem_k[j]
                        + H_reg[j + 1] * smem_k[j + 1]
                        + H_reg[j + 2] * smem_k[j + 2]
                        + H_reg[j + 3] * smem_k[j + 3];
            }
            float v_new_i = (v_i - g * hk_dot) * bt;
            const volatile float* vk = (const volatile float*)smem_k;
            float q_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < K_DIM; j += 4) {
                float h0 = g * H_reg[j] + vk[j] * v_new_i;
                float h1 = g * H_reg[j + 1] + vk[j + 1] * v_new_i;
                float h2 = g * H_reg[j + 2] + vk[j + 2] * v_new_i;
                float h3 = g * H_reg[j + 3] + vk[j + 3] * v_new_i;
                H_reg[j] = h0;
                H_reg[j + 1] = h1;
                H_reg[j + 2] = h2;
                H_reg[j + 3] = h3;
                q_dot += h0 * smem_q[j]
                       + h1 * smem_q[j + 1]
                       + h2 * smem_q[j + 2]
                       + h3 * smem_q[j + 3];
            }
            float inv_sqrt_d = rsqrtf((float)k_dim);
            output[(unsigned long long)token * output_stride + vh * v_dim + v_col] =
                q_dot * inv_sqrt_d;
            if (!LAZY_FINAL) {
                float* snapshot = h_state_inter
                    + (unsigned long long)token * inter_stride
                    + (unsigned long long)vh * k_dim * v_dim;
                #pragma unroll
                for (int j = 0; j < K_DIM; j += 4) {
                    snapshot[(j + 0) * v_dim + v_col] = H_reg[j];
                    snapshot[(j + 1) * v_dim + v_col] = H_reg[j + 1];
                    snapshot[(j + 2) * v_dim + v_col] = H_reg[j + 2];
                    snapshot[(j + 3) * v_dim + v_col] = H_reg[j + 3];
                }
            }
        }
        __syncwarp();
    }

    if (v_col < v_dim) {
        if (LAZY_FINAL) {
            if (num_tokens > 0) {
                float* fin = h_state_inter
                    + (unsigned long long)(num_tokens - 1) * inter_stride
                    + (unsigned long long)vh * k_dim * v_dim;
                #pragma unroll
                for (int j = 0; j < K_DIM; j += 4) {
                    fin[(j + 0) * v_dim + v_col] = H_reg[j];
                    fin[(j + 1) * v_dim + v_col] = H_reg[j + 1];
                    fin[(j + 2) * v_dim + v_col] = H_reg[j + 2];
                    fin[(j + 3) * v_dim + v_col] = H_reg[j + 3];
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < K_DIM; j++) {
                H[(unsigned long long)j * v_dim + v_col] = H_reg[j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(32, 4)
gated_delta_rule_decode_f32_sequence_persistent_splitv4(
    float* __restrict__ h_state,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ output,
    float* __restrict__ h_state_inter,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gate_beta_stride,
    unsigned int output_stride,
    unsigned int inter_stride
) {
    gdn_f32_sequence_splitv4_body<false>(
        h_state, query, key, value, gate, beta, output, h_state_inter,
        num_tokens, num_k_heads, num_v_heads, k_dim, v_dim,
        qk_stride, v_stride, gate_beta_stride, output_stride, inter_stride);
}

extern "C" __global__ void __launch_bounds__(32, 8)
gated_delta_rule_decode_f32_sequence_lazyfinal_splitv4(
    float* __restrict__ h_state,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ output,
    float* __restrict__ h_state_inter,
    unsigned int num_tokens,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gate_beta_stride,
    unsigned int output_stride,
    unsigned int inter_stride
) {
    gdn_f32_sequence_splitv4_body<true>(
        h_state, query, key, value, gate, beta, output, h_state_inter,
        num_tokens, num_k_heads, num_v_heads, k_dim, v_dim,
        qk_stride, v_stride, gate_beta_stride, output_stride, inter_stride);
}
