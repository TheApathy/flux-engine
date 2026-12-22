// SPDX-License-Identifier: AGPL-3.0-only

// Atlas Spark — Qwen3-VL Vision Encoder CUDA Kernels
//
// All ops use BF16 storage for weights; computations use f32 accumulators.
// Kernels run once per prefill (P ≤ 400 patches), so simplicity > performance.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>

// ── Helpers ──────────────────────────────────────────────────────────────────

__device__ inline float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
__device__ inline __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

// ── GEMM: C[M,N] = A[M,K] @ B[N,K]^T + bias[N]  (BF16 A, BF16 B, BF16 C) ──
// Grid: (ceil(N/32), ceil(M/32), 1)  Block: (32, 32, 1)
extern "C" __global__
void vision_gemm_bias(
    const __nv_bfloat16* __restrict__ A,   // [M, K]
    const __nv_bfloat16* __restrict__ B,   // [N, K]  (transposed)
    const __nv_bfloat16* __restrict__ bias,// [N]
    __nv_bfloat16* __restrict__ C,         // [M, N]
    unsigned int M, unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.y * 32 + threadIdx.y;
    unsigned int col = blockIdx.x * 32 + threadIdx.x;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (unsigned int k = 0; k < K; ++k) {
        acc += bf16_to_f32(A[(unsigned long long)row * K + k])
             * bf16_to_f32(B[(unsigned long long)col * K + k]);
    }
    acc += bf16_to_f32(bias[col]);
    C[(unsigned long long)row * N + col] = f32_to_bf16(acc);
}

// ── GEMM: C[M,N] = A[M,K] @ B[K,N] + bias[N]  (B is NOT transposed) ──
// Grid: (ceil(N/32), ceil(M/32), 1)  Block: (32, 32, 1)
extern "C" __global__
void vision_gemm_bias_nn(
    const __nv_bfloat16* __restrict__ A,   // [M, K]
    const __nv_bfloat16* __restrict__ B,   // [K, N]
    const __nv_bfloat16* __restrict__ bias,// [N]
    __nv_bfloat16* __restrict__ C,         // [M, N]
    unsigned int M, unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.y * 32 + threadIdx.y;
    unsigned int col = blockIdx.x * 32 + threadIdx.x;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (unsigned int k = 0; k < K; ++k) {
        acc += bf16_to_f32(A[(unsigned long long)row * K + k])
             * bf16_to_f32(B[(unsigned long long)k * N + col]);
    }
    acc += bf16_to_f32(bias[col]);
    C[(unsigned long long)row * N + col] = f32_to_bf16(acc);
}

// ── LayerNorm: x = (x - mean) / sqrt(var + eps) * w + b ──
// One block per row.  Block: (min(D, 1024), 1, 1)
extern "C" __global__
void vision_layer_norm(
    __nv_bfloat16* __restrict__ x,         // [N, D] in-place
    const __nv_bfloat16* __restrict__ w,   // [D]
    const __nv_bfloat16* __restrict__ b,   // [D]
    unsigned int N, unsigned int D,
    float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= N || D == 0) return;

    __nv_bfloat16* row_ptr = x + (unsigned long long)row * D;

    // Compute mean.
    float sum = 0.0f;
    for (unsigned int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += bf16_to_f32(row_ptr[i]);
    }
    // Warp reduce.
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float smem_sum[32];
    if (threadIdx.x % 32 == 0) smem_sum[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = (threadIdx.x < (blockDim.x + 31u) / 32u) ? smem_sum[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float mean_val;
    if (threadIdx.x == 0) mean_val = sum / D;
    __syncthreads();

    // Compute variance.
    float var = 0.0f;
    for (unsigned int i = threadIdx.x; i < D; i += blockDim.x) {
        float diff = bf16_to_f32(row_ptr[i]) - mean_val;
        var += diff * diff;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        var += __shfl_down_sync(0xffffffff, var, offset);
    __shared__ float smem_var[32];
    if (threadIdx.x % 32 == 0) smem_var[threadIdx.x / 32] = var;
    __syncthreads();
    var = (threadIdx.x < (blockDim.x + 31u) / 32u) ? smem_var[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1)
        var += __shfl_down_sync(0xffffffff, var, offset);
    __shared__ float inv_std;
    if (threadIdx.x == 0) inv_std = rsqrtf(var / D + eps);
    __syncthreads();

    // Normalize and scale.
    for (unsigned int i = threadIdx.x; i < D; i += blockDim.x) {
        float val = (bf16_to_f32(row_ptr[i]) - mean_val) * inv_std;
        val = val * bf16_to_f32(w[i]) + bf16_to_f32(b[i]);
        row_ptr[i] = f32_to_bf16(val);
    }
}

// ── Add residual in-place: dst[i] += src[i] ──
// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
extern "C" __global__
void vision_add_inplace(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
}

// ── Add positional embeddings: x[i*D .. (i+1)*D] += pos[i*D .. (i+1)*D] ──
// Identical to add_inplace but with a separate pos_embed source.
// Reuse vision_add_inplace for this.

// ── GELU activation (in-place, PyTorch tanh approx: gelu_pytorch_tanh) ──
// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
#define SQRT2F 1.41421356237f
extern "C" __global__
void vision_gelu(
    __nv_bfloat16* __restrict__ x,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = bf16_to_f32(x[i]);
    // tanh-approximation GELU (matches PyTorch's "gelu_pytorch_tanh", which
    // the Qwen3-VL vision config declares via `hidden_act: "gelu_pytorch_tanh"`).
    // Exact GELU via erf differs by ~1e-4 per value; that error compounds
    // across all 27 ViT blocks and was the tail-end of what was keeping
    // specific image recognition from landing.
    //   GELU_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
    const float SQRT_2_OVER_PI = 0.7978845608028654f; // sqrt(2/π)
    const float COEFF = 0.044715f;
    float inner = SQRT_2_OVER_PI * (v + COEFF * v * v * v);
    x[i] = f32_to_bf16(0.5f * v * (1.0f + tanhf(inner)));
}

// ── Scaled dot-product attention + 2D rotary pos emb on Q/K ──
// seq tokens, num_heads heads, head_dim D.
// QKV layout: [seq, 3*H*D] fused.
// rope_cos, rope_sin: [seq, D] precomputed BF16 tables. For each query
// and key token `t` at head dim `d`, the rotary transform is:
//   rotated[d]      = x[d]       * cos[t,d]       - x[d + D/2] * sin[t,d]       (for d < D/2)
//   rotated[d]      = x[d]       * cos[t,d]       + x[d - D/2] * sin[t,d]       (for d ≥ D/2)
// The rope buffers are prebuilt to already reflect the sign pattern of
// the HF `rotate_half` helper, so the kernel only needs to read the
// partner dim (d ± D/2) with the appropriate sign.
// Grid: (seq, num_heads, 1)  Block: (32, 1, 1)
extern "C" __global__
void vision_attention_rope(
    const __nv_bfloat16* __restrict__ QKV, // [seq, 3*H*D]
    __nv_bfloat16* __restrict__ O,          // [seq, H*D]
    const __nv_bfloat16* __restrict__ rope_cos, // [seq, D]
    const __nv_bfloat16* __restrict__ rope_sin, // [seq, D]
    unsigned int seq, unsigned int H, unsigned int D
) {
    unsigned int qi = blockIdx.x;  // query token index
    unsigned int h  = blockIdx.y;  // head index
    if (qi >= seq || h >= H) return;

    unsigned long long hd_stride = (unsigned long long)H * D;
    unsigned long long stride_qkv = 3ULL * hd_stride;
    float scale = rsqrtf((float)D);
    unsigned int half_D = D / 2;

    // Pointers into QKV for this head.
    const __nv_bfloat16* Q_row =
        QKV + (unsigned long long)qi * stride_qkv + (unsigned long long)h * D;  // Q

    // Shared memory: first seq floats for scores, then D floats for
    // this query's pre-rotated Q (cached across all seq kj iterations).
    extern __shared__ float smem[]; // [seq + D]
    float* scores  = smem;
    float* q_rope  = smem + seq;              // [D]
    // (no separate q_rot buffer: we can recompute rotation from q_rope
    // on the fly for K below, but Q needs its own since it's fixed).

    // 1. Rotate Q once per query (all key iterations share it). Each
    //    thread handles a strided slice of D; use all 32 lanes.
    for (unsigned int d = threadIdx.x; d < D; d += blockDim.x) {
        float q_val   = bf16_to_f32(Q_row[d]);
        float q_part  = (d < half_D) ? bf16_to_f32(Q_row[d + half_D])
                                     : bf16_to_f32(Q_row[d - half_D]);
        float q_rot   = (d < half_D) ? -q_part : q_part;
        float q_cos_v = bf16_to_f32(rope_cos[(unsigned long long)qi * D + d]);
        float q_sin_v = bf16_to_f32(rope_sin[(unsigned long long)qi * D + d]);
        q_rope[d] = q_val * q_cos_v + q_rot * q_sin_v;
    }
    __syncthreads();

    // 2. Attention scores: rotate K on the fly, dot with cached Q.
    for (unsigned int kj = 0; kj < seq; ++kj) {
        const __nv_bfloat16* K_row =
            QKV + (unsigned long long)kj * stride_qkv + hd_stride + (unsigned long long)h * D;
        float dot = 0.0f;
        for (unsigned int d = threadIdx.x; d < D; d += blockDim.x) {
            float k_val   = bf16_to_f32(K_row[d]);
            float k_part  = (d < half_D) ? bf16_to_f32(K_row[d + half_D])
                                         : bf16_to_f32(K_row[d - half_D]);
            float k_rot   = (d < half_D) ? -k_part : k_part;
            float k_cos_v = bf16_to_f32(rope_cos[(unsigned long long)kj * D + d]);
            float k_sin_v = bf16_to_f32(rope_sin[(unsigned long long)kj * D + d]);
            float k_r     = k_val * k_cos_v + k_rot * k_sin_v;
            dot += q_rope[d] * k_r;
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        if (threadIdx.x == 0) scores[kj] = dot * scale;
        __syncthreads();
    }

    // Softmax over scores.
    if (threadIdx.x == 0) {
        float max_s = -1e30f;
        for (unsigned int j = 0; j < seq; ++j) max_s = fmaxf(max_s, scores[j]);
        float sum_exp = 0.0f;
        for (unsigned int j = 0; j < seq; ++j) {
            scores[j] = expf(scores[j] - max_s);
            sum_exp += scores[j];
        }
        if (sum_exp > 0.0f) {
            float inv_sum = 1.0f / sum_exp;
            for (unsigned int j = 0; j < seq; ++j) scores[j] *= inv_sum;
        } else {
            for (unsigned int j = 0; j < seq; ++j) scores[j] = 0.0f;
        }
    }
    __syncthreads();

    // Weighted sum of values.
    for (unsigned int d = threadIdx.x; d < D; d += blockDim.x) {
        float out = 0.0f;
        for (unsigned int vj = 0; vj < seq; ++vj) {
            const __nv_bfloat16* V_row =
                QKV + (unsigned long long)vj * stride_qkv + 2ULL * hd_stride + (unsigned long long)h * D;
            out += scores[vj] * bf16_to_f32(V_row[d]);
        }
        O[(unsigned long long)qi * hd_stride + (unsigned long long)h * D + d] = f32_to_bf16(out);
    }
}

// ── Spatial merge: reshape [P, D] → [P/S², S²*D] (out-of-place) ──
// grid_h × grid_w = P patches; merge_size=2 → groups of 2×2.
// Output shape: [P/(merge_size²), merge_size²*D].
// Grid: (P/(merge_size²), 1, 1)  Block: (merge_size²*D but capped at 1024, 1, 1)
extern "C" __global__
void vision_spatial_merge(
    const __nv_bfloat16* __restrict__ src, // [P, D]
    __nv_bfloat16* __restrict__ dst,        // [P/m², m²*D]
    unsigned int grid_h, unsigned int grid_w,
    unsigned int D, unsigned int merge_size
) {
    unsigned int out_idx = blockIdx.x; // output token index
    unsigned int m  = merge_size;
    unsigned int m2 = m * m;
    unsigned int out_gh = grid_h / m;
    unsigned int out_gw = grid_w / m;
    if (out_idx >= out_gh * out_gw) return;

    unsigned int oh = out_idx / out_gw;
    unsigned int ow = out_idx % out_gw;

    // Gather m×m source patches and concatenate their D features.
    for (unsigned int pi = threadIdx.x; pi < m2 * D; pi += blockDim.x) {
        unsigned int p_local = pi / D;  // which patch in the m×m group
        unsigned int d       = pi % D;  // feature index
        unsigned int ph = oh * m + p_local / m;
        unsigned int pw = ow * m + p_local % m;
        unsigned long long src_idx =
            ((unsigned long long)ph * grid_w + pw) * (unsigned long long)D + d;
        dst[(unsigned long long)out_idx * ((unsigned long long)m2 * D) + pi] = src[src_idx];
    }
}

// ── Copy f32 → bf16 (for uploading CPU-computed embeddings to GPU) ──
// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
extern "C" __global__
void vision_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

// ── Copy bf16 → bf16 (for pos_embed slice) ──
// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
extern "C" __global__
void vision_bf16_copy(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = src[i];
}


// ── Row-wise bias add: C[row, col] += bias[col] (BF16 in-place) ──
// Grid: (ceil(M*N/256), 1, 1)  Block: (256, 1, 1)
extern "C" __global__
void vision_add_bias(
    __nv_bfloat16* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    unsigned int M, unsigned int N
) {
    if (N == 0) return;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)M * N;
    if (idx >= total) return;
    unsigned int col = (unsigned int)(idx % N);
    C[idx] = f32_to_bf16(bf16_to_f32(C[idx]) + bf16_to_f32(bias[col]));
}

// ── In-place 2D RoPE on Q and K slices of QKV[seq, 3*H*D] ──
// Grid: (seq, H, 1)  Block: (64, 1, 1)  (requires D/2 <= 64, i.e., D <= 128)
extern "C" __global__
void vision_apply_rope_qk(
    __nv_bfloat16* __restrict__ QKV,
    const __nv_bfloat16* __restrict__ rope_cos,
    const __nv_bfloat16* __restrict__ rope_sin,
    unsigned int seq, unsigned int H, unsigned int D
) {
    unsigned int t = blockIdx.x;
    unsigned int h = blockIdx.y;
    unsigned int d = threadIdx.x;
    unsigned int half_D = D >> 1;
    if (t >= seq || h >= H || d >= half_D) return;

    unsigned long long hd_stride = (unsigned long long)H * D;
    unsigned long long stride_qkv = 3ULL * hd_stride;
    unsigned long long t_d = (unsigned long long)t * D;
    float c0 = bf16_to_f32(rope_cos[t_d + d]);
    float s0 = bf16_to_f32(rope_sin[t_d + d]);
    float c1 = bf16_to_f32(rope_cos[t_d + d + half_D]);
    float s1 = bf16_to_f32(rope_sin[t_d + d + half_D]);

    // Rotate Q
    __nv_bfloat16* q_row = QKV + (unsigned long long)t * stride_qkv + (unsigned long long)h * D;
    float q0 = bf16_to_f32(q_row[d]);
    float q1 = bf16_to_f32(q_row[d + half_D]);
    q_row[d]          = f32_to_bf16(q0 * c0 - q1 * s0);
    q_row[d + half_D] = f32_to_bf16(q1 * c1 + q0 * s1);

    // Rotate K
    __nv_bfloat16* k_row =
        QKV + (unsigned long long)t * stride_qkv + hd_stride + (unsigned long long)h * D;
    float k0 = bf16_to_f32(k_row[d]);
    float k1 = bf16_to_f32(k_row[d + half_D]);
    k_row[d]          = f32_to_bf16(k0 * c0 - k1 * s0);
    k_row[d + half_D] = f32_to_bf16(k1 * c1 + k0 * s1);
}

// ── Tiled online-softmax Vision SDPA (pre-rotated Q and K in QKV) ──
// Supports D <= 96 (Qwen3-VL / Qwen4 ViT has D=72).
// Grid: (ceil(seq/8), H, 1)  Block: (256, 1, 1)  (8 warps = 8 queries/CTA)
extern "C" __global__
void vision_attention_rope_tiled(
    const __nv_bfloat16* __restrict__ QKV,  // [seq, 3*H*D] (Q, K pre-rotated)
    __nv_bfloat16* __restrict__ O,          // [seq, H*D]
    unsigned int seq, unsigned int H, unsigned int D
) {
    constexpr unsigned int BQ = 8;
    constexpr unsigned int BK = 32;
    constexpr unsigned int D_STRIDE = 96;

    unsigned int wid  = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int qi   = blockIdx.x * BQ + wid;
    unsigned int h    = blockIdx.y;
    if (h >= H) return;

    unsigned long long hd_stride = (unsigned long long)H * D;
    unsigned long long stride_qkv = 3ULL * hd_stride;
    float scale = rsqrtf((float)D);

    __shared__ __nv_bfloat16 sK[BK][D_STRIDE];
    __shared__ __nv_bfloat16 sV[BK][D_STRIDE];
    __shared__ float scores_w[BQ][BK];

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (qi < seq) {
        const __nv_bfloat16* q_row =
            QKV + (unsigned long long)qi * stride_qkv + (unsigned long long)h * D;
        if (lane < D)      q0 = bf16_to_f32(q_row[lane]);
        if (lane + 32 < D) q1 = bf16_to_f32(q_row[lane + 32]);
        if (lane + 64 < D) q2 = bf16_to_f32(q_row[lane + 64]);
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (unsigned int t = 0; t < seq; t += BK) {
        unsigned int tile_len = (t + BK <= seq) ? BK : (seq - t);
        unsigned int total_elems = tile_len * D;
        for (unsigned int idx = threadIdx.x; idx < total_elems; idx += 256) {
            unsigned int j = idx / D;
            unsigned int d = idx % D;
            unsigned int kj = t + j;
            const __nv_bfloat16* base =
                QKV + (unsigned long long)kj * stride_qkv + (unsigned long long)h * D;
            sK[j][d] = base[hd_stride + d];
            sV[j][d] = base[2ULL * hd_stride + d];
        }
        __syncthreads();

        if (qi < seq) {
            for (unsigned int j = 0; j < tile_len; ++j) {
                float dot = 0.0f;
                if (lane < D)      dot += q0 * bf16_to_f32(sK[j][lane]);
                if (lane + 32 < D) dot += q1 * bf16_to_f32(sK[j][lane + 32]);
                if (lane + 64 < D) dot += q2 * bf16_to_f32(sK[j][lane + 64]);
                for (int off = 16; off > 0; off >>= 1)
                    dot += __shfl_down_sync(0xffffffff, dot, off);
                if (lane == 0) scores_w[wid][j] = dot * scale;
            }
            __syncwarp();

            float s = (lane < tile_len) ? scores_w[wid][lane] : -1e30f;
            float m_tile = s;
            for (int off = 16; off > 0; off >>= 1)
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, off));

            float m_new = fmaxf(m_i, m_tile);
            float alpha = __expf(m_i - m_new);
            float p_val = (lane < tile_len) ? __expf(s - m_new) : 0.0f;
            scores_w[wid][lane] = p_val;

            float l_tile = p_val;
            for (int off = 16; off > 0; off >>= 1)
                l_tile += __shfl_xor_sync(0xffffffff, l_tile, off);

            l_i = l_i * alpha + l_tile;
            m_i = m_new;
            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
            __syncwarp();

            for (unsigned int j = 0; j < tile_len; ++j) {
                float w = scores_w[wid][j];
                if (lane < D)      o0 += w * bf16_to_f32(sV[j][lane]);
                if (lane + 32 < D) o1 += w * bf16_to_f32(sV[j][lane + 32]);
                if (lane + 64 < D) o2 += w * bf16_to_f32(sV[j][lane + 64]);
            }
        }
        __syncthreads();
    }

    if (qi < seq) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* o_row =
            O + (unsigned long long)qi * hd_stride + (unsigned long long)h * D;
        if (lane < D)      o_row[lane]      = f32_to_bf16(o0 * inv_l);
        if (lane + 32 < D) o_row[lane + 32] = f32_to_bf16(o1 * inv_l);
        if (lane + 64 < D) o_row[lane + 64] = f32_to_bf16(o2 * inv_l);
    }
}
