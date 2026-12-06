// SPDX-License-Identifier: AGPL-3.0-only
//
// Decode-path affine 8-bit quantized GEMV (Slang SPIR-V 1.6 / WGSL)
//
//   y[row] = sum_{j=0..k-1} (float(q8[row, j]) * scales[row, g] + biases[row, g]) * x[j]
//   where g = j / group_size, and four consecutive uint8 weights are packed into
//   one little-endian `uint` word (`k % 4 == 0`, `group_size % 4 == 0`, `group_size > 0`).
//
// Matches the exact packed layout and 8-parameter ABI of
// `kernels/metal/common/mlx_int8_gemv.metal`.
//
// Layout:
//   packed : uint  [n, k / 4]
//   scales : float [n, k / group_size]
//   biases : float [n, k / group_size]
//   x      : float [k]
//   y      : float [n]
//
// Dispatch:
//   Workgroups : (n, 1, 1)
//   Threads    : (256, 1, 1)

static const uint GEMV_Q8_THREADS = 256u;

groupshared float s_partial_acc[GEMV_Q8_THREADS];

[shader("compute")]
[numthreads(256, 1, 1)]
void gemv_q8(
    uint3 group_id        : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID,
    uniform uint n,
    uniform uint k,
    uniform uint group_size,
    StructuredBuffer<uint> packed,
    StructuredBuffer<float> scales,
    StructuredBuffer<float> biases,
    StructuredBuffer<float> x,
    RWStructuredBuffer<float> y)
{
    uint row = group_id.x;
    uint tid = group_thread_id.x;
    if (row >= n || k == 0u || group_size < 4u)
    {
        return;
    }

    uint k4 = k >> 2u;
    uint groups_per_row = k / group_size;
    uint group_words = group_size >> 2u;

    uint packed_base = row * k4;
    uint stats_base = row * groups_per_row;

    float acc = 0.0f;
    for (uint word_idx = tid; word_idx < k4; word_idx += GEMV_Q8_THREADS)
    {
        uint word = packed[packed_base + word_idx];
        uint g = word_idx / group_words;
        float s = scales[stats_base + g];
        float b = biases[stats_base + g];

        float w0 = float((word >> 0u) & 0xFFu) * s + b;
        float w1 = float((word >> 8u) & 0xFFu) * s + b;
        float w2 = float((word >> 16u) & 0xFFu) * s + b;
        float w3 = float((word >> 24u) & 0xFFu) * s + b;

        uint x_base = word_idx << 2u;
        acc += w0 * x[x_base + 0u]
             + w1 * x[x_base + 1u]
             + w2 * x[x_base + 2u]
             + w3 * x[x_base + 3u];
    }

    s_partial_acc[tid] = acc;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = GEMV_Q8_THREADS >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride)
        {
            s_partial_acc[tid] += s_partial_acc[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
    {
        y[row] = s_partial_acc[0];
    }
}
