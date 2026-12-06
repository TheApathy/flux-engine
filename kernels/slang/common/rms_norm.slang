// SPDX-License-Identifier: AGPL-3.0-only
//
// RMSNorm (Slang multi-target compute shader: Vulkan SPIR-V 1.6 / WebGPU WGSL)
//
//   out_buf[tok, i] = (x[tok, i] / sqrt(mean_j(x[tok, j]^2) + eps)) * weight[i]
//
// Layout:
//   x       : float [num_tokens, hidden_size]
//   weight  : float [hidden_size]
//   out_buf : float [num_tokens, hidden_size]
//
// Dispatch:
//   Workgroups : (num_tokens, 1, 1)
//   Threads    : (256, 1, 1)
//
// Uses portable groupshared tree reduction (no fixed wave-size assumption) so
// the exact same source compiles cleanly to both `spirv_1_6` and `wgsl`.

static const uint RMS_NORM_THREADS = 256u;

groupshared float s_partial_ssq[RMS_NORM_THREADS];

[shader("compute")]
[numthreads(256, 1, 1)]
void rms_norm(
    uint3 group_id        : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID,
    uniform uint hidden_size,
    uniform float eps,
    StructuredBuffer<float> x,
    StructuredBuffer<float> weight,
    RWStructuredBuffer<float> out_buf)
{
    if (hidden_size == 0u)
    {
        return;
    }

    uint tok_idx = group_id.x;
    uint tid = group_thread_id.x;
    uint row_offset = tok_idx * hidden_size;

    // FP32 sum-of-squares accumulation across this token's hidden row.
    float local_ssq = 0.0f;
    for (uint i = tid; i < hidden_size; i += RMS_NORM_THREADS)
    {
        float v = x[row_offset + i];
        local_ssq += v * v;
    }

    s_partial_ssq[tid] = local_ssq;
    GroupMemoryBarrierWithGroupSync();

    // Parallel tree reduction in groupshared memory.
    for (uint stride = RMS_NORM_THREADS >> 1u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride)
        {
            s_partial_ssq[tid] += s_partial_ssq[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float inv_rms = rsqrt(s_partial_ssq[0] / float(hidden_size) + eps);
    for (uint i = tid; i < hidden_size; i += RMS_NORM_THREADS)
    {
        out_buf[row_offset + i] = x[row_offset + i] * inv_rms * weight[i];
    }
}
