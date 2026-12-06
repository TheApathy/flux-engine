// SPDX-License-Identifier: AGPL-3.0-only
//
// Fused SwiGLU FFN activation (Slang multi-target: Vulkan SPIR-V 1.6 / WebGPU WGSL)
//
//   out_buf[i] = silu(gate[i]) * up[i]
//              = (gate[i] * sigmoid(gate[i])) * up[i]
//
// Uses branch-stabilized sigmoid evaluation so large negative `gate[i]` values
// never overflow `exp(-g)` under strict IEEE-754 WGSL / SPIR-V math rules.
//
// Layout:
//   gate    : float [n]
//   up      : float [n]
//   out_buf : float [n]
//
// Dispatch:
//   Workgroups : (ceil(n / 256), 1, 1)
//   Threads    : (256, 1, 1)

float stable_silu(float g)
{
    if (g >= 0.0f)
    {
        float inv_exp = exp(-g);
        return g / (1.0f + inv_exp);
    }
    float e = exp(g);
    return (g * e) / (1.0f + e);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void swiglu(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform uint n,
    StructuredBuffer<float> gate,
    StructuredBuffer<float> up,
    RWStructuredBuffer<float> out_buf)
{
    uint idx = dispatch_id.x;
    if (idx >= n)
    {
        return;
    }

    float g = gate[idx];
    float u = up[idx];
    out_buf[idx] = stable_silu(g) * u;
}
