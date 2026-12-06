// SPDX-License-Identifier: AGPL-3.0-only
//
// Rotary Position Embedding (RoPE) — applied in-place (Slang SPIR-V 1.6 / WGSL)
//
// GPT-NeoX half-split layout (Qwen / Llama lineage). Dimension pairs are
// `(d, d + rotary_dim / 2)` for `d in [0, rotary_dim / 2)`:
//
//   theta = float(positions[tok]) * inv_freq[d]
//   x'[d]            = x[d] * cos(theta) - x[d + half_rot] * sin(theta)
//   x'[d + half_rot] = x[d] * sin(theta) + x[d + half_rot] * cos(theta)
//
// Supports partial RoPE (`rotary_dim < head_dim`): dimensions in
// `[rotary_dim, head_dim)` pass through untouched.
//
// Layout:
//   positions : uint  [num_tokens]
//   inv_freq  : float [rotary_dim / 2]
//   x         : float [num_tokens, num_heads, head_dim]
//
// Dispatch:
//   Workgroups : (ceil((rotary_dim / 2) / 64), num_heads, num_tokens)
//   Threads    : (64, 1, 1)

[shader("compute")]
[numthreads(64, 1, 1)]
void rope_apply(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform uint num_tokens,
    uniform uint num_heads,
    uniform uint head_dim,
    uniform uint rotary_dim,
    StructuredBuffer<uint> positions,
    StructuredBuffer<float> inv_freq,
    RWStructuredBuffer<float> x)
{
    uint d = dispatch_id.x;
    uint h = dispatch_id.y;
    uint tok = dispatch_id.z;
    uint half_rot = rotary_dim >> 1u;

    if (d >= half_rot || h >= num_heads || tok >= num_tokens)
    {
        return;
    }

    uint pos = positions[tok];
    float theta = float(pos) * inv_freq[d];
    float s;
    float c;
    sincos(theta, s, c);

    uint base = (tok * num_heads + h) * head_dim;
    uint i_lo = base + d;
    uint i_hi = base + d + half_rot;
    float lo = x[i_lo];
    float hi = x[i_hi];

    x[i_lo] = lo * c - hi * s;
    x[i_hi] = lo * s + hi * c;
}
