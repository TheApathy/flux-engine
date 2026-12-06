# Slang Common Compute Shaders (`kernels/slang/common/`)

Portable [Slang](https://shader-slang.org/) compute kernels targeting both **Vulkan SPIR-V 1.6** (`slang-vulkan` / `spirv_1_6`) and **WebGPU WGSL** (`slang-webgpu` / `wgsl`) from a single source tree.

All reductions use portable `groupshared` tree reductions (`GroupMemoryBarrierWithGroupSync`) rather than vendor-specific warp/wave widths so the same shaders compile identically across Vulkan and WebGPU devices.

## Shaders & Launch ABI

Each shader mirrors the parameter ordering and math of the corresponding Metal common kernel under `kernels/metal/common/`. System-value inputs (`SV_GroupID`, `SV_GroupThreadID`, `SV_DispatchThreadID`) are hardware-injected and excluded from caller launch arity by `atlas-kernels/build_parse.rs`.

| File | Entry point | Workgroup | Arity | Launch parameters |
|---|---|---|---|---|
| `rms_norm.slang` | `rms_norm` | `(256, 1, 1)` | 5 | `hidden_size: u32`, `eps: f32`, `x: ptr`, `weight: ptr`, `out_buf: ptr` |
| `rope_apply.slang` | `rope_apply` | `(64, 1, 1)` | 7 | `num_tokens: u32`, `num_heads: u32`, `head_dim: u32`, `rotary_dim: u32`, `positions: ptr`, `inv_freq: ptr`, `x: ptr` |
| `swiglu.slang` | `swiglu` | `(256, 1, 1)` | 4 | `n: u32`, `gate: ptr`, `up: ptr`, `out_buf: ptr` |
| `gemv_q8.slang` | `gemv_q8` | `(256, 1, 1)` | 8 | `n: u32`, `k: u32`, `group_size: u32`, `packed: ptr`, `scales: ptr`, `biases: ptr`, `x: ptr`, `y: ptr` |

## Building with `atlas-kernels`

Standard CUDA (`gb10`, `rtx6000` / `sm120`, `gb300` / `sm103`) and Apple Metal builds do **not** require `slangc`.

To target Vulkan SPIR-V or WebGPU WGSL:

```bash
# Vulkan SPIR-V 1.6 (emits spv_modules())
FLUX_TARGET_HW=vulkan cargo build -p atlas-kernels

# WebGPU WGSL (emits wgsl_modules())
FLUX_TARGET_HW=webgpu cargo build -p atlas-kernels
```

### Compiler Discovery & Source-Signature Fallback

`atlas-kernels/build_target.rs` searches for `slangc` in:

1. `ATLAS_SLANGC` (explicit executable path)
2. `FLUX_SLANGC` (explicit executable path)
3. `PATH`

When `slangc` is present, each `.slang` file is compiled with:

```bash
# Vulkan SPIR-V 1.6
slangc rms_norm.slang -target spirv -profile spirv_1_6 -O3 -o rms_norm.spv

# WebGPU WGSL
slangc rms_norm.slang -target wgsl -profile wgsl -O3 -o rms_norm.wgsl
```

When `slangc` is absent, `atlas-kernels` emits a deterministic **source-signature fallback** artifact (tagged with `FLUX_SLANG_FALLBACK_V1` for `.spv` — distinct from SPIR-V magic `0x07230203` — or `// flux:slang-source-signature-fallback v1` for `.wgsl`) alongside the full compile-time `KERNEL_SIGNATURES` table parsed from the `[shader("compute")]` declarations.
