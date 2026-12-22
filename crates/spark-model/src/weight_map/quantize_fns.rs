// SPDX-License-Identifier: AGPL-3.0-only

//! Auto-extracted from `weight_map.rs` during refactor wave 4a.

#![allow(unused_imports)]

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::*;

/// Quantize a BF16 dense weight to FP8 E4M3 on GPU.
///
/// Allocates FP8 weight buffer + per-row scale buffer, runs GPU quantization
/// kernel. Called once at model load time (not on the hot path).
pub fn quantize_to_fp8(
    bf16_weight: &DenseWeight,
    n: usize,
    k: usize,
    gpu: &dyn GpuBackend,
    quantize_kernel: spark_runtime::gpu::KernelHandle,
    stream: u64,
) -> Result<Fp8DenseWeight> {
    use spark_runtime::kernel_args::KernelLaunch;

    let weight_bytes = n
        .checked_mul(k)
        .context("quantize_to_fp8: n * k overflow")?;
    let scale_bytes = n
        .checked_mul(4)
        .context("quantize_to_fp8: n * 4 overflow")?;
    let n_u32 = u32::try_from(n).context("quantize_to_fp8: n exceeds u32::MAX")?;
    let k_u32 = u32::try_from(k).context("quantize_to_fp8: k exceeds u32::MAX")?;

    let mut allocs = crate::device_allocations::DeviceAllocations::new(gpu);
    // Allocate FP8 weight buffer: N * K bytes
    let fp8_buf = allocs.alloc(weight_bytes)?;
    // Allocate per-row scale buffer: N * 4 bytes (f32)
    let scale_buf = allocs.alloc(scale_bytes)?;

    // Launch quantization kernel: Grid=(N), Block=(256)
    KernelLaunch::new(gpu, quantize_kernel)
        .grid([n_u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(bf16_weight.weight)
        .arg_ptr(fp8_buf)
        .arg_ptr(scale_buf)
        .arg_u32(n_u32)
        .arg_u32(k_u32)
        .launch(stream)?;

    // Synchronize to ensure quantization completes before using the buffers
    if let Err(err) = gpu.synchronize(stream) {
        // Never free device storage after a failed synchronization barrier:
        // the quantization kernel may still write to `fp8_buf` or `scale_buf`.
        allocs.commit();
        return Err(err);
    }
    allocs.commit();

    Ok(Fp8DenseWeight {
        weight: fp8_buf,
        row_scale: scale_buf,
    })
}
