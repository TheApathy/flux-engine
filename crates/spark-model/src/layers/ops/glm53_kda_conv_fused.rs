// SPDX-License-Identifier: AGPL-3.0-only
//! `ATLAS_GLM53_KDA_CONV_FUSED=1`: KDA conv stage fed by the EXL3 combined
//! projection.
//!
//! This lives beside `glm53_kda_conv.rs` rather than inside it because that
//! file's source TEXT is pinned by
//! `glm53_kda_conv_tests::exact_abi_address_and_barrier_contract_rejects_compile_plausible_mutants`,
//! which slices it at `pub fn launch_stage` / `pub fn launch_commit` and counts
//! `.arg_` calls in each half. Any extra launcher added to that file -- before,
//! between or after those two -- lands inside one of the slices and breaks the
//! contract. The duplicated finalize launch below is the price of leaving the
//! pinned ABI alone, and it is deliberate: the two launchers must be compared
//! by reading them, not by sharing a helper that could be edited once.

use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::GgmlIqBuffer;
use super::glm53_kda_conv::{
    CHANNELS, Glm53KdaConvBuffers, Glm53KdaConvKernel, Glm53KdaConvPlan, STREAMS, THREADS,
    validate_buffers,
};

/// Tokens processed per block along `blockIdx.y` in the tiled fused conv kernel.
const CONV_TILE_T: u32 = 128;
/// Minimum total rows (`batch * queries`) before dispatching the token-tiled kernel.
const TILED_CONV_MIN_ROWS: u64 = 256;

#[derive(Clone, Copy)]
struct CachedFusedConvKernels {
    backend_ptr: usize,
    finalize_handle: u64,
    fused: KernelHandle,
    fused_tiled: KernelHandle,
}

fn cached_fused_conv_kernels(
    gpu: &dyn GpuBackend,
    finalize: KernelHandle,
) -> Result<(KernelHandle, KernelHandle)> {
    static CACHE: OnceLock<CachedFusedConvKernels> = OnceLock::new();
    let backend_ptr = std::ptr::from_ref(gpu).cast::<()>().addr();
    if let Some(entry) = CACHE.get()
        && entry.backend_ptr == backend_ptr
        && entry.finalize_handle == finalize.0
    {
        return Ok((entry.fused, entry.fused_tiled));
    }
    let fused = gpu.kernel(
        "glm53_kda_conv_fused",
        "atlas_glm53_kda_conv_f32_stage_fused",
    )?;
    let fused_tiled = gpu.kernel(
        "glm53_kda_conv_fused",
        "atlas_glm53_kda_conv_f32_stage_fused_tiled",
    )?;
    let _ = CACHE.set(CachedFusedConvKernels {
        backend_ptr,
        finalize_handle: finalize.0,
        fused,
        fused_tiled,
    });
    Ok((fused, fused_tiled))
}

impl Glm53KdaConvKernel {
    /// Run the conv stage directly off the combined `[tokens][3][8192]` EXL3
    /// projection, so `atlas_glm53_kda_split_qkv` need not materialise three
    /// dense planes first. The conv arithmetic is unchanged, so the q/k/v
    /// outputs are bit-identical to `launch_stage` on split inputs.
    pub fn launch_stage_combined(
        &self,
        gpu: &dyn GpuBackend,
        plan: Glm53KdaConvPlan,
        combined_bf16: GgmlIqBuffer,
        buffers: Glm53KdaConvBuffers,
        stream: u64,
    ) -> Result<()> {
        plan.validate()?;
        validate_buffers(plan, buffers)?;
        let expected_combined = plan
            .stream_bytes
            .checked_mul(STREAMS as usize)
            .context("GLM KDA fused conv combined byte extent overflow")?;
        if combined_bf16.bytes != expected_combined
            || combined_bf16.ptr == DevicePtr::NULL
            || !combined_bf16.ptr.0.is_multiple_of(2)
        {
            bail!("GLM KDA fused conv combined buffer has invalid pointer, alignment, or extent");
        }
        let combined_start = combined_bf16.ptr.0;
        let combined_end = combined_start
            .checked_add(u64::try_from(expected_combined)?)
            .context("GLM KDA fused conv combined address overflow")?;
        for (name, buffer, expected) in [
            ("q weight", buffers.q_weight_f32, plan.weight_bytes),
            ("k weight", buffers.k_weight_f32, plan.weight_bytes),
            ("v weight", buffers.v_weight_f32, plan.weight_bytes),
            (
                "persistent state",
                buffers.persistent_state_f32,
                plan.state_bytes,
            ),
            ("staged state", buffers.staged_state_f32, plan.state_bytes),
            ("q output", buffers.q_output_bf16, plan.stream_bytes),
            ("k output", buffers.k_output_bf16, plan.stream_bytes),
            ("v output", buffers.v_output_bf16, plan.stream_bytes),
            ("published ends", buffers.published_ends_u32, plan.end_bytes),
            (
                "published nonces",
                buffers.published_nonces_u64,
                plan.nonce_bytes,
            ),
            (
                "logical lengths",
                buffers.logical_lengths_u32,
                plan.length_bytes,
            ),
        ] {
            let start = buffer.ptr.0;
            let end = start
                .checked_add(u64::try_from(expected)?)
                .with_context(|| format!("GLM KDA fused conv {name} address overflow"))?;
            if combined_start < end && start < combined_end {
                bail!("GLM KDA fused conv combined buffer overlaps {name}");
            }
        }
        let (fused, fused_tiled) = cached_fused_conv_kernels(gpu, self.finalize)?;
        let rows = u64::from(plan.batch) * u64::from(plan.queries);
        let (stage_kernel, grid_y) = if rows >= TILED_CONV_MIN_ROWS {
            let tiles_per_batch = plan.queries.div_ceil(CONV_TILE_T);
            let grid_y = plan
                .batch
                .checked_mul(tiles_per_batch)
                .context("GLM KDA tiled fused conv grid overflow")?;
            (fused_tiled, grid_y)
        } else {
            (fused, plan.batch)
        };
        gpu.memset_async(
            buffers.published_nonces_u64.ptr,
            0,
            plan.nonce_bytes,
            stream,
        )?;
        gpu.memset_async(buffers.published_ends_u32.ptr, 0, plan.end_bytes, stream)?;
        KernelLaunch::new(gpu, stage_kernel)
            .grid([CHANNELS.div_ceil(THREADS), grid_y, STREAMS])
            .block([THREADS, 1, 1])
            .arg_ptr(combined_bf16.ptr)
            .arg_ptr(buffers.q_weight_f32.ptr)
            .arg_ptr(buffers.k_weight_f32.ptr)
            .arg_ptr(buffers.v_weight_f32.ptr)
            .arg_ptr(buffers.persistent_state_f32.ptr)
            .arg_ptr(buffers.staged_state_f32.ptr)
            .arg_ptr(buffers.q_output_bf16.ptr)
            .arg_ptr(buffers.k_output_bf16.ptr)
            .arg_ptr(buffers.v_output_bf16.ptr)
            .arg_u32(plan.batch)
            .arg_u32(plan.queries)
            .launch(stream)?;
        // Same publish half as launch_stage; see the module note above.
        KernelLaunch::new(gpu, self.finalize)
            .grid([1, 1, 1])
            .block([THREADS, 1, 1])
            .arg_ptr(buffers.published_ends_u32.ptr)
            .arg_ptr(buffers.published_nonces_u64.ptr)
            .arg_ptr(buffers.logical_lengths_u32.ptr)
            .arg_u32(plan.batch)
            .arg_u32(plan.queries)
            .arg_u32(plan.capacity)
            .arg_u32(plan.start_position)
            .arg_u32(plan.end_position)
            .arg_u64(plan.transaction_nonce)
            .launch(stream)
    }
}
