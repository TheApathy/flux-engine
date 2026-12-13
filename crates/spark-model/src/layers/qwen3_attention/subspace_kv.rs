// SPDX-License-Identifier: AGPL-3.0-only

//! Randomized-SVD KV Subspace Protection runtime driver (`Theorem #17`).
//!
//! When `kv_cache.subspace_rank() > 0` (`r in {4, 8, 16}`):
//! 1. During `write_kv_cache`, optionally runs an Oja subspace refinement pass on
//!    `(U_k, U_v)` during non-graph prefill (`num_tokens >= 4 && !graph_capture`)
//!    and projects `K, V` onto `(U_k, U_v)`, writing `[num_blocks, block_size,
//!    num_kv_heads, r]` BF16 coordinates into the sidecar subspace pools and
//!    overwriting `k, v` in-place with the residual `k_perp = k - U_k c_k`,
//!    `v_perp = v - U_v c_v` before downstream WHT + residual quantization.
//! 2. During `run_paged_decode`, dispatches `paged_decode_attn_subspace_turbo_{128,256}`
//!    which reconstructs `k_hat = U_k c_k + Q(k_perp)` and `v_hat = U_v c_v + Q(v_perp)`
//!    inline inside the warp softmax loop.

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::kv_cache::{KvCacheDtype, PagedKvCache};

use super::helpers::{kv_dtype_is_turbo, tq_plus_weight_rotation_enabled};
use super::types::Qwen3AttentionLayer;

/// Pure fail-closed compatibility check ensuring Theorem #17 subspace KV
/// protection (`subspace_rank > 0`) is never combined with pre-rotated weights
/// (`TQ_PLUS_WEIGHT_ROTATION=1`), `InnerQ` (`TURBO_INNERQ`), or `InnerQ-GL`
/// (`TURBO_INNERQ_GL`).
pub(crate) fn validate_subspace_rotation_compat(
    subspace_rank: usize,
    weight_pre_rotated: bool,
    innerq_active: bool,
    innerq_gl_active: bool,
) -> Result<()> {
    if subspace_rank == 0 {
        return Ok(());
    }
    ensure!(
        !weight_pre_rotated,
        "--kv-subspace-rank {subspace_rank} is incompatible with TQ_PLUS_WEIGHT_ROTATION=1 \
         (TQ_PLUS_WEIGHT_ROTATION=1 bypasses online WHT expected by paged_decode_attn_subspace_turbo)"
    );
    ensure!(
        !innerq_active,
        "--kv-subspace-rank {subspace_rank} is incompatible with TURBO_INNERQ \
         (subspace projection fits unscaled K before InnerQ scaling)"
    );
    ensure!(
        !innerq_gl_active,
        "--kv-subspace-rank {subspace_rank} is incompatible with TURBO_INNERQ_GL \
         (subspace projection fits unscaled K before GL whitening)"
    );
    Ok(())
}

/// Fail-closed check against active runtime rotation/InnerQ state and env vars.
pub(crate) fn ensure_subspace_rotation_compat(subspace_rank: usize) -> Result<()> {
    if subspace_rank == 0 {
        return Ok(());
    }
    let weight_pre_rotated = tq_plus_weight_rotation_enabled()
        || std::env::var("TQ_PLUS_WEIGHT_ROTATION")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    #[cfg(feature = "cuda")]
    let innerq_active = super::INNERQ.get().is_some()
        || std::env::var("TURBO_INNERQ")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .is_some_and(|n| n > 0);
    #[cfg(not(feature = "cuda"))]
    let innerq_active = std::env::var("TURBO_INNERQ")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .is_some_and(|n| n > 0);
    #[cfg(feature = "cuda")]
    let innerq_gl_active = super::INNERQ_GL.get().is_some()
        || std::env::var("TURBO_INNERQ_GL").ok().is_some_and(|v| {
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
        });
    #[cfg(not(feature = "cuda"))]
    let innerq_gl_active = std::env::var("TURBO_INNERQ_GL").ok().is_some_and(|v| {
        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
    });
    validate_subspace_rotation_compat(
        subspace_rank,
        weight_pre_rotated,
        innerq_active,
        innerq_gl_active,
    )
}

/// Fail closed when Theorem #17 KV subspace projection (`subspace_rank > 0`)
/// enters an attention route that reads quantized residuals without reading the
/// sidecar subspace pools `(k_sub_pool, v_sub_pool, u_k, u_v)`.
pub(crate) fn ensure_subspace_unsupported_route_rejected(
    subspace_active: bool,
    route_name: &str,
) -> Result<()> {
    ensure!(
        !subspace_active,
        "Theorem #17 KV subspace projection is unsupported on {route_name}"
    );
    Ok(())
}

const SUBSPACE_PROJ_MOD: &str = "subspace_kv_proj";
const SUBSPACE_ATTN_MOD: &str = "paged_decode_attn_subspace_turbo";
const OJA_ETA: f32 = 0.02;

#[derive(Clone, Copy, Debug)]
pub(super) struct SubspaceKvKernels {
    pub(super) project_bf16: KernelHandle,
    pub(super) oja_update_bf16: KernelHandle,
    pub(super) attn_128: KernelHandle,
    pub(super) attn_256: KernelHandle,
}

impl SubspaceKvKernels {
    pub(super) fn try_resolve(gpu: &dyn GpuBackend) -> Option<Self> {
        let project_bf16 =
            super::super::try_kernel(gpu, SUBSPACE_PROJ_MOD, "subspace_kv_project_bf16");
        let oja_update_bf16 =
            super::super::try_kernel(gpu, SUBSPACE_PROJ_MOD, "subspace_kv_oja_update_bf16");
        let attn_128 = super::super::try_kernel(
            gpu,
            SUBSPACE_ATTN_MOD,
            "paged_decode_attn_subspace_turbo_128",
        );
        let attn_256 = super::super::try_kernel(
            gpu,
            SUBSPACE_ATTN_MOD,
            "paged_decode_attn_subspace_turbo_256",
        );
        if project_bf16.0 == 0 && oja_update_bf16.0 == 0 && attn_128.0 == 0 && attn_256.0 == 0 {
            return None;
        }
        Some(Self {
            project_bf16,
            oja_update_bf16,
            attn_128,
            attn_256,
        })
    }
}

/// Maps `KvCacheDtype` to the `kv_mode` discriminator expected by
/// `paged_decode_attn_subspace_turbo_{128,256}`.
#[must_use]
pub(crate) const fn kv_mode_for_dtype(dtype: KvCacheDtype) -> Option<u32> {
    match dtype {
        KvCacheDtype::Turbo2 => Some(2),
        KvCacheDtype::Turbo3 => Some(3),
        KvCacheDtype::Turbo4 => Some(4),
        KvCacheDtype::Bf16KTurbo2V => Some(12),
        KvCacheDtype::Bf16KTurbo3V => Some(13),
        KvCacheDtype::Bf16KTurbo4V => Some(14),
        KvCacheDtype::Fp8KTurbo2V => Some(22),
        KvCacheDtype::Fp8KTurbo3V => Some(23),
        KvCacheDtype::Fp8KTurbo4V => Some(24),
        _ => None,
    }
}

fn data_section_bytes_for_side(kv_cache: &PagedKvCache, side_dtype: KvCacheDtype) -> u64 {
    match side_dtype {
        KvCacheDtype::Turbo2 => kv_cache.turbo2_data_bytes() as u64,
        KvCacheDtype::Turbo3 => kv_cache.turbo3_data_bytes() as u64,
        KvCacheDtype::Turbo4 => kv_cache.nvfp4_data_bytes() as u64,
        _ => 0,
    }
}

/// Projects `K, V` onto the per-layer `(U_k, U_v)` subspace and overwrites `k, v`
/// in-place with `(k_perp, v_perp)` before downstream WHT and residual quantization.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_kv_subspace(
    layer: &Qwen3AttentionLayer,
    gpu: &dyn GpuBackend,
    k: DevicePtr,
    v: DevicePtr,
    sub_k_pool: DevicePtr,
    sub_v_pool: DevicePtr,
    sub_u_k: DevicePtr,
    sub_u_v: DevicePtr,
    slot: DevicePtr,
    num_tokens: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    key_stride: u32,
    value_stride: u32,
    subspace_rank: usize,
    graph_capture: bool,
    stream: u64,
) -> Result<()> {
    if num_tokens == 0 || num_kv_heads == 0 {
        return Ok(());
    }
    ensure_subspace_rotation_compat(subspace_rank)?;
    let kernels = layer
        .subspace_kv_kernels
        .filter(|k_set| k_set.project_bf16.0 != 0)
        .context("KV subspace protection active but subspace_kv_project_bf16 kernel missing")?;
    ensure!(
        kv_mode_for_dtype(layer.kv_dtype).is_some(),
        "KV subspace protection unsupported for kv_dtype={:?} on layer {}",
        layer.kv_dtype,
        layer.attn_layer_idx
    );
    let rank_u32 = u32::try_from(subspace_rank).context("subspace_rank overflow")?;

    if !graph_capture && num_tokens >= 4 && kernels.oja_update_bf16.0 != 0 && head_dim <= 256 {
        KernelLaunch::new(gpu, kernels.oja_update_bf16)
            .grid([num_kv_heads, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(k)
            .arg_ptr(sub_u_k)
            .arg_u32(num_tokens)
            .arg_u32(num_kv_heads)
            .arg_u32(head_dim)
            .arg_u32(rank_u32)
            .arg_u32(key_stride)
            .arg_f32(OJA_ETA)
            .launch(stream)?;

        KernelLaunch::new(gpu, kernels.oja_update_bf16)
            .grid([num_kv_heads, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(v)
            .arg_ptr(sub_u_v)
            .arg_u32(num_tokens)
            .arg_u32(num_kv_heads)
            .arg_u32(head_dim)
            .arg_u32(rank_u32)
            .arg_u32(value_stride)
            .arg_f32(OJA_ETA)
            .launch(stream)?;
    }

    KernelLaunch::new(gpu, kernels.project_bf16)
        .grid([num_tokens, num_kv_heads, 1])
        .block([128, 1, 1])
        .arg_ptr(k)
        .arg_ptr(v)
        .arg_ptr(sub_u_k)
        .arg_ptr(sub_u_v)
        .arg_ptr(sub_k_pool)
        .arg_ptr(sub_v_pool)
        .arg_ptr(k)
        .arg_ptr(v)
        .arg_ptr(slot)
        .arg_u32(num_tokens)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(rank_u32)
        .arg_u32(block_size)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .launch(stream)
}

/// Dispatches `paged_decode_attn_subspace_turbo_{128,256}` when `kv_cache.subspace_rank() > 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_subspace_paged_decode(
    layer: &Qwen3AttentionLayer,
    gpu: &dyn GpuBackend,
    q: DevicePtr,
    kv_cache: &PagedKvCache,
    sub_k_pool: DevicePtr,
    sub_v_pool: DevicePtr,
    sub_u_k: DevicePtr,
    sub_u_v: DevicePtr,
    output: DevicePtr,
    block_table: DevicePtr,
    seq_lens: DevicePtr,
    max_blocks_per_seq: u32,
    num_seqs: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    inv_sqrt_d: f32,
    q_stride: u32,
    kv_indirection: DevicePtr,
    stream: u64,
) -> Result<()> {
    ensure!(
        kv_indirection.is_null(),
        "KV subspace protection does not support tree indirection (layer {})",
        layer.attn_layer_idx
    );
    ensure_subspace_rotation_compat(kv_cache.subspace_rank())?;
    let kernels = layer
        .subspace_kv_kernels
        .context("KV subspace protection active but subspace attention kernels missing")?;
    let attn_k = match head_dim {
        128 => kernels.attn_128,
        256 => kernels.attn_256,
        _ => anyhow::bail!(
            "KV subspace attention only supports head_dim in {{128, 256}}, got {head_dim}"
        ),
    };
    ensure!(
        attn_k.0 != 0,
        "missing paged_decode_attn_subspace_turbo_{head_dim} CUDA kernel"
    );

    let kv_mode = kv_mode_for_dtype(layer.kv_dtype).with_context(|| {
        format!(
            "KV subspace attention unsupported for kv_dtype={:?}",
            layer.kv_dtype
        )
    })?;
    let (k_side, v_side) = layer.kv_dtype.kv_pair();
    let k_block_stride_bytes = kv_cache.k_block_stride_bytes_for_layer(layer.attn_layer_idx) as u64;
    let v_block_stride_bytes = kv_cache.v_block_stride_bytes_for_layer(layer.attn_layer_idx) as u64;
    let k_data_section_bytes = data_section_bytes_for_side(kv_cache, k_side);
    let v_data_section_bytes = data_section_bytes_for_side(kv_cache, v_side);
    let (k_scale, _) = layer.effective_fp8_scales();
    let sliding_window = layer.sliding_window.unwrap_or(0);
    let rank_u32 = u32::try_from(kv_cache.subspace_rank()).context("subspace_rank overflow")?;
    let _ = kv_dtype_is_turbo(k_side);
    // Decode callers skip `apply_turbo_q_wht_and_innerq` when subspace pools are
    // active, so Q arrives in the original domain and `paged_decode_attn_subspace_turbo`
    // outputs directly in the original domain (avoiding any WHT/iWHT round-trip).
    let q_is_wht = 0u32;

    KernelLaunch::new(gpu, attn_k)
        .grid([num_q_heads, num_seqs, 1])
        .block([256, 1, 1])
        .arg_ptr(q)
        .arg_ptr(kv_cache.k_pool_ptr(layer.attn_layer_idx))
        .arg_ptr(kv_cache.v_pool_ptr(layer.attn_layer_idx))
        .arg_ptr(sub_k_pool)
        .arg_ptr(sub_v_pool)
        .arg_ptr(sub_u_k)
        .arg_ptr(sub_u_v)
        .arg_ptr(output)
        .arg_ptr(block_table)
        .arg_ptr(seq_lens)
        .arg_u32(max_blocks_per_seq)
        .arg_u32(num_q_heads)
        .arg_u32(num_kv_heads)
        .arg_u32(rank_u32)
        .arg_u32(block_size)
        .arg_f32(inv_sqrt_d)
        .arg_f32(k_scale)
        .arg_u32(q_stride)
        .arg_u64(k_block_stride_bytes)
        .arg_u64(k_data_section_bytes)
        .arg_u64(v_block_stride_bytes)
        .arg_u64(v_data_section_bytes)
        .arg_u32(kv_mode)
        .arg_u32(sliding_window)
        .arg_u32(q_is_wht)
        .launch(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_mode_mapping_covers_supported_turbo_and_asymmetric_modes() {
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Turbo2), Some(2));
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Turbo3), Some(3));
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Turbo4), Some(4));
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Bf16KTurbo2V), Some(12));
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Bf16KTurbo3V), Some(13));
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Bf16KTurbo4V), Some(14));
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Fp8KTurbo2V), Some(22));
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Fp8KTurbo3V), Some(23));
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Fp8KTurbo4V), Some(24));
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Bf16), None);
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Fp8), None);
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Nvfp4), None);
        assert_eq!(kv_mode_for_dtype(KvCacheDtype::Turbo8), None);
    }

    #[test]
    fn subspace_rotation_compat_fails_closed() {
        assert!(validate_subspace_rotation_compat(0, true, true, true).is_ok());
        assert!(validate_subspace_rotation_compat(8, false, false, false).is_ok());
        assert!(validate_subspace_rotation_compat(8, true, false, false).is_err());
        assert!(validate_subspace_rotation_compat(8, false, true, false).is_err());
        assert!(validate_subspace_rotation_compat(8, false, false, true).is_err());
    }

    #[test]
    fn subspace_unsupported_route_rejected_fails_closed() {
        assert!(ensure_subspace_unsupported_route_rejected(false, "SparseQsa").is_ok());
        let err = ensure_subspace_unsupported_route_rejected(true, "chunked continuation prefill")
            .expect_err("subspace continuation prefill must fail closed");
        assert!(err.to_string().contains("chunked continuation prefill"));

        let paged = include_str!("prefill/paged.rs");
        let cache_skip = include_str!("prefill/cache_skip.rs");
        let attn_fwd = include_str!("decode/attention_forward.rs");
        assert!(paged.contains("ensure_subspace_unsupported_route_rejected"));
        assert!(cache_skip.contains("ensure_subspace_unsupported_route_rejected"));
        assert!(attn_fwd.contains("ensure_subspace_unsupported_route_rejected"));
    }
}
