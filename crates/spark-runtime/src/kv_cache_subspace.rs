// SPDX-License-Identifier: AGPL-3.0-only

//! Subspace-protected KV cache sidecar pool allocation & checked sizing (Theorem #17).
//!
//! When `KvCacheConfig.subspace_rank > 0` (`4`, `8`, or `16`), each eligible
//! TurboQuant+ layer maintains:
//! - `subspace_k_pool` / `subspace_v_pool`: `[num_blocks, block_size, nkv, r]` `BF16`
//! - `subspace_u_k` / `subspace_u_v`: `[nkv, head_dim, r]` `BF16` orthonormal bases
//!
//! Default `subspace_rank == 0` performs zero allocations and adds zero bytes.

use anyhow::{Context, Result, bail, ensure};

use crate::gpu::{DevicePtr, GpuBackend};
use crate::kv_cache::{KvCacheConfig, KvCacheDtype};

/// Valid non-zero subspace ranks supported by `subspace_kv_proj.cu` and
/// `paged_decode_attn_subspace_turbo.cu`.
pub const ALLOWED_SUBSPACE_RANKS: [usize; 4] = [0, 4, 8, 16];

/// Returns `true` if `rank` is a valid `--kv-subspace-rank` value (`0, 4, 8, 16`).
#[must_use]
pub const fn is_valid_subspace_rank(rank: usize) -> bool {
    matches!(rank, 0 | 4 | 8 | 16)
}

/// Returns `true` when `dtype` is supported by `paged_decode_attn_subspace_turbo.cu`.
#[must_use]
pub const fn dtype_supports_subspace(dtype: KvCacheDtype) -> bool {
    matches!(
        dtype,
        KvCacheDtype::Turbo2
            | KvCacheDtype::Turbo3
            | KvCacheDtype::Turbo4
            | KvCacheDtype::Bf16KTurbo2V
            | KvCacheDtype::Bf16KTurbo3V
            | KvCacheDtype::Bf16KTurbo4V
            | KvCacheDtype::Fp8KTurbo2V
            | KvCacheDtype::Fp8KTurbo3V
            | KvCacheDtype::Fp8KTurbo4V
    )
}

/// Validate `(rank, dtype)` compatibility for `--kv-subspace-rank`.
///
/// # Errors
/// Returns an error if `rank` is not in `{0, 4, 8, 16}`, or if `rank > 0`
/// with a dtype outside `{Turbo2/3/4, Bf16KTurbo2/3/4V, Fp8KTurbo2/3/4V}`.
pub fn validate_subspace_rank(rank: usize, dtype: KvCacheDtype) -> Result<()> {
    ensure!(
        is_valid_subspace_rank(rank),
        "unsupported --kv-subspace-rank {rank}; expected one of 0, 4, 8, 16"
    );
    if rank > 0 && !dtype_supports_subspace(dtype) {
        bail!(
            "--kv-subspace-rank {rank} is only supported with turbo2/turbo3/turbo4, \
             bf16k_turbo{{2,3,4}}v, or fp8k_turbo{{2,3,4}}v (got {dtype})"
        );
    }
    Ok(())
}

/// Validate the full [`KvCacheConfig`] subspace settings, including per-layer dtypes.
///
/// Boundary high-precision layers kept in `Bf16` (via `--kv-high-precision-layers`)
/// are admitted with no sidecar allocation for those layers; all other layers
/// must support subspace projection when `config.subspace_rank > 0`.
///
/// # Errors
/// Returns an error on unsupported rank, incompatible dtype, or unsupported head_dim.
pub fn validate_subspace_config(config: &KvCacheConfig) -> Result<()> {
    validate_subspace_rank(config.subspace_rank, config.dtype)?;
    if config.subspace_rank == 0 {
        return Ok(());
    }
    for layer_idx in 0..config.num_layers {
        let dt = config.dtype_for_layer(layer_idx);
        let (_, hd) = config.dims_for_layer(layer_idx);
        if dt != KvCacheDtype::Bf16 && !dtype_supports_subspace(dt) {
            bail!(
                "layer {layer_idx} dtype {dt} is incompatible with subspace_rank={}",
                config.subspace_rank
            );
        }
        if dtype_supports_subspace(dt) {
            ensure!(
                matches!(hd, 128 | 256),
                "subspace KV cache requires head_dim in {{128, 256}}, got {hd} on layer {layer_idx}"
            );
        }
    }
    Ok(())
}

/// Checked byte size for ONE side (K or V) of one block's subspace coordinates:
/// `block_size * num_kv_heads * subspace_rank * sizeof(bf16)`.
///
/// # Errors
/// Returns an error on arithmetic overflow.
pub fn subspace_side_block_bytes(
    block_size: usize,
    num_kv_heads: usize,
    subspace_rank: usize,
) -> Result<usize> {
    if subspace_rank == 0 {
        return Ok(0);
    }
    block_size
        .checked_mul(num_kv_heads)
        .and_then(|v| v.checked_mul(subspace_rank))
        .and_then(|v| v.checked_mul(2))
        .context("subspace KV side block byte size overflow")
}

/// Checked byte size for K+V combined per block for one layer:
/// `2 * block_size * num_kv_heads * subspace_rank * 2`.
///
/// # Errors
/// Returns an error on arithmetic overflow.
pub fn subspace_kv_block_bytes(
    block_size: usize,
    num_kv_heads: usize,
    subspace_rank: usize,
) -> Result<usize> {
    let side = subspace_side_block_bytes(block_size, num_kv_heads, subspace_rank)?;
    side.checked_mul(2)
        .context("subspace KV combined block byte size overflow")
}

/// Checked byte size for ONE side (K or V) of one layer's orthonormal basis `U_r`:
/// `num_kv_heads * head_dim * subspace_rank * sizeof(bf16)`.
///
/// # Errors
/// Returns an error on arithmetic overflow.
pub fn subspace_basis_bytes(
    num_kv_heads: usize,
    head_dim: usize,
    subspace_rank: usize,
) -> Result<usize> {
    if subspace_rank == 0 {
        return Ok(0);
    }
    num_kv_heads
        .checked_mul(head_dim)
        .and_then(|v| v.checked_mul(subspace_rank))
        .and_then(|v| v.checked_mul(2))
        .context("subspace KV basis byte size overflow")
}

/// Checked sum of K+V subspace block bytes across all eligible layers for one block slot.
///
/// # Errors
/// Returns an error on arithmetic overflow.
pub fn subspace_block_bytes_all_layers(config: &KvCacheConfig) -> Result<usize> {
    if config.subspace_rank == 0 {
        return Ok(0);
    }
    let mut total = 0usize;
    for layer_idx in 0..config.num_layers {
        if dtype_supports_subspace(config.dtype_for_layer(layer_idx)) {
            let (nkv, _) = config.dims_for_layer(layer_idx);
            let layer_bytes =
                subspace_kv_block_bytes(config.block_size, nkv, config.subspace_rank)?;
            total = total
                .checked_add(layer_bytes)
                .context("subspace KV all-layers block byte sum overflow")?;
        }
    }
    Ok(total)
}

/// Per-layer device pools & orthonormal bases for Theorem #17 subspace KV protection.
#[derive(Clone, Copy, Debug)]
pub struct SubspaceLayerPool {
    pub k_sub_pool: DevicePtr,
    pub v_sub_pool: DevicePtr,
    pub u_k: DevicePtr,
    pub u_v: DevicePtr,
    pub sub_block_stride_bytes: usize,
    pub basis_bytes: usize,
    pub subspace_rank: usize,
}

impl SubspaceLayerPool {
    /// Allocate transactional sidecar buffers for one layer and initialize
    /// `u_k`, `u_v` to canonical orthonormal columns (`e_0 .. e_{r-1}`).
    ///
    /// # Errors
    /// Releases all partial allocations on error and propagates the failure.
    pub fn allocate(
        gpu: &dyn GpuBackend,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        subspace_rank: usize,
    ) -> Result<Self> {
        ensure!(
            is_valid_subspace_rank(subspace_rank) && subspace_rank > 0,
            "SubspaceLayerPool::allocate requires non-zero valid rank, got {subspace_rank}"
        );
        ensure!(
            subspace_rank <= head_dim,
            "subspace_rank ({subspace_rank}) exceeds head_dim ({head_dim})"
        );
        let sub_block_stride_bytes =
            subspace_side_block_bytes(block_size, num_kv_heads, subspace_rank)?;
        let pool_bytes = num_blocks
            .checked_mul(sub_block_stride_bytes)
            .context("subspace KV pool byte size overflow")?
            .max(256);
        let basis_bytes = subspace_basis_bytes(num_kv_heads, head_dim, subspace_rank)?.max(256);

        let k_sub_pool = gpu.alloc(pool_bytes)?;
        let v_sub_pool = match gpu.alloc(pool_bytes) {
            Ok(ptr) => ptr,
            Err(err) => {
                let _ = gpu.free(k_sub_pool);
                return Err(err);
            }
        };
        let u_k = match gpu.alloc(basis_bytes) {
            Ok(ptr) => ptr,
            Err(err) => {
                let _ = gpu.free(v_sub_pool);
                let _ = gpu.free(k_sub_pool);
                return Err(err);
            }
        };
        let u_v = match gpu.alloc(basis_bytes) {
            Ok(ptr) => ptr,
            Err(err) => {
                let _ = gpu.free(u_k);
                let _ = gpu.free(v_sub_pool);
                let _ = gpu.free(k_sub_pool);
                return Err(err);
            }
        };

        let init_res = (|| -> Result<()> {
            gpu.memset(k_sub_pool, 0, pool_bytes)?;
            gpu.memset(v_sub_pool, 0, pool_bytes)?;
            let basis_init =
                canonical_orthonormal_bf16_bytes(num_kv_heads, head_dim, subspace_rank)?;
            gpu.copy_h2d(&basis_init, u_k)?;
            gpu.copy_h2d(&basis_init, u_v)?;
            Ok(())
        })();
        if let Err(err) = init_res {
            let _ = gpu.free(u_v);
            let _ = gpu.free(u_k);
            let _ = gpu.free(v_sub_pool);
            let _ = gpu.free(k_sub_pool);
            return Err(err);
        }

        Ok(Self {
            k_sub_pool,
            v_sub_pool,
            u_k,
            u_v,
            sub_block_stride_bytes,
            basis_bytes,
            subspace_rank,
        })
    }

    /// Free all four device buffers owned by this sidecar pool.
    pub fn release(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        let mut first_err = None;
        for ptr in [
            &mut self.k_sub_pool,
            &mut self.v_sub_pool,
            &mut self.u_k,
            &mut self.u_v,
        ] {
            if !ptr.is_null() {
                match gpu.free(*ptr) {
                    Ok(()) => *ptr = DevicePtr::NULL,
                    Err(e) if first_err.is_none() => first_err = Some(e),
                    Err(_) => {}
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// Build `[num_kv_heads, head_dim, subspace_rank]` BF16 bytes initialized to
/// canonical orthonormal columns (`U[h, d, j] = 1.0` iff `d == j`, else `0.0`).
fn canonical_orthonormal_bf16_bytes(
    num_kv_heads: usize,
    head_dim: usize,
    subspace_rank: usize,
) -> Result<Vec<u8>> {
    let bytes = subspace_basis_bytes(num_kv_heads, head_dim, subspace_rank)?;
    let mut out = vec![0u8; bytes];
    const BF16_ONE: [u8; 2] = 0x3F80_u16.to_le_bytes();
    for h in 0..num_kv_heads {
        for j in 0..subspace_rank.min(head_dim) {
            let elem_idx = (h * head_dim + j) * subspace_rank + j;
            let byte_off = elem_idx * 2;
            out[byte_off..byte_off + 2].copy_from_slice(&BF16_ONE);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::mock::MockGpuBackend;

    #[test]
    fn subspace_rank_and_dtype_validation_fail_closed() {
        for r in [0usize, 4, 8, 16] {
            assert!(validate_subspace_rank(r, KvCacheDtype::Turbo3).is_ok());
            assert!(validate_subspace_rank(r, KvCacheDtype::Bf16KTurbo2V).is_ok());
            assert!(validate_subspace_rank(r, KvCacheDtype::Fp8KTurbo4V).is_ok());
        }
        assert!(validate_subspace_rank(0, KvCacheDtype::Bf16).is_ok());
        assert!(validate_subspace_rank(0, KvCacheDtype::Fp8).is_ok());

        // Unsupported ranks fail closed.
        for bad_r in [1usize, 2, 3, 12, 32] {
            assert!(validate_subspace_rank(bad_r, KvCacheDtype::Turbo3).is_err());
        }
        // Incompatible dtypes fail closed when rank > 0.
        for bad_dt in [
            KvCacheDtype::Bf16,
            KvCacheDtype::Fp8,
            KvCacheDtype::Nvfp4,
            KvCacheDtype::Turbo8,
            KvCacheDtype::Turbo4KTurbo8V,
        ] {
            assert!(validate_subspace_rank(8, bad_dt).is_err());
        }
    }

    #[test]
    fn checked_subspace_byte_math_matches_and_guards_overflow() {
        assert_eq!(subspace_side_block_bytes(16, 2, 0).unwrap(), 0);
        assert_eq!(
            subspace_kv_block_bytes(16, 2, 8).unwrap(),
            16 * 2 * 8 * 2 * 2
        );
        assert_eq!(subspace_basis_bytes(2, 128, 8).unwrap(), 2 * 128 * 8 * 2);

        assert!(subspace_side_block_bytes(usize::MAX, 2, 8).is_err());
        assert!(subspace_basis_bytes(usize::MAX, 128, 8).is_err());
    }

    #[test]
    fn subspace_pool_allocates_orthonormal_basis_and_releases_cleanly() {
        let gpu = MockGpuBackend::new();
        let mut pool = SubspaceLayerPool::allocate(&gpu, 4, 16, 2, 128, 8).unwrap();
        assert!(!pool.k_sub_pool.is_null());
        assert!(!pool.v_sub_pool.is_null());
        assert!(!pool.u_k.is_null());
        assert!(!pool.u_v.is_null());

        let mut host_uk = vec![0u8; pool.basis_bytes];
        gpu.copy_d2h(pool.u_k, &mut host_uk).unwrap();
        // Verify U^T U = I for head 0 and head 1.
        for h in 0..2usize {
            for i in 0..8usize {
                for j in 0..8usize {
                    let mut dot = 0.0_f32;
                    for d in 0..128usize {
                        let off_i = ((h * 128 + d) * 8 + i) * 2;
                        let off_j = ((h * 128 + d) * 8 + j) * 2;
                        let ui = f32::from_bits(
                            u32::from(u16::from_le_bytes([host_uk[off_i], host_uk[off_i + 1]]))
                                << 16,
                        );
                        let uj = f32::from_bits(
                            u32::from(u16::from_le_bytes([host_uk[off_j], host_uk[off_j + 1]]))
                                << 16,
                        );
                        dot += ui * uj;
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((dot - want).abs() < 1e-5, "head={h} ({i},{j}) dot={dot}");
                }
            }
        }
        pool.release(&gpu).unwrap();
        assert!(pool.k_sub_pool.is_null());
        assert!(pool.u_v.is_null());
    }
}
