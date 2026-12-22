// SPDX-License-Identifier: AGPL-3.0-only

//! Auto-extracted from `weight_map.rs` during refactor wave 4a.

#![allow(unused_imports)]

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::*;

/// Cache-blocked 32×32 host transpose of `[rows, columns]` into
/// `[columns, padded_rows]` (zero-padded tail columns when `padded_rows > rows`).
/// Bit-identical to the scalar loop while keeping L1/L2 writes contiguous.
fn transpose_u8_rows_padded_host(
    source_bytes: &[u8],
    rows: usize,
    columns: usize,
    padded_rows: usize,
) -> Result<Vec<u8>> {
    const TILE: usize = 32;
    let destination_len = columns
        .checked_mul(padded_rows)
        .ok_or_else(|| anyhow::anyhow!("quantized transpose destination size overflow"))?;
    let mut destination = vec![0u8; destination_len];
    for r0 in (0..rows).step_by(TILE) {
        let r_end = (r0 + TILE).min(rows);
        for c0 in (0..columns).step_by(TILE) {
            let c_end = (c0 + TILE).min(columns);
            for row in r0..r_end {
                let src_row = &source_bytes[row * columns..];
                for column in c0..c_end {
                    destination[column * padded_rows + row] = src_row[column];
                }
            }
        }
    }
    Ok(destination)
}

fn transpose_u8_rows_padded(
    gpu: &dyn GpuBackend,
    source: DevicePtr,
    rows: usize,
    columns: usize,
    padded_rows: usize,
) -> Result<Vec<u8>> {
    let source_len = rows
        .checked_mul(columns)
        .ok_or_else(|| anyhow::anyhow!("quantized transpose source size overflow"))?;
    let mut source_bytes = vec![0u8; source_len];
    gpu.copy_d2h(source, &mut source_bytes)?;
    transpose_u8_rows_padded_host(&source_bytes, rows, columns, padded_rows)
}

fn launch_gpu_transpose_u8(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    src: DevicePtr,
    dst: DevicePtr,
    rows: u32,
    cols: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([cols.div_ceil(32), rows.div_ceil(32), 1])
        .block([32, 8, 1])
        .arg_ptr(src)
        .arg_ptr(dst)
        .arg_u32(rows)
        .arg_u32(cols)
        .launch(stream)
}

fn launch_gpu_transpose_u8_padded(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    src: DevicePtr,
    dst: DevicePtr,
    rows: u32,
    cols: u32,
    dst_rows: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([cols.div_ceil(32), dst_rows.div_ceil(32), 1])
        .block([32, 8, 1])
        .arg_ptr(src)
        .arg_ptr(dst)
        .arg_u32(rows)
        .arg_u32(cols)
        .arg_u32(dst_rows)
        .launch(stream)
}

#[allow(clippy::too_many_arguments)]
fn try_gpu_transpose_pair(
    gpu: &dyn GpuBackend,
    weight_src: DevicePtr,
    scale_src: DevicePtr,
    weight_dst: DevicePtr,
    scale_dst: DevicePtr,
    n: usize,
    n_pad: usize,
    half_k: usize,
    num_groups: usize,
) -> Result<bool> {
    if n == 0
        || n_pad < n
        || half_k == 0
        || num_groups == 0
        || (gpu.transform_cache_identity().is_none() && gpu.sm_count().is_none())
    {
        return Ok(false);
    }
    let (Ok(n_u32), Ok(n_pad_u32), Ok(half_k_u32), Ok(groups_u32)) = (
        u32::try_from(n),
        u32::try_from(n_pad),
        u32::try_from(half_k),
        u32::try_from(num_groups),
    ) else {
        return Ok(false);
    };
    let stream = gpu.default_stream();
    if n_pad == n {
        let Ok(transpose_k) = gpu.kernel("transpose_u8", "transpose_u8") else {
            return Ok(false);
        };
        launch_gpu_transpose_u8(
            gpu,
            transpose_k,
            weight_src,
            weight_dst,
            n_u32,
            half_k_u32,
            stream,
        )?;
        launch_gpu_transpose_u8(
            gpu,
            transpose_k,
            scale_src,
            scale_dst,
            n_u32,
            groups_u32,
            stream,
        )?;
    } else {
        let Ok(transpose_padded_k) = gpu.kernel("transpose_u8", "transpose_u8_padded") else {
            return Ok(false);
        };
        launch_gpu_transpose_u8_padded(
            gpu,
            transpose_padded_k,
            weight_src,
            weight_dst,
            n_u32,
            half_k_u32,
            n_pad_u32,
            stream,
        )?;
        launch_gpu_transpose_u8_padded(
            gpu,
            transpose_padded_k,
            scale_src,
            scale_dst,
            n_u32,
            groups_u32,
            n_pad_u32,
            stream,
        )?;
    }
    // Preserve the synchronous completion contract of the legacy D2H+CPU+H2D
    // path so immediate caller frees or D2H reads cannot race the kernel.
    gpu.synchronize(stream)?;
    Ok(true)
}

/// NVFP4 quantized weight: packed E2M1 data + FP8 block scales + FP32 per-tensor scale.
#[derive(Debug, Clone, Copy)]
pub struct QuantizedWeight {
    /// Packed E2M1 weights (2 values per byte).
    pub weight: DevicePtr,
    /// Per-group FP8 block scales.
    pub weight_scale: DevicePtr,
    /// Per-tensor FP32 scale factor (extracted from GPU via D2H copy at load time).
    pub weight_scale_2: f32,
    /// Input activation scale (FP32 on device, for FP8 activation path).
    pub input_scale: DevicePtr,
}

impl QuantizedWeight {
    /// Null weight (all pointers NULL). Used for remote experts under EP.
    pub fn null() -> Self {
        Self {
            weight: DevicePtr::NULL,
            weight_scale: DevicePtr::NULL,
            weight_scale_2: 0.0,
            input_scale: DevicePtr::NULL,
        }
    }

    /// Whether this weight points to NULL (remote expert placeholder).
    pub fn is_null(&self) -> bool {
        self.weight == DevicePtr::NULL
    }

    /// [`Self::transpose_for_gemm`] with the post-transform buffers served
    /// from (or recorded into) the on-disk weight cache.
    ///
    /// The transpose is a D2H, a scalar byte-wise host loop, and an H2D —
    /// the single biggest per-layer cost of a cold start. `slot` must be a
    /// stable, unique name for this tensor across restarts (e.g.
    /// `"L12.self_attn.q_proj.t"`).
    ///
    /// With `ATLAS_WEIGHT_CACHE` unset this is exactly `transpose_for_gemm`.
    /// `weight_scale_2` and `input_scale` are carried over from `self` rather
    /// than cached — the transpose copies them unchanged.
    pub fn transpose_for_gemm_cached(
        &self,
        gpu: &dyn GpuBackend,
        n: usize,
        k: usize,
        slot: &str,
    ) -> Result<QuantizedWeight> {
        use crate::weight_loader::transform_cache;

        let Some(cache) = transform_cache::get() else {
            return self.transpose_for_gemm(gpu, n, k);
        };
        let (w_len, s_len) = transform_cache::transposed_lens(n, k)?;

        if let Some(ptrs) = cache.load_parts(slot, gpu, &[w_len, s_len]) {
            let hit = QuantizedWeight {
                weight: ptrs[0],
                weight_scale: ptrs[1],
                weight_scale_2: self.weight_scale_2,
                input_scale: self.input_scale,
            };
            if !cache.verify_enabled() {
                return Ok(hit);
            }
            let fresh = self.transpose_for_gemm(gpu, n, k)?;
            let ok = cache.verify_pair(
                slot,
                gpu,
                &[(hit.weight, w_len), (hit.weight_scale, s_len)],
                &[(fresh.weight, w_len), (fresh.weight_scale, s_len)],
            );
            if ok {
                gpu.free(fresh.weight)?;
                gpu.free(fresh.weight_scale)?;
                return Ok(hit);
            }
            // Serve the recomputed buffers — never the ones that failed.
            gpu.free(hit.weight)?;
            gpu.free(hit.weight_scale)?;
            return Ok(fresh);
        }

        let fresh = self.transpose_for_gemm(gpu, n, k)?;
        cache.store_parts(
            slot,
            gpu,
            &[(fresh.weight, w_len), (fresh.weight_scale, s_len)],
        );
        Ok(fresh)
    }

    /// Transpose weight layout from `[N, K/2]` to `[K/2, N_pad]` for coalesced GEMM reads,
    /// where `N_pad = ceil(N / 64) * 64` (zero-padded tail columns when `N % 64 != 0`).
    ///
    /// Also transposes scale from `[N, K/GROUP_SIZE]` to `[K/GROUP_SIZE, N_pad]`.
    /// Returns a NEW `QuantizedWeight` with freshly allocated GPU buffers,
    /// leaving the original untouched (needed for decode kernels).
    pub fn transpose_for_gemm(
        &self,
        gpu: &dyn GpuBackend,
        n: usize,
        k: usize,
    ) -> Result<QuantizedWeight> {
        const GROUP_SIZE: usize = 16;
        let half_k = k / 2;
        // Row stride padded to 64 so odd-N weights (248077-vocab lm_head)
        // keep cp.async 16B alignment in w4a16_gemm_t_m32_n64. Tail columns
        // are zero; the kernel's C stores are guarded by the logical N.
        // For N already divisible by 64 (all FFN/attention weights) this is
        // identical to the previous tight layout.
        let n_pad = n
            .div_ceil(64)
            .checked_mul(64)
            .ok_or_else(|| anyhow::anyhow!("quantized transpose padded N overflow"))?;
        let num_groups = k / GROUP_SIZE;

        // Fast path: transpose packed weights and scales directly on GPU using
        // `transpose_u8` (aligned N) or `transpose_u8_padded` (odd-N such as
        // 248,077-vocab lm_head). Eliminates blocking D2H, host transpose, and
        // H2D round-trips (~100-500× faster per matrix).
        let gpu_kernel_ready = if n_pad == n {
            gpu.kernel("transpose_u8", "transpose_u8").is_ok()
        } else {
            gpu.kernel("transpose_u8", "transpose_u8_padded").is_ok()
        };
        if n > 0
            && half_k > 0
            && num_groups > 0
            && (gpu.transform_cache_identity().is_some() || gpu.sm_count().is_some())
            && gpu_kernel_ready
        {
            let weight_bytes = half_k
                .checked_mul(n_pad)
                .ok_or_else(|| anyhow::anyhow!("quantized weight transpose size overflow"))?;
            let scale_bytes = num_groups
                .checked_mul(n_pad)
                .ok_or_else(|| anyhow::anyhow!("quantized scale transpose size overflow"))?;
            let new_weight = gpu.alloc(weight_bytes)?;
            let new_scale = match gpu.alloc(scale_bytes) {
                Ok(ptr) => ptr,
                Err(err) => {
                    let _ = gpu.free(new_weight);
                    return Err(err);
                }
            };
            match try_gpu_transpose_pair(
                gpu,
                self.weight,
                self.weight_scale,
                new_weight,
                new_scale,
                n,
                n_pad,
                half_k,
                num_groups,
            ) {
                Ok(true) => {
                    return Ok(QuantizedWeight {
                        weight: new_weight,
                        weight_scale: new_scale,
                        weight_scale_2: self.weight_scale_2,
                        input_scale: self.input_scale,
                    });
                }
                Ok(false) => {
                    let _ = gpu.free(new_scale);
                    let _ = gpu.free(new_weight);
                }
                Err(err) => {
                    let _ = gpu.free(new_scale);
                    let _ = gpu.free(new_weight);
                    return Err(err);
                }
            }
        }

        // Fallback: odd-N padded weights (e.g. vocab-sized lm_head) or backends
        // without the `transpose_u8` kernel (e.g. CPU mock tests).
        let mut allocs = crate::device_allocations::DeviceAllocations::new(gpu);
        let t_buf = transpose_u8_rows_padded(gpu, self.weight, n, half_k, n_pad)?;
        let new_weight = allocs.alloc(t_buf.len())?;
        gpu.copy_h2d(&t_buf, new_weight)?;

        let st_buf = transpose_u8_rows_padded(gpu, self.weight_scale, n, num_groups, n_pad)?;
        let new_scale = allocs.alloc(st_buf.len())?;
        gpu.copy_h2d(&st_buf, new_scale)?;
        allocs.commit();

        Ok(QuantizedWeight {
            weight: new_weight,
            weight_scale: new_scale,
            weight_scale_2: self.weight_scale_2,
            input_scale: self.input_scale,
        })
    }

    /// [`Self::transpose_for_gemm`] into caller-owned device ranges.
    ///
    /// The destinations must be large enough for `[K/2, N_pad]` packed data
    /// and `[K/16, N_pad]` block scales, respectively. This is used only by
    /// the canonical Qwen4 unified-layout pass, which sub-allocates both
    /// destinations from model-lifetime routed-expert phase slabs.
    pub(crate) fn transpose_for_gemm_into(
        &self,
        gpu: &dyn GpuBackend,
        n: usize,
        k: usize,
        weight_destination: DevicePtr,
        scale_destination: DevicePtr,
    ) -> Result<QuantizedWeight> {
        const GROUP_SIZE: usize = 16;
        ensure!(
            !weight_destination.is_null() && !scale_destination.is_null(),
            "quantized transpose destinations must be non-null"
        );
        let n_pad = n
            .div_ceil(64)
            .checked_mul(64)
            .ok_or_else(|| anyhow::anyhow!("quantized transpose padded N overflow"))?;
        if try_gpu_transpose_pair(
            gpu,
            self.weight,
            self.weight_scale,
            weight_destination,
            scale_destination,
            n,
            n_pad,
            k / 2,
            k / GROUP_SIZE,
        )? {
            return Ok(QuantizedWeight {
                weight: weight_destination,
                weight_scale: scale_destination,
                weight_scale_2: self.weight_scale_2,
                input_scale: self.input_scale,
            });
        }
        let packed = transpose_u8_rows_padded(gpu, self.weight, n, k / 2, n_pad)?;
        gpu.copy_h2d(&packed, weight_destination)?;
        let scales = transpose_u8_rows_padded(gpu, self.weight_scale, n, k / GROUP_SIZE, n_pad)?;
        gpu.copy_h2d(&scales, scale_destination)?;

        Ok(QuantizedWeight {
            weight: weight_destination,
            weight_scale: scale_destination,
            weight_scale_2: self.weight_scale_2,
            input_scale: self.input_scale,
        })
    }

    /// Pre-dequant NVFP4 → FP8 E4M3 for zero-overhead prefill GEMMs.
    ///
    /// Reads B_packed[N, K/2] + B_scale[N, K/GROUP_SIZE] + scale2 and produces
    /// B_fp8[N, K] on GPU.  The resulting DevicePtr can be used with `fp8_gemm_t`
    /// which eliminates the per-inference dequant phase entirely.
    pub fn predequant_to_fp8(
        &self,
        gpu: &dyn GpuBackend,
        predequant_kernel: spark_runtime::gpu::KernelHandle,
        n: usize,
        k: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        let fp8_buf = gpu.alloc(n * k)?;
        crate::layers::ops::predequant_nvfp4_to_fp8(
            gpu,
            predequant_kernel,
            self.weight,
            self.weight_scale,
            self.weight_scale_2,
            fp8_buf,
            n as u32,
            k as u32,
            stream,
        )?;
        gpu.synchronize(stream)?;
        Ok(fp8_buf)
    }
}

/// BF16 dense weight (no quantization).
#[derive(Debug, Clone, Copy)]
pub struct DenseWeight {
    pub weight: DevicePtr,
}

/// FP8 E4M3 dense weight (runtime-quantized from BF16).
///
/// Halves weight bandwidth vs BF16. Per-row f32 scale preserves accuracy.
/// Created at model load time via GPU-side quantization kernel.
#[derive(Debug, Clone, Copy)]
pub struct Fp8DenseWeight {
    /// FP8 E4M3 weight data: [N, K] bytes.
    pub weight: DevicePtr,
    /// Per-row dequant scale: `[N]` f32.
    pub row_scale: DevicePtr,
}

/// FP8 E4M3 block-scaled checkpoint weight loaded directly from safetensors.
///
/// Unlike [`Fp8DenseWeight`] (runtime-quantized from BF16 with `[N]` f32
/// per-row scales), this struct represents an on-disk FP8 weight with 2D
/// 128×128 BF16 block scales (`[ceil(N/128), ceil(K/128)]`). Used by the
/// `w8a16_gemv` / `w8a16_gemm_t` kernels for native FP8 serving without
/// converting to NVFP4.
#[derive(Debug, Clone, Copy)]
pub struct Fp8Weight {
    /// `[N, K]` FP8 E4M3 weight bytes on GPU.
    pub weight: DevicePtr,
    /// `[ceil(N/128), ceil(K/128)]` BF16 128×128 block dequant scales on GPU
    /// (field name retained for compatibility across kernel dispatch sites).
    pub row_scale: DevicePtr,
    /// Output dimension (rows).
    pub n: u32,
    /// Input dimension (columns).
    pub k: u32,
}

/// FP8 E4M3 weight with transposed layout for coalesced prefill GEMM.
///
/// B_t: [K, N] — transposed from checkpoint's B[N, K].
/// block_scale_t: [K/128, N/128] — transposed from [N/128, K/128].
/// Enables ~14x faster prefill via w8a16_gemm_t kernel.
#[derive(Debug, Clone, Copy)]
pub struct Fp8WeightTransposed {
    /// [K, N] FP8 E4M3 transposed weight on GPU.
    pub weight_t: DevicePtr,
    /// [K/128, N/128] BF16 transposed block scales on GPU.
    pub scale_t: DevicePtr,
    pub n: u32,
    pub k: u32,
}

impl Fp8Weight {
    /// Transpose this FP8 weight for coalesced prefill GEMM.
    /// Allocates new GPU buffers for `B_t[K,N]` and `scale_t[K/128, N/128]`.
    pub fn transpose_for_gemm(
        &self,
        gpu: &dyn GpuBackend,
        transpose_k: spark_runtime::gpu::KernelHandle,
        transpose_scale_k: spark_runtime::gpu::KernelHandle,
        stream: u64,
    ) -> anyhow::Result<Fp8WeightTransposed> {
        let n = self.n as usize;
        let k = self.k as usize;

        // Allocate transposed weight: [K, N] bytes
        let weight_t = gpu.alloc(k * n)?;
        crate::layers::ops::transpose_fp8(
            gpu,
            transpose_k,
            self.weight,
            weight_t,
            self.n,
            self.k,
            stream,
        )?;

        // Allocate transposed scale: [K/128, N/128] × 2 bytes (BF16)
        let n_blocks = n.div_ceil(128);
        let k_blocks = k.div_ceil(128);
        let scale_t = gpu.alloc(k_blocks * n_blocks * 2)?;
        crate::layers::ops::transpose_block_scale(
            gpu,
            transpose_scale_k,
            self.row_scale,
            scale_t,
            n_blocks as u32,
            k_blocks as u32,
            stream,
        )?;

        gpu.synchronize(stream)?;

        Ok(Fp8WeightTransposed {
            weight_t,
            scale_t,
            n: self.n,
            k: self.k,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spark_runtime::gpu::{GpuBackend, mock::MockGpuBackend};

    #[test]
    fn transpose_for_gemm_into_uses_only_the_caller_allocation() -> Result<()> {
        let gpu = MockGpuBackend::new();
        let packed_source = gpu.alloc(3 * 8)?;
        let scale_source = gpu.alloc(3)?;
        let packed_bytes: Vec<u8> = (0..24).collect();
        let scale_bytes = [41, 42, 43];
        gpu.copy_h2d(&packed_bytes, packed_source)?;
        gpu.copy_h2d(&scale_bytes, scale_source)?;

        let source = QuantizedWeight {
            weight: packed_source,
            weight_scale: scale_source,
            weight_scale_2: f32::from_bits(0x3f81_2345),
            input_scale: DevicePtr(0xfeed_beef),
        };
        let baseline = source.transpose_for_gemm(&gpu, 3, 16)?;
        let baseline_packed = gpu
            .read_alloc(baseline.weight)
            .expect("baseline packed allocation");
        let baseline_scale = gpu
            .read_alloc(baseline.weight_scale)
            .expect("baseline scale allocation");

        let allocations_before_slab = gpu.alloc_count();
        let slab = gpu.alloc(256 + 512 + 64)?;
        let weight_destination = slab.offset(256);
        let scale_destination = slab.offset(256 + 512);
        let transposed =
            source.transpose_for_gemm_into(&gpu, 3, 16, weight_destination, scale_destination)?;
        assert_eq!(gpu.alloc_count(), allocations_before_slab + 1);
        assert_eq!(transposed.weight, weight_destination);
        assert_eq!(transposed.weight_scale, scale_destination);
        assert_eq!(
            transposed.weight_scale_2.to_bits(),
            source.weight_scale_2.to_bits()
        );
        assert_eq!(transposed.input_scale, source.input_scale);

        let slab_bytes = gpu.read_alloc(slab).expect("slab allocation");
        let packed_transpose = &slab_bytes[256..256 + 512];
        assert_eq!(packed_transpose, baseline_packed);
        assert_eq!(&slab_bytes[256 + 512..], baseline_scale);
        for column in 0..8 {
            assert_eq!(
                &packed_transpose[column * 64..column * 64 + 3],
                &[
                    packed_bytes[column],
                    packed_bytes[8 + column],
                    packed_bytes[16 + column],
                ]
            );
            assert!(
                packed_transpose[column * 64 + 3..(column + 1) * 64]
                    .iter()
                    .all(|byte| *byte == 0)
            );
        }
        assert_eq!(&slab_bytes[256 + 512..256 + 512 + 3], &scale_bytes);
        assert!(slab_bytes[256 + 512 + 3..].iter().all(|byte| *byte == 0));
        Ok(())
    }

    #[test]
    fn tiled_host_transpose_matches_scalar_across_aligned_and_padded_shapes() -> Result<()> {
        for (rows, cols) in [
            (1usize, 1usize),
            (3, 17),
            (32, 32),
            (33, 65),
            (64, 128),
            (97, 73),
        ] {
            let padded_rows = rows.div_ceil(64) * 64;
            let src: Vec<u8> = (0..(rows * cols))
                .map(|idx| ((idx * 37 + 11) % 251) as u8)
                .collect();
            let got = super::transpose_u8_rows_padded_host(&src, rows, cols, padded_rows)?;
            let mut want = vec![0u8; cols * padded_rows];
            for r in 0..rows {
                for c in 0..cols {
                    want[c * padded_rows + r] = src[r * cols + c];
                }
            }
            assert_eq!(got, want, "mismatch for shape ({rows}, {cols})");
        }
        Ok(())
    }
}
