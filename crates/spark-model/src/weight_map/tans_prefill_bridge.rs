// SPDX-License-Identifier: AGPL-3.0-only

//! Model-wide reusable GPU scratch slab and streaming dequant→Tensor-Core GEMM bridge for
//! lossless compressed weights (`tANS-BF16`, `tANS-FP8`, `Dyadic-BF16`, and `PascalShell16`).
//!
//! During decode (`m <= 3`), linear projections are memory-bandwidth-bound and stay on fused
//! compressed GEMV kernels (`PrefillDequantRoute::DirectDecodeGemv`). During prefill (`m >= 4`),
//! projections become compute-bound: [`LosslessPrefillScratch`] stages one projection at a time
//! into a single model-wide fixed GPU buffer (`max_n * max_k * elem_bytes`), fires native
//! Tensor Core GEMM immediately on the same CUDA stream, and reuses the same slab across every
//! projection and transformer layer with zero duplicate persistent weight VRAM and full
//! CUDA-graph address stability.

use anyhow::{Context, Result, ensure};
use atlas_quant::tans::TANS_WARP_LANES;
use atlas_quant::tans_bf16::TANS_BF16_TILE_K;
use atlas_quant::tans_fp8::TANS_FP8_TILE_K;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use crate::weight_map::DenseWeight;
use crate::weight_map::tans_lossless::{
    TANS_BF16_DEQUANT_KERNEL, TANS_BF16_KERNEL_MODULE, TANS_FP8_DEQUANT_KERNEL,
    TANS_FP8_KERNEL_MODULE, TansBf16GpuWeight, TansFp8GpuWeight,
};

/// Compiled CUDA module hosting the `Dyadic-BF16` kernels (`kernels/gb10/common/dyadic_bf16_gemv.cu`).
pub const DYADIC_BF16_KERNEL_MODULE: &str = "dyadic_bf16_gemv";
/// Bit-exact `Dyadic-BF16` → row-major BF16 reconstruction kernel (`0` differing bits across all 65,536 BF16 patterns).
pub const DYADIC_BF16_RECONSTRUCT_KERNEL: &str = "dyadic_bf16_reconstruct_exact";

/// Compiled CUDA module hosting the `PascalShell16` kernels (`kernels/gb10/common/pascal_shell16_gemv.cu`).
pub const PASCAL_SHELL16_KERNEL_MODULE: &str = "pascal_shell16_gemv";
/// Bit-exact 40-bit `PascalShell16` → packed E2M1 nibble unpack kernel (`[N, K/2]`).
pub const PASCAL_SHELL16_UNPACK_E2M1_KERNEL: &str = "pascal_shell16_unpack_e2m1";

/// Minimum batch size `M` at which scratch dequantization + Tensor Core GEMM overtakes fused
/// compressed decode GEMV on the Blackwell roofline (`m <= 3` stays on GEMV; `m >= 4` uses scratch + TC GEMM).
pub const LOSSLESS_TC_PREFILL_MIN_M: usize = 4;

const BF16_BYTES: usize = 2;
const FP8_BYTES: usize = 1;
const E2M1_WEIGHTS_PER_BYTE: usize = 2;

const DYADIC_TILE_ROWS: u32 = 4;
const DYADIC_TILE_K: u32 = 2048;
const DYADIC_RECON_WARPS_PER_BLOCK: u32 = 8;
const DYADIC_RECON_BLOCK_THREADS: u32 = 256;
const DYADIC_K_ALIGN: u32 = 32;

const PASCAL_SHELL16_BLOCK_K: u32 = 16;
const PASCAL_SHELL16_UNPACK_BLOCK_THREADS: u32 = 128;

const CUDA_MAX_GRID_X: u32 = 0x7FFF_FFFF;
const CUDA_MAX_GRID_Y: usize = 65_535;

/// Roofline execution route for compressed lossless weight projections at token batch size `m`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrefillDequantRoute {
    /// Memory-bandwidth-bound regime (`m <= 3`): stay on fused compressed decode GEMV.
    DirectDecodeGemv,
    /// Compute-bound regime (`m >= 4`): stage into [`LosslessPrefillScratch`] then launch Tensor Core GEMM.
    ScratchDequantThenTcGemm,
}

/// Select the roofline-optimal execution route for a lossless compressed projection with `m` rows.
///
/// Pure `const` threshold coupled to [`LOSSLESS_TC_PREFILL_MIN_M`]:
/// - `m <= 3` → [`PrefillDequantRoute::DirectDecodeGemv`]
/// - `m >= 4` → [`PrefillDequantRoute::ScratchDequantThenTcGemm`]
#[must_use]
pub const fn select_lossless_route(m: usize) -> PrefillDequantRoute {
    if m < LOSSLESS_TC_PREFILL_MIN_M {
        PrefillDequantRoute::DirectDecodeGemv
    } else {
        PrefillDequantRoute::ScratchDequantThenTcGemm
    }
}

/// Model-wide reusable GPU byte scratch slab and pre-resolved dequant/unpack kernel handles for
/// zero-duplicate-VRAM lossless prefill staging.
///
/// Allocated once per model sized to the largest single linear projection (`max_n * max_k * elem_bytes`)
/// and shared across every layer via `Arc<LosslessPrefillScratch>`. All staging and subsequent GEMM
/// calls on a given slab must be enqueued on the same CUDA stream so hardware stream ordering
/// serializes buffer reuse without extra allocations or host syncs (CUDA-graph-safe).
#[derive(Debug)]
pub struct LosslessPrefillScratch {
    /// Fixed device pointer to the shared byte staging slab.
    pub scratch_ptr: DevicePtr,
    /// Allocated byte capacity of [`Self::scratch_ptr`].
    pub capacity_bytes: usize,
    tans_bf16_dequant_k: KernelHandle,
    tans_fp8_dequant_k: KernelHandle,
    dyadic_bf16_reconstruct_k: KernelHandle,
    pascal_shell16_unpack_e2m1_k: KernelHandle,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LosslessPrefillScratch>();
};

impl LosslessPrefillScratch {
    /// Allocate a model-wide reusable scratch slab of `capacity_bytes` bytes and resolve all
    /// available dequant/unpack kernel handles via `try_kernel`.
    ///
    /// Missing kernel symbols stay at `KernelHandle(0)` so callers that only use a subset of
    /// codecs remain operational; invoking a staging method whose kernel is missing fails closed.
    ///
    /// # Errors
    /// Fails closed if `capacity_bytes == 0`, GPU allocation fails, or the backend returns `NULL`.
    pub fn new(gpu: &dyn GpuBackend, capacity_bytes: usize) -> Result<Self> {
        ensure!(
            capacity_bytes > 0,
            "LosslessPrefillScratch capacity_bytes must be > 0"
        );
        let scratch_ptr = gpu.alloc(capacity_bytes).with_context(|| {
            format!("allocating LosslessPrefillScratch ({capacity_bytes} bytes)")
        })?;
        ensure!(
            !scratch_ptr.is_null(),
            "GPU alloc returned NULL for LosslessPrefillScratch ({capacity_bytes} bytes)"
        );

        let tans_bf16_dequant_k =
            crate::layers::try_kernel(gpu, TANS_BF16_KERNEL_MODULE, TANS_BF16_DEQUANT_KERNEL);
        let tans_fp8_dequant_k =
            crate::layers::try_kernel(gpu, TANS_FP8_KERNEL_MODULE, TANS_FP8_DEQUANT_KERNEL);
        let dyadic_bf16_reconstruct_k = crate::layers::try_kernel(
            gpu,
            DYADIC_BF16_KERNEL_MODULE,
            DYADIC_BF16_RECONSTRUCT_KERNEL,
        );
        let pascal_shell16_unpack_e2m1_k = crate::layers::try_kernel(
            gpu,
            PASCAL_SHELL16_KERNEL_MODULE,
            PASCAL_SHELL16_UNPACK_E2M1_KERNEL,
        );

        Ok(Self {
            scratch_ptr,
            capacity_bytes,
            tans_bf16_dequant_k,
            tans_fp8_dequant_k,
            dyadic_bf16_reconstruct_k,
            pascal_shell16_unpack_e2m1_k,
        })
    }

    /// Allocate a scratch slab sized for the largest `[max_n, max_k]` BF16 projection (`max_n * max_k * 2` bytes).
    ///
    /// # Errors
    /// Fails closed on zero dimensions, byte-count overflow, or GPU allocation failure.
    pub fn for_max_bf16_shape(gpu: &dyn GpuBackend, max_n: usize, max_k: usize) -> Result<Self> {
        let bytes = Self::required_bf16_bytes(max_n, max_k)?;
        Self::new(gpu, bytes)
    }

    /// Allocate a scratch slab sized for the largest `[max_n, max_k]` FP8 E4M3 projection (`max_n * max_k` bytes).
    ///
    /// # Errors
    /// Fails closed on zero dimensions, byte-count overflow, or GPU allocation failure.
    pub fn for_max_fp8_shape(gpu: &dyn GpuBackend, max_n: usize, max_k: usize) -> Result<Self> {
        let bytes = Self::required_fp8_bytes(max_n, max_k)?;
        Self::new(gpu, bytes)
    }

    /// Allocate a scratch slab sized for the largest `[max_n, max_k]` packed E2M1 projection (`max_n * (max_k / 2)` bytes).
    ///
    /// # Errors
    /// Fails closed on zero dimensions, odd `max_k`, byte-count overflow, or GPU allocation failure.
    pub fn for_max_e2m1_shape(gpu: &dyn GpuBackend, max_n: usize, max_k: usize) -> Result<Self> {
        let bytes = Self::required_e2m1_bytes(max_n, max_k)?;
        Self::new(gpu, bytes)
    }

    /// Exact byte footprint required to stage a row-major `[n, k]` BF16 weight matrix.
    ///
    /// # Errors
    /// Fails closed if `n == 0`, `k == 0`, or `n * k * 2` overflows `usize`.
    pub fn required_bf16_bytes(n: usize, k: usize) -> Result<usize> {
        ensure!(
            n > 0 && k > 0,
            "BF16 scratch shape [N={n}, K={k}] must have positive dimensions"
        );
        n.checked_mul(k)
            .and_then(|elems| elems.checked_mul(BF16_BYTES))
            .with_context(|| format!("BF16 scratch byte size overflows usize for [N={n}, K={k}]"))
    }

    /// Exact byte footprint required to stage a row-major `[n, k]` FP8 E4M3 weight matrix.
    ///
    /// # Errors
    /// Fails closed if `n == 0`, `k == 0`, or `n * k` overflows `usize`.
    pub fn required_fp8_bytes(n: usize, k: usize) -> Result<usize> {
        ensure!(
            n > 0 && k > 0,
            "FP8 scratch shape [N={n}, K={k}] must have positive dimensions"
        );
        n.checked_mul(k)
            .and_then(|elems| elems.checked_mul(FP8_BYTES))
            .with_context(|| format!("FP8 scratch byte size overflows usize for [N={n}, K={k}]"))
    }

    /// Exact byte footprint required to stage a row-major `[n, k]` packed E2M1 nibble weight matrix (`[n, k / 2]`).
    ///
    /// # Errors
    /// Fails closed if `n == 0`, `k == 0`, `k` is odd, or `n * (k / 2)` overflows `usize`.
    pub fn required_e2m1_bytes(n: usize, k: usize) -> Result<usize> {
        ensure!(
            n > 0 && k > 0 && k.is_multiple_of(E2M1_WEIGHTS_PER_BYTE),
            "E2M1 scratch shape [N={n}, K={k}] requires N > 0, K > 0, and even K"
        );
        n.checked_mul(k / E2M1_WEIGHTS_PER_BYTE)
            .with_context(|| format!("E2M1 scratch byte size overflows usize for [N={n}, K={k}]"))
    }

    /// Fixed GPU base pointer of this scratch slab.
    #[must_use]
    pub fn scratch_ptr(&self) -> DevicePtr {
        self.scratch_ptr
    }

    /// Allocated byte capacity of this scratch slab.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// True when `tans_bf16_gemv::tans_bf16_dequant_bf16` resolved cleanly.
    #[must_use]
    pub fn has_tans_bf16_dequant(&self) -> bool {
        self.tans_bf16_dequant_k.0 != 0
    }

    /// True when `tans_fp8_gemv::tans_fp8_dequant_fp8` resolved cleanly.
    #[must_use]
    pub fn has_tans_fp8_dequant(&self) -> bool {
        self.tans_fp8_dequant_k.0 != 0
    }

    /// True when `dyadic_bf16_gemv::dyadic_bf16_reconstruct_exact` resolved cleanly.
    #[must_use]
    pub fn has_dyadic_bf16_reconstruct(&self) -> bool {
        self.dyadic_bf16_reconstruct_k.0 != 0
    }

    /// True when `pascal_shell16_gemv::pascal_shell16_unpack_e2m1` resolved cleanly.
    #[must_use]
    pub fn has_pascal_shell16_unpack_e2m1(&self) -> bool {
        self.pascal_shell16_unpack_e2m1_k.0 != 0
    }

    /// True when this slab can stage a `[n, k]` `tANS-BF16` matrix (handle loaded, non-null slab,
    /// valid `tANS-BF16` shape/grid bounds, and sufficient capacity).
    #[must_use]
    pub fn can_stage_tans_bf16(&self, n: usize, k: usize) -> bool {
        if self.tans_bf16_dequant_k.0 == 0 || self.scratch_ptr.is_null() {
            return false;
        }
        if n == 0 || k < TANS_WARP_LANES || !k.is_multiple_of(TANS_WARP_LANES) {
            return false;
        }
        let (Ok(_n_u32), Ok(k_u32)) = (u32::try_from(n), u32::try_from(k)) else {
            return false;
        };
        let num_k_tiles = k_u32.div_ceil(TANS_BF16_TILE_K as u32) as usize;
        if num_k_tiles > CUDA_MAX_GRID_Y {
            return false;
        }
        Self::required_bf16_bytes(n, k).is_ok_and(|bytes| bytes <= self.capacity_bytes)
    }

    /// True when this slab can stage a `[n, k]` `tANS-FP8` matrix.
    #[must_use]
    pub fn can_stage_tans_fp8(&self, n: usize, k: usize) -> bool {
        if self.tans_fp8_dequant_k.0 == 0 || self.scratch_ptr.is_null() {
            return false;
        }
        if n == 0 || k == 0 {
            return false;
        }
        let (Ok(_n_u32), Ok(k_u32)) = (u32::try_from(n), u32::try_from(k)) else {
            return false;
        };
        let num_k_tiles = k_u32.div_ceil(TANS_FP8_TILE_K as u32) as usize;
        if num_k_tiles > CUDA_MAX_GRID_Y {
            return false;
        }
        Self::required_fp8_bytes(n, k).is_ok_and(|bytes| bytes <= self.capacity_bytes)
    }

    /// True when this slab can stage a `[n, k]` `Dyadic-BF16` matrix.
    #[must_use]
    pub fn can_stage_dyadic_bf16(&self, n: usize, k: usize) -> bool {
        if self.dyadic_bf16_reconstruct_k.0 == 0 || self.scratch_ptr.is_null() {
            return false;
        }
        if n == 0 || k < DYADIC_K_ALIGN as usize || !k.is_multiple_of(DYADIC_K_ALIGN as usize) {
            return false;
        }
        let (Ok(_n_u32), Ok(k_u32)) = (u32::try_from(n), u32::try_from(k)) else {
            return false;
        };
        let num_k_tiles = k_u32.div_ceil(DYADIC_TILE_K) as usize;
        if num_k_tiles > CUDA_MAX_GRID_Y {
            return false;
        }
        Self::required_bf16_bytes(n, k).is_ok_and(|bytes| bytes <= self.capacity_bytes)
    }

    /// True when this slab can stage a `[n, k]` 40-bit `PascalShell16` matrix unpacked to E2M1 nibbles.
    #[must_use]
    pub fn can_stage_pascal_shell16_e2m1(&self, n: usize, k: usize) -> bool {
        if self.pascal_shell16_unpack_e2m1_k.0 == 0 || self.scratch_ptr.is_null() {
            return false;
        }
        if n == 0
            || k < PASCAL_SHELL16_BLOCK_K as usize
            || !k.is_multiple_of(PASCAL_SHELL16_BLOCK_K as usize)
        {
            return false;
        }
        if u32::try_from(n).is_err() || u32::try_from(k).is_err() {
            return false;
        }
        Self::required_e2m1_bytes(n, k).is_ok_and(|bytes| bytes <= self.capacity_bytes)
    }

    /// Dequantize a lossless `tANS-BF16` weight matrix into [`Self::scratch_ptr`] as exact
    /// row-major `[n, k]` BF16 and return a [`DenseWeight`] view for immediate BF16 TC GEMM.
    ///
    /// # Errors
    /// Fails closed if `tans_bf16_dequant_bf16` is missing, the scratch pointer is NULL,
    /// `required_bf16_bytes(weight.n, weight.k) > self.capacity_bytes`, or the kernel launch fails.
    pub fn stage_tans_bf16(
        &self,
        gpu: &dyn GpuBackend,
        weight: &TansBf16GpuWeight,
        stream: u64,
    ) -> Result<DenseWeight> {
        ensure!(
            self.tans_bf16_dequant_k.0 != 0,
            "LosslessPrefillScratch missing required kernel {TANS_BF16_KERNEL_MODULE}::{TANS_BF16_DEQUANT_KERNEL}"
        );
        ensure!(
            !self.scratch_ptr.is_null(),
            "LosslessPrefillScratch scratch_ptr is NULL"
        );
        let required = Self::required_bf16_bytes(weight.n, weight.k)?;
        ensure!(
            required <= self.capacity_bytes,
            "LosslessPrefillScratch capacity ({} bytes) insufficient for tANS-BF16 [{}, {}] ({required} bytes required)",
            self.capacity_bytes,
            weight.n,
            weight.k
        );

        weight.dequant_bf16(gpu, self.tans_bf16_dequant_k, self.scratch_ptr, stream)?;
        Ok(DenseWeight {
            weight: self.scratch_ptr,
        })
    }

    /// Stage a `tANS-BF16` weight matrix into scratch and immediately invoke `gemm_fn` with the
    /// staged [`DenseWeight`] view on the same CUDA stream.
    ///
    /// # Errors
    /// Propagates any staging error from [`Self::stage_tans_bf16`] or any error from `gemm_fn`.
    pub fn prefill_tans_bf16_with<F>(
        &self,
        gpu: &dyn GpuBackend,
        weight: &TansBf16GpuWeight,
        stream: u64,
        gemm_fn: F,
    ) -> Result<()>
    where
        F: FnOnce(DenseWeight) -> Result<()>,
    {
        let staged = self.stage_tans_bf16(gpu, weight, stream)?;
        gemm_fn(staged)
    }

    /// Dequantize a lossless `tANS-FP8` weight matrix into [`Self::scratch_ptr`] as exact
    /// row-major `[n, k]` FP8 E4M3 bytes and return the base [`DevicePtr`] for native FP8 TC GEMM.
    ///
    /// # Errors
    /// Fails closed if `tans_fp8_dequant_fp8` is missing, the scratch pointer is NULL,
    /// `required_fp8_bytes(weight.n, weight.k) > self.capacity_bytes`, or the kernel launch fails.
    pub fn stage_tans_fp8(
        &self,
        gpu: &dyn GpuBackend,
        weight: &TansFp8GpuWeight,
        stream: u64,
    ) -> Result<DevicePtr> {
        ensure!(
            self.tans_fp8_dequant_k.0 != 0,
            "LosslessPrefillScratch missing required kernel {TANS_FP8_KERNEL_MODULE}::{TANS_FP8_DEQUANT_KERNEL}"
        );
        ensure!(
            !self.scratch_ptr.is_null(),
            "LosslessPrefillScratch scratch_ptr is NULL"
        );
        let required = Self::required_fp8_bytes(weight.n, weight.k)?;
        ensure!(
            required <= self.capacity_bytes,
            "LosslessPrefillScratch capacity ({} bytes) insufficient for tANS-FP8 [{}, {}] ({required} bytes required)",
            self.capacity_bytes,
            weight.n,
            weight.k
        );

        weight.dequant_fp8(gpu, self.tans_fp8_dequant_k, self.scratch_ptr, stream)?;
        Ok(self.scratch_ptr)
    }

    /// Reconstruct a lossless 3-stage `Dyadic-BF16` weight matrix into [`Self::scratch_ptr`] as
    /// bit-exact row-major `[n, k]` BF16 via `dyadic_bf16_gemv::dyadic_bf16_reconstruct_exact`.
    ///
    /// Matches `kernels/gb10/common/dyadic_bf16_gemv.cu` exact launch ABI:
    /// - Grid: `(ceil(ceil(n / 4) / 8), ceil(k / 2048), 1)`
    /// - Block: `(256, 1, 1)`
    /// - Args: `(sm0_packed, m1_packed, m2_packed, exp_blob, tile_offsets, d_tans_table, out_bf16, n, k)`
    ///
    /// # Errors
    /// Fails closed if `dyadic_bf16_reconstruct_exact` is missing, any device pointer is NULL,
    /// `n == 0`, `k < 32`, `k % 32 != 0`, `num_k_tiles > 65_535`, scratch capacity is insufficient,
    /// or the kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact device-plane arguments of dyadic_bf16_reconstruct_exact"
    )]
    pub fn stage_dyadic_bf16(
        &self,
        gpu: &dyn GpuBackend,
        sm0_packed: DevicePtr,
        m1_packed: DevicePtr,
        m2_packed: DevicePtr,
        exp_blob: DevicePtr,
        tile_offsets: DevicePtr,
        d_tans_table: DevicePtr,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<DenseWeight> {
        ensure!(
            self.dyadic_bf16_reconstruct_k.0 != 0,
            "LosslessPrefillScratch missing required kernel {DYADIC_BF16_KERNEL_MODULE}::{DYADIC_BF16_RECONSTRUCT_KERNEL}"
        );
        ensure!(
            !self.scratch_ptr.is_null(),
            "LosslessPrefillScratch scratch_ptr is NULL"
        );
        ensure!(
            !sm0_packed.is_null(),
            "dyadic_bf16_reconstruct_exact sm0_packed pointer is NULL"
        );
        ensure!(
            !m1_packed.is_null(),
            "dyadic_bf16_reconstruct_exact m1_packed pointer is NULL"
        );
        ensure!(
            !m2_packed.is_null(),
            "dyadic_bf16_reconstruct_exact m2_packed pointer is NULL"
        );
        ensure!(
            !exp_blob.is_null(),
            "dyadic_bf16_reconstruct_exact exp_blob pointer is NULL"
        );
        ensure!(
            !tile_offsets.is_null(),
            "dyadic_bf16_reconstruct_exact tile_offsets pointer is NULL"
        );
        ensure!(
            !d_tans_table.is_null(),
            "dyadic_bf16_reconstruct_exact d_tans_table pointer is NULL"
        );
        ensure!(
            n > 0 && k >= DYADIC_K_ALIGN && k.is_multiple_of(DYADIC_K_ALIGN),
            "invalid Dyadic-BF16 dimensions [N={n}, K={k}]: requires N >= 1, K >= {DYADIC_K_ALIGN}, and K % {DYADIC_K_ALIGN} == 0"
        );

        let required = Self::required_bf16_bytes(n as usize, k as usize)?;
        ensure!(
            required <= self.capacity_bytes,
            "LosslessPrefillScratch capacity ({} bytes) insufficient for Dyadic-BF16 [{n}, {k}] ({required} bytes required)",
            self.capacity_bytes
        );

        let num_row_tiles = n.div_ceil(DYADIC_TILE_ROWS);
        let grid_x = num_row_tiles.div_ceil(DYADIC_RECON_WARPS_PER_BLOCK);
        let num_k_tiles = k.div_ceil(DYADIC_TILE_K);
        ensure!(
            (num_k_tiles as usize) <= CUDA_MAX_GRID_Y,
            "dyadic_bf16_reconstruct_exact num_k_tiles={num_k_tiles} exceeds CUDA gridDim.y limit {CUDA_MAX_GRID_Y}"
        );

        KernelLaunch::new(gpu, self.dyadic_bf16_reconstruct_k)
            .grid([grid_x, num_k_tiles, 1])
            .block([DYADIC_RECON_BLOCK_THREADS, 1, 1])
            .arg_ptr(sm0_packed)
            .arg_ptr(m1_packed)
            .arg_ptr(m2_packed)
            .arg_ptr(exp_blob)
            .arg_ptr(tile_offsets)
            .arg_ptr(d_tans_table)
            .arg_ptr(self.scratch_ptr)
            .arg_u32(n)
            .arg_u32(k)
            .launch(stream)?;

        Ok(DenseWeight {
            weight: self.scratch_ptr,
        })
    }

    /// Unpack 40-bit `PascalShell16` blocks `[n, (k / 16) * 5]` into packed row-major E2M1 nibble
    /// bytes `[n, k / 2]` inside [`Self::scratch_ptr`] via `pascal_shell16_gemv::pascal_shell16_unpack_e2m1`.
    ///
    /// Matches `kernels/gb10/common/pascal_shell16_gemv.cu` exact launch ABI:
    /// - Grid: `(min(ceil((n * (k / 16)) / 128), 2^31 - 1), 1, 1)` (grid-stride safe)
    /// - Block: `(128, 1, 1)`
    /// - Args: `(w_packed_40b, out_e2m1, n, k)`
    ///
    /// # Errors
    /// Fails closed if `pascal_shell16_unpack_e2m1` is missing, any device pointer is NULL,
    /// `n == 0`, `k < 16`, `k % 16 != 0`, scratch capacity is insufficient, or the kernel launch fails.
    pub fn stage_pascal_shell16_e2m1(
        &self,
        gpu: &dyn GpuBackend,
        w_packed_40b: DevicePtr,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<DevicePtr> {
        ensure!(
            self.pascal_shell16_unpack_e2m1_k.0 != 0,
            "LosslessPrefillScratch missing required kernel {PASCAL_SHELL16_KERNEL_MODULE}::{PASCAL_SHELL16_UNPACK_E2M1_KERNEL}"
        );
        ensure!(
            !self.scratch_ptr.is_null(),
            "LosslessPrefillScratch scratch_ptr is NULL"
        );
        ensure!(
            !w_packed_40b.is_null(),
            "pascal_shell16_unpack_e2m1 w_packed_40b pointer is NULL"
        );
        ensure!(
            n > 0 && k >= PASCAL_SHELL16_BLOCK_K && k.is_multiple_of(PASCAL_SHELL16_BLOCK_K),
            "invalid PascalShell16 dimensions [N={n}, K={k}]: requires N >= 1, K >= {PASCAL_SHELL16_BLOCK_K}, and K % {PASCAL_SHELL16_BLOCK_K} == 0"
        );

        let required = Self::required_e2m1_bytes(n as usize, k as usize)?;
        ensure!(
            required <= self.capacity_bytes,
            "LosslessPrefillScratch capacity ({} bytes) insufficient for PascalShell16 E2M1 [{n}, {k}] ({required} bytes required)",
            self.capacity_bytes
        );

        let total_blocks = u64::from(n) * u64::from(k / PASCAL_SHELL16_BLOCK_K);
        let grid_x_u64 = total_blocks.div_ceil(u64::from(PASCAL_SHELL16_UNPACK_BLOCK_THREADS));
        let grid_x = grid_x_u64.min(u64::from(CUDA_MAX_GRID_X)) as u32;

        KernelLaunch::new(gpu, self.pascal_shell16_unpack_e2m1_k)
            .grid([grid_x, 1, 1])
            .block([PASCAL_SHELL16_UNPACK_BLOCK_THREADS, 1, 1])
            .arg_ptr(w_packed_40b)
            .arg_ptr(self.scratch_ptr)
            .arg_u32(n)
            .arg_u32(k)
            .launch(stream)?;

        Ok(self.scratch_ptr)
    }

    /// Release the GPU allocation owned by this scratch slab.
    ///
    /// # Errors
    /// Propagates any error returned by `gpu.free`.
    pub fn free(self, gpu: &dyn GpuBackend) -> Result<()> {
        if !self.scratch_ptr.is_null() {
            gpu.free(self.scratch_ptr)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use anyhow::bail;
    use atlas_core::config::ModelConfig;
    use atlas_quant::tans_bf16::TansBf16Matrix;
    use atlas_quant::tans_fp8::TansFp8Matrix;
    use spark_runtime::buffers::BufferArena;
    use spark_runtime::gpu::KernelArg;
    use spark_runtime::gpu::mock::MockGpuBackend;

    use super::*;
    use crate::layer::ForwardContext;
    use crate::layers::dense_ffn::{DenseFfnLayer, DenseFfnWeights, FfnActivation};
    use crate::weight_map::QuantizedWeight;
    use crate::weight_map::eym_sidecar::{
        EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_U_ADD_KERNEL, EYM_SPIKE_VT_PROJ_KERNEL, EymSpikeScratch,
        EymSpikeWeights,
    };
    use crate::weight_map::tans_lossless::{
        TANS_BF16_GEMV_BF16_KERNEL, TANS_BF16_GEMV_BF16_MTILE4_KERNEL,
        TANS_BF16_GEMV_DUAL_BF16_KERNEL,
    };

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum RecordedArg {
        Buffer(DevicePtr),
        Bytes(Vec<u8>),
    }

    #[derive(Debug, Clone)]
    struct RecordedLaunch {
        module: String,
        func_name: String,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        stream: u64,
        args: Vec<RecordedArg>,
    }

    struct RecordingGpu {
        inner: MockGpuBackend,
        kernel_ids: Mutex<HashMap<(String, String), u64>>,
        kernel_names: Mutex<HashMap<u64, (String, String)>>,
        next_kernel: AtomicU64,
        launches: Mutex<Vec<RecordedLaunch>>,
        missing_kernels: Mutex<HashSet<(String, String)>>,
    }

    impl RecordingGpu {
        fn new() -> Self {
            Self {
                inner: MockGpuBackend::new(),
                kernel_ids: Mutex::new(HashMap::new()),
                kernel_names: Mutex::new(HashMap::new()),
                next_kernel: AtomicU64::new(200),
                launches: Mutex::new(Vec::new()),
                missing_kernels: Mutex::new(HashSet::new()),
            }
        }

        fn hide_kernel(&self, module: &str, func: &str) {
            self.missing_kernels
                .lock()
                .expect("missing_kernels lock")
                .insert((module.to_owned(), func.to_owned()));
        }

        fn take_launches(&self) -> Vec<RecordedLaunch> {
            std::mem::take(&mut *self.launches.lock().expect("launches lock"))
        }
    }

    impl GpuBackend for RecordingGpu {
        fn alloc(&self, bytes: usize) -> Result<DevicePtr> {
            self.inner.alloc(bytes)
        }
        fn alloc_managed(&self, bytes: usize) -> Result<DevicePtr> {
            self.inner.alloc_managed(bytes)
        }
        fn free(&self, ptr: DevicePtr) -> Result<()> {
            self.inner.free(ptr)
        }
        fn copy_h2d(&self, src: &[u8], dst: DevicePtr) -> Result<()> {
            self.inner.copy_h2d(src, dst)
        }
        fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8]) -> Result<()> {
            self.inner.copy_d2h(src, dst)
        }
        fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, bytes: usize) -> Result<()> {
            self.inner.copy_d2d(src, dst, bytes)
        }
        fn launch(
            &self,
            func: KernelHandle,
            grid: [u32; 3],
            block: [u32; 3],
            shared_mem: u32,
            stream: u64,
            params: &mut [*mut c_void],
        ) -> Result<()> {
            self.inner
                .launch(func, grid, block, shared_mem, stream, params)
        }
        fn launch_typed(
            &self,
            func: KernelHandle,
            grid: [u32; 3],
            block: [u32; 3],
            shared_mem: u32,
            stream: u64,
            args: &[KernelArg<'_>],
        ) -> Result<()> {
            let (module, func_name) = self
                .kernel_names
                .lock()
                .expect("kernel_names lock")
                .get(&func.0)
                .cloned()
                .unwrap_or_else(|| ("unknown".to_owned(), "unknown".to_owned()));
            let recorded_args = args
                .iter()
                .map(|arg| match arg {
                    KernelArg::Buffer(ptr) => RecordedArg::Buffer(*ptr),
                    KernelArg::Bytes(bytes) => RecordedArg::Bytes(bytes.to_vec()),
                })
                .collect();
            self.launches
                .lock()
                .expect("launches lock")
                .push(RecordedLaunch {
                    module,
                    func_name,
                    grid,
                    block,
                    shared_mem,
                    stream,
                    args: recorded_args,
                });
            self.inner
                .launch_typed(func, grid, block, shared_mem, stream, args)
        }
        fn synchronize(&self, stream: u64) -> Result<()> {
            self.inner.synchronize(stream)
        }
        fn default_stream(&self) -> u64 {
            self.inner.default_stream()
        }
        fn kernel(&self, module: &str, func_name: &str) -> Result<KernelHandle> {
            let key = (module.to_owned(), func_name.to_owned());
            if self
                .missing_kernels
                .lock()
                .expect("missing_kernels lock")
                .contains(&key)
            {
                bail!("mock missing kernel {module}::{func_name}");
            }
            let mut ids = self.kernel_ids.lock().expect("kernel_ids lock");
            let id = *ids.entry(key.clone()).or_insert_with(|| {
                let id = self.next_kernel.fetch_add(1, Ordering::Relaxed);
                self.kernel_names
                    .lock()
                    .expect("kernel_names lock")
                    .insert(id, key);
                id
            });
            Ok(KernelHandle(id))
        }
        fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> Result<()> {
            self.inner.memset(ptr, value, bytes)
        }
        fn memset_async(&self, ptr: DevicePtr, value: u8, bytes: usize, stream: u64) -> Result<()> {
            self.inner.memset_async(ptr, value, bytes, stream)
        }
        fn total_memory(&self) -> Result<usize> {
            self.inner.total_memory()
        }
        fn free_memory(&self) -> Result<usize> {
            self.inner.free_memory()
        }
    }

    fn make_synthetic_bf16(seed: u64, len: usize) -> Vec<u16> {
        let mut x = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let bucket = ((x >> 56) & 0x7) as u16;
            let exp: u16 = match bucket {
                0..=3 => 122,
                4..=5 => 123,
                6 => 121,
                _ => 124,
            };
            let sign = ((x >> 63) & 1) as u16;
            let mant = ((x >> 48) & 0x7F) as u16;
            out.push((sign << 15) | (exp << 7) | mant);
        }
        out
    }

    fn make_synthetic_fp8(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let bucket = ((x >> 56) & 0x7) as u8;
            let exp4: u8 = match bucket {
                0..=3 => 6,
                4..=5 => 7,
                6 => 5,
                _ => 8,
            };
            let sign = ((x >> 63) & 1) as u8;
            let mant = ((x >> 48) & 0x7) as u8;
            out.push((sign << 7) | (exp4 << 3) | mant);
        }
        out
    }

    #[test]
    fn select_lossless_route_boundary() {
        for m in 0..=3 {
            assert_eq!(
                select_lossless_route(m),
                PrefillDequantRoute::DirectDecodeGemv,
                "expected DirectDecodeGemv for m={m}"
            );
        }
        for m in [4usize, 5, 16, 128, 4096, usize::MAX] {
            assert_eq!(
                select_lossless_route(m),
                PrefillDequantRoute::ScratchDequantThenTcGemm,
                "expected ScratchDequantThenTcGemm for m={m}"
            );
        }
    }

    #[test]
    fn required_bytes_checked_arithmetic_and_constructors() {
        assert_eq!(
            LosslessPrefillScratch::required_bf16_bytes(19_968, 6_656).expect("bf16 bytes"),
            265_814_016
        );
        assert_eq!(
            LosslessPrefillScratch::required_fp8_bytes(19_968, 6_656).expect("fp8 bytes"),
            132_907_008
        );
        assert_eq!(
            LosslessPrefillScratch::required_e2m1_bytes(19_968, 6_656).expect("e2m1 bytes"),
            66_453_504
        );

        // Zero dims, odd E2M1 K, and overflow fail closed.
        assert!(LosslessPrefillScratch::required_bf16_bytes(0, 64).is_err());
        assert!(LosslessPrefillScratch::required_bf16_bytes(64, 0).is_err());
        assert!(LosslessPrefillScratch::required_bf16_bytes(usize::MAX, 2).is_err());
        assert!(LosslessPrefillScratch::required_fp8_bytes(0, 64).is_err());
        assert!(LosslessPrefillScratch::required_fp8_bytes(usize::MAX, 2).is_err());
        assert!(LosslessPrefillScratch::required_e2m1_bytes(0, 16).is_err());
        assert!(LosslessPrefillScratch::required_e2m1_bytes(16, 15).is_err());
        assert!(LosslessPrefillScratch::required_e2m1_bytes(usize::MAX, 4).is_err());

        let gpu = RecordingGpu::new();
        assert!(LosslessPrefillScratch::new(&gpu, 0).is_err());
        assert_eq!(gpu.inner.alloc_count(), 0);

        let s_bf16 =
            LosslessPrefillScratch::for_max_bf16_shape(&gpu, 64, 128).expect("bf16 scratch");
        assert_eq!(s_bf16.capacity_bytes(), 64 * 128 * 2);
        assert!(!s_bf16.scratch_ptr().is_null());
        assert!(s_bf16.has_tans_bf16_dequant());
        assert!(s_bf16.has_tans_fp8_dequant());
        assert!(s_bf16.has_dyadic_bf16_reconstruct());
        assert!(s_bf16.has_pascal_shell16_unpack_e2m1());
        assert!(s_bf16.can_stage_tans_bf16(64, 128));
        assert!(s_bf16.can_stage_tans_bf16(128, 64));
        assert!(!s_bf16.can_stage_tans_bf16(65, 128));
        assert!(!s_bf16.can_stage_tans_bf16(64, 16));
        s_bf16.free(&gpu).expect("free bf16 scratch");

        let s_fp8 = LosslessPrefillScratch::for_max_fp8_shape(&gpu, 32, 64).expect("fp8 scratch");
        assert_eq!(s_fp8.capacity_bytes(), 32 * 64);
        assert!(s_fp8.can_stage_tans_fp8(32, 64));
        assert!(!s_fp8.can_stage_tans_fp8(33, 64));
        s_fp8.free(&gpu).expect("free fp8 scratch");

        let s_e2m1 =
            LosslessPrefillScratch::for_max_e2m1_shape(&gpu, 32, 64).expect("e2m1 scratch");
        assert_eq!(s_e2m1.capacity_bytes(), 32 * 32);
        assert!(s_e2m1.can_stage_pascal_shell16_e2m1(32, 64));
        assert!(!s_e2m1.can_stage_pascal_shell16_e2m1(32, 40));
        assert!(!s_e2m1.can_stage_pascal_shell16_e2m1(33, 64));
        s_e2m1.free(&gpu).expect("free e2m1 scratch");

        assert_eq!(gpu.inner.alloc_count(), 0);
        assert_eq!(gpu.inner.invalid_free_count(), 0);
    }

    #[test]
    fn all_four_staging_kernels_verify_exact_abi_grid_and_block() {
        let gpu = RecordingGpu::new();

        // 1. tANS-BF16: N=13, K=2304 (multi-K-tile, non-multiple-of-4 rows).
        //    num_row_tiles = ceil(13 / 4) = 4, grid.x = ceil(4 / 8) = 1,
        //    num_k_tiles = ceil(2304 / 2048) = 2, block = (256, 1, 1).
        let n_bf16 = 13usize;
        let k_bf16 = 2304usize;
        let bf16_bits = make_synthetic_bf16(0xA11C_E001, n_bf16 * k_bf16);
        let bf16_mat =
            TansBf16Matrix::compress_bf16_bits(&bf16_bits, n_bf16, k_bf16).expect("compress bf16");
        let bf16_w = TansBf16GpuWeight::upload(&gpu, &bf16_mat).expect("upload bf16");

        // 2. tANS-FP8: N=37, K=2051 (odd K, multi-K-tile).
        //    num_row_tiles = ceil(37 / 4) = 10, grid.x = ceil(10 / 8) = 2,
        //    num_k_tiles = ceil(2051 / 2048) = 2, block = (256, 1, 1).
        let n_fp8 = 37usize;
        let k_fp8 = 2051usize;
        let fp8_bytes = make_synthetic_fp8(0xF800_7777, n_fp8 * k_fp8);
        let fp8_mat = TansFp8Matrix::encode_fp8(&fp8_bytes, n_fp8, k_fp8).expect("encode fp8");
        let fp8_w = TansFp8GpuWeight::upload(&gpu, &fp8_mat).expect("upload fp8");

        // 3. Dyadic-BF16: N=35, K=2080 (num_row_tiles = ceil(35 / 4) = 9, grid.x = ceil(9 / 8) = 2,
        //    num_k_tiles = ceil(2080 / 2048) = 2, block = (256, 1, 1), 9 CUDA args).
        let n_dy = 35u32;
        let k_dy = 2080u32;
        let sm0 = gpu.alloc(64).expect("sm0");
        let m1 = gpu.alloc(64).expect("m1");
        let m2 = gpu.alloc(64).expect("m2");
        let exp_blob = gpu.alloc(64).expect("exp_blob");
        let tile_offs = gpu.alloc(64).expect("tile_offs");
        let tans_lut = gpu.alloc(64).expect("tans_lut");

        // 4. PascalShell16: N=19, K=240 (num_blk16 = 19 * 15 = 285, grid.x = ceil(285 / 128) = 3,
        //    block = (128, 1, 1), 4 CUDA args).
        let n_ps = 19u32;
        let k_ps = 240u32;
        let w_packed_40b = gpu.alloc(19 * 15 * 5).expect("w_packed_40b");

        // Shared slab sized to the largest of all 4 projections (Dyadic-BF16 = 35 * 2080 * 2 = 145_600 B).
        let cap =
            LosslessPrefillScratch::required_bf16_bytes(n_dy as usize, k_dy as usize).expect("cap");
        let scratch = LosslessPrefillScratch::new(&gpu, cap).expect("scratch");
        let scratch_ptr = scratch.scratch_ptr();

        // Stage 1: tANS-BF16 via prefill_tans_bf16_with.
        let mut observed_dense_ptr = DevicePtr::NULL;
        scratch
            .prefill_tans_bf16_with(&gpu, &bf16_w, 101, |dense| {
                observed_dense_ptr = dense.weight;
                Ok(())
            })
            .expect("prefill_tans_bf16_with");
        assert_eq!(observed_dense_ptr, scratch_ptr);

        // Stage 2: tANS-FP8.
        let fp8_ptr = scratch
            .stage_tans_fp8(&gpu, &fp8_w, 102)
            .expect("stage_tans_fp8");
        assert_eq!(fp8_ptr, scratch_ptr);

        // Stage 3: Dyadic-BF16.
        let dy_dense = scratch
            .stage_dyadic_bf16(
                &gpu, sm0, m1, m2, exp_blob, tile_offs, tans_lut, n_dy, k_dy, 103,
            )
            .expect("stage_dyadic_bf16");
        assert_eq!(dy_dense.weight, scratch_ptr);

        // Stage 4: PascalShell16 -> E2M1.
        let ps_ptr = scratch
            .stage_pascal_shell16_e2m1(&gpu, w_packed_40b, n_ps, k_ps, 104)
            .expect("stage_pascal_shell16_e2m1");
        assert_eq!(ps_ptr, scratch_ptr);

        let launches = gpu.take_launches();
        assert_eq!(launches.len(), 4);

        // Verify Launch 0: tans_bf16_dequant_bf16
        let l0 = &launches[0];
        assert_eq!(l0.module, TANS_BF16_KERNEL_MODULE);
        assert_eq!(l0.func_name, TANS_BF16_DEQUANT_KERNEL);
        assert_eq!(l0.grid, [1, 2, 1]);
        assert_eq!(l0.block, [256, 1, 1]);
        assert_eq!(l0.shared_mem, 0);
        assert_eq!(l0.stream, 101);
        assert_eq!(
            l0.args,
            vec![
                RecordedArg::Buffer(bf16_w.sm_bytes),
                RecordedArg::Buffer(bf16_w.exp_blob),
                RecordedArg::Buffer(bf16_w.tile_offsets),
                RecordedArg::Buffer(bf16_w.decode_table),
                RecordedArg::Buffer(scratch_ptr),
                RecordedArg::Bytes((n_bf16 as u32).to_le_bytes().to_vec()),
                RecordedArg::Bytes((k_bf16 as u32).to_le_bytes().to_vec()),
            ]
        );

        // Verify Launch 1: tans_fp8_dequant_fp8
        let l1 = &launches[1];
        assert_eq!(l1.module, TANS_FP8_KERNEL_MODULE);
        assert_eq!(l1.func_name, TANS_FP8_DEQUANT_KERNEL);
        assert_eq!(l1.grid, [2, 2, 1]);
        assert_eq!(l1.block, [256, 1, 1]);
        assert_eq!(l1.shared_mem, 0);
        assert_eq!(l1.stream, 102);
        assert_eq!(
            l1.args,
            vec![
                RecordedArg::Buffer(fp8_w.sm_bytes),
                RecordedArg::Buffer(fp8_w.exp_blob),
                RecordedArg::Buffer(fp8_w.tile_offsets),
                RecordedArg::Buffer(fp8_w.decode_table),
                RecordedArg::Buffer(scratch_ptr),
                RecordedArg::Bytes((n_fp8 as u32).to_le_bytes().to_vec()),
                RecordedArg::Bytes((k_fp8 as u32).to_le_bytes().to_vec()),
            ]
        );

        // Verify Launch 2: dyadic_bf16_reconstruct_exact (exact 9-param CUDA signature)
        let l2 = &launches[2];
        assert_eq!(l2.module, DYADIC_BF16_KERNEL_MODULE);
        assert_eq!(l2.func_name, DYADIC_BF16_RECONSTRUCT_KERNEL);
        assert_eq!(l2.grid, [2, 2, 1]);
        assert_eq!(l2.block, [256, 1, 1]);
        assert_eq!(l2.shared_mem, 0);
        assert_eq!(l2.stream, 103);
        assert_eq!(
            l2.args,
            vec![
                RecordedArg::Buffer(sm0),
                RecordedArg::Buffer(m1),
                RecordedArg::Buffer(m2),
                RecordedArg::Buffer(exp_blob),
                RecordedArg::Buffer(tile_offs),
                RecordedArg::Buffer(tans_lut),
                RecordedArg::Buffer(scratch_ptr),
                RecordedArg::Bytes(n_dy.to_le_bytes().to_vec()),
                RecordedArg::Bytes(k_dy.to_le_bytes().to_vec()),
            ]
        );

        // Verify Launch 3: pascal_shell16_unpack_e2m1 (exact 4-param CUDA signature)
        let l3 = &launches[3];
        assert_eq!(l3.module, PASCAL_SHELL16_KERNEL_MODULE);
        assert_eq!(l3.func_name, PASCAL_SHELL16_UNPACK_E2M1_KERNEL);
        assert_eq!(l3.grid, [3, 1, 1]);
        assert_eq!(l3.block, [128, 1, 1]);
        assert_eq!(l3.shared_mem, 0);
        assert_eq!(l3.stream, 104);
        assert_eq!(
            l3.args,
            vec![
                RecordedArg::Buffer(w_packed_40b),
                RecordedArg::Buffer(scratch_ptr),
                RecordedArg::Bytes(n_ps.to_le_bytes().to_vec()),
                RecordedArg::Bytes(k_ps.to_le_bytes().to_vec()),
            ]
        );

        // Clean teardown with zero leaks.
        scratch.free(&gpu).expect("free scratch");
        bf16_w.free(&gpu).expect("free bf16_w");
        fp8_w.free(&gpu).expect("free fp8_w");
        for ptr in [sm0, m1, m2, exp_blob, tile_offs, tans_lut, w_packed_40b] {
            gpu.free(ptr).expect("free dummy ptr");
        }
        assert_eq!(gpu.inner.alloc_count(), 0);
        assert_eq!(gpu.inner.invalid_free_count(), 0);
    }

    #[test]
    fn staging_rejects_undersized_capacity_missing_kernels_and_invalid_inputs() {
        let gpu = RecordingGpu::new();

        let bf16_bits = make_synthetic_bf16(0x1234, 8 * 64);
        let bf16_mat = TansBf16Matrix::compress_bf16_bits(&bf16_bits, 8, 64).expect("bf16 mat");
        let bf16_w = TansBf16GpuWeight::upload(&gpu, &bf16_mat).expect("bf16 upload");

        let fp8_bytes = make_synthetic_fp8(0x5678, 8 * 64);
        let fp8_mat = TansFp8Matrix::encode_fp8(&fp8_bytes, 8, 64).expect("fp8 mat");
        let fp8_w = TansFp8GpuWeight::upload(&gpu, &fp8_mat).expect("fp8 upload");

        let dummy = gpu.alloc(128).expect("dummy");

        // 1. Capacity 1 byte too small for every staging method fails closed with 0 launches.
        let tiny_bf16 = LosslessPrefillScratch::new(&gpu, 8 * 64 * 2 - 1).expect("tiny bf16");
        assert!(tiny_bf16.stage_tans_bf16(&gpu, &bf16_w, 0).is_err());
        assert!(
            tiny_bf16
                .stage_dyadic_bf16(&gpu, dummy, dummy, dummy, dummy, dummy, dummy, 8, 64, 0)
                .is_err()
        );
        tiny_bf16.free(&gpu).expect("free tiny bf16");

        let tiny_fp8 = LosslessPrefillScratch::new(&gpu, 8 * 64 - 1).expect("tiny fp8");
        assert!(tiny_fp8.stage_tans_fp8(&gpu, &fp8_w, 0).is_err());
        tiny_fp8.free(&gpu).expect("free tiny fp8");

        let tiny_e2m1 = LosslessPrefillScratch::new(&gpu, 8 * 32 - 1).expect("tiny e2m1");
        assert!(
            tiny_e2m1
                .stage_pascal_shell16_e2m1(&gpu, dummy, 8, 64, 0)
                .is_err()
        );
        tiny_e2m1.free(&gpu).expect("free tiny e2m1");

        // 2. Invalid dimensions and NULL pointers fail closed with 0 launches.
        let ok_scratch = LosslessPrefillScratch::new(&gpu, 4096).expect("ok scratch");
        assert!(
            ok_scratch
                .stage_dyadic_bf16(
                    &gpu,
                    DevicePtr::NULL,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    8,
                    64,
                    0,
                )
                .is_err()
        );
        assert!(
            ok_scratch
                .stage_dyadic_bf16(&gpu, dummy, dummy, dummy, dummy, dummy, dummy, 8, 48, 0)
                .is_err()
        );
        assert!(
            ok_scratch
                .stage_dyadic_bf16(&gpu, dummy, dummy, dummy, dummy, dummy, dummy, 0, 64, 0)
                .is_err()
        );
        assert!(
            ok_scratch
                .stage_pascal_shell16_e2m1(&gpu, DevicePtr::NULL, 8, 64, 0)
                .is_err()
        );
        assert!(
            ok_scratch
                .stage_pascal_shell16_e2m1(&gpu, dummy, 8, 24, 0)
                .is_err()
        );
        assert!(
            ok_scratch
                .stage_pascal_shell16_e2m1(&gpu, dummy, 0, 32, 0)
                .is_err()
        );
        ok_scratch.free(&gpu).expect("free ok_scratch");

        assert!(gpu.take_launches().is_empty());

        // 3. Missing kernel handles individually fail closed with 0 launches.
        let hidden_gpu = RecordingGpu::new();
        hidden_gpu.hide_kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_DEQUANT_KERNEL);
        hidden_gpu.hide_kernel(TANS_FP8_KERNEL_MODULE, TANS_FP8_DEQUANT_KERNEL);
        hidden_gpu.hide_kernel(DYADIC_BF16_KERNEL_MODULE, DYADIC_BF16_RECONSTRUCT_KERNEL);
        hidden_gpu.hide_kernel(
            PASCAL_SHELL16_KERNEL_MODULE,
            PASCAL_SHELL16_UNPACK_E2M1_KERNEL,
        );
        let h_bf16 = TansBf16GpuWeight::upload(&hidden_gpu, &bf16_mat).expect("h_bf16");
        let h_fp8 = TansFp8GpuWeight::upload(&hidden_gpu, &fp8_mat).expect("h_fp8");
        let h_dummy = hidden_gpu.alloc(128).expect("h_dummy");
        let h_scratch = LosslessPrefillScratch::new(&hidden_gpu, 4096).expect("h_scratch");

        assert!(!h_scratch.has_tans_bf16_dequant());
        assert!(!h_scratch.has_tans_fp8_dequant());
        assert!(!h_scratch.has_dyadic_bf16_reconstruct());
        assert!(!h_scratch.has_pascal_shell16_unpack_e2m1());
        assert!(!h_scratch.can_stage_tans_bf16(8, 64));
        assert!(!h_scratch.can_stage_tans_fp8(8, 64));
        assert!(!h_scratch.can_stage_dyadic_bf16(8, 64));
        assert!(!h_scratch.can_stage_pascal_shell16_e2m1(8, 64));

        assert!(h_scratch.stage_tans_bf16(&hidden_gpu, &h_bf16, 0).is_err());
        assert!(h_scratch.stage_tans_fp8(&hidden_gpu, &h_fp8, 0).is_err());
        assert!(
            h_scratch
                .stage_dyadic_bf16(
                    &hidden_gpu,
                    h_dummy,
                    h_dummy,
                    h_dummy,
                    h_dummy,
                    h_dummy,
                    h_dummy,
                    8,
                    64,
                    0,
                )
                .is_err()
        );
        assert!(
            h_scratch
                .stage_pascal_shell16_e2m1(&hidden_gpu, h_dummy, 8, 64, 0)
                .is_err()
        );
        assert!(hidden_gpu.take_launches().is_empty());

        h_scratch.free(&hidden_gpu).expect("free h_scratch");
        h_bf16.free(&hidden_gpu).expect("free h_bf16");
        h_fp8.free(&hidden_gpu).expect("free h_fp8");
        hidden_gpu.free(h_dummy).expect("free h_dummy");
        assert_eq!(hidden_gpu.inner.alloc_count(), 0);

        bf16_w.free(&gpu).expect("free bf16_w");
        fp8_w.free(&gpu).expect("free fp8_w");
        gpu.free(dummy).expect("free dummy");
        assert_eq!(gpu.inner.alloc_count(), 0);
    }

    #[test]
    fn dense_ffn_tans_prefill_releases_raw_bf16_and_streams_through_scratch() {
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 128;
        cfg.num_attention_heads = 2;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 32;
        cfg.num_experts = 0;

        let mk_quant = |gpu: &dyn GpuBackend| QuantizedWeight {
            weight: gpu.alloc(1024).expect("qw"),
            weight_scale: gpu.alloc(256).expect("qs"),
            weight_scale_2: 1.0,
            input_scale: DevicePtr::NULL,
        };
        let upload_bf16 = |gpu: &dyn GpuBackend, seed: u64, rows: usize, cols: usize| {
            let bits = make_synthetic_bf16(seed, rows * cols);
            let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            let ptr = gpu.alloc(bytes.len()).expect("bf16 alloc");
            gpu.copy_h2d(&bytes, ptr).expect("bf16 h2d");
            DenseWeight { weight: ptr }
        };

        // Case 1: Fail-closed checks when required kernels or scratch capacity are absent.
        {
            let gpu = RecordingGpu::new();
            gpu.hide_kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_DEQUANT_KERNEL);
            let mut layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: mk_quant(&gpu),
                    up_proj: mk_quant(&gpu),
                    down_proj: mk_quant(&gpu),
                },
                FfnActivation::SiLU,
                &gpu,
            )
            .expect("layer");
            let gate_w = upload_bf16(&gpu, 1, cfg.intermediate_size, cfg.hidden_size);
            let up_w = upload_bf16(&gpu, 2, cfg.intermediate_size, cfg.hidden_size);
            let down_w = upload_bf16(&gpu, 3, cfg.hidden_size, cfg.intermediate_size);
            layer.set_bf16_weights(gate_w, up_w, down_w);

            let missing_dequant_scratch = Arc::new(
                LosslessPrefillScratch::for_max_bf16_shape(
                    &gpu,
                    cfg.intermediate_size,
                    cfg.hidden_size,
                )
                .expect("scratch"),
            );
            let allocs_before = gpu.inner.alloc_count();
            assert!(
                layer
                    .compress_bf16_weights_to_tans_releasing_raw(
                        &gpu,
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        missing_dequant_scratch,
                    )
                    .is_err()
            );
            // Raw BF16 weights MUST NOT be freed when compression fails closed.
            assert_eq!(gpu.inner.alloc_count(), allocs_before);
            assert!(!layer.has_tans_bf16_prefill());
        }

        {
            let gpu = RecordingGpu::new();
            gpu.hide_kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_BF16_KERNEL);
            let mut layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: mk_quant(&gpu),
                    up_proj: mk_quant(&gpu),
                    down_proj: mk_quant(&gpu),
                },
                FfnActivation::SiLU,
                &gpu,
            )
            .expect("layer");
            layer.set_bf16_weights(
                upload_bf16(&gpu, 4, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu, 5, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu, 6, cfg.hidden_size, cfg.intermediate_size),
            );
            let scratch = Arc::new(
                LosslessPrefillScratch::for_max_bf16_shape(
                    &gpu,
                    cfg.intermediate_size,
                    cfg.hidden_size,
                )
                .expect("scratch"),
            );
            let allocs_before = gpu.inner.alloc_count();
            assert!(
                layer
                    .compress_bf16_weights_to_tans_releasing_raw(
                        &gpu,
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        scratch,
                    )
                    .is_err()
            );
            assert_eq!(gpu.inner.alloc_count(), allocs_before);
        }

        {
            let gpu = RecordingGpu::new();
            let mut layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: mk_quant(&gpu),
                    up_proj: mk_quant(&gpu),
                    down_proj: mk_quant(&gpu),
                },
                FfnActivation::SiLU,
                &gpu,
            )
            .expect("layer");
            layer.set_bf16_weights(
                upload_bf16(&gpu, 7, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu, 8, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu, 9, cfg.hidden_size, cfg.intermediate_size),
            );
            // Undersized by 1 byte -> fails closed and preserves raw BF16 weights.
            let too_small = Arc::new(
                LosslessPrefillScratch::new(&gpu, cfg.intermediate_size * cfg.hidden_size * 2 - 1)
                    .expect("too_small"),
            );
            let allocs_before = gpu.inner.alloc_count();
            assert!(
                layer
                    .compress_bf16_weights_to_tans_releasing_raw(
                        &gpu,
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        too_small,
                    )
                    .is_err()
            );
            assert_eq!(gpu.inner.alloc_count(), allocs_before);
        }

        // Case 2: Happy path — compresses, frees all 3 raw BF16 buffers, runs prefill via
        //         scratch dequant + BF16 GEMM (M >= 4) and stays on fused GEMV (M <= 3).
        {
            let gpu = RecordingGpu::new();
            let buffers = BufferArena::new(&cfg, 16, 64, 16, 1, &gpu).expect("arena");
            let ctx = ForwardContext {
                buffers: &buffers,
                gpu: &gpu,
                config: &cfg,
                attn_metadata: None,
                profile: false,
                comm: None,
                graph_capture: false,
                ddtree_parent_ids_dev: None,
                tree_aware_attn: None,
                ssm_multi_seq_ptr_table_override: None,
                self_spec_sparse_draft: None,
                ffn_defer: None,
            };
            let mut layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: mk_quant(&gpu),
                    up_proj: mk_quant(&gpu),
                    down_proj: mk_quant(&gpu),
                },
                FfnActivation::GeLU,
                &gpu,
            )
            .expect("layer");
            let input = gpu.alloc(8 * cfg.hidden_size * 2).expect("input");

            // Default OFF: prefill stays on untouched NVFP4 path (zero tANS launches).
            layer
                .forward_prefill(input, 8, &ctx, 1)
                .expect("default nvfp4 prefill");
            let default_launches = gpu.take_launches();
            assert!(
                !default_launches
                    .iter()
                    .any(|l| l.module == TANS_BF16_KERNEL_MODULE)
            );

            // Install raw BF16 weights, then compress & release raw using a single-projection slab.
            let gate_w = upload_bf16(&gpu, 11, cfg.intermediate_size, cfg.hidden_size);
            let up_w = upload_bf16(&gpu, 12, cfg.intermediate_size, cfg.hidden_size);
            let down_w = upload_bf16(&gpu, 13, cfg.hidden_size, cfg.intermediate_size);
            layer.set_bf16_weights(gate_w, up_w, down_w);

            let scratch = Arc::new(
                LosslessPrefillScratch::for_max_bf16_shape(
                    &gpu,
                    cfg.intermediate_size,
                    cfg.hidden_size,
                )
                .expect("scratch"),
            );
            let scratch_ptr = scratch.scratch_ptr();
            let allocs_with_raw = gpu.inner.alloc_count();

            let _saved = layer
                .compress_bf16_weights_to_tans_releasing_raw(
                    &gpu,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    Arc::clone(&scratch),
                )
                .expect("compress releasing raw");

            // Net allocations: +12 (3 tANS weights * 4 buffers each) - 3 (raw BF16 freed) = +9.
            assert_eq!(gpu.inner.alloc_count(), allocs_with_raw + 9);
            assert_eq!(gpu.inner.invalid_free_count(), 0);
            assert!(layer.has_tans_bf16());
            assert!(layer.has_tans_bf16_prefill());
            // Only a loader selects cuBLASLt; a directly built layer must stay on `gpu` kernels.
            assert!(!layer.tans_scratch_cublas);
            assert!(layer.can_forward_kgamma());
            assert!(layer.exact_kgamma_applicable(4));
            assert!(!layer.wide_kgamma_ready(64));
            // Raw BF16 pointers were actually freed from the backend.
            assert!(gpu.inner.read_alloc(gate_w.weight).is_none());
            assert!(gpu.inner.read_alloc(up_w.weight).is_none());
            assert!(gpu.inner.read_alloc(down_w.weight).is_none());

            // Attach an EYM spike sidecar on down_proj to confirm it runs cleanly on prefill.
            let eym_scratch = Arc::new(EymSpikeScratch::new(&gpu, 16, 4).expect("eym scratch"));
            let spike = EymSpikeWeights {
                u: gpu.alloc(cfg.hidden_size * 4 * 2).expect("u"),
                vt: gpu.alloc(4 * cfg.intermediate_size * 2).expect("vt"),
                n: cfg.hidden_size,
                k: cfg.intermediate_size,
                rank: 4,
            };
            layer.set_down_proj_eym(spike, eym_scratch);

            // Compute-bound prefill (M = 8 >= 4): stages gate/up/down into shared scratch + BF16 GEMM + EYM.
            layer
                .forward_prefill(input, 8, &ctx, 42)
                .expect("tans scratch prefill m=8");
            let prefill_launches = gpu.take_launches();
            assert_eq!(prefill_launches.len(), 9);

            // 0: dequant gate -> scratch_ptr
            assert_eq!(prefill_launches[0].module, TANS_BF16_KERNEL_MODULE);
            assert_eq!(prefill_launches[0].func_name, TANS_BF16_DEQUANT_KERNEL);
            assert_eq!(
                prefill_launches[0].args[4],
                RecordedArg::Buffer(scratch_ptr)
            );
            assert_eq!(prefill_launches[0].stream, 42);
            // 1: dense_gemm_bf16(input, scratch_ptr, gate_out, M=8, N=128, K=64)
            assert_eq!(prefill_launches[1].func_name, "dense_gemm_bf16");
            assert_eq!(prefill_launches[1].args[0], RecordedArg::Buffer(input));
            assert_eq!(
                prefill_launches[1].args[1],
                RecordedArg::Buffer(scratch_ptr)
            );
            assert_eq!(
                prefill_launches[1].args[2],
                RecordedArg::Buffer(buffers.expert_gate_out())
            );
            assert_eq!(
                prefill_launches[1].args[3],
                RecordedArg::Bytes(8u32.to_le_bytes().to_vec())
            );

            // 2: dequant up -> scratch_ptr
            assert_eq!(prefill_launches[2].func_name, TANS_BF16_DEQUANT_KERNEL);
            assert_eq!(
                prefill_launches[2].args[4],
                RecordedArg::Buffer(scratch_ptr)
            );
            // 3: dense_gemm_bf16(input, scratch_ptr, up_out, M=8, N=128, K=64)
            assert_eq!(prefill_launches[3].func_name, "dense_gemm_bf16");
            assert_eq!(
                prefill_launches[3].args[1],
                RecordedArg::Buffer(scratch_ptr)
            );
            assert_eq!(
                prefill_launches[3].args[2],
                RecordedArg::Buffer(buffers.expert_up_out())
            );

            // 4: activation (gelu_mul)
            assert_eq!(prefill_launches[4].func_name, "gelu_mul");

            // 5: dequant down -> scratch_ptr
            assert_eq!(prefill_launches[5].func_name, TANS_BF16_DEQUANT_KERNEL);
            assert_eq!(
                prefill_launches[5].args[4],
                RecordedArg::Buffer(scratch_ptr)
            );
            // 6: dense_gemm_bf16(gate_out, scratch_ptr, moe_output, M=8, N=64, K=128)
            assert_eq!(prefill_launches[6].func_name, "dense_gemm_bf16");
            assert_eq!(
                prefill_launches[6].args[0],
                RecordedArg::Buffer(buffers.expert_gate_out())
            );
            assert_eq!(
                prefill_launches[6].args[1],
                RecordedArg::Buffer(scratch_ptr)
            );
            assert_eq!(
                prefill_launches[6].args[2],
                RecordedArg::Buffer(buffers.moe_output())
            );

            // 7..8: EYM spike
            assert_eq!(prefill_launches[7].module, EYM_SPIKE_KERNEL_MODULE);
            assert_eq!(prefill_launches[7].func_name, EYM_SPIKE_VT_PROJ_KERNEL);
            assert_eq!(prefill_launches[8].module, EYM_SPIKE_KERNEL_MODULE);
            assert_eq!(prefill_launches[8].func_name, EYM_SPIKE_U_ADD_KERNEL);

            // Bandwidth-bound small batch via forward_prefill (M = 2 <= 3): stays on fused GEMV
            // (dual gate+up + gelu_mul + mtile4 down + 2 EYM = 5 launches).
            layer
                .forward_prefill(input, 2, &ctx, 43)
                .expect("tans gemv prefill m=2");
            let small_m_launches = gpu.take_launches();
            assert_eq!(small_m_launches.len(), 5);
            assert_eq!(
                small_m_launches[0].func_name,
                TANS_BF16_GEMV_DUAL_BF16_KERNEL
            );
            assert_eq!(small_m_launches[0].grid, [16, 1, 2]);
            assert_eq!(small_m_launches[1].func_name, "gelu_mul");
            assert_eq!(
                small_m_launches[2].func_name,
                TANS_BF16_GEMV_BF16_MTILE4_KERNEL
            );
            assert_eq!(small_m_launches[2].grid, [8, 1, 1]);
            assert_eq!(small_m_launches[3].func_name, EYM_SPIKE_VT_PROJ_KERNEL);
            assert_eq!(small_m_launches[4].func_name, EYM_SPIKE_U_ADD_KERNEL);
        }

        // Case 4: `compress_bf16_weights_to_tans_releasing_with` frees newly uploaded tANS buffers
        // when `release_raw` fails (L1 zero-leak rollback).
        {
            let gpu = RecordingGpu::new();
            let mut layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: QuantizedWeight::null(),
                    up_proj: QuantizedWeight::null(),
                    down_proj: QuantizedWeight::null(),
                },
                FfnActivation::SiLU,
                &gpu,
            )
            .expect("layer");
            let gate_w = upload_bf16(&gpu, 21, cfg.intermediate_size, cfg.hidden_size);
            let up_w = upload_bf16(&gpu, 22, cfg.intermediate_size, cfg.hidden_size);
            let down_w = upload_bf16(&gpu, 23, cfg.hidden_size, cfg.intermediate_size);
            layer.set_bf16_weights(gate_w, up_w, down_w);
            let scratch = Arc::new(
                LosslessPrefillScratch::for_max_bf16_shape(
                    &gpu,
                    cfg.intermediate_size,
                    cfg.hidden_size,
                )
                .expect("scratch"),
            );
            let allocs_before = gpu.inner.alloc_count();
            let err = layer
                .compress_bf16_weights_to_tans_releasing_with(
                    &gpu,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    scratch,
                    |_raw| anyhow::bail!("simulated release_consumed_alias failure"),
                )
                .expect_err("release_raw failure must fail closed");
            assert!(err.to_string().contains("simulated release_consumed_alias"));
            assert_eq!(
                gpu.inner.alloc_count(),
                allocs_before,
                "newly allocated tANS buffers must be freed on release_raw failure"
            );
            assert_eq!(gpu.inner.invalid_free_count(), 0);
            assert!(!layer.has_tans_bf16());
        }
    }
}
