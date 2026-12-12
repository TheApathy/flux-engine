// SPDX-License-Identifier: AGPL-3.0-only

//! Typed projection binding for the admitted GLM-5.3 EXL3 device store.

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::{Glm53Exl3DeviceStore, Glm53Exl3DeviceTensor, Glm53Exl3Dtype};
use crate::layers::ops::{
    GLM53_EXL3_DEFAULT_WIDE_ROWS, Glm53Exl3Buffer, Glm53Exl3CastKernels, Glm53Exl3CastPlan,
    Glm53Exl3GemmBuffers, Glm53Exl3GemmKernel, Glm53Exl3GemmPlan, Glm53Exl3Output,
    glm53_gemm_row_slices,
};

const TRELLIS_TILE: u64 = 16;

/// Non-owning device views and pre-resolved kernels for a Hadamard-128 input-rotated
/// `NVFP4` (`E2M1` + `128x4`-swizzled `UE4M3`) rank-2 `[size_n, size_k]` projection.
#[derive(Clone, Copy, Debug)]
pub struct Glm53NativeNvfp4Linear {
    pub weight_e2m1: Glm53Exl3Buffer,
    pub weight_scale_128x4: Glm53Exl3Buffer,
    pub weight_s2_bits: u32,
    pub scratch_rot_bf16: Glm53Exl3Buffer,
    pub scratch_packed_e2m1: Glm53Exl3Buffer,
    pub scratch_scale_128x4: Glm53Exl3Buffer,
    pub scratch_scalars: Glm53Exl3Buffer,
    pub scratch_max_rows: u32,
    pub rot_amax_kernel: KernelHandle,
    pub quant_128x4_kernel: KernelHandle,
}

impl PartialEq for Glm53NativeNvfp4Linear {
    fn eq(&self, other: &Self) -> bool {
        self.weight_e2m1 == other.weight_e2m1
            && self.weight_scale_128x4 == other.weight_scale_128x4
            && self.weight_s2_bits == other.weight_s2_bits
            && self.scratch_rot_bf16 == other.scratch_rot_bf16
            && self.scratch_packed_e2m1 == other.scratch_packed_e2m1
            && self.scratch_scale_128x4 == other.scratch_scale_128x4
            && self.scratch_scalars == other.scratch_scalars
            && self.scratch_max_rows == other.scratch_max_rows
            && self.rot_amax_kernel.0 == other.rot_amax_kernel.0
            && self.quant_128x4_kernel.0 == other.quant_128x4_kernel.0
    }
}

impl Eq for Glm53NativeNvfp4Linear {}

/// Non-owning device views and pre-resolved kernels for a native OCP `MXFP8`
/// (`E4M3` + `128x4`-swizzled `UE8M0` per-32 scales) rank-2 `[size_n, size_k]` projection.
#[derive(Clone, Copy, Debug)]
pub struct Glm53NativeMxfp8Linear {
    pub weight_e4m3: Glm53Exl3Buffer,
    pub weight_scale_128x4: Glm53Exl3Buffer,
    pub scratch_e4m3: Glm53Exl3Buffer,
    pub scratch_scale_128x4: Glm53Exl3Buffer,
    pub scratch_max_rows: u32,
    pub quant_128x4_kernel: KernelHandle,
    pub gemv_m1_kernel: Option<KernelHandle>,
    pub gemv_m5_kernel: Option<KernelHandle>,
    pub gemv_m8_kernel: Option<KernelHandle>,
}

impl PartialEq for Glm53NativeMxfp8Linear {
    fn eq(&self, other: &Self) -> bool {
        self.weight_e4m3 == other.weight_e4m3
            && self.weight_scale_128x4 == other.weight_scale_128x4
            && self.scratch_e4m3 == other.scratch_e4m3
            && self.scratch_scale_128x4 == other.scratch_scale_128x4
            && self.scratch_max_rows == other.scratch_max_rows
            && self.quant_128x4_kernel.0 == other.quant_128x4_kernel.0
            && self.gemv_m1_kernel.map(|k| k.0) == other.gemv_m1_kernel.map(|k| k.0)
            && self.gemv_m5_kernel.map(|k| k.0) == other.gemv_m5_kernel.map(|k| k.0)
            && self.gemv_m8_kernel.map(|k| k.0) == other.gemv_m8_kernel.map(|k| k.0)
    }
}

impl Eq for Glm53NativeMxfp8Linear {}

#[derive(Clone, Copy, Debug, Default)]
struct Nvfp4GemvKernels {
    rot_f16: Option<KernelHandle>,
    m1: Option<KernelHandle>,
    m5: Option<KernelHandle>,
    m8: Option<KernelHandle>,
}

impl PartialEq for Nvfp4GemvKernels {
    fn eq(&self, other: &Self) -> bool {
        self.rot_f16.map(|k| k.0) == other.rot_f16.map(|k| k.0)
            && self.m1.map(|k| k.0) == other.m1.map(|k| k.0)
            && self.m5.map(|k| k.0) == other.m5.map(|k| k.0)
            && self.m8.map(|k| k.0) == other.m8.map(|k| k.0)
    }
}

impl Eq for Nvfp4GemvKernels {}

/// Non-owning, exact device views for one EXL3, native BF16, MXFP8, or NVFP4 projection.
///
/// The device store or spine slab that produced this binding must outlive it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53Exl3Linear {
    logical_name: String,
    size_k: u32,
    size_n: u32,
    bits: u8,
    trellis: Glm53Exl3Buffer,
    scale_in: Glm53Exl3Buffer,
    scale_out: Glm53Exl3Buffer,
    native_bf16: Option<Glm53Exl3Buffer>,
    native_nvfp4: Option<Glm53NativeNvfp4Linear>,
    nvfp4_gemv: Nvfp4GemvKernels,
    native_mxfp8: Option<Glm53NativeMxfp8Linear>,
}

/// Loaded cooperative kernel plus the immutable plan for one invocation shape.
pub struct PreparedGlm53Exl3Linear {
    plan: Glm53Exl3GemmPlan,
    kernel: Glm53Exl3GemmKernel,
    trellis: Glm53Exl3Buffer,
    scale_in: Glm53Exl3Buffer,
    scale_out: Glm53Exl3Buffer,
}

/// Prepared F16 EXL3, native BF16, or native NVFP4 projection wrapped for Atlas's BF16 graph.
pub struct PreparedGlm53Exl3Bf16Linear {
    inner: PreparedGlm53Bf16Inner,
}

enum PreparedGlm53Bf16Inner {
    Exl3 {
        linear: PreparedGlm53Exl3Linear,
        casts: Glm53Exl3CastKernels,
        input_cast: Glm53Exl3CastPlan,
        output_cast: Glm53Exl3CastPlan,
    },
    NativeBf16 {
        plan: Glm53Exl3GemmPlan,
        weight_bf16: Glm53Exl3Buffer,
    },
    NativeNvfp4 {
        plan: Glm53Exl3GemmPlan,
        linear: Glm53Exl3Linear,
    },
    NativeMxfp8 {
        plan: Glm53Exl3GemmPlan,
        linear: Glm53Exl3Linear,
    },
}

/// Caller-owned activation and workspace buffers for an EXL3 invocation.
#[derive(Clone, Copy)]
pub struct Glm53Exl3LinearBuffers {
    pub input_f16: Glm53Exl3Buffer,
    pub output: Glm53Exl3Buffer,
    pub locks_i32: Glm53Exl3Buffer,
    pub input_hadamard_f16: Glm53Exl3Buffer,
}

/// Caller-owned graph buffers and dtype scratch for one BF16 EXL3 invocation.
#[derive(Clone, Copy)]
pub struct Glm53Exl3Bf16LinearBuffers {
    pub input_bf16: Glm53Exl3Buffer,
    pub output_bf16: Glm53Exl3Buffer,
    pub input_f16: Glm53Exl3Buffer,
    pub output_f16: Glm53Exl3Buffer,
    pub locks_i32: Glm53Exl3Buffer,
    pub input_hadamard_f16: Glm53Exl3Buffer,
}

impl Glm53Exl3Linear {
    /// Bind `<logical>.{trellis,suh,svh,mul1}` without copying or converting.
    pub fn bind(store: &Glm53Exl3DeviceStore, logical_name: &str) -> Result<Self> {
        ensure!(
            !logical_name.is_empty() && !logical_name.ends_with('.'),
            "GLM EXL3 logical projection name is empty or malformed"
        );
        let names =
            ["trellis", "suh", "svh", "mul1"].map(|suffix| format!("{logical_name}.{suffix}"));
        bind_parts(
            logical_name,
            store.get(&names[0]),
            store.get(&names[1]),
            store.get(&names[2]),
            store.get(&names[3]),
        )
    }

    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }

    pub fn size_k(&self) -> u32 {
        self.size_k
    }

    pub fn size_n(&self) -> u32 {
        self.size_n
    }

    pub fn bits(&self) -> u8 {
        self.bits
    }

    pub fn trellis_buffer(&self) -> Glm53Exl3Buffer {
        self.trellis
    }

    pub fn scale_in_buffer(&self) -> Glm53Exl3Buffer {
        self.scale_in
    }

    pub fn scale_out_buffer(&self) -> Glm53Exl3Buffer {
        self.scale_out
    }

    pub fn native_bf16_buffer(&self) -> Option<Glm53Exl3Buffer> {
        self.native_bf16
    }

    pub fn native_nvfp4(&self) -> Option<Glm53NativeNvfp4Linear> {
        self.native_nvfp4
    }

    pub fn native_mxfp8(&self) -> Option<Glm53NativeMxfp8Linear> {
        self.native_mxfp8
    }

    /// Bind an uncompressed rank-2 BF16 `[size_n, size_k]` projection matrix.
    pub fn from_native_bf16(
        logical_name: impl Into<String>,
        size_k: u32,
        size_n: u32,
        bf16: Glm53Exl3Buffer,
    ) -> Result<Self> {
        let expected = usize::try_from(size_k)?
            .checked_mul(usize::try_from(size_n)?)
            .and_then(|e| e.checked_mul(2))
            .context("GLM native BF16 projection byte overflow")?;
        ensure!(
            size_k != 0 && size_n != 0 && bf16.ptr != DevicePtr::NULL && bf16.bytes == expected,
            "GLM native BF16 projection extent mismatch"
        );
        let empty = Glm53Exl3Buffer {
            ptr: DevicePtr::NULL,
            bytes: 0,
        };
        Ok(Self {
            logical_name: logical_name.into(),
            size_k,
            size_n,
            bits: 16,
            trellis: empty,
            scale_in: empty,
            scale_out: empty,
            native_bf16: Some(bf16),
            native_nvfp4: None,
            nvfp4_gemv: Nvfp4GemvKernels::default(),
            native_mxfp8: None,
        })
    }

    /// Attach pre-resolved SM121 small-`M` (`1..=8`) `H_128 -> FP16` + zero-SMEM `NVFP4` GEMV kernels.
    #[must_use]
    pub fn with_nvfp4_gemv_kernels(
        mut self,
        rot_f16: Option<KernelHandle>,
        m1: Option<KernelHandle>,
        m5: Option<KernelHandle>,
        m8: Option<KernelHandle>,
    ) -> Self {
        self.nvfp4_gemv = Nvfp4GemvKernels {
            rot_f16,
            m1,
            m5,
            m8,
        };
        self
    }

    /// Bind a Hadamard-128 input-rotated `NVFP4` (`E2M1` + `128x4` `UE4M3`) `[size_n, size_k]` matrix.
    pub fn from_native_nvfp4(
        logical_name: impl Into<String>,
        size_k: u32,
        size_n: u32,
        nvfp4: Glm53NativeNvfp4Linear,
    ) -> Result<Self> {
        ensure!(
            size_k != 0
                && size_k.is_multiple_of(128)
                && size_n != 0
                && size_n.is_multiple_of(8)
                && nvfp4.scratch_max_rows != 0,
            "GLM native NVFP4 projection dimensions unsupported (k={size_k}, n={size_n})"
        );
        let expected_e2m1 = usize::try_from(size_n)?
            .checked_mul(usize::try_from(size_k / 2)?)
            .context("GLM native NVFP4 E2M1 byte overflow")?;
        let expected_scales = spark_runtime::cublaslt::block_scale_padded_bytes(
            size_n,
            size_k,
            spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
        );
        ensure!(
            nvfp4.weight_e2m1.ptr != DevicePtr::NULL
                && nvfp4.weight_e2m1.bytes == expected_e2m1
                && nvfp4.weight_scale_128x4.ptr != DevicePtr::NULL
                && nvfp4.weight_scale_128x4.bytes == expected_scales
                && nvfp4.scratch_rot_bf16.ptr != DevicePtr::NULL
                && nvfp4.scratch_packed_e2m1.ptr != DevicePtr::NULL
                && nvfp4.scratch_scale_128x4.ptr != DevicePtr::NULL
                && nvfp4.scratch_scalars.ptr != DevicePtr::NULL
                && nvfp4.scratch_scalars.bytes >= 8,
            "GLM native NVFP4 projection buffer extent mismatch"
        );
        let empty = Glm53Exl3Buffer {
            ptr: DevicePtr::NULL,
            bytes: 0,
        };
        Ok(Self {
            logical_name: logical_name.into(),
            size_k,
            size_n,
            bits: 4,
            trellis: empty,
            scale_in: empty,
            scale_out: empty,
            native_bf16: None,
            native_nvfp4: Some(nvfp4),
            nvfp4_gemv: Nvfp4GemvKernels::default(),
            native_mxfp8: None,
        })
    }

    /// Bind a native OCP `MXFP8` (`E4M3` + `128x4` `UE8M0`) `[size_n, size_k]` matrix.
    pub fn from_native_mxfp8(
        logical_name: impl Into<String>,
        size_k: u32,
        size_n: u32,
        mxfp8: Glm53NativeMxfp8Linear,
    ) -> Result<Self> {
        ensure!(
            size_k != 0
                && size_k.is_multiple_of(128)
                && size_n != 0
                && size_n.is_multiple_of(8)
                && mxfp8.scratch_max_rows != 0,
            "GLM native MXFP8 projection dimensions unsupported (k={size_k}, n={size_n})"
        );
        let expected_e4m3 = usize::try_from(size_n)?
            .checked_mul(usize::try_from(size_k)?)
            .context("GLM native MXFP8 E4M3 byte overflow")?;
        let expected_scales = spark_runtime::cublaslt::block_scale_padded_bytes(
            size_n,
            size_k,
            spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
        );
        ensure!(
            mxfp8.weight_e4m3.ptr != DevicePtr::NULL
                && mxfp8.weight_e4m3.bytes == expected_e4m3
                && mxfp8.weight_scale_128x4.ptr != DevicePtr::NULL
                && mxfp8.weight_scale_128x4.bytes == expected_scales
                && mxfp8.scratch_e4m3.ptr != DevicePtr::NULL
                && mxfp8.scratch_scale_128x4.ptr != DevicePtr::NULL,
            "GLM native MXFP8 projection buffer extent mismatch"
        );
        let empty = Glm53Exl3Buffer {
            ptr: DevicePtr::NULL,
            bytes: 0,
        };
        Ok(Self {
            logical_name: logical_name.into(),
            size_k,
            size_n,
            bits: 8,
            trellis: empty,
            scale_in: empty,
            scale_out: empty,
            native_bf16: None,
            native_nvfp4: None,
            nvfp4_gemv: Nvfp4GemvKernels::default(),
            native_mxfp8: Some(mxfp8),
        })
    }

    /// Quantize activations on-the-fly to `MXFP8` (`E4M3` + `UE8M0`) and execute
    /// `cublaslt::mxfp8_gemm_block_scaled` into BF16 output.
    pub fn launch_native_mxfp8(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        input_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let mxfp8 = self
            .native_mxfp8
            .context("GLM linear is not bound as native MXFP8")?;
        ensure!(
            rows != 0 && input_bf16 != DevicePtr::NULL && output_bf16 != DevicePtr::NULL,
            "GLM native MXFP8 launch requires nonzero rows and non-null pointers"
        );
        // Bandwidth-optimal small-M BF16-activation x MXFP8-weight GEMV when `A` fits in SM121 L1:
        // eliminates the `quant_128x4` launch and avoids E4M3 activation quantization loss.
        let act_bytes = usize::try_from(rows)?
            .saturating_mul(usize::try_from(self.size_k)?)
            .saturating_mul(2);
        if rows <= 8 && act_bytes <= 98_304 {
            let gemv_k = match rows {
                1 => mxfp8.gemv_m1_kernel,
                2..=5 => mxfp8.gemv_m5_kernel,
                _ => mxfp8.gemv_m8_kernel,
            };
            if let Some(k) = gemv_k {
                return KernelLaunch::new(gpu, k)
                    .grid([self.size_n.div_ceil(8), 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(input_bf16)
                    .arg_ptr(mxfp8.weight_e4m3.ptr)
                    .arg_ptr(mxfp8.weight_scale_128x4.ptr)
                    .arg_ptr(output_bf16)
                    .arg_u32(rows)
                    .arg_u32(self.size_n)
                    .arg_u32(self.size_k)
                    .launch(stream);
            }
        }
        let chunk_cap = mxfp8
            .scratch_max_rows
            .min(GLM53_EXL3_DEFAULT_WIDE_ROWS as u32)
            .max(1);

        let mut first = 0u32;
        while first < rows {
            let chunk_rows = (rows - first).min(chunk_cap);
            let e4m3_need = usize::try_from(chunk_rows)? * usize::try_from(self.size_k)?;
            let scale_need = spark_runtime::cublaslt::block_scale_padded_bytes(
                chunk_rows,
                self.size_k,
                spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
            );
            ensure!(
                mxfp8.scratch_e4m3.bytes >= e4m3_need
                    && mxfp8.scratch_scale_128x4.bytes >= scale_need,
                "GLM native MXFP8 activation scratch overflow (rows={chunk_rows}, k={})",
                self.size_k
            );

            let in_ptr = DevicePtr(input_bf16.0 + u64::from(first) * u64::from(self.size_k) * 2);
            let out_ptr = DevicePtr(output_bf16.0 + u64::from(first) * u64::from(self.size_n) * 2);
            let grid = [self.size_k / 128, chunk_rows.div_ceil(4), 1];

            KernelLaunch::new(gpu, mxfp8.quant_128x4_kernel)
                .grid(grid)
                .block([128, 1, 1])
                .arg_ptr(in_ptr)
                .arg_ptr(mxfp8.scratch_e4m3.ptr)
                .arg_ptr(mxfp8.scratch_scale_128x4.ptr)
                .arg_u32(chunk_rows)
                .arg_u32(self.size_k)
                .launch(stream)?;

            spark_runtime::cublaslt::mxfp8_gemm_block_scaled(
                mxfp8.scratch_e4m3.ptr.0,
                mxfp8.scratch_scale_128x4.ptr.0,
                mxfp8.weight_e4m3.ptr.0,
                mxfp8.weight_scale_128x4.ptr.0,
                out_ptr.0,
                chunk_rows,
                self.size_n,
                self.size_k,
                self.size_n,
                1.0,
                0.0,
                stream,
            )?;

            first += chunk_rows;
        }
        Ok(())
    }

    /// Execute `(X H_128^T) (W H_128^T)^T = X W^T` via fused SM121 `H_128` + `NVFP4` quantize and
    /// zero-sync `cublaslt::nvfp4_gemm_block_scaled` (`CUBLASLT_POINTER_MODE_DEVICE`).
    pub fn launch_native_nvfp4(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        input_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let nvfp4 = self
            .native_nvfp4
            .context("GLM linear is not bound as native NVFP4")?;
        ensure!(
            rows != 0 && input_bf16 != DevicePtr::NULL && output_bf16 != DevicePtr::NULL,
            "GLM native NVFP4 launch requires nonzero rows and non-null pointers"
        );
        let weight_s2 = f32::from_bits(nvfp4.weight_s2_bits);
        // V2 zero-SMEM, zero-barrier FP16x2 FMA small-M GEMV for decode, C=4/C=8 & DFlash2 (`rows <= 8`):
        // rotates `A_bf16` ONCE into `scratch_rot_bf16` (normalized FP16) + `scratch_scalars` (`d_row_scale`),
        // then runs 8-warp `uint4` E2M1 GEMV (`231 GB/s` M=1, `184 GB/s` M=5, `124 GB/s` M=8).
        let rot_f16_need = usize::try_from(rows)? * usize::try_from(self.size_k)? * 2;
        if rows <= 8
            && nvfp4.scratch_rot_bf16.bytes >= rot_f16_need
            && nvfp4.scratch_scalars.bytes >= 32
        {
            let gemv_k = match rows {
                1 => self.nvfp4_gemv.m1,
                2..=5 => self.nvfp4_gemv.m5,
                _ => self.nvfp4_gemv.m8,
            };
            if let (Some(rot_k), Some(k)) = (self.nvfp4_gemv.rot_f16, gemv_k) {
                KernelLaunch::new(gpu, rot_k)
                    .grid([rows, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(input_bf16)
                    .arg_ptr(nvfp4.scratch_rot_bf16.ptr)
                    .arg_ptr(nvfp4.scratch_scalars.ptr)
                    .arg_u32(rows)
                    .arg_u32(self.size_k)
                    .launch(stream)?;

                return KernelLaunch::new(gpu, k)
                    .grid([self.size_n.div_ceil(8), 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(nvfp4.scratch_rot_bf16.ptr)
                    .arg_ptr(nvfp4.scratch_scalars.ptr)
                    .arg_ptr(nvfp4.weight_e2m1.ptr)
                    .arg_ptr(nvfp4.weight_scale_128x4.ptr)
                    .arg_f32(weight_s2)
                    .arg_ptr(output_bf16)
                    .arg_u32(rows)
                    .arg_u32(self.size_n)
                    .arg_u32(self.size_k)
                    .launch(stream);
            }
        }
        let chunk_cap = nvfp4
            .scratch_max_rows
            .min(GLM53_EXL3_DEFAULT_WIDE_ROWS as u32)
            .max(1);
        let d_amax = nvfp4.scratch_scalars.ptr;
        let d_alpha = DevicePtr(nvfp4.scratch_scalars.ptr.0 + 4);

        let mut first = 0u32;
        while first < rows {
            let chunk_rows = (rows - first).min(chunk_cap);
            let rot_need = usize::try_from(chunk_rows)? * usize::try_from(self.size_k)? * 2;
            let pack_need = usize::try_from(chunk_rows)? * usize::try_from(self.size_k / 2)?;
            let scale_need = spark_runtime::cublaslt::block_scale_padded_bytes(
                chunk_rows,
                self.size_k,
                spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
            );
            ensure!(
                nvfp4.scratch_rot_bf16.bytes >= rot_need
                    && nvfp4.scratch_packed_e2m1.bytes >= pack_need
                    && nvfp4.scratch_scale_128x4.bytes >= scale_need,
                "GLM native NVFP4 activation scratch overflow (rows={chunk_rows}, k={})",
                self.size_k
            );

            let in_ptr = DevicePtr(input_bf16.0 + u64::from(first) * u64::from(self.size_k) * 2);
            let out_ptr = DevicePtr(output_bf16.0 + u64::from(first) * u64::from(self.size_n) * 2);

            gpu.memset_u32_async(d_amax, 0, 1, stream)?;

            let grid = [self.size_k / 128, chunk_rows.div_ceil(4), 1];
            KernelLaunch::new(gpu, nvfp4.rot_amax_kernel)
                .grid(grid)
                .block([128, 1, 1])
                .arg_ptr(in_ptr)
                .arg_ptr(nvfp4.scratch_rot_bf16.ptr)
                .arg_ptr(d_amax)
                .arg_u32(chunk_rows)
                .arg_u32(self.size_k)
                .launch(stream)?;

            KernelLaunch::new(gpu, nvfp4.quant_128x4_kernel)
                .grid(grid)
                .block([128, 1, 1])
                .arg_ptr(nvfp4.scratch_rot_bf16.ptr)
                .arg_ptr(d_amax)
                .arg_ptr(nvfp4.scratch_packed_e2m1.ptr)
                .arg_ptr(nvfp4.scratch_scale_128x4.ptr)
                .arg_ptr(d_alpha)
                .arg_f32(weight_s2)
                .arg_u32(chunk_rows)
                .arg_u32(self.size_k)
                .launch(stream)?;

            spark_runtime::cublaslt::nvfp4_gemm_block_scaled(
                nvfp4.scratch_packed_e2m1.ptr.0,
                nvfp4.scratch_scale_128x4.ptr.0,
                nvfp4.weight_e2m1.ptr.0,
                nvfp4.weight_scale_128x4.ptr.0,
                out_ptr.0,
                chunk_rows,
                self.size_n,
                self.size_k,
                self.size_n,
                spark_runtime::cublaslt::BlockScaleScalars::device_alpha(d_alpha.0),
                stream,
            )?;
            first += chunk_rows;
        }
        Ok(())
    }

    /// Resolve the exact pinned kernel and invocation plan before execution.
    pub fn prepare(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        output: Glm53Exl3Output,
    ) -> Result<PreparedGlm53Exl3Linear> {
        let plan = Glm53Exl3GemmPlan::new(rows, self.size_k, self.size_n, self.bits, output)?;
        ensure!(
            plan.trellis_bytes == self.trellis.bytes
                && plan.scale_in_bytes == self.scale_in.bytes
                && plan.scale_out_bytes == self.scale_out.bytes,
            "GLM EXL3 bound projection no longer matches its execution plan"
        );
        let kernel = Glm53Exl3GemmKernel::load(gpu, &plan)?;
        Ok(PreparedGlm53Exl3Linear {
            plan,
            kernel,
            trellis: self.trellis,
            scale_in: self.scale_in,
            scale_out: self.scale_out,
        })
    }

    fn prepare_row_exact(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        output: Glm53Exl3Output,
    ) -> Result<PreparedGlm53Exl3Linear> {
        let plan =
            Glm53Exl3GemmPlan::new_regular_gemm(rows, self.size_k, self.size_n, self.bits, output)?;
        ensure!(
            plan.trellis_bytes == self.trellis.bytes
                && plan.scale_in_bytes == self.scale_in.bytes
                && plan.scale_out_bytes == self.scale_out.bytes,
            "GLM EXL3 bound projection no longer matches its row-exact plan"
        );
        let kernel = Glm53Exl3GemmKernel::load_row_exact(gpu, &plan)?;
        Ok(PreparedGlm53Exl3Linear {
            plan,
            kernel,
            trellis: self.trellis,
            scale_in: self.scale_in,
            scale_out: self.scale_out,
        })
    }

    /// Resolve the exact GEMM plus the BF16/F16 graph bridge.
    pub fn prepare_bf16(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
    ) -> Result<PreparedGlm53Exl3Bf16Linear> {
        if let Some(weight_bf16) = self.native_bf16 {
            let plan =
                Glm53Exl3GemmPlan::new(rows, self.size_k, self.size_n, 4, Glm53Exl3Output::F16)?;
            return Ok(PreparedGlm53Exl3Bf16Linear {
                inner: PreparedGlm53Bf16Inner::NativeBf16 { plan, weight_bf16 },
            });
        }
        if self.native_nvfp4.is_some() {
            let plan =
                Glm53Exl3GemmPlan::new(rows, self.size_k, self.size_n, 4, Glm53Exl3Output::F16)?;
            let mut linear = self.clone();
            if linear.nvfp4_gemv.m1.is_none()
                && linear.nvfp4_gemv.m5.is_none()
                && linear.nvfp4_gemv.m8.is_none()
            {
                linear.nvfp4_gemv = Nvfp4GemvKernels {
                    rot_f16: gpu
                        .kernel("fq4_gauge_moe", "glm53_fq4_spine_rot_f16_sm121")
                        .ok(),
                    m1: gpu
                        .kernel("fq4_gauge_moe", "glm53_fq4_spine_nvfp4_gemv_m1_sm121")
                        .ok(),
                    m5: gpu
                        .kernel("fq4_gauge_moe", "glm53_fq4_spine_nvfp4_gemv_m5_sm121")
                        .ok(),
                    m8: gpu
                        .kernel("fq4_gauge_moe", "glm53_fq4_spine_nvfp4_gemv_m8_sm121")
                        .ok(),
                };
            }
            return Ok(PreparedGlm53Exl3Bf16Linear {
                inner: PreparedGlm53Bf16Inner::NativeNvfp4 { plan, linear },
            });
        }
        if self.native_mxfp8.is_some() {
            let plan =
                Glm53Exl3GemmPlan::new(rows, self.size_k, self.size_n, 4, Glm53Exl3Output::F16)?;
            return Ok(PreparedGlm53Exl3Bf16Linear {
                inner: PreparedGlm53Bf16Inner::NativeMxfp8 {
                    plan,
                    linear: self.clone(),
                },
            });
        }
        Ok(PreparedGlm53Exl3Bf16Linear {
            inner: PreparedGlm53Bf16Inner::Exl3 {
                linear: self.prepare(gpu, rows, Glm53Exl3Output::F16)?,
                casts: Glm53Exl3CastKernels::load(gpu)?,
                input_cast: Glm53Exl3CastPlan::new(rows, self.size_k)?,
                output_cast: Glm53Exl3CastPlan::new(rows, self.size_n)?,
            },
        })
    }

    /// Resolve the cooperative row-exact small-M kernel plus BF16/F16 bridges.
    ///
    /// This is restricted by the kernel loader to 2..=8 rows and preserves the
    /// pinned M=1 arithmetic independently for every row.
    pub fn prepare_bf16_row_exact(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
    ) -> Result<PreparedGlm53Exl3Bf16Linear> {
        if self.native_bf16.is_some() || self.native_nvfp4.is_some() || self.native_mxfp8.is_some()
        {
            return self.prepare_bf16(gpu, rows);
        }
        Ok(PreparedGlm53Exl3Bf16Linear {
            inner: PreparedGlm53Bf16Inner::Exl3 {
                linear: self.prepare_row_exact(gpu, rows, Glm53Exl3Output::F16)?,
                casts: Glm53Exl3CastKernels::load(gpu)?,
                input_cast: Glm53Exl3CastPlan::new(rows, self.size_k)?,
                output_cast: Glm53Exl3CastPlan::new(rows, self.size_n)?,
            },
        })
    }
}

impl PreparedGlm53Exl3Linear {
    pub fn plan(&self) -> &Glm53Exl3GemmPlan {
        &self.plan
    }

    pub fn launch(
        &self,
        gpu: &dyn GpuBackend,
        buffers: Glm53Exl3LinearBuffers,
        stream: u64,
    ) -> Result<()> {
        self.kernel.launch(
            gpu,
            &self.plan,
            Glm53Exl3GemmBuffers {
                input_f16: buffers.input_f16,
                trellis_i16: self.trellis,
                output: buffers.output,
                locks_i32: buffers.locks_i32,
                scale_in_f16: self.scale_in,
                input_hadamard_f16: buffers.input_hadamard_f16,
                scale_out_f16: self.scale_out,
            },
            stream,
        )
    }
}

impl PreparedGlm53Exl3Bf16Linear {
    pub fn plan(&self) -> &Glm53Exl3GemmPlan {
        match &self.inner {
            PreparedGlm53Bf16Inner::Exl3 { linear, .. } => linear.plan(),
            PreparedGlm53Bf16Inner::NativeBf16 { plan, .. }
            | PreparedGlm53Bf16Inner::NativeNvfp4 { plan, .. }
            | PreparedGlm53Bf16Inner::NativeMxfp8 { plan, .. } => plan,
        }
    }

    /// Execute the prepared EXL3, native BF16, or native NVFP4 projection into BF16 output.
    ///
    /// All launches stay on `stream`; this method does not allocate or
    /// synchronize, so callers retain graph-capture and ownership control.
    pub fn launch(
        &self,
        gpu: &dyn GpuBackend,
        buffers: Glm53Exl3Bf16LinearBuffers,
        stream: u64,
    ) -> Result<()> {
        match &self.inner {
            PreparedGlm53Bf16Inner::Exl3 {
                linear,
                casts,
                input_cast,
                output_cast,
            } => {
                casts.bf16_to_f16(
                    gpu,
                    *input_cast,
                    buffers.input_bf16,
                    buffers.input_f16,
                    stream,
                )?;
                linear.launch(
                    gpu,
                    Glm53Exl3LinearBuffers {
                        input_f16: buffers.input_f16,
                        output: buffers.output_f16,
                        locks_i32: buffers.locks_i32,
                        input_hadamard_f16: buffers.input_hadamard_f16,
                    },
                    stream,
                )?;
                casts.f16_to_bf16(
                    gpu,
                    *output_cast,
                    buffers.output_f16,
                    buffers.output_bf16,
                    stream,
                )
            }
            PreparedGlm53Bf16Inner::NativeBf16 { plan, weight_bf16 } => {
                for (first, rows) in glm53_gemm_row_slices(plan.rows) {
                    spark_runtime::cublaslt::bf16_gemm_act_weight_t(
                        buffers.input_bf16.ptr.0 + u64::from(first) * u64::from(plan.size_k) * 2,
                        weight_bf16.ptr.0,
                        buffers.output_bf16.ptr.0 + u64::from(first) * u64::from(plan.size_n) * 2,
                        rows,
                        plan.size_n,
                        plan.size_k,
                        stream,
                    )?;
                }
                Ok(())
            }
            PreparedGlm53Bf16Inner::NativeNvfp4 { plan, linear } => linear.launch_native_nvfp4(
                gpu,
                plan.rows,
                buffers.input_bf16.ptr,
                buffers.output_bf16.ptr,
                stream,
            ),
            PreparedGlm53Bf16Inner::NativeMxfp8 { plan, linear } => linear.launch_native_mxfp8(
                gpu,
                plan.rows,
                buffers.input_bf16.ptr,
                buffers.output_bf16.ptr,
                stream,
            ),
        }
    }
}

fn bind_parts(
    logical_name: &str,
    trellis: Option<&Glm53Exl3DeviceTensor>,
    scale_in: Option<&Glm53Exl3DeviceTensor>,
    scale_out: Option<&Glm53Exl3DeviceTensor>,
    mul1: Option<&Glm53Exl3DeviceTensor>,
) -> Result<Glm53Exl3Linear> {
    let trellis = required(logical_name, "trellis", trellis)?;
    let scale_in = required(logical_name, "suh", scale_in)?;
    let scale_out = required(logical_name, "svh", scale_out)?;
    let mul1 = required(logical_name, "mul1", mul1)?;
    ensure_tensor(trellis, Glm53Exl3Dtype::I16, 3, "trellis")?;
    ensure_tensor(scale_in, Glm53Exl3Dtype::F16, 1, "suh")?;
    ensure_tensor(scale_out, Glm53Exl3Dtype::F16, 1, "svh")?;
    ensure_mul1_marker(mul1)?;

    let size_k = only_dimension(scale_in, "suh")?;
    let size_n = only_dimension(scale_out, "svh")?;
    let encoded_bits = *trellis
        .shape
        .get(2)
        .context("GLM EXL3 trellis is missing its encoded-bit dimension")?;
    ensure!(
        encoded_bits % TRELLIS_TILE == 0,
        "GLM EXL3 trellis bit dimension is not tile-aligned"
    );
    let bits = u8::try_from(encoded_bits / TRELLIS_TILE)?;
    ensure!(
        matches!(bits, 2..=6),
        "GLM EXL3 projection bit width is unsupported"
    );
    ensure!(
        trellis.shape == [size_k / TRELLIS_TILE, size_n / TRELLIS_TILE, encoded_bits],
        "GLM EXL3 trellis geometry does not match suh/svh dimensions"
    );

    let size_k = u32::try_from(size_k).context("GLM EXL3 input dimension exceeds u32")?;
    let size_n = u32::try_from(size_n).context("GLM EXL3 output dimension exceeds u32")?;
    let plan = Glm53Exl3GemmPlan::new(1, size_k, size_n, bits, Glm53Exl3Output::F16)?;
    ensure!(
        trellis.byte_len == plan.trellis_bytes
            && scale_in.byte_len == plan.scale_in_bytes
            && scale_out.byte_len == plan.scale_out_bytes,
        "GLM EXL3 projection tensor byte extents do not match its geometry"
    );
    Ok(Glm53Exl3Linear {
        logical_name: logical_name.to_owned(),
        size_k,
        size_n,
        bits,
        trellis: buffer(trellis),
        scale_in: buffer(scale_in),
        scale_out: buffer(scale_out),
        native_bf16: None,
        native_nvfp4: None,
        nvfp4_gemv: Nvfp4GemvKernels::default(),
        native_mxfp8: None,
    })
}

fn required<'a>(
    logical_name: &str,
    suffix: &str,
    tensor: Option<&'a Glm53Exl3DeviceTensor>,
) -> Result<&'a Glm53Exl3DeviceTensor> {
    tensor.with_context(|| format!("GLM EXL3 projection {logical_name} is missing .{suffix}"))
}

fn ensure_tensor(
    tensor: &Glm53Exl3DeviceTensor,
    dtype: Glm53Exl3Dtype,
    rank: usize,
    suffix: &str,
) -> Result<()> {
    if tensor.ptr == DevicePtr::NULL || tensor.dtype != dtype || tensor.shape.len() != rank {
        bail!("GLM EXL3 {suffix} device tensor has the wrong pointer, dtype, or rank");
    }
    Ok(())
}

fn ensure_mul1_marker(mul1: &Glm53Exl3DeviceTensor) -> Result<()> {
    let valid_scalar = mul1.ptr != DevicePtr::NULL
        && mul1.shape.is_empty()
        && ((mul1.dtype == Glm53Exl3Dtype::I32 && mul1.byte_len == 4)
            || (mul1.dtype == Glm53Exl3Dtype::F16 && mul1.byte_len == 2));
    ensure!(
        valid_scalar,
        "GLM EXL3 mul1 marker must be a scalar i32 (4 bytes) or f16 (2 bytes)"
    );
    Ok(())
}

fn only_dimension(tensor: &Glm53Exl3DeviceTensor, suffix: &str) -> Result<u64> {
    let dimension = *tensor
        .shape
        .first()
        .with_context(|| format!("GLM EXL3 {suffix} dimension is missing"))?;
    ensure!(
        dimension != 0,
        "GLM EXL3 {suffix} dimension must be nonzero"
    );
    Ok(dimension)
}

fn buffer(tensor: &Glm53Exl3DeviceTensor) -> Glm53Exl3Buffer {
    Glm53Exl3Buffer {
        ptr: tensor.ptr,
        bytes: tensor.byte_len,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(ptr: u64, shape: &[u64], dtype: Glm53Exl3Dtype) -> Glm53Exl3DeviceTensor {
        let elements = shape.iter().copied().product::<u64>();
        Glm53Exl3DeviceTensor {
            ptr: DevicePtr(ptr),
            shape: shape.to_vec(),
            dtype,
            byte_len: usize::try_from(elements * dtype.byte_size()).unwrap(),
            shard: 0,
        }
    }

    fn valid_parts() -> [Glm53Exl3DeviceTensor; 4] {
        [
            tensor(1, &[256, 1536, 64], Glm53Exl3Dtype::I16),
            tensor(2, &[4096], Glm53Exl3Dtype::F16),
            tensor(3, &[24576], Glm53Exl3Dtype::F16),
            tensor(4, &[], Glm53Exl3Dtype::I32),
        ]
    }

    #[test]
    fn exact_qkv_quartet_binds_to_k4_projection() {
        let parts = valid_parts();
        let linear = bind_parts(
            "model.language_model.layers.0.self_attn.qkv_proj",
            Some(&parts[0]),
            Some(&parts[1]),
            Some(&parts[2]),
            Some(&parts[3]),
        )
        .unwrap();
        assert_eq!(
            (linear.size_k(), linear.size_n(), linear.bits()),
            (4096, 24576, 4)
        );
        assert_eq!(linear.trellis.bytes, 50_331_648);
    }

    #[test]
    fn missing_or_mistyped_quartet_fails_closed() {
        let mut parts = valid_parts();
        assert!(
            bind_parts(
                "qkv",
                None,
                Some(&parts[1]),
                Some(&parts[2]),
                Some(&parts[3])
            )
            .is_err()
        );
        parts[3].dtype = Glm53Exl3Dtype::F32;
        assert!(
            bind_parts(
                "qkv",
                Some(&parts[0]),
                Some(&parts[1]),
                Some(&parts[2]),
                Some(&parts[3]),
            )
            .is_err()
        );
    }

    #[test]
    fn inconsistent_trellis_geometry_fails_closed() {
        let mut parts = valid_parts();
        parts[0].shape[1] -= 1;
        assert!(
            bind_parts(
                "qkv",
                Some(&parts[0]),
                Some(&parts[1]),
                Some(&parts[2]),
                Some(&parts[3]),
            )
            .is_err()
        );
    }

    #[test]
    fn k6_and_mul1_f16_dense_quartet_binds_and_rejects_bad_mul1_extent() {
        let trellis = tensor(1, &[256, 256, 96], Glm53Exl3Dtype::I16);
        let suh = tensor(2, &[4096], Glm53Exl3Dtype::F16);
        let svh = tensor(3, &[4096], Glm53Exl3Dtype::F16);
        let mul1_f16 = tensor(4, &[], Glm53Exl3Dtype::F16);
        let linear = bind_parts(
            "model.language_model.layers.0.mlp.down_proj",
            Some(&trellis),
            Some(&suh),
            Some(&svh),
            Some(&mul1_f16),
        )
        .unwrap();
        assert_eq!(
            (linear.size_k(), linear.size_n(), linear.bits()),
            (4096, 4096, 6)
        );
        assert_eq!(linear.trellis.bytes, 4096 * 4096 * 6 / 8);

        let mut bad_mul1 = mul1_f16;
        bad_mul1.byte_len = 4;
        assert!(
            bind_parts(
                "down_proj",
                Some(&trellis),
                Some(&suh),
                Some(&svh),
                Some(&bad_mul1),
            )
            .is_err()
        );
    }
}
