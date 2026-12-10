// SPDX-License-Identifier: AGPL-3.0-only

//! Load-time hybrid OCP `MXFP8` + Hadamard-128 `NVFP4` quantization for `GLM-5.3-DFlash2`.
//!
//! Compresses the 26 large BF16 drafter projections (`fc` + `5` layers x `{q_proj, o_proj,
//! gate_proj, up_proj, down_proj}`, `1,920 MiB`) into a single device slab and immediately
//! frees the original BF16 allocations. By default (`Hybrid`), context fusion `fc` and attention
//! `{q_proj, o_proj}` stay in OCP `MXFP8` (`~40 dB`) while the 15 MLP matrices use Hadamard-128
//! `NVFP4` (`~656 MiB` total, reclaiming `~1,264 MiB` UMA and trimming draft latency).
//! `ATLAS_GLM53_DFLASH2_BF16_MLP=1|mxfp8|nvfp4` selects full BF16, full `MXFP8`, or full `NVFP4`.

use std::collections::BTreeSet;

use anyhow::{Context, Result};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use crate::layers::ops::Glm53Exl3Buffer;
use crate::weight_loader::{
    Glm53Dflash2Weights, Glm53Exl3Linear, Glm53NativeMxfp8Linear, Glm53NativeNvfp4Linear,
};
use crate::weight_map::DenseWeight;

use super::{HIDDEN, INTERMEDIATE, dense};

const FQ4_GAUGE_MODULE: &str = "fq4_gauge_moe";
const ALIGNMENT: usize = 256;
const SCRATCH_MAX_ROWS: u32 = 128;
const FC_INNER: u32 = 5 * HIDDEN;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dflash2QuantMode {
    Hybrid,
    FullMxfp8,
    FullNvfp4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjFormat {
    Mxfp8,
    Nvfp4,
}

impl Dflash2QuantMode {
    const fn attn_format(self) -> ProjFormat {
        match self {
            Self::Hybrid | Self::FullMxfp8 => ProjFormat::Mxfp8,
            Self::FullNvfp4 => ProjFormat::Nvfp4,
        }
    }

    const fn mlp_format(self) -> ProjFormat {
        match self {
            Self::FullMxfp8 => ProjFormat::Mxfp8,
            Self::Hybrid | Self::FullNvfp4 => ProjFormat::Nvfp4,
        }
    }

    const fn uses_mxfp8(self) -> bool {
        matches!(self, Self::Hybrid | Self::FullMxfp8)
    }

    const fn uses_nvfp4(self) -> bool {
        matches!(self, Self::Hybrid | Self::FullNvfp4)
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Hybrid => "Hybrid MXFP8-Attn + Hadamard-128 NVFP4-MLP",
            Self::FullMxfp8 => "OCP MXFP8",
            Self::FullNvfp4 => "Hadamard-128 NVFP4",
        }
    }
}

struct LayerQuantWeights {
    q_proj: Glm53Exl3Linear,
    o_proj: Glm53Exl3Linear,
    gate_proj: Glm53Exl3Linear,
    up_proj: Glm53Exl3Linear,
    down_proj: Glm53Exl3Linear,
}

pub(super) struct Dflash2Nvfp4Mlp {
    inner: Option<Dflash2QuantMlpInner>,
}

struct Dflash2QuantMlpInner {
    slab: DevicePtr,
    fc: Glm53Exl3Linear,
    layers: Vec<LayerQuantWeights>,
    reclaimed_store_ptrs: BTreeSet<u64>,
}

fn launch_quant_linear(
    linear: &Glm53Exl3Linear,
    gpu: &dyn GpuBackend,
    rows: u32,
    input: DevicePtr,
    output: DevicePtr,
    stream: u64,
) -> Result<()> {
    if linear.native_mxfp8().is_some() {
        linear.launch_native_mxfp8(gpu, rows, input, output, stream)
    } else {
        linear.launch_native_nvfp4(gpu, rows, input, output, stream)
    }
}

impl Dflash2Nvfp4Mlp {
    pub(super) fn load(gpu: &dyn GpuBackend, weights: &Glm53Dflash2Weights) -> Result<Self> {
        let mode = match std::env::var("ATLAS_GLM53_DFLASH2_BF16_MLP")
            .ok()
            .as_deref()
        {
            Some("1") => return Ok(Self { inner: None }),
            Some("mxfp8") => Dflash2QuantMode::FullMxfp8,
            Some("nvfp4") => Dflash2QuantMode::FullNvfp4,
            Some("hybrid") | None | Some("") => Dflash2QuantMode::Hybrid,
            Some(_) => Dflash2QuantMode::Hybrid,
        };

        let mxfp8_kernels = if mode.uses_mxfp8() {
            let Ok(k) = gpu.kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_quant_mxfp8_128x4_sm121")
            else {
                return Ok(Self { inner: None });
            };
            let g1 = gpu
                .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_mxfp8_gemv_m1_sm121")
                .ok();
            let g5 = gpu
                .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_mxfp8_gemv_m5_sm121")
                .ok();
            let g8 = gpu
                .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_mxfp8_gemv_m8_sm121")
                .ok();
            Some((k, g1, g5, g8))
        } else {
            None
        };
        let nvfp4_kernels = if mode.uses_nvfp4() {
            let Ok(rot_k) = gpu.kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_rot_amax_sm121") else {
                return Ok(Self { inner: None });
            };
            let Ok(quant_k) = gpu.kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_quant_128x4_sm121")
            else {
                return Ok(Self { inner: None });
            };
            let rot_f16 = gpu
                .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_rot_f16_sm121")
                .ok();
            let g1 = gpu
                .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_nvfp4_gemv_m1_sm121")
                .ok();
            let g5 = gpu
                .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_nvfp4_gemv_m5_sm121")
                .ok();
            let g8 = gpu
                .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_nvfp4_gemv_m8_sm121")
                .ok();
            Some((rot_k, quant_k, rot_f16, g1, g5, g8))
        } else {
            None
        };

        let num_layers = weights.layers.len();
        let attn_fmt = mode.attn_format();
        let mlp_fmt = mode.mlp_format();
        let layer_specs = [
            (HIDDEN, HIDDEN, attn_fmt),
            (HIDDEN, HIDDEN, attn_fmt),
            (INTERMEDIATE, HIDDEN, mlp_fmt),
            (INTERMEDIATE, HIDDEN, mlp_fmt),
            (HIDDEN, INTERMEDIATE, mlp_fmt),
        ];

        let mut total_bytes: usize = 0;
        let mut max_nvfp4_elems: usize = 0;
        let mut max_nvfp4_k: u32 = 0;
        let mut max_mxfp8_k: u32 = 0;
        let mut add_spec = |size_n: u32, size_k: u32, fmt: ProjFormat| -> Result<()> {
            let (weight_bytes, scale_bytes) = match fmt {
                ProjFormat::Mxfp8 => {
                    max_mxfp8_k = max_mxfp8_k.max(size_k);
                    let e4m3 = usize::try_from(size_n)? * usize::try_from(size_k)?;
                    let sc = spark_runtime::cublaslt::block_scale_padded_bytes(
                        size_n,
                        size_k,
                        spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
                    );
                    (e4m3, sc)
                }
                ProjFormat::Nvfp4 => {
                    max_nvfp4_k = max_nvfp4_k.max(size_k);
                    max_nvfp4_elems =
                        max_nvfp4_elems.max(usize::try_from(size_n)? * usize::try_from(size_k)?);
                    let e2m1 = (usize::try_from(size_n)? * usize::try_from(size_k)?) / 2;
                    let sc = spark_runtime::cublaslt::block_scale_padded_bytes(
                        size_n,
                        size_k,
                        spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
                    );
                    (e2m1, sc)
                }
            };
            total_bytes = total_bytes
                .next_multiple_of(ALIGNMENT)
                .checked_add(weight_bytes)
                .context("GLM DFlash2 slab overflow")?;
            total_bytes = total_bytes
                .next_multiple_of(ALIGNMENT)
                .checked_add(scale_bytes)
                .context("GLM DFlash2 slab overflow")?;
            Ok(())
        };

        add_spec(HIDDEN, FC_INNER, attn_fmt)?;
        for _ in 0..num_layers {
            for &(size_n, size_k, fmt) in &layer_specs {
                add_spec(size_n, size_k, fmt)?;
            }
        }

        let mut scratch_cursor = total_bytes;
        let mxfp8_scratch_layout = if mode.uses_mxfp8() {
            let e4m3_bytes = usize::try_from(SCRATCH_MAX_ROWS)? * usize::try_from(max_mxfp8_k)?;
            let scale_bytes = spark_runtime::cublaslt::block_scale_padded_bytes(
                SCRATCH_MAX_ROWS,
                max_mxfp8_k,
                spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
            );
            let e4m3_off = scratch_cursor.next_multiple_of(ALIGNMENT);
            let scale_off = (e4m3_off + e4m3_bytes).next_multiple_of(ALIGNMENT);
            scratch_cursor = scale_off + scale_bytes;
            Some((e4m3_off, e4m3_bytes, scale_off, scale_bytes))
        } else {
            None
        };

        let nvfp4_scratch_layout = if mode.uses_nvfp4() {
            let rot_bytes = usize::try_from(SCRATCH_MAX_ROWS)? * usize::try_from(max_nvfp4_k)? * 2;
            let pack_bytes =
                (usize::try_from(SCRATCH_MAX_ROWS)? * usize::try_from(max_nvfp4_k)?) / 2;
            let scale_bytes = spark_runtime::cublaslt::block_scale_padded_bytes(
                SCRATCH_MAX_ROWS,
                max_nvfp4_k,
                spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
            );
            let rot_off = scratch_cursor.next_multiple_of(ALIGNMENT);
            let pack_off = (rot_off + rot_bytes).next_multiple_of(ALIGNMENT);
            let scale_off = (pack_off + pack_bytes).next_multiple_of(ALIGNMENT);
            let scalars_off = (scale_off + scale_bytes).next_multiple_of(ALIGNMENT);
            scratch_cursor = scalars_off + ALIGNMENT;
            Some((
                rot_off,
                rot_bytes,
                pack_off,
                pack_bytes,
                scale_off,
                scale_bytes,
                scalars_off,
            ))
        } else {
            None
        };

        let alloc_bytes = scratch_cursor.max(ALIGNMENT);
        let slab = gpu
            .alloc(alloc_bytes)
            .context("allocating GLM DFlash2 quantized slab")?;
        if let Err(err) = gpu.memset(slab, 0, alloc_bytes) {
            let _ = gpu.free(slab);
            return Err(err);
        }

        let tmp_rot = if mode.uses_nvfp4() {
            match gpu.alloc((max_nvfp4_elems * 2).max(ALIGNMENT)) {
                Ok(ptr) => Some(ptr),
                Err(err) => {
                    let _ = gpu.free(slab);
                    return Err(err).context("allocating temporary DFlash2 Hadamard-128 buffer");
                }
            }
        } else {
            None
        };

        let mut cursor: usize = 0;
        let mut layers = Vec::with_capacity(num_layers);
        let mut bf16_to_reclaim: Vec<(DevicePtr, usize)> = Vec::with_capacity(1 + num_layers * 5);
        let default_stream = gpu.default_stream();

        let shared_mxfp8 =
            mxfp8_scratch_layout.map(|(e4m3_off, e4m3_bytes, scale_off, scale_bytes)| {
                let (quant_k, gemv_m1, gemv_m5, gemv_m8) =
                    mxfp8_kernels.expect("MXFP8 kernels loaded");
                SharedMxfp8Scratch {
                    slab,
                    e4m3_off,
                    e4m3_bytes,
                    scale_off,
                    scale_bytes,
                    quant_k,
                    gemv_m1,
                    gemv_m5,
                    gemv_m8,
                }
            });
        let shared_nvfp4 = nvfp4_scratch_layout.map(
            |(rot_off, rot_bytes, pack_off, pack_bytes, scale_off, scale_bytes, scalars_off)| {
                let (rot_k, quant_k, rot_f16, gemv_m1, gemv_m5, gemv_m8) =
                    nvfp4_kernels.expect("NVFP4 kernels loaded");
                SharedNvfp4Scratch {
                    slab,
                    tmp_rot: tmp_rot.expect("NVFP4 tmp_rot allocated"),
                    rot_off,
                    rot_bytes,
                    pack_off,
                    pack_bytes,
                    scale_off,
                    scale_bytes,
                    scalars_off,
                    rot_k,
                    quant_k,
                    rot_f16,
                    gemv_m1,
                    gemv_m5,
                    gemv_m8,
                }
            },
        );

        let quant_res: Result<Glm53Exl3Linear> = (|| {
            let fc = quantize_one(
                gpu,
                &mut cursor,
                attn_fmt,
                shared_mxfp8.as_ref(),
                shared_nvfp4.as_ref(),
                weights.fc.weight,
                "dflash2.fc",
                HIDDEN,
                FC_INNER,
                default_stream,
            )?;
            bf16_to_reclaim.push((
                weights.fc.weight,
                usize::try_from(HIDDEN)? * usize::try_from(FC_INNER)? * 2,
            ));

            for (layer_idx, layer) in weights.layers.iter().enumerate() {
                let q_proj = quantize_one(
                    gpu,
                    &mut cursor,
                    attn_fmt,
                    shared_mxfp8.as_ref(),
                    shared_nvfp4.as_ref(),
                    layer.q_proj.weight,
                    &format!("dflash2.layers.{layer_idx}.self_attn.q_proj"),
                    HIDDEN,
                    HIDDEN,
                    default_stream,
                )?;
                let o_proj = quantize_one(
                    gpu,
                    &mut cursor,
                    attn_fmt,
                    shared_mxfp8.as_ref(),
                    shared_nvfp4.as_ref(),
                    layer.output.weight,
                    &format!("dflash2.layers.{layer_idx}.self_attn.o_proj"),
                    HIDDEN,
                    HIDDEN,
                    default_stream,
                )?;
                let gate_proj = quantize_one(
                    gpu,
                    &mut cursor,
                    mlp_fmt,
                    shared_mxfp8.as_ref(),
                    shared_nvfp4.as_ref(),
                    layer.gate_proj.weight,
                    &format!("dflash2.layers.{layer_idx}.mlp.gate_proj"),
                    INTERMEDIATE,
                    HIDDEN,
                    default_stream,
                )?;
                let up_proj = quantize_one(
                    gpu,
                    &mut cursor,
                    mlp_fmt,
                    shared_mxfp8.as_ref(),
                    shared_nvfp4.as_ref(),
                    layer.up_proj.weight,
                    &format!("dflash2.layers.{layer_idx}.mlp.up_proj"),
                    INTERMEDIATE,
                    HIDDEN,
                    default_stream,
                )?;
                let down_proj = quantize_one(
                    gpu,
                    &mut cursor,
                    mlp_fmt,
                    shared_mxfp8.as_ref(),
                    shared_nvfp4.as_ref(),
                    layer.down_proj.weight,
                    &format!("dflash2.layers.{layer_idx}.mlp.down_proj"),
                    HIDDEN,
                    INTERMEDIATE,
                    default_stream,
                )?;
                let attn_bytes = usize::try_from(HIDDEN)? * usize::try_from(HIDDEN)? * 2;
                let mlp_bytes = usize::try_from(INTERMEDIATE)? * usize::try_from(HIDDEN)? * 2;
                bf16_to_reclaim.push((layer.q_proj.weight, attn_bytes));
                bf16_to_reclaim.push((layer.output.weight, attn_bytes));
                bf16_to_reclaim.push((layer.gate_proj.weight, mlp_bytes));
                bf16_to_reclaim.push((layer.up_proj.weight, mlp_bytes));
                bf16_to_reclaim.push((layer.down_proj.weight, mlp_bytes));
                layers.push(LayerQuantWeights {
                    q_proj,
                    o_proj,
                    gate_proj,
                    up_proj,
                    down_proj,
                });
            }
            gpu.synchronize(default_stream)?;
            Ok(fc)
        })();

        if let Some(ptr) = tmp_rot {
            let _ = gpu.synchronize(default_stream);
            let _ = gpu.free(ptr);
        }

        let fc = match quant_res {
            Ok(fc) => fc,
            Err(err) => {
                let _ = gpu.synchronize(default_stream);
                let _ = gpu.free(slab);
                return Err(err);
            }
        };

        let mut reclaimed_store_ptrs = BTreeSet::new();
        let mut reclaimed_bytes: usize = 0;
        for (ptr, bytes) in bf16_to_reclaim {
            if reclaimed_store_ptrs.insert(ptr.0) {
                gpu.free(ptr)?;
                reclaimed_bytes += bytes;
            }
        }

        tracing::info!(
            "GLM-5.3 DFlash2 projections quantized to {}: {:.1} MiB BF16 -> {:.1} MiB (saved +{:.1} MiB UMA)",
            mode.label(),
            reclaimed_bytes as f64 / (1024.0 * 1024.0),
            alloc_bytes as f64 / (1024.0 * 1024.0),
            reclaimed_bytes.saturating_sub(alloc_bytes) as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            inner: Some(Dflash2QuantMlpInner {
                slab,
                fc,
                layers,
                reclaimed_store_ptrs,
            }),
        })
    }

    pub(super) fn is_reclaimed_store_ptr(&self, ptr: u64) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|inner| inner.reclaimed_store_ptrs.contains(&ptr))
    }

    pub(super) fn free(self, gpu: &dyn GpuBackend) -> Result<()> {
        if let Some(inner) = self.inner {
            gpu.free(inner.slab)?;
        }
        Ok(())
    }

    pub(super) fn try_launch_fc(
        &self,
        gpu: &dyn GpuBackend,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<bool> {
        if let Some(inner) = &self.inner {
            launch_quant_linear(&inner.fc, gpu, rows, input, output, stream)?;
            return Ok(true);
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors dense() projection parameters"
    )]
    pub(super) fn launch_q_proj(
        &self,
        gpu: &dyn GpuBackend,
        layer_index: usize,
        fallback: &DenseWeight,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        if let Some(inner) = &self.inner {
            return launch_quant_linear(
                &inner.layers[layer_index].q_proj,
                gpu,
                rows,
                input,
                output,
                stream,
            );
        }
        dense(input, fallback.weight, output, rows, HIDDEN, HIDDEN, stream)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors dense() projection parameters"
    )]
    pub(super) fn launch_o_proj(
        &self,
        gpu: &dyn GpuBackend,
        layer_index: usize,
        fallback_weight: DevicePtr,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        if let Some(inner) = &self.inner {
            return launch_quant_linear(
                &inner.layers[layer_index].o_proj,
                gpu,
                rows,
                input,
                output,
                stream,
            );
        }
        dense(input, fallback_weight, output, rows, HIDDEN, HIDDEN, stream)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors dense() projection parameters"
    )]
    pub(super) fn launch_gate(
        &self,
        gpu: &dyn GpuBackend,
        layer_index: usize,
        fallback: &DenseWeight,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        if let Some(inner) = &self.inner {
            return launch_quant_linear(
                &inner.layers[layer_index].gate_proj,
                gpu,
                rows,
                input,
                output,
                stream,
            );
        }
        dense(
            input,
            fallback.weight,
            output,
            rows,
            INTERMEDIATE,
            HIDDEN,
            stream,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors dense() projection parameters"
    )]
    pub(super) fn launch_up(
        &self,
        gpu: &dyn GpuBackend,
        layer_index: usize,
        fallback: &DenseWeight,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        if let Some(inner) = &self.inner {
            return launch_quant_linear(
                &inner.layers[layer_index].up_proj,
                gpu,
                rows,
                input,
                output,
                stream,
            );
        }
        dense(
            input,
            fallback.weight,
            output,
            rows,
            INTERMEDIATE,
            HIDDEN,
            stream,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors dense() projection parameters"
    )]
    pub(super) fn launch_down(
        &self,
        gpu: &dyn GpuBackend,
        layer_index: usize,
        fallback: &DenseWeight,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        if let Some(inner) = &self.inner {
            return launch_quant_linear(
                &inner.layers[layer_index].down_proj,
                gpu,
                rows,
                input,
                output,
                stream,
            );
        }
        dense(
            input,
            fallback.weight,
            output,
            rows,
            HIDDEN,
            INTERMEDIATE,
            stream,
        )
    }
}

struct SharedMxfp8Scratch {
    slab: DevicePtr,
    e4m3_off: usize,
    e4m3_bytes: usize,
    scale_off: usize,
    scale_bytes: usize,
    quant_k: KernelHandle,
    gemv_m1: Option<KernelHandle>,
    gemv_m5: Option<KernelHandle>,
    gemv_m8: Option<KernelHandle>,
}

struct SharedNvfp4Scratch {
    slab: DevicePtr,
    tmp_rot: DevicePtr,
    rot_off: usize,
    rot_bytes: usize,
    pack_off: usize,
    pack_bytes: usize,
    scale_off: usize,
    scale_bytes: usize,
    scalars_off: usize,
    rot_k: KernelHandle,
    quant_k: KernelHandle,
    rot_f16: Option<KernelHandle>,
    gemv_m1: Option<KernelHandle>,
    gemv_m5: Option<KernelHandle>,
    gemv_m8: Option<KernelHandle>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal load-time quantizer dispatcher"
)]
fn quantize_one(
    gpu: &dyn GpuBackend,
    cursor: &mut usize,
    fmt: ProjFormat,
    mxfp8: Option<&SharedMxfp8Scratch>,
    nvfp4: Option<&SharedNvfp4Scratch>,
    src_bf16: DevicePtr,
    logical_name: &str,
    size_n: u32,
    size_k: u32,
    stream: u64,
) -> Result<Glm53Exl3Linear> {
    match fmt {
        ProjFormat::Mxfp8 => quantize_one_mxfp8(
            gpu,
            cursor,
            mxfp8.context("MXFP8 scratch missing")?,
            src_bf16,
            logical_name,
            size_n,
            size_k,
            stream,
        ),
        ProjFormat::Nvfp4 => quantize_one_nvfp4(
            gpu,
            cursor,
            nvfp4.context("NVFP4 scratch missing")?,
            src_bf16,
            logical_name,
            size_n,
            size_k,
            stream,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal load-time MXFP8 quantizer helper"
)]
fn quantize_one_mxfp8(
    gpu: &dyn GpuBackend,
    cursor: &mut usize,
    shared: &SharedMxfp8Scratch,
    src_bf16: DevicePtr,
    logical_name: &str,
    size_n: u32,
    size_k: u32,
    stream: u64,
) -> Result<Glm53Exl3Linear> {
    let e4m3_len = usize::try_from(size_n)? * usize::try_from(size_k)?;
    let sc_len = spark_runtime::cublaslt::block_scale_padded_bytes(
        size_n,
        size_k,
        spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
    );

    *cursor = (*cursor).next_multiple_of(ALIGNMENT);
    let e4m3_ptr = DevicePtr(shared.slab.0 + *cursor as u64);
    *cursor += e4m3_len;

    *cursor = (*cursor).next_multiple_of(ALIGNMENT);
    let sc_ptr = DevicePtr(shared.slab.0 + *cursor as u64);
    *cursor += sc_len;

    let grid = [size_k / 128, size_n.div_ceil(4), 1];
    KernelLaunch::new(gpu, shared.quant_k)
        .grid(grid)
        .block([128, 1, 1])
        .arg_ptr(src_bf16)
        .arg_ptr(e4m3_ptr)
        .arg_ptr(sc_ptr)
        .arg_u32(size_n)
        .arg_u32(size_k)
        .launch(stream)?;

    Glm53Exl3Linear::from_native_mxfp8(
        logical_name.to_string(),
        size_k,
        size_n,
        Glm53NativeMxfp8Linear {
            weight_e4m3: Glm53Exl3Buffer {
                ptr: e4m3_ptr,
                bytes: e4m3_len,
            },
            weight_scale_128x4: Glm53Exl3Buffer {
                ptr: sc_ptr,
                bytes: sc_len,
            },
            scratch_e4m3: Glm53Exl3Buffer {
                ptr: DevicePtr(shared.slab.0 + shared.e4m3_off as u64),
                bytes: shared.e4m3_bytes,
            },
            scratch_scale_128x4: Glm53Exl3Buffer {
                ptr: DevicePtr(shared.slab.0 + shared.scale_off as u64),
                bytes: shared.scale_bytes,
            },
            scratch_max_rows: SCRATCH_MAX_ROWS,
            quant_128x4_kernel: shared.quant_k,
            gemv_m1_kernel: shared.gemv_m1,
            gemv_m5_kernel: shared.gemv_m5,
            gemv_m8_kernel: shared.gemv_m8,
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal load-time NVFP4 quantizer helper"
)]
fn quantize_one_nvfp4(
    gpu: &dyn GpuBackend,
    cursor: &mut usize,
    shared: &SharedNvfp4Scratch,
    src_bf16: DevicePtr,
    logical_name: &str,
    size_n: u32,
    size_k: u32,
    stream: u64,
) -> Result<Glm53Exl3Linear> {
    let e2m1_len = (usize::try_from(size_n)? * usize::try_from(size_k)?) / 2;
    let sc_len = spark_runtime::cublaslt::block_scale_padded_bytes(
        size_n,
        size_k,
        spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
    );

    *cursor = (*cursor).next_multiple_of(ALIGNMENT);
    let e2m1_ptr = DevicePtr(shared.slab.0 + *cursor as u64);
    *cursor += e2m1_len;

    *cursor = (*cursor).next_multiple_of(ALIGNMENT);
    let sc_ptr = DevicePtr(shared.slab.0 + *cursor as u64);
    *cursor += sc_len;

    let d_amax = DevicePtr(shared.slab.0 + shared.scalars_off as u64);
    let d_alpha = DevicePtr(d_amax.0 + 4);
    gpu.memset_u32_async(d_amax, 0, 1, stream)?;

    let grid = [size_k / 128, size_n.div_ceil(4), 1];
    KernelLaunch::new(gpu, shared.rot_k)
        .grid(grid)
        .block([128, 1, 1])
        .arg_ptr(src_bf16)
        .arg_ptr(shared.tmp_rot)
        .arg_ptr(d_amax)
        .arg_u32(size_n)
        .arg_u32(size_k)
        .launch(stream)?;

    KernelLaunch::new(gpu, shared.quant_k)
        .grid(grid)
        .block([128, 1, 1])
        .arg_ptr(shared.tmp_rot)
        .arg_ptr(d_amax)
        .arg_ptr(e2m1_ptr)
        .arg_ptr(sc_ptr)
        .arg_ptr(d_alpha)
        .arg_f32(1.0f32)
        .arg_u32(size_n)
        .arg_u32(size_k)
        .launch(stream)?;

    let mut s2_bytes = [0u8; 4];
    gpu.copy_d2h_on_stream(d_alpha, &mut s2_bytes, stream)?;
    let weight_s2_bits = u32::from_le_bytes(s2_bytes);

    Ok(Glm53Exl3Linear::from_native_nvfp4(
        logical_name.to_string(),
        size_k,
        size_n,
        Glm53NativeNvfp4Linear {
            weight_e2m1: Glm53Exl3Buffer {
                ptr: e2m1_ptr,
                bytes: e2m1_len,
            },
            weight_scale_128x4: Glm53Exl3Buffer {
                ptr: sc_ptr,
                bytes: sc_len,
            },
            weight_s2_bits,
            scratch_rot_bf16: Glm53Exl3Buffer {
                ptr: DevicePtr(shared.slab.0 + shared.rot_off as u64),
                bytes: shared.rot_bytes,
            },
            scratch_packed_e2m1: Glm53Exl3Buffer {
                ptr: DevicePtr(shared.slab.0 + shared.pack_off as u64),
                bytes: shared.pack_bytes,
            },
            scratch_scale_128x4: Glm53Exl3Buffer {
                ptr: DevicePtr(shared.slab.0 + shared.scale_off as u64),
                bytes: shared.scale_bytes,
            },
            scratch_scalars: Glm53Exl3Buffer {
                ptr: d_amax,
                bytes: ALIGNMENT,
            },
            scratch_max_rows: SCRATCH_MAX_ROWS,
            rot_amax_kernel: shared.rot_k,
            quant_128x4_kernel: shared.quant_k,
        },
    )?
    .with_nvfp4_gemv_kernels(
        shared.rot_f16,
        shared.gemv_m1,
        shared.gemv_m5,
        shared.gemv_m8,
    ))
}
