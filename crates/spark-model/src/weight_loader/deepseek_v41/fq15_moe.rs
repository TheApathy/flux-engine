// SPDX-License-Identifier: AGPL-3.0-only

//! 100%-UMA (`0%` pruning) Sub-2-Bit Routed MoE (`dsv41-fq15-k384` & `dsv41-e811-k384`)
//! for `DeepSeek-V4.1-Flash` (`~545B`, `384` experts) on 1× DGX Spark.
//!
//! Supports:
//! - **`dsv41-e811-k384` (Gosset `E8-11`, `1.446 bpw`, `91.52 GiB` 40L):** 2048-point 8D
//!   Gosset `E8` spherical shell lattice (`16 KB` SMEM codebook, `22 B` per 128 weights,
//!   `0%` pruning, `0%` 1-bit experts). Automatically caps resident UMA layers to preserve
//!   host headroom (`>= 10 GiB` free), pinning all `40/40` layers in UMA on a clean Spark
//!   and cleanly `pread`-staging any overflow layers on a busy host.
//! - **`dsv41-fq15-k384` (Base-3 / Sign-1b):** fixed-rate Hadamard-128 ternary + 1-bit sign.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use serde_json::Value;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::device_allocs::{DeviceAllocs, SharedGpu};
use super::fwd::V41RoutedMoe;
use super::moe::{COMBINE_MODULE, ROUTE_TOPK_FN};
use super::moe_decode::DECODE_MODULE;
use super::moe_forward::{ROUTER_EXPERTS, RouterF32, TOP_K};
use super::ops::Ops;

/// Subdirectory inside a `DeepSeek-V4.1` checkpoint holding `fq15` / `e811` shards.
pub const FQ15_PACK_SUBDIR: &str = "fq15-k384";

/// Compiled kernel module stem (`kernels/gb10/deepseek-v4.1/cb3/fq15_ternary_moe.cu`).
pub const FQ15_TERNARY_MODULE: &str = "fq15_ternary_moe";

const ROUTER_WARPS: u32 = 8;

fn moe_acts_dump_dir() -> Option<&'static std::path::PathBuf> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        std::env::var("ATLAS_DSV41_DUMP_MOE_ACTS")
            .ok()
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
    })
    .as_ref()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fq15Format {
    Base3Sign1b,
    E811,
    E812,
    E8Mixed,
    QtipL12,
    QtipWf,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProjFmt {
    E811,
    E812,
    Q2,
}

impl ProjFmt {
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "e811" => Ok(Self::E811),
            "e812" => Ok(Self::E812),
            "q2" => Ok(Self::Q2),
            other => anyhow::bail!("unknown mixed-bit projection format `{other}`"),
        }
    }

    fn blk_bytes(self) -> usize {
        match self {
            Self::E811 => 23,
            Self::E812 => 25,
            Self::Q2 => 33,
        }
    }

    fn mat_bytes(self, rows: usize, cols: usize) -> usize {
        rows * ((cols / 128) * self.blk_bytes() + 4)
    }
}

impl Fq15Format {
    fn is_e8_family(self) -> bool {
        matches!(
            self,
            Self::E811 | Self::E812 | Self::E8Mixed | Self::QtipL12 | Self::QtipWf
        )
    }

    fn is_qtip(self) -> bool {
        matches!(self, Self::QtipL12 | Self::QtipWf)
    }

    fn gate_up_smem(self, hidden: usize) -> u32 {
        match self {
            Self::E812 => (32768 + hidden * 2) as u32,
            Self::QtipL12 | Self::QtipWf => (2048 + hidden * 4) as u32,
            _ => (16384 + hidden * 4) as u32,
        }
    }

    fn down_smem(self, inter: usize) -> u32 {
        match self {
            Self::E812 => (32768 + inter * 4) as u32,
            Self::QtipL12 | Self::QtipWf => (2048 + inter * 4) as u32,
            _ => (16384 + inter * 4) as u32,
        }
    }
}

enum LayerStorage {
    /// 100% resident in GPU UMA (`expert_ptrs` points directly into GPU slab).
    Resident {
        expert_ptrs: DevicePtr,
        expert_is_b3: Option<DevicePtr>,
    },
    /// Overflow layer on NVMe (only used on busy hosts when `MemAvailable` < full pack + 10 GiB).
    NvmeFile { file: File },
}

struct LayerFq15Dev {
    bias: DevicePtr,
    bias_vl: DevicePtr,
    storage: LayerStorage,
    gu_fmt: ProjFmt,
    down_fmt: ProjFmt,
    w2_byte_offset: u64,
    expert_bytes: usize,
    qtip_bits: u8,
    blk_bytes: usize,
    vp_gain_gu: f32,
    vp_gain_down: f32,
}

struct OverflowStage {
    max_unique: usize,
    slab_dev: DevicePtr,
    pick_ptrs_dev: DevicePtr,
    host_buf: Vec<u8>,
}

/// Per-bit-rate V2/V3 kernel handles for QTIP-L12 (`2`, `3`, or `4` bits/pair).
#[derive(Clone, Copy)]
struct QtipRateKernels {
    gate_up_v2: KernelHandle,
    down_v2: KernelHandle,
    tc16_gate_up: KernelHandle,
    tc16_down: KernelHandle,
    tc64_gate_up: KernelHandle,
    tc64_down: KernelHandle,
}

/// Precomputed `LUT4096` + V2/V3 turbo kernels and GPU scratch buffers for `QtipL12` / `QtipWf`.
struct QtipTurbo {
    lut4096_dev: DevicePtr,
    sum_down_f32: KernelHandle,
    build_tiles_16: KernelHandle,
    build_tiles_64: KernelHandle,
    r3: QtipRateKernels,
    r2: Option<QtipRateKernels>,
    r4: Option<QtipRateKernels>,
    down_picks_dev: DevicePtr,
    sorted_picks_dev: DevicePtr,
    tc_tiles_dev: DevicePtr,
}

impl QtipTurbo {
    fn rate(&self, bits: u8) -> Result<&QtipRateKernels> {
        match bits {
            2 => self.r2.as_ref().context("missing 2-bit QTIP kernels"),
            3 => Ok(&self.r3),
            4 => self.r4.as_ref().context("missing 4-bit QTIP kernels"),
            other => anyhow::bail!("unsupported QTIP bit-rate {other}"),
        }
    }
}

pub struct Fq15RoutedMoe {
    gpu: SharedGpu,
    format: Fq15Format,
    graph_compatible: bool,
    router_bf16: KernelHandle,
    router_f32: KernelHandle,
    route_topk: KernelHandle,
    fwht_bf16: KernelHandle,
    fwht_f32: KernelHandle,
    gate_up_b3: Option<KernelHandle>,
    down_b3: Option<KernelHandle>,
    gate_up_e811: Option<KernelHandle>,
    down_e811: Option<KernelHandle>,
    gate_up_e812: Option<KernelHandle>,
    down_e812_off: Option<KernelHandle>,
    gate_up_q2: Option<KernelHandle>,
    down_q2: Option<KernelHandle>,
    qtip_turbo: Option<QtipTurbo>,
    codebook_e811: Option<DevicePtr>,
    codebook_e812: Option<DevicePtr>,
    routers: Vec<RouterF32>,
    layers: Vec<LayerFq15Dev>,
    overflow: Option<Mutex<OverflowStage>>,
    all_mask: DevicePtr,
    logits_dev: DevicePtr,
    image_dev: DevicePtr,
    route_idx_dev: DevicePtr,
    route_w_dev: DevicePtr,
    x_rot_dev: DevicePtr,
    h_buf_dev: DevicePtr,
    hidden: usize,
    inter: usize,
    max_t: usize,
    swiglu_limit: f32,
    route_scale: f32,
    _allocs: DeviceAllocs,
}

/// Scales the trailing FP32 `row_max` vectors of `w1`, `w3` (`gain_gu`) and `w2` (`gain_down`)
/// inside a packed uniform E8/QTIP expert (variance-preserving / signal-unbiased amplitude restoration).
fn scale_e8_expert_row_max(
    expert: &mut [u8],
    hidden: usize,
    inter: usize,
    blk_bytes: usize,
    gain_gu: f32,
    gain_down: f32,
) {
    let w13_data = inter * (hidden / 128) * blk_bytes;
    let w13_rsc = inter * 4;
    let w13_mat = w13_data + w13_rsc;
    let w2_data = hidden * (inter / 128) * blk_bytes;
    let w2_rsc = hidden * 4;
    for (start, len, gain) in [
        (w13_data, w13_rsc, gain_gu),
        (w13_mat + w13_data, w13_rsc, gain_gu),
        (2 * w13_mat + w2_data, w2_rsc, gain_down),
    ] {
        if (gain - 1.0).abs() <= 1e-6 {
            continue;
        }
        for chunk in expert[start..start + len].chunks_exact_mut(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * gain;
            chunk.copy_from_slice(&v.to_le_bytes());
        }
    }
}

fn drop_page_cache(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        // SAFETY: `file` is an open fd; POSIX_FADV_DONTNEED = 4 drops clean cache pages.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), 0, 0, 4);
        }
    }
}

fn read_layer_no_page_cache(path: &Path) -> Result<Vec<u8>> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let len = file.metadata()?.len() as usize;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    drop_page_cache(&file);
    Ok(buf)
}

fn mem_available_gib() -> f64 {
    let Ok(raw) = fs::read_to_string("/proc/meminfo") else {
        return 100.0;
    };
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<f64>()
        {
            return kb / (1024.0 * 1024.0);
        }
    }
    100.0
}

fn upload_bytes(
    allocs: &mut DeviceAllocs,
    gpu: &dyn GpuBackend,
    bytes: &[u8],
) -> Result<DevicePtr> {
    let p = allocs.alloc(gpu, bytes.len().max(256))?;
    gpu.copy_h2d(bytes, p)?;
    Ok(p)
}

fn expert_bytes_b3s1(hidden: usize, inter: usize, is_base3: bool) -> usize {
    let b_per_blk = if is_base3 { 26usize } else { 16usize };
    let h_blk = hidden / 128;
    let i_blk = inter / 128;
    let w13 = inter * (h_blk * (b_per_blk + 1) + 4);
    let w2 = hidden * (i_blk * (b_per_blk + 1) + 4);
    2 * w13 + w2
}

fn expert_bytes_e8(hidden: usize, inter: usize, blk_bytes: usize) -> usize {
    let h_blk = hidden / 128;
    let i_blk = inter / 128;
    let w13 = inter * (h_blk * blk_bytes + 4);
    let w2 = hidden * (i_blk * blk_bytes + 4);
    2 * w13 + w2
}

impl Fq15RoutedMoe {
    /// Whether all layers are UMA-resident (zero host syncs -> CUDA-graph capture safe).
    #[must_use]
    pub fn is_graph_compatible(&self) -> bool {
        self.graph_compatible
    }

    /// Load `fq15_dir` (`dsv41-e811-k384` or `dsv41-fq15-k384`) into GPU UMA.
    ///
    /// # Errors
    /// Returns an error if the manifest, layer files, kernels, or GPU allocations fail.
    pub fn load(
        shared: SharedGpu,
        config: &ModelConfig,
        fq15_dir: &Path,
        routers: Vec<(usize, RouterF32)>,
        max_t: usize,
        swiglu_limit: f32,
        route_scale: f32,
    ) -> Result<Self> {
        let manifest_raw = fs::read_to_string(fq15_dir.join("manifest.json"))
            .with_context(|| format!("reading {}/manifest.json", fq15_dir.display()))?;
        let manifest: Value = serde_json::from_str(&manifest_raw)?;
        let fmt_str = manifest
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let format = match fmt_str {
            "dsv41-fq15-k384" => Fq15Format::Base3Sign1b,
            "dsv41-e811-k384" => Fq15Format::E811,
            "dsv41-e812-k384" => Fq15Format::E812,
            "dsv41-e8m-k384" => Fq15Format::E8Mixed,
            "dsv41-qtip12-k384" => Fq15Format::QtipL12,
            "dsv41-qtipwf-k384" => Fq15Format::QtipWf,
            other => anyhow::bail!(
                "unexpected fq15 manifest format `{other}` (expected `dsv41-qtipwf-k384`, `dsv41-qtip12-k384`, `dsv41-e8m-k384`, `dsv41-e812-k384`, `dsv41-e811-k384`, or `dsv41-fq15-k384`)"
            ),
        };

        let hidden = config.hidden_size;
        let inter = if config.moe_intermediate_size > 0 {
            config.moe_intermediate_size
        } else {
            2304
        };
        let num_layers = config.num_hidden_layers;
        ensure!(
            routers.len() == num_layers,
            "router count {} != num_layers {num_layers}",
            routers.len()
        );

        let gpu: &dyn GpuBackend = shared.as_ref();
        let router_bf16 = gpu.kernel(DECODE_MODULE, "dsv41_router_logits_decode_bf16w")?;
        let router_f32 = gpu.kernel(DECODE_MODULE, "dsv41_router_logits_decode")?;
        let route_topk = gpu.kernel(COMBINE_MODULE, ROUTE_TOPK_FN)?;
        let fwht_bf16 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_fwht128_bf16_batched_sm121")?;
        let fwht_f32 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_fwht128_f32_batched_sm121")?;

        let (
            gate_up_b3,
            down_b3,
            gate_up_e811,
            down_e811,
            gate_up_e812,
            down_e812_off,
            gate_up_q2,
            down_q2,
        ) = match format {
            Fq15Format::Base3Sign1b => (
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_gate_up_swiglu_sm121")?),
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_down_combine_bf16_sm121")?),
                None,
                None,
                None,
                None,
                None,
                None,
            ),
            Fq15Format::E811 => (
                None,
                None,
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_e8_11_gate_up_swiglu_sm121")?),
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_e8_11_down_combine_bf16_sm121")?),
                None,
                None,
                None,
                None,
            ),
            Fq15Format::E812 => (
                None,
                None,
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_e8_12_gate_up_swiglu_sm121")?),
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_e8_12_down_combine_bf16_sm121")?),
                None,
                None,
                None,
                None,
            ),
            Fq15Format::E8Mixed => (
                None,
                None,
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_e8_11_gate_up_swiglu_sm121")?),
                None,
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_e8_12_gate_up_swiglu_sm121")?),
                Some(gpu.kernel(
                    FQ15_TERNARY_MODULE,
                    "fq15_e8_12_down_combine_off_bf16_sm121",
                )?),
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_q2_gate_up_swiglu_sm121")?),
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_q2_down_combine_bf16_sm121")?),
            ),
            Fq15Format::QtipL12 | Fq15Format::QtipWf => (
                None,
                None,
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_l12_gate_up_swiglu_sm121")?),
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_l12_down_combine_bf16_sm121")?),
                None,
                None,
                None,
                None,
            ),
        };
        let mut allocs = DeviceAllocs::owned(shared.clone());

        let (codebook_e811, codebook_e812) = match format {
            Fq15Format::E811 => {
                let cb_bytes =
                    fs::read(fq15_dir.join("e8_11_codebook_2x.bin")).with_context(|| {
                        format!("reading {}/e8_11_codebook_2x.bin", fq15_dir.display())
                    })?;
                ensure!(
                    cb_bytes.len() == 2048 * 8,
                    "e8_11_codebook_2x.bin size mismatch"
                );
                let p = allocs.alloc(gpu, cb_bytes.len())?;
                gpu.copy_h2d(&cb_bytes, p)?;
                (Some(p), None)
            }
            Fq15Format::E812 => {
                let cb_bytes =
                    fs::read(fq15_dir.join("e8_12_codebook_2x.bin")).with_context(|| {
                        format!("reading {}/e8_12_codebook_2x.bin", fq15_dir.display())
                    })?;
                ensure!(
                    cb_bytes.len() == 4096 * 8,
                    "e8_12_codebook_2x.bin size mismatch"
                );
                let p = allocs.alloc(gpu, cb_bytes.len())?;
                gpu.copy_h2d(&cb_bytes, p)?;
                (Some(p), Some(p))
            }
            Fq15Format::E8Mixed => {
                let cb11 = fs::read(fq15_dir.join("e8_11_codebook_2x.bin")).with_context(|| {
                    format!("reading {}/e8_11_codebook_2x.bin", fq15_dir.display())
                })?;
                ensure!(
                    cb11.len() == 2048 * 8,
                    "e8_11_codebook_2x.bin size mismatch"
                );
                let p11 = allocs.alloc(gpu, cb11.len())?;
                gpu.copy_h2d(&cb11, p11)?;
                let cb12 = fs::read(fq15_dir.join("e8_12_codebook_2x.bin")).with_context(|| {
                    format!("reading {}/e8_12_codebook_2x.bin", fq15_dir.display())
                })?;
                ensure!(
                    cb12.len() == 4096 * 8,
                    "e8_12_codebook_2x.bin size mismatch"
                );
                let p12 = allocs.alloc(gpu, cb12.len())?;
                gpu.copy_h2d(&cb12, p12)?;
                (Some(p11), Some(p12))
            }
            Fq15Format::QtipL12 | Fq15Format::QtipWf => {
                let lut = fs::read(fq15_dir.join("qtip_lut256_f16.bin")).with_context(|| {
                    format!("reading {}/qtip_lut256_f16.bin", fq15_dir.display())
                })?;
                ensure!(lut.len() == 256 * 4, "qtip_lut256_f16.bin size mismatch");
                let p = allocs.alloc(gpu, lut.len())?;
                gpu.copy_h2d(&lut, p)?;
                (Some(p), None)
            }
            Fq15Format::Base3Sign1b => (None, None),
        };

        let layer_qtip_bits: Vec<u8> = if format == Fq15Format::QtipWf {
            let arr = manifest
                .get("layer_bits")
                .and_then(Value::as_array)
                .context("missing layer_bits in dsv41-qtipwf-k384 manifest")?;
            ensure!(
                arr.len() == num_layers,
                "layer_bits len {} != {num_layers}",
                arr.len()
            );
            arr.iter()
                .map(|v| {
                    let b = v.as_u64().context("non-integer layer_bits entry")? as u8;
                    ensure!(
                        matches!(b, 2..=4),
                        "unsupported layer_bits value {b} (expected 2, 3, or 4)"
                    );
                    Ok(b)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![3u8; num_layers]
        };

        let layer_recipes: Vec<(ProjFmt, ProjFmt)> = if format == Fq15Format::E8Mixed {
            let arr = manifest
                .get("layer_recipes")
                .and_then(Value::as_array)
                .context("missing layer_recipes in dsv41-e8m-k384 manifest")?;
            ensure!(
                arr.len() == num_layers,
                "layer_recipes len {} != {num_layers}",
                arr.len()
            );
            arr.iter()
                .map(|v| {
                    let gu =
                        ProjFmt::from_str(v.get("gu").and_then(Value::as_str).unwrap_or_default())?;
                    let down = ProjFmt::from_str(
                        v.get("down").and_then(Value::as_str).unwrap_or_default(),
                    )?;
                    Ok((gu, down))
                })
                .collect::<Result<Vec<_>>>()?
        } else if matches!(
            format,
            Fq15Format::E812 | Fq15Format::QtipL12 | Fq15Format::QtipWf
        ) {
            vec![(ProjFmt::E812, ProjFmt::E812); num_layers]
        } else {
            vec![(ProjFmt::E811, ProjFmt::E811); num_layers]
        };

        // Per-rate variance-preserving / signal-unbiased scale restoration:
        //   2-bit (1.071 bpw, 5.61 dB): default 1.16 (ATLAS_DSV41_VP2_GAIN)
        //   3-bit (1.571 bpw, 8.44 dB): default 1.12 (ATLAS_DSV41_VP_GAIN)
        //   4-bit (2.071 bpw, 11.27 dB): default 1.055 (ATLAS_DSV41_VP4_GAIN)
        let default_vp = if format.is_qtip() { 1.12 } else { 1.0 };
        let vp_gain_gu: f32 = std::env::var("ATLAS_DSV41_VP_GAIN")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(default_vp);
        let vp_gain_down: f32 = std::env::var("ATLAS_DSV41_VP_DOWN_GAIN")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(vp_gain_gu);
        let vp2_gain: f32 = std::env::var("ATLAS_DSV41_VP2_GAIN")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(1.16);
        let vp4_gain: f32 = std::env::var("ATLAS_DSV41_VP4_GAIN")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(1.055);

        let e8_blk_bytes = if matches!(format, Fq15Format::E812 | Fq15Format::QtipL12) {
            25
        } else {
            23
        };
        let layer_blk_bytes = |l: usize| -> usize {
            if format == Fq15Format::QtipWf {
                match layer_qtip_bits[l] {
                    2 => 17,
                    4 => 33,
                    _ => 25,
                }
            } else {
                e8_blk_bytes
            }
        };
        let layer_exp_sz = |l: usize| -> usize {
            if format == Fq15Format::E8Mixed {
                let (gu, down) = layer_recipes[l];
                2 * gu.mat_bytes(inter, hidden) + down.mat_bytes(hidden, inter)
            } else if format == Fq15Format::QtipWf {
                expert_bytes_e8(hidden, inter, layer_blk_bytes(l))
            } else {
                expert_bytes_e8(hidden, inter, e8_blk_bytes)
            }
        };
        let e811_exp_sz = (0..num_layers)
            .map(layer_exp_sz)
            .max()
            .unwrap_or_else(|| expert_bytes_e8(hidden, inter, 25));

        // Determine how many layers safely fit in UMA leaving >= 10.5 GiB headroom (for KV + OS + earlyoom)
        let resident_limit = if format.is_e8_family() {
            if let Ok(raw) = std::env::var("ATLAS_DSV41_E811_MAX_UMA_LAYERS")
                && let Ok(v) = raw.trim().parse::<usize>()
            {
                v.min(num_layers)
            } else {
                let avail = mem_available_gib();
                let headroom = 10.5;
                let budget = (avail - headroom).max(0.0);
                let mut acc_gib = 0.0;
                let mut count = 0usize;
                for l in 0..num_layers {
                    let lg =
                        ((layer_exp_sz(l) * ROUTER_EXPERTS) as f64) / (1024.0 * 1024.0 * 1024.0);
                    if acc_gib + lg <= budget {
                        acc_gib += lg;
                        count += 1;
                    } else {
                        break;
                    }
                }
                count
            }
        } else {
            num_layers
        };

        let n_base3 = if format == Fq15Format::Base3Sign1b {
            manifest
                .get("base3_experts")
                .and_then(Value::as_u64)
                .context("missing base3_experts in fq15 manifest")? as usize
        } else {
            0
        };
        let b3_sz = expert_bytes_b3s1(hidden, inter, true);
        let s1_sz = expert_bytes_b3s1(hidden, inter, false);

        let mut ordered_routers = Vec::with_capacity(num_layers);
        let mut layers = Vec::with_capacity(num_layers);
        let mut total_uma_bytes = 0u64;
        let mut nvme_layers = 0usize;

        for (l, r) in routers {
            ensure!(l == ordered_routers.len(), "routers must be in layer order");
            let b_bytes: Vec<u8> = r.bias.iter().flat_map(|x| x.to_le_bytes()).collect();
            let bvl_bytes: Vec<u8> = r.bias_vl.iter().flat_map(|x| x.to_le_bytes()).collect();
            let bias = upload_bytes(&mut allocs, gpu, &b_bytes)?;
            let bias_vl = upload_bytes(&mut allocs, gpu, &bvl_bytes)?;

            let storage = match format {
                Fq15Format::Base3Sign1b => {
                    let mut order: Vec<usize> = (0..ROUTER_EXPERTS).collect();
                    order.sort_by(|&a, &b| r.bias[b].total_cmp(&r.bias[a]).then_with(|| a.cmp(&b)));
                    let mut is_b3 = vec![0u8; ROUTER_EXPERTS];
                    for &eid in order.iter().take(n_base3) {
                        is_b3[eid] = 1;
                    }
                    let layer_path = fq15_dir.join("layers").join(format!("layer-{l:02}.fq15"));
                    let host_slab = read_layer_no_page_cache(&layer_path)?;
                    let slab_dev = allocs.alloc(gpu, host_slab.len())?;
                    gpu.copy_h2d(&host_slab, slab_dev)?;
                    total_uma_bytes += host_slab.len() as u64;

                    let mut ptrs = vec![0u64; ROUTER_EXPERTS];
                    let mut off = 0usize;
                    for eid in 0..ROUTER_EXPERTS {
                        ptrs[eid] = slab_dev.0 + (off as u64);
                        off += if is_b3[eid] != 0 { b3_sz } else { s1_sz };
                    }
                    ensure!(off == host_slab.len(), "layer {l} fq15 size mismatch");
                    let p_bytes: Vec<u8> = ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
                    LayerStorage::Resident {
                        expert_ptrs: upload_bytes(&mut allocs, gpu, &p_bytes)?,
                        expert_is_b3: Some(upload_bytes(&mut allocs, gpu, &is_b3)?),
                    }
                }
                Fq15Format::E811
                | Fq15Format::E812
                | Fq15Format::E8Mixed
                | Fq15Format::QtipL12
                | Fq15Format::QtipWf => {
                    let exp_sz = layer_exp_sz(l);
                    let l_blk = layer_blk_bytes(l);
                    let l_bits = layer_qtip_bits[l];
                    let (l_vp_gu, l_vp_dn) = if format == Fq15Format::QtipWf {
                        match l_bits {
                            2 => (vp2_gain, vp2_gain),
                            4 => (vp4_gain, vp4_gain),
                            _ => (vp_gain_gu, vp_gain_down),
                        }
                    } else {
                        (vp_gain_gu, vp_gain_down)
                    };
                    let ext = match format {
                        Fq15Format::QtipWf => match l_bits {
                            2 => "qtip2",
                            4 => "qtip4",
                            _ => "qtip12",
                        },
                        Fq15Format::QtipL12 => "qtip12",
                        Fq15Format::E8Mixed => "e8m",
                        Fq15Format::E812 => "e812",
                        _ => "e811",
                    };
                    let layer_path = fq15_dir.join("layers").join(format!("layer-{l:02}.{ext}"));
                    if l < resident_limit {
                        let mut host_slab = read_layer_no_page_cache(&layer_path)?;
                        ensure!(
                            host_slab.len() == exp_sz * ROUTER_EXPERTS,
                            "layer {l} {ext} size {} != expected {}",
                            host_slab.len(),
                            exp_sz * ROUTER_EXPERTS
                        );
                        if format != Fq15Format::E8Mixed
                            && ((l_vp_gu - 1.0).abs() > 1e-6 || (l_vp_dn - 1.0).abs() > 1e-6)
                        {
                            for eid in 0..ROUTER_EXPERTS {
                                scale_e8_expert_row_max(
                                    &mut host_slab[eid * exp_sz..(eid + 1) * exp_sz],
                                    hidden,
                                    inter,
                                    l_blk,
                                    l_vp_gu,
                                    l_vp_dn,
                                );
                            }
                        }
                        let slab_dev = allocs.alloc(gpu, host_slab.len())?;
                        gpu.copy_h2d(&host_slab, slab_dev)?;
                        total_uma_bytes += host_slab.len() as u64;

                        let ptrs: Vec<u64> = (0..ROUTER_EXPERTS)
                            .map(|eid| slab_dev.0 + ((eid * exp_sz) as u64))
                            .collect();
                        let p_bytes: Vec<u8> = ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
                        LayerStorage::Resident {
                            expert_ptrs: upload_bytes(&mut allocs, gpu, &p_bytes)?,
                            expert_is_b3: None,
                        }
                    } else {
                        let file = File::open(&layer_path)
                            .with_context(|| format!("opening {}", layer_path.display()))?;
                        nvme_layers += 1;
                        LayerStorage::NvmeFile { file }
                    }
                }
            };

            let (gu_fmt, down_fmt) = layer_recipes[l];
            let w2_byte_offset = (2 * gu_fmt.mat_bytes(inter, hidden)) as u64;
            let expert_bytes = layer_exp_sz(l);
            let qtip_bits = layer_qtip_bits[l];
            let blk_bytes = layer_blk_bytes(l);
            let (l_vp_gu, l_vp_dn) = if format == Fq15Format::QtipWf {
                match qtip_bits {
                    2 => (vp2_gain, vp2_gain),
                    4 => (vp4_gain, vp4_gain),
                    _ => (vp_gain_gu, vp_gain_down),
                }
            } else {
                (vp_gain_gu, vp_gain_down)
            };
            layers.push(LayerFq15Dev {
                bias,
                bias_vl,
                storage,
                gu_fmt,
                down_fmt,
                w2_byte_offset,
                expert_bytes,
                qtip_bits,
                blk_bytes,
                vp_gain_gu: l_vp_gu,
                vp_gain_down: l_vp_dn,
            });
            allocs.adopt(r.gate_w);
            ordered_routers.push(r);
        }

        let overflow = if nvme_layers > 0 {
            let max_unique = ROUTER_EXPERTS; // up to 384 unique experts for huge prefill chunks (<= 2.29 GiB)
            // Keep staging lean: cap at 64 unique experts (~400 MiB) and batch-loop if a chunk hits > 64!
            // Actually for C=1 decode only 6 experts are ever hit; for prefill up to 384 (2.29 GiB).
            // Use 384 only if avail > 12 GiB, else 64 (still handles t=1..10 cleanly; chunked prefill can use 256).
            let stage_slots = if mem_available_gib() > 8.0 {
                ROUTER_EXPERTS
            } else {
                64
            };
            let _ = max_unique;
            let slab_bytes = stage_slots * e811_exp_sz;
            let slab_dev = allocs.alloc(gpu, slab_bytes)?;
            let pick_ptrs_dev = allocs.alloc(gpu, (max_t * TOP_K * 8).max(256))?;
            Some(Mutex::new(OverflowStage {
                max_unique: stage_slots,
                slab_dev,
                pick_ptrs_dev,
                host_buf: vec![0u8; e811_exp_sz],
            }))
        } else {
            None
        };

        let all_mask = {
            let p = allocs.alloc(gpu, ROUTER_EXPERTS)?;
            gpu.copy_h2d(&vec![1u8; ROUTER_EXPERTS], p)?;
            p
        };
        let mut zalloc = |bytes: usize| -> Result<DevicePtr> {
            let sz = bytes.max(256);
            let p = allocs.alloc(gpu, sz)?;
            gpu.memset(p, 0, sz)?;
            Ok(p)
        };
        let logits_dev = zalloc(max_t * ROUTER_EXPERTS * 4)?;
        let image_dev = zalloc(max_t)?;
        let route_idx_dev = zalloc(max_t * TOP_K * 4)?;
        let route_w_dev = zalloc(max_t * TOP_K * 4)?;
        let x_rot_dev = zalloc(max_t * hidden * 4)?;
        let h_buf_dev = zalloc(max_t * TOP_K * inter * 4)?;
        let qtip_turbo = if format.is_qtip() {
            let lut256_dev = codebook_e811.context("missing QTIP lut256 codebook")?;
            let build_lut =
                gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_build_lut4096_f16x2_sm121")?;
            let lut4096_dev = zalloc(4096 * 4)?;
            let init_stream = gpu.default_stream();
            KernelLaunch::new(gpu, build_lut)
                .grid([16, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(lut256_dev)
                .arg_ptr(lut4096_dev)
                .launch(init_stream)?;
            gpu.synchronize(init_stream)?;

            let load_rate = |prefix: &str| -> Result<QtipRateKernels> {
                Ok(QtipRateKernels {
                    gate_up_v2: gpu.kernel(
                        FQ15_TERNARY_MODULE,
                        &format!("fq15_qtip_{prefix}_gate_up_v2_sm121"),
                    )?,
                    down_v2: gpu.kernel(
                        FQ15_TERNARY_MODULE,
                        &format!("fq15_qtip_{prefix}_down_combine_v2_sm121"),
                    )?,
                    tc16_gate_up: gpu.kernel(
                        FQ15_TERNARY_MODULE,
                        &format!("fq15_qtip_{prefix}_tc16_gate_up_sm121"),
                    )?,
                    tc16_down: gpu.kernel(
                        FQ15_TERNARY_MODULE,
                        &format!("fq15_qtip_{prefix}_tc16_down_sm121"),
                    )?,
                    tc64_gate_up: gpu.kernel(
                        FQ15_TERNARY_MODULE,
                        &format!("fq15_qtip_{prefix}_tc64_gate_up_sm121"),
                    )?,
                    tc64_down: gpu.kernel(
                        FQ15_TERNARY_MODULE,
                        &format!("fq15_qtip_{prefix}_tc64_down_sm121"),
                    )?,
                })
            };

            let max_picks = max_t * TOP_K;
            let max_tiles = max_picks.min(ROUTER_EXPERTS) + (max_picks / 16);
            Some(QtipTurbo {
                lut4096_dev,
                sum_down_f32: gpu.kernel(FQ15_TERNARY_MODULE, "fq15_sum_down_f32_to_bf16_sm121")?,
                build_tiles_16: gpu
                    .kernel(FQ15_TERNARY_MODULE, "fq15_build_tc_tiles_bm16_sm121")?,
                build_tiles_64: gpu
                    .kernel(FQ15_TERNARY_MODULE, "fq15_build_tc_tiles_bm64_sm121")?,
                r3: load_rate("l12")?,
                r2: if format == Fq15Format::QtipWf {
                    Some(load_rate("b2")?)
                } else {
                    None
                },
                r4: if format == Fq15Format::QtipWf {
                    Some(load_rate("b4")?)
                } else {
                    None
                },
                down_picks_dev: zalloc(max_picks * hidden * 4)?,
                sorted_picks_dev: zalloc(max_picks * 4)?,
                tc_tiles_dev: zalloc((1 + 4 * max_tiles) * 4)?,
            })
        } else {
            None
        };

        let graph_compatible = nvme_layers == 0;
        tracing::info!(
            format = fmt_str,
            resident_layers = num_layers - nvme_layers,
            nvme_overflow_layers = nvme_layers,
            uma_gib = format_args!(
                "{:.2}",
                (total_uma_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
            ),
            graph_compatible,
            "DSV41_FQ15_LOADED: 0%-pruning sub-2-bit routed MoE ready"
        );

        Ok(Self {
            gpu: shared,
            format,
            graph_compatible,
            router_bf16,
            router_f32,
            route_topk,
            fwht_bf16,
            fwht_f32,
            gate_up_b3,
            down_b3,
            gate_up_e811,
            down_e811,
            gate_up_e812,
            down_e812_off,
            gate_up_q2,
            down_q2,
            qtip_turbo,
            codebook_e811,
            codebook_e812,
            routers: ordered_routers,
            layers,
            overflow,
            all_mask,
            logits_dev,
            image_dev,
            route_idx_dev,
            route_w_dev,
            x_rot_dev,
            h_buf_dev,
            hidden,
            inter,
            max_t,
            swiglu_limit,
            route_scale,
            _allocs: allocs,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_e8_mixed(
        &self,
        ops: &Ops,
        ldev: &LayerFq15Dev,
        ptrs: DevicePtr,
        t: usize,
        staged_mode: u32,
        out: DevicePtr,
    ) -> Result<()> {
        let gpu = ops.gpu;
        let n_picks = t * TOP_K;
        match ldev.gu_fmt {
            ProjFmt::E811 => {
                let cb = self.codebook_e811.context("missing e811 codebook")?;
                KernelLaunch::new(gpu, self.gate_up_e811.context("missing gate_up_e811")?)
                    .grid([(self.inter as u32).div_ceil(8), n_picks as u32, 1])
                    .block([256, 1, 1])
                    .shared_mem((16384 + self.hidden * 4) as u32)
                    .arg_ptr(cb)
                    .arg_ptr(ptrs)
                    .arg_ptr(self.route_idx_dev)
                    .arg_ptr(self.route_w_dev)
                    .arg_ptr(self.x_rot_dev)
                    .arg_ptr(self.h_buf_dev)
                    .arg_u32(t as u32)
                    .arg_u32(TOP_K as u32)
                    .arg_u32(self.hidden as u32)
                    .arg_u32(self.inter as u32)
                    .arg_f32(self.swiglu_limit)
                    .arg_u32(staged_mode)
                    .launch(ops.stream)?;
            }
            ProjFmt::E812 => {
                let cb = self.codebook_e812.context("missing e812 codebook")?;
                KernelLaunch::new(gpu, self.gate_up_e812.context("missing gate_up_e812")?)
                    .grid([(self.inter as u32).div_ceil(8), n_picks as u32, 1])
                    .block([256, 1, 1])
                    .shared_mem((32768 + self.hidden * 2) as u32)
                    .arg_ptr(cb)
                    .arg_ptr(ptrs)
                    .arg_ptr(self.route_idx_dev)
                    .arg_ptr(self.route_w_dev)
                    .arg_ptr(self.x_rot_dev)
                    .arg_ptr(self.h_buf_dev)
                    .arg_u32(t as u32)
                    .arg_u32(TOP_K as u32)
                    .arg_u32(self.hidden as u32)
                    .arg_u32(self.inter as u32)
                    .arg_f32(self.swiglu_limit)
                    .arg_u32(staged_mode)
                    .launch(ops.stream)?;
            }
            ProjFmt::Q2 => {
                KernelLaunch::new(gpu, self.gate_up_q2.context("missing gate_up_q2")?)
                    .grid([(self.inter as u32).div_ceil(8), n_picks as u32, 1])
                    .block([256, 1, 1])
                    .shared_mem((self.hidden * 4) as u32)
                    .arg_ptr(ptrs)
                    .arg_ptr(self.route_idx_dev)
                    .arg_ptr(self.route_w_dev)
                    .arg_ptr(self.x_rot_dev)
                    .arg_ptr(self.h_buf_dev)
                    .arg_u32(t as u32)
                    .arg_u32(TOP_K as u32)
                    .arg_u32(self.hidden as u32)
                    .arg_u32(self.inter as u32)
                    .arg_f32(self.swiglu_limit)
                    .arg_u32(staged_mode)
                    .launch(ops.stream)?;
            }
        }

        KernelLaunch::new(gpu, self.fwht_f32)
            .grid([(self.inter / 128) as u32, n_picks as u32, 1])
            .block([32, 1, 1])
            .arg_ptr(self.h_buf_dev)
            .arg_u32(n_picks as u32)
            .arg_u32(self.inter as u32)
            .launch(ops.stream)?;

        match ldev.down_fmt {
            ProjFmt::E812 => {
                let cb = self.codebook_e812.context("missing e812 codebook")?;
                KernelLaunch::new(gpu, self.down_e812_off.context("missing down_e812_off")?)
                    .grid([(self.hidden as u32).div_ceil(8), t as u32, 1])
                    .block([256, 1, 1])
                    .shared_mem((32768 + self.inter * 4) as u32)
                    .arg_ptr(cb)
                    .arg_ptr(ptrs)
                    .arg_ptr(self.route_idx_dev)
                    .arg_ptr(self.h_buf_dev)
                    .arg_ptr(out)
                    .arg_u32(t as u32)
                    .arg_u32(TOP_K as u32)
                    .arg_u32(self.hidden as u32)
                    .arg_u32(self.inter as u32)
                    .arg_u64(ldev.w2_byte_offset)
                    .arg_u32(staged_mode)
                    .launch(ops.stream)?;
            }
            ProjFmt::Q2 => {
                KernelLaunch::new(gpu, self.down_q2.context("missing down_q2")?)
                    .grid([(self.hidden as u32).div_ceil(8), t as u32, 1])
                    .block([256, 1, 1])
                    .shared_mem((self.inter * 4) as u32)
                    .arg_ptr(ptrs)
                    .arg_ptr(self.route_idx_dev)
                    .arg_ptr(self.h_buf_dev)
                    .arg_ptr(out)
                    .arg_u32(t as u32)
                    .arg_u32(TOP_K as u32)
                    .arg_u32(self.hidden as u32)
                    .arg_u32(self.inter as u32)
                    .arg_u64(ldev.w2_byte_offset)
                    .arg_u32(staged_mode)
                    .launch(ops.stream)?;
            }
            ProjFmt::E811 => anyhow::bail!("down_fmt=e811 not used in dsv41-e8m-k384"),
        }
        Ok(())
    }
}

impl V41RoutedMoe for Fq15RoutedMoe {
    fn begin_pass(&self, _token_ids: &[u32]) -> Result<()> {
        Ok(())
    }

    fn forward(
        &self,
        ops: &Ops,
        layer: usize,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
    ) -> Result<()> {
        ensure!(
            t > 0 && t <= self.max_t,
            "Fq15RoutedMoe invalid t={t} (max={})",
            self.max_t
        );
        let gpu = self.gpu.as_ref();
        if let Some(dump_dir) = moe_acts_dump_dir() {
            use std::io::Write;
            gpu.synchronize(ops.stream)?;
            let mut buf = vec![0u8; t * self.hidden * 2];
            gpu.copy_d2h(y, &mut buf)?;
            let _ = fs::create_dir_all(dump_dir);
            let p = dump_dir.join(format!("layer-{layer:02}.bf16"));
            let mut f = fs::OpenOptions::new().create(true).append(true).open(&p)?;
            f.write_all(&buf)?;
        }
        let router = &self.routers[layer];
        let ld = &self.layers[layer];

        // 1. Router logits + Top-6 selection (`image_dev` pre-zeroed -> graph-capture safe)
        let (r_kernel, r_w) = match router.gate_w_bf16 {
            Some(b) => (self.router_bf16, b),
            None => (self.router_f32, router.gate_w),
        };
        KernelLaunch::new(gpu, r_kernel)
            .grid([(ROUTER_EXPERTS as u32).div_ceil(ROUTER_WARPS), t as u32, 1])
            .block([32 * ROUTER_WARPS, 1, 1])
            .arg_ptr(y)
            .arg_ptr(r_w)
            .arg_ptr(self.logits_dev)
            .launch(ops.stream)?;

        KernelLaunch::new(gpu, self.route_topk)
            .block([128, 1, 1])
            .grid([t as u32, 1, 1])
            .arg_ptr(self.logits_dev)
            .arg_ptr(ld.bias)
            .arg_ptr(ld.bias_vl)
            .arg_ptr(self.image_dev)
            .arg_ptr(self.all_mask)
            .arg_ptr(self.route_idx_dev)
            .arg_ptr(self.route_w_dev)
            .arg_u32(TOP_K as u32)
            .arg_f32(self.route_scale)
            .launch(ops.stream)?;

        // 2. Batched BF16 -> F32 FWHT-128 on input `y`
        KernelLaunch::new(gpu, self.fwht_bf16)
            .grid([(self.hidden / 128) as u32, t as u32, 1])
            .block([32, 1, 1])
            .arg_ptr(y)
            .arg_ptr(self.x_rot_dev)
            .arg_u32(t as u32)
            .arg_u32(self.hidden as u32)
            .launch(ops.stream)?;

        match (self.format, &ld.storage) {
            (
                Fq15Format::Base3Sign1b,
                LayerStorage::Resident {
                    expert_ptrs,
                    expert_is_b3: Some(is_b3),
                },
            ) => {
                KernelLaunch::new(gpu, self.gate_up_b3.context("missing gate_up_b3")?)
                    .grid([(self.inter as u32).div_ceil(8), (t * TOP_K) as u32, 1])
                    .block([256, 1, 1])
                    .shared_mem((self.hidden * 4) as u32)
                    .arg_ptr(*expert_ptrs)
                    .arg_ptr(*is_b3)
                    .arg_ptr(self.route_idx_dev)
                    .arg_ptr(self.route_w_dev)
                    .arg_ptr(self.x_rot_dev)
                    .arg_ptr(self.h_buf_dev)
                    .arg_u32(t as u32)
                    .arg_u32(TOP_K as u32)
                    .arg_u32(self.hidden as u32)
                    .arg_u32(self.inter as u32)
                    .arg_f32(self.swiglu_limit)
                    .launch(ops.stream)?;

                KernelLaunch::new(gpu, self.fwht_f32)
                    .grid([(self.inter / 128) as u32, (t * TOP_K) as u32, 1])
                    .block([32, 1, 1])
                    .arg_ptr(self.h_buf_dev)
                    .arg_u32((t * TOP_K) as u32)
                    .arg_u32(self.inter as u32)
                    .launch(ops.stream)?;

                KernelLaunch::new(gpu, self.down_b3.context("missing down_b3")?)
                    .grid([(self.hidden as u32).div_ceil(8), t as u32, 1])
                    .block([256, 1, 1])
                    .shared_mem((self.inter * 4) as u32)
                    .arg_ptr(*expert_ptrs)
                    .arg_ptr(*is_b3)
                    .arg_ptr(self.route_idx_dev)
                    .arg_ptr(self.h_buf_dev)
                    .arg_ptr(out)
                    .arg_u32(t as u32)
                    .arg_u32(TOP_K as u32)
                    .arg_u32(self.hidden as u32)
                    .arg_u32(self.inter as u32)
                    .launch(ops.stream)?;
            }
            (
                Fq15Format::E811 | Fq15Format::E812 | Fq15Format::QtipL12 | Fq15Format::QtipWf,
                LayerStorage::Resident { expert_ptrs, .. },
            ) => {
                if let Some(qt) = &self.qtip_turbo {
                    let rk = qt.rate(ld.qtip_bits)?;
                    let n_picks = t * TOP_K;
                    if t == 1 {
                        // Regime 1 (M=1 decode): 16-lane half-warp 100%-util + 16 KB LUT4096
                        // (`26.6 KB` / `21.0 KB` SMEM -> 3-4 CTAs/SM, 2.39x faster than V1!).
                        KernelLaunch::new(gpu, rk.gate_up_v2)
                            .grid([(self.inter as u32).div_ceil(16), n_picks as u32, 1])
                            .block([256, 1, 1])
                            .shared_mem((16384 + self.hidden * 2) as u32)
                            .arg_ptr(qt.lut4096_dev)
                            .arg_ptr(*expert_ptrs)
                            .arg_ptr(self.route_idx_dev)
                            .arg_ptr(self.route_w_dev)
                            .arg_ptr(self.x_rot_dev)
                            .arg_ptr(self.h_buf_dev)
                            .arg_i32(t as i32)
                            .arg_i32(TOP_K as i32)
                            .arg_i32(self.hidden as i32)
                            .arg_i32(self.inter as i32)
                            .arg_f32(self.swiglu_limit)
                            .arg_i32(0)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, self.fwht_f32)
                            .grid([(self.inter / 128) as u32, n_picks as u32, 1])
                            .block([32, 1, 1])
                            .arg_ptr(self.h_buf_dev)
                            .arg_u32(n_picks as u32)
                            .arg_u32(self.inter as u32)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, rk.down_v2)
                            .grid([(self.hidden as u32).div_ceil(16), t as u32, 1])
                            .block([256, 1, 1])
                            .shared_mem((16384 + self.inter * 2) as u32)
                            .arg_ptr(qt.lut4096_dev)
                            .arg_ptr(*expert_ptrs)
                            .arg_ptr(self.route_idx_dev)
                            .arg_ptr(self.h_buf_dev)
                            .arg_ptr(out)
                            .arg_i32(t as i32)
                            .arg_i32(TOP_K as i32)
                            .arg_i32(self.hidden as i32)
                            .arg_i32(self.inter as i32)
                            .arg_i32(0)
                            .launch(ops.stream)?;
                    } else if t <= 768 {
                        // Regime 2 (M=2..8 DSpark verify & short/med prefill): Zero-sync BM=16
                        // Tensor-Core m16n8k16 + 16 KB LUT4096 (2.80x faster M=6 verify, 11.6x T=512).
                        let max_tiles = (n_picks.min(ROUTER_EXPERTS) + (n_picks / 16)) as u32;
                        const TC16_SMEM: u32 = 16384 + (16 + 64) * 136 * 2;
                        KernelLaunch::new(gpu, qt.build_tiles_16)
                            .grid([1, 1, 1])
                            .block([384, 1, 1])
                            .arg_ptr(self.route_idx_dev)
                            .arg_ptr(qt.sorted_picks_dev)
                            .arg_ptr(qt.tc_tiles_dev)
                            .arg_i32(n_picks as i32)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, rk.tc16_gate_up)
                            .grid([(self.inter as u32).div_ceil(64), max_tiles, 1])
                            .block([256, 1, 1])
                            .shared_mem(TC16_SMEM)
                            .arg_ptr(qt.lut4096_dev)
                            .arg_ptr(*expert_ptrs)
                            .arg_ptr(qt.sorted_picks_dev)
                            .arg_ptr(qt.tc_tiles_dev)
                            .arg_ptr(self.route_w_dev)
                            .arg_ptr(self.x_rot_dev)
                            .arg_ptr(self.h_buf_dev)
                            .arg_i32(TOP_K as i32)
                            .arg_i32(self.hidden as i32)
                            .arg_i32(self.inter as i32)
                            .arg_f32(self.swiglu_limit)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, self.fwht_f32)
                            .grid([(self.inter / 128) as u32, n_picks as u32, 1])
                            .block([32, 1, 1])
                            .arg_ptr(self.h_buf_dev)
                            .arg_u32(n_picks as u32)
                            .arg_u32(self.inter as u32)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, rk.tc16_down)
                            .grid([(self.hidden as u32).div_ceil(64), max_tiles, 1])
                            .block([256, 1, 1])
                            .shared_mem(TC16_SMEM)
                            .arg_ptr(qt.lut4096_dev)
                            .arg_ptr(*expert_ptrs)
                            .arg_ptr(qt.sorted_picks_dev)
                            .arg_ptr(qt.tc_tiles_dev)
                            .arg_ptr(self.h_buf_dev)
                            .arg_ptr(qt.down_picks_dev)
                            .arg_i32(self.hidden as i32)
                            .arg_i32(self.inter as i32)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, qt.sum_down_f32)
                            .grid([(self.hidden as u32).div_ceil(256), t as u32, 1])
                            .block([256, 1, 1])
                            .arg_ptr(qt.down_picks_dev)
                            .arg_ptr(out)
                            .arg_i32(t as i32)
                            .arg_i32(TOP_K as i32)
                            .arg_i32(self.hidden as i32)
                            .launch(ops.stream)?;
                    } else {
                        // Regime 3 (t > 768 long prefill): Zero-sync BM=64 Dual-B Tensor-Core
                        // m16n8k16 + 16 KB LUT4096 (32x-43x faster than scalar: 1,194-1,594 tok/s MoE).
                        let max_tiles = (n_picks.min(ROUTER_EXPERTS) + (n_picks / 64)) as u32;
                        const TC64_SMEM: u32 = 16384 + (64 + 128) * 72 * 2;
                        KernelLaunch::new(gpu, qt.build_tiles_64)
                            .grid([1, 1, 1])
                            .block([384, 1, 1])
                            .arg_ptr(self.route_idx_dev)
                            .arg_ptr(qt.sorted_picks_dev)
                            .arg_ptr(qt.tc_tiles_dev)
                            .arg_i32(n_picks as i32)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, rk.tc64_gate_up)
                            .grid([(self.inter as u32).div_ceil(64), max_tiles, 1])
                            .block([256, 1, 1])
                            .shared_mem(TC64_SMEM)
                            .arg_ptr(qt.lut4096_dev)
                            .arg_ptr(*expert_ptrs)
                            .arg_ptr(qt.sorted_picks_dev)
                            .arg_ptr(qt.tc_tiles_dev)
                            .arg_ptr(self.route_w_dev)
                            .arg_ptr(self.x_rot_dev)
                            .arg_ptr(self.h_buf_dev)
                            .arg_i32(TOP_K as i32)
                            .arg_i32(self.hidden as i32)
                            .arg_i32(self.inter as i32)
                            .arg_f32(self.swiglu_limit)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, self.fwht_f32)
                            .grid([(self.inter / 128) as u32, n_picks as u32, 1])
                            .block([32, 1, 1])
                            .arg_ptr(self.h_buf_dev)
                            .arg_u32(n_picks as u32)
                            .arg_u32(self.inter as u32)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, rk.tc64_down)
                            .grid([(self.hidden as u32).div_ceil(128), max_tiles, 1])
                            .block([256, 1, 1])
                            .shared_mem(TC64_SMEM)
                            .arg_ptr(qt.lut4096_dev)
                            .arg_ptr(*expert_ptrs)
                            .arg_ptr(qt.sorted_picks_dev)
                            .arg_ptr(qt.tc_tiles_dev)
                            .arg_ptr(self.h_buf_dev)
                            .arg_ptr(qt.down_picks_dev)
                            .arg_i32(self.hidden as i32)
                            .arg_i32(self.inter as i32)
                            .launch(ops.stream)?;
                        KernelLaunch::new(gpu, qt.sum_down_f32)
                            .grid([(self.hidden as u32).div_ceil(256), t as u32, 1])
                            .block([256, 1, 1])
                            .arg_ptr(qt.down_picks_dev)
                            .arg_ptr(out)
                            .arg_i32(t as i32)
                            .arg_i32(TOP_K as i32)
                            .arg_i32(self.hidden as i32)
                            .launch(ops.stream)?;
                    }
                } else {
                    let cb = self.codebook_e811.context("missing codebook")?;
                    KernelLaunch::new(gpu, self.gate_up_e811.context("missing gate_up_e8")?)
                        .grid([(self.inter as u32).div_ceil(8), (t * TOP_K) as u32, 1])
                        .block([256, 1, 1])
                        .shared_mem(self.format.gate_up_smem(self.hidden))
                        .arg_ptr(cb)
                        .arg_ptr(*expert_ptrs)
                        .arg_ptr(self.route_idx_dev)
                        .arg_ptr(self.route_w_dev)
                        .arg_ptr(self.x_rot_dev)
                        .arg_ptr(self.h_buf_dev)
                        .arg_u32(t as u32)
                        .arg_u32(TOP_K as u32)
                        .arg_u32(self.hidden as u32)
                        .arg_u32(self.inter as u32)
                        .arg_f32(self.swiglu_limit)
                        .arg_u32(0u32)
                        .launch(ops.stream)?;

                    KernelLaunch::new(gpu, self.fwht_f32)
                        .grid([(self.inter / 128) as u32, (t * TOP_K) as u32, 1])
                        .block([32, 1, 1])
                        .arg_ptr(self.h_buf_dev)
                        .arg_u32((t * TOP_K) as u32)
                        .arg_u32(self.inter as u32)
                        .launch(ops.stream)?;

                    KernelLaunch::new(gpu, self.down_e811.context("missing down_e8")?)
                        .grid([(self.hidden as u32).div_ceil(8), t as u32, 1])
                        .block([256, 1, 1])
                        .shared_mem(self.format.down_smem(self.inter))
                        .arg_ptr(cb)
                        .arg_ptr(*expert_ptrs)
                        .arg_ptr(self.route_idx_dev)
                        .arg_ptr(self.h_buf_dev)
                        .arg_ptr(out)
                        .arg_u32(t as u32)
                        .arg_u32(TOP_K as u32)
                        .arg_u32(self.hidden as u32)
                        .arg_u32(self.inter as u32)
                        .arg_u32(0u32)
                        .launch(ops.stream)?;
                }
            }
            (
                Fq15Format::E811 | Fq15Format::E812 | Fq15Format::QtipL12 | Fq15Format::QtipWf,
                LayerStorage::NvmeFile { file },
            ) => {
                let cb = self.codebook_e811.context("missing e8 codebook")?;
                gpu.synchronize(ops.stream)?;
                let n_picks = t * TOP_K;
                let mut idx_raw = vec![0u8; n_picks * 4];
                gpu.copy_d2h(self.route_idx_dev, &mut idx_raw)?;
                let eids: Vec<usize> = idx_raw
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
                    .collect();

                let mut stage = self
                    .overflow
                    .as_ref()
                    .context("missing overflow stage")?
                    .lock()
                    .expect("overflow stage poisoned");

                let exp_sz = ld.expert_bytes;
                let mut eid_to_slot: HashMap<usize, usize> = HashMap::new();
                let mut pick_ptrs = Vec::with_capacity(n_picks);
                for &eid in &eids {
                    let slot = if let Some(&s) = eid_to_slot.get(&eid) {
                        s
                    } else {
                        let s = eid_to_slot.len();
                        ensure!(
                            s < stage.max_unique,
                            "overflow stage capacity {} exceeded on layer {layer}",
                            stage.max_unique
                        );
                        let file_off = (eid * exp_sz) as u64;
                        let dst = DevicePtr(stage.slab_dev.0 + ((s * exp_sz) as u64));
                        let buf = &mut stage.host_buf[..exp_sz];
                        file.read_exact_at(buf, file_off)?;
                        if (ld.vp_gain_gu - 1.0).abs() > 1e-6
                            || (ld.vp_gain_down - 1.0).abs() > 1e-6
                        {
                            scale_e8_expert_row_max(
                                buf,
                                self.hidden,
                                self.inter,
                                ld.blk_bytes,
                                ld.vp_gain_gu,
                                ld.vp_gain_down,
                            );
                        }
                        gpu.copy_h2d(buf, dst)?;
                        eid_to_slot.insert(eid, s);
                        s
                    };
                    pick_ptrs.push(stage.slab_dev.0 + ((slot * exp_sz) as u64));
                }
                drop_page_cache(file);
                let ptr_bytes: Vec<u8> = pick_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
                gpu.copy_h2d(&ptr_bytes, stage.pick_ptrs_dev)?;

                if let Some(qt) = &self.qtip_turbo {
                    let rk = qt.rate(ld.qtip_bits)?;
                    KernelLaunch::new(gpu, rk.gate_up_v2)
                        .grid([(self.inter as u32).div_ceil(16), n_picks as u32, 1])
                        .block([256, 1, 1])
                        .shared_mem((16384 + self.hidden * 2) as u32)
                        .arg_ptr(qt.lut4096_dev)
                        .arg_ptr(stage.pick_ptrs_dev)
                        .arg_ptr(self.route_idx_dev)
                        .arg_ptr(self.route_w_dev)
                        .arg_ptr(self.x_rot_dev)
                        .arg_ptr(self.h_buf_dev)
                        .arg_i32(t as i32)
                        .arg_i32(TOP_K as i32)
                        .arg_i32(self.hidden as i32)
                        .arg_i32(self.inter as i32)
                        .arg_f32(self.swiglu_limit)
                        .arg_i32(1)
                        .launch(ops.stream)?;

                    KernelLaunch::new(gpu, self.fwht_f32)
                        .grid([(self.inter / 128) as u32, n_picks as u32, 1])
                        .block([32, 1, 1])
                        .arg_ptr(self.h_buf_dev)
                        .arg_u32(n_picks as u32)
                        .arg_u32(self.inter as u32)
                        .launch(ops.stream)?;

                    KernelLaunch::new(gpu, rk.down_v2)
                        .grid([(self.hidden as u32).div_ceil(16), t as u32, 1])
                        .block([256, 1, 1])
                        .shared_mem((16384 + self.inter * 2) as u32)
                        .arg_ptr(qt.lut4096_dev)
                        .arg_ptr(stage.pick_ptrs_dev)
                        .arg_ptr(self.route_idx_dev)
                        .arg_ptr(self.h_buf_dev)
                        .arg_ptr(out)
                        .arg_i32(t as i32)
                        .arg_i32(TOP_K as i32)
                        .arg_i32(self.hidden as i32)
                        .arg_i32(self.inter as i32)
                        .arg_i32(1)
                        .launch(ops.stream)?;
                } else {
                    KernelLaunch::new(gpu, self.gate_up_e811.context("missing gate_up_e8")?)
                        .grid([(self.inter as u32).div_ceil(8), n_picks as u32, 1])
                        .block([256, 1, 1])
                        .shared_mem(self.format.gate_up_smem(self.hidden))
                        .arg_ptr(cb)
                        .arg_ptr(stage.pick_ptrs_dev)
                        .arg_ptr(self.route_idx_dev)
                        .arg_ptr(self.route_w_dev)
                        .arg_ptr(self.x_rot_dev)
                        .arg_ptr(self.h_buf_dev)
                        .arg_u32(t as u32)
                        .arg_u32(TOP_K as u32)
                        .arg_u32(self.hidden as u32)
                        .arg_u32(self.inter as u32)
                        .arg_f32(self.swiglu_limit)
                        .arg_u32(1u32)
                        .launch(ops.stream)?;

                    KernelLaunch::new(gpu, self.fwht_f32)
                        .grid([(self.inter / 128) as u32, n_picks as u32, 1])
                        .block([32, 1, 1])
                        .arg_ptr(self.h_buf_dev)
                        .arg_u32(n_picks as u32)
                        .arg_u32(self.inter as u32)
                        .launch(ops.stream)?;

                    KernelLaunch::new(gpu, self.down_e811.context("missing down_e8")?)
                        .grid([(self.hidden as u32).div_ceil(8), t as u32, 1])
                        .block([256, 1, 1])
                        .shared_mem(self.format.down_smem(self.inter))
                        .arg_ptr(cb)
                        .arg_ptr(stage.pick_ptrs_dev)
                        .arg_ptr(self.route_idx_dev)
                        .arg_ptr(self.h_buf_dev)
                        .arg_ptr(out)
                        .arg_u32(t as u32)
                        .arg_u32(TOP_K as u32)
                        .arg_u32(self.hidden as u32)
                        .arg_u32(self.inter as u32)
                        .arg_u32(1u32)
                        .launch(ops.stream)?;
                }
                gpu.synchronize(ops.stream)?;
            }
            (Fq15Format::E8Mixed, LayerStorage::Resident { expert_ptrs, .. }) => {
                self.launch_e8_mixed(ops, ld, *expert_ptrs, t, 0, out)?;
            }
            (Fq15Format::E8Mixed, LayerStorage::NvmeFile { file }) => {
                gpu.synchronize(ops.stream)?;
                let n_picks = t * TOP_K;
                let mut idx_raw = vec![0u8; n_picks * 4];
                gpu.copy_d2h(self.route_idx_dev, &mut idx_raw)?;
                let eids: Vec<usize> = idx_raw
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
                    .collect();

                let mut stage = self
                    .overflow
                    .as_ref()
                    .context("missing overflow stage")?
                    .lock()
                    .expect("overflow stage poisoned");

                let exp_sz = ld.expert_bytes;
                let mut eid_to_slot: HashMap<usize, usize> = HashMap::new();
                let mut pick_ptrs = Vec::with_capacity(n_picks);
                for &eid in &eids {
                    let slot = if let Some(&s) = eid_to_slot.get(&eid) {
                        s
                    } else {
                        let s = eid_to_slot.len();
                        ensure!(
                            s < stage.max_unique,
                            "overflow stage capacity {} exceeded on layer {layer}",
                            stage.max_unique
                        );
                        let file_off = (eid * exp_sz) as u64;
                        file.read_exact_at(&mut stage.host_buf[..exp_sz], file_off)?;
                        let dst = DevicePtr(stage.slab_dev.0 + ((s * exp_sz) as u64));
                        gpu.copy_h2d(&stage.host_buf[..exp_sz], dst)?;
                        eid_to_slot.insert(eid, s);
                        s
                    };
                    pick_ptrs.push(stage.slab_dev.0 + ((slot * exp_sz) as u64));
                }
                drop_page_cache(file);
                let ptr_bytes: Vec<u8> = pick_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
                gpu.copy_h2d(&ptr_bytes, stage.pick_ptrs_dev)?;

                self.launch_e8_mixed(ops, ld, stage.pick_ptrs_dev, t, 1, out)?;
                gpu.synchronize(ops.stream)?;
            }
            _ => anyhow::bail!("invalid Fq15RoutedMoe format/storage combination"),
        }

        Ok(())
    }
}
