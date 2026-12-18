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
use std::sync::{Arc, Mutex};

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

/// Activation tap invoked inside [`Fq15RoutedMoe::forward`] immediately before the intermediate
/// FWHT (`h_pre_fwht_f32` holds `[t * TOP_K, inter]` unrotated SwiGLU outputs in FP32, and
/// `y_bf16` holds `[t, hidden]` unrotated layer inputs in BF16).
pub trait Fq15ActivationTap: Send + Sync {
    /// Invoked on every MoE layer pass immediately before `fwht_f32` / `fwht256`.
    ///
    /// # Errors
    /// Returns an error if any GPU kernel launch, device transfer, or host accumulation fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "activation tap exposes all per-layer device buffers explicitly without bundling"
    )]
    fn on_pre_fwht(
        &self,
        ops: &Ops,
        layer: usize,
        t: usize,
        y_bf16: DevicePtr,
        h_pre_fwht_f32: DevicePtr,
        route_idx: DevicePtr,
        route_w: DevicePtr,
    ) -> Result<()>;
}

const QTIPA_MAGIC: &[u8; 8] = b"QTIPA001";
pub(crate) const fn qtipa_header_bytes(num_experts: usize) -> usize {
    (32 + (2 * num_experts + 1) * 8).next_multiple_of(16)
}
const QTIPA_HEADER_BYTES: usize = qtipa_header_bytes(ROUTER_EXPERTS);
pub(crate) const QTIPA_FLAG_HAS_SUH: u32 = 0x1;
pub(crate) const QTIPA_FLAG_HAS_SVH: u32 = 0x2;
pub(crate) const QTIPA_FLAG_VP_BAKED: u32 = 0x8;
pub(crate) const QTIPA_FLAG_HAD_1024_256: u32 = 0x10;

/// Per-expert metadata stored in the `QTIPA001` header and uploaded as device `uint2[num_experts]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ApexExpertMeta {
    pub(crate) b_gu: u8,
    pub(crate) b_dn: u8,
    pub(crate) flags: u16,
    pub(crate) w2_off: u32,
}

impl ApexExpertMeta {
    pub(crate) fn from_le_bytes(b: &[u8]) -> Self {
        Self {
            b_gu: b[0],
            b_dn: b[1],
            flags: u16::from_le_bytes([b[2], b[3]]),
            w2_off: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        }
    }

    pub(crate) fn to_le_bytes(self) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[0] = self.b_gu;
        out[1] = self.b_dn;
        out[2..4].copy_from_slice(&self.flags.to_le_bytes());
        out[4..8].copy_from_slice(&self.w2_off.to_le_bytes());
        out
    }
}

/// Per-rate variance-preserving amplitude restoration gains for `B in 2..=7`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ApexVpGains {
    gains: [f32; 8],
}

impl ApexVpGains {
    pub(crate) const fn uniform(gain: f32) -> Self {
        Self {
            gains: [1.0, 1.0, gain, gain, gain, gain, gain, gain],
        }
    }

    pub(crate) fn from_env_with_reader(
        vp_baked: bool,
        mut read_var: impl FnMut(&str) -> Option<f32>,
    ) -> Self {
        let mut gains = if vp_baked {
            [1.0f32; 8]
        } else {
            [1.0, 1.0, 1.16, 1.12, 1.055, 1.025, 1.01, 1.00]
        };
        if let Some(v) = read_var("ATLAS_DSV41_VP2_GAIN") {
            gains[2] = v;
        }
        if let Some(v) =
            read_var("ATLAS_DSV41_VP3_GAIN").or_else(|| read_var("ATLAS_DSV41_VP_GAIN"))
        {
            gains[3] = v;
        }
        if let Some(v) = read_var("ATLAS_DSV41_VP4_GAIN") {
            gains[4] = v;
        }
        if let Some(v) = read_var("ATLAS_DSV41_VP5_GAIN") {
            gains[5] = v;
        }
        if let Some(v) = read_var("ATLAS_DSV41_VP6_GAIN") {
            gains[6] = v;
        }
        if let Some(v) = read_var("ATLAS_DSV41_VP7_GAIN") {
            gains[7] = v;
        }
        Self { gains }
    }

    pub(crate) fn from_env(vp_baked: bool) -> Self {
        Self::from_env_with_reader(vp_baked, |name| {
            std::env::var(name).ok().and_then(|s| s.trim().parse().ok())
        })
    }

    pub(crate) fn for_bits(self, bits: u8) -> f32 {
        self.gains[usize::from(bits)]
    }

    pub(crate) fn is_identity(self) -> bool {
        (2..=7).all(|b| (self.gains[b] - 1.0).abs() <= 1e-6)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct QtipaHeader {
    pub(crate) flags: u32,
    pub(crate) payload_offset: u64,
    pub(crate) rel_offsets: Vec<u64>,
    pub(crate) meta: Vec<ApexExpertMeta>,
    pub(crate) payload_bytes: usize,
    pub(crate) max_expert_bytes: usize,
}

fn apex_mat_bytes(rows: usize, cols: usize, bits: u8) -> usize {
    rows * ((cols / 128) * 8 * usize::from(bits) + 4)
}

fn apex_expert_bytes(hidden: usize, inter: usize, b_gu: u8, b_dn: u8) -> usize {
    2 * apex_mat_bytes(inter, hidden, b_gu) + apex_mat_bytes(hidden, inter, b_dn)
}

pub(crate) fn parse_qtipa_header_for_experts(
    header: &[u8],
    file_len: u64,
    expected_experts: usize,
    hidden: usize,
    inter: usize,
) -> Result<QtipaHeader> {
    let hdr_bytes = qtipa_header_bytes(expected_experts);
    ensure!(
        header.len() >= hdr_bytes,
        "QTIPA001 header too short: {} bytes (expected >= {hdr_bytes})",
        header.len()
    );
    ensure!(
        &header[0..8] == QTIPA_MAGIC,
        "invalid QTIPA001 magic: {:?}",
        &header[0..8]
    );
    let flags = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    let num_experts = u32::from_le_bytes([header[12], header[13], header[14], header[15]]) as usize;
    let hdr_hidden = u32::from_le_bytes([header[16], header[17], header[18], header[19]]) as usize;
    let hdr_inter = u32::from_le_bytes([header[20], header[21], header[22], header[23]]) as usize;
    let payload_offset = u64::from_le_bytes([
        header[24], header[25], header[26], header[27], header[28], header[29], header[30],
        header[31],
    ]);
    ensure!(
        num_experts == expected_experts,
        "QTIPA001 num_experts {num_experts} != {expected_experts}"
    );
    ensure!(
        hdr_hidden == hidden && hdr_inter == inter,
        "QTIPA001 dims ({hdr_hidden}, {hdr_inter}) != ({hidden}, {inter})"
    );
    ensure!(
        (flags & (QTIPA_FLAG_HAS_SUH | QTIPA_FLAG_HAS_SVH)) == 0
            || (flags & QTIPA_FLAG_HAD_1024_256) != 0,
        "QTIPA001 sign vectors (suh/svh) require QTIPA_FLAG_HAD_1024_256 (flags={flags:#x})"
    );
    if (flags & QTIPA_FLAG_HAD_1024_256) != 0 {
        ensure!(
            hidden.is_multiple_of(1024) && inter.is_multiple_of(256),
            "QTIPA001 had_1024_256 requires hidden % 1024 == 0 and inter % 256 == 0, got ({hidden}, {inter})"
        );
    }
    let suh_bytes = if (flags & QTIPA_FLAG_HAS_SUH) != 0 {
        hidden / 8
    } else {
        0
    };
    let svh_bytes = if (flags & QTIPA_FLAG_HAS_SVH) != 0 {
        inter / 8
    } else {
        0
    };
    let min_payload_off = (hdr_bytes + suh_bytes + svh_bytes) as u64;
    ensure!(
        payload_offset >= min_payload_off
            && payload_offset.is_multiple_of(16)
            && payload_offset <= file_len,
        "invalid QTIPA001 payload_offset={payload_offset} (min={min_payload_off}, file_len={file_len})"
    );

    let mut raw_offsets = Vec::with_capacity(expected_experts + 1);
    for i in 0..=expected_experts {
        let off = 32 + i * 8;
        raw_offsets.push(u64::from_le_bytes([
            header[off],
            header[off + 1],
            header[off + 2],
            header[off + 3],
            header[off + 4],
            header[off + 5],
            header[off + 6],
            header[off + 7],
        ]));
    }
    let base_off = raw_offsets[0];
    ensure!(
        base_off == 0 || base_off == payload_offset,
        "QTIPA001 expert_offsets[0]={base_off} must be 0 or payload_offset={payload_offset}"
    );
    let mut rel_offsets = Vec::with_capacity(expected_experts + 1);
    for &o in &raw_offsets {
        ensure!(
            o >= base_off,
            "QTIPA001 non-monotonic expert offset {o} < {base_off}"
        );
        rel_offsets.push(o - base_off);
    }
    ensure!(
        payload_offset + rel_offsets[expected_experts] == file_len,
        "QTIPA001 size mismatch: payload_offset({payload_offset}) + payload({}) != file_len({file_len})",
        rel_offsets[expected_experts]
    );

    let meta_base = 32 + (expected_experts + 1) * 8;
    let mut meta = Vec::with_capacity(expected_experts);
    let mut max_expert_bytes = 0usize;
    for eid in 0..expected_experts {
        let off = meta_base + eid * 8;
        let m = ApexExpertMeta::from_le_bytes(&header[off..off + 8]);
        ensure!(
            (2..=7).contains(&m.b_gu) && (2..=7).contains(&m.b_dn),
            "QTIPA001 expert {eid} invalid rates (b_gu={}, b_dn={})",
            m.b_gu,
            m.b_dn
        );
        let exp_w2_off = (2 * apex_mat_bytes(inter, hidden, m.b_gu)) as u32;
        ensure!(
            m.w2_off == exp_w2_off,
            "QTIPA001 expert {eid} w2_off {} != expected {exp_w2_off}",
            m.w2_off
        );
        let exp_bytes = apex_expert_bytes(hidden, inter, m.b_gu, m.b_dn);
        let seg_start = rel_offsets[eid];
        let seg_end = rel_offsets[eid + 1];
        ensure!(
            seg_start.is_multiple_of(16)
                && seg_end >= seg_start
                && (seg_end - seg_start) == exp_bytes as u64,
            "QTIPA001 expert {eid} offset range [{seg_start}..{seg_end}] mismatch (expected {exp_bytes} bytes, 16B aligned)"
        );
        max_expert_bytes = max_expert_bytes.max(exp_bytes);
        meta.push(m);
    }
    let payload_bytes = usize::try_from(rel_offsets[expected_experts])
        .context("QTIPA001 payload_bytes overflow")?;
    Ok(QtipaHeader {
        flags,
        payload_offset,
        rel_offsets,
        meta,
        payload_bytes,
        max_expert_bytes,
    })
}

#[cfg(test)]
fn parse_qtipa_header(
    header: &[u8],
    file_len: u64,
    hidden: usize,
    inter: usize,
) -> Result<QtipaHeader> {
    parse_qtipa_header_for_experts(header, file_len, ROUTER_EXPERTS, hidden, inter)
}

pub(crate) fn read_qtipa_header_for_experts(
    path: &Path,
    expected_experts: usize,
    hidden: usize,
    inter: usize,
) -> Result<QtipaHeader> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = file.metadata()?.len();
    let mut hdr = vec![0u8; qtipa_header_bytes(expected_experts)];
    file.read_exact(&mut hdr)
        .with_context(|| format!("reading QTIPA001 header from {}", path.display()))?;
    parse_qtipa_header_for_experts(&hdr, file_len, expected_experts, hidden, inter)
}

fn read_qtipa_header(path: &Path, hidden: usize, inter: usize) -> Result<QtipaHeader> {
    read_qtipa_header_for_experts(path, ROUTER_EXPERTS, hidden, inter)
}

/// Scales the trailing FP32 `rscale` vectors of `w1`, `w3` (`gains[b_gu]`) and `w2` (`gains[b_dn]`)
/// inside a packed ROW-ONLY `QTIP-L12-APEX` expert.
pub(crate) fn scale_apex_expert_rscales(
    expert: &mut [u8],
    hidden: usize,
    inter: usize,
    meta: ApexExpertMeta,
    gains: ApexVpGains,
) {
    let gain_gu = gains.for_bits(meta.b_gu);
    let gain_dn = gains.for_bits(meta.b_dn);
    let w13_pack = inter * (hidden / 128) * (8 * usize::from(meta.b_gu));
    let w13_rsc = inter * 4;
    let w13_mat = w13_pack + w13_rsc;
    let w2_off = meta.w2_off as usize;
    let w2_pack = hidden * (inter / 128) * (8 * usize::from(meta.b_dn));
    let w2_rsc = hidden * 4;
    for (start, len, gain) in [
        (w13_pack, w13_rsc, gain_gu),
        (w13_mat + w13_pack, w13_rsc, gain_gu),
        (w2_off + w2_pack, w2_rsc, gain_dn),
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fq15Format {
    Base3Sign1b,
    E811,
    E812,
    E8Mixed,
    QtipL12,
    QtipWf,
    QtipApex,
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
            Self::E811 | Self::E812 | Self::E8Mixed | Self::QtipL12 | Self::QtipWf | Self::QtipApex
        )
    }

    fn is_qtip(self) -> bool {
        matches!(self, Self::QtipL12 | Self::QtipWf | Self::QtipApex)
    }

    fn gate_up_smem(self, hidden: usize) -> u32 {
        match self {
            Self::E812 => (32768 + hidden * 2) as u32,
            Self::QtipL12 | Self::QtipWf | Self::QtipApex => (2048 + hidden * 4) as u32,
            _ => (16384 + hidden * 4) as u32,
        }
    }

    fn down_smem(self, inter: usize) -> u32 {
        match self {
            Self::E812 => (32768 + inter * 4) as u32,
            Self::QtipL12 | Self::QtipWf | Self::QtipApex => (2048 + inter * 4) as u32,
            _ => (16384 + inter * 4) as u32,
        }
    }
}

struct ApexLayerDev {
    flags: u32,
    payload_offset: u64,
    rel_offsets: Vec<u64>,
    host_meta: Vec<ApexExpertMeta>,
    meta_dev: Option<DevicePtr>,
    suh_dev: DevicePtr,
    svh_dev: DevicePtr,
    vp_gains: ApexVpGains,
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
    apex: Option<ApexLayerDev>,
}

struct OverflowStage {
    max_unique: usize,
    slab_bytes: usize,
    slab_dev: DevicePtr,
    pick_ptrs_dev: DevicePtr,
    pick_meta_dev: Option<DevicePtr>,
    expert_ptrs_dev: Option<DevicePtr>,
    expert_meta_dev: Option<DevicePtr>,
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

/// Unified variable-rate (`B in 2..=7`) kernel handles for `QTIP-L12-APEX`.
#[derive(Clone, Copy)]
struct QtipApexKernels {
    fwht1024_bf16: KernelHandle,
    fwht256_f32: KernelHandle,
    gate_up_v2: KernelHandle,
    down_v2: KernelHandle,
    gate_up_v2_verify: KernelHandle,
    down_v2_verify: KernelHandle,
    tc16_verify_gate_up: KernelHandle,
    tc16_verify_down: KernelHandle,
    tc16_gate_up: KernelHandle,
    tc16_down: KernelHandle,
    tc64_gate_up: KernelHandle,
    tc64_down: KernelHandle,
}

/// Precomputed device-resident 16 KB `LUT4096` (`f16x2[4096]`) shared between backbone
/// [`Fq15RoutedMoe`] and DSpark MTP [`super::mtp_moe_decode::MtpMoeDecode`].
pub(crate) struct SharedQtipLut {
    pub lut4096_dev: DevicePtr,
    _allocs: DeviceAllocs,
}

/// Reads `qtip_lut256_f16.bin` (`1024 B`) and builds the 16 KB `LUT4096` table once on GPU.
pub(crate) fn load_shared_qtip_lut(
    shared: &SharedGpu,
    lut256_path: &Path,
) -> Result<Arc<SharedQtipLut>> {
    let lut256 =
        fs::read(lut256_path).with_context(|| format!("reading {}", lut256_path.display()))?;
    ensure!(
        lut256.len() == 256 * 4,
        "{} size mismatch: {} bytes (expected 1024)",
        lut256_path.display(),
        lut256.len()
    );
    let gpu: &dyn GpuBackend = shared.as_ref();
    let mut allocs = DeviceAllocs::owned(shared.clone());
    let lut256_dev = allocs.alloc(gpu, lut256.len())?;
    gpu.copy_h2d(&lut256, lut256_dev)?;
    let lut4096_dev = allocs.alloc(gpu, 4096 * 4)?;
    let build_lut = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_build_lut4096_f16x2_sm121")?;
    let init_stream = gpu.default_stream();
    KernelLaunch::new(gpu, build_lut)
        .grid([16, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(lut256_dev)
        .arg_ptr(lut4096_dev)
        .launch(init_stream)?;
    gpu.synchronize(init_stream)?;
    Ok(Arc::new(SharedQtipLut {
        lut4096_dev,
        _allocs: allocs,
    }))
}

/// Precomputed `LUT4096` + V2/V3 turbo kernels and GPU scratch buffers for `QtipL12` / `QtipWf` / `QtipApex`.
struct QtipTurbo {
    lut4096_dev: DevicePtr,
    _shared_lut: Option<Arc<SharedQtipLut>>,
    sum_down_f32: KernelHandle,
    build_tiles_16: KernelHandle,
    build_tiles_64: KernelHandle,
    r3: Option<QtipRateKernels>,
    r2: Option<QtipRateKernels>,
    r4: Option<QtipRateKernels>,
    apex: Option<QtipApexKernels>,
    down_picks_dev: DevicePtr,
    sorted_picks_dev: DevicePtr,
    tc_tiles_dev: DevicePtr,
}

impl QtipTurbo {
    fn rate(&self, bits: u8) -> Result<&QtipRateKernels> {
        match bits {
            2 => self.r2.as_ref().context("missing 2-bit QTIP kernels"),
            3 => self.r3.as_ref().context("missing 3-bit QTIP kernels"),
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
    router_bf16_batch: Option<KernelHandle>,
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
    activation_tap: Option<Arc<dyn Fq15ActivationTap>>,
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

pub(crate) fn drop_page_cache(file: &File) {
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

/// Default `atlas_mem_watch` GB10 load floor (`12,288 MiB` = `12.0 GiB`).
const DEFAULT_MEM_FLOOR_MIB: f64 = 12_288.0;
/// Safety margin above the watchdog floor reserved for per-sequence KV slots, OS jitter, and
/// `earlyoom` headroom during load.
const UMA_HEADROOM_MARGIN_GIB: f64 = 1.5;
const MIN_UMA_HEADROOM_GIB: f64 = 10.5;

fn uma_headroom_gib_from(mut get: impl FnMut(&str) -> Option<String>) -> f64 {
    if let Some(raw) = get("ATLAS_DSV41_E811_HEADROOM_GIB")
        && let Ok(v) = raw.trim().parse::<f64>()
        && v.is_finite()
        && v >= 0.0
    {
        return v;
    }
    let floor_mib = get("FLUX_MEM_FLOOR_MIB")
        .or_else(|| get("ATLAS_MEM_FLOOR_MIB"))
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(DEFAULT_MEM_FLOOR_MIB);
    ((floor_mib / 1024.0) + UMA_HEADROOM_MARGIN_GIB).max(MIN_UMA_HEADROOM_GIB)
}

/// Resolves how many leading layers fit in UMA within `budget_bytes`.
///
/// When all layers fit, no NVMe overflow staging slab is allocated (`resident == layer_bytes.len()`).
/// Otherwise, accounts for the single overflow staging slab (sized to the largest non-resident
/// layer) inside `budget_bytes` so staging never overshoots the UMA headroom floor or falls into a
/// 1-layer spill that consumes the same RAM as full residency.
fn resolve_resident_limit(layer_bytes: &[usize], budget_bytes: u64) -> usize {
    let total: u64 = layer_bytes.iter().map(|&b| b as u64).sum();
    if total <= budget_bytes {
        return layer_bytes.len();
    }
    let mut prefix = 0u64;
    let mut best = 0usize;
    for (i, &lb) in layer_bytes.iter().enumerate() {
        let max_tail = layer_bytes[i..].iter().copied().max().unwrap_or(0) as u64;
        if prefix.saturating_add(max_tail) <= budget_bytes {
            best = i;
        }
        prefix = prefix.saturating_add(lb as u64);
    }
    best
}

fn resolve_uma_headroom_gib() -> f64 {
    uma_headroom_gib_from(|k| std::env::var(k).ok())
}

pub(crate) fn upload_bytes(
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
    /// Whether all layers are UMA-resident and no activation tap is attached (CUDA-graph capture safe).
    #[must_use]
    pub fn is_graph_compatible(&self) -> bool {
        self.graph_compatible && self.activation_tap.is_none()
    }

    /// Attaches an activation tap invoked on every layer immediately before `fwht_f32` / `fwht256`.
    pub fn set_activation_tap(&mut self, tap: Arc<dyn Fq15ActivationTap>) {
        self.activation_tap = Some(tap);
    }

    /// Load `fq15_dir` (`dsv41-qtip-apex-k384`, `dsv41-qtipwf-k384`, `dsv41-qtip12-k384`,
    /// `dsv41-e8m-k384`, `dsv41-e812-k384`, `dsv41-e811-k384`, or `dsv41-fq15-k384`) into GPU UMA.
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
        Self::load_with_shared_lut(
            shared,
            config,
            fq15_dir,
            routers,
            max_t,
            swiglu_limit,
            route_scale,
            None,
        )
    }

    /// Loads `fq15_dir` into GPU UMA, reusing a prebuilt [`SharedQtipLut`] when supplied.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Fq15RoutedMoe::load with an optional shared LUT4096 handle"
    )]
    pub(crate) fn load_with_shared_lut(
        shared: SharedGpu,
        config: &ModelConfig,
        fq15_dir: &Path,
        routers: Vec<(usize, RouterF32)>,
        max_t: usize,
        swiglu_limit: f32,
        route_scale: f32,
        shared_lut: Option<Arc<SharedQtipLut>>,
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
            "dsv41-qtip-apex-k384" => Fq15Format::QtipApex,
            other => anyhow::bail!(
                "unexpected fq15 manifest format `{other}` (expected `dsv41-qtip-apex-k384`, `dsv41-qtipwf-k384`, `dsv41-qtip12-k384`, `dsv41-e8m-k384`, `dsv41-e812-k384`, `dsv41-e811-k384`, or `dsv41-fq15-k384`)"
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
        let router_bf16_batch = gpu
            .kernel(DECODE_MODULE, "dsv41_router_logits_batch_bf16w")
            .ok();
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
            Fq15Format::QtipApex => (None, None, None, None, None, None, None, None),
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
            Fq15Format::QtipL12 | Fq15Format::QtipWf | Fq15Format::QtipApex => {
                if shared_lut.is_some() {
                    (None, None)
                } else {
                    let lut =
                        fs::read(fq15_dir.join("qtip_lut256_f16.bin")).with_context(|| {
                            format!("reading {}/qtip_lut256_f16.bin", fq15_dir.display())
                        })?;
                    ensure!(lut.len() == 256 * 4, "qtip_lut256_f16.bin size mismatch");
                    let p = allocs.alloc(gpu, lut.len())?;
                    gpu.copy_h2d(&lut, p)?;
                    (Some(p), None)
                }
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

        let apex_headers: Option<Vec<QtipaHeader>> = if format == Fq15Format::QtipApex {
            let mut hdrs = Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                let path = fq15_dir.join("layers").join(format!("layer-{l:02}.qtipa"));
                hdrs.push(read_qtipa_header(&path, hidden, inter)?);
            }
            Some(hdrs)
        } else {
            None
        };

        let layer_payload_bytes = |l: usize| -> usize {
            if let Some(hdrs) = &apex_headers {
                hdrs[l].payload_bytes
            } else {
                layer_exp_sz(l) * ROUTER_EXPERTS
            }
        };
        let max_expert_bytes = if let Some(hdrs) = &apex_headers {
            hdrs.iter()
                .map(|h| h.max_expert_bytes)
                .max()
                .unwrap_or_else(|| apex_expert_bytes(hidden, inter, 7, 7))
        } else {
            e811_exp_sz
        };

        // Determine how many layers safely fit in UMA leaving enough headroom above both the
        // server's `FLUX_MEM_FLOOR_MIB` / `ATLAS_MEM_FLOOR_MIB` watchdog floor (default 12 GiB ->
        // 13.5 GiB headroom) and the 10.5 GiB `earlyoom` safety floor. Set
        // `ATLAS_DSV41_E811_HEADROOM_GIB` explicitly to override on a dedicated Spark.
        let resident_limit = if format.is_e8_family() {
            if let Ok(raw) = std::env::var("ATLAS_DSV41_E811_MAX_UMA_LAYERS")
                && let Ok(v) = raw.trim().parse::<usize>()
            {
                v.min(num_layers)
            } else {
                let avail = mem_available_gib();
                let headroom = resolve_uma_headroom_gib();
                let budget_bytes =
                    ((avail - headroom).max(0.0) * (1024.0 * 1024.0 * 1024.0)) as u64;
                let all_layer_bytes: Vec<usize> =
                    (0..num_layers).map(&layer_payload_bytes).collect();
                resolve_resident_limit(&all_layer_bytes, budget_bytes)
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

            let mut apex_layer_dev: Option<ApexLayerDev> = None;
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
                Fq15Format::QtipApex => {
                    let hdr = &apex_headers
                        .as_ref()
                        .context("missing parsed QTIPA001 headers")?[l];
                    let layer_path = fq15_dir.join("layers").join(format!("layer-{l:02}.qtipa"));
                    let file = File::open(&layer_path)
                        .with_context(|| format!("opening {}", layer_path.display()))?;
                    let mut sign_off = QTIPA_HEADER_BYTES as u64;
                    let suh_dev = if (hdr.flags & QTIPA_FLAG_HAS_SUH) != 0 {
                        let mut suh = vec![0u8; hidden / 8];
                        file.read_exact_at(&mut suh, sign_off)?;
                        sign_off += suh.len() as u64;
                        upload_bytes(&mut allocs, gpu, &suh)?
                    } else {
                        DevicePtr(0)
                    };
                    let svh_dev = if (hdr.flags & QTIPA_FLAG_HAS_SVH) != 0 {
                        let mut svh = vec![0u8; inter / 8];
                        file.read_exact_at(&mut svh, sign_off)?;
                        upload_bytes(&mut allocs, gpu, &svh)?
                    } else {
                        DevicePtr(0)
                    };
                    let vp_baked = (hdr.flags & QTIPA_FLAG_VP_BAKED) != 0;
                    let vp_gains = ApexVpGains::from_env(vp_baked);

                    if l < resident_limit {
                        let mut host_payload = vec![0u8; hdr.payload_bytes];
                        file.read_exact_at(&mut host_payload, hdr.payload_offset)?;
                        drop_page_cache(&file);
                        if !vp_gains.is_identity() {
                            for eid in 0..ROUTER_EXPERTS {
                                let start = hdr.rel_offsets[eid] as usize;
                                let end = hdr.rel_offsets[eid + 1] as usize;
                                scale_apex_expert_rscales(
                                    &mut host_payload[start..end],
                                    hidden,
                                    inter,
                                    hdr.meta[eid],
                                    vp_gains,
                                );
                            }
                        }
                        let slab_dev = allocs.alloc(gpu, host_payload.len())?;
                        gpu.copy_h2d(&host_payload, slab_dev)?;
                        total_uma_bytes += host_payload.len() as u64;

                        let ptrs: Vec<u64> = (0..ROUTER_EXPERTS)
                            .map(|eid| slab_dev.0 + hdr.rel_offsets[eid])
                            .collect();
                        let p_bytes: Vec<u8> = ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
                        let m_bytes: Vec<u8> =
                            hdr.meta.iter().flat_map(|m| m.to_le_bytes()).collect();
                        let meta_dev = upload_bytes(&mut allocs, gpu, &m_bytes)?;
                        apex_layer_dev = Some(ApexLayerDev {
                            flags: hdr.flags,
                            payload_offset: hdr.payload_offset,
                            rel_offsets: hdr.rel_offsets.clone(),
                            host_meta: hdr.meta.clone(),
                            meta_dev: Some(meta_dev),
                            suh_dev,
                            svh_dev,
                            vp_gains,
                        });
                        LayerStorage::Resident {
                            expert_ptrs: upload_bytes(&mut allocs, gpu, &p_bytes)?,
                            expert_is_b3: None,
                        }
                    } else {
                        nvme_layers += 1;
                        apex_layer_dev = Some(ApexLayerDev {
                            flags: hdr.flags,
                            payload_offset: hdr.payload_offset,
                            rel_offsets: hdr.rel_offsets.clone(),
                            host_meta: hdr.meta.clone(),
                            meta_dev: None,
                            suh_dev,
                            svh_dev,
                            vp_gains,
                        });
                        LayerStorage::NvmeFile { file }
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
                apex: apex_layer_dev,
            });
            if r.gate_w.0 != 0 {
                allocs.adopt(r.gate_w);
            }
            ordered_routers.push(r);
        }

        let overflow = if nvme_layers > 0 {
            let stage_slots = if mem_available_gib() > 8.0 {
                ROUTER_EXPERTS
            } else {
                64
            };
            let slab_bytes = if let Some(hdrs) = &apex_headers {
                let max_nvme_layer_bytes = hdrs
                    .iter()
                    .skip(resident_limit)
                    .map(|h| h.payload_bytes)
                    .max()
                    .unwrap_or(max_expert_bytes);
                if stage_slots >= ROUTER_EXPERTS {
                    max_nvme_layer_bytes
                } else {
                    max_nvme_layer_bytes.min(stage_slots * max_expert_bytes)
                }
            } else {
                stage_slots * max_expert_bytes
            };
            let slab_dev = allocs.alloc(gpu, slab_bytes.max(256))?;
            let pick_ptrs_dev = allocs.alloc(gpu, (max_t * TOP_K * 8).max(256))?;
            let (pick_meta_dev, expert_ptrs_dev, expert_meta_dev) =
                if format == Fq15Format::QtipApex {
                    (
                        Some(allocs.alloc(gpu, (max_t * TOP_K * 8).max(256))?),
                        Some(allocs.alloc(gpu, ROUTER_EXPERTS * 8)?),
                        Some(allocs.alloc(gpu, ROUTER_EXPERTS * 8)?),
                    )
                } else {
                    (None, None, None)
                };
            Some(Mutex::new(OverflowStage {
                max_unique: stage_slots,
                slab_bytes,
                slab_dev,
                pick_ptrs_dev,
                pick_meta_dev,
                expert_ptrs_dev,
                expert_meta_dev,
                host_buf: vec![0u8; max_expert_bytes],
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
            let (lut4096_dev, kept_shared_lut) = if let Some(sl) = shared_lut {
                (sl.lut4096_dev, Some(sl))
            } else {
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
                (lut4096_dev, None)
            };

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
            let (r3, r2, r4, apex) = if format == Fq15Format::QtipApex {
                let ak = QtipApexKernels {
                    fwht1024_bf16: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_fwht1024_bf16_to_f32_sm121")?,
                    fwht256_f32: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_fwht256_f32_batched_sm121")?,
                    gate_up_v2: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_gate_up_v2_sm121")?,
                    down_v2: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_down_combine_v2_sm121")?,
                    gate_up_v2_verify: gpu.kernel(
                        FQ15_TERNARY_MODULE,
                        "fq15_qtip_apex_gate_up_v2_verify_sm121",
                    )?,
                    down_v2_verify: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_down_v2_verify_sm121")?,
                    tc16_verify_gate_up: gpu.kernel(
                        FQ15_TERNARY_MODULE,
                        "fq15_qtip_apex_tc16_verify_gate_up_sm121",
                    )?,
                    tc16_verify_down: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_tc16_verify_down_sm121")?,
                    tc16_gate_up: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_tc16_gate_up_sm121")?,
                    tc16_down: gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_tc16_down_sm121")?,
                    tc64_gate_up: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_tc64_gate_up_sm121")?,
                    tc64_down: gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_tc64_down_sm121")?,
                };
                (None, None, None, Some(ak))
            } else {
                (
                    Some(load_rate("l12")?),
                    if format == Fq15Format::QtipWf {
                        Some(load_rate("b2")?)
                    } else {
                        None
                    },
                    if format == Fq15Format::QtipWf {
                        Some(load_rate("b4")?)
                    } else {
                        None
                    },
                    None,
                )
            };
            Some(QtipTurbo {
                lut4096_dev,
                _shared_lut: kept_shared_lut,
                sum_down_f32: gpu.kernel(FQ15_TERNARY_MODULE, "fq15_sum_down_f32_to_bf16_sm121")?,
                build_tiles_16: gpu
                    .kernel(FQ15_TERNARY_MODULE, "fq15_build_tc_tiles_bm16_sm121")?,
                build_tiles_64: gpu
                    .kernel(FQ15_TERNARY_MODULE, "fq15_build_tc_tiles_bm64_sm121")?,
                r3,
                r2,
                r4,
                apex,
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
            router_bf16_batch,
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
            activation_tap: None,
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

    fn invoke_activation_tap(&self, ops: &Ops, layer: usize, t: usize, y: DevicePtr) -> Result<()> {
        if let Some(tap) = &self.activation_tap {
            tap.on_pre_fwht(
                ops,
                layer,
                t,
                y,
                self.h_buf_dev,
                self.route_idx_dev,
                self.route_w_dev,
            )?;
        }
        Ok(())
    }

    fn launch_inter_fwht(&self, ops: &Ops, ld: &LayerFq15Dev, n_picks: usize) -> Result<()> {
        let gpu = ops.gpu;
        if let (Some(apex_ld), Some(qt)) = (&ld.apex, &self.qtip_turbo)
            && let Some(ak) = &qt.apex
            && (apex_ld.flags & QTIPA_FLAG_HAD_1024_256) != 0
        {
            return KernelLaunch::new(gpu, ak.fwht256_f32)
                .grid([(self.inter / 256) as u32, n_picks as u32, 1])
                .block([128, 1, 1])
                .arg_ptr(self.h_buf_dev)
                .arg_ptr(apex_ld.svh_dev)
                .arg_i32(n_picks as i32)
                .arg_i32(self.inter as i32)
                .launch(ops.stream);
        }
        KernelLaunch::new(gpu, self.fwht_f32)
            .grid([(self.inter / 128) as u32, n_picks as u32, 1])
            .block([32, 1, 1])
            .arg_ptr(self.h_buf_dev)
            .arg_u32(n_picks as u32)
            .arg_u32(self.inter as u32)
            .launch(ops.stream)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CUDA dispatch mirrors kernel parameter list for all 4 APEX regimes"
    )]
    fn launch_qtip_apex(
        &self,
        ops: &Ops,
        layer: usize,
        ld: &LayerFq15Dev,
        y: DevicePtr,
        expert_ptrs: DevicePtr,
        expert_meta: DevicePtr,
        t: usize,
        staged_mode: i32,
        out: DevicePtr,
    ) -> Result<()> {
        let gpu = ops.gpu;
        let qt = self
            .qtip_turbo
            .as_ref()
            .context("missing QtipTurbo for QtipApex")?;
        let ak = qt
            .apex
            .as_ref()
            .context("missing QtipApexKernels for QtipApex")?;
        let n_picks = t * TOP_K;
        if t == 1 {
            // Regime 1 (M=1 decode): APEX V2 half-warp + __ldg(LUT4096) + swiz16 SMEM
            // (10.2 KB / 5.1 KB SMEM -> 6 CTAs/SM, ~239 GB/s on GB10).
            let hidden_smem = ((self.hidden >> 1).div_ceil(256) * 256 * 4) as u32;
            let inter_smem = ((self.inter >> 1).div_ceil(256) * 256 * 4) as u32;
            KernelLaunch::new(gpu, ak.gate_up_v2)
                .grid([(self.inter as u32).div_ceil(16), n_picks as u32, 1])
                .block([256, 1, 1])
                .shared_mem(hidden_smem)
                .arg_ptr(qt.lut4096_dev)
                .arg_ptr(expert_ptrs)
                .arg_ptr(expert_meta)
                .arg_ptr(self.route_idx_dev)
                .arg_ptr(self.route_w_dev)
                .arg_ptr(self.x_rot_dev)
                .arg_ptr(self.h_buf_dev)
                .arg_i32(t as i32)
                .arg_i32(TOP_K as i32)
                .arg_i32(self.hidden as i32)
                .arg_i32(self.inter as i32)
                .arg_f32(self.swiglu_limit)
                .arg_i32(staged_mode)
                .launch(ops.stream)?;
            self.invoke_activation_tap(ops, layer, t, y)?;
            self.launch_inter_fwht(ops, ld, n_picks)?;
            KernelLaunch::new(gpu, ak.down_v2)
                .grid([(self.hidden as u32).div_ceil(16), t as u32, 1])
                .block([256, 1, 1])
                .shared_mem(inter_smem)
                .arg_ptr(qt.lut4096_dev)
                .arg_ptr(expert_ptrs)
                .arg_ptr(expert_meta)
                .arg_ptr(self.route_idx_dev)
                .arg_ptr(self.h_buf_dev)
                .arg_ptr(out)
                .arg_i32(t as i32)
                .arg_i32(TOP_K as i32)
                .arg_i32(self.hidden as i32)
                .arg_i32(self.inter as i32)
                .arg_i32(staged_mode)
                .launch(ops.stream)?;
        } else if t <= 16 {
            // Regime 2 (M=2..16 DSpark verify & batched decode): single-read hybrid dispatch.
            // `v2_verify` handles all `m_cnt <= 4` tiles in ONE pass at F32 precision (so `t <= 4`
            // including C=4 plain decode runs as a single launch with zero wave-drain overhead and
            // exact M=1 parity). For `t >= 5`, zero-`s_lut` `tc16_verify` (`21,760 B` SMEM -> 4
            // CTAs/SM, `0` spills) handles ultra-hot `m_cnt >= 5` tiles in ONE weight read.
            let max_tiles = (n_picks.min(ROUTER_EXPERTS) + (n_picks / 16)) as u32;
            const APEX_VERIFY_SMEM: u32 = 20_480;
            const TC16_VERIFY_SMEM: u32 = (16 + 64) * 136 * 2;
            KernelLaunch::new(gpu, qt.build_tiles_16)
                .grid([1, 1, 1])
                .block([384, 1, 1])
                .arg_ptr(self.route_idx_dev)
                .arg_ptr(qt.sorted_picks_dev)
                .arg_ptr(qt.tc_tiles_dev)
                .arg_i32(n_picks as i32)
                .launch(ops.stream)?;
            KernelLaunch::new(gpu, ak.gate_up_v2_verify)
                .grid([(self.inter as u32).div_ceil(16), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(APEX_VERIFY_SMEM)
                .arg_ptr(qt.lut4096_dev)
                .arg_ptr(expert_ptrs)
                .arg_ptr(expert_meta)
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
            if t >= 5 {
                KernelLaunch::new(gpu, ak.tc16_verify_gate_up)
                    .grid([(self.inter as u32).div_ceil(64), max_tiles, 1])
                    .block([256, 1, 1])
                    .shared_mem(TC16_VERIFY_SMEM)
                    .arg_ptr(qt.lut4096_dev)
                    .arg_ptr(expert_ptrs)
                    .arg_ptr(expert_meta)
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
            }
            self.invoke_activation_tap(ops, layer, t, y)?;
            self.launch_inter_fwht(ops, ld, n_picks)?;
            KernelLaunch::new(gpu, ak.down_v2_verify)
                .grid([(self.hidden as u32).div_ceil(16), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(APEX_VERIFY_SMEM)
                .arg_ptr(qt.lut4096_dev)
                .arg_ptr(expert_ptrs)
                .arg_ptr(expert_meta)
                .arg_ptr(qt.sorted_picks_dev)
                .arg_ptr(qt.tc_tiles_dev)
                .arg_ptr(self.h_buf_dev)
                .arg_ptr(qt.down_picks_dev)
                .arg_i32(self.hidden as i32)
                .arg_i32(self.inter as i32)
                .launch(ops.stream)?;
            if t >= 5 {
                KernelLaunch::new(gpu, ak.tc16_verify_down)
                    .grid([(self.hidden as u32).div_ceil(64), max_tiles, 1])
                    .block([256, 1, 1])
                    .shared_mem(TC16_VERIFY_SMEM)
                    .arg_ptr(qt.lut4096_dev)
                    .arg_ptr(expert_ptrs)
                    .arg_ptr(expert_meta)
                    .arg_ptr(qt.sorted_picks_dev)
                    .arg_ptr(qt.tc_tiles_dev)
                    .arg_ptr(self.h_buf_dev)
                    .arg_ptr(qt.down_picks_dev)
                    .arg_i32(self.hidden as i32)
                    .arg_i32(self.inter as i32)
                    .launch(ops.stream)?;
            }
            KernelLaunch::new(gpu, qt.sum_down_f32)
                .grid([(self.hidden as u32).div_ceil(256), t as u32, 1])
                .block([256, 1, 1])
                .arg_ptr(qt.down_picks_dev)
                .arg_ptr(out)
                .arg_i32(t as i32)
                .arg_i32(TOP_K as i32)
                .arg_i32(self.hidden as i32)
                .launch(ops.stream)?;
        } else if t <= 768 {
            // Regime 3 (M=17..768 short/med prefill): APEX TC16 Tensor-Core m16n8k16 with 16 KB
            // SMEM `s_lut` (38.1 KB SMEM -> zero L1 contention with `x_rot` and weights).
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
            KernelLaunch::new(gpu, ak.tc16_gate_up)
                .grid([(self.inter as u32).div_ceil(64), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(TC16_SMEM)
                .arg_ptr(qt.lut4096_dev)
                .arg_ptr(expert_ptrs)
                .arg_ptr(expert_meta)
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
            self.invoke_activation_tap(ops, layer, t, y)?;
            self.launch_inter_fwht(ops, ld, n_picks)?;
            KernelLaunch::new(gpu, ak.tc16_down)
                .grid([(self.hidden as u32).div_ceil(64), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(TC16_SMEM)
                .arg_ptr(qt.lut4096_dev)
                .arg_ptr(expert_ptrs)
                .arg_ptr(expert_meta)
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
            // Regime 4 (t > 768 long prefill): APEX TC64 Dual-B Tensor-Core with 16 KB SMEM
            // `s_lut` (44.0 KB SMEM -> zero L1 cache contention on long prompts).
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
            KernelLaunch::new(gpu, ak.tc64_gate_up)
                .grid([(self.inter as u32).div_ceil(64), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(TC64_SMEM)
                .arg_ptr(qt.lut4096_dev)
                .arg_ptr(expert_ptrs)
                .arg_ptr(expert_meta)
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
            self.invoke_activation_tap(ops, layer, t, y)?;
            self.launch_inter_fwht(ops, ld, n_picks)?;
            KernelLaunch::new(gpu, ak.tc64_down)
                .grid([(self.hidden as u32).div_ceil(128), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(TC64_SMEM)
                .arg_ptr(qt.lut4096_dev)
                .arg_ptr(expert_ptrs)
                .arg_ptr(expert_meta)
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_e8_mixed(
        &self,
        ops: &Ops,
        layer: usize,
        ldev: &LayerFq15Dev,
        y: DevicePtr,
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

        self.invoke_activation_tap(ops, layer, t, y)?;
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
        if let (Some(b), Some(rb)) = (router.gate_w_bf16, self.router_bf16_batch)
            && (2..=16).contains(&t)
        {
            KernelLaunch::new(gpu, rb)
                .grid([(ROUTER_EXPERTS as u32).div_ceil(ROUTER_WARPS), 1, 1])
                .block([32 * ROUTER_WARPS, 1, 1])
                .arg_ptr(y)
                .arg_ptr(b)
                .arg_ptr(self.logits_dev)
                .arg_i32(t as i32)
                .launch(ops.stream)?;
        } else {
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
        }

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

        // 2. Batched BF16 -> F32 input rotation (FWHT-1024+suh for APEX had_1024_256, else FWHT-128)
        if let (Some(apex_ld), Some(qt)) = (&ld.apex, &self.qtip_turbo)
            && let Some(ak) = &qt.apex
            && (apex_ld.flags & QTIPA_FLAG_HAD_1024_256) != 0
        {
            KernelLaunch::new(gpu, ak.fwht1024_bf16)
                .grid([(self.hidden / 1024) as u32, t as u32, 1])
                .block([256, 1, 1])
                .arg_ptr(y)
                .arg_ptr(self.x_rot_dev)
                .arg_ptr(apex_ld.suh_dev)
                .arg_i32(t as i32)
                .arg_i32(self.hidden as i32)
                .launch(ops.stream)?;
        } else {
            KernelLaunch::new(gpu, self.fwht_bf16)
                .grid([(self.hidden / 128) as u32, t as u32, 1])
                .block([32, 1, 1])
                .arg_ptr(y)
                .arg_ptr(self.x_rot_dev)
                .arg_u32(t as u32)
                .arg_u32(self.hidden as u32)
                .launch(ops.stream)?;
        }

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

                self.invoke_activation_tap(ops, layer, t, y)?;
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
            (Fq15Format::QtipApex, LayerStorage::Resident { expert_ptrs, .. }) => {
                let apex_ld = ld.apex.as_ref().context("missing ApexLayerDev")?;
                let meta_dev = apex_ld
                    .meta_dev
                    .context("missing resident APEX expert_meta")?;
                self.launch_qtip_apex(ops, layer, ld, y, *expert_ptrs, meta_dev, t, 0, out)?;
            }
            (Fq15Format::QtipApex, LayerStorage::NvmeFile { file }) => {
                let apex_ld = ld.apex.as_ref().context("missing ApexLayerDev")?;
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

                let mut eid_to_addr: HashMap<usize, u64> = HashMap::new();
                let mut cur_off = 0usize;
                let mut pick_ptrs = Vec::with_capacity(n_picks);
                let mut pick_meta_bytes = Vec::with_capacity(n_picks * 8);
                let mut staged_expert_ptrs = vec![0u64; ROUTER_EXPERTS];
                let mut staged_expert_meta_bytes = vec![0u8; ROUTER_EXPERTS * 8];
                let mut unique_jobs: Vec<(u64, usize, usize, ApexExpertMeta)> =
                    Vec::with_capacity(n_picks.min(ROUTER_EXPERTS));
                for &eid in &eids {
                    let meta = apex_ld.host_meta[eid];
                    let addr = if let Some(&a) = eid_to_addr.get(&eid) {
                        a
                    } else {
                        ensure!(
                            eid_to_addr.len() < stage.max_unique,
                            "overflow stage capacity {} exceeded on APEX layer {layer}",
                            stage.max_unique
                        );
                        let rel_start = apex_ld.rel_offsets[eid];
                        let exp_len = (apex_ld.rel_offsets[eid + 1] - rel_start) as usize;
                        ensure!(
                            cur_off + exp_len <= stage.slab_bytes,
                            "overflow slab bytes {} exceeded on APEX layer {layer} (need {})",
                            stage.slab_bytes,
                            cur_off + exp_len
                        );
                        let file_off = apex_ld.payload_offset + rel_start;
                        let dst = DevicePtr(stage.slab_dev.0 + (cur_off as u64));
                        unique_jobs.push((file_off, cur_off, exp_len, meta));
                        cur_off += exp_len;
                        eid_to_addr.insert(eid, dst.0);
                        staged_expert_ptrs[eid] = dst.0;
                        staged_expert_meta_bytes[eid * 8..(eid + 1) * 8]
                            .copy_from_slice(&meta.to_le_bytes());
                        dst.0
                    };
                    pick_ptrs.push(addr);
                    pick_meta_bytes.extend_from_slice(&meta.to_le_bytes());
                }

                // Parallel NVMe pread + batched H2D in bounded 8-expert waves (~96 MB max host
                // buffer) so multi-queue NVMe bandwidth is saturated without RAM bloat on prefill.
                const NVME_PREAD_WAVE: usize = 8;
                let apply_vp = !apex_ld.vp_gains.is_identity();
                let vp_gains = apex_ld.vp_gains;
                let hidden = self.hidden;
                let inter = self.inter;
                for wave in unique_jobs.chunks(NVME_PREAD_WAVE) {
                    let wave_dst_off = wave[0].1;
                    let wave_bytes: usize = wave.iter().map(|j| j.2).sum();
                    if stage.host_buf.len() < wave_bytes {
                        stage.host_buf.resize(wave_bytes, 0);
                    }
                    let mut rest = &mut stage.host_buf[..wave_bytes];
                    let mut slices: Vec<(u64, ApexExpertMeta, &mut [u8])> =
                        Vec::with_capacity(wave.len());
                    for &(file_off, _, exp_len, meta) in wave {
                        let (head, tail) = rest.split_at_mut(exp_len);
                        slices.push((file_off, meta, head));
                        rest = tail;
                    }
                    std::thread::scope(|scope| -> Result<()> {
                        let mut handles = Vec::with_capacity(slices.len().saturating_sub(1));
                        let mut iter = slices.into_iter();
                        let first = iter.next();
                        for (file_off, meta, buf) in iter {
                            handles.push(scope.spawn(move || -> Result<()> {
                                file.read_exact_at(buf, file_off)?;
                                if apply_vp {
                                    scale_apex_expert_rscales(buf, hidden, inter, meta, vp_gains);
                                }
                                Ok(())
                            }));
                        }
                        if let Some((file_off, meta, buf)) = first {
                            file.read_exact_at(buf, file_off)?;
                            if apply_vp {
                                scale_apex_expert_rscales(buf, hidden, inter, meta, vp_gains);
                            }
                        }
                        for h in handles {
                            h.join()
                                .map_err(|_| anyhow::anyhow!("NVMe pread worker panicked"))??;
                        }
                        Ok(())
                    })?;
                    let wave_dst = DevicePtr(stage.slab_dev.0 + (wave_dst_off as u64));
                    gpu.copy_h2d(&stage.host_buf[..wave_bytes], wave_dst)?;
                }
                drop_page_cache(file);

                if t == 1 {
                    let ptr_bytes: Vec<u8> =
                        pick_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let pick_meta_dev = stage
                        .pick_meta_dev
                        .context("missing overflow pick_meta_dev for QtipApex")?;
                    gpu.copy_h2d(&ptr_bytes, stage.pick_ptrs_dev)?;
                    gpu.copy_h2d(&pick_meta_bytes, pick_meta_dev)?;
                    self.launch_qtip_apex(
                        ops,
                        layer,
                        ld,
                        y,
                        stage.pick_ptrs_dev,
                        pick_meta_dev,
                        t,
                        1,
                        out,
                    )?;
                } else {
                    let ptr_bytes: Vec<u8> = staged_expert_ptrs
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect();
                    let expert_ptrs_dev = stage
                        .expert_ptrs_dev
                        .context("missing overflow expert_ptrs_dev for QtipApex")?;
                    let expert_meta_dev = stage
                        .expert_meta_dev
                        .context("missing overflow expert_meta_dev for QtipApex")?;
                    gpu.copy_h2d(&ptr_bytes, expert_ptrs_dev)?;
                    gpu.copy_h2d(&staged_expert_meta_bytes, expert_meta_dev)?;
                    self.launch_qtip_apex(
                        ops,
                        layer,
                        ld,
                        y,
                        expert_ptrs_dev,
                        expert_meta_dev,
                        t,
                        0,
                        out,
                    )?;
                }
                gpu.synchronize(ops.stream)?;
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
                        self.invoke_activation_tap(ops, layer, t, y)?;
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
                        self.invoke_activation_tap(ops, layer, t, y)?;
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
                        self.invoke_activation_tap(ops, layer, t, y)?;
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

                    self.invoke_activation_tap(ops, layer, t, y)?;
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

                    self.invoke_activation_tap(ops, layer, t, y)?;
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
                    let cb = self.codebook_e811.context("missing e8 codebook")?;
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

                    self.invoke_activation_tap(ops, layer, t, y)?;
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
                self.launch_e8_mixed(ops, layer, ld, y, *expert_ptrs, t, 0, out)?;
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

                self.launch_e8_mixed(ops, layer, ld, y, stage.pick_ptrs_dev, t, 1, out)?;
                gpu.synchronize(ops.stream)?;
            }
            _ => anyhow::bail!("invalid Fq15RoutedMoe format/storage combination"),
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_qtipa_header_for_experts(
        num_experts: usize,
        flags: u32,
        payload_offset: u64,
        absolute_offsets: bool,
    ) -> (Vec<u8>, u64) {
        let hidden = 5120usize;
        let inter = 2304usize;
        let hdr_bytes = qtipa_header_bytes(num_experts);
        let meta_base = 32 + (num_experts + 1) * 8;
        let mut hdr = vec![0u8; hdr_bytes];
        hdr[0..8].copy_from_slice(QTIPA_MAGIC);
        hdr[8..12].copy_from_slice(&flags.to_le_bytes());
        hdr[12..16].copy_from_slice(&(num_experts as u32).to_le_bytes());
        hdr[16..20].copy_from_slice(&(hidden as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(inter as u32).to_le_bytes());
        hdr[24..32].copy_from_slice(&payload_offset.to_le_bytes());

        let base = if absolute_offsets { payload_offset } else { 0 };
        let mut rel = 0u64;
        for eid in 0..num_experts {
            let b_gu = 2u8 + (eid % 6) as u8;
            let b_dn = 2u8 + ((eid * 3 + 1) % 6) as u8;
            let w2_off = (2 * apex_mat_bytes(inter, hidden, b_gu)) as u32;
            let exp_sz = apex_expert_bytes(hidden, inter, b_gu, b_dn) as u64;
            let off_pos = 32 + eid * 8;
            hdr[off_pos..off_pos + 8].copy_from_slice(&(base + rel).to_le_bytes());
            let meta = ApexExpertMeta {
                b_gu,
                b_dn,
                flags: 0,
                w2_off,
            };
            let meta_pos = meta_base + eid * 8;
            hdr[meta_pos..meta_pos + 8].copy_from_slice(&meta.to_le_bytes());
            rel += exp_sz;
        }
        let end_pos = 32 + num_experts * 8;
        hdr[end_pos..end_pos + 8].copy_from_slice(&(base + rel).to_le_bytes());
        (hdr, payload_offset + rel)
    }

    fn build_synthetic_qtipa_header(
        flags: u32,
        payload_offset: u64,
        absolute_offsets: bool,
    ) -> (Vec<u8>, u64) {
        build_synthetic_qtipa_header_for_experts(
            ROUTER_EXPERTS,
            flags,
            payload_offset,
            absolute_offsets,
        )
    }

    #[test]
    fn qtipa_header_bytes_matches_backbone_and_mtp_layouts() {
        assert_eq!(qtipa_header_bytes(384), 6192);
        assert_eq!(qtipa_header_bytes(128), 2096);
    }

    #[test]
    fn qtipa_header_parses_128_expert_mtp_layout() {
        let flags =
            QTIPA_FLAG_HAS_SUH | QTIPA_FLAG_HAS_SVH | QTIPA_FLAG_VP_BAKED | QTIPA_FLAG_HAD_1024_256;
        // 2096 header + 640 suh + 288 svh = 3024 (16B aligned).
        let payload_offset = 3024u64;
        let (hdr_rel, len_rel) =
            build_synthetic_qtipa_header_for_experts(128, flags, payload_offset, false);
        assert_eq!(hdr_rel.len(), 2096);
        let parsed = parse_qtipa_header_for_experts(&hdr_rel, len_rel, 128, 5120, 2304)
            .expect("128-expert MTP QTIPA001 header");
        assert_eq!(parsed.flags, flags);
        assert_eq!(parsed.payload_offset, 3024);
        assert_eq!(parsed.rel_offsets.len(), 129);
        assert_eq!(parsed.rel_offsets[0], 0);
        assert_eq!(parsed.meta.len(), 128);
        assert_eq!(parsed.meta[0].b_gu, 2);
        assert_eq!(parsed.meta[5].b_gu, 7);
        assert_eq!(parsed.meta[127].b_dn, 2 + ((127 * 3 + 1) % 6) as u8);

        let (hdr_abs, len_abs) =
            build_synthetic_qtipa_header_for_experts(128, flags, payload_offset, true);
        let parsed_abs = parse_qtipa_header_for_experts(&hdr_abs, len_abs, 128, 5120, 2304)
            .expect("128-expert absolute offsets");
        assert_eq!(parsed_abs.rel_offsets, parsed.rel_offsets);
        assert_eq!(parsed_abs.meta, parsed.meta);
        assert_eq!(parsed_abs.payload_bytes, parsed.payload_bytes);

        // Rejects mismatched expert count (384 header passed to 128-expert parser).
        let (hdr384, len384) = build_synthetic_qtipa_header(flags, 7120, false);
        assert!(parse_qtipa_header_for_experts(&hdr384, len384, 128, 5120, 2304).is_err());

        // Rejects payload_offset < 2096 + 640 + 288 = 3024.
        let (hdr_short_off, len_short_off) =
            build_synthetic_qtipa_header_for_experts(128, flags, 3008, false);
        assert!(
            parse_qtipa_header_for_experts(&hdr_short_off, len_short_off, 128, 5120, 2304).is_err()
        );
    }

    #[test]
    fn qtipa_header_parses_relative_and_absolute_offsets() {
        let flags = QTIPA_FLAG_HAS_SUH | QTIPA_FLAG_HAS_SVH | QTIPA_FLAG_HAD_1024_256;
        let (hdr_rel, len_rel) = build_synthetic_qtipa_header(flags, 7120, false);
        let parsed_rel = parse_qtipa_header(&hdr_rel, len_rel, 5120, 2304).expect("relative hdr");
        assert_eq!(parsed_rel.payload_offset, 7120);
        assert_eq!(parsed_rel.rel_offsets[0], 0);
        assert_eq!(parsed_rel.meta[0].b_gu, 2);
        assert_eq!(parsed_rel.meta[5].b_gu, 7);

        let (hdr_abs, len_abs) = build_synthetic_qtipa_header(flags, 7120, true);
        let parsed_abs = parse_qtipa_header(&hdr_abs, len_abs, 5120, 2304).expect("absolute hdr");
        assert_eq!(parsed_abs.rel_offsets, parsed_rel.rel_offsets);
        assert_eq!(parsed_abs.meta, parsed_rel.meta);
        assert_eq!(parsed_abs.max_expert_bytes, parsed_rel.max_expert_bytes);
    }

    #[test]
    fn qtipa_header_rejects_corrupted_magic_and_rates() {
        let (mut hdr, file_len) = build_synthetic_qtipa_header(0, 6192, false);
        hdr[0] = b'X';
        assert!(parse_qtipa_header(&hdr, file_len, 5120, 2304).is_err());

        let (mut hdr2, file_len2) = build_synthetic_qtipa_header(0, 6192, false);
        hdr2[3112] = 8; // invalid b_gu = 8
        assert!(parse_qtipa_header(&hdr2, file_len2, 5120, 2304).is_err());

        // Sign flags without had_1024_256 must fail loudly
        let (hdr3, file_len3) = build_synthetic_qtipa_header(QTIPA_FLAG_HAS_SUH, 7120, false);
        assert!(parse_qtipa_header(&hdr3, file_len3, 5120, 2304).is_err());
    }

    #[test]
    fn apex_vp_gains_respect_baked_flag_and_overrides() {
        let unbaked = ApexVpGains::from_env_with_reader(false, |_| None);
        assert!((unbaked.for_bits(2) - 1.16).abs() < 1e-6);
        assert!((unbaked.for_bits(3) - 1.12).abs() < 1e-6);
        assert!((unbaked.for_bits(4) - 1.055).abs() < 1e-6);
        assert!((unbaked.for_bits(5) - 1.025).abs() < 1e-6);
        assert!((unbaked.for_bits(6) - 1.01).abs() < 1e-6);
        assert!((unbaked.for_bits(7) - 1.00).abs() < 1e-6);
        assert!(!unbaked.is_identity());

        let baked = ApexVpGains::from_env_with_reader(true, |_| None);
        assert!(baked.is_identity());

        let baked_override = ApexVpGains::from_env_with_reader(true, |k| match k {
            "ATLAS_DSV41_VP5_GAIN" => Some(1.04),
            _ => None,
        });
        assert!((baked_override.for_bits(5) - 1.04).abs() < 1e-6);
        assert!((baked_override.for_bits(3) - 1.00).abs() < 1e-6);
        assert!(!baked_override.is_identity());
    }

    #[test]
    fn scale_apex_expert_rscales_scales_only_rscale_regions() {
        let hidden = 5120usize;
        let inter = 2304usize;
        let meta = ApexExpertMeta {
            b_gu: 3,
            b_dn: 5,
            flags: 0,
            w2_off: (2 * apex_mat_bytes(inter, hidden, 3)) as u32,
        };
        let total = apex_expert_bytes(hidden, inter, 3, 5);
        let mut buf = vec![0xAAu8; total];

        let w1_pack = inter * (hidden / 128) * 24;
        let w1_mat = w1_pack + inter * 4;
        let w2_off = meta.w2_off as usize;
        let w2_pack = hidden * (inter / 128) * 40;

        for (start, count) in [
            (w1_pack, inter),
            (w1_mat + w1_pack, inter),
            (w2_off + w2_pack, hidden),
        ] {
            for i in 0..count {
                buf[start + i * 4..start + (i + 1) * 4].copy_from_slice(&2.0f32.to_le_bytes());
            }
        }
        let gains = ApexVpGains {
            gains: [1.0, 1.0, 1.16, 1.12, 1.055, 1.025, 1.01, 1.00],
        };
        scale_apex_expert_rscales(&mut buf, hidden, inter, meta, gains);

        // Packed bytes untouched
        assert_eq!(buf[0], 0xAA);
        assert_eq!(buf[w1_pack - 1], 0xAA);
        assert_eq!(buf[w2_off], 0xAA);
        // Rscales scaled by exact per-rate gains
        let r1 = f32::from_le_bytes(buf[w1_pack..w1_pack + 4].try_into().expect("4B"));
        let r3 = f32::from_le_bytes(
            buf[w1_mat + w1_pack..w1_mat + w1_pack + 4]
                .try_into()
                .expect("4B"),
        );
        let r2 = f32::from_le_bytes(
            buf[w2_off + w2_pack..w2_off + w2_pack + 4]
                .try_into()
                .expect("4B"),
        );
        assert!((r1 - 2.24).abs() < 1e-5, "r1={r1}");
        assert!((r3 - 2.24).abs() < 1e-5, "r3={r3}");
        assert!((r2 - 2.05).abs() < 1e-5, "r2={r2}");
    }

    #[test]
    fn uma_headroom_tracks_mem_floor_and_explicit_override() {
        assert!((uma_headroom_gib_from(|_| None) - 13.5).abs() < 1e-6);
        assert!(
            (uma_headroom_gib_from(|k| (k == "FLUX_MEM_FLOOR_MIB").then(|| "10240".into())) - 11.5)
                .abs()
                < 1e-6
        );
        assert!(
            (uma_headroom_gib_from(|k| (k == "FLUX_MEM_FLOOR_MIB").then(|| "4096".into())) - 10.5)
                .abs()
                < 1e-6
        );
        assert!(
            (uma_headroom_gib_from(|k| {
                (k == "ATLAS_DSV41_E811_HEADROOM_GIB").then(|| "6.0".into())
            }) - 6.0)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn resident_limit_avoids_overflow_slab_overshoot() {
        let layers = [2_000usize, 2_000, 2_000, 3_500];
        // Exact fit for all 4 layers: zero overflow slab needed.
        assert_eq!(resolve_resident_limit(&layers, 9_500), 4);
        // 1 byte short of all 4: 3 resident + 3,500 slab == 9,500 > 9,499, so falls back to 2
        // resident + 3,500 slab == 7,500 <= 9,499 (never exceeds budget).
        assert_eq!(resolve_resident_limit(&layers, 9_499), 2);
        // 7,500 fits 2 resident (4,000) + 3,500 slab cleanly.
        assert_eq!(resolve_resident_limit(&layers, 7_500), 2);
        // Budget smaller than a single tail slab yields 0 resident.
        assert_eq!(resolve_resident_limit(&layers, 1_000), 0);
    }
}
