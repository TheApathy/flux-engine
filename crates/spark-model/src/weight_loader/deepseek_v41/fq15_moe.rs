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
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use serde_json::Value;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle, PinnedHostBuffer};
use spark_runtime::kernel_args::KernelLaunch;

use super::device_allocs::{DeviceAllocs, SharedGpu};
use super::fq15_complement_lut::{
    Fq15ComplementLutPolicy, Fq15ComplementMoeDownArgs, Fq15ComplementMoeGateUpArgs,
    Fq15ComplementMoeKernels, launch_fq15_complement_moe_down_combine_bf16,
    launch_fq15_complement_moe_gate_up_swiglu,
};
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
/// FWHT (`h_pre_fwht_f32` holds `[t * TOP_K, inter]` unrotated SwiGLU outputs in FP32,
/// `y_bf16` holds `[t, hidden]` unrotated layer inputs in BF16, and `router_logits_f32` holds
/// `[t, ROUTER_EXPERTS]` teacher router pre-activations `y @ W_g^T` in FP32).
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
        router_logits_f32: DevicePtr,
        route_idx: DevicePtr,
        route_w: DevicePtr,
    ) -> Result<()>;
}

const QTIPA_MAGIC: &[u8; 8] = b"QTIPA001";
const QTIPA2_MAGIC: &[u8; 8] = b"QTIPA002";

/// On-disk payload layout of a `QTIPA*` MoE shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QtipaLayout {
    /// `QTIPA001`: row-major `[N, K/128, 8*B]` + FP32 `rscale[N]`.
    RowMajorV1,
    /// `QTIPA002`: coalesced `uint2`-plane `[N/32, K/128, B, 32]` + FP32 `rscale[N]`.
    PlaneU64V2,
}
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

/// Per-rate variance-preserving amplitude restoration gains for `B in 1..=7`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ApexVpGains {
    gains: [f32; 8],
}

impl ApexVpGains {
    pub(crate) const fn uniform(gain: f32) -> Self {
        Self {
            gains: [1.0, gain, gain, gain, gain, gain, gain, gain],
        }
    }

    pub(crate) fn from_env_with_reader(
        vp_baked: bool,
        read_var: impl FnMut(&str) -> Option<f32>,
    ) -> Self {
        Self::from_env_with_reader_mode(vp_baked, false, read_var)
    }

    pub(crate) fn from_env_with_reader_mode(
        vp_baked: bool,
        ldlq_mild: bool,
        mut read_var: impl FnMut(&str) -> Option<f32>,
    ) -> Self {
        let mut gains = if vp_baked {
            [1.0f32; 8]
        } else if ldlq_mild {
            [1.0, 1.12, 1.056, 1.042, 1.0193, 1.0088, 1.0035, 1.00]
        } else {
            [1.0, 1.22, 1.16, 1.12, 1.055, 1.025, 1.01, 1.00]
        };
        if let Some(v) = read_var("ATLAS_DSV41_VP1_GAIN") {
            gains[1] = v;
        }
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

    pub(crate) fn from_env_for_manifest(vp_baked: bool, ldlq_mild: bool) -> Self {
        Self::from_env_with_reader_mode(vp_baked, ldlq_mild, |name| {
            std::env::var(name).ok().and_then(|s| s.trim().parse().ok())
        })
    }

    pub(crate) fn for_bits(self, bits: u8) -> f32 {
        self.gains[usize::from(bits)]
    }

    pub(crate) fn is_identity(self) -> bool {
        (1..=7).all(|b| (self.gains[b] - 1.0).abs() <= 1e-6)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct QtipaHeader {
    pub(crate) layout: QtipaLayout,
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
    let layout = match &header[0..8] {
        m if m == QTIPA_MAGIC => QtipaLayout::RowMajorV1,
        m if m == QTIPA2_MAGIC => QtipaLayout::PlaneU64V2,
        other => anyhow::bail!("invalid QTIPA magic: {other:?}"),
    };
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
        payload_offset.checked_add(rel_offsets[expected_experts]) == Some(file_len),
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
            (1..=7).contains(&m.b_gu) && (1..=7).contains(&m.b_dn),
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
    if layout == QtipaLayout::PlaneU64V2 {
        ensure!(
            hidden.is_multiple_of(128) && inter.is_multiple_of(128),
            "QTIPA002 requires hidden and inter divisible by 128, got ({hidden}, {inter})"
        );
    }
    Ok(QtipaHeader {
        layout,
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
    layout: QtipaLayout,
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
    /// Per-expert hot/cold pinning: hottest experts stay pinned in GPU UMA; cold experts load
    /// on demand into the shared global [`ExpertLruCache`] via persistent `O_DIRECT` (with
    /// buffered `pread` fallback) into pinned host staging + async H2D DMA.
    HybridExpert {
        direct_file: Option<File>,
        file: File,
        expert_ptrs_dev: DevicePtr,
        resident_ptrs: Vec<Option<u64>>,
    },
}

/// Number of concurrent cold-expert NVMe reads issued per wave in `HybridExpert` mode.
const HYBRID_NVME_WAVE: usize = 8;
/// Page / logical block alignment required for Linux `O_DIRECT` reads.
const DIRECT_IO_ALIGN: usize = 4096;

#[cfg(target_os = "linux")]
fn open_direct_read(path: &Path) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;
    // Architecture-specific Linux `O_DIRECT` (`<bits/fcntl.h>`):
    // aarch64/arm = 0o200000 (0x10000), x86_64/generic = 0o040000 (0x4000).
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECT: i32 = 0o200000;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    const O_DIRECT: i32 = 0o040000;
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(path)
        .ok()
}

#[cfg(not(target_os = "linux"))]
fn open_direct_read(_path: &Path) -> Option<File> {
    None
}

/// Reads `[file_off .. file_off + len)` into `aligned_slot`, using 4 KiB-aligned `O_DIRECT` when
/// `direct_file` is open and `aligned_slot` is 4 KiB-aligned, falling back transparently to
/// `buffered_file`. Returns the byte offset inside `aligned_slot` where the payload begins.
fn read_expert_aligned(
    direct_file: Option<&File>,
    buffered_file: &File,
    aligned_slot: &mut [u8],
    file_off: u64,
    len: usize,
) -> Result<usize> {
    let align = DIRECT_IO_ALIGN as u64;
    let win_start = (file_off / align) * align;
    let slice_off = (file_off - win_start) as usize;
    let win_len = (slice_off + len).next_multiple_of(DIRECT_IO_ALIGN);
    let buf_aligned = (aligned_slot.as_ptr() as usize).is_multiple_of(DIRECT_IO_ALIGN);
    if let Some(df) = direct_file
        && buf_aligned
        && win_len <= aligned_slot.len()
    {
        let mut got = 0usize;
        let mut ok = true;
        while got < slice_off + len {
            match df.read_at(&mut aligned_slot[got..win_len], win_start + got as u64) {
                Ok(0) => {
                    ok = false;
                    break;
                }
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return Ok(slice_off);
        }
    }
    buffered_file.read_exact_at(&mut aligned_slot[..len], file_off)?;
    Ok(0)
}

/// LRU entry tracking one cold expert staged inside [`ExpertLruCache::slab_dev`].
struct LruSlot {
    owner: Option<(usize, usize)>,
    last_used: u64,
}

/// Global GPU LRU pool shared across all `LayerStorage::HybridExpert` layers.
struct ExpertLruCache {
    gpu: Option<SharedGpu>,
    slab_dev: DevicePtr,
    slot_bytes: usize,
    slots: Vec<LruSlot>,
    key_to_slot: HashMap<(usize, usize), usize>,
    /// Shadow copy of each layer's `u64[384]` device pointer table (patched on cache miss/evict).
    layer_ptrs_host: Vec<Vec<u64>>,
    /// Per-layer dirty flag for `layer_ptrs_host` whenever an eviction touched that layer.
    layer_ptrs_dirty: Vec<bool>,
    clock: u64,
    hits_uma: u64,
    hits_lru: u64,
    misses_nvme: u64,
    /// Page-locked 4 KiB-aligned staging pool for `HYBRID_NVME_WAVE` parallel `O_DIRECT` reads
    /// + async `cuMemcpyHtoDAsync_v2` transfers (`None` in unit tests or if pinned alloc fails).
    pinned_staging: Option<PinnedHostBuffer>,
    staging_align_off: usize,
    staging_stride: usize,
    /// Page-locked `[ROUTER_EXPERTS]` u64 pointer table bounce buffer for async H2D ptr updates.
    ptrs_pinned: Option<PinnedHostBuffer>,
    /// Stream currently reading `pinned_staging` asynchronously (must sync before reuse or drop).
    pinned_in_flight_stream: Option<u64>,
    /// Stream currently reading `ptrs_pinned` asynchronously (must sync before reuse or drop).
    ptrs_in_flight_stream: Option<u64>,
    /// Fallback pageable host buffer used only when `pinned_staging` is unavailable.
    host_buf: Vec<u8>,
}

impl Drop for ExpertLruCache {
    fn drop(&mut self) {
        let Some(gpu) = &self.gpu else {
            return;
        };
        let s1 = self.pinned_in_flight_stream.take();
        let s2 = self.ptrs_in_flight_stream.take();
        if s1.is_some() || s2.is_some() {
            let _ = gpu.bind_to_thread();
        }
        if let Some(stream) = s1 {
            let _ = gpu.synchronize(stream);
        }
        if let Some(stream) = s2
            && s2 != s1
        {
            let _ = gpu.synchronize(stream);
        }
    }
}

impl ExpertLruCache {
    #[cfg(test)]
    fn new(
        slab_dev: DevicePtr,
        slot_bytes: usize,
        num_slots: usize,
        layer_ptrs_host: Vec<Vec<u64>>,
    ) -> Self {
        let num_layers = layer_ptrs_host.len();
        let staging_stride = (slot_bytes + 2 * DIRECT_IO_ALIGN).next_multiple_of(DIRECT_IO_ALIGN);
        Self {
            gpu: None,
            slab_dev,
            slot_bytes,
            slots: (0..num_slots)
                .map(|_| LruSlot {
                    owner: None,
                    last_used: 0,
                })
                .collect(),
            key_to_slot: HashMap::with_capacity(num_slots),
            layer_ptrs_host,
            layer_ptrs_dirty: vec![false; num_layers],
            clock: 0,
            hits_uma: 0,
            hits_lru: 0,
            misses_nvme: 0,
            pinned_staging: None,
            staging_align_off: 0,
            staging_stride,
            ptrs_pinned: None,
            pinned_in_flight_stream: None,
            ptrs_in_flight_stream: None,
            host_buf: Vec::new(),
        }
    }

    fn with_gpu(
        gpu: SharedGpu,
        slab_dev: DevicePtr,
        slot_bytes: usize,
        num_slots: usize,
        layer_ptrs_host: Vec<Vec<u64>>,
    ) -> Self {
        let num_layers = layer_ptrs_host.len();
        let staging_stride = (slot_bytes + 2 * DIRECT_IO_ALIGN).next_multiple_of(DIRECT_IO_ALIGN);
        let staging_total = HYBRID_NVME_WAVE * staging_stride + DIRECT_IO_ALIGN;
        let (pinned_staging, staging_align_off) = match gpu.alloc_host_pinned(staging_total) {
            Ok(buf) => {
                let addr = buf.as_ptr() as usize;
                let align_off = (DIRECT_IO_ALIGN - (addr % DIRECT_IO_ALIGN)) % DIRECT_IO_ALIGN;
                (Some(buf), align_off)
            }
            Err(err) => {
                tracing::warn!(
                    "ExpertLruCache: pinned staging alloc ({staging_total} B) failed ({err}); \
                     falling back to pageable staging"
                );
                (None, 0)
            }
        };
        let ptrs_pinned = gpu.alloc_host_pinned(ROUTER_EXPERTS * 8).ok();
        Self {
            gpu: Some(gpu),
            slab_dev,
            slot_bytes,
            slots: (0..num_slots)
                .map(|_| LruSlot {
                    owner: None,
                    last_used: 0,
                })
                .collect(),
            key_to_slot: HashMap::with_capacity(num_slots),
            layer_ptrs_host,
            layer_ptrs_dirty: vec![false; num_layers],
            clock: 0,
            hits_uma: 0,
            hits_lru: 0,
            misses_nvme: 0,
            pinned_staging,
            staging_align_off,
            staging_stride,
            ptrs_pinned,
            pinned_in_flight_stream: None,
            ptrs_in_flight_stream: None,
            host_buf: Vec::new(),
        }
    }

    fn slot_ptr(&self, slot_idx: usize) -> u64 {
        self.slab_dev.0 + (slot_idx * self.slot_bytes) as u64
    }

    fn select_victim(&self, pinned_in_call: &[bool]) -> Result<usize> {
        let mut best: Option<(u64, usize)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            if pinned_in_call[idx] {
                continue;
            }
            if slot.owner.is_none() {
                return Ok(idx);
            }
            match best {
                None => best = Some((slot.last_used, idx)),
                Some((t, _)) if slot.last_used < t => best = Some((slot.last_used, idx)),
                _ => {}
            }
        }
        best.map(|(_, idx)| idx)
            .context("ExpertLruCache exhausted: all slots pinned by single layer call")
    }

    /// Resolves cold misses for `layer`, returning `(slot_idx, eid)` pairs to load from NVMe.
    ///
    /// Does NOT evict victims or commit misses until the caller actually overwrites/uploads
    /// each slot via [`Self::evict_slot`] + `gpu.copy_h2d` + [`Self::commit_slot`], so an
    /// NVMe or H2D failure never leaves unpopulated experts marked resident in the cache.
    fn plan_layer(
        &mut self,
        layer: usize,
        unique_cold_eids: &[usize],
    ) -> Result<Vec<(usize, usize)>> {
        let mut pinned = vec![false; self.slots.len()];
        let mut misses = Vec::new();
        for &eid in unique_cold_eids {
            if let Some(&slot_idx) = self.key_to_slot.get(&(layer, eid)) {
                self.clock += 1;
                self.slots[slot_idx].last_used = self.clock;
                pinned[slot_idx] = true;
                self.hits_lru += 1;
            } else {
                misses.push(eid);
            }
        }
        let mut jobs = Vec::with_capacity(misses.len());
        for eid in misses {
            let victim = self.select_victim(&pinned)?;
            pinned[victim] = true;
            jobs.push((victim, eid));
        }
        Ok(jobs)
    }

    /// Invalidates any previous occupant of `slot_idx` right before overwriting its device memory.
    fn evict_slot(&mut self, slot_idx: usize) {
        if let Some((old_l, old_e)) = self.slots[slot_idx].owner.take() {
            self.key_to_slot.remove(&(old_l, old_e));
            self.layer_ptrs_host[old_l][old_e] = 0;
            self.layer_ptrs_dirty[old_l] = true;
        }
    }

    /// Commits `(layer, eid)` into `slot_idx` after `gpu.copy_h2d` has succeeded.
    fn commit_slot(&mut self, slot_idx: usize, layer: usize, eid: usize) {
        debug_assert!(self.slots[slot_idx].owner.is_none());
        self.clock += 1;
        self.slots[slot_idx].owner = Some((layer, eid));
        self.slots[slot_idx].last_used = self.clock;
        self.key_to_slot.insert((layer, eid), slot_idx);
        self.layer_ptrs_host[layer][eid] = self.slot_ptr(slot_idx);
        self.layer_ptrs_dirty[layer] = true;
        self.misses_nvme += 1;
    }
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

/// Coalesced `uint2`-plane (`QTIPA002`) variable-rate kernel handles.
#[derive(Clone, Copy)]
struct QtipApexV2Kernels {
    gate_up_d1: KernelHandle,
    down_picks_d1: KernelHandle,
    gate_up_d4: KernelHandle,
    down_d4: KernelHandle,
    tc16_verify_gate_up: KernelHandle,
    tc16_verify_down: KernelHandle,
    tc16_gate_up: KernelHandle,
    tc16_down: KernelHandle,
    tc64_gate_up: KernelHandle,
    tc64_down: KernelHandle,
    quant_f32_e4m3: KernelHandle,
    fwht1024_bf16_e4m3: KernelHandle,
    fwht256_bf16_e4m3: KernelHandle,
    sum_down_bf16: KernelHandle,
    tc64_fp8_gate_up: KernelHandle,
    tc64_fp8_down: KernelHandle,
}

/// Returns whether the `E4M3` `m16n8k32` `tc64` prefill path is enabled (`ATLAS_DSV41_TC64_FP8`, default on).
fn tc64_fp8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_TC64_FP8").as_deref() != Ok("0"))
}

/// Unified variable-rate (`B in 1..=7`) kernel handles for `QTIP-L12-APEX`.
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
    v2_plane: Option<QtipApexV2Kernels>,
}

/// Precomputed device-resident 16 KB `LUT4096` (`f16x2[4096]`, `bf16x2[4096]`, and 8 KB
/// `e4m3x2[4096]`) shared between backbone [`Fq15RoutedMoe`] and DSpark MTP
/// [`super::mtp_moe_decode::MtpMoeDecode`].
pub(crate) struct SharedQtipLut {
    pub lut4096_dev: DevicePtr,
    pub lut4096_bf16_dev: DevicePtr,
    pub lut4096_e4m3_dev: DevicePtr,
    pub lut_e4m3_inv_scale: f32,
    _allocs: DeviceAllocs,
}

/// Resolves the preferred QTIP LUT file in `dir`:
/// - `qtip_lut4096_f16.bin` (`16,384 B` = `4096 × 2 × f16` LE, QTIP-APEX-V3 direct 4096 LUT),
/// - else `qtip_lut256_f16.bin` (`1,024 B` = `256 × 2 × f16` LE, V1/V2 expanded LUT).
pub(crate) fn resolve_qtip_lut_path(dir: &Path) -> Option<PathBuf> {
    let lut4096 = dir.join("qtip_lut4096_f16.bin");
    if lut4096.is_file() {
        return Some(lut4096);
    }
    let lut256 = dir.join("qtip_lut256_f16.bin");
    if lut256.is_file() {
        return Some(lut256);
    }
    None
}

/// Reads either a direct `qtip_lut4096_f16.bin` (`16,384 B`) or a legacy `qtip_lut256_f16.bin`
/// (`1,024 B`) and constructs the device-resident `f16x2`, `bf16x2`, and `e4m3x2` `LUT4096`
/// tables once on GPU.
pub(crate) fn load_shared_qtip_lut(
    shared: &SharedGpu,
    lut_path: &Path,
) -> Result<Arc<SharedQtipLut>> {
    let lut_bytes =
        fs::read(lut_path).with_context(|| format!("reading {}", lut_path.display()))?;
    let gpu: &dyn GpuBackend = shared.as_ref();
    let mut allocs = DeviceAllocs::owned(shared.clone());
    let lut4096_dev = allocs.alloc(gpu, 4096 * 4)?;
    let lut4096_bf16_dev = allocs.alloc(gpu, 4096 * 4)?;
    let lut4096_e4m3_dev = allocs.alloc(gpu, 4096 * 2)?;
    let inv_scale_dev = allocs.alloc(gpu, 256)?;
    let init_stream = gpu.default_stream();
    match lut_bytes.len() {
        16_384 => {
            gpu.copy_h2d(&lut_bytes, lut4096_dev)?;
            let cvt_bf16 = gpu.kernel(
                FQ15_TERNARY_MODULE,
                "fq15_qtip_convert_lut4096_f16_to_bf16x2_sm121",
            )?;
            let cvt_e4m3 = gpu.kernel(
                FQ15_TERNARY_MODULE,
                "fq15_qtip_convert_lut4096_f16_to_e4m3x2_sm121",
            )?;
            KernelLaunch::new(gpu, cvt_bf16)
                .grid([16, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(lut4096_dev)
                .arg_ptr(lut4096_bf16_dev)
                .launch(init_stream)?;
            KernelLaunch::new(gpu, cvt_e4m3)
                .grid([1, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(lut4096_dev)
                .arg_ptr(lut4096_e4m3_dev)
                .arg_ptr(inv_scale_dev)
                .launch(init_stream)?;
        }
        1_024 => {
            let lut256_dev = allocs.alloc(gpu, lut_bytes.len())?;
            gpu.copy_h2d(&lut_bytes, lut256_dev)?;
            let build_lut =
                gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_build_lut4096_f16x2_sm121")?;
            let build_lut_bf16 =
                gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_build_lut4096_bf16x2_sm121")?;
            let build_lut_e4m3 =
                gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_build_lut4096_e4m3x2_sm121")?;
            KernelLaunch::new(gpu, build_lut)
                .grid([16, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(lut256_dev)
                .arg_ptr(lut4096_dev)
                .launch(init_stream)?;
            KernelLaunch::new(gpu, build_lut_bf16)
                .grid([16, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(lut256_dev)
                .arg_ptr(lut4096_bf16_dev)
                .launch(init_stream)?;
            KernelLaunch::new(gpu, build_lut_e4m3)
                .grid([1, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(lut256_dev)
                .arg_ptr(lut4096_e4m3_dev)
                .arg_ptr(inv_scale_dev)
                .launch(init_stream)?;
        }
        other => {
            anyhow::bail!(
                "{} size mismatch: {other} bytes (expected 16384 for qtip_lut4096_f16.bin or 1024 for qtip_lut256_f16.bin)",
                lut_path.display()
            );
        }
    }
    gpu.synchronize(init_stream)?;
    let mut inv_bytes = [0u8; 4];
    gpu.copy_d2h(inv_scale_dev, &mut inv_bytes)?;
    let lut_e4m3_inv_scale = f32::from_le_bytes(inv_bytes);
    Ok(Arc::new(SharedQtipLut {
        lut4096_dev,
        lut4096_bf16_dev,
        lut4096_e4m3_dev,
        lut_e4m3_inv_scale,
        _allocs: allocs,
    }))
}

/// Precomputed `LUT4096` + V2/V3 turbo kernels and GPU scratch buffers for `QtipL12` / `QtipWf` / `QtipApex`.
struct QtipTurbo {
    lut4096_dev: DevicePtr,
    lut4096_bf16_dev: DevicePtr,
    lut4096_e4m3_dev: DevicePtr,
    lut_e4m3_inv_scale: f32,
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
    x_fp8_dev: DevicePtr,
    x_scale_dev: DevicePtr,
    h_fp8_dev: DevicePtr,
    h_scale_dev: DevicePtr,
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
    complement_moe: Option<Fq15ComplementMoeKernels>,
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
    lru_cache: Option<Mutex<ExpertLruCache>>,
    activation_tap: Option<Arc<dyn Fq15ActivationTap>>,
    all_mask: DevicePtr,
    logits_dev: DevicePtr,
    image_dev: DevicePtr,
    /// Tracks whether `image_dev` holds any non-zero multimodal token flags; allows text-only
    /// prefill and CUDA-graphed decode/verify passes to skip H2D/memset completely (`K1`).
    image_dev_dirty: std::sync::atomic::AtomicBool,
    route_idx_dev: DevicePtr,
    route_w_dev: DevicePtr,
    x_rot_dev: DevicePtr,
    h_buf_dev: DevicePtr,
    /// True when `down_picks_dev` / `h_buf_dev` were sized compactly for `tc64_fp8` prefill (`t > 768`
    /// in BF16); attaching an activation tap upgrades them to full FP32 on demand.
    fp8_compact_scratch: bool,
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

/// OS page-cache and kernel-allocation jitter slack reserved above
/// `startup_ledger::memavailable_floor_bytes()` so `audit_startup_budget`
/// cannot refuse after loading ~82–95 GiB of MoE experts.
const FQ15_STARTUP_FLOOR_JITTER_SLACK_BYTES: u64 = 512 * 1024 * 1024;
/// Lazy per-sequence `V41Seq` + `CoreSlot` state headroom (~285 MiB at 32K,
/// chunk=8192, rounded to 300 MiB) reserved per concurrent batch slot so
/// multi-sequence serving does not breach `MEM_WATCH`.
const FQ15_PER_SEQ_HEADROOM_BYTES: u64 = 300 * 1024 * 1024;
/// Minimum UMA headroom floor (`7.5 GiB` = `7,680 MiB`) when
/// `!floor_override_selected()` so DeepSeek-V4.1 passes `audit_startup_budget`
/// and serves requests without tripping `MEM_WATCH`.
const FQ15_MIN_UMA_HEADROOM_BYTES: u64 = 7_680 * 1024 * 1024;

/// Compute the effective UMA headroom in bytes for [`Fq15RoutedMoe::load`].
///
/// When `floor_override_selected` is `false` (default qualification mode),
/// clamps `configured_headroom_gib` up to at least
/// `max(startup_floor_bytes + FQ15_STARTUP_FLOOR_JITTER_SLACK_BYTES + max_batch_size.max(1) * 300 MiB, 7.5 GiB)`
/// so preset defaults like `ATLAS_DSV41_E811_HEADROOM_GIB=4.5` never overshoot
/// the startup ledger floor or breach `MEM_WATCH` under concurrent requests.
/// When `floor_override_selected` is `true`
/// (`ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE=1`), honors `configured_headroom_gib`
/// verbatim.
#[must_use]
fn effective_fq15_uma_headroom_bytes(
    configured_headroom_gib: f64,
    startup_floor_bytes: u64,
    max_batch_size: usize,
    floor_override_selected: bool,
) -> u64 {
    let configured_bytes = if configured_headroom_gib.is_finite() && configured_headroom_gib > 0.0 {
        (configured_headroom_gib * (1024.0 * 1024.0 * 1024.0)).round() as u64
    } else {
        0
    };
    if floor_override_selected {
        return configured_bytes;
    }
    let batch_headroom = (max_batch_size.max(1) as u64).saturating_mul(FQ15_PER_SEQ_HEADROOM_BYTES);
    let min_floor_bytes = startup_floor_bytes
        .saturating_add(FQ15_STARTUP_FLOOR_JITTER_SLACK_BYTES)
        .saturating_add(batch_headroom)
        .max(FQ15_MIN_UMA_HEADROOM_BYTES);
    configured_bytes.max(min_floor_bytes)
}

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

/// Reads optional per-expert routing frequencies from `<fq15_dir>/routing_freq.bin`.
///
/// Accepts `[num_layers * 384]` little-endian `f32` (preferred) or `u64` counts.
fn load_routing_freq(fq15_dir: &Path, num_layers: usize) -> Option<Vec<f32>> {
    let path = fq15_dir.join("routing_freq.bin");
    let bytes = fs::read(&path).ok()?;
    let expected = num_layers * ROUTER_EXPERTS;
    if bytes.len() == expected * 4 {
        return Some(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .map(|v| if v.is_finite() && v >= 0.0 { v } else { 0.0 })
                .collect(),
        );
    }
    if bytes.len() == expected * 8 {
        return Some(
            bytes
                .chunks_exact(8)
                .map(|c| {
                    u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
                })
                .collect(),
        );
    }
    tracing::warn!(
        path = %path.display(),
        got_bytes = bytes.len(),
        expected_f32_bytes = expected * 4,
        "ignoring routing_freq.bin with unexpected byte length"
    );
    None
}

/// Plans global hot/cold per-expert pinning across all `QTIP-APEX` layers for `HybridExpert` mode.
///
/// - When `routing_freq` (`<fq15_dir>/routing_freq.bin`, `[num_layers * 384]` f32) is supplied,
///   ranks every `(layer, eid)` by exact fractional knapsack density `freq / expert_bytes`
///   descending (breaking ties by rate sum and per-layer z-scored `-bias`).
/// - Otherwise ranks by `(b_gu + b_dn)` descending, then **per-layer z-scored `-bias`** descending:
///   DeepSeek's auxiliary-loss-free balancer pushes hot experts to negative bias (so `-bias` is
///   positively correlated with routing frequency), and per-layer z-scoring prevents cross-layer
///   bias-scale drift from starving deep layers.
///
/// Returns `(is_pinned[layer][eid], max_cold_bytes, pinned_bytes, cold_experts)`.
fn plan_apex_hybrid_pins(
    hdrs: &[QtipaHeader],
    routers: &[(usize, RouterF32)],
    routing_freq: Option<&[f32]>,
    pin_budget_bytes: u64,
) -> (Vec<Vec<bool>>, usize, u64, usize) {
    struct Entry {
        layer: usize,
        eid: usize,
        rate_sum: u8,
        neg_bias_z: f32,
        freq_density: f32,
        bytes: usize,
    }
    let use_freq = routing_freq.is_some_and(|f| f.len() == hdrs.len() * ROUTER_EXPERTS);
    let mut all: Vec<Entry> = Vec::with_capacity(hdrs.len() * ROUTER_EXPERTS);
    for (l, hdr) in hdrs.iter().enumerate() {
        let bias = &routers[l].1.bias;
        let n = ROUTER_EXPERTS as f64;
        let mu = bias.iter().map(|&b| f64::from(b)).sum::<f64>() / n;
        let var = bias
            .iter()
            .map(|&b| {
                let d = f64::from(b) - mu;
                d * d
            })
            .sum::<f64>()
            / n;
        let sigma = var.sqrt().max(1e-6);
        for eid in 0..ROUTER_EXPERTS {
            let m = hdr.meta[eid];
            let len = (hdr.rel_offsets[eid + 1] - hdr.rel_offsets[eid]) as usize;
            let neg_bias_z = (-(f64::from(bias[eid]) - mu) / sigma) as f32;
            let freq_density = if use_freq {
                let freq = routing_freq
                    .map(|f| f[l * ROUTER_EXPERTS + eid])
                    .unwrap_or(0.0);
                freq / (len.max(1) as f32)
            } else {
                0.0
            };
            all.push(Entry {
                layer: l,
                eid,
                rate_sum: m.b_gu.saturating_add(m.b_dn),
                neg_bias_z,
                freq_density,
                bytes: len,
            });
        }
    }
    if use_freq {
        all.sort_by(|a, b| {
            b.freq_density
                .total_cmp(&a.freq_density)
                .then_with(|| b.rate_sum.cmp(&a.rate_sum))
                .then_with(|| b.neg_bias_z.total_cmp(&a.neg_bias_z))
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.eid.cmp(&b.eid))
        });
    } else {
        all.sort_by(|a, b| {
            b.rate_sum
                .cmp(&a.rate_sum)
                .then_with(|| b.neg_bias_z.total_cmp(&a.neg_bias_z))
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.eid.cmp(&b.eid))
        });
    }
    let mut pinned = vec![vec![false; ROUTER_EXPERTS]; hdrs.len()];
    let mut used = 0u64;
    let mut max_cold_bytes = 0usize;
    let mut cold_count = 0usize;
    for e in all {
        if used.saturating_add(e.bytes as u64) <= pin_budget_bytes {
            pinned[e.layer][e.eid] = true;
            used = used.saturating_add(e.bytes as u64);
        } else {
            max_cold_bytes = max_cold_bytes.max(e.bytes);
            cold_count += 1;
        }
    }
    (pinned, max_cold_bytes, used, cold_count)
}

/// Converges hybrid pinned-vs-LRU-pool sizing against actual `max_cold_bytes` from `hdrs` so
/// `pinned_bytes + num_slots * slot_bytes <= uma_budget_bytes` (whenever `uma_budget_bytes >= slot_bytes`).
fn plan_apex_hybrid_budget(
    hdrs: &[QtipaHeader],
    routers: &[(usize, RouterF32)],
    routing_freq: Option<&[f32]>,
    uma_budget_bytes: u64,
    desired_pool_bytes: u64,
) -> (Vec<Vec<bool>>, usize, usize, u64, usize) {
    let mut pool_target = desired_pool_bytes.min(uma_budget_bytes);
    let mut plan = plan_apex_hybrid_pins(
        hdrs,
        routers,
        routing_freq,
        uma_budget_bytes.saturating_sub(pool_target),
    );
    for _ in 0..4 {
        let (_, max_cold_bytes, pinned_bytes, cold_count) = &plan;
        if *cold_count == 0 {
            break;
        }
        let slot_bytes = (*max_cold_bytes).max(1) as u64;
        let min_slots = ROUTER_EXPERTS.min(*cold_count) as u64;
        let min_pool_needed = min_slots.saturating_mul(slot_bytes);
        let needed_pool = desired_pool_bytes
            .max(min_pool_needed)
            .min(uma_budget_bytes);
        if pinned_bytes.saturating_add(needed_pool) <= uma_budget_bytes
            && needed_pool == pool_target
        {
            break;
        }
        pool_target = needed_pool;
        plan = plan_apex_hybrid_pins(
            hdrs,
            routers,
            routing_freq,
            uma_budget_bytes.saturating_sub(pool_target),
        );
    }
    let (pinned, max_cold_bytes, pinned_bytes, cold_count) = plan;
    let slot_bytes = max_cold_bytes.max(1);
    let rem_budget = uma_budget_bytes.saturating_sub(pinned_bytes);
    let max_budget_slots = (rem_budget as usize) / slot_bytes;
    let min_slots = ROUTER_EXPERTS.min(cold_count);
    let num_slots = if cold_count == 0 {
        1
    } else {
        let desired_slots = (pool_target as usize) / slot_bytes;
        desired_slots
            .max(min_slots)
            .min(cold_count)
            .min(max_budget_slots)
    };
    (pinned, slot_bytes, num_slots, pinned_bytes, cold_count)
}

/// Validates that a hybrid cold LRU pool has enough slots to serve an entire 384-expert prefill
/// chunk without crashing `ExpertLruCache::select_victim` (`K5(2)`).
fn validate_hybrid_lru_slots(
    cold_count: usize,
    num_slots: usize,
    slot_bytes: usize,
    uma_budget_bytes: u64,
    post_plan_scratch_bytes: u64,
) -> Result<()> {
    let min_slots = ROUTER_EXPERTS.min(cold_count);
    ensure!(
        cold_count == 0 || num_slots >= min_slots,
        "insufficient UMA budget for hybrid MoE cold LRU pool: need at least {min_slots} slots \
         ({:.2} GiB at {:.2} MiB/slot) for a full prefill chunk, only {num_slots} fit in {:.2} GiB \
         net MoE budget (after reserving {:.1} MiB post-plan scratch)",
        (min_slots * slot_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
        slot_bytes as f64 / (1024.0 * 1024.0),
        uma_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        post_plan_scratch_bytes as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}

/// Computes the exact post-plan GPU/pinned scratch bytes allocated by
/// [`Fq15RoutedMoe::load_with_shared_lut`] after expert pinning/residency planning (`K5(1)`).
///
/// Subtracting this from `uma_budget_bytes` before calling `plan_apex_hybrid_budget` /
/// `resolve_resident_limit` prevents post-plan MoE scratch (`~668 MiB` compact FP8 to `~1.54 GiB`
/// full FP32 at `max_t = 8192`) from eating into the UMA headroom floor.
#[must_use]
fn fq15_post_plan_scratch_bytes(
    format: Fq15Format,
    max_t: usize,
    hidden: usize,
    inter: usize,
    all_apex_v2_fp8_capable: bool,
    use_tc64_fp8_scratch: bool,
    hybrid_lru_possible: bool,
    max_expert_bytes: usize,
) -> u64 {
    let z = |b: usize| -> u64 { b.max(256) as u64 };
    let max_picks = max_t.saturating_mul(TOP_K);
    let mut total = 0u64;
    // `all_mask`, `logits_dev`, `image_dev`, `route_idx_dev`, `route_w_dev`.
    total = total
        .saturating_add(ROUTER_EXPERTS as u64)
        .saturating_add(z(max_t.saturating_mul(ROUTER_EXPERTS).saturating_mul(4)))
        .saturating_add(z(max_t))
        .saturating_add(z(max_picks.saturating_mul(4)))
        .saturating_add(z(max_picks.saturating_mul(4)));

    if format.is_qtip() {
        let max_tiles = max_picks.min(ROUTER_EXPERTS).saturating_add(max_picks / 16);
        if use_tc64_fp8_scratch {
            total = total
                .saturating_add(z(max_t.saturating_mul(hidden)))
                .saturating_add(z(max_t.saturating_mul(4)))
                .saturating_add(z(max_picks.saturating_mul(inter)))
                .saturating_add(z(max_picks.saturating_mul(4)));
        }
        let down_picks_bytes = if all_apex_v2_fp8_capable {
            max_picks.saturating_mul(hidden).saturating_mul(2).max(
                max_t
                    .min(768)
                    .saturating_mul(TOP_K)
                    .saturating_mul(hidden)
                    .saturating_mul(4),
            )
        } else {
            max_picks.saturating_mul(hidden).saturating_mul(4)
        };
        let h_buf_bytes = if all_apex_v2_fp8_capable {
            max_t
                .min(768)
                .saturating_mul(TOP_K)
                .saturating_mul(inter)
                .saturating_mul(4)
        } else {
            max_picks.saturating_mul(inter).saturating_mul(4)
        };
        total = total
            .saturating_add(z(down_picks_bytes))
            .saturating_add(z(h_buf_bytes))
            .saturating_add(z(max_picks.saturating_mul(4)))
            .saturating_add(z(
                (1usize.saturating_add(4usize.saturating_mul(max_tiles))).saturating_mul(4)
            ));
    } else {
        total = total
            .saturating_add(z(max_t.saturating_mul(hidden).saturating_mul(4)))
            .saturating_add(z(max_picks.saturating_mul(inter).saturating_mul(4)));
    }

    if hybrid_lru_possible {
        let staging_stride = (max_expert_bytes.saturating_add(2 * DIRECT_IO_ALIGN))
            .next_multiple_of(DIRECT_IO_ALIGN);
        let pinned_staging = HYBRID_NVME_WAVE
            .saturating_mul(staging_stride)
            .saturating_add(DIRECT_IO_ALIGN);
        total = total
            .saturating_add(pinned_staging as u64)
            .saturating_add((ROUTER_EXPERTS * 8) as u64);
    }
    total
}

/// Builds per-token multimodal indicator bytes (`1` for `IMAGE_SENTINEL_ID`/`IMAGE_PAD_ID`, else `0`)
/// or returns `None` when the pass contains only text tokens (`K1`).
fn fq15_image_flags(token_ids: &[u32]) -> Option<Vec<u8>> {
    use super::image_splice::{IMAGE_PAD_ID, IMAGE_SENTINEL_ID};
    let has_image = token_ids
        .iter()
        .any(|&id| id == IMAGE_SENTINEL_ID || id == IMAGE_PAD_ID);
    if !has_image {
        return None;
    }
    Some(
        token_ids
            .iter()
            .map(|&id| u8::from(id == IMAGE_SENTINEL_ID || id == IMAGE_PAD_ID))
            .collect(),
    )
}

/// Updates `image_dev` for multimodal routing (`bias_vl`) while remaining zero-GPU-op on text-only
/// and CUDA-graphed passes (`K1`).
fn sync_image_dev_flags(
    gpu: &dyn GpuBackend,
    image_dev: DevicePtr,
    image_dev_dirty: &std::sync::atomic::AtomicBool,
    max_t: usize,
    token_ids: &[u32],
) -> Result<()> {
    use std::sync::atomic::Ordering;
    if let Some(flags) = fq15_image_flags(token_ids) {
        ensure!(
            flags.len() <= max_t,
            "Fq15RoutedMoe::begin_pass: token_ids len {} exceeds max_t {max_t}",
            flags.len()
        );
        gpu.copy_h2d(&flags, image_dev)?;
        image_dev_dirty.store(true, Ordering::Release);
    } else if image_dev_dirty.load(Ordering::Acquire) {
        gpu.memset(image_dev, 0, max_t)?;
        image_dev_dirty.store(false, Ordering::Release);
    }
    Ok(())
}

/// Decodes a router expert ID from 4 little-endian `i32` bytes and validates `0 <= eid < ROUTER_EXPERTS` (`K10`).
fn parse_router_expert_id(raw: &[u8]) -> Result<usize> {
    let val = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    usize::try_from(val)
        .ok()
        .filter(|&eid| eid < ROUTER_EXPERTS)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Fq15RoutedMoe router produced out-of-range expert id {val} (expected 0..{ROUTER_EXPERTS})"
            )
        })
}

fn apex_hybrid_enabled() -> bool {
    std::env::var("ATLAS_DSV41_APEX_HYBRID")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

fn apex_cold_pool_gib() -> f64 {
    std::env::var("ATLAS_DSV41_APEX_COLD_POOL_GIB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(2.5)
}

fn apex_d4_max_t() -> usize {
    static MAX_T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_T.get_or_init(|| {
        std::env::var("ATLAS_DSV41_APEX_D4_MAX_T")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v >= 1)
            .unwrap_or(16)
    })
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
    ///
    /// Upgrades compact `tc64_fp8` scratch (`down_picks_dev`/`h_buf_dev`) to full FP32 capacity
    /// when `max_t > 768` so non-FP8 calibration passes never overrun scratch.
    ///
    /// # Errors
    /// Returns an error if allocating full FP32 scratch buffers on GPU fails.
    pub fn set_activation_tap(&mut self, tap: Arc<dyn Fq15ActivationTap>) -> Result<()> {
        if self.fp8_compact_scratch {
            let gpu = self.gpu.as_ref();
            let max_picks = self.max_t * TOP_K;
            let down_bytes = (max_picks * self.hidden * 4).max(256);
            let h_bytes = (max_picks * self.inter * 4).max(256);
            let new_down = self._allocs.alloc(gpu, down_bytes)?;
            gpu.memset(new_down, 0, down_bytes)?;
            let new_h = self._allocs.alloc(gpu, h_bytes)?;
            gpu.memset(new_h, 0, h_bytes)?;
            if let Some(qt) = &mut self.qtip_turbo {
                qt.down_picks_dev = new_down;
            }
            self.x_rot_dev = new_down;
            self.h_buf_dev = new_h;
            self.fp8_compact_scratch = false;
        }
        self.activation_tap = Some(tap);
        Ok(())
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
            1,
        )
    }

    /// Loads `fq15_dir` into GPU UMA, reusing a prebuilt [`SharedQtipLut`] when supplied.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Fq15RoutedMoe::load with an optional shared LUT4096 handle and batch size"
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
        max_batch_size: usize,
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
        let complement_moe = if format == Fq15Format::Base3Sign1b {
            let policy = Fq15ComplementLutPolicy::from_env()?;
            let loaded = Fq15ComplementMoeKernels::try_load(gpu);
            Fq15ComplementMoeKernels::resolve_for_policy(policy, loaded)?
        } else {
            None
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
            Fq15Format::QtipL12 | Fq15Format::QtipWf | Fq15Format::QtipApex => (None, None),
            Fq15Format::Base3Sign1b => (None, None),
        };

        let apex_ldlq_mild = manifest
            .get("ldlq_lam")
            .and_then(Value::as_f64)
            .is_some_and(|v| v > 0.0);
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

        let pre_any_apex_v2 = apex_headers
            .as_ref()
            .is_some_and(|hs| hs.iter().any(|h| h.layout == QtipaLayout::PlaneU64V2));
        let pre_use_tc64_fp8_scratch = pre_any_apex_v2
            && max_t > 768
            && tc64_fp8_enabled()
            && inter <= 4096
            && inter.is_multiple_of(256);
        let pre_all_apex_v2_fp8_capable = format == Fq15Format::QtipApex
            && pre_any_apex_v2
            && max_t > 768
            && apex_d4_max_t() <= 768
            && tc64_fp8_enabled()
            && hidden.is_multiple_of(1024)
            && hidden <= 8192
            && inter <= 4096
            && inter.is_multiple_of(256)
            && apex_headers.as_ref().is_some_and(|hs| {
                !hs.is_empty()
                    && hs.iter().all(|h| {
                        h.layout == QtipaLayout::PlaneU64V2
                            && (h.flags & QTIPA_FLAG_HAD_1024_256) != 0
                    })
            });
        let post_plan_scratch_bytes = fq15_post_plan_scratch_bytes(
            format,
            max_t,
            hidden,
            inter,
            pre_all_apex_v2_fp8_capable,
            pre_use_tc64_fp8_scratch,
            format == Fq15Format::QtipApex
                && apex_hybrid_enabled()
                && std::env::var("ATLAS_DSV41_E811_MAX_UMA_LAYERS").is_err(),
            max_expert_bytes,
        );

        // Determine how many layers safely fit in UMA leaving enough headroom above both the
        // server's `FLUX_MEM_FLOOR_MIB` / `ATLAS_MEM_FLOOR_MIB` watchdog floor (default 12 GiB ->
        // 13.5 GiB headroom) and the startup ledger's `MemAvailable` qualification floor
        // (`6,656 MiB` + `512 MiB` OS jitter slack = `7.0 GiB`, unless
        // `ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE=1` is explicitly set).
        // Subtract `post_plan_scratch_bytes` BEFORE pinning experts so post-plan MoE scratch does
        // not eat into the headroom margin (`K5(1)`).
        let uma_budget_bytes = {
            let avail_bytes = (mem_available_gib().max(0.0) * (1024.0 * 1024.0 * 1024.0)) as u64;
            let configured_headroom_gib = resolve_uma_headroom_gib();
            let floor_override = spark_runtime::startup_ledger::floor_override_selected();
            let startup_floor_bytes = if floor_override {
                0
            } else {
                spark_runtime::startup_ledger::memavailable_floor_bytes()? as u64
            };
            let headroom_bytes = effective_fq15_uma_headroom_bytes(
                configured_headroom_gib,
                startup_floor_bytes,
                max_batch_size,
                floor_override,
            );
            let configured_bytes = effective_fq15_uma_headroom_bytes(
                configured_headroom_gib,
                startup_floor_bytes,
                max_batch_size,
                true,
            );
            if headroom_bytes > configured_bytes {
                tracing::info!(
                    configured_headroom_gib = format_args!("{configured_headroom_gib:.2}"),
                    effective_headroom_gib =
                        format_args!("{:.2}", headroom_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
                    startup_floor_mib = startup_floor_bytes >> 20,
                    max_batch_size,
                    "DSV41_UMA_HEADROOM_CLAMPED_TO_STARTUP_FLOOR: raised headroom to stay above \
                     startup_ledger floor + per-seq V41Seq/CoreSlot batch headroom (min 7.5 GiB; \
                     set ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE=1 to allow lower headroom)"
                );
            }
            avail_bytes
                .saturating_sub(headroom_bytes)
                .saturating_sub(post_plan_scratch_bytes)
        };
        let total_apex_bytes: u64 = apex_headers
            .as_ref()
            .map(|hs| hs.iter().map(|h| h.payload_bytes as u64).sum())
            .unwrap_or(0);
        let use_apex_hybrid = format == Fq15Format::QtipApex
            && apex_hybrid_enabled()
            && std::env::var("ATLAS_DSV41_E811_MAX_UMA_LAYERS").is_err()
            && total_apex_bytes > uma_budget_bytes;

        let (hybrid_plan, resident_limit) = if use_apex_hybrid {
            let hdrs = apex_headers
                .as_ref()
                .context("missing QTIPA headers for hybrid plan")?;
            let routing_freq = load_routing_freq(fq15_dir, num_layers);
            let pin_policy = if routing_freq.is_some() {
                "routing_freq_knapsack"
            } else {
                "rate_sum_then_zscore_neg_bias"
            };
            let desired_pool = (apex_cold_pool_gib() * (1024.0 * 1024.0 * 1024.0)) as u64;
            let (pinned, slot_bytes, num_slots, pinned_bytes, cold_count) = plan_apex_hybrid_budget(
                hdrs,
                &routers,
                routing_freq.as_deref(),
                uma_budget_bytes,
                desired_pool,
            );
            validate_hybrid_lru_slots(
                cold_count,
                num_slots,
                slot_bytes,
                uma_budget_bytes,
                post_plan_scratch_bytes,
            )?;
            let actual_pool_bytes = if cold_count == 0 {
                0
            } else {
                (num_slots * slot_bytes) as u64
            };
            let resident_only_layers = pinned
                .iter()
                .filter(|layer_pins| layer_pins.iter().all(|&p| p))
                .count();
            tracing::info!(
                pin_policy,
                pinned_experts = num_layers * ROUTER_EXPERTS - cold_count,
                cold_experts = cold_count,
                promoted_resident_layers = resident_only_layers,
                pinned_gib =
                    format_args!("{:.2}", pinned_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
                cold_pool_gib = format_args!(
                    "{:.2}",
                    actual_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
                cold_slots = if cold_count == 0 { 0 } else { num_slots },
                max_cold_mb = format_args!("{:.2}", slot_bytes as f64 / (1024.0 * 1024.0)),
                post_plan_scratch_mib =
                    format_args!("{:.1}", post_plan_scratch_bytes as f64 / (1024.0 * 1024.0)),
                budget_gib = format_args!(
                    "{:.2}",
                    uma_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
                "DSV41_APEX_HYBRID_PLAN: global hot/cold per-expert UMA pinning active"
            );
            (Some((pinned, slot_bytes, num_slots, cold_count)), 0usize)
        } else if format.is_e8_family() {
            let rl = if let Ok(raw) = std::env::var("ATLAS_DSV41_E811_MAX_UMA_LAYERS")
                && let Ok(v) = raw.trim().parse::<usize>()
            {
                v.min(num_layers)
            } else {
                let all_layer_bytes: Vec<usize> =
                    (0..num_layers).map(&layer_payload_bytes).collect();
                resolve_resident_limit(&all_layer_bytes, uma_budget_bytes)
            };
            (None, rl)
        } else {
            (None, num_layers)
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
        let mut hybrid_layer_ptrs_host: Vec<Vec<u64>> = Vec::with_capacity(num_layers);
        let mut any_apex_v2 = false;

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
                    let vp_gains = ApexVpGains::from_env_for_manifest(vp_baked, apex_ldlq_mild);
                    if hdr.layout == QtipaLayout::PlaneU64V2 {
                        any_apex_v2 = true;
                    }

                    if let Some((pinned_all, _, _, _)) = &hybrid_plan {
                        let pin_l = &pinned_all[l];
                        let mut host_ptrs = vec![0u64; ROUTER_EXPERTS];
                        let mut resident_ptrs = vec![None; ROUTER_EXPERTS];
                        let mut pin_bytes = 0usize;
                        let mut pin_rel = vec![0usize; ROUTER_EXPERTS];
                        for eid in 0..ROUTER_EXPERTS {
                            if pin_l[eid] {
                                pin_rel[eid] = pin_bytes;
                                pin_bytes +=
                                    (hdr.rel_offsets[eid + 1] - hdr.rel_offsets[eid]) as usize;
                            }
                        }
                        if pin_bytes > 0 {
                            let mut host_pinned = vec![0u8; pin_bytes];
                            for eid in 0..ROUTER_EXPERTS {
                                if !pin_l[eid] {
                                    continue;
                                }
                                let rel_start = hdr.rel_offsets[eid];
                                let exp_len = (hdr.rel_offsets[eid + 1] - rel_start) as usize;
                                let dst = &mut host_pinned[pin_rel[eid]..pin_rel[eid] + exp_len];
                                file.read_exact_at(dst, hdr.payload_offset + rel_start)?;
                                if !vp_gains.is_identity() {
                                    scale_apex_expert_rscales(
                                        dst,
                                        hidden,
                                        inter,
                                        hdr.meta[eid],
                                        vp_gains,
                                    );
                                }
                            }
                            let slab_dev = allocs.alloc(gpu, pin_bytes)?;
                            gpu.copy_h2d(&host_pinned, slab_dev)?;
                            total_uma_bytes += pin_bytes as u64;
                            for eid in 0..ROUTER_EXPERTS {
                                if pin_l[eid] {
                                    let p = slab_dev.0 + (pin_rel[eid] as u64);
                                    host_ptrs[eid] = p;
                                    resident_ptrs[eid] = Some(p);
                                }
                            }
                        }
                        drop_page_cache(&file);
                        let p_bytes: Vec<u8> =
                            host_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
                        let expert_ptrs_dev = upload_bytes(&mut allocs, gpu, &p_bytes)?;
                        let m_bytes: Vec<u8> =
                            hdr.meta.iter().flat_map(|m| m.to_le_bytes()).collect();
                        let meta_dev = upload_bytes(&mut allocs, gpu, &m_bytes)?;
                        hybrid_layer_ptrs_host.push(host_ptrs);
                        apex_layer_dev = Some(ApexLayerDev {
                            layout: hdr.layout,
                            flags: hdr.flags,
                            payload_offset: hdr.payload_offset,
                            rel_offsets: hdr.rel_offsets.clone(),
                            host_meta: hdr.meta.clone(),
                            meta_dev: Some(meta_dev),
                            suh_dev,
                            svh_dev,
                            vp_gains,
                        });
                        // Promote layers with 0 cold experts directly to `Resident` so they bypass
                        // the host-sync routing drain and LRU lock entirely.
                        if pin_l.iter().all(|&p| p) {
                            LayerStorage::Resident {
                                expert_ptrs: expert_ptrs_dev,
                                expert_is_b3: None,
                            }
                        } else {
                            let direct_file = open_direct_read(&layer_path);
                            LayerStorage::HybridExpert {
                                direct_file,
                                file,
                                expert_ptrs_dev,
                                resident_ptrs,
                            }
                        }
                    } else if l < resident_limit {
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
                            layout: hdr.layout,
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
                            layout: hdr.layout,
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

        let lru_cache = if let Some((_, slot_bytes, num_slots, cold_count)) = hybrid_plan
            && cold_count > 0
        {
            let pool_bytes = slot_bytes * num_slots;
            let slab_dev = allocs.alloc(gpu, pool_bytes)?;
            total_uma_bytes += pool_bytes as u64;
            Some(Mutex::new(ExpertLruCache::with_gpu(
                shared.clone(),
                slab_dev,
                slot_bytes,
                num_slots,
                hybrid_layer_ptrs_host,
            )))
        } else {
            None
        };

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
        let max_picks = max_t * TOP_K;
        // When all layers support `tc64_fp8` prefill (`t > 768` runs in BF16/E4M3), downsize
        // `down_picks_dev` to BF16 (`max(max_picks * hidden * 2, min(max_t, 768) * 6 * hidden * 4)`),
        // size `h_buf_dev` to `min(max_t, 768)` FP32 (using `down_picks_dev` as the disjoint BF16
        // intermediate in `tc64_fp8`), and alias `x_rot_dev` to `down_picks_dev` across all QTIP
        // formats (strictly lifetime-disjoint; `down_picks_dev` is >= 3x larger than `x_rot_dev`).
        let all_apex_v2_fp8_capable = format == Fq15Format::QtipApex
            && any_apex_v2
            && max_t > 768
            && apex_d4_max_t() <= 768
            && tc64_fp8_enabled()
            && hidden.is_multiple_of(1024)
            && hidden <= 8192
            && inter <= 4096
            && inter.is_multiple_of(256)
            && layers.iter().all(|ld| {
                ld.apex.as_ref().is_some_and(|a| {
                    a.layout == QtipaLayout::PlaneU64V2 && (a.flags & QTIPA_FLAG_HAD_1024_256) != 0
                })
            });
        let (x_rot_dev, h_buf_dev, qtip_turbo) = if format.is_qtip() {
            let resolved_lut = match shared_lut {
                Some(sl) => sl,
                None => {
                    let lut_path = resolve_qtip_lut_path(fq15_dir).with_context(|| {
                        format!(
                            "missing qtip_lut4096_f16.bin or qtip_lut256_f16.bin in {}",
                            fq15_dir.display()
                        )
                    })?;
                    load_shared_qtip_lut(&shared, &lut_path)?
                }
            };
            let lut4096_dev = resolved_lut.lut4096_dev;
            let lut4096_bf16_dev = resolved_lut.lut4096_bf16_dev;
            let lut4096_e4m3_dev = resolved_lut.lut4096_e4m3_dev;
            let lut_e4m3_inv_scale = resolved_lut.lut_e4m3_inv_scale;
            let kept_shared_lut = Some(resolved_lut);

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

            let max_tiles = max_picks.min(ROUTER_EXPERTS) + (max_picks / 16);
            let (r3, r2, r4, apex) = if format == Fq15Format::QtipApex {
                let v2_plane = if any_apex_v2 {
                    Some(QtipApexV2Kernels {
                        gate_up_d1: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_gate_up_d1_sm121")?,
                        down_picks_d1: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_down_picks_d1_sm121")?,
                        gate_up_d4: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_gate_up_d4_sm121")?,
                        down_d4: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_down_d4_sm121")?,
                        tc16_verify_gate_up: gpu.kernel(
                            FQ15_TERNARY_MODULE,
                            "fq15_qtip_apex2_tc16_verify_gate_up_sm121",
                        )?,
                        tc16_verify_down: gpu.kernel(
                            FQ15_TERNARY_MODULE,
                            "fq15_qtip_apex2_tc16_verify_down_sm121",
                        )?,
                        tc16_gate_up: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_tc16_gate_up_sm121")?,
                        tc16_down: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_tc16_down_sm121")?,
                        tc64_gate_up: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_tc64_gate_up_sm121")?,
                        tc64_down: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_tc64_down_sm121")?,
                        quant_f32_e4m3: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_quant_f32_to_e4m3_rows_sm121")?,
                        fwht1024_bf16_e4m3: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_fwht1024_bf16_to_e4m3_rows_sm121")?,
                        fwht256_bf16_e4m3: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_fwht256_bf16_to_e4m3_rows_sm121")?,
                        sum_down_bf16: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_sum_down_bf16_sm121")?,
                        tc64_fp8_gate_up: gpu.kernel(
                            FQ15_TERNARY_MODULE,
                            "fq15_qtip_apex2_tc64_fp8_gate_up_sm121",
                        )?,
                        tc64_fp8_down: gpu
                            .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_tc64_fp8_down_sm121")?,
                    })
                } else {
                    None
                };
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
                    v2_plane,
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
            let (x_fp8_dev, x_scale_dev, h_fp8_dev, h_scale_dev) = if any_apex_v2
                && max_t > 768
                && tc64_fp8_enabled()
                && inter <= 4096
                && inter.is_multiple_of(256)
            {
                (
                    zalloc(max_t * hidden)?,
                    zalloc(max_t * 4)?,
                    zalloc(max_picks * inter)?,
                    zalloc(max_picks * 4)?,
                )
            } else {
                (
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                )
            };
            let down_picks_bytes = if all_apex_v2_fp8_capable {
                (max_picks * hidden * 2).max(max_t.min(768) * TOP_K * hidden * 4)
            } else {
                max_picks * hidden * 4
            };
            let down_picks_dev = zalloc(down_picks_bytes)?;
            let x_rot_dev = down_picks_dev;
            let h_buf_bytes = if all_apex_v2_fp8_capable {
                max_t.min(768) * TOP_K * inter * 4
            } else {
                max_picks * inter * 4
            };
            let h_buf_dev = zalloc(h_buf_bytes)?;
            (
                x_rot_dev,
                h_buf_dev,
                Some(QtipTurbo {
                    lut4096_dev,
                    lut4096_bf16_dev,
                    lut4096_e4m3_dev,
                    lut_e4m3_inv_scale,
                    _shared_lut: kept_shared_lut,
                    sum_down_f32: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_sum_down_f32_to_bf16_sm121")?,
                    build_tiles_16: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_build_tc_tiles_bm16_sm121")?,
                    build_tiles_64: gpu
                        .kernel(FQ15_TERNARY_MODULE, "fq15_build_tc_tiles_bm64_sm121")?,
                    r3,
                    r2,
                    r4,
                    apex,
                    down_picks_dev,
                    sorted_picks_dev: zalloc(max_picks * 4)?,
                    tc_tiles_dev: zalloc((1 + 4 * max_tiles) * 4)?,
                    x_fp8_dev,
                    x_scale_dev,
                    h_fp8_dev,
                    h_scale_dev,
                }),
            )
        } else {
            (
                zalloc(max_t * hidden * 4)?,
                zalloc(max_picks * inter * 4)?,
                None,
            )
        };

        let graph_compatible = nvme_layers == 0 && lru_cache.is_none();
        let tc64_fp8_prefill = qtip_turbo
            .as_ref()
            .is_some_and(|qt| qt.x_fp8_dev != DevicePtr::NULL);
        tracing::info!(
            format = fmt_str,
            complement_lut_moe = complement_moe.is_some(),
            apex_v2_plane = any_apex_v2,
            tc64_fp8_prefill,
            hybrid_expert_cache = lru_cache.is_some(),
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
            complement_moe,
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
            lru_cache,
            activation_tap: None,
            all_mask,
            logits_dev,
            image_dev,
            image_dev_dirty: std::sync::atomic::AtomicBool::new(false),
            route_idx_dev,
            route_w_dev,
            x_rot_dev,
            h_buf_dev,
            fp8_compact_scratch: all_apex_v2_fp8_capable,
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
                self.logits_dev,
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
        let apex_ld = ld.apex.as_ref().context("missing ApexLayerDev")?;
        if apex_ld.layout == QtipaLayout::PlaneU64V2 {
            let v2 = ak
                .v2_plane
                .as_ref()
                .context("missing QtipApexV2Kernels for QTIPA002 layer")?;
            return self.launch_qtip_apex_v2(
                ops,
                layer,
                ld,
                y,
                qt,
                v2,
                expert_ptrs,
                expert_meta,
                t,
                staged_mode,
                out,
            );
        }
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
        } else if t <= apex_d4_max_t() {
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

    /// Single source of truth for whether `forward()` takes the `tc64_fp8` prefill path on `ld`.
    fn will_use_tc64_fp8(&self, ld: &LayerFq15Dev, t: usize) -> bool {
        if self.format != Fq15Format::QtipApex
            || t <= 768
            || t <= apex_d4_max_t()
            || !tc64_fp8_enabled()
            || self.activation_tap.is_some()
        {
            return false;
        }
        let Some(qt) = &self.qtip_turbo else {
            return false;
        };
        if qt.x_fp8_dev == DevicePtr::NULL {
            return false;
        }
        let Some(ak) = &qt.apex else {
            return false;
        };
        if ak.v2_plane.is_none() {
            return false;
        }
        ld.apex.as_ref().is_some_and(|a| {
            a.layout == QtipaLayout::PlaneU64V2 && (a.flags & QTIPA_FLAG_HAD_1024_256) != 0
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CUDA dispatch mirrors QTIPA002 kernel parameter lists across all regimes"
    )]
    fn launch_qtip_apex_v2(
        &self,
        ops: &Ops,
        layer: usize,
        ld: &LayerFq15Dev,
        y: DevicePtr,
        qt: &QtipTurbo,
        v2: &QtipApexV2Kernels,
        expert_ptrs: DevicePtr,
        expert_meta: DevicePtr,
        t: usize,
        staged_mode: i32,
        out: DevicePtr,
    ) -> Result<()> {
        let gpu = ops.gpu;
        let n_picks = t * TOP_K;
        if t == 1 {
            const D1_SMEM: u32 = 16_384 + 256;
            KernelLaunch::new(gpu, v2.gate_up_d1)
                .grid([(self.inter as u32).div_ceil(128), n_picks as u32, 1])
                .block([128, 1, 1])
                .shared_mem(D1_SMEM)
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
            KernelLaunch::new(gpu, v2.down_picks_d1)
                .grid([(self.hidden as u32).div_ceil(128), n_picks as u32, 1])
                .block([128, 1, 1])
                .shared_mem(D1_SMEM)
                .arg_ptr(qt.lut4096_dev)
                .arg_ptr(expert_ptrs)
                .arg_ptr(expert_meta)
                .arg_ptr(self.route_idx_dev)
                .arg_ptr(self.h_buf_dev)
                .arg_ptr(qt.down_picks_dev)
                .arg_i32(t as i32)
                .arg_i32(TOP_K as i32)
                .arg_i32(self.hidden as i32)
                .arg_i32(self.inter as i32)
                .arg_i32(staged_mode)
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
        } else if t <= apex_d4_max_t() {
            let max_tiles = (n_picks.min(ROUTER_EXPERTS) + (n_picks / 16)) as u32;
            const D4_SMEM: u32 = 16_384 + 4 * 64 * 4;
            const TC16_GU_SMEM: u32 = 16_384 + (16 + 256) * 40 * 2;
            const TC16_DN_SMEM: u32 = 16_384 + (16 + 128) * 40 * 2;
            KernelLaunch::new(gpu, qt.build_tiles_16)
                .grid([1, 1, 1])
                .block([384, 1, 1])
                .arg_ptr(self.route_idx_dev)
                .arg_ptr(qt.sorted_picks_dev)
                .arg_ptr(qt.tc_tiles_dev)
                .arg_i32(n_picks as i32)
                .launch(ops.stream)?;
            KernelLaunch::new(gpu, v2.gate_up_d4)
                .grid([(self.inter as u32).div_ceil(256), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(D4_SMEM)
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
                KernelLaunch::new(gpu, v2.tc16_verify_gate_up)
                    .grid([(self.inter as u32).div_ceil(128), max_tiles, 1])
                    .block([256, 1, 1])
                    .shared_mem(TC16_GU_SMEM)
                    .arg_ptr(qt.lut4096_bf16_dev)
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
            KernelLaunch::new(gpu, v2.down_d4)
                .grid([(self.hidden as u32).div_ceil(256), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(D4_SMEM)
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
                KernelLaunch::new(gpu, v2.tc16_verify_down)
                    .grid([(self.hidden as u32).div_ceil(128), max_tiles, 1])
                    .block([256, 1, 1])
                    .shared_mem(TC16_DN_SMEM)
                    .arg_ptr(qt.lut4096_bf16_dev)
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
            let max_tiles = (n_picks.min(ROUTER_EXPERTS) + (n_picks / 16)) as u32;
            const TC16_GU_SMEM: u32 = 16_384 + (16 + 256) * 40 * 2;
            const TC16_DN_SMEM: u32 = 16_384 + (16 + 128) * 40 * 2;
            KernelLaunch::new(gpu, qt.build_tiles_16)
                .grid([1, 1, 1])
                .block([384, 1, 1])
                .arg_ptr(self.route_idx_dev)
                .arg_ptr(qt.sorted_picks_dev)
                .arg_ptr(qt.tc_tiles_dev)
                .arg_i32(n_picks as i32)
                .launch(ops.stream)?;
            KernelLaunch::new(gpu, v2.tc16_gate_up)
                .grid([(self.inter as u32).div_ceil(128), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(TC16_GU_SMEM)
                .arg_ptr(qt.lut4096_bf16_dev)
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
            KernelLaunch::new(gpu, v2.tc16_down)
                .grid([(self.hidden as u32).div_ceil(128), max_tiles, 1])
                .block([256, 1, 1])
                .shared_mem(TC16_DN_SMEM)
                .arg_ptr(qt.lut4096_bf16_dev)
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
            let max_tiles = (n_picks.min(ROUTER_EXPERTS) + (n_picks / 64)) as u32;
            KernelLaunch::new(gpu, qt.build_tiles_64)
                .grid([1, 1, 1])
                .block([384, 1, 1])
                .arg_ptr(self.route_idx_dev)
                .arg_ptr(qt.sorted_picks_dev)
                .arg_ptr(qt.tc_tiles_dev)
                .arg_i32(n_picks as i32)
                .launch(ops.stream)?;
            let use_fp8 = self.will_use_tc64_fp8(ld, t);
            if use_fp8 {
                let suh_dev = ld.apex.as_ref().map_or(DevicePtr::NULL, |a| a.suh_dev);
                let svh_dev = ld.apex.as_ref().map_or(DevicePtr::NULL, |a| a.svh_dev);
                const TC64_FP8_GU_SMEM: u32 = 8_192 + (64 + 256) * 80;
                const TC64_FP8_DN_SMEM: u32 = 8_192 + (64 + 128) * 80;
                if self.hidden.is_multiple_of(1024) && self.hidden <= 8192 && y.0.is_multiple_of(8)
                {
                    KernelLaunch::new(gpu, v2.fwht1024_bf16_e4m3)
                        .grid([t as u32, 1, 1])
                        .block([256, 1, 1])
                        .arg_ptr(y)
                        .arg_ptr(suh_dev)
                        .arg_ptr(qt.x_fp8_dev)
                        .arg_ptr(qt.x_scale_dev)
                        .arg_i32(t as i32)
                        .arg_i32(self.hidden as i32)
                        .launch(ops.stream)?;
                } else {
                    KernelLaunch::new(gpu, v2.quant_f32_e4m3)
                        .grid([t as u32, 1, 1])
                        .block([256, 1, 1])
                        .arg_ptr(self.x_rot_dev)
                        .arg_ptr(qt.x_fp8_dev)
                        .arg_ptr(qt.x_scale_dev)
                        .arg_i32(t as i32)
                        .arg_i32(self.hidden as i32)
                        .launch(ops.stream)?;
                }
                // In `tc64_fp8`, `down_picks_dev` (`>= max_picks * hidden * 2`) holds the BF16
                // intermediate `h_out_bf16` (`max_picks * inter * 2`), which `fwht256_bf16_e4m3`
                // consumes before `tc64_fp8_down` overwrites `down_picks_dev` with down outputs.
                let h_bf16_buf = if self.fp8_compact_scratch {
                    qt.down_picks_dev
                } else {
                    self.h_buf_dev
                };
                KernelLaunch::new(gpu, v2.tc64_fp8_gate_up)
                    .grid([(self.inter as u32).div_ceil(128), max_tiles, 1])
                    .block([256, 1, 1])
                    .shared_mem(TC64_FP8_GU_SMEM)
                    .arg_ptr(qt.lut4096_e4m3_dev)
                    .arg_ptr(expert_ptrs)
                    .arg_ptr(expert_meta)
                    .arg_ptr(qt.sorted_picks_dev)
                    .arg_ptr(qt.tc_tiles_dev)
                    .arg_ptr(self.route_w_dev)
                    .arg_ptr(qt.x_fp8_dev)
                    .arg_ptr(qt.x_scale_dev)
                    .arg_ptr(h_bf16_buf)
                    .arg_i32(TOP_K as i32)
                    .arg_i32(self.hidden as i32)
                    .arg_i32(self.inter as i32)
                    .arg_f32(self.swiglu_limit)
                    .arg_f32(qt.lut_e4m3_inv_scale)
                    .launch(ops.stream)?;
                KernelLaunch::new(gpu, v2.fwht256_bf16_e4m3)
                    .grid([n_picks as u32, 1, 1])
                    .block([128, 1, 1])
                    .arg_ptr(h_bf16_buf)
                    .arg_ptr(svh_dev)
                    .arg_ptr(qt.h_fp8_dev)
                    .arg_ptr(qt.h_scale_dev)
                    .arg_i32(n_picks as i32)
                    .arg_i32(self.inter as i32)
                    .launch(ops.stream)?;
                KernelLaunch::new(gpu, v2.tc64_fp8_down)
                    .grid([(self.hidden as u32).div_ceil(128), max_tiles, 1])
                    .block([256, 1, 1])
                    .shared_mem(TC64_FP8_DN_SMEM)
                    .arg_ptr(qt.lut4096_e4m3_dev)
                    .arg_ptr(expert_ptrs)
                    .arg_ptr(expert_meta)
                    .arg_ptr(qt.sorted_picks_dev)
                    .arg_ptr(qt.tc_tiles_dev)
                    .arg_ptr(qt.h_fp8_dev)
                    .arg_ptr(qt.h_scale_dev)
                    .arg_ptr(qt.down_picks_dev)
                    .arg_i32(self.hidden as i32)
                    .arg_i32(self.inter as i32)
                    .arg_f32(qt.lut_e4m3_inv_scale)
                    .launch(ops.stream)?;
                let sum_vec8 = self.hidden.is_multiple_of(8)
                    && qt.down_picks_dev.0.is_multiple_of(16)
                    && out.0.is_multiple_of(16);
                let sum_grid_x = if sum_vec8 {
                    ((self.hidden / 8) as u32).div_ceil(256)
                } else {
                    (self.hidden as u32).div_ceil(256)
                };
                KernelLaunch::new(gpu, v2.sum_down_bf16)
                    .grid([sum_grid_x, t as u32, 1])
                    .block([256, 1, 1])
                    .arg_ptr(qt.down_picks_dev)
                    .arg_ptr(out)
                    .arg_i32(t as i32)
                    .arg_i32(TOP_K as i32)
                    .arg_i32(self.hidden as i32)
                    .launch(ops.stream)?;
            } else {
                const TC64_GU_SMEM: u32 = 16_384 + (64 + 256) * 40 * 2;
                const TC64_DN_SMEM: u32 = 16_384 + (64 + 128) * 40 * 2;
                KernelLaunch::new(gpu, v2.tc64_gate_up)
                    .grid([(self.inter as u32).div_ceil(128), max_tiles, 1])
                    .block([256, 1, 1])
                    .shared_mem(TC64_GU_SMEM)
                    .arg_ptr(qt.lut4096_bf16_dev)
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
                KernelLaunch::new(gpu, v2.tc64_down)
                    .grid([(self.hidden as u32).div_ceil(128), max_tiles, 1])
                    .block([256, 1, 1])
                    .shared_mem(TC64_DN_SMEM)
                    .arg_ptr(qt.lut4096_bf16_dev)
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

impl Drop for Fq15RoutedMoe {
    fn drop(&mut self) {
        if let Some(cache) = &self.lru_cache
            && let Ok(lru) = cache.lock()
        {
            let total = lru.hits_uma + lru.hits_lru + lru.misses_nvme;
            if total > 0 {
                let uma_pct = 100.0 * (lru.hits_uma as f64) / (total as f64);
                let cache_pct = 100.0 * ((lru.hits_uma + lru.hits_lru) as f64) / (total as f64);
                tracing::info!(
                    hits_uma = lru.hits_uma,
                    hits_lru = lru.hits_lru,
                    misses_nvme = lru.misses_nvme,
                    uma_hit_pct = format_args!("{uma_pct:.2}%"),
                    total_hit_pct = format_args!("{cache_pct:.2}%"),
                    "DSV41_APEX_HYBRID_STATS"
                );
            }
        }
    }
}

impl V41RoutedMoe for Fq15RoutedMoe {
    fn begin_pass(&self, token_ids: &[u32]) -> Result<()> {
        sync_image_dev_flags(
            self.gpu.as_ref(),
            self.image_dev,
            &self.image_dev_dirty,
            self.max_t,
            token_ids,
        )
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

        // 1. Router logits + Top-6 selection (`image_dev` pre-zeroed -> graph-capture safe).
        // `dsv41_router_logits_batch_bf16w` reads each router weight row once per 8 tokens (8x less
        // weight traffic than `router_bf16`) and tiles across `grid.y = ceil(t / 8)` for all `t >= 2`.
        if let (Some(b), Some(rb)) = (router.gate_w_bf16, self.router_bf16_batch)
            && t >= 2
        {
            KernelLaunch::new(gpu, rb)
                .grid([
                    (ROUTER_EXPERTS as u32).div_ceil(ROUTER_WARPS),
                    t.div_ceil(8) as u32,
                    1,
                ])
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

        // 2. Batched BF16 -> F32 input rotation (FWHT-1024+suh for APEX had_1024_256, else FWHT-128).
        // When `tc64_fp8` prefill runs fused `fq15_fwht1024_bf16_to_e4m3_rows_sm121` directly from
        // `y` into `x_fp8_dev`, skip writing the 167.8 MB FP32 `x_rot_dev` buffer altogether.
        let skip_f32_fwht1024 = self.will_use_tc64_fp8(ld, t)
            && self.hidden.is_multiple_of(1024)
            && self.hidden <= 8192
            && y.0.is_multiple_of(8);
        if !skip_f32_fwht1024 {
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
        }

        match (self.format, &ld.storage) {
            (
                Fq15Format::Base3Sign1b,
                LayerStorage::Resident {
                    expert_ptrs,
                    expert_is_b3: Some(is_b3),
                },
            ) => {
                if let Some(comp) = self.complement_moe {
                    launch_fq15_complement_moe_gate_up_swiglu(
                        gpu,
                        comp.gate_up_swiglu(),
                        &Fq15ComplementMoeGateUpArgs {
                            expert_ptrs: *expert_ptrs,
                            expert_is_b3: *is_b3,
                            route_idx: self.route_idx_dev,
                            route_w: self.route_w_dev,
                            x_rot: self.x_rot_dev,
                            h_out: self.h_buf_dev,
                            t,
                            top_k: TOP_K,
                            hidden: self.hidden,
                            inter: self.inter,
                            swiglu_limit: self.swiglu_limit,
                        },
                        ops.stream,
                    )?;
                } else {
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
                }

                self.invoke_activation_tap(ops, layer, t, y)?;
                KernelLaunch::new(gpu, self.fwht_f32)
                    .grid([(self.inter / 128) as u32, (t * TOP_K) as u32, 1])
                    .block([32, 1, 1])
                    .arg_ptr(self.h_buf_dev)
                    .arg_u32((t * TOP_K) as u32)
                    .arg_u32(self.inter as u32)
                    .launch(ops.stream)?;

                if let Some(comp) = self.complement_moe {
                    launch_fq15_complement_moe_down_combine_bf16(
                        gpu,
                        comp.down_combine_bf16(),
                        &Fq15ComplementMoeDownArgs {
                            expert_ptrs: *expert_ptrs,
                            expert_is_b3: *is_b3,
                            route_idx: self.route_idx_dev,
                            h_rot: self.h_buf_dev,
                            out_bf16: out,
                            t,
                            top_k: TOP_K,
                            hidden: self.hidden,
                            inter: self.inter,
                        },
                        ops.stream,
                    )?;
                } else {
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
            }
            (Fq15Format::QtipApex, LayerStorage::Resident { expert_ptrs, .. }) => {
                let apex_ld = ld.apex.as_ref().context("missing ApexLayerDev")?;
                let meta_dev = apex_ld
                    .meta_dev
                    .context("missing resident APEX expert_meta")?;
                self.launch_qtip_apex(ops, layer, ld, y, *expert_ptrs, meta_dev, t, 0, out)?;
            }
            (
                Fq15Format::QtipApex,
                LayerStorage::HybridExpert {
                    direct_file,
                    file,
                    expert_ptrs_dev,
                    resident_ptrs,
                },
            ) => {
                let apex_ld = ld.apex.as_ref().context("missing ApexLayerDev")?;
                let meta_dev = apex_ld
                    .meta_dev
                    .context("missing hybrid APEX expert_meta")?;
                gpu.synchronize(ops.stream)?;
                let n_picks = t * TOP_K;
                let mut idx_raw = vec![0u8; n_picks * 4];
                gpu.copy_d2h(self.route_idx_dev, &mut idx_raw)?;
                let mut seen_cold = vec![false; ROUTER_EXPERTS];
                let mut unique_cold = Vec::new();
                let mut uma_hits = 0u64;
                for c in idx_raw.chunks_exact(4) {
                    let eid = parse_router_expert_id(c)?;
                    if resident_ptrs[eid].is_some() {
                        uma_hits += 1;
                    } else if !seen_cold[eid] {
                        seen_cold[eid] = true;
                        unique_cold.push(eid);
                    }
                }
                let mut lru = self
                    .lru_cache
                    .as_ref()
                    .context("missing ExpertLruCache")?
                    .lock()
                    .expect("ExpertLruCache poisoned");
                // We synchronized `ops.stream` above, so any prior async pinned copies on this
                // stream have already completed and their host staging buffers may be reused.
                if lru.pinned_in_flight_stream == Some(ops.stream) {
                    lru.pinned_in_flight_stream = None;
                }
                if lru.ptrs_in_flight_stream == Some(ops.stream) {
                    lru.ptrs_in_flight_stream = None;
                }
                lru.hits_uma += uma_hits;
                let jobs = lru.plan_layer(layer, &unique_cold)?;
                if !jobs.is_empty() {
                    let apply_vp = !apex_ld.vp_gains.is_identity();
                    let vp_gains = apex_ld.vp_gains;
                    let hidden = self.hidden;
                    let inter = self.inter;
                    let slot_bytes = lru.slot_bytes;
                    let slab_base = lru.slab_dev.0;
                    let staging_stride = lru.staging_stride;
                    let staging_align_off = lru.staging_align_off;
                    // Validate all miss sizes before starting any NVMe I/O or mutating LRU slots.
                    for &(_, eid) in &jobs {
                        let rel_start = apex_ld.rel_offsets[eid];
                        let exp_len = (apex_ld.rel_offsets[eid + 1] - rel_start) as usize;
                        ensure!(
                            exp_len <= slot_bytes,
                            "cold expert ({layer},{eid}) size {exp_len} > LRU slot_bytes {slot_bytes}"
                        );
                    }
                    for wave in jobs.chunks(HYBRID_NVME_WAVE) {
                        if let Some(prev_stream) = lru.pinned_in_flight_stream.take() {
                            gpu.synchronize(prev_stream)?;
                        }
                        let mut wave_meta: Vec<(usize, usize, u64, usize, ApexExpertMeta)> =
                            Vec::with_capacity(wave.len());
                        for &(slot_idx, eid) in wave {
                            let rel_start = apex_ld.rel_offsets[eid];
                            let exp_len = (apex_ld.rel_offsets[eid + 1] - rel_start) as usize;
                            wave_meta.push((
                                slot_idx,
                                eid,
                                apex_ld.payload_offset + rel_start,
                                exp_len,
                                apex_ld.host_meta[eid],
                            ));
                        }
                        let use_pinned = lru.pinned_staging.is_some();
                        let wave_span = wave_meta.len() * staging_stride;
                        let lru_inner = &mut *lru;
                        let staging_slice: &mut [u8] = if let Some(pb) =
                            lru_inner.pinned_staging.as_mut()
                        {
                            &mut pb.as_mut_slice()[staging_align_off..staging_align_off + wave_span]
                        } else {
                            if lru_inner.host_buf.len() < wave_span {
                                lru_inner.host_buf.resize(wave_span, 0);
                            }
                            &mut lru_inner.host_buf[..wave_span]
                        };
                        let mut rest = staging_slice;
                        let mut slices: Vec<(u64, usize, ApexExpertMeta, &mut [u8])> =
                            Vec::with_capacity(wave_meta.len());
                        for &(_, _, file_off, exp_len, meta) in &wave_meta {
                            let (head, tail) = rest.split_at_mut(staging_stride);
                            slices.push((file_off, exp_len, meta, head));
                            rest = tail;
                        }
                        let direct_ref = direct_file.as_ref();
                        let slice_offs: Vec<usize> =
                            std::thread::scope(|scope| -> Result<Vec<usize>> {
                                let mut handles =
                                    Vec::with_capacity(slices.len().saturating_sub(1));
                                let mut iter = slices.into_iter();
                                let first = iter.next();
                                for (file_off, exp_len, meta, buf) in iter {
                                    handles.push(scope.spawn(move || -> Result<usize> {
                                        let off = read_expert_aligned(
                                            direct_ref, file, buf, file_off, exp_len,
                                        )?;
                                        if apply_vp {
                                            scale_apex_expert_rscales(
                                                &mut buf[off..off + exp_len],
                                                hidden,
                                                inter,
                                                meta,
                                                vp_gains,
                                            );
                                        }
                                        Ok(off)
                                    }));
                                }
                                let mut offs = Vec::with_capacity(wave_meta.len());
                                if let Some((file_off, exp_len, meta, buf)) = first {
                                    let off = read_expert_aligned(
                                        direct_ref, file, buf, file_off, exp_len,
                                    )?;
                                    if apply_vp {
                                        scale_apex_expert_rscales(
                                            &mut buf[off..off + exp_len],
                                            hidden,
                                            inter,
                                            meta,
                                            vp_gains,
                                        );
                                    }
                                    offs.push(off);
                                }
                                for h in handles {
                                    let off = h.join().map_err(|_| {
                                        anyhow::anyhow!("HybridExpert NVMe pread worker panicked")
                                    })??;
                                    offs.push(off);
                                }
                                Ok(offs)
                            })?;
                        for (idx, &(slot_idx, eid, _, exp_len, _)) in wave_meta.iter().enumerate() {
                            let dst = DevicePtr(slab_base + (slot_idx * slot_bytes) as u64);
                            // Evict the prior occupant right before overwriting `dst`, and only
                            // commit `(layer, eid)` after the H2D transfer succeeds so errors never
                            // expose stale or uninitialized device slots as cache hits.
                            lru.evict_slot(slot_idx);
                            if use_pinned {
                                let pb = lru
                                    .pinned_staging
                                    .as_ref()
                                    .context("missing pinned_staging")?;
                                let pinned_off =
                                    staging_align_off + idx * staging_stride + slice_offs[idx];
                                let slice = pb.pinned_slice_range(pinned_off, exp_len)?;
                                // SAFETY: `pb` is owned by `ExpertLruCache`; we record
                                // `pinned_in_flight_stream = Some(ops.stream)` below and synchronize
                                // before reusing `pinned_staging` or dropping `ExpertLruCache`.
                                unsafe {
                                    gpu.copy_h2d_pinned_async(slice, dst, ops.stream)?;
                                }
                                lru.pinned_in_flight_stream = Some(ops.stream);
                            } else {
                                let off = idx * staging_stride + slice_offs[idx];
                                gpu.copy_h2d(&lru.host_buf[off..off + exp_len], dst)?;
                            }
                            lru.commit_slot(slot_idx, layer, eid);
                        }
                    }
                }
                if lru.layer_ptrs_dirty[layer] {
                    if let Some(prev_stream) = lru.ptrs_in_flight_stream.take() {
                        gpu.synchronize(prev_stream)?;
                    }
                    let ptrs_bytes = ROUTER_EXPERTS * 8;
                    let lru_inner = &mut *lru;
                    if let Some(pb) = lru_inner.ptrs_pinned.as_mut() {
                        let dst_slice = &mut pb.as_mut_slice()[..ptrs_bytes];
                        for (i, &p) in lru_inner.layer_ptrs_host[layer].iter().enumerate() {
                            dst_slice[i * 8..(i + 1) * 8].copy_from_slice(&p.to_le_bytes());
                        }
                        let pinned = pb.pinned_slice(ptrs_bytes)?;
                        // SAFETY: `pb` is owned by `ExpertLruCache`; we record
                        // `ptrs_in_flight_stream = Some(ops.stream)` below and synchronize before
                        // reusing `ptrs_pinned` or dropping `ExpertLruCache`.
                        unsafe {
                            gpu.copy_h2d_pinned_async(pinned, *expert_ptrs_dev, ops.stream)?;
                        }
                        lru_inner.ptrs_in_flight_stream = Some(ops.stream);
                    } else {
                        let p_bytes: Vec<u8> = lru_inner.layer_ptrs_host[layer]
                            .iter()
                            .flat_map(|x| x.to_le_bytes())
                            .collect();
                        gpu.copy_h2d(&p_bytes, *expert_ptrs_dev)?;
                    }
                    lru_inner.layer_ptrs_dirty[layer] = false;
                }
                drop(lru);
                self.launch_qtip_apex(ops, layer, ld, y, *expert_ptrs_dev, meta_dev, t, 0, out)?;
            }
            (Fq15Format::QtipApex, LayerStorage::NvmeFile { file }) => {
                let apex_ld = ld.apex.as_ref().context("missing ApexLayerDev")?;
                gpu.synchronize(ops.stream)?;
                let n_picks = t * TOP_K;
                let mut idx_raw = vec![0u8; n_picks * 4];
                gpu.copy_d2h(self.route_idx_dev, &mut idx_raw)?;
                let eids: Vec<usize> = idx_raw
                    .chunks_exact(4)
                    .map(parse_router_expert_id)
                    .collect::<Result<Vec<_>>>()?;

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
                    .map(parse_router_expert_id)
                    .collect::<Result<Vec<_>>>()?;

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
                    .map(parse_router_expert_id)
                    .collect::<Result<Vec<_>>>()?;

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
    fn qtipa_header_parses_v2_magic() {
        let flags = QTIPA_FLAG_HAS_SUH | QTIPA_FLAG_HAS_SVH | QTIPA_FLAG_HAD_1024_256;
        let (mut hdr, len) = build_synthetic_qtipa_header(flags, 7120, false);
        hdr[0..8].copy_from_slice(QTIPA2_MAGIC);
        let parsed = parse_qtipa_header(&hdr, len, 5120, 2304).expect("QTIPA002 header");
        assert_eq!(parsed.layout, QtipaLayout::PlaneU64V2);
        assert_eq!(parsed.payload_offset, 7120);
    }

    #[test]
    fn expert_lru_cache_evicts_oldest_and_marks_owner_dirty() {
        let layer_ptrs = vec![vec![0u64; 4], vec![0u64; 4]];
        let mut lru = ExpertLruCache::new(DevicePtr(0x1000), 256, 2, layer_ptrs);
        let j0 = lru.plan_layer(0, &[1, 2]).expect("fill 2 slots");
        assert_eq!(j0, vec![(0, 1), (1, 2)]);
        for &(slot_idx, eid) in &j0 {
            lru.evict_slot(slot_idx);
            lru.commit_slot(slot_idx, 0, eid);
        }
        assert!(lru.layer_ptrs_dirty[0]);
        lru.layer_ptrs_dirty[0] = false;
        // Touch (0, 1) so (0, 2) becomes oldest.
        assert!(lru.plan_layer(0, &[1]).expect("lru hit").is_empty());
        assert_eq!(lru.hits_lru, 1);
        // Miss (1, 3) must evict (0, 2) in slot 1 and mark layer 0 dirty with zeroed ptr.
        let j1 = lru.plan_layer(1, &[3]).expect("evict oldest");
        assert_eq!(j1, vec![(1, 3)]);
        for &(slot_idx, eid) in &j1 {
            lru.evict_slot(slot_idx);
            lru.commit_slot(slot_idx, 1, eid);
        }
        assert_eq!(lru.layer_ptrs_host[0][2], 0);
        assert!(lru.layer_ptrs_dirty[0]);
        assert_eq!(lru.layer_ptrs_host[1][3], 0x1100);
        assert!(lru.layer_ptrs_dirty[1]);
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

        let ldlq_mild = ApexVpGains::from_env_with_reader_mode(false, true, |_| None);
        assert!((ldlq_mild.for_bits(2) - 1.056).abs() < 1e-6);
        assert!((ldlq_mild.for_bits(3) - 1.042).abs() < 1e-6);
        assert!((ldlq_mild.for_bits(4) - 1.0193).abs() < 1e-6);
        assert!((ldlq_mild.for_bits(5) - 1.0088).abs() < 1e-6);
        assert!((ldlq_mild.for_bits(6) - 1.0035).abs() < 1e-6);
        assert!((ldlq_mild.for_bits(7) - 1.00).abs() < 1e-6);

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
    fn effective_fq15_uma_headroom_respects_startup_floor_unless_overridden() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let default_floor = spark_runtime::startup_ledger::QUALIFICATION_FLOOR_BYTES as u64;
        assert_eq!(default_floor, 6_656 * MIB);

        // Preset 4.5 GiB at C=1 without floor override clamps up to at least 7.5 GiB (7,680 MiB).
        assert_eq!(
            effective_fq15_uma_headroom_bytes(4.5, default_floor, 1, false),
            7_680 * MIB
        );
        // At C=2, default_floor (6,656) + 512 + 2 * 300 = 7,768 MiB (> 7.5 GiB).
        assert_eq!(
            effective_fq15_uma_headroom_bytes(4.5, default_floor, 2, false),
            7_768 * MIB
        );
        // At C=8, default_floor (6,656) + 512 + 8 * 300 = 9,568 MiB.
        assert_eq!(
            effective_fq15_uma_headroom_bytes(4.5, default_floor, 8, false),
            9_568 * MIB
        );
        // Configured headroom above floor + slack + batch reserve is preserved verbatim.
        assert_eq!(
            effective_fq15_uma_headroom_bytes(13.5, default_floor, 2, false),
            13 * GIB + 512 * MIB
        );
        assert_eq!(
            effective_fq15_uma_headroom_bytes(9.0, default_floor, 2, false),
            9 * GIB
        );
        // Raised startup floor (e.g. 8,192 MiB) at C=2 clamps to 8,192 + 512 + 600 = 9,304 MiB.
        assert_eq!(
            effective_fq15_uma_headroom_bytes(4.5, 8_192 * MIB, 2, false),
            9_304 * MIB
        );
        // Explicit ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE=1 honors the 4.5 GiB override verbatim.
        assert_eq!(
            effective_fq15_uma_headroom_bytes(4.5, default_floor, 8, true),
            4 * GIB + 512 * MIB
        );
        // Non-finite or negative configured headroom never underflows or panics.
        assert_eq!(
            effective_fq15_uma_headroom_bytes(f64::NAN, default_floor, 1, false),
            7_680 * MIB
        );
        assert_eq!(
            effective_fq15_uma_headroom_bytes(-2.0, default_floor, 1, true),
            0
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

    #[test]
    fn expert_lru_cache_does_not_commit_before_io_succeeds() {
        let layer_ptrs = vec![vec![0u64; 8], vec![0u64; 8]];
        let mut lru = ExpertLruCache::new(DevicePtr(0x1_0000), 4096, 2, layer_ptrs);

        // Plan two misses: metadata must stay clean until commit_slot is called.
        let jobs = lru.plan_layer(0, &[1, 2]).expect("plan layer 0");
        assert_eq!(jobs.len(), 2);
        assert!(lru.key_to_slot.is_empty());
        assert_eq!(lru.layer_ptrs_host[0][1], 0);
        assert_eq!(lru.layer_ptrs_host[0][2], 0);
        assert_eq!(lru.misses_nvme, 0);

        // Commit both after simulated H2D succeeds.
        for (slot_idx, eid) in jobs {
            lru.evict_slot(slot_idx);
            lru.commit_slot(slot_idx, 0, eid);
        }
        assert_eq!(lru.key_to_slot.len(), 2);
        assert_ne!(lru.layer_ptrs_host[0][1], 0);
        assert_ne!(lru.layer_ptrs_host[0][2], 0);

        // Re-planning (0, 1) and (0, 2) must now be LRU hits with zero misses.
        assert!(lru.plan_layer(0, &[1, 2]).expect("hit plan").is_empty());
        assert_eq!(lru.hits_lru, 2);

        // Plan a miss on layer 1 that will evict a victim from layer 0, then simulate an H2D
        // failure after evicting the slot: neither the victim nor the failed expert may be live.
        let miss_jobs = lru.plan_layer(1, &[5]).expect("plan layer 1");
        assert_eq!(miss_jobs.len(), 1);
        let (victim_slot, failed_eid) = miss_jobs[0];
        let prior_owner = lru.slots[victim_slot].owner.expect("occupied victim");
        lru.evict_slot(victim_slot);
        // Simulated copy_h2d error -> do NOT call commit_slot!
        assert!(lru.slots[victim_slot].owner.is_none());
        assert!(!lru.key_to_slot.contains_key(&prior_owner));
        assert!(!lru.key_to_slot.contains_key(&(1, failed_eid)));
        assert_eq!(lru.layer_ptrs_host[prior_owner.0][prior_owner.1], 0);
        assert_eq!(lru.layer_ptrs_host[1][failed_eid], 0);
        assert!(lru.layer_ptrs_dirty[prior_owner.0]);
    }

    #[test]
    fn hybrid_budget_never_exceeds_uma_budget_with_large_cold_experts() {
        // Construct 2 layers where every expert is large (6+6 bit, much larger than 2+3 bit).
        let big_bytes = apex_expert_bytes(5120, 2304, 6, 6);
        let mk_hdr = || {
            let mut rel = Vec::with_capacity(ROUTER_EXPERTS + 1);
            let mut off = 0u64;
            for _ in 0..ROUTER_EXPERTS {
                rel.push(off);
                off += big_bytes as u64;
            }
            rel.push(off);
            QtipaHeader {
                layout: QtipaLayout::PlaneU64V2,
                flags: 0,
                payload_offset: 0,
                rel_offsets: rel,
                meta: vec![
                    ApexExpertMeta {
                        b_gu: 6,
                        b_dn: 6,
                        flags: 0,
                        w2_off: 0,
                    };
                    ROUTER_EXPERTS
                ],
                payload_bytes: off as usize,
                max_expert_bytes: big_bytes,
            }
        };
        let hdrs = vec![mk_hdr(), mk_hdr()];
        let routers: Vec<(usize, RouterF32)> = (0..2)
            .map(|l| {
                (
                    l,
                    RouterF32 {
                        gate_w: DevicePtr(0),
                        gate_w_bf16: None,
                        bias: vec![0.0; ROUTER_EXPERTS],
                        bias_vl: vec![0.0; ROUTER_EXPERTS],
                    },
                )
            })
            .collect();
        let total = hdrs.iter().map(|h| h.payload_bytes as u64).sum::<u64>();
        // Tight budget (60% of total) with small desired pool (1 GiB): old formula guessed 2+3 bit
        // and overshot `uma_budget_bytes` when `min_slots * big_bytes > desired_pool`.
        let uma_budget = (total * 6) / 10;
        let desired_pool = 1u64 << 30;
        let (_, slot_bytes, num_slots, pinned_bytes, cold_count) =
            plan_apex_hybrid_budget(&hdrs, &routers, None, uma_budget, desired_pool);
        assert!(cold_count > 0);
        let actual_pool = (num_slots * slot_bytes) as u64;
        assert!(
            pinned_bytes + actual_pool <= uma_budget,
            "hybrid plan overshot budget: pinned={pinned_bytes} + pool={actual_pool} > budget={uma_budget}"
        );
    }

    #[test]
    fn hybrid_pinning_uses_per_layer_zscore_neg_bias_and_routing_freq_knapsack() {
        let exp_bytes = apex_expert_bytes(5120, 2304, 2, 3);
        let mk_hdr = || {
            let mut rel = Vec::with_capacity(ROUTER_EXPERTS + 1);
            let mut off = 0u64;
            for _ in 0..ROUTER_EXPERTS {
                rel.push(off);
                off += exp_bytes as u64;
            }
            rel.push(off);
            QtipaHeader {
                layout: QtipaLayout::PlaneU64V2,
                flags: 0,
                payload_offset: 0,
                rel_offsets: rel,
                meta: vec![
                    ApexExpertMeta {
                        b_gu: 2,
                        b_dn: 3,
                        flags: 0,
                        w2_off: (2 * apex_mat_bytes(2304, 5120, 2)) as u32,
                    };
                    ROUTER_EXPERTS
                ],
                payload_bytes: off as usize,
                max_expert_bytes: exp_bytes,
            }
        };
        let hdrs = vec![mk_hdr(), mk_hdr()];
        // Layer 0 has positive shifted biases [-0.5..+0.5]; Layer 1 has heavily negative biases
        // [-10.0..-2.0]. Within each layer, expert 0 has the MOST NEGATIVE bias (hottest!) and
        // expert 383 has the MOST POSITIVE bias (coldest!).
        let mk_router = |l: usize, shift: f32, scale: f32| {
            let bias: Vec<f32> = (0..ROUTER_EXPERTS)
                .map(|e| shift + scale * (e as f32 / ROUTER_EXPERTS as f32))
                .collect();
            (
                l,
                RouterF32 {
                    gate_w: DevicePtr(0),
                    gate_w_bf16: None,
                    bias_vl: bias.clone(),
                    bias,
                },
            )
        };
        let routers = vec![mk_router(0, 0.0, 1.0), mk_router(1, -10.0, 8.0)];
        // Budget for exactly 4 experts total (2 per layer): per-layer z-scored `-bias` must pick
        // experts 0 and 1 in BOTH layer 0 and layer 1 (not starve either layer and not pick 383!).
        let (pinned, _, _, cold) =
            plan_apex_hybrid_pins(&hdrs, &routers, None, (4 * exp_bytes) as u64);
        assert_eq!(cold, 2 * ROUTER_EXPERTS - 4);
        assert!(pinned[0][0] && pinned[0][1] && !pinned[0][ROUTER_EXPERTS - 1]);
        assert!(pinned[1][0] && pinned[1][1] && !pinned[1][ROUTER_EXPERTS - 1]);

        // With explicit routing_freq overriding bias, knapsack must pin the highest-freq experts.
        let mut freq = vec![0.0f32; 2 * ROUTER_EXPERTS];
        freq[42] = 100.0;
        freq[ROUTER_EXPERTS + 99] = 90.0;
        let (pinned_f, _, _, _) =
            plan_apex_hybrid_pins(&hdrs, &routers, Some(&freq), (2 * exp_bytes) as u64);
        assert!(pinned_f[0][42]);
        assert!(pinned_f[1][99]);
        assert!(!pinned_f[0][0]);
    }

    #[test]
    fn qtipa_header_accepts_b1_cold_tail_experts() {
        let hidden = 5120usize;
        let inter = 2304usize;
        let b1_bytes = apex_expert_bytes(hidden, inter, 1, 1);
        let hdr_len = qtipa_header_bytes(ROUTER_EXPERTS);
        let mut hdr = vec![0u8; hdr_len];
        hdr[0..8].copy_from_slice(QTIPA2_MAGIC);
        hdr[8..12].copy_from_slice(&(QTIPA_FLAG_HAD_1024_256 | QTIPA_FLAG_VP_BAKED).to_le_bytes());
        hdr[12..16].copy_from_slice(&(ROUTER_EXPERTS as u32).to_le_bytes());
        hdr[16..20].copy_from_slice(&(hidden as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(inter as u32).to_le_bytes());
        hdr[24..32].copy_from_slice(&(hdr_len as u64).to_le_bytes());
        let mut off = 0u64;
        for eid in 0..=ROUTER_EXPERTS {
            let p = 32 + eid * 8;
            hdr[p..p + 8].copy_from_slice(&off.to_le_bytes());
            if eid < ROUTER_EXPERTS {
                off += b1_bytes as u64;
            }
        }
        let meta_base = 32 + (ROUTER_EXPERTS + 1) * 8;
        let m = ApexExpertMeta {
            b_gu: 1,
            b_dn: 1,
            flags: 0,
            w2_off: (2 * apex_mat_bytes(inter, hidden, 1)) as u32,
        };
        for eid in 0..ROUTER_EXPERTS {
            hdr[meta_base + eid * 8..meta_base + (eid + 1) * 8].copy_from_slice(&m.to_le_bytes());
        }
        let parsed = parse_qtipa_header(&hdr, hdr_len as u64 + off, hidden, inter)
            .expect("B=1 QTIPA002 header must parse cleanly");
        assert_eq!(parsed.layout, QtipaLayout::PlaneU64V2);
        assert_eq!(parsed.meta[0].b_gu, 1);
        assert_eq!(parsed.meta[0].b_dn, 1);
        assert_eq!(parsed.max_expert_bytes, b1_bytes);
    }

    #[test]
    fn post_plan_scratch_reserve_matches_qtip_fp8_and_full_fp32_allocations() {
        let max_exp = apex_expert_bytes(5120, 2304, 4, 4);
        let compact_8192 = fq15_post_plan_scratch_bytes(
            Fq15Format::QtipApex,
            8192,
            5120,
            2304,
            true,
            true,
            false,
            max_exp,
        );
        let full_8192 = fq15_post_plan_scratch_bytes(
            Fq15Format::QtipApex,
            8192,
            5120,
            2304,
            false,
            false,
            false,
            max_exp,
        );
        let compact_2048 = fq15_post_plan_scratch_bytes(
            Fq15Format::QtipApex,
            2048,
            5120,
            2304,
            true,
            true,
            false,
            max_exp,
        );
        // At max_t=8192:
        // - compact tc64_fp8 scratch is ~679 MiB (logits 12 + fp8 155 + down_picks 480 + h_buf 32).
        // - full FP32 QTIP (no tc64_fp8) is ~1,405 MiB (logits 12 + down_picks 960 + h_buf 432).
        assert!(
            (650 * 1024 * 1024..=750 * 1024 * 1024).contains(&compact_8192),
            "unexpected compact_8192 scratch: {compact_8192}"
        );
        assert!(
            (1_390 * 1024 * 1024..=1_430 * 1024 * 1024).contains(&full_8192),
            "unexpected full_8192 scratch: {full_8192}"
        );
        assert!(
            compact_2048 < compact_8192 / 2,
            "chunk 2048 scratch ({compact_2048}) should be well below half of chunk 8192 ({compact_8192})"
        );
        // Enabling hybrid LRU adds pinned staging reserve on top.
        let hybrid_8192 = fq15_post_plan_scratch_bytes(
            Fq15Format::QtipApex,
            8192,
            5120,
            2304,
            true,
            true,
            true,
            max_exp,
        );
        assert!(hybrid_8192 > compact_8192);
    }

    #[test]
    fn hybrid_lru_validation_rejects_undersized_cold_pool() {
        let exp_bytes = apex_expert_bytes(5120, 2304, 3, 3);
        let mk_hdr = || {
            let mut rel = Vec::with_capacity(ROUTER_EXPERTS + 1);
            let mut off = 0u64;
            for _ in 0..ROUTER_EXPERTS {
                rel.push(off);
                off += exp_bytes as u64;
            }
            rel.push(off);
            QtipaHeader {
                layout: QtipaLayout::PlaneU64V2,
                flags: 0,
                payload_offset: 0,
                rel_offsets: rel,
                meta: vec![
                    ApexExpertMeta {
                        b_gu: 3,
                        b_dn: 3,
                        flags: 0,
                        w2_off: 0,
                    };
                    ROUTER_EXPERTS
                ],
                payload_bytes: off as usize,
                max_expert_bytes: exp_bytes,
            }
        };
        let hdrs = vec![mk_hdr()];
        let routers = vec![(
            0usize,
            RouterF32 {
                gate_w: DevicePtr(0),
                gate_w_bf16: None,
                bias: vec![0.0; ROUTER_EXPERTS],
                bias_vl: vec![0.0; ROUTER_EXPERTS],
            },
        )];
        // Budget can hold only 10 experts (< ROUTER_EXPERTS=384): must fail closed at load time
        // instead of silently clamping to num_slots=1..10 and crashing select_victim on prefill.
        let tiny_budget = (10 * exp_bytes) as u64;
        let (_, slot_bytes, num_slots, _, cold_count) =
            plan_apex_hybrid_budget(&hdrs, &routers, None, tiny_budget, 1u64 << 30);
        assert!(cold_count > num_slots);
        assert!(
            validate_hybrid_lru_slots(cold_count, num_slots, slot_bytes, tiny_budget, 0).is_err(),
            "undersized cold LRU pool (num_slots={num_slots} < min={}) must be rejected",
            ROUTER_EXPERTS.min(cold_count)
        );
    }

    #[test]
    fn begin_pass_image_flags_updates_multimodal_and_stays_zero_op_on_text() {
        use super::super::image_splice::{IMAGE_PAD_ID, IMAGE_SENTINEL_ID};
        use spark_runtime::gpu::mock::MockGpuBackend;
        use std::sync::atomic::{AtomicBool, Ordering};

        let gpu = MockGpuBackend::new();
        let max_t = 8usize;
        let image_dev = gpu.alloc(max_t).expect("alloc image_dev");
        gpu.memset(image_dev, 0, max_t).expect("zero image_dev");
        let dirty = AtomicBool::new(false);

        // 1. Text-only pass when clean: zero GPU ops (CUDA-graph safe).
        sync_image_dev_flags(&gpu, image_dev, &dirty, max_t, &[10, 20, 30]).expect("text 1");
        assert!(!dirty.load(Ordering::Acquire));

        // 2. Multimodal pass uploads exact 0/1 flags for IMAGE_SENTINEL_ID & IMAGE_PAD_ID.
        sync_image_dev_flags(
            &gpu,
            image_dev,
            &dirty,
            max_t,
            &[10, IMAGE_SENTINEL_ID, IMAGE_PAD_ID, 42],
        )
        .expect("vl pass");
        assert!(dirty.load(Ordering::Acquire));
        let mut readback = vec![0u8; max_t];
        gpu.copy_d2h(image_dev, &mut readback).expect("d2h vl");
        assert_eq!(&readback[..4], &[0, 1, 1, 0]);

        // 3. Oversized multimodal pass fails closed.
        let too_many = vec![IMAGE_PAD_ID; max_t + 1];
        assert!(sync_image_dev_flags(&gpu, image_dev, &dirty, max_t, &too_many).is_err());

        // 4. Subsequent text-only pass zeroes image_dev once and resets dirty=false.
        sync_image_dev_flags(&gpu, image_dev, &dirty, max_t, &[10, 20]).expect("text 2");
        assert!(!dirty.load(Ordering::Acquire));
        gpu.copy_d2h(image_dev, &mut readback).expect("d2h cleared");
        assert!(readback.iter().all(|&b| b == 0));
    }

    #[test]
    fn parse_router_expert_id_rejects_negative_and_out_of_range() {
        assert_eq!(parse_router_expert_id(&0i32.to_le_bytes()).unwrap(), 0);
        assert_eq!(
            parse_router_expert_id(&((ROUTER_EXPERTS - 1) as i32).to_le_bytes()).unwrap(),
            ROUTER_EXPERTS - 1
        );
        assert!(parse_router_expert_id(&(-1i32).to_le_bytes()).is_err());
        assert!(parse_router_expert_id(&(ROUTER_EXPERTS as i32).to_le_bytes()).is_err());
    }
}
