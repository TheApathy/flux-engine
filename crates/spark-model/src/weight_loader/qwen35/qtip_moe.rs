// SPDX-License-Identifier: AGPL-3.0-only

//! Binary sidecar loader for **3.25-bpw Hadamard-64 QTIP** routed MoE layers
//! (`q4_qtip_w13_optA_tp1.bin` and `q4_qtip_w2_353b_tp1.bin`) supporting both
//! **`Qwen4-35B-A3B`** (`40L, H=2048, I=512, E=256, top_k=8`, 2048-byte header) and
//! **`Qwen3.8-Flash-Next`** (`48L, H=2560, I=640, E=512, top_k=10`, 2240-byte header).
//!
//! Layout (`64 + 1024 + num_layers * 24` bytes): 64-byte fixed header + 1024-byte canonical
//! `HYB-2048` `__half2` LUT + `num_layers` × 24-byte `QtipLayerEntry` descriptors. Parses
//! both headers once and streams each layer's routed tensors (`W13_q`, `W13_rs`, `W2_q`,
//! `W2_rs`) to GPU in bounded 16-MiB `pread` chunks with zero `mmap` page-cache pressure
//! and zero redundant host RAM spikes.

use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use parking_lot::Mutex;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightStore;

use crate::layers::moe::qtip_backend::{
    QTIP_LUT_TENSOR_NAME, QTIP_MAX_BITS_X2, QTIP_MIN_BITS_X2, QTIP_QWEN4_HAD_SIZE,
    QTIP_QWEN4_LAYERS, QtipMoeGeometry, QtipQwen4RoutedExperts, ensure_qtip_runtime_ready,
    qtip_infer_bits_x2_from_w2_bytes, qtip_infer_bits_x2_from_w13_bytes, qtip_w2_file_path,
    qtip_w2_q_tensor_name, qtip_w2_routed_q_bytes, qtip_w2_routed_rs_bytes, qtip_w2_rs_tensor_name,
    qtip_w13_file_path, qtip_w13_q_tensor_name, qtip_w13_routed_q_bytes, qtip_w13_routed_rs_bytes,
    qtip_w13_rs_tensor_name,
};

/// Little-endian 8-byte magic `"Q36QTIP\x01"` matching `qtip_moe_loader.h::QTIP_MOE_MAGIC`.
pub(crate) const QTIP_MOE_MAGIC: u64 = 0x5133_3651_5449_5001;
/// Binary format version (`qtip_moe_loader.h::QTIP_MOE_VERSION`).
pub(crate) const QTIP_MOE_VERSION: u32 = 1;
/// Projection kind tag for `W13` (`gate_up_proj`).
pub(crate) const QTIP_KIND_W13: u32 = 1;
/// Projection kind tag for `W2` (`down_proj`).
pub(crate) const QTIP_KIND_W2: u32 = 2;
/// Canonical `HYB-2048` 1-KB LUT mode tag.
pub(crate) const QTIP_LUT_MODE_HYB2048: u32 = 1;
/// Fixed header prefix size before the 1-KB LUT (`64` bytes).
const QTIP_PREFIX_BYTES: usize = 64;
/// Fixed header prefix + 1-KB LUT size (`1088` bytes).
const QTIP_PREFIX_AND_LUT_BYTES: usize = QTIP_PREFIX_BYTES + 1024;
/// Total header byte size for `num_layers` layer entries (`64 + 1024 + num_layers * 24`).
#[must_use]
pub(crate) const fn qtip_header_bytes(num_layers: usize) -> usize {
    QTIP_PREFIX_AND_LUT_BYTES + num_layers * 24
}
/// Total header byte size for 40-layer `Qwen4-35B-A3B` (`2048` bytes).
#[allow(dead_code)]
pub(crate) const QTIP_HEADER_BYTES: usize = qtip_header_bytes(QTIP_QWEN4_LAYERS);

const QTIP_LUT_ENTRIES: usize = 256;
const GPU_ALLOC_ALIGN: usize = 256;
const UPLOAD_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// Per-layer payload descriptor (`24` bytes, matching `qtip_moe_loader.h::QtipLayerEntry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QtipLayerEntry {
    pub(crate) byte_offset: u64,
    pub(crate) byte_size: u64,
    pub(crate) bits_x2: u32,
    pub(crate) flags: u32,
}

/// Complete binary file header (`64 + 1024 + num_layers * 24` bytes: `2048` B for
/// 40-layer `Qwen4-35B-A3B`, `2240` B for 48-layer `Qwen3.8-Flash-Next`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QtipMoeFileHeader {
    pub(crate) version: u32,
    pub(crate) kind: u32,
    pub(crate) num_layers: u32,
    pub(crate) num_routed: u32,
    pub(crate) num_shared: u32,
    pub(crate) moe_inter: u32,
    pub(crate) hidden_size: u32,
    pub(crate) had_size: u32,
    pub(crate) lut_mode: u32,
    pub(crate) flags: u32,
    pub(crate) reserved: [u64; 2],
    pub(crate) lut_hyb2048: [u32; QTIP_LUT_ENTRIES],
    pub(crate) layers: Vec<QtipLayerEntry>,
}

/// Exact payload byte size of one `Qwen4-35B-A3B` `W13` layer (`256` routed + `1` shared).
#[allow(dead_code)]
#[must_use]
pub(crate) const fn expected_w13_layer_bytes(bits_x2: u32) -> usize {
    QtipMoeGeometry::QWEN4_35B.w13_layer_bytes(bits_x2)
}

/// Exact payload byte size of one `Qwen4-35B-A3B` `W2` layer (`256` routed + `1` shared).
#[allow(dead_code)]
#[must_use]
pub(crate) const fn expected_w2_layer_bytes(bits_x2: u32) -> usize {
    QtipMoeGeometry::QWEN4_35B.w2_layer_bytes(bits_x2)
}

impl QtipMoeFileHeader {
    /// Serializes the header into its exact little-endian binary layout
    /// (`64 + 1024 + layers.len() * 24` bytes).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; qtip_header_bytes(self.layers.len())];
        out[0..8].copy_from_slice(&QTIP_MOE_MAGIC.to_le_bytes());
        let u32_fields = [
            self.version,
            self.kind,
            self.num_layers,
            self.num_routed,
            self.num_shared,
            self.moe_inter,
            self.hidden_size,
            self.had_size,
            self.lut_mode,
            self.flags,
        ];
        for (idx, val) in u32_fields.into_iter().enumerate() {
            let off = 8 + idx * 4;
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        out[48..56].copy_from_slice(&self.reserved[0].to_le_bytes());
        out[56..64].copy_from_slice(&self.reserved[1].to_le_bytes());
        for (idx, &val) in self.lut_hyb2048.iter().enumerate() {
            let off = QTIP_PREFIX_BYTES + idx * 4;
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        for (idx, entry) in self.layers.iter().enumerate() {
            let off = QTIP_PREFIX_AND_LUT_BYTES + idx * 24;
            out[off..off + 8].copy_from_slice(&entry.byte_offset.to_le_bytes());
            out[off + 8..off + 16].copy_from_slice(&entry.byte_size.to_le_bytes());
            out[off + 16..off + 20].copy_from_slice(&entry.bits_x2.to_le_bytes());
            out[off + 20..off + 24].copy_from_slice(&entry.flags.to_le_bytes());
        }
        out
    }

    /// Parses and validates a binary header against `expected_kind` and `file_len`.
    ///
    /// # Errors
    ///
    /// Returns an error if the slice length, magic, version, kind, dimensions, per-layer
    /// bitrates, or layer byte ranges are invalid or truncated.
    pub(crate) fn from_bytes(bytes: &[u8], expected_kind: u32, file_len: u64) -> Result<Self> {
        ensure!(
            bytes.len() >= QTIP_PREFIX_AND_LUT_BYTES,
            "QTIP header too short: need at least {QTIP_PREFIX_AND_LUT_BYTES} bytes, got {}",
            bytes.len()
        );
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let rd_u64 = |off: usize| -> u64 {
            u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ])
        };

        let magic = rd_u64(0);
        ensure!(
            magic == QTIP_MOE_MAGIC,
            "invalid QTIP magic: expected {QTIP_MOE_MAGIC:#018x}, got {magic:#018x}"
        );

        let num_layers = rd_u32(16);
        let expected_hdr_bytes = qtip_header_bytes(num_layers as usize);
        ensure!(
            bytes.len() == expected_hdr_bytes,
            "QTIP header for num_layers={num_layers} must be {expected_hdr_bytes} bytes, got {}",
            bytes.len()
        );

        let mut lut_hyb2048 = [0u32; QTIP_LUT_ENTRIES];
        for (idx, slot) in lut_hyb2048.iter_mut().enumerate() {
            *slot = rd_u32(QTIP_PREFIX_BYTES + idx * 4);
        }

        let mut layers = Vec::with_capacity(num_layers as usize);
        for idx in 0..num_layers as usize {
            let off = QTIP_PREFIX_AND_LUT_BYTES + idx * 24;
            layers.push(QtipLayerEntry {
                byte_offset: rd_u64(off),
                byte_size: rd_u64(off + 8),
                bits_x2: rd_u32(off + 16),
                flags: rd_u32(off + 20),
            });
        }

        let hdr = Self {
            version: rd_u32(8),
            kind: rd_u32(12),
            num_layers,
            num_routed: rd_u32(20),
            num_shared: rd_u32(24),
            moe_inter: rd_u32(28),
            hidden_size: rd_u32(32),
            had_size: rd_u32(36),
            lut_mode: rd_u32(40),
            flags: rd_u32(44),
            reserved: [rd_u64(48), rd_u64(56)],
            lut_hyb2048,
            layers,
        };
        hdr.validate(expected_kind, file_len)?;
        Ok(hdr)
    }

    fn validate(&self, expected_kind: u32, file_len: u64) -> Result<()> {
        ensure!(
            self.version == QTIP_MOE_VERSION,
            "unsupported QTIP version {} (expected {QTIP_MOE_VERSION})",
            self.version
        );
        ensure!(
            self.kind == expected_kind,
            "QTIP sidecar kind mismatch: header={}, expected={expected_kind}",
            self.kind
        );
        let geom = QtipMoeGeometry::match_dims(
            self.num_layers as usize,
            self.hidden_size as usize,
            self.moe_inter as usize,
            self.num_routed as usize,
        )
        .with_context(|| {
            format!(
                "QTIP sidecar geometry mismatch: header=(L={}, E={}, I={}, H={}, had={}), \
                 expected Qwen4-35B-A3B (L=40, E=256, I=512, H=2048) or \
                 Qwen3.8-Flash-Next (L=48, E=512, I=640, H=2560)",
                self.num_layers, self.num_routed, self.moe_inter, self.hidden_size, self.had_size,
            )
        })?;
        ensure!(
            self.had_size as usize == QTIP_QWEN4_HAD_SIZE,
            "QTIP sidecar had_size={} (expected {QTIP_QWEN4_HAD_SIZE})",
            self.had_size
        );
        ensure!(
            self.layers.len() == geom.num_layers,
            "QTIP sidecar layer entry count {} != num_layers {}",
            self.layers.len(),
            geom.num_layers
        );
        ensure!(
            self.num_shared == 1,
            "QTIP sidecar expects num_shared=1 ({} routed + 1 shared layout), got {}",
            geom.num_routed,
            self.num_shared
        );
        ensure!(
            (self.flags & 1) != 0,
            "QTIP sidecar header flags={:#x} missing LSB-first bit0",
            self.flags
        );
        ensure!(
            self.lut_mode == QTIP_LUT_MODE_HYB2048,
            "unsupported QTIP lut_mode={} (expected {QTIP_LUT_MODE_HYB2048} HYB-2048)",
            self.lut_mode
        );
        ensure!(
            self.reserved == [0, 0],
            "unexpected non-zero reserved QTIP header fields: {:?}",
            self.reserved
        );
        let hdr_bytes = geom.header_bytes() as u64;
        ensure!(
            file_len >= hdr_bytes,
            "QTIP sidecar truncated before header end ({file_len} < {hdr_bytes})"
        );
        for (layer_idx, entry) in self.layers.iter().enumerate() {
            ensure!(
                (QTIP_MIN_BITS_X2..=QTIP_MAX_BITS_X2).contains(&entry.bits_x2),
                "QTIP layer {layer_idx} unsupported bits_x2={} (expected {QTIP_MIN_BITS_X2}..={QTIP_MAX_BITS_X2})",
                entry.bits_x2
            );
            ensure!(
                (entry.flags & 1) != 0 && (entry.flags & 2) == 0,
                "QTIP layer {layer_idx} unsupported flags={:#x} (expected Had-64 bit0=1, r16 bit1=0)",
                entry.flags
            );
            let min_bytes = if expected_kind == QTIP_KIND_W13 {
                geom.w13_layer_bytes(entry.bits_x2) as u64
            } else {
                geom.w2_layer_bytes(entry.bits_x2) as u64
            };
            ensure!(
                entry.byte_size >= min_bytes,
                "QTIP layer {layer_idx} byte_size={} smaller than required {min_bytes}",
                entry.byte_size
            );
            let end = entry
                .byte_offset
                .checked_add(entry.byte_size)
                .context("QTIP layer byte range overflow")?;
            ensure!(
                entry.byte_offset >= hdr_bytes && end <= file_len,
                "QTIP layer {layer_idx} range [{}..{end}) exceeds file length {file_len}",
                entry.byte_offset
            );
        }
        Ok(())
    }
}

struct OpenQtipSidecarPair {
    dir: PathBuf,
    w13_file: File,
    w2_file: File,
    w13_hdr: Box<QtipMoeFileHeader>,
    w2_hdr: Box<QtipMoeFileHeader>,
}

static QTIP_SIDECAR_CACHE: OnceLock<Mutex<Option<Arc<OpenQtipSidecarPair>>>> = OnceLock::new();

fn sidecar_cache() -> &'static Mutex<Option<Arc<OpenQtipSidecarPair>>> {
    QTIP_SIDECAR_CACHE.get_or_init(|| Mutex::new(None))
}

fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buf, offset)
            .with_context(|| format!("pread {} bytes at offset {offset}", buf.len()))?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(buf)?;
        Ok(())
    }
}

fn open_sidecar_file(path: &Path, expected_kind: u32) -> Result<(File, Box<QtipMoeFileHeader>)> {
    let file =
        File::open(path).with_context(|| format!("opening QTIP MoE sidecar {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("stat QTIP MoE sidecar {}", path.display()))?
        .len();
    let mut prefix = [0u8; QTIP_PREFIX_BYTES];
    read_exact_at_file(&file, 0, &mut prefix)
        .with_context(|| format!("reading 64-byte QTIP prefix from {}", path.display()))?;
    let num_layers = u32::from_le_bytes([prefix[16], prefix[17], prefix[18], prefix[19]]) as usize;
    ensure!(
        num_layers == QtipMoeGeometry::QWEN4_35B.num_layers
            || num_layers == QtipMoeGeometry::QWEN38_FLASH_NEXT.num_layers,
        "unsupported QTIP num_layers={num_layers} in {} (expected 40 or 48)",
        path.display()
    );
    let hdr_len = qtip_header_bytes(num_layers);
    let mut hdr_bytes = vec![0u8; hdr_len];
    hdr_bytes[..QTIP_PREFIX_BYTES].copy_from_slice(&prefix);
    read_exact_at_file(
        &file,
        QTIP_PREFIX_BYTES as u64,
        &mut hdr_bytes[QTIP_PREFIX_BYTES..],
    )
    .with_context(|| format!("reading {hdr_len}-byte QTIP header from {}", path.display()))?;
    let hdr = QtipMoeFileHeader::from_bytes(&hdr_bytes, expected_kind, file_len)
        .with_context(|| format!("validating QTIP header of {}", path.display()))?;
    Ok((file, Box::new(hdr)))
}

fn get_or_open_sidecar_pair(dir: &Path) -> Result<Arc<OpenQtipSidecarPair>> {
    let mut guard = sidecar_cache().lock();
    if let Some(existing) = guard.as_ref()
        && existing.dir == dir
    {
        return Ok(Arc::clone(existing));
    }

    let w13_path = qtip_w13_file_path(dir);
    let w2_path = qtip_w2_file_path(dir);
    let (w13_file, w13_hdr) = open_sidecar_file(&w13_path, QTIP_KIND_W13)?;
    let (w2_file, w2_hdr) = open_sidecar_file(&w2_path, QTIP_KIND_W2)?;
    ensure!(
        w13_hdr.num_layers == w2_hdr.num_layers
            && w13_hdr.hidden_size == w2_hdr.hidden_size
            && w13_hdr.moe_inter == w2_hdr.moe_inter
            && w13_hdr.num_routed == w2_hdr.num_routed,
        "QTIP geometry mismatch between {} and {}",
        w13_path.display(),
        w2_path.display()
    );
    ensure!(
        w13_hdr.lut_hyb2048 == w2_hdr.lut_hyb2048,
        "QTIP HYB-2048 LUT mismatch between {} and {}",
        w13_path.display(),
        w2_path.display()
    );

    let pair = Arc::new(OpenQtipSidecarPair {
        dir: dir.to_path_buf(),
        w13_file,
        w2_file,
        w13_hdr,
        w2_hdr,
    });
    *guard = Some(Arc::clone(&pair));
    Ok(pair)
}

struct RollbackAllocs<'a> {
    gpu: &'a dyn GpuBackend,
    ptrs: Vec<DevicePtr>,
    total_bytes: usize,
    committed: bool,
}

impl<'a> RollbackAllocs<'a> {
    fn new(gpu: &'a dyn GpuBackend) -> Self {
        Self {
            gpu,
            ptrs: Vec::new(),
            total_bytes: 0,
            committed: false,
        }
    }

    fn alloc_and_stream_from_file(
        &mut self,
        file: &File,
        file_offset: u64,
        byte_len: usize,
        bounce: &mut Vec<u8>,
    ) -> Result<DevicePtr> {
        let alloc_len = byte_len.max(GPU_ALLOC_ALIGN);
        let dst = self.gpu.alloc(alloc_len)?;
        self.ptrs.push(dst);
        self.total_bytes += alloc_len;

        let chunk_cap = byte_len.min(UPLOAD_CHUNK_BYTES);
        if bounce.len() < chunk_cap {
            bounce.resize(chunk_cap, 0);
        }
        let mut copied = 0usize;
        while copied < byte_len {
            let chunk = (byte_len - copied).min(UPLOAD_CHUNK_BYTES);
            let slice = &mut bounce[..chunk];
            read_exact_at_file(file, file_offset + copied as u64, slice)?;
            self.gpu.copy_h2d(slice, dst.offset(copied))?;
            copied += chunk;
        }
        Ok(dst)
    }

    fn commit(mut self) -> usize {
        self.committed = true;
        self.total_bytes
    }
}

impl Drop for RollbackAllocs<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for ptr in self.ptrs.drain(..).rev() {
            let _ = self.gpu.free(ptr);
        }
    }
}

/// Loads layer `layer_idx`'s routed Hadamard-64 QTIP `W13` and `W2` slabs + per-row FP16
/// scales from `dir`, validates geometry against `config`, initializes the shared QTIP
/// runtime (kernels + 1-KB `HYB-2048` LUT + `M <= 8192` scratch slab), and returns the
/// resident GPU handle.
///
/// # Errors
///
/// Returns an error if either `.bin` file is missing/corrupt/truncated, geometry mismatches
/// `config` (or `tp_world_size > 1`), or GPU upload/kernel resolution fails.
pub(crate) fn load_qwen4_qtip_layer(
    dir: &Path,
    layer_idx: usize,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
) -> Result<Arc<QtipQwen4RoutedExperts>> {
    ensure!(
        config.tp_world_size <= 1,
        "QTIP TP=1 sidecar requires tp_world_size == 1, got {}",
        config.tp_world_size
    );
    let geom = QtipMoeGeometry::match_dims(
        config.num_hidden_layers,
        config.hidden_size,
        config.moe_intermediate_size,
        config.num_experts,
    )
    .with_context(|| {
        format!(
            "QTIP sidecar requires Qwen4-35B-A3B (L=40, H=2048, I=512, E=256) or \
             Qwen3.8-Flash-Next (L=48, H=2560, I=640, E=512), \
             got (L={}, H={}, I={}, E={})",
            config.num_hidden_layers,
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts
        )
    })?;
    ensure!(
        config.num_experts_per_tok == geom.top_k,
        "QTIP sidecar requires top_k={} for {:?}, got {}",
        geom.top_k,
        geom,
        config.num_experts_per_tok
    );
    ensure!(
        layer_idx < geom.num_layers,
        "QTIP layer_idx={layer_idx} out of range (expected < {})",
        geom.num_layers
    );

    let pair = get_or_open_sidecar_pair(dir)?;
    ensure!(
        pair.w13_hdr.num_layers as usize == geom.num_layers
            && pair.w13_hdr.hidden_size as usize == geom.hidden
            && pair.w13_hdr.moe_inter as usize == geom.inter
            && pair.w13_hdr.num_routed as usize == geom.num_routed,
        "QTIP sidecar header geometry (L={}, H={}, I={}, E={}) does not match model {:?}",
        pair.w13_hdr.num_layers,
        pair.w13_hdr.hidden_size,
        pair.w13_hdr.moe_inter,
        pair.w13_hdr.num_routed,
        geom
    );
    ensure_qtip_runtime_ready(
        gpu,
        geom.hidden,
        geom.inter,
        geom.num_routed,
        geom.top_k,
        &pair.w13_hdr.lut_hyb2048,
    )?;

    let w13_ent = pair.w13_hdr.layers[layer_idx];
    let w2_ent = pair.w2_hdr.layers[layer_idx];

    let w13_q_bytes =
        qtip_w13_routed_q_bytes(geom.num_routed, geom.hidden, geom.inter, w13_ent.bits_x2)?;
    let w13_rs_bytes = qtip_w13_routed_rs_bytes(geom.num_routed, geom.inter)?;
    let w2_q_bytes =
        qtip_w2_routed_q_bytes(geom.num_routed, geom.hidden, geom.inter, w2_ent.bits_x2)?;
    let w2_rs_bytes = qtip_w2_routed_rs_bytes(geom.num_routed, geom.hidden)?;

    let mut allocs = RollbackAllocs::new(gpu);
    let mut bounce = Vec::new();

    let w13_q = allocs.alloc_and_stream_from_file(
        &pair.w13_file,
        w13_ent.byte_offset,
        w13_q_bytes,
        &mut bounce,
    )?;
    let w13_rs = allocs.alloc_and_stream_from_file(
        &pair.w13_file,
        w13_ent.byte_offset + w13_q_bytes as u64,
        w13_rs_bytes,
        &mut bounce,
    )?;
    let w2_q = allocs.alloc_and_stream_from_file(
        &pair.w2_file,
        w2_ent.byte_offset,
        w2_q_bytes,
        &mut bounce,
    )?;
    let w2_rs = allocs.alloc_and_stream_from_file(
        &pair.w2_file,
        w2_ent.byte_offset + w2_q_bytes as u64,
        w2_rs_bytes,
        &mut bounce,
    )?;

    let total_device_bytes = allocs.commit();
    tracing::info!(
        "Layer {layer_idx:02}: loaded QTIP Had-64 routed MoE ({:.2} MiB, E={}, H={}, I={}, w13={:.1}b, w2={:.1}b)",
        total_device_bytes as f64 / (1024.0 * 1024.0),
        geom.num_routed,
        geom.hidden,
        geom.inter,
        f64::from(w13_ent.bits_x2) * 0.5,
        f64::from(w2_ent.bits_x2) * 0.5,
    );

    Ok(Arc::new(QtipQwen4RoutedExperts {
        layer_idx,
        num_experts: geom.num_routed,
        hidden_size: geom.hidden,
        inter_size: geom.inter,
        w13_bits_x2: w13_ent.bits_x2,
        w2_bits_x2: w2_ent.bits_x2,
        w13_q,
        w13_rs,
        w2_q,
        w2_rs,
        total_device_bytes,
        standalone_prefill: false,
    }))
}

/// Returns `true` when `store` carries native safetensors QTIP routed MoE tensors
/// (`qtip.hyb2048_lut` + `{layer_prefix}.mlp.experts.qtip_{w13,w2}_{q,rs}`).
#[must_use]
pub(crate) fn has_native_qtip_layer(store: &WeightStore, layer_prefix: &str) -> bool {
    store.contains(QTIP_LUT_TENSOR_NAME)
        && store.contains(&qtip_w13_q_tensor_name(layer_prefix))
        && store.contains(&qtip_w13_rs_tensor_name(layer_prefix))
        && store.contains(&qtip_w2_q_tensor_name(layer_prefix))
        && store.contains(&qtip_w2_rs_tensor_name(layer_prefix))
}

/// Loads one layer of native safetensors Hadamard-64 QTIP routed MoE experts directly
/// from `WeightStore` resident GPU tensors (zero extra allocation, zero copy).
///
/// # Errors
///
/// Returns an error if the model geometry is unsupported, the 1-KB `HYB-2048` LUT or
/// any per-layer QTIP tensor is missing or has an invalid byte length, or the QTIP CUDA
/// runtime fails to initialize.
pub(crate) fn load_qwen4_qtip_layer_from_store(
    store: &WeightStore,
    layer_prefix: &str,
    layer_idx: usize,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
    standalone_prefill: bool,
) -> Result<Arc<QtipQwen4RoutedExperts>> {
    let geom = QtipMoeGeometry::match_dims(
        config.num_hidden_layers,
        config.hidden_size,
        config.moe_intermediate_size,
        config.num_experts,
    )
    .with_context(|| {
        format!(
            "Native QTIP requires Qwen4-35B-A3B (L=40, H=2048, I=512, E=256) or \
             Qwen3.8-Flash-Next (L=48, H=2560, I=640, E=512), \
             got (L={}, H={}, I={}, E={})",
            config.num_hidden_layers,
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts
        )
    })?;
    ensure!(
        config.num_experts_per_tok == geom.top_k,
        "Native QTIP requires top_k={} for {:?}, got {}",
        geom.top_k,
        geom,
        config.num_experts_per_tok
    );
    ensure!(
        layer_idx < geom.num_layers,
        "Native QTIP layer_idx={layer_idx} out of range (expected < {})",
        geom.num_layers
    );

    let lut_t = store.get(QTIP_LUT_TENSOR_NAME)?;
    let lut_byte_len = lut_t.num_elements() * lut_t.dtype.byte_size();
    ensure!(
        lut_byte_len == 1024,
        "{QTIP_LUT_TENSOR_NAME} must be 1024 bytes (256 x u32), got {lut_byte_len}"
    );
    let mut lut_raw = [0u8; 1024];
    gpu.copy_d2h(lut_t.ptr, &mut lut_raw)?;
    let mut lut_hyb2048 = [0u32; QTIP_LUT_ENTRIES];
    for (i, chunk) in lut_raw.chunks_exact(4).enumerate() {
        lut_hyb2048[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    ensure_qtip_runtime_ready(
        gpu,
        geom.hidden,
        geom.inter,
        geom.num_routed,
        geom.top_k,
        &lut_hyb2048,
    )?;

    let w13_q_key = qtip_w13_q_tensor_name(layer_prefix);
    let w13_rs_key = qtip_w13_rs_tensor_name(layer_prefix);
    let w2_q_key = qtip_w2_q_tensor_name(layer_prefix);
    let w2_rs_key = qtip_w2_rs_tensor_name(layer_prefix);

    let w13_q_t = store.get(&w13_q_key)?;
    let w13_rs_t = store.get(&w13_rs_key)?;
    let w2_q_t = store.get(&w2_q_key)?;
    let w2_rs_t = store.get(&w2_rs_key)?;

    let w13_q_bytes = w13_q_t.num_elements() * w13_q_t.dtype.byte_size();
    let w13_rs_bytes = w13_rs_t.num_elements() * w13_rs_t.dtype.byte_size();
    let w2_q_bytes = w2_q_t.num_elements() * w2_q_t.dtype.byte_size();
    let w2_rs_bytes = w2_rs_t.num_elements() * w2_rs_t.dtype.byte_size();

    let w13_bits_x2 =
        qtip_infer_bits_x2_from_w13_bytes(geom.num_routed, geom.hidden, geom.inter, w13_q_bytes)
            .with_context(|| format!("invalid {w13_q_key} byte length"))?;
    let w2_bits_x2 =
        qtip_infer_bits_x2_from_w2_bytes(geom.num_routed, geom.hidden, geom.inter, w2_q_bytes)
            .with_context(|| format!("invalid {w2_q_key} byte length"))?;

    let expected_w13_rs = qtip_w13_routed_rs_bytes(geom.num_routed, geom.inter)?;
    let expected_w2_rs = qtip_w2_routed_rs_bytes(geom.num_routed, geom.hidden)?;
    ensure!(
        w13_rs_bytes == expected_w13_rs,
        "{w13_rs_key} byte length mismatch: got {w13_rs_bytes}, expected {expected_w13_rs}"
    );
    ensure!(
        w2_rs_bytes == expected_w2_rs,
        "{w2_rs_key} byte length mismatch: got {w2_rs_bytes}, expected {expected_w2_rs}"
    );

    let total_device_bytes = w13_q_bytes + w13_rs_bytes + w2_q_bytes + w2_rs_bytes;
    tracing::info!(
        "Layer {layer_idx:02}: attached native safetensors QTIP Had-64 routed MoE \
         ({:.2} MiB, E={}, H={}, I={}, w13={:.1}b, w2={:.1}b, standalone_prefill={standalone_prefill})",
        total_device_bytes as f64 / (1024.0 * 1024.0),
        geom.num_routed,
        geom.hidden,
        geom.inter,
        f64::from(w13_bits_x2) * 0.5,
        f64::from(w2_bits_x2) * 0.5,
    );

    Ok(Arc::new(QtipQwen4RoutedExperts {
        layer_idx,
        num_experts: geom.num_routed,
        hidden_size: geom.hidden,
        inter_size: geom.inter,
        w13_bits_x2,
        w2_bits_x2,
        w13_q: w13_q_t.ptr,
        w13_rs: w13_rs_t.ptr,
        w2_q: w2_q_t.ptr,
        w2_rs: w2_rs_t.ptr,
        total_device_bytes,
        standalone_prefill,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_header_for_geom(
        geom: QtipMoeGeometry,
        kind: u32,
        bits_schedule: &[u32],
    ) -> (QtipMoeFileHeader, u64) {
        assert_eq!(bits_schedule.len(), geom.num_layers);
        let mut lut = [0u32; QTIP_LUT_ENTRIES];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = 0x3C00_0000u32 | (i as u32);
        }
        let mut layers = Vec::with_capacity(geom.num_layers);
        let mut cur = geom.header_bytes() as u64;
        for &bx2 in bits_schedule {
            let sz = if kind == QTIP_KIND_W13 {
                geom.w13_layer_bytes(bx2) as u64
            } else {
                geom.w2_layer_bytes(bx2) as u64
            };
            layers.push(QtipLayerEntry {
                byte_offset: cur,
                byte_size: sz,
                bits_x2: bx2,
                flags: 1,
            });
            cur += sz;
        }
        let hdr = QtipMoeFileHeader {
            version: QTIP_MOE_VERSION,
            kind,
            num_layers: geom.num_layers as u32,
            num_routed: geom.num_routed as u32,
            num_shared: 1,
            moe_inter: geom.inter as u32,
            hidden_size: geom.hidden as u32,
            had_size: QTIP_QWEN4_HAD_SIZE as u32,
            lut_mode: QTIP_LUT_MODE_HYB2048,
            flags: 1,
            reserved: [0, 0],
            lut_hyb2048: lut,
            layers,
        };
        (hdr, cur)
    }

    fn synthetic_header(
        kind: u32,
        bits_schedule: &[u32; QTIP_QWEN4_LAYERS],
    ) -> (QtipMoeFileHeader, u64) {
        synthetic_header_for_geom(QtipMoeGeometry::QWEN4_35B, kind, bits_schedule)
    }

    #[test]
    fn header_round_trip_and_exact_checkpoint_file_sizes() {
        // Canonical optA W13 schedule: 32 layers at 3.0b (bits_x2=6) + 8 layers at 3.5b (bits_x2=7).
        let mut w13_sched = [6u32; QTIP_QWEN4_LAYERS];
        for idx in [8usize, 11, 13, 16, 17, 21, 25, 30] {
            w13_sched[idx] = 7;
        }
        let (w13_hdr, w13_total) = synthetic_header(QTIP_KIND_W13, &w13_sched);
        assert_eq!(expected_w13_layer_bytes(6), 202_639_360);
        assert_eq!(expected_w13_layer_bytes(7), 236_324_864);
        assert_eq!(w13_total, 8_375_060_480);

        let w13_bytes = w13_hdr.to_bytes();
        assert_eq!(w13_bytes.len(), QTIP_HEADER_BYTES);
        let parsed_w13 =
            QtipMoeFileHeader::from_bytes(&w13_bytes, QTIP_KIND_W13, w13_total).unwrap();
        assert_eq!(parsed_w13, w13_hdr);

        // Canonical W2 schedule: all 40 layers at 3.5b (bits_x2=7).
        let w2_sched = [7u32; QTIP_QWEN4_LAYERS];
        let (w2_hdr, w2_total) = synthetic_header(QTIP_KIND_W2, &w2_sched);
        assert_eq!(expected_w2_layer_bytes(7), 118_951_936);
        assert_eq!(w2_total, 4_758_079_488);

        let w2_bytes = w2_hdr.to_bytes();
        let parsed_w2 = QtipMoeFileHeader::from_bytes(&w2_bytes, QTIP_KIND_W2, w2_total).unwrap();
        assert_eq!(parsed_w2, w2_hdr);
    }

    #[test]
    fn header_rejects_corrupt_magic_kind_version_bits_and_truncation() {
        let sched = [7u32; QTIP_QWEN4_LAYERS];
        let (hdr, total) = synthetic_header(QTIP_KIND_W2, &sched);
        let raw = hdr.to_bytes();

        // Wrong kind.
        assert!(QtipMoeFileHeader::from_bytes(&raw, QTIP_KIND_W13, total).is_err());

        // Truncated file length.
        assert!(QtipMoeFileHeader::from_bytes(&raw, QTIP_KIND_W2, total - 1).is_err());

        // Short header slice.
        assert!(QtipMoeFileHeader::from_bytes(&raw[..1024], QTIP_KIND_W2, total).is_err());

        // Bad magic.
        let mut bad_magic = raw.clone();
        bad_magic[0] ^= 0xFF;
        assert!(QtipMoeFileHeader::from_bytes(&bad_magic, QTIP_KIND_W2, total).is_err());

        // Bad version.
        let mut bad_ver = raw.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(QtipMoeFileHeader::from_bytes(&bad_ver, QTIP_KIND_W2, total).is_err());

        // Unsupported bits_x2 = 8 on layer 0.
        let mut bad_bits = raw.clone();
        let l0_bits_off = 64 + 1024 + 16;
        bad_bits[l0_bits_off..l0_bits_off + 4].copy_from_slice(&8u32.to_le_bytes());
        assert!(QtipMoeFileHeader::from_bytes(&bad_bits, QTIP_KIND_W2, total).is_err());

        // Non-zero reserved field.
        let mut bad_res = raw;
        bad_res[48..56].copy_from_slice(&1u64.to_le_bytes());
        assert!(QtipMoeFileHeader::from_bytes(&bad_res, QTIP_KIND_W2, total).is_err());
    }

    #[test]
    fn flash_next_48l_header_round_trip_and_validation() {
        let gfn = QtipMoeGeometry::QWEN38_FLASH_NEXT;
        let w13_sched = vec![6u32; gfn.num_layers];
        let (w13_hdr, w13_total) = synthetic_header_for_geom(gfn, QTIP_KIND_W13, &w13_sched);
        let w13_bytes = w13_hdr.to_bytes();
        assert_eq!(w13_bytes.len(), 2240);
        let parsed_w13 =
            QtipMoeFileHeader::from_bytes(&w13_bytes, QTIP_KIND_W13, w13_total).unwrap();
        assert_eq!(parsed_w13, w13_hdr);
        assert_eq!(parsed_w13.layers.len(), 48);

        let w2_sched = vec![7u32; gfn.num_layers];
        let (w2_hdr, w2_total) = synthetic_header_for_geom(gfn, QTIP_KIND_W2, &w2_sched);
        let w2_bytes = w2_hdr.to_bytes();
        assert_eq!(w2_bytes.len(), 2240);
        let parsed_w2 = QtipMoeFileHeader::from_bytes(&w2_bytes, QTIP_KIND_W2, w2_total).unwrap();
        assert_eq!(parsed_w2, w2_hdr);

        // Reject truncated file or mismatched header slice length (e.g. 2048B for 48L).
        assert!(QtipMoeFileHeader::from_bytes(&w2_bytes, QTIP_KIND_W2, w2_total - 1).is_err());
        assert!(
            QtipMoeFileHeader::from_bytes(&w2_bytes[..QTIP_HEADER_BYTES], QTIP_KIND_W2, w2_total)
                .is_err()
        );
    }
}
