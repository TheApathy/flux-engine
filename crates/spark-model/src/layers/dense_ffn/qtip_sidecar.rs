// SPDX-License-Identifier: AGPL-3.0-only

//! Decode-only Hadamard-64 QTIP (`HYB-2048 LUT4`) dense FFN sidecar for
//! `Qwen3.8-27B` (`H=5120`, `I=17408`, `bits_x2 in {4, 5, 6, 7}`).
//!
//! Opt-in via `ATLAS_DENSE_FFN_QTIP_DIR=<dir>` (containing `q38_27b_qtip_ffn.bin`)
//! with `ATLAS_DENSE_FFN_QTIP_DECODE_ONLY=1` (default `1` when sidecar dir is set):
//! keeps resident NVFP4/cuBLASLt FFN weights intact for prefill and routes decode
//! + DFlash2 verify (`M <= 64`) through the lower-bandwidth QTIP sidecar.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, bail, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

/// Environment variable pointing to the directory containing `q38_27b_qtip_ffn.bin`.
pub const DENSE_FFN_QTIP_DIR_ENV: &str = "ATLAS_DENSE_FFN_QTIP_DIR";
/// Environment variable keeping NVFP4 FFN for prefill while using QTIP for decode/verify.
pub const DENSE_FFN_QTIP_DECODE_ONLY_ENV: &str = "ATLAS_DENSE_FFN_QTIP_DECODE_ONLY";

/// Canonical sidecar filename inside `ATLAS_DENSE_FFN_QTIP_DIR`.
pub const QTIP_DENSE_FFN_FILENAME: &str = "q38_27b_qtip_ffn.bin";

/// Binary magic `"Q38QFFN\x01"` (little-endian `u64`).
pub const QTIP_DENSE_FFN_MAGIC: u64 = 0x014E_4646_5138_3351;
/// Header version.
pub const QTIP_DENSE_FFN_VERSION: u32 = 1;
/// Hadamard rotation block size.
pub const QTIP_DENSE_HAD_SIZE: u32 = 64;
/// Maximum batch rows handled by the dense QTIP decode/verify scratch slab.
pub const QTIP_DENSE_MAX_M: u32 = 64;
/// Minimum/maximum supported `bits_x2` (`2.0..=3.5` bpw).
pub const QTIP_DENSE_MIN_BITS_X2: u32 = 4;
pub const QTIP_DENSE_MAX_BITS_X2: u32 = 7;

const QTIP_DENSE_MODULE: &str = "qwen38_27b_dense_qtip_ffn";
const HEADER_PREFIX_BYTES: usize = 64;
const LUT_BYTES: usize = 256 * 4;
const LAYER_ENTRY_BYTES: usize = 40;

/// Per-layer byte directory entry inside [`QtipDenseFfnHeader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QtipDenseLayerEntry {
    /// Byte offset of packed `W13_q` + `W13_rs` in `q38_27b_qtip_ffn.bin`.
    pub w13_offset: u64,
    /// Byte size of packed `W13_q` + `W13_rs`.
    pub w13_bytes: u64,
    /// Byte offset of packed `W2_q` + `W2_rs`.
    pub w2_offset: u64,
    /// Byte size of packed `W2_q` + `W2_rs`.
    pub w2_bytes: u64,
    /// Quantization rate (`bits_x2` in `4..=7`).
    pub bits_x2: u32,
    /// Reserved bitflags.
    pub flags: u32,
}

/// Parsed binary header of `q38_27b_qtip_ffn.bin`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QtipDenseFfnHeader {
    pub version: u32,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub had_size: u32,
    pub lut_hyb2048: [u32; 256],
    pub layers: Vec<QtipDenseLayerEntry>,
}

/// Expected `(w13_q_bytes, w13_rs_bytes)` for a dense FFN layer with `(hidden, inter, bits_x2)`.
#[must_use]
pub fn expected_dense_w13_bytes(hidden: u32, inter: u32, bits_x2: u32) -> (usize, usize) {
    let q_bytes = 2 * (inter as usize / 16) * (hidden as usize / 16) * (bits_x2 as usize) * 16;
    let rs_bytes = 2 * (inter as usize) * 2;
    (q_bytes, rs_bytes)
}

/// Expected `(w2_q_bytes, w2_rs_bytes)` for a dense FFN layer with `(hidden, inter, bits_x2)`.
#[must_use]
pub fn expected_dense_w2_bytes(hidden: u32, inter: u32, bits_x2: u32) -> (usize, usize) {
    let q_bytes = (hidden as usize / 16) * (inter as usize / 16) * (bits_x2 as usize) * 16;
    let rs_bytes = (hidden as usize) * 2;
    (q_bytes, rs_bytes)
}

impl QtipDenseFfnHeader {
    /// Serialize this header into its canonical little-endian binary representation.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let total = HEADER_PREFIX_BYTES + LUT_BYTES + self.layers.len() * LAYER_ENTRY_BYTES;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&QTIP_DENSE_FFN_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.num_layers.to_le_bytes());
        out.extend_from_slice(&self.hidden_size.to_le_bytes());
        out.extend_from_slice(&self.intermediate_size.to_le_bytes());
        out.extend_from_slice(&self.had_size.to_le_bytes());
        out.resize(HEADER_PREFIX_BYTES, 0);
        for &w in &self.lut_hyb2048 {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for entry in &self.layers {
            out.extend_from_slice(&entry.w13_offset.to_le_bytes());
            out.extend_from_slice(&entry.w13_bytes.to_le_bytes());
            out.extend_from_slice(&entry.w2_offset.to_le_bytes());
            out.extend_from_slice(&entry.w2_bytes.to_le_bytes());
            out.extend_from_slice(&entry.bits_x2.to_le_bytes());
            out.extend_from_slice(&entry.flags.to_le_bytes());
        }
        out
    }

    /// Read and validate a header from a byte reader.
    pub fn read_from(reader: &mut impl Read) -> Result<Self> {
        let mut prefix = [0u8; HEADER_PREFIX_BYTES];
        reader
            .read_exact(&mut prefix)
            .context("read QTIP dense FFN header prefix")?;
        let magic = u64::from_le_bytes(prefix[0..8].try_into().unwrap());
        ensure!(
            magic == QTIP_DENSE_FFN_MAGIC,
            "invalid QTIP dense FFN magic {magic:#018x} (expected {QTIP_DENSE_FFN_MAGIC:#018x})"
        );
        let version = u32::from_le_bytes(prefix[8..12].try_into().unwrap());
        ensure!(
            version == QTIP_DENSE_FFN_VERSION,
            "unsupported QTIP dense FFN version {version}"
        );
        let num_layers = u32::from_le_bytes(prefix[12..16].try_into().unwrap());
        let hidden_size = u32::from_le_bytes(prefix[16..20].try_into().unwrap());
        let intermediate_size = u32::from_le_bytes(prefix[20..24].try_into().unwrap());
        let had_size = u32::from_le_bytes(prefix[24..28].try_into().unwrap());
        ensure!(
            num_layers > 0 && num_layers <= 256,
            "invalid QTIP dense FFN num_layers {num_layers}"
        );
        ensure!(
            had_size == QTIP_DENSE_HAD_SIZE,
            "unsupported QTIP dense FFN had_size {had_size} (expected {QTIP_DENSE_HAD_SIZE})"
        );
        ensure!(
            hidden_size > 0
                && intermediate_size > 0
                && hidden_size.is_multiple_of(QTIP_DENSE_HAD_SIZE)
                && intermediate_size.is_multiple_of(QTIP_DENSE_HAD_SIZE),
            "QTIP dense FFN requires hidden ({hidden_size}) and inter ({intermediate_size}) multiples of 64"
        );

        let mut lut_raw = [0u8; LUT_BYTES];
        reader
            .read_exact(&mut lut_raw)
            .context("read QTIP dense FFN HYB-2048 LUT")?;
        let mut lut_hyb2048 = [0u32; 256];
        for (i, slot) in lut_hyb2048.iter_mut().enumerate() {
            *slot = u32::from_le_bytes(lut_raw[i * 4..(i + 1) * 4].try_into().unwrap());
        }

        let mut layers = Vec::with_capacity(num_layers as usize);
        let mut entry_buf = [0u8; LAYER_ENTRY_BYTES];
        for layer_idx in 0..num_layers {
            reader
                .read_exact(&mut entry_buf)
                .with_context(|| format!("read QTIP dense FFN entry for layer {layer_idx}"))?;
            let entry = QtipDenseLayerEntry {
                w13_offset: u64::from_le_bytes(entry_buf[0..8].try_into().unwrap()),
                w13_bytes: u64::from_le_bytes(entry_buf[8..16].try_into().unwrap()),
                w2_offset: u64::from_le_bytes(entry_buf[16..24].try_into().unwrap()),
                w2_bytes: u64::from_le_bytes(entry_buf[24..32].try_into().unwrap()),
                bits_x2: u32::from_le_bytes(entry_buf[32..36].try_into().unwrap()),
                flags: u32::from_le_bytes(entry_buf[36..40].try_into().unwrap()),
            };
            if entry.w13_bytes > 0 || entry.w2_bytes > 0 {
                ensure!(
                    (QTIP_DENSE_MIN_BITS_X2..=QTIP_DENSE_MAX_BITS_X2).contains(&entry.bits_x2),
                    "layer {layer_idx}: unsupported bits_x2={} (expected 4..=7)",
                    entry.bits_x2
                );
                let (w13_q, w13_rs) =
                    expected_dense_w13_bytes(hidden_size, intermediate_size, entry.bits_x2);
                let (w2_q, w2_rs) =
                    expected_dense_w2_bytes(hidden_size, intermediate_size, entry.bits_x2);
                ensure!(
                    entry.w13_bytes == (w13_q + w13_rs) as u64,
                    "layer {layer_idx}: w13_bytes {} != expected {}",
                    entry.w13_bytes,
                    w13_q + w13_rs
                );
                ensure!(
                    entry.w2_bytes == (w2_q + w2_rs) as u64,
                    "layer {layer_idx}: w2_bytes {} != expected {}",
                    entry.w2_bytes,
                    w2_q + w2_rs
                );
            }
            layers.push(entry);
        }

        Ok(Self {
            version,
            num_layers,
            hidden_size,
            intermediate_size,
            had_size,
            lut_hyb2048,
            layers,
        })
    }
}

/// Resolve `ATLAS_DENSE_FFN_QTIP_DIR` if set and non-empty.
#[must_use]
pub fn dense_ffn_qtip_dir_from_env() -> Option<PathBuf> {
    std::env::var(DENSE_FFN_QTIP_DIR_ENV)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Resolve `ATLAS_DENSE_FFN_QTIP_DECODE_ONLY` (defaults to `true` so prefill stays full NVFP4).
#[must_use]
pub fn dense_ffn_qtip_decode_only() -> bool {
    static GATE: OnceLock<bool> = OnceLock::new();
    *GATE.get_or_init(|| match std::env::var(DENSE_FFN_QTIP_DECODE_ONLY_ENV) {
        Ok(raw) => !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Err(_) => true,
    })
}

/// Shared device scratch slab reused across all 64 dense QTIP FFN layers (~5 MiB total).
#[derive(Clone, Copy, Debug)]
pub struct DenseFfnQtipScratch {
    pub x_had_h2: DevicePtr,
    pub x_sc: DevicePtr,
    pub inter_bf16: DevicePtr,
    pub inter_had_h2: DevicePtr,
    pub inter_sc: DevicePtr,
    pub d_lut256: DevicePtr,
    pub max_m: u32,
}

/// Resolved CUDA kernel handles for `qwen38_27b_dense_qtip_ffn.cu`.
#[derive(Clone, Copy, Debug)]
pub struct DenseFfnQtipKernels {
    pub prerot: KernelHandle,
    pub stage1: [KernelHandle; 4], // bits_x2 = 4, 5, 6, 7
    pub stage2: [KernelHandle; 4], // bits_x2 = 4, 5, 6, 7
}

impl DenseFfnQtipKernels {
    #[must_use]
    pub fn load_optional(gpu: &dyn GpuBackend) -> Option<Self> {
        let prerot = crate::layers::try_kernel(
            gpu,
            QTIP_DENSE_MODULE,
            "qwen38_dense_qtip_had64_prerot_bf16",
        );
        if prerot.0 == 0 {
            return None;
        }
        let stage1 = [
            crate::layers::try_kernel(gpu, QTIP_DENSE_MODULE, "qwen38_dense_qtip_stage1_b4"),
            crate::layers::try_kernel(gpu, QTIP_DENSE_MODULE, "qwen38_dense_qtip_stage1_b5"),
            crate::layers::try_kernel(gpu, QTIP_DENSE_MODULE, "qwen38_dense_qtip_stage1_b6"),
            crate::layers::try_kernel(gpu, QTIP_DENSE_MODULE, "qwen38_dense_qtip_stage1_b7"),
        ];
        let stage2 = [
            crate::layers::try_kernel(gpu, QTIP_DENSE_MODULE, "qwen38_dense_qtip_stage2_b4"),
            crate::layers::try_kernel(gpu, QTIP_DENSE_MODULE, "qwen38_dense_qtip_stage2_b5"),
            crate::layers::try_kernel(gpu, QTIP_DENSE_MODULE, "qwen38_dense_qtip_stage2_b6"),
            crate::layers::try_kernel(gpu, QTIP_DENSE_MODULE, "qwen38_dense_qtip_stage2_b7"),
        ];
        if stage1.iter().any(|k| k.0 == 0) || stage2.iter().any(|k| k.0 == 0) {
            return None;
        }
        Some(Self {
            prerot,
            stage1,
            stage2,
        })
    }
}

/// Per-layer resident QTIP dense FFN sidecar handle attached to [`super::DenseFfnLayer`].
#[derive(Clone, Debug)]
pub struct DenseFfnQtipSidecar {
    pub w13_q: DevicePtr,
    pub w13_rs: DevicePtr,
    pub w2_q: DevicePtr,
    pub w2_rs: DevicePtr,
    pub bits_x2: u32,
    pub hidden: u32,
    pub inter: u32,
    pub scratch: Arc<DenseFfnQtipScratch>,
    pub kernels: DenseFfnQtipKernels,
}

impl DenseFfnQtipSidecar {
    /// Execute Hadamard-64 QTIP SwiGLU FFN for `m` rows (`1..=QTIP_DENSE_MAX_M`) into `output`.
    pub fn forward(
        &self,
        gpu: &dyn GpuBackend,
        input: DevicePtr,
        output: DevicePtr,
        m: u32,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            m >= 1 && m <= self.scratch.max_m,
            "DenseFfnQtipSidecar::forward: m={m} out of range 1..={}",
            self.scratch.max_m
        );
        let rate_idx = (self.bits_x2 - QTIP_DENSE_MIN_BITS_X2) as usize;
        let h_i32 = self.hidden as i32;
        let i_i32 = self.inter as i32;
        let m_i32 = m as i32;

        // 1. Pre-rotate input [M, H] via Hadamard-64.
        let mut p_in = input.0;
        let mut p_xh = self.scratch.x_had_h2.0;
        let mut p_xs = self.scratch.x_sc.0;
        let mut p_m = m_i32;
        let mut p_h = h_i32;
        gpu.launch(
            self.kernels.prerot,
            [m, 1, 1],
            [256, 1, 1],
            0,
            stream,
            &mut [
                (&mut p_in as *mut u64).cast(),
                (&mut p_xh as *mut u64).cast(),
                (&mut p_xs as *mut u64).cast(),
                (&mut p_m as *mut i32).cast(),
                (&mut p_h as *mut i32).cast(),
            ],
        )?;

        // 2. Stage 1: fused Gate + Up + SiLU -> inter_bf16 [M, I].
        let mut p_w13q = self.w13_q.0;
        let mut p_w13rs = self.w13_rs.0;
        let mut p_lut = self.scratch.d_lut256.0;
        let mut p_inter = self.scratch.inter_bf16.0;
        let mut p_i = i_i32;
        gpu.launch(
            self.kernels.stage1[rate_idx],
            [self.inter / 16, m, 1],
            [256, 1, 1],
            0,
            stream,
            &mut [
                (&mut p_xh as *mut u64).cast(),
                (&mut p_xs as *mut u64).cast(),
                (&mut p_w13q as *mut u64).cast(),
                (&mut p_w13rs as *mut u64).cast(),
                (&mut p_lut as *mut u64).cast(),
                (&mut p_inter as *mut u64).cast(),
                (&mut p_m as *mut i32).cast(),
                (&mut p_h as *mut i32).cast(),
                (&mut p_i as *mut i32).cast(),
            ],
        )?;

        // 3. Pre-rotate intermediate [M, I] via Hadamard-64.
        let mut p_ih = self.scratch.inter_had_h2.0;
        let mut p_is = self.scratch.inter_sc.0;
        gpu.launch(
            self.kernels.prerot,
            [m, 1, 1],
            [256, 1, 1],
            0,
            stream,
            &mut [
                (&mut p_inter as *mut u64).cast(),
                (&mut p_ih as *mut u64).cast(),
                (&mut p_is as *mut u64).cast(),
                (&mut p_m as *mut i32).cast(),
                (&mut p_i as *mut i32).cast(),
            ],
        )?;

        // 4. Stage 2: Down projection [M, I] -> output [M, H].
        let mut p_w2q = self.w2_q.0;
        let mut p_w2rs = self.w2_rs.0;
        let mut p_out = output.0;
        gpu.launch(
            self.kernels.stage2[rate_idx],
            [self.hidden / 16, m, 1],
            [256, 1, 1],
            0,
            stream,
            &mut [
                (&mut p_ih as *mut u64).cast(),
                (&mut p_is as *mut u64).cast(),
                (&mut p_w2q as *mut u64).cast(),
                (&mut p_w2rs as *mut u64).cast(),
                (&mut p_lut as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
                (&mut p_m as *mut i32).cast(),
                (&mut p_h as *mut i32).cast(),
                (&mut p_i as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }
}

/// Loader session streaming `q38_27b_qtip_ffn.bin` layers onto GPU during model construction.
pub struct DenseFfnQtipSession {
    file: File,
    header: QtipDenseFfnHeader,
    scratch: Arc<DenseFfnQtipScratch>,
    kernels: DenseFfnQtipKernels,
    installed_layers: usize,
}

impl DenseFfnQtipSession {
    /// Open and validate the QTIP dense FFN sidecar if `ATLAS_DENSE_FFN_QTIP_DIR` is set.
    pub fn prepare(config: &ModelConfig, gpu: &dyn GpuBackend) -> Result<Option<Self>> {
        let Some(dir) = dense_ffn_qtip_dir_from_env() else {
            return Ok(None);
        };
        if config.tp_world_size > 1 {
            bail!("ATLAS_DENSE_FFN_QTIP_DIR is currently supported for TP=1 only");
        }
        let path = dir.join(QTIP_DENSE_FFN_FILENAME);
        ensure!(
            path.is_file(),
            "ATLAS_DENSE_FFN_QTIP_DIR={} missing {}",
            dir.display(),
            QTIP_DENSE_FFN_FILENAME
        );
        let Some(kernels) = DenseFfnQtipKernels::load_optional(gpu) else {
            bail!(
                "ATLAS_DENSE_FFN_QTIP_DIR set, but CUDA module '{QTIP_DENSE_MODULE}' is not compiled into this binary"
            );
        };
        let mut file = File::open(&path)
            .with_context(|| format!("open QTIP dense FFN sidecar {}", path.display()))?;
        let header = QtipDenseFfnHeader::read_from(&mut file)?;
        ensure!(
            header.num_layers as usize == config.num_hidden_layers
                && header.hidden_size as usize == config.hidden_size
                && header.intermediate_size as usize == config.intermediate_size,
            "QTIP dense FFN geometry mismatch: sidecar=({}L, H={}, I={}) vs model=({}L, H={}, I={})",
            header.num_layers,
            header.hidden_size,
            header.intermediate_size,
            config.num_hidden_layers,
            config.hidden_size,
            config.intermediate_size,
        );

        let max_m = QTIP_DENSE_MAX_M as usize;
        let h = header.hidden_size as usize;
        let inter = header.intermediate_size as usize;
        let x_had_h2 = gpu.alloc(max_m * h * 2)?;
        let x_sc = gpu.alloc(max_m * 4)?;
        let inter_bf16 = gpu.alloc(max_m * inter * 2)?;
        let inter_had_h2 = gpu.alloc(max_m * inter * 2)?;
        let inter_sc = gpu.alloc(max_m * 4)?;
        let d_lut256 = gpu.alloc(LUT_BYTES)?;
        let lut_bytes: Vec<u8> = header
            .lut_hyb2048
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        gpu.copy_h2d(&lut_bytes, d_lut256)?;

        let scratch = Arc::new(DenseFfnQtipScratch {
            x_had_h2,
            x_sc,
            inter_bf16,
            inter_had_h2,
            inter_sc,
            d_lut256,
            max_m: QTIP_DENSE_MAX_M,
        });

        tracing::info!(
            path = %path.display(),
            decode_only = dense_ffn_qtip_decode_only(),
            layers = header.num_layers,
            "Opened Hadamard-64 QTIP dense FFN sidecar"
        );
        Ok(Some(Self {
            file,
            header,
            scratch,
            kernels,
            installed_layers: 0,
        }))
    }

    /// Upload layer `layer_idx`'s QTIP dense FFN weights onto device, if present in the sidecar.
    pub fn upload_layer(
        &mut self,
        layer_idx: usize,
        gpu: &dyn GpuBackend,
    ) -> Result<Option<DenseFfnQtipSidecar>> {
        let Some(&entry) = self.header.layers.get(layer_idx) else {
            return Ok(None);
        };
        if entry.w13_bytes == 0 || entry.w2_bytes == 0 {
            return Ok(None);
        }
        let (w13_q_bytes, w13_rs_bytes) = expected_dense_w13_bytes(
            self.header.hidden_size,
            self.header.intermediate_size,
            entry.bits_x2,
        );
        let (w2_q_bytes, w2_rs_bytes) = expected_dense_w2_bytes(
            self.header.hidden_size,
            self.header.intermediate_size,
            entry.bits_x2,
        );

        let w13_buf = read_exact_at(&mut self.file, entry.w13_offset, entry.w13_bytes as usize)?;
        let w2_buf = read_exact_at(&mut self.file, entry.w2_offset, entry.w2_bytes as usize)?;

        let w13_q = gpu.alloc(w13_q_bytes)?;
        let w13_rs = gpu.alloc(w13_rs_bytes)?;
        let w2_q = gpu.alloc(w2_q_bytes)?;
        let w2_rs = gpu.alloc(w2_rs_bytes)?;

        gpu.copy_h2d(&w13_buf[..w13_q_bytes], w13_q)?;
        gpu.copy_h2d(&w13_buf[w13_q_bytes..w13_q_bytes + w13_rs_bytes], w13_rs)?;
        gpu.copy_h2d(&w2_buf[..w2_q_bytes], w2_q)?;
        gpu.copy_h2d(&w2_buf[w2_q_bytes..w2_q_bytes + w2_rs_bytes], w2_rs)?;

        self.installed_layers += 1;
        Ok(Some(DenseFfnQtipSidecar {
            w13_q,
            w13_rs,
            w2_q,
            w2_rs,
            bits_x2: entry.bits_x2,
            hidden: self.header.hidden_size,
            inter: self.header.intermediate_size,
            scratch: Arc::clone(&self.scratch),
            kernels: self.kernels,
        }))
    }

    /// Number of dense FFN layers installed from this sidecar.
    #[must_use]
    pub const fn installed_layers(&self) -> usize {
        self.installed_layers
    }

    /// Sidecar file path helper for tests and diagnostics.
    #[must_use]
    pub fn sidecar_path(dir: &Path) -> PathBuf {
        dir.join(QTIP_DENSE_FFN_FILENAME)
    }
}

fn read_exact_at(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_qtip_header_roundtrip_and_mixed_bit_validation() {
        let hidden = 5120u32;
        let inter = 17408u32;
        let (w13_q6, w13_rs6) = expected_dense_w13_bytes(hidden, inter, 6);
        let (w2_q6, w2_rs6) = expected_dense_w2_bytes(hidden, inter, 6);
        let (w13_q7, w13_rs7) = expected_dense_w13_bytes(hidden, inter, 7);
        let (w2_q7, w2_rs7) = expected_dense_w2_bytes(hidden, inter, 7);

        // Verify ~25% bandwidth reduction at bits_x2=6 (3.0 bpw) vs 4.5-bpw NVFP4.
        let total_b6 = w13_q6 + w13_rs6 + w2_q6 + w2_rs6;
        let bpw_b6 = (total_b6 as f64 * 8.0) / (3.0 * hidden as f64 * inter as f64);
        assert!(
            (bpw_b6 - 3.0).abs() < 0.02,
            "unexpected effective bpw at bits_x2=6: {bpw_b6}"
        );

        let hdr = QtipDenseFfnHeader {
            version: QTIP_DENSE_FFN_VERSION,
            num_layers: 2,
            hidden_size: hidden,
            intermediate_size: inter,
            had_size: QTIP_DENSE_HAD_SIZE,
            lut_hyb2048: [0x3C00_3C00; 256],
            layers: vec![
                QtipDenseLayerEntry {
                    w13_offset: 4096,
                    w13_bytes: (w13_q7 + w13_rs7) as u64,
                    w2_offset: 4096 + (w13_q7 + w13_rs7) as u64,
                    w2_bytes: (w2_q7 + w2_rs7) as u64,
                    bits_x2: 7,
                    flags: 0,
                },
                QtipDenseLayerEntry {
                    w13_offset: 100_000_000,
                    w13_bytes: (w13_q6 + w13_rs6) as u64,
                    w2_offset: 100_000_000 + (w13_q6 + w13_rs6) as u64,
                    w2_bytes: (w2_q6 + w2_rs6) as u64,
                    bits_x2: 6,
                    flags: 0,
                },
            ],
        };
        let bytes = hdr.to_bytes();
        let parsed = QtipDenseFfnHeader::read_from(&mut bytes.as_slice()).unwrap();
        assert_eq!(parsed, hdr);
    }

    #[test]
    fn dense_qtip_header_rejects_bad_magic_or_bad_bits_x2() {
        let bad = vec![0u8; 2048];
        assert!(QtipDenseFfnHeader::read_from(&mut bad.as_slice()).is_err());

        let hdr = QtipDenseFfnHeader {
            version: QTIP_DENSE_FFN_VERSION,
            num_layers: 1,
            hidden_size: 5120,
            intermediate_size: 17408,
            had_size: QTIP_DENSE_HAD_SIZE,
            lut_hyb2048: [0; 256],
            layers: vec![QtipDenseLayerEntry {
                w13_offset: 4096,
                w13_bytes: 16,
                w2_offset: 8192,
                w2_bytes: 16,
                bits_x2: 9,
                flags: 0,
            }],
        };
        let bytes = hdr.to_bytes();
        assert!(QtipDenseFfnHeader::read_from(&mut bytes.as_slice()).is_err());
    }
}
