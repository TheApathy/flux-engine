// SPDX-License-Identifier: AGPL-3.0-only

//! Binary sidecar loader for **`Qwen4-35B-A3B` FluxQuant-4 (`FQ4`, `3.25 bpw` E8-24)**
//! routed MoE layers (`layer_{idx:02}.fq4`).
//!
//! Each sidecar file stores one complete MoE layer (`E=256`, `H=2048`, `I=512`, `scale_group=16`,
//! Stage-2 `C_241` residual enabled) in `fq4_gauge_moe.cu`'s native swizzled layout so GPU upload
//! is a direct sequential read + H2D copy with zero runtime transcode overhead.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use crate::layers::moe::fq4_backend::{
    Fq4Qwen4ProjDevice, Fq4Qwen4RoutedExperts, ensure_fq4_runtime_ready, fq4_layer_file_path,
    padded_n_rows, words_per_expert,
};

/// 4-byte file magic identifying a Qwen4 FQ4 per-layer sidecar binary.
pub(crate) const FQ4_QWEN4_MAGIC: [u8; 4] = *b"FQ4Q";
/// Current binary format version.
pub(crate) const FQ4_QWEN4_VERSION: u32 = 1;
/// Fixed header size in bytes (`16 * 4`).
pub(crate) const FQ4_QWEN4_HEADER_BYTES: usize = 64;

/// Header flag: Stage-2 `C_241` residual stream present (`3.25 bpw` E8-24).
pub(crate) const FQ4_FLAG_HAS_RES: u32 = 1 << 0;
/// Header flag: output Hadamard gauge `Q_out` applied on `w1` and `w3`.
pub(crate) const FQ4_FLAG_W13_Q_OUT: u32 = 1 << 1;
/// Header flag: output Hadamard gauge `Q_out` applied on `w2`.
pub(crate) const FQ4_FLAG_W2_Q_OUT: u32 = 1 << 2;

const GPU_ALLOC_ALIGN: usize = 256;

/// Versioned 64-byte little-endian header at the start of `layer_{idx:02}.fq4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fq4Qwen4LayerHeader {
    pub(crate) version: u32,
    pub(crate) layer_idx: u32,
    pub(crate) num_experts: u32,
    pub(crate) hidden_size: u32,
    pub(crate) inter_size: u32,
    pub(crate) scale_group: u32,
    pub(crate) flags: u32,
    pub(crate) w1_words_per_expert: u32,
    pub(crate) w3_words_per_expert: u32,
    pub(crate) w2_words_per_expert: u32,
    pub(crate) w13_q_in_words: u32,
    pub(crate) w13_q_out_words: u32,
    pub(crate) w2_q_in_words: u32,
    pub(crate) w2_q_out_words: u32,
    pub(crate) reserved: u32,
}

impl Fq4Qwen4LayerHeader {
    /// Serializes the header into its canonical 64-byte little-endian representation.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn to_bytes(self) -> [u8; FQ4_QWEN4_HEADER_BYTES] {
        let mut out = [0u8; FQ4_QWEN4_HEADER_BYTES];
        out[0..4].copy_from_slice(&FQ4_QWEN4_MAGIC);
        let fields = [
            self.version,
            self.layer_idx,
            self.num_experts,
            self.hidden_size,
            self.inter_size,
            self.scale_group,
            self.flags,
            self.w1_words_per_expert,
            self.w3_words_per_expert,
            self.w2_words_per_expert,
            self.w13_q_in_words,
            self.w13_q_out_words,
            self.w2_q_in_words,
            self.w2_q_out_words,
            self.reserved,
        ];
        for (idx, val) in fields.into_iter().enumerate() {
            let off = 4 + idx * 4;
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        out
    }

    /// Parses and structurally validates a 64-byte header slice.
    ///
    /// # Errors
    ///
    /// Returns an error if the slice length, magic, version, or derived word counts are invalid.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() == FQ4_QWEN4_HEADER_BYTES,
            "FQ4 header must be {FQ4_QWEN4_HEADER_BYTES} bytes, got {}",
            bytes.len()
        );
        ensure!(
            bytes[0..4] == FQ4_QWEN4_MAGIC,
            "invalid FQ4 layer magic: expected {:?}, got {:?}",
            FQ4_QWEN4_MAGIC,
            &bytes[0..4]
        );
        let rd = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let hdr = Self {
            version: rd(4),
            layer_idx: rd(8),
            num_experts: rd(12),
            hidden_size: rd(16),
            inter_size: rd(20),
            scale_group: rd(24),
            flags: rd(28),
            w1_words_per_expert: rd(32),
            w3_words_per_expert: rd(36),
            w2_words_per_expert: rd(40),
            w13_q_in_words: rd(44),
            w13_q_out_words: rd(48),
            w2_q_in_words: rd(52),
            w2_q_out_words: rd(56),
            reserved: rd(60),
        };
        hdr.validate_internal()?;
        Ok(hdr)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_res(&self) -> bool {
        (self.flags & FQ4_FLAG_HAS_RES) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn w13_q_out_enabled(&self) -> bool {
        (self.flags & FQ4_FLAG_W13_Q_OUT) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn w2_q_out_enabled(&self) -> bool {
        (self.flags & FQ4_FLAG_W2_Q_OUT) != 0
    }

    /// Validates internal consistency of version, dimensions, gauge bitmask lengths, and word counts.
    ///
    /// # Errors
    ///
    /// Returns an error if any field violates FQ4 structural invariants.
    pub(crate) fn validate_internal(&self) -> Result<()> {
        ensure!(
            self.version == FQ4_QWEN4_VERSION,
            "unsupported FQ4 sidecar version {} (expected {FQ4_QWEN4_VERSION})",
            self.version
        );
        ensure!(
            self.reserved == 0,
            "unexpected non-zero reserved header field ({})",
            self.reserved
        );
        ensure!(
            self.num_experts > 0 && self.hidden_size > 0 && self.inter_size > 0,
            "FQ4 header dimensions must be positive"
        );
        ensure!(
            (self.hidden_size as usize).is_multiple_of(128)
                && (self.inter_size as usize).is_multiple_of(128),
            "FQ4 header requires hidden ({}) and inter ({}) divisible by 128",
            self.hidden_size,
            self.inter_size
        );
        let exp_w13 = words_per_expert(
            self.inter_size as usize,
            self.hidden_size as usize,
            self.scale_group,
            self.has_res(),
        )?;
        let exp_w2 = words_per_expert(
            self.hidden_size as usize,
            self.inter_size as usize,
            self.scale_group,
            self.has_res(),
        )?;
        ensure!(
            self.w1_words_per_expert as usize == exp_w13
                && self.w3_words_per_expert as usize == exp_w13
                && self.w2_words_per_expert as usize == exp_w2,
            "FQ4 header words_per_expert mismatch: got ({}, {}, {}), expected ({exp_w13}, {exp_w13}, {exp_w2})",
            self.w1_words_per_expert,
            self.w3_words_per_expert,
            self.w2_words_per_expert
        );
        ensure!(
            self.w13_q_in_words == self.hidden_size / 32
                && self.w13_q_out_words == self.inter_size / 32
                && self.w2_q_in_words == self.inter_size / 32
                && self.w2_q_out_words == self.hidden_size / 32,
            "FQ4 header gauge bitmask word counts do not match hidden={} inter={}",
            self.hidden_size,
            self.inter_size
        );
        Ok(())
    }

    /// Computes exact expected byte size of one projection section (`delta_scale2 + res_beta + row_bases + swizzled`).
    ///
    /// # Errors
    ///
    /// Returns an error on arithmetic overflow.
    pub(crate) fn proj_section_bytes(&self, n_dim: usize, words_per_e: usize) -> Result<usize> {
        let e = self.num_experts as usize;
        let padded_n = padded_n_rows(n_dim);
        let scale2_bytes = e.checked_mul(4).context("delta_scale2 size overflow")?;
        let beta_bytes = e.checked_mul(4).context("res_beta size overflow")?;
        let bases_bytes = e.checked_mul(padded_n).context("row_bases size overflow")?;
        let swiz_bytes = e
            .checked_mul(words_per_e)
            .and_then(|v| v.checked_mul(4))
            .context("swizzled size overflow")?;
        scale2_bytes
            .checked_add(beta_bytes)
            .and_then(|v| v.checked_add(bases_bytes))
            .and_then(|v| v.checked_add(swiz_bytes))
            .context("projection section byte size overflow")
    }

    /// Computes the exact expected total byte size of the entire `layer_{idx:02}.fq4` file.
    ///
    /// # Errors
    ///
    /// Returns an error on arithmetic overflow.
    pub(crate) fn expected_file_bytes(&self) -> Result<usize> {
        let sign_words = (self.w13_q_in_words as usize)
            + 2 * (self.w13_q_out_words as usize)
            + (self.w2_q_in_words as usize)
            + (self.w2_q_out_words as usize);
        let sign_bytes = sign_words.checked_mul(4).context("sign bytes overflow")?;
        let w1_bytes =
            self.proj_section_bytes(self.inter_size as usize, self.w1_words_per_expert as usize)?;
        let w3_bytes =
            self.proj_section_bytes(self.inter_size as usize, self.w3_words_per_expert as usize)?;
        let w2_bytes =
            self.proj_section_bytes(self.hidden_size as usize, self.w2_words_per_expert as usize)?;
        FQ4_QWEN4_HEADER_BYTES
            .checked_add(sign_bytes)
            .and_then(|v| v.checked_add(w1_bytes))
            .and_then(|v| v.checked_add(w3_bytes))
            .and_then(|v| v.checked_add(w2_bytes))
            .context("total FQ4 file bytes overflow")
    }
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

    fn alloc_and_upload(&mut self, bytes: &[u8]) -> Result<DevicePtr> {
        let alloc_len = bytes.len().max(GPU_ALLOC_ALIGN);
        let ptr = self.gpu.alloc(alloc_len)?;
        self.ptrs.push(ptr);
        self.total_bytes += alloc_len;
        if !bytes.is_empty() {
            self.gpu.copy_h2d(bytes, ptr)?;
        }
        Ok(ptr)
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

fn read_exact_vec(file: &mut File, len: usize, buf: &mut Vec<u8>) -> Result<()> {
    buf.resize(len, 0);
    file.read_exact(buf)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn load_projection_from_file(
    file: &mut File,
    allocs: &mut RollbackAllocs<'_>,
    num_experts: usize,
    n_dim: usize,
    k_dim: usize,
    words_per_e: usize,
    scale_group: u32,
    has_res: bool,
    enable_q_out: bool,
    scratch: &mut Vec<u8>,
) -> Result<Fq4Qwen4ProjDevice> {
    read_exact_vec(file, num_experts * 4, scratch)?;
    let delta_scale2 = allocs.alloc_and_upload(scratch)?;

    read_exact_vec(file, num_experts * 4, scratch)?;
    let res_beta = allocs.alloc_and_upload(scratch)?;

    let padded_n = padded_n_rows(n_dim);
    read_exact_vec(file, num_experts * padded_n, scratch)?;
    let row_bases = allocs.alloc_and_upload(scratch)?;

    let expert_bytes = words_per_e * 4;
    let swiz_bytes = num_experts * expert_bytes;
    read_exact_vec(file, swiz_bytes, scratch)?;
    let swizzled_slab = allocs.alloc_and_upload(scratch)?;

    let mut ptr_bytes = Vec::with_capacity(num_experts * 8);
    for eid in 0..num_experts {
        let addr = swizzled_slab.offset(eid * expert_bytes).0;
        ptr_bytes.extend_from_slice(&addr.to_le_bytes());
    }
    let all_expert_ptrs = allocs.alloc_and_upload(&ptr_bytes)?;

    Ok(Fq4Qwen4ProjDevice {
        delta_scale2,
        res_beta,
        row_bases,
        all_expert_ptrs,
        swizzled_slab,
        words_per_expert: words_per_e,
        n_dim,
        k_dim,
        scale_group,
        has_res,
        enable_q_out,
    })
}

/// Loads `layer_{layer_idx:02}.fq4` from `dir`, validates it against `config`, uploads
/// weights to GPU, initializes shared FQ4 runtime scratch/codebook, and returns the
/// resident layer handle.
///
/// # Errors
///
/// Returns an error if the sidecar file is missing, truncated, mismatches `config`, or
/// GPU upload/kernel resolution fails.
pub(crate) fn load_qwen4_fq4_layer(
    dir: &Path,
    layer_idx: usize,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
) -> Result<Arc<Fq4Qwen4RoutedExperts>> {
    ensure_fq4_runtime_ready(
        gpu,
        config.hidden_size,
        config.moe_intermediate_size,
        config.num_experts,
        config.num_experts_per_tok,
    )?;

    let path = fq4_layer_file_path(dir, layer_idx);
    let mut file = File::open(&path)
        .with_context(|| format!("opening Qwen4 FQ4 sidecar {}", path.display()))?;
    let file_len = usize::try_from(file.metadata()?.len()).context("FQ4 file len overflow")?;

    let mut hdr_bytes = [0u8; FQ4_QWEN4_HEADER_BYTES];
    file.read_exact(&mut hdr_bytes)
        .with_context(|| format!("reading header from {}", path.display()))?;
    let hdr = Fq4Qwen4LayerHeader::from_bytes(&hdr_bytes)
        .with_context(|| format!("validating header of {}", path.display()))?;

    ensure!(
        hdr.layer_idx as usize == layer_idx,
        "FQ4 sidecar {} layer_idx mismatch: header={}, expected={layer_idx}",
        path.display(),
        hdr.layer_idx
    );
    ensure!(
        hdr.num_experts as usize == config.num_experts
            && hdr.hidden_size as usize == config.hidden_size
            && hdr.inter_size as usize == config.moe_intermediate_size,
        "FQ4 sidecar {} geometry mismatch: header=(E={}, H={}, I={}), config=(E={}, H={}, I={})",
        path.display(),
        hdr.num_experts,
        hdr.hidden_size,
        hdr.inter_size,
        config.num_experts,
        config.hidden_size,
        config.moe_intermediate_size
    );
    let expected_len = hdr.expected_file_bytes()?;
    ensure!(
        file_len == expected_len,
        "FQ4 sidecar {} byte length mismatch: actual={file_len}, expected={expected_len}",
        path.display()
    );

    let mut allocs = RollbackAllocs::new(gpu);
    let mut scratch = Vec::new();

    read_exact_vec(&mut file, hdr.w13_q_in_words as usize * 4, &mut scratch)?;
    let w13_q_in_signs = allocs.alloc_and_upload(&scratch)?;

    read_exact_vec(&mut file, hdr.w13_q_out_words as usize * 4, &mut scratch)?;
    let w1_q_out_signs = allocs.alloc_and_upload(&scratch)?;

    read_exact_vec(&mut file, hdr.w13_q_out_words as usize * 4, &mut scratch)?;
    let w3_q_out_signs = allocs.alloc_and_upload(&scratch)?;

    read_exact_vec(&mut file, hdr.w2_q_in_words as usize * 4, &mut scratch)?;
    let w2_q_in_signs = allocs.alloc_and_upload(&scratch)?;

    read_exact_vec(&mut file, hdr.w2_q_out_words as usize * 4, &mut scratch)?;
    let w2_q_out_signs = allocs.alloc_and_upload(&scratch)?;

    let w1 = load_projection_from_file(
        &mut file,
        &mut allocs,
        hdr.num_experts as usize,
        hdr.inter_size as usize,
        hdr.hidden_size as usize,
        hdr.w1_words_per_expert as usize,
        hdr.scale_group,
        hdr.has_res(),
        hdr.w13_q_out_enabled(),
        &mut scratch,
    )?;
    let w3 = load_projection_from_file(
        &mut file,
        &mut allocs,
        hdr.num_experts as usize,
        hdr.inter_size as usize,
        hdr.hidden_size as usize,
        hdr.w3_words_per_expert as usize,
        hdr.scale_group,
        hdr.has_res(),
        hdr.w13_q_out_enabled(),
        &mut scratch,
    )?;
    let w2 = load_projection_from_file(
        &mut file,
        &mut allocs,
        hdr.num_experts as usize,
        hdr.hidden_size as usize,
        hdr.inter_size as usize,
        hdr.w2_words_per_expert as usize,
        hdr.scale_group,
        hdr.has_res(),
        hdr.w2_q_out_enabled(),
        &mut scratch,
    )?;

    let total_device_bytes = allocs.commit();
    tracing::info!(
        "Layer {layer_idx:02}: loaded Qwen4 FQ4 routed MoE ({:.2} MiB, E={}, H={}, I={}, sg={}, res={})",
        total_device_bytes as f64 / (1024.0 * 1024.0),
        hdr.num_experts,
        hdr.hidden_size,
        hdr.inter_size,
        hdr.scale_group,
        hdr.has_res(),
    );

    Ok(Arc::new(Fq4Qwen4RoutedExperts {
        layer_idx,
        num_experts: hdr.num_experts as usize,
        hidden_size: hdr.hidden_size as usize,
        inter_size: hdr.inter_size as usize,
        w13_q_in_signs,
        w1_q_out_signs,
        w3_q_out_signs,
        w2_q_in_signs,
        w2_q_out_signs,
        w1,
        w3,
        w2,
        total_device_bytes,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::moe::fq4_backend::{
        FQ4_QWEN4_EXPERTS, FQ4_QWEN4_HIDDEN, FQ4_QWEN4_INTER, FQ4_QWEN4_SCALE_GROUP,
    };

    fn canonical_qwen4_header(layer_idx: u32) -> Fq4Qwen4LayerHeader {
        let w13_words = words_per_expert(
            FQ4_QWEN4_INTER,
            FQ4_QWEN4_HIDDEN,
            FQ4_QWEN4_SCALE_GROUP,
            true,
        )
        .unwrap() as u32;
        let w2_words = words_per_expert(
            FQ4_QWEN4_HIDDEN,
            FQ4_QWEN4_INTER,
            FQ4_QWEN4_SCALE_GROUP,
            true,
        )
        .unwrap() as u32;
        Fq4Qwen4LayerHeader {
            version: FQ4_QWEN4_VERSION,
            layer_idx,
            num_experts: FQ4_QWEN4_EXPERTS as u32,
            hidden_size: FQ4_QWEN4_HIDDEN as u32,
            inter_size: FQ4_QWEN4_INTER as u32,
            scale_group: FQ4_QWEN4_SCALE_GROUP,
            flags: FQ4_FLAG_HAS_RES | FQ4_FLAG_W13_Q_OUT | FQ4_FLAG_W2_Q_OUT,
            w1_words_per_expert: w13_words,
            w3_words_per_expert: w13_words,
            w2_words_per_expert: w2_words,
            w13_q_in_words: (FQ4_QWEN4_HIDDEN / 32) as u32,
            w13_q_out_words: (FQ4_QWEN4_INTER / 32) as u32,
            w2_q_in_words: (FQ4_QWEN4_INTER / 32) as u32,
            w2_q_out_words: (FQ4_QWEN4_HIDDEN / 32) as u32,
            reserved: 0,
        }
    }

    #[test]
    fn header_round_trip_and_exact_3_25_bpw_file_size() {
        let hdr = canonical_qwen4_header(17);
        let bytes = hdr.to_bytes();
        assert_eq!(bytes.len(), FQ4_QWEN4_HEADER_BYTES);
        let parsed = Fq4Qwen4LayerHeader::from_bytes(&bytes).unwrap();
        assert_eq!(parsed, hdr);
        assert!(parsed.has_res());
        assert!(parsed.w13_q_out_enabled());
        assert!(parsed.w2_q_out_enabled());

        // Header (64) + signs (704) + metadata (792,576) + 3.25 bpw weights (327,155,712)
        // = 327,949,056 bytes per layer (~13.12 GB across 40 layers).
        let expected_bytes = parsed.expected_file_bytes().unwrap();
        assert_eq!(expected_bytes, 64 + 704 + 792_576 + 327_155_712);
        assert_eq!(expected_bytes, 327_949_056);
    }

    #[test]
    fn header_rejects_corrupt_magic_version_and_word_counts() {
        let hdr = canonical_qwen4_header(0);
        let mut bad_magic = hdr.to_bytes();
        bad_magic[0] = b'X';
        assert!(Fq4Qwen4LayerHeader::from_bytes(&bad_magic).is_err());

        let mut bad_ver = hdr.to_bytes();
        bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(Fq4Qwen4LayerHeader::from_bytes(&bad_ver).is_err());

        let mut bad_words = hdr.to_bytes();
        bad_words[32..36].copy_from_slice(&12345u32.to_le_bytes());
        assert!(Fq4Qwen4LayerHeader::from_bytes(&bad_words).is_err());

        let mut bad_reserved = hdr.to_bytes();
        bad_reserved[60..64].copy_from_slice(&1u32.to_le_bytes());
        assert!(Fq4Qwen4LayerHeader::from_bytes(&bad_reserved).is_err());

        assert!(Fq4Qwen4LayerHeader::from_bytes(&bad_magic[..32]).is_err());
    }
}
