// SPDX-License-Identifier: AGPL-3.0-only

//! File-backed KV cache spill manager.
//!
//! Manages swap files for sequence-level KV cache + SSM state overflow.
//! The serialization format is owned by the Model; this module handles
//! file lifecycle and disk space enforcement.

use crate::wht_int4::{self, SWAP_WHT_INT4_MAGIC, SwapKvQuant, resolve_swap_kv_quant_from_env};
use anyhow::{Result, ensure};
use std::collections::HashMap;
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

/// Manages swap file creation, opening, deletion, and space limits.
pub struct KvSpillManager {
    spill_dir: PathBuf,
    next_id: u64,
    max_bytes: u64,
    used_bytes: u64,
    recorded_files: HashMap<u64, u64>,
    kv_quant: SwapKvQuant,
}

impl KvSpillManager {
    /// Create a new spill manager rooted at `spill_dir` with a byte budget.
    ///
    /// Resolves `ATLAS_SWAP_KV_QUANT` (`none` default, `wht_int4` opt-in), creates
    /// the directory if it doesn't exist, and removes stale files from prior runs.
    ///
    /// # Errors
    ///
    /// Fails closed if `ATLAS_SWAP_KV_QUANT` holds an invalid value or I/O fails.
    pub fn new(spill_dir: PathBuf, max_bytes: u64) -> Result<Self> {
        let kv_quant = resolve_swap_kv_quant_from_env()?;
        Self::with_kv_quant(spill_dir, max_bytes, kv_quant)
    }

    /// Create a spill manager with an explicit [`SwapKvQuant`] policy.
    ///
    /// # Errors
    ///
    /// Returns an error if creating or cleaning `spill_dir` fails.
    pub fn with_kv_quant(
        spill_dir: PathBuf,
        max_bytes: u64,
        kv_quant: SwapKvQuant,
    ) -> Result<Self> {
        if spill_dir.exists() {
            // Clean stale swap files from prior runs.
            for entry in fs::read_dir(&spill_dir)? {
                let entry = entry?;
                if entry.file_name().to_string_lossy().starts_with("swap_") {
                    let _ = fs::remove_file(entry.path());
                }
            }
        } else {
            fs::create_dir_all(&spill_dir)?;
        }
        Ok(Self {
            spill_dir,
            next_id: 0,
            max_bytes,
            used_bytes: 0,
            recorded_files: HashMap::new(),
            kv_quant,
        })
    }

    /// Configured swap KV quantization mode.
    #[must_use]
    pub const fn kv_quant(&self) -> SwapKvQuant {
        self.kv_quant
    }

    /// Effective swap KV quantization mode, re-validating `ATLAS_SWAP_KV_QUANT`
    /// fail-closed if set in the environment while honoring explicit manager overrides.
    ///
    /// # Errors
    ///
    /// Fails closed if `ATLAS_SWAP_KV_QUANT` holds an unsupported value.
    pub fn effective_kv_quant(&self) -> Result<SwapKvQuant> {
        let env_quant = resolve_swap_kv_quant_from_env()?;
        Ok(if self.kv_quant != SwapKvQuant::None {
            self.kv_quant
        } else {
            env_quant
        })
    }

    /// Write a BF16 KV slab (`[num_vecs, head_dim]`) under this manager's [`SwapKvQuant`],
    /// returning the total bytes written to `writer`.
    ///
    /// # Errors
    ///
    /// Fails closed if `head_dim` is unsupported under `WhtInt4` or if I/O fails.
    pub fn write_bf16_kv_slab(
        &self,
        head_dim: usize,
        bf16_bytes: &[u8],
        writer: &mut impl Write,
    ) -> Result<usize> {
        match self.kv_quant {
            SwapKvQuant::None => {
                writer.write_all(bf16_bytes)?;
                Ok(bf16_bytes.len())
            }
            SwapKvQuant::WhtInt4 => {
                let mut compressed = Vec::new();
                wht_int4::quantize_bf16_slab_bytes(bf16_bytes, head_dim, &mut compressed)?;
                writer.write_all(&SWAP_WHT_INT4_MAGIC)?;
                writer.write_all(&compressed)?;
                Ok(SWAP_WHT_INT4_MAGIC.len() + compressed.len())
            }
        }
    }

    /// Read back a BF16 KV slab (`num_vecs * head_dim * 2` bytes) written by [`Self::write_bf16_kv_slab`].
    ///
    /// # Errors
    ///
    /// Fails closed if the `wht_int4` magic header mismatches, the stream is truncated,
    /// or packet scales are invalid.
    pub fn read_bf16_kv_slab(
        &self,
        num_vecs: usize,
        head_dim: usize,
        reader: &mut impl Read,
    ) -> Result<Vec<u8>> {
        match self.kv_quant {
            SwapKvQuant::None => {
                let byte_len = num_vecs
                    .checked_mul(head_dim)
                    .and_then(|elems| elems.checked_mul(2))
                    .ok_or_else(|| anyhow::anyhow!("kv_spill: BF16 slab byte size overflow"))?;
                let mut raw = vec![0u8; byte_len];
                reader.read_exact(&mut raw)?;
                Ok(raw)
            }
            SwapKvQuant::WhtInt4 => {
                ensure!(
                    wht_int4::supports_dim(head_dim),
                    "unsupported wht_int4 slab head_dim {head_dim}"
                );
                let mut hdr = [0u8; 8];
                reader.read_exact(&mut hdr)?;
                ensure!(
                    hdr == SWAP_WHT_INT4_MAGIC,
                    "invalid wht_int4 swap header magic: {hdr:?}"
                );
                let pkt_len = wht_int4::packet_bytes(head_dim);
                let compressed_len = num_vecs
                    .checked_mul(pkt_len)
                    .ok_or_else(|| anyhow::anyhow!("kv_spill: wht_int4 slab byte size overflow"))?;
                let mut compressed = vec![0u8; compressed_len];
                reader.read_exact(&mut compressed)?;
                let mut restored = Vec::new();
                wht_int4::dequantize_bf16_slab_bytes(
                    &compressed,
                    num_vecs,
                    head_dim,
                    &mut restored,
                )?;
                Ok(restored)
            }
        }
    }

    /// Create a new swap file. Returns `(id, buffered_writer)`.
    pub fn create_file(&mut self) -> Result<(u64, BufWriter<fs::File>)> {
        let id = self.next_id;
        self.next_id += 1;
        let path = self.file_path(id);
        let file = fs::File::create(&path)?;
        Ok((id, BufWriter::new(file)))
    }

    /// Open an existing swap file for reading.
    pub fn open_file(&self, id: u64) -> Result<BufReader<fs::File>> {
        let path = self.file_path(id);
        let file = fs::File::open(&path)?;
        Ok(BufReader::new(file))
    }

    /// Remove a swap file and reclaim only previously recorded disk usage.
    pub fn remove_file(&mut self, id: u64) -> Result<()> {
        let path = self.file_path(id);
        fs::remove_file(&path)?;
        if let Some(recorded_size) = self.recorded_files.remove(&id) {
            self.used_bytes = self.used_bytes.saturating_sub(recorded_size);
        }
        Ok(())
    }

    /// Record bytes written to a swap file (call after flush). Idempotent per `id`.
    pub fn record_usage(&mut self, id: u64) {
        let path = self.file_path(id);
        if let Ok(meta) = fs::metadata(&path) {
            let len = meta.len();
            if let Some(prev) = self.recorded_files.insert(id, len) {
                self.used_bytes = self.used_bytes.saturating_sub(prev).saturating_add(len);
            } else {
                self.used_bytes = self.used_bytes.saturating_add(len);
            }
        }
    }

    /// Check if `estimated_bytes` can fit within the space budget.
    pub fn has_space(&self, estimated_bytes: u64) -> bool {
        self.used_bytes
            .checked_add(estimated_bytes)
            .is_some_and(|total| total <= self.max_bytes)
    }

    /// Current disk usage in bytes.
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    fn file_path(&self, id: u64) -> PathBuf {
        self.spill_dir.join(format!("swap_{id}.bin"))
    }
}

impl Drop for KvSpillManager {
    fn drop(&mut self) {
        // Best-effort cleanup of remaining swap files.
        if let Ok(entries) = fs::read_dir(&self.spill_dir) {
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().starts_with("swap_") {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!(
            "atlas_spill_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn test_create_open_remove_lifecycle() {
        let dir = temp_dir();
        let mut mgr = KvSpillManager::new(dir.clone(), 1024 * 1024).unwrap();

        // Create and write data.
        let (id, mut writer) = mgr.create_file().unwrap();
        writer.write_all(&[1u8; 256]).unwrap();
        writer.flush().unwrap();
        drop(writer);
        mgr.record_usage(id);
        assert_eq!(mgr.used_bytes(), 256);

        // Open and read back.
        let mut reader = mgr.open_file(id).unwrap();
        let mut buf = Vec::new();
        std::io::Read::read_to_end(&mut reader, &mut buf).unwrap();
        assert_eq!(buf.len(), 256);
        assert!(buf.iter().all(|&b| b == 1));

        // Remove.
        mgr.remove_file(id).unwrap();
        assert_eq!(mgr.used_bytes(), 0);
        assert!(!dir.join("swap_0.bin").exists());

        // Cleanup test dir.
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_has_space() {
        let dir = temp_dir();
        let mut mgr = KvSpillManager::new(dir.clone(), 512).unwrap();

        assert!(mgr.has_space(512));
        assert!(!mgr.has_space(513));

        let (id, mut writer) = mgr.create_file().unwrap();
        writer.write_all(&[0u8; 256]).unwrap();
        writer.flush().unwrap();
        drop(writer);
        mgr.record_usage(id);

        assert!(mgr.has_space(256));
        assert!(!mgr.has_space(257));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_stale_cleanup_on_new() {
        let dir = temp_dir();
        fs::create_dir_all(&dir).unwrap();

        // Create a stale swap file.
        fs::write(dir.join("swap_99.bin"), [0u8; 64]).unwrap();
        assert!(dir.join("swap_99.bin").exists());

        // Creating a new manager should clean it up.
        let _mgr = KvSpillManager::new(dir.clone(), 1024).unwrap();
        assert!(!dir.join("swap_99.bin").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_drop_cleanup() {
        let dir = temp_dir();
        {
            let mut mgr = KvSpillManager::new(dir.clone(), 1024).unwrap();
            let (_, mut writer) = mgr.create_file().unwrap();
            writer.write_all(&[0u8; 32]).unwrap();
            writer.flush().unwrap();
            drop(writer);
            // mgr drops here.
        }
        // File should be cleaned up by Drop.
        assert!(!dir.join("swap_0.bin").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sequential_ids() {
        let dir = temp_dir();
        let mut mgr = KvSpillManager::new(dir.clone(), 1024 * 1024).unwrap();

        let (id0, w0) = mgr.create_file().unwrap();
        drop(w0);
        let (id1, w1) = mgr.create_file().unwrap();
        drop(w1);

        assert_eq!(id0, 0);
        assert_eq!(id1, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_wht_int4_slab_spill_compresses_3_88x_and_restores() {
        use half::bf16;

        let dir = temp_dir();
        let mut mgr =
            KvSpillManager::with_kv_quant(dir.clone(), 1024 * 1024, SwapKvQuant::WhtInt4).unwrap();
        assert_eq!(mgr.kv_quant(), SwapKvQuant::WhtInt4);

        let head_dim = 256usize;
        let num_vecs = 64usize; // e.g. 16 tokens * 4 kv_heads
        let raw_bf16_bytes_len = num_vecs * head_dim * 2; // 32,768 bytes
        let mut slab = Vec::with_capacity(raw_bf16_bytes_len);
        for v in 0..num_vecs {
            for i in 0..head_dim {
                let val = if i == 11 {
                    18.0
                } else {
                    ((v * 53 + i * 19) as f32 * 0.043).sin()
                };
                slab.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
            }
        }

        let (id, mut writer) = mgr.create_file().unwrap();
        let written = mgr
            .write_bf16_kv_slab(head_dim, &slab, &mut writer)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);
        mgr.record_usage(id);

        // 8-byte header + 64 * 132 = 8,456 bytes vs 32,768 bytes (~3.875x file size, 3.88x per vec)
        assert_eq!(written, 8 + num_vecs * 132);
        assert_eq!(mgr.used_bytes() as usize, written);
        assert!((raw_bf16_bytes_len as f64) / ((num_vecs * 132) as f64) > 3.87);

        let mut reader = mgr.open_file(id).unwrap();
        let restored = mgr
            .read_bf16_kv_slab(num_vecs, head_dim, &mut reader)
            .unwrap();
        assert_eq!(restored.len(), raw_bf16_bytes_len);

        let orig_f32: Vec<f32> = slab
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        let rest_f32: Vec<f32> = restored
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        let dot: f32 = orig_f32.iter().zip(&rest_f32).map(|(a, b)| a * b).sum();
        let na: f32 = orig_f32.iter().map(|a| a * a).sum::<f32>().sqrt();
        let nb: f32 = rest_f32.iter().map(|b| b * b).sum::<f32>().sqrt();
        assert!(dot / (na * nb) > 0.995);

        mgr.remove_file(id).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_has_space_rejects_u64_wrap_and_read_slab_overflow() {
        let dir = temp_dir();
        let mut mgr = KvSpillManager::with_kv_quant(dir.clone(), 1024, SwapKvQuant::None).unwrap();
        mgr.used_bytes = 1u64 << 63;
        assert!(
            !mgr.has_space(1u64 << 63),
            "(1<<63) + (1<<63) wraps to 0 in unchecked u64 math and must not bypass max_bytes"
        );
        assert!(!mgr.has_space(u64::MAX));

        let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
        assert!(
            mgr.read_bf16_kv_slab(usize::MAX, 2, &mut cursor).is_err(),
            "overflowing BF16 slab byte size must return Err"
        );

        let wht_mgr =
            KvSpillManager::with_kv_quant(dir.clone(), 1024, SwapKvQuant::WhtInt4).unwrap();
        let mut hdr = std::io::Cursor::new(SWAP_WHT_INT4_MAGIC.to_vec());
        assert!(
            wht_mgr.read_bf16_kv_slab(usize::MAX, 64, &mut hdr).is_err(),
            "overflowing wht_int4 slab byte size must return Err"
        );

        drop(wht_mgr);
        drop(mgr);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_removing_unrecorded_failed_swap_file_does_not_underflow_live_usage() {
        let dir = temp_dir();
        let mut mgr = KvSpillManager::with_kv_quant(dir.clone(), 512, SwapKvQuant::None).unwrap();

        // Live swap file consumes the full 512-byte budget.
        let (live_id, mut live_writer) = mgr.create_file().unwrap();
        live_writer.write_all(&[0xAAu8; 512]).unwrap();
        live_writer.flush().unwrap();
        drop(live_writer);
        mgr.record_usage(live_id);
        assert_eq!(mgr.used_bytes(), 512);
        assert!(!mgr.has_space(1));

        // Recording the same file id a second time must not double-count it.
        mgr.record_usage(live_id);
        assert_eq!(mgr.used_bytes(), 512);

        // Simulated failed swap-out: partial bytes flushed, `record_usage` skipped, then
        // `remove_file` cleans up the partial file. Must NOT subtract from `live_id`'s usage.
        let (failed_id, mut failed_writer) = mgr.create_file().unwrap();
        failed_writer.write_all(&[0xBBu8; 400]).unwrap();
        failed_writer.flush().unwrap();
        drop(failed_writer);
        mgr.remove_file(failed_id).unwrap();

        assert_eq!(mgr.used_bytes(), 512);
        assert!(!mgr.has_space(1));

        // Removing the live file reclaims its exact 512 bytes.
        mgr.remove_file(live_id).unwrap();
        assert_eq!(mgr.used_bytes(), 0);
        assert!(mgr.has_space(512));

        drop(mgr);
        let _ = fs::remove_dir_all(&dir);
    }
}
