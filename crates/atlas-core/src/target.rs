// SPDX-License-Identifier: AGPL-3.0-only

//! Kernel target descriptor for (Hardware, Model_quantization) tuples
//! and feature-independent AOT CUBIN registration store.
//!
//! Every set of Atlas kernels is hyperoptimized for a specific target.
//! This module provides the `KernelTarget` type that serves as the
//! indexing key for PTX module sets, benchmarks, and kernel dispatch,
//! plus the content-addressed AOT CUBIN lookup table populated by
//! `atlas-kernels` and consumed by `crate::registry` at CUDA init time.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use ring::digest::{SHA256, digest as sha256_digest};

/// Describes a (Hardware, Model, Quantization) target for kernel selection.
///
/// Each unique `KernelTarget` maps to a distinct set of PTX modules
/// that have been hyperoptimized for that specific combination.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KernelTarget {
    /// SM architecture identifier (e.g., "sm_121", "sm_100a").
    pub arch: &'static str,
    /// Model identifier (e.g., "qwen3-next-80b-a3b").
    pub model: &'static str,
    /// Quantization scheme (e.g., "nvfp4", "fp8", "bf16").
    pub quant: &'static str,
}

impl KernelTarget {
    /// GB10 + Qwen3-Next-80B-A3B + NVFP4.
    pub const GB10_QWEN3_NVFP4: Self = Self {
        arch: "sm_121",
        model: "qwen3-next-80b-a3b",
        quant: "nvfp4",
    };

    /// GB10 + Qwen3.5-35B-A3B + NVFP4.
    pub const GB10_QWEN35_NVFP4: Self = Self {
        arch: "sm_121",
        model: "qwen3.5-35b-a3b",
        quant: "nvfp4",
    };

    /// GB10 + Qwen3.5-122B-A10B + NVFP4.
    pub const GB10_QWEN35_122B_NVFP4: Self = Self {
        arch: "sm_121",
        model: "qwen3.5-122b-a10b",
        quant: "nvfp4",
    };

    /// Check if this target's model name contains the given substring.
    pub fn model_contains(&self, substring: &str) -> bool {
        self.model.contains(substring)
    }
}

impl std::fmt::Display for KernelTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}, {}, {})", self.arch, self.model, self.quant)
    }
}

/// Wire encoding of an embedded AOT CUBIN payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AotCubinEncoding {
    /// Raw ELF CUBIN bytes ready for `cuModuleLoadData`.
    Raw,
    /// XOR-stream obfuscated ELF CUBIN bytes (decoded on lookup).
    Obfuscated,
}

/// Content-addressed key tying an AOT CUBIN to the exact PTX bytes it was
/// compiled from, preventing stale or synthetic-PTX mismatches.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AotCubinKey {
    pub module_name: String,
    pub ptx_len: usize,
    pub ptx_sha256: [u8; 32],
}

impl AotCubinKey {
    /// Construct a key from a precomputed PTX byte length and SHA-256 digest.
    #[must_use]
    pub fn from_digest(
        module_name: impl Into<String>,
        ptx_len: usize,
        ptx_sha256: [u8; 32],
    ) -> Self {
        Self {
            module_name: module_name.into(),
            ptx_len,
            ptx_sha256,
        }
    }

    /// Compute a content key from the raw PTX source text.
    #[must_use]
    pub fn from_ptx(module_name: &str, ptx_src: &str) -> Self {
        Self {
            module_name: module_name.to_owned(),
            ptx_len: ptx_src.len(),
            ptx_sha256: sha256_bytes(ptx_src.as_bytes()),
        }
    }
}

/// Compute the SHA-256 digest of a byte slice.
#[must_use]
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = sha256_digest(&SHA256, bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

/// Decode XOR-obfuscated binary bytes (e.g. AOT CUBIN ELF containing NUL bytes).
///
/// Mirrors `atlas-kernels/build_codegen.rs::obfuscate_ptx_bytes` (SplitMix64
/// keystream keyed on buffer length) and is its own inverse.
#[must_use]
pub fn decode_obf_bytes(src: &[u8]) -> Vec<u8> {
    let mut s: u64 = 0x9e37_79b9_7f4a_7c15 ^ (src.len() as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    src.iter()
        .map(|&b| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            b ^ (z as u8)
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
struct AotCubinEntry {
    bytes: &'static [u8],
    encoding: AotCubinEncoding,
}

fn aot_cubin_store() -> &'static Mutex<HashMap<AotCubinKey, AotCubinEntry>> {
    static STORE: OnceLock<Mutex<HashMap<AotCubinKey, AotCubinEntry>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register an embedded AOT CUBIN keyed by `(module_name, ptx_len, ptx_sha256)`.
///
/// Stores only the static slice reference and encoding tag — no copy or
/// deobfuscation occurs until [`lookup_aot_cubin`] finds an exact match.
pub fn register_aot_cubin(
    module_name: &'static str,
    ptx_len: usize,
    ptx_sha256: [u8; 32],
    cubin_bytes: &'static [u8],
    encoding: AotCubinEncoding,
) {
    let key = AotCubinKey::from_digest(module_name, ptx_len, ptx_sha256);
    let entry = AotCubinEntry {
        bytes: cubin_bytes,
        encoding,
    };
    let mut map = aot_cubin_store()
        .lock()
        .expect("AOT CUBIN registry lock poisoned");
    map.insert(key, entry);
}

/// Look up a pre-registered AOT CUBIN matching the exact `(module_name, ptx_src)`
/// content digest.
///
/// Returns [`Cow::Borrowed`] for raw CUBINs (zero-copy) and [`Cow::Owned`] for
/// obfuscated CUBINs (decoded on demand into binary bytes). Returns `None` if no
/// CUBIN matches that exact PTX content.
#[must_use]
pub fn lookup_aot_cubin(module_name: &str, ptx_src: &str) -> Option<Cow<'static, [u8]>> {
    let key = AotCubinKey::from_ptx(module_name, ptx_src);
    let entry = {
        let map = aot_cubin_store()
            .lock()
            .expect("AOT CUBIN registry lock poisoned");
        map.get(&key).copied()
    }?;
    match entry.encoding {
        AotCubinEncoding::Raw => Some(Cow::Borrowed(entry.bytes)),
        AotCubinEncoding::Obfuscated => Some(Cow::Owned(decode_obf_bytes(entry.bytes))),
    }
}

/// Validate that `bytes` is a structurally self-contained little-endian ELF64
/// image whose headers, program headers, and section data all lie within
/// `bytes.len()`.
///
/// `cuModuleLoadData` takes only a raw pointer with no length parameter: passing
/// an empty slice (dangling non-null alignment sentinel `0x1`), a non-ELF
/// buffer without a trailing NUL byte, or a truncated ELF with out-of-bounds
/// section/program offsets would trigger out-of-bounds reads in `libcuda.so`.
pub fn validate_elf64_cubin(bytes: &[u8]) -> std::result::Result<(), &'static str> {
    const ELF64_EHDR_SIZE: usize = 64;
    const ELF64_PHDR_MIN_SIZE: usize = 56;
    const ELF64_SHDR_MIN_SIZE: usize = 64;
    const SHT_NOBITS: u32 = 8;

    let read_u16 = |off: usize| -> Option<u16> {
        let slice: [u8; 2] = bytes.get(off..off + 2)?.try_into().ok()?;
        Some(u16::from_le_bytes(slice))
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let slice: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(slice))
    };
    let read_u64 = |off: usize| -> Option<u64> {
        let slice: [u8; 8] = bytes.get(off..off + 8)?.try_into().ok()?;
        Some(u64::from_le_bytes(slice))
    };

    if bytes.len() < ELF64_EHDR_SIZE {
        return Err("CUBIN buffer smaller than 64-byte ELF64 header");
    }
    if bytes[0..4] != [0x7f, b'E', b'L', b'F'] {
        return Err("CUBIN buffer missing ELF magic");
    }
    if bytes[4] != 2 || bytes[5] != 1 || bytes[6] != 1 {
        return Err("CUBIN ELF header is not little-endian ELF64 v1");
    }

    let e_phoff = usize::try_from(read_u64(32).ok_or("truncated e_phoff")?)
        .map_err(|_| "e_phoff exceeds usize")?;
    let e_shoff = usize::try_from(read_u64(40).ok_or("truncated e_shoff")?)
        .map_err(|_| "e_shoff exceeds usize")?;
    let e_ehsize = usize::from(read_u16(52).ok_or("truncated e_ehsize")?);
    let e_phentsize = usize::from(read_u16(54).ok_or("truncated e_phentsize")?);
    let e_phnum = usize::from(read_u16(56).ok_or("truncated e_phnum")?);
    let e_shentsize = usize::from(read_u16(58).ok_or("truncated e_shentsize")?);
    let e_shnum = usize::from(read_u16(60).ok_or("truncated e_shnum")?);
    let e_shstrndx = usize::from(read_u16(62).ok_or("truncated e_shstrndx")?);

    if e_ehsize < ELF64_EHDR_SIZE || e_ehsize > bytes.len() {
        return Err("CUBIN ELF e_ehsize out of bounds");
    }

    if e_phnum > 0 {
        if e_phentsize < ELF64_PHDR_MIN_SIZE {
            return Err("CUBIN ELF e_phentsize smaller than Elf64_Phdr");
        }
        let ph_bytes = e_phentsize
            .checked_mul(e_phnum)
            .ok_or("CUBIN ELF program header table size overflow")?;
        let ph_end = e_phoff
            .checked_add(ph_bytes)
            .ok_or("CUBIN ELF program header table end overflow")?;
        if ph_end > bytes.len() {
            return Err("CUBIN ELF program header table extends past buffer");
        }
        for i in 0..e_phnum {
            let base = e_phoff + i * e_phentsize;
            let p_offset = usize::try_from(read_u64(base + 8).ok_or("truncated p_offset")?)
                .map_err(|_| "p_offset exceeds usize")?;
            let p_filesz = usize::try_from(read_u64(base + 32).ok_or("truncated p_filesz")?)
                .map_err(|_| "p_filesz exceeds usize")?;
            let seg_end = p_offset
                .checked_add(p_filesz)
                .ok_or("CUBIN ELF segment extent overflow")?;
            if seg_end > bytes.len() {
                return Err("CUBIN ELF segment extends past buffer");
            }
        }
    }

    if e_shnum > 0 {
        if e_shentsize < ELF64_SHDR_MIN_SIZE {
            return Err("CUBIN ELF e_shentsize smaller than Elf64_Shdr");
        }
        let sh_bytes = e_shentsize
            .checked_mul(e_shnum)
            .ok_or("CUBIN ELF section header table size overflow")?;
        let sh_end = e_shoff
            .checked_add(sh_bytes)
            .ok_or("CUBIN ELF section header table end overflow")?;
        if sh_end > bytes.len() {
            return Err("CUBIN ELF section header table extends past buffer");
        }
        if e_shstrndx != 0 && e_shstrndx != 0xffff && e_shstrndx >= e_shnum {
            return Err("CUBIN ELF e_shstrndx out of bounds");
        }
        for i in 0..e_shnum {
            let base = e_shoff + i * e_shentsize;
            let sh_type = read_u32(base + 4).ok_or("truncated sh_type")?;
            if sh_type == SHT_NOBITS {
                continue;
            }
            let sh_offset = usize::try_from(read_u64(base + 24).ok_or("truncated sh_offset")?)
                .map_err(|_| "sh_offset exceeds usize")?;
            let sh_size = usize::try_from(read_u64(base + 32).ok_or("truncated sh_size")?)
                .map_err(|_| "sh_size exceeds usize")?;
            let sec_end = sh_offset
                .checked_add(sh_size)
                .ok_or("CUBIN ELF section extent overflow")?;
            if sec_end > bytes.len() {
                return Err("CUBIN ELF section extends past buffer");
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_target_display() {
        let t = KernelTarget::GB10_QWEN3_NVFP4;
        assert_eq!(t.to_string(), "(sm_121, qwen3-next-80b-a3b, nvfp4)");
    }

    #[test]
    fn targets_are_comparable() {
        let a = KernelTarget::GB10_QWEN3_NVFP4;
        let b = KernelTarget {
            arch: "sm_100a",
            model: "llama-70b",
            quant: "fp8",
        };
        assert_ne!(a, b);
        assert_eq!(a, KernelTarget::GB10_QWEN3_NVFP4);
    }

    #[test]
    fn decode_obf_bytes_is_binary_safe_and_self_inverse() {
        let elf_with_nuls: &[u8] = &[
            0x7f, b'E', b'L', b'F', 0x02, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00,
            0xfe, 0x00,
        ];
        let encoded = decode_obf_bytes(elf_with_nuls);
        assert_ne!(encoded.as_slice(), elf_with_nuls);
        assert_eq!(decode_obf_bytes(&encoded).as_slice(), elf_with_nuls);
        assert!(decode_obf_bytes(&[]).is_empty());
    }

    #[test]
    fn aot_cubin_store_raw_and_obfuscated_lookup() {
        const PTX: &str = ".version 8.8\n.target sm_121f\n.address_size 64\n";
        const RAW_CUBIN: &[u8] = &[0x7f, b'E', b'L', b'F', 0x00, 0x01, 0x00, 0x42];

        let sha = sha256_bytes(PTX.as_bytes());
        register_aot_cubin(
            "__test_target_raw",
            PTX.len(),
            sha,
            RAW_CUBIN,
            AotCubinEncoding::Raw,
        );

        let hit = lookup_aot_cubin("__test_target_raw", PTX).expect("expected raw CUBIN hit");
        assert!(matches!(hit, Cow::Borrowed(_)));
        assert_eq!(hit.as_ref(), RAW_CUBIN);

        // Mutating even a single byte of PTX must miss.
        let mutated_ptx = ".version 8.8\n.target sm_121a\n.address_size 64\n";
        assert!(lookup_aot_cubin("__test_target_raw", mutated_ptx).is_none());
        // Different module name with identical PTX must miss.
        assert!(lookup_aot_cubin("__test_target_other", PTX).is_none());

        // Obfuscated binary payload with embedded 0x00 bytes must round-trip cleanly.
        let obf_bytes: &'static [u8] = Box::leak(decode_obf_bytes(RAW_CUBIN).into_boxed_slice());
        register_aot_cubin(
            "__test_target_obf",
            PTX.len(),
            sha,
            obf_bytes,
            AotCubinEncoding::Obfuscated,
        );
        let obf_hit =
            lookup_aot_cubin("__test_target_obf", PTX).expect("expected obfuscated CUBIN hit");
        assert!(matches!(obf_hit, Cow::Owned(_)));
        assert_eq!(obf_hit.as_ref(), RAW_CUBIN);
    }

    #[test]
    fn validate_elf64_cubin_accepts_minimal_valid_and_rejects_malformed() {
        // Empty slice and non-ELF bytes must fail.
        assert!(validate_elf64_cubin(b"").is_err());
        assert!(validate_elf64_cubin(b"AAAA").is_err());
        assert!(validate_elf64_cubin(&[0x7f, b'E', b'L', b'F', 2, 1, 1]).is_err());

        // Minimal 64-byte ELF64 header with no sections/segments passes.
        let mut valid = vec![0u8; 64];
        valid[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
        valid[4] = 2; // ELFCLASS64
        valid[5] = 1; // ELFDATA2LSB
        valid[6] = 1; // EV_CURRENT
        valid[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        assert!(validate_elf64_cubin(&valid).is_ok());

        // Claiming a section table past EOF must fail.
        let mut bad_sh = valid.clone();
        bad_sh[40..48].copy_from_slice(&64u64.to_le_bytes()); // e_shoff
        bad_sh[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        bad_sh[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
        assert!(validate_elf64_cubin(&bad_sh).is_err());

        // Adding a 64-byte section header whose data extends past EOF must fail.
        bad_sh.resize(128, 0);
        bad_sh[64 + 4..64 + 8].copy_from_slice(&1u32.to_le_bytes()); // SHT_PROGBITS
        bad_sh[64 + 24..64 + 32].copy_from_slice(&128u64.to_le_bytes()); // sh_offset
        bad_sh[64 + 32..64 + 40].copy_from_slice(&16u64.to_le_bytes()); // sh_size
        assert!(validate_elf64_cubin(&bad_sh).is_err());

        // SHT_NOBITS with size > 0 at EOF is valid.
        bad_sh[64 + 4..64 + 8].copy_from_slice(&8u32.to_le_bytes()); // SHT_NOBITS
        assert!(validate_elf64_cubin(&bad_sh).is_ok());
    }
}
