// SPDX-License-Identifier: AGPL-3.0-only

//! Workspace-native AWS Kani real-MIR formal verification harnesses for `atlas-core`.
//!
//! Every `#[kani::proof]` harness invokes the verbatim compiled production
//! functions in `crate::*` directly, closing the standalone shadow-model TCB gap:
//! - `crate::dtype::DType` packing & `crate::tensor::TensorRef::checked_size_bytes`
//! - `crate::target::validate_elf64_cubin` & `crate::target::decode_obf_bytes`
//! - `crate::kernel::try_launch_config` (under `--features cuda`)
//! - `crate::tensor::TensorRef::try_new` & `checked_numel`
//! - `crate::config::{CB3_TENSORS, Cb3Tensor, ...}` DeepSeek-V4.1 pack residency math
//! - `crate::config::LoopAdapterConfig::{extra_passes, core_len, pass_conditioning_indices}`

use std::path::PathBuf;

use crate::config::{
    CB3_TENSORS, LoopAdapterConfig, LoopCdMode, LoopCdRef, MAX_HIDDEN_LAYERS, MIN_PACKED_KEEP,
    PACK_EXPERTS, ROUTED_EXPERTS, SERVED_PACKED_KEEP,
};
use crate::dtype::DType;
use crate::target::{decode_obf_bytes, validate_elf64_cubin};
use crate::tensor::TensorRef;

fn any_dtype() -> DType {
    match kani::any::<u8>() % 6 {
        0 => DType::E2M1,
        1 => DType::FP8E4M3,
        2 => DType::FP8E5M2,
        3 => DType::BF16,
        4 => DType::FP16,
        _ => DType::FP32,
    }
}

/// Proves that across all 6 `DType` variants and arbitrary symbolic `numel: usize`:
/// 1. `element_size_bits() * elements_per_u32() == 32` (exact 32-bit packing).
/// 2. `TensorRef::checked_size_bytes()` never panics or overflows and matches exact
///    arbitrary-precision `u128` ceiling byte sizing (`ceil(numel * bits / 8)`).
#[kani::proof]
fn prove_dtype_byte_size_checked_no_overflow() {
    let dtype = any_dtype();
    let elem_bits = dtype.element_size_bits();
    let per_u32 = dtype.elements_per_u32();

    assert!(elem_bits > 0 && elem_bits <= 32);
    assert_eq!(elem_bits * per_u32, 32);

    let numel: usize = kani::any();
    let tensor = TensorRef {
        ptr: 0,
        shape: vec![numel],
        strides: vec![1],
        dtype,
    };

    let got = tensor.checked_size_bytes();
    let exact_bytes = (u128::from(numel as u64) * u128::from(elem_bits as u64)).div_ceil(8);
    if exact_bytes <= u128::from(usize::MAX as u64) {
        assert_eq!(got, Some(exact_bytes as usize));
    } else {
        assert_eq!(got, None);
    }
}

/// Proves that `crate::target::validate_elf64_cubin` never panics, overflows, or reads
/// out of bounds on any truncated slice (`len < 64`) or any arbitrary 64-byte ELF64
/// header buffer (symbolic magic, class/endian/version, `e_ehsize`, `e_phoff`,
/// `e_shoff`, `e_phentsize`, `e_shentsize`, and `e_shstrndx`), and accepts a minimal
/// valid 64-byte ELF64 header (anti-vacuity).
#[kani::proof]
#[kani::unwind(5)]
fn prove_validate_elf64_cubin_panic_free() {
    // 1. Any truncated buffer (< 64 bytes) is rejected without panicking.
    let short_buf: [u8; 63] = kani::any();
    let short_len: usize = kani::any();
    kani::assume(short_len <= 63);
    assert!(validate_elf64_cubin(&short_buf[..short_len]).is_err());

    // 2. Arbitrary 64-byte ELF64 header (PHDR/SHDR segment/section bounds proved below).
    let mut hdr: [u8; 64] = kani::any();
    hdr[56] = 0;
    hdr[57] = 0; // e_phnum = 0
    hdr[60] = 0;
    hdr[61] = 0; // e_shnum = 0

    let res_hdr = validate_elf64_cubin(&hdr);
    if hdr[0] != 0x7f || hdr[1] != b'E' || hdr[2] != b'L' || hdr[3] != b'F' {
        assert!(res_hdr.is_err());
    } else if res_hdr.is_ok() {
        assert_eq!(hdr[4], 2);
        assert_eq!(hdr[5], 1);
        assert_eq!(hdr[6], 1);
        assert_eq!(u16::from_le_bytes([hdr[52], hdr[53]]), 64);
    }

    // 3. Anti-vacuity witness: a minimal valid 64-byte little-endian ELF64 v1 header
    // with `e_ehsize = 64` and zero segments/sections MUST be accepted.
    let mut minimal_valid = [0u8; 64];
    minimal_valid[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    minimal_valid[4] = 2; // ELFCLASS64
    minimal_valid[5] = 1; // ELFDATA2LSB
    minimal_valid[6] = 1; // EV_CURRENT
    minimal_valid[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    assert!(
        validate_elf64_cubin(&minimal_valid).is_ok(),
        "minimal valid 64-byte ELF64 header must be accepted (anti-vacuity)"
    );
}

/// Proves that `crate::target::validate_elf64_cubin` enforces exact checked segment
/// (`p_offset + p_filesz <= len`) and section (`sh_type == SHT_NOBITS || sh_offset + sh_size <= len`)
/// bounds over all 64-bit offsets and sizes (including `u64::MAX` wraparound) on a
/// 128-byte ELF64 CUBIN image without panicking or reading out of bounds.
#[kani::proof]
#[kani::unwind(5)]
fn prove_validate_elf64_cubin_phdr_shdr_bounds() {
    let mut img = [0u8; 128];
    img[0] = 0x7f;
    img[1] = b'E';
    img[2] = b'L';
    img[3] = b'F';
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1; // EV_CURRENT
    img[52] = 64; // e_ehsize = 64

    let test_phdr: bool = kani::any();
    if test_phdr {
        img[32] = 64; // e_phoff = 64
        img[54] = 56; // e_phentsize = 56
        img[56] = 1; // e_phnum = 1
        let p_offset: u64 = kani::any();
        let p_filesz: u64 = kani::any();
        let po = p_offset.to_le_bytes();
        let pf = p_filesz.to_le_bytes();
        img[72] = po[0];
        img[73] = po[1];
        img[74] = po[2];
        img[75] = po[3];
        img[76] = po[4];
        img[77] = po[5];
        img[78] = po[6];
        img[79] = po[7];
        img[96] = pf[0];
        img[97] = pf[1];
        img[98] = pf[2];
        img[99] = pf[3];
        img[100] = pf[4];
        img[101] = pf[5];
        img[102] = pf[6];
        img[103] = pf[7];
        let ok = validate_elf64_cubin(&img).is_ok();
        let expected = p_offset.checked_add(p_filesz).is_some_and(|end| end <= 128);
        assert_eq!(ok, expected);
    } else {
        img[40] = 64; // e_shoff = 64
        img[58] = 64; // e_shentsize = 64
        img[60] = 1; // e_shnum = 1
        let sh_type: u32 = kani::any();
        let sh_offset: u64 = kani::any();
        let sh_size: u64 = kani::any();
        let st = sh_type.to_le_bytes();
        let so = sh_offset.to_le_bytes();
        let ss = sh_size.to_le_bytes();
        img[68] = st[0];
        img[69] = st[1];
        img[70] = st[2];
        img[71] = st[3];
        img[88] = so[0];
        img[89] = so[1];
        img[90] = so[2];
        img[91] = so[3];
        img[92] = so[4];
        img[93] = so[5];
        img[94] = so[6];
        img[95] = so[7];
        img[96] = ss[0];
        img[97] = ss[1];
        img[98] = ss[2];
        img[99] = ss[3];
        img[100] = ss[4];
        img[101] = ss[5];
        img[102] = ss[6];
        img[103] = ss[7];
        let ok = validate_elf64_cubin(&img).is_ok();
        let expected = sh_type == 8 || sh_offset.checked_add(sh_size).is_some_and(|end| end <= 128);
        assert_eq!(ok, expected);
    }
}

/// Proves that `crate::kernel::try_launch_config(n, block_size)` never divides by zero
/// or panics over all `(u32, u32)` pairs, rejects `block_size == 0`, and when `Ok(cfg)`
/// produces the tightest 1D grid covering all `n` elements (`grid * block >= n`).
#[cfg(feature = "cuda")]
#[kani::proof]
fn prove_kernel_try_launch_config_nonzero_block() {
    // 1. Zero block size MUST always be rejected for arbitrary `n: u32`.
    let n_any: u32 = kani::any();
    assert!(crate::kernel::try_launch_config(n_any, 0).is_err());

    // 2. Full `(u32, u32)` panic-freedom and exact `is_ok() == (block_size > 0)`.
    let any_bs: u32 = kani::any();
    let any_res = crate::kernel::try_launch_config(n_any, any_bs);
    assert_eq!(any_res.is_ok(), any_bs > 0);
    if let Ok(cfg) = any_res {
        assert_eq!(cfg.block_dim, (any_bs, 1, 1));
        assert_eq!(cfg.grid_dim.1, 1);
        assert_eq!(cfg.grid_dim.2, 1);
        assert_eq!(cfg.shared_mem_bytes, 0);
    }

    // 3. Exact tight grid coverage across all standard CUDA warp/block sizes on full `u32`.
    let block_size: u32 = match kani::any::<u8>() % 7 {
        0 => 1,
        1 => 32,
        2 => 64,
        3 => 128,
        4 => 256,
        5 => 512,
        _ => 1024,
    };
    let cfg = crate::kernel::try_launch_config(n_any, block_size)
        .expect("standard CUDA block_size > 0 must succeed");
    assert!(u64::from(cfg.grid_dim.0) * u64::from(block_size) >= u64::from(n_any));
    if n_any == 0 {
        assert_eq!(cfg.grid_dim.0, 0);
    } else {
        assert!(cfg.grid_dim.0 >= 1);
        assert!(u64::from(cfg.grid_dim.0 - 1) * u64::from(block_size) < u64::from(n_any));
    }

    // 4. Exact tight grid coverage for arbitrary non-power-of-two block sizes on bounded `n`.
    let n_small: u32 = kani::any();
    let bs_small: u32 = kani::any();
    kani::assume(n_small <= 1024 && (1..=256).contains(&bs_small));
    let cfg2 = crate::kernel::try_launch_config(n_small, bs_small)
        .expect("nonzero block_size must succeed");
    assert!(u64::from(cfg2.grid_dim.0) * u64::from(bs_small) >= u64::from(n_small));
    if n_small > 0 {
        assert!(u64::from(cfg2.grid_dim.0 - 1) * u64::from(bs_small) < u64::from(n_small));
    } else {
        assert_eq!(cfg2.grid_dim.0, 0);
    }
}

/// Proves that `TensorRef::try_new` and `TensorRef::checked_numel` never panic or
/// overflow for arbitrary `usize` dimensions across 0D, 2D, and 3D shapes, enforce
/// exact row-major contiguous stride invariants, and reject overflowing suffix strides
/// (including zero-element stride overflows such as `[0, usize::MAX / 2, 4]`).
#[kani::proof]
#[kani::unwind(5)]
fn prove_tensor_ref_try_new_checked() {
    let ptr: u64 = kani::any();
    let dtype = any_dtype();

    // 1. 0D scalar tensor always succeeds with numel == 1.
    let t0 = TensorRef::try_new(ptr, Vec::new(), dtype).expect("0D tensor always succeeds");
    assert_eq!(t0.ndim(), 0);
    assert_eq!(t0.checked_numel(), Some(1));

    // 2. Full `usize` panic-freedom + stride boundary invariants on 3D `try_new`.
    let d0: usize = kani::any();
    let d1: usize = kani::any();
    let d2: usize = kani::any();
    if let Some(t3) = TensorRef::try_new(ptr, vec![d0, d1, d2], dtype) {
        assert_eq!(t3.ndim(), 3);
        assert_eq!(t3.strides.len(), 3);
        assert_eq!(t3.strides[2], 1);
        assert_eq!(t3.strides[1], d2);
        if d1 == 0 || d2 == 0 {
            assert_eq!(t3.strides[0], 0);
        } else if d1 == 1 {
            assert_eq!(t3.strides[0], d2);
        } else if d2 == 1 {
            assert_eq!(t3.strides[0], d1);
        }
    }

    // 3. Exact overflow rejection witnesses (including zero-element stride overflow).
    assert!(TensorRef::try_new(ptr, vec![0, usize::MAX / 2, 4], dtype).is_none());
    assert!(TensorRef::try_new(ptr, vec![1, usize::MAX, 2], dtype).is_none());
    let overflow_2d =
        TensorRef::try_new(ptr, vec![usize::MAX / 2, 4], dtype).expect("2D strides never overflow");
    assert_eq!(overflow_2d.checked_numel(), None);
}

/// Proves that the real DeepSeek-V4.1 CB3 split-tensor geometry (`CB3_TENSORS`) sums
/// to `14_454_784` bytes/expert without overflow, every individual tensor is strictly
/// smaller than the sum (split layout), and residency sizing over all valid layer counts
/// (`1..=MAX_HIDDEN_LAYERS`) and `packed_keep` (`MIN_PACKED_KEEP..=PACK_EXPERTS`) never
/// overflows `u64` and strictly obeys `resident <= full_pack < routed_384`.
#[kani::proof]
#[kani::unwind(14)]
fn prove_deepseek_v41_pack_resident_bytes_checked() {
    let mut bytes_per_expert: u64 = 0;
    for tensor in CB3_TENSORS {
        let (rows, bytes_per_row) = tensor.shape();
        assert!(rows > 0 && bytes_per_row > 0);
        let prod = rows
            .checked_mul(bytes_per_row)
            .expect("CB3 tensor shape must not overflow");
        let t_bytes = tensor.bytes_per_expert();
        assert_eq!(t_bytes, prod as u64);
        bytes_per_expert = bytes_per_expert
            .checked_add(t_bytes)
            .expect("CB3 tensor sum must not overflow u64");
    }
    assert_eq!(bytes_per_expert, 14_454_784);
    for tensor in CB3_TENSORS {
        assert!(tensor.bytes_per_expert() < bytes_per_expert);
    }

    let layers: usize = kani::any();
    let packed_keep: usize = kani::any();
    kani::assume((1..=MAX_HIDDEN_LAYERS).contains(&layers));
    kani::assume((MIN_PACKED_KEEP..=PACK_EXPERTS).contains(&packed_keep));

    let per_keep = (layers as u64)
        .checked_mul(bytes_per_expert)
        .expect("per-keep residency bytes must not overflow u64");
    let resident = (packed_keep as u64)
        .checked_mul(per_keep)
        .expect("packed_keep residency bytes must not overflow u64");
    let full_pack = (PACK_EXPERTS as u64)
        .checked_mul(per_keep)
        .expect("full-pack residency bytes must not overflow u64");
    let routed = (ROUTED_EXPERTS as u64)
        .checked_mul(per_keep)
        .expect("full routed residency bytes must not overflow u64");

    assert!(resident <= full_pack);
    assert!(full_pack < routed);
    if packed_keep == SERVED_PACKED_KEEP {
        assert!(resident < full_pack);
    }
}

/// Proves that `LoopAdapterConfig::{extra_passes, core_len, pass_conditioning_indices}`
/// never panics or underflows for any valid configuration (`core_start < core_end`,
/// `loop_passes in 2..=8`, `pass in 1..loop_passes`) and preserves exact symmetric pass
/// conditioning index bounds (`p_idx + rem_idx == loop_passes - 2`).
#[kani::proof]
fn prove_loop_adapter_pass_conditioning_checked() {
    let core_start: usize = kani::any();
    let core_end: usize = kani::any();
    let loop_passes: usize = kani::any();
    let pass: usize = kani::any();

    kani::assume(core_start < core_end && core_end <= MAX_HIDDEN_LAYERS);
    kani::assume((2..=8).contains(&loop_passes));
    kani::assume(pass >= 1 && pass < loop_passes);

    let cfg = LoopAdapterConfig {
        safetensors_path: PathBuf::new(),
        metadata_path: PathBuf::new(),
        core_start,
        core_end,
        loop_passes,
        max_passes: 8,
        mixer_rank: 128,
        entry_rank: 128,
        lora_rank: 16,
        lora_alpha: 32.0,
        coda_lora_layers: 0,
        per_pass_conditioning: true,
        enable_dflash_bridges: false,
        dflash_tap_layers: Vec::new(),
        loop_cd_weight: 0.0,
        loop_cd_mode: LoopCdMode::Hidden,
        loop_cd_ref: LoopCdRef::Prev,
        loop_cd_rms_match: true,
        loop_cd_thinking: true,
    };

    let extra = cfg.extra_passes();
    assert_eq!(extra, loop_passes - 1);
    assert_eq!(cfg.core_len(), core_end - core_start);
    assert!(cfg.core_len() >= 1);

    let (p_idx, rem_idx) = cfg.pass_conditioning_indices(pass);
    assert!(p_idx < extra);
    assert!(rem_idx < extra);
    assert_eq!(p_idx + rem_idx, loop_passes - 2);
}

/// Proves that `crate::target::decode_obf_bytes` is a length-preserving, panic-free
/// self-inverse involution (`decode(decode(x)) == x`) for bounded byte buffers.
#[kani::proof]
#[kani::unwind(4)]
fn prove_decode_obf_bytes_self_inverse() {
    assert!(decode_obf_bytes(&[]).is_empty());

    let raw: [u8; 2] = kani::any();
    let encoded = decode_obf_bytes(&raw);
    assert_eq!(encoded.len(), raw.len());
    let roundtrip = decode_obf_bytes(&encoded);
    assert_eq!(roundtrip.as_slice(), &raw);
}
