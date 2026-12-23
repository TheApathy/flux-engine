// SPDX-License-Identifier: AGPL-3.0-only

//! Live GB10 (`sm_121a`) parity tests for `qwen3.8-flash-next/nvfp4/qwen4_qtip_moe.cu`
//! (`H = 2560, I = 640, E = 512, TOP_K = 10`).
//!
//! Verifies all execution paths against an independent host FP32 reference
//! decoded directly from the packed HYB-2048 weights (`W13_q`, `W2_q`), with
//! non-zero high expert indices (`e = 300, 301 > 256`), distinct inputs per
//! token across all 160 K-blocks, and non-zero `off_base` / `exp_slots` / `exp_wts`:
//!   1. `had64_prerot_k2048` + `stage1_b{6,8}_m8` / `stage2_b{6,8}_m8` (`cnt == 1`
//!      single-token warp-dot and `cnt == 2` distinct-token Tensor Core `mma.m16n8k16`)
//!      including warp-isolation probes (`kwid = 1`, `kwid = 3` K-groups `136..159`);
//!   2. End-to-end routed 10-slot pipeline (`M = 2, TOP_K = 10`):
//!      `prerot_and_buckets` -> `stage1` / `stage2` (mixing `cnt == 1` on `e = {0,1,300,301}`
//!      and `cnt == 2` on `e = {2..9}` with non-null `exp_slots`/`exp_wts`) ->
//!      `reduce_slots8_bf16` and `reduce_slots8_blend_bf16` (sigmoid-gated shared blend);
//!   3. `stage1_b{6,8}_m16` / `stage2_b{6,8}_m16` (`rows = 10`, verifying every row);
//!   4. `stage1_pf64_8w_b{6,8}` / `stage2_pf64_8w_b{6,8}` (`rows = 65`, spanning two
//!      `MoePfTile` tiles `c0 = 0` [64 rows] and `c0 = 64` [1 tail row]).
//!
//! Set `QTIP_STAGE1_PARITY_PTX=/path/to/qwen4_qtip_moe.ptx` to substitute a
//! compiled PTX module (e.g. a broken pre-fix mutant) and confirm the test fails.

#![cfg(all(feature = "cuda", target_os = "linux"))]

use half::{bf16, f16};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

const H_DIM: usize = 2560;
const H_H2: usize = H_DIM / 2; // 1280
const I_DIM: usize = 640;
const N_BLKS_S1: usize = I_DIM / 16; // 40
const K_BLKS_S1: usize = H_DIM / 16; // 160
const G_DOWN_S2: usize = I_DIM / 16; // 40
const H_32: usize = H_DIM / 32; // 80
const NUM_EXPERTS: usize = 512;
const TOP_K: usize = 10;
/// Allocate experts `0..ALLOC_EXPERTS` so `e = 300, 301` (`> 256`, exceeding 35B's `E = 256`)
/// are exercised directly in `e * n_blks * 160`, `e * 80 * 40`, and `e * 2560`.
const ALLOC_EXPERTS: usize = 302;
const HIGH_EXP_A: usize = 300;
const HIGH_EXP_B: usize = 301;

const REPLACEMENT_PTX_ENV: &str = "QTIP_STAGE1_PARITY_PTX";

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn next_u32(&mut self) -> u32 {
        (self.next() >> 16) as u32
    }

    fn signed_unit(&mut self) -> f32 {
        let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        u * 2.0 - 1.0
    }
}

const fn qtip_hash16(s: u32) -> u32 {
    let mut h = (s & 0xFFFF)
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(0x85EB_CA6B);
    h ^= h >> 16;
    h.wrapping_mul(0xC2B2_AE35)
}

fn qtip_decode_hyb2048_pair(win: u32, lut256: &[u32; 256]) -> (f32, f32) {
    let h = qtip_hash16(win);
    let mut w = lut256[((h >> 23) & 0xFF) as usize];
    if (h & 0x0040_0000) != 0 {
        w = w.rotate_left(16);
    }
    w ^= h & 0x8000_8000;
    let lo = f16::from_bits((w & 0xFFFF) as u16).to_f32();
    let hi = f16::from_bits((w >> 16) as u16).to_f32();
    (lo, hi)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Exact Sylvester Walsh-Hadamard transform of length 64 (`1 / sqrt(64) = 0.125`),
/// matching `qtip_had64_warp` in `qwen4_qtip_moe.cu`.
fn had64_inplace(v: &mut [f32; 64]) {
    let mut step = 32usize;
    while step >= 1 {
        let mut base = 0usize;
        while base < 64 {
            for j in 0..step {
                let a = v[base + j];
                let b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
            base += step * 2;
        }
        step >>= 1;
    }
    for x in v.iter_mut() {
        *x *= 0.125;
    }
}

/// Extracts 16-element decoded row `r` (`0..16`) from one packed QTIP tile
/// (`4 * bits_x2` `u32` words), matching `qtip_dot_row16_f32` / `qtip_store_row16_sW`.
fn decode_qtip_tile_row16(
    tile_u32: &[u32],
    r: usize,
    bits_x2: usize,
    lut256: &[u32; 256],
) -> [f32; 16] {
    let words = 4 * bits_x2;
    assert_eq!(tile_u32.len(), words);
    let start_bit = ((8 * r + 1) * bits_x2) as i32 - 16;
    let widx = start_bit >> 5;
    let bsh = (start_bit & 31) as u32;
    let get_w = |idx: i32| -> u32 {
        if idx >= 0 && (idx as usize) < words {
            tile_u32[idx as usize]
        } else {
            0
        }
    };
    let w0 = get_w(widx);
    let w1 = get_w(widx + 1);
    let w2 = get_w(widx + 2);
    let w3 = get_w(widx + 3);
    let funnel_r = |lo: u32, hi: u32, sh: u32| -> u32 {
        if sh == 0 {
            lo
        } else {
            (lo >> sh) | (hi << (32 - sh))
        }
    };
    let lo32 = funnel_r(w0, w1, bsh);
    let hi32 = funnel_r(w1, w2, bsh);
    let ex32 = if bits_x2 >= 7 {
        funnel_r(w2, w3, bsh)
    } else {
        0
    };

    let mut out = [0.0_f32; 16];
    for j in 0..8 {
        let bit_off = (j * bits_x2) as u32;
        let win = if bit_off == 0 {
            lo32 & 0xFFFF
        } else if bit_off < 32 {
            funnel_r(lo32, hi32, bit_off) & 0xFFFF
        } else if bit_off < 64 {
            if bits_x2 >= 7 {
                funnel_r(hi32, ex32, bit_off - 32) & 0xFFFF
            } else {
                (hi32 >> (bit_off - 32)) & 0xFFFF
            }
        } else {
            (ex32 >> (bit_off - 64)) & 0xFFFF
        };
        let (a, b) = qtip_decode_hyb2048_pair(win, lut256);
        out[2 * j] = a;
        out[2 * j + 1] = b;
    }
    out
}

/// Host reference for `had64_prerot_row_k2048` on a single `H = 2560` BF16 token row.
fn host_had64_prerot(x_bf16: &[u16; H_DIM]) -> (Vec<u32>, f32) {
    let mut hv = [0.0_f32; H_DIM];
    let mut am = 0.0_f32;
    for blk in 0..(H_DIM / 64) {
        let mut chunk = [0.0_f32; 64];
        for i in 0..64 {
            chunk[i] = bf16::from_bits(x_bf16[blk * 64 + i]).to_f32();
        }
        had64_inplace(&mut chunk);
        for i in 0..64 {
            hv[blk * 64 + i] = chunk[i];
            am = am.max(chunk[i].abs());
        }
    }
    let sc = (am / 512.0).max(1e-6);
    let inv = 1.0 / sc;
    let mut out_h2 = Vec::with_capacity(H_H2);
    for p in 0..H_H2 {
        let a = f16::from_f32(hv[2 * p] * inv).to_bits();
        let b = f16::from_f32(hv[2 * p + 1] * inv).to_bits();
        out_h2.push(u32::from(a) | (u32::from(b) << 16));
    }
    (out_h2, sc)
}

/// Host FP32 reference for Stage 1 (`W13` + SwiGLU) for one expert's packed slice.
fn host_stage1_ref(
    x_had_h2: &[u32],
    x_sc: f32,
    w13_q_u32: &[u32],
    w13_rs: &[u16],
    lut256: &[u32; 256],
    bits_x2: usize,
) -> Vec<f32> {
    assert_eq!(x_had_h2.len(), H_H2);
    let mut x_f32 = [0.0_f32; H_DIM];
    for p in 0..H_H2 {
        let packed = x_had_h2[p];
        x_f32[2 * p] = f16::from_bits((packed & 0xFFFF) as u16).to_f32();
        x_f32[2 * p + 1] = f16::from_bits((packed >> 16) as u16).to_f32();
    }

    let words_tile = 4 * bits_x2;
    let words_pair = 2 * words_tile;
    let mut inter = vec![0.0_f32; I_DIM];

    for n_blk in 0..N_BLKS_S1 {
        let rs_base = n_blk * 32;
        for r in 0..16 {
            let mut g_acc = 0.0_f32;
            let mut u_acc = 0.0_f32;
            for k_grp in 0..K_BLKS_S1 {
                let pair_off = (n_blk * K_BLKS_S1 + k_grp) * words_pair;
                let w_g = decode_qtip_tile_row16(
                    &w13_q_u32[pair_off..pair_off + words_tile],
                    r,
                    bits_x2,
                    lut256,
                );
                let w_u = decode_qtip_tile_row16(
                    &w13_q_u32[pair_off + words_tile..pair_off + words_pair],
                    r,
                    bits_x2,
                    lut256,
                );
                let x_slice = &x_f32[k_grp * 16..(k_grp + 1) * 16];
                for j in 0..16 {
                    g_acc += w_g[j] * x_slice[j];
                    u_acc += w_u[j] * x_slice[j];
                }
            }
            let rs_g = f16::from_bits(w13_rs[rs_base + r]).to_f32();
            let rs_u = f16::from_bits(w13_rs[rs_base + 16 + r]).to_f32();
            inter[n_blk * 16 + r] = silu(g_acc * rs_g * x_sc) * (u_acc * rs_u * x_sc);
        }
    }
    inter
}

/// Host FP32 reference for Stage 2 (`Had-64` on `inter` + `W2`) for one expert's packed slice.
fn host_stage2_ref(
    inter: &[f32],
    w2_q_u32: &[u32],
    w2_rs: &[u16],
    lut256: &[u32; 256],
    bits_x2: usize,
    exp_wt: f32,
) -> Vec<f32> {
    assert_eq!(inter.len(), I_DIM);
    let amax = inter.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let sc = (amax / 256.0).max(1e-6);
    let inv = 1.0 / sc;

    let mut inter_had = [0.0_f32; I_DIM];
    for hb in 0..(I_DIM / 64) {
        let mut chunk = [0.0_f32; 64];
        chunk.copy_from_slice(&inter[hb * 64..(hb + 1) * 64]);
        had64_inplace(&mut chunk);
        for i in 0..64 {
            inter_had[hb * 64 + i] = f16::from_f32(chunk[i] * inv).to_f32();
        }
    }

    let words_tile = 4 * bits_x2;
    let words_pair = 2 * words_tile;
    let mut out = vec![0.0_f32; H_DIM];

    for h_blk in 0..H_32 {
        for tile_half in 0..2 {
            for r in 0..16 {
                let h = h_blk * 32 + tile_half * 16 + r;
                let mut acc = 0.0_f32;
                for g in 0..G_DOWN_S2 {
                    let pair_off = (h_blk * G_DOWN_S2 + g) * words_pair;
                    let tile_off = pair_off + tile_half * words_tile;
                    let w = decode_qtip_tile_row16(
                        &w2_q_u32[tile_off..tile_off + words_tile],
                        r,
                        bits_x2,
                        lut256,
                    );
                    let x_slice = &inter_had[g * 16..(g + 1) * 16];
                    for j in 0..16 {
                        acc += w[j] * x_slice[j];
                    }
                }
                let row_sc = f16::from_bits(w2_rs[h]).to_f32();
                out[h] = bf16::from_f32(acc * exp_wt * row_sc * sc).to_f32();
            }
        }
    }
    out
}

fn to_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    // SAFETY: `T` is plain numeric POD (`u16`, `u32`, `i32`, `f32`), contiguous in memory.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

fn upload_pod<T: Copy>(gpu: &AtlasCudaBackend, data: &[T]) -> DevicePtr {
    let bytes = to_bytes(data);
    let ptr = gpu.alloc(bytes.len().max(16)).expect("gpu alloc failed");
    gpu.copy_h2d(bytes, ptr).expect("gpu h2d failed");
    ptr
}

fn download_f32(gpu: &AtlasCudaBackend, ptr: DevicePtr, len: usize) -> Vec<f32> {
    let mut raw = vec![0u8; len * 4];
    gpu.copy_d2h(ptr, &mut raw).expect("gpu d2h f32 failed");
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn download_u32(gpu: &AtlasCudaBackend, ptr: DevicePtr, len: usize) -> Vec<u32> {
    let mut raw = vec![0u8; len * 4];
    gpu.copy_d2h(ptr, &mut raw).expect("gpu d2h u32 failed");
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn download_bf16_as_f32(gpu: &AtlasCudaBackend, ptr: DevicePtr, len: usize) -> Vec<f32> {
    let mut raw = vec![0u8; len * 2];
    gpu.copy_d2h(ptr, &mut raw).expect("gpu d2h bf16 failed");
    raw.chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

struct QtipHarness {
    gpu: AtlasCudaBackend,
    stream: u64,
    had64_prerot: KernelHandle,
    prerot_and_buckets: KernelHandle,
    reduce_slots8_bf16: KernelHandle,
    reduce_slots8_blend_bf16: KernelHandle,
}

impl QtipHarness {
    fn new() -> Self {
        let ptx_set =
            atlas_kernels::ptx_for_model("qwen3.8-flash-next").expect("qwen3.8-flash-next PTX");
        let mut modules = ptx_set.modules.clone();
        if let Some(path) = std::env::var_os(REPLACEMENT_PTX_ENV) {
            eprintln!(
                "QTIP_STAGE1_PARITY_PTX override: {}",
                path.to_string_lossy()
            );
            let replacement: &'static str = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed reading replacement PTX {path:?}: {e}"))
                .leak();
            let entry = modules
                .iter_mut()
                .find(|m| m.0 == "qwen4_qtip_moe")
                .expect("qwen4_qtip_moe module missing from qwen3.8-flash-next");
            entry.1 = replacement;
        }
        let gpu = AtlasCudaBackend::new(0, &modules).expect("CUDA init failed");
        let stream = gpu.default_stream();
        let k = |name: &str| {
            gpu.kernel("qwen4_qtip_moe", name)
                .unwrap_or_else(|e| panic!("missing kernel {name}: {e}"))
        };
        Self {
            had64_prerot: k("qwen4_qtip_had64_prerot_k2048"),
            prerot_and_buckets: k("qwen4_qtip_prerot_and_buckets"),
            reduce_slots8_bf16: k("qwen4_qtip_reduce_slots8_bf16"),
            reduce_slots8_blend_bf16: k("qwen4_qtip_reduce_slots8_blend_bf16"),
            gpu,
            stream,
        }
    }

    fn kernel(&self, name: &str) -> KernelHandle {
        self.gpu
            .kernel("qwen4_qtip_moe", name)
            .unwrap_or_else(|e| panic!("missing kernel {name}: {e}"))
    }
}

/// Device-resident expert bank covering `0..ALLOC_EXPERTS` with populated random weights on
/// `ACTIVE_SET = {0..10, 300, 301}` so every high-expert offset (`e > 256`) is exercised.
struct ExpertBank {
    w13_q_stride_u32: usize,
    w13_rs_stride: usize,
    w2_q_stride_u32: usize,
    w2_rs_stride: usize,
    w13_q_host: Vec<(usize, Vec<u32>)>,
    w13_rs_host: Vec<(usize, Vec<u16>)>,
    w2_q_host: Vec<(usize, Vec<u32>)>,
    w2_rs_host: Vec<(usize, Vec<u16>)>,
    d_w13_q: DevicePtr,
    d_w13_rs: DevicePtr,
    d_w2_q: DevicePtr,
    d_w2_rs: DevicePtr,
}

impl ExpertBank {
    fn new(
        gpu: &AtlasCudaBackend,
        bits_x2: usize,
        active_experts: &[usize],
        rng: &mut Rng,
    ) -> Self {
        let words_pair = 8 * bits_x2;
        let w13_q_stride_u32 = N_BLKS_S1 * K_BLKS_S1 * words_pair;
        let w13_rs_stride = N_BLKS_S1 * 32;
        let w2_q_stride_u32 = H_32 * G_DOWN_S2 * words_pair;
        let w2_rs_stride = H_DIM;

        let d_w13_q = gpu
            .alloc(ALLOC_EXPERTS * w13_q_stride_u32 * 4)
            .expect("alloc d_w13_q bank");
        let d_w13_rs = gpu
            .alloc(ALLOC_EXPERTS * w13_rs_stride * 2)
            .expect("alloc d_w13_rs bank");
        let d_w2_q = gpu
            .alloc(ALLOC_EXPERTS * w2_q_stride_u32 * 4)
            .expect("alloc d_w2_q bank");
        let d_w2_rs = gpu
            .alloc(ALLOC_EXPERTS * w2_rs_stride * 2)
            .expect("alloc d_w2_rs bank");

        let mut w13_q_host = Vec::with_capacity(active_experts.len());
        let mut w13_rs_host = Vec::with_capacity(active_experts.len());
        let mut w2_q_host = Vec::with_capacity(active_experts.len());
        let mut w2_rs_host = Vec::with_capacity(active_experts.len());

        for &e in active_experts {
            assert!(e < ALLOC_EXPERTS);
            let w13_q: Vec<u32> = (0..w13_q_stride_u32).map(|_| rng.next_u32()).collect();
            let w13_rs: Vec<u16> = (0..w13_rs_stride)
                .map(|_| f16::from_f32(0.05 + 0.04 * rng.signed_unit().abs()).to_bits())
                .collect();
            let w2_q: Vec<u32> = (0..w2_q_stride_u32).map(|_| rng.next_u32()).collect();
            let w2_rs: Vec<u16> = (0..w2_rs_stride)
                .map(|_| f16::from_f32(0.07 + 0.04 * rng.signed_unit().abs()).to_bits())
                .collect();

            gpu.copy_h2d(to_bytes(&w13_q), d_w13_q.offset(e * w13_q_stride_u32 * 4))
                .expect("upload expert w13_q");
            gpu.copy_h2d(to_bytes(&w13_rs), d_w13_rs.offset(e * w13_rs_stride * 2))
                .expect("upload expert w13_rs");
            gpu.copy_h2d(to_bytes(&w2_q), d_w2_q.offset(e * w2_q_stride_u32 * 4))
                .expect("upload expert w2_q");
            gpu.copy_h2d(to_bytes(&w2_rs), d_w2_rs.offset(e * w2_rs_stride * 2))
                .expect("upload expert w2_rs");

            w13_q_host.push((e, w13_q));
            w13_rs_host.push((e, w13_rs));
            w2_q_host.push((e, w2_q));
            w2_rs_host.push((e, w2_rs));
        }

        Self {
            w13_q_stride_u32,
            w13_rs_stride,
            w2_q_stride_u32,
            w2_rs_stride,
            w13_q_host,
            w13_rs_host,
            w2_q_host,
            w2_rs_host,
            d_w13_q,
            d_w13_rs,
            d_w2_q,
            d_w2_rs,
        }
    }

    fn expert(&self, e: usize) -> (&[u32], &[u16], &[u32], &[u16]) {
        let idx = self
            .w13_q_host
            .iter()
            .position(|(id, _)| *id == e)
            .unwrap_or_else(|| panic!("expert {e} not populated"));
        let _ = (
            self.w13_q_stride_u32,
            self.w13_rs_stride,
            self.w2_q_stride_u32,
            self.w2_rs_stride,
        );
        (
            &self.w13_q_host[idx].1,
            &self.w13_rs_host[idx].1,
            &self.w2_q_host[idx].1,
            &self.w2_rs_host[idx].1,
        )
    }

    fn free(self, gpu: &AtlasCudaBackend) {
        gpu.free(self.d_w13_q).unwrap();
        gpu.free(self.d_w13_rs).unwrap();
        gpu.free(self.d_w2_q).unwrap();
        gpu.free(self.d_w2_rs).unwrap();
    }
}

fn make_lut256(rng: &mut Rng) -> [u32; 256] {
    let mut lut = [0u32; 256];
    for slot in &mut lut {
        let m0 = 0.05 + 0.40 * ((rng.next() >> 40) as f32 / (1u64 << 24) as f32);
        let m1 = 0.05 + 0.40 * ((rng.next() >> 40) as f32 / (1u64 << 24) as f32);
        *slot =
            u32::from(f16::from_f32(m0).to_bits()) | (u32::from(f16::from_f32(m1).to_bits()) << 16);
    }
    lut
}

fn make_distinct_bf16_row(rng: &mut Rng, tag: usize) -> [u16; H_DIM] {
    let mut row = [0u16; H_DIM];
    for (i, slot) in row.iter_mut().enumerate() {
        let k_blk = i / 16;
        let phase = ((k_blk + tag * 7) % 5) as f32 - 2.0;
        let amp = 0.20 + 0.012 * (k_blk as f32) * if ((k_blk + tag) & 1) == 0 { 1.0 } else { -1.0 };
        *slot = bf16::from_f32(amp * rng.signed_unit() + 0.05 * phase).to_bits();
    }
    row
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0_f32;
    let mut max_ref = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value: got={x}, ref={y}"
        );
        max_abs = max_abs.max((x - y).abs());
        max_ref = max_ref.max(y.abs());
    }
    (max_abs, max_ref)
}

#[test]
#[ignore = "requires live GB10 sm_121a GPU; run via reaper_guard.sh gpu with --ignored"]
fn qwen38_flashnext_qtip_full_parity_vs_host_ref() {
    let h = QtipHarness::new();
    let mut rng = Rng(0x517C_C1B7_2722_0A95);
    let lut256 = make_lut256(&mut rng);
    let d_lut = upload_pod(&h.gpu, &lut256);

    let active_experts: Vec<usize> = (0..10).chain([HIGH_EXP_A, HIGH_EXP_B]).collect();

    for bits_x2 in [6usize, 8usize] {
        let bank = ExpertBank::new(&h.gpu, bits_x2, &active_experts, &mut rng);

        let k_s1_m8 = h.kernel(&format!("qwen4_qtip_stage1_b{bits_x2}_m8"));
        let k_s2_m8 = h.kernel(&format!("qwen4_qtip_stage2_b{bits_x2}_m8"));
        let k_s1_m16 = h.kernel(&format!("qwen4_qtip_stage1_b{bits_x2}_m16"));
        let k_s2_m16 = h.kernel(&format!("qwen4_qtip_stage2_b{bits_x2}_m16"));
        let k_pf1 = h.kernel(&format!("qwen4_qtip_stage1_pf64_8w_b{bits_x2}"));
        let k_pf2 = h.kernel(&format!("qwen4_qtip_stage2_pf64_8w_b{bits_x2}"));

        // ------------------------------------------------------------------
        // 1. Warp-isolation & high-expert (`e = 300 > 256`, `off_base = 3`)
        //    `cnt == 1` vs `cnt == 2` (2 DISTINCT tokens!) vs host reference.
        // ------------------------------------------------------------------
        let x0_bf16 = make_distinct_bf16_row(&mut rng, 0);
        let x1_bf16 = make_distinct_bf16_row(&mut rng, 1);
        let (ref_h2_0, ref_sc_0) = host_had64_prerot(&x0_bf16);
        let (ref_h2_1, ref_sc_1) = host_had64_prerot(&x1_bf16);

        let mut two_bf16 = Vec::with_capacity(2 * H_DIM);
        two_bf16.extend_from_slice(&x0_bf16);
        two_bf16.extend_from_slice(&x1_bf16);
        let d_two_bf16 = upload_pod(&h.gpu, &two_bf16);
        let d_two_h2 = h.gpu.alloc(2 * H_H2 * 4).unwrap();
        let d_two_sc = h.gpu.alloc(2 * 4).unwrap();
        KernelLaunch::new(&h.gpu, h.had64_prerot)
            .grid([2, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(d_two_bf16)
            .arg_ptr(d_two_h2)
            .arg_ptr(d_two_sc)
            .arg_i32(2)
            .launch(h.stream)
            .expect("had64_prerot 2-row launch");
        h.gpu.synchronize(h.stream).unwrap();
        let got_two_h2 = download_u32(&h.gpu, d_two_h2, 2 * H_H2);
        let got_two_sc = download_f32(&h.gpu, d_two_sc, 2);
        assert!(
            (got_two_sc[0] - ref_sc_0).abs() <= 1e-4 * ref_sc_0.max(1.0)
                && (got_two_sc[1] - ref_sc_1).abs() <= 1e-4 * ref_sc_1.max(1.0),
            "had64_prerot 2-row scale mismatch: got={got_two_sc:?}, ref=[{ref_sc_0}, {ref_sc_1}]"
        );
        for (row_idx, (got, expected)) in [
            (&got_two_h2[..H_H2], &ref_h2_0[..]),
            (&got_two_h2[H_H2..], &ref_h2_1[..]),
        ]
        .into_iter()
        .enumerate()
        {
            let mut max_err = 0.0_f32;
            for (&g, &r) in got.iter().zip(expected.iter()) {
                let g0 = f16::from_bits((g & 0xFFFF) as u16).to_f32();
                let g1 = f16::from_bits((g >> 16) as u16).to_f32();
                let r0 = f16::from_bits((r & 0xFFFF) as u16).to_f32();
                let r1 = f16::from_bits((r >> 16) as u16).to_f32();
                max_err = max_err.max((g0 - r0).abs()).max((g1 - r1).abs());
            }
            assert!(
                max_err <= 0.05,
                "had64_prerot row {row_idx} mismatch: max_err={max_err}"
            );
        }
        h.gpu.free(d_two_bf16).unwrap();
        h.gpu.free(d_two_h2).unwrap();
        h.gpu.free(d_two_sc).unwrap();

        // Warp-3 tail probe (K-groups 136..159 -> half2 1088..1280, dropped by old `kwid*32`).
        let mut warp3_tail_h2 = vec![0u32; H_H2];
        for slot in &mut warp3_tail_h2[1088..1280] {
            let a = f16::from_f32(2.0 * rng.signed_unit()).to_bits();
            let b = f16::from_f32(2.0 * rng.signed_unit()).to_bits();
            *slot = u32::from(a) | (u32::from(b) << 16);
        }
        // Warp-1 isolation probe (K-groups 40..79 -> half2 320..640).
        let mut warp1_only_h2 = vec![0u32; H_H2];
        for slot in &mut warp1_only_h2[320..640] {
            let a = f16::from_f32(1.8 * rng.signed_unit()).to_bits();
            let b = f16::from_f32(1.8 * rng.signed_unit()).to_bits();
            *slot = u32::from(a) | (u32::from(b) << 16);
        }

        // Pack 4 distinct tokens `[tok0, tok1, tok2=warp1, tok3=warp3_tail]` and run BOTH:
        //   - `cnt == 1` at `e = HIGH_EXP_A (300)` with non-zero `tok` & non-zero `off_base = 3`
        //   - `cnt == 2` at `e = HIGH_EXP_A (300)` with DISTINCT tokens `(tok_a, tok_b)` & `off_base = 2`
        let all_h2: Vec<u32> = [
            &got_two_h2[..H_H2],
            &got_two_h2[H_H2..],
            &warp1_only_h2[..],
            &warp3_tail_h2[..],
        ]
        .concat();
        let all_sc = [got_two_sc[0], got_two_sc[1], 1.0_f32, 1.0_f32];
        let d_all_h2 = upload_pod(&h.gpu, &all_h2);
        let d_all_sc = upload_pod(&h.gpu, &all_sc);

        let (w13_q_hi, w13_rs_hi, w2_q_hi, w2_rs_hi) = bank.expert(HIGH_EXP_A);
        let ref_s1: Vec<Vec<f32>> = (0..4)
            .map(|t| {
                host_stage1_ref(
                    &all_h2[t * H_H2..(t + 1) * H_H2],
                    all_sc[t],
                    w13_q_hi,
                    w13_rs_hi,
                    &lut256,
                    bits_x2,
                )
            })
            .collect();
        let ref_s2: Vec<Vec<f32>> = ref_s1
            .iter()
            .map(|inter| host_stage2_ref(inter, w2_q_hi, w2_rs_hi, &lut256, bits_x2, 1.0))
            .collect();

        let probe_names = [
            "tok0_full_e300",
            "tok1_full_e300",
            "tok2_warp1_k40_79_e300",
            "tok3_warp3_tail_k136_159_e300",
        ];

        // 1a. `cnt == 1` with non-zero active index (`aidx = 1`), non-zero `off_base = 3`,
        //     high expert `e = 300`, and each distinct token `t in 0..4`.
        let mut cnt1_s1_rows: Vec<Vec<f32>> = Vec::with_capacity(4);
        for t in 0..4usize {
            let d_act_exps = upload_pod(&h.gpu, &[0i32, HIGH_EXP_A as i32]);
            let d_act_offs = upload_pod(&h.gpu, &[0i32, 3i32]);
            let d_num_act = upload_pod(&h.gpu, &[2i32]);
            let mut exp_counts = vec![0i32; NUM_EXPERTS];
            exp_counts[0] = 3;
            exp_counts[HIGH_EXP_A] = 1;
            let d_exp_counts = upload_pod(&h.gpu, &exp_counts);
            let d_exp_toks = upload_pod(&h.gpu, &[0i32, 1, 2, t as i32]);
            let d_inter = h.gpu.alloc(4 * I_DIM * 4).unwrap();
            let d_amax = h.gpu.alloc(4 * 4).unwrap();
            let d_out = h.gpu.alloc(4 * H_DIM * 2).unwrap();
            h.gpu.memset_async(d_amax, 0, 16, h.stream).unwrap();

            KernelLaunch::new(&h.gpu, k_s1_m8)
                .grid([N_BLKS_S1 as u32, 2, 1])
                .block([128, 1, 1])
                .arg_ptr(d_all_h2)
                .arg_ptr(d_all_sc)
                .arg_ptr(bank.d_w13_q)
                .arg_ptr(bank.d_w13_rs)
                .arg_ptr(d_lut)
                .arg_ptr(d_act_exps)
                .arg_ptr(d_act_offs)
                .arg_ptr(d_num_act)
                .arg_ptr(d_exp_counts)
                .arg_ptr(d_exp_toks)
                .arg_ptr(d_inter)
                .arg_ptr(d_amax)
                .arg_i32(I_DIM as i32)
                .arg_i32(N_BLKS_S1 as i32)
                .launch(h.stream)
                .expect("stage1 cnt==1 high-expert launch");

            KernelLaunch::new(&h.gpu, k_s2_m8)
                .grid([(H_DIM / 128) as u32, 2, 1])
                .block([128, 1, 1])
                .arg_ptr(d_inter)
                .arg_ptr(d_amax)
                .arg_ptr(bank.d_w2_q)
                .arg_ptr(bank.d_w2_rs)
                .arg_ptr(d_lut)
                .arg_ptr(d_act_exps)
                .arg_ptr(d_act_offs)
                .arg_ptr(d_num_act)
                .arg_ptr(d_exp_counts)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(d_out)
                .arg_i32(I_DIM as i32)
                .launch(h.stream)
                .expect("stage2 cnt==1 high-expert launch");

            h.gpu.synchronize(h.stream).unwrap();
            let got_inter_all = download_f32(&h.gpu, d_inter, 4 * I_DIM);
            let got_out_all = download_bf16_as_f32(&h.gpu, d_out, 4 * H_DIM);
            let got_inter = &got_inter_all[3 * I_DIM..4 * I_DIM];
            let got_out = &got_out_all[3 * H_DIM..4 * H_DIM];

            let (e1, p1) = max_abs_diff(got_inter, &ref_s1[t]);
            let (e2, p2) = max_abs_diff(got_out, &ref_s2[t]);
            assert!(p1 > 1e-2, "vacuous s1 probe {}", probe_names[t]);
            let s1_tol = 2e-3_f32.max(1e-3 * p1);
            let s2_tol = 5e-3_f32.max(2e-2 * p2);
            assert!(
                e1 <= s1_tol && e2 <= s2_tol,
                "cnt==1 mismatch (bx2={bits_x2}, {}, off_base=3, e={HIGH_EXP_A}): \
                 s1_err={e1:.6} (tol={s1_tol:.6}, peak={p1:.4}), \
                 s2_err={e2:.6} (tol={s2_tol:.6}, peak={p2:.4})",
                probe_names[t]
            );
            eprintln!(
                "[PASS] cnt==1 bx2={bits_x2} {:<30} s1_err={e1:.2e} s2_err={e2:.2e}",
                probe_names[t]
            );
            cnt1_s1_rows.push(got_inter.to_vec());

            for p in [
                d_act_exps,
                d_act_offs,
                d_num_act,
                d_exp_counts,
                d_exp_toks,
                d_inter,
                d_amax,
                d_out,
            ] {
                h.gpu.free(p).unwrap();
            }
        }

        // 1b. `cnt == 2` TC path on `e = HIGH_EXP_A (300)` with 2 DISTINCT pairs `(0, 1)` and `(2, 3)`,
        //     checking BOTH output rows against host ref AND against `cnt == 1`!
        for (pair_idx, [ta, tb]) in [[0usize, 1usize], [2usize, 3usize]].into_iter().enumerate() {
            let d_act_exps = upload_pod(&h.gpu, &[0i32, HIGH_EXP_A as i32]);
            let d_act_offs = upload_pod(&h.gpu, &[0i32, 2i32]);
            let d_num_act = upload_pod(&h.gpu, &[2i32]);
            let mut exp_counts = vec![0i32; NUM_EXPERTS];
            exp_counts[0] = 2;
            exp_counts[HIGH_EXP_A] = 2;
            let d_exp_counts = upload_pod(&h.gpu, &exp_counts);
            let d_exp_toks = upload_pod(&h.gpu, &[0i32, 1, ta as i32, tb as i32]);
            let d_inter = h.gpu.alloc(4 * I_DIM * 4).unwrap();
            let d_amax = h.gpu.alloc(4 * 4).unwrap();
            let d_out = h.gpu.alloc(4 * H_DIM * 2).unwrap();
            h.gpu.memset_async(d_amax, 0, 16, h.stream).unwrap();

            KernelLaunch::new(&h.gpu, k_s1_m8)
                .grid([N_BLKS_S1 as u32, 2, 1])
                .block([128, 1, 1])
                .arg_ptr(d_all_h2)
                .arg_ptr(d_all_sc)
                .arg_ptr(bank.d_w13_q)
                .arg_ptr(bank.d_w13_rs)
                .arg_ptr(d_lut)
                .arg_ptr(d_act_exps)
                .arg_ptr(d_act_offs)
                .arg_ptr(d_num_act)
                .arg_ptr(d_exp_counts)
                .arg_ptr(d_exp_toks)
                .arg_ptr(d_inter)
                .arg_ptr(d_amax)
                .arg_i32(I_DIM as i32)
                .arg_i32(N_BLKS_S1 as i32)
                .launch(h.stream)
                .expect("stage1 cnt==2 launch");

            KernelLaunch::new(&h.gpu, k_s2_m8)
                .grid([(H_DIM / 128) as u32, 2, 1])
                .block([128, 1, 1])
                .arg_ptr(d_inter)
                .arg_ptr(d_amax)
                .arg_ptr(bank.d_w2_q)
                .arg_ptr(bank.d_w2_rs)
                .arg_ptr(d_lut)
                .arg_ptr(d_act_exps)
                .arg_ptr(d_act_offs)
                .arg_ptr(d_num_act)
                .arg_ptr(d_exp_counts)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(d_out)
                .arg_i32(I_DIM as i32)
                .launch(h.stream)
                .expect("stage2 cnt==2 launch");

            h.gpu.synchronize(h.stream).unwrap();
            let got_inter_all = download_f32(&h.gpu, d_inter, 4 * I_DIM);
            let got_out_all = download_bf16_as_f32(&h.gpu, d_out, 4 * H_DIM);
            for (slot, tok) in [(2usize, ta), (3usize, tb)] {
                let got_i = &got_inter_all[slot * I_DIM..(slot + 1) * I_DIM];
                let got_o = &got_out_all[slot * H_DIM..(slot + 1) * H_DIM];
                let (e1, p1) = max_abs_diff(got_i, &ref_s1[tok]);
                let (e1_c1, _) = max_abs_diff(got_i, &cnt1_s1_rows[tok]);
                let (e2, p2) = max_abs_diff(got_o, &ref_s2[tok]);
                let s1_tol = 2e-3_f32.max(1e-3 * p1);
                let s2_tol = 5e-3_f32.max(2e-2 * p2);
                assert!(
                    e1 <= s1_tol && e1_c1 <= s1_tol && e2 <= s2_tol,
                    "cnt==2 mismatch (bx2={bits_x2}, pair={pair_idx}, slot={slot}, tok={tok}): \
                     s1_err={e1:.6}, c1_vs_c2={e1_c1:.6}, s2_err={e2:.6}"
                );
            }
            eprintln!(
                "[PASS] cnt==2 bx2={bits_x2} distinct pair ({ta},{tb}) e={HIGH_EXP_A} off_base=2 both rows verified"
            );

            for p in [
                d_act_exps,
                d_act_offs,
                d_num_act,
                d_exp_counts,
                d_exp_toks,
                d_inter,
                d_amax,
                d_out,
            ] {
                h.gpu.free(p).unwrap();
            }
        }
        h.gpu.free(d_all_h2).unwrap();
        h.gpu.free(d_all_sc).unwrap();

        // ------------------------------------------------------------------
        // 2. Full E2E routed 10-slot pipeline (`M = 2, TOP_K = 10`):
        //    `prerot_and_buckets` -> `stage1` / `stage2` (non-null `exp_slots`/`exp_wts`)
        //    -> `reduce_slots8_bf16` AND `reduce_slots8_blend_bf16`.
        //    Token 0 picks `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`,
        //    Token 1 picks `[300, 301, 2, 3, 4, 5, 6, 7, 8, 9]`,
        //    so `{0, 1, 300, 301}` run `cnt == 1` and `{2..9}` run `cnt == 2`!
        // ------------------------------------------------------------------
        let m_e2e = 2usize;
        let picks_e2e = m_e2e * TOP_K;
        let e2e_x_rows = [
            make_distinct_bf16_row(&mut rng, 10),
            make_distinct_bf16_row(&mut rng, 11),
        ];
        let e2e_x_flat: Vec<u16> = e2e_x_rows.iter().flat_map(|r| r.iter().copied()).collect();
        let topk_ids: Vec<u32> = vec![
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            HIGH_EXP_A as u32,
            HIGH_EXP_B as u32,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
        ];
        let topk_wts: Vec<f32> = (0..picks_e2e)
            .map(|i| 0.05 + 0.015 * ((i % 7) as f32))
            .collect();
        let shared_out_bf16: Vec<u16> = (0..m_e2e * H_DIM)
            .map(|_| bf16::from_f32(0.4 * rng.signed_unit()).to_bits())
            .collect();
        let gate_w_bf16: Vec<u16> = (0..H_DIM)
            .map(|_| bf16::from_f32(0.03 * rng.signed_unit()).to_bits())
            .collect();

        let d_e2e_x = upload_pod(&h.gpu, &e2e_x_flat);
        let d_e2e_ids = upload_pod(&h.gpu, &topk_ids);
        let d_e2e_wts = upload_pod(&h.gpu, &topk_wts);
        let d_e2e_xh = h.gpu.alloc(m_e2e * H_H2 * 4).unwrap();
        let d_e2e_xsc = h.gpu.alloc(m_e2e * 4).unwrap();
        let d_act_exps = h.gpu.alloc(NUM_EXPERTS * 4).unwrap();
        let d_act_offs = h.gpu.alloc(NUM_EXPERTS * 4).unwrap();
        let d_num_act = h.gpu.alloc(4).unwrap();
        let d_exp_counts = h.gpu.alloc(NUM_EXPERTS * 4).unwrap();
        let d_exp_toks = h.gpu.alloc(picks_e2e * 4).unwrap();
        let d_exp_slots = h.gpu.alloc(picks_e2e * 4).unwrap();
        let d_exp_wts = h.gpu.alloc(picks_e2e * 4).unwrap();
        let d_e2e_inter = h.gpu.alloc(picks_e2e * I_DIM * 4).unwrap();
        let d_e2e_amax = h.gpu.alloc(picks_e2e * 4).unwrap();
        let d_slot_out = h.gpu.alloc(picks_e2e * H_DIM * 2).unwrap();
        let d_red_out = h.gpu.alloc(m_e2e * H_DIM * 2).unwrap();
        let d_blend_out = h.gpu.alloc(m_e2e * H_DIM * 2).unwrap();
        let d_shared_out = upload_pod(&h.gpu, &shared_out_bf16);
        let d_gate_w = upload_pod(&h.gpu, &gate_w_bf16);

        KernelLaunch::new(&h.gpu, h.prerot_and_buckets)
            .grid([(m_e2e + 1) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(d_e2e_x)
            .arg_ptr(d_e2e_xh)
            .arg_ptr(d_e2e_xsc)
            .arg_ptr(d_e2e_ids)
            .arg_ptr(d_e2e_wts)
            .arg_ptr(d_act_exps)
            .arg_ptr(d_act_offs)
            .arg_ptr(d_num_act)
            .arg_ptr(d_exp_counts)
            .arg_ptr(d_exp_toks)
            .arg_ptr(d_exp_slots)
            .arg_ptr(d_exp_wts)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(d_e2e_amax)
            .arg_i32(m_e2e as i32)
            .arg_i32(0)
            .arg_i32(picks_e2e as i32)
            .launch(h.stream)
            .expect("prerot_and_buckets launch");

        KernelLaunch::new(&h.gpu, k_s1_m8)
            .grid([N_BLKS_S1 as u32, picks_e2e as u32, 1])
            .block([128, 1, 1])
            .arg_ptr(d_e2e_xh)
            .arg_ptr(d_e2e_xsc)
            .arg_ptr(bank.d_w13_q)
            .arg_ptr(bank.d_w13_rs)
            .arg_ptr(d_lut)
            .arg_ptr(d_act_exps)
            .arg_ptr(d_act_offs)
            .arg_ptr(d_num_act)
            .arg_ptr(d_exp_counts)
            .arg_ptr(d_exp_toks)
            .arg_ptr(d_e2e_inter)
            .arg_ptr(d_e2e_amax)
            .arg_i32(I_DIM as i32)
            .arg_i32(N_BLKS_S1 as i32)
            .launch(h.stream)
            .expect("e2e stage1 launch");

        KernelLaunch::new(&h.gpu, k_s2_m8)
            .grid([(H_DIM / 128) as u32, picks_e2e as u32, 1])
            .block([128, 1, 1])
            .arg_ptr(d_e2e_inter)
            .arg_ptr(d_e2e_amax)
            .arg_ptr(bank.d_w2_q)
            .arg_ptr(bank.d_w2_rs)
            .arg_ptr(d_lut)
            .arg_ptr(d_act_exps)
            .arg_ptr(d_act_offs)
            .arg_ptr(d_num_act)
            .arg_ptr(d_exp_counts)
            .arg_ptr(d_exp_toks)
            .arg_ptr(d_exp_slots)
            .arg_ptr(d_exp_wts)
            .arg_ptr(d_slot_out)
            .arg_i32(I_DIM as i32)
            .launch(h.stream)
            .expect("e2e stage2 launch");

        KernelLaunch::new(&h.gpu, h.reduce_slots8_bf16)
            .grid([m_e2e as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(d_slot_out)
            .arg_ptr(d_red_out)
            .arg_i32(m_e2e as i32)
            .launch(h.stream)
            .expect("e2e reduce_slots8_bf16 launch");

        KernelLaunch::new(&h.gpu, h.reduce_slots8_blend_bf16)
            .grid([m_e2e as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(d_slot_out)
            .arg_ptr(d_shared_out)
            .arg_ptr(d_e2e_x)
            .arg_ptr(d_gate_w)
            .arg_ptr(d_blend_out)
            .arg_i32(m_e2e as i32)
            .launch(h.stream)
            .expect("e2e reduce_slots8_blend_bf16 launch");

        h.gpu.synchronize(h.stream).unwrap();
        let got_red = download_bf16_as_f32(&h.gpu, d_red_out, m_e2e * H_DIM);
        let got_blend = download_bf16_as_f32(&h.gpu, d_blend_out, m_e2e * H_DIM);

        for tok in 0..m_e2e {
            let (ref_xh, ref_xsc) = host_had64_prerot(&e2e_x_rows[tok]);
            let mut sum_routed = vec![0.0_f32; H_DIM];
            for slt in 0..TOP_K {
                let pick = tok * TOP_K + slt;
                let e = topk_ids[pick] as usize;
                let wt = topk_wts[pick];
                let (w13_q, w13_rs, w2_q, w2_rs) = bank.expert(e);
                let inter = host_stage1_ref(&ref_xh, ref_xsc, w13_q, w13_rs, &lut256, bits_x2);
                let slot_v = host_stage2_ref(&inter, w2_q, w2_rs, &lut256, bits_x2, wt);
                for j in 0..H_DIM {
                    sum_routed[j] += slot_v[j];
                }
            }
            let ref_red: Vec<f32> = sum_routed
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect();
            let dot: f32 = e2e_x_rows[tok]
                .iter()
                .zip(gate_w_bf16.iter())
                .map(|(&x, &g)| bf16::from_bits(x).to_f32() * bf16::from_bits(g).to_f32())
                .sum();
            let g_scale = sigmoid(dot);
            let ref_blend: Vec<f32> = (0..H_DIM)
                .map(|j| {
                    let sh = bf16::from_bits(shared_out_bf16[tok * H_DIM + j]).to_f32();
                    bf16::from_f32(g_scale.mul_add(sh, sum_routed[j])).to_f32()
                })
                .collect();

            let (e_red, p_red) = max_abs_diff(&got_red[tok * H_DIM..(tok + 1) * H_DIM], &ref_red);
            let (e_bld, p_bld) =
                max_abs_diff(&got_blend[tok * H_DIM..(tok + 1) * H_DIM], &ref_blend);
            let red_tol = 6e-3_f32.max(2.5e-2 * p_red);
            let bld_tol = 6e-3_f32.max(2.5e-2 * p_bld);
            assert!(
                e_red <= red_tol && e_bld <= bld_tol,
                "E2E 10-slot mismatch (bx2={bits_x2}, tok={tok}): \
                 reduce_err={e_red:.6} (tol={red_tol:.6}, peak={p_red:.4}), \
                 blend_err={e_bld:.6} (tol={bld_tol:.6}, peak={p_bld:.4})"
            );
            eprintln!(
                "[PASS] E2E 10-slot bx2={bits_x2} tok={tok} reduce_err={e_red:.2e} blend_err={e_bld:.2e}"
            );
        }

        for p in [
            d_e2e_x,
            d_e2e_ids,
            d_e2e_wts,
            d_e2e_xh,
            d_e2e_xsc,
            d_act_exps,
            d_act_offs,
            d_num_act,
            d_exp_counts,
            d_exp_toks,
            d_exp_slots,
            d_exp_wts,
            d_e2e_inter,
            d_e2e_amax,
            d_slot_out,
            d_red_out,
            d_blend_out,
            d_shared_out,
            d_gate_w,
        ] {
            h.gpu.free(p).unwrap();
        }

        // ------------------------------------------------------------------
        // 3. `M_TILE = 16` (`_m16`, `rows = 10` distinct tokens, `e = 301`)
        //    AND `PF64_8W` (`rows = 65` spanning two tiles: `c0 = 0` + `c0 = 64`).
        // ------------------------------------------------------------------
        let rows_pf = 65usize;
        let rows_m16 = 10usize;
        let mut h2_65 = Vec::with_capacity(rows_pf * H_H2);
        let mut sc_65 = Vec::with_capacity(rows_pf);
        let (w13_q_b, w13_rs_b, w2_q_b, w2_rs_b) = bank.expert(HIGH_EXP_B);
        for t in 0..rows_pf {
            let row = make_distinct_bf16_row(&mut rng, 100 + t);
            let (rh2, rsc) = host_had64_prerot(&row);
            h2_65.extend_from_slice(&rh2);
            sc_65.push(rsc);
        }
        let d_h2_65 = upload_pod(&h.gpu, &h2_65);
        let d_sc_65 = upload_pod(&h.gpu, &sc_65);
        let d_act_exps = upload_pod(&h.gpu, &[HIGH_EXP_B as i32]);
        let d_act_offs = upload_pod(&h.gpu, &[0i32]);
        let d_num_act = upload_pod(&h.gpu, &[1i32]);

        // 3a. `_m16` on `rows = 10` distinct tokens (`e = 301`).
        let mut ec_10 = vec![0i32; NUM_EXPERTS];
        ec_10[HIGH_EXP_B] = rows_m16 as i32;
        let d_ec_10 = upload_pod(&h.gpu, &ec_10);
        let toks_10: Vec<i32> = (0..rows_m16 as i32).collect();
        let d_toks_10 = upload_pod(&h.gpu, &toks_10);
        let d_inter_10 = h.gpu.alloc(rows_m16 * I_DIM * 4).unwrap();
        let d_amax_10 = h.gpu.alloc(rows_m16 * 4).unwrap();
        let d_out_10 = h.gpu.alloc(rows_m16 * H_DIM * 2).unwrap();
        h.gpu
            .memset_async(d_amax_10, 0, rows_m16 * 4, h.stream)
            .unwrap();

        KernelLaunch::new(&h.gpu, k_s1_m16)
            .grid([N_BLKS_S1 as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(d_h2_65)
            .arg_ptr(d_sc_65)
            .arg_ptr(bank.d_w13_q)
            .arg_ptr(bank.d_w13_rs)
            .arg_ptr(d_lut)
            .arg_ptr(d_act_exps)
            .arg_ptr(d_act_offs)
            .arg_ptr(d_num_act)
            .arg_ptr(d_ec_10)
            .arg_ptr(d_toks_10)
            .arg_ptr(d_inter_10)
            .arg_ptr(d_amax_10)
            .arg_i32(I_DIM as i32)
            .arg_i32(N_BLKS_S1 as i32)
            .launch(h.stream)
            .expect("stage1 _m16 launch");

        KernelLaunch::new(&h.gpu, k_s2_m16)
            .grid([(H_DIM / 128) as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(d_inter_10)
            .arg_ptr(d_amax_10)
            .arg_ptr(bank.d_w2_q)
            .arg_ptr(bank.d_w2_rs)
            .arg_ptr(d_lut)
            .arg_ptr(d_act_exps)
            .arg_ptr(d_act_offs)
            .arg_ptr(d_num_act)
            .arg_ptr(d_ec_10)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(d_out_10)
            .arg_i32(I_DIM as i32)
            .launch(h.stream)
            .expect("stage2 _m16 launch");

        h.gpu.synchronize(h.stream).unwrap();
        let got_inter_10 = download_f32(&h.gpu, d_inter_10, rows_m16 * I_DIM);
        let got_out_10 = download_bf16_as_f32(&h.gpu, d_out_10, rows_m16 * H_DIM);
        for t in 0..rows_m16 {
            let ref_i = host_stage1_ref(
                &h2_65[t * H_H2..(t + 1) * H_H2],
                sc_65[t],
                w13_q_b,
                w13_rs_b,
                &lut256,
                bits_x2,
            );
            let ref_o = host_stage2_ref(&ref_i, w2_q_b, w2_rs_b, &lut256, bits_x2, 1.0);
            let (e1, p1) = max_abs_diff(&got_inter_10[t * I_DIM..(t + 1) * I_DIM], &ref_i);
            let (e2, p2) = max_abs_diff(&got_out_10[t * H_DIM..(t + 1) * H_DIM], &ref_o);
            let s1_tol = 2e-3_f32.max(1e-3 * p1);
            let s2_tol = 5e-3_f32.max(2e-2 * p2);
            assert!(
                e1 <= s1_tol && e2 <= s2_tol,
                "_m16 mismatch (bx2={bits_x2}, row={t}, e={HIGH_EXP_B}): s1={e1:.6}, s2={e2:.6}"
            );
        }
        eprintln!("[PASS] _m16 bx2={bits_x2} all {rows_m16}/10 distinct rows on e={HIGH_EXP_B}");

        // 3b. `PF64_8W` on `rows = 65` (`2` tiles: `c0 = 0` [64 rows] + `c0 = 64` [1 tail row]).
        let mut ec_65 = vec![0i32; NUM_EXPERTS];
        ec_65[HIGH_EXP_B] = rows_pf as i32;
        let d_ec_65 = upload_pod(&h.gpu, &ec_65);
        let toks_65: Vec<i32> = (0..rows_pf as i32).collect();
        let d_toks_65 = upload_pod(&h.gpu, &toks_65);
        let d_pf_tiles = upload_pod(&h.gpu, &[0i32, 0i32, 0i32, 64i32]);
        let d_inter_had = h.gpu.alloc(rows_pf * I_DIM * 2).unwrap();
        let d_out_pf = h.gpu.alloc(rows_pf * H_DIM * 2).unwrap();

        KernelLaunch::new(&h.gpu, k_pf1)
            .grid([(N_BLKS_S1 as u32).div_ceil(8), 2, 1])
            .block([256, 1, 1])
            .arg_ptr(d_h2_65)
            .arg_ptr(d_sc_65)
            .arg_ptr(bank.d_w13_q)
            .arg_ptr(bank.d_w13_rs)
            .arg_ptr(d_lut)
            .arg_ptr(d_pf_tiles)
            .arg_ptr(d_act_exps)
            .arg_ptr(d_act_offs)
            .arg_ptr(d_ec_65)
            .arg_ptr(d_toks_65)
            .arg_ptr(d_inter_had)
            .arg_i32(I_DIM as i32)
            .arg_i32(N_BLKS_S1 as i32)
            .launch(h.stream)
            .expect("stage1 pf64 65-row launch");

        KernelLaunch::new(&h.gpu, k_pf2)
            .grid([(H_DIM / 256) as u32, 2, 1])
            .block([256, 1, 1])
            .arg_ptr(d_inter_had)
            .arg_ptr(bank.d_w2_q)
            .arg_ptr(bank.d_w2_rs)
            .arg_ptr(d_lut)
            .arg_ptr(d_pf_tiles)
            .arg_ptr(d_act_exps)
            .arg_ptr(d_act_offs)
            .arg_ptr(d_ec_65)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(d_out_pf)
            .arg_i32(I_DIM as i32)
            .launch(h.stream)
            .expect("stage2 pf64 65-row launch");

        h.gpu.synchronize(h.stream).unwrap();
        let got_out_pf = download_bf16_as_f32(&h.gpu, d_out_pf, rows_pf * H_DIM);
        // Check first tile boundaries (`0`, `7`, `31`, `63`) and tail tile (`64`) against host ref.
        for t in [0usize, 7, 31, 63, 64] {
            let ref_i = host_stage1_ref(
                &h2_65[t * H_H2..(t + 1) * H_H2],
                sc_65[t],
                w13_q_b,
                w13_rs_b,
                &lut256,
                bits_x2,
            );
            let ref_o = host_stage2_ref(&ref_i, w2_q_b, w2_rs_b, &lut256, bits_x2, 1.0);
            let (e2, p2) = max_abs_diff(&got_out_pf[t * H_DIM..(t + 1) * H_DIM], &ref_o);
            let s2_tol = 6e-3_f32.max(2.5e-2 * p2);
            assert!(
                e2 <= s2_tol,
                "PF64_8W mismatch (bx2={bits_x2}, row={t}/65, e={HIGH_EXP_B}): \
                 s2_err={e2:.6} (tol={s2_tol:.6}, peak={p2:.4})"
            );
        }
        eprintln!(
            "[PASS] PF64_8W bx2={bits_x2} 65-row 2-tile (rows 0,7,31,63,64) on e={HIGH_EXP_B}"
        );

        for p in [
            d_h2_65,
            d_sc_65,
            d_act_exps,
            d_act_offs,
            d_num_act,
            d_ec_10,
            d_toks_10,
            d_inter_10,
            d_amax_10,
            d_out_10,
            d_ec_65,
            d_toks_65,
            d_pf_tiles,
            d_inter_had,
            d_out_pf,
        ] {
            h.gpu.free(p).unwrap();
        }
        bank.free(&h.gpu);
    }

    h.gpu.free(d_lut).unwrap();
}
