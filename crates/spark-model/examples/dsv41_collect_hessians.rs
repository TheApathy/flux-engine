// SPDX-License-Identifier: AGPL-3.0-only

//! Fast 40-Layer GPU Hessian, Per-Expert Curvature, & Router-Oracle Collector
//! (`dsv41_collect_hessians`) for `DeepSeek-V4.1-Flash` (`QTIP-L12-APEX` V2/V3).
//!
//! Runs `FullChunk` prefill (`ATLAS_DSV41_PREFILL=full`, `ATLAS_DSV41_DSPARK=0`, `max_chunk=1024`)
//! over token chunks from `ATLAS_DSV41_HESSIAN_CORPUS` (or `--corpus`), tapping every MoE layer
//! immediately before the intermediate FWHT to accumulate:
//! - `H_in_layer_XX.f32`: symmetrized `[5120, 5120]` input Gram matrix `(sum Y^T Y) / N_tok`
//! - `H_down_layer_XX.f32`: symmetrized `[2304, 2304]` SwiGLU Gram matrix `(sum H^T H) / N_picks`
//! - `expert_stats.json`: `expert_hits[40][384]`, `expert_rw2[40][384]`,
//!   `expert_h_energy[40][384]`, and `layer_x_energy[40]`
//!
//! Optional CLI flags (omitting all flags preserves original behavior identically):
//! - `--skip-bos`: exclude token id `0` (BOS), position `0` of each chunk, and extreme outlier
//!   rows (`row_l2_sq > 100.0 * running_median`, configurable via `--outlier-mult`) from `H_in`,
//!   `H_down`, `expert_h_energy`, and dumped `X_cal` activations. Default `true` when
//!   `--dump-x-cal` is passed (override with `--no-skip-bos`).
//! - `--dump-x-cal <dir>`: stream BOS-excluded MoE inputs & teacher router oracle per layer:
//!   - `X_cal_layer_XX.fp8`:       `[N_tok, 5120]` `u8` IEEE/OCP FP8 E4M3FN (max 448.0)
//!   - `X_cal_layer_XX.scale.f32`: `[N_tok]` `f32` LE per-row scale (`row_amax / 448.0`,
//!                                 so `dequant(fp8) * scale ≈ y`)
//!   - `router_u_layer_XX.f16`:    `[N_tok, 384]` `f16` LE teacher router pre-activations `y @ W_g^T`
//!   - `router_topk_layer_XX.bin`: `[N_tok, 6]` `u16` LE expert indices followed immediately by
//!                                 `[N_tok, 6]` `f16` LE routing weights
//!   - `x_cal_meta.json`:          JSON metadata with `n_tok_per_layer[40]`, shapes, and schema
//! - `--corpus <path>`, `--model-dir <path>`, `--out-dir <path>`, `--max-chunks <N>`,
//!   `--outlier-mult <f64>`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use atlas_core::config::parse_config;
use half::f16;
use serde::Serialize;
use serde_json::Value;
use spark_model::model::dsv41::Dsv41Model;
use spark_model::traits::Model;
use spark_model::weight_loader::deepseek_v41::device_allocs::{DeviceAllocs, SharedGpu};
use spark_model::weight_loader::deepseek_v41::fq15_moe::{
    FQ15_PACK_SUBDIR, FQ15_TERNARY_MODULE, Fq15ActivationTap, Fq15RoutedMoe,
};
use spark_model::weight_loader::deepseek_v41::moe_forward::{ROUTER_EXPERTS, RouterF32, TOP_K};
use spark_model::weight_loader::deepseek_v41::ops::{Dsv41Kernels, Ops};
use spark_model::weight_loader::deepseek_v41::skip_tensor_for_serving;
use spark_runtime::cublaslt::{GemmDtype, gemm_act_weight_t_typed_ex};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::{SafetensorsLoader, WeightLoader};

const DEFAULT_CORPUS_PATH: &str = "/tmp/dsv41_apex/broad_cal_chunks_1024.json";
const DEFAULT_MODEL_DIR: &str = "/models/DeepSeek-V4.1-Flash-1214-QTIPWF-K384";
const DEFAULT_OUT_DIR: &str = "/tmp/dsv41_apex/hessians";

const MAX_CHUNK: usize = 1024;
const MAX_SEQ: usize = 2048;
const MOE_SWIGLU_LIMIT: f32 = 10.0;
const MOE_ROUTE_SCALE: f32 = 1.5;
const DEFAULT_OUTLIER_MULT: f64 = 100.0;
const FP8_E4M3FN_MAX: f32 = 448.0;

fn drop_page_cache(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        // SAFETY: `file` is a valid open file descriptor; `POSIX_FADV_DONTNEED` (4) advises the
        // kernel to evict clean page-cache pages for this file without invalidating the fd.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), 0, 0, 4);
        }
    }
}

/// Converts finite `f32` to IEEE/OCP FP8 E4M3FN (`1` sign, `4` exp bias 7, `3` mantissa,
/// saturating finite at `±448.0`, round-to-nearest-even; NaN maps to `+0.0`).
#[inline]
fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    if x.is_nan() {
        return 0;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = x.abs().min(FP8_E4M3FN_MAX);
    if a == 0.0 {
        return sign;
    }
    // Min normal in E4M3FN is 2^(1 - 7) = 2^-6 = 1/64; subnormals are m * 2^-9.
    if a < (1.0 / 64.0) {
        let m = (a * 512.0).round_ties_even() as u32;
        if m >= 8 {
            return sign | (1u8 << 3);
        }
        return sign | (m as u8);
    }
    let bits = a.to_bits();
    let f_exp = ((bits >> 23) & 0xFF) as i32;
    let f_man = bits & 0x7F_FFFF;
    let mut e = f_exp - 127 + 7;
    let shift = 20u32;
    let mut m = f_man >> shift;
    let rem = f_man & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && (m & 1) == 1) {
        m += 1;
        if m == 8 {
            m = 0;
            e += 1;
        }
    }
    if e > 15 || (e == 15 && m >= 7) {
        e = 15;
        m = 6;
    }
    sign | ((e as u8) << 3) | (m as u8)
}

#[inline]
fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16)
}

fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Some(if !values.len().is_multiple_of(2) {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    })
}

fn tri_len(dim: usize) -> usize {
    dim * (dim + 1) / 2
}

/// Accumulates the upper triangle (`j >= i`) of a row-major `[dim, dim]` FP32 matrix stored in
/// `raw_f32` into packed FP64 `tri`, returning the diagonal trace sum.
fn accumulate_upper_triangle(raw_f32: &[u8], dim: usize, tri: &mut [f64]) -> f64 {
    let mut off = 0usize;
    let mut diag_sum = 0.0f64;
    for i in 0..dim {
        let row_start = (i * dim + i) * 4;
        let row_end = (i * dim + dim) * 4;
        let slice = &raw_f32[row_start..row_end];
        let dst = &mut tri[off..off + (dim - i)];
        for (idx, (chunk, acc)) in slice.chunks_exact(4).zip(dst.iter_mut()).enumerate() {
            let v = f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            *acc += v;
            if idx == 0 {
                diag_sum += v;
            }
        }
        off += dim - i;
    }
    diag_sum
}

/// Expands packed FP64 upper triangle `tri` into a symmetrized FP32 `[dim, dim]` matrix scaled by
/// `1 / denom` and writes it to `path`, flushing and evicting Linux page cache afterwards.
fn write_symmetric_f32(
    path: &Path,
    tri: &[f64],
    dim: usize,
    denom: f64,
    scratch: &mut [f32],
) -> Result<()> {
    ensure!(
        tri.len() == tri_len(dim) && scratch.len() >= dim * dim,
        "write_symmetric_f32 buffer size mismatch for dim={dim}"
    );
    let inv = if denom > 0.0 { 1.0 / denom } else { 1.0 };
    let mut off = 0usize;
    for i in 0..dim {
        let row_i = i * dim;
        for j in i..dim {
            let v = (tri[off] * inv) as f32;
            scratch[row_i + j] = v;
            scratch[j * dim + i] = v;
            off += 1;
        }
    }
    let mut file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    // SAFETY: `scratch[..dim * dim]` is initialized `f32` memory with no padding bytes; `u8` has
    // alignment 1 and the slice lifetime does not outlive `scratch`.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            scratch.as_ptr().cast::<u8>(),
            dim * dim * std::mem::size_of::<f32>(),
        )
    };
    file.write_all(bytes)
        .with_context(|| format!("writing {}", path.display()))?;
    file.sync_data()
        .with_context(|| format!("syncing {}", path.display()))?;
    drop_page_cache(&file);
    Ok(())
}

/// Copies contiguous runs of `valid[r] == true` rows from `src` into `dst` without mutating `src`.
fn compact_valid_rows(
    gpu: &dyn GpuBackend,
    stream: u64,
    src: DevicePtr,
    dst: DevicePtr,
    valid: &[bool],
    row_bytes: usize,
) -> Result<usize> {
    let mut dst_row = 0usize;
    let mut r = 0usize;
    while r < valid.len() {
        if !valid[r] {
            r += 1;
            continue;
        }
        let run_start = r;
        while r < valid.len() && valid[r] {
            r += 1;
        }
        let run_len = r - run_start;
        gpu.copy_d2d_async(
            src.offset(run_start * row_bytes),
            dst.offset(dst_row * row_bytes),
            run_len * row_bytes,
            stream,
        )?;
        dst_row += run_len;
    }
    Ok(dst_row)
}

struct LayerXCalWriters {
    x_fp8: BufWriter<File>,
    x_scale: BufWriter<File>,
    router_u: BufWriter<File>,
    topk_idx: Vec<u16>,
    topk_w_f16: Vec<u16>,
    n_tok: u64,
}

struct XCalDumper {
    dir: PathBuf,
    layers: Vec<LayerXCalWriters>,
    y_host_buf: Vec<u8>,
    u_host_buf: Vec<u8>,
    row_f32_scratch: Vec<f32>,
    row_fp8_scratch: Vec<u8>,
    row_u_f16_scratch: Vec<u8>,
}

impl XCalDumper {
    fn new(dir: &Path, num_layers: usize, hidden: usize, max_t: usize) -> Result<Self> {
        fs::create_dir_all(dir)
            .with_context(|| format!("creating x_cal output dir {}", dir.display()))?;
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let x_fp8 = File::create(dir.join(format!("X_cal_layer_{l:02}.fp8")))?;
            let x_scale = File::create(dir.join(format!("X_cal_layer_{l:02}.scale.f32")))?;
            let router_u = File::create(dir.join(format!("router_u_layer_{l:02}.f16")))?;
            layers.push(LayerXCalWriters {
                x_fp8: BufWriter::with_capacity(256 * 1024, x_fp8),
                x_scale: BufWriter::with_capacity(64 * 1024, x_scale),
                router_u: BufWriter::with_capacity(128 * 1024, router_u),
                topk_idx: Vec::new(),
                topk_w_f16: Vec::new(),
                n_tok: 0,
            });
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            layers,
            y_host_buf: vec![0u8; max_t * hidden * 2],
            u_host_buf: vec![0u8; max_t * ROUTER_EXPERTS * 4],
            row_f32_scratch: vec![0.0f32; hidden],
            row_fp8_scratch: vec![0u8; hidden],
            row_u_f16_scratch: vec![0u8; ROUTER_EXPERTS * 2],
        })
    }

    fn record_layer(
        &mut self,
        layer: usize,
        t: usize,
        hidden: usize,
        tok_valid: &[bool],
        idx_buf: &[u8],
        rw_buf: &[u8],
    ) -> Result<()> {
        let lw = &mut self.layers[layer];
        for (r, &keep) in tok_valid.iter().enumerate().take(t) {
            if !keep {
                continue;
            }
            // 1. BF16 y[r, 0..hidden] -> per-row FP8 E4M3FN + FP32 scale (`row_amax / 448.0`)
            let y_row = &self.y_host_buf[r * hidden * 2..(r + 1) * hidden * 2];
            let mut amax = 0.0f32;
            for (c, pair) in y_row.chunks_exact(2).enumerate() {
                let v = bf16_le_to_f32(pair[0], pair[1]);
                self.row_f32_scratch[c] = v;
                amax = amax.max(v.abs());
            }
            let scale = if amax > 0.0 && amax.is_finite() {
                amax / FP8_E4M3FN_MAX
            } else {
                1.0
            };
            let inv_scale = 1.0 / scale;
            for (c, &v) in self.row_f32_scratch.iter().enumerate() {
                self.row_fp8_scratch[c] = f32_to_fp8_e4m3fn(v * inv_scale);
            }
            lw.x_fp8.write_all(&self.row_fp8_scratch)?;
            lw.x_scale.write_all(&scale.to_le_bytes())?;

            // 2. Teacher router pre-activations u[r, 0..384] f32 -> f16 LE
            let u_row = &self.u_host_buf[r * ROUTER_EXPERTS * 4..(r + 1) * ROUTER_EXPERTS * 4];
            for (e, chunk) in u_row.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let bits = f16::from_f32(v).to_le_bytes();
                self.row_u_f16_scratch[e * 2] = bits[0];
                self.row_u_f16_scratch[e * 2 + 1] = bits[1];
            }
            lw.router_u.write_all(&self.row_u_f16_scratch)?;

            // 3. Teacher top-k indices (u16) + weights (f16)
            for k in 0..TOP_K {
                let off = (r * TOP_K + k) * 4;
                let eid = i32::from_le_bytes([
                    idx_buf[off],
                    idx_buf[off + 1],
                    idx_buf[off + 2],
                    idx_buf[off + 3],
                ]);
                let rw = f32::from_le_bytes([
                    rw_buf[off],
                    rw_buf[off + 1],
                    rw_buf[off + 2],
                    rw_buf[off + 3],
                ]);
                lw.topk_idx
                    .push(eid.clamp(0, (ROUTER_EXPERTS - 1) as i32) as u16);
                lw.topk_w_f16.push(f16::from_f32(rw).to_bits());
            }
            lw.n_tok += 1;
        }
        Ok(())
    }

    fn flush_page_cache(&mut self) -> Result<()> {
        for lw in &mut self.layers {
            lw.x_fp8.flush()?;
            lw.x_scale.flush()?;
            lw.router_u.flush()?;
            drop_page_cache(lw.x_fp8.get_ref());
            drop_page_cache(lw.x_scale.get_ref());
            drop_page_cache(lw.router_u.get_ref());
        }
        Ok(())
    }

    fn finish(
        &mut self,
        hidden: usize,
        skip_bos: bool,
        outlier_mult: f64,
        num_chunks: usize,
    ) -> Result<Vec<u64>> {
        let mut n_tok_per_layer = Vec::with_capacity(self.layers.len());
        for (l, lw) in self.layers.iter_mut().enumerate() {
            lw.x_fp8.flush()?;
            lw.x_fp8.get_ref().sync_data()?;
            drop_page_cache(lw.x_fp8.get_ref());

            lw.x_scale.flush()?;
            lw.x_scale.get_ref().sync_data()?;
            drop_page_cache(lw.x_scale.get_ref());

            lw.router_u.flush()?;
            lw.router_u.get_ref().sync_data()?;
            drop_page_cache(lw.router_u.get_ref());

            let topk_path = self.dir.join(format!("router_topk_layer_{l:02}.bin"));
            let mut topk_file = File::create(&topk_path)
                .with_context(|| format!("creating {}", topk_path.display()))?;
            let mut buf = Vec::with_capacity((lw.topk_idx.len() + lw.topk_w_f16.len()) * 2);
            for &idx in &lw.topk_idx {
                buf.extend_from_slice(&idx.to_le_bytes());
            }
            for &w in &lw.topk_w_f16 {
                buf.extend_from_slice(&w.to_le_bytes());
            }
            topk_file.write_all(&buf)?;
            topk_file.sync_data()?;
            drop_page_cache(&topk_file);
            n_tok_per_layer.push(lw.n_tok);
        }

        #[derive(Serialize)]
        struct XCalMetaJson<'a> {
            format: &'static str,
            fp8_format: &'static str,
            fp8_max: f32,
            num_layers: usize,
            hidden: usize,
            num_experts: usize,
            top_k: usize,
            num_chunks: usize,
            skip_bos: bool,
            outlier_mult: f64,
            n_tok_per_layer: &'a [u64],
            files_per_layer: XCalFilesSchema,
        }
        #[derive(Serialize)]
        struct XCalFilesSchema {
            x_cal_fp8: &'static str,
            x_cal_scale_f32: &'static str,
            router_u_f16: &'static str,
            router_topk_bin: &'static str,
        }

        let meta = XCalMetaJson {
            format: "dsv41-x-cal-v1",
            fp8_format: "e4m3fn",
            fp8_max: FP8_E4M3FN_MAX,
            num_layers: self.layers.len(),
            hidden,
            num_experts: ROUTER_EXPERTS,
            top_k: TOP_K,
            num_chunks,
            skip_bos,
            outlier_mult,
            n_tok_per_layer: &n_tok_per_layer,
            files_per_layer: XCalFilesSchema {
                x_cal_fp8: "X_cal_layer_XX.fp8: [N_tok, hidden] uint8 E4M3FN",
                x_cal_scale_f32: "X_cal_layer_XX.scale.f32: [N_tok] float32 LE (dequant = fp8 * scale)",
                router_u_f16: "router_u_layer_XX.f16: [N_tok, 384] float16 LE teacher y @ W_g^T",
                router_topk_bin: "router_topk_layer_XX.bin: [N_tok, 6] uint16 LE indices then [N_tok, 6] float16 LE weights",
            },
        };
        let meta_path = self.dir.join("x_cal_meta.json");
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;
        let mut meta_file = File::create(&meta_path)?;
        meta_file.write_all(&meta_bytes)?;
        meta_file.sync_data()?;
        drop_page_cache(&meta_file);
        Ok(n_tok_per_layer)
    }
}

struct HessianHostState {
    h_in_tri: Vec<Vec<f64>>,
    h_down_tri: Vec<Vec<f64>>,
    expert_hits: Vec<Vec<u64>>,
    expert_rw2: Vec<Vec<f64>>,
    expert_h_energy: Vec<Vec<f64>>,
    layer_x_energy: Vec<f64>,
    layer_tokens: Vec<u64>,
    layer_picks: Vec<u64>,
    layer_skipped_tokens: Vec<u64>,
    layer_skipped_picks: Vec<u64>,
    layer_chunk_medians: Vec<Vec<f64>>,
    current_chunk_tokens: Vec<u32>,
    gram_buf: Vec<u8>,
    idx_buf: Vec<u8>,
    rw_buf: Vec<u8>,
    l2_buf: Vec<u8>,
    x_cal: Option<XCalDumper>,
}

struct HessianTap {
    hidden: usize,
    inter: usize,
    max_t: usize,
    skip_bos: bool,
    outlier_mult: f64,
    transpose_bf16: KernelHandle,
    transpose_f32_bf16: KernelHandle,
    row_l2_sq: KernelHandle,
    y_t_dev: DevicePtr,
    h_t_dev: DevicePtr,
    y_clean_dev: Option<DevicePtr>,
    h_clean_dev: Option<DevicePtr>,
    h_in_chunk_dev: DevicePtr,
    h_down_chunk_dev: DevicePtr,
    pick_l2_dev: DevicePtr,
    state: Mutex<HessianHostState>,
    _allocs: DeviceAllocs,
}

impl HessianTap {
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs tap with explicit BOS/outlier filter and X_cal dumper config"
    )]
    fn new(
        shared: SharedGpu,
        num_layers: usize,
        hidden: usize,
        inter: usize,
        max_t: usize,
        skip_bos: bool,
        outlier_mult: f64,
        dump_x_cal_dir: Option<&Path>,
    ) -> Result<Self> {
        let gpu: &dyn GpuBackend = shared.as_ref();
        let transpose_bf16 = gpu.kernel(FQ15_TERNARY_MODULE, "dsv41_transpose_bf16_sm121")?;
        let transpose_f32_bf16 =
            gpu.kernel(FQ15_TERNARY_MODULE, "dsv41_transpose_f32_to_bf16_sm121")?;
        let row_l2_sq = gpu.kernel(FQ15_TERNARY_MODULE, "dsv41_row_l2_sq_f32_sm121")?;

        let mut allocs = DeviceAllocs::owned(shared.clone());
        let max_picks = max_t * TOP_K;
        let y_t_dev = allocs.alloc(gpu, hidden * max_t * 2)?;
        let h_t_dev = allocs.alloc(gpu, inter * max_picks * 2)?;
        let (y_clean_dev, h_clean_dev) = if skip_bos {
            (
                Some(allocs.alloc(gpu, max_t * hidden * 2)?),
                Some(allocs.alloc(gpu, max_picks * inter * 4)?),
            )
        } else {
            (None, None)
        };
        let h_in_chunk_dev = allocs.alloc(gpu, hidden * hidden * 4)?;
        let h_down_chunk_dev = allocs.alloc(gpu, inter * inter * 4)?;
        let pick_l2_dev = allocs.alloc(gpu, (max_picks * 4).max(256))?;

        // Allocate FP64 upper-triangle accumulators upfront so `Fq15RoutedMoe::load` sees the
        // exact remaining `MemAvailable` when sizing UMA residency headroom.
        let in_tri_len = tri_len(hidden);
        let dn_tri_len = tri_len(inter);
        let h_in_tri = (0..num_layers).map(|_| vec![0.0f64; in_tri_len]).collect();
        let h_down_tri = (0..num_layers).map(|_| vec![0.0f64; dn_tri_len]).collect();

        let x_cal = match dump_x_cal_dir {
            Some(dir) => Some(XCalDumper::new(dir, num_layers, hidden, max_t)?),
            None => None,
        };

        let state = HessianHostState {
            h_in_tri,
            h_down_tri,
            expert_hits: vec![vec![0u64; ROUTER_EXPERTS]; num_layers],
            expert_rw2: vec![vec![0.0f64; ROUTER_EXPERTS]; num_layers],
            expert_h_energy: vec![vec![0.0f64; ROUTER_EXPERTS]; num_layers],
            layer_x_energy: vec![0.0f64; num_layers],
            layer_tokens: vec![0u64; num_layers],
            layer_picks: vec![0u64; num_layers],
            layer_skipped_tokens: vec![0u64; num_layers],
            layer_skipped_picks: vec![0u64; num_layers],
            layer_chunk_medians: vec![Vec::new(); num_layers],
            current_chunk_tokens: Vec::new(),
            gram_buf: vec![0u8; hidden * hidden * 4],
            idx_buf: vec![0u8; max_picks * 4],
            rw_buf: vec![0u8; max_picks * 4],
            l2_buf: vec![0u8; max_picks * 4],
            x_cal,
        };

        Ok(Self {
            hidden,
            inter,
            max_t,
            skip_bos,
            outlier_mult,
            transpose_bf16,
            transpose_f32_bf16,
            row_l2_sq,
            y_t_dev,
            h_t_dev,
            y_clean_dev,
            h_clean_dev,
            h_in_chunk_dev,
            h_down_chunk_dev,
            pick_l2_dev,
            state: Mutex::new(state),
            _allocs: allocs,
        })
    }

    fn set_chunk_tokens(&self, tokens: &[u32]) {
        let mut st = self.state.lock().expect("hessian tap state poisoned");
        st.current_chunk_tokens.clear();
        st.current_chunk_tokens.extend_from_slice(tokens);
    }

    fn flush_x_cal_page_cache(&self) -> Result<()> {
        let mut st = self.state.lock().expect("hessian tap state poisoned");
        if let Some(dumper) = &mut st.x_cal {
            dumper.flush_page_cache()?;
        }
        Ok(())
    }
}

impl Fq15ActivationTap for HessianTap {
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
    ) -> Result<()> {
        ensure!(
            t > 0 && t <= self.max_t,
            "HessianTap received invalid t={t} (max={})",
            self.max_t
        );
        let n_picks = t * TOP_K;
        let gpu = ops.gpu;

        // Fast legacy path when neither `--skip-bos` nor `--dump-x-cal` is enabled: 100% identical
        // to the original collector.
        if !self.skip_bos
            && self
                .state
                .lock()
                .expect("hessian tap state poisoned")
                .x_cal
                .is_none()
        {
            KernelLaunch::new(gpu, self.transpose_bf16)
                .grid([
                    (self.hidden as u32).div_ceil(16),
                    (t as u32).div_ceil(16),
                    1,
                ])
                .block([16, 16, 1])
                .arg_ptr(y_bf16)
                .arg_ptr(self.y_t_dev)
                .arg_i32(t as i32)
                .arg_i32(self.hidden as i32)
                .launch(ops.stream)?;
            gemm_act_weight_t_typed_ex(
                self.y_t_dev.0,
                t as u32,
                self.y_t_dev.0,
                self.h_in_chunk_dev.0,
                self.hidden as u32,
                self.hidden as u32,
                self.hidden as u32,
                t as u32,
                GemmDtype::Bf16,
                GemmDtype::F32,
                false,
                ops.stream,
            )?;

            KernelLaunch::new(gpu, self.transpose_f32_bf16)
                .grid([
                    (self.inter as u32).div_ceil(16),
                    (n_picks as u32).div_ceil(16),
                    1,
                ])
                .block([16, 16, 1])
                .arg_ptr(h_pre_fwht_f32)
                .arg_ptr(self.h_t_dev)
                .arg_i32(n_picks as i32)
                .arg_i32(self.inter as i32)
                .launch(ops.stream)?;
            gemm_act_weight_t_typed_ex(
                self.h_t_dev.0,
                n_picks as u32,
                self.h_t_dev.0,
                self.h_down_chunk_dev.0,
                self.inter as u32,
                self.inter as u32,
                self.inter as u32,
                n_picks as u32,
                GemmDtype::Bf16,
                GemmDtype::F32,
                false,
                ops.stream,
            )?;

            KernelLaunch::new(gpu, self.row_l2_sq)
                .grid([n_picks as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(h_pre_fwht_f32)
                .arg_ptr(self.pick_l2_dev)
                .arg_i32(n_picks as i32)
                .arg_i32(self.inter as i32)
                .launch(ops.stream)?;

            gpu.synchronize(ops.stream)?;

            let mut st = self.state.lock().expect("hessian tap state poisoned");
            let h_in_bytes = self.hidden * self.hidden * 4;
            gpu.copy_d2h(self.h_in_chunk_dev, &mut st.gram_buf[..h_in_bytes])?;
            let HessianHostState {
                h_in_tri,
                h_down_tri,
                expert_hits,
                expert_rw2,
                expert_h_energy,
                layer_x_energy,
                layer_tokens,
                layer_picks,
                gram_buf,
                idx_buf,
                rw_buf,
                l2_buf,
                ..
            } = &mut *st;

            let x_trace = accumulate_upper_triangle(
                &gram_buf[..h_in_bytes],
                self.hidden,
                &mut h_in_tri[layer],
            );
            layer_x_energy[layer] += x_trace;

            let h_down_bytes = self.inter * self.inter * 4;
            gpu.copy_d2h(self.h_down_chunk_dev, &mut gram_buf[..h_down_bytes])?;
            let _ = accumulate_upper_triangle(
                &gram_buf[..h_down_bytes],
                self.inter,
                &mut h_down_tri[layer],
            );

            let pick_bytes = n_picks * 4;
            gpu.copy_d2h(route_idx, &mut idx_buf[..pick_bytes])?;
            gpu.copy_d2h(route_w, &mut rw_buf[..pick_bytes])?;
            gpu.copy_d2h(self.pick_l2_dev, &mut l2_buf[..pick_bytes])?;

            for p in 0..n_picks {
                let off = p * 4;
                let eid = i32::from_le_bytes([
                    idx_buf[off],
                    idx_buf[off + 1],
                    idx_buf[off + 2],
                    idx_buf[off + 3],
                ]);
                if eid >= 0 && (eid as usize) < ROUTER_EXPERTS {
                    let e = eid as usize;
                    let rw = f64::from(f32::from_le_bytes([
                        rw_buf[off],
                        rw_buf[off + 1],
                        rw_buf[off + 2],
                        rw_buf[off + 3],
                    ]));
                    let h_sq = f64::from(f32::from_le_bytes([
                        l2_buf[off],
                        l2_buf[off + 1],
                        l2_buf[off + 2],
                        l2_buf[off + 3],
                    ]));
                    expert_hits[layer][e] += 1;
                    expert_rw2[layer][e] += rw * rw;
                    expert_h_energy[layer][e] += h_sq;
                }
            }
            layer_tokens[layer] += t as u64;
            layer_picks[layer] += n_picks as u64;
            return Ok(());
        }

        // Filtered (`--skip-bos`) and/or `--dump-x-cal` path:
        // 1. Compute per-pick L2 energy first so BOS & extreme outlier rows can be excluded
        //    BEFORE computing `H_in`, `H_down`, `expert_h_energy`, and `X_cal`.
        KernelLaunch::new(gpu, self.row_l2_sq)
            .grid([n_picks as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(h_pre_fwht_f32)
            .arg_ptr(self.pick_l2_dev)
            .arg_i32(n_picks as i32)
            .arg_i32(self.inter as i32)
            .launch(ops.stream)?;
        gpu.synchronize(ops.stream)?;

        let mut st_guard = self.state.lock().expect("hessian tap state poisoned");
        let st = &mut *st_guard;
        let pick_bytes = n_picks * 4;
        gpu.copy_d2h(route_idx, &mut st.idx_buf[..pick_bytes])?;
        gpu.copy_d2h(route_w, &mut st.rw_buf[..pick_bytes])?;
        gpu.copy_d2h(self.pick_l2_dev, &mut st.l2_buf[..pick_bytes])?;

        // Build per-pick and per-token validity masks.
        let mut pick_l2 = Vec::with_capacity(n_picks);
        for chunk in st.l2_buf[..pick_bytes].chunks_exact(4) {
            pick_l2.push(f64::from(f32::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
            ])));
        }

        let mut pick_valid = vec![true; n_picks];
        let mut tok_valid = vec![true; t];
        if self.skip_bos {
            let mut non_bos_l2 = Vec::with_capacity(n_picks);
            for r in 0..t {
                let tok_id = st.current_chunk_tokens.get(r).copied().unwrap_or(u32::MAX);
                if r == 0 || tok_id == 0 {
                    continue;
                }
                for &v in &pick_l2[r * TOP_K..(r + 1) * TOP_K] {
                    if v.is_finite() && v > 0.0 {
                        non_bos_l2.push(v);
                    }
                }
            }
            let chunk_med = median_f64(&mut non_bos_l2);
            let running_med = if !st.layer_chunk_medians[layer].is_empty() {
                let mut meds = st.layer_chunk_medians[layer].clone();
                median_f64(&mut meds)
            } else {
                chunk_med
            };
            if let Some(cm) = chunk_med {
                st.layer_chunk_medians[layer].push(cm);
            }
            let thresh = running_med.map(|m| m.max(1e-12) * self.outlier_mult);

            for (r, tv) in tok_valid.iter_mut().enumerate().take(t) {
                let tok_id = st.current_chunk_tokens.get(r).copied().unwrap_or(u32::MAX);
                let is_bos = r == 0 || tok_id == 0;
                let mut row_ok = !is_bos;
                for k in 0..TOP_K {
                    let p = r * TOP_K + k;
                    let v = pick_l2[p];
                    let ok = !is_bos && v.is_finite() && thresh.is_none_or(|th| v <= th);
                    pick_valid[p] = ok;
                    if !ok {
                        row_ok = false;
                    }
                }
                *tv = row_ok;
            }
        }

        // 2. If `--dump-x-cal` is active, D2H `y_bf16` and `router_logits_f32` and stream valid rows.
        if let Some(dumper) = &mut st.x_cal {
            gpu.copy_d2h(y_bf16, &mut dumper.y_host_buf[..t * self.hidden * 2])?;
            gpu.copy_d2h(
                router_logits_f32,
                &mut dumper.u_host_buf[..t * ROUTER_EXPERTS * 4],
            )?;
            dumper.record_layer(layer, t, self.hidden, &tok_valid, &st.idx_buf, &st.rw_buf)?;
        }

        // 3. Compact valid rows into private clean buffers (never mutating `y_bf16` or
        //    `h_pre_fwht_f32`) and accumulate clean `H_in` and `H_down` on GPU.
        let (y_src, n_valid_toks) = if let Some(y_clean) = self.y_clean_dev {
            let n = compact_valid_rows(
                gpu,
                ops.stream,
                y_bf16,
                y_clean,
                &tok_valid,
                self.hidden * 2,
            )?;
            (y_clean, n)
        } else {
            (y_bf16, t)
        };
        let (h_src, n_valid_picks) = if let Some(h_clean) = self.h_clean_dev {
            let n = compact_valid_rows(
                gpu,
                ops.stream,
                h_pre_fwht_f32,
                h_clean,
                &pick_valid,
                self.inter * 4,
            )?;
            (h_clean, n)
        } else {
            (h_pre_fwht_f32, n_picks)
        };

        if n_valid_toks > 0 {
            KernelLaunch::new(gpu, self.transpose_bf16)
                .grid([
                    (self.hidden as u32).div_ceil(16),
                    (n_valid_toks as u32).div_ceil(16),
                    1,
                ])
                .block([16, 16, 1])
                .arg_ptr(y_src)
                .arg_ptr(self.y_t_dev)
                .arg_i32(n_valid_toks as i32)
                .arg_i32(self.hidden as i32)
                .launch(ops.stream)?;
            gemm_act_weight_t_typed_ex(
                self.y_t_dev.0,
                n_valid_toks as u32,
                self.y_t_dev.0,
                self.h_in_chunk_dev.0,
                self.hidden as u32,
                self.hidden as u32,
                self.hidden as u32,
                n_valid_toks as u32,
                GemmDtype::Bf16,
                GemmDtype::F32,
                false,
                ops.stream,
            )?;
        }

        if n_valid_picks > 0 {
            KernelLaunch::new(gpu, self.transpose_f32_bf16)
                .grid([
                    (self.inter as u32).div_ceil(16),
                    (n_valid_picks as u32).div_ceil(16),
                    1,
                ])
                .block([16, 16, 1])
                .arg_ptr(h_src)
                .arg_ptr(self.h_t_dev)
                .arg_i32(n_valid_picks as i32)
                .arg_i32(self.inter as i32)
                .launch(ops.stream)?;
            gemm_act_weight_t_typed_ex(
                self.h_t_dev.0,
                n_valid_picks as u32,
                self.h_t_dev.0,
                self.h_down_chunk_dev.0,
                self.inter as u32,
                self.inter as u32,
                self.inter as u32,
                n_valid_picks as u32,
                GemmDtype::Bf16,
                GemmDtype::F32,
                false,
                ops.stream,
            )?;
        }

        if n_valid_toks > 0 || n_valid_picks > 0 {
            gpu.synchronize(ops.stream)?;
        }

        let HessianHostState {
            h_in_tri,
            h_down_tri,
            expert_hits,
            expert_rw2,
            expert_h_energy,
            layer_x_energy,
            layer_tokens,
            layer_picks,
            layer_skipped_tokens,
            layer_skipped_picks,
            gram_buf,
            idx_buf,
            rw_buf,
            ..
        } = &mut *st;

        if n_valid_toks > 0 {
            let h_in_bytes = self.hidden * self.hidden * 4;
            gpu.copy_d2h(self.h_in_chunk_dev, &mut gram_buf[..h_in_bytes])?;
            let x_trace = accumulate_upper_triangle(
                &gram_buf[..h_in_bytes],
                self.hidden,
                &mut h_in_tri[layer],
            );
            layer_x_energy[layer] += x_trace;
        }
        if n_valid_picks > 0 {
            let h_down_bytes = self.inter * self.inter * 4;
            gpu.copy_d2h(self.h_down_chunk_dev, &mut gram_buf[..h_down_bytes])?;
            let _ = accumulate_upper_triangle(
                &gram_buf[..h_down_bytes],
                self.inter,
                &mut h_down_tri[layer],
            );
        }

        for (p, (&valid, &l2)) in pick_valid.iter().zip(pick_l2.iter()).enumerate() {
            if !valid {
                continue;
            }
            let off = p * 4;
            let eid = i32::from_le_bytes([
                idx_buf[off],
                idx_buf[off + 1],
                idx_buf[off + 2],
                idx_buf[off + 3],
            ]);
            if eid >= 0 && (eid as usize) < ROUTER_EXPERTS {
                let e = eid as usize;
                let rw = f64::from(f32::from_le_bytes([
                    rw_buf[off],
                    rw_buf[off + 1],
                    rw_buf[off + 2],
                    rw_buf[off + 3],
                ]));
                expert_hits[layer][e] += 1;
                expert_rw2[layer][e] += rw * rw;
                expert_h_energy[layer][e] += l2;
            }
        }
        layer_tokens[layer] += n_valid_toks as u64;
        layer_picks[layer] += n_valid_picks as u64;
        layer_skipped_tokens[layer] += (t - n_valid_toks) as u64;
        layer_skipped_picks[layer] += (n_picks - n_valid_picks) as u64;
        Ok(())
    }
}

#[derive(Serialize)]
struct ExpertStatsJson<'a> {
    num_layers: usize,
    num_experts: usize,
    hidden: usize,
    inter: usize,
    num_chunks: usize,
    total_tokens: u64,
    total_picks: u64,
    normalized: bool,
    skip_bos: bool,
    outlier_mult: f64,
    kept_tokens_per_layer: &'a [u64],
    kept_picks_per_layer: &'a [u64],
    skipped_tokens_per_layer: &'a [u64],
    skipped_picks_per_layer: &'a [u64],
    expert_hits: &'a [Vec<u64>],
    expert_rw2: &'a [Vec<f64>],
    expert_h_energy: &'a [Vec<f64>],
    layer_x_energy: &'a [f64],
}

struct CliArgs {
    corpus_path: PathBuf,
    model_dir: PathBuf,
    out_dir: PathBuf,
    max_chunks: Option<usize>,
    skip_bos: bool,
    outlier_mult: f64,
    dump_x_cal: Option<PathBuf>,
}

fn parse_cli_args() -> Result<CliArgs> {
    let mut corpus_path = PathBuf::from(
        std::env::var("ATLAS_DSV41_HESSIAN_CORPUS")
            .unwrap_or_else(|_| DEFAULT_CORPUS_PATH.to_owned()),
    );
    let mut model_dir = PathBuf::from(
        std::env::var("ATLAS_DSV41_MODEL_DIR").unwrap_or_else(|_| DEFAULT_MODEL_DIR.to_owned()),
    );
    let mut out_dir = PathBuf::from(
        std::env::var("ATLAS_DSV41_HESSIAN_OUT").unwrap_or_else(|_| DEFAULT_OUT_DIR.to_owned()),
    );
    let mut max_chunks: Option<usize> = std::env::var("ATLAS_DSV41_HESSIAN_MAX_CHUNKS")
        .ok()
        .and_then(|s| s.trim().parse().ok());
    let mut dump_x_cal: Option<PathBuf> = std::env::var("ATLAS_DSV41_DUMP_X_CAL")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut skip_bos_explicit: Option<bool> = match std::env::var("ATLAS_DSV41_SKIP_BOS").as_deref()
    {
        Ok("1" | "true" | "TRUE") => Some(true),
        Ok("0" | "false" | "FALSE") => Some(false),
        _ => None,
    };
    let mut outlier_mult = DEFAULT_OUTLIER_MULT;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--skip-bos" => skip_bos_explicit = Some(true),
            "--no-skip-bos" => skip_bos_explicit = Some(false),
            "--dump-x-cal" => {
                let val = args
                    .next()
                    .context("--dump-x-cal requires a directory path")?;
                dump_x_cal = Some(PathBuf::from(val));
            }
            "--corpus" => {
                let val = args.next().context("--corpus requires a file path")?;
                corpus_path = PathBuf::from(val);
            }
            "--model-dir" => {
                let val = args
                    .next()
                    .context("--model-dir requires a directory path")?;
                model_dir = PathBuf::from(val);
            }
            "--out-dir" => {
                let val = args.next().context("--out-dir requires a directory path")?;
                out_dir = PathBuf::from(val);
            }
            "--max-chunks" => {
                let val = args.next().context("--max-chunks requires an integer")?;
                max_chunks = Some(
                    val.parse::<usize>()
                        .with_context(|| format!("invalid --max-chunks value `{val}`"))?,
                );
            }
            "--outlier-mult" => {
                let val = args.next().context("--outlier-mult requires a float")?;
                outlier_mult = val
                    .parse::<f64>()
                    .with_context(|| format!("invalid --outlier-mult value `{val}`"))?;
                ensure!(
                    outlier_mult.is_finite() && outlier_mult > 1.0,
                    "--outlier-mult must be finite and > 1.0"
                );
            }
            "-h" | "--help" => {
                println!(
                    "Usage: dsv41_collect_hessians [OPTIONS]\n\
                     \n\
                     Options:\n\
                       --skip-bos              Exclude BOS (id=0), pos=0, and >100x-median outlier rows\n\
                                               (defaults true when --dump-x-cal is passed)\n\
                       --no-skip-bos           Keep all rows including BOS/outliers\n\
                       --dump-x-cal <DIR>      Dump X_cal_layer_XX.fp8 + .scale.f32 + router_u_layer_XX.f16\n\
                                               + router_topk_layer_XX.bin + x_cal_meta.json into <DIR>\n\
                       --corpus <PATH>         Calibration corpus JSON (env: ATLAS_DSV41_HESSIAN_CORPUS)\n\
                       --model-dir <DIR>       Model checkpoint directory (env: ATLAS_DSV41_MODEL_DIR)\n\
                       --out-dir <DIR>         Hessian output directory (env: ATLAS_DSV41_HESSIAN_OUT)\n\
                       --max-chunks <N>        Limit chunks processed (env: ATLAS_DSV41_HESSIAN_MAX_CHUNKS)\n\
                       --outlier-mult <F>      Outlier L2^2 threshold multiple of running median (default 100.0)"
                );
                std::process::exit(0);
            }
            other => bail!("unknown CLI flag `{other}` (pass --help for usage)"),
        }
    }

    // Default `skip_bos = true` whenever `--dump-x-cal` is passed, unless explicitly disabled.
    let skip_bos = skip_bos_explicit.unwrap_or(dump_x_cal.is_some());

    Ok(CliArgs {
        corpus_path,
        model_dir,
        out_dir,
        max_chunks,
        skip_bos,
        outlier_mult,
        dump_x_cal,
    })
}

fn load_corpus_chunks(path: &Path, max_chunks: Option<usize>) -> Result<Vec<Vec<u32>>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("reading corpus JSON {}", path.display()))?;
    let root: Value = serde_json::from_str(&raw)
        .with_context(|| format!("parsing corpus JSON {}", path.display()))?;
    let arr = root
        .get("chunks")
        .and_then(Value::as_array)
        .context("corpus JSON missing top-level `chunks` array")?;
    let limit = max_chunks.unwrap_or(arr.len()).min(arr.len());
    let mut chunks = Vec::with_capacity(limit);
    for (idx, item) in arr.iter().take(limit).enumerate() {
        let ids_arr = item
            .get("token_ids")
            .and_then(Value::as_array)
            .or_else(|| item.as_array())
            .with_context(|| {
                format!("chunk {idx} must be an object with `token_ids` or a raw u32 array")
            })?;
        let mut ids = Vec::with_capacity(ids_arr.len());
        for v in ids_arr {
            let tok = v
                .as_u64()
                .with_context(|| format!("chunk {idx} contains non-integer token id"))?;
            ids.push(
                u32::try_from(tok)
                    .with_context(|| format!("chunk {idx} token id {tok} overflows u32"))?,
            );
        }
        ensure!(!ids.is_empty(), "chunk {idx} is empty");
        ensure!(
            ids.len() <= MAX_CHUNK,
            "chunk {idx} len {} exceeds MAX_CHUNK {MAX_CHUNK}",
            ids.len()
        );
        chunks.push(ids);
    }
    ensure!(!chunks.is_empty(), "corpus contains 0 chunks");
    Ok(chunks)
}

fn main() -> Result<()> {
    let cli = parse_cli_args()?;

    // SAFETY: Invoked at the start of `main` before any threads are spawned or `OnceLock`
    // environment caches are initialized.
    unsafe {
        std::env::set_var("ATLAS_DSV41_PREFILL", "full");
        std::env::set_var("ATLAS_DSV41_DSPARK", "0");
        if std::env::var_os("ATLAS_DSV41_SKIP_VISION").is_none() {
            std::env::set_var("ATLAS_DSV41_SKIP_VISION", "1");
        }
    }

    let chunks = load_corpus_chunks(&cli.corpus_path, cli.max_chunks)?;
    let total_tokens: u64 = chunks.iter().map(|c| c.len() as u64).sum();
    fs::create_dir_all(&cli.out_dir)
        .with_context(|| format!("creating output dir {}", cli.out_dir.display()))?;

    println!(
        "[Hessian Collector] corpus={} ({} chunks, {} tokens) | model={} | out={} | skip_bos={} (outlier_mult={:.1}) | dump_x_cal={}",
        cli.corpus_path.display(),
        chunks.len(),
        total_tokens,
        cli.model_dir.display(),
        cli.out_dir.display(),
        cli.skip_bos,
        cli.outlier_mult,
        cli.dump_x_cal
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "off".to_owned()),
    );

    let config = parse_config(&fs::read_to_string(cli.model_dir.join("config.json"))?)?;
    let hidden = config.hidden_size;
    let inter = if config.moe_intermediate_size > 0 {
        config.moe_intermediate_size
    } else {
        2304
    };
    let num_layers = config.num_hidden_layers;

    let backend = Arc::new(AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules())?);
    let shared: SharedGpu = backend.clone();
    let mut loader = SafetensorsLoader::new();
    loader.extra_skip = Some(Arc::new(|name: &str| {
        skip_tensor_for_serving(name) || name.contains(".ffn.experts.")
    }));
    let store = loader.load(&cli.model_dir, backend.as_ref(), 0)?;
    let kernels = Dsv41Kernels::load(backend.as_ref())?;
    let stream = backend.default_stream();

    let routers: Vec<(usize, RouterF32)> = (0..num_layers)
        .map(|l| {
            Ok((
                l,
                RouterF32::load(&store, l, hidden, backend.as_ref(), &kernels, stream)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    // Allocate HessianTap BEFORE Fq15RoutedMoe::load so UMA residency accounts for the FP64 buffers.
    let tap = Arc::new(HessianTap::new(
        shared.clone(),
        num_layers,
        hidden,
        inter,
        MAX_CHUNK,
        cli.skip_bos,
        cli.outlier_mult,
        cli.dump_x_cal.as_deref(),
    )?);

    let fq15_dir = cli.model_dir.join(FQ15_PACK_SUBDIR);
    let mut moe = Fq15RoutedMoe::load(
        shared.clone(),
        &config,
        &fq15_dir,
        routers,
        MAX_CHUNK,
        MOE_SWIGLU_LIMIT,
        MOE_ROUTE_SCALE,
    )?;
    moe.set_activation_tap(Arc::clone(&tap) as Arc<dyn Fq15ActivationTap>)?;

    let model = Dsv41Model::new_with_custom_moe(
        &config,
        &store,
        shared,
        &cli.model_dir,
        MAX_SEQ,
        MAX_CHUNK,
        Box::new(moe),
    )?;

    let t_run = Instant::now();
    for (idx, chunk) in chunks.iter().enumerate() {
        let t_c = Instant::now();
        tap.set_chunk_tokens(chunk);
        let mut seq = model.alloc_sequence()?;
        let _ = model.prefill(chunk, &mut seq, model.default_stream())?;
        model.synchronize_stream(model.default_stream())?;
        model.free_sequence(&mut seq)?;
        tap.flush_x_cal_page_cache()?;
        println!(
            "  [Chunk {}/{}] {} tokens collected in {:.2}s (elapsed {:.1}s)",
            idx + 1,
            chunks.len(),
            chunk.len(),
            t_c.elapsed().as_secs_f64(),
            t_run.elapsed().as_secs_f64()
        );
    }

    // Release model & GPU weights before writing 4.8 GiB of Hessian matrices to disk.
    drop(model);
    drop(store);

    let t_write = Instant::now();
    let mut st = tap.state.lock().expect("hessian tap state poisoned");
    let mut full_f32 = vec![0.0f32; hidden * hidden];
    for l in 0..num_layers {
        let l_toks = st.layer_tokens[l];
        let l_picks = st.layer_picks[l];
        if cli.skip_bos {
            ensure!(
                l_toks > 0 && l_picks > 0,
                "layer {l} kept 0 valid tokens/picks after BOS/outlier filtering"
            );
        } else {
            ensure!(
                l_toks == total_tokens,
                "layer {l} collected {l_toks} tokens != expected {total_tokens}"
            );
        }
        let in_path = cli.out_dir.join(format!("H_in_layer_{l:02}.f32"));
        write_symmetric_f32(
            &in_path,
            &st.h_in_tri[l],
            hidden,
            l_toks as f64,
            &mut full_f32,
        )?;
        let dn_path = cli.out_dir.join(format!("H_down_layer_{l:02}.f32"));
        write_symmetric_f32(
            &dn_path,
            &st.h_down_tri[l],
            inter,
            l_picks as f64,
            &mut full_f32,
        )?;
    }

    if let Some(dumper) = &mut st.x_cal {
        let counts = dumper.finish(hidden, cli.skip_bos, cli.outlier_mult, chunks.len())?;
        let min_tok = counts.iter().copied().min().unwrap_or(0);
        let max_tok = counts.iter().copied().max().unwrap_or(0);
        println!(
            "[X_CAL] Finalized {num_layers} layers ({min_tok}..={max_tok} tokens/layer) in {}",
            dumper.dir.display()
        );
    }

    let stats = ExpertStatsJson {
        num_layers,
        num_experts: ROUTER_EXPERTS,
        hidden,
        inter,
        num_chunks: chunks.len(),
        total_tokens,
        total_picks: total_tokens * (TOP_K as u64),
        normalized: true,
        skip_bos: cli.skip_bos,
        outlier_mult: cli.outlier_mult,
        kept_tokens_per_layer: &st.layer_tokens,
        kept_picks_per_layer: &st.layer_picks,
        skipped_tokens_per_layer: &st.layer_skipped_tokens,
        skipped_picks_per_layer: &st.layer_skipped_picks,
        expert_hits: &st.expert_hits,
        expert_rw2: &st.expert_rw2,
        expert_h_energy: &st.expert_h_energy,
        layer_x_energy: &st.layer_x_energy,
    };
    let stats_path = cli.out_dir.join("expert_stats.json");
    let stats_json = serde_json::to_vec_pretty(&stats)?;
    let mut stats_file = File::create(&stats_path)?;
    stats_file.write_all(&stats_json)?;
    stats_file.sync_data()?;
    drop_page_cache(&stats_file);

    println!(
        "[DONE] Wrote {num_layers}x H_in ({}x{}) + H_down ({}x{}) + expert_stats.json to {} in {:.2}s (total {:.1}s)",
        hidden,
        hidden,
        inter,
        inter,
        cli.out_dir.display(),
        t_write.elapsed().as_secs_f64(),
        t_run.elapsed().as_secs_f64()
    );
    Ok(())
}
