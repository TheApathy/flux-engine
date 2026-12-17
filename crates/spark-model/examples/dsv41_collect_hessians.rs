// SPDX-License-Identifier: AGPL-3.0-only

//! Fast 40-Layer GPU Hessian & Per-Expert Curvature Collector (`dsv41_collect_hessians`)
//! for `DeepSeek-V4.1-Flash` (`QTIP-L12-APEX` LDLQ + per-expert bit-rate allocation).
//!
//! Runs `FullChunk` prefill (`ATLAS_DSV41_PREFILL=full`, `ATLAS_DSV41_DSPARK=0`, `max_chunk=1024`)
//! over token chunks from `ATLAS_DSV41_HESSIAN_CORPUS`, tapping every MoE layer immediately before
//! the intermediate FWHT to accumulate:
//! - `H_in_layer_XX.f32`: symmetrized `[5120, 5120]` input Gram matrix `(sum Y^T Y) / total_tokens`
//! - `H_down_layer_XX.f32`: symmetrized `[2304, 2304]` SwiGLU Gram matrix `(sum H^T H) / total_picks`
//! - `expert_stats.json`: `expert_hits[40][384]`, `expert_rw2[40][384]`,
//!   `expert_h_energy[40][384]`, and `layer_x_energy[40]`

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_core::config::parse_config;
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
const DEFAULT_MODEL_DIR: &str = "/home/flocka/models/DeepSeek-V4.1-Flash-1214-QTIPWF-K384";
const DEFAULT_OUT_DIR: &str = "/tmp/dsv41_apex/hessians";

const MAX_CHUNK: usize = 1024;
const MAX_SEQ: usize = 2048;
const MOE_SWIGLU_LIMIT: f32 = 10.0;
const MOE_ROUTE_SCALE: f32 = 1.5;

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

struct HessianHostState {
    h_in_tri: Vec<Vec<f64>>,
    h_down_tri: Vec<Vec<f64>>,
    expert_hits: Vec<Vec<u64>>,
    expert_rw2: Vec<Vec<f64>>,
    expert_h_energy: Vec<Vec<f64>>,
    layer_x_energy: Vec<f64>,
    layer_tokens: Vec<u64>,
    layer_picks: Vec<u64>,
    gram_buf: Vec<u8>,
    idx_buf: Vec<u8>,
    rw_buf: Vec<u8>,
    l2_buf: Vec<u8>,
}

struct HessianTap {
    hidden: usize,
    inter: usize,
    max_t: usize,
    transpose_bf16: KernelHandle,
    transpose_f32_bf16: KernelHandle,
    row_l2_sq: KernelHandle,
    y_t_dev: DevicePtr,
    h_t_dev: DevicePtr,
    h_in_chunk_dev: DevicePtr,
    h_down_chunk_dev: DevicePtr,
    pick_l2_dev: DevicePtr,
    state: Mutex<HessianHostState>,
    _allocs: DeviceAllocs,
}

impl HessianTap {
    fn new(
        shared: SharedGpu,
        num_layers: usize,
        hidden: usize,
        inter: usize,
        max_t: usize,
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
        let h_in_chunk_dev = allocs.alloc(gpu, hidden * hidden * 4)?;
        let h_down_chunk_dev = allocs.alloc(gpu, inter * inter * 4)?;
        let pick_l2_dev = allocs.alloc(gpu, (max_picks * 4).max(256))?;

        // Allocate FP64 upper-triangle accumulators upfront so `Fq15RoutedMoe::load` sees the
        // exact remaining `MemAvailable` when sizing UMA residency headroom.
        let in_tri_len = tri_len(hidden);
        let dn_tri_len = tri_len(inter);
        let h_in_tri = (0..num_layers).map(|_| vec![0.0f64; in_tri_len]).collect();
        let h_down_tri = (0..num_layers).map(|_| vec![0.0f64; dn_tri_len]).collect();

        let state = HessianHostState {
            h_in_tri,
            h_down_tri,
            expert_hits: vec![vec![0u64; ROUTER_EXPERTS]; num_layers],
            expert_rw2: vec![vec![0.0f64; ROUTER_EXPERTS]; num_layers],
            expert_h_energy: vec![vec![0.0f64; ROUTER_EXPERTS]; num_layers],
            layer_x_energy: vec![0.0f64; num_layers],
            layer_tokens: vec![0u64; num_layers],
            layer_picks: vec![0u64; num_layers],
            gram_buf: vec![0u8; hidden * hidden * 4],
            idx_buf: vec![0u8; max_picks * 4],
            rw_buf: vec![0u8; max_picks * 4],
            l2_buf: vec![0u8; max_picks * 4],
        };

        Ok(Self {
            hidden,
            inter,
            max_t,
            transpose_bf16,
            transpose_f32_bf16,
            row_l2_sq,
            y_t_dev,
            h_t_dev,
            h_in_chunk_dev,
            h_down_chunk_dev,
            pick_l2_dev,
            state: Mutex::new(state),
            _allocs: allocs,
        })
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

        // 1. H_in_chunk[HIDDEN, HIDDEN] = Y^T @ Y via tiled BF16 transpose + cuBLASLt BF16->F32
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

        // 2. H_down_chunk[INTER, INTER] = H^T @ H via tiled F32->BF16 transpose + cuBLASLt BF16->F32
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

        // 3. Per-pick L2 energy ||h_pre_fwht[pick]||_2^2 on GPU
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
        } = &mut *st;

        let x_trace =
            accumulate_upper_triangle(&gram_buf[..h_in_bytes], self.hidden, &mut h_in_tri[layer]);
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
    expert_hits: &'a [Vec<u64>],
    expert_rw2: &'a [Vec<f64>],
    expert_h_energy: &'a [Vec<f64>],
    layer_x_energy: &'a [f64],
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
    // SAFETY: Invoked at the start of `main` before any threads are spawned or `OnceLock`
    // environment caches are initialized.
    unsafe {
        std::env::set_var("ATLAS_DSV41_PREFILL", "full");
        std::env::set_var("ATLAS_DSV41_DSPARK", "0");
        if std::env::var_os("ATLAS_DSV41_SKIP_VISION").is_none() {
            std::env::set_var("ATLAS_DSV41_SKIP_VISION", "1");
        }
    }

    let corpus_path = PathBuf::from(
        std::env::var("ATLAS_DSV41_HESSIAN_CORPUS")
            .unwrap_or_else(|_| DEFAULT_CORPUS_PATH.to_owned()),
    );
    let model_dir = PathBuf::from(
        std::env::var("ATLAS_DSV41_MODEL_DIR").unwrap_or_else(|_| DEFAULT_MODEL_DIR.to_owned()),
    );
    let out_dir = PathBuf::from(
        std::env::var("ATLAS_DSV41_HESSIAN_OUT").unwrap_or_else(|_| DEFAULT_OUT_DIR.to_owned()),
    );
    let max_chunks: Option<usize> = std::env::var("ATLAS_DSV41_HESSIAN_MAX_CHUNKS")
        .ok()
        .and_then(|s| s.trim().parse().ok());

    let chunks = load_corpus_chunks(&corpus_path, max_chunks)?;
    let total_tokens: u64 = chunks.iter().map(|c| c.len() as u64).sum();
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("creating output dir {}", out_dir.display()))?;

    println!(
        "[Hessian Collector] corpus={} ({} chunks, {} tokens) | model={} | out={}",
        corpus_path.display(),
        chunks.len(),
        total_tokens,
        model_dir.display(),
        out_dir.display()
    );

    let config = parse_config(&fs::read_to_string(model_dir.join("config.json"))?)?;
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
    let store = loader.load(&model_dir, backend.as_ref(), 0)?;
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
    )?);

    let fq15_dir = model_dir.join(FQ15_PACK_SUBDIR);
    let mut moe = Fq15RoutedMoe::load(
        shared.clone(),
        &config,
        &fq15_dir,
        routers,
        MAX_CHUNK,
        MOE_SWIGLU_LIMIT,
        MOE_ROUTE_SCALE,
    )?;
    moe.set_activation_tap(Arc::clone(&tap) as Arc<dyn Fq15ActivationTap>);

    let model = Dsv41Model::new_with_custom_moe(
        &config,
        &store,
        shared,
        &model_dir,
        MAX_SEQ,
        MAX_CHUNK,
        Box::new(moe),
    )?;

    let t_run = Instant::now();
    for (idx, chunk) in chunks.iter().enumerate() {
        let t_c = Instant::now();
        let mut seq = model.alloc_sequence()?;
        let _ = model.prefill(chunk, &mut seq, model.default_stream())?;
        model.synchronize_stream(model.default_stream())?;
        model.free_sequence(&mut seq)?;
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
    let st = tap.state.lock().expect("hessian tap state poisoned");
    let mut full_f32 = vec![0.0f32; hidden * hidden];
    for l in 0..num_layers {
        let l_toks = st.layer_tokens[l];
        let l_picks = st.layer_picks[l];
        ensure!(
            l_toks == total_tokens,
            "layer {l} collected {l_toks} tokens != expected {total_tokens}"
        );
        let in_path = out_dir.join(format!("H_in_layer_{l:02}.f32"));
        write_symmetric_f32(
            &in_path,
            &st.h_in_tri[l],
            hidden,
            l_toks as f64,
            &mut full_f32,
        )?;
        let dn_path = out_dir.join(format!("H_down_layer_{l:02}.f32"));
        write_symmetric_f32(
            &dn_path,
            &st.h_down_tri[l],
            inter,
            l_picks as f64,
            &mut full_f32,
        )?;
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
        expert_hits: &st.expert_hits,
        expert_rw2: &st.expert_rw2,
        expert_h_energy: &st.expert_h_energy,
        layer_x_energy: &st.layer_x_energy,
    };
    let stats_path = out_dir.join("expert_stats.json");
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
        out_dir.display(),
        t_write.elapsed().as_secs_f64(),
        t_run.elapsed().as_secs_f64()
    );
    Ok(())
}
