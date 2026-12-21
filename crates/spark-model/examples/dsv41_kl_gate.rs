// SPDX-License-Identifier: AGPL-3.0-only

//! Full 40-Layer Teacher-Forced **KL Divergence Validation Gate** (`dsv41_kl_gate`) for
//! Zero-Pruning (`384/384` experts) `DeepSeek-V4.1-Flash` (`~545B`) on 1x NVIDIA DGX Spark.
//!
//! Compares full-vocabulary (`V = 129,280`) next-token probability distributions `P_fq4(v | x_<t)`
//! produced by `Dsv41Model` (`fq4-k384` `DFloat4` + tiered UMA/NVMe `fq4_dfloat4_moe_sm121`)
//! against the **exact 40-layer unpruned upstream `MXFP4` (`deepseek-ai/DeepSeek-V4.1-Flash`)
//! oracle** `P_true(v | x_<t)` across 24 multi-domain prefill + teacher-forced decode positions
//! (Algebra, Idiomatic Rust, Gauge Physics, and Factual Reasoning), plus a mandatory negative
//! control that proves the KL gate rejects corrupted distributions.
//!
//! Usage:
//!   PATH="/usr/local/cuda/bin:$PATH" ATLAS_TARGET_MODEL=deepseek-v4.1 ATLAS_TARGET_QUANT=cb3 \
//!     cargo run --release -p spark-model --example dsv41_kl_gate

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_core::config::parse_config;
use half::bf16;
use spark_model::model::dsv41::Dsv41Model;
use spark_model::traits::Model;
use spark_model::weight_loader::deepseek_v41::device_allocs::{DeviceAllocs, SharedGpu};
use spark_model::weight_loader::deepseek_v41::fwd::V41RoutedMoe;
use spark_model::weight_loader::deepseek_v41::moe::{COMBINE_MODULE, ROUTE_TOPK_FN};
use spark_model::weight_loader::deepseek_v41::moe_decode::DECODE_MODULE;
use spark_model::weight_loader::deepseek_v41::moe_forward::{ROUTER_EXPERTS, RouterF32, TOP_K};
use spark_model::weight_loader::deepseek_v41::ops::{Dsv41Kernels, Ops};
use spark_model::weight_loader::deepseek_v41::skip_tensor_for_serving;
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::{SafetensorsLoader, WeightLoader, WeightStore};

const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const VOCAB: usize = 129_280;
const ROUTER_WARPS: u32 = 8;
const DECODE_STEPS_PER_PROMPT: usize = 5; // 1 prefill position + 5 decode steps = 6 positions/prompt

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const EVAL_PROMPTS: [(&str, &str); 4] = [
    (
        "algebra",
        "<｜begin▁of▁sentence｜><｜User｜>Solve x^2 - 5x + 6 = 0 algebraically.<｜Assistant｜></think>Factoring the quadratic polynomial gives (x - 2)(x - 3) = 0, so the two roots are",
    ),
    (
        "rust_code",
        "<｜begin▁of▁sentence｜><｜User｜>Write a generic binary search function in idiomatic Rust.<｜Assistant｜></think>```rust\npub fn binary_search<T: Ord>(slice: &[T], target: &T) -> Option<usize> {\n    let mut low = 0usize;",
    ),
    (
        "gauge_physics",
        "<｜begin▁of▁sentence｜><｜User｜>Why do orthogonal Hadamard rotations improve 4-bit weight quantization?<｜Assistant｜></think>Multiplying weights by an orthogonal Hadamard matrix spreads outlier spikes evenly across",
    ),
    (
        "reasoning_qa",
        "<｜begin▁of▁sentence｜><｜User｜>What is the capital of France and which major river runs through it?<｜Assistant｜></think>The capital of France is Paris, and the major river running through the city is the",
    ),
];

struct LayerRouterDev {
    layer: usize,
    bias: DevicePtr,
    bias_vl: DevicePtr,
}

/// Exact unpruned (`384/384` experts) upstream `MXFP4` streaming reference MoE.
///
/// Fetches only the active routed experts per layer via cached HTTP Range requests from
/// `deepseek-ai/DeepSeek-V4.1-Flash` and executes the exact FP32/BF16 reference `SwiGLU_10` math.
struct UpstreamMxfp4OracleMoe {
    gpu: SharedGpu,
    router_bf16: KernelHandle,
    router_f32: KernelHandle,
    route_topk: KernelHandle,
    routers: Vec<(usize, RouterF32)>,
    tables: Vec<LayerRouterDev>,
    all_mask: DevicePtr,
    logits_dev: DevicePtr,
    image_dev: DevicePtr,
    route_idx_dev: DevicePtr,
    route_w_dev: DevicePtr,
    max_t: usize,
    swiglu_limit: f32,
    route_scale: f32,
    cache_dir: PathBuf,
    pass_len: Mutex<usize>,
    _allocs: DeviceAllocs,
}

impl UpstreamMxfp4OracleMoe {
    fn new(
        shared: SharedGpu,
        store: &WeightStore,
        kernels: &Dsv41Kernels,
        num_layers: usize,
        max_t: usize,
        cache_dir: PathBuf,
    ) -> Result<Self> {
        fs::create_dir_all(&cache_dir)?;
        let gpu: &dyn GpuBackend = shared.as_ref();
        let stream = gpu.default_stream();
        let mut allocs = DeviceAllocs::owned(shared.clone());

        let mut routers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let r = RouterF32::load(store, l, HIDDEN, gpu, kernels, stream)?;
            allocs.adopt(r.gate_w);
            routers.push((l, r));
        }

        let router_bf16 = gpu.kernel(DECODE_MODULE, "dsv41_router_logits_decode_bf16w")?;
        let router_f32 = gpu.kernel(DECODE_MODULE, "dsv41_router_logits_decode")?;
        let route_topk = gpu.kernel(COMBINE_MODULE, ROUTE_TOPK_FN)?;

        let mut upload = |bytes: &[u8]| -> Result<DevicePtr> {
            let p = allocs.alloc(gpu, bytes.len().max(256))?;
            gpu.copy_h2d(bytes, p)?;
            Ok(p)
        };
        let all_mask = upload(&vec![1u8; ROUTER_EXPERTS])?;

        let mut tables = Vec::with_capacity(num_layers);
        for (layer, r) in &routers {
            let b_bytes: Vec<u8> = r.bias.iter().flat_map(|x| x.to_le_bytes()).collect();
            let bvl_bytes: Vec<u8> = r.bias_vl.iter().flat_map(|x| x.to_le_bytes()).collect();
            tables.push(LayerRouterDev {
                layer: *layer,
                bias: upload(&b_bytes)?,
                bias_vl: upload(&bvl_bytes)?,
            });
        }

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

        Ok(Self {
            gpu: shared,
            router_bf16,
            router_f32,
            route_topk,
            routers,
            tables,
            all_mask,
            logits_dev,
            image_dev,
            route_idx_dev,
            route_w_dev,
            max_t,
            swiglu_limit: 10.0,
            route_scale: 1.5,
            cache_dir,
            pass_len: Mutex::new(0),
            _allocs: allocs,
        })
    }

    /// Fetches any uncached active experts of `layer` via parallel HTTP Range requests into
    /// `cache_dir/L{layer:02}_E{eid:03}.mxfp4` (`18,800,640` bytes per expert).
    fn ensure_experts_cached(&self, layer: usize, unique_eids: &[usize]) -> Result<()> {
        let missing: Vec<usize> = unique_eids
            .iter()
            .copied()
            .filter(|&eid| {
                !self
                    .cache_dir
                    .join(format!("L{layer:02}_E{eid:03}.mxfp4"))
                    .is_file()
            })
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let shard_idx = layer + 3;
        let fname = format!("model-{shard_idx:05}-of-00048.safetensors");
        let eids_csv = missing
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let hf_repo = std::env::var("ATLAS_DSV41_KL_HF_REPO")
            .unwrap_or_else(|_| "deepseek-ai/DeepSeek-V4.1-Flash".to_owned());
        let py = format!(
            r#"
import concurrent.futures, json, os, struct, time, urllib.request
cache_dir = {cache_dir:?}
layer = {layer}
fname = "{fname}"
eids = [{eids_csv}]
hdr_cache = os.path.join(cache_dir, f"hdr_{{layer:02d}}.json")
url = f"https://huggingface.co/{hf_repo}/resolve/main/{{fname}}"

def open_retry(u, rng, tries=12):
    for a in range(tries):
        try:
            rq = urllib.request.Request(u, headers={{"Range": rng, "User-Agent": "flux-engine/1.3"}})
            with urllib.request.urlopen(rq, timeout=60) as r:
                return r.read(), r.geturl()
        except Exception:
            if a == tries - 1: raise
            time.sleep(min(2.0 * (a + 1), 15.0))

raw8, final_url = open_retry(url, "bytes=0-7")
hlen = struct.unpack("<Q", raw8)[0]
if os.path.exists(hdr_cache):
    hdr = json.load(open(hdr_cache))
else:
    hraw, _ = open_retry(final_url, f"bytes=8-{{8 + hlen - 1}}")
    hdr = json.loads(hraw)
    json.dump(hdr, open(hdr_cache, "w"))
base = 8 + hlen

def fetch_expert(eid):
    out_p = os.path.join(cache_dir, f"L{{layer:02d}}_E{{eid:03d}}.mxfp4")
    tmp_p = out_p + ".tmp"
    s1_s, s1_e = hdr[f"layers.{{layer}}.ffn.experts.{{eid}}.w1.scale"]["data_offsets"]
    s2_s, s2_e = hdr[f"layers.{{layer}}.ffn.experts.{{eid}}.w2.scale"]["data_offsets"]
    s3_s, s3_e = hdr[f"layers.{{layer}}.ffn.experts.{{eid}}.w3.scale"]["data_offsets"]
    w1_s, w1_e = hdr[f"layers.{{layer}}.ffn.experts.{{eid}}.w1.weight"]["data_offsets"]
    w2_s, w2_e = hdr[f"layers.{{layer}}.ffn.experts.{{eid}}.w2.weight"]["data_offsets"]
    w3_s, w3_e = hdr[f"layers.{{layer}}.ffn.experts.{{eid}}.w3.weight"]["data_offsets"]
    if s1_e == s2_s and s2_e == s3_s and w1_e == w2_s and w2_e == w3_s:
        sb, _ = open_retry(final_url, f"bytes={{base + s1_s}}-{{base + s3_e - 1}}")
        wb, _ = open_retry(final_url, f"bytes={{base + w1_s}}-{{base + w3_e - 1}}")
        s1_len, s2_len = s1_e - s1_s, s2_e - s2_s
        w1_len, w2_len = w1_e - w1_s, w2_e - w2_s
        parts = [
            wb[:w1_len], sb[:s1_len],
            wb[w1_len + w2_len:], sb[s1_len + s2_len:],
            wb[w1_len:w1_len + w2_len], sb[s1_len:s1_len + s2_len],
        ]
    else:
        parts = []
        for p in ("w1", "w3", "w2"):
            for t in ("weight", "scale"):
                k = f"layers.{{layer}}.ffn.experts.{{eid}}.{{p}}.{{t}}"
                s, e = hdr[k]["data_offsets"]
                b, _ = open_retry(final_url, f"bytes={{base + s}}-{{base + e - 1}}")
                if len(b) != e - s: raise RuntimeError("short read")
                parts.append(b)
    with open(tmp_p, "wb") as f:
        for b in parts: f.write(b)
        f.flush()
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    os.replace(tmp_p, out_p)

with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
    list(ex.map(fetch_expert, eids))
"#,
            cache_dir = self.cache_dir
        );
        let status = Command::new("python3").arg("-c").arg(&py).status()?;
        ensure!(
            status.success(),
            "failed fetching upstream MXFP4 experts for layer {layer}"
        );
        Ok(())
    }
}

fn read_file_no_page_cache(path: &Path) -> Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len() as usize;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        // SAFETY: `file` is a valid open file descriptor; `POSIX_FADV_DONTNEED = 4` drops clean
        // page-cache pages immediately so GB10 unified memory is not consumed by expert cache files.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), 0, 0, 4);
        }
    }
    Ok(buf)
}

#[inline]
fn round_bf16(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn mxfp4_matvec_row(w_packed: &[u8], s_ue8m0: &[u8], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    let half_k = k / 2;
    let groups = k / 32;
    let mut out = vec![0.0f32; n];
    for (r, out_val) in out.iter_mut().enumerate() {
        let wr = &w_packed[r * half_k..(r + 1) * half_k];
        let sr = &s_ue8m0[r * groups..(r + 1) * groups];
        let mut acc = 0.0f32;
        for g in 0..groups {
            let scale = f32::from_bits((u32::from(sr[g])) << 23); // exact 2^(s - 127) for normal UE8M0
            let wb = &wr[g * 16..(g + 1) * 16];
            let xb = &x[g * 32..(g + 1) * 32];
            let mut p = 0.0f32;
            for j in 0..16 {
                let byte = wb[j];
                let w0 = E2M1_LUT[usize::from(byte & 0x0F)];
                let w1 = E2M1_LUT[usize::from(byte >> 4)];
                p += w0 * xb[2 * j] + w1 * xb[2 * j + 1];
            }
            acc += p * scale;
        }
        *out_val = round_bf16(acc);
    }
    out
}

impl V41RoutedMoe for UpstreamMxfp4OracleMoe {
    fn begin_pass(&self, token_ids: &[u32]) -> Result<()> {
        *self.pass_len.lock().expect("pass_len poisoned") = token_ids.len();
        Ok(())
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
            "invalid t={t} (max={})",
            self.max_t
        );
        let gpu = self.gpu.as_ref();
        let router = &self
            .routers
            .iter()
            .find(|(l, _)| *l == layer)
            .context("missing router")?
            .1;
        let tb = self
            .tables
            .iter()
            .find(|tb| tb.layer == layer)
            .context("missing bias table")?;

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

        gpu.memset(self.image_dev, 0, t)?;
        KernelLaunch::new(gpu, self.route_topk)
            .block([128, 1, 1])
            .grid([t as u32, 1, 1])
            .arg_ptr(self.logits_dev)
            .arg_ptr(tb.bias)
            .arg_ptr(tb.bias_vl)
            .arg_ptr(self.image_dev)
            .arg_ptr(self.all_mask)
            .arg_ptr(self.route_idx_dev)
            .arg_ptr(self.route_w_dev)
            .arg_u32(TOP_K as u32)
            .arg_f32(self.route_scale)
            .launch(ops.stream)?;

        gpu.synchronize(ops.stream)?;

        let mut y_raw = vec![0u8; t * HIDDEN * 2];
        let mut idx_raw = vec![0u8; t * TOP_K * 4];
        let mut rw_raw = vec![0u8; t * TOP_K * 4];
        gpu.copy_d2h(y, &mut y_raw)?;
        gpu.copy_d2h(self.route_idx_dev, &mut idx_raw)?;
        gpu.copy_d2h(self.route_w_dev, &mut rw_raw)?;

        let y_f32: Vec<f32> = y_raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let route_eids: Vec<usize> = idx_raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
            .collect();
        let route_ws: Vec<f32> = rw_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let unique_eids: Vec<usize> = route_eids
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        self.ensure_experts_cached(layer, &unique_eids)?;

        let w13_wb = INTER * (HIDDEN / 2);
        let w13_sb = INTER * (HIDDEN / 32);
        let w2_wb = HIDDEN * (INTER / 2);
        let w2_sb = HIDDEN * (INTER / 32);

        // Group (tok, rw) picks by unique expert `eid` so each expert file is read ONCE per call!
        let mut by_eid: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for tok in 0..t {
            for k in 0..TOP_K {
                let p = tok * TOP_K + k;
                by_eid
                    .entry(route_eids[p])
                    .or_default()
                    .push((tok, route_ws[p]));
            }
        }
        let eid_groups: Vec<(usize, Vec<(usize, f32)>)> = by_eid.into_iter().collect();

        let limit = self.swiglu_limit;
        let cache_dir = &self.cache_dir;
        let n_workers = 16usize;
        let chunk_sz = eid_groups.len().div_ceil(n_workers).max(1);

        let pick_downs: Vec<(usize, Vec<f32>)> = thread::scope(|s| -> Result<Vec<_>> {
            let mut handles = Vec::new();
            for e_chunk in eid_groups.chunks(chunk_sz) {
                let y_ref = &y_f32;
                handles.push(s.spawn(move || -> Result<Vec<(usize, Vec<f32>)>> {
                    let mut local = Vec::new();
                    for (eid, picks) in e_chunk {
                        let blob = read_file_no_page_cache(
                            &cache_dir.join(format!("L{layer:02}_E{eid:03}.mxfp4")),
                        )?;
                        let mut off = 0usize;
                        let w1_w = &blob[off..off + w13_wb];
                        off += w13_wb;
                        let w1_s = &blob[off..off + w13_sb];
                        off += w13_sb;
                        let w3_w = &blob[off..off + w13_wb];
                        off += w13_wb;
                        let w3_s = &blob[off..off + w13_sb];
                        off += w13_sb;
                        let w2_w = &blob[off..off + w2_wb];
                        off += w2_wb;
                        let w2_s = &blob[off..off + w2_sb];

                        for &(tok, rw) in picks {
                            let x_row = &y_ref[tok * HIDDEN..(tok + 1) * HIDDEN];
                            let g_vec = mxfp4_matvec_row(w1_w, w1_s, x_row, INTER, HIDDEN);
                            let u_vec = mxfp4_matvec_row(w3_w, w3_s, x_row, INTER, HIDDEN);

                            let mut h_vec = vec![0.0f32; INTER];
                            for i in 0..INTER {
                                let g = g_vec[i].min(limit);
                                let u = u_vec[i].clamp(-limit, limit);
                                let sig = 1.0 / (1.0 + (-g).exp());
                                h_vec[i] = round_bf16(((g * sig) * u) * rw);
                            }
                            let down = mxfp4_matvec_row(w2_w, w2_s, &h_vec, HIDDEN, INTER);
                            local.push((tok, down));
                        }
                    }
                    Ok(local)
                }));
            }
            let mut all = Vec::with_capacity(t * TOP_K);
            for h in handles {
                all.extend(h.join().expect("oracle worker panicked")?);
            }
            Ok(all)
        })?;

        let mut sums = vec![0.0f32; t * HIDDEN];
        for (tok, down) in pick_downs {
            let dst = &mut sums[tok * HIDDEN..(tok + 1) * HIDDEN];
            for c in 0..HIDDEN {
                dst[c] += down[c];
            }
        }
        let out_bytes: Vec<u8> = sums
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        gpu.copy_h2d(&out_bytes, out)?;
        Ok(())
    }
}

fn collect_model_logits(model: &Dsv41Model, prompt_tokens: &[Vec<u32>]) -> Result<Vec<u16>> {
    let total_positions = prompt_tokens.len() * (1 + DECODE_STEPS_PER_PROMPT);
    let mut all_u16 = Vec::with_capacity(total_positions * VOCAB);
    let stream = model.default_stream();
    let mut raw_row = vec![0u8; VOCAB * 2];

    for (p_idx, toks) in prompt_tokens.iter().enumerate() {
        ensure!(
            toks.len() > DECODE_STEPS_PER_PROMPT + 4,
            "prompt {p_idx} too short: {} tokens",
            toks.len()
        );
        let split = toks.len() - DECODE_STEPS_PER_PROMPT;
        let t0 = Instant::now();
        let mut seq = model.alloc_sequence()?;

        let ptr0 = model.prefill(&toks[..split], &mut seq, stream)?;
        model.synchronize_stream(stream)?;
        model.copy_logits_to_host(ptr0, &mut raw_row)?;
        all_u16.extend(
            raw_row
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]])),
        );

        for &dtok in &toks[split..] {
            let ptr = model.decode(dtok, &mut seq, stream)?;
            model.synchronize_stream(stream)?;
            model.copy_logits_to_host(ptr, &mut raw_row)?;
            all_u16.extend(
                raw_row
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]])),
            );
        }

        model.free_sequence(&mut seq)?;
        println!(
            "  [Prompt {}/{}] {} positions evaluated in {:.2}s",
            p_idx + 1,
            prompt_tokens.len(),
            1 + DECODE_STEPS_PER_PROMPT,
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(all_u16)
}

#[derive(Debug)]
struct KlReport {
    mean_kl_fwd: f64,
    median_kl_fwd: f64,
    p90_kl_fwd: f64,
    max_kl_fwd: f64,
    mean_kl_rev: f64,
    mean_jsd: f64,
    top1_match_rate: f64,
    top5_overlap_rate: f64,
    mean_logit_cos: f64,
}

fn compute_kl_metrics(ref_u16: &[u16], cand_u16: &[u16], n_pos: usize) -> KlReport {
    assert_eq!(ref_u16.len(), n_pos * VOCAB);
    assert_eq!(cand_u16.len(), n_pos * VOCAB);

    let mut fwd_kls = Vec::with_capacity(n_pos);
    let mut rev_kls = Vec::with_capacity(n_pos);
    let mut jsds = Vec::with_capacity(n_pos);
    let mut cos_list = Vec::with_capacity(n_pos);
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;

    for pos in 0..n_pos {
        let r_slice = &ref_u16[pos * VOCAB..(pos + 1) * VOCAB];
        let c_slice = &cand_u16[pos * VOCAB..(pos + 1) * VOCAB];

        let r_f64: Vec<f64> = r_slice
            .iter()
            .map(|&b| f64::from(bf16::from_bits(b).to_f32()))
            .collect();
        let c_f64: Vec<f64> = c_slice
            .iter()
            .map(|&b| f64::from(bf16::from_bits(b).to_f32()))
            .collect();

        // Logit cosine similarity (mean-centered Pearson / raw cosine)
        let r_mean = r_f64.iter().sum::<f64>() / (VOCAB as f64);
        let c_mean = c_f64.iter().sum::<f64>() / (VOCAB as f64);
        let (mut dot, mut nr, mut nc) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..VOCAB {
            let dr = r_f64[i] - r_mean;
            let dc = c_f64[i] - c_mean;
            dot += dr * dc;
            nr += dr * dr;
            nc += dc * dc;
        }
        cos_list.push(dot / (nr.sqrt() * nc.sqrt()).max(1e-30));

        // Exact FP64 log-softmax for P_ref and P_cand
        let r_max = r_f64.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let c_max = c_f64.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let r_lse = r_max + r_f64.iter().map(|&x| (x - r_max).exp()).sum::<f64>().ln();
        let c_lse = c_max + c_f64.iter().map(|&x| (x - c_max).exp()).sum::<f64>().ln();

        let mut kl_fwd = 0.0f64;
        let mut kl_rev = 0.0f64;
        let mut jsd = 0.0f64;
        for i in 0..VOCAB {
            let log_p = r_f64[i] - r_lse;
            let log_q = c_f64[i] - c_lse;
            let p = log_p.exp();
            let q = log_q.exp();
            if p > 0.0 {
                kl_fwd += p * (log_p - log_q);
            }
            if q > 0.0 {
                kl_rev += q * (log_q - log_p);
            }
            let m = 0.5 * (p + q);
            if m > 0.0 {
                let term_p = if p > 0.0 { p * (log_p - m.ln()) } else { 0.0 };
                let term_q = if q > 0.0 { q * (log_q - m.ln()) } else { 0.0 };
                jsd += 0.5 * (term_p + term_q);
            }
        }
        fwd_kls.push(kl_fwd.max(0.0));
        rev_kls.push(kl_rev.max(0.0));
        jsds.push(jsd.max(0.0));

        // Top-5 indices
        let mut r_idx: Vec<usize> = (0..VOCAB).collect();
        let mut c_idx: Vec<usize> = (0..VOCAB).collect();
        r_idx.select_nth_unstable_by(5, |&a, &b| r_f64[b].total_cmp(&r_f64[a]));
        c_idx.select_nth_unstable_by(5, |&a, &b| c_f64[b].total_cmp(&c_f64[a]));
        r_idx[..5].sort_by(|&a, &b| r_f64[b].total_cmp(&r_f64[a]));
        c_idx[..5].sort_by(|&a, &b| c_f64[b].total_cmp(&c_f64[a]));

        if r_idx[0] == c_idx[0] {
            top1_hits += 1;
        }
        if c_idx[..5].contains(&r_idx[0]) {
            top5_hits += 1;
        }
    }

    fwd_kls.sort_by(|a, b| a.total_cmp(b));
    let mean_kl_fwd = fwd_kls.iter().sum::<f64>() / (n_pos as f64);
    let median_kl_fwd = fwd_kls[n_pos / 2];
    let p90_kl_fwd = fwd_kls[((n_pos * 9) / 10).min(n_pos - 1)];
    let max_kl_fwd = fwd_kls[n_pos - 1];

    KlReport {
        mean_kl_fwd,
        median_kl_fwd,
        p90_kl_fwd,
        max_kl_fwd,
        mean_kl_rev: rev_kls.iter().sum::<f64>() / (n_pos as f64),
        mean_jsd: jsds.iter().sum::<f64>() / (n_pos as f64),
        top1_match_rate: (top1_hits as f64) / (n_pos as f64),
        top5_overlap_rate: (top5_hits as f64) / (n_pos as f64),
        mean_logit_cos: cos_list.iter().sum::<f64>() / (n_pos as f64),
    }
}

fn main() -> Result<()> {
    let model_dir_buf = PathBuf::from(
        std::env::var("ATLAS_DSV41_KL_MODEL_DIR")
            .unwrap_or_else(|_| "/models/DeepSeek-V4.1-Flash-Next-DGX-Spark-512K".to_owned()),
    );
    let model_dir = model_dir_buf.as_path();
    let cache_dir = PathBuf::from(
        std::env::var("ATLAS_DSV41_KL_CACHE_DIR")
            .unwrap_or_else(|_| "/tmp/dsv41_kl_oracle_cache".to_owned()),
    );
    fs::create_dir_all(&cache_dir)?;

    let tokenizer = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("loading tokenizer.json: {e}"))?;
    let mut prompt_tokens = Vec::with_capacity(EVAL_PROMPTS.len());
    for (name, text) in &EVAL_PROMPTS {
        let enc = tokenizer
            .encode(*text, false)
            .map_err(|e| anyhow::anyhow!("encoding {name}: {e}"))?;
        let ids: Vec<u32> = enc.get_ids().to_vec();
        println!("Prompt `{name}`: {} tokens", ids.len());
        prompt_tokens.push(ids);
    }
    let n_pos = prompt_tokens.len() * (1 + DECODE_STEPS_PER_PROMPT);

    let config = parse_config(&fs::read_to_string(model_dir.join("config.json"))?)?;
    ensure!(
        config.vocab_size == VOCAB,
        "vocab_size {} != {VOCAB}",
        config.vocab_size
    );

    let backend = Arc::new(AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules())?);
    let shared: SharedGpu = backend.clone();
    let mut loader = SafetensorsLoader::new();
    loader.extra_skip = Some(Arc::new(|name: &str| {
        skip_tensor_for_serving(name) || name.contains(".ffn.experts.")
    }));
    let store = loader.load(model_dir, backend.as_ref(), 0)?;

    // Phase 1: Obtain exact 40-layer unpruned upstream MXFP4 reference logits (cached on disk!)
    let ref_logits_path = cache_dir.join("ref_logits_24x129280_v1.bf16");
    let ref_u16: Vec<u16> = if ref_logits_path.is_file()
        && fs::metadata(&ref_logits_path)?.len() == (n_pos * VOCAB * 2) as u64
    {
        println!(
            "\n[Phase 1] Loaded cached 40-layer unpruned MXFP4 reference logits from {}",
            ref_logits_path.display()
        );
        fs::read(&ref_logits_path)?
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    } else {
        println!(
            "\n[Phase 1] Computing exact 40-layer unpruned (`384/384`) upstream MXFP4 reference logits..."
        );
        let fwd_kernels = Dsv41Kernels::load(backend.as_ref())?;
        let max_prompt_t = prompt_tokens.iter().map(Vec::len).max().unwrap_or(64);
        let oracle_moe = UpstreamMxfp4OracleMoe::new(
            shared.clone(),
            &store,
            &fwd_kernels,
            config.num_hidden_layers,
            max_prompt_t,
            cache_dir.clone(),
        )?;
        let oracle_model = Dsv41Model::new_with_custom_moe(
            &config,
            &store,
            shared.clone(),
            model_dir,
            2048,
            512,
            Box::new(oracle_moe),
        )?;
        let ref_vec = collect_model_logits(&oracle_model, &prompt_tokens)?;
        drop(oracle_model);

        let ref_bytes: Vec<u8> = ref_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(&ref_logits_path, &ref_bytes)?;
        // Clean temporary per-expert `.mxfp4` blobs to free `/tmp` immediately!
        if let Ok(rd) = fs::read_dir(&cache_dir) {
            for ent in rd.flatten() {
                if ent.path().extension().and_then(|s| s.to_str()) == Some("mxfp4") {
                    let _ = fs::remove_file(ent.path());
                }
            }
        }
        println!(
            "[Phase 1 DONE] Saved exact 40-layer MXFP4 reference logits to {}",
            ref_logits_path.display()
        );
        ref_vec
    };

    // Negative Control: cyclic vocabulary shift must FAIL with large KL (`>> 2.0 nats`)
    let mut neg_u16 = ref_u16.clone();
    for pos in 0..n_pos {
        neg_u16[pos * VOCAB..(pos + 1) * VOCAB].rotate_left(137);
    }
    let neg_rep = compute_kl_metrics(&ref_u16, &neg_u16, n_pos);
    println!(
        "\n[Negative Control (Permuted Logits)] mean KL(P_true || P_neg) = {:.4} nats, top-1 = {:.1}% (MUST FAIL)",
        neg_rep.mean_kl_fwd,
        neg_rep.top1_match_rate * 100.0
    );
    ensure!(
        neg_rep.mean_kl_fwd > 2.0,
        "negative control failed to produce high KL: {}",
        neg_rep.mean_kl_fwd
    );

    // Phase 2: Evaluate production `Dsv41Model` (`fq4-k384` `DFloat4` + Tiered UMA/NVMe)!
    println!(
        "\n[Phase 2] Evaluating production 40-layer `Dsv41Model` (`fq4-k384`, `384/384` experts)..."
    );
    let fq4_model = Dsv41Model::new(&config, &store, shared, model_dir, 4096, 512)?;
    let fq4_u16 = collect_model_logits(&fq4_model, &prompt_tokens)?;
    drop(fq4_model);

    let rep = compute_kl_metrics(&ref_u16, &fq4_u16, n_pos);
    println!("\n===========================================================================");
    println!("  40-LAYER `DeepSeek-V4.1-Flash` (`545B`, `384/384` Experts) KL VALIDATION ");
    println!("===========================================================================");
    println!("  Evaluated Positions : {n_pos} (`4` prompts x `6` prefill+decode steps, V=129,280)");
    println!("  Mean Forward KL     : {:.5} nats", rep.mean_kl_fwd);
    println!("  Median Forward KL   : {:.5} nats", rep.median_kl_fwd);
    println!("  P90 Forward KL      : {:.5} nats", rep.p90_kl_fwd);
    println!("  Max Forward KL      : {:.5} nats", rep.max_kl_fwd);
    println!("  Mean Reverse KL     : {:.5} nats", rep.mean_kl_rev);
    println!("  Mean Jensen-Shannon : {:.5} nats", rep.mean_jsd);
    println!(
        "  Top-1 Argmax Match  : {:.2}%",
        rep.top1_match_rate * 100.0
    );
    println!(
        "  Top-1 in Cand Top-5 : {:.2}%",
        rep.top5_overlap_rate * 100.0
    );
    println!("  Mean Logit Pearson  : {:.6}", rep.mean_logit_cos);
    println!("===========================================================================");

    ensure!(
        rep.mean_kl_fwd < 0.25,
        "KL GATE FAILED: mean KL(P_true || P_fq4) = {:.5} nats exceeds 0.25 threshold",
        rep.mean_kl_fwd
    );
    println!("PASS: 40-Layer DeepSeek-V4.1-Flash (`fq4_dfloat4_moe_sm121`) KL Gate PASSED!");
    Ok(())
}
