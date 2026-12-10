// SPDX-License-Identifier: AGPL-3.0-only

//! Full 45-Layer Teacher-Forced **KL Divergence Validation Gate** (`glm53_kl_gate`) for
//! Zero-Pruning (`288/288` experts = `0%` pruning) `GLM-5.3-Flash` (`320B`) on 1x DGX Spark.
//!
//! Compares full-vocabulary (`V = 154,880`) next-token probability distributions `P_fq4(v | x_<t)`
//! produced by `Glm53Exl3Model` (`fq4-k288` `DFloat4` + tiered UMA/NVMe `fq4_dfloat4_moe_sm121`)
//! against the **exact 45-layer unpruned upstream `[128, 128]` block-scaled `F8_E4M3`
//! (`zai-org/GLM-5.3-Flash`) oracle** `P_true(v | x_<t)` across 24 multi-domain prefill +
//! teacher-forced decode positions (Algebra, Idiomatic Rust, Gauge Physics, and Factual QA),
//! plus a mandatory negative control.
//!
//! Usage:
//!   PATH="/usr/local/cuda/bin:$PATH" ATLAS_TARGET_MODEL=glm5.3-flash ATLAS_TARGET_QUANT=exl3 \
//!     ATLAS_GLM53_LAYER_MAJOR_PREFILL=1 \
//!     cargo run --release -p spark-model --example glm53_kl_gate

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::Value;
use spark_model::model::glm53::Glm53Exl3Model;
use spark_model::traits::Model;
use spark_model::weight_loader::Glm53CustomRoutedMoe;
use spark_model::weight_loader::glm53_fq4::{Glm53Fq4LoadedSpine, build_glm53_fq4_concrete};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

const HIDDEN: usize = 4096;
const INTER: usize = 2048;
const EXPERTS: usize = 288;
const TOP_K: usize = 8;
const VOCAB: usize = 154_880;
const DECODE_STEPS_PER_PROMPT: usize = 5;

const EVAL_PROMPTS: [(&str, &str); 4] = [
    (
        "algebra",
        "[gMASK]<sop><|user|>\nSolve x^2 - 5x + 6 = 0 algebraically.<|assistant|>\n<think></think>Factoring the quadratic polynomial gives (x - 2)(x - 3) = 0, so the two roots are",
    ),
    (
        "rust_code",
        "[gMASK]<sop><|user|>\nWrite a generic binary search function in idiomatic Rust.<|assistant|>\n<think></think>```rust\npub fn binary_search<T: Ord>(slice: &[T], target: &T) -> Option<usize> {\n    let mut low = 0usize;",
    ),
    (
        "gauge_physics",
        "[gMASK]<sop><|user|>\nWhy do orthogonal Hadamard rotations improve 4-bit weight quantization?<|assistant|>\n<think></think>Multiplying weights by an orthogonal Hadamard matrix spreads outlier spikes evenly across",
    ),
    (
        "reasoning_qa",
        "[gMASK]<sop><|user|>\nWhat is the capital of France and which major river runs through it?<|assistant|>\n<think></think>The capital of France is Paris, and the major river running through the city is the",
    ),
];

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
        // SAFETY: `file` is a valid open descriptor; `POSIX_FADV_DONTNEED = 4` drops clean cache pages.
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

#[inline]
fn decode_fp8_e4m3fn(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    let mag = if exp == 0 {
        f32::from(man) * (1.0 / 512.0)
    } else if exp == 15 && man == 7 {
        0.0
    } else {
        (1.0 + f32::from(man) * 0.125) * 2.0f32.powi(i32::from(exp) - 7)
    };
    sign * mag
}

fn fp8_blk128_matvec(
    w_fp8: &[u8],
    s_inv_bytes: &[u8],
    x: &[f32],
    n: usize,
    k: usize,
    lut: &[f32; 256],
) -> Vec<f32> {
    let k_blks = k / 128;
    let mut out = vec![0.0f32; n];
    for (r, out_val) in out.iter_mut().enumerate() {
        let rb = r >> 7;
        let wr = &w_fp8[r * k..(r + 1) * k];
        let mut acc = 0.0f32;
        for kb in 0..k_blks {
            let s_off = (rb * k_blks + kb) * 4;
            let sc = f32::from_le_bytes([
                s_inv_bytes[s_off],
                s_inv_bytes[s_off + 1],
                s_inv_bytes[s_off + 2],
                s_inv_bytes[s_off + 3],
            ]);
            let wb = &wr[kb * 128..(kb + 1) * 128];
            let xb = &x[kb * 128..(kb + 1) * 128];
            let mut block_sum = 0.0f32;
            for j in 0..128 {
                block_sum += lut[usize::from(wb[j])] * xb[j];
            }
            acc += block_sum * sc;
        }
        *out_val = round_bf16(acc);
    }
    out
}

/// Exact unpruned (`288/288` experts) upstream `[128, 128]` block-scaled `F8_E4M3` streaming
/// reference MoE for `zai-org/GLM-5.3-Flash`.
struct UpstreamFp8OracleMoe {
    weight_map: HashMap<String, String>,
    cache_dir: PathBuf,
    fp8_lut: [f32; 256],
}

impl UpstreamFp8OracleMoe {
    fn new(meta_dir: &Path, cache_dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&cache_dir)?;
        let idx: Value =
            serde_json::from_slice(&fs::read(meta_dir.join("model.safetensors.index.json"))?)?;
        let wm_obj = idx["weight_map"].as_object().context("weight_map")?;
        let mut weight_map = HashMap::with_capacity(wm_obj.len());
        for (k, v) in wm_obj {
            if k.contains(".mlp.experts.") {
                weight_map.insert(k.clone(), v.as_str().context("shard")?.to_string());
            }
        }
        let mut fp8_lut = [0.0f32; 256];
        for (b, slot) in fp8_lut.iter_mut().enumerate() {
            *slot = decode_fp8_e4m3fn(b as u8);
        }
        Ok(Self {
            weight_map,
            cache_dir,
            fp8_lut,
        })
    }

    /// Trims cached `.fp8` expert blobs BEFORE `missing` is computed, never touching `layer`,
    /// capping cache size at 85 GiB (`>= 47 GiB` NVMe remains free while holding ~3,600 experts).
    fn trim_cache_before_lookup(&self, layer: usize) {
        const MAX_CACHE_BYTES: u64 = 85 * 1024 * 1024 * 1024;
        const TARGET_CACHE_BYTES: u64 = 72 * 1024 * 1024 * 1024;
        let cur_prefix = format!("L{layer:02}_E");
        let Ok(rd) = fs::read_dir(&self.cache_dir) else {
            return;
        };
        let mut entries = Vec::new();
        let mut total_bytes = 0u64;
        for ent in rd.flatten() {
            let path = ent.path();
            if path.extension().and_then(|s| s.to_str()) != Some("fp8") {
                continue;
            }
            let Ok(meta) = ent.metadata() else {
                continue;
            };
            let sz = meta.len();
            total_bytes += sz;
            let fname = ent.file_name();
            if fname.to_string_lossy().starts_with(&cur_prefix) {
                continue;
            }
            let mtime = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            entries.push((mtime, sz, path));
        }
        if total_bytes > MAX_CACHE_BYTES {
            entries.sort_by_key(|(m, _, _)| *m);
            for (_, sz, p) in entries {
                if total_bytes <= TARGET_CACHE_BYTES {
                    break;
                }
                if fs::remove_file(&p).is_ok() {
                    total_bytes = total_bytes.saturating_sub(sz);
                }
            }
        }
    }

    /// Fetches any uncached active experts of `layer` via parallel HTTP Range requests into
    /// `cache_dir/L{layer:02}_E{eid:03}.fp8` (`[gate_w | gate_s | up_w | up_s | down_w | down_s]`).
    fn ensure_experts_cached(&self, layer: usize, unique_eids: &[usize]) -> Result<()> {
        self.trim_cache_before_lookup(layer);
        let missing: Vec<usize> = unique_eids
            .iter()
            .copied()
            .filter(|&eid| {
                !self
                    .cache_dir
                    .join(format!("L{layer:02}_E{eid:03}.fp8"))
                    .is_file()
            })
            .collect();
        if missing.is_empty() {
            return Ok(());
        }

        // Build per-expert shard table for Python Range fetcher
        let mut spec_entries = Vec::with_capacity(missing.len());
        for &eid in &missing {
            let pfx = format!("model.language_model.layers.{layer}.mlp.experts.{eid}");
            let s_gate = self
                .weight_map
                .get(&format!("{pfx}.gate_proj.weight"))
                .context("missing gate_proj in index")?;
            let s_up = self
                .weight_map
                .get(&format!("{pfx}.up_proj.weight"))
                .context("missing up_proj in index")?;
            let s_down = self
                .weight_map
                .get(&format!("{pfx}.down_proj.weight"))
                .context("missing down_proj in index")?;
            spec_entries.push(format!("({eid}, {s_gate:?}, {s_up:?}, {s_down:?})"));
        }
        let specs_py = spec_entries.join(", ");

        let py = format!(
            r#"
import concurrent.futures, json, os, struct, threading, time
import requests
from requests.adapters import HTTPAdapter

cache_dir = {cache_dir:?}
layer = {layer}
specs = [{specs_py}]
hdr_lock = threading.Lock()
hdr_mem = {{}}

sess = requests.Session()
adapter = HTTPAdapter(pool_connections=16, pool_maxsize=24)
sess.mount("https://", adapter)
sess.mount("http://", adapter)

def open_retry(u, rng, tries=12):
    for a in range(tries):
        try:
            r = sess.get(
                u,
                headers={{"Range": rng, "User-Agent": "flux-engine/1.3"}},
                timeout=60,
                allow_redirects=True,
            )
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {{r.status_code}}")
            return r.content, r.url
        except Exception:
            if a == tries - 1: raise
            time.sleep(min(2.0 * (a + 1), 15.0))

def get_shard_meta(sname):
    with hdr_lock:
        if sname in hdr_mem:
            return hdr_mem[sname]
        hfile = os.path.join(cache_dir, f"hdr_{{sname}}.json")
        url = f"https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/{{sname}}"
        raw8, final_url = open_retry(url, "bytes=0-7")
        hlen = struct.unpack("<Q", raw8)[0]
        hdr = None
        if os.path.exists(hfile):
            try:
                with open(hfile) as f:
                    hdr = json.load(f)
            except Exception:
                hdr = None
        if hdr is None:
            hraw, _ = open_retry(final_url, f"bytes=8-{{8 + hlen - 1}}")
            hdr = json.loads(hraw)
            htmp = f"{{hfile}}.{{os.getpid()}}.tmp"
            with open(htmp, "w") as f:
                json.dump(hdr, f)
            os.replace(htmp, hfile)
        val = (final_url, 8 + hlen, hdr)
        hdr_mem[sname] = val
        return val

for sname in sorted({{s for _, sg, su, sd in specs for s in (sg, su, sd)}}):
    get_shard_meta(sname)

def fetch_expert(spec):
    eid, sg, su, sd = spec
    out_p = os.path.join(cache_dir, f"L{{layer:02d}}_E{{eid:03d}}.fp8")
    tmp_p = out_p + ".tmp"
    pfx = f"model.language_model.layers.{{layer}}.mlp.experts.{{eid}}"
    if sg == su == sd:
        furl, base, hdr = get_shard_meta(sg)
        dw_s, dw_e = hdr[f"{{pfx}}.down_proj.weight"]["data_offsets"]
        ds_s, ds_e = hdr[f"{{pfx}}.down_proj.weight_scale_inv"]["data_offsets"]
        gw_s, gw_e = hdr[f"{{pfx}}.gate_proj.weight"]["data_offsets"]
        gs_s, gs_e = hdr[f"{{pfx}}.gate_proj.weight_scale_inv"]["data_offsets"]
        uw_s, uw_e = hdr[f"{{pfx}}.up_proj.weight"]["data_offsets"]
        us_s, us_e = hdr[f"{{pfx}}.up_proj.weight_scale_inv"]["data_offsets"]
        if dw_e == ds_s and ds_e == gw_s and gw_e == gs_s and gs_e == uw_s and uw_e == us_s:
            blob, _ = open_retry(furl, f"bytes={{base + dw_s}}-{{base + us_e - 1}}")
            if len(blob) != us_e - dw_s: raise RuntimeError("short contiguous read")
            parts = [
                blob[gw_s - dw_s : gs_e - dw_s],
                blob[uw_s - dw_s : us_e - dw_s],
                blob[0 : ds_e - dw_s],
            ]
            with open(tmp_p, "wb") as f:
                for b in parts: f.write(b)
                f.flush()
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            os.replace(tmp_p, out_p)
            return

    parts = []
    for proj, sname in (("gate_proj", sg), ("up_proj", su), ("down_proj", sd)):
        furl, base, hdr = get_shard_meta(sname)
        for suf in ("weight", "weight_scale_inv"):
            s, e = hdr[f"{{pfx}}.{{proj}}.{{suf}}"]["data_offsets"]
            b, _ = open_retry(furl, f"bytes={{base + s}}-{{base + e - 1}}")
            if len(b) != e - s: raise RuntimeError("short read")
            parts.append(b)
    with open(tmp_p, "wb") as f:
        for b in parts: f.write(b)
        f.flush()
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    os.replace(tmp_p, out_p)

with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
    list(ex.map(fetch_expert, specs))
"#,
            cache_dir = self.cache_dir
        );
        let status = Command::new("python3").arg("-c").arg(&py).status()?;
        ensure!(
            status.success(),
            "failed fetching upstream FP8 experts for GLM-5.3 layer {layer}"
        );
        Ok(())
    }
}

impl Glm53CustomRoutedMoe for UpstreamFp8OracleMoe {
    fn forward_routed_and_combine(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        rows: u32,
        input_bf16: DevicePtr,
        route_ids_u32: DevicePtr,
        route_weights_f32: DevicePtr,
        shared_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let t = rows as usize;
        gpu.synchronize(stream)?;

        let mut in_raw = vec![0u8; t * HIDDEN * 2];
        let mut sh_raw = vec![0u8; t * HIDDEN * 2];
        let mut idx_raw = vec![0u8; t * TOP_K * 4];
        let mut rw_raw = vec![0u8; t * TOP_K * 4];
        gpu.copy_d2h(input_bf16, &mut in_raw)?;
        gpu.copy_d2h(shared_bf16, &mut sh_raw)?;
        gpu.copy_d2h(route_ids_u32, &mut idx_raw)?;
        gpu.copy_d2h(route_weights_f32, &mut rw_raw)?;

        let in_f32: Vec<f32> = in_raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let sh_f32: Vec<f32> = sh_raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let route_eids: Vec<usize> = idx_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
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
        for &eid in &unique_eids {
            ensure!(eid < EXPERTS, "out-of-range expert {eid}");
        }
        self.ensure_experts_cached(layer, &unique_eids)?;

        let w13_wb = INTER * HIDDEN;
        let w13_sb = (INTER / 128) * (HIDDEN / 128) * 4;
        let w2_wb = HIDDEN * INTER;
        let w2_sb = (HIDDEN / 128) * (INTER / 128) * 4;

        let mut by_eid: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for tok in 0..t {
            for slot in 0..TOP_K {
                let p = tok * TOP_K + slot;
                by_eid.entry(route_eids[p]).or_default().push((tok, slot));
            }
        }
        let eid_groups: Vec<(usize, Vec<(usize, usize)>)> = by_eid.into_iter().collect();

        let cache_dir = &self.cache_dir;
        let lut = &self.fp8_lut;
        let chunk_sz = eid_groups.len().div_ceil(16).max(1);

        let slot_downs: Vec<(usize, usize, Vec<f32>)> = thread::scope(|s| -> Result<Vec<_>> {
            let mut handles = Vec::new();
            for e_chunk in eid_groups.chunks(chunk_sz) {
                let in_ref = &in_f32;
                handles.push(s.spawn(move || -> Result<Vec<(usize, usize, Vec<f32>)>> {
                    let mut local = Vec::new();
                    for (eid, picks) in e_chunk {
                        let blob = read_file_no_page_cache(
                            &cache_dir.join(format!("L{layer:02}_E{eid:03}.fp8")),
                        )?;
                        let mut off = 0usize;
                        let gw = &blob[off..off + w13_wb];
                        off += w13_wb;
                        let gs = &blob[off..off + w13_sb];
                        off += w13_sb;
                        let uw = &blob[off..off + w13_wb];
                        off += w13_wb;
                        let us = &blob[off..off + w13_sb];
                        off += w13_sb;
                        let dw = &blob[off..off + w2_wb];
                        off += w2_wb;
                        let ds = &blob[off..off + w2_sb];

                        for &(tok, slot) in picks {
                            let x_row = &in_ref[tok * HIDDEN..(tok + 1) * HIDDEN];
                            let g_vec = fp8_blk128_matvec(gw, gs, x_row, INTER, HIDDEN, lut);
                            let u_vec = fp8_blk128_matvec(uw, us, x_row, INTER, HIDDEN, lut);

                            // Exact GLM-5.3 unweighted clamped SwiGLU (`atlas_glm53_clamped_swiglu`)
                            let mut h_vec = vec![0.0f32; INTER];
                            for i in 0..INTER {
                                let g = g_vec[i].min(10.0);
                                let u = u_vec[i].clamp(-10.0, 10.0);
                                let silu = round_bf16(g / (1.0 + (-g).exp()));
                                let cup = round_bf16(u);
                                h_vec[i] = round_bf16(silu * cup);
                            }
                            let down = fp8_blk128_matvec(dw, ds, &h_vec, HIDDEN, INTER, lut);
                            local.push((tok, slot, down));
                        }
                    }
                    Ok(local)
                }));
            }
            let mut all = Vec::with_capacity(t * TOP_K);
            for h in handles {
                all.extend(h.join().expect("FP8 oracle worker panicked")?);
            }
            Ok(all)
        })?;

        let mut per_tok_slots: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); TOP_K]; t];
        for (tok, slot, down) in slot_downs {
            per_tok_slots[tok][slot] = down;
        }

        // Exact ordered BF16 reduction (`atlas_glm53_ordered_expert_reduce`)
        let mut out_bytes = Vec::with_capacity(t * HIDDEN * 2);
        for tok in 0..t {
            let mut order: Vec<usize> = (0..TOP_K).collect();
            order.sort_by_key(|&slot| (route_eids[tok * TOP_K + slot], slot));
            for col in 0..HIDDEN {
                let mut sum = 0.0f32;
                for &slot in &order {
                    let term =
                        round_bf16(per_tok_slots[tok][slot][col] * route_ws[tok * TOP_K + slot]);
                    sum = round_bf16(sum + term);
                }
                let combined = bf16::from_f32(sum + sh_f32[tok * HIDDEN + col]);
                out_bytes.extend_from_slice(&combined.to_bits().to_le_bytes());
            }
        }
        gpu.copy_h2d(&out_bytes, output_bf16)?;
        Ok(())
    }
}

fn collect_model_logits(
    model: &Glm53Exl3Model,
    prompt_tokens: &[Vec<u32>],
    checkpoint_dir: Option<&Path>,
) -> Result<Vec<u16>> {
    let pos_per_prompt = 1 + DECODE_STEPS_PER_PROMPT;
    let total_positions = prompt_tokens.len() * pos_per_prompt;
    let mut all_u16 = Vec::with_capacity(total_positions * VOCAB);
    let stream = model.default_stream();
    let mut raw_row = vec![0u8; VOCAB * 2];

    for (p_idx, toks) in prompt_tokens.iter().enumerate() {
        if let Some(dir) = checkpoint_dir {
            let ckpt = dir.join(format!("ref_prompt_{p_idx}_6x154880_v1.bf16"));
            if ckpt.is_file() && fs::metadata(&ckpt)?.len() == (pos_per_prompt * VOCAB * 2) as u64 {
                println!(
                    "  [Prompt {}/{}] loaded cached reference logits from {}",
                    p_idx + 1,
                    prompt_tokens.len(),
                    ckpt.display()
                );
                all_u16.extend(
                    fs::read(&ckpt)?
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]])),
                );
                continue;
            }
        }

        ensure!(
            toks.len() > DECODE_STEPS_PER_PROMPT + 4,
            "prompt {p_idx} too short: {} tokens",
            toks.len()
        );
        let split = toks.len() - DECODE_STEPS_PER_PROMPT;
        let t0 = Instant::now();
        let mut seq = model.alloc_sequence()?;
        let mut prompt_u16 = Vec::with_capacity(pos_per_prompt * VOCAB);

        let ptr0 = model.prefill(&toks[..split], &mut seq, stream)?;
        model.synchronize_stream(stream)?;
        model.copy_logits_to_host(ptr0, &mut raw_row)?;
        prompt_u16.extend(
            raw_row
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]])),
        );

        for &dtok in &toks[split..] {
            let ptr = model.decode(dtok, &mut seq, stream)?;
            model.synchronize_stream(stream)?;
            model.copy_logits_to_host(ptr, &mut raw_row)?;
            prompt_u16.extend(
                raw_row
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]])),
            );
        }

        model.free_sequence(&mut seq)?;
        if let Some(dir) = checkpoint_dir {
            let ckpt = dir.join(format!("ref_prompt_{p_idx}_6x154880_v1.bf16"));
            let bytes: Vec<u8> = prompt_u16.iter().flat_map(|x| x.to_le_bytes()).collect();
            fs::write(&ckpt, &bytes)?;
        }
        all_u16.extend_from_slice(&prompt_u16);
        println!(
            "  [Prompt {}/{}] {} positions evaluated in {:.2}s",
            p_idx + 1,
            prompt_tokens.len(),
            pos_per_prompt,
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
        if kl_fwd < 10.0 {
            println!(
                "    pos[{pos:02}] kl_fwd={:.4} nats | top1_ref={} top1_cand={} (match={})",
                kl_fwd.max(0.0),
                r_idx[0],
                c_idx[0],
                r_idx[0] == c_idx[0]
            );
        }
    }

    fwd_kls.sort_by(|a, b| a.total_cmp(b));
    KlReport {
        mean_kl_fwd: fwd_kls.iter().sum::<f64>() / (n_pos as f64),
        median_kl_fwd: fwd_kls[n_pos / 2],
        p90_kl_fwd: fwd_kls[((n_pos * 9) / 10).min(n_pos - 1)],
        max_kl_fwd: fwd_kls[n_pos - 1],
        mean_kl_rev: rev_kls.iter().sum::<f64>() / (n_pos as f64),
        mean_jsd: jsds.iter().sum::<f64>() / (n_pos as f64),
        top1_match_rate: (top1_hits as f64) / (n_pos as f64),
        top5_overlap_rate: (top5_hits as f64) / (n_pos as f64),
        mean_logit_cos: cos_list.iter().sum::<f64>() / (n_pos as f64),
    }
}

fn main() -> Result<()> {
    let model_dir = Path::new("/home/flocka/models/GLM-5.3-Flash-FQ4");
    let meta_dir = Path::new("/home/flocka/models/GLM-5.3-Flash-meta");
    let cache_dir = PathBuf::from("/tmp/glm53_kl_oracle_cache");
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

    let backend: Arc<dyn GpuBackend> =
        Arc::new(AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules())?);

    // Phase 1: Exact 45-layer unpruned (`288/288`) upstream FP8 reference logits (cached on disk!)
    let perm_ref_path = model_dir.join("ref_logits_24x154880_v1.bf16");
    let ref_logits_path = if perm_ref_path.is_file() {
        perm_ref_path
    } else {
        cache_dir.join("ref_logits_24x154880_v1.bf16")
    };
    let ref_u16: Vec<u16> = if ref_logits_path.is_file()
        && fs::metadata(&ref_logits_path)?.len() == (n_pos * VOCAB * 2) as u64
    {
        println!(
            "\n[Phase 1] Loaded cached 45-layer unpruned FP8 reference logits from {}",
            ref_logits_path.display()
        );
        fs::read(&ref_logits_path)?
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    } else {
        println!(
            "\n[Phase 1] Computing exact 45-layer unpruned (`288/288`) upstream FP8 reference logits..."
        );
        let spine = Glm53Fq4LoadedSpine::load(model_dir, backend.as_ref())?;
        let oracle_moe = Arc::new(UpstreamFp8OracleMoe::new(meta_dir, cache_dir.clone())?);
        let oracle_model = spine.into_model(backend.clone(), oracle_moe, 4096)?;
        let ref_vec = collect_model_logits(&oracle_model, &prompt_tokens, Some(&cache_dir))?;
        oracle_model.free()?;

        let ref_bytes: Vec<u8> = ref_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(&ref_logits_path, &ref_bytes)?;
        if let Ok(rd) = fs::read_dir(&cache_dir) {
            for ent in rd.flatten() {
                if ent.path().extension().and_then(|s| s.to_str()) == Some("fp8") {
                    let _ = fs::remove_file(ent.path());
                }
            }
        }
        println!(
            "[Phase 1 DONE] Saved exact 45-layer FP8 reference logits to {}",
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

    // Phase 2: Production 45-layer `GLM-5.3-Flash` (`fq4-k288`, `288/288` experts = `0%` pruning)!
    let manifest_val: Value =
        serde_json::from_slice(&fs::read(model_dir.join("fq4-k288").join("manifest.json"))?)?;
    let pack_fmt = manifest_val["format"].as_str().unwrap_or("fq4-k288");
    let pack_kern = manifest_val["kernel"]
        .as_str()
        .unwrap_or("fq4_dfloat4_moe_sm121");
    let pack_bytes = manifest_val["total_pack_bytes"].as_u64().unwrap_or(0);
    let pack_bpw = (pack_bytes as f64 * 8.0) / 304_403_251_200.0;
    let free_before = backend.free_memory().unwrap_or(0);
    println!(
        "\n[Phase 2] Evaluating production 45-layer `GLM-5.3-Flash` (`{pack_fmt}` / `{pack_kern}`, {:.3} bpw = {:.2} GiB, `288/288` experts) | free_uma_before={:.2} GiB...",
        pack_bpw,
        pack_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        free_before as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let fq4_model = build_glm53_fq4_concrete(model_dir, backend.clone(), 2048)?;
    let free_after = backend.free_memory().unwrap_or(0);
    println!(
        "[Phase 2 Loaded] free_uma_after={:.2} GiB (total resident={:.2} GiB)",
        free_after as f64 / (1024.0 * 1024.0 * 1024.0),
        free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let fq4_u16 = collect_model_logits(&fq4_model, &prompt_tokens, None)?;
    if let Ok(ppl_path) = std::env::var("ATLAS_GLM53_EVAL_PPL_BIN") {
        let raw = fs::read(&ppl_path)?;
        let mut off = 0usize;
        let stream = fq4_model.default_stream();
        let mut raw_row = vec![0u8; VOCAB * 2];
        let mut group_nll: BTreeMap<u32, (f64, usize)> = BTreeMap::new();
        let mut seq_idx = 0usize;
        while off + 12 <= raw.len() {
            let group_id = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            let prefix_len = u32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap()) as usize;
            let total_len = u32::from_le_bytes(raw[off + 8..off + 12].try_into().unwrap()) as usize;
            off += 12;
            ensure!(off + total_len * 4 <= raw.len(), "truncated ppl bin");
            let mut ids = Vec::with_capacity(total_len);
            for c in raw[off..off + total_len * 4].chunks_exact(4) {
                ids.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            off += total_len * 4;
            let mut seq = fq4_model.alloc_sequence()?;
            let mut ptr = fq4_model.prefill(&ids[..prefix_len], &mut seq, stream)?;
            fq4_model.synchronize_stream(stream)?;
            let mut seq_nll = 0.0f64;
            let eval_steps = total_len - prefix_len;
            for step in 0..eval_steps {
                fq4_model.copy_logits_to_host(ptr, &mut raw_row)?;
                let target = ids[prefix_len + step] as usize;
                let mut lmax = f64::NEG_INFINITY;
                let mut vals = Vec::with_capacity(VOCAB);
                for c in raw_row.chunks_exact(2) {
                    let v = f64::from(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
                    if v > lmax {
                        lmax = v;
                    }
                    vals.push(v);
                }
                let lse = lmax + vals.iter().map(|&x| (x - lmax).exp()).sum::<f64>().ln();
                seq_nll += lse - vals[target];
                if step + 1 < eval_steps {
                    ptr = fq4_model.decode(ids[prefix_len + step], &mut seq, stream)?;
                    fq4_model.synchronize_stream(stream)?;
                }
            }
            fq4_model.free_sequence(&mut seq)?;
            let ent = group_nll.entry(group_id).or_insert((0.0, 0));
            ent.0 += seq_nll;
            ent.1 += eval_steps;
            seq_idx += 1;
            println!(
                "  [PPL seq {seq_idx:02} grp={group_id}] steps={eval_steps} nll={:.4} ppl={:.3}",
                seq_nll / eval_steps as f64,
                (seq_nll / eval_steps as f64).exp()
            );
        }
        let (mut tot_nll, mut tot_cnt) = (0.0f64, 0usize);
        println!("--- PERPLEXITY SUMMARY (384+ unseen positions) ---");
        for (gid, (s, c)) in &group_nll {
            let m = *s / (*c as f64);
            println!(
                "  Group {gid}: tokens={c} mean_nll={m:.5} PPL={:.4}",
                m.exp()
            );
            tot_nll += *s;
            tot_cnt += *c;
        }
        let tm = tot_nll / (tot_cnt as f64);
        println!(
            "  OVERALL: tokens={tot_cnt} mean_nll={tm:.5} PPL={:.4}",
            tm.exp()
        );
    }
    fq4_model.free()?;
    if let Ok(dump_path) = std::env::var("ATLAS_GLM53_DUMP_CAND_LOGITS") {
        let bytes: Vec<u8> = fq4_u16.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(&dump_path, &bytes)?;
        println!("[Dumped candidate logits to {dump_path}]");
    }

    let rep = compute_kl_metrics(&ref_u16, &fq4_u16, n_pos);
    println!("\n===========================================================================");
    println!("  45-LAYER `GLM-5.3-Flash` (`320B`, `288/288` Experts) KL VALIDATION       ");
    println!("===========================================================================");
    println!(
        "  Pack Format / Kernel: {pack_fmt} / {pack_kern} ({pack_bpw:.3} bpw, {:.2} GiB)",
        pack_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!("  Evaluated Positions : {n_pos} (`4` prompts x `6` prefill+decode steps, V=154,880)");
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
    println!("PASS: 45-Layer GLM-5.3-Flash (`{pack_kern}`) KL Gate PASSED!");
    Ok(())
}
